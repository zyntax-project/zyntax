//! # On-Stack Replacement (OSR) infrastructure
//!
//! Lets a long-running tier-0 (Cranelift baseline) function transfer its
//! live execution into newly-compiled tier-1 code at a loop header, instead
//! of waiting for the function to return.
//!
//! ## Architecture (3 layers)
//!
//! 1. **Runtime registry** (this module). Each bead/site pair owns a stable
//!    helper slot. Baseline code reads it at a loop header; promotion fills
//!    it when the matching helper is ready.
//!
//! 2. **Tier-0 codegen** (cranelift_backend). Count loop-header visits in the
//!    running frame and request promotion after the hot threshold. Each
//!    header also loads its helper slot and transfers if one is installed.
//!
//! 3. **Promoted codegen** (cranelift_backend or llvm_jit_backend). Each
//!    eligible header gets a helper that reads live-ins from a frame and
//!    resumes the loop in promoted code.
//!
//! ## Site key encoding
//!
//! `HirId` is a 128-bit UUID, so we can't pack it directly into 64 bits.
//! Instead, the site key uses a **block index local to the function** —
//! the 0-based position of the loop header in `HirFunction.blocks`:
//!
//! ```text
//!   bits 63..16: loop header block index (per-function, ≤ 2^48)
//!   bits 15..0 : live-in count (bounded by [`OSR_MAX_LIVE_INS`])
//! ```
//!
//! Both tier-0 (probe emitter) and tier-1 (helper emitter) walk
//! `HirFunction.blocks` in the same iteration order, so the index is a
//! stable identifier as long as the same `HirFunction` is being compiled
//! at both tiers.
//!
//! ## Bead identity
//!
//! Beadie's `Arc<Bead>` is the source of truth for a function's
//! compilation state. The registry maps a sequential `u64` `bead_id`
//! (assigned by [`next_bead_id`]) to its bead. JIT'd code embeds the
//! `bead_id` as a constant in the probe call.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock, RwLock};

use beadie::Bead;

use crate::hir::{HirFunction, HirId, HirTerminator, HirType};

mod loop_region;
pub(crate) use loop_region::outline_loop_with_facts;
pub use loop_region::{
    LoopExitInfo, LoopInfo, NO_LOOP_REGION, OutlinedLoop, loop_info_for, loop_region_exited,
    loop_regions_enabled, outline_loop, publish_loop_info,
};

// ─────────────────────────────────────────────────────────────────────────────
// Site-key encoding
// ─────────────────────────────────────────────────────────────────────────────

/// Maximum number of live-ins a single OSR helper accepts. Loops carrying
/// more are skipped at codegen time and the running tier-0 frame just
/// finishes the loop itself.
///
/// They travel in a frame rather than registers, so the cost of a large
/// one is stack bytes and a copy taken once when the transfer happens, not
/// per iteration. Resuming at a deeply nested header legitimately needs
/// many: nbody's headers range from three to ninety-nine, because
/// everything computed before the resume point has to arrive with it.
pub const OSR_MAX_LIVE_INS: usize = 128;

/// Pack `(body_tag, loop_ordinal, live_in_count)` into a 64-bit site
/// key: the tag in the top 16 bits, the ordinal in the 32 below, the
/// count in the low 16.
///
/// `loop_ordinal` is the 0-based position of the header among the
/// function's loop headers. `live_in_count` must fit in 16 bits; in
/// practice it's ≤ [`OSR_MAX_LIVE_INS`]. `body_tag` names the shape of
/// the body the layout was taken from (see [`body_tag`]): a function
/// has one body the interpreter runs and another its compiled tiers
/// were optimised from, and a resume point made for one is entered
/// only by frames running that one.
#[inline]
pub fn encode_osr_site(body_tag: u16, loop_ordinal: u64, live_in_count: u16) -> u64 {
    ((body_tag as u64) << 48) | ((loop_ordinal & 0xFFFF_FFFF) << 16) | (live_in_count as u64)
}

/// A site key without its body tag: the loop's ordinal and live-in
/// count, which an edited body shares with the one running. A reload
/// matches the two bodies' sites on this and publishes the edited
/// body's helper under the running code's key, whose probes carry it.
#[inline]
pub fn site_loop(site: u64) -> u64 {
    site & 0x0000_FFFF_FFFF_FFFF
}

/// Bit of the loop ordinal in a site key that marks a loop-only region.
const LOOP_SITE_BIT: u64 = 1 << 31;

/// The site key of the loop-only region of the loop with `ordinal` in a
/// body tagged `body_tag`. The loop alone names it: the live-ins are the
/// region's own, which the frame learns when the region is published.
#[inline]
pub fn loop_site_key(body_tag: u16, ordinal: u64) -> u64 {
    encode_osr_site(body_tag, (ordinal & !LOOP_SITE_BIT) | LOOP_SITE_BIT, 0)
}

/// Whether `site` is the key of a loop-only region.
#[inline]
pub fn is_loop_site(site: u64) -> bool {
    site != NO_SITE && (decode_osr_site(site).1 & LOOP_SITE_BIT) != 0
}

/// The loop ordinal a site names, without the loop-only bit.
#[inline]
pub fn site_ordinal(site: u64) -> u64 {
    decode_osr_site(site).1 & !LOOP_SITE_BIT
}

/// Unpack a site key. Returns `(body_tag, loop_ordinal, live_in_count)`.
#[inline]
pub fn decode_osr_site(site: u64) -> (u16, u64, u16) {
    let body_tag = (site >> 48) as u16;
    let loop_ordinal = (site >> 16) & 0xFFFF_FFFF;
    let live_in_count = (site & 0xFFFF) as u16;
    (body_tag, loop_ordinal, live_in_count)
}

/// A number that tells one body of a function from another: a hash of
/// which instruction sits where, with what result and operands, so
/// the same source lowered and then optimised (an instruction hoisted,
/// an operand folded, a call inlined) has another tag. Two bodies with
/// equal tags are taken to be the same body.
pub fn body_tag(function: &HirFunction) -> u16 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut mix = |x: u64| {
        h ^= x;
        h = h.wrapping_mul(0x0100_0000_01b3);
    };
    for (block_id, block) in &function.blocks {
        mix(block_id.as_u32() as u64);
        mix(block.phis.len() as u64);
        for phi in &block.phis {
            mix(phi.result.as_u32() as u64);
        }
        for inst in &block.instructions {
            // The variant, then its result and operands.
            let discriminant = std::mem::discriminant(inst);
            let mut hasher = std::collections::hash_map::DefaultHasher::new();
            std::hash::Hash::hash(&discriminant, &mut hasher);
            mix(std::hash::Hasher::finish(&hasher));
            if let Some(r) = inst.result_id() {
                mix(r.as_u32() as u64);
            }
            inst.for_each_operand(|u| mix(u.as_u32() as u64));
        }
        for u in terminator_uses(&block.terminator) {
            mix(u.as_u32() as u64);
        }
    }
    (h ^ (h >> 32) ^ (h >> 16)) as u16
}

/// Block-index lookup: returns the 0-based position of `block_id` inside
/// the function's block iteration order, or `None` if not present.
/// 0-based position of `header` among the function's loop headers, in
/// discovery order. Stable under edits elsewhere in the function, which
/// is what lets a site in running code match a helper compiled from an
/// edited body.
pub fn loop_ordinal_of(function: &HirFunction, header: HirId) -> Option<u64> {
    find_loop_headers(function)
        .iter()
        .position(|h| *h == header)
        .map(|i| i as u64)
}

pub fn block_index_of(function: &HirFunction, block_id: HirId) -> Option<u64> {
    function
        .blocks
        .keys()
        .position(|id| *id == block_id)
        .map(|i| i as u64)
}

// ─────────────────────────────────────────────────────────────────────────────
// Bead registry
// ─────────────────────────────────────────────────────────────────────────────

/// A bead as the registry holds it.
pub struct RegisteredBead {
    pub bead: Arc<Bead>,
    /// The callbacks of the runtime the bead belongs to; `None` for a
    /// bead whose owner answers nothing (an interpreter-only runtime's).
    owner: Option<Arc<RuntimeCallbacks>>,
}

/// Global registry mapping a `bead_id` (a sequential id from
/// [`next_bead_id`]) to its [`Arc<Bead>`] and the runtime it belongs to.
/// Populated at module load by `TieredBackend::compile_module` and by the
/// interp-JIT install path in `zyntax_embed`; read by [`osr_probe`] and by
/// every request that names a bead.
///
/// Returning a `'static` reference to the inner `RwLock` keeps the call
/// site short — `bead_registry().read()...`. The registry is initialized
/// lazily on first access.
pub fn bead_registry() -> &'static RwLock<HashMap<u64, RegisteredBead>> {
    static REGISTRY: OnceLock<RwLock<HashMap<u64, RegisteredBead>>> = OnceLock::new();
    REGISTRY.get_or_init(|| RwLock::new(HashMap::new()))
}

/// Register `bead` under `bead_id`, for a runtime that answers no request
/// (see [`RuntimeCallbacks::register_bead`] for one that does).
/// Re-registering under an existing id replaces the previous entry.
pub fn register_bead(bead_id: u64, bead: Arc<Bead>) {
    let registered = RegisteredBead { bead, owner: None };
    bead_registry().write().unwrap().insert(bead_id, registered);
}

/// Drop a previously-registered bead. No-op if absent.
pub fn unregister_bead(bead_id: u64) {
    bead_registry().write().unwrap().remove(&bead_id);
    helper_slots()
        .write()
        .unwrap()
        .retain(|(b, _), _| *b != bead_id);
}

// ─────────────────────────────────────────────────────────────────────────────
// Runtime callbacks
// ─────────────────────────────────────────────────────────────────────────────

/// Compile the function behind a bead now and hand back its entry,
/// publishing it wherever the stub was.
type LazyCompiler = Arc<dyn Fn(u64) -> *const u8 + Send + Sync>;

/// The body of the function behind a bead as every tier runs it,
/// optimised now if it was not yet.
type LazyOptimizer = Arc<dyn Fn(u64) -> Option<Arc<HirFunction>> + Send + Sync>;

/// Run the function behind a bead in an interpreter for a native caller,
/// the arguments one word each, the result's word written to the third
/// argument. False when it cannot, before anything ran.
pub type LazyInterpreter = Arc<dyn Fn(u64, &[u64], *mut u8) -> bool + Send + Sync>;

/// Answer a request: resume points for an interpreted frame, a top-tier
/// compile for either.
type PromotionRequester = Arc<dyn Fn(u64, Requester) -> bool + Send + Sync>;

/// Run after the optimizing tier compiled a bead's body, from every path
/// that installs one: the bead id and the body compiled.
pub type OptimizingInstallHook = Arc<dyn Fn(u64, &Arc<HirFunction>) + Send + Sync>;

#[derive(Default)]
struct Callbacks {
    lazy_compiler: Option<LazyCompiler>,
    lazy_optimizer: Option<LazyOptimizer>,
    lazy_interpreter: Option<LazyInterpreter>,
    promotion_requester: Option<PromotionRequester>,
    optimizing_install: Option<OptimizingInstallHook>,
}

/// How one runtime answers for its beads. A process may hold several
/// runtimes, and generated code names a bead alone, so each bead is
/// registered with the callbacks of the runtime that made it.
///
/// A callback runs, and is dropped, with no lock held: it may compile,
/// register beads, or own the last handle of a backend. One replaced or
/// removed while another thread runs it lives until that run returns.
#[derive(Default)]
pub struct RuntimeCallbacks {
    callbacks: RwLock<Callbacks>,
    compile_workers: AtomicBool,
}

impl RuntimeCallbacks {
    pub fn new() -> Arc<Self> {
        Arc::default()
    }

    /// Register `bead` under `bead_id` as this runtime's. Re-registering
    /// under an existing id replaces the previous entry.
    pub fn register_bead(self: &Arc<Self>, bead_id: u64, bead: Arc<Bead>) {
        let registered = RegisteredBead {
            bead,
            owner: Some(Arc::clone(self)),
        };
        bead_registry().write().unwrap().insert(bead_id, registered);
    }

    fn replace<T>(&self, slot: impl FnOnce(&mut Callbacks) -> &mut Option<T>, new: Option<T>) {
        let old = std::mem::replace(slot(&mut self.callbacks.write().unwrap()), new);
        drop(old);
    }

    /// How a function left uncompiled is compiled on its first call.
    pub fn set_lazy_compiler(&self, f: impl Fn(u64) -> *const u8 + Send + Sync + 'static) {
        let f: LazyCompiler = Arc::new(f);
        self.replace(|c| &mut c.lazy_compiler, Some(f));
    }

    /// How a lazy function's body is optimised ahead of its run.
    pub fn set_lazy_optimizer(
        &self,
        f: impl Fn(u64) -> Option<Arc<HirFunction>> + Send + Sync + 'static,
    ) {
        let f: LazyOptimizer = Arc::new(f);
        self.replace(|c| &mut c.lazy_optimizer, Some(f));
    }

    /// How a stub's call runs before its function has code; `None` leaves
    /// every such call to wait for a compile.
    pub fn set_lazy_interpreter(&self, f: Option<LazyInterpreter>) {
        self.replace(|c| &mut c.lazy_interpreter, f);
    }

    /// How a promotion request is fulfilled. The runtime owns the policy:
    /// what to compile, and where the frame can go meanwhile.
    pub fn set_promotion_requester(
        &self,
        f: impl Fn(u64, Requester) -> bool + Send + Sync + 'static,
    ) {
        let f: PromotionRequester = Arc::new(f);
        self.replace(|c| &mut c.promotion_requester, Some(f));
    }

    /// What runs after the optimizing tier compiled a body.
    pub fn set_optimizing_install_hook(&self, f: Option<OptimizingInstallHook>) {
        self.replace(|c| &mut c.optimizing_install, f);
    }

    /// Say whether compile workers take this runtime's requests.
    pub fn set_compile_workers_present(&self, present: bool) {
        self.compile_workers.store(present, Ordering::Release);
    }

    /// Remove every callback and every bead registered with these, and
    /// nothing of another runtime's. The beads' helper slots go with
    /// [`drop_helper_slots`], once no compile can ask for one.
    pub fn close(self: &Arc<Self>) {
        self.set_compile_workers_present(false);
        let callbacks = std::mem::take(&mut *self.callbacks.write().unwrap());
        drop(callbacks);
        bead_registry()
            .write()
            .unwrap()
            .retain(|_, r| !r.owner.as_ref().is_some_and(|o| Arc::ptr_eq(o, self)));
    }
}

/// The callback `pick` takes from the runtime `bead_id` belongs to, for
/// the caller to run once no lock is held.
fn callback_of<T>(bead_id: u64, pick: impl FnOnce(&Callbacks) -> Option<T>) -> Option<T> {
    let registry = bead_registry().read().unwrap();
    let owner = registry.get(&bead_id)?.owner.as_ref()?;
    let callbacks = owner.callbacks.read().unwrap();
    pick(&callbacks)
}

/// Run what the runtime of `bead_id` does after the optimizing tier
/// compiled `body`.
pub fn optimizing_tier_installed(bead_id: u64, body: &Arc<HirFunction>) {
    if let Some(hook) = callback_of(bead_id, |c| c.optimizing_install.clone()) {
        hook(bead_id, body);
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Helper slots
// ─────────────────────────────────────────────────────────────────────────────

/// Allocate a fresh sequential `bead_id`. Call once per registered
/// function; the value is stored alongside the function's metadata and
/// embedded as a constant into JIT'd probe call sites.
pub fn next_bead_id() -> u64 {
    static COUNTER: AtomicU64 = AtomicU64::new(1);
    COUNTER.fetch_add(1, Ordering::Relaxed)
}

// ─────────────────────────────────────────────────────────────────────────────
// Runtime probe (called from JIT'd code)
// ─────────────────────────────────────────────────────────────────────────────

/// Runtime entry point for tier-0 back-edge probes.
///
/// JIT'd code emits an indirect call to this function (registered with the
/// Cranelift backend's symbol table). On the hot path:
/// 1. look up the bead by `bead_id` (one `RwLock` read + hash lookup)
/// 2. ask the bead for an OSR entry matching `site` (one O(log N) binary
///    search inside the bead's lock-free OSR table)
/// 3. return the helper pointer, or `null` if no match
///
/// Returning a raw `*mut ()` keeps the ABI shape simple for Cranelift —
/// the caller bit-tests for null before dispatching the indirect call.
///
/// # Safety
/// Called from generated code with C ABI. The runtime guarantees `bead_id`
/// values it ever passes correspond to either a live registry entry or a
/// stale one (the latter returns null cleanly).
#[unsafe(no_mangle)]
pub extern "C" fn osr_probe(bead_id: u64, site: u64) -> *mut () {
    // `std::env::var_os` calls `getenv`, which on macOS takes a
    // global lock per call (`os_unfair_lock` around the env
    // table). JIT'd code emits an `osr_probe` call at every
    // back-edge probe site — at rayzor-scale mandelbrot's
    // ~100 M loop iterations that's 100 M getenv calls and ~50 %
    // of total wall-clock. Resolve the trace gate once at process
    // start instead.
    if osr_trace_enabled() {
        eprintln!("[osr_probe] bead_id={} site=0x{:x}", bead_id, site);
    }
    let registry = bead_registry().read().unwrap();
    match registry.get(&bead_id) {
        Some(registered) => registered
            .bead
            .osr_entry(site)
            .unwrap_or(std::ptr::null_mut()),
        None => std::ptr::null_mut(),
    }
}

pub fn osr_trace_enabled() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| std::env::var_os("ZYNTAX_OSR_TRACE").is_some())
}

/// Symbol name JIT'd code uses to reference the probe. Registered with the
/// Cranelift backend's symbol table at construction.
pub const OSR_PROBE_SYMBOL: &str = "__zyntax_osr_probe";

/// `(name, function_pointer)` pairs to feed
/// `CraneliftBackend::with_runtime_symbols` so JIT'd code can resolve
/// the OSR runtime functions at link time.
pub fn osr_runtime_symbols() -> Vec<(&'static str, *const u8)> {
    let mut symbols = vec![
        (OSR_PROBE_SYMBOL, osr_probe as *const u8),
        (OSR_TRANSFER_SYMBOL, osr_transfer as *const u8),
        (OSR_REQUEST_SYMBOL, osr_request_promotion as *const u8),
        (LAZY_COMPILE_SYMBOL, lazy_compile as *const u8),
        (LAZY_INTERPRET_SYMBOL, lazy_interpret as *const u8),
    ];
    symbols
}

/// Backwards-compatible alias for callers that only care about the probe.
pub fn osr_probe_symbol() -> (&'static str, *const u8) {
    (OSR_PROBE_SYMBOL, osr_probe as *const u8)
}

// ─────────────────────────────────────────────────────────────────────────────
// HIR back-edge analysis
// ─────────────────────────────────────────────────────────────────────────────

/// Loop-header HirIds for `function`, derived from a DFS over the HIR CFG.
///
/// A back-edge is a CFG edge `pred → header` where `header` is on the
/// current DFS stack (i.e. dominates `pred` in the DFS tree). The set of
/// distinct headers across all back-edges is the set of loop headers.
///
/// Whole-program HIR is per-function, so this returns headers from a single
/// function's blocks. The function's first block is the entry point.
///
/// Returns headers in deterministic discovery order so codegen output is
/// stable across runs.
pub fn find_loop_headers(function: &HirFunction) -> Vec<HirId> {
    if function.blocks.is_empty() {
        return Vec::new();
    }

    let entry = match function.blocks.keys().next() {
        Some(&id) => id,
        None => return Vec::new(),
    };

    let mut visited = crate::hir::IdHashMap::<HirId, DfsColor>::default();
    let mut headers = Vec::new();
    let mut headers_seen = IdSet::default();

    dfs_find_back_edges(
        function,
        entry,
        &mut visited,
        &mut headers,
        &mut headers_seen,
    );

    headers
}

/// The blocks of the natural loop of each of `headers`, in order.
fn loop_bodies(function: &HirFunction, headers: &[HirId], dominators: &Dominators) -> Vec<IdSet> {
    let mut preds: crate::hir::IdHashMap<HirId, Vec<HirId>> = Default::default();
    for (id, block) in &function.blocks {
        for s in successors_of(&block.terminator) {
            preds.entry(s).or_default().push(*id);
        }
    }
    headers
        .iter()
        .map(|&h| {
            let mut body = IdSet::default();
            body.insert(h);
            let mut stack: Vec<HirId> = preds
                .get(&h)
                .into_iter()
                .flatten()
                .copied()
                .filter(|p| dominators.dominates(h, *p))
                .collect();
            while let Some(b) = stack.pop() {
                if body.insert(b) {
                    stack.extend(preds.get(&b).into_iter().flatten().copied());
                }
            }
            body
        })
        .collect()
}

/// Whether `inst` calls a function: a callee runs for its own length, and
/// an intrinsic is an instruction.
fn is_call(inst: &crate::hir::HirInstruction) -> bool {
    use crate::hir::{HirCallable, HirInstruction};
    match inst {
        HirInstruction::Call { callee, .. } => !matches!(callee, HirCallable::Intrinsic(_)),
        HirInstruction::IndirectCall { .. }
        | HirInstruction::TraitMethodCall { .. }
        | HirInstruction::CallClosure { .. } => true,
        _ => false,
    }
}

/// The loops among `headers` that make no call. A loop that calls spends
/// its iterations in its callees, which are promoted by their own entry
/// counts, so a probe in it costs every iteration and leaves LLVM little
/// to win; a loop of plain arithmetic is where a frame that stays in one
/// loop gains from moving to the tier above.
pub fn headers_without_calls(
    function: &HirFunction,
    headers: &[HirId],
    dominators: &Dominators,
) -> IdSet {
    let bodies = loop_bodies(function, headers, dominators);
    headers
        .iter()
        .zip(&bodies)
        .filter(|(_, body)| {
            !body.iter().any(|b| {
                function
                    .blocks
                    .get(b)
                    .is_some_and(|block| block.instructions.iter().any(is_call))
            })
        })
        .map(|(h, _)| *h)
        .collect()
}

/// For each of `headers`, the nearest other of them whose natural loop
/// holds it: the loop it sits directly in, among those given.
pub fn enclosing_headers(
    function: &HirFunction,
    headers: &[HirId],
    dominators: &Dominators,
) -> crate::hir::IdHashMap<HirId, HirId> {
    let bodies = loop_bodies(function, headers, dominators);
    let mut enclosing = crate::hir::IdHashMap::default();
    for (i, &h) in headers.iter().enumerate() {
        let nearest = (0..headers.len())
            .filter(|&j| j != i && bodies[j].contains(&h))
            .min_by_key(|&j| bodies[j].len());
        if let Some(j) = nearest {
            enclosing.insert(h, headers[j]);
        }
    }
    enclosing
}

#[derive(Copy, Clone, PartialEq, Eq)]
enum DfsColor {
    OnStack,
    Done,
}

fn dfs_find_back_edges(
    function: &HirFunction,
    block_id: HirId,
    visited: &mut crate::hir::IdHashMap<HirId, DfsColor>,
    headers: &mut Vec<HirId>,
    headers_seen: &mut IdSet,
) {
    visited.insert(block_id, DfsColor::OnStack);

    let block = match function.blocks.get(&block_id) {
        Some(b) => b,
        None => {
            visited.insert(block_id, DfsColor::Done);
            return;
        }
    };

    for &succ in successors_of(&block.terminator).iter() {
        match visited.get(&succ).copied() {
            Some(DfsColor::OnStack) => {
                // Back-edge to a block currently on the DFS stack — `succ`
                // is a loop header.
                if headers_seen.insert(succ) {
                    headers.push(succ);
                }
            }
            Some(DfsColor::Done) => {
                // Forward / cross edge — not a loop.
            }
            None => {
                dfs_find_back_edges(function, succ, visited, headers, headers_seen);
            }
        }
    }

    visited.insert(block_id, DfsColor::Done);
}

/// Successors of a [`HirTerminator`], in source order.
fn successors_of(term: &HirTerminator) -> smallvec::SmallVec<[HirId; 4]> {
    let mut out = smallvec::SmallVec::new();
    match term {
        HirTerminator::Return { .. } | HirTerminator::Unreachable => {}
        HirTerminator::Branch { target } => out.push(*target),
        HirTerminator::CondBranch {
            true_target,
            false_target,
            ..
        } => {
            out.push(*true_target);
            out.push(*false_target);
        }
        HirTerminator::Switch { default, cases, .. } => {
            for (_, t) in cases {
                out.push(*t);
            }
            out.push(*default);
        }
        HirTerminator::Invoke { normal, unwind, .. } => {
            out.push(*normal);
            out.push(*unwind);
        }
        HirTerminator::PatternMatch {
            patterns, default, ..
        } => {
            for p in patterns {
                out.push(p.target);
            }
            if let Some(d) = default {
                out.push(*d);
            }
        }
    }
    out
}

// ─────────────────────────────────────────────────────────────────────────────
// OSR layout analysis
// ─────────────────────────────────────────────────────────────────────────────

/// What an OSR helper at a given header needs from the running tier-0 frame.
///
/// `live_ins` are the SSA values the helper expects as function args. The
/// **first `phi_count`** entries are the phi results at the header (loop-
/// carried values, used as block params on the helper's jump to the
/// header); the rest are non-phi values defined outside the reachable
/// region but used inside it (e.g. function params or pre-loop locals).
/// All live-ins are received as i64s and bit-cast at helper entry per
/// `live_in_types`.
///
/// `return_type` is the function's return type — the helper returns it
/// directly (no bit-cast at the dispatch site since both sides share the
/// same Cranelift signature for the return). A function that hands its
/// result back through a destination its caller provides returns that
/// pointer, and the helper does the same: the frame carries the
/// destination at `destination`, the helper writes through it and
/// returns it. A growable list header is returned as its address, so
/// the helper's return type is a pointer for one too.
#[derive(Debug, Clone)]
pub struct OsrLayout {
    pub header: HirId,
    /// Position of `header` among the function's loop headers — the
    /// stable half of the site key.
    pub loop_ordinal: u64,
    /// The shape of the body the layout was taken from; see [`body_tag`].
    pub body_tag: u16,
    pub live_ins: Vec<HirId>,
    pub live_in_types: Vec<HirType>,
    /// Number of leading entries in `live_ins` that are phi results at
    /// `header`. `live_ins[..phi_count]` are passed to the header as
    /// block params; `live_ins[phi_count..]` are stored under their
    /// HirIds in the helper's value_map for the body to consume.
    pub phi_count: usize,
    pub return_type: HirType,
    /// Where each live-in sits in the frame the back-edge hands over.
    pub frame: OsrFrame,
    /// Byte offset in the frame of the destination pointer, for a
    /// function returning through one.
    pub destination: Option<u32>,
    /// Live-ins the region defines again on its way back to the header
    /// (an enclosing loop's counter, say): the resumed code reads each
    /// as a phi at the header, made by [`resumable`], that merges the
    /// frame's value with the region's own, and as a phi at each join
    /// where the two meet again.
    pub repairs: Vec<Repair>,
    /// Whether this is the layout of a loop-only region (see
    /// [`outline_loop`]), whose site key names the loop alone.
    pub loop_only: bool,
}

/// One live-in the resumed region redefines, and the phis that stand
/// for it where the region's definition does not reach.
#[derive(Debug, Clone)]
pub struct Repair {
    /// The live-in as the frame carries it.
    pub value: HirId,
    /// The phi at the header the resumed code reads instead.
    pub phi: HirId,
    pub ty: HirType,
    /// The phi's incomings, one per predecessor of the header inside the
    /// region, each the definition that reaches the end of it.
    pub incoming: Vec<(HirId, HirId)>,
    /// Phis at the region's other joins where the header's phi and the
    /// region's definition meet, each as its block, result and incomings.
    pub joins: Vec<(HirId, HirId, Vec<(HirId, HirId)>)>,
    /// Blocks whose uses of the live-in read another definition, each
    /// with the phi that reaches it.
    pub rename_in: Vec<(HirId, HirId)>,
    /// Whether a read of the live-in, the header's phi included, takes
    /// one of `joins`.
    pub joined: bool,
}

impl OsrLayout {
    /// Whether the resumed code reads a repaired live-in through a phi
    /// at a join other than the header.
    pub fn reads_joins(&self) -> bool {
        self.repairs.iter().any(|r| r.joined)
    }
}

impl OsrLayout {
    /// Whether `id` is a phi at the header the resumed code enters
    /// through, so the frame's value for it becomes the phi's.
    pub fn enters_as_phi(&self, id: HirId) -> bool {
        self.repairs.iter().any(|r| r.value == id)
    }
}

impl OsrLayout {
    /// Encoded site key for this layout — see [`encode_osr_site`].
    pub fn site_key(&self) -> u64 {
        if self.loop_only {
            return loop_site_key(self.body_tag, self.loop_ordinal);
        }
        encode_osr_site(self.body_tag, self.loop_ordinal, self.live_ins.len() as u16)
    }
}

/// Reasons a layout is not representable as an OSR helper. Lets callers
/// log a useful diagnostic when `osr_layout` returns `None`.
#[derive(Debug, Clone, Copy)]
pub enum OsrReject {
    /// More than [`OSR_MAX_LIVE_INS`] live-ins.
    TooManyLiveIns(usize),
    /// A live-in's HIR type doesn't fit in i64.
    LiveInDoesntFit,
    /// Function return type doesn't fit in i64.
    ReturnDoesntFit,
    /// Header doesn't exist in the function.
    NoSuchHeader,
    /// The reachable region contains an instruction whose uses our
    /// conservative analysis can't enumerate (effects, atomics, trait
    /// method calls, etc.). Helper compile would mishandle it.
    UnsupportedInstruction,
    /// A nonterminal block in the resumed region can also be entered from
    /// outside it, and a probe in compiled code would carry what that
    /// asks for (see [`osr_probe_layout_with`]).
    RegionHasExternalEntry,
}

/// Compute an [`OsrLayout`] for `header`, or report why it's rejected.
///
/// Live-ins are computed in two passes:
///
/// 1. **Phi live-ins** — the phi results at `header`, in HIR order.
///    These are the loop-carried values; the helper's jump to the header
///    passes them as block params.
/// 2. **Non-phi live-ins** — values used by any instruction or
///    terminator in the region reachable from `header`, that are *not*
///    defined within that region and *not* HIR constants/globals
///    (which are rematerialized in the helper's prologue alongside the
///    main entry's prologue). These are typically function params or
///    pre-loop locals.
///
/// The combined live-in count must be ≤ [`OSR_MAX_LIVE_INS`].
pub fn osr_layout(function: &HirFunction, header: HirId) -> Result<OsrLayout, OsrReject> {
    osr_layout_with(function, header, &Dominators::compute(function))
}

/// [`osr_layout_with`] for a probe in compiled code: a layout whose
/// resumed code reads a repaired live-in through a join is refused. The
/// probe would hold every such live-in at the header on every pass,
/// where the interpreter, which leaves through it, pays nothing.
pub fn osr_probe_layout_with(
    function: &HirFunction,
    header: HirId,
    dominators: &Dominators,
) -> Result<OsrLayout, OsrReject> {
    let layout = osr_layout_with(function, header, dominators)?;
    if layout.reads_joins() {
        return Err(OsrReject::RegionHasExternalEntry);
    }
    Ok(layout)
}

/// [`osr_layout`] given the function's dominator tree, so a function
/// with many headers computes it once.
pub fn osr_layout_with(
    function: &HirFunction,
    header: HirId,
    dominators: &Dominators,
) -> Result<OsrLayout, OsrReject> {
    let block = function
        .blocks
        .get(&header)
        .ok_or(OsrReject::NoSuchHeader)?;

    // Multi-value return functions can't go through the helper ABI. A
    // struct returned through a caller-provided destination comes back
    // as the pointer to it, which fits; so does a growable list header,
    // which every tier returns as the address it lives at.
    let returns_through_destination = crate::abi::destination_return_type(function).is_some();
    let return_type = match function.signature.returns.as_slice() {
        [] => HirType::Void,
        [_] if returns_through_destination => HirType::Ptr(std::sync::Arc::new(HirType::U8)),
        [HirType::Struct(s)] if crate::abi::is_growable_list_header(s) => {
            HirType::Ptr(std::sync::Arc::new(HirType::U8))
        }
        [ty] => ty.clone(),
        _ => return Err(OsrReject::ReturnDoesntFit),
    };
    if !type_fits_i64(&return_type) {
        return Err(OsrReject::ReturnDoesntFit);
    }

    // Phi live-ins.
    let mut live_ins: Vec<HirId> = block.phis.iter().map(|p| p.result).collect();
    let mut live_in_types: Vec<HirType> = block.phis.iter().map(|p| p.ty.clone()).collect();
    let phi_count = live_ins.len();

    // Non-phi live-ins. Walk reachable blocks, collect uses minus
    // locally-defined-or-rematerializable values.
    let reachable = reachable_from(function, header);
    let in_region: IdSet = reachable.iter().copied().collect();
    // Dominance inside the region, entered at the header alone: the
    // helper's view of the control flow.
    let region_dom = RegionDominators::compute(function, header, &in_region);
    // Only values defined in blocks the header dominates are guaranteed to
    // have been computed by the time the resumed code reads them. Anything
    // else (an enclosing loop's counter, say) must arrive in the frame.
    // What the region defines is local to it; a definition the header
    // does not dominate is live at the header when read outside its own
    // dominance, and is repaired below.
    let local_defs = locally_defined_in(function, &reachable);
    let dominated: IdSet = dominators.dominated_by(header);

    let mut seen_extra: IdSet = live_ins.iter().copied().collect();

    for &block_id in &reachable {
        let block = match function.blocks.get(&block_id) {
            Some(b) => b,
            None => continue,
        };
        for inst in &block.instructions {
            // Instruction outside the supported subset: reject the
            // layout. The helper compile would mishandle it.
            if !layout_supports(inst) {
                return Err(OsrReject::UnsupportedInstruction);
            }
            inst.for_each_operand(|used| {
                consider_live_in(
                    function,
                    used,
                    &local_defs,
                    &mut seen_extra,
                    &mut live_ins,
                    &mut live_in_types,
                );
            });
        }
        for used in terminator_uses(&block.terminator) {
            consider_live_in(
                function,
                used,
                &local_defs,
                &mut seen_extra,
                &mut live_ins,
                &mut live_in_types,
            );
        }
        // A phi inside the region can name a value produced before it. An
        // incoming from outside the region is what resuming replaces, and
        // the frame does not carry it. One from inside is taken again,
        // the header's own included: an enclosing loop leads back to the
        // header's loop-entry edge, which reads its value afresh.
        for phi in &block.phis {
            for (value_id, predecessor) in &phi.incoming {
                if !in_region.contains(predecessor) {
                    continue;
                }
                consider_live_in(
                    function,
                    *value_id,
                    &local_defs,
                    &mut seen_extra,
                    &mut live_ins,
                    &mut live_in_types,
                );
            }
        }
    }

    // A block in the region entered from outside it is on a path the
    // resumed code never takes (an enclosing loop's header, reached from
    // before the loop). What it defines and the loop body reads is live
    // at the header, arrives in the frame, and is defined again when the
    // block runs. The resumed code reads a phi at the header merging the
    // two, and one at each join where they meet again: the definition's
    // iterated dominance frontier in the region entered at the header.
    let header_preds: Vec<HirId> = reachable
        .iter()
        .copied()
        .filter(|b| {
            function
                .blocks
                .get(b)
                .is_some_and(|block| successors_of(&block.terminator).contains(&header))
        })
        .collect();
    // Where each value is read inside the region: the blocks whose
    // instructions or terminator use it, and the predecessors its phi
    // incomings come in on. Built once; the repairs below look up rather
    // than rescan.
    let mut readers: crate::hir::IdHashMap<HirId, Vec<HirId>> = Default::default();
    let mut phi_readers: crate::hir::IdHashMap<HirId, Vec<HirId>> = Default::default();
    for &b in &reachable {
        let Some(rb) = function.blocks.get(&b) else {
            continue;
        };
        let mut note = |used: HirId| {
            let list = readers.entry(used).or_default();
            if list.last() != Some(&b) {
                list.push(b);
            }
        };
        for inst in &rb.instructions {
            inst.for_each_operand(&mut note);
        }
        for used in terminator_uses(&rb.terminator) {
            note(used);
        }
        for p in &rb.phis {
            for (v, pred) in &p.incoming {
                if in_region.contains(pred) {
                    phi_readers.entry(*v).or_default().push(*pred);
                }
            }
        }
    }
    let mut frontiers: Option<RegionFrontiers> = None;
    let mut repairs = Vec::new();
    for &def_block in &reachable {
        // Entered from outside the region: not on every path to the
        // header in the function itself.
        if dominated.contains(&def_block) {
            continue;
        }
        let Some(block) = function.blocks.get(&def_block) else {
            continue;
        };
        let Some(&d) = region_dom.index.get(&def_block) else {
            continue;
        };
        let defs: Vec<(HirId, HirType)> = block
            .phis
            .iter()
            .map(|p| (p.result, p.ty.clone()))
            .chain(block.instructions.iter().filter_map(|i| {
                i.result_id()
                    .and_then(|r| function.values.get(&r).map(|v| (r, v.ty.clone())))
            }))
            .collect();
        let reached_by_def = |b: &HirId| region_dom.dominates(def_block, *b);
        for (value, ty) in defs {
            let escapes = readers
                .get(&value)
                .into_iter()
                .chain(phi_readers.get(&value))
                .flatten()
                .any(|b| !reached_by_def(b));
            if !escapes {
                continue;
            }
            let frontiers =
                frontiers.get_or_insert_with(|| RegionFrontiers::of(function, &region_dom));
            let n = region_dom.order.len();
            // A phi at the header, and at every block of the definition's
            // iterated frontier but its own.
            let phi = HirId::new();
            let mut phi_at: Vec<Option<HirId>> = vec![None; n];
            phi_at[0] = Some(phi);
            let mut queued = vec![false; n];
            queued[d] = true;
            let mut work = vec![d];
            while let Some(x) = work.pop() {
                for &y in &frontiers.frontier[x] {
                    if y != d && phi_at[y].is_none() {
                        phi_at[y] = Some(HirId::new());
                    }
                    if !queued[y] {
                        queued[y] = true;
                        work.push(y);
                    }
                }
            }
            // The definition that reaches the end of each block. Reverse
            // postorder settles a block's immediate dominator first.
            let mut out: Vec<HirId> = vec![value; n];
            for i in 0..n {
                out[i] = if i == d {
                    value
                } else if let Some(phi) = phi_at[i] {
                    phi
                } else {
                    let idom = region_dom.idom[i];
                    if idom >= i {
                        return Err(OsrReject::RegionHasExternalEntry);
                    }
                    out[idom]
                };
            }
            let at = |b: &HirId| region_dom.index.get(b).map(|&i| out[i]).unwrap_or(value);
            let incoming: Vec<(HirId, HirId)> =
                header_preds.iter().map(|pred| (at(pred), *pred)).collect();
            let joins: Vec<(HirId, HirId, Vec<(HirId, HirId)>)> = (1..n)
                .filter_map(|i| {
                    let phi = phi_at[i]?;
                    let incoming = frontiers.preds[i]
                        .iter()
                        .map(|&p| (out[p], region_dom.order[p]))
                        .collect();
                    Some((region_dom.order[i], phi, incoming))
                })
                .collect();
            let rename_in: Vec<(HirId, HirId)> = (0..n)
                .filter(|&i| out[i] != value)
                .map(|i| (region_dom.order[i], out[i]))
                .collect();
            let is_join = |id: HirId| id != value && id != phi;
            let joined = incoming.iter().any(|(v, _)| is_join(*v))
                || readers
                    .get(&value)
                    .into_iter()
                    .chain(phi_readers.get(&value))
                    .flatten()
                    .any(|b| is_join(at(b)));
            if !live_ins.contains(&value) {
                live_ins.push(value);
                live_in_types.push(ty.clone());
            }
            if osr_trace_enabled() {
                eprintln!(
                    "[osr] {} header {}: live-in {:?} defined in block {} is read again after the header; renamed in {} blocks, {} joins",
                    function.name.resolve_global().unwrap_or_default(),
                    block_index_of(function, header).unwrap_or(u64::MAX),
                    value,
                    block_index_of(function, def_block).unwrap_or(u64::MAX),
                    rename_in.len(),
                    joins.len()
                );
            }
            repairs.push(Repair {
                value,
                phi,
                ty,
                incoming,
                joins,
                rename_in,
                joined,
            });
        }
    }

    if live_ins.len() > OSR_MAX_LIVE_INS {
        return Err(OsrReject::TooManyLiveIns(live_ins.len()));
    }

    // Live-ins travel through a frame rather than registers, so a type only
    // has to have a layout — an aggregate is copied, not squeezed into a
    // slot. A type with no known size still has nowhere to live.
    if live_in_types.iter().any(|t| frame_size_of(t) == 0) {
        return Err(OsrReject::LiveInDoesntFit);
    }

    let (body_tag, loop_ordinal) = dominators.site_of(function, header);
    let loop_ordinal = loop_ordinal.unwrap_or(u64::MAX);
    let mut frame = OsrFrame::for_types(&live_in_types);
    let destination = returns_through_destination.then(|| frame.push_pointer());

    Ok(OsrLayout {
        header,
        loop_ordinal,
        body_tag,
        live_ins,
        live_in_types,
        phi_count,
        return_type,
        frame,
        destination,
        repairs,
        loop_only: false,
    })
}

/// Dominance over the blocks of a region entered at its header alone:
/// edges into the header and edges from outside the region do not
/// count. Immediate dominators over the region's reverse postorder,
/// the same iteration as [`Dominators`].
struct RegionDominators {
    order: Vec<HirId>,
    index: crate::hir::IdHashMap<HirId, usize>,
    idom: Vec<usize>,
    spans: Vec<(u32, u32)>,
}

/// The span of each node of a dominator tree given as immediate dominators
/// over a reverse postorder, the root its own: its position in a preorder
/// of the tree and the end of its subtree there.
fn tree_spans(idom: &[usize]) -> Vec<(u32, u32)> {
    let mut size = vec![1u32; idom.len()];
    for i in (1..idom.len()).rev() {
        size[idom[i]] += size[i];
    }
    let mut next = vec![0u32; idom.len()];
    let mut spans = vec![(0, 0); idom.len()];
    for i in 0..idom.len() {
        let at = if i == 0 {
            0
        } else {
            let at = next[idom[i]];
            next[idom[i]] += size[i];
            at
        };
        next[i] = at + 1;
        spans[i] = (at, at + size[i]);
    }
    spans
}

/// Whether the node of span `a` has the node of span `b` in its subtree.
fn spans_over(a: (u32, u32), b: (u32, u32)) -> bool {
    a.0 <= b.0 && b.0 < a.1
}

/// Each region block's predecessors inside the region, edges into the
/// header included, and its dominance frontier there, by its index in
/// [`RegionDominators`]. The header counts as a join: the frame enters
/// it besides its predecessors.
struct RegionFrontiers {
    preds: Vec<Vec<usize>>,
    frontier: Vec<Vec<usize>>,
}

impl RegionFrontiers {
    fn of(function: &HirFunction, dom: &RegionDominators) -> Self {
        let n = dom.order.len();
        let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
        for (i, b) in dom.order.iter().enumerate() {
            let Some(block) = function.blocks.get(b) else {
                continue;
            };
            for s in successors_of(&block.terminator) {
                if let Some(&j) = dom.index.get(&s)
                    && !preds[j].contains(&i)
                {
                    preds[j].push(i);
                }
            }
        }
        let mut frontier: Vec<Vec<usize>> = vec![Vec::new(); n];
        for b in 0..n {
            if preds[b].len() + usize::from(b == 0) < 2 {
                continue;
            }
            for &p in &preds[b] {
                // Up from the predecessor to the block's immediate
                // dominator, or for the header to the header itself.
                let mut runner = p;
                while b == 0 || runner != dom.idom[b] {
                    if !frontier[runner].contains(&b) {
                        frontier[runner].push(b);
                    }
                    if runner == 0 {
                        break;
                    }
                    runner = dom.idom[runner];
                }
            }
        }
        Self { preds, frontier }
    }
}

impl RegionDominators {
    fn compute(function: &HirFunction, header: HirId, region: &IdSet) -> Self {
        let succs = |b: HirId| -> smallvec::SmallVec<[HirId; 4]> {
            function
                .blocks
                .get(&b)
                .map(|block| {
                    successors_of(&block.terminator)
                        .into_iter()
                        .filter(|s| *s != header && region.contains(s))
                        .collect()
                })
                .unwrap_or_default()
        };
        let mut order = Vec::with_capacity(region.len());
        let mut visited: IdSet = IdSet::default();
        let mut stack: Vec<(HirId, smallvec::SmallVec<[HirId; 4]>, usize)> =
            vec![(header, succs(header), 0)];
        visited.insert(header);
        while let Some((b, ss, next)) = stack.last_mut() {
            if *next < ss.len() {
                let s = ss[*next];
                *next += 1;
                if visited.insert(s) {
                    stack.push((s, succs(s), 0));
                }
            } else {
                order.push(*b);
                stack.pop();
            }
        }
        order.reverse();
        let index: crate::hir::IdHashMap<HirId, usize> =
            order.iter().enumerate().map(|(i, b)| (*b, i)).collect();
        let mut preds: Vec<Vec<usize>> = vec![Vec::new(); order.len()];
        for (i, &b) in order.iter().enumerate() {
            for s in succs(b) {
                if let Some(&j) = index.get(&s) {
                    preds[j].push(i);
                }
            }
        }
        let mut idom = vec![usize::MAX; order.len()];
        if !idom.is_empty() {
            idom[0] = 0;
        }
        let intersect = |idom: &[usize], mut a: usize, mut b: usize| {
            while a != b {
                while a > b {
                    a = idom[a];
                }
                while b > a {
                    b = idom[b];
                }
            }
            a
        };
        let mut changed = true;
        while changed {
            changed = false;
            for b in 1..order.len() {
                let mut new = usize::MAX;
                for &p in &preds[b] {
                    if idom[p] == usize::MAX {
                        continue;
                    }
                    new = if new == usize::MAX {
                        p
                    } else {
                        intersect(&idom, p, new)
                    };
                }
                if new != usize::MAX && idom[b] != new {
                    idom[b] = new;
                    changed = true;
                }
            }
        }
        let spans = tree_spans(&idom);
        RegionDominators {
            order,
            index,
            idom,
            spans,
        }
    }

    /// Whether `a` dominates `b` within the region; false for a block
    /// outside it.
    fn dominates(&self, a: HirId, b: HirId) -> bool {
        let (Some(&a), Some(&b)) = (self.index.get(&a), self.index.get(&b)) else {
            return false;
        };
        spans_over(self.spans[a], self.spans[b])
    }
}

/// `function` as a helper resumes it at `layout.header`: each repaired
/// live-in becomes a phi at the header, appended in live-in order, and
/// one at each join the repair names; the blocks the region's definition
/// does not reach read the phi that does.
pub fn resumable(function: &HirFunction, layout: &OsrLayout) -> HirFunction {
    resumable_body(function, layout).into_owned()
}

pub(crate) fn resumable_body<'a>(
    function: &'a HirFunction,
    layout: &OsrLayout,
) -> std::borrow::Cow<'a, HirFunction> {
    #[cfg(feature = "allocation-audit")]
    let _allocations = crate::allocation_audit::Scope::enter(crate::allocation_audit::Phase::Osr);
    if layout.repairs.is_empty() {
        return std::borrow::Cow::Borrowed(function);
    }
    let mut f = function.clone();
    for r in &layout.repairs {
        for phi in std::iter::once(r.phi).chain(r.joins.iter().map(|(_, phi, _)| *phi)) {
            f.values.insert(
                phi,
                crate::hir::HirValue {
                    id: phi,
                    ty: r.ty.clone(),
                    kind: crate::hir::HirValueKind::Instruction,
                    span: None,
                },
            );
        }
        let renamed: crate::hir::IdHashMap<HirId, HirId> = r.rename_in.iter().copied().collect();
        for (b, block) in f.blocks.iter_mut() {
            if let Some(&read) = renamed.get(b) {
                let map: indexmap::IndexMap<HirId, HirId> =
                    std::iter::once((r.value, read)).collect();
                for inst in &mut block.instructions {
                    inst.replace_uses(&map);
                }
                block.terminator.replace_uses(&map);
            }
            // A phi reads by the edge it comes in on.
            for p in &mut block.phis {
                for (v, pred) in &mut p.incoming {
                    if *v == r.value
                        && let Some(&read) = renamed.get(pred)
                    {
                        *v = read;
                    }
                }
            }
        }
        if let Some(header) = f.blocks.get_mut(&layout.header) {
            header.phis.push(crate::hir::HirPhi {
                result: r.phi,
                ty: r.ty.clone(),
                incoming: r.incoming.clone(),
            });
        }
        for (block, phi, incoming) in &r.joins {
            if let Some(block) = f.blocks.get_mut(block) {
                block.phis.push(crate::hir::HirPhi {
                    result: *phi,
                    ty: r.ty.clone(),
                    incoming: incoming.clone(),
                });
            }
        }
    }
    std::borrow::Cow::Owned(f)
}

/// A resume point as a function of its own: the region `layout.header`
/// reaches, entered through a block that hands the header the frame's
/// values as the function's parameters, and an adapter with the helper's
/// shape (one frame pointer) that calls it. The function is optimised
/// and compiled like any other, so a frame interpreting a body that was
/// never optimised leaves into optimised code, and a body that never
/// warms is never optimised at all.
pub struct Outlined {
    /// The region as a function: one parameter per live-in, in live-in
    /// order.
    pub function: HirFunction,
    /// `(frame) -> ret`: reads the live-ins as a helper does, calls
    /// `function`, returns its result. Compiled in helper mode with
    /// `adapter_layout`.
    pub adapter: HirFunction,
    /// The frame's layout for the adapter: the same live-ins and
    /// offsets, none of them phis.
    pub adapter_layout: OsrLayout,
}

/// Ownership a live-in carries across an OSR transfer. Parameters keep
/// their declared mode. A loop value that this body explicitly releases
/// is handed to the outlined region as owned: the old frame stops at the
/// transfer, so the region becomes the sole holder of that claim. Where
/// the frame goes on after the region, only a release inside `blocks`
/// is the region's.
fn live_in_release_symbol(
    function: &HirFunction,
    value: HirId,
    blocks: Option<&IdSet>,
) -> Option<String> {
    function
        .blocks
        .iter()
        .filter(|(id, _)| blocks.is_none_or(|set| set.contains(*id)))
        .find_map(|(_, block)| {
            block.instructions.iter().find_map(|inst| {
                let crate::hir::HirInstruction::Call { callee, args, .. } = inst else {
                    return None;
                };
                if args.first() != Some(&value) {
                    return None;
                }
                match callee {
                    crate::hir::HirCallable::Symbol(name)
                        if crate::drop_insert::known_release_symbol(name).is_some() =>
                    {
                        Some(name.clone())
                    }
                    _ => None,
                }
            })
        })
}

fn live_in_ownership(
    function: &HirFunction,
    value: HirId,
    blocks: Option<&IdSet>,
) -> crate::hir::ParamOwnership {
    if let Some(crate::hir::HirValue {
        kind: crate::hir::HirValueKind::Parameter(position),
        ..
    }) = function.values.get(&value)
        && let Some(param) = function.signature.params.get(*position as usize)
    {
        return param.ownership;
    }

    let released = function
        .blocks
        .iter()
        .filter(|(id, _)| blocks.is_none_or(|set| set.contains(*id)))
        .any(|(_, block)| {
            block.instructions.iter().any(|inst| {
                let crate::hir::HirInstruction::Call { callee, args, .. } = inst else {
                    return false;
                };
                if args.first() != Some(&value) {
                    return false;
                }
                match callee {
                    crate::hir::HirCallable::Intrinsic(
                        crate::hir::Intrinsic::Free | crate::hir::Intrinsic::Drop,
                    ) => true,
                    crate::hir::HirCallable::Symbol(name) => {
                        crate::drop_insert::known_release_symbol(name).is_some()
                    }
                    _ => false,
                }
            })
        });
    if released {
        crate::hir::ParamOwnership::Owned
    } else {
        crate::hir::ParamOwnership::default()
    }
}

/// Outline the resume point of `function` at `layout.header` (see
/// [`Outlined`]). `region_id` names the outlined function; the adapter
/// takes a fresh id. A destination-return function keeps that destination
/// in the adapter's frame layout, just as an ordinary resume helper does.
pub fn outline(
    function: &HirFunction,
    layout: &OsrLayout,
    region_id: HirId,
    region_name: zyntax_typed_ast::InternedString,
) -> Option<Outlined> {
    outline_with_facts(
        function,
        layout,
        region_id,
        region_name,
        &Default::default(),
        &Default::default(),
    )
}

pub(crate) fn outline_with_facts(
    function: &HirFunction,
    layout: &OsrLayout,
    region_id: HirId,
    region_name: zyntax_typed_ast::InternedString,
    nonnull_callees: &crate::hir::IdHashSet<HirId>,
    allocation_callees: &crate::hir::IdHashSet<HirId>,
) -> Option<Outlined> {
    #[cfg(feature = "allocation-audit")]
    let _allocations = crate::allocation_audit::Scope::enter(crate::allocation_audit::Phase::Osr);
    use crate::hir::{
        HirBlock, HirFunctionSignature, HirInstruction, HirParam, HirPhi, HirValue, HirValueKind,
    };
    let nonzero = crate::sign_fold::non_zero(function, nonnull_callees);
    let allocated = crate::allocation_provenance::values(function, allocation_callees);
    let resumed = resumable_body(function, layout);
    let reachable = reachable_from(&resumed, layout.header);
    let in_region: IdSet = reachable.iter().copied().collect();
    // The region's function: parameters for the live-ins, the header's
    // phis fed from the entry, every other way in gone.
    let entry = HirId::new();
    let mut params: Vec<HirParam> = Vec::with_capacity(layout.live_ins.len());
    let mut values: crate::hir::IdMap<HirId, HirValue> = Default::default();
    // A live-in the region defines too, as one of the header's own phis
    // or in a block it reaches around the header (a repaired one),
    // arrives under a parameter of its own, which the phi at the header
    // takes from the entry: the id stays the region's definition, and
    // reads that `resumable` left on it are the ones that definition
    // reaches. Any other live-in keeps its id.
    let mut entry_values: crate::hir::IdHashMap<HirId, HirId> = Default::default();
    for (i, (id, ty)) in layout
        .live_ins
        .iter()
        .zip(&layout.live_in_types)
        .enumerate()
    {
        let param_id = if i < layout.phi_count || layout.enters_as_phi(*id) {
            let fresh = HirId::new();
            entry_values.insert(*id, fresh);
            fresh
        } else {
            *id
        };
        values.insert(
            param_id,
            HirValue {
                id: param_id,
                ty: ty.clone(),
                kind: HirValueKind::Parameter(i as u32),
                span: None,
            },
        );
        let mut attributes = crate::hir::ParamAttributes::default();
        attributes.nonnull = matches!(ty, HirType::Ptr(_)) && nonzero.contains(id);
        attributes.allocation_backed = matches!(ty, HirType::Ptr(_)) && allocated.contains(id);
        attributes.release_symbol = live_in_release_symbol(function, *id, None);
        params.push(HirParam {
            id: param_id,
            name: zyntax_typed_ast::InternedString::new_global(&format!("live_in{i}")),
            ty: ty.clone(),
            attributes,
            ownership: live_in_ownership(function, *id, None),
        });
    }
    // Every other value the region names: constants, globals and its
    // own results, the header's phis and the repaired live-ins' region
    // definitions among them. A parameter of the original function is
    // a live-in if the region reads it, and gone otherwise.
    for (id, v) in &resumed.values {
        if values.contains_key(id) || matches!(v.kind, HirValueKind::Parameter(_)) {
            continue;
        }
        values.insert(*id, v.clone());
    }

    let mut blocks: crate::hir::IdMap<HirId, HirBlock> = Default::default();
    let mut entry_block = HirBlock::new(entry);
    entry_block.terminator = HirTerminator::Branch {
        target: layout.header,
    };
    entry_block.successors = vec![layout.header];
    blocks.insert(entry, entry_block);
    for &b in &reachable {
        let Some(block) = resumed.blocks.get(&b) else {
            continue;
        };
        let mut block = block.clone();
        let is_header = b == layout.header;
        for phi in &mut block.phis {
            phi.incoming.retain(|(_, pred)| in_region.contains(pred));
            if is_header {
                // The header's own phis and the repairs' alike take the
                // frame's value by its parameter.
                let from_entry = layout
                    .repairs
                    .iter()
                    .find(|r| r.phi == phi.result)
                    .map(|r| r.value)
                    .unwrap_or(phi.result);
                let from_entry = entry_values.get(&from_entry).copied();
                let Some(from_entry) = from_entry else {
                    if osr_trace_enabled() {
                        eprintln!(
                            "[osr] outline {}: header phi {:?} is no live-in",
                            function.name.resolve_global().unwrap_or_default(),
                            phi.result
                        );
                    }
                    return None;
                };
                phi.incoming.push((from_entry, entry));
            }
        }
        if is_header {
            block.predecessors.push(entry);
        }
        blocks.insert(b, block);
    }
    let mut region = HirFunction::new(
        region_name,
        HirFunctionSignature {
            params,
            returns: function.signature.returns.clone(),
            type_params: Vec::new(),
            const_params: Vec::new(),
            lifetime_params: Vec::new(),
            is_variadic: false,
            is_async: false,
            is_fiber: false,
            effects: Vec::new(),
            is_pure: false,
        },
    );
    region.id = region_id;
    region.entry_block = entry;
    region.blocks = blocks;
    region.values = values;
    region.calling_convention = function.calling_convention;
    region.attributes = function.attributes.clone();
    region.attributes.optimized = false;
    region.attributes.deferred = false;
    region.attributes.osr_region = true;
    region.rebuild_cfg_edges();
    // Everything the region reads must be a parameter, a constant, a
    // global or its own; a value from before the header that the layout
    // did not carry (a header phi's incoming from a latch, say) leaves
    // the resume point to the helper.
    let mut defined: IdSet = region
        .values
        .iter()
        .filter(|(_, v)| !matches!(v.kind, HirValueKind::Instruction))
        .map(|(id, _)| *id)
        .collect();
    for b in region.blocks.values() {
        defined.extend(b.phis.iter().map(|p| p.result));
        defined.extend(b.instructions.iter().filter_map(|i| i.result_id()));
    }
    let mut missing: Vec<HirId> = Vec::new();
    for b in region.blocks.values() {
        for p in &b.phis {
            missing.extend(
                p.incoming
                    .iter()
                    .map(|(v, _)| *v)
                    .filter(|v| !defined.contains(v)),
            );
        }
        for inst in &b.instructions {
            inst.for_each_operand(|id| {
                if !defined.contains(&id) {
                    missing.push(id);
                }
            });
        }
        b.terminator.for_each_operand(|id| {
            if !defined.contains(&id) {
                missing.push(id);
            }
        });
    }
    if !missing.is_empty() {
        if osr_trace_enabled() {
            eprintln!(
                "[osr] outline {}: the region reads {:?}, which the frame does not carry",
                function.name.resolve_global().unwrap_or_default(),
                missing
            );
        }
        return None;
    }

    // The adapter: the live-ins arrive under their own ids, as a
    // helper's do, and go straight into the call.
    let adapter_entry = HirId::new();
    let adapter_header = HirId::new();
    let mut adapter_values: crate::hir::IdMap<HirId, HirValue> = Default::default();
    for (id, ty) in layout.live_ins.iter().zip(&layout.live_in_types) {
        adapter_values.insert(
            *id,
            HirValue {
                id: *id,
                ty: ty.clone(),
                kind: HirValueKind::Instruction,
                span: None,
            },
        );
    }
    let returns_value = !matches!(layout.return_type, HirType::Void);
    let result = returns_value.then(|| {
        let id = HirId::new();
        adapter_values.insert(
            id,
            HirValue {
                id,
                ty: layout.return_type.clone(),
                kind: HirValueKind::Instruction,
                span: None,
            },
        );
        id
    });
    let mut adapter_blocks: crate::hir::IdMap<HirId, HirBlock> = Default::default();
    let mut e = HirBlock::new(adapter_entry);
    e.terminator = HirTerminator::Branch {
        target: adapter_header,
    };
    adapter_blocks.insert(adapter_entry, e);
    let mut h = HirBlock::new(adapter_header);
    h.instructions.push(HirInstruction::Call {
        result,
        callee: crate::hir::HirCallable::Function(region_id),
        args: layout.live_ins.clone(),
        type_args: Vec::new(),
        const_args: Vec::new(),
        is_tail: false,
    });
    h.terminator = HirTerminator::Return {
        values: result.into_iter().collect(),
    };
    adapter_blocks.insert(adapter_header, h);
    let mut adapter = HirFunction::new(
        zyntax_typed_ast::InternedString::new_global(&format!(
            "{}$adapter",
            region_name.resolve_global().unwrap_or_default()
        )),
        HirFunctionSignature {
            params: Vec::new(),
            returns: function.signature.returns.clone(),
            type_params: Vec::new(),
            const_params: Vec::new(),
            lifetime_params: Vec::new(),
            is_variadic: false,
            is_async: false,
            is_fiber: false,
            effects: Vec::new(),
            is_pure: false,
        },
    );
    adapter.entry_block = adapter_entry;
    adapter.blocks = adapter_blocks;
    adapter.values = adapter_values;
    adapter.calling_convention = function.calling_convention;
    adapter.rebuild_cfg_edges();
    let adapter_layout = OsrLayout {
        header: adapter_header,
        loop_ordinal: layout.loop_ordinal,
        body_tag: layout.body_tag,
        live_ins: layout.live_ins.clone(),
        live_in_types: layout.live_in_types.clone(),
        phi_count: 0,
        return_type: layout.return_type.clone(),
        frame: layout.frame.clone(),
        destination: layout.destination,
        repairs: Vec::new(),
        loop_only: false,
    };
    Some(Outlined {
        function: region,
        adapter,
        adapter_layout,
    })
}

/// Add `used` to the live-ins list iff it's used in the loop body but
/// not locally defined and not a constant/undef/global (those are
/// rematerialized in the helper's prologue, not passed as args).
/// A set of ids hashed by the id itself: these sets are built and
/// probed once per instruction of a function, per header.
type IdSet = crate::hir::IdHashSet<HirId>;

fn consider_live_in(
    function: &HirFunction,
    used: HirId,
    local_defs: &IdSet,
    seen: &mut IdSet,
    live_ins: &mut Vec<HirId>,
    live_in_types: &mut Vec<HirType>,
) {
    if !seen.insert(used) {
        return;
    }
    if local_defs.contains(&used) {
        return;
    }
    if let Some(value) = function.values.get(&used) {
        if travels(function, used) {
            live_ins.push(used);
            live_in_types.push(value.ty.clone());
        }
    }
    // Unknown HirId — silently drop. The helper compile will fail later
    // if this turns out to be a real reference; the caller's error
    // reporting catches it.
}

fn reachable_from(function: &HirFunction, start: HirId) -> Vec<HirId> {
    let mut order = Vec::new();
    let mut visited = IdSet::default();
    let mut stack = vec![start];
    while let Some(id) = stack.pop() {
        if !visited.insert(id) {
            continue;
        }
        order.push(id);
        if let Some(block) = function.blocks.get(&id) {
            for succ in successors_of(&block.terminator) {
                if !visited.contains(&succ) {
                    stack.push(succ);
                }
            }
        }
    }
    order
}

fn locally_defined_in(function: &HirFunction, blocks: &[HirId]) -> IdSet {
    let mut defs = IdSet::default();
    for &id in blocks {
        let block = match function.blocks.get(&id) {
            Some(b) => b,
            None => continue,
        };
        for phi in &block.phis {
            defs.insert(phi.result);
        }
        for inst in &block.instructions {
            if let Some(result) = inst.result_id() {
                defs.insert(result);
            }
        }
    }
    defs
}

/// Conservatively enumerate the HirIds an instruction reads. This must
/// over-approximate (missing a use is unsafe — the helper compile would
/// later fail with an unmapped HirId), so we err on the side of
/// rejecting layouts that contain instructions we don't fully understand.
///
/// `Ok(uses)` — confidently enumerated uses.
/// `Err(())` — the instruction is outside our supported subset; the
/// caller should reject the layout.
/// The kinds a helper body is known to lower; their operands are what
/// the instruction itself reports, so a use is never missed by naming
/// fields here. Anything else (effects, atomics, trait method calls,
/// fences, ...) rejects the layout rather than risk a use going unseen.
fn layout_supports(inst: &crate::hir::HirInstruction) -> bool {
    use crate::hir::HirInstruction as I;
    matches!(
        inst,
        I::Binary { .. }
            | I::Unary { .. }
            | I::Alloca { .. }
            | I::Load { .. }
            | I::Store { .. }
            | I::GetElementPtr { .. }
            | I::Cast { .. }
            | I::Select { .. }
            | I::ExtractValue { .. }
            | I::InsertValue { .. }
            | I::CreateUnion { .. }
            | I::GetUnionDiscriminant { .. }
            | I::ExtractUnionValue { .. }
            | I::Call { .. }
            | I::CallClosure { .. }
            | I::VectorSplat { .. }
            | I::VectorExtractLane { .. }
            | I::VectorInsertLane { .. }
            | I::VectorHorizontalReduce { .. }
            | I::VectorLoad { .. }
            | I::VectorStore { .. }
            | I::VectorUnaryOp { .. }
            | I::VectorMinMax { .. }
    )
}

/// Whether every instruction of `function` is one a resumed region holds.
pub(crate) fn region_supported(function: &HirFunction) -> bool {
    function
        .blocks
        .values()
        .all(|b| b.instructions.iter().all(layout_supports))
}

/// The values live where each block of a function is entered: those a
/// region entered there alone would take from outside it. A layout finds
/// them for one header by walking its region; this finds them for every
/// block at once.
pub(crate) struct LiveValues {
    ids: Vec<HirId>,
    words: usize,
    block_at: crate::hir::IdHashMap<HirId, usize>,
    /// `words` words per block.
    live_in: Vec<u64>,
}

impl LiveValues {
    pub(crate) fn compute(function: &HirFunction) -> Self {
        let order = blocks_reachable_from_in_rpo(function, function.entry_block);
        let block_at: crate::hir::IdHashMap<HirId, usize> =
            order.iter().enumerate().map(|(i, b)| (*b, i)).collect();
        // What has no block here is a parameter.
        let mut defined: crate::hir::IdHashMap<HirId, usize> = Default::default();
        for (i, b) in order.iter().enumerate() {
            let block = &function.blocks[b];
            defined.extend(block.phis.iter().map(|p| (p.result, i)));
            let results = block.instructions.iter().filter_map(|x| x.result_id());
            defined.extend(results.map(|r| (r, i)));
        }
        // A value read only where it is made is live at no entry.
        let mut at: crate::hir::IdHashMap<HirId, usize> = Default::default();
        let mut ids: Vec<HirId> = Vec::new();
        let mut reads: Vec<(usize, usize)> = Vec::new();
        let mut leaves: Vec<(usize, usize)> = Vec::new();
        let mut note = |v: HirId, b: usize, to: &mut Vec<(usize, usize)>| {
            if defined.get(&v) == Some(&b) || !travels(function, v) {
                return;
            }
            let i = *at.entry(v).or_insert_with(|| {
                ids.push(v);
                ids.len() - 1
            });
            to.push((b, i));
        };
        for (i, b) in order.iter().enumerate() {
            let block = &function.blocks[b];
            for inst in &block.instructions {
                inst.for_each_operand(|v| note(v, i, &mut reads));
            }
            for v in terminator_uses(&block.terminator) {
                note(v, i, &mut reads);
            }
            for (v, from) in block.phis.iter().flat_map(|p| &p.incoming) {
                if let Some(&from) = block_at.get(from) {
                    note(*v, from, &mut leaves);
                }
            }
        }
        let words = ids.len().div_ceil(64);
        let mut live_in = vec![0u64; words * order.len()];
        let mut made = vec![0u64; words * order.len()];
        for (b, i) in reads.into_iter().chain(leaves) {
            live_in[b * words + i / 64] |= 1 << (i % 64);
        }
        for (i, v) in ids.iter().enumerate() {
            if let Some(b) = defined.get(v) {
                made[b * words + i / 64] |= 1 << (i % 64);
            }
        }
        let successors: Vec<smallvec::SmallVec<[usize; 4]>> = order
            .iter()
            .map(|b| {
                successors_of(&function.blocks[b].terminator)
                    .iter()
                    .filter_map(|s| block_at.get(s).copied())
                    .collect()
            })
            .collect();
        let mut changed = words > 0;
        while changed {
            changed = false;
            for b in (0..order.len()).rev() {
                for &s in &successors[b] {
                    for w in 0..words {
                        let new = live_in[s * words + w] & !made[b * words + w];
                        let old = &mut live_in[b * words + w];
                        if new & !*old != 0 {
                            *old |= new;
                            changed = true;
                        }
                    }
                }
            }
        }
        Self {
            ids,
            words,
            block_at,
            live_in,
        }
    }

    /// The values live along the edge `from -> to`, what `to`'s phis take
    /// from it included. `None` where nothing reaches `to`, or where a value
    /// has no type.
    pub(crate) fn on_edge(
        &self,
        function: &HirFunction,
        from: HirId,
        to: HirId,
    ) -> Option<Vec<HirId>> {
        let b = *self.block_at.get(&to)?;
        let mut live: Vec<HirId> = Vec::new();
        for w in 0..self.words {
            let mut bits = self.live_in[b * self.words + w];
            while bits != 0 {
                live.push(self.ids[w * 64 + bits.trailing_zeros() as usize]);
                bits &= bits - 1;
            }
        }
        for (v, pred) in function.blocks[&to].phis.iter().flat_map(|p| &p.incoming) {
            if *pred == from && travels(function, *v) && !live.contains(v) {
                live.push(*v);
            }
        }
        live.iter()
            .all(|v| function.values.contains_key(v))
            .then_some(live)
    }
}

/// Whether `value` has to be handed to a region: a constant and a global's
/// address are made again there.
fn travels(function: &HirFunction, value: HirId) -> bool {
    !matches!(
        function.values.get(&value).map(|v| &v.kind),
        Some(
            crate::hir::HirValueKind::Constant(_)
                | crate::hir::HirValueKind::Undef
                | crate::hir::HirValueKind::Global(_)
        )
    )
}

fn terminator_uses(term: &HirTerminator) -> smallvec::SmallVec<[HirId; 2]> {
    let mut uses = smallvec::SmallVec::new();
    match term {
        HirTerminator::Return { values } => uses.extend(values.iter().copied()),
        HirTerminator::CondBranch { condition, .. } => uses.push(*condition),
        HirTerminator::Switch { value, .. } => uses.push(*value),
        HirTerminator::Invoke { args, .. } => uses.extend(args.iter().copied()),
        HirTerminator::PatternMatch { value, .. } => uses.push(*value),
        _ => {}
    }
    uses
}

/// Whether `ty` can round-trip through an i64 (the OSR helper ABI).
///
/// Scalars ≤ 64 bits and pointers always fit. Structs / arrays / unions
/// / vectors don't — they need stack passing. Void fits (no value to
/// transfer).
pub fn type_fits_i64(ty: &HirType) -> bool {
    matches!(
        ty,
        HirType::Void
            | HirType::Bool
            | HirType::I8
            | HirType::I16
            | HirType::I32
            | HirType::I64
            | HirType::U8
            | HirType::U16
            | HirType::U32
            | HirType::U64
            | HirType::F32
            | HirType::F64
            | HirType::Ptr(_)
            | HirType::Ref { .. }
    )
}

// ─────────────────────────────────────────────────────────────────────────────
// Tests
// ─────────────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn site_key_roundtrips() {
        let cases = [
            (0u16, 0u64, 0u16),
            (1, 1, 1),
            (7, 42, 4),
            (0xFFFF, 0xFFFF, 4),
            (0xABCD, 0xFFFF_FFFF, 3),
        ];
        for (tag, block_idx, count) in cases {
            let site = encode_osr_site(tag, block_idx, count);
            let (t, b, c) = decode_osr_site(site);
            assert_eq!(t, tag);
            assert_eq!(b, block_idx);
            assert_eq!(c, count);
        }
    }

    #[test]
    fn a_bead_is_promoted_statically_once_marked() {
        let bead = 0xfeed_0001;
        assert!(!is_promoted_statically(bead));
        mark_promoted_statically(bead);
        assert!(is_promoted_statically(bead));
        assert!(!is_promoted_statically(bead + 1));
    }

    /// An unreachable block must not constrain the blocks that list it
    /// as a predecessor.
    ///
    /// The shape is the one a nested loop with an early exit produces:
    /// a latch whose predecessors are a live block and an orphan the
    /// CFG left with no way in. Treating the orphan as dominated only
    /// by itself empties the intersection at the latch, and the loop
    /// header stops dominating its own latch — which reads the back
    /// edge as a forward edge and costs the loop its carried values.
    #[test]
    fn an_unreachable_predecessor_does_not_break_dominance() {
        use crate::hir::{HirBlock, HirFunctionSignature, HirTerminator};
        use zyntax_typed_ast::InternedString;

        let signature = HirFunctionSignature {
            params: vec![],
            returns: vec![],
            type_params: vec![],
            const_params: vec![],
            lifetime_params: vec![],
            is_variadic: false,
            is_async: false,
            is_fiber: false,
            effects: vec![],
            is_pure: false,
        };
        let mut function = HirFunction::new(InternedString::new_global("f"), signature);
        let entry = function.entry_block;
        function.blocks.clear();

        let header = HirId::new();
        let body = HirId::new();
        let latch = HirId::new();
        let orphan = HirId::new();

        let block = |id: HirId, preds: Vec<HirId>| HirBlock {
            id,
            label: None,
            phis: Vec::new(),
            instructions: Vec::new(),
            terminator: HirTerminator::Unreachable,
            dominance_frontier: Default::default(),
            predecessors: preds,
            successors: Vec::new(),
        };

        // entry → header → body → latch → header, plus an orphan edge
        // into the latch from a block nothing reaches.
        function.blocks.insert(entry, block(entry, vec![]));
        function
            .blocks
            .insert(header, block(header, vec![entry, latch]));
        function.blocks.insert(body, block(body, vec![header]));
        function
            .blocks
            .insert(latch, block(latch, vec![body, orphan]));
        function.blocks.insert(orphan, block(orphan, vec![]));

        let dominated = blocks_dominated_by(&function, header);
        assert!(
            dominated.contains(&latch),
            "the header dominates its latch even when an unreachable block \
             also names the latch as a successor; got {dominated:?}"
        );
    }

    /// The region order puts a block before every block it branches to
    /// that it reaches first, whatever order the blocks were inserted
    /// in, and leaves out blocks the header does not reach.
    #[test]
    fn region_order_is_reverse_postorder_from_the_header() {
        use crate::hir::{HirBlock, HirFunctionSignature, HirTerminator};
        use zyntax_typed_ast::InternedString;

        let signature = HirFunctionSignature {
            params: vec![],
            returns: vec![],
            type_params: vec![],
            const_params: vec![],
            lifetime_params: vec![],
            is_variadic: false,
            is_async: false,
            is_fiber: false,
            effects: vec![],
            is_pure: false,
        };
        let mut function = HirFunction::new(InternedString::new_global("f"), signature);
        let entry = function.entry_block;
        function.blocks.clear();

        let header = HirId::new();
        let test_a = HirId::new();
        let test_b = HirId::new();
        let arm = HirId::new();
        let definer = HirId::new();
        let latch = HirId::new();
        let exit = HirId::new();
        let orphan = HirId::new();
        let cond = HirId::new();

        let block = |id: HirId, terminator: HirTerminator| HirBlock {
            id,
            label: None,
            phis: Vec::new(),
            instructions: Vec::new(),
            terminator,
            dominance_frontier: Default::default(),
            predecessors: Vec::new(),
            successors: Vec::new(),
        };
        let branch = |target| HirTerminator::Branch { target };
        let cond_branch = |true_target, false_target| HirTerminator::CondBranch {
            condition: cond,
            true_target,
            false_target,
        };

        // Inserted with the tests ahead of the block that defines what
        // they read: header → definer → test_a → (arm | test_b) → latch
        // → header, an exit off the header, and an orphan nothing reaches.
        function.blocks.insert(entry, block(entry, branch(header)));
        function
            .blocks
            .insert(test_a, block(test_a, cond_branch(arm, test_b)));
        function.blocks.insert(test_b, block(test_b, branch(latch)));
        function.blocks.insert(arm, block(arm, branch(latch)));
        function
            .blocks
            .insert(header, block(header, cond_branch(definer, exit)));
        function
            .blocks
            .insert(definer, block(definer, branch(test_a)));
        function.blocks.insert(latch, block(latch, branch(header)));
        function
            .blocks
            .insert(exit, block(exit, HirTerminator::Return { values: vec![] }));
        function.blocks.insert(orphan, block(orphan, branch(latch)));

        let order = blocks_reachable_from_in_rpo(&function, header);
        let position = |id: HirId| {
            order
                .iter()
                .position(|b| *b == id)
                .unwrap_or_else(|| panic!("{id:?} missing from {order:?}"))
        };
        assert_eq!(order[0], header);
        assert!(position(definer) < position(test_a));
        assert!(position(test_a) < position(test_b));
        assert!(position(test_a) < position(arm));
        assert!(position(test_b) < position(latch));
        assert!(position(arm) < position(latch));
        assert!(!order.contains(&entry));
        assert!(!order.contains(&orphan));
        assert_eq!(order.len(), 7);
    }

    /// What a loop's body makes of a union is its own: a union built and
    /// read in the body is no live-in, however it is used later in it.
    #[test]
    fn a_union_made_in_the_loop_is_no_live_in() {
        use crate::hir::{
            BinaryOp, HirBlock, HirFunctionSignature, HirInstruction, HirParam, HirPhi,
            HirTerminator, HirValueKind,
        };
        use zyntax_typed_ast::InternedString;

        let n = HirId::new();
        let signature = HirFunctionSignature {
            params: vec![HirParam {
                id: n,
                name: InternedString::new_global("n"),
                ty: HirType::I64,
                attributes: Default::default(),
                ownership: Default::default(),
            }],
            returns: vec![HirType::I64],
            type_params: vec![],
            const_params: vec![],
            lifetime_params: vec![],
            is_variadic: false,
            is_async: false,
            is_fiber: false,
            effects: vec![],
            is_pure: false,
        };
        let mut function = HirFunction::new(InternedString::new_global("f"), signature);
        let entry = function.entry_block;
        function.blocks.clear();
        let [header, body, exit] = [(); 3].map(|_| HirId::new());
        let union_ty = HirType::Union(Box::new(crate::hir::HirUnionType {
            name: None,
            variants: vec![
                crate::hir::HirUnionVariant {
                    name: InternedString::new_global("None"),
                    ty: HirType::Void,
                    discriminant: 0,
                },
                crate::hir::HirUnionVariant {
                    name: InternedString::new_global("Some"),
                    ty: HirType::I64,
                    discriminant: 1,
                },
            ],
            discriminant_type: Box::new(HirType::U32),
            is_c_union: false,
        }));
        let zero = function.create_value(
            HirType::I64,
            HirValueKind::Constant(crate::hir::HirConstant::I64(0)),
        );
        let i = function.create_value(HirType::I64, HirValueKind::Instruction);
        let go = function.create_value(HirType::Bool, HirValueKind::Instruction);
        let made = function.create_value(union_ty.clone(), HirValueKind::Instruction);
        let read = function.create_value(HirType::I64, HirValueKind::Instruction);
        let next = function.create_value(HirType::I64, HirValueKind::Instruction);
        let block = |id, instructions, terminator| HirBlock {
            id,
            label: None,
            phis: Vec::new(),
            instructions,
            terminator,
            dominance_frontier: Default::default(),
            predecessors: Vec::new(),
            successors: Vec::new(),
        };
        function.blocks.insert(
            entry,
            block(entry, Vec::new(), HirTerminator::Branch { target: header }),
        );
        let mut head = block(
            header,
            vec![HirInstruction::Binary {
                op: BinaryOp::Lt,
                result: go,
                ty: HirType::I64,
                left: i,
                right: n,
            }],
            HirTerminator::CondBranch {
                condition: go,
                true_target: body,
                false_target: exit,
            },
        );
        head.phis.push(HirPhi {
            result: i,
            ty: HirType::I64,
            incoming: vec![(zero, entry), (next, body)],
        });
        function.blocks.insert(header, head);
        function.blocks.insert(
            body,
            block(
                body,
                vec![
                    HirInstruction::CreateUnion {
                        result: made,
                        union_ty,
                        variant_index: 1,
                        value: i,
                    },
                    HirInstruction::ExtractUnionValue {
                        result: read,
                        ty: HirType::I64,
                        union_val: made,
                        variant_index: 1,
                    },
                    HirInstruction::Binary {
                        op: BinaryOp::Add,
                        result: next,
                        ty: HirType::I64,
                        left: read,
                        right: n,
                    },
                ],
                HirTerminator::Branch { target: header },
            ),
        );
        function.blocks.insert(
            exit,
            block(exit, Vec::new(), HirTerminator::Return { values: vec![i] }),
        );
        function.rebuild_cfg_edges();

        let layout = osr_layout(&function, header).expect("layout");
        assert!(
            !layout.live_ins.contains(&made) && !layout.live_ins.contains(&read),
            "the body's own union values are not live-ins: {:?}",
            layout.live_ins
        );
    }

    /// A probe at an inner loop's header resumes code the outer loop
    /// leads back to the inner loop's entry edge from, so what that edge
    /// brings in, computed before both loops, arrives in the frame.
    #[test]
    fn an_inner_loops_entry_value_is_a_live_in() {
        use crate::hir::{
            BinaryOp, HirBlock, HirFunctionSignature, HirInstruction, HirParam, HirPhi,
            HirTerminator, HirValueKind,
        };
        use zyntax_typed_ast::InternedString;

        let n = HirId::new();
        let signature = HirFunctionSignature {
            params: vec![HirParam {
                id: n,
                name: InternedString::new_global("n"),
                ty: HirType::I64,
                attributes: Default::default(),
                ownership: Default::default(),
            }],
            returns: vec![HirType::I64],
            type_params: vec![],
            const_params: vec![],
            lifetime_params: vec![],
            is_variadic: false,
            is_async: false,
            is_fiber: false,
            effects: vec![],
            is_pure: false,
        };
        let mut function = HirFunction::new(InternedString::new_global("f"), signature);
        let entry = function.entry_block;
        function.blocks.clear();
        let [outer, pre, inner, latch, done, exit] = [(); 6].map(|_| HirId::new());
        let start = function.create_value(HirType::I64, HirValueKind::Instruction);
        let more = function.create_value(HirType::Bool, HirValueKind::Instruction);
        let i = function.create_value(HirType::I64, HirValueKind::Instruction);
        let go = function.create_value(HirType::Bool, HirValueKind::Instruction);
        let next = function.create_value(HirType::I64, HirValueKind::Instruction);
        let block = |id, instructions, terminator| HirBlock {
            id,
            label: None,
            phis: Vec::new(),
            instructions,
            terminator,
            dominance_frontier: Default::default(),
            predecessors: Vec::new(),
            successors: Vec::new(),
        };
        let binary = |op, result, left, right| HirInstruction::Binary {
            op,
            result,
            ty: HirType::I64,
            left,
            right,
        };
        // entry → outer ⇄ (pre → inner ⇄ latch, inner → done → outer),
        // outer → exit; `start` is made in the entry and read only on the
        // edge from `pre` into `inner`.
        function.blocks.insert(
            entry,
            block(
                entry,
                vec![binary(BinaryOp::Sub, start, n, n)],
                HirTerminator::Branch { target: outer },
            ),
        );
        function.blocks.insert(
            outer,
            block(
                outer,
                vec![binary(BinaryOp::Ne, more, n, n)],
                HirTerminator::CondBranch {
                    condition: more,
                    true_target: pre,
                    false_target: exit,
                },
            ),
        );
        function.blocks.insert(
            pre,
            block(pre, Vec::new(), HirTerminator::Branch { target: inner }),
        );
        let mut head = block(
            inner,
            vec![binary(BinaryOp::Gt, go, i, n)],
            HirTerminator::CondBranch {
                condition: go,
                true_target: latch,
                false_target: done,
            },
        );
        head.phis.push(HirPhi {
            result: i,
            ty: HirType::I64,
            incoming: vec![(start, pre), (next, latch)],
        });
        function.blocks.insert(inner, head);
        function.blocks.insert(
            latch,
            block(
                latch,
                vec![binary(BinaryOp::Add, next, i, n)],
                HirTerminator::Branch { target: inner },
            ),
        );
        function.blocks.insert(
            done,
            block(done, Vec::new(), HirTerminator::Branch { target: outer }),
        );
        function.blocks.insert(
            exit,
            block(exit, Vec::new(), HirTerminator::Return { values: vec![n] }),
        );
        function.rebuild_cfg_edges();

        let layout = osr_layout(&function, inner).expect("layout");
        assert_eq!(layout.live_ins.first(), Some(&i));
        assert!(
            layout.live_ins.contains(&start),
            "the entry edge's value is read when the outer loop comes round: {:?}",
            layout.live_ins
        );
    }

    /// A region whose entry reaches its header through code that only
    /// computes values is re-entered through its entry; one that writes
    /// memory or calls on the way is not, since the frame already did.
    #[test]
    fn region_reentry_needs_a_pure_path_to_the_header() {
        use crate::hir::{
            BinaryOp, HirBlock, HirCallable, HirConstant, HirFunctionSignature, HirInstruction,
            HirParam, HirPhi, HirTerminator, HirValueKind, Intrinsic,
        };
        use zyntax_typed_ast::InternedString;

        // `on_the_way(c)` is what the block between the entry and the
        // header holds, given a constant `c` it may read.
        let region = |on_the_way: &dyn Fn(HirId) -> Vec<HirInstruction>| {
            let p = HirId::new();
            let signature = HirFunctionSignature {
                params: vec![HirParam {
                    id: p,
                    name: InternedString::new_global("p"),
                    ty: HirType::I64,
                    attributes: Default::default(),
                    ownership: Default::default(),
                }],
                returns: vec![HirType::I64],
                type_params: vec![],
                const_params: vec![],
                lifetime_params: vec![],
                is_variadic: false,
                is_async: false,
                is_fiber: false,
                effects: vec![],
                is_pure: false,
            };
            let mut function = HirFunction::new(InternedString::new_global("r"), signature);
            function.attributes.osr_region = true;
            let c =
                function.create_value(HirType::I64, HirValueKind::Constant(HirConstant::I64(1)));
            let entry = function.entry_block;
            function.blocks.clear();
            let pre = HirId::new();
            let header = HirId::new();
            let body = HirId::new();
            let exit = HirId::new();
            let (i, cond, next) = (HirId::new(), HirId::new(), HirId::new());
            let block = |id, instructions, terminator| HirBlock {
                id,
                label: None,
                phis: Vec::new(),
                instructions,
                terminator,
                dominance_frontier: Default::default(),
                predecessors: Vec::new(),
                successors: Vec::new(),
            };
            let binary = |op, result, left, right| HirInstruction::Binary {
                op,
                result,
                ty: HirType::I64,
                left,
                right,
            };
            function.blocks.insert(
                entry,
                block(entry, Vec::new(), HirTerminator::Branch { target: pre }),
            );
            function.blocks.insert(
                pre,
                block(pre, on_the_way(c), HirTerminator::Branch { target: header }),
            );
            let mut head = block(
                header,
                vec![binary(BinaryOp::Eq, cond, i, i)],
                HirTerminator::CondBranch {
                    condition: cond,
                    true_target: exit,
                    false_target: body,
                },
            );
            head.phis.push(HirPhi {
                result: i,
                ty: HirType::I64,
                incoming: vec![(p, pre), (next, body)],
            });
            function.blocks.insert(header, head);
            function.blocks.insert(
                body,
                block(
                    body,
                    vec![binary(BinaryOp::Add, next, i, i)],
                    HirTerminator::Branch { target: header },
                ),
            );
            function.blocks.insert(
                exit,
                block(exit, Vec::new(), HirTerminator::Return { values: vec![i] }),
            );
            let layout = osr_layout(&function, header).expect("layout");
            region_params_in_frame(&function, &layout)
        };
        let call = |callee, args| HirInstruction::Call {
            result: Some(HirId::new()),
            callee,
            args,
            type_args: vec![],
            const_args: vec![],
            is_tail: false,
        };

        assert_eq!(region(&|_| Vec::new()), Some(vec![Some(0)]));
        assert_eq!(
            region(&|c| vec![HirInstruction::Binary {
                op: BinaryOp::Add,
                result: HirId::new(),
                ty: HirType::I64,
                left: c,
                right: c,
            }]),
            Some(vec![Some(0)])
        );
        assert_eq!(
            region(&|c| vec![HirInstruction::Store {
                value: c,
                ptr: c,
                align: 8,
                volatile: false,
            }]),
            None
        );
        assert_eq!(
            region(&|_| vec![call(HirCallable::Symbol("f".into()), vec![])]),
            None
        );
        assert_eq!(
            region(&|c| vec![call(HirCallable::Intrinsic(Intrinsic::Malloc), vec![c])]),
            None
        );
        assert_eq!(
            region(&|_| vec![HirInstruction::Alloca {
                result: HirId::new(),
                ty: HirType::I64,
                count: None,
                align: 8,
            }]),
            None
        );
    }

    #[test]
    fn bead_ids_are_unique() {
        let a = next_bead_id();
        let b = next_bead_id();
        let c = next_bead_id();
        assert_ne!(a, b);
        assert_ne!(b, c);
        assert_ne!(a, c);
    }

    /// Callbacks of a runtime whose one bead is `id`.
    fn owned_bead(id: u64) -> Arc<RuntimeCallbacks> {
        let callbacks = RuntimeCallbacks::new();
        callbacks.register_bead(id, Bead::new(std::ptr::null_mut(), None));
        callbacks
    }

    /// Each bead is answered by the callbacks it was registered with, and
    /// closing one runtime's leaves another's as they were.
    #[test]
    fn each_bead_is_answered_by_its_own_runtime() {
        let (a, b) = (next_bead_id(), next_bead_id());
        let (first, second) = (owned_bead(a), owned_bead(b));
        for (callbacks, own, entry) in [(&first, a, 16usize), (&second, b, 32)] {
            callbacks.set_lazy_compiler(move |bead| {
                assert_eq!(bead, own);
                entry as *const u8
            });
            callbacks.set_lazy_interpreter(Some(Arc::new(move |bead, _, _| bead == own)));
            callbacks.set_promotion_requester(move |bead, _| bead == own);
        }
        first.set_compile_workers_present(true);
        assert!(compile_worker_present(a));
        assert!(!compile_worker_present(b));
        assert_eq!(try_lazy_compile(a) as usize, 16);
        assert_eq!(try_lazy_compile(b) as usize, 32);
        let asked = Requester::Compiled { site: NO_SITE };
        assert!(run_promotion(a, asked) && run_promotion(b, asked));

        second.close();
        assert!(bead_registry().read().unwrap().get(&b).is_none());
        assert!(try_lazy_compile(b).is_null());
        assert!(!run_promotion(b, asked));
        assert!(compile_worker_present(a));
        assert_eq!(try_lazy_compile(a) as usize, 16);
        assert!(run_promotion(a, asked));
        first.close();
    }

    /// A bead with code is answered from the bead, which is all a stub of
    /// one past the published table has.
    #[test]
    fn a_bead_past_the_published_table_is_answered_from_its_code() {
        let id = u64::MAX - 46;
        assert_eq!(published_entry_slot(id), None);
        let callbacks = RuntimeCallbacks::new();
        let bead = Bead::new(std::ptr::null_mut(), None);
        callbacks.register_bead(id, Arc::clone(&bead));
        callbacks.set_lazy_compiler(move |_| {
            bead.eager_install(48 as *mut ());
            48 as *const u8
        });
        assert_eq!(lazy_compile(id) as usize, 48);
        callbacks.set_lazy_compiler(|_| panic!("the function has code"));
        assert_eq!(lazy_compile(id) as usize, 48);
        callbacks.close();
    }

    /// A callback runs with no lock held: it registers a bead, replaces
    /// itself and closes another runtime's callbacks; and its own runtime
    /// closes while it runs, without waiting for it.
    #[test]
    fn a_callback_outlives_its_removal() {
        use std::sync::mpsc::channel;

        let id = next_bead_id();
        let callbacks = owned_bead(id);
        let other = owned_bead(next_bead_id());
        let (entered, is_running) = channel::<()>();
        let (resume, resumed) = channel::<()>();
        let resumed = std::sync::Mutex::new(resumed);
        let weak = Arc::downgrade(&callbacks);
        callbacks.set_lazy_compiler(move |_| {
            other.close();
            let own = weak.upgrade().unwrap();
            own.register_bead(next_bead_id(), Bead::new(std::ptr::null_mut(), None));
            own.set_lazy_compiler(|_| std::ptr::null());
            entered.send(()).unwrap();
            resumed.lock().unwrap().recv().unwrap();
            64 as *const u8
        });
        std::thread::scope(|scope| {
            let call = scope.spawn(|| try_lazy_compile(id) as usize);
            is_running.recv().unwrap();
            callbacks.close();
            assert!(try_lazy_compile(id).is_null());
            resume.send(()).unwrap();
            assert_eq!(call.join().unwrap(), 64);
        });
    }

    #[test]
    fn rejected_promotion_can_be_requested_again() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let id = u64::MAX - 43;
        let attempts = Arc::new(AtomicUsize::new(0));
        let seen = Arc::clone(&attempts);
        let callbacks = owned_bead(id);
        callbacks.set_promotion_requester(move |bead, _| {
            assert_eq!(bead, id);
            seen.fetch_add(1, Ordering::Relaxed) > 0
        });
        osr_request_promotion(id, NO_SITE);
        osr_request_promotion(id, NO_SITE);
        osr_request_promotion(id, NO_SITE);
        assert_eq!(attempts.load(Ordering::Relaxed), 2);
        requested().write().unwrap().remove(&(id, NO_SITE));
        callbacks.close();
    }

    /// The entry count asks once whether or not a loop asked first.
    #[test]
    fn an_entry_request_follows_a_loop_request() {
        use std::sync::Mutex;

        let id = u64::MAX - 45;
        let seen = Arc::new(Mutex::new(Vec::new()));
        let log = Arc::clone(&seen);
        let callbacks = owned_bead(id);
        callbacks.set_promotion_requester(move |bead, from| {
            assert_eq!(bead, id);
            log.lock().unwrap().push(from);
            true
        });
        let site = encode_osr_site(7, 0, 2);
        osr_request_promotion(id, site);
        osr_request_promotion(id, NO_SITE);
        osr_request_promotion(id, NO_SITE);
        assert_eq!(
            *seen.lock().unwrap(),
            vec![
                Requester::Compiled { site },
                Requester::Compiled { site: NO_SITE },
            ]
        );
        let mut requested = requested().write().unwrap();
        requested.remove(&(id, 0));
        requested.remove(&(id, NO_SITE));
        drop(requested);
        callbacks.close();
    }

    /// Once a bead's compile is asked for, a compiled frame at a header
    /// without a resume point asks for one there, once per site; a frame
    /// at a header that has one asks for nothing.
    #[test]
    fn a_later_frame_asks_for_its_own_resume_point() {
        use std::sync::Mutex;

        let id = u64::MAX - 44;
        let seen = Arc::new(Mutex::new(Vec::new()));
        let log = Arc::clone(&seen);
        let callbacks = owned_bead(id);
        callbacks.set_promotion_requester(move |bead, from| {
            assert_eq!(bead, id);
            log.lock().unwrap().push(from);
            true
        });
        let first = encode_osr_site(7, 0, 2);
        let second = encode_osr_site(7, 1, 2);
        osr_request_promotion(id, first);
        osr_request_promotion(id, first);
        osr_request_promotion(id, second);
        osr_request_promotion(id, second);
        publish_helper(id, first, 8 as *mut ());
        osr_request_promotion(id, first);
        assert_eq!(
            *seen.lock().unwrap(),
            vec![
                Requester::Compiled { site: first },
                Requester::Resume { site: first },
                Requester::Resume { site: second },
            ]
        );
        assert_eq!(sites_asked(id), [first, second].into_iter().collect());
        requested().write().unwrap().remove(&(id, 0));
        callbacks.close();
    }

    #[test]
    fn registry_get_and_remove() {
        // Registry is process-global — use a unique id to avoid clashes
        // between tests run in parallel.
        let id = u64::MAX - 42;
        // Drop any prior entry from a previous run before asserting.
        unregister_bead(id);
        // Probe must return null when no bead is registered.
        assert!(osr_probe(id, 0).is_null());
    }

    #[test]
    fn type_fits_i64_accepts_scalars_and_pointers() {
        assert!(type_fits_i64(&HirType::Void));
        assert!(type_fits_i64(&HirType::Bool));
        assert!(type_fits_i64(&HirType::I32));
        assert!(type_fits_i64(&HirType::I64));
        assert!(type_fits_i64(&HirType::F64));
        assert!(type_fits_i64(&HirType::Ptr(std::sync::Arc::new(
            HirType::I8
        ))));
    }

    #[test]
    fn type_fits_i64_rejects_aggregates_and_wide() {
        assert!(!type_fits_i64(&HirType::I128));
        assert!(!type_fits_i64(&HirType::U128));
        assert!(!type_fits_i64(&HirType::Array(
            std::sync::Arc::new(HirType::I32),
            4
        )));
        assert!(!type_fits_i64(&HirType::Struct(
            crate::hir::HirStructType {
                name: Some(zyntax_typed_ast::InternedString::new_global("Empty")),
                fields: vec![].into(),
                packed: false,
            }
        )));
    }
}

/// Source-location value used to mark a probe site so codegen can find
/// where it landed.
///
/// `MachSrcLoc` is the only post-codegen mapping from an instruction back
/// to a code offset, so probe emission borrows it as a tag rather than a
/// position. Bit 31 distinguishes ours from a real source offset.
pub fn probe_srcloc_tag(site_key: u64) -> u32 {
    0x8000_0000 | (site_key as u32 & 0x7FFF_FFFF)
}

/// One pointer per `(bead_id, site_key)`, holding the OSR helper for that
/// site or null. Generated code loads it directly at the back-edge.
///
/// Storing the helper rather than a flag removes the runtime lookup from
/// the loop: an armed site branches straight to the helper instead of
/// calling `osr_probe` to find it, so the loop contains no call that
/// returns to it.
fn helper_slots() -> &'static RwLock<HashMap<(u64, u64), Box<AtomicU64>>> {
    static SLOTS: OnceLock<RwLock<HashMap<(u64, u64), Box<AtomicU64>>>> = OnceLock::new();
    SLOTS.get_or_init(|| RwLock::new(HashMap::new()))
}

/// Address of the helper slot for `(bead_id, site_key)`, allocating it on
/// first call. Stable until the bead's slots are dropped.
pub fn helper_slot_addr(bead_id: u64, site_key: u64) -> *const u8 {
    let mut slots = helper_slots().write().unwrap();
    let slot = slots
        .entry((bead_id, site_key))
        .or_insert_with(|| Box::new(AtomicU64::new(0)));
    (&**slot) as *const AtomicU64 as *const u8
}

/// Drop the helper slots of `beads`. Code that names one and a compile
/// that may make one must both have stopped.
pub fn drop_helper_slots(beads: &std::collections::HashSet<u64>) {
    helper_slots()
        .write()
        .unwrap()
        .retain(|(bead, _), _| !beads.contains(bead));
}

/// The calls made into a bead's baseline code, counted by that code at
/// its entry; the interpreter counts the calls it makes itself, but a
/// caller already compiled reaches the callee through its cell and is
/// counted nowhere else. Stable for as long as the bead is registered.
fn entry_counters() -> &'static RwLock<HashMap<u64, Box<AtomicU64>>> {
    static COUNTERS: OnceLock<RwLock<HashMap<u64, Box<AtomicU64>>>> = OnceLock::new();
    COUNTERS.get_or_init(|| RwLock::new(HashMap::new()))
}

/// Address of the entry counter for `bead_id`, allocating it on first
/// call.
pub fn entry_counter_addr(bead_id: u64) -> *const u8 {
    let mut counters = entry_counters().write().unwrap();
    let counter = counters
        .entry(bead_id)
        .or_insert_with(|| Box::new(AtomicU64::new(0)));
    counter.as_ptr() as *const u8
}

/// A function's baseline code asks for background promotion once it has
/// been entered this many times, over all its invocations.
pub const REQUEST_CALLS: i64 = 2048;

/// The entry at which a body whose loops count nothing asks.
pub const REQUEST_STATIC_CALLS: i64 = 2;

/// An interpreted frame of `bead_id` runs a loop of its own natively,
/// which counts as an entry of the function, as the entry of the region
/// it would have left into does: the count asks for promotion where
/// compiled entries do.
pub fn note_interpreted_entry(bead_id: u64) {
    let counter = entry_counter_addr(bead_id) as *const AtomicU64;
    // SAFETY: the counter lives for the process.
    let next = unsafe { &*counter }.fetch_add(1, Ordering::Relaxed) + 1;
    let at = if is_promoted_statically(bead_id) {
        REQUEST_STATIC_CALLS
    } else {
        REQUEST_CALLS
    };
    if next as i64 == at {
        request(bead_id, Requester::Compiled { site: NO_SITE });
    }
}

/// How often compiled code has entered the function of `bead_id`.
pub fn entry_calls(bead_id: u64) -> u64 {
    entry_counters()
        .read()
        .unwrap()
        .get(&bead_id)
        .map_or(0, |counter| counter.load(Ordering::Relaxed))
}

/// Publish `helper` for `(bead_id, site_key)`, so back-edges start
/// transferring into it.
pub fn publish_helper(bead_id: u64, site_key: u64, helper: *mut ()) {
    if osr_trace_enabled() {
        eprintln!("[osr] publish bead={bead_id} site=0x{site_key:x} -> {helper:?}");
    }
    let mut slots = helper_slots().write().unwrap();
    slots
        .entry((bead_id, site_key))
        .or_insert_with(|| Box::new(AtomicU64::new(0)))
        .store(helper as u64, Ordering::Release);
}

/// Helper currently published for `(bead_id, site_key)`, or null. Reads
/// what generated code reads.
pub fn helper_for(bead_id: u64, site_key: u64) -> *mut () {
    helper_slots()
        .read()
        .unwrap()
        .get(&(bead_id, site_key))
        .map(|s| s.load(Ordering::Acquire) as *mut ())
        .unwrap_or(std::ptr::null_mut())
}

/// Blocks reachable from `start` by following successors, including
/// `start` itself.
///
/// An OSR helper resumes at a loop header, so this is the region it can
/// still execute — everything else in the function was only on the path
/// leading up to the header.
pub fn blocks_reachable_from(
    function: &HirFunction,
    start: HirId,
) -> std::collections::HashSet<HirId> {
    // Walks terminators rather than `HirBlock::successors`. That cached
    // field is not maintained by the passes that run before codegen — on
    // optimized nbody it reports one successor for a ten-block function —
    // so anything reading it sees almost no CFG at all.
    reachable_from(function, start).into_iter().collect()
}

/// The blocks reachable from `start` in reverse postorder of the walk
/// from it, `start` first: the order a helper compiles them in, so every
/// definition in the region is built before the blocks that read it.
/// Walks terminators, as [`blocks_reachable_from`] does.
pub fn blocks_reachable_from_in_rpo(function: &HirFunction, start: HirId) -> Vec<HirId> {
    enum Step {
        Enter(HirId),
        Exit(HirId),
    }
    let mut visited: IdSet = IdSet::default();
    let mut postorder = Vec::new();
    let mut stack = vec![Step::Enter(start)];
    while let Some(step) = stack.pop() {
        match step {
            Step::Enter(id) => {
                if !visited.insert(id) {
                    continue;
                }
                let Some(block) = function.blocks.get(&id) else {
                    continue;
                };
                stack.push(Step::Exit(id));
                for succ in successors_of(&block.terminator).into_iter().rev() {
                    if !visited.contains(&succ) {
                        stack.push(Step::Enter(succ));
                    }
                }
            }
            Step::Exit(id) => postorder.push(id),
        }
    }
    postorder.reverse();
    postorder
}

// ─────────────────────────────────────────────────────────────────────────────
// Frame layout
// ─────────────────────────────────────────────────────────────────────────────

/// Byte size of `ty` as laid out in an OSR frame.
///
/// Fields are placed at their natural alignment and the struct is padded to
/// its own alignment, which is what both backends already assume of an
/// in-memory aggregate. Frames are written by one backend and read by the
/// other, so the two must agree byte for byte.
pub fn frame_size_of(ty: &HirType) -> usize {
    if is_held_by_reference(ty) {
        return 8;
    }
    match ty {
        HirType::Bool | HirType::I8 | HirType::U8 => 1,
        HirType::I16 | HirType::U16 => 2,
        HirType::I32 | HirType::U32 | HirType::F32 => 4,
        HirType::I64 | HirType::U64 | HirType::F64 | HirType::Ptr(_) => 8,
        HirType::I128 | HirType::U128 => 16,
        HirType::Struct(s) => {
            let mut size = 0usize;
            for field in &s.fields {
                let a = frame_align_of(field);
                size = size.div_ceil(a) * a;
                size += frame_size_of(field);
            }
            let a = frame_align_of(ty);
            size.div_ceil(a) * a
        }
        HirType::Vector(elem, n) => frame_size_of(elem).saturating_mul(*n as usize),
        _ => 8,
    }
}

/// Alignment of `ty` in an OSR frame.
pub fn frame_align_of(ty: &HirType) -> usize {
    if is_held_by_reference(ty) {
        return 8;
    }
    match ty {
        HirType::Struct(s) => s.fields.iter().map(frame_align_of).max().unwrap_or(1),
        HirType::Vector(elem, _) => frame_align_of(elem),
        other => frame_size_of(other).min(16).max(1),
    }
}

/// Whether a value of this type is held as a pointer to its storage rather
/// than as the value itself.
///
/// Such a value travels through the frame as that pointer, never as a
/// copy of what it points at: the storage may be shared (a list header,
/// an object, a stack slot other live-ins address), and the resumed code
/// must keep writing where everything else reads. A backend that holds
/// the struct by value loads it through the pointer on its side.
pub fn is_held_by_reference(ty: &HirType) -> bool {
    match ty {
        HirType::Struct(s) => s.fields.len() > 1,
        HirType::Array(_, _) => true,
        _ => false,
    }
}

/// Where each live-in sits in the frame a back-edge hands to a helper.
///
/// Passing live-ins as arguments forced every one to fit a register, and
/// the backends do not agree on how to hold an aggregate in one: a
/// multi-field struct is a pointer in Cranelift and a value in LLVM. The
/// frame holds scalars as themselves and aggregates as the pointer to
/// their storage; a reader that wants the value loads it from there.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OsrFrame {
    /// Byte offset of each live-in, parallel to `OsrLayout::live_ins`.
    pub offsets: Vec<u32>,
    /// Total frame size in bytes.
    pub size: u32,
    /// Alignment the frame must be allocated at.
    pub align: u32,
}

impl OsrFrame {
    /// Lay out `types` in order, each at its natural alignment.
    pub fn for_types(types: &[HirType]) -> Self {
        let mut offsets = Vec::with_capacity(types.len());
        let mut cursor = 0usize;
        let mut align = 1usize;
        for ty in types {
            let a = frame_align_of(ty);
            align = align.max(a);
            cursor = cursor.div_ceil(a) * a;
            offsets.push(cursor as u32);
            cursor += frame_size_of(ty);
        }
        let size = cursor.div_ceil(align.max(1)) * align.max(1);
        Self {
            offsets,
            size: size as u32,
            align: align as u32,
        }
    }

    /// Add a slot for a `ty` after what the frame holds; its offset.
    pub fn push(&mut self, ty: &HirType) -> u32 {
        let a = frame_align_of(ty).max(1);
        let at = (self.size as usize).div_ceil(a) * a;
        self.align = self.align.max(a as u32);
        let end = at + frame_size_of(ty);
        self.size = (end.div_ceil(self.align as usize) * self.align as usize) as u32;
        at as u32
    }

    /// Add a pointer-sized slot after the live-ins; its offset.
    pub fn push_pointer(&mut self) -> u32 {
        let at = (self.size as usize).div_ceil(8) * 8;
        self.align = self.align.max(8);
        self.size = ((at + 8).div_ceil(self.align as usize) * self.align as usize) as u32;
        at as u32
    }
}

/// Blocks that `header` dominates: every path to them from the function
/// entry passes through it.
///
/// A helper resumes at `header`, so only these are guaranteed to have run
/// by the time their values are used. A block that is merely *reachable*
/// from the header may also be reached without it (an enclosing loop's
/// header is the common case) and anything it defines has to arrive as a
/// live-in instead.
pub fn blocks_dominated_by(function: &HirFunction, header: HirId) -> IdSet {
    Dominators::compute(function).dominated_by(header)
}

/// The dominator tree of a function, over the blocks' predecessor
/// lists: each reachable block's immediate dominator, found by the
/// iterative algorithm over a reverse postorder, which is linear in
/// the blocks for the CFGs here.
///
/// A block nothing reaches has no dominator of its own and counts as
/// dominated by every block, so an edge from one never reads as a
/// forward edge into a loop.
pub struct Dominators {
    /// Position of each reachable block in a reverse postorder.
    index: crate::hir::IdHashMap<HirId, usize>,
    /// Each block's span in the dominator tree, by that position.
    spans: Vec<(u32, u32)>,
    /// Every block of the function, for the unreachable ones.
    all: Vec<HirId>,
    /// The function's [`body_tag`] and loop headers, which every layout of
    /// its loops names.
    identity: std::cell::OnceCell<(u16, Vec<HirId>)>,
}

impl Dominators {
    pub fn compute(function: &HirFunction) -> Self {
        let all: Vec<HirId> = function.blocks.keys().copied().collect();
        let Some(&entry) = all.first() else {
            return Dominators {
                index: Default::default(),
                spans: Vec::new(),
                all,
                identity: Default::default(),
            };
        };
        let mut successors: crate::hir::IdHashMap<HirId, Vec<HirId>> = Default::default();
        for (&b, block) in &function.blocks {
            for &p in &block.predecessors {
                successors.entry(p).or_default().push(b);
            }
        }
        // Postorder from the entry, then reversed.
        let mut order = Vec::new();
        let mut visited = IdSet::default();
        let mut stack: Vec<(HirId, usize)> = vec![(entry, 0)];
        visited.insert(entry);
        while let Some((b, next)) = stack.last_mut() {
            let succ = successors.get(b).map(|s| s.as_slice()).unwrap_or(&[]);
            if *next < succ.len() {
                let s = succ[*next];
                *next += 1;
                if visited.insert(s) {
                    stack.push((s, 0));
                }
            } else {
                order.push(*b);
                stack.pop();
            }
        }
        order.reverse();
        let index: crate::hir::IdHashMap<HirId, usize> =
            order.iter().enumerate().map(|(i, b)| (*b, i)).collect();
        let preds: Vec<Vec<usize>> = order
            .iter()
            .map(|b| {
                function.blocks[b]
                    .predecessors
                    .iter()
                    .filter_map(|p| index.get(p).copied())
                    .collect()
            })
            .collect();
        let mut idom = vec![usize::MAX; order.len()];
        idom[0] = 0;
        let intersect = |idom: &[usize], mut a: usize, mut b: usize| {
            while a != b {
                while a > b {
                    a = idom[a];
                }
                while b > a {
                    b = idom[b];
                }
            }
            a
        };
        let mut changed = true;
        while changed {
            changed = false;
            for b in 1..order.len() {
                let mut new = usize::MAX;
                for &p in &preds[b] {
                    if idom[p] == usize::MAX {
                        continue;
                    }
                    new = if new == usize::MAX {
                        p
                    } else {
                        intersect(&idom, p, new)
                    };
                }
                if new != usize::MAX && idom[b] != new {
                    idom[b] = new;
                    changed = true;
                }
            }
        }
        Dominators {
            index,
            spans: tree_spans(&idom),
            all,
            identity: Default::default(),
        }
    }

    /// Whether `a` dominates `b`.
    pub fn dominates(&self, a: HirId, b: HirId) -> bool {
        let Some(&a) = self.index.get(&a) else {
            return false;
        };
        let Some(&b) = self.index.get(&b) else {
            // Unreachable: dominated by everything.
            return true;
        };
        spans_over(self.spans[a], self.spans[b])
    }

    /// The [`body_tag`] of `function`, whose tree this is, and the
    /// [`loop_ordinal_of`] `header` in it.
    fn site_of(&self, function: &HirFunction, header: HirId) -> (u16, Option<u64>) {
        let (tag, headers) = self
            .identity
            .get_or_init(|| (body_tag(function), find_loop_headers(function)));
        let ordinal = headers.iter().position(|h| *h == header);
        (*tag, ordinal.map(|i| i as u64))
    }

    /// Every block `header` dominates, itself included.
    pub fn dominated_by(&self, header: HirId) -> IdSet {
        self.all
            .iter()
            .copied()
            .filter(|b| self.dominates(header, *b))
            .collect()
    }
}

/// Symbol the dispatch path calls once per transfer when tracing is on.
pub const OSR_TRANSFER_SYMBOL: &str = "__zyntax_osr_transfer";

/// Counts transfers per site. Generated code calls this from the dispatch
/// path, which runs exactly when a frame moves into a helper — the one
/// place a transfer can be observed from outside a test.
#[unsafe(no_mangle)]
pub extern "C" fn osr_transfer(site: u64, helper: u64) {
    static COUNTS: OnceLock<RwLock<HashMap<u64, u64>>> = OnceLock::new();
    let counts = COUNTS.get_or_init(|| RwLock::new(HashMap::new()));
    let mut guard = counts.write().unwrap();
    let n = guard.entry(site).or_insert(0);
    *n += 1;
    if *n == 1 {
        let tier = if is_llvm_helper(helper as usize) {
            "llvm"
        } else {
            "cranelift"
        };
        eprintln!("[osr] FIRST TRANSFER at site 0x{site:x} -> {helper:#x} ({tier})");
    }
}

fn llvm_helpers() -> &'static RwLock<std::collections::HashSet<usize>> {
    static H: OnceLock<RwLock<std::collections::HashSet<usize>>> = OnceLock::new();
    H.get_or_init(|| RwLock::new(std::collections::HashSet::new()))
}

/// Record that `addr` is a helper the LLVM tier produced.
///
/// A transfer only reports which tier it landed in if the address can be
/// attributed, and the address is all the dispatch path has.
pub fn note_llvm_helper(addr: usize) {
    llvm_helpers().write().unwrap().insert(addr);
}

/// Whether `addr` was published by the LLVM tier.
pub fn is_llvm_helper(addr: usize) -> bool {
    llvm_helpers().read().unwrap().contains(&addr)
}

// ─────────────────────────────────────────────────────────────────────────────
// Lazy compilation
// ─────────────────────────────────────────────────────────────────────────────

/// Symbol the stub standing in for a function not yet compiled calls:
/// `(bead_id) -> entry`. The stub then calls the entry with its own
/// arguments.
pub const LAZY_COMPILE_SYMBOL: &str = "__zyntax_lazy_compile";

/// The body every tier of the function behind `bead_id` runs, or
/// `None` when the function is not one left for its call: the
/// interpreter then runs the module's.
pub fn lazy_optimized_body(bead_id: u64) -> Option<Arc<HirFunction>> {
    callback_of(bead_id, |c| c.lazy_optimizer.clone()).and_then(|f| f(bead_id))
}

/// The entry each bead's stub calls once its function is compiled,
/// read without a lock: a stub whose address something kept (a
/// function value made before the compile, a code pointer stored in a
/// global) is called for the life of the program.
const PUBLISHED_ENTRIES: usize = 1 << 16;
static PUBLISHED: [AtomicUsize; PUBLISHED_ENTRIES] =
    [const { AtomicUsize::new(0) }; PUBLISHED_ENTRIES];

/// The published entry of `bead_id`, or 0 when none is, or the id is
/// past the table (then the runtime's table answers).
pub fn published_entry(bead_id: u64) -> usize {
    match PUBLISHED.get(bead_id as usize) {
        Some(slot) => slot.load(Ordering::Acquire),
        None => 0,
    }
}

/// Where `bead_id`'s published entry is kept, for a stub to read it
/// itself; `None` past the table.
pub fn published_entry_slot(bead_id: u64) -> Option<usize> {
    PUBLISHED
        .get(bead_id as usize)
        .map(|slot| slot as *const AtomicUsize as usize)
}

/// Record `entry` as what `bead_id`'s stub calls from now on.
pub fn set_published_entry(bead_id: u64, entry: usize) {
    if let Some(slot) = PUBLISHED.get(bead_id as usize) {
        slot.store(entry, Ordering::Release);
    }
}

/// Called by a stub on the first call of the function it stands for.
/// The runtime compiles the function and publishes its entry; the stub
/// calls what comes back. With no compiler to ask, its runtime gone or
/// none installed, the process cannot continue, since the stub has
/// nothing to call.
///
/// # Safety
/// Called from generated code with C ABI.
#[unsafe(no_mangle)]
pub extern "C" fn lazy_compile(bead_id: u64) -> *const u8 {
    let entry = try_lazy_compile(bead_id);
    if entry.is_null() {
        let why = if !bead_registry().read().unwrap().contains_key(&bead_id) {
            "was called after its runtime stopped"
        } else if callback_of(bead_id, |c| c.lazy_compiler.clone()).is_none() {
            "was called before the runtime could compile it"
        } else {
            "could not be compiled"
        };
        eprintln!("a function compiled on first call {why} (bead {bead_id})");
        std::process::abort();
    }
    entry
}

/// Symbol a stub calls before its function has code, to run the call
/// in the interpreter rather than wait for a compile.
pub const LAZY_INTERPRET_SYMBOL: &str = "__zyntax_lazy_interpret";

/// The stack an interpreted call from native code needs left on the
/// thread's own stack. A call on a fiber's stack waits for a compile.
const LAZY_INTERPRET_STACK: usize = 1 << 20;

/// Called by a stub before its function has code: runs the call in an
/// interpreter while the function's compile is asked of the workers.
/// Returns 1 when it ran, with the result in `out`; 0 when the stub is
/// to compile and call the code instead: there is code now, there is no
/// interpreter, or the stack is not the thread's own with room.
///
/// # Safety
/// Called from generated code with C ABI: `words` holds `count` words
/// and `out` has room for one.
#[unsafe(no_mangle)]
pub extern "C" fn lazy_interpret(bead_id: u64, words: *const u64, count: u64, out: *mut u8) -> u64 {
    if published_entry(bead_id) != 0 {
        return 0;
    }
    if !crate::collector::stack_room().is_some_and(|room| room >= LAZY_INTERPRET_STACK) {
        note_lazy_declined(bead_id, "not on the thread's own stack with room");
        return 0;
    }
    let Some(interpret) = callback_of(bead_id, |c| c.lazy_interpreter.clone()) else {
        note_lazy_declined(bead_id, "no interpreter serves native calls");
        return 0;
    };
    // SAFETY: the stub passes its own argument words and their count.
    let words = unsafe { std::slice::from_raw_parts(words, count as usize) };
    let ran = interpret(bead_id, words, out);
    // `ZYNTAX_TRACE_LAZY=1` names each bead the first time a call of it
    // from native code ran interpreted.
    if ran && std::env::var_os("ZYNTAX_TRACE_LAZY").is_some() {
        static SEEN: OnceLock<std::sync::Mutex<std::collections::HashSet<u64>>> = OnceLock::new();
        if SEEN
            .get_or_init(Default::default)
            .lock()
            .unwrap()
            .insert(bead_id)
        {
            eprintln!("[lazy] interpreted a call of bead {bead_id} from native code");
        }
    }
    ran as u64
}

/// `ZYNTAX_TRACE_LAZY=1` says, once per bead, why a call of it from
/// native code waits for its compile instead of running interpreted.
pub fn note_lazy_declined(bead_id: u64, why: &str) {
    if std::env::var_os("ZYNTAX_TRACE_LAZY").is_none() {
        return;
    }
    static SEEN: OnceLock<std::sync::Mutex<std::collections::HashSet<u64>>> = OnceLock::new();
    if SEEN
        .get_or_init(Default::default)
        .lock()
        .unwrap()
        .insert(bead_id)
    {
        eprintln!("[lazy] a call of bead {bead_id} from native code waits for its compile: {why}");
    }
}

/// The entry of the function behind `bead_id`, compiled now if it is not
/// yet, or waited for if a compile of it is under way; null when there
/// is no compiler or the function does not compile, for a caller that
/// can run it some other way.
pub fn try_lazy_compile(bead_id: u64) -> *const u8 {
    let entry = published_entry(bead_id);
    if entry != 0 {
        return entry as *const u8;
    }
    let compiler = {
        let registry = bead_registry().read().unwrap();
        let Some(registered) = registry.get(&bead_id) else {
            return std::ptr::null();
        };
        // What a bead past the published table is answered from.
        if let Some(entry) = registered.bead.compiled() {
            return entry as *const u8;
        }
        registered
            .owner
            .as_ref()
            .and_then(|owner| owner.callbacks.read().unwrap().lazy_compiler.clone())
    };
    compiler.map_or(std::ptr::null(), |f| f(bead_id))
}

// ─────────────────────────────────────────────────────────────────────────────
// Promotion requests
// ─────────────────────────────────────────────────────────────────────────────

/// Symbol a compiled function calls once its loop has stayed hot.
pub const OSR_REQUEST_SYMBOL: &str = "__zyntax_osr_request";

/// The same request made from inside a loop, through the function
/// `cranelift_backend::preserving_request` compiles: called with
/// Cranelift's `preserve_all` convention, it clobbers no register, so the
/// loop's values stay in registers rather than living on the stack for
/// the one threshold visit's sake.
pub const OSR_REQUEST_PRESERVING_SYMBOL: &str = "__zyntax_osr_request_preserving";

/// The site a request carries when the frame is at no header: one made
/// at a function's entry, once it has been called often enough. Not a
/// site key: a key's live-in count stays below `u16::MAX`.
pub const NO_SITE: u64 = u64::MAX;

/// Where a request comes from: a frame running compiled code, or one
/// the interpreter is still running.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Requester {
    /// A compiled frame, from the back-edge it has revisited past the
    /// threshold: the site it will leave through.
    Compiled { site: u64 },
    /// An interpreted frame, at the loop header whose OSR site this is.
    /// The site names the body the frame runs (its tag): the resume
    /// points it can leave through are that body's, and the one at this
    /// header is the one it waits at.
    Interpreted { site: u64 },
    /// A compiled frame at a header of a bead whose compile was already
    /// asked for, with no resume point at this site: it wants one there.
    Resume { site: u64 },
}

impl Requester {
    /// The site the requesting frame is at.
    pub fn site(self) -> u64 {
        match self {
            Requester::Compiled { site }
            | Requester::Interpreted { site }
            | Requester::Resume { site } => site,
        }
    }
}

/// Requests already made, so a function called repeatedly does not queue
/// the same compile over and over: from compiled code one per bead from
/// its loops and one from its entry count, and one per site from the
/// interpreter, whose frame asks from each header it warms at and leaves
/// through whichever resume point comes.
fn requested() -> &'static RwLock<std::collections::HashSet<(u64, u64)>> {
    static S: OnceLock<RwLock<std::collections::HashSet<(u64, u64)>>> = OnceLock::new();
    S.get_or_init(|| RwLock::new(std::collections::HashSet::new()))
}

impl Requester {
    /// What a request from here is deduplicated on.
    fn key(self, bead_id: u64) -> (u64, u64) {
        match self {
            Requester::Compiled { site: NO_SITE } => (bead_id, NO_SITE),
            Requester::Compiled { .. } | Requester::Resume { .. } => (bead_id, 0),
            Requester::Interpreted { site } => (bead_id, site),
        }
    }
}

/// Sites frames asked for a resume point at, by bead, and whether a
/// compiled frame asked: one from the back-edge it has revisited past
/// the threshold, an interpreted frame from the header it waits at. The
/// optimizing tier makes its resume points where one of these is.
fn asked_sites() -> &'static RwLock<HashMap<u64, HashMap<u64, bool>>> {
    static S: OnceLock<RwLock<HashMap<u64, HashMap<u64, bool>>>> = OnceLock::new();
    S.get_or_init(|| RwLock::new(HashMap::new()))
}

/// Beads whose baseline compile is followed by a promotion request at
/// each of their statically hot loops, so those loops need no back-edge
/// counter to ask.
fn statically_promoted() -> &'static RwLock<std::collections::HashSet<u64>> {
    static S: OnceLock<RwLock<std::collections::HashSet<u64>>> = OnceLock::new();
    S.get_or_init(|| RwLock::new(std::collections::HashSet::new()))
}

/// Records that `bead_id`'s promotion is requested when its baseline
/// compile is published, whatever its loops count.
pub fn mark_promoted_statically(bead_id: u64) {
    statically_promoted().write().unwrap().insert(bead_id);
}

/// Whether [`mark_promoted_statically`] was called for `bead_id`.
pub fn is_promoted_statically(bead_id: u64) -> bool {
    statically_promoted().read().unwrap().contains(&bead_id)
}

/// Record that a frame of `bead_id` asked for a resume point at `site`.
pub fn note_site_asked(bead_id: u64, site: u64, compiled: bool) {
    *asked_sites()
        .write()
        .unwrap()
        .entry(bead_id)
        .or_default()
        .entry(site)
        .or_default() |= compiled;
}

/// The sites of `bead_id` a frame could still take a resume point at:
/// those compiled frames asked at, and those interpreted frames asked
/// at while one of them still waits.
pub fn sites_asked(bead_id: u64) -> std::collections::HashSet<u64> {
    let waiting = frame_waiting(bead_id);
    asked_sites()
        .read()
        .unwrap()
        .get(&bead_id)
        .map(|sites| {
            sites
                .iter()
                .filter(|(_, compiled)| **compiled || waiting)
                .map(|(site, _)| *site)
                .collect()
        })
        .unwrap_or_default()
}

/// Sites of `bead_id` whose resume point at this site was asked for
/// after the bead's compile, once each.
fn late_sites() -> &'static RwLock<std::collections::HashSet<(u64, u64)>> {
    static S: OnceLock<RwLock<std::collections::HashSet<(u64, u64)>>> = OnceLock::new();
    S.get_or_init(|| RwLock::new(std::collections::HashSet::new()))
}

/// The loop header an outlined region's entry leads to: the header the
/// frame the region was made for resumes at. `None` for a function
/// whose entry does not lead straight to a loop.
pub fn region_entry_header(function: &HirFunction) -> Option<HirId> {
    let headers: std::collections::HashSet<HirId> =
        find_loop_headers(function).into_iter().collect();
    let mut block = function.entry_block;
    let mut seen = std::collections::HashSet::new();
    loop {
        if headers.contains(&block) {
            return Some(block);
        }
        if !seen.insert(block) {
            return None;
        }
        match &function.blocks.get(&block)?.terminator {
            HirTerminator::Branch { target } => block = *target,
            _ => return None,
        }
    }
}

/// Whether the blocks from `function`'s entry to `header` only compute
/// values: a re-entry through the entry runs them a second time for a
/// frame that already ran them, which is the same only when they call,
/// allocate and write nothing.
fn entry_path_is_pure(function: &HirFunction, header: HirId) -> bool {
    use crate::hir::HirInstruction as I;
    let mut block = function.entry_block;
    let mut seen = std::collections::HashSet::new();
    while block != header {
        if !seen.insert(block) {
            return false;
        }
        let Some(b) = function.blocks.get(&block) else {
            return false;
        };
        let pure = b.instructions.iter().all(|inst| {
            matches!(
                inst,
                I::Binary { .. }
                    | I::Unary { .. }
                    | I::Load {
                        volatile: false,
                        ..
                    }
                    | I::GetElementPtr { .. }
                    | I::Cast { .. }
                    | I::Select { .. }
                    | I::ExtractValue { .. }
                    | I::InsertValue { .. }
                    | I::GetUnionDiscriminant { .. }
                    | I::ExtractUnionValue { .. }
                    | I::VectorSplat { .. }
                    | I::VectorExtractLane { .. }
                    | I::VectorInsertLane { .. }
                    | I::VectorHorizontalReduce { .. }
                    | I::VectorLoad { .. }
                    | I::VectorUnaryOp { .. }
                    | I::VectorMinMax { .. }
                    | I::VectorDot { .. }
            )
        });
        if !pure {
            return false;
        }
        match &b.terminator {
            HirTerminator::Branch { target } => block = *target,
            _ => return false,
        }
    }
    true
}

/// Where each parameter of an outlined region sits in the frame a
/// probe at the region's entry header hands over: the slot of the
/// live-in it is, or of the header phi it seeds, `None` for a parameter
/// nothing reads. A resume point at that header can then re-enter the
/// region through its entry with the frame's values as arguments
/// instead of carrying a copy of the region. `None` when it cannot: the
/// header is not the entry's, a live-in is repaired at it, or a
/// parameter is read on the way to the header (a hoisted computation),
/// where the frame carries the result but not the input, or a block on
/// the way does more than compute values (see [`entry_path_is_pure`]).
pub fn region_params_in_frame(
    function: &HirFunction,
    layout: &OsrLayout,
) -> Option<Vec<Option<usize>>> {
    if !function.attributes.osr_region
        || !layout.repairs.is_empty()
        || layout.destination.is_some()
        || region_entry_header(function) != Some(layout.header)
        || !entry_path_is_pure(function, layout.header)
    {
        return None;
    }
    let slot_of: crate::hir::IdHashMap<HirId, usize> = layout
        .live_ins
        .iter()
        .enumerate()
        .map(|(i, id)| (*id, i))
        .collect();
    let in_region: IdSet = reachable_from(function, layout.header)
        .into_iter()
        .collect();
    // Params seeding a header phi through the entry edge take that
    // phi's slot: the phi's value at the transfer is the state the
    // region resumes from.
    let mut seed_slot: crate::hir::IdHashMap<HirId, usize> = Default::default();
    for phi in &function.blocks.get(&layout.header)?.phis {
        let Some(&slot) = slot_of.get(&phi.result) else {
            continue;
        };
        if slot >= layout.phi_count {
            continue;
        }
        for (value, pred) in &phi.incoming {
            if !in_region.contains(pred) {
                seed_slot.insert(*value, slot);
            }
        }
    }
    // Everything read other than through an entry edge into a header phi.
    let mut read: IdSet = IdSet::default();
    for (block_id, block) in &function.blocks {
        for inst in &block.instructions {
            inst.for_each_operand(|u| {
                read.insert(u);
            });
        }
        read.extend(terminator_uses(&block.terminator));
        for phi in &block.phis {
            for (value, pred) in &phi.incoming {
                if *block_id != layout.header || in_region.contains(pred) {
                    read.insert(*value);
                }
            }
        }
    }
    function
        .signature
        .params
        .iter()
        .map(|param| {
            let id = param.id;
            match (slot_of.get(&id), seed_slot.get(&id)) {
                (Some(_), Some(_)) => None,
                (Some(&slot), None) => Some(Some(slot)),
                (None, Some(&slot)) if !read.contains(&id) => Some(Some(slot)),
                (None, Some(_)) => None,
                (None, None) if read.contains(&id) => None,
                (None, None) => Some(None),
            }
        })
        .collect()
}

/// The sites the optimizing tier makes resume points at when it
/// compiles `function` for `bead_id`: those frames asked at, and for an
/// outlined region the header its entry leads to, which the frame it
/// was outlined for is in. A resume point is the function from its
/// header on, optimised like the entry, so none is made where no frame
/// can take it.
pub fn wanted_resume_points(
    bead_id: u64,
    function: &HirFunction,
) -> std::collections::HashSet<u64> {
    let mut sites = sites_asked(bead_id);
    if function.attributes.osr_region {
        if let Some(site) = region_entry_header(function)
            .and_then(|header| osr_layout(function, header).ok())
            .map(|layout| layout.site_key())
        {
            sites.insert(site);
        }
    }
    sites
}

/// Called when a compiled frame has revisited a resumable loop enough
/// times to justify a background compile. Invocation counts alone cannot
/// promote a function that remains in one long-running call. `site` is
/// the header the frame is at, where its resume point goes.
///
/// # Safety
/// Called from generated code with C ABI.
#[unsafe(no_mangle)]
pub extern "C" fn osr_request_promotion(bead_id: u64, site: u64) {
    request(bead_id, Requester::Compiled { site });
}

/// The interpreter's request for the loop it is running: the same
/// compile, and resume points it can leave through as soon as they
/// exist, since it can enter no code mid-loop without one.
pub fn osr_request_promotion_interpreted(bead_id: u64, site: u64) {
    request(bead_id, Requester::Interpreted { site });
}

/// Whether a compile worker takes requests for `bead_id`.
pub fn compile_worker_present(bead_id: u64) -> bool {
    bead_registry()
        .read()
        .unwrap()
        .get(&bead_id)
        .and_then(|registered| registered.owner.as_ref())
        .is_some_and(|owner| owner.compile_workers.load(Ordering::Acquire))
}

/// Interpreted frames that asked for resume points and are still
/// running, by bead. A resume point is compiled for a bead only while
/// one of them could take it.
fn waiting_frames() -> &'static RwLock<HashMap<u64, u32>> {
    static W: OnceLock<RwLock<HashMap<u64, u32>>> = OnceLock::new();
    W.get_or_init(|| RwLock::new(HashMap::new()))
}

/// An interpreted frame of `bead_id` asks; it says so before the request.
pub fn frame_waits(bead_id: u64) {
    *waiting_frames()
        .write()
        .unwrap()
        .entry(bead_id)
        .or_insert(0) += 1;
}

/// The frame returned or left through a resume point.
pub fn frame_left(bead_id: u64) {
    let mut frames = waiting_frames().write().unwrap();
    if let Some(n) = frames.get_mut(&bead_id) {
        *n = n.saturating_sub(1);
        if *n == 0 {
            frames.remove(&bead_id);
        }
    }
}

/// Whether some interpreted frame of `bead_id` still waits for a resume
/// point.
pub fn frame_waiting(bead_id: u64) -> bool {
    waiting_frames()
        .read()
        .unwrap()
        .get(&bead_id)
        .is_some_and(|n| *n > 0)
}

/// Run the requester of `bead_id`'s runtime now, on this thread: what
/// a worker does with a request another thread queued. Returns whether
/// it was fulfilled.
pub fn run_promotion(bead_id: u64, from: Requester) -> bool {
    callback_of(bead_id, |c| c.promotion_requester.clone()).is_some_and(|f| f(bead_id, from))
}

fn request(bead_id: u64, from: Requester) {
    // A loop-only region is the only code its frame needs, so the tier
    // above makes no resume point for it.
    if from.site() != NO_SITE && !is_loop_site(from.site()) {
        note_site_asked(
            bead_id,
            from.site(),
            !matches!(from, Requester::Interpreted { .. }),
        );
    }
    let key = from.key(bead_id);
    let first = requested().write().unwrap().insert(key);
    let from = if first {
        from
    } else {
        // The bead's compile was asked for already. A compiled frame at
        // a header it has no resume point at still wants one there.
        match from {
            Requester::Compiled { site }
                if site != NO_SITE
                    && helper_for(bead_id, site).is_null()
                    && late_sites().write().unwrap().insert((bead_id, site)) =>
            {
                Requester::Resume { site }
            }
            _ => return,
        }
    };
    if osr_trace_enabled() {
        eprintln!("[osr] promotion requested for bead={bead_id} ({from:?})");
    }
    let submitted = run_promotion(bead_id, from);
    if !submitted && first {
        requested().write().unwrap().remove(&key);
    }
}
