//! # Tiered Compilation Backend (beadie-driven)
//!
//! Multi-tier JIT compilation with hot-function promotion. Uses
//! [`beadie::TieredAdapter`] under the hood — it owns the per-tier broker
//! threads, atomic code-pointer swap, generations, and (later) OSR / deopt
//! infrastructure.
//!
//! ## The ladder: interpreter, Cranelift, LLVM
//! - **Interpreter** (`hir_interp`): where every call starts. Not a
//!   rung of beadie's ladder; its tick callback ticks the bead as a
//!   native call would, and the baseline takes over once installed. A
//!   loop that stays interpreted asks for promotion itself, and gets the
//!   baseline's resume points to leave through at once.
//! - **Tier 0 (Baseline)**: Cranelift. Declarations, globals and stubs
//!   are emitted at module load; a body is compiled when its bead
//!   crosses `TieredConfig::baseline_threshold` calls, when a stub is
//!   called, or when an interpreted loop asks. Its loop headers carry
//!   probes, in the body and in its resume points alike, so a frame
//!   moves on once the tier above publishes.
//! - **Tier 1 (Optimized)**: LLVM, at the hot threshold or when a
//!   baseline loop has stayed hot. Beadie generation 1. A build without
//!   LLVM ends the ladder at the baseline; an explicit request still
//!   recompiles with Cranelift, which is what hot reload uses.
//!
//! The variants below are the JIT-tier ladder only; a function that has
//! not been baselined is in the interpreter, which `function_tier()`
//! reports as no tier.
//!
//! ## Public API
//! Mirrors the previous hand-rolled implementation 1:1 so embedders
//! (`zyntax_embed::TieredRuntime`) keep working without changes.
//!
//! ## Phase boundaries
//! Phase 1 (this file): swap implementation, keep behavior.
//! Phase 2/3 will add OSR; phase 4 will add deopt-on-speculation.
//! See `crates/compiler/BEADIE_INTEGRATION.md`.

use crate::hir::{IdHashMap as HashMap, IdHashSet as HashSet};
use std::ptr;
use std::sync::{
    Arc, Mutex, RwLock, Weak,
    atomic::{AtomicU64, AtomicUsize, Ordering},
};

use beadie::{Bead, HotnessPolicy, JitBackend, ThresholdPolicy, TieredAdapter, TieredBound};

use crate::beadie_adapter::{ZyntaxCraneliftBackend, ZyntaxFunctionDef};
use crate::bytecode::LazyModule;
use crate::cranelift_backend::CraneliftBackend;
use crate::hir::{HirFunction, HirId, HirModule};
use crate::host_heap::DropsInRegion;
use crate::osr::{self, RuntimeCallbacks};
use crate::profiling::{ProfileConfig, ProfileData};
use crate::{CompilerError, CompilerResult};

#[cfg(feature = "llvm-backend")]
use crate::beadie_adapter::ZyntaxLlvmBackend;
#[cfg(feature = "llvm-backend")]
use crate::llvm_jit_backend::LLVMJitBackend;

// ─────────────────────────────────────────────────────────────────────────────
// Public types (preserved from the legacy API)
// ─────────────────────────────────────────────────────────────────────────────

/// The compiled tiers a function climbs: every call starts in the
/// interpreter, moves to the Cranelift baseline, and from there to the
/// optimizing tier where the build has one.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum OptimizationTier {
    /// Cranelift: compiled quickly, with probes at its loop headers.
    Baseline,
    /// LLVM, when the build carries it; a Cranelift recompile otherwise,
    /// reached only by an explicit request.
    Optimized,
}

impl OptimizationTier {
    pub fn next_tier(&self) -> Option<OptimizationTier> {
        match self {
            OptimizationTier::Baseline => Some(OptimizationTier::Optimized),
            OptimizationTier::Optimized => None,
        }
    }

    fn index(self) -> usize {
        match self {
            OptimizationTier::Baseline => 0,
            OptimizationTier::Optimized => 1,
        }
    }

    fn from_index(idx: usize) -> Option<OptimizationTier> {
        match idx {
            0 => Some(OptimizationTier::Baseline),
            1 => Some(OptimizationTier::Optimized),
            _ => None,
        }
    }
}

/// Backend choice for tier 2 (hot code).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tier2Backend {
    Cranelift,
    #[cfg(feature = "llvm-backend")]
    LLVM,
}

/// The install hold a script front end sets on an LLVM build: a program
/// that ends within it never pays for an install it would not live to use.
pub const SCRIPT_LLVM_INSTALL_HOLD_MS: u64 = 45;

/// Configuration for tiered compilation.
#[derive(Debug, Clone)]
pub struct TieredConfig {
    pub profile_config: ProfileConfig,
    /// Kept for API compat — beadie always uses background broker threads,
    /// so disabling it has no effect now. Setting to `false` would have
    /// required removing the broker entirely; instead we honor it by simply
    /// never crossing the promotion threshold (the tier 1/2 thresholds are
    /// effectively `u32::MAX`).
    pub enable_background_optimization: bool,
    /// Kept for API compat; not used by beadie's broker (it polls a channel).
    pub optimization_check_interval_ms: u64,
    /// Kept for API compat; beadie runs one worker thread per tier.
    pub max_parallel_optimizations: usize,
    pub tier2_backend: Tier2Backend,
    pub verbosity: u8,
    /// Caller-supplied content hash for the in-process LLVM dylib
    /// cache. When `Some`, the LLVM backend keys its cached `.so`
    /// (loaded once via `dlopen`) on this string XOR a runtime-symbol
    /// address fingerprint, and subsequent installs of an identical
    /// module reuse the existing function pointers — the bench
    /// harness uses this to skip the 270-330 ms macOS dlopen on
    /// iteration 2+ of the same kernel. When `None`, caching is off
    /// and every install pays the full pipeline cost.
    pub llvm_cache_key: Option<String>,
    /// Milliseconds the LLVM backend must have existed before an install
    /// starts, so a program that ends sooner never compiles one; 0 starts
    /// installs at once. `ZYNTAX_LLVM_INSTALL_HOLD_MS` overrides it.
    pub llvm_install_hold_ms: u64,
    /// Emit on-stack-replacement probes at tier-0 loop back-edges.
    ///
    /// A function entered once that runs a long loop cannot be promoted by
    /// call count — it never returns to be re-dispatched. With this on, its
    /// back-edges pick up a tier-1 helper as soon as one is installed and
    /// the frame finishes in the faster tier, which is what a cold-start
    /// workload needs: a worker or serverless invocation is often a single
    /// long call, and warming up first is not an option.
    ///
    /// Compiled loops carry the probe only when a tier above can publish a helper for them
    /// (LLVM selected as the top tier); each probe is a load and a branch per iteration.
    pub enable_osr: bool,
    /// Route calls between compiled functions through reload cells so
    /// `reload_module` can replace a function under running code.
    pub enable_hot_reload: bool,
    /// Calls a function takes in the interpreter before its baseline is
    /// compiled. A loop that stays interpreted asks sooner, on its own.
    pub baseline_threshold: u32,
}

impl Default for TieredConfig {
    fn default() -> Self {
        Self {
            profile_config: ProfileConfig::default(),
            enable_background_optimization: true,
            optimization_check_interval_ms: 100,
            max_parallel_optimizations: 4,
            tier2_backend: Tier2Backend::Cranelift,
            verbosity: 0,
            llvm_cache_key: None,
            llvm_install_hold_ms: 0,
            // `ZYNTAX_DISABLE_OSR=1` keeps every function in the tier it
            // started in; safe, and what to try first when a hot loop
            // misbehaves.
            enable_osr: std::env::var_os("ZYNTAX_DISABLE_OSR").is_none(),
            enable_hot_reload: false,
            // `ZYNTAX_BASELINE_THRESHOLD=n` overrides the calls before the
            // baseline compiles; 1 compiles on the first call. Safe.
            baseline_threshold: std::env::var("ZYNTAX_BASELINE_THRESHOLD")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(20),
        }
    }
}

impl TieredConfig {
    pub fn development() -> Self {
        Self {
            profile_config: ProfileConfig::development(),
            enable_background_optimization: true,
            optimization_check_interval_ms: 50,
            max_parallel_optimizations: 2,
            tier2_backend: Tier2Backend::Cranelift,
            verbosity: 2,
            llvm_cache_key: None,
            llvm_install_hold_ms: 0,
            enable_osr: true,
            enable_hot_reload: false,
            baseline_threshold: 20,
        }
    }

    pub fn production() -> Self {
        Self {
            profile_config: ProfileConfig::production(),
            enable_background_optimization: true,
            optimization_check_interval_ms: 1000,
            max_parallel_optimizations: 8,
            tier2_backend: Tier2Backend::Cranelift,
            verbosity: 0,
            llvm_cache_key: None,
            llvm_install_hold_ms: 0,
            enable_osr: true,
            enable_hot_reload: false,
            baseline_threshold: 20,
        }
    }

    #[cfg(feature = "llvm-backend")]
    pub fn production_llvm() -> Self {
        Self {
            profile_config: ProfileConfig::production(),
            enable_background_optimization: true,
            optimization_check_interval_ms: 1000,
            max_parallel_optimizations: 8,
            tier2_backend: Tier2Backend::LLVM,
            verbosity: 0,
            llvm_cache_key: None,
            llvm_install_hold_ms: 0,
            enable_osr: true,
            enable_hot_reload: false,
            baseline_threshold: 20,
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Internals
// ─────────────────────────────────────────────────────────────────────────────

/// A module kept for as long as its code is installed.
struct Loaded {
    module: Arc<HirModule>,
    /// The bodies of a joined module whose functions `module` holds as
    /// shells; see [`TieredBackend::keep_bodies_encoded`].
    bodies: Option<Arc<LazyModule>>,
}

impl Loaded {
    /// The module with every body in it.
    fn whole(&self) -> Arc<HirModule> {
        let Some(bodies) = &self.bodies else {
            return Arc::clone(&self.module);
        };
        let mut module = self.module.without_functions();
        for (id, shell) in &self.module.functions {
            let function = bodies.function(*id).unwrap_or_else(|| shell.clone());
            module.functions.insert(*id, function);
        }
        Arc::new(module)
    }
}

/// Per-function state held alongside its beadie bound bead.
struct FunctionEntry {
    bound: TieredBound,
    /// Statistics counter registered once with [`ProfileData`].
    profile_counter: Arc<AtomicU64>,
    /// Calls seen by the sampler, including those it skips.
    profile_calls: AtomicU64,
    /// The body a reload swapped in, when one has; otherwise the body is
    /// the module's, read through [`Self::body`] when a promotion needs
    /// it, so registering a module copies no function.
    function: Option<Arc<HirFunction>>,
    /// Shared module context needed to recompile effectful functions. A
    /// per-function promotion cannot resolve effects, handlers, globals, or
    /// callees from the function body alone.
    module: Arc<HirModule>,
    /// Encoded snapshot body retained until the interpreter or a JIT tier
    /// first asks for it. The module contains only its signature shell.
    body_source: Option<Arc<LazyModule>>,
    /// OSR registry id for this function. Embedded as a constant in
    /// tier-0 probe call sites so JIT'd code can find the bead.
    bead_id: u64,
}

fn record_profile_sample(counter: &AtomicU64, calls: &AtomicU64, sample_rate: u64) {
    let call = calls.fetch_add(1, Ordering::Relaxed);
    if sample_rate != 0 && call.is_multiple_of(sample_rate) {
        counter.fetch_add(1, Ordering::Relaxed);
    }
}

/// A function's optimised body; see [`OptimizedBodies`].
#[derive(Default)]
struct Body {
    made: std::sync::OnceLock<Arc<HirFunction>>,
    /// Held by the thread that makes the body, and taken through
    /// [`crate::host_heap::lock`]: the one that makes it can wait for a
    /// collection.
    making: Mutex<()>,
}

type BodyCell = Arc<Body>;

impl Body {
    fn get(&self) -> Option<&Arc<HirFunction>> {
        self.made.get()
    }
}

/// Each lazy function's optimised body, beside the lowered one its
/// module holds. A cell is filled at most once per load or reload, by
/// the first caller to reach it while any other waits, and every compile
/// of the function at any tier reads its HIR from its cell or from the
/// body a reload swapped in. A cell is replaced whole, by a reload or to
/// let its body go, and never refilled in place.
#[derive(Default)]
struct OptimizedBodies(RwLock<HashMap<HirId, BodyCell>>);

impl OptimizedBodies {
    fn cell(&self, id: HirId) -> Option<BodyCell> {
        self.0.read().unwrap().get(&id).cloned()
    }

    /// The body in `id`'s cell, if it is filled.
    fn get(&self, id: HirId) -> Option<Arc<HirFunction>> {
        self.0.read().unwrap().get(&id)?.get().cloned()
    }

    /// An empty cell for each of `ids` that has none; a cell already
    /// there is kept, filled or not.
    fn add(&self, ids: impl IntoIterator<Item = HirId>) {
        let mut cells = self.0.write().unwrap();
        for id in ids {
            cells.entry(id).or_default();
        }
    }

    /// `cell` in place of `id`'s, handing back the one it replaced.
    fn replace(&self, id: HirId, cell: BodyCell) -> Option<BodyCell> {
        self.0.write().unwrap().insert(id, cell)
    }

    /// Put back what [`Self::replace`] handed back.
    fn restore(&self, id: HirId, cell: Option<BodyCell>) {
        let mut cells = self.0.write().unwrap();
        match cell {
            Some(cell) => cells.insert(id, cell),
            None => cells.remove(&id),
        };
    }

    fn filled(body: Arc<HirFunction>) -> BodyCell {
        Arc::new(Body {
            made: body.into(),
            making: Mutex::new(()),
        })
    }
}

/// The HIR every tier compiles of `func_id`: the body a reload swapped
/// in, else its optimised body, made now if a lazy function has none
/// yet, else the module's, which an eager function was optimised in at
/// load.
fn tier_body(
    func_id: HirId,
    bead_id: u64,
    swapped: Option<&Arc<HirFunction>>,
    bodies: &OptimizedBodies,
    lazy: bool,
    module: &HirModule,
    source: Option<&Arc<LazyModule>>,
) -> Option<Arc<HirFunction>> {
    if let Some(f) = swapped {
        return Some(Arc::clone(f));
    }
    if let Some(f) = bodies.get(func_id) {
        return Some(f);
    }
    if lazy && let Some(f) = osr::lazy_optimized_body(bead_id) {
        return Some(f);
    }
    source
        .and_then(|source| source.function(func_id))
        .or_else(|| module.functions.get(&func_id).cloned())
        .map(Arc::new)
}

impl OptimizedBodies {
    /// An empty cell in place of `id`'s, if that cell still holds `body`:
    /// a cell a reload filled since keeps the reload's body. The next
    /// request for the body makes it again, once, in the new cell.
    fn release(&self, id: HirId, body: &Arc<HirFunction>) -> bool {
        let mut cells = self.0.write().unwrap();
        let holds = cells
            .get(&id)
            .and_then(|cell| cell.get())
            .is_some_and(|held| Arc::ptr_eq(held, body));
        if holds {
            cells.insert(id, BodyCell::default());
        }
        holds
    }
}

/// Whether the optimised body of a function is kept once every tier
/// that compiles it has: a body small enough to be inlined is what a
/// caller optimised later inlines.
fn kept_for_inlining(body: &HirFunction) -> bool {
    crate::inline::may_inline(body)
}

/// A body at least this many instructions long whose first interpreted
/// frame returns before the function has native code is let go then:
/// such a body is mostly run once, and costs more kept than made again.
const RUN_ONCE_INSTRUCTIONS: usize = 512;

/// A function at least this many instructions long as lowered has the
/// resume point of its first hot loop made ahead of its first call. A
/// smaller one compiles whole about as soon as the loop could, and the two
/// compiles would only wait on each other.
const EARLY_RESUME_INSTRUCTIONS: usize = 128;

/// What the interpreter was given of one lazy function.
#[derive(Default)]
struct FrameBodies {
    /// The body made for the interpreter's first runs, while it is kept:
    /// until the function has native code, or, for a large body, until
    /// its first frame returns. A frame running it holds it besides.
    interp: Option<Arc<HirFunction>>,
    /// The body `interp` held last, while anyone holds it.
    interp_weak: std::sync::Weak<HirFunction>,
    /// The tier body last handed to the interpreter, while a frame
    /// running it holds it.
    tier_weak: std::sync::Weak<HirFunction>,
    /// An interp body was made; one made after it was let go is kept
    /// until the function has native code.
    made: bool,
    remade: bool,
}

impl FrameBodies {
    /// The interp body, while anyone holds it.
    fn interp(&self) -> Option<Arc<HirFunction>> {
        self.interp.clone().or_else(|| self.interp_weak.upgrade())
    }
}

/// The interp bodies of the lazy functions, by function id.
type InterpBodies = Mutex<HashMap<HirId, FrameBodies>>;

/// The interp body of `func_id`: the one held, else one made now.
#[allow(clippy::type_complexity)]
fn interp_body(
    bodies: &InterpBodies,
    func_id: HirId,
    bead_id: u64,
    make: Option<&Arc<dyn Fn(u64) -> Option<Arc<HirFunction>> + Send + Sync>>,
) -> Option<Arc<HirFunction>> {
    if let Some(body) = bodies
        .lock()
        .unwrap()
        .get(&func_id)
        .and_then(FrameBodies::interp)
    {
        return Some(body);
    }
    let body = make?(bead_id)?;
    let mut bodies = bodies.lock().unwrap();
    let entry = bodies.entry(func_id).or_default();
    if let Some(body) = entry.interp() {
        return Some(body);
    }
    entry.remade |= entry.made;
    entry.made = true;
    entry.interp_weak = Arc::downgrade(&body);
    entry.interp = Some(Arc::clone(&body));
    Some(body)
}

/// Let `func_id`'s interp body go; a frame running it keeps it alive
/// for as long as it runs.
fn release_interp_body(bodies: &InterpBodies, func_id: HirId) {
    if let Some(entry) = bodies.lock().unwrap().get_mut(&func_id) {
        entry.interp = None;
    }
}

fn instruction_count(f: &HirFunction) -> usize {
    f.blocks.values().map(|b| b.instructions.len()).sum()
}

/// A module the program's lazy functions are optimised in, one at a
/// time: the module's declarations and extern functions, and of its
/// defined functions those an optimised body reaches through direct
/// calls, each copied in when first reached. Every function in it has
/// its direct callees in it too, which is all any pass reads of a
/// function other than the one it optimises; what the passes know of
/// the module as a whole comes from [`Facts`].
struct Scratch {
    module: HirModule,
    /// The functions of `module` through the pipeline in it.
    done: HashSet<HirId>,
}

impl Scratch {
    fn new(module: &HirModule) -> Self {
        #[cfg(feature = "allocation-audit")]
        let _allocations =
            crate::allocation_audit::Scope::enter(crate::allocation_audit::Phase::Scratch);
        let started = web_time::Instant::now();
        let externs = module
            .functions
            .iter()
            .filter(|(_, f)| f.is_external)
            .map(|(id, f)| {
                let mut f = f.clone();
                f.attributes.optimized = true;
                f.attributes.deferred = true;
                (*id, f)
            })
            .collect();
        let scratch = HirModule {
            id: module.id,
            name: module.name,
            functions: externs,
            globals: module.globals.clone(),
            types: module.types.clone(),
            imports: module.imports.clone(),
            exports: module.exports.clone(),
            initializers: Vec::new(),
            version: module.version,
            dependencies: module.dependencies.clone(),
            effects: module.effects.clone(),
            handlers: module.handlers.clone(),
            automatic_release: module.automatic_release,
            exact_struct_types: module.exact_struct_types.clone(),
            object_struct_types: module.object_struct_types.clone(),
        };
        if std::env::var_os("ZYNTAX_TRACE_LAZY").is_some() {
            eprintln!(
                "[lazy] scratch module made in {:.2} ms on {}",
                started.elapsed().as_secs_f64() * 1e3,
                std::thread::current().name().unwrap_or("?")
            );
        }
        Self {
            module: scratch,
            done: HashSet::default(),
        }
    }

    /// Copy in `roots` and every function they reach through direct
    /// calls that is not in yet, each marked through the pipeline and
    /// deferred, so a pass that walks the module touches the one being
    /// optimised alone. A program function whose cell is filled goes in
    /// as its cell holds it, so a body optimised later inlines it as
    /// every tier runs it; one that arrived optimised stays as it
    /// arrived, box readers and all, as the release pass reads it. A
    /// function other than a root whose body a linked library holds
    /// encoded goes in as its shell, whose recorded facts are what the
    /// passes read of it, and what it calls is not followed: the
    /// pipeline decodes the body once one it optimises calls it (see
    /// [`crate::OptCache::with_encoded_bodies`]).
    fn reach(
        &mut self,
        roots: impl IntoIterator<Item = HirId>,
        module: &HirModule,
        sources: &HashMap<HirId, Arc<LazyModule>>,
        bodies: &OptimizedBodies,
        program: &HashSet<HirId>,
    ) {
        let roots: Vec<HirId> = roots.into_iter().collect();
        let mut work = roots.clone();
        #[cfg(feature = "allocation-audit")]
        let _allocations =
            crate::allocation_audit::Scope::enter(crate::allocation_audit::Phase::Scratch);
        while let Some(id) = work.pop() {
            if self.module.functions.contains_key(&id) {
                continue;
            }
            if !roots.contains(&id)
                && let Some(shell) = sources
                    .get(&id)
                    .and_then(|source| source.signature(id))
                    .filter(|f| f.blocks.is_empty())
            {
                let mut shell = shell.clone();
                shell.attributes.optimized = true;
                shell.attributes.deferred = true;
                self.module.functions.insert(id, shell);
                continue;
            }
            let optimized = program.contains(&id).then(|| bodies.get(id)).flatten();
            let mut f = match optimized {
                Some(body) => {
                    self.done.insert(id);
                    (*body).clone()
                }
                None => {
                    let lowered = sources
                        .get(&id)
                        .and_then(|source| source.function(id))
                        .or_else(|| module.functions.get(&id).cloned());
                    let Some(lowered) = lowered else {
                        continue;
                    };
                    lowered
                }
            };
            f.attributes.optimized = true;
            f.attributes.deferred = true;
            work.extend(f.direct_call_targets());
            self.module.functions.insert(id, f);
        }
    }
}

/// The scratch modules of one lazy compiler, and the optimisations under
/// way in them. They are let go once none is under way and no compile
/// is waiting, and made again as asked.
#[derive(Default)]
struct Scratches {
    slots: Mutex<HashMap<usize, Vec<Scratch>>>,
    pending: std::sync::atomic::AtomicUsize,
}

/// Free bytes in glibc's arenas below which a trim is not worth its cost:
/// it visits every arena under its lock and releases page by page, which
/// stalls the thread that allocates meanwhile, and what it returns is a
/// few pages of a process this small.
const TRIM_MIN_FREE: usize = 16 << 20;

/// Return wholly unused glibc heap pages once the arenas hold
/// [`TRIM_MIN_FREE`] bytes of them, after a burst of compiles or
/// optimisations has dropped its temporaries.
#[cfg(all(target_os = "linux", target_env = "gnu"))]
pub fn release_unused_pages() {
    #[repr(C)]
    struct Mallinfo2 {
        arena: usize,
        ordblks: usize,
        smblks: usize,
        hblks: usize,
        hblkhd: usize,
        usmblks: usize,
        fsmblks: usize,
        uordblks: usize,
        fordblks: usize,
        keepcost: usize,
    }
    unsafe extern "C" {
        fn malloc_trim(pad: usize) -> i32;
        fn dlsym(
            handle: *mut std::ffi::c_void,
            name: *const std::ffi::c_char,
        ) -> *mut std::ffi::c_void;
    }
    // `mallinfo2` came with glibc 2.33; an older one trims as it always did.
    static INFO: std::sync::OnceLock<Option<unsafe extern "C" fn() -> Mallinfo2>> =
        std::sync::OnceLock::new();
    let info = *INFO.get_or_init(|| {
        // SAFETY: a null handle is RTLD_DEFAULT on Linux; the name is
        // NUL-terminated; the symbol, when found, has this signature.
        let found = unsafe { dlsym(std::ptr::null_mut(), c"mallinfo2".as_ptr()) };
        (!found.is_null()).then(|| unsafe { std::mem::transmute(found) })
    });
    if let Some(info) = info {
        // SAFETY: `mallinfo2` takes no arguments and reads the arenas.
        if unsafe { info() }.fordblks < TRIM_MIN_FREE {
            return;
        }
    }
    // SAFETY: `malloc_trim` takes no pointers and preserves every live
    // allocation; it only releases wholly unused pages from glibc arenas.
    unsafe {
        malloc_trim(0);
    }
}

#[cfg(not(all(target_os = "linux", target_env = "gnu")))]
pub fn release_unused_pages() {}

fn release_unused_scratch_pages() {
    release_unused_pages();
}

impl Scratches {
    /// Note an optimisation about to use a scratch, until the returned
    /// guard drops; `quiet` answers whether no compile is waiting.
    fn enter<'a>(&'a self, quiet: &'a (dyn Fn() -> bool + Send + Sync)) -> ScratchUse<'a> {
        self.pending
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        ScratchUse {
            scratches: self,
            quiet,
        }
    }

    /// Take a reusable scratch without retaining the pool lock while it is
    /// populated and optimized.
    fn take(&self, module: &Arc<HirModule>) -> (usize, Scratch) {
        let key = Arc::as_ptr(module) as usize;
        let scratch = self
            .slots
            .lock()
            .unwrap()
            .entry(key)
            .or_default()
            .pop()
            .unwrap_or_else(|| Scratch::new(module));
        (key, scratch)
    }

    fn put(&self, key: usize, scratch: Scratch) {
        self.slots
            .lock()
            .unwrap()
            .entry(key)
            .or_default()
            .push(scratch);
    }

    /// Let every scratch go, once the optimisation in one, if any, is
    /// done.
    fn clear(&self) {
        let gone = std::mem::take(&mut *self.slots.lock().unwrap());
        drop(gone);
        release_unused_scratch_pages();
    }

    /// Whether [`Self::release_if_unused`] has something to let go.
    fn unused(&self) -> bool {
        self.pending.load(std::sync::atomic::Ordering::SeqCst) == 0
            && !self.slots.lock().unwrap().is_empty()
    }

    /// Let every scratch go if no optimisation is under way.
    fn release_if_unused(&self) {
        let mut slots = self.slots.lock().unwrap();
        if self.pending.load(std::sync::atomic::Ordering::SeqCst) != 0 || slots.is_empty() {
            return;
        }
        let gone = std::mem::take(&mut *slots);
        drop(slots);
        drop(gone);
        release_unused_scratch_pages();
    }
}

struct ScratchUse<'a> {
    scratches: &'a Scratches,
    quiet: &'a (dyn Fn() -> bool + Send + Sync),
}

impl Drop for ScratchUse<'_> {
    fn drop(&mut self) {
        let last = self
            .scratches
            .pending
            .fetch_sub(1, std::sync::atomic::Ordering::SeqCst)
            == 1;
        if last && (self.quiet)() {
            self.scratches.release_if_unused();
        }
    }
}

/// What the passes know of each module as a whole, built once, by the
/// first thread that needs it: the release pass's facts, and the call
/// cycles the inliner keeps within. A linked library's functions carry
/// their facts, so the build covers the program's own.
#[derive(Default)]
struct Facts {
    drop_policy: crate::drop_insert::DropPolicy,
    facts: Mutex<HashMap<usize, Arc<crate::drop_insert::ModuleFacts>>>,
    caches: Mutex<HashMap<usize, Arc<crate::OptCache>>>,
    /// The linked libraries' encoded bodies, which a scratch holds as
    /// shells until a body optimised in it calls one.
    encoded: HashMap<HirId, Arc<LazyModule>>,
}

impl Facts {
    fn of(&self, module: &Arc<HirModule>) -> Arc<crate::drop_insert::ModuleFacts> {
        let key = Arc::as_ptr(module) as usize;
        let mut built = crate::host_heap::lock(&self.facts).unwrap();
        Arc::clone(built.entry(key).or_insert_with(|| {
            let started = web_time::Instant::now();
            let facts =
                Arc::new(crate::drop_insert::facts_of(module).with_drop_policy(self.drop_policy));
            if std::env::var_os("ZYNTAX_TRACE_LAZY").is_some() {
                eprintln!(
                    "[lazy] release facts built in {:.2} ms on {}",
                    started.elapsed().as_secs_f64() * 1e3,
                    std::thread::current().name().unwrap_or("?")
                );
            }
            facts
        }))
    }

    /// The pipeline's cache for `module`, over the module as lowered:
    /// inlining keeps every function's reach, so its call cycles hold
    /// for the bodies optimised since.
    fn cache(&self, module: &Arc<HirModule>) -> Arc<crate::OptCache> {
        let key = Arc::as_ptr(module) as usize;
        if let Some(cache) = self.caches.lock().unwrap().get(&key) {
            return Arc::clone(cache);
        }
        let cache = Arc::new(
            crate::OptCache::with_facts(self.of(module), module)
                .with_encoded_bodies(self.encoded.clone()),
        );
        Arc::clone(self.caches.lock().unwrap().entry(key).or_insert(cache))
    }
}

/// How many loops hot before a function's first call get their regions
/// made at once, ahead of it.
const EARLY_LOOP_REGIONS: usize = 4;

/// How many of the loops after the one a frame asked at get their regions
/// made behind it.
const FOLLOWING_LOOP_REGIONS: usize = 4;

/// The loops to make regions for behind a frame's request.
struct FollowingLoops {
    cranelift: Arc<ZyntaxCraneliftBackend>,
    func_id: HirId,
    bead_id: u64,
    body: Arc<HirFunction>,
    module: Arc<HirModule>,
    /// Ordinal of the loop the frame asked at.
    after: u64,
    optimize: Arc<dyn Fn(u64, HirFunction, bool) -> HirFunction + Send + Sync>,
    optimized: bool,
    loop_regions: Arc<LoopRegions>,
    stop: Arc<std::sync::atomic::AtomicBool>,
}

/// Make, on threads of their own, the regions of the standalone loops
/// that come after the one a frame asked at, which that frame, still in
/// the interpreter, reaches next. A loop whose region another thread is
/// making, or made, is left to it. These threads hold nothing of the
/// program's heap, and are not announced to it.
fn spawn_following_loop_regions(task: FollowingLoops) {
    let _ = std::thread::Builder::new()
        .name("zyntax-loop-regions".into())
        .stack_size(16 << 20)
        .spawn(move || {
            let flat = crate::loop_facts::flat_loops(&task.body);
            let headers = osr::find_loop_headers(&task.body);
            let Some(asked) = headers.get(task.after as usize) else {
                return;
            };
            let Some(at) = flat.iter().position(|h| h == asked) else {
                return;
            };
            let tag = osr::body_tag(&task.body);
            std::thread::scope(|scope| {
                for header in flat.into_iter().skip(at + 1).take(FOLLOWING_LOOP_REGIONS) {
                    let Some(ordinal) = osr::loop_ordinal_of(&task.body, header) else {
                        continue;
                    };
                    let task = &task;
                    let _ = std::thread::Builder::new()
                        .name("zyntax-loop-region".into())
                        .spawn_scoped(scope, move || {
                            if task.stop.load(std::sync::atomic::Ordering::Acquire) {
                                return;
                            }
                            let site = osr::loop_site_key(tag, ordinal);
                            let made = loop_region(&task.loop_regions, task.bead_id, site);
                            let Ok(mut made) = made.try_lock() else {
                                return;
                            };
                            if !matches!(*made, LoopRegion::Unmade) {
                                return;
                            }
                            let def = ZyntaxFunctionDef {
                                id: task.func_id,
                                function: Arc::clone(&task.body),
                                module: Arc::clone(&task.module),
                                tier: OptimizationTier::Baseline.index(),
                                bead_id: task.bead_id,
                            };
                            let bead_id = task.bead_id;
                            let optimized = task.optimized;
                            if let Some(region) = outline_resume_point(
                                &task.cranelift,
                                &def,
                                ordinal,
                                true,
                                &|f| (task.optimize)(bead_id, f, optimized),
                                None,
                            ) {
                                note_ahead_region(task.bead_id, &region);
                                *made = LoopRegion::Made(Some(region));
                            }
                        });
                }
            });
        });
}

/// The resume point of one loop of one body: made once, by whichever
/// request gets there first, and held by it meanwhile, so a request made
/// during that waits for it. Taken through [`crate::host_heap::lock`]: the
/// request that holds it can wait for a collection.
#[derive(Default)]
enum LoopRegion {
    #[default]
    Unmade,
    /// Made. A region made before any frame asked is held here for the
    /// tier above, which the first request a frame makes at the loop
    /// hands it to.
    Made(Option<(HirId, Arc<HirFunction>)>),
}

/// Regions made ahead of any frame's request, by bead. A frame can run
/// one the moment its site is published, and its own probes ask for the
/// optimizing tier's resume point before the request that would hand the
/// region over is answered, so a late resume point looks here too. The
/// promotion does not: only a frame's request makes a region its own.
fn ahead_regions() -> &'static Mutex<HashMap<u64, Vec<(HirId, Arc<HirFunction>)>>> {
    static AHEAD: std::sync::OnceLock<Mutex<HashMap<u64, Vec<(HirId, Arc<HirFunction>)>>>> =
        std::sync::OnceLock::new();
    AHEAD.get_or_init(|| Mutex::new(HashMap::default()))
}

fn note_ahead_region(bead_id: u64, region: &(HirId, Arc<HirFunction>)) {
    ahead_regions()
        .lock()
        .unwrap()
        .entry(bead_id)
        .or_default()
        .push(region.clone());
}

/// The loop resume points of a module, by (bead, body tag, loop ordinal).
type LoopRegions = Mutex<HashMap<(u64, u16, u64), Arc<Mutex<LoopRegion>>>>;

/// The entry of `regions` for the loop `site` names.
fn loop_region(regions: &LoopRegions, bead_id: u64, site: u64) -> Arc<Mutex<LoopRegion>> {
    let (body_tag, ordinal, _) = osr::decode_osr_site(site);
    let mut regions = regions.lock().unwrap();
    Arc::clone(regions.entry((bead_id, body_tag, ordinal)).or_default())
}

/// What the tier above answered a bead's promotion request with, kept
/// per bead and tier so the answer is not worked out again.
#[derive(Clone, Copy)]
enum PromotionOutcome {
    /// Queued at the tier, or already compiled there.
    Submitted,
    /// The regions are compiled at the tier and the body is not. A call
    /// count request asks for it, as does a frame running it.
    #[cfg_attr(not(feature = "llvm-backend"), allow(dead_code))]
    BodyDeferred,
    /// The tier does not take the body, for the reason given.
    #[cfg_attr(not(feature = "llvm-backend"), allow(dead_code))]
    Refused(&'static str),
}

impl std::fmt::Display for PromotionOutcome {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            PromotionOutcome::Submitted => f.write_str("submitted"),
            PromotionOutcome::BodyDeferred => f.write_str("body deferred"),
            PromotionOutcome::Refused(why) => write!(f, "refused: {why}"),
        }
    }
}

/// Baseline compiles the program is waiting on or asked for (a stub's
/// first call, a request its interpreted calls or frames made; not a
/// callee compiled ahead of its first call), and when the last one
/// ended, in microseconds since [`baseline_epoch`]: what an optimizing
/// compile waits on (see [`wait_for_baseline_quiet`]).
static BASELINE_IN_FLIGHT: AtomicUsize = AtomicUsize::new(0);
static BASELINE_LAST_US: AtomicU64 = AtomicU64::new(0);

fn baseline_epoch() -> web_time::Instant {
    static EPOCH: std::sync::OnceLock<web_time::Instant> = std::sync::OnceLock::new();
    *EPOCH.get_or_init(web_time::Instant::now)
}

/// A baseline compile in progress, counted until it drops.
struct BaselineBusy;

impl BaselineBusy {
    fn enter() -> Self {
        BASELINE_IN_FLIGHT.fetch_add(1, Ordering::AcqRel);
        BaselineBusy
    }
}

impl Drop for BaselineBusy {
    fn drop(&mut self) {
        let now = baseline_epoch().elapsed().as_micros() as u64;
        BASELINE_LAST_US.fetch_max(now, Ordering::AcqRel);
        BASELINE_IN_FLIGHT.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Whether an optimizing compile can run beside `in_flight` baseline
/// compiles on `cores`: when none is under way, or when they, the
/// program's thread and the compile together fit the cores.
fn baseline_leaves_a_core(in_flight: usize, cores: usize) -> bool {
    in_flight == 0 || in_flight + 2 <= cores
}

/// Hold an optimizing compile until the baseline tier leaves a core
/// free: while the baseline compiles the program waits on or asked for
/// would, with the program's own thread and this compile, take more
/// threads than the process has cores, they take the cores a short run
/// needs them for. Waits at most [`OPTIMIZE_WAIT_MAX`].
/// `ZYNTAX_OPTIMIZE_QUIET_MS=<n>` waits instead for the baseline to be
/// idle for n ms, 0 waiting for nothing; safe to run with.
fn wait_for_baseline_quiet() {
    static QUIET_US: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    let quiet = *QUIET_US.get_or_init(|| {
        std::env::var("ZYNTAX_OPTIMIZE_QUIET_MS")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .map(|ms| ms * 1000)
    });
    if quiet == Some(0) {
        return;
    }
    // The threads that may run at once, for the whole wait.
    static CORES: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let cores = *CORES.get_or_init(|| {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
    });
    let started = web_time::Instant::now();
    loop {
        let in_flight = BASELINE_IN_FLIGHT.load(Ordering::Acquire);
        let idle = match quiet {
            Some(quiet) => {
                let now = baseline_epoch().elapsed().as_micros() as u64;
                in_flight == 0
                    && now.saturating_sub(BASELINE_LAST_US.load(Ordering::Acquire)) >= quiet
            }
            None => baseline_leaves_a_core(in_flight, cores),
        };
        if idle || started.elapsed() >= OPTIMIZE_WAIT_MAX {
            return;
        }
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
}

/// The stack a first-call compile runs on: the calling thread's, when it
/// has this much room left, else a thread started with it.
const FIRST_CALL_STACK: usize = 16 << 20;
/// The longest an optimizing compile waits for the baseline to go quiet.
const OPTIMIZE_WAIT_MAX: std::time::Duration = std::time::Duration::from_millis(250);

/// How many compile workers take requests. `ZYNTAX_COMPILE_WORKERS=<n>`
/// runs n in place of one; safe to run with.
fn compile_workers() -> usize {
    std::env::var("ZYNTAX_COMPILE_WORKERS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|n| *n > 0)
        .unwrap_or(1)
}

/// Work for the warm-up threads while they have none of their own: an
/// interpreted loop that asked for its resume points comes first (it is
/// running, slowly, until they land), a function whose calls crossed
/// the baseline threshold next. Busy workers leave requests queued while
/// the interpreter continues executing.
struct CompileQueue {
    /// Interpreted frames' requests, each with the OSR site it waits at.
    promote: Mutex<std::collections::VecDeque<(u64, u64, bool)>>,
    /// Compile requests with the function's call count and the time
    /// when made: a request the function has not been called since is
    /// stale by the time the worker reaches it. A request made for the
    /// callee of a function being compiled carries no count: its calls
    /// will come from native code, which the counter does not see.
    compile: Mutex<std::collections::VecDeque<(u64, Option<u32>, web_time::Instant)>>,
    /// Beads already queued, once each.
    queued: Mutex<HashSet<u64>>,
    /// Beads with a promotion under way, each with the sites asked for
    /// it meanwhile.
    promoting: Mutex<HashMap<u64, Vec<u64>>>,
    /// Each lazy function's call count as the interpreter ticks it.
    counts: Mutex<HashMap<u64, Arc<std::sync::atomic::AtomicU32>>>,
    /// Functions asked for ahead of their first call.
    ahead: Mutex<HashSet<u64>>,
    ready: std::sync::Condvar,
    stop: Arc<std::sync::atomic::AtomicBool>,
    /// The workers draining the queue.
    workers: std::sync::atomic::AtomicUsize,
    /// Idle workers available for OSR requests and scratch reclamation.
    idle_workers: std::sync::atomic::AtomicUsize,
}

/// A thread joined when its runtime stops, which the stop flag ends.
///
/// Entering a host's heap can wait for a collection, and the collection for
/// the thread that stops the runtime, which must not join one that is
/// entering. Either that one sees the flag, or the stop sees it entering;
/// left alone then, it does nothing once in. Hence the one order all four
/// operations share. A host told of the wait does not wait for the thread
/// that stops the runtime, which then joins them all.
struct WarmUpThread {
    handle: std::thread::JoinHandle<()>,
    entry: Arc<HeapEntry>,
}

struct HeapEntry {
    entering: std::sync::atomic::AtomicBool,
    stop: Arc<std::sync::atomic::AtomicBool>,
}

impl HeapEntry {
    /// For a thread about to start, which enters first thing.
    fn new(stop: Arc<std::sync::atomic::AtomicBool>) -> Arc<Self> {
        Arc::new(Self {
            entering: std::sync::atomic::AtomicBool::new(true),
            stop,
        })
    }

    /// The thread is about to enter; whether it still should.
    fn begin(&self) -> bool {
        self.entering.store(true, Ordering::SeqCst);
        !self.stop.load(Ordering::SeqCst)
    }

    /// The thread is in; whether it may take work.
    fn end(&self) -> bool {
        self.entering.store(false, Ordering::SeqCst);
        !self.stop.load(Ordering::SeqCst)
    }
}

impl WarmUpThread {
    /// Wait for the thread's end, its stop flag being set.
    fn join(self) {
        if crate::host_heap::blocking_counts_as_running()
            && self.entry.entering.load(Ordering::SeqCst)
        {
            return;
        }
        let _ = crate::host_heap::blocking(|| self.handle.join());
    }
}

enum Job {
    /// A promotion request at a site: from an interpreted frame, or
    /// (the flag) from a compiled one.
    Promote(u64, u64, bool),
    Compile(u64, Option<u32>, web_time::Instant),
}

impl CompileQueue {
    fn new(stop: Arc<std::sync::atomic::AtomicBool>, workers: usize) -> Self {
        Self {
            promote: Mutex::new(std::collections::VecDeque::new()),
            compile: Mutex::new(std::collections::VecDeque::new()),
            queued: Mutex::new(HashSet::default()),
            promoting: Mutex::new(HashMap::default()),
            counts: Mutex::new(HashMap::default()),
            ahead: Mutex::new(HashSet::default()),
            ready: std::sync::Condvar::new(),
            stop,
            workers: std::sync::atomic::AtomicUsize::new(workers),
            idle_workers: std::sync::atomic::AtomicUsize::new(workers),
        }
    }

    /// A worker that could not start: neither counted nor ever idle.
    fn retire_worker(&self) {
        self.workers
            .fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
        self.idle_workers
            .fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
    }

    /// Whether a worker would take an OSR request now.
    fn idle(&self) -> bool {
        self.idle_workers.load(std::sync::atomic::Ordering::Acquire) > 0
    }

    /// Whether a worker can eventually take a request, including busy ones.
    fn has_workers(&self) -> bool {
        self.workers.load(std::sync::atomic::Ordering::Acquire) > 0
    }

    /// A worker starts on the requests waiting.
    fn enter_job(&self) {
        self.idle_workers
            .fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
    }

    /// A worker found no request and waits for one.
    fn leave_job(&self) {
        self.idle_workers
            .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
    }

    /// Whether every worker is in no job and no request waits for one.
    fn quiet(&self) -> bool {
        if self.idle_workers.load(std::sync::atomic::Ordering::Acquire)
            < self.workers.load(std::sync::atomic::Ordering::Acquire)
        {
            return false;
        }
        let promote = self.promote.lock().unwrap().is_empty();
        promote && self.compile.lock().unwrap().is_empty()
    }

    /// Keep interpreted calls running while workers prepare their native entry.
    /// False permits synchronous compilation only when no worker exists.
    fn request_hot_call(&self, bead_id: u64, count: u32) -> bool {
        if self.stop.load(std::sync::atomic::Ordering::Acquire) {
            return true;
        }
        if !self.has_workers() {
            return false;
        }
        self.request_compile(bead_id, Some(count));
        true
    }

    fn request_compile(&self, bead_id: u64, count: Option<u32>) {
        if self.queued.lock().unwrap().insert(bead_id) {
            self.compile
                .lock()
                .unwrap()
                .push_back((bead_id, count, web_time::Instant::now()));
            self.ready.notify_one();
        }
    }

    /// Ask for `bead_id`'s compile ahead of its first call, which waits
    /// a moment for it.
    fn request_ahead(&self, bead_id: u64) {
        crate::profiling::install_trace(format_args!("ahead bead={bead_id}"));
        self.ahead.lock().unwrap().insert(bead_id);
        self.request_compile(bead_id, None);
    }

    fn asked_ahead(&self, bead_id: u64) -> bool {
        self.ahead.lock().unwrap().contains(&bead_id)
    }

    /// Take `bead_id`'s waiting compile out of the queue, for the caller
    /// to make. False when none waits: a worker has it, or made it. The
    /// bead stays queued for, so no later request repeats the compile.
    fn claim(&self, bead_id: u64) -> bool {
        let mut compile = self.compile.lock().unwrap();
        let Some(at) = compile.iter().position(|job| job.0 == bead_id) else {
            return false;
        };
        compile.remove(at);
        true
    }

    /// Put `bead_id`'s waiting compile ahead of the others: the function
    /// runs now, those ahead of it may not be called for long. False
    /// when none waits.
    fn hurry(&self, bead_id: u64) -> bool {
        let mut compile = self.compile.lock().unwrap();
        let at = compile.iter().position(|job| job.0 == bead_id);
        let Some(job) = at.and_then(|at| compile.remove(at)) else {
            return false;
        };
        compile.push_front(job);
        true
    }

    /// Ask for the compile that replaces `bead_id`'s quick baseline,
    /// ahead of every other request: the function is running now, the
    /// functions queued behind it may never be called. Never stale.
    fn request_replacement(&self, bead_id: u64) {
        let mut compile = self.compile.lock().unwrap();
        if !self.queued.lock().unwrap().insert(bead_id) {
            compile.retain(|job| job.0 != bead_id);
        }
        compile.push_front((bead_id, None, web_time::Instant::now()));
        self.ready.notify_one();
    }

    /// Ask for `bead_id`'s compile ahead of every request but frames'
    /// and replacements: native code calls the function, which runs in
    /// an interpreter until the code lands. Never stale.
    fn request_for_native_caller(&self, bead_id: u64) {
        let mut compile = self.compile.lock().unwrap();
        if !self.queued.lock().unwrap().insert(bead_id) {
            compile.retain(|job| job.0 != bead_id);
        }
        compile.push_front((bead_id, None, web_time::Instant::now()));
        self.ready.notify_one();
    }

    /// The counter the interpreter keeps for `bead_id`'s calls.
    fn count_of(&self, bead_id: u64) -> Arc<std::sync::atomic::AtomicU32> {
        Arc::clone(
            self.counts
                .lock()
                .unwrap()
                .entry(bead_id)
                .or_insert_with(|| Arc::new(std::sync::atomic::AtomicU32::new(0))),
        )
    }

    /// Whether a compile request is still wanted: the function has been
    /// called since it was made, or it was made just now. One that sat
    /// while the function went quiet is dropped, and asked again should
    /// the function come back.
    fn still_wanted(&self, bead_id: u64, count: Option<u32>, at: web_time::Instant) -> bool {
        let Some(count) = count else {
            return true;
        };
        if at.elapsed() < std::time::Duration::from_millis(2) {
            return true;
        }
        let now = self
            .counts
            .lock()
            .unwrap()
            .get(&bead_id)
            .map(|c| c.load(std::sync::atomic::Ordering::Relaxed))
            .unwrap_or(count);
        if now != count {
            return true;
        }
        self.queued.lock().unwrap().remove(&bead_id);
        false
    }

    /// A promotion request is queued even for a bead whose compile was:
    /// its resume points are what the frame waits on.
    fn request_promote(&self, bead_id: u64, site: u64) {
        self.promote
            .lock()
            .unwrap()
            .push_back((bead_id, site, false));
        self.ready.notify_one();
    }

    /// A compiled frame's request, taken as an interpreted frame's is.
    fn request_promote_compiled(&self, bead_id: u64, site: u64) {
        self.promote
            .lock()
            .unwrap()
            .push_back((bead_id, site, true));
        self.ready.notify_one();
    }

    /// Note a request for `bead_id` at `site`; whether the caller runs
    /// it. A frame asks from each loop header it warms at and leaves
    /// through whichever resume point lands first, so a request for a
    /// bead with a promotion under way is left to that one's thread to
    /// run after its own, when the frame may have left and nothing need
    /// be made.
    fn begin_promotion(&self, bead_id: u64, site: u64) -> bool {
        use std::collections::hash_map::Entry;
        let mut promoting = self.promoting.lock().unwrap();
        match promoting.entry(bead_id) {
            Entry::Occupied(mut e) => {
                e.get_mut().push(site);
                false
            }
            Entry::Vacant(e) => {
                e.insert(Vec::new());
                true
            }
        }
    }

    /// A promotion of `bead_id` ran: the next site asked for it
    /// meanwhile, or `None` once there is none, which ends the bead's
    /// promotions.
    fn next_promotion(&self, bead_id: u64) -> Option<u64> {
        let mut promoting = self.promoting.lock().unwrap();
        let sites = promoting.get_mut(&bead_id)?;
        if sites.is_empty() {
            promoting.remove(&bead_id);
            None
        } else {
            Some(sites.remove(0))
        }
    }

    /// Run the promotion of `bead_id` asked for at `site`, then those
    /// asked for meanwhile.
    fn run_promotions(&self, bead_id: u64, mut site: u64) {
        let _busy = BaselineBusy::enter();
        loop {
            osr::run_promotion(bead_id, osr::Requester::Interpreted { site });
            match self.next_promotion(bead_id) {
                Some(next) => site = next,
                None => return,
            }
        }
    }

    /// The next request, or `None` once there is none and no wait was
    /// asked for.
    fn take(&self) -> Option<Job> {
        if let Some((b, site, compiled)) = self.promote.lock().unwrap().pop_front() {
            return Some(Job::Promote(b, site, compiled));
        }
        self.compile
            .lock()
            .unwrap()
            .pop_front()
            .map(|(b, count, at)| Job::Compile(b, count, at))
    }

    /// Whether a request waits.
    fn has_request(&self) -> bool {
        // One lock at a time: `wait` holds the second to take the first.
        let promote = !self.promote.lock().unwrap().is_empty();
        promote || !self.compile.lock().unwrap().is_empty()
    }

    /// Wait until a request arrives or the runtime stops, or a moment.
    fn wait(&self) {
        let guard = self.compile.lock().unwrap();
        if !self.promote.lock().unwrap().is_empty() || !guard.is_empty() {
            return;
        }
        if self.stop.load(std::sync::atomic::Ordering::Acquire) {
            return;
        }
        // Timed, so a stop raised between the checks and the wait is
        // seen without a notification.
        let _ = self
            .ready
            .wait_timeout(guard, std::time::Duration::from_millis(20))
            .unwrap();
    }

    fn wake(&self) {
        self.ready.notify_all();
    }
}

/// See [`TieredBackend::first_compiles`].
type FirstCompiles = (
    Mutex<HashMap<u64, Option<(usize, bool)>>>,
    std::sync::Condvar,
);

/// Waits while a first compile of `bead_id` is under way, up to `limit`.
fn await_first_compile(first: &FirstCompiles, bead_id: u64, limit: std::time::Duration) {
    let (table, published) = first;
    crate::host_heap::blocking(|| {
        let table = table.lock().unwrap();
        drop(
            published
                .wait_timeout_while(table, limit, |t| matches!(t.get(&bead_id), Some(None)))
                .unwrap(),
        );
    });
}

/// A first call of a function whose compile was asked for ahead of it.
/// A compile no worker took is claimed: `compile` makes it on the
/// caller's behalf, since the call would otherwise interpret the hot loop
/// while the code sits in the queue. One that is not `small` is only put
/// first, its loop's resume point being made beside it. A compile under
/// way is waited for, up to `limit`. A zero `limit` waits for nothing.
/// Gives whether the caller compiled.
///
/// Holds no lock while it compiles, so `compile` may wait on a worker's
/// compile as any stub's first call does.
fn run_or_await_first_compile(
    queue: &CompileQueue,
    first: &FirstCompiles,
    bead_id: u64,
    small: impl FnOnce() -> bool,
    limit: std::time::Duration,
    compile: impl FnOnce(),
) -> bool {
    if limit.is_zero() {
        return false;
    }
    if small() {
        if queue.claim(bead_id) {
            compile();
            return true;
        }
    } else if queue.hurry(bead_id) {
        return false;
    }
    await_first_compile(first, bead_id, limit);
    false
}

/// The longest a first call waits in [`await_first_compile`].
/// `ZYNTAX_FIRST_CALL_WAIT_US` sets it in microseconds, 0 for no wait;
/// safe to run with.
fn first_call_wait() -> std::time::Duration {
    let us = std::env::var("ZYNTAX_FIRST_CALL_WAIT_US")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1000);
    std::time::Duration::from_micros(us)
}

/// The first compile a stub makes of a loop-free program function: the
/// body the interpreter runs (the module's as lowered, with its releases
/// placed) at tier 0, with none of the per-function pipeline. The worker
/// then optimises the body and compiles it again, replacing this code.
/// A function with a loop takes the pipeline at once: a frame running
/// this code could not enter the resume points made for the optimised
/// body, while a loop-free frame returns and the next call takes the
/// replacement.
///
/// The quick code is published to the stub and the bead, never to the
/// call cell: a closure reads the cell once, when it is made, and would
/// keep the quick code for good. The cell keeps the stub, which reads
/// the published entry on every call, until the replacement lands.
struct QuickBaseline {
    /// The program's own lazy functions; a finished one arrived optimised.
    lazy: HashSet<HirId>,
    interp_bodies: Arc<InterpBodies>,
    #[allow(clippy::type_complexity)]
    make_interp_body: Option<Arc<dyn Fn(u64) -> Option<Arc<HirFunction>> + Send + Sync>>,
    /// What each quick baseline's call cell held when it was published:
    /// the replacement takes the cell only from that.
    cells: Mutex<HashMap<u64, usize>>,
    /// When each quick baseline was published, kept under
    /// `ZYNTAX_TRACE_LAZY` alone.
    published_at: Mutex<HashMap<u64, web_time::Instant>>,
}

impl QuickBaseline {
    /// The body to compile quickly for `func_id`, shared with the
    /// interpreter; `None` for a function with a loop or one that is
    /// not the program's own.
    fn body(&self, bead_id: u64, func_id: HirId, module: &HirModule) -> Option<Arc<HirFunction>> {
        if !self.lazy.contains(&func_id)
            || !osr::find_loop_headers(module.functions.get(&func_id)?).is_empty()
        {
            return None;
        }
        interp_body(
            &self.interp_bodies,
            func_id,
            bead_id,
            self.make_interp_body.as_ref(),
        )
    }

    fn note_published(&self, bead_id: u64) {
        self.published_at
            .lock()
            .unwrap()
            .insert(bead_id, web_time::Instant::now());
    }

    /// How long ago `bead_id`'s quick baseline was published, once.
    fn published_since(&self, bead_id: u64) -> Option<std::time::Duration> {
        self.published_at
            .lock()
            .unwrap()
            .remove(&bead_id)
            .map(|at| at.elapsed())
    }
}

thread_local! {
    /// Set on the warm-up thread: a request raised there runs inline,
    /// since the thread that would take it is this one.
    static ON_WARM_UP: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

impl FunctionEntry {
    /// The function's current body.
    fn body(&self, id: HirId) -> Arc<HirFunction> {
        match &self.function {
            Some(f) => Arc::clone(f),
            None => Arc::new(
                self.body_source
                    .as_ref()
                    .and_then(|source| source.function(id))
                    .or_else(|| self.module.functions.get(&id).cloned())
                    .expect("a registered function has a body or snapshot source"),
            ),
        }
    }

    /// The function's name, as its module records it.
    fn name(&self, id: HirId) -> Option<String> {
        match &self.function {
            Some(f) => f.name.resolve_global(),
            None => self
                .module
                .functions
                .get(&id)
                .and_then(|f| f.name.resolve_global()),
        }
    }
}

/// Everything needed to restore the generation a reload replaced.
#[derive(Default)]
struct ReloadUndo {
    swapped: Vec<UndoSwap>,
}

/// Per-function undo record. Raw addresses are stored as `usize`; the
/// cells, beads and vtable globals they point at live for the process.
struct UndoSwap {
    id: HirId,
    name: String,
    /// Entry pointer the bead held before the swap (0 if none).
    old_entry: usize,
    /// The function's bead id.
    bead_id: u64,
    /// What the function's reload cell held before the reload (0 if
    /// nothing was published).
    old_cell: usize,
    /// What the bead's first-call stub returned before the reload (0 if
    /// nothing was published).
    old_published: usize,
    old_body: Arc<HirFunction>,
    /// The body a reload before this one swapped in, if one had.
    old_function: Option<Arc<HirFunction>>,
    /// The function's optimised-body cell before the reload, if it had
    /// one.
    old_body_cell: Option<BodyCell>,
    /// OSR resume points this reload published, to be unpublished.
    helper_sites: Vec<(u64, u64)>,
    /// Dispatch-table slots this reload patched: (slot address, value
    /// the slot held before).
    vtable_slots: Vec<(usize, usize)>,
}

/// Runtime symbol entry for FFI registration.
#[derive(Clone)]
struct RuntimeSymbol {
    name: String,
    /// `*const u8` cast to `usize` so the entry stays `Send`/`Sync`.
    ptr: usize,
}

// ─────────────────────────────────────────────────────────────────────────────
// TieredBackend
// ─────────────────────────────────────────────────────────────────────────────

pub struct TieredBackend {
    drop_policy: crate::drop_insert::DropPolicy,
    /// Beadie's tiered adapter: owns broker threads + per-bead state, and
    /// joins the threads as it drops.
    /// Shared so a promotion request raised from running JIT'd code can
    /// submit a compile without reaching back into the backend.
    adapter: Arc<DropsInRegion<TieredAdapter>>,

    /// Cranelift backend, locked behind a `Mutex` and shared with worker
    /// threads via `Arc`.
    cranelift: Arc<ZyntaxCraneliftBackend>,

    /// Optional LLVM backend for tier 2 hot code.
    #[cfg(feature = "llvm-backend")]
    llvm: Option<Arc<ZyntaxLlvmBackend>>,

    /// Per-function entries keyed by HIR function id.
    functions: HashMap<HirId, FunctionEntry>,
    /// How this backend answers for its beads. Replaced at shutdown, so
    /// nothing that outlives it reaches what is compiled afterwards.
    callbacks: Arc<RuntimeCallbacks>,
    /// Functions compiled on their first native call, through the stub
    /// in their cell; the interpreter reaches their baseline the same
    /// way, so one compile is made of each.
    lazy: HashSet<HirId>,
    /// Each lazy function's optimised body, made once and compiled by
    /// every tier in place of the module's unoptimised one.
    optimized_bodies: Arc<OptimizedBodies>,
    /// Of the lazy functions, those that arrived optimised (a linked
    /// snapshot's), across every module compiled so far: the interpreter
    /// takes their body from the optimiser, which has little to do to
    /// it; every other body it runs as lowered, with its releases placed.
    finished: HashSet<HirId>,
    /// Of the lazy functions looked at so far, whether each holds a loop
    /// hot before its first call ([`crate::loop_facts::hot_static_loop`]):
    /// such a function is compiled ahead of that call, which runs its
    /// code, and asks for the optimizing tier as soon as it has some.
    static_hot: HashMap<HirId, bool>,
    /// The functions the snapshot's machine code holds, by the ids they
    /// have in this process; read for `ZYNTAX_TRACE_LAZY`, which fills it.
    portable_ids: Arc<std::sync::OnceLock<HashSet<HirId>>>,
    /// The optimiser for a function that is not the module's: an
    /// outlined resume point of the bead it belongs to, and whether it
    /// was cut from a body through the pipeline already, which it then
    /// does not go through again. Installed with the lazy compiler.
    #[allow(clippy::type_complexity)]
    optimize_extra: Option<Arc<dyn Fn(u64, HirFunction, bool) -> HirFunction + Send + Sync>>,
    /// The body the interpreter runs a lazy function's first calls on:
    /// the module's, as lowered, with its releases placed (see
    /// [`Self::interpreter_body_source`]). Made at the first run, and
    /// found by a frame running it for as long as it runs: the sites the
    /// frame asks at are this body's.
    interp_bodies: Arc<InterpBodies>,
    /// The current promotion requester's loop resume points.
    loop_regions: Arc<LoopRegions>,
    /// The current lazy compiler's scratch modules.
    scratches: Arc<Scratches>,
    /// Makes an entry of `interp_bodies` for a bead. Installed with the
    /// lazy compiler.
    #[allow(clippy::type_complexity)]
    make_interp_body: Option<Arc<dyn Fn(u64) -> Option<Arc<HirFunction>> + Send + Sync>>,
    /// The module the compiled code came from. A reload diffs the
    /// edited module against this and replaces it piecewise.
    current_module: Option<Arc<HirModule>>,
    /// Every module loaded so far, in the order they arrived.
    ///
    /// A rebuild throws the JIT module away and with it the address of
    /// every global, and only the modules recompiled afterwards get
    /// theirs back. Restoring the newest alone leaves each earlier one
    /// holding compiled code whose globals cannot be found, so a
    /// handler declared in the first file of a program stops being
    /// installable as soon as the second file loads. A module stays
    /// usable for as long as it is loaded, whatever loads after it, and
    /// that needs all of them kept and all of them restored.
    loaded: Vec<Loaded>,
    /// The module the latest reload, or its rollback, moved every
    /// function entry to. A later load that is not joining replaces
    /// `current_module`, and the functions this one holds stay
    /// installed.
    reloaded: Option<Arc<HirModule>>,
    /// Bumped whenever a rebuild, a reload or a rollback moves the
    /// globals of what is loaded, which makes any address read before
    /// it stale.
    globals_moved: u64,
    /// Undo record for the most recent applied reload, consumed by
    /// [`Self::rollback_last_reload`].
    last_undo: Option<ReloadUndo>,
    /// What a reload does with live state whose layout an edit changed.
    state_migration: crate::reload::StateMigration,

    /// Profile counters (for `get_statistics` only — promotion is driven by
    /// beadie's own counters).
    profile_data: ProfileData,

    /// The threads compiling what the program's profile asks for ahead
    /// of the calls that need it, and the flag that stops them between
    /// two compiles. Joined at shutdown, before anything they compile
    /// into goes away.
    warm_up: Vec<WarmUpThread>,
    warm_up_stop: Arc<std::sync::atomic::AtomicBool>,
    /// What the warm-up thread compiles next: the requests of frames
    /// waiting on code, ahead of its own order. `None` without the
    /// thread, and every request then compiles on the asking thread.
    compile_queue: Option<Arc<CompileQueue>>,
    /// Each lazy function compiled once: the entry once published, with
    /// whether it is a quick baseline the worker is to replace, or the
    /// mark of a compile under way, which a second call waits out.
    /// Different functions compile side by side; the backend's own lock
    /// keeps them apart where it must. Kept across modules, so a quick
    /// baseline made before a later module is still replaced.
    first_compiles: Arc<FirstCompiles>,
    /// Promotions asked for by a quick baseline's frames, held until its
    /// replacement lands: the tier above compiles the optimised body,
    /// which the replacement is the first to make.
    held_promotions: Arc<Mutex<HashMap<u64, osr::Requester>>>,

    /// Runtime FFI symbols registered post-construction.
    runtime_symbols: Arc<RwLock<Vec<RuntimeSymbol>>>,
    /// The symbol table interpreters share, with the count of registered
    /// symbols and the signature map it was made from.
    #[allow(clippy::type_complexity)]
    shared_symbols: Mutex<Option<(usize, usize, Arc<crate::hir_interp::SharedSymbols>)>>,
    /// The loaded functions as interpreters' bindings see them.
    binding_view: Arc<RwLock<BindingView>>,
    /// Bumped whenever the callbacks an interpreter made from a binding
    /// go stale: a new compile queue, a reload, a rollback.
    binding_generation: u64,

    config: TieredConfig,
}

/// An integer constant's value, whatever width it was written at.
///
/// The effect an effect-push names is a constant argument, and which
/// integer variant carries it depends on how the site was lowered.
fn constant_as_u64(k: &crate::hir::HirConstant) -> Option<u64> {
    use crate::hir::HirConstant as C;
    match k {
        C::I8(v) => Some(*v as u64),
        C::I16(v) => Some(*v as u64),
        C::I32(v) => Some(*v as u64),
        C::I64(v) => Some(*v as u64),
        C::U8(v) => Some(*v as u64),
        C::U16(v) => Some(*v as u64),
        C::U32(v) => Some(*v as u64),
        C::U64(v) => Some(*v),
        _ => None,
    }
}

impl TieredBackend {
    /// Build the tiered backend.
    pub fn new(config: TieredConfig) -> CompilerResult<Self> {
        let trace = std::env::var_os("ZYNTAX_TRACE_LOWER_PHASES").is_some();
        let mut phase = web_time::Instant::now();
        let mut lap = |name: &str| {
            if trace {
                eprintln!(
                    "[TIERED] {name:<10} {:8.2} ms",
                    phase.elapsed().as_secs_f64() * 1000.0
                );
            }
            phase = web_time::Instant::now();
        };
        // Wire OSR runtime symbols so JIT'd back-edge code resolves them.
        let osr_syms = osr::osr_runtime_symbols();
        let cranelift_inner = CraneliftBackend::with_runtime_symbols(&osr_syms)?;
        let cranelift = Arc::new(ZyntaxCraneliftBackend::new(cranelift_inner));
        lap("cranelift");

        #[cfg(feature = "llvm-backend")]
        let llvm = if matches!(config.tier2_backend, Tier2Backend::LLVM) {
            // LLVM's static initialisers, when the link left them to the
            // runtime, run at the backend's first compile, with its
            // context: a program that never promotes does not pay for them.
            Some(Arc::new(ZyntaxLlvmBackend::new(
                LLVMJitBackend::deferred()?,
                config.llvm_install_hold_ms,
            )))
        } else {
            None
        };
        lap("llvm");

        // Every call between compiled functions goes through the callee's
        // cell, so a function compiled again at a higher tier, or on its
        // first call, is what its callers reach from then on.
        // `ZYNTAX_DIRECT_CALLS=1` emits direct calls instead; safe, and
        // callers then keep the code they were compiled against.
        if std::env::var_os("ZYNTAX_DIRECT_CALLS").is_none() {
            cranelift.with_lock(|be| be.set_reloadable_calls(true));
        }
        if config.enable_hot_reload {
            cranelift.with_lock(|be| {
                be.set_reloadable_calls(true);
                // A helper carries no probes, so a frame that transfers
                // into one can never migrate again. Under hot reload the
                // migration worth keeping available is into *edited*
                // code, and the ladder's own helpers re-emit the code the
                // loop is already running.
                be.set_publish_osr_helpers(false);
            });
        }

        let adapter = Arc::new(DropsInRegion::new(TieredAdapter::new(make_policies(
            &config,
        ))));
        lap("brokers");

        Ok(Self {
            drop_policy: crate::drop_insert::DropPolicy::default(),
            adapter,
            cranelift,
            #[cfg(feature = "llvm-backend")]
            llvm,
            functions: HashMap::default(),
            callbacks: RuntimeCallbacks::new(),
            lazy: HashSet::default(),
            optimized_bodies: Arc::new(OptimizedBodies::default()),
            finished: HashSet::default(),
            static_hot: HashMap::default(),
            portable_ids: Arc::new(std::sync::OnceLock::new()),
            optimize_extra: None,
            interp_bodies: Arc::new(Mutex::new(HashMap::default())),
            loop_regions: Arc::default(),
            scratches: Arc::new(Scratches::default()),
            make_interp_body: None,
            current_module: None,
            loaded: Vec::new(),
            reloaded: None,
            globals_moved: 0,
            last_undo: None,
            state_migration: crate::reload::StateMigration::default(),
            profile_data: ProfileData::new(config.profile_config.clone()),
            warm_up: Vec::new(),
            warm_up_stop: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            compile_queue: None,
            first_compiles: Arc::new((Mutex::new(HashMap::default()), std::sync::Condvar::new())),
            held_promotions: Arc::new(Mutex::new(HashMap::default())),
            runtime_symbols: Arc::new(RwLock::new(Vec::new())),
            shared_symbols: Mutex::new(None),
            binding_view: Arc::new(RwLock::new(BindingView::default())),
            binding_generation: 0,
            config,
        })
    }

    /// Compile a HIR module — bulk-emits every function at tier 0 and
    /// registers each with the beadie adapter.
    pub fn compile_module(&mut self, module: HirModule) -> CompilerResult<()> {
        self.compile_module_reaching(module, None)
    }

    /// Compile a HIR module, generating bodies only for `reachable` when
    /// it is given. Every function is still declared and registered, so
    /// a name resolves and a bead exists; one outside the set has no
    /// tier-0 code and cannot be entered.
    pub fn compile_module_reaching(
        &mut self,
        module: HirModule,
        reachable: Option<HashSet<HirId>>,
    ) -> CompilerResult<()> {
        self.compile_module_lazily(
            module,
            reachable,
            HashSet::default(),
            HashSet::default(),
            false,
        )
    }

    /// [`Self::compile_module_reaching`] with `lazy` naming functions to
    /// compile on their first call instead of now: each gets a stub in
    /// its cell, and the first call through it optimises and compiles
    /// the body (see `dce::cold_only_function_ids` for who qualifies).
    ///
    /// `joining` adds a module to the one running, which stays the
    /// module the tiers above and a reload work from; its functions stay
    /// at the tier they are compiled at here.
    pub fn compile_module_lazily(
        &mut self,
        module: HirModule,
        reachable: Option<HashSet<HirId>>,
        lazy: HashSet<HirId>,
        finished: HashSet<HirId>,
        joining: bool,
    ) -> CompilerResult<()> {
        self.compile_module_lazily_with_sources(
            module,
            reachable,
            lazy,
            finished,
            HashMap::default(),
            joining,
        )
    }

    /// Lazy compilation with snapshot sources for functions whose module
    /// entries contain signature shells rather than decoded bodies.
    pub fn compile_module_lazily_with_sources(
        &mut self,
        module: HirModule,
        reachable: Option<HashSet<HirId>>,
        mut lazy: HashSet<HirId>,
        finished: HashSet<HirId>,
        mut body_sources: HashMap<HirId, Arc<LazyModule>>,
        joining: bool,
    ) -> CompilerResult<()> {
        if self.config.verbosity >= 1 {
            eprintln!(
                "[TieredBackend] Compiling {} functions at Tier 0 (Baseline)",
                module.functions.len()
            );
        }

        // If extern declarations in this module reference symbols that
        // got registered after the JIT module was constructed (typically
        // from `load_plugin`), rebuild the JIT module with the accumulated
        // symbol set before compilation. Mirrors
        // `ZyntaxRuntime::compile_module` in zyntax_embed.
        // A rebuild replaces the JIT module and clears the backend's
        // function and global maps, since both index into the module it
        // discards. Anything already installed loses its entries, and
        // nothing re-declares them: a handler's `$optable$` global then
        // has no address, and the host reports the handler as missing.
        // So recompile what was installed before, after the rebuild.
        let rebuilt = self.cranelift.with_lock(|be| {
            if be.needs_rebuild_for_module(&module) {
                be.rebuild_with_accumulated_symbols().map(|()| true)
            } else {
                Ok(false)
            }
        })?;
        if rebuilt {
            self.globals_moved += 1;
            // All of them, in the order they were loaded, because the
            // rebuild cleared the addresses of all of them. Restoring
            // only the newest satisfies the requirement stated above
            // for one module and leaves every other one with code it
            // cannot resolve its own globals from.
            self.restore_loaded()?;
        }

        // Bead ids have to exist before codegen, not after: a tier-0 probe
        // bakes its function's id into the address of the slot it loads, so
        // allocating them afterwards left every probe reading slot zero
        // while helpers published under the real ids — the transfer could
        // never happen.
        // A function an earlier module brought keeps its bead: the
        // stubs and probes already made name it.
        let bead_ids: HashMap<HirId, u64> = module
            .functions
            .keys()
            .map(|id| {
                let bead = self
                    .functions
                    .get(id)
                    .map(|e| e.bead_id)
                    .unwrap_or_else(osr::next_bead_id);
                (*id, bead)
            })
            .collect();
        self.cranelift
            .with_lock(|be| be.set_bead_ids(bead_ids.clone()));

        // Only what codegen would compile at all can wait for its call.
        // A source-backed body cannot be compiled eagerly: the point of
        // retaining its snapshot bytes is to avoid decoding it at load.
        lazy.extend(body_sources.keys().copied());
        let lazy: HashSet<HirId> = match &reachable {
            Some(reachable) => lazy.intersection(reachable).copied().collect(),
            None => lazy,
        };
        body_sources.retain(|id, _| lazy.contains(id));
        if std::env::var_os("ZYNTAX_TRACE_OPT_PHASES").is_some() {
            let mut eager: Vec<String> = module
                .functions
                .iter()
                .filter(|(id, f)| {
                    !f.is_external
                        && !lazy.contains(id)
                        && reachable.as_ref().is_none_or(|r| r.contains(id))
                })
                .map(|(_, f)| f.name.resolve_global().unwrap_or_default())
                .collect();
            eager.sort();
            eprintln!(
                "[OPT] codegen: {} functions compiled on first call; compiled now: {}",
                lazy.len(),
                eager.join(" ")
            );
        }

        let trace = std::env::var_os("ZYNTAX_TRACE_OPT_PHASES").is_some();
        let started = web_time::Instant::now();

        // Recorded before it becomes `current_module`, so a later
        // rebuild can put every one of them back. Kept by identity
        // rather than by name: a host loading several files gives them
        // all the same module name, so matching on that discarded every
        // earlier file and restored only the newest, which is the
        // behaviour this list exists to fix.
        let module_context = Arc::new(module);
        if !joining || self.current_module.is_none() {
            self.current_module = Some(Arc::clone(&module_context));
        }
        self.loaded.push(Loaded {
            module: Arc::clone(&module_context),
            bodies: None,
        });

        // Hand the LLVM tier the whole module before anything promotes out
        // of it: a promotion recompiles one function, and that function's
        // callees have to come with it.
        #[cfg(feature = "llvm-backend")]
        if let Some(llvm) = &self.llvm
            && !joining
        {
            // A promotion compiles one function and reaches the rest
            // through the ground tier's cells and globals.
            let key = self.cranelift.with_lock(|be| be.reload_key());
            let cranelift = Arc::clone(&self.cranelift);
            let globals: Arc<dyn Fn(HirId) -> Option<usize> + Send + Sync> = Arc::new(move |id| {
                cranelift.with_lock(|be| be.global_data_addr(id).map(|(p, _)| p as usize))
            });
            llvm.with_lock(|be| {
                be.set_module_context(Arc::clone(&module_context));
                if std::env::var_os("ZYNTAX_LLVM_CLOSURE_PROMOTION").is_none() {
                    be.set_cross_tier_links(key, globals);
                }
            });
        }

        for func_id in module_context.functions.keys() {
            // A function an earlier module brought (a library both
            // link) keeps its bead and entry: the stubs already handed
            // out name that bead.
            if self.functions.contains_key(func_id) {
                continue;
            }
            // The bead starts without code: interpreter calls tick it and
            // beadie publishes the generated baseline at tier-up.
            let bound = self.adapter.register(ptr::null_mut(), None);

            // Allocate a stable id and publish the bead in the OSR
            // registry so JIT'd probes can find it.
            let bead_id = bead_ids
                .get(func_id)
                .copied()
                .unwrap_or_else(osr::next_bead_id);
            self.callbacks
                .register_bead(bead_id, Arc::clone(bound.bead()));

            self.functions.insert(
                *func_id,
                FunctionEntry {
                    bound,
                    profile_counter: self.profile_data.get_or_create_function_counter(*func_id),
                    profile_calls: AtomicU64::new(0),
                    function: None,
                    module: Arc::clone(&module_context),
                    body_source: body_sources.get(func_id).cloned(),
                    bead_id,
                },
            );
        }
        self.publish_bindings(module_context.functions.keys());

        // Every bead now exists, so the handlers can capture them. The
        // lazy compiler first: the requester hands interpreted requests
        // to its queue. The compiler installed covers every module so
        // far: a program that compiles a chunk of itself still calls its
        // earlier functions for the first time afterwards.
        self.lazy.extend(lazy.iter().copied());
        self.finished.extend(finished.iter().copied());
        {
            let mut view = self.binding_view.write().unwrap_or_else(|e| e.into_inner());
            view.lazy.extend(lazy.iter().copied());
            view.finished.extend(finished.iter().copied());
        }
        if !lazy.is_empty() {
            let (all_lazy, all_finished) = (self.lazy.clone(), self.finished.clone());
            self.install_lazy_compiler(&all_lazy, &all_finished);
        }
        // A promotion that compiles its callee closure takes each
        // callee's tier body.
        #[cfg(feature = "llvm-backend")]
        if let Some(llvm) = &self.llvm {
            let bodies = Arc::clone(&self.optimized_bodies);
            let sources = body_sources.clone();
            let beads: HashMap<HirId, u64> = self
                .functions
                .iter()
                .filter(|(id, _)| self.lazy.contains(id))
                .map(|(id, e)| (*id, e.bead_id))
                .collect();
            llvm.with_lock(|be| {
                be.set_body_source(Arc::new(move |id| {
                    bodies
                        .get(id)
                        .or_else(|| beads.get(&id).and_then(|b| osr::lazy_optimized_body(*b)))
                        .or_else(|| {
                            sources
                                .get(&id)
                                .and_then(|source| source.function(id))
                                .map(Arc::new)
                        })
                }))
            });
        }
        if !joining {
            self.install_promotion_requester();
        }
        if trace {
            eprintln!(
                "[OPT] codegen: registration {:8.2} ms{}",
                started.elapsed().as_secs_f64() * 1000.0,
                crate::profiling::instructions_text()
            );
        }

        // The filter applies to this module alone; a rebuild recompiles
        // earlier modules whole, and their ids are not in this set. A
        // function whose loop is hot before its first call is asked of
        // the worker under the backend's lock: its body is optimised
        // while the module compiles, and its own compile, which needs the
        // module's declarations, waits for them.
        let started = web_time::Instant::now();
        // A snapshot module that came with machine code for this target
        // has its functions placed from it, compiled from the start.
        let portable = body_sources.values().find_map(|source| {
            let variants = source.portable_code();
            if variants.is_empty() {
                return None;
            }
            let eligible: HashSet<HirId> = body_sources
                .iter()
                .filter(|(_, s)| Arc::ptr_eq(s, source))
                .map(|(id, _)| *id)
                .collect();
            Some((variants.to_vec(), source.id_base(), eligible))
        });
        if let Some((variants, base, _)) = &portable
            && std::env::var_os("ZYNTAX_TRACE_LAZY").is_some()
        {
            let ids: HashSet<HirId> = variants
                .iter()
                .flat_map(|image| image.function_ids())
                .map(|raw| HirId::from_raw(raw.wrapping_add(*base)))
                .collect();
            let _ = self.portable_ids.set(ids);
        }
        let mut early_resume = None;
        let placed = self.cranelift.with_lock(|be| {
            if !joining {
                let compiled_later: HashSet<HirId> = match &portable {
                    Some((_, _, eligible)) => lazy.difference(eligible).copied().collect(),
                    None => lazy.clone(),
                };
                early_resume = self.precompile_static_hot(&compiled_later);
            }
            if let Some((code, base, eligible)) = portable {
                be.set_portable_code(code, base, eligible);
            }
            be.set_only_compile_reachable(reachable);
            be.add_lazy_functions(lazy.iter().copied());
            let compiled = be.compile_module(&module_context);
            be.set_only_compile_reachable(None);
            compiled.map(|()| {
                be.take_placed()
                    .into_iter()
                    .filter_map(|id| be.get_function_ptr(id).map(|entry| (id, entry)))
                    .collect::<Vec<_>>()
            })
        });
        // Joined with the workers, whether the module compiled or not.
        self.warm_up.extend(early_resume);
        for (id, entry) in placed? {
            if let Some(function) = self.functions.get(&id) {
                function.bound.bead().eager_install(entry as *mut ());
                osr::set_published_entry(function.bead_id, entry as usize);
            }
        }
        if trace {
            eprintln!(
                "[OPT] codegen: cranelift    {:8.2} ms{}",
                started.elapsed().as_secs_f64() * 1000.0,
                crate::profiling::instructions_text()
            );
        }
        if osr::osr_trace_enabled() {
            for (func_id, function) in module_context.functions.iter() {
                if !lazy.contains(func_id)
                    && !function.is_external
                    && self
                        .cranelift
                        .with_lock(|be| be.get_function_ptr(*func_id))
                        .is_none()
                {
                    eprintln!(
                        "[reload] no entry pointer for {:?} ({:?}) after module compile",
                        function.name.resolve_global().unwrap_or_default(),
                        func_id
                    );
                }
            }
        }

        let current = self
            .current_module
            .as_ref()
            .is_some_and(|m| Arc::ptr_eq(m, &module_context));
        if joining && !current && lazy.is_empty() {
            self.keep_bodies_encoded(&module_context);
        }
        Ok(())
    }

    /// Keep a joined module's bodies encoded now that its code is
    /// installed.
    ///
    /// A joined module stays at the tier it was compiled at, so its HIR
    /// is read again only by a rebuild, which recompiles it whole, and
    /// by lookups that need its signatures and globals. Its functions
    /// stay in the module as shells, and a body is decoded from the
    /// image when something asks for it. A program that compiles chunk
    /// after chunk then keeps the encoded size of each, not its HIR.
    fn keep_bodies_encoded(&mut self, module: &Arc<HirModule>) {
        let Some(at) = self
            .loaded
            .iter()
            .rposition(|l| Arc::ptr_eq(&l.module, module))
        else {
            return;
        };
        let Ok(bodies) = crate::bytecode::encode_module_in_place(module) else {
            return;
        };
        let bodies = Arc::new(bodies);
        // A shell records what its body refers to, for the readers of the
        // module that would otherwise walk the body.
        let mut shells = module.without_functions();
        for (id, function) in &module.functions {
            let mut shell = function.shell();
            if !function.is_external {
                shell.attributes.shell_refs = crate::hir::ShellRefs::of(function);
            }
            shells.functions.insert(*id, shell);
        }
        let shells = Arc::new(shells);
        for id in module.functions.keys() {
            let Some(entry) = self.functions.get_mut(id) else {
                continue;
            };
            if !Arc::ptr_eq(&entry.module, module) {
                continue;
            }
            entry.module = Arc::clone(&shells);
            if entry.function.is_none() && entry.body_source.is_none() {
                entry.body_source = Some(Arc::clone(&bodies));
            }
        }
        self.publish_bindings(module.functions.keys());
        self.loaded[at] = Loaded {
            module: shells,
            bodies: Some(bodies),
        };
    }

    /// Replace the parts of the running module the edited one changed.
    ///
    /// Functions are matched by name and compared by content
    /// fingerprint, so a fresh parse's disjoint `HirId`s and
    /// formatting-only edits both diff as unchanged. A changed function
    /// is recompiled under its existing id — its bead, reload cell and
    /// pointer-table entries all stay keyed as before — with the edited
    /// body's callee references remapped onto the running module's ids.
    /// Old code is retained; frames already inside it complete safely.
    pub fn reload_module(
        &mut self,
        new_module: &HirModule,
    ) -> CompilerResult<crate::reload::ReloadReport> {
        use std::collections::HashMap as Map;

        let old_module = self.current_module.clone().ok_or_else(|| {
            CompilerError::Backend("reload before any module was compiled".into())
        })?;
        let old_module: &HirModule = &old_module;

        let name_of = |f: &HirFunction| f.name.resolve_global();

        let mut old_by_name: Map<String, HirId> = Map::new();
        for (id, f) in &old_module.functions {
            if !f.is_external {
                if let Some(n) = name_of(f) {
                    old_by_name.insert(n, *id);
                }
            }
        }

        // Edited ids -> running ids, for every name present in both.
        let mut id_remap: Map<HirId, HirId> = Map::new();
        for (new_id, f) in &new_module.functions {
            if let Some(n) = name_of(f) {
                if let Some(old_id) = old_by_name.get(&n) {
                    id_remap.insert(*new_id, *old_id);
                }
            }
        }

        // Globals are matched by name and REUSED, never recompiled:
        // their addresses are live — handler frames on the stack hold
        // op-table pointers, module state lives in the data itself — so
        // the edited bodies are rewritten onto the running ids instead.
        // A global the edit introduces has no counterpart and is
        // compiled into the running module below.
        let mut old_globals_by_name: Map<String, HirId> = Map::new();
        for (id, g) in &old_module.globals {
            if let Some(n) = g.name.resolve_global() {
                old_globals_by_name.insert(n, *id);
            }
        }
        let mut global_remap: Map<HirId, HirId> = Map::new();
        let mut fresh_globals: Vec<HirId> = Vec::new();
        for (new_gid, g) in &new_module.globals {
            match g
                .name
                .resolve_global()
                .and_then(|n| old_globals_by_name.get(&n))
            {
                Some(old_gid) => {
                    global_remap.insert(*new_gid, *old_gid);
                }
                None => fresh_globals.push(*new_gid),
            }
        }

        // An effect's identity crosses generations as a number: a
        // `with` scope pushes its handler under the effect's id and a
        // perform looks the handler up by the same number. An edited
        // body carries the EDITED module's ids, so every one of them —
        // the typed `PerformEffect` field and the constant a `with`
        // scope passes to the push — is rewritten onto the running
        // program's, or a reloaded perform would miss handlers pushed
        // by code that did not reload (and vice versa).
        let mut old_effects_by_name: Map<String, HirId> = Map::new();
        for (id, e) in &old_module.effects {
            if let Some(n) = e.name.resolve_global() {
                old_effects_by_name.insert(n, *id);
            }
        }
        let mut effect_remap: Map<HirId, HirId> = Map::new();
        for (new_eid, e) in &new_module.effects {
            if let Some(old_eid) = e
                .name
                .resolve_global()
                .and_then(|n| old_effects_by_name.get(&n))
            {
                if old_eid != new_eid {
                    effect_remap.insert(*new_eid, *old_eid);
                }
            }
        }
        let effect_const_remap: Map<i64, i64> = effect_remap
            .iter()
            .map(|(n, o)| (n.as_u32() as i64, o.as_u32() as i64))
            .collect();

        // The module the reloaded bodies compile against: the running
        // program plus whatever the edit introduced. Codegen consults
        // it for an effect's operation order at a perform site, so it
        // has to be keyed by the ids the remapped bodies carry.
        let mut merged = old_module.clone();
        for (new_eid, e) in &new_module.effects {
            if !effect_remap.contains_key(new_eid) && !merged.effects.contains_key(new_eid) {
                merged.effects.insert(*new_eid, e.clone());
            }
        }
        for (new_hid, h) in &new_module.handlers {
            if !merged.handlers.values().any(|o| o.name == h.name) {
                let mut h = h.clone();
                h.effect_id = *effect_remap.get(&h.effect_id).unwrap_or(&h.effect_id);
                merged.handlers.insert(*new_hid, h);
            }
        }
        for gid in &fresh_globals {
            let mut g = new_module.globals[gid].clone();
            if let Some(crate::hir::HirConstant::VTable(vt)) = &mut g.initializer {
                for entry in &mut vt.methods {
                    if let Some(mapped) = id_remap.get(&entry.function_id) {
                        entry.function_id = *mapped;
                    }
                }
            }
            merged.globals.insert(*gid, g);
        }

        let mut report = crate::reload::ReloadReport::default();
        let mut seen_names: std::collections::HashSet<String> = Default::default();

        // The compile pass prepares these; nothing is applied unless
        // the whole edit set compiled.
        struct PreparedChange {
            old_id: HirId,
            name: String,
            body: HirFunction,
            bead_id: u64,
            entry_ptr: usize,
            pending_resume: Vec<(u64, *mut ())>,
        }
        struct PreparedAdd {
            new_id: HirId,
            name: String,
            body: HirFunction,
            bead_id: u64,
            entry_ptr: usize,
        }
        let mut changes: Vec<PreparedChange> = Vec::new();
        let mut adds: Vec<PreparedAdd> = Vec::new();
        let mut compile_failed: Vec<(String, String)> = Vec::new();
        // Test hook: treat the named function as a compile failure, to
        // exercise the all-or-nothing apply.
        let inject_fail = std::env::var("ZYNTAX_RELOAD_INJECT_FAIL").ok();

        // A stateful handler's state struct is shared between its ctor
        // (which allocates it) and its ops (which read it through
        // `self`). If an edit changes that layout, no piecewise reload
        // is sound: patched ops would read new offsets out of state old
        // ctors allocated, and vice versa. Decline every changed member
        // of such a handler — ops and ctor together — so every
        // generation in flight keeps a consistent view.
        let mut layout_declined: Map<String, String> = Map::new();
        {
            let new_ctors: Map<String, &HirFunction> = new_module
                .functions
                .values()
                .filter(|f| !f.is_external)
                .filter_map(|f| name_of(f).map(|n| (n, f)))
                .filter(|(n, _)| n.ends_with("$new"))
                .collect();
            for global in old_module.globals.values() {
                let Some(crate::hir::HirConstant::VTable(vt)) = &global.initializer else {
                    continue;
                };
                let Some(gname) = global.name.resolve_global() else {
                    continue;
                };
                let Some(handler) = gname.strip_prefix("$optable$") else {
                    continue;
                };
                let ctor_name = format!("{handler}$new");
                // A stateless handler has no ctor and no shared layout.
                let Some(&old_ctor_id) = old_by_name.get(&ctor_name) else {
                    continue;
                };
                let Some(new_ctor) = new_ctors.get(&ctor_name) else {
                    continue;
                };
                let old_ctor = &old_module.functions[&old_ctor_id];
                let old_layout = old_ctor.signature.returns.first().map(type_layout_key);
                let new_layout = new_ctor.signature.returns.first().map(type_layout_key);
                if old_layout == new_layout {
                    continue;
                }
                // With a migration policy the group reloads instead,
                // and every live region moves field-by-field into the
                // edited layout; without one the whole group keeps its
                // previous implementation so ctor and ops agree.
                if self.state_migration == crate::reload::StateMigration::ByFieldName {
                    if let Some(plan) = self.plan_state_migration(
                        handler,
                        &ctor_name,
                        old_ctor,
                        new_ctor,
                        &old_module,
                        new_module,
                    ) {
                        report.state_migrations.push(plan);
                        continue;
                    }
                }
                let reason = format!(
                    "handler {handler}: state layout changed; the running \
                     state cannot be read through the edited shape, so the \
                     handler keeps its previous implementation"
                );
                for entry in &vt.methods {
                    if let Some(op_name) = old_module
                        .functions
                        .get(&entry.function_id)
                        .and_then(name_of)
                    {
                        layout_declined.insert(op_name, reason.clone());
                    }
                }
                layout_declined.insert(ctor_name, reason);
            }
        }

        self.cranelift
            .with_lock(|be| be.set_defer_cell_publish(true));

        // A dispatch table the edit introduces holds the addresses of
        // that edit's own functions, which are not compiled yet. It is
        // emitted with empty slots here — so nothing it names dangles
        // through the finalizes that follow each compile — and filled
        // once the addresses exist, by the same atomic store that
        // patches a table already in use.
        if !fresh_globals.is_empty() {
            let merged_ref = &merged;
            let prepared = self.cranelift.with_lock(|be| {
                for gid in &fresh_globals {
                    let global = &merged_ref.globals[gid];
                    be.declare_global(*gid, global)?;
                    match &global.initializer {
                        Some(crate::hir::HirConstant::VTable(vt)) => {
                            be.define_empty_vtable(*gid, vt.methods.len())?
                        }
                        _ => be.define_global(*gid, global)?,
                    }
                }
                Ok::<_, CompilerError>(())
            });
            if let Err(e) = prepared {
                self.cranelift
                    .with_lock(|be| be.set_defer_cell_publish(false));
                let _ = self.cranelift.with_lock(|be| be.take_deferred_cells());
                report.failed.push((
                    "<globals>".to_string(),
                    format!("could not emit the edit's dispatch tables: {e}"),
                ));
                report.aborted = true;
                return Ok(report);
            }
        }

        for (new_id, new_fn) in &new_module.functions {
            if new_fn.is_external {
                continue;
            }
            let Some(name) = name_of(new_fn) else {
                continue;
            };
            seen_names.insert(name.clone());

            match old_by_name.get(&name) {
                Some(&old_id) => {
                    let old_fn = &old_module.functions[&old_id];
                    let fp_old = crate::reload::function_fingerprint(old_fn, &old_module);
                    let fp_new = crate::reload::function_fingerprint(new_fn, new_module);
                    if fp_old == fp_new {
                        report.unchanged += 1;
                        continue;
                    }
                    if let Some(reason) = layout_declined.get(&name) {
                        report.failed.push((name, reason.clone()));
                        continue;
                    }
                    if std::env::var_os("ZYNTAX_RELOAD_TRACE").is_some() {
                        let d_old = crate::hir_dump::dump_function(old_fn, &old_module);
                        let d_new = crate::hir_dump::dump_function(new_fn, new_module);
                        eprintln!(
                            "[reload] {name} differs: fp {fp_old:x} vs {fp_new:x}, {} vs {} bytes",
                            d_old.len(),
                            d_new.len()
                        );
                        if let Some(pos) =
                            d_old.bytes().zip(d_new.bytes()).position(|(a, b)| a != b)
                        {
                            let lo = pos.saturating_sub(40);
                            eprintln!(
                                "  first diff at byte {pos}:\n  -...{:?}\n  +...{:?}",
                                &d_old[lo..(pos + 20).min(d_old.len())],
                                &d_new[lo..(pos + 20).min(d_new.len())]
                            );
                        } else {
                            eprintln!("  (byte-identical dumps?!)");
                        }
                        if d_old.lines().count() != d_new.lines().count() {
                            eprintln!(
                                "  (line counts {} vs {})",
                                d_old.lines().count(),
                                d_new.lines().count()
                            );
                        }
                    }

                    let mut body = new_fn.clone();
                    remap_body(
                        &mut body,
                        &id_remap,
                        &global_remap,
                        &effect_remap,
                        &effect_const_remap,
                    );
                    // The edited body replaces the running function under
                    // the running id, which is the key it is stored under.
                    body.id = old_id;

                    if inject_fail.as_deref() == Some(name.as_str()) {
                        compile_failed.push((name, "injected compile failure (test hook)".into()));
                        continue;
                    }

                    let bead_id = self
                        .functions
                        .get(&old_id)
                        .map(|e| e.bead_id)
                        .unwrap_or_else(osr::next_bead_id);

                    // Resume points for loops already running the old
                    // code. Compiled from the edited body before the
                    // entry recompile, so the pointer table and reload
                    // cells end up holding the probe-carrying entry.
                    let mut pending_resume: Vec<(u64, *mut ())> = Vec::new();
                    if self.config.enable_osr {
                        let helpers = self.cranelift.with_lock(|be| {
                            be.set_compile_tier(1);
                            be.set_compile_bead_id(bead_id);
                            be.compile_function_in_module(old_id, &body, &merged)?;
                            be.finalize_definitions()?;
                            Ok::<_, CompilerError>(be.take_pending_osr_helpers())
                        });
                        match helpers {
                            Ok(pairs) => pending_resume = pairs,
                            Err(e) => report
                                .resume_fell_back
                                .push((name.clone(), format!("helper compile failed: {e}"))),
                        }
                    }

                    let compiled = self.cranelift.with_lock(|be| {
                        be.set_compile_tier(0);
                        be.set_compile_bead_id(bead_id);
                        be.compile_function_in_module(old_id, &body, &merged)?;
                        be.finalize_definitions()?;
                        Ok::<_, CompilerError>(be.get_function_ptr(old_id))
                    });
                    match compiled {
                        Ok(Some(entry_ptr)) => changes.push(PreparedChange {
                            old_id,
                            name,
                            body,
                            bead_id,
                            entry_ptr: entry_ptr as usize,
                            pending_resume,
                        }),
                        Ok(None) => compile_failed
                            .push((name, "recompile produced no entry pointer".into())),
                        Err(e) => compile_failed.push((name, e.to_string())),
                    }
                }
                None => {
                    // Introduced by the edit: compile fresh under its
                    // own id, registered like `compile_module` does if
                    // the whole set applies.
                    let mut body = new_fn.clone();
                    remap_body(
                        &mut body,
                        &id_remap,
                        &global_remap,
                        &effect_remap,
                        &effect_const_remap,
                    );
                    if inject_fail.as_deref() == Some(name.as_str()) {
                        compile_failed.push((name, "injected compile failure (test hook)".into()));
                        continue;
                    }
                    let bead_id = osr::next_bead_id();
                    let compiled = self.cranelift.with_lock(|be| {
                        be.set_compile_tier(0);
                        be.set_compile_bead_id(bead_id);
                        be.compile_function_in_module(*new_id, &body, &merged)?;
                        be.finalize_definitions()?;
                        Ok::<_, CompilerError>(be.get_function_ptr(*new_id))
                    });
                    match compiled {
                        Ok(Some(p)) => adds.push(PreparedAdd {
                            new_id: *new_id,
                            name,
                            body,
                            bead_id,
                            entry_ptr: p as usize,
                        }),
                        Ok(None) => {
                            compile_failed.push((name, "compile produced no entry pointer".into()))
                        }
                        Err(e) => compile_failed.push((name, e.to_string())),
                    }
                }
            }
        }

        self.cranelift
            .with_lock(|be| be.set_defer_cell_publish(false));
        let deferred_cells = self.cranelift.with_lock(|be| be.take_deferred_cells());

        if !compile_failed.is_empty() {
            // Abort: no bead was swapped, no resume point published, no
            // dispatch slot patched, and the deferred cell updates are
            // dropped — the running generation is exactly as it was.
            // (A cell update a concurrent tier promotion deferred into
            // this window is dropped with them; its bead still holds
            // the promoted code, and the next promotion or reload
            // republishes the cell.)
            report.failed.extend(compile_failed);
            report.aborted = true;
            return Ok(report);
        }

        // Apply: everything compiled, so the swaps, resume points,
        // dispatch patches and cell publications land together.
        let relevant: std::collections::HashSet<HirId> = changes
            .iter()
            .map(|c| c.old_id)
            .chain(adds.iter().map(|a| a.new_id))
            .collect();
        let mut undo = ReloadUndo::default();
        let mut updated_functions: Vec<(HirId, HirFunction)> = Vec::new();
        let reload_key = self.cranelift.with_lock(|be| be.reload_key());

        for change in changes {
            let PreparedChange {
                old_id,
                name,
                body,
                bead_id,
                entry_ptr,
                pending_resume,
            } = change;
            let old_fn = &old_module.functions[&old_id];

            let mut old_entry = 0usize;
            let mut old_body: Option<Arc<HirFunction>> = None;
            let mut old_function: Option<Arc<HirFunction>> = None;
            let mut old_body_cell: Option<BodyCell> = None;
            let old_cell = crate::reload::call_target(reload_key, old_id);
            let old_published = osr::published_entry(bead_id);
            if let Some(fn_entry) = self.functions.get_mut(&old_id) {
                old_entry = fn_entry
                    .bound
                    .bead()
                    .compiled()
                    .map(|p| p as usize)
                    .unwrap_or(0);
                old_body = Some(fn_entry.body(old_id));
                // A bead still in the interpreter holds no code to swap.
                // It takes the edit's code now: the interpreter's copy
                // of the body is the previous generation's.
                if fn_entry
                    .bound
                    .bead()
                    .swap_compiled(entry_ptr as *mut ())
                    .is_none()
                {
                    fn_entry.bound.bead().eager_install(entry_ptr as *mut ());
                }
                // The edit's body is what every tier compiles from now
                // on, the interpreter's getter included, which reads the
                // cell.
                let swapped = Arc::new(body.clone());
                old_function = fn_entry.function.replace(Arc::clone(&swapped));
                old_body_cell = self
                    .optimized_bodies
                    .replace(old_id, OptimizedBodies::filled(swapped));
            }
            // A stub whose address was kept calls the edit's code too.
            osr::set_published_entry(bead_id, entry_ptr);

            // A resume point is only sound where the old code's probe
            // writes the frame the edited body's helper reads: same
            // loop, same live-ins. Anything else completes on the old
            // code and picks up the edit next call. The two bodies' site
            // keys differ in their tags; the helper is published under
            // the running code's, which its probes carry.
            let mut helper_sites: Vec<(u64, u64)> = Vec::new();
            if !pending_resume.is_empty() {
                let old_sites = site_layouts(old_fn);
                let new_sites = site_layouts(&body);
                for (site, code) in pending_resume {
                    let loop_key = osr::site_loop(site);
                    match (old_sites.get(&loop_key), new_sites.get(&loop_key)) {
                        (Some((old_site, old_l)), Some((_, new_l))) if old_l == new_l => {
                            osr::publish_helper(bead_id, *old_site, code);
                            helper_sites.push((bead_id, *old_site));
                        }
                        (Some(_), Some(_)) => report.resume_fell_back.push((
                            name.clone(),
                            format!("site {site:#x}: live-in layout changed"),
                        )),
                        (None, _) => report.resume_fell_back.push((
                            name.clone(),
                            format!("site {site:#x}: running code has no such loop"),
                        )),
                        (_, None) => {}
                    }
                }
                if !helper_sites.is_empty() {
                    report.resume_published.push(name.clone());
                }
            }

            // Dispatch tables hold this function's old entry wherever a
            // handler exposes it as an effect op; patch those slots so
            // scopes already entered reach the edit at their next
            // perform.
            let mut vtable_slots: Vec<(usize, usize)> = Vec::new();
            for (gid, global) in &old_module.globals {
                let Some(crate::hir::HirConstant::VTable(vt)) = &global.initializer else {
                    continue;
                };
                for (slot, entry) in vt.methods.iter().enumerate() {
                    if entry.function_id != old_id {
                        continue;
                    }
                    let addr = self.cranelift.with_lock(|be| be.global_data_addr(*gid));
                    if let Some((base, size)) = addr {
                        let offset = slot * std::mem::size_of::<usize>();
                        if offset + std::mem::size_of::<usize>() <= size {
                            // SAFETY: the vtable global is declared
                            // writable and sized to its slots; running
                            // threads read the slot with plain loads,
                            // so an atomic store publishes the new
                            // entry without tearing.
                            unsafe {
                                let slot_ptr =
                                    base.add(offset) as *const std::sync::atomic::AtomicUsize;
                                let prev = (*slot_ptr)
                                    .swap(entry_ptr, std::sync::atomic::Ordering::AcqRel);
                                vtable_slots.push((slot_ptr as usize, prev));
                            }
                        }
                    }
                }
            }
            if !vtable_slots.is_empty() {
                report.dispatch_patched.push(name.clone());
            }

            undo.swapped.push(UndoSwap {
                id: old_id,
                name: name.clone(),
                old_entry,
                bead_id,
                old_cell,
                old_published,
                old_body: old_body.unwrap_or_else(|| Arc::new(old_fn.clone())),
                old_function,
                old_body_cell,
                helper_sites,
                vtable_slots,
            });
            updated_functions.push((old_id, body));
            report.reloaded.push(name);
        }

        for add in adds {
            let PreparedAdd {
                new_id,
                name,
                body,
                bead_id,
                entry_ptr,
            } = add;
            let bound = self.adapter.register(ptr::null_mut(), None);
            bound.bead().eager_install(entry_ptr as *mut ());
            self.callbacks
                .register_bead(bead_id, Arc::clone(bound.bead()));
            self.functions.insert(
                new_id,
                FunctionEntry {
                    bound,
                    profile_counter: self.profile_data.get_or_create_function_counter(new_id),
                    profile_calls: AtomicU64::new(0),
                    function: Some(Arc::new(body.clone())),
                    module: Arc::new(merged.clone()),
                    body_source: None,
                    bead_id,
                },
            );
            updated_functions.push((new_id, body));
            report.added.push(name);
        }

        // Every function is compiled, so a table the edit introduced
        // can take their addresses.
        for gid in &fresh_globals {
            let Some(crate::hir::HirConstant::VTable(vt)) = &merged.globals[gid].initializer else {
                continue;
            };
            let Some((base, size)) = self.cranelift.with_lock(|be| be.global_data_addr(*gid))
            else {
                continue;
            };
            for (slot, entry) in vt.methods.iter().enumerate() {
                let Some(ptr) = self.get_function_pointer(entry.function_id) else {
                    continue;
                };
                let offset = slot * std::mem::size_of::<usize>();
                if offset + std::mem::size_of::<usize>() > size {
                    continue;
                }
                // SAFETY: the table was declared writable and defined
                // with exactly these slots; no thread can be reading it
                // yet — the code that references it is only reachable
                // once this reload applies.
                unsafe {
                    let slot_ptr = base.add(offset) as *const std::sync::atomic::AtomicUsize;
                    (*slot_ptr).store(ptr as usize, std::sync::atomic::Ordering::Release);
                }
            }
        }

        // Publish the deferred cell updates: the final value per id,
        // restricted to the functions this reload touched (finalization
        // also re-records every already-compiled function's pointer,
        // and publishing those snapshots could roll a concurrently
        // promoted cell backwards).
        {
            use std::collections::HashMap as Map;
            let mut last: Map<HirId, usize> = Map::new();
            for (id, ptr) in deferred_cells {
                if relevant.contains(&id) {
                    last.insert(id, ptr);
                }
            }
            self.cranelift.with_lock(|be| {
                for (id, ptr) in last {
                    be.publish_call_target(id, ptr);
                }
            });
        }

        for (name, _) in old_by_name.iter() {
            if !seen_names.contains(name) {
                report.removed_retained.push(name.clone());
            }
        }

        // The next reload diffs against what is now running: the
        // merged view, including the effects, handlers and globals the
        // edit introduced.
        for (id, body) in updated_functions {
            merged.functions.insert(id, body);
        }
        let module_context = Arc::new(merged);
        for entry in self.functions.values_mut() {
            entry.module = Arc::clone(&module_context);
        }
        self.reloaded = Some(Arc::clone(&module_context));
        self.globals_moved += 1;
        self.current_module = Some(module_context);
        self.publish_all_bindings();

        // The promotion requester captured each function's body when it
        // was installed; reinstall so a later promotion compiles the
        // edited bodies rather than the ones it captured.
        // A scratch holds the bodies it copied in before the swap.
        self.scratches.clear();
        self.install_promotion_requester();

        // A reload that changed nothing keeps the previous undo record:
        // "roll back the last reload" means the last one that changed
        // the running module. Removals and additions count — their undo
        // has nothing to restore at this level (retained code is
        // untouched), but the embedder's metadata rollback pairs with
        // this record and must not pair with an older one.
        if !undo.swapped.is_empty()
            || !report.removed_retained.is_empty()
            || !report.added.is_empty()
        {
            self.last_undo = Some(undo);
        }

        Ok(report)
    }

    /// Restore the generation the most recent applied reload replaced:
    /// beads and reload cells swing back to the previous entry
    /// pointers, resume points it published are withdrawn, and
    /// dispatch-table slots it patched get their prior values back.
    /// Functions the reload *added* stay registered but become
    /// unreachable as their callers roll back. One-shot: consumes the
    /// undo record; a second call errors until another reload applies.
    pub fn rollback_last_reload(&mut self) -> CompilerResult<Vec<String>> {
        let undo = self
            .last_undo
            .take()
            .ok_or_else(|| CompilerError::Backend("no applied reload to roll back".into()))?;

        let mut restored = Vec::new();
        for swap in undo.swapped.into_iter().rev() {
            if let Some(fn_entry) = self.functions.get_mut(&swap.id) {
                if swap.old_entry != 0 {
                    fn_entry
                        .bound
                        .bead()
                        .swap_compiled(swap.old_entry as *mut ());
                } else {
                    // The bead had no code before the reload installed
                    // the edit's: back to the interpreter, which runs the
                    // restored body.
                    fn_entry.bound.bead().reload();
                }
                fn_entry.function = swap.old_function.clone();
                self.optimized_bodies.restore(swap.id, swap.old_body_cell);
            }
            let cell = if swap.old_cell != 0 {
                swap.old_cell
            } else {
                swap.old_entry
            };
            self.cranelift
                .with_lock(|be| be.publish_call_target(swap.id, cell));
            osr::set_published_entry(swap.bead_id, swap.old_published);
            for (bead_id, site) in swap.helper_sites {
                osr::publish_helper(bead_id, site, ptr::null_mut());
            }
            for (addr, prev) in swap.vtable_slots {
                // SAFETY: `addr` was recorded from the same writable
                // vtable global the reload patched; the global lives
                // for the process.
                unsafe {
                    (*(addr as *const std::sync::atomic::AtomicUsize))
                        .store(prev, std::sync::atomic::Ordering::Release);
                }
            }
            if let Some(module) = &mut self.current_module {
                Arc::make_mut(module)
                    .functions
                    .insert(swap.id, (*swap.old_body).clone());
            }
            restored.push(swap.name);
        }

        if let Some(module) = &self.current_module {
            for entry in self.functions.values_mut() {
                entry.module = Arc::clone(module);
            }
            self.reloaded = Some(Arc::clone(module));
        }
        self.globals_moved += 1;
        self.publish_all_bindings();

        self.scratches.clear();
        self.install_promotion_requester();
        Ok(restored)
    }

    /// Choose what a reload does with live state whose layout an edit
    /// changed. Declining is the default; migrating moves the fields
    /// the two layouts share and lets the rest start from the edited
    /// constructor's initializers.
    pub fn set_state_migration(&mut self, policy: crate::reload::StateMigration) {
        self.state_migration = policy;
    }

    /// Select cleanup for lazy bodies before loading code. CollectorOwned
    /// requires the host to collect pool storage throughout execution.
    pub fn set_drop_policy(
        &mut self,
        policy: crate::drop_insert::DropPolicy,
    ) -> CompilerResult<()> {
        if !self.loaded.is_empty() || self.current_module.is_some() {
            return Err(CompilerError::Backend(
                "drop policy must be selected before loading code".into(),
            ));
        }
        self.drop_policy = policy;
        Ok(())
    }

    /// Work out how to move a handler's live state from the running
    /// layout into the edited one. `None` when the shapes cannot be
    /// related — the caller then declines as it would without a policy.
    fn plan_state_migration(
        &self,
        handler: &str,
        ctor_name: &str,
        old_ctor: &HirFunction,
        new_ctor: &HirFunction,
        old_module: &HirModule,
        new_module: &HirModule,
    ) -> Option<crate::reload::StateMigrationPlan> {
        let by_name = |m: &HirModule, want: &str| -> Option<crate::hir::HirEffectHandler> {
            m.handlers
                .values()
                .find(|h| h.name.as_str() == Some(want))
                .cloned()
        };
        let old_h = by_name(old_module, handler)?;
        let new_h = by_name(new_module, handler)?;

        let old_ty = old_ctor.signature.returns.first()?;
        let new_ty = new_ctor.signature.returns.first()?;
        let (old_ext, new_ext) = self.cranelift.with_lock(|be| {
            (
                be.struct_field_extents(old_ty),
                be.struct_field_extents(new_ty),
            )
        });
        // A state struct may start with the header word its type owns,
        // which is no declared field and is the new region's own.
        let fields_of =
            |ext: Vec<(usize, usize)>, declared: usize| match ext.len() - declared.min(ext.len()) {
                0 => Some(ext),
                1 => Some(ext[1..].to_vec()),
                _ => None,
            };
        let old_ext = fields_of(old_ext?, old_h.state_fields.len())?;
        let new_ext = fields_of(new_ext?, new_h.state_fields.len())?;
        if old_ext.len() != old_h.state_fields.len() || new_ext.len() != new_h.state_fields.len() {
            return None;
        }

        let mut moves = Vec::new();
        let mut introduced = Vec::new();
        for (i, f) in new_h.state_fields.iter().enumerate() {
            let name = f.name.resolve_global()?;
            match old_h
                .state_fields
                .iter()
                .position(|o| o.name == f.name && o.ty == f.ty)
            {
                // Same name and same type: the value carries over.
                Some(j) => moves.push((old_ext[j].0, new_ext[i].0, new_ext[i].1.min(old_ext[j].1))),
                None => introduced.push(name),
            }
        }
        let dropped = old_h
            .state_fields
            .iter()
            .filter(|o| {
                !new_h
                    .state_fields
                    .iter()
                    .any(|n| n.name == o.name && n.ty == o.ty)
            })
            .filter_map(|o| o.name.resolve_global())
            .collect();

        Some(crate::reload::StateMigrationPlan {
            handler: handler.to_string(),
            effect_id: old_h.effect_id.as_u32() as u64,
            ctor: ctor_name.to_string(),
            moves,
            introduced,
            dropped,
        })
    }

    /// What a host-side handler push needs for the handler named
    /// `handler` in the running module: `(resolved name, effect id,
    /// op-table data address, async mask, stateful?)`. Mirrors the
    /// arguments the `with H { }` lowering computes for
    /// `__zyntax_effect_push_handler`. FQN-aware: an exact name wins,
    /// and an unqualified name matches a single `path::name` handler.
    pub fn handler_push_info(&self, handler: &str) -> Option<(String, u64, usize, u64, bool)> {
        self.try_handler_push_info(handler).ok()
    }

    /// [`Self::handler_push_info`] with the reason it failed. Five very
    /// different failures used to collapse into one `None`, and the
    /// caller reported all of them as ambiguity, which points at the
    /// wrong line for four of them.
    /// The effects `function` declares whose handlers carry state, as
    /// `(effect_id, effect_name)`.
    ///

    /// Rebuild the JIT with everything registered so far, and put every
    /// loaded module back.
    ///
    /// A rebuild replaces the module object, so the address of every
    /// function and every global goes with it. Whatever is not
    /// recompiled afterwards keeps code that cannot resolve its own
    /// globals, which for a handler means its op table has no address
    /// and it can no longer be installed. Restoring them all is what
    /// makes a rebuild something a host can do between files rather
    /// than something that quietly unloads everything it already
    /// loaded.
    pub fn rebuild_and_restore(&mut self) -> CompilerResult<()> {
        self.cranelift
            .with_lock(|be| be.rebuild_with_accumulated_symbols())?;
        self.globals_moved += 1;
        self.restore_loaded()
    }

    /// Compile every loaded module again, in the order they were loaded.
    fn restore_loaded(&self) -> CompilerResult<()> {
        for earlier in &self.loaded {
            let earlier = earlier.whole();
            self.cranelift.with_lock(|be| be.compile_module(&earlier))?;
        }
        Ok(())
    }

    /// Every module whose functions are still installed, the most
    /// recently loaded first.
    ///
    /// `current_module` is the last one, and a host that loads several
    /// keeps calling into all of them. Anything asked by name has to be
    /// looked for in all of them or it is missing for every module but
    /// the newest.
    ///
    /// Every function entry's module is one of these: an entry is made
    /// with the module being loaded, which `loaded` records first, and a
    /// reload or its rollback moves every entry to the module kept in
    /// `reloaded`. So the entries are not walked, which a program
    /// loading chunk after chunk would pay for on every chunk.
    fn loaded_modules(&self) -> Vec<&HirModule> {
        let mut out: Vec<&HirModule> = Vec::new();
        let mut seen: HashSet<*const HirModule> = HashSet::default();
        let current = self.current_module.as_deref();
        let loaded = self.loaded.iter().map(|l| &*l.module);
        for m in current
            .into_iter()
            .chain(loaded)
            .chain(self.reloaded.as_deref())
        {
            if seen.insert(m as *const HirModule) {
                out.push(m);
            }
        }
        out
    }

    /// Function `id` as the first loaded module holding it has it, with
    /// its body decoded when that module keeps its bodies encoded.
    fn loaded_function(&self, id: HirId) -> Option<std::borrow::Cow<'_, HirFunction>> {
        let module = self
            .loaded_modules()
            .into_iter()
            .find(|m| m.functions.contains_key(&id))?;
        let decoded = self
            .loaded
            .iter()
            .find(|l| std::ptr::eq(&*l.module, module))
            .and_then(|l| l.bodies.as_ref()?.function(id));
        match decoded {
            Some(body) => Some(std::borrow::Cow::Owned(body)),
            None => module.functions.get(&id).map(std::borrow::Cow::Borrowed),
        }
    }

    /// The module a function was compiled as part of.
    ///
    /// `current_module` is the last one loaded, not the only one. A host
    /// that loads several modules leaves every function from the earlier
    /// ones outside it, and a question asked about such a function
    /// against `current_module` alone finds no function rather than
    /// finding no effects. The two answers are the same shape and mean
    /// opposite things, so a check reading the first as the second
    /// reports that nothing is needed for exactly the functions it
    /// cannot see.
    ///
    /// Each compiled function keeps the module it came from, so the
    /// function's own context is the one to ask.
    fn module_holding(&self, function: &str) -> Option<&HirModule> {
        if let Some(m) = self.current_module.as_ref() {
            if m.functions
                .values()
                .any(|f| f.name.as_str() == Some(function))
            {
                return Some(m);
            }
        }
        self.functions
            .iter()
            .find(|(id, e)| e.name(**id).as_deref() == Some(function))
            .map(|(_, e)| e.module.as_ref())
    }

    /// A perform resolves its handler op statically when nothing is in
    /// scope, and for a handler that keeps state that op reads an
    /// implicit `self` the handler stack has no frame to supply. A
    /// caller that can see this list ahead of the call can refuse it
    /// instead of letting it reach compiled code.
    ///
    /// Only what `function` itself declares counts. A function's
    /// declared effects are its contract with its caller; a callee's
    /// are the callee's business, and a caller routinely establishes a
    /// handler for them itself before calling. Walking into callees
    /// would refuse a function whose body opens a handler scope around
    /// the performs it makes, which is the ordinary way to use one.
    /// [`TieredBackend::stateful_effects_reached_by`] answers the other
    /// question, for a caller that wants it.
    ///
    /// Empty for a function that declares no effects, or whose effects
    /// are all handled by handlers that keep no state, both of which
    /// are fine to call with nothing in scope.
    pub fn stateful_effects_of(&self, function: &str) -> Vec<(u64, String)> {
        let Some(module) = self.module_holding(function) else {
            return Vec::new();
        };
        let Some(func) = module
            .functions
            .values()
            .find(|f| f.name.as_str() == Some(function))
        else {
            return Vec::new();
        };

        let mut out: Vec<(u64, String)> = Vec::new();
        for effect_name in &func.signature.effects {
            let Some(name) = effect_name.resolve_global() else {
                continue;
            };
            let Some((eid, _)) = module
                .effects
                .iter()
                .find(|(_, e)| e.name.as_str() == Some(name.as_str()))
            else {
                continue;
            };
            // Whether state is carried is a property of the effect, not
            // of one handler: every handler of such an effect takes the
            // leading state slot, so any of them answers.
            let stateful = module
                .handlers
                .values()
                .any(|h| h.effect_id == *eid && !h.state_fields.is_empty());
            let id = eid.as_u32() as u64;
            if stateful && !out.iter().any(|(existing, _)| *existing == id) {
                out.push((id, name));
            }
        }
        out
    }

    /// Stateful effects reached from `function`, its callees included.
    ///
    /// [`TieredBackend::stateful_effects_of`] reports the contract a
    /// function states. This reports what a call to it can end up
    /// performing, which is a different question and the one a host has
    /// when it is about to jump into compiled code: an entry point that
    /// declares nothing may still call something that performs, two or
    /// more frames down, and refusing that call is the difference
    /// between a message and a jump into whatever the handler stack had
    /// no frame to supply.
    ///
    /// A function that establishes a handler for an effect answers for
    /// it, so the walk stops carrying that effect past it. Without
    /// that, the ordinary shape of opening a scope around a perform
    /// would be reported as unhandled.
    ///
    /// Reachability is followed through direct calls only. An indirect
    /// call, and a handler op reached by dispatch, are not followed:
    /// what they land on is a runtime question. So an empty answer is
    /// "nothing reachable this way needs a frame" rather than a promise
    /// that the call is safe.
    pub fn stateful_effects_reached_by(&self, function: &str) -> Vec<(u64, String)> {
        // With no handler that keeps state in any loaded module there is
        // nothing to find, and the walk below decodes every function it
        // reaches.
        if !self
            .loaded_modules()
            .iter()
            .any(|m| m.handlers.values().any(|h| !h.state_fields.is_empty()))
        {
            return Vec::new();
        }
        let Some(module) = self.module_holding(function) else {
            return Vec::new();
        };
        let by_name = |n: &str| {
            module
                .functions
                .iter()
                .find(|(_, f)| f.name.as_str() == Some(n))
                .map(|(id, f)| (*id, f))
        };
        let Some((start, _)) = by_name(function) else {
            return Vec::new();
        };

        let mut out: Vec<(u64, String)> = Vec::new();
        // Visited with the set of effects an ancestor had already
        // established, because reaching the same function under a
        // handler and without one are different questions.
        let mut seen: std::collections::HashSet<(HirId, Vec<u64>)> =
            std::collections::HashSet::default();
        let mut queue: Vec<(HirId, Vec<u64>)> = vec![(start, Vec::new())];
        while let Some((id, handled)) = queue.pop() {
            if !seen.insert((id, handled.clone())) {
                continue;
            }
            // Looked for in every loaded module, not in the one the
            // walk started from. A call into another module is where a
            // program of more than one file spends most of its edges,
            // and resolving it against a single module ended the walk
            // there without saying so: the answer came back empty and
            // read as nothing to report.
            let Some(func) = self.loaded_function(id) else {
                continue;
            };
            let func: &HirFunction = &func;
            let name = func.name.resolve_global().unwrap_or_default();

            // A handler this function opens covers what it calls. The
            // scope is regional and this is not, so a perform outside
            // the scope in the same function is missed. That is the
            // direction to be wrong in: the alternative reports the
            // ordinary shape, a scope opened around the performs it is
            // there for, as an error.
            let mut handled = handled;
            for eid in self.effects_handled_by(func) {
                if !handled.contains(&eid) {
                    handled.push(eid);
                }
            }
            handled.sort_unstable();

            for (eid, ename) in self.stateful_effects_of(&name) {
                if handled.contains(&eid) {
                    continue;
                }
                if !out.iter().any(|(existing, _)| *existing == eid) {
                    out.push((eid, ename));
                }
            }
            for block in func.blocks.values() {
                for inst in &block.instructions {
                    if let crate::hir::HirInstruction::Call {
                        callee: crate::hir::HirCallable::Function(callee),
                        ..
                    } = inst
                    {
                        queue.push((*callee, handled.clone()));
                    }
                }
            }
        }
        out
    }

    /// The effects `func` pushes a handler frame for.
    ///
    /// A `with` scope lowers to a push of the handler's op table, so a
    /// function that opens one has supplied a frame its callees can
    /// find and does not need one from its own caller.
    fn effects_handled_by(&self, func: &crate::hir::HirFunction) -> Vec<u64> {
        let mut out = Vec::new();
        for block in func.blocks.values() {
            for inst in &block.instructions {
                let crate::hir::HirInstruction::Call { callee, args, .. } = inst else {
                    continue;
                };
                let crate::hir::HirCallable::Symbol(sym) = callee else {
                    continue;
                };
                if sym != "__zyntax_effect_push_handler" {
                    continue;
                }
                // The pushed effect is the first argument, a constant
                // the `with` lowering wrote.
                let Some(first) = args.first() else { continue };
                if let Some(crate::hir::HirValueKind::Constant(k)) =
                    func.values.get(first).map(|v| &v.kind)
                {
                    if let Some(eid) = constant_as_u64(k) {
                        if !out.contains(&eid) {
                            out.push(eid);
                        }
                    }
                }
            }
        }
        out
    }

    pub fn try_handler_push_info(
        &self,
        handler: &str,
    ) -> Result<(String, u64, usize, u64, bool), String> {
        let modules = self.loaded_modules();
        if modules.is_empty() {
            return Err("no module has been compiled yet".to_string());
        }
        let suffix = format!("::{handler}");
        // The module it was found in comes with it: the effect it names
        // and its op-table global are that module's, not the newest
        // one's.
        let mut matched: Option<(&crate::hir::HirEffectHandler, String, &HirModule)> = None;
        // Across every loaded module, not just the newest. A handler
        // declared in one module and pushed after another has loaded
        // was reported as absent from the program that declares it.
        'search: for module in &modules {
            for h in module.handlers.values() {
                let Some(name) = h.name.resolve_global() else {
                    continue;
                };
                if name == handler {
                    matched = Some((h, name, module));
                    break 'search;
                }
                if name.ends_with(&suffix) {
                    if let Some((_, first, _)) = &matched {
                        if first != &name {
                            return Err(format!(
                                "`{handler}` is ambiguous: `{first}` and `{name}` both match; \
                                 qualify it"
                            ));
                        }
                    }
                    matched = Some((h, name, module));
                }
            }
        }
        let (h, resolved, module) =
            matched.ok_or_else(|| format!("no handler named `{handler}` in the loaded program"))?;
        let effect = module.effects.get(&h.effect_id).ok_or_else(|| {
            format!(
                "handler `{resolved}` names effect {:?}, which is not in the module",
                h.effect_id
            )
        })?;
        let mut async_mask = 0u64;
        for (idx, op) in effect.operations.iter().enumerate().take(64) {
            if h.implementations
                .iter()
                .any(|i| i.op_name == op.name && i.is_async)
            {
                async_mask |= 1u64 << idx;
            }
        }
        let table_name = format!("$optable${resolved}");
        let gid = module
            .globals
            .iter()
            .find(|(_, g)| g.name.as_str() == Some(table_name.as_str()))
            .map(|(id, _)| *id)
            .ok_or_else(|| format!("handler `{resolved}` has no `{table_name}` global"))?;
        let (addr, _size) = self
            .cranelift
            .with_lock(|be| be.global_data_addr(gid))
            .ok_or_else(|| {
                format!(
                    "`{table_name}` ({gid:?}) is in the module but was never declared to the \
                     backend, so it has no address. A JIT rebuild clears the backend's global \
                     map; anything installed before it needs recompiling."
                )
            })?;
        Ok((
            resolved,
            h.effect_id.as_u32() as u64,
            addr as usize,
            async_mask,
            !h.state_fields.is_empty(),
        ))
    }

    /// Current native-code pointer for `func_id`, or `None` if unknown.
    pub fn get_function_pointer(&self, func_id: HirId) -> Option<*const u8> {
        self.promoted_function_pointer(func_id).or_else(|| {
            // Explicit native-pointer consumers (fibers, effects, host
            // exports) still need an address before a bead is hot: a
            // lazy function's stub, made now if it has none.
            self.cranelift.with_lock(|be| be.entry_or_stub(func_id))
        })
    }

    /// The reload cell holding `func_id`'s current entry. The cell is stable
    /// for the process and changes atomically as the function promotes or
    /// reloads, so foreign callers do not retain an interpreter stub or an
    /// older compiled tier.
    pub fn function_cell(&self, func_id: HirId) -> Option<*const AtomicUsize> {
        self.functions.contains_key(&func_id).then(|| {
            let key = self.cranelift.with_lock(|backend| backend.reload_key());
            crate::reload::call_cell_addr(key, func_id) as *const AtomicUsize
        })
    }

    /// A pointer installed by beadie, excluding the unpromoted baseline.
    pub fn promoted_function_pointer(&self, func_id: HirId) -> Option<*const u8> {
        self.functions
            .get(&func_id)
            .and_then(|e| e.bound.bead().compiled())
            .map(|p| p as *const u8)
    }

    /// HIR context for an interpreter entry, including direct callees.
    pub fn interpreter_module(&self, func_id: HirId) -> Option<Arc<HirModule>> {
        self.functions.get(&func_id).map(|e| Arc::clone(&e.module))
    }

    /// The native global slots interpreted code reads and writes.
    pub fn interpreter_globals(&self) -> Vec<(HirId, *mut u8)> {
        self.loaded_modules()
            .into_iter()
            .flat_map(|m| m.globals.keys().copied())
            .filter_map(|id| {
                self.cranelift
                    .with_lock(|be| be.global_data_addr(id))
                    .map(|(ptr, _)| (id, ptr as *mut u8))
            })
            .collect()
    }

    /// The native slot and size of each loaded module's error-flag global
    /// (`HirGlobal::error_flag`). A module that declares none has none; one
    /// that does keeps its own.
    /// The storage of every loaded module's global whose name starts with
    /// `prefix`, by name: one name may be in several modules.
    pub fn global_slots_named(&self, prefix: &str) -> Vec<(String, *mut u8)> {
        self.loaded_modules()
            .into_iter()
            .flat_map(|m| {
                m.globals
                    .iter()
                    .filter_map(|(id, global)| {
                        let name = global.name.resolve_global()?;
                        name.starts_with(prefix).then_some((name, *id))
                    })
                    .collect::<Vec<_>>()
            })
            .filter_map(|(name, id)| {
                self.cranelift
                    .with_lock(|be| be.global_data_addr(id))
                    .map(|(ptr, _)| (name, ptr as *mut u8))
            })
            .collect()
    }

    pub fn error_flag_slots(&self) -> Vec<(*mut u8, usize)> {
        self.error_flag_slots_of(self.loaded_modules())
    }

    /// Where the loaded modules stand, for [`Self::error_flag_slots_since`].
    fn loaded_mark(&self) -> LoadedMark {
        LoadedMark {
            loaded: self.loaded.len(),
            current: self
                .current_module
                .as_ref()
                .map_or(0, |m| Arc::as_ptr(m) as usize),
            moved: self.globals_moved,
        }
    }

    /// [`Self::error_flag_slots`] read once per module: only the slots
    /// of the modules loaded after `since` was taken, when nothing else
    /// has changed since, so the slots read then are where they were.
    /// Otherwise all of them. Says which, with the mark to pass next.
    pub fn error_flag_slots_since(
        &self,
        since: Option<LoadedMark>,
    ) -> (Vec<(*mut u8, usize)>, bool, LoadedMark) {
        let mark = self.loaded_mark();
        match since {
            Some(then)
                if then.moved == mark.moved
                    && then.current == mark.current
                    && then.loaded <= mark.loaded =>
            {
                let added = self.loaded[then.loaded..].iter().map(|l| &*l.module);
                (self.error_flag_slots_of(added), false, mark)
            }
            _ => (self.error_flag_slots(), true, mark),
        }
    }

    fn error_flag_slots_of<'a>(
        &self,
        modules: impl IntoIterator<Item = &'a HirModule>,
    ) -> Vec<(*mut u8, usize)> {
        modules
            .into_iter()
            .flat_map(|m| {
                m.globals
                    .iter()
                    .filter(|(_, global)| global.error_flag)
                    .map(|(id, _)| *id)
            })
            .filter_map(|id| {
                self.cranelift
                    .with_lock(|be| be.global_data_addr(id))
                    .map(|(ptr, size)| (ptr as *mut u8, size))
            })
            .collect()
    }

    /// Entry callback for the bytecode interpreter: ticks the function's
    /// bead as a native call would and hands back the native entry once
    /// there is one. See [`InterpreterBinding`].
    pub fn interpreter_tick_callback(
        &self,
        func_id: HirId,
    ) -> Option<Box<dyn FnMut() -> Option<*const u8> + Send>> {
        self.binding_parts().tick_callback(func_id)
    }

    /// The body the interpreter runs for each lazy function. See
    /// [`InterpreterBinding`].
    pub fn interpreter_body_source(
        &self,
    ) -> Box<dyn FnMut(HirId) -> Option<Arc<HirFunction>> + Send> {
        self.binding_parts().body_source()
    }

    /// What the interpreter tells when the first frame run from a body
    /// [`Self::interpreter_body_source`] gave returns. See
    /// [`InterpreterBinding`].
    pub fn interpreter_frame_exit_hook(&self) -> Box<dyn FnMut(HirId) -> bool + Send> {
        self.binding_parts().frame_exit_hook()
    }

    /// The module function behind a code address. See
    /// [`InterpreterBinding`].
    pub fn interpreter_address_source(&self) -> Box<dyn Fn(usize) -> Option<HirId> + Send + Sync> {
        self.binding_parts().address_source()
    }

    /// The interpreter's bridge into native code. See
    /// [`InterpreterBinding`].
    #[allow(clippy::type_complexity)]
    pub fn interpreter_bridge(
        &self,
    ) -> (
        Box<dyn FnMut(&crate::hir_interp::NativeSig) -> Option<*const u8> + Send>,
        Box<dyn Fn(HirId) -> Option<*const u8> + Send + Sync>,
        Box<dyn Fn(HirId) -> Option<u64> + Send + Sync>,
    ) {
        self.binding_parts().bridge()
    }

    /// Everything an interpreter needs to run the loaded functions as
    /// they stand now: runtime symbols (typed where `typed` names one),
    /// global slots, an entry callback for each of `ticks`, bodies,
    /// addresses and the bridge into native code. Bound into the
    /// runtime's interpreter and into those native calls enter.
    /// Bound in the same time however much is loaded: the parts share
    /// the backend's view of the loaded functions, global slots and tick
    /// callbacks are found as the interpreter first needs them, and the
    /// symbol table is made again only once more symbols are registered.
    pub fn interpreter_binding(
        &self,
        typed: Arc<std::collections::HashMap<String, crate::zrtl::ZrtlSymbolSig>>,
    ) -> InterpreterBinding {
        InterpreterBinding {
            parts: Arc::new(self.binding_parts()),
            symbols: self.shared_symbols(typed),
            globals_moved: self.globals_moved,
        }
    }

    /// The runtime symbols, typed where `typed` names one, as one table
    /// interpreters share and build on their first lookup.
    fn shared_symbols(
        &self,
        typed: Arc<std::collections::HashMap<String, crate::zrtl::ZrtlSymbolSig>>,
    ) -> Arc<crate::hir_interp::SharedSymbols> {
        use crate::hir_interp::SymbolEntry;
        let count = self
            .runtime_symbols
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .len();
        let signatures = Arc::as_ptr(&typed) as usize;
        let mut cached = self
            .shared_symbols
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if let Some((n, sigs, shared)) = cached.as_ref()
            && *n == count
            && *sigs == signatures
        {
            return Arc::clone(shared);
        }
        let registered = Arc::clone(&self.runtime_symbols);
        let symbols: Box<dyn FnOnce() -> HashMap<String, SymbolEntry> + Send> =
            Box::new(move || {
                let registered = registered.read().unwrap_or_else(|e| e.into_inner());
                registered
                    .iter()
                    .map(|s| {
                        let sig = typed.get(&s.name).copied();
                        let entry = SymbolEntry {
                            ptr: s.ptr as *const u8,
                            param_count: sig.map_or(0, |sig| sig.param_count),
                            sig,
                        };
                        (s.name.clone(), entry)
                    })
                    .collect()
            });
        let shared = Arc::new(std::sync::LazyLock::new(symbols));
        *cached = Some((count, signatures, Arc::clone(&shared)));
        shared
    }

    /// Change which functions an interpreter's calls tick, as the host
    /// names them: `added` ticked from now on, `removed` no longer.
    pub fn set_ticked_functions(
        &self,
        added: impl IntoIterator<Item = HirId>,
        removed: impl IntoIterator<Item = HirId>,
    ) {
        let mut view = self.binding_view.write().unwrap_or_else(|e| e.into_inner());
        for id in removed {
            view.ticked.remove(&id);
        }
        view.ticked.extend(added);
    }

    /// Bring the binding view's entries for `ids` up to date with the
    /// backend's: added, changed, or gone.
    fn publish_bindings<'a>(&self, ids: impl IntoIterator<Item = &'a HirId>) {
        let mut view = self.binding_view.write().unwrap_or_else(|e| e.into_inner());
        for id in ids {
            match self.functions.get(id) {
                Some(entry) => {
                    view.by_bead.insert(entry.bead_id, *id);
                    view.functions.insert(*id, BoundFunction::of(entry));
                }
                None => {
                    if let Some(gone) = view.functions.remove(id) {
                        view.by_bead.remove(&gone.bead_id);
                    }
                }
            }
        }
    }

    /// Make the binding view anew from the backend, after a change that
    /// touches every function, and let interpreters remake the
    /// callbacks they made from it.
    fn publish_all_bindings(&mut self) {
        let mut view = self.binding_view.write().unwrap_or_else(|e| e.into_inner());
        view.functions = self
            .functions
            .iter()
            .map(|(id, entry)| (*id, BoundFunction::of(entry)))
            .collect();
        view.by_bead = view
            .functions
            .iter()
            .map(|(id, f)| (f.bead_id, *id))
            .collect();
        view.lazy = self.lazy.clone();
        view.finished = self.finished.clone();
        drop(view);
        self.binding_generation += 1;
    }

    /// The loaded functions as the interpreter's bindings see them.
    fn binding_parts(&self) -> BindingParts {
        BindingParts {
            callbacks: Arc::downgrade(&self.callbacks),
            view: Arc::clone(&self.binding_view),
            generation: self.binding_generation,
            cranelift: Arc::clone(&self.cranelift),
            #[cfg(feature = "llvm-backend")]
            llvm: self.llvm.as_ref().map(Arc::clone),
            tier2_backend: self.config.tier2_backend,
            verbosity: self.config.verbosity,
            baseline_threshold: self.config.baseline_threshold,
            enable_osr: self.config.enable_osr,
            adapter: Arc::clone(&self.adapter),
            optimized_bodies: Arc::clone(&self.optimized_bodies),
            interp_bodies: Arc::clone(&self.interp_bodies),
            make_interp_body: self.make_interp_body.clone(),
            compile_queue: self.compile_queue.clone(),
            first_compiles: Arc::clone(&self.first_compiles),
            reload_key: self.cranelift.with_lock(|be| be.reload_key()),
        }
    }

    /// Record an invocation. Drives tier promotion via beadie.
    pub fn record_call(&self, func_id: HirId) {
        let entry = match self.functions.get(&func_id) {
            Some(e) => e,
            None => return,
        };

        // The map entry is stable for this function's generation, so host
        // dispatch only touches atomics. Beadie counts independently.
        record_profile_sample(
            &entry.profile_counter,
            &entry.profile_calls,
            self.config.profile_config.sample_rate,
        );

        // Build a closure beadie can call from any tier broker thread. The
        // body is looked up when a compile needs it, not per call.
        let swapped = entry.function.clone();
        let bodies = Arc::clone(&self.optimized_bodies);
        let lazy = self.lazy.contains(&func_id);
        let module_arc = Arc::clone(&entry.module);
        let body_source = entry.body_source.clone();
        let bead_id = entry.bead_id;
        let cranelift = Arc::clone(&self.cranelift);
        #[cfg(feature = "llvm-backend")]
        let llvm = self.llvm.as_ref().map(Arc::clone);
        let tier2_backend = self.config.tier2_backend;
        let verbosity = self.config.verbosity;

        let closure = move |tier_idx: usize, bead: &Arc<Bead>| -> *mut () {
            let Some(func_arc) = tier_body(
                func_id,
                bead_id,
                swapped.as_ref(),
                &bodies,
                lazy,
                &module_arc,
                body_source.as_ref(),
            ) else {
                return ptr::null_mut();
            };
            compile_at_tier(
                tier_idx,
                bead,
                func_id,
                bead_id,
                &func_arc,
                &module_arc,
                &cranelift,
                #[cfg(feature = "llvm-backend")]
                llvm.as_ref(),
                tier2_backend,
                verbosity,
            )
        };

        // We only care about side-effects (queueing a promotion); the return
        // value of `on_invoke` is the current code pointer, which we already
        // exposed via `get_function_pointer`.
        let _ = self.adapter.on_invoke(&entry.bound, closure);
    }

    /// Force-recompile `func_id` at `target_tier`, bypassing thresholds.
    /// Install the handler for a tier-0 function asking for the top tier
    /// because it holds a resumable loop.
    ///
    /// It jumps straight there rather than one tier per call: a frame that
    /// is still running cannot supply the extra invocations the ladder
    /// needs, and the intermediate tier produces the same code as the one
    /// it is already in. Called once every function is registered, since
    /// the handler captures their beads.
    /// How a function left uncompiled gets its body: compiled at tier 0
    /// on the thread that called its stub, then published into its cell
    /// so the next call goes straight there. A function in `finished`
    /// went through the optimisers with the module and is compiled as
    /// it is; the rest were left as lowered and are optimised together
    /// on the first call to any of them.
    fn install_lazy_compiler(&mut self, lazy: &HashSet<HirId>, finished: &HashSet<HirId>) {
        let cranelift = Arc::clone(&self.cranelift);
        let optimized_bodies = Arc::clone(&self.optimized_bodies);
        let verbosity = self.config.verbosity;
        let tier2_backend = self.config.tier2_backend;
        #[cfg(feature = "llvm-backend")]
        let llvm = self.llvm.as_ref().map(Arc::clone);
        let by_bead: HashMap<u64, (HirId, TieredBound, Arc<HirModule>)> = self
            .functions
            .iter()
            .filter(|(id, _)| lazy.contains(id))
            .map(|(id, e)| (e.bead_id, (*id, e.bound.clone(), Arc::clone(&e.module))))
            .collect();
        let body_sources: HashMap<HirId, Arc<LazyModule>> = self
            .functions
            .iter()
            .filter(|(id, _)| lazy.contains(id))
            .filter_map(|(id, entry)| {
                entry
                    .body_source
                    .as_ref()
                    .map(|source| (*id, Arc::clone(source)))
            })
            .collect();
        let portable_ids = Arc::clone(&self.portable_ids);
        let reload_key = self.cranelift.with_lock(|be| be.reload_key());
        let lazy: HashSet<HirId> = lazy.difference(finished).copied().collect();
        let static_hot = self.static_hot_beads(&lazy);
        // Under an LLVM ladder each of these asks for promotion when its
        // baseline body is published, whichever body runs until then.
        #[cfg(feature = "llvm-backend")]
        if matches!(tier2_backend, Tier2Backend::LLVM) {
            for bead in &static_hot {
                osr::mark_promoted_statically(*bead);
            }
        }
        let finished = finished.clone();
        let done = Arc::clone(&self.first_compiles);
        // What the per-function finishing passes read from the module.
        let (externs, pure_fns) = match self.functions.values().next() {
            Some(e) => (
                crate::boxes::externs_of(&e.module),
                e.module
                    .functions
                    .iter()
                    .filter(|(_, f)| f.signature.is_pure)
                    .map(|(id, _)| *id)
                    .collect::<crate::hir::IdHashSet<HirId>>(),
            ),
            None => (HashMap::default(), crate::hir::IdHashSet::default()),
        };
        // The program's own bodies were left as lowered. Each is
        // optimised on its own at its first compile, in a scratch module
        // (see [`Scratch`]): a body optimised earlier is what a later one
        // inlines, and what the passes know about the module as a whole
        // is built once, since optimising a body changes none of it.
        let facts: Arc<Facts> = Arc::new(Facts {
            drop_policy: self.drop_policy,
            encoded: body_sources.clone(),
            ..Facts::default()
        });
        // The first body to be optimised asks for them: built beside the
        // rest of this module's compile, that asker finds them done, or
        // waits on the build under way rather than making its own.
        {
            let mut modules: Vec<Arc<HirModule>> = Vec::new();
            for (_, _, module) in by_bead.values() {
                if !modules.iter().any(|m| Arc::ptr_eq(m, module)) {
                    modules.push(Arc::clone(module));
                }
            }
            let facts = Arc::clone(&facts);
            let _ = std::thread::Builder::new()
                .name("zyntax-facts".into())
                .spawn(move || {
                    for module in &modules {
                        facts.of(module);
                    }
                });
        }
        let optimized: Arc<Scratches> = Arc::new(Scratches::default());
        self.scratches = Arc::clone(&optimized);
        let scratch_shared = Arc::clone(&optimized);
        // The queue is made after the closures below, which read it
        // through this cell once it exists.
        let queue_for_callees: Arc<Mutex<Option<Arc<CompileQueue>>>> = Arc::new(Mutex::new(None));
        let queue_cell = Arc::clone(&queue_for_callees);
        // Whether no compile waits for the worker, which would take a
        // scratch again.
        let quiet: Arc<dyn Fn() -> bool + Send + Sync> = {
            let queue = Arc::clone(&queue_for_callees);
            Arc::new(move || queue.lock().unwrap().as_ref().is_none_or(|q| q.quiet()))
        };
        // The optimised body outlives the baseline compile for the tier
        // above it; a ladder that ends at the baseline drops it then.
        #[cfg(feature = "llvm-backend")]
        let keeps_bodies = matches!(tier2_backend, Tier2Backend::LLVM);
        #[cfg(not(feature = "llvm-backend"))]
        let keeps_bodies = false;
        // The body every tier shares takes the baseline's counter vectors
        // under an LLVM ladder too: the baseline runs it until LLVM lands,
        // and a short run ends there. `ZYNTAX_LLVM_SCALAR_REDUCTIONS=1`
        // keeps reductions scalar for LLVM's own vectorizer instead; safe
        // to run with.
        let scalar_reductions = std::env::var_os("ZYNTAX_LLVM_SCALAR_REDUCTIONS").is_some();
        let run_opts = if keeps_bodies && scalar_reductions {
            crate::run_interp_safe_opts_cached
        } else {
            crate::run_interp_safe_opts_cached_for_cranelift
        };
        // What a body that arrived optimised (a linked snapshot's) still
        // needs, the module's own pass having skipped it: box readers to
        // loads, then what those loads let move. Incremental; never the
        // pipeline.
        let finish = {
            let externs = externs.clone();
            let pure_fns = pure_fns.clone();
            move |f: &mut HirFunction| {
                crate::opt_audit::note_finishing(f.id);
                let boxed = crate::boxes::run_function(f, &externs);
                if boxed.expanded + boxed.made + boxed.released + boxed.shared > 0 {
                    crate::licm::run(f);
                    crate::cse::eliminate_with(f, &pure_fns);
                }
            }
        };
        let finish: Arc<dyn Fn(&mut HirFunction) + Send + Sync> = Arc::new(finish);
        // The body of a lazy function as every tier runs it: the
        // interpreter, the baseline and the tier above compile one body,
        // so a frame in any of them can move to the next. Made in the
        // function's cell by the first call or compile to ask, whichever
        // comes first; any other asking meanwhile waits for it.
        self.optimized_bodies
            .add(by_bead.values().map(|(id, _, _)| *id));
        // `ZYNTAX_DISABLE_CALLEES_FIRST=1` optimises a body without first
        // optimising the callees it may inline; safe to run with.
        let callees_first = std::env::var_os("ZYNTAX_DISABLE_CALLEES_FIRST").is_none();
        let optimize_body = {
            let by_bead: HashMap<u64, (HirId, Arc<HirModule>)> = by_bead
                .iter()
                .map(|(bead, (id, _, module))| (*bead, (*id, Arc::clone(module))))
                .collect();
            let bead_of: HashMap<HirId, u64> =
                by_bead.iter().map(|(bead, (id, _))| (*id, *bead)).collect();
            let optimized_bodies = Arc::clone(&optimized_bodies);
            let optimized = Arc::clone(&optimized);
            let facts = Arc::clone(&facts);
            let finished = finished.clone();
            let lazy = lazy.clone();
            let finish = Arc::clone(&finish);
            let quiet = Arc::clone(&quiet);
            let body_sources = body_sources.clone();
            move |bead_id: u64| -> Option<Arc<HirFunction>> {
                let (func_id, module_arc) = by_bead.get(&bead_id)?;
                let cell = optimized_bodies.cell(*func_id)?;
                if let Some(body) = cell.get() {
                    return Some(Arc::clone(body));
                }
                let finished = finished.contains(func_id);
                if !(module_arc.functions.contains_key(func_id)
                    || body_sources.contains_key(func_id))
                    || (!finished && !lazy.contains(func_id))
                {
                    return None;
                }
                // The callees this body may inline are optimised first,
                // so it inlines what they run whichever was called first.
                // Only those outside its call cycle: a body waits on its
                // callees' cells, never on a caller's. Only off a waiting
                // caller's path: a first call takes the body it can have
                // now.
                if callees_first && !finished && ON_WARM_UP.with(|on| on.get()) {
                    let cache = facts.cache(module_arc);
                    let callees: Vec<HirId> = body_sources
                        .get(func_id)
                        .and_then(|s| {
                            s.with_function(*func_id, |f| f.direct_call_targets().collect())
                        })
                        .or_else(|| {
                            module_arc
                                .functions
                                .get(func_id)
                                .map(|f| f.direct_call_targets().collect())
                        })
                        .unwrap_or_default();
                    for callee in callees {
                        if callee == *func_id
                            || !lazy.contains(&callee)
                            || cache.shares_cycle(*func_id, callee)
                            || optimized_bodies.get(callee).is_some()
                        {
                            continue;
                        }
                        let small = body_sources
                            .get(&callee)
                            .and_then(|s| s.with_function(callee, crate::inline::may_inline))
                            .or_else(|| {
                                module_arc
                                    .functions
                                    .get(&callee)
                                    .map(crate::inline::may_inline)
                            })
                            .unwrap_or(false);
                        if small && let Some(bead) = bead_of.get(&callee) {
                            let _ = osr::lazy_optimized_body(*bead);
                        }
                    }
                }
                let _making =
                    crate::host_heap::lock(&cell.making).unwrap_or_else(|e| e.into_inner());
                let body = cell.made.get_or_init(|| {
                    if finished {
                        let mut f = body_sources
                            .get(func_id)
                            .and_then(|source| source.function(*func_id))
                            .or_else(|| module_arc.functions.get(func_id).cloned())
                            .expect("a finished lazy function has a body");
                        f.attributes.deferred = false;
                        finish(&mut f);
                        return Arc::new(f);
                    }
                    // The scratch is held until the body is in the cell's
                    // hands, so no other caller sees it half made.
                    let _using = optimized.enter(&*quiet);
                    let (scratch_key, mut scratch) = optimized.take(module_arc);
                    let reaching = web_time::Instant::now();
                    let before = scratch.module.functions.len();
                    scratch.reach(
                        [*func_id],
                        module_arc,
                        &body_sources,
                        &optimized_bodies,
                        &lazy,
                    );
                    if std::env::var_os("ZYNTAX_TRACE_LAZY").is_some() {
                        eprintln!(
                            "[lazy] scratch for {} took {} functions in {:.2} ms",
                            scratch
                                .module
                                .functions
                                .get(func_id)
                                .and_then(|f| f.name.resolve_global())
                                .unwrap_or_default(),
                            scratch.module.functions.len() - before,
                            reaching.elapsed().as_secs_f64() * 1e3,
                        );
                    }
                    if !scratch.done.contains(func_id) {
                        let f = scratch
                            .module
                            .functions
                            .get_mut(func_id)
                            .expect("the scratch is a copy of the function's module");
                        f.attributes.optimized = false;
                        f.attributes.deferred = false;
                        // `ZYNTAX_DUMP_HIR_DIR` gets the body before and
                        // after its own optimisation, as
                        // `fn-<name>-lowered.hir` and `fn-<name>-body.hir`.
                        if std::env::var_os("ZYNTAX_DUMP_HIR_DIR").is_some() {
                            let f = &scratch.module.functions[func_id];
                            let name = f.name.resolve_global().unwrap_or_default();
                            crate::hir_dump::dump_function_to_dir(
                                f,
                                &scratch.module,
                                &format!("{name}-lowered"),
                            );
                        }
                        run_opts(&mut scratch.module, &facts.cache(module_arc));
                        scratch.done.insert(*func_id);
                    }
                    let body = scratch
                        .module
                        .functions
                        .get_mut(func_id)
                        .expect("no pass removes a function");
                    body.attributes.optimized = true;
                    body.attributes.deferred = false;
                    if std::env::var_os("ZYNTAX_DUMP_HIR_DIR").is_some() {
                        let body = &scratch.module.functions[func_id];
                        let name = body.name.resolve_global().unwrap_or_default();
                        crate::hir_dump::dump_function_to_dir(
                            body,
                            &scratch.module,
                            &format!("{name}-body"),
                        );
                    }
                    let body = scratch.module.functions.shift_remove(func_id).unwrap();
                    // A released cell can ask for this body again; its
                    // next scratch copy must run the pipeline if uncached.
                    scratch.done.remove(func_id);
                    optimized.put(scratch_key, scratch);
                    Arc::new(body)
                });
                Some(Arc::clone(body))
            }
        };
        let optimize_body: Arc<dyn Fn(u64) -> Option<Arc<HirFunction>> + Send + Sync> =
            Arc::new(optimize_body);
        // The interpreter asks for a body before its first run of it.
        self.callbacks.set_lazy_optimizer({
            let optimize_body = Arc::clone(&optimize_body);
            move |bead_id| optimize_body(bead_id)
        });
        // A function of the module's making that is not in it, an
        // outlined resume point. Cut from a body already through the
        // pipeline, it takes what the cut calls for alone: the finishing
        // passes a body that arrived optimised takes, and the cleanup of
        // the entry the cut made. Cut from a lowered body, it is
        // optimised in the same scratch, alongside the bodies it may
        // inline, and taken out again.
        self.optimize_extra = Some(Arc::new({
            let by_bead: HashMap<u64, Arc<HirModule>> = by_bead
                .iter()
                .map(|(bead, (_, _, module))| (*bead, Arc::clone(module)))
                .collect();
            let optimized = Arc::clone(&optimized);
            let facts = Arc::clone(&facts);
            let optimized_bodies = Arc::clone(&optimized_bodies);
            let finish = Arc::clone(&finish);
            let lazy = lazy.clone();
            let quiet = Arc::clone(&quiet);
            let body_sources = body_sources.clone();
            move |bead_id: u64, mut f: HirFunction, already_optimized: bool| -> HirFunction {
                if already_optimized {
                    finish(&mut f);
                    crate::cfg_simplify::run(&mut f);
                    crate::phi_prune::run_function(&mut f);
                    f.attributes.optimized = false;
                    f.attributes.deferred = false;
                    return f;
                }
                let Some(module_arc) = by_bead.get(&bead_id) else {
                    return f;
                };
                let _using = optimized.enter(&*quiet);
                let (scratch_key, mut scratch) = optimized.take(module_arc);
                let callees: Vec<HirId> = f.direct_call_targets().collect();
                scratch.reach(callees, module_arc, &body_sources, &optimized_bodies, &lazy);
                let id = f.id;
                scratch.module.functions.insert(id, f);
                run_opts(&mut scratch.module, &facts.cache(module_arc));
                // No pass removes a function, so it is there to take back.
                let mut f = scratch
                    .module
                    .functions
                    .shift_remove(&id)
                    .expect("the function optimised is still in the scratch module");
                f.attributes.optimized = false;
                f.attributes.deferred = false;
                optimized.put(scratch_key, scratch);
                f
            }
        }));
        // The body the interpreter runs before the first compile: the
        // module's as lowered, with the release pass alone run over it,
        // so its first runs free what they allocate as its optimised
        // body will. The rest of the pipeline waits for a call that
        // proves the function worth it.
        self.make_interp_body = Some(Arc::new({
            let by_bead: HashMap<u64, (HirId, Arc<HirModule>)> = by_bead
                .iter()
                .map(|(bead, (id, _, module))| (*bead, (*id, Arc::clone(module))))
                .collect();
            let facts = Arc::clone(&facts);
            let body_sources = body_sources.clone();
            move |bead_id: u64| -> Option<Arc<HirFunction>> {
                #[cfg(feature = "allocation-audit")]
                let _allocations = crate::allocation_audit::Scope::enter(
                    crate::allocation_audit::Phase::InterpBody,
                );
                let (func_id, module_arc) = by_bead.get(&bead_id)?;
                let mut f = body_sources
                    .get(func_id)
                    .and_then(|source| source.function(*func_id))
                    .or_else(|| module_arc.functions.get(func_id).cloned())?;
                f.attributes.optimized = false;
                f.attributes.deferred = false;
                crate::drop_insert::run_function_with(&mut f, &facts.of(module_arc));
                // `ZYNTAX_DUMP_HIR_DIR` gets the body the interpreter runs
                // as `fn-<name>-interp.hir`.
                if std::env::var_os("ZYNTAX_DUMP_HIR_DIR").is_some() {
                    let name = f.name.resolve_global().unwrap_or_default();
                    crate::hir_dump::dump_function_to_dir(
                        &f,
                        module_arc,
                        &format!("{name}-interp"),
                    );
                }
                Some(Arc::new(f))
            }
        }));
        // What compiling a function on its first call does, once off the
        // caller's stack.
        let bead_of: HashMap<HirId, u64> =
            by_bead.iter().map(|(b, (id, _, _))| (*id, *b)).collect();
        let published_beads: HashMap<u64, TieredBound> = by_bead
            .iter()
            .map(|(bead, (_, bound, _))| (*bead, bound.clone()))
            .collect();
        let published = Arc::clone(&done);
        let held_promotions = Arc::clone(&self.held_promotions);
        let quick_baseline = QuickBaseline {
            lazy: lazy.clone(),
            interp_bodies: Arc::clone(&self.interp_bodies),
            make_interp_body: self.make_interp_body.clone(),
            cells: Mutex::new(HashMap::default()),
            published_at: Mutex::new(HashMap::default()),
        };
        // `quick`: the caller is a stub, off the warm-up threads, and
        // takes a quick baseline for a loop-free function. A call
        // without it that finds a quick baseline replaces it.
        let compile_lazy_function = move |bead_id: u64, quick: bool| -> *const u8 {
            let trace = std::env::var_os("ZYNTAX_TRACE_LAZY").is_some();
            // The quick baseline this compile replaces.
            let mut replacing: Option<usize> = None;
            let mut began = false;
            {
                let (first, published) = &*done;
                let mut table = first.lock().unwrap();
                let waited = web_time::Instant::now();
                let mut did_wait = false;
                loop {
                    match table.get(&bead_id) {
                        Some(Some((entry, true))) if !quick => {
                            replacing = Some(*entry);
                            break;
                        }
                        Some(Some((entry, _))) => {
                            if trace && did_wait {
                                eprintln!(
                                    "[lazy] {} waited {:.2} ms for bead {bead_id}",
                                    std::thread::current().name().unwrap_or("?"),
                                    waited.elapsed().as_secs_f64() * 1e3
                                );
                            }
                            return *entry as *const u8;
                        }
                        Some(None) => {
                            did_wait = true;
                            drop(table);
                            // The table's lock stays inside the region,
                            // whose end can wait for a collection.
                            crate::host_heap::blocking(|| {
                                let table = first.lock().unwrap();
                                let under_way =
                                    |t: &mut HashMap<_, _>| matches!(t.get(&bead_id), Some(None));
                                drop(published.wait_while(table, under_way).unwrap());
                            });
                            table = first.lock().unwrap();
                        }
                        None => {
                            table.insert(bead_id, None);
                            began = true;
                            break;
                        }
                    }
                }
            }
            if began || replacing.is_some() {
                crate::profiling::install_trace(format_args!(
                    "compile begin bead={bead_id} quick={quick}"
                ));
            }
            // Whatever this compile comes to, the mark is replaced and
            // the waiters woken. A replacement that fails leaves the
            // quick baseline where it is.
            let publish = |entry: usize, quick: bool| {
                let (table, published) = &*done;
                let mut table = table.lock().unwrap();
                if entry == 0 {
                    if replacing.is_none() {
                        table.remove(&bead_id);
                    }
                } else {
                    table.insert(bead_id, Some((entry, quick)));
                    osr::set_published_entry(bead_id, entry);
                }
                published.notify_all();
                drop(table);
                crate::profiling::install_trace(format_args!(
                    "compile end bead={bead_id} quick={quick} code={}",
                    entry != 0
                ));
                entry as *const u8
            };
            let Some((func_id, bound, module_arc)) = by_bead.get(&bead_id) else {
                if trace {
                    eprintln!("[lazy] bead {bead_id} is not a function this compiler knows");
                }
                return publish(0, false);
            };
            // A function placed from its snapshot's machine code after the
            // compile was asked for has its code: a callee asked for ahead
            // of the module's placement, say.
            if replacing.is_none()
                && let Some(entry) = bound.bead().compiled()
            {
                if trace {
                    eprintln!("[lazy] bead {bead_id} has code already");
                }
                return publish(entry as usize, false);
            }
            let lazy_started = web_time::Instant::now();
            // Finished library bodies need only their finishing passes;
            // the same decoded body feeds scheduling and compilation.
            // Optimised before this compile asked: the call waits on no
            // pipeline for it.
            let ready = optimized_bodies.get(*func_id).is_some();
            let prepared = optimized_bodies.get(*func_id).or_else(|| {
                finished
                    .contains(func_id)
                    .then(|| optimize_body(bead_id))
                    .flatten()
            });
            // What this function calls will be called from its native code
            // as soon as it runs, through stubs that compile on the spot:
            // asked of the worker now, so they are compiled first. Not
            // what a library function only takes the address of: a
            // library builder fills a whole table with functions the
            // program may never call. Nor a cold callee.
            let queue = queue_for_callees.lock().unwrap().clone();
            if let Some(queue) = &queue
                && replacing.is_none()
            {
                let closures = !finished.contains(func_id);
                let scan = |f: &HirFunction| direct_lazy_callees(f, closures, &bead_of);
                let callees = prepared
                    .as_deref()
                    .map(scan)
                    .or_else(|| {
                        body_sources
                            .get(func_id)
                            .and_then(|s| s.with_function(*func_id, scan))
                    })
                    .or_else(|| module_arc.functions.get(func_id).map(scan))
                    .unwrap_or_default();
                for callee in callees {
                    let Some((callee_id, bound, module)) = by_bead.get(&callee) else {
                        continue;
                    };
                    if bound.bead().compiled().is_some()
                        || module
                            .functions
                            .get(callee_id)
                            .is_some_and(|f| f.attributes.cold)
                    {
                        continue;
                    }
                    queue.request_compile(callee, None);
                }
            }
            let optimized = prepared.is_some();
            if quick
                && !optimized
                && let Some(queue) = &queue
                && let Some(body) = quick_baseline.body(bead_id, *func_id, module_arc)
            {
                let cell = crate::reload::call_target(reload_key, *func_id);
                let entry = compile_at_tier(
                    0,
                    bound.bead(),
                    *func_id,
                    bead_id,
                    &body,
                    module_arc,
                    &cranelift,
                    #[cfg(feature = "llvm-backend")]
                    llvm.as_ref(),
                    tier2_backend,
                    verbosity,
                );
                if !entry.is_null() {
                    // The backend publishes what it compiles to the cell;
                    // the cell gets back the stub it held.
                    if cell != 0 {
                        crate::reload::replace_call_target(
                            reload_key,
                            *func_id,
                            entry as usize,
                            cell,
                        );
                    }
                    quick_baseline.cells.lock().unwrap().insert(bead_id, cell);
                    bound.bead().eager_install(entry);
                    if trace {
                        quick_baseline.note_published(bead_id);
                    }
                    publish(entry as usize, true);
                    release_interp_body(&quick_baseline.interp_bodies, *func_id);
                    queue.request_replacement(bead_id);
                    if trace {
                        eprintln!(
                            "[lazy] quick baseline {} in {:.2} ms on {}",
                            body.name.resolve_global().unwrap_or_default(),
                            lazy_started.elapsed().as_secs_f64() * 1e3,
                            std::thread::current().name().unwrap_or("?")
                        );
                    }
                    return entry as *const u8;
                }
                // What the backend refused as lowered goes through the
                // pipeline below.
            }
            let Some(body) = prepared.or_else(|| optimize_body(bead_id)) else {
                if trace {
                    eprintln!("[lazy] bead {bead_id} ({func_id:?}) has no body to compile");
                }
                return publish(0, false);
            };
            let body_at = lazy_started.elapsed();
            let cell_before = crate::reload::call_target(reload_key, *func_id);
            let entry = compile_at_tier(
                0,
                bound.bead(),
                *func_id,
                bead_id,
                &body,
                module_arc,
                &cranelift,
                #[cfg(feature = "llvm-backend")]
                llvm.as_ref(),
                tier2_backend,
                verbosity,
            );
            let compiled_at = lazy_started.elapsed();
            if entry.is_null() {
                if trace {
                    eprintln!(
                        "[lazy] {} did not compile",
                        body.name.resolve_global().unwrap_or_default()
                    );
                }
                return publish(0, false);
            }
            match replacing {
                // What a tier above installed meanwhile stays: a cell
                // that held neither the stub nor the quick code gets
                // back what the backend's publication of this compile
                // replaced.
                Some(quick_entry) => {
                    let stub = quick_baseline.cells.lock().unwrap().remove(&bead_id);
                    if cell_before != 0 && cell_before != quick_entry && Some(cell_before) != stub {
                        crate::reload::replace_call_target(
                            reload_key,
                            *func_id,
                            entry as usize,
                            cell_before,
                        );
                    } else if let Some(stub) = stub {
                        crate::reload::replace_call_target(
                            reload_key,
                            *func_id,
                            stub,
                            entry as usize,
                        );
                    }
                    if bound.bead().compiled() == Some(quick_entry as *mut ()) {
                        bound.bead().swap_compiled(entry);
                    }
                }
                None => {
                    crate::reload::set_call_target(reload_key, *func_id, entry as usize);
                    bound.bead().eager_install(entry);
                }
            }
            publish(entry as usize, false);
            // A promotion held for the quick baseline goes ahead now
            // that its optimised body exists. Taken after the publish,
            // so a request made since found the replacement and went
            // ahead on its own.
            let held = held_promotions.lock().unwrap().remove(&bead_id);
            if replacing.is_some()
                && let Some(from) = held
            {
                osr::run_promotion(bead_id, from);
            }
            if keeps_bodies && static_hot.contains(&bead_id) {
                promote_static_hot(bead_id, &body);
            }
            // Calls from here on run the code. A frame still interpreting
            // holds the body it runs, and finds it by that, so the interp
            // body goes. A ladder that ends here had its last reader of
            // the optimised body in this compile, but for a caller
            // optimised later that inlines it.
            release_interp_body(&quick_baseline.interp_bodies, *func_id);
            if !keeps_bodies && !kept_for_inlining(&body) {
                optimized_bodies.release(*func_id, &body);
            }
            // `ZYNTAX_TRACE_LAZY=1` names each first-call compile with
            // the time it took, the wait for the backend included, what
            // kind of body it was, whether the snapshot's machine code
            // held it, and the thread that did it; and each quick
            // baseline replaced, with how long it served.
            if trace {
                let name = body.name.resolve_global().unwrap_or_default();
                if let Some(since) = quick_baseline.published_since(bead_id) {
                    eprintln!(
                        "[lazy] replaced quick baseline {name} {:.2} ms after it was published",
                        since.as_secs_f64() * 1e3
                    );
                }
                let kind = if finished.contains(func_id) {
                    "finished"
                } else if osr::find_loop_headers(&body).is_empty() {
                    if ready {
                        "loop-free, ready"
                    } else {
                        "loop-free"
                    }
                } else if ready {
                    "loops, ready"
                } else {
                    "loops"
                };
                let image = match portable_ids.get() {
                    Some(ids) if ids.contains(func_id) => ", in the image",
                    Some(_) => ", not in the image",
                    None => "",
                };
                eprintln!(
                    "[lazy] compiled {name} in {:.2} ms (body {:.2}, compile {:.2}, {kind}{image}) on {}",
                    lazy_started.elapsed().as_secs_f64() * 1e3,
                    body_at.as_secs_f64() * 1e3,
                    (compiled_at - body_at).as_secs_f64() * 1e3,
                    std::thread::current().name().unwrap_or("?")
                );
            }
            entry as *const u8
        };
        let compile_lazy_function = Arc::new(compile_lazy_function);

        // The compile workers: what the program's own profile asks for,
        // a loop or a function that is warm or hot, nothing else. They
        // stand idle otherwise, so a request is taken at once, and the
        // program is never made to wait behind a compile it did not
        // ask for. More than one take requests side by side; Cranelift's
        // own compile runs outside the backend's lock, so their compiles
        // overlap. `ZYNTAX_DISABLE_WARM_UP=1` leaves every compile to the
        // asking thread; safe to run with.
        if std::env::var_os("ZYNTAX_DISABLE_WARM_UP").is_none() {
            // A compile after the first retires the workers before it,
            // which served the module as it then was: told to stop and
            // woken, they leave on their own.
            if let Some(queue) = self.compile_queue.take() {
                self.warm_up_stop
                    .store(true, std::sync::atomic::Ordering::Release);
                queue.wake();
                self.warm_up_stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
            }
            let workers = compile_workers();
            let stop = Arc::clone(&self.warm_up_stop);
            let queue = Arc::new(CompileQueue::new(Arc::clone(&stop), workers));
            self.callbacks.set_compile_workers_present(true);
            self.compile_queue = Some(Arc::clone(&queue));
            self.binding_generation += 1;
            *queue_cell.lock().unwrap() = Some(Arc::clone(&queue));
            // Quick baselines the workers before these had not replaced.
            for (bead_id, compiled) in self.first_compiles.0.lock().unwrap().iter() {
                if let Some((_, true)) = compiled {
                    queue.request_replacement(*bead_id);
                }
            }
            self.warm_up.clear();
            for _ in 0..workers {
                let compile = Arc::clone(&compile_lazy_function);
                let stop = Arc::clone(&stop);
                let worker_queue = Arc::clone(&queue);
                let scratch_shared = Arc::clone(&scratch_shared);
                let entry = HeapEntry::new(Arc::clone(&stop));
                let worker_entry = Arc::clone(&entry);
                let spawned = std::thread::Builder::new()
                    .name("zyntax-warm-up".into())
                    .stack_size(16 << 20)
                    .spawn(move || {
                        let (queue, entry) = (worker_queue, worker_entry);
                        let mut heap = crate::host_heap::ThreadGuard::enter();
                        if !entry.end() {
                            return;
                        }
                        ON_WARM_UP.with(|on| on.set(true));
                        let mut in_job = false;
                        loop {
                            if stop.load(std::sync::atomic::Ordering::Acquire) {
                                return;
                            }
                            if !in_job {
                                queue.enter_job();
                                in_job = true;
                            }
                            match queue.take() {
                                Some(Job::Promote(bead_id, site, false)) => {
                                    queue.run_promotions(bead_id, site);
                                }
                                Some(Job::Promote(bead_id, site, true)) => {
                                    let _busy = BaselineBusy::enter();
                                    osr::run_promotion(bead_id, osr::Requester::Compiled { site });
                                }
                                Some(Job::Compile(bead_id, count, at)) => {
                                    crate::profiling::install_trace(format_args!(
                                        "take bead={bead_id} queued {:.3} ms",
                                        at.elapsed().as_secs_f64() * 1e3
                                    ));
                                    if queue.still_wanted(bead_id, count, at) {
                                        // A request the program's own calls
                                        // made is demand; a callee asked for
                                        // ahead of its first call is not.
                                        let _busy = count.map(|_| BaselineBusy::enter());
                                        compile(bead_id, false);
                                    } else if std::env::var_os("ZYNTAX_TRACE_LAZY").is_some() {
                                        eprintln!(
                                            "[lazy] dropped compile of bead {bead_id}: no calls since"
                                        );
                                    }
                                }
                                None => {
                                    // Nothing waits: the scratch modules the
                                    // program's functions are optimised in are
                                    // let go once no worker uses one, and made
                                    // again if asked.
                                    scratch_shared.release_if_unused();
                                    queue.leave_job();
                                    in_job = false;
                                    // Between jobs the worker has compiler
                                    // state alone, in its frames and its
                                    // thread locals: it runs no program code.
                                    let more = heap.idle(|| {
                                        while !queue.has_request() && !scratch_shared.unused() {
                                            if stop.load(std::sync::atomic::Ordering::Acquire) {
                                                return None;
                                            }
                                            queue.wait();
                                        }
                                        entry.begin().then_some(())
                                    });
                                    if more.is_none() || !entry.end() {
                                        return;
                                    }
                                }
                            }
                        }
                    });
                match spawned {
                    Ok(handle) => self.warm_up.push(WarmUpThread { handle, entry }),
                    // A worker never started is never idle.
                    Err(_) => queue.retire_worker(),
                }
            }
        }

        // `ZYNTAX_DISABLE_QUICK_BASELINE=1` gives every first call the
        // optimised body; safe to run with.
        let quick_off = std::env::var_os("ZYNTAX_DISABLE_QUICK_BASELINE").is_some();
        // The stub runs on whatever stack the first call was made from,
        // which may be a fiber's, far too small for a compile. The
        // compile runs on a thread with room and the caller waits. A
        // pointer taken before the entry was published reaches the
        // stub again: the entry is answered from the table then, with
        // no thread. The caller waits in a region, and the thread, which
        // holds nothing of the program's heap, is not announced to it.
        self.callbacks.set_lazy_compiler(move |bead_id| {
            let _busy = BaselineBusy::enter();
            if let Some(entry) = published_beads
                .get(&bead_id)
                .and_then(|bound| bound.bead().compiled())
            {
                return entry as *const u8;
            }
            if let Some(Some((entry, _))) = published.0.lock().unwrap().get(&bead_id) {
                return *entry as *const u8;
            }
            let quick = !quick_off && !ON_WARM_UP.with(|on| on.get());
            crate::profiling::install_trace(format_args!("stub call bead={bead_id} quick={quick}"));
            // A call on a thread's own stack with the room a compile needs
            // compiles there, without a thread started for it.
            if crate::collector::stack_room().is_some_and(|room| room >= FIRST_CALL_STACK) {
                return compile_lazy_function(bead_id, quick);
            }
            std::thread::scope(|scope| {
                std::thread::Builder::new()
                    .name("zyntax-first-call-compile".into())
                    .stack_size(FIRST_CALL_STACK)
                    .spawn_scoped(scope, || compile_lazy_function(bead_id, quick) as usize)
                    .map(|handle| crate::host_heap::blocking(|| handle.join()).unwrap_or(0))
                    .unwrap_or(0) as *const u8
            })
        });
    }

    /// The beads of those of `lazy` that hold a loop hot before their
    /// first call, each function looked at once.
    /// `ZYNTAX_DISABLE_STATIC_HOT=1` finds none, leaving every function
    /// to the interpreter until it warms; safe to run with.
    fn static_hot_beads(&mut self, lazy: &HashSet<HirId>) -> HashSet<u64> {
        let off = std::env::var_os("ZYNTAX_DISABLE_STATIC_HOT").is_some();
        let mut beads = HashSet::default();
        for id in lazy {
            let Some(entry) = self.functions.get(id) else {
                continue;
            };
            let hot = match self.static_hot.get(id) {
                Some(hot) => *hot,
                None => {
                    let hot = !off
                        && entry.module.functions.get(id).is_some_and(|f| {
                            !f.attributes.cold && crate::loop_facts::hot_static_loop(f)
                        });
                    self.static_hot.insert(*id, hot);
                    hot
                }
            };
            if hot {
                beads.insert(entry.bead_id);
            }
        }
        beads
    }

    /// Asks the compile worker for each function of `lazy` that holds a
    /// loop hot before its first call and has no code yet, so the code
    /// is there, or on its way, when the call comes. After the promotion
    /// requester, which the compile asks for the optimizing tier. The
    /// first call waits a moment for it and interprets if it is still
    /// pending, so the thread returned makes the resume point that call is
    /// going to want.
    fn precompile_static_hot(&self, lazy: &HashSet<HirId>) -> Option<WarmUpThread> {
        let queue = self.compile_queue.as_ref()?;
        let mut pending: Vec<(HirId, TieredBound, u64)> = Vec::new();
        for id in lazy {
            if self.static_hot.get(id) == Some(&true)
                && let Some(entry) = self.functions.get(id)
                && entry.bound.bead().compiled().is_none()
            {
                queue.request_ahead(entry.bead_id);
                let large = entry
                    .module
                    .functions
                    .get(id)
                    .is_some_and(|f| instruction_count(f) >= EARLY_RESUME_INSTRUCTIONS);
                if large {
                    pending.push((*id, entry.bound.clone(), entry.bead_id));
                }
            }
        }
        // In the module's order, which is not the set's.
        pending.sort_by_key(|(_, _, bead)| *bead);
        self.make_first_resume_points(pending)
    }

    /// For each of `functions` in turn, on a thread of its own, makes
    /// the resume point at the loop its first call's interpreted frame is
    /// going to ask at, ahead of that call: the loop is worth leaving the
    /// interpreter for as soon as its code can be there. The tier above
    /// hears of it when a frame asks.
    /// `ZYNTAX_DISABLE_EARLY_RESUME=1` leaves it to the frame; safe to
    /// run with.
    fn make_first_resume_points(
        &self,
        functions: Vec<(HirId, TieredBound, u64)>,
    ) -> Option<WarmUpThread> {
        if functions.is_empty()
            || !self.config.enable_osr
            || std::env::var_os("ZYNTAX_DISABLE_EARLY_RESUME").is_some()
        {
            return None;
        }
        let optimize = Arc::clone(self.optimize_extra.as_ref()?);
        let functions: Vec<_> = functions
            .into_iter()
            .filter_map(|(id, bound, bead)| {
                let module = Arc::clone(&self.functions.get(&id)?.module);
                Some((id, module, bound, bead))
            })
            .collect();
        let interp_bodies = Arc::clone(&self.interp_bodies);
        let make_interp_body = self.make_interp_body.clone();
        let loop_regions = Arc::clone(&self.loop_regions);
        let cranelift = Arc::clone(&self.cranelift);
        let stop = Arc::clone(&self.warm_up_stop);
        let entry = HeapEntry::new(Arc::clone(&stop));
        let thread_entry = Arc::clone(&entry);
        std::thread::Builder::new()
            .name("zyntax-early-resume".into())
            .stack_size(16 << 20)
            .spawn(move || {
                let _heap = crate::host_heap::ThreadGuard::enter();
                if !thread_entry.end() {
                    return;
                }
                for (id, module, bound, bead) in functions {
                    if stop.load(std::sync::atomic::Ordering::Acquire) {
                        return;
                    }
                    if bound.bead().compiled().is_some() {
                        continue;
                    }
                    let Some(body) =
                        interp_body(&interp_bodies, id, bead, make_interp_body.as_ref())
                    else {
                        continue;
                    };
                    // Each loop that stands alone and is hot before the
                    // call: it asks for the loop alone, which it comes back
                    // from, and the code is there when it does, all of them
                    // made at once. A nest keeps the region its frame
                    // leaves for.
                    let alone: Vec<HirId> = if osr::loop_regions_enabled() {
                        let tag = osr::body_tag(&body);
                        let flat = crate::loop_facts::hot_flat_loops(&body);
                        std::thread::scope(|scope| {
                            let tasks: Vec<_> = flat
                                .into_iter()
                                .take(EARLY_LOOP_REGIONS)
                                .filter_map(|header| {
                                    let ordinal = osr::loop_ordinal_of(&body, header)?;
                                    let site = osr::loop_site_key(tag, ordinal);
                                    let (body, module, cranelift, optimize, loop_regions, stop) = (
                                        &body,
                                        &module,
                                        &cranelift,
                                        &optimize,
                                        &loop_regions,
                                        &stop,
                                    );
                                    std::thread::Builder::new()
                                        .name("zyntax-early-loop".into())
                                        .spawn_scoped(scope, move || {
                                            if stop.load(std::sync::atomic::Ordering::Acquire) {
                                                return None;
                                            }
                                            let made = loop_region(loop_regions, bead, site);
                                            let mut made = crate::host_heap::lock(&made).unwrap();
                                            if !matches!(*made, LoopRegion::Unmade) {
                                                return None;
                                            }
                                            let def = ZyntaxFunctionDef {
                                                id,
                                                function: Arc::clone(body),
                                                module: Arc::clone(module),
                                                tier: OptimizationTier::Baseline.index(),
                                                bead_id: bead,
                                            };
                                            let region = outline_resume_point(
                                                cranelift,
                                                &def,
                                                ordinal,
                                                true,
                                                &|f| optimize(bead, f, false),
                                                None,
                                            )?;
                                            note_ahead_region(bead, &region);
                                            *made = LoopRegion::Made(Some(region));
                                            Some(header)
                                        })
                                        .ok()
                                })
                                .collect();
                            crate::host_heap::blocking(|| {
                                tasks
                                    .into_iter()
                                    .filter_map(|task| task.join().ok().flatten())
                                    .collect()
                            })
                        })
                    } else {
                        Vec::new()
                    };
                    // The loop its frame asks at first is one of those:
                    // the whole-function region is not made for it.
                    if crate::loop_facts::first_hot_ask(&body).is_some_and(|h| alone.contains(&h)) {
                        continue;
                    }
                    let Some(site) = first_resume_site(&body) else {
                        continue;
                    };
                    let made = loop_region(&loop_regions, bead, site);
                    let mut made = crate::host_heap::lock(&made).unwrap();
                    if matches!(*made, LoopRegion::Unmade) {
                        let def = ZyntaxFunctionDef {
                            id,
                            function: body,
                            module,
                            tier: OptimizationTier::Baseline.index(),
                            bead_id: bead,
                        };
                        let (_, ordinal, _) = osr::decode_osr_site(site);
                        let region = outline_resume_point(
                            &cranelift,
                            &def,
                            ordinal,
                            false,
                            &|f| optimize(bead, f, false),
                            None,
                        );
                        if let Some(region) = region {
                            *made = LoopRegion::Made(Some(region));
                        }
                    }
                }
            })
            .ok()
            .map(|handle| WarmUpThread { handle, entry })
    }

    fn install_promotion_requester(&mut self) {
        // The request aims at the optimizing tier. A build without one
        // has nothing above the baseline to compile; its interpreted
        // frames still get the baseline's resume points below.
        #[cfg(feature = "llvm-backend")]
        let optimizing = matches!(self.config.tier2_backend, Tier2Backend::LLVM);
        #[cfg(not(feature = "llvm-backend"))]
        let optimizing = false;
        let tier_idx = OptimizationTier::Optimized.index();
        let tier2_backend = self.config.tier2_backend;
        let verbosity = self.config.verbosity;
        let adapter = Arc::clone(&self.adapter);
        let cranelift = Arc::clone(&self.cranelift);
        let optimize_extra = self.optimize_extra.clone();
        #[cfg(feature = "llvm-backend")]
        let llvm = self.llvm.as_ref().map(Arc::clone);
        // Regions outlined for a bead's frames and not yet compiled at
        // the tier above, by bead. The promotion that gets there first
        // takes them, whichever frame asked for it: the one in the region
        // asks through the region's own probes.
        #[allow(clippy::type_complexity)]
        let outlined_regions: Arc<Mutex<HashMap<u64, Vec<(HirId, Arc<HirFunction>)>>>> =
            Arc::new(Mutex::new(HashMap::default()));
        // Resume points asked for after a bead's promotion (see
        // [`LateResumePoints`]), and the regions promoted with it, which
        // a late request from a frame in one names by body tag.
        #[cfg(feature = "llvm-backend")]
        let late = Arc::new(Mutex::new(LateResumePoints::default()));
        #[cfg(feature = "llvm-backend")]
        #[allow(clippy::type_complexity)]
        let promoted_regions: Arc<Mutex<HashMap<u64, Vec<(HirId, Arc<HirFunction>)>>>> =
            Arc::new(Mutex::new(HashMap::default()));

        // bead id -> everything a compile needs, so the handler can run on
        // the thread that raised the request without reaching for `self`.
        #[allow(clippy::type_complexity)]
        let by_bead: HashMap<
            u64,
            (
                HirId,
                TieredBound,
                Option<Arc<HirFunction>>,
                Arc<HirModule>,
                bool,
            ),
        > = self
            .functions
            .iter()
            .map(|(id, e)| {
                (
                    e.bead_id,
                    (
                        *id,
                        e.bound.clone(),
                        e.function.clone(),
                        Arc::clone(&e.module),
                        self.lazy.contains(id),
                    ),
                )
            })
            .collect();
        let body_sources: HashMap<HirId, Arc<LazyModule>> = self
            .functions
            .iter()
            .filter_map(|(id, entry)| {
                entry
                    .body_source
                    .as_ref()
                    .map(|source| (*id, Arc::clone(source)))
            })
            .collect();
        // Of those, the functions that arrived optimised.
        let finished_beads: HashSet<u64> = self
            .functions
            .iter()
            .filter(|(id, _)| self.finished.contains(id))
            .map(|(_, e)| e.bead_id)
            .collect();
        // Each loop is outlined, and optimised, once.
        self.loop_regions = Arc::default();
        let loop_regions = Arc::clone(&self.loop_regions);
        let warm_up_stop = Arc::clone(&self.warm_up_stop);

        // After every install at the optimizing tier, whichever path
        // made it, the sites frames asked at meanwhile get its resume
        // points.
        #[cfg(feature = "llvm-backend")]
        {
            let hook = llvm.as_ref().map(|llvm| {
                let llvm = Arc::clone(llvm);
                let late = Arc::clone(&late);
                let promoted_regions = Arc::clone(&promoted_regions);
                let outlined_regions = Arc::clone(&outlined_regions);
                let modules: HashMap<u64, (HirId, Arc<HirModule>)> = by_bead
                    .iter()
                    .map(|(bead, (id, _, _, module, _))| (*bead, (*id, Arc::clone(module))))
                    .collect();
                let bodies = Arc::clone(&self.optimized_bodies);
                Arc::new(move |bead_id: u64, body: &Arc<HirFunction>| {
                    let Some((func_id, module_arc)) = modules.get(&bead_id) else {
                        return;
                    };
                    // The top of the ladder: a loop-free body has no
                    // frame left to ask anything of it, but for a
                    // caller optimised later that inlines it. A body
                    // with a loop is kept for the resume points a frame
                    // of the baseline may still ask for.
                    if osr::find_loop_headers(body).is_empty() && !kept_for_inlining(body) {
                        bodies.release(*func_id, body);
                    }
                    let sites = late.lock().unwrap().installed(bead_id, |_| true);
                    if sites.is_empty() {
                        return;
                    }
                    let bodies = late_resume_bodies(
                        Some(Arc::clone(body)),
                        None,
                        &late_regions(bead_id, &promoted_regions, &outlined_regions),
                        *func_id,
                    );
                    spawn_late_resume_points(&llvm, bodies, module_arc, bead_id, sites, &late);
                }) as osr::OptimizingInstallHook
            });
            self.callbacks.set_optimizing_install_hook(hook);
        }

        let optimized_bodies = Arc::clone(&self.optimized_bodies);
        let interp_bodies = Arc::clone(&self.interp_bodies);
        let queue = self.compile_queue.clone();
        let first_compiles = Arc::clone(&self.first_compiles);
        let held_promotions = Arc::clone(&self.held_promotions);
        // What the tier above answered for each bead. A request repeated
        // while the compile is queued, after it landed or after the tier
        // refused the body costs the asking frame this lookup and no
        // more. Made anew with the requester, which a reload reinstalls.
        let outcomes: Arc<Mutex<HashMap<(u64, usize), PromotionOutcome>>> =
            Arc::new(Mutex::new(HashMap::default()));
        self.callbacks.set_promotion_requester(move |bead_id, from| {
            let Some((func_id, bound, swapped, module_arc, lazy)) = by_bead.get(&bead_id) else {
                if osr::osr_trace_enabled() {
                    eprintln!("[osr] request for unknown bead={bead_id}");
                }
                return false;
            };
            // A compiled frame at a header the bead's promotion made no
            // resume point for, or asking first after an install another
            // path made. One is made now if the optimizing tier has
            // installed, off this thread, which is the frame's own; else
            // the install makes it when it lands.
            let late_site = match from {
                osr::Requester::Resume { site } => Some(site),
                #[cfg(feature = "llvm-backend")]
                osr::Requester::Compiled { site }
                    if site != osr::NO_SITE && late.lock().unwrap().is_installed(bead_id) =>
                {
                    Some(site)
                }
                _ => None,
            };
            // A frame asking from a deferred body shows the body being
            // run after all: the request goes on to compile it.
            #[cfg(feature = "llvm-backend")]
            let late_site = late_site.filter(|site| {
                let mut outcomes = outcomes.lock().unwrap();
                let key = (bead_id, tier_idx);
                if !matches!(outcomes.get(&key), Some(PromotionOutcome::BodyDeferred)) {
                    return true;
                }
                // A region's site and one with no layout carry other tags.
                let (tag, _, _) = osr::decode_osr_site(*site);
                let from_body = match swapped.clone().or_else(|| optimized_bodies.get(*func_id)) {
                    Some(body) => osr::body_tag(&body) == tag,
                    None => module_arc
                        .functions
                        .get(func_id)
                        .is_some_and(|body| osr::body_tag(body) == tag),
                };
                if from_body {
                    outcomes.remove(&key);
                }
                !from_body
            });
            if let Some(site) = late_site {
                #[cfg(feature = "llvm-backend")]
                if let Some(llvm) = &llvm
                    && late.lock().unwrap().claim_if_installed(bead_id, site)
                {
                    let body = swapped.clone().or_else(|| optimized_bodies.get(*func_id));
                    let bodies = late_resume_bodies(
                        body,
                        module_arc.functions.get(func_id),
                        &late_regions(bead_id, &promoted_regions, &outlined_regions),
                        *func_id,
                    );
                    spawn_late_resume_points(llvm, bodies, module_arc, bead_id, vec![site], &late);
                }
                #[cfg(not(feature = "llvm-backend"))]
                let _ = site;
                return true;
            }
            // An interpreted frame's request compiles the baseline and its
            // resume point, work the frame need not wait for: the warm-up
            // thread takes it, or a thread of its own when that one is in
            // a job, and the frame keeps running until the resume point
            // lands, which its next header visit sees. Done inline, the
            // frame would stand still for the whole compile.
            if let osr::Requester::Interpreted { site } = from
                && *lazy
                && !ON_WARM_UP.with(|on| on.get())
                && let Some(queue) = &queue
            {
                if !queue.begin_promotion(bead_id, site) {
                    return true;
                }
                if queue.idle() {
                    queue.request_promote(bead_id, site);
                    return true;
                }
                let on_thread = Arc::clone(queue);
                let spawned = std::thread::Builder::new()
                    .name("zyntax-promotion".into())
                    .stack_size(16 << 20)
                    .spawn(move || {
                        let _heap = crate::host_heap::ThreadGuard::enter();
                        ON_WARM_UP.with(|on| on.set(true));
                        on_thread.run_promotions(bead_id, site);
                    });
                if spawned.is_ok() {
                    return true;
                }
                // No thread to be had: the frame's own thread does the
                // work below, as it did before there was a worker.
                while queue.next_promotion(bead_id).is_some() {}
            }
            // A compiled frame in a loop of a function with no baseline of
            // its own: the loop runs from the resume point an interpreted
            // frame made, and the function's baseline is compiled before
            // the promotion is submitted. A worker does that, so the frame
            // keeps running the loop meanwhile.
            if let osr::Requester::Compiled { site } = from
                && site != osr::NO_SITE
                && *lazy
                && !ON_WARM_UP.with(|on| on.get())
                && bound.bead().compiled().is_none()
                && let Some(queue) = &queue
            {
                queue.request_promote_compiled(bead_id, site);
                return true;
            }
            // A quick baseline has no optimised body yet: the request
            // waits for the replacement, which runs it once that body
            // exists. Checked under the table's lock, which the
            // replacement publishes under before it takes the held ones.
            if *lazy && swapped.is_none() {
                let table = first_compiles.0.lock().unwrap();
                if matches!(table.get(&bead_id), Some(Some((_, true)))) {
                    held_promotions.lock().unwrap().insert(bead_id, from);
                    if osr::osr_trace_enabled() {
                        eprintln!(
                            "[osr] bead={bead_id}: promotion held for its quick baseline's replacement"
                        );
                    }
                    return true;
                }
            }
            let module_arc = Arc::clone(module_arc);
            let func_id = *func_id;
            // The body every tier compiles, made now if it was not yet.
            let body_now = || {
                tier_body(
                    func_id,
                    bead_id,
                    swapped.as_ref(),
                    &optimized_bodies,
                    *lazy,
                    &module_arc,
                    body_sources.get(&func_id),
                )
            };
            // An interpreted frame can enter no code mid-loop without a
            // resume point, and the baseline's body has only probes. Its
            // resume points come first, before the body: the frame is
            // running, slowly, until the first one lands, and needs
            // nothing of the body itself, which every later call does.
            // They carry probes of their own, so the frame moves on again
            // once the optimizing tier publishes.
            if let osr::Requester::Interpreted { site } = from {
                let (body_tag, _, _) = osr::decode_osr_site(site);
                // A loop-only site names the loop by its ordinal too.
                let loop_only = osr::is_loop_site(site).then_some(site);
                let ordinal = osr::site_ordinal(site);
                // The body the frame runs, which its tag names, and whether
                // it is through the pipeline: the one the interpreter made
                // for the first runs, or the module's, when it started
                // before any optimised body existed, which is for a
                // function that arrived optimised; else the tier body,
                // which is made by now, and which the frame holds.
                let named = |f: &Arc<HirFunction>| osr::body_tag(f) == body_tag;
                let (interp, tier) = match interp_bodies.lock().unwrap().get(&func_id) {
                    Some(bodies) => (bodies.interp(), bodies.tier_weak.upgrade()),
                    None => (None, None),
                };
                let running = interp
                    .filter(named)
                    .map(|f| (f, false))
                    .or_else(|| {
                        module_arc
                            .functions
                            .get(&func_id)
                            .filter(|f| osr::body_tag(f) == body_tag)
                            .map(|f| (Arc::new(f.clone()), finished_beads.contains(&bead_id)))
                    })
                    .or_else(|| {
                        let tier = tier.filter(named).or_else(body_now)?;
                        Some((tier, true))
                    });
                // `ZYNTAX_DISABLE_OUTLINE=1` gives such a frame the
                // baseline's resume point instead, to bisect; safe to
                // run with.
                let outline = optimize_extra
                    .as_ref()
                    .filter(|_| std::env::var_os("ZYNTAX_DISABLE_OUTLINE").is_none());
                match (running, outline) {
                    // The frame leaves into the region compiled on its
                    // own, which the tier above takes too: the body
                    // itself need not be for this call, and its probes
                    // need not cover this loop. A loop another request
                    // outlined already has its resume point.
                    (Some((body, optimized)), Some(optimize)) => {
                        let made = loop_region(&loop_regions, bead_id, site);
                        let mut made = crate::host_heap::lock(&made).unwrap();
                        match &mut *made {
                            LoopRegion::Unmade => {
                                let optimize = Arc::clone(optimize);
                                let attempted = publish_outlined_resume_point(
                                    &cranelift,
                                    func_id,
                                    bead_id,
                                    &body,
                                    &module_arc,
                                    ordinal,
                                    loop_only,
                                    &|f| optimize(bead_id, f, optimized),
                                    // Kept for the tier above, when there
                                    // is one.
                                    optimizing.then_some(&*outlined_regions),
                                );
                                if attempted {
                                    *made = LoopRegion::Made(None);
                                }
                                // The loops that follow are likely to be run
                                // next, and to be worth leaving for too.
                                if loop_only.is_some()
                                    && osr::helper_for(bead_id, site) as usize
                                        != osr::NO_LOOP_REGION
                                {
                                    spawn_following_loop_regions(FollowingLoops {
                                        cranelift: Arc::clone(&cranelift),
                                        func_id,
                                        bead_id,
                                        body: Arc::clone(&body),
                                        module: Arc::clone(&module_arc),
                                        after: ordinal,
                                        optimize: Arc::clone(&optimize),
                                        optimized,
                                        loop_regions: Arc::clone(&loop_regions),
                                        stop: Arc::clone(&warm_up_stop),
                                    });
                                }
                                // A loop with no region of its own sends its
                                // frame to the whole-function region: made
                                // now, so it is there when the frame asks.
                                if loop_only.is_some()
                                    && osr::helper_for(bead_id, site) as usize
                                        == osr::NO_LOOP_REGION
                                    && let Some(layout) = osr::find_loop_headers(&body)
                                        .get(ordinal as usize)
                                        .and_then(|h| osr::osr_layout(&body, *h).ok())
                                {
                                    let whole =
                                        loop_region(&loop_regions, bead_id, layout.site_key());
                                    let mut whole = crate::host_heap::lock(&whole).unwrap();
                                    if matches!(*whole, LoopRegion::Unmade) {
                                        let attempted = publish_outlined_resume_point(
                                            &cranelift,
                                            func_id,
                                            bead_id,
                                            &body,
                                            &module_arc,
                                            ordinal,
                                            None,
                                            &|f| optimize(bead_id, f, optimized),
                                            optimizing.then_some(&*outlined_regions),
                                        );
                                        if attempted {
                                            *whole = LoopRegion::Made(None);
                                        }
                                    }
                                }
                            }
                            LoopRegion::Made(held) if optimizing => {
                                if let Some(region) = held.take() {
                                    let mut regions = outlined_regions.lock().unwrap();
                                    regions.entry(bead_id).or_default().push(region);
                                }
                            }
                            LoopRegion::Made(_) => {}
                        }
                    }
                    // Without outlining there is no loop-only region.
                    (Some(_), None) | (None, _) if loop_only.is_some() => {
                        osr::publish_helper(bead_id, site, osr::NO_LOOP_REGION as *mut ());
                    }
                    (Some((body, _)), None) => {
                        publish_baseline_resume_points(
                            &cranelift,
                            func_id,
                            bead_id,
                            &body,
                            &module_arc,
                            ordinal,
                        );
                    }
                    (None, _) => {}
                }
            }
            // A compiled caller's request raised by the call count.
            let at_entry =
                matches!(from, osr::Requester::Compiled { site } if site == osr::NO_SITE);
            let answers = move |outcome: &PromotionOutcome| {
                !(at_entry && matches!(outcome, PromotionOutcome::BodyDeferred))
            };
            // A bead with its baseline, and with the tier above's answer
            // in, has nothing left to ask of its body, which may have
            // been let go.
            if bound.bead().compiled().is_some()
                && (!optimizing
                    || outcomes
                        .lock()
                        .unwrap()
                        .get(&(bead_id, tier_idx))
                        .is_some_and(answers))
            {
                return true;
            }
            let Some(func_arc) = body_now() else {
                return false;
            };
            // The baseline, so the promotion has something to promote and
            // the next call has code.
            if !ensure_baseline(
                bound,
                func_id,
                bead_id,
                *lazy,
                &func_arc,
                &module_arc,
                &cranelift,
                #[cfg(feature = "llvm-backend")]
                llvm.as_ref(),
                tier2_backend,
                verbosity,
            ) {
                return false;
            }
            if !optimizing {
                return true;
            }
            // Held through the submission, so two frames asking at once
            // make one request between them.
            let outcome_key = (bead_id, tier_idx);
            let outcomes_for_install = Arc::clone(&outcomes);
            let mut outcomes = outcomes.lock().unwrap();
            if let Some(outcome) = outcomes.get(&outcome_key).filter(|o| answers(o)) {
                if osr::osr_trace_enabled() {
                    eprintln!(
                        "[osr] {} tier={tier_idx}: answered before, {outcome}",
                        func_arc.name.resolve_global().unwrap_or_default()
                    );
                }
                return true;
            }
            #[cfg(feature = "llvm-backend")]
            if !crate::abi::llvm_entry_abi_supported(&func_arc, false) {
                if osr::osr_trace_enabled() {
                    eprintln!(
                        "[osr] LLVM promotion unavailable for {}: aggregate ABI",
                        func_arc.name.resolve_global().unwrap_or_default()
                    );
                }
                outcomes.insert(outcome_key, PromotionOutcome::Refused("aggregate ABI"));
                return true;
            }
            #[cfg(feature = "llvm-backend")]
            if !llvm_list_entry_has_headroom(&func_arc, &module_arc) {
                if osr::osr_trace_enabled() {
                    eprintln!(
                        "[osr] LLVM promotion skipped for {}: call-heavy list entry",
                        func_arc.name.resolve_global().unwrap_or_default()
                    );
                }
                outcomes.insert(
                    outcome_key,
                    PromotionOutcome::Refused("call-heavy list entry"),
                );
                return true;
            }
            #[cfg(feature = "llvm-backend")]
            let promote_whole_body = llvm_whole_body_has_headroom(&func_arc);
            #[cfg(feature = "llvm-backend")]
            if !promote_whole_body && osr::osr_trace_enabled() {
                eprintln!(
                    "[osr] LLVM whole-body promotion skipped for {}: oversized body",
                    func_arc.name.resolve_global().unwrap_or_default()
                );
            }
            let cranelift = Arc::clone(&cranelift);
            #[cfg(feature = "llvm-backend")]
            let llvm = llvm.clone();
            #[cfg(feature = "llvm-backend")]
            let late_for_install = Arc::clone(&late);
            #[cfg(feature = "llvm-backend")]
            let promoted_regions = Arc::clone(&promoted_regions);
            let outlined_regions = Arc::clone(&outlined_regions);
            // The compile itself runs on a broker thread, so raising the
            // request costs the running loop only the submission. The
            // regions frames run come first: a frame is in one now, the
            // body serves the calls after.
            // A frame in a hot loop moves up through its resume points as
            // soon as the code lands, so its request is compiled at once;
            // one counted at a function's entry waits for the baseline to
            // go quiet.
            let submitted = adapter.force_promote(bound, tier_idx, move |bead| {
                if at_entry {
                    wait_for_baseline_quiet();
                }
                let regions = outlined_regions
                    .lock()
                    .unwrap()
                    .remove(&bead_id)
                    .unwrap_or_default();
                #[cfg(feature = "llvm-backend")]
                if let Some(llvm) = &llvm {
                    for (region_id, region) in &regions {
                        if osr::loop_region_exited(*region_id) {
                            continue;
                        }
                        promote_outlined_region(
                            llvm,
                            bead,
                            *region_id,
                            region,
                            &module_arc,
                            bead_id,
                            &cranelift,
                            verbosity,
                        );
                    }
                    promoted_regions
                        .lock()
                        .unwrap()
                        .entry(bead_id)
                        .or_default()
                        .extend(regions.iter().cloned());
                }
                #[cfg(not(feature = "llvm-backend"))]
                drop(regions);
                // An oversized entry stays on its baseline. Regions already
                // outlined above can still move independently.
                #[cfg(feature = "llvm-backend")]
                if !promote_whole_body {
                    return bead.compiled().unwrap_or(ptr::null_mut());
                }
                // The frames of a function entered at most once, having
                // left into the regions above or returned since they
                // asked, leave its body no call to serve. Its resume
                // points are made as after an install: the regions get
                // those asked at so far, and a frame that asks from here
                // on gets one wherever it is. The body is compiled once it
                // is run: called often, or by a frame asking from one of
                // its loops.
                #[cfg(feature = "llvm-backend")]
                if let Some(llvm) = &llvm
                    && (!regions.is_empty()
                        || (matches!(from, osr::Requester::Interpreted { .. })
                            && !osr::frame_waiting(bead_id)))
                    && entered_at_most_once(bead, bead_id)
                {
                    if osr::osr_trace_enabled() {
                        eprintln!(
                            "[osr] {}: body not compiled, no frame is left to run it",
                            func_arc.name.resolve_global().unwrap_or_default()
                        );
                    }
                    let bodies = late_regions(bead_id, &promoted_regions, &outlined_regions);
                    let sites = late_for_install.lock().unwrap().installed(bead_id, |site| {
                        let (tag, _, _) = osr::decode_osr_site(site);
                        bodies.iter().any(|(_, f)| osr::body_tag(f) == tag)
                    });
                    spawn_late_resume_points(
                        llvm,
                        bodies,
                        &module_arc,
                        bead_id,
                        sites,
                        &late_for_install,
                    );
                    outcomes_for_install
                        .lock()
                        .unwrap()
                        .insert(outcome_key, PromotionOutcome::BodyDeferred);
                    return ptr::null_mut();
                }
                let entry = compile_at_tier(
                    tier_idx,
                    bead,
                    func_id,
                    bead_id,
                    &func_arc,
                    &module_arc,
                    &cranelift,
                    #[cfg(feature = "llvm-backend")]
                    llvm.as_ref(),
                    tier2_backend,
                    verbosity,
                );
                if entry.is_null() {
                    // No code: the answer is open again, so a later
                    // request drives the bead anew.
                    outcomes_for_install.lock().unwrap().remove(&outcome_key);
                    #[cfg(feature = "llvm-backend")]
                    late_for_install.lock().unwrap().queued.remove(&bead_id);
                }
                entry
            });
            if osr::osr_trace_enabled() {
                eprintln!(
                    "[osr] force_promote({:?}, bead={bead_id}, tier={tier_idx}) -> {submitted}",
                    func_id
                );
            }
            // Queued now, queued or installed by an earlier request: the
            // answer stands, and later frames' requests at other headers
            // go to the late path. A submission the broker could not take
            // is asked again.
            #[cfg(feature = "llvm-backend")]
            let queued_before = {
                let mut late = late.lock().unwrap();
                if submitted {
                    late.queued.insert(bead_id);
                }
                late.queued.contains(&bead_id)
            };
            #[cfg(not(feature = "llvm-backend"))]
            let queued_before = false;
            if submitted || queued_before || bound.is_queued_for(tier_idx) {
                outcomes.insert(outcome_key, PromotionOutcome::Submitted);
                return true;
            }
            false
        });
    }

    pub fn optimize_function(
        &mut self,
        func_id: HirId,
        target_tier: OptimizationTier,
    ) -> CompilerResult<()> {
        let entry = self
            .functions
            .get(&func_id)
            .ok_or_else(|| CompilerError::Backend(format!("Function {:?} not found", func_id)))?;

        let lazy = self.lazy.contains(&func_id);
        let bead_id = entry.bead_id;
        let func_arc = tier_body(
            func_id,
            bead_id,
            entry.function.as_ref(),
            &self.optimized_bodies,
            lazy,
            &entry.module,
            entry.body_source.as_ref(),
        )
        .ok_or_else(|| CompilerError::Backend(format!("Function {:?} has no body", func_id)))?;
        let module_arc = Arc::clone(&entry.module);
        let cranelift = Arc::clone(&self.cranelift);
        #[cfg(feature = "llvm-backend")]
        let llvm = self.llvm.as_ref().map(Arc::clone);
        let tier2_backend = self.config.tier2_backend;
        let verbosity = self.config.verbosity;
        let tier_idx = target_tier.index();
        if !ensure_baseline(
            &entry.bound,
            func_id,
            bead_id,
            lazy,
            &func_arc,
            &module_arc,
            &cranelift,
            #[cfg(feature = "llvm-backend")]
            llvm.as_ref(),
            tier2_backend,
            verbosity,
        ) {
            return Err(CompilerError::Backend(format!(
                "no baseline could be compiled for {:?}",
                func_arc.name.resolve_global().unwrap_or_default()
            )));
        }

        let promoted = self
            .adapter
            .force_promote(&entry.bound, tier_idx, move |bead| {
                compile_at_tier(
                    tier_idx,
                    bead,
                    func_id,
                    bead_id,
                    &func_arc,
                    &module_arc,
                    &cranelift,
                    #[cfg(feature = "llvm-backend")]
                    llvm.as_ref(),
                    tier2_backend,
                    verbosity,
                )
            });

        if !promoted && verbosity >= 1 {
            eprintln!(
                "[TieredBackend] force_promote({:?}, {:?}) rejected (already queued, blacklisted, or out of range)",
                func_id, target_tier
            );
        }

        Ok(())
    }

    /// Snapshot statistics for diagnostics.
    pub fn get_statistics(&self) -> TieredStatistics {
        let profile_stats = self.profile_data.get_statistics();
        let mut baseline_count = 0usize;
        let mut optimized_count = 0usize;

        for entry in self.functions.values() {
            match entry.bound.current_tier() {
                Some(0) => baseline_count += 1,
                Some(_) => optimized_count += 1,
                None => {}
            }
        }

        TieredStatistics {
            profile_stats,
            baseline_functions: baseline_count,
            optimized_functions: optimized_count,
            // Beadie does not surface queue depths; expose 0 instead of
            // lying or panicking. Background activity is observable via the
            // tier counts themselves.
            queued_for_optimization: 0,
            currently_optimizing: 0,
        }
    }

    /// Tell the compile threads to stop, and return without waiting for
    /// them: for a process about to `_exit`, whose threads end with it.
    /// Nothing is unregistered and no callback is replaced, since a
    /// compile in flight holds the callback it runs under.
    pub fn stop(&mut self) {
        self.warm_up_stop
            .store(true, std::sync::atomic::Ordering::Release);
        if let Some(queue) = &self.compile_queue {
            queue.wake();
        }
    }

    /// Releases bead registrations on shutdown so a long-lived process
    /// reusing `TieredBackend` instances doesn't leak entries.
    pub fn shutdown(&mut self) {
        // The callbacks own backend and LLVM handles. Release them before
        // the LLVM context; the adapter then joins promotion workers.
        let callbacks = std::mem::take(&mut self.callbacks);
        drop_idle_interpreters(&Arc::downgrade(&callbacks));
        callbacks.close();
        #[cfg(feature = "llvm-backend")]
        if let Some(llvm) = &self.llvm {
            llvm.close();
        }
        self.warm_up_stop
            .store(true, std::sync::atomic::Ordering::SeqCst);
        if let Some(queue) = &self.compile_queue {
            queue.wake();
        }
        for thread in self.warm_up.drain(..) {
            thread.join();
        }
        for entry in self.functions.values() {
            // Queued broker jobs are obsolete once the runtime stops.
            entry.bound.bead().invalidate();
        }
        // After the workers, whose compiles make slots.
        osr::drop_helper_slots(&self.functions.values().map(|e| e.bead_id).collect());
        self.functions.clear();
        *self.binding_view.write().unwrap_or_else(|e| e.into_inner()) = BindingView::default();
    }

    /// Register an FFI symbol (used when reloading modules to make ZRTL
    /// plugin pointers visible to fresh Cranelift compiles).
    ///
    /// The symbol is recorded in two places:
    ///   1. `TieredBackend.runtime_symbols` — bookkeeping for any later
    ///      JIT-module rebuild we drive from this layer.
    ///   2. The inner Cranelift backend's runtime-symbol list — so the
    ///      next `rebuild_with_accumulated_symbols` re-attaches it to
    ///      the live JIT module's symbol table.
    ///
    /// Note: this method does **not** rebuild the JIT module on its own.
    /// Plugin loaders should call [`Self::rebuild_with_accumulated_symbols`]
    /// once after batching all symbol registrations for a plugin (or
    /// directory of plugins) to push them into the live JIT module.
    pub fn register_runtime_symbol(&mut self, name: &str, ptr: *const u8) {
        self.register_runtime_symbols(&[(name, ptr)]);
    }

    /// [`Self::register_runtime_symbol`] for many, each backend locked
    /// once for all of them.
    pub fn register_runtime_symbols(&mut self, symbols: &[(&str, *const u8)]) {
        self.runtime_symbols
            .write()
            .unwrap()
            .extend(symbols.iter().map(|(name, ptr)| RuntimeSymbol {
                name: name.to_string(),
                ptr: *ptr as usize,
            }));
        self.cranelift
            .with_lock(|be| be.register_runtime_symbols(symbols.iter().copied()));
        // The LLVM tier binds externals with `add_global_mapping`, and a
        // declaration it has no mapping for resolves to null, which a
        // promoted function then calls. Every symbol the ground tier can
        // reach must be visible to the tiers above it.
        #[cfg(feature = "llvm-backend")]
        if let Some(llvm) = &self.llvm {
            llvm.with_lock(|be| {
                for (name, ptr) in symbols {
                    be.register_symbol(*name, *ptr);
                }
            });
        }
    }

    /// Rebuild the inner Cranelift JIT module with all accumulated runtime
    /// symbols. Call after a plugin (or batch of plugins) has had its
    /// symbols registered via [`Self::register_runtime_symbol`] so the
    /// next `compile_module` can resolve them at finalization.
    ///
    /// Safe to call before any function has been compiled at tier 0
    /// (the typical "load plugins, then compile module" flow). Calling
    /// it after tier-0 compiles would invalidate previously-issued code
    /// pointers — beads would still hold them, and `swap_compiled` from
    /// later tiers would fail. The current ZynML driver only loads
    /// plugins at startup, so the unsafe ordering doesn't arise.
    pub fn rebuild_with_accumulated_symbols(&mut self) -> CompilerResult<()> {
        self.cranelift
            .with_lock(|be| be.rebuild_with_accumulated_symbols())?;
        self.globals_moved += 1;
        // The rebuild discarded the JIT module the installed code was
        // declared into, taking the backend's function and global maps
        // with it. Re-declare what is still supposed to be live, or the
        // next lookup of an already-installed global finds nothing.
        if let Some(previous) = self.current_module.clone() {
            self.cranelift
                .with_lock(|be| be.compile_module(&previous))?;
        }
        Ok(())
    }

    /// Forward plugin symbol signatures to the inner Cranelift backend.
    /// Required for auto-boxing: without these, the backend doesn't
    /// know plugin functions like `$IO$println_dynamic` expect a
    /// `DynamicBox` and emits raw-i64 calls that the callee mis-reads
    /// as fat-pointer bytes.
    pub fn register_symbol_signatures(&mut self, symbols: &[crate::zrtl::RuntimeSymbolInfo]) {
        self.cranelift
            .with_lock(|be| be.register_symbol_signatures(symbols));
        #[cfg(feature = "llvm-backend")]
        if let Some(llvm) = &self.llvm {
            llvm.with_lock(|be| be.register_symbol_signatures(symbols));
        }
    }

    /// Toggle emission of OSR back-edge probes in tier-0 code.
    ///
    /// Enable / disable OSR back-edge probes on the wrapped Cranelift
    /// backend. Each probe site loads the bead's arm byte and only calls
    /// into the runtime once a tier ≥ 1 compile has installed helpers.
    pub fn set_emit_osr_probes(&mut self, enabled: bool) {
        self.cranelift
            .with_lock(|be| be.set_emit_osr_probes(enabled));
    }

    /// Choose whether tier-0 loops that contain a call carry a probe.
    pub fn set_probe_calling_loops(&mut self, enabled: bool) {
        self.cranelift
            .with_lock(|be| be.set_probe_calling_loops(enabled));
    }
}

impl Drop for TieredBackend {
    fn drop(&mut self) {
        self.shutdown();
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Helpers
// ─────────────────────────────────────────────────────────────────────────────

/// The beads of the functions `f` calls directly, and with `closures`
/// those it takes the address of or makes closures of, among those
/// with a bead in `bead_of`.
fn direct_lazy_callees(f: &HirFunction, closures: bool, bead_of: &HashMap<HirId, u64>) -> Vec<u64> {
    let mut out: Vec<u64> = f
        .blocks
        .values()
        .flat_map(|b| b.instructions.iter())
        .filter_map(|inst| match inst {
            crate::hir::HirInstruction::Call {
                callee: crate::hir::HirCallable::Function(target),
                ..
            } => Some(*target),
            crate::hir::HirInstruction::Call {
                callee: crate::hir::HirCallable::FuncRef(target),
                ..
            } if closures => Some(*target),
            crate::hir::HirInstruction::CreateClosure { function, .. } if closures => {
                Some(*function)
            }
            _ => None,
        })
        .filter_map(|id| bead_of.get(&id).copied())
        .collect();
    out.sort();
    out.dedup();
    out
}

/// Build the per-tier hotness policies from a `TieredConfig`.
///
/// Public so `zyntax_embed`'s interpreter-backed runtime can build the
/// same `TieredAdapter` policy stack used by the native `TieredBackend`.
pub fn make_policies(config: &TieredConfig) -> Vec<Box<dyn HotnessPolicy>> {
    let hot = clamp_to_u32(config.profile_config.hot_threshold);

    // Tier 0 is the baseline the interpreter promotes into.
    let tier0 = ThresholdPolicy::new(config.baseline_threshold.max(1));

    // Tier 1 is the optimizing tier, reached at the hot threshold. A
    // build without one, or one that optimizes nothing in the
    // background, leaves the threshold out of reach: the ladder ends at
    // the baseline rather than compiling the same Cranelift code twice.
    #[cfg(feature = "llvm-backend")]
    let has_optimizing_tier = matches!(config.tier2_backend, Tier2Backend::LLVM);
    #[cfg(not(feature = "llvm-backend"))]
    let has_optimizing_tier = false;
    let tier1 = if config.enable_background_optimization && has_optimizing_tier {
        ThresholdPolicy::new(hot).queue_ahead((hot / 10).max(10))
    } else {
        ThresholdPolicy::new(u32::MAX)
    };
    vec![Box::new(tier0), Box::new(tier1)]
}

fn clamp_to_u32(v: u64) -> u32 {
    if v > u32::MAX as u64 {
        u32::MAX
    } else {
        v as u32
    }
}

/// Resume points asked for at a header after the bead's promotion was:
/// which beads have a promotion queued, which the optimizing tier has
/// installed, and which sites a late resume point is being made for, so
/// it is made once.
#[cfg(feature = "llvm-backend")]
#[derive(Default)]
struct LateResumePoints {
    queued: HashSet<u64>,
    installed: HashSet<u64>,
    claimed: HashSet<(u64, u64)>,
}

#[cfg(feature = "llvm-backend")]
impl LateResumePoints {
    /// Whether the caller makes the resume point at `site` now: the bead
    /// is installed and nobody else has claimed the site.
    fn claim_if_installed(&mut self, bead_id: u64, site: u64) -> bool {
        self.installed.contains(&bead_id) && self.claimed.insert((bead_id, site))
    }

    fn release(&mut self, bead_id: u64, site: u64) {
        self.claimed.remove(&(bead_id, site));
    }

    fn is_installed(&self, bead_id: u64) -> bool {
        self.installed.contains(&bead_id)
    }

    /// The bead's optimizing tier is installed; the `wanted` sites among
    /// those asked at meanwhile that still have no resume point, claimed
    /// for the caller.
    fn installed(&mut self, bead_id: u64, wanted: impl Fn(u64) -> bool) -> Vec<u64> {
        self.installed.insert(bead_id);
        osr::sites_asked(bead_id)
            .into_iter()
            .filter(|site| wanted(*site) && osr::helper_for(bead_id, *site).is_null())
            .filter(|site| self.claimed.insert((bead_id, *site)))
            .collect()
    }
}

/// The regions of `bead_id` a late resume point can be made in: those
/// promoted with the bead and those outlined for its frames since.
#[cfg(feature = "llvm-backend")]
#[allow(clippy::type_complexity)]
fn late_regions(
    bead_id: u64,
    promoted: &Mutex<HashMap<u64, Vec<(HirId, Arc<HirFunction>)>>>,
    outlined: &Mutex<HashMap<u64, Vec<(HirId, Arc<HirFunction>)>>>,
) -> Vec<(HirId, Arc<HirFunction>)> {
    let mut regions = promoted
        .lock()
        .unwrap()
        .get(&bead_id)
        .cloned()
        .unwrap_or_default();
    regions.extend(
        outlined
            .lock()
            .unwrap()
            .get(&bead_id)
            .into_iter()
            .flatten()
            .cloned(),
    );
    // Made ahead, and possibly handed over since.
    let ahead = ahead_regions().lock().unwrap();
    for region in ahead.get(&bead_id).into_iter().flatten() {
        if !regions.iter().any(|(id, _)| *id == region.0) {
            regions.push(region.clone());
        }
    }
    regions
}

/// Make and publish the optimizing tier's resume points at `sites`, which
/// the caller claimed, on a thread of their own: the asking frame's
/// thread and the promoter's do not wait for them. A site whose tag names
/// none of `bodies` (a probe with no layout) gets none. Sites no thread
/// could be had for are released to a later request.
#[cfg(feature = "llvm-backend")]
fn spawn_late_resume_points(
    llvm: &Arc<ZyntaxLlvmBackend>,
    bodies: Vec<(HirId, Arc<HirFunction>)>,
    module_arc: &Arc<HirModule>,
    bead_id: u64,
    mut sites: Vec<u64>,
    late: &Mutex<LateResumePoints>,
) {
    sites.retain(|site| {
        let (tag, _, _) = osr::decode_osr_site(*site);
        let body = bodies.iter().find(|(_, f)| osr::body_tag(f) == tag);
        if body.is_none() && osr::osr_trace_enabled() {
            eprintln!("[osr] bead={bead_id} site=0x{site:x}: no body for a late resume point");
        }
        // A loop that is over needs no resume point.
        body.is_some_and(|(id, _)| !osr::loop_region_exited(*id))
    });
    if sites.is_empty() {
        return;
    }
    let llvm = Arc::clone(llvm);
    let module_arc = Arc::clone(module_arc);
    let made = sites.clone();
    let spawned = std::thread::Builder::new()
        .name("zyntax-resume-points".into())
        .stack_size(64 << 20)
        .spawn(move || {
            let _heap = crate::host_heap::ThreadGuard::enter();
            for site in made {
                publish_late_resume_point(&llvm, &bodies, &module_arc, bead_id, site);
            }
        });
    if spawned.is_err() {
        let mut late = late.lock().unwrap();
        for site in sites {
            late.release(bead_id, site);
        }
    }
}

/// The bodies a late resume point of `bead_id` can be made from: the
/// function's own, as the optimizing tier compiled it, and the regions
/// outlined for its frames. Each as `(function id, body)`.
#[cfg(feature = "llvm-backend")]
fn late_resume_bodies(
    optimized: Option<Arc<HirFunction>>,
    module_body: Option<&HirFunction>,
    regions: &[(HirId, Arc<HirFunction>)],
    func_id: HirId,
) -> Vec<(HirId, Arc<HirFunction>)> {
    let mut bodies: Vec<(HirId, Arc<HirFunction>)> = regions.to_vec();
    match (optimized, module_body) {
        (Some(f), _) => bodies.push((func_id, f)),
        (None, Some(f)) => bodies.push((func_id, Arc::new(f.clone()))),
        (None, None) => {}
    }
    bodies
}

/// The optimizing tier's resume point at `site` for `bead_id`, made
/// from whichever of `bodies` the site's tag names, and published.
#[cfg(feature = "llvm-backend")]
fn publish_late_resume_point(
    llvm: &Arc<ZyntaxLlvmBackend>,
    bodies: &[(HirId, Arc<HirFunction>)],
    module_arc: &Arc<HirModule>,
    bead_id: u64,
    site: u64,
) {
    let (tag, _, _) = osr::decode_osr_site(site);
    let Some((id, body)) = bodies.iter().find(|(_, f)| osr::body_tag(f) == tag) else {
        return;
    };
    let def = ZyntaxFunctionDef {
        id: *id,
        function: Arc::clone(body),
        module: Arc::clone(module_arc),
        tier: OptimizationTier::Optimized.index(),
        bead_id,
    };
    let made = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        llvm.resume_points(&def, std::iter::once(site).collect())
    }))
    .unwrap_or_default();
    if osr::osr_trace_enabled() {
        for (site, code) in &made {
            eprintln!(
                "[osr] {} site=0x{site:x}: late resume point (llvm) -> {code:?}",
                def.function.name.resolve_global().unwrap_or_default()
            );
        }
    }
}

/// Whether an entry taking a growable list header can go to LLVM. Calls
/// across the LLVM/Cranelift boundary stay indirect, so a large
/// list-entry body made of such calls offers LLVM little headroom and is
/// kept on Cranelift. An intrinsic lowers in place and a cold callee is
/// off the hot path, so neither is a boundary call. Keyed on list headers
/// only; other aggregate parameters do not trip it.
fn llvm_list_entry_has_headroom(f: &HirFunction, module: &HirModule) -> bool {
    use crate::hir::{HirCallable, HirInstruction};
    if !f
        .signature
        .params
        .iter()
        .any(|p| matches!(&p.ty, crate::hir::HirType::Struct(s) if crate::abi::is_growable_list_header(s)))
    {
        return true;
    }
    let crosses = |inst: &&HirInstruction| match inst {
        HirInstruction::Call {
            callee: HirCallable::Intrinsic(_),
            ..
        } => false,
        HirInstruction::Call {
            callee: HirCallable::Function(id),
            ..
        } => !module.functions.get(id).is_some_and(|c| c.attributes.cold),
        HirInstruction::Call { .. } => true,
        _ => false,
    };
    f.blocks
        .values()
        .flat_map(|block| &block.instructions)
        .filter(crosses)
        .take(65)
        .count()
        <= 64
}

/// Whole bodies above this size stay on the baseline; OSR still promotes
/// their outlined hot regions independently.
#[cfg(feature = "llvm-backend")]
fn llvm_whole_body_has_headroom(f: &HirFunction) -> bool {
    const MAX_BLOCKS: usize = 2_048;
    f.blocks.len() <= MAX_BLOCKS
}

/// Dispatch the correct JIT backend for a tier index.
///
/// - `tier_idx == 0` / `tier_idx == 1` → Cranelift (baseline / opt).
/// - `tier_idx == 2` → Cranelift or LLVM, based on `tier2_backend`.
///
/// Public so `zyntax_embed::InterpRuntime` can reuse the same per-tier
/// dispatch as the native `TieredBackend`. Returns `*mut ()` (the
/// compiled fn ptr) or `ptr::null_mut()` on failure.
#[allow(clippy::too_many_arguments)]
/// Give `bound` its baseline code if it has none yet: the code compiled
/// at load, or for a function left for its first call the code its
/// first-call compiler makes (which installs it itself), or else a
/// compile off this stack, since the caller may be running on a
/// fiber's. Whether the bead has code afterwards.
#[allow(clippy::too_many_arguments)]
fn ensure_baseline(
    bound: &TieredBound,
    func_id: HirId,
    bead_id: u64,
    lazy: bool,
    func_arc: &Arc<HirFunction>,
    module_arc: &Arc<HirModule>,
    cranelift: &Arc<ZyntaxCraneliftBackend>,
    #[cfg(feature = "llvm-backend")] llvm: Option<&Arc<ZyntaxLlvmBackend>>,
    tier2_backend: Tier2Backend,
    verbosity: u8,
) -> bool {
    if bound.bead().compiled().is_some() {
        return true;
    }
    if lazy {
        return !osr::try_lazy_compile(bead_id).is_null() || bound.bead().compiled().is_some();
    }
    let existing = cranelift.with_lock(|be| be.get_function_ptr(func_id));
    let entry = match existing {
        Some(p) => p as usize,
        None => {
            let bead = Arc::clone(bound.bead());
            std::thread::scope(|scope| {
                std::thread::Builder::new()
                    .name("zyntax-baseline-compile".into())
                    .stack_size(16 << 20)
                    .spawn_scoped(scope, || {
                        compile_at_tier(
                            0,
                            &bead,
                            func_id,
                            bead_id,
                            func_arc,
                            module_arc,
                            cranelift,
                            #[cfg(feature = "llvm-backend")]
                            llvm,
                            tier2_backend,
                            verbosity,
                        ) as usize
                    })
                    .map(|h| crate::host_heap::blocking(|| h.join()).unwrap_or(0))
                    .unwrap_or(0)
            })
        }
    };
    if entry == 0 {
        return false;
    }
    let key = cranelift.with_lock(|be| be.reload_key());
    crate::reload::set_call_target(key, func_id, entry);
    bound.bead().eager_install(entry as *mut ()) || bound.bead().compiled().is_some()
}

/// [`publish_baseline_resume_points`] for a frame on the body as
/// lowered: the region from the header is outlined, optimised with
/// `optimize` and compiled as a function of its own (see
/// [`osr::outline`]); the site gets the adapter that enters it. Where the
/// region cannot stand alone, the baseline's own resume point instead.
/// With `loop_only` the region is the loop alone (see
/// [`osr::OutlinedLoop`]) and `site` is its key; where that cannot stand
/// alone the site is marked so, and the frame asks for the whole-function
/// region instead.
/// The region goes into `regions`, given when there is a tier above,
/// under the bead before the site is published, for that tier to give
/// the frame resume points of its
/// own (see [`promote_outlined_region`]): the frame may ask for that
/// promotion from the region the moment it is in it. Whether the region
/// was attempted: false when there was no such loop or no frame waits.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn publish_outlined_resume_point(
    cranelift: &Arc<ZyntaxCraneliftBackend>,
    func_id: HirId,
    bead_id: u64,
    func_arc: &Arc<HirFunction>,
    module_arc: &Arc<HirModule>,
    asked_at: u64,
    loop_only: Option<u64>,
    optimize: &(dyn Fn(HirFunction) -> HirFunction + Send + Sync),
    regions: Option<&Mutex<HashMap<u64, Vec<(HirId, Arc<HirFunction>)>>>>,
) -> bool {
    let def = ZyntaxFunctionDef {
        id: func_id,
        function: Arc::clone(func_arc),
        module: Arc::clone(module_arc),
        tier: OptimizationTier::Baseline.index(),
        bead_id,
    };
    let Some(header) = osr::find_loop_headers(&def.function)
        .get(asked_at as usize)
        .copied()
    else {
        return false;
    };
    if !osr::frame_waiting(bead_id) {
        if osr::osr_trace_enabled() {
            eprintln!(
                "[osr] {}: no frame waits, resume point not made",
                func_arc.name.resolve_global().unwrap_or_default()
            );
        }
        return false;
    }
    if outline_resume_point(
        cranelift,
        &def,
        asked_at,
        loop_only.is_some(),
        optimize,
        regions,
    )
    .is_none()
    {
        if let Some(site) = loop_only {
            if osr::osr_trace_enabled() {
                eprintln!(
                    "[osr] {}: loop region not outlined, the frame asks for the whole function",
                    func_arc.name.resolve_global().unwrap_or_default()
                );
            }
            osr::publish_helper(bead_id, site, osr::NO_LOOP_REGION as *mut ());
            return true;
        }
        if osr::osr_trace_enabled() {
            eprintln!(
                "[osr] {}: region not outlined, resume point from the body",
                func_arc.name.resolve_global().unwrap_or_default()
            );
        }
        publish_baseline_resume_points(cranelift, func_id, bead_id, func_arc, module_arc, asked_at);
    }
    true
}

/// The region of `def` from the loop header with ordinal `ordinal`,
/// outlined, optimised with `optimize`, compiled and published at the
/// header's site: the loop alone when `loop_only`, else everything from
/// the header on. It goes into `regions`, when given, under the bead
/// before the site is published. `None` when there was no such loop or the
/// region cannot stand alone.
#[allow(clippy::type_complexity)]
fn outline_resume_point(
    cranelift: &Arc<ZyntaxCraneliftBackend>,
    def: &ZyntaxFunctionDef,
    ordinal: u64,
    loop_only: bool,
    optimize: &(dyn Fn(HirFunction) -> HirFunction + Send + Sync),
    regions: Option<&Mutex<HashMap<u64, Vec<(HirId, Arc<HirFunction>)>>>>,
) -> Option<(HirId, Arc<HirFunction>)> {
    let bead_id = def.bead_id;
    let header = osr::find_loop_headers(&def.function)
        .get(ordinal as usize)
        .copied()?;
    let outlined = std::thread::scope(|scope| {
        std::thread::Builder::new()
            .name("zyntax-resume-points".into())
            .stack_size(16 << 20)
            .spawn_scoped(scope, || {
                let out = if loop_only {
                    cranelift.outlined_loop_at(def, header, optimize)
                } else {
                    cranelift.outlined_resume_point_at(def, header, optimize)
                };
                out.map(|out| {
                    let sites: Vec<(u64, usize)> = out
                        .sites
                        .iter()
                        .map(|(site, code)| (*site, *code as usize))
                        .collect();
                    (sites, out.region_id, out.region, out.loop_info)
                })
            })
            .map(|h| crate::host_heap::blocking(|| h.join()).unwrap_or_default())
            .unwrap_or_default()
    });
    let (sites, region_id, region, loop_info) = outlined?;
    let region = (region_id, Arc::new(region));
    if let Some(regions) = regions {
        let mut regions = regions.lock().unwrap();
        regions.entry(bead_id).or_default().push(region.clone());
    }
    for (site, code) in sites {
        let code = code as *mut ();
        if !code.is_null() && osr::helper_for(bead_id, site).is_null() {
            if osr::osr_trace_enabled() {
                eprintln!(
                    "[osr] {} site=0x{site:x}: outlined resume point",
                    def.function.name.resolve_global().unwrap_or_default()
                );
            }
            // How a frame continues is known before it can leave.
            if let Some(info) = &loop_info {
                osr::publish_loop_info(bead_id, site, Arc::clone(info));
            }
            osr::publish_helper(bead_id, site, code);
        }
    }
    Some(region)
}

/// The optimizing tier's resume points for an outlined region: the
/// region compiled there, its helpers published under the bead at the
/// region's own sites, which the probes of its baseline code ask at. The
/// frame in the region moves up mid-loop, as a frame in the body does.
/// The region's cell then enters the code above too.
#[cfg(feature = "llvm-backend")]
fn promote_outlined_region(
    llvm: &Arc<ZyntaxLlvmBackend>,
    bead: &Arc<Bead>,
    region_id: HirId,
    region: &Arc<HirFunction>,
    module_arc: &Arc<HirModule>,
    bead_id: u64,
    cranelift: &Arc<ZyntaxCraneliftBackend>,
    verbosity: u8,
) {
    let tier_idx = OptimizationTier::Optimized.index();
    let name = region.name.resolve_global().unwrap_or_default();
    if verbosity >= 1 || osr::osr_trace_enabled() {
        eprintln!(
            "[TieredBackend] Recompiling {region_id:?} ({name}) at tier {tier_idx} ({:?})",
            OptimizationTier::from_index(tier_idx)
        );
    }
    crate::hir_dump::dump_function_to_dir(region, module_arc, &format!("{name}-tier{tier_idx}"));
    let def = ZyntaxFunctionDef {
        id: region_id,
        function: Arc::clone(region),
        module: Arc::clone(module_arc),
        tier: tier_idx,
        bead_id,
    };
    let compiled =
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| llvm.compile(bead, def)))
            .unwrap_or_else(|_| {
                Err(beadie::CompileError::new(
                    "the LLVM compile panicked".to_string(),
                ))
            });
    match compiled {
        Ok(entry) if !entry.is_null() => {
            let key = cranelift.with_lock(|be| be.reload_key());
            crate::reload::set_call_target(key, region_id, entry as usize);
        }
        Ok(_) => {}
        Err(e) => {
            log::warn!("[TieredBackend] LLVM compile failed: {e}");
            if verbosity >= 1 || osr::osr_trace_enabled() {
                eprintln!("[TieredBackend] LLVM compile failed: {e}");
            }
        }
    }
}

/// Whether the function of `bead` has been entered at most once, by the
/// interpreter and by compiled code each.
#[cfg(feature = "llvm-backend")]
fn entered_at_most_once(bead: &Bead, bead_id: u64) -> bool {
    bead.invocation_count() <= 1 && osr::entry_calls(bead_id) <= 1
}

/// Compile the baseline's resume point at the loop header with ordinal
/// `asked_at` in `func_id` and publish it, off the requesting frame's
/// stack, which may be a fiber's. A helper the site already has is kept.
fn publish_baseline_resume_points(
    cranelift: &Arc<ZyntaxCraneliftBackend>,
    func_id: HirId,
    bead_id: u64,
    func_arc: &Arc<HirFunction>,
    module_arc: &Arc<HirModule>,
    asked_at: u64,
) {
    let def = ZyntaxFunctionDef {
        id: func_id,
        function: Arc::clone(func_arc),
        module: Arc::clone(module_arc),
        tier: OptimizationTier::Baseline.index(),
        bead_id,
    };
    // Only the header the frame asked at: that is the one it watches,
    // and it leaves through it at its next visit. A frame at another
    // header asks from there, with that site, when its turn comes. Not
    // made once no frame waits, whether it left or returned.
    let Some(header) = osr::find_loop_headers(&def.function)
        .get(asked_at as usize)
        .copied()
    else {
        return;
    };
    if !osr::frame_waiting(bead_id) {
        if osr::osr_trace_enabled() {
            eprintln!(
                "[osr] {}: no frame waits, resume point not made",
                func_arc.name.resolve_global().unwrap_or_default()
            );
        }
        return;
    }
    let points: Vec<(u64, usize)> = std::thread::scope(|scope| {
        std::thread::Builder::new()
            .name("zyntax-resume-points".into())
            .stack_size(16 << 20)
            .spawn_scoped(scope, || {
                cranelift
                    .resume_point_at(&def, header)
                    .into_iter()
                    .map(|(site, code)| (site, code as usize))
                    .collect::<Vec<_>>()
            })
            .map(|h| crate::host_heap::blocking(|| h.join()).unwrap_or_default())
            .unwrap_or_default()
    });
    for (site, code) in points {
        let code = code as *mut ();
        if !code.is_null() && osr::helper_for(bead_id, site).is_null() {
            if osr::osr_trace_enabled() {
                eprintln!(
                    "[osr] {} site=0x{site:x}: baseline resume point",
                    func_arc.name.resolve_global().unwrap_or_default()
                );
            }
            osr::publish_helper(bead_id, site, code);
        }
    }
}

/// The site a frame running `body` first asks at in a loop hot before the
/// first call, as the interpreter names it.
fn first_resume_site(body: &HirFunction) -> Option<u64> {
    let header = crate::loop_facts::first_hot_ask(body)?;
    Some(osr::osr_layout(body, header).ok()?.site_key())
}

/// Asks the optimizing tier for the function of `bead_id`, just compiled
/// at the baseline from `body`, as the baseline's probe at a loop asks
/// once visited often enough. Resume points are asked at each counted
/// loop that is hot and a frame can resume at, or else at the one of
/// those running most often: the frame is in one of them when the
/// optimizing tier's code lands, and moves there at its next header.
fn promote_static_hot(bead_id: u64, body: &HirFunction) {
    let dominators = osr::Dominators::compute(body);
    let resumable: Vec<(u64, u64)> = crate::loop_facts::hot_static_loops(body)
        .into_iter()
        .filter_map(|(header, runs)| {
            let layout = osr::osr_probe_layout_with(body, header, &dominators).ok()?;
            Some((layout.site_key(), runs))
        })
        .collect();
    let mut sites: Vec<u64> = resumable
        .iter()
        .filter(|(_, runs)| *runs >= crate::loop_facts::STATIC_HOT_TRIPS)
        .map(|(site, _)| *site)
        .collect();
    if sites.is_empty() {
        sites.extend(resumable.first().map(|(site, _)| *site));
    }
    let Some((&first, rest)) = sites.split_first() else {
        return;
    };
    for site in rest {
        osr::note_site_asked(bead_id, *site, true);
    }
    osr::osr_request_promotion(bead_id, first);
}

/// A loaded function as an interpreter's bindings see it.
struct BoundFunction {
    bound: TieredBound,
    module: Arc<HirModule>,
    function: Option<Arc<HirFunction>>,
    body_source: Option<Arc<LazyModule>>,
    bead_id: u64,
}

impl BoundFunction {
    fn of(entry: &FunctionEntry) -> Self {
        Self {
            bound: entry.bound.clone(),
            module: Arc::clone(&entry.module),
            function: entry.function.clone(),
            body_source: entry.body_source.clone(),
            bead_id: entry.bead_id,
        }
    }
}

/// The loaded functions as interpreters' bindings see them: kept by
/// the backend as functions load, change and go, and shared by every
/// binding rather than copied into each.
#[derive(Default)]
struct BindingView {
    functions: HashMap<HirId, BoundFunction>,
    by_bead: HashMap<u64, HirId>,
    /// The functions an interpreter ticks: see
    /// [`TieredBackend::set_ticked_functions`].
    ticked: HashSet<HirId>,
    lazy: HashSet<HirId>,
    finished: HashSet<HirId>,
}

/// The loaded functions and the backend pieces an interpreter's
/// callbacks reach, taken as they stand: every callback is made from
/// it, as often as asked and on any thread.
struct BindingParts {
    /// The backend's callbacks, which own a binding while it serves
    /// native calls.
    callbacks: Weak<RuntimeCallbacks>,
    view: Arc<RwLock<BindingView>>,
    /// The backend's binding generation when these parts were taken.
    generation: u64,
    cranelift: Arc<ZyntaxCraneliftBackend>,
    #[cfg(feature = "llvm-backend")]
    llvm: Option<Arc<ZyntaxLlvmBackend>>,
    tier2_backend: Tier2Backend,
    verbosity: u8,
    baseline_threshold: u32,
    enable_osr: bool,
    adapter: Arc<DropsInRegion<TieredAdapter>>,
    optimized_bodies: Arc<OptimizedBodies>,
    interp_bodies: Arc<InterpBodies>,
    make_interp_body: Option<Arc<dyn Fn(u64) -> Option<Arc<HirFunction>> + Send + Sync>>,
    compile_queue: Option<Arc<CompileQueue>>,
    first_compiles: Arc<FirstCompiles>,
    reload_key: u64,
}

impl BindingParts {
    /// Entry callback for the bytecode interpreter: ticks the function's
    /// bead as a native call would and hands back the native entry once
    /// there is one. The baseline of a function compiled at load is the
    /// code already in its cell; that of a function left for its first
    /// call is made by the same first-call compiler its stub uses, so
    /// the two never compile one function twice.
    fn tick_callback(
        &self,
        func_id: HirId,
    ) -> Option<Box<dyn FnMut() -> Option<*const u8> + Send>> {
        let view = self.view.read().unwrap_or_else(|e| e.into_inner());
        let entry = view.functions.get(&func_id)?;
        // Everything a compile needs, behind one count the closure
        // handed to beadie clones per call.
        struct Compile {
            /// The body a reload swapped in; otherwise the module's,
            /// read when a compile needs it rather than copied out per
            /// function at load.
            swapped: Option<Arc<HirFunction>>,
            source: Option<Arc<LazyModule>>,
            module: Arc<HirModule>,
            cranelift: Arc<ZyntaxCraneliftBackend>,
            #[cfg(feature = "llvm-backend")]
            llvm: Option<Arc<ZyntaxLlvmBackend>>,
            tier2_backend: Tier2Backend,
            verbosity: u8,
            func_id: HirId,
            bead_id: u64,
        }
        let ctx = Arc::new(Compile {
            swapped: entry.function.clone(),
            source: entry.body_source.clone(),
            module: Arc::clone(&entry.module),
            cranelift: Arc::clone(&self.cranelift),
            #[cfg(feature = "llvm-backend")]
            llvm: self.llvm.as_ref().map(Arc::clone),
            tier2_backend: self.tier2_backend,
            verbosity: self.verbosity,
            func_id,
            bead_id: entry.bead_id,
        });
        let bound = entry.bound.clone();
        let adapter = Arc::clone(&self.adapter);
        let lazy = view.lazy.contains(&func_id);
        let threshold = self.baseline_threshold.max(1);
        // Calls at which a function counts as warm: it will cross the
        // threshold if the program goes on as it has, so its compile is
        // asked of the worker then, and is done by the time the
        // threshold comes.
        let warm = (threshold / 4).max(2);
        let optimized_bodies = Arc::clone(&self.optimized_bodies);
        let queue = self.compile_queue.clone();
        let counter = queue.as_ref().map(|q| q.count_of(entry.bead_id));
        let first_compiles = Arc::clone(&self.first_compiles);
        drop(view);
        Some(Box::new(move || {
            if lazy && bound.bead().compiled().is_none() {
                // Counted here until the first-call compiler has made
                // the baseline and installed it in the bead; beadie's
                // own ladder takes over from there.
                let (count, _) = bound.bead().tick();
                if let Some(counter) = &counter {
                    counter.store(count, std::sync::atomic::Ordering::Relaxed);
                }
                // A loop hot before the first call: that call makes the
                // compile still queued, or waits a moment for the one
                // under way, and interprets if the code does not land.
                if count == 1
                    && let Some(queue) = &queue
                    && queue.asked_ahead(ctx.bead_id)
                {
                    let from = web_time::Instant::now();
                    let claimed = run_or_await_first_compile(
                        queue,
                        &first_compiles,
                        ctx.bead_id,
                        || {
                            ctx.module
                                .functions
                                .get(&ctx.func_id)
                                .is_some_and(|f| instruction_count(f) < EARLY_RESUME_INSTRUCTIONS)
                        },
                        first_call_wait(),
                        || {
                            osr::try_lazy_compile(ctx.bead_id);
                        },
                    );
                    crate::profiling::install_trace(format_args!(
                        "first call bead={} claimed={claimed} waited {:.3} ms code={}",
                        ctx.bead_id,
                        from.elapsed().as_secs_f64() * 1e3,
                        bound.bead().compiled().is_some()
                    ));
                }
                if bound.bead().compiled().is_none() {
                    if count >= threshold {
                        if !queue
                            .as_ref()
                            .is_some_and(|queue| queue.request_hot_call(ctx.bead_id, count))
                        {
                            let code = osr::try_lazy_compile(ctx.bead_id);
                            if !code.is_null() {
                                return Some(code);
                            }
                        }
                    } else if count >= warm
                        && let Some(queue) = &queue
                    {
                        // Warm: asked of the worker now, whatever it is
                        // doing, so the code is there by the time the
                        // threshold comes; nobody waits on this one.
                        queue.request_hot_call(ctx.bead_id, count);
                    }
                    return None;
                }
            }
            let ctx = Arc::clone(&ctx);
            let optimized_bodies = Arc::clone(&optimized_bodies);
            let code = adapter.on_invoke(&bound, move |tier, bead| {
                let c = &*ctx;
                if tier >= 1 {
                    wait_for_baseline_quiet();
                }
                // The baseline was compiled at load; the ladder above it
                // compiles anew, from the function's tier body. A quick
                // baseline has none until its replacement: the body is
                // optimised now, once, for both.
                if tier == 0 {
                    if let Some(p) = c.cranelift.with_lock(|be| be.get_function_ptr(c.func_id)) {
                        return p as *mut ();
                    }
                }
                let Some(body) = tier_body(
                    c.func_id,
                    c.bead_id,
                    c.swapped.as_ref(),
                    &optimized_bodies,
                    lazy,
                    &c.module,
                    c.source.as_ref(),
                ) else {
                    return ptr::null_mut();
                };
                let entry = compile_at_tier(
                    tier,
                    bead,
                    c.func_id,
                    c.bead_id,
                    &body,
                    &c.module,
                    &c.cranelift,
                    #[cfg(feature = "llvm-backend")]
                    c.llvm.as_ref(),
                    c.tier2_backend,
                    c.verbosity,
                );
                entry
            })?;
            Some(code as *const u8)
        }))
    }

    /// Makes the [`Self::tick_callback`] of each function the host has
    /// it tick at the function's first call.
    fn tick_source(
        self: &Arc<Self>,
    ) -> Box<dyn FnMut(HirId) -> Option<crate::hir_interp::TickCallback> + Send> {
        let parts = Arc::clone(self);
        Box::new(move |id| {
            let ticked = parts
                .view
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .ticked
                .contains(&id);
            if ticked {
                parts.tick_callback(id)
            } else {
                None
            }
        })
    }

    /// Where a module global lives in the ground tier, read when the
    /// interpreter first touches it.
    fn global_source(&self) -> crate::hir_interp::GlobalSource {
        let cranelift = Arc::clone(&self.cranelift);
        Arc::new(move |id| {
            cranelift
                .with_lock(|be| be.global_data_addr(id))
                .map(|(ptr, _)| ptr as *mut u8)
        })
    }

    /// The body the interpreter runs for each lazy function: the
    /// optimised one once its first compile has made it, so a frame can
    /// move to the code compiled from it; before that, the module's as
    /// lowered with its releases placed, since optimising a body before
    /// its first run cost every function the whole pipeline, run once or
    /// not, and a frame that warms leaves into a resume point optimised
    /// on its own. A body that arrived optimised gets what little the
    /// optimiser does to it. `None` leaves the module's body to the
    /// interpreter.
    fn body_source(&self) -> Box<dyn FnMut(HirId) -> Option<Arc<HirFunction>> + Send> {
        let view = Arc::clone(&self.view);
        let optimized_bodies = Arc::clone(&self.optimized_bodies);
        let interp_bodies = Arc::clone(&self.interp_bodies);
        let make_interp_body = self.make_interp_body.clone();
        Box::new(move |id: HirId| {
            let (lazy, finished, bead, source) = {
                let view = view.read().unwrap_or_else(|e| e.into_inner());
                let entry = view.functions.get(&id)?;
                (
                    view.lazy.contains(&id),
                    view.finished.contains(&id),
                    entry.bead_id,
                    entry.body_source.clone(),
                )
            };
            // A joined module's bodies, kept encoded once its code is
            // installed: the only functions outside `lazy` with a source.
            if !lazy {
                return source?.function(id).map(Arc::new);
            }
            let tier = match optimized_bodies.get(id) {
                Some(body) => Some(body),
                // A finished body kept encoded is decoded as it was
                // stored when no optimiser answers for it, as the
                // module's own copy would be.
                None if finished => Some(osr::lazy_optimized_body(bead).or_else(|| {
                    source
                        .as_ref()
                        .and_then(|source| source.function(id))
                        .map(Arc::new)
                })?),
                None => None,
            };
            if let Some(body) = tier {
                interp_bodies
                    .lock()
                    .unwrap()
                    .entry(id)
                    .or_default()
                    .tier_weak = Arc::downgrade(&body);
                return Some(body);
            }
            interp_body(&interp_bodies, id, bead, make_interp_body.as_ref())
        })
    }

    /// What the interpreter tells when the first frame run from a body
    /// [`Self::body_source`] gave returns: the interp body is
    /// let go once the function has native code, or then for a large
    /// body the first time, which is mostly run once. Answers whether
    /// it was.
    fn frame_exit_hook(&self) -> Box<dyn FnMut(HirId) -> bool + Send> {
        let view = Arc::clone(&self.view);
        let interp_bodies = Arc::clone(&self.interp_bodies);
        Box::new(move |id: HirId| {
            let bound = {
                let view = view.read().unwrap_or_else(|e| e.into_inner());
                if !view.lazy.contains(&id) {
                    return false;
                }
                match view.functions.get(&id) {
                    Some(f) => f.bound.clone(),
                    None => return false,
                }
            };
            let mut bodies = interp_bodies.lock().unwrap();
            let Some(entry) = bodies.get_mut(&id) else {
                return false;
            };
            let Some(body) = &entry.interp else {
                return false;
            };
            let native = bound.bead().compiled().is_some();
            if native || (!entry.remade && instruction_count(body) >= RUN_ONCE_INSTRUCTIONS) {
                entry.interp = None;
                return true;
            }
            false
        })
    }

    /// The module function behind a code address, for the interpreter's
    /// calls through pointers: a body the ground tier published, a
    /// stub, or the code a tier above installed in a bead.
    fn address_source(&self) -> Box<dyn Fn(usize) -> Option<HirId> + Send + Sync> {
        let cranelift = Arc::clone(&self.cranelift);
        let view = Arc::clone(&self.view);
        Box::new(move |addr: usize| {
            if let Some(id) = cranelift.with_lock(|be| be.function_at(addr)) {
                return Some(id);
            }
            let view = view.read().unwrap_or_else(|e| e.into_inner());
            view.functions
                .iter()
                .find(|(_, f)| {
                    f.bound
                        .bead()
                        .compiled()
                        .is_some_and(|p| p as usize == addr)
                })
                .map(|(id, _)| *id)
        })
    }

    /// The interpreter's bridge into native code: a thunk maker for
    /// call shapes, and the current entry of a function as compiled
    /// callers reach it (its cell, else the code compiled at load).
    #[allow(clippy::type_complexity)]
    fn bridge(
        &self,
    ) -> (
        Box<dyn FnMut(&crate::hir_interp::NativeSig) -> Option<*const u8> + Send>,
        Box<dyn Fn(HirId) -> Option<*const u8> + Send + Sync>,
        Box<dyn Fn(HirId) -> Option<u64> + Send + Sync>,
    ) {
        let cranelift = Arc::clone(&self.cranelift);
        let thunk = Box::new(move |sig: &crate::hir_interp::NativeSig| {
            cranelift.with_lock(|be| be.interp_thunk(sig).ok())
        });
        let cranelift = Arc::clone(&self.cranelift);
        let key = self.reload_key;
        let entry = Box::new(move |id: HirId| {
            let cell = crate::reload::call_target(key, id);
            if cell != 0 {
                return Some(cell as *const u8);
            }
            cranelift.with_lock(|be| be.entry_or_stub(id))
        });
        // With OSR off an interpreted loop stays where it is, as a
        // native one does.
        let view = self.enable_osr.then(|| Arc::clone(&self.view));
        let bead = Box::new(move |id: HirId| {
            let view = view.as_ref()?.read().unwrap_or_else(|e| e.into_inner());
            view.functions.get(&id).map(|f| f.bead_id)
        });
        (thunk, entry, bead)
    }
}

/// What an interpreter needs to run the loaded functions, made by
/// [`TieredBackend::interpreter_binding`]: bound into the runtime's own
/// interpreter, and into those that native calls of functions with no
/// code yet run in (see [`InterpreterBinding::serve_native_calls`]).
#[derive(Clone)]
pub struct InterpreterBinding {
    parts: Arc<BindingParts>,
    symbols: Arc<crate::hir_interp::SharedSymbols>,
    /// The backend's count of global moves when the binding was taken.
    globals_moved: u64,
}

impl InterpreterBinding {
    /// Give `interp` every symbol, global slot and callback.
    pub fn bind(&self, interp: &mut crate::hir_interp::HirInterpreter) {
        interp.share_symbols(Arc::clone(&self.symbols));
        interp.set_global_source(self.parts.global_source(), self.globals_moved);
        interp.set_tick_source(self.parts.tick_source(), self.parts.generation);
        interp.set_body_source(self.parts.body_source());
        interp.set_frame_exit_hook(self.parts.frame_exit_hook());
        interp.set_address_source(self.parts.address_source());
        let (thunk, entry, bead) = self.parts.bridge();
        interp.set_native_bridge(thunk, entry, bead);
    }

    /// Give `interp` each function's entry callback anew, as a reload
    /// that swapped bodies needs: each is made again at its next call.
    pub fn bind_ticks(&self, interp: &mut crate::hir_interp::HirInterpreter) {
        interp.clear_tick_callbacks();
        interp.set_tick_source(self.parts.tick_source(), self.parts.generation);
    }

    /// The function behind `bead_id` and the module it runs in.
    fn function_of_bead(&self, bead_id: u64) -> Option<(HirId, Arc<HirModule>)> {
        let view = self.parts.view.read().unwrap_or_else(|e| e.into_inner());
        let id = *view.by_bead.get(&bead_id)?;
        let f = view.functions.get(&id)?;
        Some((id, Arc::clone(&f.module)))
    }

    /// Run the calls native code makes to functions with no code yet in
    /// interpreters bound from this binding, so the caller goes on while
    /// the function's compile is asked of the workers, until another
    /// binding is served. Each thread keeps its own interpreters, one
    /// per call nested in another. `ZYNTAX_DISABLE_STUB_INTERPRETER=1`
    /// leaves such a call waiting for the compile; safe to run with.
    pub fn serve_native_calls(&self) {
        // The backend stopped since the binding was taken.
        let Some(callbacks) = self.parts.callbacks.upgrade() else {
            return;
        };
        if std::env::var_os("ZYNTAX_DISABLE_STUB_INTERPRETER").is_some() {
            callbacks.set_lazy_interpreter(None);
            return;
        }
        let generation = NATIVE_CALL_GENERATION.fetch_add(1, Ordering::AcqRel) + 1;
        let binding = self.clone();
        // A call runs interpreted while the function is warming: past
        // that it waits for the compile, as an interpreted call to a hot
        // function would, so a function native code calls often is not
        // held in the interpreter behind a busy worker.
        let warm = (binding.parts.baseline_threshold / 4).max(2);
        // Which beads' calls run interpreted at all, and which have had
        // their compile asked for.
        let eligible: Mutex<HashMap<u64, bool>> = Mutex::new(HashMap::default());
        let asked: Mutex<HashSet<u64>> = Mutex::new(HashSet::default());
        callbacks.set_lazy_interpreter(Some(Arc::new(move |bead_id, words, out| {
            let Some((func_id, module)) = binding.function_of_bead(bead_id) else {
                osr::note_lazy_declined(bead_id, "not a function of this binding");
                return false;
            };
            // A program function with no loop: a loop could hold the call
            // in the interpreter for its whole run, and a library body is
            // a shell in the module, compiled as it is.
            let runs = *eligible.lock().unwrap().entry(bead_id).or_insert_with(|| {
                let view = binding.parts.view.read().unwrap_or_else(|e| e.into_inner());
                view.lazy.contains(&func_id)
                    && !view.finished.contains(&func_id)
                    && module.functions.get(&func_id).is_some_and(|f| {
                        !f.blocks.is_empty() && osr::find_loop_headers(f).is_empty()
                    })
            });
            if !runs {
                osr::note_lazy_declined(bead_id, "a library function or one with a loop");
                return false;
            }
            if let Some(queue) = &binding.parts.compile_queue {
                let calls = queue
                    .count_of(bead_id)
                    .load(std::sync::atomic::Ordering::Relaxed);
                if calls >= warm {
                    osr::note_lazy_declined(bead_id, "warm already");
                    return false;
                }
                if asked.lock().unwrap().insert(bead_id) {
                    queue.request_for_native_caller(bead_id);
                }
            }
            let (idle, stale) = NATIVE_CALL_INTERPRETERS.with(|pool| {
                let mut pool = pool.borrow_mut();
                let own = &binding.parts.callbacks;
                let stale: Vec<IdleInterpreter> = pool
                    .extract_if(.., |idle| {
                        idle.generation != generation
                            && (idle.runtime.ptr_eq(own) || idle.runtime.strong_count() == 0)
                    })
                    .collect();
                let at = pool.iter().rposition(|idle| idle.generation == generation);
                (at.map(|at| pool.swap_remove(at).interp), stale)
            });
            // Each may hold the last handle of its backend: dropped with
            // the pool let go.
            drop(stale);
            let mut interp = idle.unwrap_or_else(|| {
                let started = web_time::Instant::now();
                let mut interp = crate::hir_interp::HirInterpreter::new();
                interp.use_native_allocator();
                binding.bind(&mut interp);
                if std::env::var_os("ZYNTAX_TRACE_LAZY").is_some() {
                    eprintln!(
                        "[lazy] bound an interpreter for native calls in {:.2} ms",
                        started.elapsed().as_secs_f64() * 1e3
                    );
                }
                interp
            });
            let ran = interp.call_from_native(&module, func_id, words, out);
            NATIVE_CALL_INTERPRETERS.with(|pool| {
                pool.borrow_mut().push(IdleInterpreter {
                    runtime: Weak::clone(&binding.parts.callbacks),
                    generation,
                    interp,
                })
            });
            match ran {
                Ok(true) => true,
                Ok(false) => {
                    osr::note_lazy_declined(bead_id, "its call does not travel one word a value");
                    false
                }
                // Native code has no way to take a failure back.
                Err(crate::hir_interp::InterpError::Stopped(message)) => {
                    crate::string_intrinsics::stop(&message)
                }
                Err(e) => {
                    let name = module
                        .functions
                        .get(&func_id)
                        .and_then(|f| f.name.resolve_global())
                        .unwrap_or_default();
                    eprintln!("an interpreted call of {name} from native code failed: {e}");
                    std::process::abort();
                }
            }
        })));
    }
}

/// Counts the bindings served to native calls, over every backend: an
/// interpreter bound from an earlier one of its backend is not used again.
static NATIVE_CALL_GENERATION: AtomicU64 = AtomicU64::new(0);

/// An interpreter a native call ran in, kept for the next.
struct IdleInterpreter {
    /// The backend it was bound from; it goes once that stops.
    runtime: Weak<RuntimeCallbacks>,
    /// The generation of the binding it was bound from.
    generation: u64,
    interp: crate::hir_interp::HirInterpreter,
}

thread_local! {
    /// The idle interpreters native calls on this thread ran in, those of
    /// every backend whose code the thread runs.
    static NATIVE_CALL_INTERPRETERS: std::cell::RefCell<Vec<IdleInterpreter>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// Drop the interpreters this thread keeps for the backend of `runtime`.
/// Each holds the handle that joins its workers, which has to go while
/// they can still run: a process that exits may have ended them.
fn drop_idle_interpreters(runtime: &Weak<RuntimeCallbacks>) {
    let own = NATIVE_CALL_INTERPRETERS.try_with(|pool| {
        pool.borrow_mut()
            .extract_if(.., |idle| idle.runtime.ptr_eq(runtime))
            .collect::<Vec<_>>()
    });
    // With the pool let go.
    drop(own);
}

pub fn compile_at_tier(
    tier_idx: usize,
    bead: &Arc<Bead>,
    func_id: HirId,
    bead_id: u64,
    func_arc: &Arc<HirFunction>,
    module_arc: &Arc<HirModule>,
    cranelift: &Arc<ZyntaxCraneliftBackend>,
    #[cfg(feature = "llvm-backend")] llvm: Option<&Arc<ZyntaxLlvmBackend>>,
    tier2_backend: Tier2Backend,
    verbosity: u8,
) -> *mut () {
    #[cfg(feature = "allocation-audit")]
    let _allocations = {
        #[allow(unused_mut)]
        let mut phase = crate::allocation_audit::Phase::Cranelift;
        #[cfg(feature = "llvm-backend")]
        if tier_idx == OptimizationTier::Optimized.index()
            && matches!(tier2_backend, Tier2Backend::LLVM)
            && llvm.is_some()
        {
            phase = crate::allocation_audit::Phase::Llvm;
        }
        crate::allocation_audit::Scope::enter(phase)
    };
    let def = ZyntaxFunctionDef {
        id: func_id,
        function: Arc::clone(func_arc),
        module: Arc::clone(module_arc),
        tier: tier_idx,
        bead_id,
    };

    if verbosity >= 1 || crate::osr::osr_trace_enabled() {
        eprintln!(
            "[TieredBackend] Recompiling {:?} ({}) at tier {} ({:?})",
            func_id,
            func_arc.name.resolve_global().unwrap_or_default(),
            tier_idx,
            OptimizationTier::from_index(tier_idx)
        );
    }
    crate::hir_dump::dump_function_to_dir(
        func_arc,
        module_arc,
        &format!(
            "{}-tier{tier_idx}",
            func_arc.name.resolve_global().unwrap_or_default()
        ),
    );

    #[cfg(feature = "llvm-backend")]
    if tier_idx == OptimizationTier::Optimized.index()
        && matches!(tier2_backend, Tier2Backend::LLVM)
    {
        if let Some(llvm) = llvm {
            let resume = def.clone();
            let asked = crate::osr::wanted_resume_points(bead_id, &resume.function);
            // A compile that panics is a compile that failed: the
            // promoter thread carries every later promotion.
            let compiled =
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| llvm.compile(bead, def)))
                    .unwrap_or_else(|_| {
                        Err(beadie::CompileError::new(
                            "the LLVM compile panicked".to_string(),
                        ))
                    });
            return match compiled {
                Ok(p) => {
                    // A loop the LLVM tier was asked for a resume point
                    // at and made none for would keep its running frame
                    // where it is; the Cranelift tier fills the slot
                    // instead. Sites asked at while it compiled get the
                    // LLVM tier's own from the install hook.
                    let missing: Vec<u64> = asked
                        .into_iter()
                        .filter(|site| crate::osr::helper_for(bead_id, *site).is_null())
                        .collect();
                    if !missing.is_empty() {
                        for (site, code) in cranelift.resume_points(&resume) {
                            if missing.contains(&site) && !code.is_null() {
                                if crate::osr::osr_trace_enabled() {
                                    eprintln!(
                                        "[osr] {} site=0x{site:x}: baseline resume point",
                                        resume.function.name.resolve_global().unwrap_or_default()
                                    );
                                }
                                crate::osr::publish_helper(bead_id, site, code);
                            }
                        }
                    }
                    osr::optimizing_tier_installed(bead_id, func_arc);
                    publish_promoted_entry(cranelift, func_id, bead_id, p);
                    p
                }
                Err(e) => {
                    log::warn!("[TieredBackend] LLVM compile failed: {e}");
                    if verbosity >= 1 || crate::osr::osr_trace_enabled() {
                        eprintln!("[TieredBackend] LLVM compile failed: {e}");
                    }
                    ptr::null_mut()
                }
            };
        }
    }

    // Cranelift is the baseline, and the optimizing tier too when the
    // config doesn't pick LLVM (or the LLVM feature is off): an explicit
    // request then recompiles the function with the current module.
    let _ = tier2_backend; // silence unused-variable when llvm-backend is off
    match cranelift.compile(bead, def) {
        Ok(p) => {
            if tier_idx == OptimizationTier::Optimized.index() {
                publish_promoted_entry(cranelift, func_id, bead_id, p);
            }
            p
        }
        Err(e) => {
            log::warn!("[TieredBackend] Cranelift compile failed: {e}");
            if verbosity >= 1 || crate::osr::osr_trace_enabled() {
                eprintln!("[TieredBackend] Cranelift compile failed: {e}");
            }
            ptr::null_mut()
        }
    }
}

fn publish_promoted_entry(
    cranelift: &ZyntaxCraneliftBackend,
    func_id: HirId,
    bead_id: u64,
    entry: *mut (),
) {
    if entry.is_null() {
        return;
    }
    let key = cranelift.with_lock(|backend| backend.reload_key());
    crate::reload::set_call_target(key, func_id, entry as usize);
    // Saved function pointers reach the same tier through their stable stub.
    osr::set_published_entry(bead_id, entry as usize);
}

/// How many modules were loaded, which was current, and how often
/// globals had moved, when a caller last read per-module answers: see
/// [`TieredBackend::error_flag_slots_since`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LoadedMark {
    loaded: usize,
    current: usize,
    moved: u64,
}

// ─────────────────────────────────────────────────────────────────────────────
// Statistics
// ─────────────────────────────────────────────────────────────────────────────

#[derive(Debug, Clone)]
pub struct TieredStatistics {
    pub profile_stats: crate::profiling::ProfileStatistics,
    pub baseline_functions: usize,
    pub optimized_functions: usize,
    pub queued_for_optimization: usize,
    pub currently_optimizing: usize,
}

impl TieredStatistics {
    pub fn format(&self) -> String {
        format!(
            "Tiered Compilation: {} Baseline (T0), {} Optimized (T1)\n\
             Queue: {} waiting, {} optimizing\n\
             {}",
            self.baseline_functions,
            self.optimized_functions,
            self.queued_for_optimization,
            self.currently_optimizing,
            self.profile_stats.format()
        )
    }
}

/// Per-site live-in layout of a function's loops: site key to
/// `(phi_count, live-in types)`. Two functions agree at a site exactly
/// when the frame one's probe writes is the frame the other's helper
/// reads.
/// Each resumable loop of `func` by its tag-less site (`osr::site_loop`):
/// the full site key and the layout a helper for it must share.
#[allow(clippy::type_complexity)]
fn site_layouts(
    func: &HirFunction,
) -> std::collections::HashMap<u64, (u64, (usize, Vec<crate::hir::HirType>))> {
    let mut map = std::collections::HashMap::default();
    for header in osr::find_loop_headers(func) {
        if let Ok(layout) = osr::osr_layout(func, header) {
            let site = layout.site_key();
            map.insert(
                osr::site_loop(site),
                (site, (layout.phi_count, layout.live_in_types.clone())),
            );
        }
    }
    map
}

/// Canonical layout of a type: the structural shape two generations
/// must share to read each other's state. Struct and union names are
/// ignored — only field order, types and packing bear on layout.
fn type_layout_key(ty: &crate::hir::HirType) -> String {
    fn go(ty: &crate::hir::HirType, out: &mut String, depth: usize) {
        use crate::hir::HirType as T;
        if depth > 16 {
            out.push('…');
            return;
        }
        match ty {
            T::Ptr(inner) => {
                out.push('*');
                go(inner, out, depth + 1);
            }
            T::Ref { pointee, .. } => {
                out.push('&');
                go(pointee, out, depth + 1);
            }
            T::Array(inner, n) => {
                out.push_str(&format!("[{n}]"));
                go(inner, out, depth + 1);
            }
            T::Vector(inner, n) => {
                out.push_str(&format!("<{n}>"));
                go(inner, out, depth + 1);
            }
            T::Struct(s) => {
                out.push_str(if s.packed { "s!{" } else { "s{" });
                for f in &s.fields {
                    go(f, out, depth + 1);
                    out.push(',');
                }
                out.push('}');
            }
            T::Union(u) => {
                out.push_str("u{");
                go(&u.discriminant_type, out, depth + 1);
                out.push(';');
                for v in &u.variants {
                    go(&v.ty, out, depth + 1);
                    out.push(',');
                }
                out.push('}');
            }
            other => out.push_str(&format!("{other:?}")),
        }
    }
    let mut out = String::new();
    go(ty, &mut out, 0);
    out
}

/// Rewrite the callee ids an edited function carries onto the running
/// module's ids, matched by name beforehand. Only id-carrying callables
/// change; symbol and intrinsic calls are name-based already.
fn remap_body(
    func: &mut HirFunction,
    id_remap: &std::collections::HashMap<HirId, HirId>,
    global_remap: &std::collections::HashMap<HirId, HirId>,
    effect_remap: &std::collections::HashMap<HirId, HirId>,
    effect_const_remap: &std::collections::HashMap<i64, i64>,
) {
    use crate::hir::{HirConstant, HirValueKind};

    // A value naming a global names the running program's global.
    for value in func.values.values_mut() {
        if let HirValueKind::Global(gid) = &mut value.kind {
            if let Some(mapped) = global_remap.get(gid) {
                *gid = *mapped;
            }
        }
    }

    let mut push_effect_args: Vec<HirId> = Vec::new();
    for block in func.blocks.values_mut() {
        for inst in &mut block.instructions {
            match inst {
                crate::hir::HirInstruction::Call { callee, args, .. } => match callee {
                    crate::hir::HirCallable::Function(id)
                    | crate::hir::HirCallable::FuncRef(id) => {
                        if let Some(mapped) = id_remap.get(id) {
                            *id = *mapped;
                        }
                    }
                    crate::hir::HirCallable::Symbol(name) => {
                        // The effect id a `with` scope pushes under is
                        // a plain constant by the time it reaches here;
                        // only its position in this call names it as an
                        // effect.
                        if name == "__zyntax_effect_push_handler" {
                            if let Some(arg) = args.first() {
                                push_effect_args.push(*arg);
                            }
                        }
                    }
                    _ => {}
                },
                crate::hir::HirInstruction::CreateClosure { function, .. } => {
                    if let Some(mapped) = id_remap.get(function) {
                        *function = *mapped;
                    }
                }
                crate::hir::HirInstruction::PerformEffect { effect_id, .. } => {
                    if let Some(mapped) = effect_remap.get(effect_id) {
                        *effect_id = *mapped;
                    }
                }
                _ => {}
            }
        }
    }

    for arg in push_effect_args {
        if let Some(value) = func.values.get_mut(&arg) {
            if let HirValueKind::Constant(HirConstant::I64(n)) = &mut value.kind {
                if let Some(mapped) = effect_const_remap.get(n) {
                    *n = *mapped;
                }
            }
        }
    }
}

#[cfg(test)]
#[path = "tiered_backend/queue_tests.rs"]
mod queue_tests;

#[cfg(test)]
mod tests {
    #[test]
    fn an_optimizing_compile_waits_only_when_the_cores_are_taken() {
        use super::baseline_leaves_a_core;
        // Nothing to wait for, whatever the cores.
        assert!(baseline_leaves_a_core(0, 1));
        // One baseline compile, the program and this compile: three threads.
        assert!(!baseline_leaves_a_core(1, 2));
        assert!(baseline_leaves_a_core(1, 3));
        assert!(!baseline_leaves_a_core(3, 4));
        assert!(baseline_leaves_a_core(2, 4));
    }

    #[test]
    fn a_stopped_backend_leaves_no_idle_interpreter() {
        use super::{IdleInterpreter, NATIVE_CALL_INTERPRETERS, TieredBackend, TieredConfig};
        use std::sync::Arc;

        // As a native call leaves one behind.
        let used = || {
            let backend = TieredBackend::new(TieredConfig::default()).expect("a backend");
            let binding = backend.interpreter_binding(Arc::default());
            let mut interp = crate::hir_interp::HirInterpreter::new();
            binding.bind(&mut interp);
            NATIVE_CALL_INTERPRETERS.with(|pool| {
                pool.borrow_mut().push(IdleInterpreter {
                    runtime: binding.parts.callbacks.clone(),
                    generation: 0,
                    interp,
                })
            });
            backend
        };
        let (stopped, running) = (used(), used());
        let (gone, kept) = (
            Arc::downgrade(&stopped.adapter),
            Arc::downgrade(&running.adapter),
        );
        drop(stopped);
        assert!(gone.upgrade().is_none(), "the workers are joined");
        NATIVE_CALL_INTERPRETERS.with(|pool| assert_eq!(pool.borrow().len(), 1));
        drop(running);
        assert!(kept.upgrade().is_none());
        NATIVE_CALL_INTERPRETERS.with(|pool| assert!(pool.borrow().is_empty()));
    }

    #[cfg(feature = "llvm-backend")]
    use super::llvm_whole_body_has_headroom;
    use super::{llvm_list_entry_has_headroom, record_profile_sample};
    use crate::hir::{
        HirCallable, HirFunction, HirFunctionSignature, HirInstruction, HirModule, HirParam,
        HirStructType, HirType, ParamOwnership,
    };
    use std::sync::atomic::{AtomicU64, Ordering};
    use zyntax_typed_ast::InternedString;

    fn calling_100_times(param: HirType) -> (HirFunction, HirModule) {
        let mut module = HirModule::new(InternedString::new_global("m"));
        let callee = HirFunction::new(
            InternedString::new_global("g"),
            HirFunctionSignature {
                params: vec![],
                returns: vec![HirType::Void],
                type_params: vec![],
                const_params: vec![],
                lifetime_params: vec![],
                is_variadic: false,
                is_async: false,
                is_fiber: false,
                effects: vec![],
                is_pure: false,
            },
        );
        let callee_id = callee.id;
        module.add_function(callee);
        let mut signature = module.functions[&callee_id].signature.clone();
        signature.params = vec![HirParam {
            id: crate::hir::HirId::new(),
            name: InternedString::new_global("p"),
            ty: param,
            attributes: Default::default(),
            ownership: ParamOwnership::default(),
        }];
        let mut f = HirFunction::new(InternedString::new_global("f"), signature);
        let entry = f.entry_block;
        for _ in 0..100 {
            f.blocks[&entry].instructions.push(HirInstruction::Call {
                result: None,
                callee: HirCallable::Function(callee_id),
                args: vec![],
                type_args: vec![],
                const_args: vec![],
                is_tail: false,
            });
        }
        (f, module)
    }

    #[test]
    fn only_a_list_header_parameter_is_held_to_the_call_budget() {
        let vec3 = HirType::Struct(HirStructType {
            name: Some(InternedString::new_global("Vec3")),
            fields: vec![HirType::F64, HirType::F64, HirType::F64].into(),
            packed: false,
        });
        let (f, module) = calling_100_times(vec3);
        assert!(llvm_list_entry_has_headroom(&f, &module));
        let list = HirType::Struct(HirStructType {
            name: Some(InternedString::new_global("List")),
            fields: vec![HirType::I64, HirType::I64, HirType::I64].into(),
            packed: false,
        });
        let (f, module) = calling_100_times(list);
        assert!(!llvm_list_entry_has_headroom(&f, &module));
    }

    #[cfg(feature = "llvm-backend")]
    #[test]
    fn oversized_body_is_left_to_region_promotion() {
        let (mut f, _) = calling_100_times(HirType::I64);
        assert!(llvm_whole_body_has_headroom(&f));
        while f.blocks.len() <= 2_048 {
            let id = crate::hir::HirId::new();
            f.blocks.insert(id, crate::hir::HirBlock::new(id));
        }
        assert!(!llvm_whole_body_has_headroom(&f));
    }

    #[test]
    fn sampled_profile_count_keeps_advancing() {
        let counter = AtomicU64::new(0);
        let calls = AtomicU64::new(0);
        for _ in 0..25 {
            record_profile_sample(&counter, &calls, 10);
        }
        assert_eq!(counter.load(Ordering::Relaxed), 3);
        assert_eq!(calls.load(Ordering::Relaxed), 25);
    }

    #[test]
    fn scratch_reaches_cached_bodies_without_a_lowered_copy() {
        use super::{OptimizedBodies, Scratch};
        use std::collections::{HashMap, HashSet};
        use std::sync::Arc;

        let (root, callees) = calling_100_times(HirType::I64);
        let id = root.id;
        let bodies = OptimizedBodies::default();
        bodies.replace(id, OptimizedBodies::filled(Arc::new(root)));
        let mut scratch = Scratch::new(&callees);
        scratch.reach(
            [id],
            &callees,
            &Default::default(),
            &bodies,
            &[id].into_iter().collect(),
        );
        assert!(scratch.done.contains(&id));
        assert_eq!(
            scratch.module.functions[&id]
                .blocks
                .values()
                .map(|b| b.instructions.len())
                .sum::<usize>(),
            100
        );
        assert!(
            callees
                .functions
                .keys()
                .all(|id| scratch.module.functions.contains_key(id))
        );
    }

    #[test]
    fn a_zero_sample_rate_disables_samples() {
        let counter = AtomicU64::new(0);
        let calls = AtomicU64::new(0);
        record_profile_sample(&counter, &calls, 0);
        assert_eq!(counter.load(Ordering::Relaxed), 0);
        assert_eq!(calls.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn a_first_call_makes_the_compile_no_worker_took() {
        use super::{CompileQueue, FirstCompiles, run_or_await_first_compile};
        use std::time::Duration;

        let queue = CompileQueue::new(Default::default(), 1);
        let first = FirstCompiles::default();
        let long = Duration::from_secs(60);
        for bead in [1, 2, 3] {
            queue.request_ahead(bead);
        }
        let mut made = Vec::new();
        // Small and queued: the caller compiles it, and the worker no
        // longer finds it. Asked for again, it is not queued twice.
        assert!(run_or_await_first_compile(
            &queue,
            &first,
            2,
            || true,
            long,
            || made.push(2)
        ));
        assert_eq!(made, [2]);
        queue.request_compile(2, Some(9));
        // Large and queued: the worker makes it next.
        assert!(!run_or_await_first_compile(
            &queue,
            &first,
            3,
            || false,
            long,
            || unreachable!("a large function is left to the worker")
        ));
        // No wait allowed: nothing is claimed.
        assert!(!run_or_await_first_compile(
            &queue,
            &first,
            1,
            || true,
            Duration::ZERO,
            || unreachable!("the call was not to wait")
        ));
        let mut order = Vec::new();
        while let Some(super::Job::Compile(bead, ..)) = queue.take() {
            order.push(bead);
        }
        assert_eq!(order, [3, 1]);
        // Taken by a worker and finished: neither claimed nor waited for.
        assert!(!run_or_await_first_compile(
            &queue,
            &first,
            1,
            || true,
            long,
            || unreachable!("a worker took the compile")
        ));
    }

    #[test]
    fn a_first_call_waits_only_while_its_compile_is_under_way() {
        let first: std::sync::Arc<super::FirstCompiles> = Default::default();
        let long = std::time::Duration::from_secs(60);
        let started = std::time::Instant::now();
        // Nothing under way.
        super::await_first_compile(&first, 1, long);
        // Under way past the limit.
        first.0.lock().unwrap().insert(1, None);
        let short = std::time::Duration::from_millis(5);
        super::await_first_compile(&first, 1, short);
        assert!(started.elapsed() >= short);
        // Published during the wait.
        let publisher = std::thread::spawn({
            let first = std::sync::Arc::clone(&first);
            move || {
                std::thread::sleep(short);
                first.0.lock().unwrap().insert(1, Some((8, false)));
                first.1.notify_all();
            }
        });
        super::await_first_compile(&first, 1, long);
        assert!(matches!(first.0.lock().unwrap().get(&1), Some(Some(_))));
        publisher.join().unwrap();
        assert!(started.elapsed() < long);
    }
}
