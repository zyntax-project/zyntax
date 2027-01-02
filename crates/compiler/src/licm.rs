//! HIR-level loop-invariant code motion.
//!
//! For each natural loop produced by `analysis::loops`, hoists pure
//! instructions whose operands are all defined outside the loop into
//! the loop's preheader block. The preheader is the unique
//! outside-the-loop predecessor of the header; we use it as-is
//! rather than synthesising one. Loops that don't have a unique
//! outside-the-loop predecessor are skipped — a separate "ensure
//! preheader" pass would be cheap to add later and is the only thing
//! gating us from broader coverage.
//!
//! ## What we hoist
//!
//! Pure, non-trapping instructions whose operands are *loop-
//! invariant* — defined outside the loop or in a block that
//! dominates the loop header:
//!
//!   * `Binary`           (add / sub / mul / bitwise / shifts /
//!                         comparisons, excluding `Div` and `Rem`
//!                         to avoid changing trap semantics)
//!   * `Unary`            (Neg / Not / FNeg)
//!   * `Cast`             (float-to-integer saturates, so it cannot trap)
//!   * `GetElementPtr`    — pure address arithmetic
//!   * `ExtractValue`     — pure aggregate field read
//!   * `Select`           — pure ternary
//!   * `Load`             — hoisted only when (a) its pointer operand
//!                          is loop-invariant AND (b) a per-Load
//!                          alias check proves no Store in the loop
//!                          body can write to overlapping memory. The
//!                          alias check walks back through GEP+Cast
//!                          chains on both the Load's pointer and
//!                          every Store's pointer to extract
//!                          `(root_ssa, byte_offset, byte_size)`
//!                          tuples, then disambiguates by root SSA
//!                          (different SSA values ⇒ different memory)
//!                          or by non-overlapping constant offsets on
//!                          the same root. Without this gate the
//!                          common ref-class hot loop where
//!                          `body.vx` is both read and written each
//!                          iteration silently deoptimises.
//!   * `Store`            — one non-volatile store to a global may move
//!                          when a counted loop runs at least once, the
//!                          store dominates every latch, and no other
//!                          observable instruction occurs in the loop
//!
//! ## What we don't touch
//!
//!   * General `Store` / atomics / fences
//!   * `Call` / `IndirectCall` — arbitrary side effects, even
//!                                marked-pure callees can observe
//!                                globals we don't model
//!   * `Alloca` — each iteration's alloca is distinct
//!   * Integer `Div` / `Rem` — moving them changes whether a
//!                              div-by-zero trap fires at all
//!   * `CreateClosure` / `AsyncSaveSlot` / `AsyncLoadSlot` —
//!                              identity / frame state
//!   * `Phi` — control-flow-dependent by definition
//!
//! ## Limits we currently accept
//!
//! No dominance check before hoisting a pure non-trapping op from a
//! conditionally-executed sub-block — hoisting `r = a + b` from inside
//! an `if` to preheader means `r` is computed unconditionally instead
//! of conditionally, extra work but not a different answer. A Load
//! can trap: an address a program keeps as an integer (an index read
//! only once a test says there is one) may be invalid off the branch
//! that tests it, so a Load through a pointer made from an integer
//! leaves the loop only from a block that dominates every latch, one
//! each continuing iteration runs.
//!
//! A position in a list is there only where the test of it held. A Load
//! behind such a test, a branch to a block that says why the program stops,
//! takes the test along: where it fails, the Load reads an address that is
//! always there, and what it gives is never used.
//!
//! ## Algorithm sketch
//!
//! 1. Build dominator tree + loop forest.
//! 2. For each loop (innermost first — propagates inner hoists to
//!    outer-loop visibility), determine the preheader: the unique
//!    predecessor of the header outside the loop body. Skip if
//!    absent or non-unique.
//! 3. Seed an *invariant set* with everything defined outside the
//!    loop body (any value whose defining block isn't in the loop).
//! 4. Iterate over instructions in the loop body. For each one
//!    whose result is not yet in the set and whose operands are all
//!    in the set and which is in our "safe to hoist" list, mark as
//!    invariant and queue for hoisting.
//! 5. Loop until no new invariants found. Each pass may unlock new
//!    candidates (transitive invariance).
//! 6. Move hoisted instructions to the END of the preheader's
//!    instruction list, immediately before its terminator. Order
//!    among hoisted instructions preserves their original block-
//!    visit order so operand definitions still come before uses.
//!
//! The hoist is a literal block-to-block move; it preserves SSA
//! because the result HirId is unchanged — every use that was
//! inside the loop now reads from a value defined in the preheader
//! (which dominates the loop body).

use crate::analysis::{DominatorTree, LoopForest, NaturalLoop};
use crate::hir::{
    BinaryOp, HirCallable, HirConstant, HirFunction, HirId, HirInstruction, HirModule,
    HirTerminator, HirType, HirValue, HirValueKind,
};
use crate::hir::{IdHashMap as HashMap, IdHashSet as HashSet};
use crate::loop_facts::{const_int, counted_loop};
use zyntax_typed_ast::InternedString;

/// Stats surfaced for callers / tests.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct LicmStats {
    /// Number of instructions hoisted to a preheader.
    pub hoisted: usize,
    /// Number of loops considered (whether or not anything hoisted).
    pub loops_visited: usize,
    /// Number of loops skipped because no unique preheader exists.
    pub loops_skipped_no_preheader: usize,
}

/// Run LICM over `func`.
pub fn run(func: &mut HirFunction) -> LicmStats {
    run_with(func, &HashSet::default(), &AliasNames::default())
}

/// [`run`], knowing which functions are pure and the struct types the
/// alias checks may rely on (see [`alias_names`]).
fn run_with(func: &mut HirFunction, pure: &HashSet<HirId>, exact: &AliasNames) -> LicmStats {
    // SSA construction doesn't reliably populate `block.successors` /
    // `block.predecessors` — different lowering paths write the
    // fields at different times, the optimisation passes that splice
    // the CFG don't always re-derive them, and our downstream
    // `DominatorTree` / `LoopForest` analyses both read directly off
    // those fields. Without this rebuild, LICM sees zero edges and
    // detects zero loops on every function — the pass becomes a
    // silent no-op. Rebuild the edges from terminators here so the
    // analyses are working from ground truth. Same shape as
    // `inline::rebuild_cfg_edges`; keeping a local copy avoids a
    // cross-module dep (LICM doesn't currently depend on `inline`).
    rebuild_cfg_edges(func);

    let dt = DominatorTree::of(func);
    let lf = LoopForest::detect(func, &dt);
    if lf.loops().is_empty() {
        return LicmStats::default();
    }

    let mut stats = LicmStats::default();

    // What every loop asks of the whole function, made once: where
    // each value is defined, and the address chains. Hoisting moves an
    // instruction into a preheader that lies in every enclosing loop's
    // body, so what the map says of it stays right for the loops still
    // to come, and hoisting makes no new value.
    let outside: HashSet<HirId> = func
        .values
        .iter()
        .filter(|(_, v)| !matches!(v.kind, crate::hir::HirValueKind::Instruction))
        .map(|(id, _)| *id)
        .collect();
    let mut value_block: HashMap<HirId, HirId> = HashMap::default();
    for (block_id, block) in &func.blocks {
        for inst in &block.instructions {
            if let Some(res) = instruction_result(inst) {
                value_block.insert(res, *block_id);
            }
        }
        for phi in &block.phis {
            value_block.insert(phi.result, *block_id);
        }
    }
    let addr_index = build_addr_index(func, exact);
    let from_integer = func
        .blocks
        .values()
        .flat_map(|b| b.instructions.iter())
        .filter_map(|inst| match inst {
            HirInstruction::Cast {
                op: crate::hir::CastOp::IntToPtr,
                result,
                ..
            } => Some(*result),
            _ => None,
        })
        .collect();
    let shared = Shared {
        outside,
        value_block,
        addr_index,
        from_integer,
        exact,
        stops: func
            .blocks
            .iter()
            .filter(|(_, b)| crate::string_intrinsics::only_says_why(b))
            .map(|(id, _)| *id)
            .collect(),
    };
    let mut origins = if shared.stops.is_empty() {
        HashMap::default()
    } else {
        origins_of(func)
    };

    // Innermost-first ordering — `LoopForest::loops()` already
    // returns smaller-body-first. Processing inner loops before
    // outer ones means an inner-loop hoist makes its result visible
    // to the outer-loop invariance check on the same run.
    for lp in lf.loops() {
        stats.loops_visited += 1;
        let preheader = match unique_outside_predecessor(func, lp, &dt) {
            Some(p) => p,
            None => {
                stats.loops_skipped_no_preheader += 1;
                continue;
            }
        };

        stats.hoisted += hoist_loop(func, lp, preheader, pure, &shared, &mut origins, &dt);
    }

    stats
}

/// Module-level entry — runs LICM on every function in `module`.
pub fn run_module(module: &mut HirModule) -> LicmStats {
    let mut total = LicmStats::default();
    // Functions inferred pure write nothing, so a call to one inside a
    // loop leaves every load in the loop invariant.
    let pure: HashSet<HirId> = module
        .functions
        .iter()
        .filter(|(_, f)| f.signature.is_pure)
        .map(|(id, _)| *id)
        .collect();
    let exact = alias_names(module);
    for func in module.functions_to_optimize() {
        let s = run_with(func, &pure, &exact);
        total.hoisted += s.hoisted;
        total.loops_visited += s.loops_visited;
        total.loops_skipped_no_preheader += s.loops_skipped_no_preheader;
    }
    total
}

/// Find the header's unique outside-the-loop predecessor. Returns
/// `None` when there is zero or more than one — we don't synthesise
/// a preheader in this pass.
/// Re-derive `block.successors` / `block.predecessors` from each
/// block's terminator. Idempotent; safe to call before any analysis
/// that reads those fields.
fn rebuild_cfg_edges(func: &mut HirFunction) {
    func.rebuild_cfg_edges_ignoring_patterns();
}

fn unique_outside_predecessor(
    func: &HirFunction,
    lp: &NaturalLoop,
    dt: &DominatorTree,
) -> Option<HirId> {
    let header = func.blocks.get(&lp.header)?;
    // A block nothing reaches enters no loop, whatever its branch says.
    let outside: Vec<HirId> = header
        .predecessors
        .iter()
        .copied()
        .filter(|p| !lp.body.contains(p) && dt.rpo_position(*p).is_some())
        .collect();
    if outside.len() == 1 {
        Some(outside[0])
    } else {
        None
    }
}

/// The struct type names alias checks rely on, spelled in
/// `module.types`: exact types (`HirModule::exact_struct_types`), where
/// pointers of two different ones never name the same bytes, and object
/// types (`HirModule::object_struct_types`), whose pointers never point
/// into a list's element storage.
#[derive(Default)]
pub(crate) struct AliasNames {
    pub(crate) exact: HashSet<InternedString>,
    pub(crate) objects: HashSet<InternedString>,
}

/// `module`'s [`AliasNames`].
pub(crate) fn alias_names(module: &HirModule) -> AliasNames {
    // ZYNTAX_DISABLE_TYPED_ALIAS=1 ignores exact and object struct types
    // in alias checks; safe to run with.
    static DISABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *DISABLED.get_or_init(|| std::env::var_os("ZYNTAX_DISABLE_TYPED_ALIAS").is_some()) {
        return AliasNames::default();
    }
    let names = |ids: &std::collections::HashSet<zyntax_typed_ast::TypeId>| {
        ids.iter()
            .filter_map(|id| match module.types.get(id)? {
                HirType::Struct(s) => s.name,
                HirType::Ptr(inner) => match &**inner {
                    HirType::Struct(s) => s.name,
                    _ => None,
                },
                _ => None,
            })
            .collect()
    };
    AliasNames {
        exact: names(&module.exact_struct_types),
        objects: names(&module.object_struct_types),
    }
}

/// What `hoist_loop` reads of the whole function, the same for each of
/// its loops.
struct Shared<'a> {
    /// Values that live in no block: parameters, constants, globals.
    outside: HashSet<HirId>,
    /// The block each instruction or phi result is defined in.
    value_block: HashMap<HirId, HirId>,
    addr_index: HashMap<HirId, AddrLink>,
    /// Pointers made from integers (`IntToPtr`): an address a program
    /// may keep as zero when there is nothing to point at.
    from_integer: HashSet<HirId>,
    /// The struct type names alias checks rely on.
    exact: &'a AliasNames,
    /// Blocks that say why the program stops.
    stops: HashSet<HirId>,
}

/// How a pointer was made, as far as its being there goes.
#[derive(Clone, Copy)]
enum Origin {
    Cast(HirId),
    /// Address arithmetic, by constants alone or not.
    Gep {
        base: HirId,
        fixed: bool,
    },
    /// Read from this address.
    Loaded(HirId),
    /// The first where a test held, else the second.
    Chosen(HirId, HirId),
    /// An allocation of this many bytes.
    Made(u64),
}

fn origins_of(func: &HirFunction) -> HashMap<HirId, Origin> {
    let constant = |id: &HirId| constant_i64_value(func, *id);
    let mut origins = HashMap::default();
    for inst in func.blocks.values().flat_map(|b| &b.instructions) {
        let (result, origin) = match inst {
            HirInstruction::Cast {
                result, operand, ..
            } => (result, Origin::Cast(*operand)),
            HirInstruction::GetElementPtr {
                result,
                ptr,
                indices,
                ..
            } => {
                let fixed = indices.iter().all(|i| constant(i).is_some());
                (result, Origin::Gep { base: *ptr, fixed })
            }
            HirInstruction::Load { result, ptr, .. } => (result, Origin::Loaded(*ptr)),
            HirInstruction::Select {
                result,
                true_val,
                false_val,
                ..
            } => (result, Origin::Chosen(*true_val, *false_val)),
            HirInstruction::Alloca {
                result, ty, count, ..
            } => {
                let count = count.as_ref().map_or(Some(1), constant).unwrap_or(0);
                let bytes = crate::value_layout::size_of_hir_ty(ty) as u64;
                (result, Origin::Made(bytes * count.max(0) as u64))
            }
            HirInstruction::Call {
                result: Some(result),
                callee: HirCallable::Intrinsic(crate::hir::Intrinsic::Malloc),
                args,
                ..
            } => {
                let bytes = args.first().and_then(constant).unwrap_or(0);
                (result, Origin::Made(bytes.max(0) as u64))
            }
            _ => continue,
        };
        origins.insert(*result, origin);
    }
    origins
}

/// What `ptr` is an offset from, and whether the offset is constant.
fn base_of(
    ptr: HirId,
    origins: &HashMap<HirId, Origin>,
    subst: &indexmap::IndexMap<HirId, HirId>,
) -> (HirId, bool) {
    let mut at = ptr;
    let mut all_fixed = true;
    for _ in 0..64 {
        at = subst.get(&at).copied().unwrap_or(at);
        at = match origins.get(&at) {
            Some(Origin::Cast(from)) => *from,
            Some(Origin::Gep { base, fixed }) => {
                all_fixed &= fixed;
                *base
            }
            _ => return (at, all_fixed),
        };
    }
    (at, false)
}

/// What a Load reads once no test stands before it.
enum Untested {
    /// The address it has: it is there whatever a test says.
    Same,
    /// This address where a test fails.
    Spare(HirId),
    /// Nothing known to be there.
    Nothing,
}

/// What a Load of `size` bytes at `ptr`, at `loc`, can read ahead of the
/// tests of positions it is behind.
fn untested(
    ptr: HirId,
    size: u32,
    loc: &MemLoc,
    origins: &HashMap<HirId, Origin>,
    subst: &indexmap::IndexMap<HirId, HirId>,
) -> Untested {
    let chosen = |p: HirId| {
        matches!(
            origins.get(&base_of(p, origins, subst).0),
            Some(Origin::Chosen(..))
        )
    };
    // An address always there: one something was read from, or what that
    // read fell back on.
    let spare = |p: HirId| {
        let mut at = p;
        for _ in 0..32 {
            match origins.get(&base_of(at, origins, subst).0) {
                Some(Origin::Chosen(_, other)) => at = *other,
                Some(Origin::Loaded(from)) if chosen(*from) => at = *from,
                _ => return Untested::Spare(at),
            }
        }
        Untested::Nothing
    };
    let (base, fixed) = base_of(ptr, origins, subst);
    let found = match origins.get(&base) {
        Some(Origin::Chosen(..)) => spare(base),
        Some(Origin::Loaded(from)) if !fixed || !loc.in_header || chosen(*from) => spare(*from),
        Some(Origin::Made(_)) if fixed && loc.in_header => Untested::Same,
        Some(Origin::Made(bytes)) if *bytes >= size as u64 => Untested::Spare(base),
        Some(Origin::Made(_)) => Untested::Nothing,
        _ if !fixed => Untested::Nothing,
        _ => Untested::Same,
    };
    match found {
        // A pointer was read at the spare address, so a word is there.
        Untested::Spare(_) if size == 0 || size > 8 => Untested::Nothing,
        found => found,
    }
}

/// The tests of positions in `lp`: the block, its condition and whether
/// that holds where the program goes on. From the outermost in.
fn position_tests(
    func: &HirFunction,
    lp: &NaturalLoop,
    shared: &Shared,
    dt: &DominatorTree,
) -> Vec<(HirId, HirId, bool)> {
    if shared.stops.is_empty() {
        return Vec::new();
    }
    let mut tests: Vec<(HirId, HirId, bool)> = lp
        .body
        .iter()
        .filter_map(|id| match func.blocks.get(id)?.terminator {
            HirTerminator::CondBranch {
                condition,
                true_target,
                false_target,
            } => {
                let stops = |b| shared.stops.contains(&b);
                (stops(true_target) != stops(false_target))
                    .then(|| (*id, condition, stops(false_target)))
            }
            _ => None,
        })
        .collect();
    tests.sort_by_key(|(block, ..)| dt.rpo_position(*block));
    tests
}

/// Whether `ptr` is made, through address arithmetic and casts, from
/// an integer.
fn made_from_integer(ptr: HirId, shared: &Shared) -> bool {
    let mut current = ptr;
    for _ in 0..64 {
        if shared.from_integer.contains(&current) {
            return true;
        }
        current = match shared.addr_index.get(&current) {
            Some(AddrLink::Cast(from)) => *from,
            Some(AddrLink::Gep { base, .. }) => *base,
            _ => return false,
        };
    }
    false
}

/// Hoist invariant instructions from `lp.body` into `preheader`.
/// Returns the number of instructions hoisted.
fn hoist_loop(
    func: &mut HirFunction,
    lp: &NaturalLoop,
    preheader: HirId,
    pure: &HashSet<HirId>,
    shared: &Shared,
    origins: &mut HashMap<HirId, Origin>,
    dt: &DominatorTree,
) -> usize {
    // Seed invariant set with every value defined outside the loop
    // body: one that lives in no block, or an instruction or phi
    // result whose block is not in `lp.body`.
    let mut invariant: HashSet<HirId> = shared.outside.clone();
    for (val_id, block_id) in &shared.value_block {
        if !lp.body.contains(block_id) {
            invariant.insert(*val_id);
        }
    }

    // Identity-phi propagation. A loop-header phi shaped as
    // `%p = phi T [%self, back-edge], [%init, preheader]` (every
    // non-self incoming equals %init AND %init is loop-invariant) is
    // a tautology — it always carries %init. Mark %p as invariant and
    // record the substitution `%p → %init` so any hoisted instruction
    // referencing %p gets rewritten to use %init (otherwise the
    // hoisted inst would land in the preheader and reference a SSA
    // value defined in the loop header — undefined at that point).
    // We don't delete the phi; it stays in the loop header so any in-
    // loop use of `%p` still works (the runtime phi value equals %init
    // either way).
    let mut identity_subst: indexmap::IndexMap<HirId, HirId> = indexmap::IndexMap::new();
    for _ in 0..64 {
        let mut changed = false;
        for &block_id in &lp.body {
            let Some(block) = func.blocks.get(&block_id) else {
                continue;
            };
            for phi in &block.phis {
                if invariant.contains(&phi.result) {
                    continue;
                }
                let mut consensus: Option<HirId> = None;
                let mut all_match = true;
                for (val, _pred) in &phi.incoming {
                    if *val == phi.result {
                        continue;
                    }
                    if !invariant.contains(val) {
                        all_match = false;
                        break;
                    }
                    match consensus {
                        None => consensus = Some(*val),
                        Some(prev) if prev == *val => {}
                        _ => {
                            all_match = false;
                            break;
                        }
                    }
                }
                if all_match {
                    if let Some(repl) = consensus {
                        invariant.insert(phi.result);
                        // Chase prior substitutions so the recorded
                        // replacement always resolves to a value
                        // defined outside the loop.
                        let mut final_repl = repl;
                        while let Some(&next) = identity_subst.get(&final_repl) {
                            if next == final_repl {
                                break;
                            }
                            final_repl = next;
                        }
                        identity_subst.insert(phi.result, final_repl);
                        changed = true;
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }

    // Pre-compute every Store's memory location in the loop body.
    // Used by the per-Load alias check below to decide whether a
    // candidate Load is safe to hoist. A Store's "location" is the
    // (root SSA pointer, byte offset) pair extracted by walking back
    // through GEP+Cast chains; if we can't trace the chain to a clean
    // (root, const_offset), the location is conservatively `None`
    // (treat as may-alias).
    let addr_index = &shared.addr_index;
    let store_locs: Vec<MemLoc> = lp
        .body
        .iter()
        .filter_map(|b| func.blocks.get(b))
        .flat_map(|b| b.instructions.iter())
        .filter_map(|inst| match inst {
            HirInstruction::Store { ptr, value, .. } => Some(extract_mem_loc(
                func,
                *ptr,
                value_byte_size(func, *value),
                &identity_subst,
                addr_index,
                shared.exact,
            )),
            // A vectorized store writes memory exactly as the scalar one
            // it replaced. Counting only the scalar spelling makes a
            // store invisible to the check the moment it is vectorized,
            // and a load of what it wrote is then free to leave the loop
            // and be read before the loop fills it.
            HirInstruction::VectorStore { ptr, value, .. } => Some(extract_mem_loc(
                func,
                *ptr,
                value_byte_size(func, *value),
                &identity_subst,
                addr_index,
                shared.exact,
            )),
            _ => None,
        })
        .collect();

    // A call the loop makes to anything not known pure may write any
    // memory a pointer reaches, a global included, and the stores it
    // makes are not in this body to be checked against. No load leaves
    // such a loop.
    let impure_call_in_loop = lp
        .body
        .iter()
        .filter_map(|b| func.blocks.get(b))
        .flat_map(|b| b.instructions.iter())
        .any(|inst| match inst {
            HirInstruction::Call { callee, .. } => match callee {
                HirCallable::Function(id) => !pure.contains(id),
                HirCallable::Intrinsic(i) => !crate::inline::is_inline_safe_intrinsic(*i),
                HirCallable::Symbol(name) => !crate::string_intrinsics::is_string_intrinsic(name),
                HirCallable::Indirect(_) | HirCallable::FuncRef(_) => true,
            },
            HirInstruction::IndirectCall { .. }
            | HirInstruction::CallClosure { .. }
            | HirInstruction::TraitMethodCall { .. }
            | HirInstruction::PerformEffect { .. }
            | HirInstruction::Atomic { .. }
            | HirInstruction::Fence { .. } => true,
            _ => false,
        });

    let tests = position_tests(func, lp, shared, dt);
    // Whether all of some tests hold, made once in the preheader.
    let mut all_hold: HashMap<Vec<(HirId, bool)>, HirId> = HashMap::default();

    // Iterate-to-fixed-point: each pass may unlock new candidates
    // because a hoisted instruction's result becomes invariant for
    // the next pass.
    let mut total_hoisted = 0;
    for _ in 0..32 {
        let mut to_hoist: Vec<(HirId, HirInstruction)> = Vec::new();
        let mut made: Vec<HirValue> = Vec::new();

        // Collect candidates from every block in the loop body.
        // Preserve original (block-iteration, position) order so
        // when we re-insert into the preheader, operand
        // definitions still precede their uses.
        for &block_id in &lp.body {
            let Some(block) = func.blocks.get(&block_id) else {
                continue;
            };
            for inst in &block.instructions {
                let Some(res) = instruction_result(inst) else {
                    continue;
                };
                if invariant.contains(&res) {
                    continue; // already invariant — was hoisted on
                    // a prior iteration or wasn't a body
                    // instruction.
                }
                if !is_safe_to_hoist(inst) {
                    continue;
                }
                if !operands_all_invariant(inst, &invariant) {
                    continue;
                }
                // Per-Load alias check: a Load with an invariant
                // pointer can only be safely hoisted if no Store in
                // the loop body might write to the same memory. We
                // walk back through GEP+Cast chains to extract the
                // (root, offset, size) tuple for the Load and for
                // every Store, then ask whether ranges may overlap.
                let mut spare = None;
                if let HirInstruction::Load { ptr, ty, .. } = inst {
                    if impure_call_in_loop {
                        continue;
                    }
                    // A load a branch guards may read through a pointer
                    // only that branch makes valid (an address kept as an
                    // integer, read once a test says it is not zero): such
                    // a load leaves the loop only when every iteration
                    // runs it.
                    if made_from_integer(*ptr, shared)
                        && !lp.latches.iter().all(|l| dt.dominates(block_id, *l))
                    {
                        continue;
                    }
                    let size = hir_ty_byte_size(ty);
                    let loc_of = |ptr: HirId| {
                        extract_mem_loc(func, ptr, size, &identity_subst, addr_index, shared.exact)
                    };
                    // One that took a test along reads one of two places.
                    let mut places = vec![*ptr];
                    let mut next = 0;
                    while let Some(place) = places.get(next).copied() {
                        match origins.get(&place) {
                            Some(Origin::Chosen(held, other)) if places.len() < 32 => {
                                places[next] = *held;
                                places.push(*other);
                            }
                            _ => next += 1,
                        }
                    }
                    if places.iter().any(|place| {
                        let load_loc = loc_of(*place);
                        // A Load with an entirely opaque root (no GEP+Cast
                        // chain we can trace) can't be disambiguated from
                        // any in-loop Store. Skip it.
                        load_loc.root.is_none() || store_locs.iter().any(|s| load_loc.may_alias(s))
                    }) {
                        continue;
                    }
                    let mut behind: Vec<(HirId, bool)> = Vec::new();
                    for (test, condition, holds) in &tests {
                        if *test != block_id
                            && dt.dominates(*test, block_id)
                            && !behind.contains(&(*condition, *holds))
                        {
                            behind.push((*condition, *holds));
                        }
                    }
                    if !behind.is_empty() {
                        match untested(*ptr, size, &loc_of(*ptr), origins, &identity_subst) {
                            Untested::Same => {}
                            Untested::Spare(at)
                                if behind.iter().all(|(c, _)| invariant.contains(c)) =>
                            {
                                spare = Some((at, behind));
                            }
                            _ => continue,
                        }
                    }
                }
                invariant.insert(res);
                let mut cloned = inst.clone();
                apply_subst(&mut cloned, &identity_subst);
                if let (Some((spare, behind)), HirInstruction::Load { ptr, .. }) =
                    (spare, &mut cloned)
                    && let Some(ty) = func.values.get(ptr).map(|v| v.ty.clone())
                {
                    let mut value = |ty: HirType, kind: HirValueKind| {
                        let id = HirId::new();
                        made.push(HirValue {
                            id,
                            ty,
                            kind,
                            span: None,
                        });
                        id
                    };
                    let resolve = |id: HirId| identity_subst.get(&id).copied().unwrap_or(id);
                    let mut holds: Option<HirId> = None;
                    for n in 1..=behind.len() {
                        if let Some(known) = all_hold.get(&behind[..n]) {
                            holds = Some(*known);
                            continue;
                        }
                        let (condition, wanted) = behind[n - 1];
                        let mut this = resolve(condition);
                        if !wanted {
                            let yes = value(
                                HirType::Bool,
                                HirValueKind::Constant(HirConstant::Bool(true)),
                            );
                            let not = value(HirType::Bool, HirValueKind::Instruction);
                            to_hoist.push((block_id, bool_op(BinaryOp::Xor, not, this, yes)));
                            this = not;
                        }
                        if let Some(before) = holds {
                            let both = value(HirType::Bool, HirValueKind::Instruction);
                            to_hoist.push((block_id, bool_op(BinaryOp::And, both, before, this)));
                            this = both;
                        }
                        all_hold.insert(behind[..n].to_vec(), this);
                        holds = Some(this);
                    }
                    if let Some(condition) = holds {
                        let other = value(ty.clone(), HirValueKind::Instruction);
                        to_hoist.push((
                            block_id,
                            HirInstruction::Cast {
                                op: crate::hir::CastOp::Bitcast,
                                result: other,
                                ty: ty.clone(),
                                operand: resolve(spare),
                            },
                        ));
                        origins.insert(other, Origin::Cast(spare));
                        let at = value(ty.clone(), HirValueKind::Instruction);
                        to_hoist.push((
                            block_id,
                            HirInstruction::Select {
                                result: at,
                                ty,
                                condition,
                                true_val: *ptr,
                                false_val: other,
                            },
                        ));
                        origins.insert(at, Origin::Chosen(*ptr, other));
                        origins.insert(res, Origin::Loaded(at));
                        *ptr = at;
                    }
                }
                to_hoist.push((block_id, cloned));
            }
        }

        if to_hoist.is_empty() {
            break;
        }

        for value in made {
            func.values.insert(value.id, value);
        }

        // Remove hoisted instructions from their original blocks.
        let hoisted_ids: HashSet<HirId> = to_hoist
            .iter()
            .filter_map(|(_, inst)| instruction_result(inst))
            .collect();
        for (block_id, _) in &to_hoist {
            if let Some(block) = func.blocks.get_mut(block_id) {
                block
                    .instructions
                    .retain(|inst| match instruction_result(inst) {
                        Some(r) => !hoisted_ids.contains(&r),
                        None => true,
                    });
            }
        }

        // Insert into the preheader, before its terminator (which
        // for HIR is stored separately from `instructions`, so we
        // just append).
        if let Some(ph) = func.blocks.get_mut(&preheader) {
            for (_, inst) in &to_hoist {
                ph.instructions.push(inst.clone());
            }
        }

        total_hoisted += to_hoist.len();
    }

    total_hoisted +=
        hoist_invariant_global_store(func, lp, preheader, &invariant, &identity_subst, dt);

    total_hoisted
}

fn bool_op(op: BinaryOp, result: HirId, left: HirId, right: HirId) -> HirInstruction {
    HirInstruction::Binary {
        op,
        result,
        ty: HirType::Bool,
        left,
        right,
    }
}

/// Move one idempotent global store out of a statically non-empty loop.
/// This handles execution metadata such as a current source line. With
/// no other observable instruction in the loop, repeating the same
/// store has the same final state as executing it once.
fn hoist_invariant_global_store(
    func: &mut HirFunction,
    lp: &NaturalLoop,
    preheader: HirId,
    invariant: &HashSet<HirId>,
    identity_subst: &indexmap::IndexMap<HirId, HirId>,
    dt: &DominatorTree,
) -> usize {
    let resolve = |id: HirId| *identity_subst.get(&id).unwrap_or(&id);
    let Ok(counted) = counted_loop(func, lp, &|id| const_int(func, resolve(id))) else {
        return 0;
    };
    if counted.trips <= 0 || lp.latches.is_empty() {
        return 0;
    }

    // The counted-loop header must be the only way out. Together with
    // a store block that dominates every latch, a positive trip count
    // proves the store executes before the loop exits.
    for (&block_id, block) in &func.blocks {
        if !lp.body.contains(&block_id) {
            continue;
        }
        if block
            .successors
            .iter()
            .any(|target| !lp.body.contains(target))
            && block_id != lp.header
        {
            return 0;
        }
    }

    let mut candidate: Option<(HirId, usize, HirInstruction)> = None;
    for &block_id in &lp.body {
        let Some(block) = func.blocks.get(&block_id) else {
            return 0;
        };
        for (index, inst) in block.instructions.iter().enumerate() {
            match inst {
                HirInstruction::Store {
                    value,
                    ptr,
                    volatile: false,
                    ..
                } if invariant.contains(value)
                    && invariant.contains(ptr)
                    && matches!(
                        func.values.get(&resolve(*ptr)).map(|v| &v.kind),
                        Some(crate::hir::HirValueKind::Global(_))
                    ) =>
                {
                    if candidate.is_some() {
                        return 0;
                    }
                    candidate = Some((block_id, index, inst.clone()));
                }
                HirInstruction::Binary { .. }
                | HirInstruction::Unary { .. }
                | HirInstruction::Cast { .. }
                | HirInstruction::GetElementPtr { .. }
                | HirInstruction::ExtractValue { .. }
                | HirInstruction::InsertValue { .. }
                | HirInstruction::Select { .. } => {}
                _ => return 0,
            }
        }
    }

    let Some((block_id, index, mut store)) = candidate else {
        return 0;
    };
    if !lp
        .latches
        .iter()
        .all(|latch| dt.dominates(block_id, *latch))
    {
        return 0;
    }

    apply_subst(&mut store, identity_subst);
    func.blocks
        .get_mut(&block_id)
        .unwrap()
        .instructions
        .remove(index);
    func.blocks
        .get_mut(&preheader)
        .unwrap()
        .instructions
        .push(store);
    1
}

/// Is `inst` shape we consider safe to relocate? Excludes ops with
/// side effects or non-deterministic trap semantics.
fn is_safe_to_hoist(inst: &HirInstruction) -> bool {
    match inst {
        HirInstruction::Binary { op, .. } => match op {
            // Integer Div / Rem can trap on zero — hoisting them
            // out of a loop changes whether the trap fires per
            // iteration, so we leave them in place.
            BinaryOp::Div | BinaryOp::Rem => false,
            _ => true,
        },
        // Float-to-integer conversions are total in every tier (out of range saturates, NaN is
        // zero), so they move like any other cast.
        HirInstruction::Unary { .. } | HirInstruction::Cast { .. } => true,
        HirInstruction::GetElementPtr { .. } | HirInstruction::ExtractValue { .. } => true,
        HirInstruction::Select { .. } => true,
        // `Load` is shape-eligible — the actual hoist decision is
        // gated on a per-Load alias check in `hoist_loop` that
        // proves no Store in the loop body writes to overlapping
        // memory. Returning `true` here just says "the instruction
        // shape is hoistable in principle"; the caller does the
        // soundness check.
        HirInstruction::Load { .. } => true,
        _ => false,
    }
}

/// Are every operand referenced by `inst` already in `invariant`?
fn operands_all_invariant(inst: &HirInstruction, invariant: &HashSet<HirId>) -> bool {
    let mut all_in = true;
    let check = |id: HirId| invariant.contains(&id);
    match inst {
        HirInstruction::Binary { left, right, .. } => {
            all_in = check(*left) && check(*right);
        }
        HirInstruction::Unary { operand, .. } => all_in = check(*operand),
        HirInstruction::Cast { operand, .. } => all_in = check(*operand),
        HirInstruction::GetElementPtr { ptr, indices, .. } => {
            all_in = check(*ptr) && indices.iter().all(|i| check(*i));
        }
        HirInstruction::ExtractValue { aggregate, .. } => all_in = check(*aggregate),
        HirInstruction::Load { ptr, .. } => all_in = check(*ptr),
        HirInstruction::Select {
            condition,
            true_val,
            false_val,
            ..
        } => {
            all_in = check(*condition) && check(*true_val) && check(*false_val);
        }
        _ => all_in = false,
    }
    all_in
}

/// Memory location of a Load/Store, used by the per-Load alias check.
///
/// `root` is the SSA value at the base of the GEP+Cast chain — for a
/// typical ref-class field access this is the body-pointer load/phi.
/// `offset` is the constant byte offset from that root (None if the
/// chain has a non-constant index along the way). `size` is the
/// byte width of the value being loaded/stored.
#[derive(Debug, Clone, Copy)]
pub(crate) struct MemLoc {
    root: Option<HirId>,
    offset: Option<u64>,
    size: u32,
    /// Where the root comes from, which decides what it may alias.
    root_kind: RootKind,
    /// The root's pointee type when it is an exact struct type: the
    /// root points at an object of that type.
    exact_type: Option<InternedString>,
    /// The root points at an object of an object struct type.
    object: bool,
    /// The access is into a list header: the chain to the root passes a
    /// value typed as one.
    in_header: bool,
}

/// Where a location's root pointer comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RootKind {
    /// An allocation this function made: no other root names it until
    /// it is stored and read back, and a read back is `Unknown`.
    Fresh,
    /// A parameter: an object that existed before the function began,
    /// so never one it allocates.
    Param,
    /// A module global: storage the compiler owns, which no object
    /// pointer points into.
    Global,
    /// A list's element storage, read from offset 0 of its header. Only
    /// the list's own operations allocate and reallocate it, so it lies
    /// inside no object and no header; two of them may still be one.
    Buffer,
    /// A phi, a loaded pointer, a call's result or anything else: it
    /// may name the same object as any root but a global.
    Unknown,
}

impl MemLoc {
    /// May the regions described by `self` and `other` overlap?
    ///
    /// Returns `true` conservatively when we can't prove they don't.
    /// Two different roots are disjoint when they point at objects of
    /// two different exact struct types, or when their [`RootKind`]s
    /// prove two objects; then the offsets do not matter. One root is
    /// compared by byte range.
    pub(crate) fn may_alias(&self, other: &MemLoc) -> bool {
        if self.distinct_exact_objects(other) || self.buffer_against_object(other) {
            return false;
        }
        match (self.root, other.root) {
            (Some(r1), Some(r2)) if r1 != r2 => {
                use RootKind::*;
                // Two different roots are two objects only when their
                // provenance says so; two parameters, or a phi and a
                // parameter, may be one object passed twice.
                !matches!(
                    (self.root_kind, other.root_kind),
                    (Global, _) | (_, Global) | (Fresh, Fresh) | (Fresh, Param) | (Param, Fresh)
                )
            }
            (None, _) | (_, None) => {
                // At least one side's root is opaque; can't reason.
                true
            }
            _ => {
                // Same root. Need byte-range info.
                let (Some(o1), s1, Some(o2), s2) =
                    (self.offset, self.size, other.offset, other.size)
                else {
                    // Same root but at least one offset/size is
                    // unknown: must conservatively assume overlap.
                    return true;
                };
                if s1 == 0 || s2 == 0 {
                    return true;
                }
                let end1 = o1.saturating_add(s1 as u64);
                let end2 = o2.saturating_add(s2 as u64);
                !(end1 <= o2 || end2 <= o1)
            }
        }
    }
}

impl MemLoc {
    /// Whether the two roots point at objects of two different exact
    /// struct types, which are two different objects.
    fn distinct_exact_objects(&self, other: &MemLoc) -> bool {
        matches!(
            (self.root, other.root, self.exact_type, other.exact_type),
            (Some(r1), Some(r2), Some(t1), Some(t2)) if r1 != r2 && t1 != t2
        )
    }

    /// Whether one side is in a list's element storage and the other in
    /// an object of an exact or object struct type or in a list header,
    /// which that storage never overlaps.
    fn buffer_against_object(&self, other: &MemLoc) -> bool {
        let object = |m: &MemLoc| m.exact_type.is_some() || m.object || m.in_header;
        (self.root_kind == RootKind::Buffer && other.root_kind != RootKind::Buffer && object(other))
            || (other.root_kind == RootKind::Buffer
                && self.root_kind != RootKind::Buffer
                && object(self))
    }

    /// Whether the two locations provably never overlap, without the
    /// assumption [`Self::may_alias`] makes that distinct roots name
    /// distinct objects: they lie in objects of two different exact
    /// struct types, or one is a list's element storage and the other an
    /// object or a header.
    pub(crate) fn provably_disjoint(&self, other: &MemLoc) -> bool {
        self.distinct_exact_objects(other) || self.buffer_against_object(other)
    }
}

/// Compact representation of the GEP/Cast chain we need to chase.
/// Owning copies of operands/indices keep us from holding a borrow on
/// `func.blocks` while the alias check runs.
pub(crate) enum AddrLink {
    /// Bitcast — chase to the operand verbatim.
    Cast(HirId),
    /// GEP — chase to `base`, optionally with constant byte-offset
    /// contribution from the indices (`None` if any index was
    /// non-constant).
    Gep {
        base: HirId,
        const_offset: Option<u64>,
    },
    /// A pointer read out of a struct field — chase to the aggregate.
    Field { aggregate: HirId, index: u32 },
    /// An allocation this function makes: a root, and a fresh object.
    Fresh,
    /// A list's element storage read from its header: a root.
    Buffer,
}

/// Build a `HirId → AddrLink` lookup over every `Cast` / `GEP`
/// instruction in `func`. Built once per `hoist_loop` call and
/// shared across the per-Load and per-Store alias-check chases.
/// Without this index every chase step walked `func.blocks ×
/// instructions` looking for the defining instruction — for a
/// function with N instructions and K Loads we paid O(N²·K).
pub(crate) fn build_addr_index(func: &HirFunction, exact: &AliasNames) -> HashMap<HirId, AddrLink> {
    let mut idx: HashMap<HirId, AddrLink> = HashMap::default();
    for block in func.blocks.values() {
        for inst in &block.instructions {
            match inst {
                HirInstruction::Alloca { result, .. }
                | HirInstruction::Call {
                    result: Some(result),
                    callee: HirCallable::Intrinsic(crate::hir::Intrinsic::Malloc),
                    ..
                } => {
                    idx.insert(*result, AddrLink::Fresh);
                }
                HirInstruction::Cast {
                    result, operand, ..
                } => {
                    idx.insert(*result, AddrLink::Cast(*operand));
                }
                // Reading a pointer out of a struct is another way to
                // name it. A tensor reaches its buffer this way, so a
                // load and a store of the same element arrive holding
                // two ids for one pointer; compared as roots they look
                // unrelated, and a load nothing may write to is a load
                // free to leave the loop. Chasing to the aggregate and
                // the field makes both sides say the same thing.
                HirInstruction::ExtractValue {
                    result,
                    aggregate,
                    indices,
                    ..
                } if indices.len() == 1 => {
                    idx.insert(
                        *result,
                        AddrLink::Field {
                            aggregate: *aggregate,
                            index: indices[0],
                        },
                    );
                }
                HirInstruction::GetElementPtr {
                    result,
                    ptr: base,
                    indices,
                    ..
                } => {
                    let mut const_offset: Option<u64> = Some(0);
                    for &id in indices {
                        if let Some(off) = const_offset {
                            if let Some(v) = constant_i64_value(func, id) {
                                const_offset = Some(off.saturating_add(v as u64));
                            } else {
                                const_offset = None;
                            }
                        }
                    }
                    idx.insert(
                        *result,
                        AddrLink::Gep {
                            base: *base,
                            const_offset,
                        },
                    );
                }
                _ => {}
            }
        }
    }
    // Two loads of a pointer from one address name one object: the
    // second reads as the first, so a store through either is a store
    // through both. A list's element pointer is read from its header
    // wherever it is needed, and a hoisted read of an element must see
    // the stores to it made through another copy of that pointer.
    let mut loaded_from: HashMap<(HirId, u64), HirId> = HashMap::default();
    let no_subst = indexmap::IndexMap::new();
    for block in func.blocks.values() {
        for inst in &block.instructions {
            let HirInstruction::Load {
                result,
                ptr,
                ty: HirType::Ptr(_),
                ..
            } = inst
            else {
                continue;
            };
            let at = extract_mem_loc(func, *ptr, 8, &no_subst, &idx, exact);
            let (Some(root), Some(offset)) = (at.root, at.offset) else {
                continue;
            };
            match loaded_from.get(&(root, offset)) {
                Some(first) => {
                    idx.insert(*result, AddrLink::Cast(*first));
                }
                None => {
                    loaded_from.insert((root, offset), *result);
                    // A header's first word is its element storage.
                    if offset == 0
                        && func
                            .values
                            .get(ptr)
                            .is_some_and(|v| crate::ssa::is_list_header(&v.ty))
                    {
                        idx.insert(*result, AddrLink::Buffer);
                    }
                }
            }
        }
    }
    idx
}

/// Walk back through GEP+Cast chains starting at `ptr` to extract a
/// `MemLoc { root, offset, size }`. `size` comes from the caller
/// (byte width of the Load/Store's value type). The chain step
/// lookup is O(1) via the pre-built `addr_index`.
pub(crate) fn extract_mem_loc(
    func: &HirFunction,
    ptr: HirId,
    size: u32,
    identity_subst: &indexmap::IndexMap<HirId, HirId>,
    addr_index: &HashMap<HirId, AddrLink>,
    exact: &AliasNames,
) -> MemLoc {
    let mut current = identity_subst.get(&ptr).copied().unwrap_or(ptr);
    let mut total_offset: u64 = 0;
    let mut offset_known = true;
    let header = |id: HirId| {
        func.values
            .get(&id)
            .is_some_and(|v| crate::ssa::is_list_header(&v.ty))
    };
    let mut in_header = header(current);
    // Cap the chase depth so a malformed SSA graph can't lock up.
    for _ in 0..32 {
        in_header |= header(current);
        match addr_index.get(&current) {
            Some(AddrLink::Cast(operand)) => {
                current = identity_subst.get(operand).copied().unwrap_or(*operand);
            }
            Some(AddrLink::Field { aggregate, index }) => {
                // Two pointers read out of one struct resolve to that
                // struct, and the offset stops being known: whatever
                // they address is not laid out inside it. Two different
                // fields therefore read as may-alias, which is the safe
                // answer and the one that keeps a load next to the store
                // that fills it.
                let _ = index;
                offset_known = false;
                current = *aggregate;
                continue;
            }
            Some(AddrLink::Gep { base, const_offset }) => {
                match const_offset {
                    Some(v) => total_offset = total_offset.saturating_add(*v),
                    None => offset_known = false,
                }
                current = identity_subst.get(base).copied().unwrap_or(*base);
            }
            Some(AddrLink::Fresh | AddrLink::Buffer) | None => break,
        }
    }
    let root_value = func.values.get(&current);
    let root_kind = match root_value.map(|v| &v.kind) {
        Some(crate::hir::HirValueKind::Parameter(_)) => RootKind::Param,
        Some(crate::hir::HirValueKind::Global(_)) => RootKind::Global,
        _ if matches!(addr_index.get(&current), Some(AddrLink::Fresh)) => RootKind::Fresh,
        _ if matches!(addr_index.get(&current), Some(AddrLink::Buffer)) => RootKind::Buffer,
        _ => RootKind::Unknown,
    };
    let pointee = match root_value.map(|v| &v.ty) {
        Some(HirType::Ptr(inner)) => match &**inner {
            HirType::Struct(s) => s.name,
            _ => None,
        },
        _ => None,
    };
    let exact_type = pointee.filter(|n| exact.exact.contains(n));
    let object = pointee.is_some_and(|n| exact.objects.contains(&n));
    MemLoc {
        root: Some(current),
        offset: if offset_known {
            Some(total_offset)
        } else {
            None
        },
        size,
        root_kind,
        exact_type,
        object,
        in_header,
    }
}

/// Constant i64 value of `id` if its SSA value is a `Constant::I64`
/// (or a small-int constant promotable to i64). Returns `None` for
/// non-constants.
fn constant_i64_value(func: &HirFunction, id: HirId) -> Option<i64> {
    let v = func.values.get(&id)?;
    match &v.kind {
        crate::hir::HirValueKind::Constant(c) => match c {
            HirConstant::I8(x) => Some(*x as i64),
            HirConstant::I16(x) => Some(*x as i64),
            HirConstant::I32(x) => Some(*x as i64),
            HirConstant::I64(x) => Some(*x),
            HirConstant::U8(x) => Some(*x as i64),
            HirConstant::U16(x) => Some(*x as i64),
            HirConstant::U32(x) => Some(*x as i64),
            HirConstant::U64(x) => Some(*x as i64),
            _ => None,
        },
        _ => None,
    }
}

/// Byte size of an `HirType` for the purpose of alias-range checks.
/// Conservative — returns 0 for shapes we don't model, which makes
/// the alias check default to "may overlap".
pub(crate) fn hir_ty_byte_size(ty: &HirType) -> u32 {
    match ty {
        HirType::I8 | HirType::U8 | HirType::Bool => 1,
        HirType::I16 | HirType::U16 => 2,
        HirType::I32 | HirType::U32 | HirType::F32 => 4,
        HirType::I64 | HirType::U64 | HirType::F64 => 8,
        HirType::I128 | HirType::U128 => 16,
        HirType::Ptr(_) | HirType::Ref { .. } => 8,
        _ => 0,
    }
}

/// Byte size of the value at `id`, derived from its HIR type.
pub(crate) fn value_byte_size(func: &HirFunction, id: HirId) -> u32 {
    func.values
        .get(&id)
        .map(|v| hir_ty_byte_size(&v.ty))
        .unwrap_or(0)
}

/// Rewrite every operand of `inst` whose id matches a key in `subst`
/// to the mapped value. Used at hoist time to replace identity-phi
/// references with the phi's preheader incoming value, so the hoisted
/// instruction in the preheader doesn't reference a SSA value defined
/// in the loop header.
fn apply_subst(inst: &mut HirInstruction, subst: &indexmap::IndexMap<HirId, HirId>) {
    if subst.is_empty() {
        return;
    }
    let r = |id: &mut HirId| {
        if let Some(&v) = subst.get(id) {
            *id = v;
        }
    };
    match inst {
        HirInstruction::Binary { left, right, .. } => {
            r(left);
            r(right);
        }
        HirInstruction::Unary { operand, .. } => r(operand),
        HirInstruction::Cast { operand, .. } => r(operand),
        HirInstruction::GetElementPtr { ptr, indices, .. } => {
            r(ptr);
            for i in indices.iter_mut() {
                r(i);
            }
        }
        HirInstruction::ExtractValue { aggregate, .. } => r(aggregate),
        HirInstruction::InsertValue {
            aggregate, value, ..
        } => {
            r(aggregate);
            r(value);
        }
        HirInstruction::Load { ptr, .. } => r(ptr),
        HirInstruction::Select {
            condition,
            true_val,
            false_val,
            ..
        } => {
            r(condition);
            r(true_val);
            r(false_val);
        }
        _ => {}
    }
}

fn instruction_result(inst: &HirInstruction) -> Option<HirId> {
    match inst {
        HirInstruction::Binary { result, .. } => Some(*result),
        HirInstruction::Unary { result, .. } => Some(*result),
        HirInstruction::Cast { result, .. } => Some(*result),
        HirInstruction::GetElementPtr { result, .. } => Some(*result),
        HirInstruction::ExtractValue { result, .. } => Some(*result),
        HirInstruction::InsertValue { result, .. } => Some(*result),
        HirInstruction::Load { result, .. } => Some(*result),
        HirInstruction::Alloca { result, .. } => Some(*result),
        HirInstruction::Call { result, .. } => *result,
        HirInstruction::IndirectCall { result, .. } => *result,
        HirInstruction::Select { result, .. } => Some(*result),
        HirInstruction::Atomic { result, .. } => Some(*result),
        _ => None,
    }
}

// ─── tests ────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hir::{
        BinaryOp, HirBlock, HirFunctionSignature, HirTerminator, HirType, HirValue, HirValueKind,
    };
    use zyntax_typed_ast::InternedString;

    #[test]
    fn float_to_integer_conversions_move_because_every_tier_saturates_them() {
        use crate::hir::CastOp;
        let cast = |op, ty| HirInstruction::Cast {
            result: HirId::new(),
            ty,
            op,
            operand: HirId::new(),
        };
        // Out of range saturates and NaN is zero in the interpreter, Cranelift and LLVM, so a
        // conversion may run ahead of the test that guards its result.
        assert!(is_safe_to_hoist(&cast(CastOp::FpToSi, HirType::I64)));
        assert!(is_safe_to_hoist(&cast(CastOp::FpToUi, HirType::U64)));
        assert!(is_safe_to_hoist(&cast(CastOp::SiToFp, HirType::F64)));
        assert!(is_safe_to_hoist(&cast(CastOp::SExt, HirType::I64)));
    }

    fn empty_sig(ret: HirType) -> HirFunctionSignature {
        HirFunctionSignature {
            params: vec![],
            returns: vec![ret],
            type_params: vec![],
            const_params: vec![],
            lifetime_params: vec![],
            is_variadic: false,
            is_async: false,
            is_fiber: false,
            effects: vec![],
            is_pure: false,
        }
    }

    fn mk_func() -> (HirFunction, HirId, HirId, HirId, HirId) {
        // Build the canonical while-loop shape:
        //   entry → header → body → header (back edge)
        //              ↓
        //             exit
        let mut f = HirFunction::new(InternedString::new_global("t"), empty_sig(HirType::I32));
        let entry = HirId::new();
        let header = HirId::new();
        let body = HirId::new();
        let exit = HirId::new();
        f.entry_block = entry;
        f.blocks.clear();
        for id in [entry, header, body, exit] {
            f.blocks.insert(id, HirBlock::new(id));
        }
        f.blocks.get_mut(&entry).unwrap().successors = vec![header];
        f.blocks.get_mut(&header).unwrap().predecessors = vec![entry, body];
        f.blocks.get_mut(&header).unwrap().successors = vec![body, exit];
        f.blocks.get_mut(&body).unwrap().predecessors = vec![header];
        f.blocks.get_mut(&body).unwrap().successors = vec![header];
        f.blocks.get_mut(&exit).unwrap().predecessors = vec![header];

        let cond_id = HirId::new();
        f.values.insert(
            cond_id,
            HirValue {
                id: cond_id,
                ty: HirType::Bool,
                kind: HirValueKind::Constant(crate::hir::HirConstant::Bool(true)),
                span: None,
            },
        );
        f.blocks.get_mut(&entry).unwrap().terminator = HirTerminator::Branch { target: header };
        f.blocks.get_mut(&header).unwrap().terminator = HirTerminator::CondBranch {
            condition: cond_id,
            true_target: body,
            false_target: exit,
        };
        f.blocks.get_mut(&body).unwrap().terminator = HirTerminator::Branch { target: header };
        f.blocks.get_mut(&exit).unwrap().terminator = HirTerminator::Return { values: vec![] };

        (f, entry, header, body, exit)
    }

    fn add_param(f: &mut HirFunction, ty: HirType, idx: u32) -> HirId {
        let id = HirId::new();
        f.values.insert(
            id,
            HirValue {
                id,
                ty,
                kind: HirValueKind::Parameter(idx),
                span: None,
            },
        );
        id
    }

    fn add_inst(f: &mut HirFunction, ty: HirType) -> HirId {
        let id = HirId::new();
        f.values.insert(
            id,
            HirValue {
                id,
                ty,
                kind: HirValueKind::Instruction,
                span: None,
            },
        );
        id
    }

    fn add_i64_const(f: &mut HirFunction, value: i64) -> HirId {
        let id = HirId::new();
        f.values.insert(
            id,
            HirValue {
                id,
                ty: HirType::I64,
                kind: HirValueKind::Constant(crate::hir::HirConstant::I64(value)),
                span: None,
            },
        );
        id
    }

    fn counted_global_store_loop(bound_value: i64) -> (HirFunction, HirId, HirId) {
        let (mut f, entry, header, body, _exit) = mk_func();
        let init = add_i64_const(&mut f, 0);
        let bound = add_i64_const(&mut f, bound_value);
        let step = add_i64_const(&mut f, 1);
        let line = add_i64_const(&mut f, 11);
        let global = HirId::new();
        f.values.insert(
            global,
            HirValue {
                id: global,
                ty: HirType::Ptr(std::sync::Arc::new(HirType::I64)),
                kind: HirValueKind::Global(HirId::new()),
                span: None,
            },
        );
        let induction = add_inst(&mut f, HirType::I64);
        let condition = add_inst(&mut f, HirType::Bool);
        let next = add_inst(&mut f, HirType::I64);
        f.blocks
            .get_mut(&header)
            .unwrap()
            .phis
            .push(crate::hir::HirPhi {
                result: induction,
                ty: HirType::I64,
                incoming: vec![(init, entry), (next, body)],
            });
        f.blocks
            .get_mut(&header)
            .unwrap()
            .instructions
            .push(HirInstruction::Binary {
                op: BinaryOp::Lt,
                result: condition,
                ty: HirType::Bool,
                left: induction,
                right: bound,
            });
        f.blocks.get_mut(&header).unwrap().terminator = HirTerminator::CondBranch {
            condition,
            true_target: body,
            false_target: _exit,
        };
        let body_block = f.blocks.get_mut(&body).unwrap();
        body_block.instructions.push(HirInstruction::Store {
            value: line,
            ptr: global,
            align: 8,
            volatile: false,
        });
        body_block.instructions.push(HirInstruction::Binary {
            op: BinaryOp::Add,
            result: next,
            ty: HirType::I64,
            left: induction,
            right: step,
        });
        (f, entry, body)
    }

    #[test]
    fn hoists_invariant_global_store_from_nonempty_counted_loop() {
        let (mut f, entry, body) = counted_global_store_loop(100);
        let stats = run(&mut f);
        assert_eq!(stats.hoisted, 1);
        assert!(
            f.blocks[&entry]
                .instructions
                .iter()
                .any(|inst| matches!(inst, HirInstruction::Store { .. }))
        );
        assert!(
            !f.blocks[&body]
                .instructions
                .iter()
                .any(|inst| matches!(inst, HirInstruction::Store { .. }))
        );
    }

    #[test]
    fn keeps_invariant_global_store_in_empty_counted_loop() {
        let (mut f, entry, body) = counted_global_store_loop(0);
        let stats = run(&mut f);
        assert_eq!(stats.hoisted, 0);
        assert!(f.blocks[&entry].instructions.is_empty());
        assert!(
            f.blocks[&body]
                .instructions
                .iter()
                .any(|inst| matches!(inst, HirInstruction::Store { .. }))
        );
    }

    #[test]
    fn hoists_invariant_add_into_preheader() {
        // body: r = a + b   ← a and b are params, both invariant
        let (mut f, entry, _header, body, _exit) = mk_func();
        let a = add_param(&mut f, HirType::I32, 0);
        let b = add_param(&mut f, HirType::I32, 1);
        let r = add_inst(&mut f, HirType::I32);
        f.blocks
            .get_mut(&body)
            .unwrap()
            .instructions
            .push(HirInstruction::Binary {
                op: BinaryOp::Add,
                result: r,
                ty: HirType::I32,
                left: a,
                right: b,
            });

        let stats = run(&mut f);
        assert_eq!(stats.hoisted, 1);
        assert!(f.blocks[&body].instructions.is_empty());
        assert_eq!(f.blocks[&entry].instructions.len(), 1);
    }

    #[test]
    fn does_not_hoist_when_operand_is_loop_internal() {
        // body: phi i = ...
        //       r   = i + 1    ← i is body-local (phi), not invariant
        let (mut f, _entry, header, body, _exit) = mk_func();
        let one = HirId::new();
        f.values.insert(
            one,
            HirValue {
                id: one,
                ty: HirType::I32,
                kind: HirValueKind::Constant(crate::hir::HirConstant::I32(1)),
                span: None,
            },
        );
        // Put a Phi result in the header so it's defined in the
        // loop body — emulating the loop induction variable.
        let i = add_inst(&mut f, HirType::I32);
        f.blocks
            .get_mut(&header)
            .unwrap()
            .phis
            .push(crate::hir::HirPhi {
                result: i,
                ty: HirType::I32,
                incoming: vec![],
            });
        let r = add_inst(&mut f, HirType::I32);
        f.blocks
            .get_mut(&body)
            .unwrap()
            .instructions
            .push(HirInstruction::Binary {
                op: BinaryOp::Add,
                result: r,
                ty: HirType::I32,
                left: i,
                right: one,
            });

        let stats = run(&mut f);
        assert_eq!(stats.hoisted, 0, "i depends on phi — must stay in loop");
    }

    #[test]
    fn does_not_hoist_div_even_if_invariant() {
        // body: r = a / b   ← a and b invariant, but Div may trap
        // and hoisting it changes whether trap fires per iteration.
        let (mut f, _entry, _header, body, _exit) = mk_func();
        let a = add_param(&mut f, HirType::I32, 0);
        let b = add_param(&mut f, HirType::I32, 1);
        let r = add_inst(&mut f, HirType::I32);
        f.blocks
            .get_mut(&body)
            .unwrap()
            .instructions
            .push(HirInstruction::Binary {
                op: BinaryOp::Div,
                result: r,
                ty: HirType::I32,
                left: a,
                right: b,
            });

        let stats = run(&mut f);
        assert_eq!(stats.hoisted, 0);
        assert_eq!(f.blocks[&body].instructions.len(), 1);
    }

    #[test]
    fn chained_invariants_hoist_in_order() {
        // body: r1 = a + b
        //       r2 = r1 * c   ← becomes invariant after r1 hoist
        // Both should end up in the preheader, with r1 before r2.
        let (mut f, entry, _header, body, _exit) = mk_func();
        let a = add_param(&mut f, HirType::I32, 0);
        let b = add_param(&mut f, HirType::I32, 1);
        let c = add_param(&mut f, HirType::I32, 2);
        let r1 = add_inst(&mut f, HirType::I32);
        let r2 = add_inst(&mut f, HirType::I32);
        f.blocks
            .get_mut(&body)
            .unwrap()
            .instructions
            .push(HirInstruction::Binary {
                op: BinaryOp::Add,
                result: r1,
                ty: HirType::I32,
                left: a,
                right: b,
            });
        f.blocks
            .get_mut(&body)
            .unwrap()
            .instructions
            .push(HirInstruction::Binary {
                op: BinaryOp::Mul,
                result: r2,
                ty: HirType::I32,
                left: r1,
                right: c,
            });

        let stats = run(&mut f);
        assert_eq!(stats.hoisted, 2);
        assert!(f.blocks[&body].instructions.is_empty());
        let entry_insts = &f.blocks[&entry].instructions;
        assert_eq!(entry_insts.len(), 2);
        // r1's add comes before r2's mul.
        let p_r1 = entry_insts
            .iter()
            .position(|i| matches!(i, HirInstruction::Binary { result, .. } if *result == r1))
            .unwrap();
        let p_r2 = entry_insts
            .iter()
            .position(|i| matches!(i, HirInstruction::Binary { result, .. } if *result == r2))
            .unwrap();
        assert!(p_r1 < p_r2, "operand def must precede use after hoisting");
    }

    #[test]
    fn function_with_no_loops_is_a_noop() {
        let mut f = HirFunction::new(InternedString::new_global("nop"), empty_sig(HirType::I32));
        let entry = HirId::new();
        f.entry_block = entry;
        f.blocks.clear();
        f.blocks.insert(entry, HirBlock::new(entry));
        f.blocks.get_mut(&entry).unwrap().terminator = HirTerminator::Return { values: vec![] };
        let stats = run(&mut f);
        assert_eq!(stats.hoisted, 0);
        assert_eq!(stats.loops_visited, 0);
    }

    #[test]
    fn hoists_load_when_body_has_no_memory_effect() {
        // body: r = *p   ← p is an invariant param, body never stores
        // → Load should be hoisted into the preheader.
        let (mut f, entry, _header, body, _exit) = mk_func();
        let p = add_param(&mut f, HirType::Ptr(std::sync::Arc::new(HirType::I64)), 0);
        let r = add_inst(&mut f, HirType::I64);
        f.blocks
            .get_mut(&body)
            .unwrap()
            .instructions
            .push(HirInstruction::Load {
                result: r,
                ty: HirType::I64,
                ptr: p,
                align: 8,
                volatile: false,
            });
        let stats = run(&mut f);
        assert_eq!(stats.hoisted, 1);
        assert!(f.blocks[&body].instructions.is_empty());
        assert_eq!(f.blocks[&entry].instructions.len(), 1);
    }

    /// A loop whose body is `if c { r = *p }`: the load's block does not
    /// dominate the latch. `p` is a pointer parameter, or one made from
    /// an integer parameter in the entry block.
    fn guarded_load(from_integer: bool) -> (HirFunction, HirId, LicmStats) {
        let (mut f, entry, header, body, _exit) = mk_func();
        let guarded = HirId::new();
        let latch = HirId::new();
        for id in [guarded, latch] {
            f.blocks.insert(id, HirBlock::new(id));
        }
        let c = add_param(&mut f, HirType::Bool, 1);
        f.blocks.get_mut(&body).unwrap().terminator = HirTerminator::CondBranch {
            condition: c,
            true_target: guarded,
            false_target: latch,
        };
        f.blocks.get_mut(&guarded).unwrap().terminator = HirTerminator::Branch { target: latch };
        f.blocks.get_mut(&latch).unwrap().terminator = HirTerminator::Branch { target: header };
        let ptr_ty = HirType::Ptr(std::sync::Arc::new(HirType::I64));
        let p = if from_integer {
            let word = add_param(&mut f, HirType::I64, 0);
            let p = add_inst(&mut f, ptr_ty.clone());
            f.blocks
                .get_mut(&entry)
                .unwrap()
                .instructions
                .push(HirInstruction::Cast {
                    op: crate::hir::CastOp::IntToPtr,
                    result: p,
                    ty: ptr_ty,
                    operand: word,
                });
            p
        } else {
            add_param(&mut f, ptr_ty, 0)
        };
        let r = add_inst(&mut f, HirType::I64);
        f.blocks
            .get_mut(&guarded)
            .unwrap()
            .instructions
            .push(HirInstruction::Load {
                result: r,
                ty: HirType::I64,
                ptr: p,
                align: 8,
                volatile: false,
            });
        let stats = run(&mut f);
        (f, guarded, stats)
    }

    #[test]
    fn does_not_hoist_a_guarded_load_through_an_integer() {
        // The integer may be zero off the branch that tests it.
        let (f, guarded, stats) = guarded_load(true);
        assert_eq!(stats.hoisted, 0, "the guarded load stays in the loop");
        assert_eq!(f.blocks[&guarded].instructions.len(), 1);
    }

    /// A loop that reads `data[k]` behind a test of `k`, `data` being read
    /// from a header. `varies` has the test depend on the loop.
    fn load_behind_a_test(varies: bool) -> (HirFunction, HirId, HirId, LicmStats) {
        let (mut f, entry, header, body, _exit) = mk_func();
        let (rest, stop) = (HirId::new(), HirId::new());
        for id in [rest, stop] {
            f.blocks.insert(id, HirBlock::new(id));
        }
        let ptr_ty = HirType::Ptr(std::sync::Arc::new(HirType::I64));
        let list = add_param(&mut f, HirType::Ptr(std::sync::Arc::new(ptr_ty.clone())), 0);
        let k = add_param(&mut f, HirType::I64, 1);
        let len = add_param(&mut f, HirType::I64, 2);
        let asked = if varies {
            let round = add_inst(&mut f, HirType::I64);
            f.blocks
                .get_mut(&header)
                .unwrap()
                .phis
                .push(crate::hir::HirPhi {
                    result: round,
                    ty: HirType::I64,
                    incoming: vec![(k, entry), (len, rest)],
                });
            round
        } else {
            k
        };
        let inside = add_inst(&mut f, HirType::Bool);
        let block = f.blocks.get_mut(&body).unwrap();
        block.instructions.push(HirInstruction::Binary {
            op: BinaryOp::Lt,
            result: inside,
            ty: HirType::I64,
            left: asked,
            right: len,
        });
        block.terminator = HirTerminator::CondBranch {
            condition: inside,
            true_target: rest,
            false_target: stop,
        };
        let block = f.blocks.get_mut(&stop).unwrap();
        block.instructions.push(HirInstruction::Call {
            result: None,
            callee: HirCallable::Symbol(crate::string_intrinsics::LIST_INDEX_ERROR.to_string()),
            args: vec![],
            type_args: vec![],
            const_args: vec![],
            is_tail: false,
        });
        block.terminator = HirTerminator::Unreachable;
        let data = add_inst(&mut f, ptr_ty.clone());
        let slot = add_inst(&mut f, ptr_ty.clone());
        let element = add_inst(&mut f, HirType::I64);
        let block = f.blocks.get_mut(&rest).unwrap();
        block.instructions = vec![
            HirInstruction::Load {
                result: data,
                ty: ptr_ty.clone(),
                ptr: list,
                align: 8,
                volatile: false,
            },
            HirInstruction::GetElementPtr {
                result: slot,
                ty: ptr_ty,
                ptr: data,
                indices: vec![k],
            },
            HirInstruction::Load {
                result: element,
                ty: HirType::I64,
                ptr: slot,
                align: 8,
                volatile: false,
            },
        ];
        block.terminator = HirTerminator::Branch { target: header };
        let stats = run(&mut f);
        (f, entry, rest, stats)
    }

    #[test]
    fn a_load_takes_the_test_of_its_position_along() {
        let (f, entry, rest, stats) = load_behind_a_test(false);
        assert!(stats.hoisted > 0);
        assert!(f.blocks[&rest].instructions.is_empty());
        let moved = &f.blocks[&entry].instructions;
        let Some(HirInstruction::Load { ptr, .. }) = moved.last() else {
            panic!("the element is read last: {moved:?}");
        };
        assert!(
            moved
                .iter()
                .any(|i| matches!(i, HirInstruction::Select { result, .. } if result == ptr)),
            "{moved:?}"
        );
    }

    #[test]
    fn a_load_stays_behind_a_test_that_varies() {
        let (f, _entry, rest, _stats) = load_behind_a_test(true);
        assert!(f.blocks[&rest].instructions.iter().any(|i| matches!(
            i,
            HirInstruction::Load {
                ty: HirType::I64,
                ..
            }
        )));
    }

    #[test]
    fn hoists_a_guarded_load_through_a_pointer() {
        let (f, guarded, stats) = guarded_load(false);
        assert_eq!(stats.hoisted, 1);
        assert!(f.blocks[&guarded].instructions.is_empty());
    }

    #[test]
    fn does_not_hoist_load_when_body_stores_through_same_ptr() {
        // body: r = *p
        //       store v -> p
        //
        // The Load reads what the Store wrote on the previous
        // iteration — the per-Load alias check sees same root
        // (param `p`), same offset (0), same size (8) and refuses
        // to hoist. This is exactly the ref-class hot loop pattern
        // (`body.vx = body.vx - …`) the alias check exists to
        // protect.
        let (mut f, _entry, _header, body, _exit) = mk_func();
        let p = add_param(&mut f, HirType::Ptr(std::sync::Arc::new(HirType::I64)), 0);
        let v = add_param(&mut f, HirType::I64, 1);
        let r = add_inst(&mut f, HirType::I64);
        f.blocks
            .get_mut(&body)
            .unwrap()
            .instructions
            .push(HirInstruction::Load {
                result: r,
                ty: HirType::I64,
                ptr: p,
                align: 8,
                volatile: false,
            });
        f.blocks
            .get_mut(&body)
            .unwrap()
            .instructions
            .push(HirInstruction::Store {
                value: v,
                ptr: p,
                align: 8,
                volatile: false,
            });
        let stats = run(&mut f);
        assert_eq!(stats.hoisted, 0, "same-ptr Store blocks Load hoist");
    }

    /// entry: d1 = *h; body: d2 = *h; r = *(d1 + 8); store v -> d2[i].
    /// Both loads of `h` name one buffer, so the read through `d1` is
    /// not free of the store through `d2`.
    #[test]
    fn two_loads_of_one_pointer_slot_are_one_root() {
        let (mut f, entry, _header, body, _exit) = mk_func();
        let h = add_param(&mut f, HirType::Ptr(std::sync::Arc::new(HirType::I64)), 0);
        let i = add_param(&mut f, HirType::I64, 1);
        let v = add_param(&mut f, HirType::I64, 2);
        let ptr_ty = HirType::Ptr(std::sync::Arc::new(HirType::I64));
        let d1 = add_inst(&mut f, ptr_ty.clone());
        let d2 = add_inst(&mut f, ptr_ty.clone());
        let at8 = add_inst(&mut f, ptr_ty.clone());
        let at_i = add_inst(&mut f, ptr_ty.clone());
        let r = add_inst(&mut f, HirType::I64);
        let eight = HirId::new();
        f.values.insert(
            eight,
            HirValue {
                id: eight,
                ty: HirType::I64,
                kind: HirValueKind::Constant(crate::hir::HirConstant::I64(8)),
                span: None,
            },
        );
        let load = |result, ptr| HirInstruction::Load {
            result,
            ty: ptr_ty.clone(),
            ptr,
            align: 8,
            volatile: false,
        };
        f.blocks
            .get_mut(&entry)
            .unwrap()
            .instructions
            .push(load(d1, h));
        let b = f.blocks.get_mut(&body).unwrap();
        b.instructions.push(load(d2, h));
        b.instructions.push(HirInstruction::GetElementPtr {
            result: at8,
            ty: ptr_ty.clone(),
            ptr: d1,
            indices: vec![eight],
        });
        b.instructions.push(HirInstruction::Load {
            result: r,
            ty: HirType::I64,
            ptr: at8,
            align: 8,
            volatile: false,
        });
        b.instructions.push(HirInstruction::GetElementPtr {
            result: at_i,
            ty: ptr_ty.clone(),
            ptr: d2,
            indices: vec![i],
        });
        b.instructions.push(HirInstruction::Store {
            value: v,
            ptr: at_i,
            align: 8,
            volatile: false,
        });
        run(&mut f);
        assert!(
            f.blocks[&body]
                .instructions
                .iter()
                .any(|inst| matches!(inst, HirInstruction::Load { result, .. } if *result == r)),
            "the element read stays in the loop"
        );
    }

    /// In an outlined region two pointer parameters may name one
    /// buffer: a read through one is not free of a store through the
    /// other.
    #[test]
    fn region_parameters_may_alias() {
        let (mut f, _entry, _header, body, _exit) = mk_func();
        f.attributes.osr_region = true;
        let ptr_ty = HirType::Ptr(std::sync::Arc::new(HirType::I64));
        let last = add_param(&mut f, ptr_ty.clone(), 0);
        let data = add_param(&mut f, ptr_ty.clone(), 1);
        let i = add_param(&mut f, HirType::I64, 2);
        let v = add_param(&mut f, HirType::I64, 3);
        let at_i = add_inst(&mut f, ptr_ty.clone());
        let r = add_inst(&mut f, HirType::I64);
        let b = f.blocks.get_mut(&body).unwrap();
        b.instructions.push(HirInstruction::Load {
            result: r,
            ty: HirType::I64,
            ptr: last,
            align: 8,
            volatile: false,
        });
        b.instructions.push(HirInstruction::GetElementPtr {
            result: at_i,
            ty: ptr_ty,
            ptr: data,
            indices: vec![i],
        });
        b.instructions.push(HirInstruction::Store {
            value: v,
            ptr: at_i,
            align: 8,
            volatile: false,
        });
        run(&mut f);
        assert!(
            f.blocks[&body]
                .instructions
                .iter()
                .any(|inst| matches!(inst, HirInstruction::Load { result, .. } if *result == r)),
            "a region's parameters may alias: the read stays in the loop"
        );
    }

    /// A loop storing through `stored` and loading through `loaded`,
    /// both `*i64`. Whether the load left the loop.
    fn hoists_past_store(
        make: impl FnOnce(&mut HirFunction, HirId, HirType) -> (HirId, HirId),
    ) -> bool {
        let (mut f, entry, _header, body, _exit) = mk_func();
        let ptr_ty = HirType::Ptr(std::sync::Arc::new(HirType::I64));
        let (stored, loaded) = make(&mut f, entry, ptr_ty);
        let v = add_param(&mut f, HirType::I64, 9);
        let r = add_inst(&mut f, HirType::I64);
        let b = f.blocks.get_mut(&body).unwrap();
        b.instructions.push(HirInstruction::Store {
            value: v,
            ptr: stored,
            align: 8,
            volatile: false,
        });
        b.instructions.push(HirInstruction::Load {
            result: r,
            ty: HirType::I64,
            ptr: loaded,
            align: 8,
            volatile: false,
        });
        run(&mut f);
        !f.blocks[&body]
            .instructions
            .iter()
            .any(|inst| matches!(inst, HirInstruction::Load { result, .. } if *result == r))
    }

    /// Two pointer parameters of any function may name one object, as
    /// a call passing it twice does: a read through one is not free of
    /// a store through the other.
    #[test]
    fn parameters_may_alias() {
        assert!(!hoists_past_store(|f, _, ty| {
            (add_param(f, ty.clone(), 0), add_param(f, ty, 1))
        }));
    }

    /// A pointer read from memory may name what a parameter names.
    #[test]
    fn a_loaded_pointer_may_alias_a_parameter() {
        assert!(!hoists_past_store(|f, entry, ty| {
            let param = add_param(f, ty.clone(), 0);
            let slot = add_param(f, HirType::Ptr(std::sync::Arc::new(ty.clone())), 1);
            let loaded = add_inst(f, ty);
            f.blocks
                .get_mut(&entry)
                .unwrap()
                .instructions
                .push(HirInstruction::Load {
                    result: loaded,
                    ty: HirType::Ptr(std::sync::Arc::new(HirType::I64)),
                    ptr: slot,
                    align: 8,
                    volatile: false,
                });
            (param, loaded)
        }));
    }

    /// An allocation the function makes is not an object its caller
    /// passed in: a read through a parameter leaves the loop past a
    /// store to it.
    #[test]
    fn a_parameter_is_not_an_allocation_the_function_makes() {
        assert!(hoists_past_store(|f, entry, ty| {
            let param = add_param(f, ty.clone(), 0);
            let size = add_param(f, HirType::I64, 1);
            let fresh = add_inst(f, ty);
            f.blocks
                .get_mut(&entry)
                .unwrap()
                .instructions
                .push(HirInstruction::Call {
                    result: Some(fresh),
                    callee: HirCallable::Intrinsic(crate::hir::Intrinsic::Malloc),
                    args: vec![size],
                    type_args: vec![],
                    const_args: vec![],
                    is_tail: false,
                });
            (fresh, param)
        }));
    }

    /// The element storage `header` names, read from its first word in
    /// `entry`.
    fn elements_of(f: &mut HirFunction, entry: HirId, header: HirId) -> HirId {
        let elements = add_inst(f, HirType::Ptr(std::sync::Arc::new(HirType::I64)));
        f.blocks
            .get_mut(&entry)
            .unwrap()
            .instructions
            .push(HirInstruction::Load {
                result: elements,
                ty: HirType::Ptr(std::sync::Arc::new(HirType::I64)),
                ptr: header,
                align: 8,
                volatile: false,
            });
        elements
    }

    /// A list's element storage is not its header: a read of the length
    /// leaves the loop past a store to an element.
    #[test]
    fn an_element_store_leaves_the_list_header_alone() {
        assert!(hoists_past_store(|f, entry, _| {
            let header_ty = HirType::Ptr(std::sync::Arc::new(crate::ssa::list_header_type()));
            let header = add_param(f, header_ty, 0);
            let elements = elements_of(f, entry, header);
            let eight = add_i64_const(f, 8);
            let length = add_inst(f, HirType::Ptr(std::sync::Arc::new(HirType::U8)));
            f.blocks
                .get_mut(&entry)
                .unwrap()
                .instructions
                .push(HirInstruction::GetElementPtr {
                    result: length,
                    ty: HirType::U8,
                    ptr: header,
                    indices: vec![eight],
                });
            (elements, length)
        }));
    }

    /// Two lists' element storage may be one, as two headers read from
    /// one place are: a read through one stays in the loop past a store
    /// through the other.
    #[test]
    fn two_lists_elements_may_alias() {
        assert!(!hoists_past_store(|f, entry, _| {
            let header_ty = HirType::Ptr(std::sync::Arc::new(crate::ssa::list_header_type()));
            let first = add_param(f, header_ty.clone(), 0);
            let second = add_param(f, header_ty, 1);
            (elements_of(f, entry, first), elements_of(f, entry, second))
        }));
    }

    /// A global's storage is the compiler's own: a store through a
    /// region's pointer parameter cannot reach it, so a read of the
    /// global leaves the loop.
    #[test]
    fn region_parameter_store_leaves_a_global_read_free() {
        let (mut f, _entry, _header, body, _exit) = mk_func();
        f.attributes.osr_region = true;
        let ptr_ty = HirType::Ptr(std::sync::Arc::new(HirType::I64));
        let data = add_param(&mut f, ptr_ty.clone(), 0);
        let i = add_param(&mut f, HirType::I64, 1);
        let v = add_param(&mut f, HirType::I64, 2);
        let g = HirId::new();
        f.values.insert(
            g,
            HirValue {
                id: g,
                ty: ptr_ty.clone(),
                kind: HirValueKind::Global(HirId::new()),
                span: None,
            },
        );
        let at_i = add_inst(&mut f, ptr_ty.clone());
        let r = add_inst(&mut f, HirType::I64);
        let b = f.blocks.get_mut(&body).unwrap();
        b.instructions.push(HirInstruction::GetElementPtr {
            result: at_i,
            ty: ptr_ty,
            ptr: data,
            indices: vec![i],
        });
        b.instructions.push(HirInstruction::Store {
            value: v,
            ptr: at_i,
            align: 8,
            volatile: false,
        });
        b.instructions.push(HirInstruction::Load {
            result: r,
            ty: HirType::I64,
            ptr: g,
            align: 8,
            volatile: false,
        });
        run(&mut f);
        assert!(
            !f.blocks[&body]
                .instructions
                .iter()
                .any(|inst| matches!(inst, HirInstruction::Load { result, .. } if *result == r)),
            "the global read leaves the loop"
        );
    }

    fn struct_ptr(name: &str) -> HirType {
        HirType::Ptr(std::sync::Arc::new(HirType::Struct(
            crate::hir::HirStructType {
                name: Some(InternedString::new_global(name)),
                fields: vec![HirType::I64, HirType::I64].into(),
                packed: false,
            },
        )))
    }

    /// A region storing through `*store_ty` and loading through
    /// `*load_ty`, both parameters, in a module where `exact` names the
    /// exact struct types; a call to an extern in the loop when `call`.
    /// Whether the load left the loop.
    fn typed_region_hoists(store_ty: &str, load_ty: &str, exact: &[&str], call: bool) -> bool {
        let (mut f, _entry, _header, body, _exit) = mk_func();
        f.attributes.osr_region = true;
        let stored = add_param(&mut f, struct_ptr(store_ty), 0);
        let loaded = add_param(&mut f, struct_ptr(load_ty), 1);
        let off = add_param(&mut f, HirType::I64, 2);
        let v = add_param(&mut f, HirType::I64, 3);
        let field_ty = HirType::Ptr(std::sync::Arc::new(HirType::I64));
        let store_at = add_inst(&mut f, field_ty.clone());
        let load_at = add_inst(&mut f, field_ty.clone());
        let r = add_inst(&mut f, HirType::I64);
        let b = f.blocks.get_mut(&body).unwrap();
        b.instructions.push(HirInstruction::GetElementPtr {
            result: store_at,
            ty: field_ty.clone(),
            ptr: stored,
            indices: vec![off],
        });
        b.instructions.push(HirInstruction::Store {
            value: v,
            ptr: store_at,
            align: 8,
            volatile: false,
        });
        if call {
            b.instructions.push(HirInstruction::Call {
                result: None,
                callee: HirCallable::Symbol("ext".to_string()),
                args: vec![],
                type_args: vec![],
                const_args: vec![],
                is_tail: false,
            });
        }
        b.instructions.push(HirInstruction::GetElementPtr {
            result: load_at,
            ty: field_ty,
            ptr: loaded,
            indices: vec![off],
        });
        b.instructions.push(HirInstruction::Load {
            result: r,
            ty: HirType::I64,
            ptr: load_at,
            align: 8,
            volatile: false,
        });
        let mut module = HirModule::new(InternedString::new_global("m"));
        for name in [store_ty, load_ty] {
            let id = zyntax_typed_ast::TypeId::next();
            module.types.insert(id, struct_ptr(name));
            if exact.contains(&name) {
                module.exact_struct_types.insert(id);
            }
        }
        let fid = f.id;
        module.functions.insert(fid, f);
        run_module(&mut module);
        !module.functions[&fid].blocks[&body]
            .instructions
            .iter()
            .any(|inst| matches!(inst, HirInstruction::Load { result, .. } if *result == r))
    }

    /// Objects of two different exact struct types are two objects: a
    /// store through one leaves a read of the other free to leave the
    /// loop, even where parameters may alias.
    #[test]
    fn a_store_to_another_exact_type_leaves_the_load_free() {
        assert!(typed_region_hoists("B", "A", &["A", "B"], false));
        assert!(
            !typed_region_hoists("A", "A", &["A"], false),
            "one exact type: the two pointers may name one object"
        );
    }

    /// A base class is not exact: a pointer to it may point at a
    /// subclass object, so a store through it pins the subclass read.
    #[test]
    fn a_store_through_a_base_pointer_pins_a_subclass_read() {
        assert!(!typed_region_hoists("Base", "Sub", &["Sub"], false));
    }

    /// A call may write any object, exact or not.
    #[test]
    fn a_call_pins_a_read_of_another_exact_type() {
        assert!(!typed_region_hoists("B", "A", &["A", "B"], true));
    }
}
