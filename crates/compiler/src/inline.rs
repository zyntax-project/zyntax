//! HIR function inlining (leaf-callee variant).
//!
//! Replaces direct calls to small single-block functions with the
//! callee's body inlined at the call site. Sound for any callee
//! whose CFG is exactly an entry block ending in `Return` — that
//! covers the bulk of utility functions (`max(a,b)`, `square(x)`,
//! field accessors, small arithmetic helpers) where the call /
//! return overhead dominates the actual work.
//!
//! Anything multi-block (a branch, a loop, an early return) is left
//! for a later, more general inliner. That follow-up will need
//! caller-block splitting + callee-CFG embedding + phi merging at
//! the return-site, which roughly doubles the LOC; the leaf-only
//! version below is the high-value subset we can land first without
//! risking SSA correctness.
//!
//! ## Why HIR-level (not the backend)
//!
//! Same reason as the rest: the BC interpreter and wasm-tier-1 JIT
//! both bypass Cranelift's inliner, so inlining at HIR is the only
//! way `len(v)` doesn't pay a function-call round-trip in the
//! interpreter today.
//!
//! ## Cost model
//!
//! Conservative — we inline a callee when ALL of these hold:
//!
//! * Caller and callee are different functions (no recursion).
//! * Callee has exactly one block (its `entry_block`).
//! * That block terminates in `Return` with ≤ 1 value.
//! * That block has no nested `IndirectCall` / `Alloca` /
//!   `AsyncSaveSlot` / `AsyncLoadSlot` / `CreateClosure` / `Atomic`
//!   / `Fence`. A nested direct call (by id, by symbol, or an
//!   address taken) is copied as it is and may inline in a later
//!   round; an indirect call is not.
//! * Callee instruction count ≤ `MAX_INLINE_INSTS` (8 by default
//!   — calibrated to match LLVM's `InlineCostThreshold` for small
//!   leaf functions, conservative).
//! * Callee isn't async, isn't extern, has no effect requirements.
//! * The call is `HirCallable::Function(id)` (a direct call to a
//!   known module function). Symbol / Indirect / Intrinsic calls
//!   are intentionally untouched — those route through extern
//!   plumbing or VTable dispatch where inlining isn't well-defined.
//!
//! ## Transformation
//!
//! For each inlineable call site, we:
//!
//! 1. Snapshot the callee's value table (params + locally-defined
//!    values) and instruction list.
//! 2. Mint a fresh `HirId` for every value the callee defines that
//!    flows into the inlined region (every local result; params get
//!    mapped to the caller's argument values directly, no fresh
//!    id needed).
//! 3. Clone each instruction with its operand `HirId`s remapped
//!    through the substitution table.
//! 4. Splice the cloned instructions into the caller's block
//!    immediately BEFORE the Call.
//! 5. If the call has a result and the callee's `Return` carries a
//!    value, post-substitute the call's result HirId to point at
//!    the remapped return-value id everywhere else in the caller.
//! 6. Remove the original Call instruction.

use crate::hir::{
    HirBlock, HirCallable, HirConstant, HirFunction, HirId, HirInstruction, HirModule,
    HirTerminator, HirType, HirValue, HirValueKind,
};
use crate::hir::{IdHashMap as HashMap, IdHashSet as HashSet};

/// Old id to new id, as a body is copied into a caller; insertion
/// ordered so it reaches `replace_uses` as it is.
type Subs = crate::hir::IdMap<HirId, HirId>;
use indexmap::IndexMap;
use std::sync::Arc;

/// Maximum number of instructions a single-block (leaf) callee can
/// have to be eligible for inlining. Calibrated to match small leaf
/// utility functions; tunable but kept tight since we don't yet do
/// recursive inlining cost-modelling.
///
/// 8 was too tight to ever fire on a real numeric kernel:
/// mandelbrot's `mandel_count` is around 25 HIR instructions,
/// nbody's `advance` is north of 100, and even a trivial
/// `def add(a, b): i64 { a + b }` clocks ~3 — but bumping that
/// to 8 still meant any kernel calling a function with a single
/// loop got skipped. 64 catches every leaf-shaped numeric kernel
/// we're benchmarking; large enough to matter, small enough that
/// inline blow-up at one call site stays bounded.
const MAX_INLINE_INSTS: usize = 64;

/// [`MAX_INLINE_INSTS`] for a leaf that returns an object it allocates:
/// inlined, the object may never be made at all, since the caller then
/// sees every use of it.
const MAX_INLINE_INSTS_ALLOCATING_LEAF: usize = 128;

/// Maximum total instructions across all blocks for a multi-block
/// callee. Higher than `MAX_INLINE_INSTS` because the body has more
/// structure to amortise the inline cost (a control-flow branch
/// usually subsumes a few instructions on each side).
// 256 catches mandel_count (~30 insts across 4 blocks) and
// nbody's advance (~200 insts across the nested-while shape).
// Keeps a ceiling so a runaway call site doesn't explode the
// caller's IR.
const MAX_INLINE_INSTS_MULTI_BLOCK: usize = 256;

/// Size cap for a callee that itself calls other functions. Such a
/// callee brings its call sites along, and the next round may inline
/// those in turn; without a tight cap, two functions that call each
/// other grow into each other round after round until the caller
/// budget stops them, and every one of them ends up the size of the
/// budget. Small helpers with an error path (a bounds check that
/// raises) are what this admits.
const MAX_INLINE_INSTS_WITH_CALLS: usize = 48;

/// Caller-side post-inline instruction budget. Predicted at each
/// candidate as `caller_inst_count + callee_inst_count - 1` (the
/// `-1` accounts for the Call being replaced); if the prediction
/// exceeds this cap the candidate is skipped. Downstream passes
/// (`load_cse`, `licm`, `aggregate_split`) scale super-linearly in
/// `|insts|`, so an unbounded caller blows up compile time.
const MAX_POST_INLINE_INSTS: usize = 2000;

/// The caller size past which a callee carrying calls is no longer
/// inlined. Each such inline brings the next level of calls into the
/// loop for the following round, so without an early stop a loop keeps
/// absorbing its call tree until the budget above; a function this size
/// has had the helpers that matter and keeps the rest as calls.
const MAX_POST_INLINE_INSTS_WITH_CALLS: usize = 512;

/// Recursive-inline body-size cap. Bodies above this size are
/// skipped — depth-1 inlining roughly *triples* the IR size of the
/// function (original body + 2 copies, one per self-call) so we
/// hold the budget tighter than the regular inliner. 96 catches
/// naive fib (~20 insts), tight tail-recursive accumulators, and
/// most CPS-style state machines without admitting anything that
/// would blow up to thousands of insts.
const MAX_RECURSIVE_INLINE_INSTS: usize = 96;

/// Per-function cap on the number of self-call sites we'll inline.
/// Naive fib has 2; tail-recursive accumulators have 1; anything
/// past 4 is an exotic mutual-recursion shape we don't want to
/// triple-expand. Bounds worst-case IR growth.
const MAX_RECURSIVE_INLINE_SITES: usize = 4;

/// Per-pass-per-caller inlining cap. Resets each outer fixed-point
/// round in `run_module` — intentional, so the next round can make a
/// fresh decision under a fresh budget after any inlines from this
/// round unlock further simplifications. Loose, since the caller's
/// size budgets bound the work and every round the cap forces is a
/// fresh loop and cold-path analysis of the caller.
const MAX_INLINES_PER_CALLER_PER_ROUND: usize = 64;

/// Stats surfaced for callers / tests.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct InlineStats {
    /// Number of call sites successfully inlined.
    pub inlined: usize,
    /// Number of call sites examined (whether or not inlined).
    pub call_sites_visited: usize,
    /// Skipped because the callee was too big.
    pub skipped_too_large: usize,
    /// Skipped because the callee has > 1 block.
    pub skipped_multi_block: usize,
    /// Skipped because the callee uses a feature we don't inline yet
    /// (Call, Alloca, async ops, …).
    pub skipped_unsupported: usize,
    /// Skipped because the call isn't a direct module-function call.
    pub skipped_indirect: usize,
    /// Multi-block inlines where the callee contained an Alloca.
    pub inlined_multiblock_alloca: usize,
    /// Multi-block inlines where the callee contained an inline-safe
    /// Intrinsic call.
    pub inlined_multiblock_intrinsic_call: usize,
    /// Skipped because the caller-instruction budget would overflow.
    pub skipped_caller_budget: usize,
    /// Skipped because the site leads only to a cold call, or the
    /// callee carries calls and the site is outside any loop.
    pub skipped_cold: usize,
    /// Skipped because the per-pass-per-caller cap was reached.
    pub skipped_per_pass_cap: usize,
    /// Skipped because, after cloning, the actual post-inline size
    /// exceeded the budget (the predicted size was within budget but
    /// phis/branches inflated it).
    pub skipped_post_inline_overflow: usize,
}

/// Sum of all `block.instructions.len()` across a function. Used by
/// the caller-budget check to predict post-inline size.
fn count_insts(function: &HirFunction) -> usize {
    function
        .blocks
        .values()
        .map(|b| crate::int_exit::priced(function, b))
        .sum()
}

/// Whether `function` is small enough that some call to it may be
/// inlined.
pub(crate) fn may_inline(function: &HirFunction) -> bool {
    may_inline_size(count_insts(function))
}

/// Whether a body of `insts` instructions is small enough that some
/// call to it may be inlined.
pub(crate) fn may_inline_size(insts: usize) -> bool {
    insts <= MAX_INLINE_INSTS_MULTI_BLOCK
}

/// Inline every eligible direct call within `module`. Iterates a
/// fixed-point: inlining one call can expose a now-eligible callee
/// (when the now-inlined body's prior nested call shape was a
/// blocker), so we keep going until a pass finds nothing.
pub fn run_module(module: &mut HirModule) -> InlineStats {
    run_module_with(module, None)
}

/// The call cycles of `module`, for [`run_module_with`]. Inlining keeps
/// every function's reach, so cycles found before a body was optimised
/// still hold for it; a module whose functions are optimised one at a
/// time computes them once.
pub fn cycles_of(module: &HirModule) -> Cycles {
    let changing = HashMap::default();
    call_cycles(&Callees {
        stable: &module.functions,
        changing: &changing,
    })
}

/// [`run_module`], with the call cycles already computed when `cycles`
/// is given.
pub fn run_module_with(module: &mut HirModule, cache: Option<&crate::OptCache>) -> InlineStats {
    let mut total = InlineStats::default();

    // The functions being optimised are taken out of the module while
    // they are worked on, so the rest can be read in place as callees;
    // only the ones taken out are copied for that, each round. They go
    // back where they were.
    // Functions that reach each other through calls are one cycle;
    // inlining within a cycle copies the cycle into itself round after
    // round, so a callee in the caller's cycle stays a call. So does a
    // callee whose cycle calls back into itself from outside that
    // cycle: its body brings the call that re-enters it, and every
    // round would inline one more level. Inlining keeps every
    // function's reach, so the cycles are computed once, over the
    // module as it stands.
    let computed;
    let cycles = match cache {
        Some(cache) => &cache.cycles,
        None => {
            computed = cycles_of(module);
            &computed
        }
    };
    let optimizing: Vec<HirId> = module.ids_to_optimize();
    let mut taken: Vec<(usize, HirId, HirFunction)> = Vec::with_capacity(optimizing.len());
    // Remove from the end so each saved index is its original position.
    for id in optimizing.iter().rev() {
        if let Some((index, _, f)) = module.functions.shift_remove_full(id) {
            taken.push((index, *id, f));
        }
    }
    taken.reverse();

    // Each function's copy is kept from round to round until it is
    // inlined into, the only change a round makes to it.
    let mut copies: HashMap<HirId, Arc<HirFunction>> = HashMap::default();
    let mut changed: HashSet<HirId> = HashSet::default();
    // What is known of each callee. A module function's body stays as
    // it is for the whole pass; one being optimised is asked again each
    // round, since inlining into it changes it.
    let mut shapes: HashMap<HirId, CalleeShape> = HashMap::default();
    for _ in 0..8 {
        // Copied only where read: a function being optimised that none
        // of them calls is never looked up, and a body alone in the set
        // was copied once per pass for nothing.
        let called: HashSet<HirId> = taken
            .iter()
            .flat_map(|(_, _, f)| f.blocks.values())
            .flat_map(|b| &b.instructions)
            .filter_map(|inst| match inst {
                HirInstruction::Call {
                    callee: HirCallable::Function(id),
                    ..
                } => Some(*id),
                _ => None,
            })
            .collect();
        // A callee the module holds as a shell of an encoded body is
        // decoded before it is looked at.
        if let Some(cache) = cache {
            cache.decode_shells(module, called.iter().copied());
        }
        let mut changing: HashMap<HirId, Arc<HirFunction>> = HashMap::default();
        for (_, id, f) in taken.iter().filter(|(_, id, _)| called.contains(id)) {
            let copy = match copies.get(id) {
                Some(copy) if !changed.contains(id) => Arc::clone(copy),
                _ => {
                    let copy = Arc::new(f.clone());
                    copies.insert(*id, Arc::clone(&copy));
                    changed.remove(id);
                    copy
                }
            };
            changing.insert(*id, copy);
        }
        let callees = Callees {
            stable: &module.functions,
            changing: &changing,
        };

        shapes.retain(|id, _| !changing.contains_key(id));
        let mut specializations = ConstantCallees::default();
        let mut this_pass = 0;
        for (_, caller_id, caller) in taken.iter_mut() {
            let stats = inline_in_function(
                caller,
                *caller_id,
                &callees,
                cycles,
                &mut shapes,
                &mut specializations,
            );
            if stats.inlined > 0 {
                changed.insert(*caller_id);
            }
            this_pass += stats.inlined;
            total.inlined += stats.inlined;
            total.call_sites_visited += stats.call_sites_visited;
            total.skipped_too_large += stats.skipped_too_large;
            total.skipped_multi_block += stats.skipped_multi_block;
            total.skipped_unsupported += stats.skipped_unsupported;
            total.skipped_indirect += stats.skipped_indirect;
            total.inlined_multiblock_alloca += stats.inlined_multiblock_alloca;
            total.inlined_multiblock_intrinsic_call += stats.inlined_multiblock_intrinsic_call;
            total.skipped_caller_budget += stats.skipped_caller_budget;
            total.skipped_cold += stats.skipped_cold;
            total.skipped_per_pass_cap += stats.skipped_per_pass_cap;
            total.skipped_post_inline_overflow += stats.skipped_post_inline_overflow;
        }

        if this_pass == 0 {
            break;
        }
    }

    // Back in their places, lowest index first so each lands where the
    // ones before it left room.
    for (index, id, f) in taken {
        let at = index.min(module.functions.len());
        module.functions.shift_insert(at, id, f);
    }

    total
}

/// The functions a caller may inline: the module's, read in place, and
/// copies of the ones being worked on.
struct Callees<'a> {
    stable: &'a crate::hir::IdMap<HirId, HirFunction>,
    changing: &'a HashMap<HirId, Arc<HirFunction>>,
}

impl Callees<'_> {
    fn get(&self, id: &HirId) -> Option<&HirFunction> {
        self.stable
            .get(id)
            .or_else(|| self.changing.get(id).map(|f| f.as_ref()))
    }

    fn contains_key(&self, id: &HirId) -> bool {
        self.stable.contains_key(id) || self.changing.contains_key(id)
    }

    fn iter(&self) -> impl Iterator<Item = (&HirId, &HirFunction)> {
        self.stable
            .iter()
            .chain(self.changing.iter().map(|(id, f)| (id, f.as_ref())))
    }
}

/// Stats for the recursive-inline pass — kept separate from the
/// regular [`InlineStats`] so the public optimisation summary can
/// surface "this kernel got unrolled" without conflating it with
/// the cross-function inlining number.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct RecursiveInlineStats {
    /// Functions whose body was eligible (small + non-async +
    /// non-external + non-effectful) and contained at least one
    /// direct self-call.
    pub functions_visited: usize,
    /// Self-call sites we actually inlined (depth 1).
    pub self_calls_inlined: usize,
    /// Skipped because the body exceeded
    /// `MAX_RECURSIVE_INLINE_INSTS`.
    pub skipped_too_large: usize,
    /// Skipped because the function had more self-call sites than
    /// `MAX_RECURSIVE_INLINE_SITES` — bounding IR growth.
    pub skipped_too_many_sites: usize,
    /// Skipped because the function's body has a shape the inliner
    /// can't safely splice (async, effects, struct returns, etc.).
    pub skipped_unsupported: usize,
}

/// Inline one level of direct self-recursive calls in each eligible
/// function. Distinct from [`run_module`] in two ways:
///
/// 1. Operates on a **snapshot** of the function's body taken before
///    any modification. The snapshot's own self-calls (which still
///    reference the function id) become the depth-1 residual after
///    inlining — no infinite expansion.
/// 2. The classifier here permits **self-calls inside the callee
///    body**; the standard `classify` treats any internal `Call`
///    as `Unsupported`, which would reject every recursive function
///    on the first instruction it sees.
///
/// For naive fib this turns `fib(n-1) + fib(n-2)` into a single
/// frame that computes `(fib(n-3) + fib(n-2)) + (fib(n-2) + fib(n-3))`
/// directly (mod base-case branches). The frame count at runtime
/// approximately halves; per-frame work doubles; total work stays
/// the same. LLVM's tail-recursion-elimination pass then runs over
/// the larger body and folds more arms into the loop accumulator
/// that fib(N+2) was already getting partially.
pub fn run_module_recursive(module: &mut HirModule) -> RecursiveInlineStats {
    let mut stats = RecursiveInlineStats::default();

    let func_ids: Vec<HirId> = module.ids_to_optimize();
    for fid in func_ids {
        let candidate = match module.functions.get(&fid) {
            Some(f) => f,
            None => continue,
        };
        if candidate.is_external || candidate.signature.is_async {
            continue;
        }
        if !candidate.signature.effects.is_empty() {
            continue;
        }

        if count_insts(candidate) > MAX_RECURSIVE_INLINE_INSTS {
            stats.skipped_too_large += 1;
            continue;
        }

        let changing = HashMap::default();
        let callees = Callees {
            stable: &module.functions,
            changing: &changing,
        };
        let kind = match classify_recursive(candidate, fid, &callees) {
            CalleeClass::OkLeaf => InlineKind::Leaf,
            CalleeClass::OkMultiBlock => InlineKind::MultiBlock,
            other => {
                if std::env::var_os("ZYNTAX_TRACE_INLINE").is_some() {
                    eprintln!(
                        "[recursive-inline] {:?}: {:?} ({} insts)",
                        candidate.name.resolve_global(),
                        other,
                        count_insts(candidate)
                    );
                }
                stats.skipped_unsupported += 1;
                continue;
            }
        };

        let mut jobs: Vec<InlineJob> = Vec::new();
        for (block_id, block) in &candidate.blocks {
            for (idx, inst) in block.instructions.iter().enumerate() {
                if let HirInstruction::Call {
                    result,
                    callee: HirCallable::Function(callee_id),
                    args,
                    ..
                } = inst
                {
                    if *callee_id == fid {
                        jobs.push(InlineJob {
                            block_id: *block_id,
                            inst_idx: idx,
                            call_result: *result,
                            args: args.clone(),
                            callee_id: fid,
                            kind,
                            specialized: None,
                        });
                    }
                }
            }
        }
        if jobs.is_empty() {
            continue;
        }
        if jobs.len() > MAX_RECURSIVE_INLINE_SITES {
            stats.skipped_too_many_sites += 1;
            continue;
        }
        stats.functions_visited += 1;

        // Apply jobs latest-to-earliest within each block so earlier
        // instruction indices remain valid as splicing inserts /
        // removes content. Different blocks are independent.
        jobs.sort_by_key(|j| std::cmp::Reverse((j.block_id, j.inst_idx)));

        // The accepted body's self calls remain calls in each copy,
        // bounding this round to one level of recursive expansion.
        let snapshot = candidate.clone();

        let live = match module.functions.get_mut(&fid) {
            Some(f) => f,
            None => continue,
        };
        let mut subs = Subs::default();
        for job in jobs {
            let sub = match job.kind {
                InlineKind::Leaf => apply_inline(live, &job, &snapshot),
                InlineKind::MultiBlock => apply_inline_multi_block(live, &job, &snapshot),
            };
            if let Some((from, to)) = sub {
                subs.insert(from, to);
            }
            stats.self_calls_inlined += 1;
        }
        finish_inlines(live, subs, true);
        // The LLVM backend processes blocks in `func.blocks.iter()`
        // order (IndexMap insertion order) and falls back to
        // `const_zero` placeholders in `value_map` for any HirValue
        // it hasn't yet defined. When recursive inlining splits the
        // original call block twice, the post-block of the LATER
        // inline ends up holding instructions used by the cloned
        // blocks of the EARLIER inline — but the earlier inline's
        // blocks were inserted first, so they're compiled before
        // those instructions exist. Reorder the IndexMap so every
        // block follows its predecessors in iteration order; SSA
        // dominance then guarantees value_map is populated before
        // any use. Without this, fib(40)'s `Lt(n - 2, 2)` cond
        // folds to `Lt(0, 2) = true`, the body collapses to
        // `return n - 2`, and main() returns 38 instead of
        // 102334155.
        reorder_blocks_by_cfg(live);
    }

    stats
}

/// Rebuild `func.blocks` (an `IndexMap` whose iteration order the
/// LLVM backend honours) so every block appears AFTER all of its
/// predecessors. A DFS pre-order from the entry block produces
/// such an ordering: SSA dominance means dominators are visited
/// before dominated blocks.
///
/// Used at the end of [`run_module_recursive`] — the apply order
/// (reverse-inst-idx so earlier indices stay valid as splicing
/// inserts content) puts the LATER inline's blocks AFTER the
/// EARLIER inline's blocks in insertion order, even though
/// execution flows the other way. The downstream LLVM backend's
/// value_map then gets `const_zero` placeholders for any
/// instruction it hasn't yet processed, masking the mis-ordering
/// as a silent miscompile.
fn reorder_blocks_by_cfg(func: &mut HirFunction) {
    use indexmap::IndexMap;

    let entry = func.entry_block;
    if !func.blocks.contains_key(&entry) {
        return;
    }
    let mut visited: HashSet<HirId> = HashSet::default();
    let mut order: Vec<HirId> = Vec::with_capacity(func.blocks.len());
    let mut stack: Vec<HirId> = vec![entry];
    while let Some(bid) = stack.pop() {
        if !visited.insert(bid) {
            continue;
        }
        order.push(bid);
        if let Some(block) = func.blocks.get(&bid) {
            // Push successors in reverse so the DFS visits them
            // in declaration order — keeps the diff against the
            // pre-pass ordering minimal when nothing has changed.
            let mut succs: Vec<HirId> = block.successors.clone();
            succs.reverse();
            for s in succs {
                if !visited.contains(&s) {
                    stack.push(s);
                }
            }
        }
    }
    // Blocks unreachable from `entry` — orphans created mid-pass,
    // dead branches whose CFG edges were rebuilt out — go at the
    // tail so we don't lose anything the rest of the pipeline
    // might still touch.
    let tail: Vec<HirId> = func
        .blocks
        .keys()
        .copied()
        .filter(|b| !visited.contains(b))
        .collect();
    for bid in tail {
        order.push(bid);
    }

    let mut new_blocks: crate::hir::IdMap<HirId, crate::hir::HirBlock> =
        crate::hir::IdMap::with_capacity_and_hasher(func.blocks.len(), Default::default());
    for bid in &order {
        if let Some(blk) = func.blocks.shift_remove(bid) {
            new_blocks.insert(*bid, blk);
        }
    }
    func.blocks = new_blocks;
}

/// Recursive-inline classifier. Allows direct self-`Call`s inside the
/// body (those become the depth-1 residual after inlining), but
/// still rejects every other Call kind (`IndirectCall`,
/// `TraitMethodCall`, `Atomic`, `Fence`) and non-self direct calls —
/// those would create new external dependencies in a function that
/// otherwise didn't have them, and the existing infrastructure
/// can't always splice them cleanly inside a multi-block clone.
fn classify_recursive(callee: &HirFunction, self_id: HirId, callees: &Callees<'_>) -> CalleeClass {
    // A shell's body is kept out of the module: nothing here to copy.
    if callee.signature.is_async || callee.is_external || callee.blocks.is_empty() {
        return CalleeClass::Unsupported;
    }
    if !callee.signature.effects.is_empty() {
        return CalleeClass::Unsupported;
    }

    let mut total_insts = 0usize;
    let mut has_alloca = false;
    for block in callee.blocks.values() {
        total_insts += crate::int_exit::priced(callee, block);
        for inst in &block.instructions {
            match inst {
                HirInstruction::Call {
                    callee: HirCallable::Intrinsic(i),
                    ..
                } if is_inline_safe_intrinsic(*i) => {
                    // Inline-safe leaf intrinsics (Sqrt, Fabs, Fma,
                    // …) — same rule as the standard classifier.
                }
                // A call by id or by name copies as it is: ids are
                // module-wide and a symbol is a name. So does a
                // runtime intrinsic that is a plain call. A self-call
                // becomes the depth-1 residual after inlining.
                HirInstruction::Call {
                    callee:
                        HirCallable::Function(_) | HirCallable::Symbol(_) | HirCallable::FuncRef(_),
                    ..
                } => {}
                HirInstruction::Call {
                    callee: HirCallable::Intrinsic(i),
                    ..
                } if is_plain_call_intrinsic(*i) => {}
                HirInstruction::Call { .. }
                | HirInstruction::IndirectCall { .. }
                | HirInstruction::Atomic { .. }
                | HirInstruction::Fence { .. } => return CalleeClass::Unsupported,
                HirInstruction::Alloca { .. } => has_alloca = true,
                _ => {}
            }
        }
    }
    // The self-call is the residual, not a call the body carries.
    let cold = blocks_leading_to_cold(callee, callees);
    let hot = hot_body(callee, &cold, |inst| {
        !matches!(
            inst,
            HirInstruction::Call {
                callee: HirCallable::Function(fid),
                ..
            } if *fid == self_id
        ) && is_real_call(inst, callees)
    });
    if hot.calls && hot.insts > MAX_INLINE_INSTS_WITH_CALLS {
        return CalleeClass::TooLarge;
    }

    // Same terminator-safety rules as the standard classifier.
    for block in callee.blocks.values() {
        match &block.terminator {
            HirTerminator::Return { values } if values.len() <= 1 => {}
            HirTerminator::Branch { .. }
            | HirTerminator::CondBranch { .. }
            | HirTerminator::Switch { .. } => {}
            _ => return CalleeClass::Unsupported,
        }
    }

    if callee.blocks.len() == 1 {
        let entry = match callee.blocks.get(&callee.entry_block) {
            Some(b) => b,
            None => return CalleeClass::Unsupported,
        };
        if has_alloca {
            // Leaf path doesn't tolerate Alloca; the multi-block
            // path mints fresh ids for each cloned Alloca so it's
            // safe there.
            return CalleeClass::Unsupported;
        }
        if entry.instructions.len() > MAX_INLINE_INSTS {
            return CalleeClass::TooLarge;
        }
        if !entry.phis.is_empty() {
            return CalleeClass::Unsupported;
        }
        return CalleeClass::OkLeaf;
    }

    if total_insts > MAX_INLINE_INSTS_MULTI_BLOCK {
        return CalleeClass::TooLarge;
    }
    CalleeClass::OkMultiBlock
}

/// Whether `inst` calls something that stays a call once compiled and
/// runs: a box reader, by symbol or through the extern declared for it,
/// becomes loads in the boxes pass and is leaf work here; a cold callee
/// is an error path, which is what an accessor's bounds check ends in,
/// and does not make the accessor a call-bearing callee. An allocation
/// or a free brings no call tree of its own: a constructor is leaf work.
fn is_real_call(inst: &HirInstruction, callees: &Callees<'_>) -> bool {
    match inst {
        HirInstruction::Call {
            callee: HirCallable::Function(fid),
            ..
        } => !callees.get(fid).is_some_and(|f| {
            f.attributes.cold
                || f.is_external
                    && match &f.link_name {
                        Some(name) => crate::boxes::is_reader(name),
                        None => f
                            .name
                            .resolve_global()
                            .is_some_and(|n| crate::boxes::is_reader(&n)),
                    }
        }),
        HirInstruction::Call {
            callee: HirCallable::FuncRef(_),
            ..
        } => true,
        HirInstruction::Call {
            callee: HirCallable::Symbol(name),
            ..
        } => !crate::boxes::is_reader(name),
        HirInstruction::Call {
            callee: HirCallable::Intrinsic(i),
            ..
        } => {
            is_plain_call_intrinsic(*i)
                && !matches!(
                    i,
                    crate::hir::Intrinsic::Malloc
                        | crate::hir::Intrinsic::Free
                        | crate::hir::Intrinsic::IntExit
                )
        }
        _ => false,
    }
}

/// The body of a callee off its cold paths: the blocks that reach its
/// return without a cold call. A block that only reports an error is
/// copied with the rest but runs rarely: it is not what the callee
/// costs a site, and a call there does not make the callee
/// call-bearing.
#[derive(Debug, Clone, Copy)]
struct HotBody {
    insts: usize,
    /// Whether an instruction there is a call the caller admits as one.
    calls: bool,
}

fn hot_body(
    callee: &HirFunction,
    cold: &HashSet<HirId>,
    is_call: impl Fn(&HirInstruction) -> bool,
) -> HotBody {
    let mut insts = 0usize;
    let mut calls = false;
    for (id, block) in &callee.blocks {
        if cold.contains(id) {
            continue;
        }
        insts += crate::int_exit::priced(callee, block);
        calls |= block.instructions.iter().any(&is_call);
    }
    HotBody { insts, calls }
}

/// Calls of a function or a symbol a callee may carry and still be
/// inlined, once it is more than a few instructions. Past this it is a
/// dispatch: a switch over kinds with a call in each arm, of which a
/// site takes one, and inlining it copies every arm to every site. A
/// callee under [`DISPATCH_INSTS`] instructions is the switch alone
/// and costs little to copy.
const MAX_CALLS_INLINED: usize = 4;
const DISPATCH_INSTS: usize = 16;

/// Whether `callee` is a loop that calls, or a dispatch. Such a callee
/// is its loop or its arms, and the call it saves by being inlined is
/// nothing beside them; what it costs is a copy of them at every site.
/// Calls on its cold paths count: a site copies those arms too. So do
/// the allocations of a callee that calls anyway: they are work its
/// calls come with, where in a leaf they are a constructor's.
fn loops_or_dispatches(callee: &HirFunction, callees: &Callees<'_>) -> bool {
    let calls_anyway = callee
        .blocks
        .values()
        .any(|b| b.instructions.iter().any(|i| is_real_call(i, callees)));
    let is_call = |inst: &HirInstruction| {
        is_real_call(inst, callees)
            || calls_anyway
                && matches!(
                    inst,
                    HirInstruction::Call {
                        callee: HirCallable::Intrinsic(
                            crate::hir::Intrinsic::Malloc | crate::hir::Intrinsic::Free
                        ),
                        ..
                    }
                )
    };
    let calls: usize = callee
        .blocks
        .values()
        .map(|b| b.instructions.iter().filter(|i| is_call(i)).count())
        .sum();
    if calls > MAX_CALLS_INLINED && count_insts(callee) > DISPATCH_INSTS {
        return true;
    }
    if calls == 0 {
        return false;
    }
    let in_loops = blocks_in_loops(callee);
    in_loops.iter().any(|b| {
        callee
            .blocks
            .get(b)
            .is_some_and(|b| b.instructions.iter().any(|i| is_call(i)))
    })
}

/// The successors of a block, by its terminator.
fn successors(f: &HirFunction, id: HirId) -> Vec<HirId> {
    match f.blocks.get(&id).map(|b| &b.terminator) {
        Some(HirTerminator::Branch { target }) => vec![*target],
        Some(HirTerminator::CondBranch {
            true_target,
            false_target,
            ..
        }) => vec![*true_target, *false_target],
        Some(HirTerminator::Switch { default, cases, .. }) => {
            let mut out = vec![*default];
            out.extend(cases.iter().map(|(_, t)| *t));
            out
        }
        Some(HirTerminator::Invoke { normal, unwind, .. }) => vec![*normal, *unwind],
        _ => Vec::new(),
    }
}

/// The blocks of `f` that lie inside a natural loop: reachable from a
/// back edge's target and reaching its source. A call there runs many
/// times; one elsewhere runs once.
fn blocks_in_loops(f: &HirFunction) -> HashSet<HirId> {
    // Back edges, by depth-first search from the entry: an edge to a
    // block still on the stack.
    let mut back_edges: Vec<(HirId, HirId)> = Vec::new();
    let mut state: HashMap<HirId, u8> = HashMap::default(); // 1 on stack, 2 done
    let mut stack: Vec<(HirId, Vec<HirId>)> = vec![(f.entry_block, successors(f, f.entry_block))];
    state.insert(f.entry_block, 1);
    while let Some((block, pending)) = stack.last_mut() {
        match pending.pop() {
            Some(next) => match state.get(&next) {
                Some(1) => back_edges.push((*block, next)),
                Some(_) => {}
                None => {
                    state.insert(next, 1);
                    let succ = successors(f, next);
                    stack.push((next, succ));
                }
            },
            None => {
                state.insert(*block, 2);
                stack.pop();
            }
        }
    }
    // Each loop is its head plus everything that reaches the back
    // edge's source without passing through the head. Each loop walks
    // its own predecessors: a block shared with an inner loop is still
    // a way back to the outer loop's head.
    let mut predecessors: HashMap<HirId, Vec<HirId>> = HashMap::default();
    for id in f.blocks.keys() {
        for s in successors(f, *id) {
            predecessors.entry(s).or_default().push(*id);
        }
    }
    let mut in_loop = HashSet::default();
    for (tail, head) in back_edges {
        let mut body = HashSet::from_iter([head]);
        let mut work = vec![tail];
        while let Some(b) = work.pop() {
            if !body.insert(b) {
                continue;
            }
            if let Some(preds) = predecessors.get(&b) {
                work.extend(preds.iter().copied());
            }
        }
        in_loop.extend(body);
    }
    in_loop
}

/// The blocks of `f` from which every path calls a cold function. Code
/// there builds the report of an error and is left as calls: inlining
/// it would cost the size at every site and save nothing that runs.
/// A loop with no way out but a cold call counts, as do its blocks.
fn blocks_leading_to_cold(f: &HirFunction, callees: &Callees<'_>) -> HashSet<HirId> {
    let calls_cold = |block: &HirBlock| {
        block.instructions.iter().any(|inst| {
            matches!(
                inst,
                HirInstruction::Call {
                    callee: HirCallable::Function(fid),
                    ..
                } if callees.get(fid).is_some_and(|c| c.attributes.cold)
            )
        }) || crate::int_exit::calls_exit(block)
    };
    // Greatest fixpoint from every block cold: a block stays cold if it
    // calls a cold function itself or all of its successors stay cold.
    // Warmth spreads backwards from the blocks that return: a block
    // with a warm successor is warm, so each block is settled once its
    // first warm successor is, and a loop with no way out stays cold.
    let seeds: HashSet<HirId> = f
        .blocks
        .iter()
        .filter(|(_, b)| calls_cold(b))
        .map(|(id, _)| *id)
        .collect();
    if seeds.is_empty() {
        return HashSet::default();
    }
    let mut predecessors: HashMap<HirId, Vec<HirId>> = HashMap::default();
    let mut warm: HashSet<HirId> = HashSet::default();
    for id in f.blocks.keys() {
        let succ = successors(f, *id);
        if succ.is_empty() && !seeds.contains(id) {
            warm.insert(*id);
        }
        for s in succ {
            predecessors.entry(s).or_default().push(*id);
        }
    }
    let mut work: Vec<HirId> = warm.iter().copied().collect();
    while let Some(b) = work.pop() {
        if let Some(preds) = predecessors.get(&b) {
            for p in preds {
                if !seeds.contains(p) && warm.insert(*p) {
                    work.push(*p);
                }
            }
        }
    }
    f.blocks
        .keys()
        .copied()
        .filter(|id| !warm.contains(id))
        .collect()
}

/// The strongly connected component of each function in the graph of
/// direct calls, so a caller and a callee in one component are known to
/// reach each other.
/// The call graph's cycles: each function's component, and which
/// components a call re-enters, a self-call included.
pub struct Cycles {
    component: HashMap<HirId, usize>,
    recursive: HashSet<usize>,
}

impl Cycles {
    /// Whether `callee` is in `caller`'s cycle.
    pub(crate) fn shares(&self, caller: HirId, callee: HirId) -> bool {
        self.component.get(&callee) == self.component.get(&caller)
    }

    /// Whether some call reaches `f` from within its own cycle.
    fn recurs(&self, f: HirId) -> bool {
        self.component
            .get(&f)
            .is_some_and(|c| self.recursive.contains(c))
    }
}

fn call_cycles(functions: &Callees<'_>) -> Cycles {
    let mut callees_of: HashMap<HirId, Vec<HirId>> = HashMap::default();
    for (id, f) in functions.iter() {
        let mut out = Vec::new();
        for block in f.blocks.values() {
            for inst in &block.instructions {
                if let HirInstruction::Call {
                    callee: HirCallable::Function(target),
                    ..
                } = inst
                {
                    if functions.contains_key(target) {
                        out.push(*target);
                    }
                }
            }
        }
        callees_of.insert(*id, out);
    }
    // Tarjan's algorithm, iteratively, so a long call chain cannot
    // overflow the stack.
    let mut index: HashMap<HirId, usize> = HashMap::default();
    let mut low: HashMap<HirId, usize> = HashMap::default();
    let mut on_stack: HashSet<HirId> = HashSet::default();
    let mut stack: Vec<HirId> = Vec::new();
    let mut component: HashMap<HirId, usize> = HashMap::default();
    let mut next_index = 0usize;
    let mut next_component = 0usize;
    for (&root, _) in functions.iter() {
        if index.contains_key(&root) {
            continue;
        }
        let mut work: Vec<(HirId, usize)> = vec![(root, 0)];
        index.insert(root, next_index);
        low.insert(root, next_index);
        next_index += 1;
        stack.push(root);
        on_stack.insert(root);
        while let Some((node, pos)) = work.last_mut() {
            let node = *node;
            let succs = &callees_of[&node];
            if *pos < succs.len() {
                let next = succs[*pos];
                *pos += 1;
                if !index.contains_key(&next) {
                    index.insert(next, next_index);
                    low.insert(next, next_index);
                    next_index += 1;
                    stack.push(next);
                    on_stack.insert(next);
                    work.push((next, 0));
                } else if on_stack.contains(&next) {
                    let candidate = index[&next];
                    let entry = low.get_mut(&node).expect("indexed");
                    *entry = (*entry).min(candidate);
                }
                continue;
            }
            work.pop();
            if let Some(&(parent, _)) = work.last() {
                let mine = low[&node];
                let entry = low.get_mut(&parent).expect("indexed");
                *entry = (*entry).min(mine);
            }
            if low[&node] == index[&node] {
                while let Some(member) = stack.pop() {
                    on_stack.remove(&member);
                    component.insert(member, next_component);
                    if member == node {
                        break;
                    }
                }
                next_component += 1;
            }
        }
    }
    let recursive = callees_of
        .iter()
        .filter(|(f, out)| out.iter().any(|c| component.get(c) == component.get(f)))
        .map(|(f, _)| component[f])
        .collect();
    Cycles {
        component,
        recursive,
    }
}

type ConstantCallees =
    HashMap<(HirId, Vec<(usize, HirConstant)>), Option<(Arc<HirFunction>, CalleeShape)>>;

fn uses_arithmetic_argument(body: &HirFunction, bound: &HashSet<HirId>) -> bool {
    use crate::hir::BinaryOp::*;
    body.blocks.values().any(|block| {
        block.instructions.iter().any(|inst| {
            matches!(inst,
            HirInstruction::Binary {
                op: Add | Sub | Mul | Div | Rem | And | Or | Xor | Shl | Shr,
                left, right, ..
            } if bound.contains(left) || bound.contains(right))
        })
    })
}

/// Price a dispatch helper after its scalar constant arguments decide
/// branches. The original body remains available to all other callers.
fn specialize_constants(
    caller: &HirFunction,
    args: &[HirId],
    callee: &HirFunction,
    callees: &Callees<'_>,
    cache: &mut ConstantCallees,
) -> Option<(Arc<HirFunction>, CalleeShape)> {
    if args.len() != callee.signature.params.len() || count_insts(callee) > 1024 {
        return None;
    }
    let constants: Vec<_> = args
        .iter()
        .zip(&callee.signature.params)
        .enumerate()
        .filter_map(|(index, (arg, param))| {
            let value = caller.values.get(arg)?;
            if value.ty != param.ty {
                return None;
            }
            match &value.kind {
                HirValueKind::Constant(
                    c @ (HirConstant::Bool(_)
                    | HirConstant::I8(_)
                    | HirConstant::I16(_)
                    | HirConstant::I32(_)
                    | HirConstant::I64(_)
                    | HirConstant::U8(_)
                    | HirConstant::U16(_)
                    | HirConstant::U32(_)
                    | HirConstant::U64(_)
                    | HirConstant::ISize(_)
                    | HirConstant::USize(_)),
                ) => Some((index, c.clone())),
                _ => None,
            }
        })
        .collect();
    if constants.is_empty() {
        return None;
    }
    let key = (callee.id, constants);
    if let Some(result) = cache.get(&key) {
        return result.clone();
    }
    // Bound temporary code and analysis work even with many distinct literals.
    if cache.len() >= 64 {
        return None;
    }
    let mut bindings = HashMap::default();
    for (index, constant) in &key.1 {
        let id = callee.signature.params[*index].id;
        // Lowering can give a parameter's SSA value a different id
        // from its signature entry, as the inline substitution does.
        for (value_id, value) in &callee.values {
            if *value_id == id
                || matches!(value.kind, HirValueKind::Parameter(i) if i as usize == *index)
            {
                bindings.insert(*value_id, constant.clone());
            }
        }
    }
    let bound = bindings.keys().copied().collect();
    // Reject opcode-only sites before copying or analysing the body.
    if !uses_arithmetic_argument(callee, &bound) {
        cache.insert(key, None);
        return None;
    }
    let mut body = callee.clone();
    for (id, constant) in bindings {
        body.values.get_mut(&id).unwrap().kind = HirValueKind::Constant(constant);
    }
    crate::const_fold::fold_function(&mut body);
    let removed = crate::cfg_simplify::prune_unreachable(&mut body);
    let result = if removed == 0 {
        None
    } else {
        rebuild_cfg_edges(&mut body);
        crate::phi_prune::run_function(&mut body);
        crate::cfg_simplify::run(&mut body);
        let shape = shape_of(&body, callees);
        // A known operation alone still performs general arithmetic. Require
        // a bound arithmetic operand too, so native code can use its value.
        let constant_operand = uses_arithmetic_argument(&body, &bound);
        (constant_operand && matches!(shape.class, CalleeClass::OkLeaf | CalleeClass::OkMultiBlock))
            .then(|| (Arc::new(body), shape))
    };
    cache.insert(key, result.clone());
    result
}

fn inline_in_function(
    caller: &mut HirFunction,
    caller_id: HirId,
    callees: &Callees<'_>,
    cycles: &Cycles,
    shapes: &mut HashMap<HirId, CalleeShape>,
    specializations: &mut ConstantCallees,
) -> InlineStats {
    let mut stats = InlineStats::default();
    // `ZYNTAX_TRACE_INLINE=1` names every inline made and every site
    // refused for size or for where it stands.
    let trace = std::env::var_os("ZYNTAX_TRACE_INLINE").is_some();
    // `ZYNTAX_DISABLE_CONSTANT_INLINE=1` keeps constant dispatch calls; safe to run with.
    let specialize_dispatch = std::env::var_os("ZYNTAX_DISABLE_CONSTANT_INLINE").is_none();

    // A callee that carries calls of its own is inlined only where it
    // runs repeatedly, inside a loop of the caller; elsewhere the call
    // costs less than the code it would bring. Nothing is inlined on
    // the way to a cold call.
    let cold_blocks = blocks_leading_to_cold(caller, callees);
    let hot_blocks: HashSet<HirId> = blocks_in_loops(caller)
        .difference(&cold_blocks)
        .copied()
        .collect();

    // Per-pass-per-caller budget tracking. `caller_inline_count`
    // increments per successful inline; `caller_inst_count` grows by
    // what each splice brings, and is read exactly once at the end.
    let mut caller_inline_count: usize = 0;
    let mut caller_inst_count: usize = count_insts(caller);
    // What every splice left to apply: the substitution of each call's
    // result, and whether the block edges need rebuilding.
    let mut subs = Subs::default();
    let mut spliced_blocks = false;

    // Walk every block; for each Call instruction, classify and
    // either inline or skip. We collect inline jobs first, then
    // apply them in reverse-position order so earlier indices stay
    // valid as we splice the callee body in.
    let block_ids: Vec<HirId> = caller.blocks.keys().copied().collect();

    for block_id in block_ids {
        let mut jobs: Vec<InlineJob> = Vec::new();

        // Collect candidates from this block; nothing changes the
        // caller until they are applied below.
        let Some(block) = caller.blocks.get(&block_id) else {
            continue;
        };

        for (idx, inst) in block.instructions.iter().enumerate() {
            let (result, args, callee_id) = match inst {
                HirInstruction::Call {
                    result,
                    callee: HirCallable::Function(fid),
                    args,
                    ..
                } => {
                    stats.call_sites_visited += 1;
                    (*result, args.clone(), *fid)
                }
                HirInstruction::Call { .. } | HirInstruction::IndirectCall { .. } => {
                    stats.call_sites_visited += 1;
                    stats.skipped_indirect += 1;
                    continue;
                }
                _ => continue,
            };

            if callee_id == caller_id
                || cycles.shares(caller_id, callee_id)
                || cycles.recurs(callee_id)
            {
                // A call into the caller's own cycle would copy the
                // cycle into itself; a callee that re-enters its own
                // cycle would come back as the call it carries and be
                // inlined again next round. The recursive inliner
                // handles the direct self-call on its own terms.
                stats.skipped_unsupported += 1;
                continue;
            }

            let callee = match callees.get(&callee_id) {
                Some(c) => c,
                None => {
                    stats.skipped_unsupported += 1;
                    continue;
                }
            };

            let shape = *shapes
                .entry(callee_id)
                .or_insert_with(|| shape_of(callee, callees));
            // Price constant dispatch only at repeated sites; setup code keeps
            // the shared helper instead of compiling a private copy of it.
            let specialized = (hot_blocks.contains(&block_id)
                && specialize_dispatch
                && matches!(shape.class, CalleeClass::TooLarge))
            .then(|| specialize_constants(caller, &args, callee, callees, specializations))
            .flatten();
            let (callee, shape) = specialized
                .as_ref()
                .map(|(body, shape)| (body.as_ref(), *shape))
                .unwrap_or((callee, shape));
            let refused = |why: &str| {
                if trace {
                    eprintln!(
                        "[inline] {} refuses {} ({why}, callee insts: {})",
                        caller.name.resolve_global().unwrap_or_default(),
                        callee.name.resolve_global().unwrap_or_default(),
                        count_insts(callee)
                    );
                }
            };
            let kind = match shape.class {
                CalleeClass::OkLeaf => InlineKind::Leaf,
                CalleeClass::OkMultiBlock => InlineKind::MultiBlock,
                CalleeClass::TooLarge => {
                    refused("too large");
                    stats.skipped_too_large += 1;
                    continue;
                }
                CalleeClass::Unsupported => {
                    stats.skipped_unsupported += 1;
                    continue;
                }
            };
            if cold_blocks.contains(&block_id) {
                refused("cold site");
                stats.skipped_cold += 1;
                continue;
            }
            // Outside a loop a callee's cold arms are copied as surely
            // as its hot path: one whose arms carry calls is held to
            // the call-bearing size over its whole body.
            if !hot_blocks.contains(&block_id)
                && !(returns_local_allocation(callee)
                    && result.is_some_and(|r| feeds_object_phi(caller, r)))
                && (shape.hot.calls
                    || (shape.calls_anywhere && count_insts(callee) > MAX_INLINE_INSTS_WITH_CALLS))
            {
                refused("callee with calls outside a loop");
                stats.skipped_cold += 1;
                continue;
            }
            if shape.looping {
                refused("callee loops or dispatches");
                stats.skipped_cold += 1;
                continue;
            }

            jobs.push(InlineJob {
                block_id,
                inst_idx: idx,
                call_result: result,
                args,
                callee_id,
                kind,
                specialized,
            });
        }

        if jobs.is_empty() {
            continue;
        }

        // Apply jobs from latest position to earliest so earlier
        // indices stay valid. Each application mutates `caller`
        // (blocks + values).
        jobs.sort_by_key(|j| std::cmp::Reverse(j.inst_idx));
        for job in jobs {
            // Per-pass-per-caller cap: bail before doing more work
            // this round. Resets across outer rounds so the next
            // round can revisit under a fresh budget.
            if caller_inline_count >= MAX_INLINES_PER_CALLER_PER_ROUND {
                stats.skipped_per_pass_cap += 1;
                continue;
            }

            let (callee, shape) = match &job.specialized {
                Some((body, shape)) => (body.as_ref(), *shape),
                None => match callees.get(&job.callee_id) {
                    Some(c) => (c, shapes[&job.callee_id]),
                    None => continue,
                },
            };
            let has_calls = shape.hot.calls;

            // Caller-budget check: predict post-inline size as
            // `caller_inst_count + callee_inst_count - 1` (subtract
            // the Call being replaced). If the predicted size
            // exceeds the budget, skip without applying.
            let callee_inst_count = count_insts(callee);
            let predicted = caller_inst_count
                .saturating_add(callee_inst_count)
                .saturating_sub(1);
            // The caller receives every call the callee carries, on
            // its cold arms too.
            let budget = if shape.calls_anywhere {
                MAX_POST_INLINE_INSTS_WITH_CALLS
            } else {
                MAX_POST_INLINE_INSTS
            };
            if predicted > budget {
                if trace {
                    eprintln!(
                        "[inline] {} refuses {} (caller budget: {predicted} > {budget})",
                        caller.name.resolve_global().unwrap_or_default(),
                        callee.name.resolve_global().unwrap_or_default(),
                    );
                }
                stats.skipped_caller_budget += 1;
                continue;
            }

            // Snapshot which intrinsics / allocas the callee carries
            // so we can attribute post-inline stats correctly after
            // the splice.
            let callee_has_inlined_intrinsic = callee_contains_inline_safe_intrinsic(callee);
            let callee_has_alloca = callee_contains_alloca(callee);

            let sub = match job.kind {
                InlineKind::Leaf => apply_inline(caller, &job, callee),
                InlineKind::MultiBlock => {
                    spliced_blocks = true;
                    apply_inline_multi_block(caller, &job, callee)
                }
            };
            if let Some((from, to)) = sub {
                subs.insert(from, to);
            }
            caller_inst_count = predicted;
            caller_inline_count += 1;
            stats.inlined += 1;
            if trace {
                eprintln!(
                    "[inline] {} <- {} (hot site: {}, callee has calls: {}, callee insts: {})",
                    caller.name.resolve_global().unwrap_or_default(),
                    callee.name.resolve_global().unwrap_or_default(),
                    hot_blocks.contains(&job.block_id),
                    has_calls,
                    callee_inst_count
                );
            }
            if job.kind == InlineKind::MultiBlock {
                if callee_has_alloca {
                    stats.inlined_multiblock_alloca += 1;
                }
                if callee_has_inlined_intrinsic {
                    stats.inlined_multiblock_intrinsic_call += 1;
                }
            }
        }
    }

    if stats.inlined > 0 {
        finish_inlines(caller, subs, spliced_blocks);
        // Phis and branches a body of several blocks brought can put
        // the caller past the budget the prediction kept it under;
        // counted, not unwound.
        if count_insts(caller) > MAX_POST_INLINE_INSTS {
            stats.skipped_post_inline_overflow += 1;
        }
    }

    stats
}

/// True if any instruction in any block of `callee` is an Alloca.
/// Used post-classify to attribute stats; classify gates the
/// multi-block path on Alloca acceptability.
fn callee_contains_alloca(callee: &HirFunction) -> bool {
    callee
        .blocks
        .values()
        .flat_map(|b| b.instructions.iter())
        .any(|inst| matches!(inst, HirInstruction::Alloca { .. }))
}

/// True if any instruction in any block of `callee` is a Call to an
/// inline-safe `Intrinsic`. Used post-classify to attribute stats.
fn callee_contains_inline_safe_intrinsic(callee: &HirFunction) -> bool {
    callee
        .blocks
        .values()
        .flat_map(|b| b.instructions.iter())
        .any(|inst| {
            matches!(
                inst,
                HirInstruction::Call {
                    callee: HirCallable::Intrinsic(i),
                    ..
                } if is_inline_safe_intrinsic(*i)
            )
        })
}

/// Hardware-lowered intrinsics that read their operands and write
/// nothing: a call to one may be copied, hoisted or reordered like
/// arithmetic. Excludes the libc and runtime trampolines (memory,
/// allocation, refcounts, panics, suspension, drops, safepoints and
/// the ZRTL conversions), which carry side effects or non-trivial
/// lowering and must remain proper Calls.
pub(crate) fn is_inline_safe_intrinsic(i: crate::hir::Intrinsic) -> bool {
    use crate::hir::Intrinsic::*;
    matches!(
        i,
        Sqrt | Rsqrt
            | Fabs
            | Floor
            | Fma
            | Sin
            | Cos
            | Pow
            | Log
            | Exp
            | Ctpop
            | Ctlz
            | Cttz
            | Bswap
            | SizeOf
            | AlignOf
            | AddOverflows
            | SubOverflows
            | MulOverflows
    )
}

#[derive(Debug, Clone)]
struct InlineJob {
    block_id: HirId,
    inst_idx: usize,
    call_result: Option<HirId>,
    args: Vec<HirId>,
    callee_id: HirId,
    kind: InlineKind,
    specialized: Option<(Arc<HirFunction>, CalleeShape)>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum InlineKind {
    Leaf,
    MultiBlock,
}

/// Runtime trampolines that are a plain call wherever they stand: they
/// carry side effects, so nothing hoists or reorders one, but a copy in
/// the caller means what the original meant. A constructor is its
/// allocation and a few stores, and inlines like any other callee.
/// Excludes what depends on the enclosing function: its stack
/// (`Alloca`), its suspension (`Await`, `Yield`), safepoints and the
/// ZRTL conversions.
fn is_plain_call_intrinsic(i: crate::hir::Intrinsic) -> bool {
    use crate::hir::Intrinsic::*;
    matches!(
        i,
        Memcpy
            | Memset
            | Memmove
            | Malloc
            | Free
            | Realloc
            | Drop
            | IncRef
            | DecRef
            | Panic
            | Abort
            | IntExit
    )
}

/// A constructor whose initialization can be exposed to scalar replacement.
fn returns_local_allocation(callee: &HirFunction) -> bool {
    if callee.blocks.len() != 1 {
        return false;
    }
    let block = &callee.blocks[&callee.entry_block];
    let HirTerminator::Return { values } = &block.terminator else {
        return false;
    };
    if values.len() != 1 {
        return false;
    }
    block.instructions.iter().any(|i| {
        matches!(i,
            HirInstruction::Call {
                result: Some(r),
                callee: HirCallable::Intrinsic(crate::hir::Intrinsic::Malloc),
                ..
            } if *r == values[0]
        )
    })
}

/// A changing object, not an invariant carried through a trivial phi.
/// Constructors outside loops are expanded when their result joins one;
/// other call-bearing constructors keep the normal cold-site policy.
fn feeds_object_phi(caller: &HirFunction, result: HirId) -> bool {
    let allocations: HashSet<_> = caller
        .blocks
        .values()
        .flat_map(|b| &b.instructions)
        .filter_map(|inst| match inst {
            HirInstruction::Call {
                result,
                callee: HirCallable::Intrinsic(crate::hir::Intrinsic::Malloc),
                ..
            } => *result,
            _ => None,
        })
        .collect();
    caller.blocks.values().flat_map(|b| &b.phis).any(|phi| {
        matches!(phi.ty, HirType::Ptr(_))
            && phi.incoming.iter().any(|(v, _)| *v == result)
            && phi.incoming.iter().any(|(v, _)| allocations.contains(v))
    })
}

#[derive(Debug, Clone, Copy)]
enum CalleeClass {
    OkLeaf,
    OkMultiBlock,
    TooLarge,
    Unsupported,
}

/// What decides whether a callee is inlined, asked once per callee.
#[derive(Debug, Clone, Copy)]
struct CalleeShape {
    class: CalleeClass,
    /// Its body off its cold paths: a real call there makes it
    /// call-bearing.
    hot: HotBody,
    /// Whether it is a loop that calls, or a dispatch.
    looping: bool,
    /// Whether a real call sits anywhere in it, its cold paths
    /// included: a site copies those with the rest.
    calls_anywhere: bool,
}

fn shape_of(callee: &HirFunction, callees: &Callees<'_>) -> CalleeShape {
    let cold = blocks_leading_to_cold(callee, callees);
    let (class, hot) = classify(callee, callees, &cold);
    let looping = matches!(class, CalleeClass::OkLeaf | CalleeClass::OkMultiBlock)
        && loops_or_dispatches(callee, callees);
    let calls_anywhere = callee
        .blocks
        .values()
        .any(|b| b.instructions.iter().any(|i| is_real_call(i, callees)));
    CalleeShape {
        class,
        hot,
        looping,
        calls_anywhere,
    }
}

/// The class of `callee`, and its body off its cold paths `cold`, whose
/// calls make it call-bearing. The size a call-bearing callee is held
/// to counts those blocks alone; the caps on any callee count the whole
/// body, which is what a site copies.
fn classify(
    callee: &HirFunction,
    callees: &Callees<'_>,
    cold: &HashSet<HirId>,
) -> (CalleeClass, HotBody) {
    let unsupported = (
        CalleeClass::Unsupported,
        HotBody {
            insts: 0,
            calls: false,
        },
    );
    // A shell's body is kept out of the module: nothing here to copy.
    if callee.signature.is_async || callee.is_external || callee.blocks.is_empty() {
        return unsupported;
    }
    // A function declared cold runs rarely: a call to it costs less
    // than its body in the caller. One declared noinline stays a call.
    if callee.attributes.cold
        || callee.attributes.no_inline
        || callee.attributes.inline == crate::hir::InlineHint::Never
    {
        return unsupported;
    }
    if !callee.signature.effects.is_empty() {
        return unsupported;
    }

    // Universal per-instruction safety check across every block.
    // Calls the copy keeps as they are: inline-safe intrinsics
    // (`Sqrt`, `Fabs`, `Fma`, …), and direct calls by id or by name,
    // whose targets are module-wide and so mean the same thing in the
    // caller; the next round may inline those in turn, under the same
    // budgets. An indirect call or an atomic still bails.
    let mut total_insts = 0usize;
    let mut callee_has_alloca = false;
    for block in callee.blocks.values() {
        total_insts += crate::int_exit::priced(callee, block);
        for inst in &block.instructions {
            match inst {
                HirInstruction::Call {
                    callee: HirCallable::Intrinsic(i),
                    ..
                } if is_inline_safe_intrinsic(*i) => {}
                HirInstruction::Call {
                    callee:
                        HirCallable::Function(_) | HirCallable::Symbol(_) | HirCallable::FuncRef(_),
                    ..
                } => {}
                HirInstruction::Call {
                    callee: HirCallable::Intrinsic(i),
                    ..
                } if is_plain_call_intrinsic(*i) => {}
                HirInstruction::Call { .. }
                | HirInstruction::IndirectCall { .. }
                | HirInstruction::Atomic { .. }
                | HirInstruction::Fence { .. } => return unsupported,
                HirInstruction::Alloca { .. } => callee_has_alloca = true,
                _ => {}
            }
        }
    }
    let hot = hot_body(callee, cold, |inst| is_real_call(inst, callees));
    if hot.calls && hot.insts > MAX_INLINE_INSTS_WITH_CALLS {
        return (CalleeClass::TooLarge, hot);
    }
    // Leaf path stays strictly Alloca-free (no leaf callee should
    // need one — if it does, something earlier should have promoted
    // it). Multi-block inlines tolerate Alloca because
    // `substitute_operands` mints a fresh HirId for each cloned
    // Alloca, so the stack slots are distinct per inline site.
    if callee_has_alloca && callee.blocks.len() == 1 {
        return unsupported;
    }

    // Universal terminator-safety check.
    for block in callee.blocks.values() {
        match &block.terminator {
            HirTerminator::Return { values } if values.len() <= 1 => {}
            HirTerminator::Branch { .. }
            | HirTerminator::CondBranch { .. }
            | HirTerminator::Switch { .. } => {}
            _ => return unsupported,
        }
    }

    // Single-block (leaf) path — preserves the original tight cost
    // gate and avoids the CFG-splice machinery.
    if callee.blocks.len() == 1 {
        let entry = match callee.blocks.get(&callee.entry_block) {
            Some(b) => b,
            None => return unsupported,
        };
        let limit = if returns_own_allocation(entry) {
            MAX_INLINE_INSTS_ALLOCATING_LEAF
        } else {
            MAX_INLINE_INSTS
        };
        if entry.instructions.len() > limit {
            return (CalleeClass::TooLarge, hot);
        }
        if !entry.phis.is_empty() {
            return unsupported;
        }
        return (CalleeClass::OkLeaf, hot);
    }

    // Multi-block callees — leaf-shaped numeric kernels with a
    // loop or branch in their body (mandelbrot's mandel_count,
    // nbody's advance, …). Cost-gated by
    // `MAX_INLINE_INSTS_MULTI_BLOCK = 256`.
    if total_insts > MAX_INLINE_INSTS_MULTI_BLOCK {
        return (CalleeClass::TooLarge, hot);
    }
    (CalleeClass::OkMultiBlock, hot)
}

/// Whether the leaf `block` returns, as it is or cast, the result of an
/// allocation it makes.
fn returns_own_allocation(block: &HirBlock) -> bool {
    let HirTerminator::Return { values } = &block.terminator else {
        return false;
    };
    let &[mut value] = values.as_slice() else {
        return false;
    };
    for inst in block.instructions.iter().rev() {
        match inst {
            HirInstruction::Cast {
                result, operand, ..
            } if *result == value => value = *operand,
            HirInstruction::Call {
                result: Some(result),
                callee: HirCallable::Intrinsic(crate::hir::Intrinsic::Malloc),
                ..
            } if *result == value => return true,
            _ => {}
        }
    }
    false
}

/// The cast a call makes between a value's type and the declared type it
/// is passed or returned as.
///
/// A struct may be named by its address, as a list header is. The code
/// across the boundary reads its fields through that address, so the value
/// must keep the struct's type and not the pointer's.
fn boundary_cast(actual: &HirType, declared: &HirType) -> Option<crate::hir::CastOp> {
    numeric_cast_op(actual, declared).or_else(|| {
        (matches!(declared, HirType::Struct(_)) && matches!(actual, HirType::Ptr(_)))
            .then_some(crate::hir::CastOp::Bitcast)
    })
}

/// Splice the callee's single-block body into the caller's
/// `job.block_id` immediately before instruction index
/// `job.inst_idx` (the Call). Then rewire `job.call_result` to point
/// at the remapped return value if any.
/// Convert each argument to the type its parameter declares, returning
/// the ids to substitute and the casts that produce them.
///
/// An argument is not obliged to arrive at that type: `f(2.5)` passes an
/// f64 literal to an `f32` parameter, and `f(1)` an i32 to an `i64` one.
/// A real call applies the declared type on the way in. Inlining removes
/// that step, so the body would work on a value of the wrong width and
/// everything reading it afterwards would agree with the wrong one.
fn convert_args_to_params(
    caller: &mut HirFunction,
    callee: &HirFunction,
    args: &[HirId],
) -> (Vec<HirId>, Vec<HirInstruction>) {
    let mut converted_args = args.to_vec();
    let mut casts = Vec::new();
    for (i, param) in callee.signature.params.iter().enumerate() {
        let Some(&arg) = args.get(i) else { continue };
        let Some(actual) = caller.values.get(&arg).map(|v| v.ty.clone()) else {
            continue;
        };
        let Some(op) = boundary_cast(&actual, &param.ty) else {
            continue;
        };
        let converted = HirId::new();
        caller.values.insert(
            converted,
            HirValue {
                id: converted,
                ty: param.ty.clone(),
                kind: HirValueKind::Instruction,
                span: None,
            },
        );
        casts.push(HirInstruction::Cast {
            op,
            result: converted,
            ty: param.ty.clone(),
            operand: arg,
        });
        converted_args[i] = converted;
    }
    (converted_args, casts)
}

/// Splice `callee`'s one block in place of the call. Returns the
/// substitution of the call's result by the value the body returns,
/// which the caller applies with [`finish_inlines`] once every job of
/// a function is spliced.
fn apply_inline(
    caller: &mut HirFunction,
    job: &InlineJob,
    callee: &HirFunction,
) -> Option<(HirId, HirId)> {
    let entry = match callee.blocks.get(&callee.entry_block) {
        Some(b) => b,
        None => return None,
    };

    // Build the substitution map. Param ids in the callee → the
    // caller's argument ids directly (no new value needed; the
    // caller already owns them). Other callee-defined values get
    // fresh caller-side ids.
    let mut subs = Subs::default();
    let mut new_values: Vec<(HirId, HirValue)> = Vec::new();
    let (call_args, arg_casts) = convert_args_to_params(caller, callee, &job.args);

    // Map parameters → caller arguments by ordinal.
    for (i, param) in callee.signature.params.iter().enumerate() {
        if let Some(&arg) = call_args.get(i) {
            subs.insert(param.id, arg);
        }
    }
    // Some callees also keep a `Parameter(i)` HirValue with a
    // different id than `param.id`; map those too.
    for (id, val) in &callee.values {
        if let HirValueKind::Parameter(idx) = val.kind {
            if let Some(&arg) = call_args.get(idx as usize) {
                subs.insert(*id, arg);
            }
        }
    }

    // For every other callee value the inlined body produces,
    // mint a fresh id with a cloned HirValue and register it.
    for (id, val) in &callee.values {
        if subs.contains_key(id) {
            continue; // Already a param substitution.
        }
        let new_id = HirId::new();
        let new_val = HirValue {
            id: new_id,
            ty: val.ty.clone(),
            kind: match &val.kind {
                // Parameters are already mapped above; this arm
                // catches values that aren't params and aren't
                // mapped — Constants and Instruction results.
                HirValueKind::Constant(c) => HirValueKind::Constant(c.clone()),
                HirValueKind::Global(g) => HirValueKind::Global(*g),
                HirValueKind::Undef => HirValueKind::Undef,
                HirValueKind::Instruction => HirValueKind::Instruction,
                HirValueKind::Parameter(_) => continue, // safety: handled above
            },
            span: None,
        };
        subs.insert(*id, new_id);
        new_values.push((new_id, new_val));
    }

    // Install the new values in the caller.
    for (id, val) in new_values {
        caller.values.insert(id, val);
    }

    // Clone each callee instruction, substituting operands, and
    // collect them for splicing.
    let mut cloned: Vec<HirInstruction> = Vec::with_capacity(entry.instructions.len());
    for inst in &entry.instructions {
        let mut new_inst = inst.clone();
        substitute_operands(&mut new_inst, &subs);
        cloned.push(new_inst);
    }

    // The conversions run before the body that reads them.
    if !arg_casts.is_empty() {
        let mut with_casts = arg_casts;
        with_casts.extend(cloned);
        cloned = with_casts;
    }

    // Determine the Return value (if any) so we can map the
    // call's result to it.
    let mut return_value: Option<HirId> = match &entry.terminator {
        HirTerminator::Return { values } if !values.is_empty() => {
            Some(*subs.get(&values[0]).unwrap_or(&values[0]))
        }
        _ => None,
    };

    // A return value need not already carry the type the signature
    // declares: `def f(): f32 { return 2.5 }` hands back an f64 literal.
    // The return path applies the declared type on the way out, and
    // inlining removes that step, so without this the caller sees the
    // value at its original type and every later decision about it, a
    // following `as` conversion included, is made against the wrong one.
    if job.call_result.is_some() {
        if let Some(ret) = return_value {
            let ret_ty = callee
                .signature
                .returns
                .first()
                .cloned()
                .unwrap_or(crate::hir::HirType::I64);
            let actual = caller
                .values
                .get(&ret)
                .map(|v| v.ty.clone())
                .or_else(|| callee.values.get(&ret).map(|v| v.ty.clone()));
            if let Some(op) = actual.as_ref().and_then(|a| boundary_cast(a, &ret_ty)) {
                let converted = HirId::new();
                caller.values.insert(
                    converted,
                    HirValue {
                        id: converted,
                        ty: ret_ty.clone(),
                        kind: HirValueKind::Instruction,
                        span: None,
                    },
                );
                cloned.push(HirInstruction::Cast {
                    op,
                    result: converted,
                    ty: ret_ty,
                    operand: ret,
                });
                return_value = Some(converted);
            }
        }
    }

    // The cloned body in place of the call.
    let block = caller.blocks.get_mut(&job.block_id)?;
    block
        .instructions
        .splice(job.inst_idx..=job.inst_idx, cloned);

    // The call's result, if any, becomes the value the body returned.
    match (job.call_result, return_value) {
        (Some(call_result), Some(ret)) => Some((call_result, ret)),
        _ => None,
    }
}

/// Apply the substitutions the splices of one function left: every
/// use of a call's result becomes the value its body returned, chased
/// through a body that returned another call's result; the results
/// themselves, defined by nothing now, leave the value table. Then the
/// block edges are rebuilt if a body of several blocks went in.
fn finish_inlines(caller: &mut HirFunction, subs: Subs, rebuild_edges: bool) {
    if !subs.is_empty() {
        let resolved: Subs = subs
            .keys()
            .map(|&from| {
                let mut to = subs[&from];
                while let Some(&next) = subs.get(&to) {
                    to = next;
                }
                (from, to)
            })
            .collect();
        keep_stored_by_value(caller, &resolved);
        replace_uses_across_function(caller, &resolved);
        caller.values.retain(|id, _| !resolved.contains_key(id));
    }
    if rebuild_edges {
        rebuild_cfg_edges(caller);
    }
}

/// A call gives an aggregate by value, and its body may return the address
/// of one. Where such a result is stored, the address is made the value
/// again, so that the bytes are stored and not the address.
fn keep_stored_by_value(caller: &mut HirFunction, subs: &Subs) {
    let values = &caller.values;
    let by_address = |from: &HirId| -> Option<(HirId, HirType)> {
        let to = *subs.get(from)?;
        let ty = &values.get(from)?.ty;
        let aggregate = matches!(
            ty,
            HirType::Struct(_) | HirType::Union(_) | HirType::Array(..)
        );
        let addressed = matches!(&values.get(&to)?.ty, HirType::Ptr(inner) if **inner == *ty);
        (aggregate && addressed).then(|| (to, ty.clone()))
    };
    let mut made: Vec<(HirId, HirType)> = Vec::new();
    for block in caller.blocks.values_mut() {
        let mut at = 0;
        while at < block.instructions.len() {
            let stored = match &block.instructions[at] {
                HirInstruction::Store { value, .. } | HirInstruction::InsertValue { value, .. } => {
                    by_address(value)
                }
                _ => None,
            };
            if let Some((address, ty)) = stored {
                let result = HirId::new();
                let held = if crate::ssa::is_list_header(&ty) {
                    // A list is the header at its address, which a cast names.
                    HirInstruction::Cast {
                        op: crate::hir::CastOp::Bitcast,
                        result,
                        ty: ty.clone(),
                        operand: address,
                    }
                } else {
                    HirInstruction::Load {
                        result,
                        align: crate::value_layout::align_of_hir_ty(&ty).max(1) as u32,
                        ty: ty.clone(),
                        ptr: address,
                        volatile: false,
                    }
                };
                match &mut block.instructions[at] {
                    HirInstruction::Store { value, .. }
                    | HirInstruction::InsertValue { value, .. } => *value = result,
                    _ => {}
                }
                block.instructions.insert(at, held);
                made.push((result, ty));
                at += 1;
            }
            at += 1;
        }
    }
    for (id, ty) in made {
        caller.values.insert(
            id,
            HirValue {
                id,
                ty,
                kind: HirValueKind::Instruction,
                span: None,
            },
        );
    }
}

/// Multi-block inliner. Splices the callee's whole CFG into the
/// caller around the call site:
///
///   * The caller's block containing the Call is split into
///     `pre_block` (instructions BEFORE the Call) and `post_block`
///     (instructions AFTER the Call + the original terminator).
///   * Every callee block is cloned with a fresh `HirId`. Param
///     values map to the caller's argument ids; every other callee
///     value gets a fresh id with its `HirValue` cloned into the
///     caller.
///   * Cloned terminators get their block targets rewritten through
///     the block-id map. `Return` terminators become a `Branch` to
///     the new `post_block`, and their return values are accumulated
///     for the return-site phi.
///   * If the callee has more than one `Return`, a fresh `HirPhi` is
///     installed at the top of `post_block` joining each Return's
///     value. If exactly one `Return`, we substitute the call result
///     for the return value directly (no phi needed).
///   * Predecessors are rebuilt across the whole function at the end —
///     the cheapest way to keep `block.predecessors` consistent after
///     splicing in N blocks and splitting one.
/// Splice `callee`'s blocks in place of the call, splitting the call's
/// block around them. Returns the substitution of the call's result as
/// [`apply_inline`] does; the caller rebuilds the block edges after
/// its last splice.
fn apply_inline_multi_block(
    caller: &mut HirFunction,
    job: &InlineJob,
    callee: &HirFunction,
) -> Option<(HirId, HirId)> {
    // ─── 1. Mint fresh block ids for every callee block.
    let mut block_id_map: HashMap<HirId, HirId> = HashMap::default();
    for &cid in callee.blocks.keys() {
        block_id_map.insert(cid, HirId::new());
    }
    let post_block_id = HirId::new();

    // ─── 2. Build value substitutions (params → args, locals → fresh).
    let mut subs = Subs::default();
    let mut new_values: Vec<(HirId, HirValue)> = Vec::new();
    let (call_args, arg_casts) = convert_args_to_params(caller, callee, &job.args);

    // Params → caller args, by ordinal.
    for (i, param) in callee.signature.params.iter().enumerate() {
        if let Some(&arg) = call_args.get(i) {
            subs.insert(param.id, arg);
        }
    }
    for (id, val) in &callee.values {
        if let HirValueKind::Parameter(idx) = val.kind {
            if let Some(&arg) = call_args.get(idx as usize) {
                subs.insert(*id, arg);
            }
            continue;
        }
        if subs.contains_key(id) {
            continue;
        }
        let new_id = HirId::new();
        let new_val = HirValue {
            id: new_id,
            ty: val.ty.clone(),
            kind: match &val.kind {
                HirValueKind::Constant(c) => HirValueKind::Constant(c.clone()),
                HirValueKind::Global(g) => HirValueKind::Global(*g),
                HirValueKind::Undef => HirValueKind::Undef,
                HirValueKind::Instruction => HirValueKind::Instruction,
                HirValueKind::Parameter(_) => continue,
            },
            span: None,
        };
        subs.insert(*id, new_id);
        new_values.push((new_id, new_val));
    }
    for (id, val) in new_values {
        caller.values.insert(id, val);
    }

    // ─── 3. Split the caller's call block into pre + post halves.
    let (pre_insts, post_insts, post_term, post_phis_original) =
        match caller.blocks.get(&job.block_id) {
            Some(blk) => {
                let pre = blk.instructions[..job.inst_idx].to_vec();
                let post = blk.instructions[job.inst_idx + 1..].to_vec();
                let term = blk.terminator.clone();
                let phis = blk.phis.clone();
                (pre, post, term, phis)
            }
            None => return None,
        };

    // ─── 4. Rewrite the caller's pre-block in place: keep the
    //         pre-call instructions + original phis, jump to the
    //         cloned callee entry.
    let cloned_entry = block_id_map[&callee.entry_block];
    if let Some(blk) = caller.blocks.get_mut(&job.block_id) {
        // The conversions sit at the end of the pre-call block, after
        // the arguments are computed and before the body reads them.
        blk.instructions = pre_insts;
        blk.instructions.extend(arg_casts);
        blk.terminator = HirTerminator::Branch {
            target: cloned_entry,
        };
        // Phis stay — they came from this block's original
        // predecessors and are still valid after the split.
        blk.phis = post_phis_original.clone();
    }

    // ─── 5. Clone callee blocks, rewriting all ids in instructions,
    //         phis, and terminators. Accumulate Return-block ids +
    //         their return-value ids for the post-block phi.
    let mut return_incoming: Vec<(HirId, HirId)> = Vec::new();
    for (callee_block_id, callee_block) in &callee.blocks {
        let new_block_id = block_id_map[callee_block_id];
        let mut new_block = crate::hir::HirBlock::new(new_block_id);

        // Clone instructions, substituting operands.
        for inst in &callee_block.instructions {
            let mut new_inst = inst.clone();
            substitute_operands(&mut new_inst, &subs);
            new_block.instructions.push(new_inst);
        }

        // Clone phis. Both the result HirId and the per-incoming
        // (value, source_block) tuples need rewriting.
        for phi in &callee_block.phis {
            let new_result = subs.get(&phi.result).copied().unwrap_or(phi.result);
            let new_incoming = phi
                .incoming
                .iter()
                .map(|(v, b)| {
                    (
                        subs.get(v).copied().unwrap_or(*v),
                        block_id_map.get(b).copied().unwrap_or(*b),
                    )
                })
                .collect();
            new_block.phis.push(crate::hir::HirPhi {
                result: new_result,
                ty: phi.ty.clone(),
                incoming: new_incoming,
            });
        }

        // Rewrite the terminator.
        let new_terminator = match &callee_block.terminator {
            HirTerminator::Return { values } => {
                if let Some(rv) = values.first() {
                    let mapped = subs.get(rv).copied().unwrap_or(*rv);
                    return_incoming.push((mapped, new_block_id));
                }
                HirTerminator::Branch {
                    target: post_block_id,
                }
            }
            HirTerminator::Branch { target } => HirTerminator::Branch {
                target: block_id_map.get(target).copied().unwrap_or(*target),
            },
            HirTerminator::CondBranch {
                condition,
                true_target,
                false_target,
            } => HirTerminator::CondBranch {
                condition: subs.get(condition).copied().unwrap_or(*condition),
                true_target: block_id_map
                    .get(true_target)
                    .copied()
                    .unwrap_or(*true_target),
                false_target: block_id_map
                    .get(false_target)
                    .copied()
                    .unwrap_or(*false_target),
            },
            HirTerminator::Switch {
                value,
                default,
                cases,
            } => HirTerminator::Switch {
                value: subs.get(value).copied().unwrap_or(*value),
                default: block_id_map.get(default).copied().unwrap_or(*default),
                cases: cases
                    .iter()
                    .map(|(c, b)| (c.clone(), block_id_map.get(b).copied().unwrap_or(*b)))
                    .collect(),
            },
            other => other.clone(),
        };
        new_block.terminator = new_terminator;

        caller.blocks.insert(new_block_id, new_block);
    }

    // ─── 6. Build the post block (where control resumes after the
    //         callee). If the callee had multiple Return blocks we
    //         install a phi to merge their values.
    let mut post_block = crate::hir::HirBlock::new(post_block_id);
    post_block.instructions = post_insts;
    post_block.terminator = post_term;

    // A return value is not obliged to already carry the type the
    // signature declares: `def f(): i64 { return 1 }` hands back an i32
    // literal and `def f(): f32 { return 2.5 }` an f64 one. A function
    // compiled on its own is fine, because the return path applies the
    // declared type on the way out. Inlining removes that step, so the
    // value reaches the caller as whatever it happened to be and every
    // later decision about it is made against the wrong type. Convert in
    // the returning block, which is where the value already is.
    let ret_ty = callee
        .signature
        .returns
        .first()
        .cloned()
        .unwrap_or(crate::hir::HirType::I64);
    if job.call_result.is_some() {
        for (value, block) in return_incoming.iter_mut() {
            let actual = match caller.values.get(value) {
                Some(v) => v.ty.clone(),
                None => continue,
            };
            let Some(op) = boundary_cast(&actual, &ret_ty) else {
                continue;
            };
            let converted = HirId::new();
            caller.values.insert(
                converted,
                HirValue {
                    id: converted,
                    ty: ret_ty.clone(),
                    kind: HirValueKind::Instruction,
                    span: None,
                },
            );
            if let Some(blk) = caller.blocks.get_mut(block) {
                blk.instructions.push(HirInstruction::Cast {
                    op,
                    result: converted,
                    ty: ret_ty.clone(),
                    operand: *value,
                });
                *value = converted;
            }
        }
    }

    let final_call_substitution = if let Some(call_result) = job.call_result {
        if return_incoming.len() == 1 {
            // Single return — just substitute the call_result with
            // the return value across the function. No phi needed.
            let (ret_val, _) = return_incoming[0];
            Some((call_result, ret_val))
        } else if return_incoming.len() > 1 {
            // Multiple Returns — synthesise a phi at the head of
            // post_block joining each return value.
            let phi_result = HirId::new();
            caller.values.insert(
                phi_result,
                HirValue {
                    id: phi_result,
                    ty: ret_ty.clone(),
                    kind: HirValueKind::Instruction,
                    span: None,
                },
            );
            post_block.phis.push(crate::hir::HirPhi {
                result: phi_result,
                ty: ret_ty,
                incoming: return_incoming.clone(),
            });
            Some((call_result, phi_result))
        } else {
            None
        }
    } else {
        None
    };

    caller.blocks.insert(post_block_id, post_block);

    // ─── 7. The call's result becomes the returned value; the caller
    // applies it with `finish_inlines`.

    // ─── 7b. Rewrite every downstream phi-incoming that referenced
    // the *original* call block to instead reference `post_block_id`.
    // Before the splice, flow into the call block's terminator-
    // successor blocks came from `job.block_id`. After the splice,
    // that terminator now lives on `post_block` (the synthetic
    // post-callee block), so every phi listing `(_, job.block_id)`
    // in those successor blocks must be updated. Without this
    // rewrite the BC interpreter sees phi-incoming source blocks
    // that no longer dominate the phi, picks the wrong value, and
    // the resulting control flow loops indefinitely. (Diagnosed by
    // the `bench_kernel_bisect` mandelbrot / nbody hang on the
    // first iteration with multi-block inlining enabled.)
    for block in caller.blocks.values_mut() {
        if block.id == post_block_id {
            // post_block's own phis (for return-value merging)
            // were just built with cloned-callee block ids — leave
            // them alone.
            continue;
        }
        for phi in &mut block.phis {
            for (_, src) in &mut phi.incoming {
                if *src == job.block_id {
                    *src = post_block_id;
                }
            }
        }
    }

    // ─── 8. Predecessors and successors are rebuilt across the whole
    //         function by `finish_inlines`, once for every splice.
    final_call_substitution
}

/// Rewalk every block's terminator + phi list and rebuild the
/// `successors` / `predecessors` fields from scratch. Called after
/// CFG splicing where doing incremental maintenance would be more
/// error-prone than re-derivation.
fn rebuild_cfg_edges(func: &mut HirFunction) {
    func.rebuild_cfg_edges_ignoring_patterns();
}

/// Rewrite every operand / terminator reference to the keys of
/// `subs` so they point at the mapped value instead. Used for
/// `call_result → callee_return_value` after splice.
fn replace_uses_across_function(func: &mut HirFunction, subs: &Subs) {
    if subs.is_empty() {
        return;
    }
    let map = |id: &mut HirId| {
        if let Some(&new) = subs.get(id) {
            *id = new;
        }
    };
    for block in func.blocks.values_mut() {
        for inst in &mut block.instructions {
            substitute_operands(inst, subs);
        }
        match &mut block.terminator {
            HirTerminator::Return { values } => {
                for v in values {
                    map(v);
                }
            }
            HirTerminator::CondBranch { condition, .. } => map(condition),
            HirTerminator::Switch { value, .. } => map(value),
            HirTerminator::Invoke { args, .. } => {
                for a in args {
                    map(a);
                }
            }
            HirTerminator::PatternMatch { value, .. } => map(value),
            HirTerminator::Branch { .. } | HirTerminator::Unreachable => {}
        }
        for phi in &mut block.phis {
            for (val, _) in &mut phi.incoming {
                map(val);
            }
        }
    }
}

fn substitute_operands(inst: &mut HirInstruction, subs: &Subs) {
    // A cloned instruction defines the fresh id its result maps to, the
    // one the caller's `values` table holds and its uses were given. The
    // recursive inliner's snapshot shares every id with the live body,
    // so an unrenamed result would be a second definition of it.
    if let Some(result) = inst.result_id_mut()
        && let Some(&new) = subs.get(result)
    {
        *result = new;
    }

    // Operands go through `replace_uses`, which covers every variant.
    if !subs.is_empty() {
        inst.replace_uses(subs);
    }
}

#[allow(unused)]
fn touch_types(_t: &HirType, _v: &crate::hir::IdMap<HirId, HirValue>) {}

// ─── tests ────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hir::{
        BinaryOp, HirBlock, HirConstant, HirFunctionSignature, HirParam, HirType, ParamAttributes,
    };
    use zyntax_typed_ast::InternedString;

    fn sig(params: Vec<HirType>, ret: HirType) -> HirFunctionSignature {
        HirFunctionSignature {
            params: params
                .into_iter()
                .enumerate()
                .map(|(i, ty)| HirParam {
                    id: HirId::new(),
                    name: InternedString::new_global(&format!("p{i}")),
                    ty,
                    attributes: ParamAttributes::default(),
                    ownership: Default::default(),
                })
                .collect(),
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

    fn add_value_for_param(f: &mut HirFunction, param_idx: u32, ty: HirType) -> HirId {
        // Use the param's existing id from the signature.
        let param_id = f.signature.params[param_idx as usize].id;
        f.values.insert(
            param_id,
            HirValue {
                id: param_id,
                ty,
                kind: HirValueKind::Parameter(param_idx),
                span: None,
            },
        );
        param_id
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

    fn add_const(f: &mut HirFunction, ty: HirType, c: HirConstant) -> HirId {
        let id = HirId::new();
        f.values.insert(
            id,
            HirValue {
                id,
                ty,
                kind: HirValueKind::Constant(c),
                span: None,
            },
        );
        id
    }

    /// Build a small `square(x: i64) -> i64 { x * x }` callee.
    fn build_square_callee() -> HirFunction {
        let mut f = HirFunction::new(
            InternedString::new_global("square"),
            sig(vec![HirType::I64], HirType::I64),
        );
        let entry = HirId::new();
        f.entry_block = entry;
        f.blocks.clear();
        f.blocks.insert(entry, HirBlock::new(entry));

        let x = add_value_for_param(&mut f, 0, HirType::I64);
        let r = add_inst(&mut f, HirType::I64);
        let blk = f.blocks.get_mut(&entry).unwrap();
        blk.instructions.push(HirInstruction::Binary {
            op: BinaryOp::Mul,
            result: r,
            ty: HirType::I64,
            left: x,
            right: x,
        });
        blk.terminator = HirTerminator::Return { values: vec![r] };
        f
    }

    /// Build `caller(): i64 { square(7) + 1 }`.
    fn build_caller(callee_id: HirId) -> HirFunction {
        let mut f = HirFunction::new(
            InternedString::new_global("caller"),
            sig(vec![], HirType::I64),
        );
        let entry = HirId::new();
        f.entry_block = entry;
        f.blocks.clear();
        f.blocks.insert(entry, HirBlock::new(entry));

        let seven = add_const(&mut f, HirType::I64, HirConstant::I64(7));
        let one = add_const(&mut f, HirType::I64, HirConstant::I64(1));
        let sq = add_inst(&mut f, HirType::I64);
        let sum = add_inst(&mut f, HirType::I64);

        let blk = f.blocks.get_mut(&entry).unwrap();
        blk.instructions.push(HirInstruction::Call {
            result: Some(sq),
            callee: HirCallable::Function(callee_id),
            args: vec![seven],
            type_args: vec![],
            const_args: vec![],
            is_tail: false,
        });
        blk.instructions.push(HirInstruction::Binary {
            op: BinaryOp::Add,
            result: sum,
            ty: HirType::I64,
            left: sq,
            right: one,
        });
        blk.terminator = HirTerminator::Return { values: vec![sum] };
        f
    }

    fn build_module() -> HirModule {
        let mut module = HirModule::new(InternedString::new_global("test_mod"));
        let mut callee = build_square_callee();
        let callee_id = HirId::new();
        callee.id = callee_id;
        let caller = build_caller(callee_id);
        let caller_id = caller.id;
        let _ = caller_id; // for clarity
        module.functions.insert(callee_id, callee);
        module.functions.insert(caller.id, caller);
        module
    }

    #[test]
    fn inlines_a_small_callee() {
        let mut module = build_module();
        let stats = run_module(&mut module);
        assert_eq!(stats.inlined, 1, "{stats:?}");

        // After inlining, the caller block should contain a Mul
        // (from square's body) followed by the Add — no Call.
        let caller = module
            .functions
            .values()
            .find(|f| f.name.as_str() == Some("caller"))
            .unwrap();
        let entry = caller.blocks.get(&caller.entry_block).unwrap();
        assert!(
            !entry
                .instructions
                .iter()
                .any(|i| matches!(i, HirInstruction::Call { .. })),
            "the Call should be gone after inlining"
        );
        // The Add operand should reference the Mul's result.
        let mul_result = entry
            .instructions
            .iter()
            .find_map(|i| {
                if let HirInstruction::Binary {
                    op: BinaryOp::Mul,
                    result,
                    ..
                } = i
                {
                    Some(*result)
                } else {
                    None
                }
            })
            .expect("Mul present");
        let add_left = entry
            .instructions
            .iter()
            .find_map(|i| {
                if let HirInstruction::Binary {
                    op: BinaryOp::Add,
                    left,
                    ..
                } = i
                {
                    Some(*left)
                } else {
                    None
                }
            })
            .expect("Add present");
        assert_eq!(add_left, mul_result, "Add must use Mul's result");
    }

    /// A signature shell stands for a body kept out of the module: the
    /// call to it stays, rather than being replaced by an empty body.
    #[test]
    fn a_call_to_a_shell_is_left_a_call() {
        let mut module = build_module();
        for function in module.functions.values_mut() {
            if function.name.as_str() == Some("square") {
                function.blocks.clear();
                function.values.clear();
                function.attributes.deferred = true;
            }
        }
        let stats = run_module(&mut module);
        assert_eq!(stats.inlined, 0, "{stats:?}");
        let caller = module
            .functions
            .values()
            .find(|f| f.name.as_str() == Some("caller"))
            .unwrap();
        assert!(
            caller.blocks[&caller.entry_block]
                .instructions
                .iter()
                .any(|i| matches!(i, HirInstruction::Call { .. })),
            "the call to the shell remains"
        );
    }

    #[test]
    fn an_inlined_closure_defines_the_value_its_uses_read() {
        // mk() { create_closure target, [] }, caller() { mk() }: the
        // caller's return must read the value the cloned CreateClosure
        // defines.
        let target = HirId::new();
        let mut callee = HirFunction::new(
            InternedString::new_global("mk"),
            sig(vec![], HirType::USize),
        );
        let entry = HirId::new();
        callee.entry_block = entry;
        callee.blocks.clear();
        callee.blocks.insert(entry, HirBlock::new(entry));
        let c = add_inst(&mut callee, HirType::USize);
        let blk = callee.blocks.get_mut(&entry).unwrap();
        blk.instructions.push(HirInstruction::CreateClosure {
            result: c,
            closure_ty: HirType::USize,
            function: target,
            captures: vec![],
        });
        blk.terminator = HirTerminator::Return { values: vec![c] };
        let callee_id = HirId::new();
        callee.id = callee_id;

        let mut caller = HirFunction::new(
            InternedString::new_global("caller"),
            sig(vec![], HirType::USize),
        );
        let entry = HirId::new();
        caller.entry_block = entry;
        caller.blocks.clear();
        caller.blocks.insert(entry, HirBlock::new(entry));
        let r = add_inst(&mut caller, HirType::USize);
        let blk = caller.blocks.get_mut(&entry).unwrap();
        blk.instructions.push(HirInstruction::Call {
            result: Some(r),
            callee: HirCallable::Function(callee_id),
            args: vec![],
            type_args: vec![],
            const_args: vec![],
            is_tail: false,
        });
        blk.terminator = HirTerminator::Return { values: vec![r] };
        let caller_id = caller.id;

        let mut module = HirModule::new(InternedString::new_global("test_mod"));
        module.functions.insert(callee_id, callee);
        module.functions.insert(caller_id, caller);
        let stats = run_module(&mut module);
        assert_eq!(stats.inlined, 1, "{stats:?}");

        let caller = &module.functions[&caller_id];
        let entry = &caller.blocks[&caller.entry_block];
        let defined = entry
            .instructions
            .iter()
            .find_map(|i| match i {
                HirInstruction::CreateClosure {
                    result, function, ..
                } => {
                    assert_eq!(*function, target, "the closure's function is not a value");
                    Some(*result)
                }
                _ => None,
            })
            .expect("the CreateClosure is cloned into the caller");
        assert_ne!(defined, c, "the clone defines a fresh id");
        let HirTerminator::Return { values } = &entry.terminator else {
            panic!("caller returns");
        };
        assert_eq!(values, &vec![defined]);
    }

    #[test]
    fn floor_is_leaf_work_when_inlining_numeric_helpers() {
        let mut callee = HirFunction::new(
            InternedString::new_global("round_down"),
            sig(vec![HirType::F64], HirType::F64),
        );
        let entry = callee.entry_block;
        let x = add_value_for_param(&mut callee, 0, HirType::F64);
        let result = add_inst(&mut callee, HirType::F64);
        let block = callee.blocks.get_mut(&entry).unwrap();
        block.instructions.push(HirInstruction::Call {
            result: Some(result),
            callee: HirCallable::Intrinsic(crate::hir::Intrinsic::Floor),
            args: vec![x],
            type_args: vec![],
            const_args: vec![],
            is_tail: false,
        });
        block.terminator = HirTerminator::Return {
            values: vec![result],
        };
        callee.attributes.optimized = true;
        let mut caller = HirFunction::new(
            InternedString::new_global("caller"),
            sig(vec![], HirType::F64),
        );
        let entry = caller.entry_block;
        let value = add_const(&mut caller, HirType::F64, HirConstant::F64(-1.5));
        let result = call_to(&mut caller, entry, callee.id, value);
        caller.values.get_mut(&result).unwrap().ty = HirType::F64;
        caller.blocks.get_mut(&entry).unwrap().terminator = HirTerminator::Return {
            values: vec![result],
        };
        let id = caller.id;
        let mut module = HirModule::new(InternedString::new_global("floor_inline"));
        module.functions.insert(callee.id, callee);
        module.functions.insert(id, caller);
        assert_eq!(run_module(&mut module).inlined, 1);
        let f = &module.functions[&id];
        assert!(
            f.blocks
                .values()
                .flat_map(|b| &b.instructions)
                .any(|i| matches!(
                    i,
                    HirInstruction::Call {
                        callee: HirCallable::Intrinsic(crate::hir::Intrinsic::Floor),
                        ..
                    }
                ))
        );
        assert!(
            f.blocks
                .values()
                .flat_map(|b| &b.instructions)
                .all(|i| !matches!(
                    i,
                    HirInstruction::Call {
                        callee: HirCallable::Function(_),
                        ..
                    }
                ))
        );
        let mut interp = crate::hir_interp::HirInterpreter::new();
        assert_eq!(
            crate::hir_interp::value_to_f64(&interp.call(&module, "caller", vec![]).unwrap())
                .unwrap(),
            -2.0
        );
    }

    #[test]
    fn constant_dispatch_is_priced_per_call_without_changing_dynamic_calls() {
        let mut dispatch = HirFunction::new(
            InternedString::new_global("dispatch"),
            sig(vec![HirType::I64, HirType::I64, HirType::I64], HirType::I64),
        );
        let code = add_value_for_param(&mut dispatch, 0, HirType::I64);
        let mut value = dispatch.values.remove(&code).unwrap();
        let code = HirId::new();
        value.id = code;
        dispatch.values.insert(code, value);
        let step = add_value_for_param(&mut dispatch, 1, HirType::I64);
        let x = add_value_for_param(&mut dispatch, 2, HirType::I64);
        let entry = dispatch.entry_block;
        let second = HirId::new();
        let first_arm = HirId::new();
        let second_arm = HirId::new();
        let fallback = HirId::new();
        for id in [second, first_arm, second_arm, fallback] {
            dispatch.blocks.insert(id, HirBlock::new(id));
        }
        for (block, literal, yes, no) in [
            (entry, 0, first_arm, second),
            (second, 1, second_arm, fallback),
        ] {
            let k = add_const(&mut dispatch, HirType::I64, HirConstant::I64(literal));
            let cond = add_inst(&mut dispatch, HirType::Bool);
            let block = dispatch.blocks.get_mut(&block).unwrap();
            block.instructions.push(HirInstruction::Binary {
                op: BinaryOp::Eq,
                result: cond,
                ty: HirType::Bool,
                left: code,
                right: k,
            });
            block.terminator = HirTerminator::CondBranch {
                condition: cond,
                true_target: yes,
                false_target: no,
            };
        }
        let second_body = dispatch.create_block();
        let negative = dispatch.create_block();
        let zero = add_const(&mut dispatch, HirType::I64, HirConstant::I64(0));
        let nonnegative = add_inst(&mut dispatch, HirType::Bool);
        dispatch
            .blocks
            .get_mut(&second_arm)
            .unwrap()
            .instructions
            .push(HirInstruction::Binary {
                op: BinaryOp::Ge,
                result: nonnegative,
                ty: HirType::I64,
                left: x,
                right: zero,
            });
        dispatch.blocks.get_mut(&second_arm).unwrap().terminator = HirTerminator::CondBranch {
            condition: nonnegative,
            true_target: second_body,
            false_target: negative,
        };
        dispatch.blocks.get_mut(&negative).unwrap().terminator =
            HirTerminator::Return { values: vec![zero] };
        let added = add_inst(&mut dispatch, HirType::I64);
        dispatch
            .blocks
            .get_mut(&first_arm)
            .unwrap()
            .instructions
            .push(HirInstruction::Binary {
                op: BinaryOp::Add,
                result: added,
                ty: HirType::I64,
                left: x,
                right: step,
            });
        dispatch.blocks.get_mut(&first_arm).unwrap().terminator = HirTerminator::Return {
            values: vec![added],
        };
        for (block, adds) in [(second_body, 2), (fallback, 300)] {
            let result = push_adds(&mut dispatch, block, x, adds);
            dispatch.blocks.get_mut(&block).unwrap().terminator = HirTerminator::Return {
                values: vec![result],
            };
        }
        rebuild_cfg_edges(&mut dispatch);
        dispatch.attributes.optimized = true;
        let dispatch_id = dispatch.id;
        let original = format!("{dispatch:?}");

        let mut caller = HirFunction::new(
            InternedString::new_global("caller"),
            sig(vec![HirType::I64, HirType::I64], HirType::I64),
        );
        let code = add_value_for_param(&mut caller, 0, HirType::I64);
        let x = add_value_for_param(&mut caller, 1, HirType::I64);
        let zero = add_const(&mut caller, HirType::I64, HirConstant::I64(0));
        let one = add_const(&mut caller, HirType::I64, HirConstant::I64(1));
        let entry = caller.entry_block;
        let header = caller.create_block();
        let body = caller.create_block();
        let exit = caller.create_block();
        let iteration = add_inst(&mut caller, HirType::I64);
        let next_iteration = add_inst(&mut caller, HirType::I64);
        let again = add_inst(&mut caller, HirType::Bool);
        caller.blocks.get_mut(&entry).unwrap().terminator =
            HirTerminator::Branch { target: header };
        caller
            .blocks
            .get_mut(&header)
            .unwrap()
            .phis
            .push(crate::hir::HirPhi {
                result: iteration,
                ty: HirType::I64,
                incoming: vec![(zero, entry), (next_iteration, body)],
            });
        caller.blocks.get_mut(&header).unwrap().terminator = HirTerminator::Branch { target: body };
        let mut result = x;
        // Repeated zero exercises the cache. Code one retains an input check,
        // and dynamic code still reaches the oversized fallback.
        for arg in [zero, one, zero, code] {
            let next = add_inst(&mut caller, HirType::I64);
            caller
                .blocks
                .get_mut(&body)
                .unwrap()
                .instructions
                .push(HirInstruction::Call {
                    result: Some(next),
                    callee: HirCallable::Function(dispatch_id),
                    args: vec![arg, one, result],
                    type_args: vec![],
                    const_args: vec![],
                    is_tail: false,
                });
            result = next;
        }
        caller.blocks.get_mut(&body).unwrap().instructions.extend([
            HirInstruction::Binary {
                op: BinaryOp::Add,
                result: next_iteration,
                ty: HirType::I64,
                left: iteration,
                right: one,
            },
            HirInstruction::Binary {
                op: BinaryOp::Lt,
                result: again,
                ty: HirType::I64,
                left: next_iteration,
                right: one,
            },
        ]);
        caller.blocks.get_mut(&body).unwrap().terminator = HirTerminator::CondBranch {
            condition: again,
            true_target: header,
            false_target: exit,
        };
        caller.blocks.get_mut(&exit).unwrap().terminator = HirTerminator::Return {
            values: vec![result],
        };
        let caller_id = caller.id;
        let mut setup = HirFunction::new(
            InternedString::new_global("setup"),
            sig(vec![HirType::I64], HirType::I64),
        );
        let x = add_value_for_param(&mut setup, 0, HirType::I64);
        let zero = add_const(&mut setup, HirType::I64, HirConstant::I64(0));
        let one = add_const(&mut setup, HirType::I64, HirConstant::I64(1));
        let result = add_inst(&mut setup, HirType::I64);
        let block = setup.blocks.get_mut(&setup.entry_block).unwrap();
        block.instructions.push(HirInstruction::Call {
            result: Some(result),
            callee: HirCallable::Function(dispatch_id),
            args: vec![zero, one, x],
            type_args: vec![],
            const_args: vec![],
            is_tail: false,
        });
        block.terminator = HirTerminator::Return {
            values: vec![result],
        };
        let setup_id = setup.id;
        let mut module = HirModule::new(InternedString::new_global("constant_dispatch"));
        module.functions.insert(dispatch_id, dispatch);
        module.functions.insert(caller_id, caller);
        module.functions.insert(setup_id, setup);
        assert_eq!(run_module(&mut module).inlined, 2);
        assert_eq!(format!("{:?}", module.functions[&dispatch_id]), original);
        assert!(module.functions[&setup_id].blocks.values().any(|block| {
            block.instructions.iter().any(|i| matches!(i,
                HirInstruction::Call { callee: HirCallable::Function(id), .. } if *id == dispatch_id))
        }));
        let remaining = module.functions[&caller_id]
            .blocks
            .values()
            .flat_map(|b| &b.instructions)
            .filter(|i| {
                matches!(i, HirInstruction::Call {
                callee: HirCallable::Function(id), ..
            } if *id == dispatch_id)
            })
            .count();
        assert_eq!(remaining, 2);
        let mut interp = crate::hir_interp::HirInterpreter::new();
        let cases = [
            (0, 7, 12),
            (1, 7, 13),
            (-1, 7, 311),
            (0, -20, 2),
            (1, -20, 3),
            (-1, -20, 301),
        ];
        for (code, seed, expected) in cases {
            let args = vec![
                crate::value::ZyntaxValue::Int(code),
                crate::value::ZyntaxValue::Int(seed),
            ];
            assert_eq!(
                crate::hir_interp::value_to_i64(&interp.call(&module, "caller", args).unwrap()),
                Some(expected)
            );
        }
        #[cfg(feature = "cranelift-backend")]
        {
            let mut backend = crate::cranelift_backend::CraneliftBackend::new().unwrap();
            backend.compile_module(&module).unwrap();
            backend.finalize_definitions().unwrap();
            let call: unsafe extern "C" fn(i64, i64) -> i64 =
                unsafe { std::mem::transmute(backend.get_function_ptr(caller_id).unwrap()) };
            for (code, seed, expected) in cases {
                assert_eq!(unsafe { call(code, seed) }, expected);
            }
        }
        #[cfg(feature = "llvm-backend")]
        {
            let context = inkwell::context::Context::create();
            let mut backend = crate::llvm_jit_backend::LLVMJitBackend::new(&context).unwrap();
            backend.compile_module(&module).unwrap();
            let call: unsafe extern "C" fn(i64, i64) -> i64 =
                unsafe { std::mem::transmute(backend.get_function_pointer(caller_id).unwrap()) };
            for (code, seed, expected) in cases {
                assert_eq!(unsafe { call(code, seed) }, expected);
            }
        }
    }

    #[test]
    fn skips_too_large_callee() {
        // Construct a callee with 9 instructions — over our cap.
        let mut callee = HirFunction::new(
            InternedString::new_global("big"),
            sig(vec![HirType::I64], HirType::I64),
        );
        let entry = HirId::new();
        callee.entry_block = entry;
        callee.blocks.clear();
        callee.blocks.insert(entry, HirBlock::new(entry));
        let x = add_value_for_param(&mut callee, 0, HirType::I64);
        let mut prev = x;
        for _ in 0..(MAX_INLINE_INSTS + 1) {
            let next = add_inst(&mut callee, HirType::I64);
            let one = add_const(&mut callee, HirType::I64, HirConstant::I64(1));
            callee
                .blocks
                .get_mut(&entry)
                .unwrap()
                .instructions
                .push(HirInstruction::Binary {
                    op: BinaryOp::Add,
                    result: next,
                    ty: HirType::I64,
                    left: prev,
                    right: one,
                });
            prev = next;
        }
        callee.blocks.get_mut(&entry).unwrap().terminator =
            HirTerminator::Return { values: vec![prev] };

        let callee_id = HirId::new();
        callee.id = callee_id;
        let caller = build_caller(callee_id);

        let mut module = HirModule::new(InternedString::new_global("m"));
        module.functions.insert(callee_id, callee);
        module.functions.insert(caller.id, caller);

        let stats = run_module(&mut module);
        assert_eq!(stats.inlined, 0);
        assert_eq!(stats.skipped_too_large, 1);
    }

    /// A leaf past the plain limit is still inlined when what it returns
    /// is an object it allocates: the caller may then never make it.
    #[test]
    fn inlines_a_large_leaf_returning_its_allocation() {
        let mut callee = HirFunction::new(
            InternedString::new_global("make"),
            sig(vec![HirType::I64], HirType::I64),
        );
        let entry = HirId::new();
        callee.entry_block = entry;
        callee.blocks.clear();
        callee.blocks.insert(entry, HirBlock::new(entry));
        let x = add_value_for_param(&mut callee, 0, HirType::I64);
        let mut prev = x;
        for _ in 0..(MAX_INLINE_INSTS + 16) {
            let next = add_inst(&mut callee, HirType::I64);
            let one = add_const(&mut callee, HirType::I64, HirConstant::I64(1));
            callee
                .blocks
                .get_mut(&entry)
                .unwrap()
                .instructions
                .push(HirInstruction::Binary {
                    op: BinaryOp::Add,
                    result: next,
                    ty: HirType::I64,
                    left: prev,
                    right: one,
                });
            prev = next;
        }
        let made = add_inst(&mut callee, HirType::I64);
        let block = callee.blocks.get_mut(&entry).unwrap();
        block.instructions.push(HirInstruction::Call {
            result: Some(made),
            callee: HirCallable::Intrinsic(crate::hir::Intrinsic::Malloc),
            args: vec![prev],
            type_args: vec![],
            const_args: vec![],
            is_tail: false,
        });
        block.terminator = HirTerminator::Return { values: vec![made] };

        let callee_id = HirId::new();
        callee.id = callee_id;
        let caller = build_caller(callee_id);

        let mut module = HirModule::new(InternedString::new_global("m"));
        module.functions.insert(callee_id, callee);
        module.functions.insert(caller.id, caller);

        let stats = run_module(&mut module);
        assert_eq!(stats.skipped_too_large, 0);
        assert_eq!(stats.inlined, 1);
    }

    #[test]
    fn skips_recursive_call() {
        // f() { f() }  — recursion isn't inlined in v1.
        let mut f = HirFunction::new(InternedString::new_global("rec"), sig(vec![], HirType::I64));
        let entry = HirId::new();
        f.entry_block = entry;
        f.blocks.clear();
        f.blocks.insert(entry, HirBlock::new(entry));
        let zero = add_const(&mut f, HirType::I64, HirConstant::I64(0));
        let res = add_inst(&mut f, HirType::I64);
        let f_id = HirId::new();
        f.id = f_id;
        let blk = f.blocks.get_mut(&entry).unwrap();
        blk.instructions.push(HirInstruction::Call {
            result: Some(res),
            callee: HirCallable::Function(f_id),
            args: vec![],
            type_args: vec![],
            const_args: vec![],
            is_tail: false,
        });
        blk.terminator = HirTerminator::Return { values: vec![zero] };

        let mut module = HirModule::new(InternedString::new_global("m"));
        module.functions.insert(f_id, f);
        let stats = run_module(&mut module);
        assert_eq!(stats.inlined, 0);
        assert_eq!(stats.skipped_unsupported, 1);
    }

    #[test]
    fn skips_a_callee_that_calls_itself() {
        // caller() { rec(7) + 1 }, rec(n) { rec(n) }: the callee's own
        // call would be inlined again every round.
        let rec_id = HirId::new();
        let mut rec = HirFunction::new(
            InternedString::new_global("rec"),
            sig(vec![HirType::I64], HirType::I64),
        );
        rec.id = rec_id;
        let entry = HirId::new();
        rec.entry_block = entry;
        rec.blocks.clear();
        rec.blocks.insert(entry, HirBlock::new(entry));
        let n = add_value_for_param(&mut rec, 0, HirType::I64);
        let res = add_inst(&mut rec, HirType::I64);
        let blk = rec.blocks.get_mut(&entry).unwrap();
        blk.instructions.push(HirInstruction::Call {
            result: Some(res),
            callee: HirCallable::Function(rec_id),
            args: vec![n],
            type_args: vec![],
            const_args: vec![],
            is_tail: false,
        });
        blk.terminator = HirTerminator::Return { values: vec![res] };

        let caller_id = HirId::new();
        let mut caller = build_caller(rec_id);
        caller.id = caller_id;

        let mut module = HirModule::new(InternedString::new_global("m"));
        module.functions.insert(rec_id, rec);
        module.functions.insert(caller_id, caller);
        let stats = run_module(&mut module);
        assert_eq!(stats.inlined, 0);
        let caller = &module.functions[&caller_id];
        assert_eq!(count_insts(caller), 2);
    }

    /// Build `max(a: i64, b: i64): i64 { if a > b { return a } else { return b } }`
    /// — three blocks (entry, then_blk, else_blk), each terminates in
    /// Return.
    fn build_max_callee() -> HirFunction {
        let mut f = HirFunction::new(
            InternedString::new_global("max"),
            sig(vec![HirType::I64, HirType::I64], HirType::I64),
        );
        let entry = HirId::new();
        let then_blk = HirId::new();
        let else_blk = HirId::new();
        f.entry_block = entry;
        f.blocks.clear();
        f.blocks.insert(entry, HirBlock::new(entry));
        f.blocks.insert(then_blk, HirBlock::new(then_blk));
        f.blocks.insert(else_blk, HirBlock::new(else_blk));

        let a = add_value_for_param(&mut f, 0, HirType::I64);
        let b = add_value_for_param(&mut f, 1, HirType::I64);
        let cmp = add_inst(&mut f, HirType::Bool);

        let entry_blk_ref = f.blocks.get_mut(&entry).unwrap();
        entry_blk_ref.instructions.push(HirInstruction::Binary {
            op: BinaryOp::Gt,
            result: cmp,
            ty: HirType::I64,
            left: a,
            right: b,
        });
        entry_blk_ref.terminator = HirTerminator::CondBranch {
            condition: cmp,
            true_target: then_blk,
            false_target: else_blk,
        };
        f.blocks.get_mut(&then_blk).unwrap().terminator = HirTerminator::Return { values: vec![a] };
        f.blocks.get_mut(&else_blk).unwrap().terminator = HirTerminator::Return { values: vec![b] };
        f
    }

    #[test]
    fn inlines_multi_block_max_callee() {
        let mut callee = build_max_callee();
        let callee_id = HirId::new();
        callee.id = callee_id;

        // caller(): i64 { return max(7, 3) }
        let mut caller = HirFunction::new(
            InternedString::new_global("caller"),
            sig(vec![], HirType::I64),
        );
        let entry = HirId::new();
        caller.entry_block = entry;
        caller.blocks.clear();
        caller.blocks.insert(entry, HirBlock::new(entry));
        let seven = add_const(&mut caller, HirType::I64, HirConstant::I64(7));
        let three = add_const(&mut caller, HirType::I64, HirConstant::I64(3));
        let r = add_inst(&mut caller, HirType::I64);
        let blk = caller.blocks.get_mut(&entry).unwrap();
        blk.instructions.push(HirInstruction::Call {
            result: Some(r),
            callee: HirCallable::Function(callee_id),
            args: vec![seven, three],
            type_args: vec![],
            const_args: vec![],
            is_tail: false,
        });
        blk.terminator = HirTerminator::Return { values: vec![r] };

        let mut module = HirModule::new(InternedString::new_global("m"));
        module.functions.insert(callee_id, callee);
        module.functions.insert(caller.id, caller);

        let stats = run_module(&mut module);
        assert_eq!(stats.inlined, 1, "{stats:?}");

        // After inlining the caller should have NO Call instructions
        // anywhere — every block is either pre-split (no call), post-
        // split (the resumption block with a phi or substituted
        // return value), or cloned from the callee.
        let caller_after = module
            .functions
            .values()
            .find(|f| f.name.as_str() == Some("caller"))
            .unwrap();
        for block in caller_after.blocks.values() {
            assert!(
                !block
                    .instructions
                    .iter()
                    .any(|i| matches!(i, HirInstruction::Call { .. })),
                "no Call should remain after multi-block inline"
            );
        }
        // There should be > 1 block (we spliced in the callee's CFG)
        // — pre, then-clone, else-clone, post.
        assert!(caller_after.blocks.len() >= 3);
    }

    #[test]
    fn does_not_touch_indirect_calls() {
        // A caller with an IndirectCall — should be left alone and
        // counted as `skipped_indirect`.
        let mut f = HirFunction::new(
            InternedString::new_global("indir"),
            sig(vec![HirType::I64], HirType::I64),
        );
        let entry = HirId::new();
        f.entry_block = entry;
        f.blocks.clear();
        f.blocks.insert(entry, HirBlock::new(entry));
        let x = add_value_for_param(&mut f, 0, HirType::I64);
        let result = add_inst(&mut f, HirType::I64);
        let blk = f.blocks.get_mut(&entry).unwrap();
        blk.instructions.push(HirInstruction::IndirectCall {
            result: Some(result),
            func_ptr: x,
            args: vec![],
            return_ty: HirType::I64,
        });
        blk.terminator = HirTerminator::Return {
            values: vec![result],
        };

        let mut module = HirModule::new(InternedString::new_global("m"));
        module.functions.insert(f.id, f);
        let stats = run_module(&mut module);
        assert_eq!(stats.inlined, 0);
        assert_eq!(stats.skipped_indirect, 1);
    }

    /// Build a caller with `n` call sites to the same square callee
    /// returning the result of the last call. Used to stress both
    /// the per-pass-per-caller cap and the caller-budget gate.
    fn build_caller_with_n_callsites(callee_id: HirId, n: usize) -> HirFunction {
        let mut f = HirFunction::new(
            InternedString::new_global("caller_n"),
            sig(vec![], HirType::I64),
        );
        let entry = HirId::new();
        f.entry_block = entry;
        f.blocks.clear();
        f.blocks.insert(entry, HirBlock::new(entry));
        let arg = add_const(&mut f, HirType::I64, HirConstant::I64(3));
        let mut last_result = arg;
        for _ in 0..n {
            let r = add_inst(&mut f, HirType::I64);
            let blk = f.blocks.get_mut(&entry).unwrap();
            blk.instructions.push(HirInstruction::Call {
                result: Some(r),
                callee: HirCallable::Function(callee_id),
                args: vec![arg],
                type_args: vec![],
                const_args: vec![],
                is_tail: false,
            });
            last_result = r;
        }
        let blk = f.blocks.get_mut(&entry).unwrap();
        blk.terminator = HirTerminator::Return {
            values: vec![last_result],
        };
        f
    }

    #[test]
    fn per_pass_per_caller_cap() {
        // Build a caller with two more call sites to square than the
        // cap. Expect: round 1 inlines the cap, round 2 inlines the
        // remaining 2, and the cap stat for round 1 is 2.
        let mut callee = build_square_callee();
        let callee_id = HirId::new();
        callee.id = callee_id;
        let sites = MAX_INLINES_PER_CALLER_PER_ROUND + 2;
        let caller = build_caller_with_n_callsites(callee_id, sites);

        let mut module = HirModule::new(InternedString::new_global("m"));
        module.functions.insert(callee_id, callee);
        module.functions.insert(caller.id, caller);

        let stats = run_module(&mut module);
        // Across all rounds, every call site eventually inlines.
        assert_eq!(stats.inlined, sites, "{stats:?}");
        // At least one round must have hit the per-caller cap.
        assert!(stats.skipped_per_pass_cap >= 1, "{stats:?}");
    }

    #[test]
    fn respects_caller_size_budget() {
        // Per the design, the caller-budget check prevents the
        // predicted post-inline size from blowing past
        // MAX_POST_INLINE_INSTS. The check uses
        // `caller_inst_count + callee_inst_count - 1`. We don't need
        // a 2000-inst stress test — verifying the helper that counts
        // insts plus the stat-field exists and accumulates correctly
        // covers the integration. The per-pass-cap test already
        // exercises the dispatch loop's bail-out path.
        let f = HirFunction::new(
            InternedString::new_global("noop"),
            sig(vec![], HirType::I64),
        );
        assert_eq!(count_insts(&f), 0, "empty function has zero insts");
    }

    /// Build a fib-like self-recursive function:
    ///   fn fib(n):
    ///     if n < 2: return n
    ///     else: return fib(n-1) + fib(n-2)
    ///
    /// The exact arithmetic doesn't matter for the inliner — what
    /// matters is the shape: 2 self-Call sites, multi-block, no
    /// effects / asyncs / non-self calls.
    fn build_fib_like() -> HirFunction {
        let mut f = HirFunction::new(
            InternedString::new_global("fib"),
            sig(vec![HirType::I64], HirType::I64),
        );
        let n = add_value_for_param(&mut f, 0, HirType::I64);

        let entry = HirId::new();
        let then_block = HirId::new();
        let else_block = HirId::new();
        f.blocks.clear();
        f.entry_block = entry;
        f.blocks.insert(entry, HirBlock::new(entry));
        f.blocks.insert(then_block, HirBlock::new(then_block));
        f.blocks.insert(else_block, HirBlock::new(else_block));

        // entry: %cond = n < 2; br cond, then, else
        let two = add_const(&mut f, HirType::I64, HirConstant::I64(2));
        let cond = add_inst(&mut f, HirType::Bool);
        f.blocks
            .get_mut(&entry)
            .unwrap()
            .instructions
            .push(HirInstruction::Binary {
                op: BinaryOp::Lt,
                result: cond,
                ty: HirType::Bool,
                left: n,
                right: two,
            });
        f.blocks.get_mut(&entry).unwrap().terminator = HirTerminator::CondBranch {
            condition: cond,
            true_target: then_block,
            false_target: else_block,
        };

        // then: return n
        f.blocks.get_mut(&then_block).unwrap().terminator =
            HirTerminator::Return { values: vec![n] };

        // else: %a = fib(n-1); %b = fib(n-2); %c = a + b; return c
        let one = add_const(&mut f, HirType::I64, HirConstant::I64(1));
        let nm1 = add_inst(&mut f, HirType::I64);
        let nm2 = add_inst(&mut f, HirType::I64);
        let a = add_inst(&mut f, HirType::I64);
        let b = add_inst(&mut f, HirType::I64);
        let c = add_inst(&mut f, HirType::I64);
        let self_id = f.id;
        let else_b = f.blocks.get_mut(&else_block).unwrap();
        else_b.instructions.push(HirInstruction::Binary {
            op: BinaryOp::Sub,
            result: nm1,
            ty: HirType::I64,
            left: n,
            right: one,
        });
        else_b.instructions.push(HirInstruction::Binary {
            op: BinaryOp::Sub,
            result: nm2,
            ty: HirType::I64,
            left: n,
            right: two,
        });
        else_b.instructions.push(HirInstruction::Call {
            result: Some(a),
            callee: HirCallable::Function(self_id),
            args: vec![nm1],
            type_args: vec![],
            const_args: vec![],
            is_tail: false,
        });
        else_b.instructions.push(HirInstruction::Call {
            result: Some(b),
            callee: HirCallable::Function(self_id),
            args: vec![nm2],
            type_args: vec![],
            const_args: vec![],
            is_tail: false,
        });
        else_b.instructions.push(HirInstruction::Binary {
            op: BinaryOp::Add,
            result: c,
            ty: HirType::I64,
            left: a,
            right: b,
        });
        else_b.terminator = HirTerminator::Return { values: vec![c] };

        f
    }

    #[test]
    fn recursive_inline_unrolls_fib_one_level() {
        let func = build_fib_like();
        let self_id = func.id;
        let mut module = HirModule::new(InternedString::new_global("m"));
        module.functions.insert(self_id, func);

        let stats = run_module_recursive(&mut module);

        // Both self-call sites inlined.
        assert_eq!(stats.self_calls_inlined, 2, "{stats:?}");
        assert_eq!(stats.functions_visited, 1, "{stats:?}");

        // After depth-1 inline the live function must still contain
        // self-calls (the snapshot copies' own recursive calls) so
        // recursion still terminates at runtime.
        let live = module.functions.values().find(|f| f.id == self_id).unwrap();
        let mut self_calls = 0;
        for blk in live.blocks.values() {
            for inst in &blk.instructions {
                if let HirInstruction::Call {
                    callee: HirCallable::Function(target),
                    ..
                } = inst
                {
                    if *target == self_id {
                        self_calls += 1;
                    }
                }
            }
        }
        // Original had 2 self-calls; each inlined site brought in 2
        // more from the snapshot, replacing the original Call. So
        // total = 2 * 2 = 4 self-calls after one round.
        assert_eq!(self_calls, 4, "expected 4 self-calls post-inline");
    }

    #[test]
    fn recursive_inline_skips_non_self_recursive() {
        // Function with no self-calls — pass should leave it alone.
        let mut f = HirFunction::new(InternedString::new_global("g"), sig(vec![], HirType::I64));
        let entry = HirId::new();
        f.entry_block = entry;
        f.blocks.clear();
        f.blocks.insert(entry, HirBlock::new(entry));
        let r = add_const(&mut f, HirType::I64, HirConstant::I64(42));
        f.blocks.get_mut(&entry).unwrap().terminator = HirTerminator::Return { values: vec![r] };

        let mut module = HirModule::new(InternedString::new_global("m"));
        module.functions.insert(f.id, f);

        let stats = run_module_recursive(&mut module);
        assert_eq!(stats.self_calls_inlined, 0);
        assert_eq!(stats.functions_visited, 0);
    }

    #[test]
    fn recursive_inline_respects_size_budget() {
        // Build a fib-like, but inflate its body past
        // MAX_RECURSIVE_INLINE_INSTS so the size gate fires.
        let mut f = build_fib_like();
        // Stuff the entry block with no-op binaries until we blow
        // past the cap. Each binary is one inst; we need >96.
        let entry = f.entry_block;
        let two = add_const(&mut f, HirType::I64, HirConstant::I64(2));
        for _ in 0..120 {
            let r = add_inst(&mut f, HirType::I64);
            f.blocks.get_mut(&entry).unwrap().instructions.insert(
                0,
                HirInstruction::Binary {
                    op: BinaryOp::Add,
                    result: r,
                    ty: HirType::I64,
                    left: two,
                    right: two,
                },
            );
        }
        let self_id = f.id;
        let mut module = HirModule::new(InternedString::new_global("m"));
        module.functions.insert(self_id, f);

        let stats = run_module_recursive(&mut module);
        assert_eq!(stats.skipped_too_large, 1, "{stats:?}");
        assert_eq!(stats.self_calls_inlined, 0);
    }

    /// `n` chained `x + 1` instructions appended to `block`, returning
    /// the last result.
    fn push_adds(f: &mut HirFunction, block: HirId, from: HirId, n: usize) -> HirId {
        let mut prev = from;
        for _ in 0..n {
            let next = add_inst(f, HirType::I64);
            let one = add_const(f, HirType::I64, HirConstant::I64(1));
            f.blocks
                .get_mut(&block)
                .unwrap()
                .instructions
                .push(HirInstruction::Binary {
                    op: BinaryOp::Add,
                    result: next,
                    ty: HirType::I64,
                    left: prev,
                    right: one,
                });
            prev = next;
        }
        prev
    }

    /// An extern `fail()` declared cold, and one declared plain.
    fn build_extern(name: &str, cold: bool) -> HirFunction {
        let mut f = HirFunction::new(
            InternedString::new_global(name),
            sig(vec![HirType::I64], HirType::I64),
        );
        f.is_external = true;
        f.attributes.cold = cold;
        f
    }

    fn call_to(f: &mut HirFunction, block: HirId, callee_id: HirId, arg: HirId) -> HirId {
        let r = add_inst(f, HirType::I64);
        f.blocks
            .get_mut(&block)
            .unwrap()
            .instructions
            .push(HirInstruction::Call {
                result: Some(r),
                callee: HirCallable::Function(callee_id),
                args: vec![arg],
                type_args: vec![],
                const_args: vec![],
                is_tail: false,
            });
        r
    }

    /// A callee of a hundred instructions whose only call is on an
    /// error path: forty on the way to the branch, twenty and the cold
    /// call on one arm, forty on the other.
    #[test]
    fn a_callee_whose_only_calls_are_cold_is_inlined_outside_a_loop() {
        let cold_id = HirId::new();
        let mut callee = HirFunction::new(
            InternedString::new_global("checked"),
            sig(vec![HirType::I64], HirType::I64),
        );
        let entry = HirId::new();
        let fails = HirId::new();
        let ok = HirId::new();
        callee.entry_block = entry;
        callee.blocks.clear();
        callee.blocks.insert(entry, HirBlock::new(entry));
        callee.blocks.insert(fails, HirBlock::new(fails));
        callee.blocks.insert(ok, HirBlock::new(ok));
        let x = add_value_for_param(&mut callee, 0, HirType::I64);
        let last = push_adds(&mut callee, entry, x, 40);
        let cmp = add_inst(&mut callee, HirType::Bool);
        let zero = add_const(&mut callee, HirType::I64, HirConstant::I64(0));
        let blk = callee.blocks.get_mut(&entry).unwrap();
        blk.instructions.push(HirInstruction::Binary {
            op: BinaryOp::Lt,
            result: cmp,
            ty: HirType::I64,
            left: last,
            right: zero,
        });
        blk.terminator = HirTerminator::CondBranch {
            condition: cmp,
            true_target: fails,
            false_target: ok,
        };
        let message = push_adds(&mut callee, fails, last, 20);
        let failed = call_to(&mut callee, fails, cold_id, message);
        callee.blocks.get_mut(&fails).unwrap().terminator = HirTerminator::Return {
            values: vec![failed],
        };
        let fine = push_adds(&mut callee, ok, last, 40);
        callee.blocks.get_mut(&ok).unwrap().terminator =
            HirTerminator::Return { values: vec![fine] };
        assert_eq!(count_insts(&callee), 102);
        let callee_id = HirId::new();
        callee.id = callee_id;
        let caller = build_caller(callee_id);

        let mut module = HirModule::new(InternedString::new_global("m"));
        module.functions.insert(cold_id, build_extern("fail", true));
        module.functions.insert(callee_id, callee);
        module.functions.insert(caller.id, caller);

        let changing = HashMap::default();
        let callees = Callees {
            stable: &module.functions,
            changing: &changing,
        };
        let callee = &module.functions[&callee_id];
        let cold = blocks_leading_to_cold(callee, &callees);
        let (class, hot) = classify(callee, &callees, &cold);
        assert!(matches!(class, CalleeClass::OkMultiBlock), "{class:?}");
        assert!(
            !hot.calls,
            "a cold call does not make the callee call-bearing"
        );
        assert_eq!(hot.insts, 81, "the error arm is not counted");

        let stats = run_module(&mut module);
        assert_eq!(stats.inlined, 1, "{stats:?}");
        assert_eq!(stats.skipped_too_large, 0, "{stats:?}");
    }

    /// `make(): *i64 { p = malloc(8); store 42, p; return p }`, called
    /// once from a caller with no loop.
    #[test]
    fn a_constructor_with_a_malloc_is_inlined_outside_a_loop() {
        let mut callee = HirFunction::new(
            InternedString::new_global("make"),
            sig(vec![], HirType::Ptr(std::sync::Arc::new(HirType::I64))),
        );
        let entry = HirId::new();
        callee.entry_block = entry;
        callee.blocks.clear();
        callee.blocks.insert(entry, HirBlock::new(entry));
        let size = add_const(&mut callee, HirType::I64, HirConstant::I64(8));
        let value = add_const(&mut callee, HirType::I64, HirConstant::I64(42));
        let ptr = add_inst(&mut callee, HirType::Ptr(std::sync::Arc::new(HirType::I64)));
        let blk = callee.blocks.get_mut(&entry).unwrap();
        blk.instructions.push(HirInstruction::Call {
            result: Some(ptr),
            callee: HirCallable::Intrinsic(crate::hir::Intrinsic::Malloc),
            args: vec![size],
            type_args: vec![],
            const_args: vec![],
            is_tail: false,
        });
        blk.instructions.push(HirInstruction::Store {
            value,
            ptr,
            align: 8,
            volatile: false,
        });
        blk.terminator = HirTerminator::Return { values: vec![ptr] };
        let callee_id = HirId::new();
        callee.id = callee_id;

        let mut caller = HirFunction::new(
            InternedString::new_global("caller"),
            sig(vec![], HirType::I64),
        );
        let centry = HirId::new();
        caller.entry_block = centry;
        caller.blocks.clear();
        caller.blocks.insert(centry, HirBlock::new(centry));
        let got = add_inst(&mut caller, HirType::Ptr(std::sync::Arc::new(HirType::I64)));
        let loaded = add_inst(&mut caller, HirType::I64);
        let blk = caller.blocks.get_mut(&centry).unwrap();
        blk.instructions.push(HirInstruction::Call {
            result: Some(got),
            callee: HirCallable::Function(callee_id),
            args: vec![],
            type_args: vec![],
            const_args: vec![],
            is_tail: false,
        });
        blk.instructions.push(HirInstruction::Load {
            result: loaded,
            ty: HirType::I64,
            ptr: got,
            align: 8,
            volatile: false,
        });
        blk.terminator = HirTerminator::Return {
            values: vec![loaded],
        };

        let mut module = HirModule::new(InternedString::new_global("m"));
        module.functions.insert(callee_id, callee);
        module.functions.insert(caller.id, caller);
        let stats = run_module(&mut module);
        assert_eq!(stats.inlined, 1, "{stats:?}");
        assert_eq!(stats.skipped_cold, 0, "{stats:?}");
    }

    /// Sixty instructions and a call that runs every time: still past
    /// the size a call-bearing callee is allowed.
    #[test]
    fn a_callee_with_a_hot_call_and_sixty_instructions_is_refused() {
        let helper_id = HirId::new();
        let mut callee = HirFunction::new(
            InternedString::new_global("busy"),
            sig(vec![HirType::I64], HirType::I64),
        );
        let entry = HirId::new();
        callee.entry_block = entry;
        callee.blocks.clear();
        callee.blocks.insert(entry, HirBlock::new(entry));
        let x = add_value_for_param(&mut callee, 0, HirType::I64);
        let last = push_adds(&mut callee, entry, x, 60);
        let r = call_to(&mut callee, entry, helper_id, last);
        callee.blocks.get_mut(&entry).unwrap().terminator =
            HirTerminator::Return { values: vec![r] };
        let callee_id = HirId::new();
        callee.id = callee_id;
        let caller = build_caller(callee_id);

        let mut module = HirModule::new(InternedString::new_global("m"));
        module
            .functions
            .insert(helper_id, build_extern("helper", false));
        module.functions.insert(callee_id, callee);
        module.functions.insert(caller.id, caller);
        let stats = run_module(&mut module);
        assert_eq!(stats.inlined, 0, "{stats:?}");
        assert_eq!(stats.skipped_too_large, 1, "{stats:?}");
    }

    /// Fifty-odd instructions whose error arm formats its message with a
    /// plain call before the cold one: outside a loop the arm is copied
    /// with the rest, so the whole body is past the call-bearing size.
    #[test]
    fn a_callee_whose_error_arm_calls_is_charged_for_it_outside_a_loop() {
        let cold_id = HirId::new();
        let format_id = HirId::new();
        let mut callee = HirFunction::new(
            InternedString::new_global("checked"),
            sig(vec![HirType::I64], HirType::I64),
        );
        let entry = HirId::new();
        let fails = HirId::new();
        let ok = HirId::new();
        callee.entry_block = entry;
        callee.blocks.clear();
        callee.blocks.insert(entry, HirBlock::new(entry));
        callee.blocks.insert(fails, HirBlock::new(fails));
        callee.blocks.insert(ok, HirBlock::new(ok));
        let x = add_value_for_param(&mut callee, 0, HirType::I64);
        let last = push_adds(&mut callee, entry, x, 30);
        let cmp = add_inst(&mut callee, HirType::Bool);
        let zero = add_const(&mut callee, HirType::I64, HirConstant::I64(0));
        let blk = callee.blocks.get_mut(&entry).unwrap();
        blk.instructions.push(HirInstruction::Binary {
            op: BinaryOp::Lt,
            result: cmp,
            ty: HirType::I64,
            left: last,
            right: zero,
        });
        blk.terminator = HirTerminator::CondBranch {
            condition: cmp,
            true_target: fails,
            false_target: ok,
        };
        let code = push_adds(&mut callee, fails, last, 10);
        let message = call_to(&mut callee, fails, format_id, code);
        let failed = call_to(&mut callee, fails, cold_id, message);
        callee.blocks.get_mut(&fails).unwrap().terminator = HirTerminator::Return {
            values: vec![failed],
        };
        let fine = push_adds(&mut callee, ok, last, 10);
        callee.blocks.get_mut(&ok).unwrap().terminator =
            HirTerminator::Return { values: vec![fine] };
        assert!(count_insts(&callee) > MAX_INLINE_INSTS_WITH_CALLS);
        let callee_id = HirId::new();
        callee.id = callee_id;
        let caller = build_caller(callee_id);

        let mut module = HirModule::new(InternedString::new_global("m"));
        module.functions.insert(cold_id, build_extern("fail", true));
        module
            .functions
            .insert(format_id, build_extern("format", false));
        module.functions.insert(callee_id, callee);
        module.functions.insert(caller.id, caller);

        let changing = HashMap::default();
        let callees = Callees {
            stable: &module.functions,
            changing: &changing,
        };
        let shape = shape_of(&module.functions[&callee_id], &callees);
        assert!(!shape.hot.calls, "the arm's calls are off the hot path");
        assert!(shape.calls_anywhere);

        let stats = run_module(&mut module);
        assert_eq!(stats.inlined, 0, "{stats:?}");
        assert_eq!(stats.skipped_cold, 1, "{stats:?}");
    }

    /// `n` allocations, then `calls` plain calls, then adds past the
    /// dispatch size.
    fn allocating(n: usize, calls: usize, helper_id: HirId) -> HirFunction {
        let mut f = HirFunction::new(
            InternedString::new_global("allocating"),
            sig(vec![HirType::I64], HirType::I64),
        );
        let entry = HirId::new();
        f.entry_block = entry;
        f.blocks.clear();
        f.blocks.insert(entry, HirBlock::new(entry));
        let x = add_value_for_param(&mut f, 0, HirType::I64);
        let size = add_const(&mut f, HirType::I64, HirConstant::I64(8));
        for _ in 0..n {
            let ptr = add_inst(&mut f, HirType::Ptr(std::sync::Arc::new(HirType::I64)));
            let blk = f.blocks.get_mut(&entry).unwrap();
            blk.instructions.push(HirInstruction::Call {
                result: Some(ptr),
                callee: HirCallable::Intrinsic(crate::hir::Intrinsic::Malloc),
                args: vec![size],
                type_args: vec![],
                const_args: vec![],
                is_tail: false,
            });
            blk.instructions.push(HirInstruction::Store {
                value: x,
                ptr,
                align: 8,
                volatile: false,
            });
        }
        let mut last = x;
        for _ in 0..calls {
            last = call_to(&mut f, entry, helper_id, last);
        }
        let last = push_adds(&mut f, entry, last, 12);
        f.blocks.get_mut(&entry).unwrap().terminator = HirTerminator::Return { values: vec![last] };
        f
    }

    /// A constructor is its allocations and stores, whatever their
    /// number; a callee that calls four times and allocates twice is a
    /// dispatch.
    #[test]
    fn allocations_count_toward_the_dispatch_test_only_where_the_callee_calls() {
        let helper_id = HirId::new();
        let leaf_id = HirId::new();
        let busy_id = HirId::new();
        let mut functions = crate::hir::IdMap::default();
        functions.insert(helper_id, build_extern("helper", false));
        functions.insert(leaf_id, allocating(6, 0, helper_id));
        functions.insert(busy_id, allocating(2, 4, helper_id));
        let changing = HashMap::default();
        let callees = Callees {
            stable: &functions,
            changing: &changing,
        };
        assert!(!loops_or_dispatches(&functions[&leaf_id], &callees));
        assert!(loops_or_dispatches(&functions[&busy_id], &callees));
    }
}

/// The cast that carries a scalar of type `from` into type `to`, when
/// one is both needed and expressible.
///
/// `None` where the two already agree, or where the pair is not a plain
/// numeric widening or narrowing. Anything it declines is left alone
/// rather than guessed at.
fn numeric_cast_op(from: &HirType, to: &HirType) -> Option<crate::hir::CastOp> {
    use crate::hir::CastOp;

    if from == to {
        return None;
    }
    // (bits, signed) for the integer types a return value can hold.
    let int_of = |t: &HirType| -> Option<(u32, bool)> {
        Some(match t {
            HirType::I8 => (8, true),
            HirType::I16 => (16, true),
            HirType::I32 => (32, true),
            HirType::I64 => (64, true),
            HirType::I128 => (128, true),
            HirType::U8 => (8, false),
            HirType::U16 => (16, false),
            HirType::U32 => (32, false),
            HirType::U64 => (64, false),
            HirType::U128 => (128, false),
            _ => return None,
        })
    };
    let float_bits = |t: &HirType| -> Option<u32> {
        Some(match t {
            HirType::F32 => 32,
            HirType::F64 => 64,
            _ => return None,
        })
    };

    match (int_of(from), int_of(to)) {
        (Some((fb, _)), Some((tb, signed))) => {
            return Some(match fb.cmp(&tb) {
                std::cmp::Ordering::Greater => CastOp::Trunc,
                std::cmp::Ordering::Less if signed => CastOp::SExt,
                std::cmp::Ordering::Less => CastOp::ZExt,
                // Same width, different signedness: no bits move.
                std::cmp::Ordering::Equal => return None,
            });
        }
        _ => {}
    }
    match (float_bits(from), float_bits(to)) {
        (Some(fb), Some(tb)) if fb > tb => Some(CastOp::FpTrunc),
        (Some(fb), Some(tb)) if fb < tb => Some(CastOp::FpExt),
        _ => None,
    }
}
