//! Pending-error checks the error flag's state has already decided.
//!
//! A language that reports errors through a sticky global (see
//! `HirGlobal::error_flag`) tests it after every fallible call. The flag
//! is null at every function entry, only stores and calls change it (a
//! store of a value that is never null, `sign_fold::non_zero`, sets it),
//! and a callee's attributes say what a call does to it: `sets_error_flag`
//! leaves it set, `nothrow` leaves a null flag null, and a body that
//! stores nothing to it and calls only such bodies leaves it as found.
//! Those body summaries are read once per module ([`summaries`]) and
//! reused across rounds and compiles: they describe what a call does,
//! which no semantics-preserving pass changes.
//!
//! A forward dataflow over {Clear, Set, Unknown} gives each block its
//! entry state, a branch on the flag refining its two edges. Two
//! rewrites follow:
//!
//! - thread: a predecessor that reaches a check block with the flag Set
//!   jumps straight to the check's raising arm, when the check block does
//!   nothing else that the arm or anything after it needs;
//! - fold: a compare of the flag against null, where the state is Clear
//!   or Set, becomes a constant, and `const_fold` removes the branch.
//!
//! After an inlined callee whose only raising path is a cold call to a
//! raiser, the raiser's arm threads to the exit and the normal path's
//! check folds, so the load and branch leave the hot path.

mod rollback;

use crate::analysis::DominatorTree;
use crate::hir::{
    BinaryOp, HirCallable, HirConstant, HirFunction, HirId, HirInstruction, HirModule,
    HirTerminator, HirType, HirValueKind, Intrinsic,
};
use crate::hir::{IdHashMap as HashMap, IdHashSet as HashSet};
use rollback::EdgeBackup;

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct ErrorFlagStats {
    /// Compares of the flag made constant.
    pub folded: usize,
    /// Edges sent past a check block to its raising arm.
    pub threaded: usize,
}

/// What the flag holds at a point.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum State {
    /// No path reaches the point.
    Unreached,
    Clear,
    Set,
    Unknown,
}

impl State {
    fn join(self, other: State) -> State {
        match (self, other) {
            (State::Unreached, s) | (s, State::Unreached) => s,
            (a, b) if a == b => a,
            _ => State::Unknown,
        }
    }

    /// The state on an edge that runs only when the flag is `known`.
    fn refine(self, known: State) -> State {
        match self {
            State::Unknown => known,
            s if s == known => s,
            _ => State::Unreached,
        }
    }
}

/// What executing an instruction does to the flag.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Effect {
    /// Leaves it as found.
    Keeps,
    /// Leaves a null flag null; says nothing of a set one.
    KeepsClear,
    /// Leaves it set.
    Sets,
    Unknown,
}

impl Effect {
    fn apply(self, s: State) -> State {
        match (self, s) {
            (_, State::Unreached) => State::Unreached,
            (Effect::Keeps, s) => s,
            (Effect::KeepsClear, State::Clear) => State::Clear,
            (Effect::Sets, _) => State::Set,
            _ => State::Unknown,
        }
    }
}

/// What calling each function of a module does to the error flag.
#[derive(Debug, Default)]
pub struct Summaries(HashMap<HirId, Effect>);

/// The module's error flag, unless it names none or the pass is off.
fn flag_of(module: &HirModule) -> Option<HirId> {
    // `ZYNTAX_DISABLE_ERROR_FLAG=1` keeps every error-flag check as
    // lowered; safe to run with.
    if std::env::var_os("ZYNTAX_DISABLE_ERROR_FLAG").is_some() {
        return None;
    }
    module
        .globals
        .iter()
        .find(|(_, g)| g.error_flag)
        .map(|(id, _)| *id)
}

/// Every function's effect on the flag, each body read once. A body
/// that keeps the flag by itself stops keeping it when a callee does
/// not, which a worklist carries back along the call edges.
pub fn summaries(module: &HirModule) -> Summaries {
    let Some(flag) = flag_of(module) else {
        return Summaries::default();
    };
    summaries_for(module, flag)
}

/// Record on each function of `module` whose calls leave the error flag
/// as they found it that they do (`keeps_error_flag`), and on each that
/// leaves it set that it does (`sets_error_flag`), for a module that
/// links the bodies later and holds some of them as shells. `flag` names
/// the flag's global; when `module` defines none, no body stores to it.
pub fn record_keeps(module: &mut HirModule, flag: &str) {
    let id = module
        .globals
        .iter()
        .find(|(_, g)| g.name.as_str() == Some(flag))
        .map(|(id, _)| *id)
        .unwrap_or_else(HirId::new);
    let summaries = summaries_for(module, id);
    for (id, f) in module.functions.iter_mut() {
        let effect = summaries.0.get(id);
        f.attributes.keeps_error_flag = effect == Some(&Effect::Keeps);
        f.attributes.sets_error_flag |= effect == Some(&Effect::Sets);
    }
}

fn summaries_for(module: &HirModule, flag: HirId) -> Summaries {
    let demoted = |f: &HirFunction| {
        if f.attributes.nothrow {
            Effect::KeepsClear
        } else {
            Effect::Unknown
        }
    };
    let mut effects: HashMap<HirId, Effect> =
        HashMap::with_capacity_and_hasher(module.functions.len(), Default::default());
    let mut callers: HashMap<HirId, Vec<HirId>> = HashMap::default();
    let mut work: Vec<HirId> = Vec::new();
    for (&id, f) in &module.functions {
        let e = if f.attributes.sets_error_flag {
            Effect::Sets
        } else if f.blocks.is_empty() && !f.is_external {
            // An encoded body has no instructions here to summarise: what
            // was found of it when its module was built stands.
            if f.attributes.keeps_error_flag {
                Effect::Keeps
            } else {
                demoted(f)
            }
        } else if f.is_external {
            // A foreign `nothrow` body reaches no hook, so it has no way
            // to the flag.
            if f.attributes.nothrow {
                Effect::Keeps
            } else {
                Effect::Unknown
            }
        } else if body_keeps_locally(f, flag, |callee| {
            callers.entry(callee).or_default().push(id)
        }) {
            Effect::Keeps
        } else {
            demoted(f)
        };
        if e != Effect::Keeps {
            work.push(id);
        }
        effects.insert(id, e);
    }
    // A callee the module does not define keeps nothing.
    for (callee, list) in &callers {
        if !effects.contains_key(callee) {
            for c in list {
                if effects.get(c) == Some(&Effect::Keeps) {
                    effects.insert(*c, demoted(&module.functions[c]));
                    work.push(*c);
                }
            }
        }
    }
    while let Some(id) = work.pop() {
        let Some(list) = callers.get(&id) else {
            continue;
        };
        for c in list {
            if effects.get(c) == Some(&Effect::Keeps) {
                effects.insert(*c, demoted(&module.functions[c]));
                work.push(*c);
            }
        }
    }
    infer_sets(module, flag, &mut effects);
    Summaries(effects)
}

/// Bodies this small are read for the flag they leave set.
const MAX_RAISER_BLOCKS: usize = 32;

/// Mark the functions whose every return leaves the flag set: a body
/// that ends in a call to a raiser, as a helper reporting one fixed
/// error does. A caller's check after such a call is then decided.
fn infer_sets(module: &HirModule, flag: HirId, effects: &mut HashMap<HirId, Effect>) {
    let nonnull = crate::sign_fold::nonnull_callees(module);
    for _ in 0..MAX_RAISER_ROUNDS {
        let mut grew = false;
        for (&id, f) in &module.functions {
            if f.is_external
                || f.blocks.is_empty()
                || f.blocks.len() > MAX_RAISER_BLOCKS
                || matches!(effects.get(&id), Some(Effect::Keeps | Effect::Sets))
            {
                continue;
            }
            if leaves_set(f, flag, effects, &nonnull) {
                effects.insert(id, Effect::Sets);
                grew = true;
            }
        }
        if !grew {
            break;
        }
    }
}

/// Most passes over the module looking for raisers: a helper that calls
/// one is found the pass after it.
const MAX_RAISER_ROUNDS: usize = 4;

/// Whether `f` keeps the flag provided every function it calls does,
/// naming each such callee to `callee`.
fn body_keeps_locally(f: &HirFunction, flag: HirId, mut callee: impl FnMut(HirId)) -> bool {
    let ptrs = flag_pointers(f, flag);
    if !ptrs.is_empty() && address_escapes(f, &ptrs) {
        return false;
    }
    let none = HashMap::default();
    let mut keeps = true;
    for b in f.blocks.values() {
        if matches!(b.terminator, HirTerminator::Invoke { .. }) {
            return false;
        }
        for inst in &b.instructions {
            match inst {
                HirInstruction::Store { ptr, .. } if ptrs.contains(ptr) => return false,
                HirInstruction::Call {
                    callee: HirCallable::Function(id),
                    ..
                } => callee(*id),
                _ => keeps &= effect_of(inst, &none) == Effect::Keeps,
            }
        }
    }
    keeps
}

/// Fold and thread the flag checks of the functions still to optimise,
/// calls read through `summaries` (built by [`summaries`] on this module
/// or one it was copied from).
pub fn run_module(module: &mut HirModule, summaries: &Summaries) -> ErrorFlagStats {
    let mut total = ErrorFlagStats::default();
    let Some(flag) = flag_of(module) else {
        return total;
    };
    // Only bodies that name the flag have a check to decide.
    let candidates: HashSet<HirId> = module
        .functions
        .iter()
        .filter(|(_, f)| {
            !f.attributes.optimized
                && !f.is_external
                && f.values
                    .values()
                    .any(|v| matches!(v.kind, HirValueKind::Global(g) if g == flag))
        })
        .map(|(id, _)| *id)
        .collect();
    if candidates.is_empty() {
        return total;
    }
    let effects = call_effects(module, flag, &candidates, summaries);
    let nonnull = crate::sign_fold::nonnull_callees(module);
    for func in module.functions_to_optimize() {
        if !candidates.contains(&func.id) {
            continue;
        }
        let s = run(func, flag, &effects, &nonnull);
        total.folded += s.folded;
        total.threaded += s.threaded;
    }
    total
}

/// What calling each function `bodies` call does to the flag: its
/// summary, or for a function added since the summaries were read, what
/// its attributes or its body say.
fn call_effects(
    module: &HirModule,
    flag: HirId,
    bodies: &HashSet<HirId>,
    summaries: &Summaries,
) -> HashMap<HirId, Effect> {
    let mut effects = HashMap::default();
    let mut nonnull: Option<HashSet<HirId>> = None;
    for id in bodies {
        for b in module.functions[id].blocks.values() {
            for inst in &b.instructions {
                if let HirInstruction::Call {
                    callee: HirCallable::Function(c),
                    ..
                } = inst
                {
                    effects.entry(*c).or_insert_with(|| {
                        if let Some(e) = summaries.0.get(c) {
                            return *e;
                        }
                        let Some(f) = module.functions.get(c) else {
                            return Effect::Unknown;
                        };
                        if f.attributes.sets_error_flag {
                            Effect::Sets
                        } else if f.attributes.keeps_error_flag {
                            Effect::Keeps
                        } else if f.attributes.nothrow && f.is_external {
                            Effect::Keeps
                        } else if !f.blocks.is_empty() && !f.is_external {
                            let nonnull = nonnull
                                .get_or_insert_with(|| crate::sign_fold::nonnull_callees(module));
                            read_body(module, flag, *c, summaries, nonnull, BODY_DEPTH)
                        } else if f.attributes.nothrow {
                            Effect::KeepsClear
                        } else {
                            Effect::Unknown
                        }
                    });
                }
            }
        }
    }
    effects
}

/// Calls deep a body is followed into the bodies it calls.
const BODY_DEPTH: usize = 3;

/// What the bodies read so far do to the flag, by function: a body's
/// effect does not change with the passes, so what was found once
/// stands for the process.
static READ_BODIES: std::sync::LazyLock<std::sync::Mutex<HashMap<HirId, Effect>>> =
    std::sync::LazyLock::new(|| std::sync::Mutex::new(HashMap::default()));

/// What calling `id`, a function with a body the summaries do not
/// cover, does to the flag, read from the body and, `depth` calls down,
/// from the bodies it calls.
fn read_body(
    module: &HirModule,
    flag: HirId,
    id: HirId,
    summaries: &Summaries,
    nonnull: &HashSet<HirId>,
    depth: usize,
) -> Effect {
    read_body_found(module, flag, id, summaries, nonnull, depth).0
}

/// [`read_body`], and whether the finding rests on everything it calls
/// being known, so that reading again would find the same.
fn read_body_found(
    module: &HirModule,
    flag: HirId,
    id: HirId,
    summaries: &Summaries,
    nonnull: &HashSet<HirId>,
    depth: usize,
) -> (Effect, bool) {
    if let Some(e) = summaries.0.get(&id) {
        return (*e, true);
    }
    if let Some(e) = READ_BODIES.lock().ok().and_then(|m| m.get(&id).copied()) {
        return (e, true);
    }
    let Some(f) = module.functions.get(&id) else {
        return (Effect::Unknown, false);
    };
    let demoted = if f.attributes.nothrow {
        Effect::KeepsClear
    } else {
        Effect::Unknown
    };
    if f.attributes.sets_error_flag {
        return (Effect::Sets, true);
    }
    if f.attributes.keeps_error_flag {
        return (Effect::Keeps, true);
    }
    if f.is_external || f.blocks.is_empty() {
        let e = if f.is_external && f.attributes.nothrow {
            Effect::Keeps
        } else {
            demoted
        };
        return (e, true);
    }
    if f.blocks.len() > MAX_RAISER_BLOCKS {
        return (demoted, true);
    }
    if depth == 0 {
        return (demoted, false);
    }
    let mut effects: HashMap<HirId, Effect> = HashMap::default();
    let mut complete = true;
    for b in f.blocks.values() {
        for inst in &b.instructions {
            if let HirInstruction::Call {
                callee: HirCallable::Function(c),
                ..
            } = inst
                && !effects.contains_key(c)
            {
                let (e, known) = read_body_found(module, flag, *c, summaries, nonnull, depth - 1);
                complete &= known;
                effects.insert(*c, e);
            }
        }
    }
    let ptrs = flag_pointers(f, flag);
    let keeps = (ptrs.is_empty() || !address_escapes(f, &ptrs))
        && f.blocks.values().all(|b| {
            !matches!(b.terminator, HirTerminator::Invoke { .. })
                && b.instructions.iter().all(|inst| {
                    !matches!(inst, HirInstruction::Store { ptr, .. } if ptrs.contains(ptr))
                        && effect_of(inst, &effects) == Effect::Keeps
                })
        });
    let found = if keeps {
        Effect::Keeps
    } else if leaves_set(f, flag, &effects, nonnull) {
        Effect::Sets
    } else {
        demoted
    };
    // A finding that rests on all its callees is the same every time it
    // is read.
    if complete && let Ok(mut m) = READ_BODIES.lock() {
        m.insert(id, found);
    }
    (found, complete)
}

/// Whether every return of `f` leaves the flag set, whatever it held at
/// entry.
fn leaves_set(
    f: &HirFunction,
    flag: HirId,
    effects: &HashMap<HirId, Effect>,
    nonnull: &HashSet<HirId>,
) -> bool {
    let ptrs = flag_pointers(f, flag);
    let raises = f.blocks.values().any(|b| {
        b.instructions.iter().any(|inst| match inst {
            HirInstruction::Call {
                callee: HirCallable::Function(c),
                ..
            } => effects.get(c) == Some(&Effect::Sets),
            HirInstruction::Store { ptr, .. } => ptrs.contains(ptr),
            _ => false,
        })
    });
    if !raises {
        return false;
    }
    let mut g = f.clone();
    g.rebuild_cfg_edges();
    Flow::new(&g, flag, effects, nonnull)
        .solve_from(&g, State::Unknown)
        .exit
        == State::Set
}

/// The effect of an instruction other than a store to the flag.
fn effect_of(inst: &HirInstruction, effects: &HashMap<HirId, Effect>) -> Effect {
    use HirInstruction as I;
    match inst {
        I::Call { callee, .. } => match callee {
            HirCallable::Function(id) => effects.get(id).copied().unwrap_or(Effect::Unknown),
            // A suspension or a destructor runs code this body cannot see.
            HirCallable::Intrinsic(Intrinsic::Yield | Intrinsic::Await | Intrinsic::Drop) => {
                Effect::Unknown
            }
            // The body gone to leaves its own mark for the caller.
            HirCallable::Intrinsic(Intrinsic::IntExit) => Effect::Sets,
            HirCallable::Intrinsic(_) => Effect::Keeps,
            HirCallable::Symbol(name) if is_leaf_symbol(name) => Effect::Keeps,
            _ => Effect::Unknown,
        },
        // The flag's address is never taken (checked per function), so
        // no store or read through another pointer reaches it.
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
        | I::Atomic { .. }
        | I::Fence { .. }
        | I::CreateUnion { .. }
        | I::GetUnionDiscriminant { .. }
        | I::ExtractUnionValue { .. }
        | I::CreateTraitObject { .. }
        | I::UpcastTraitObject { .. }
        | I::CreateClosure { .. }
        | I::CreateRef { .. }
        | I::Deref { .. }
        | I::Move { .. }
        | I::Copy { .. }
        | I::BeginLifetime { .. }
        | I::EndLifetime { .. }
        | I::LifetimeConstraint { .. }
        | I::VectorSplat { .. }
        | I::VectorExtractLane { .. }
        | I::VectorInsertLane { .. }
        | I::VectorHorizontalReduce { .. }
        | I::VectorLoad { .. }
        | I::VectorStore { .. }
        | I::VectorUnaryOp { .. }
        | I::VectorMinMax { .. }
        | I::VectorDot { .. } => Effect::Keeps,
        _ => Effect::Unknown,
    }
}

/// Whether a runtime symbol is one of the string and box-making
/// functions, which run no compiled code and so cannot reach the flag.
fn is_leaf_symbol(name: &str) -> bool {
    name.starts_with("$IO$string_")
        || name.starts_with("$String$")
        || matches!(
            name,
            "zyntax_box_i32"
                | "zyntax_box_i64"
                | "zyntax_box_f32"
                | "zyntax_box_f64"
                | "zyntax_box_bool"
                | "zyntax_box_str"
                | "zyntax_box_ptr"
                | "zyntax_box_opaque"
        )
}

/// The values naming the flag's address.
fn flag_pointers(f: &HirFunction, flag: HirId) -> HashSet<HirId> {
    f.values
        .iter()
        .filter(|(_, v)| matches!(v.kind, HirValueKind::Global(g) if g == flag))
        .map(|(id, _)| *id)
        .collect()
}

/// Whether the flag's address is used other than to load or store it.
fn address_escapes(f: &HirFunction, ptrs: &HashSet<HirId>) -> bool {
    f.blocks.values().any(|b| {
        b.phis
            .iter()
            .any(|p| p.incoming.iter().any(|(v, _)| ptrs.contains(v)))
            || {
                let mut escapes = false;
                b.terminator
                    .for_each_operand(|id| escapes |= ptrs.contains(&id));
                escapes
            }
            || b.instructions.iter().any(|inst| match inst {
                HirInstruction::Load { .. } => false,
                HirInstruction::Store { value, .. } => ptrs.contains(value),
                _ => {
                    let mut escapes = false;
                    inst.for_each_operand(|id| escapes |= ptrs.contains(&id));
                    escapes
                }
            })
    })
}

fn is_null(f: &HirFunction, id: HirId) -> bool {
    matches!(
        f.values.get(&id).map(|v| &v.kind),
        Some(HirValueKind::Constant(
            HirConstant::Null(_)
                | HirConstant::I64(0)
                | HirConstant::U64(0)
                | HirConstant::USize(0)
                | HirConstant::ISize(0)
                | HirConstant::I32(0)
                | HirConstant::U32(0)
        ))
    )
}

/// Whether `inst` runs code its function cannot name: a call through a
/// pointer, a suspension.
pub(crate) fn runs_handed(inst: &HirInstruction) -> bool {
    let HirInstruction::Call { callee, .. } = inst else {
        return effect_of(inst, &HashMap::default()) == Effect::Unknown;
    };
    matches!(
        callee,
        HirCallable::Indirect(_) | HirCallable::Intrinsic(Intrinsic::Yield | Intrinsic::Await)
    )
}

/// The name `inst` calls a function outside the module by.
pub(crate) fn runs_named(inst: &HirInstruction) -> Option<&str> {
    match inst {
        HirInstruction::Call {
            callee: HirCallable::Symbol(name),
            ..
        } if !is_leaf_symbol(name) => Some(name),
        _ => None,
    }
}

/// The branches of `f` on whether the flag is set: the block, where it goes
/// when it is, and where when it is not.
pub(crate) fn checks(f: &HirFunction, flag: HirId) -> Vec<(HirId, HirId, HirId)> {
    let (effects, nonnull) = (HashMap::default(), HashSet::default());
    let flow = Flow::new(f, flag, &effects, &nonnull);
    f.blocks
        .iter()
        .filter_map(|(&from, block)| match block.terminator {
            HirTerminator::CondBranch {
                condition,
                true_target,
                false_target,
            } if true_target != false_target => {
                let &(_, is_eq) = flow.compares.get(&condition)?;
                Some(if is_eq {
                    (from, false_target, true_target)
                } else {
                    (from, true_target, false_target)
                })
            }
            _ => None,
        })
        .collect()
}

/// One function's view of the flag.
struct Flow<'a> {
    ptrs: HashSet<HirId>,
    effects: &'a HashMap<HirId, Effect>,
    /// Flag loads.
    loads: HashSet<HirId>,
    /// Compare result -> (the flag load it tests, whether it is `eq`).
    compares: HashMap<HirId, (HirId, bool)>,
    /// Functions whose calls never return null.
    nonnull_returns: &'a HashSet<HirId>,
}

/// The dataflow's answer.
struct Solution {
    /// State on each edge.
    edges: HashMap<(HirId, HirId), State>,
    /// State at each flag load.
    at_load: HashMap<HirId, State>,
    /// State where the function returns, joined over its returns.
    exit: State,
}

impl Flow<'_> {
    fn new<'a>(
        f: &HirFunction,
        flag: HirId,
        effects: &'a HashMap<HirId, Effect>,
        nonnull_returns: &'a HashSet<HirId>,
    ) -> Flow<'a> {
        let ptrs = flag_pointers(f, flag);
        let mut loads = HashSet::default();
        for b in f.blocks.values() {
            for inst in &b.instructions {
                if let HirInstruction::Load { result, ptr, .. } = inst
                    && ptrs.contains(ptr)
                {
                    loads.insert(*result);
                }
            }
        }
        let mut compares = HashMap::default();
        for b in f.blocks.values() {
            for inst in &b.instructions {
                if let HirInstruction::Binary {
                    op: op @ (BinaryOp::Eq | BinaryOp::Ne),
                    result,
                    left,
                    right,
                    ..
                } = inst
                {
                    let load = if loads.contains(left) && is_null(f, *right) {
                        *left
                    } else if loads.contains(right) && is_null(f, *left) {
                        *right
                    } else {
                        continue;
                    };
                    compares.insert(*result, (load, *op == BinaryOp::Eq));
                }
            }
        }
        Flow {
            ptrs,
            effects,
            loads,
            compares,
            nonnull_returns,
        }
    }

    /// The flag stores, as (block, index), of a value that is never null
    /// (`sign_fold::non_zero`), which therefore set the flag.
    fn nonnull_stores(&self, f: &HirFunction) -> HashSet<(HirId, usize)> {
        let mut stores = Vec::new();
        for (&b, block) in &f.blocks {
            for (i, inst) in block.instructions.iter().enumerate() {
                if let HirInstruction::Store { ptr, value, .. } = inst
                    && self.ptrs.contains(ptr)
                    && !is_null(f, *value)
                {
                    stores.push((b, i, *value));
                }
            }
        }
        if stores.is_empty() {
            return HashSet::default();
        }
        let nonzero = crate::sign_fold::non_zero(f, self.nonnull_returns);
        stores
            .into_iter()
            .filter(|(_, _, value)| nonzero.contains(value))
            .map(|(b, i, _)| (b, i))
            .collect()
    }

    /// Run `block` from `state`: the state at its end, and the flag load
    /// that nothing after it in the block could have changed.
    fn transfer(
        &self,
        f: &HirFunction,
        block: HirId,
        mut state: State,
        nonnull: &HashSet<(HirId, usize)>,
        mut at_load: Option<&mut HashMap<HirId, State>>,
    ) -> (State, Option<HirId>) {
        let mut last_load = None;
        for (i, inst) in f.blocks[&block].instructions.iter().enumerate() {
            match inst {
                HirInstruction::Load { result, .. } if self.loads.contains(result) => {
                    if let Some(at) = at_load.as_deref_mut() {
                        at.insert(*result, state);
                    }
                    last_load = Some(*result);
                }
                HirInstruction::Store { ptr, value, .. } if self.ptrs.contains(ptr) => {
                    state = if state == State::Unreached {
                        state
                    } else if is_null(f, *value) {
                        State::Clear
                    } else if nonnull.contains(&(block, i)) {
                        State::Set
                    } else {
                        State::Unknown
                    };
                    last_load = None;
                }
                _ => {
                    let e = effect_of(inst, self.effects);
                    if e != Effect::Keeps {
                        state = e.apply(state);
                        last_load = None;
                    }
                }
            }
        }
        (state, last_load)
    }

    fn solve(&self, f: &HirFunction) -> Solution {
        self.solve_from(f, State::Clear)
    }

    /// The solution for a function entered with the flag in `start`.
    fn solve_from(&self, f: &HirFunction, start: State) -> Solution {
        let nonnull = self.nonnull_stores(f);
        let mut entry: HashMap<HirId, State> = HashMap::default();
        let mut edges: HashMap<(HirId, HirId), State> = HashMap::default();
        let rpo = &reverse_postorder(f);
        let mut changed = true;
        while changed {
            changed = false;
            for &b in rpo {
                let mut s = if b == f.entry_block {
                    start
                } else {
                    State::Unreached
                };
                for p in &f.blocks[&b].predecessors {
                    s = s.join(edges.get(&(*p, b)).copied().unwrap_or(State::Unreached));
                }
                entry.insert(b, s);
                let (out, last_load) = self.transfer(f, b, s, &nonnull, None);
                for (to, state) in self.out_edges(f, b, out, last_load) {
                    let old = edges.get(&(b, to)).copied().unwrap_or(State::Unreached);
                    let new = old.join(state);
                    if new != old {
                        edges.insert((b, to), new);
                        changed = true;
                    }
                }
            }
        }
        let mut at_load = HashMap::default();
        let mut exit = State::Unreached;
        for &b in rpo {
            let (out, _) = self.transfer(f, b, entry[&b], &nonnull, Some(&mut at_load));
            if matches!(f.blocks[&b].terminator, HirTerminator::Return { .. }) {
                exit = exit.join(out);
            }
        }
        Solution {
            edges,
            at_load,
            exit,
        }
    }

    /// The state along each edge out of `block`, given its end state.
    fn out_edges(
        &self,
        f: &HirFunction,
        block: HirId,
        out: State,
        last_load: Option<HirId>,
    ) -> Vec<(HirId, State)> {
        let term = &f.blocks[&block].terminator;
        if let HirTerminator::CondBranch {
            condition,
            true_target,
            false_target,
        } = term
            && true_target != false_target
            && let Some(&(load, is_eq)) = self.compares.get(condition)
            && last_load == Some(load)
        {
            let (on_true, on_false) = if is_eq {
                (State::Clear, State::Set)
            } else {
                (State::Set, State::Clear)
            };
            return vec![
                (*true_target, out.refine(on_true)),
                (*false_target, out.refine(on_false)),
            ];
        }
        let out = if matches!(term, HirTerminator::Invoke { .. }) {
            Effect::Unknown.apply(out)
        } else {
            out
        };
        term.targets().into_iter().map(|t| (t, out)).collect()
    }
}

fn run(
    func: &mut HirFunction,
    flag: HirId,
    effects: &HashMap<HirId, Effect>,
    nonnull_returns: &HashSet<HirId>,
) -> ErrorFlagStats {
    let mut stats = ErrorFlagStats::default();
    // Entered with the flag set on purpose: nothing holds at its entry.
    if func.is_external || func.attributes.queries_error_flag {
        return stats;
    }
    let ptrs = flag_pointers(func, flag);
    if ptrs.is_empty() || address_escapes(func, &ptrs) {
        return stats;
    }
    let flow = Flow::new(func, flag, effects, nonnull_returns);
    if flow.compares.is_empty() {
        return stats;
    }
    func.rebuild_cfg_edges();
    let mut sol = flow.solve(func);
    // A raising arm usually reaches its check through the blocks that
    // merge the value it would have produced; it skips them first, so
    // the thread below sees it at the check.
    for _ in 0..MAX_MERGE_BYPASSES {
        if bypass_merges(func, &flow, &sol) == 0 {
            break;
        }
        func.rebuild_cfg_edges();
        sol = flow.solve(func);
    }
    stats.threaded = thread(func, &flow, &sol);
    if stats.threaded > 0 {
        func.rebuild_cfg_edges();
        sol = flow.solve(func);
    }
    stats.folded = fold(func, &flow, &sol);
    stats
}

/// Blocks reachable from the entry, each before its successors except
/// along back edges.
fn reverse_postorder(f: &HirFunction) -> Vec<HirId> {
    let mut seen: HashSet<HirId> = HashSet::default();
    let mut post: Vec<HirId> = Vec::new();
    let mut stack: Vec<(HirId, usize)> = vec![(f.entry_block, 0)];
    seen.insert(f.entry_block);
    while let Some((b, i)) = stack.pop() {
        let succs = f.blocks.get(&b).map_or(&[][..], |bb| &bb.successors[..]);
        if let Some(&next) = succs.get(i) {
            stack.push((b, i + 1));
            if f.blocks.contains_key(&next) && seen.insert(next) {
                stack.push((next, 0));
            }
        } else {
            post.push(b);
        }
    }
    post.reverse();
    post
}

/// Send each predecessor that reaches a check block with the flag Set
/// straight to the check's raising arm.
fn thread(func: &mut HirFunction, flow: &Flow, sol: &Solution) -> usize {
    close_arms(func, flow, sol);
    // (pred, check block, raising arm)
    let mut plan: Vec<(HirId, HirId, HirId)> = Vec::new();
    for (&c, block) in &func.blocks {
        let HirTerminator::CondBranch {
            condition,
            true_target,
            false_target,
        } = block.terminator
        else {
            continue;
        };
        let Some(&(load, is_eq)) = flow.compares.get(&condition) else {
            continue;
        };
        let arm = if is_eq { false_target } else { true_target };
        if arm == c || true_target == false_target {
            continue;
        }
        let preds: Vec<HirId> = block
            .predecessors
            .iter()
            .copied()
            .filter(|p| sol.edges.get(&(*p, c)) == Some(&State::Set))
            .collect();
        if preds.is_empty() || !skippable_check(func, c, load) {
            continue;
        }
        if uses_escape_past(func, c, arm) {
            continue;
        }
        let arm_preds = &func.blocks[&arm].predecessors;
        for p in preds {
            if p == c || arm_preds.contains(&p) || plan.iter().any(|(q, _, _)| *q == p) {
                continue;
            }
            if !matches!(
                func.blocks[&p].terminator,
                HirTerminator::Branch { .. } | HirTerminator::CondBranch { .. }
            ) {
                continue;
            }
            plan.push((p, c, arm));
        }
    }
    if plan.is_empty() {
        return 0;
    }

    let saved = EdgeBackup::new(func, plan.iter().flat_map(|&(p, c, arm)| [p, c, arm]));
    let mut threaded = 0;
    for (p, c, arm) in plan {
        // The arm's phis take from `p` what they took from `c`, through
        // `c`'s own phis.
        let c_phis: HashMap<HirId, HirId> = func.blocks[&c]
            .phis
            .iter()
            .filter_map(|phi| {
                phi.incoming
                    .iter()
                    .find(|(_, from)| *from == p)
                    .map(|(v, _)| (phi.result, *v))
            })
            .collect();
        let c_defs: HashSet<HirId> = defs_of(func, c);
        let mut incoming = Vec::new();
        let mut ok = true;
        for phi in &func.blocks[&arm].phis {
            let Some(&(v, _)) = phi.incoming.iter().find(|(_, from)| *from == c) else {
                ok = false;
                break;
            };
            let v = match c_phis.get(&v) {
                Some(&from_p) => from_p,
                None if c_defs.contains(&v) => {
                    ok = false;
                    break;
                }
                None => v,
            };
            incoming.push(v);
        }
        if !ok {
            continue;
        }
        let arm_block = func.blocks.get_mut(&arm).expect("arm");
        for (phi, v) in arm_block.phis.iter_mut().zip(incoming) {
            phi.incoming.push((v, p));
        }
        let c_block = func.blocks.get_mut(&c).expect("check");
        for phi in &mut c_block.phis {
            phi.incoming.retain(|(_, from)| *from != p);
        }
        let p_block = func.blocks.get_mut(&p).expect("pred");
        match &mut p_block.terminator {
            HirTerminator::Branch { target } => *target = arm,
            HirTerminator::CondBranch {
                true_target,
                false_target,
                ..
            } => {
                if *true_target == c {
                    *true_target = arm;
                }
                if *false_target == c {
                    *false_target = arm;
                }
            }
            _ => unreachable!("planned only for branches"),
        }
        threaded += 1;
    }
    if threaded > 0 {
        func.rebuild_cfg_edges();
        if !dominance_holds(func) {
            saved.restore(func);
            return 0;
        }
    }
    threaded
}

/// An exit in a check's raising arm reads values the check block defines.
/// Each such value becomes a phi of the arm, which an edge that skips the
/// check can give a value of its own.
fn close_arms(func: &mut HirFunction, flow: &Flow, sol: &Solution) {
    if !func.attributes.int_exits {
        return;
    }
    let mut open: Vec<(HirId, HirId)> = Vec::new();
    for (&c, block) in &func.blocks {
        let HirTerminator::CondBranch {
            condition,
            true_target,
            false_target,
        } = block.terminator
        else {
            continue;
        };
        let Some(&(load, is_eq)) = flow.compares.get(&condition) else {
            continue;
        };
        let arm = if is_eq { false_target } else { true_target };
        if arm != c
            && true_target != false_target
            && func.blocks[&arm].predecessors == [c]
            && block
                .predecessors
                .iter()
                .any(|p| sol.edges.get(&(*p, c)) == Some(&State::Set))
            && skippable_check(func, c, load)
            && uses_escape_past(func, c, arm)
        {
            open.push((c, arm));
        }
    }
    if open.is_empty() {
        return;
    }
    let dt = DominatorTree::of(func);
    for (c, arm) in open {
        let defs = defs_of(func, c);
        let region: Vec<HirId> = func
            .blocks
            .keys()
            .copied()
            .filter(|b| dt.rpo_position(*b).is_some() && dt.dominates(arm, *b))
            .collect();
        let inside: HashSet<HirId> = region.iter().copied().collect();
        let mut read: Vec<HirId> = Vec::new();
        let mut note = |v: HirId| {
            if defs.contains(&v) && !read.contains(&v) {
                read.push(v);
            }
        };
        for b in &region {
            let block = &func.blocks[b];
            for inst in &block.instructions {
                inst.for_each_operand(&mut note);
            }
            block.terminator.for_each_operand(&mut note);
        }
        for block in func.blocks.values() {
            for phi in &block.phis {
                phi.incoming
                    .iter()
                    .filter(|(_, from)| inside.contains(from))
                    .for_each(|(v, _)| note(*v));
            }
        }
        let mut renamed: indexmap::IndexMap<HirId, HirId> = indexmap::IndexMap::new();
        let mut phis = Vec::new();
        for v in read {
            let Some(ty) = func.values.get(&v).map(|v| v.ty.clone()) else {
                continue;
            };
            let result = func.create_value(ty.clone(), HirValueKind::Instruction);
            phis.push(crate::hir::HirPhi {
                result,
                ty,
                incoming: vec![(v, c)],
            });
            renamed.insert(v, result);
        }
        if renamed.is_empty() {
            continue;
        }
        for b in &region {
            let block = &mut func.blocks[b];
            for inst in &mut block.instructions {
                inst.replace_uses(&renamed);
            }
            block.terminator.replace_uses(&renamed);
        }
        for block in func.blocks.values_mut() {
            for phi in &mut block.phis {
                for (v, from) in &mut phi.incoming {
                    if inside.contains(from)
                        && let Some(new) = renamed.get(v)
                    {
                        *v = *new;
                    }
                }
            }
        }
        func.blocks[&arm].phis.extend(phis);
    }
}

/// Merge blocks a raising arm skips on its way to a check: one per
/// level of call it was inlined from, as a rule.
const MAX_MERGE_BYPASSES: usize = 4;

/// A block that only merges values with phis and branches on to a flag
/// check is skipped by each predecessor that reaches it with the flag
/// Set: the predecessor branches to the check itself, whose phis take
/// from it what the merge's phis took. Only where the merge's phis feed
/// the check's and nothing else, so the merge still dominates every
/// other use of what it defines.
fn bypass_merges(func: &mut HirFunction, flow: &Flow, sol: &Solution) -> usize {
    // (pred, merge, check)
    let mut plan: Vec<(HirId, HirId, HirId)> = Vec::new();
    for (&m, block) in &func.blocks {
        if !block.instructions.is_empty() {
            continue;
        }
        let HirTerminator::Branch { target: c } = block.terminator else {
            continue;
        };
        if c == m {
            continue;
        }
        let Some(check) = func.blocks.get(&c) else {
            continue;
        };
        let HirTerminator::CondBranch { condition, .. } = check.terminator else {
            continue;
        };
        if !flow.compares.contains_key(&condition) {
            continue;
        }
        let merged: HashSet<HirId> = block.phis.iter().map(|p| p.result).collect();
        if !merged.is_empty() && used_beyond_phis_of(func, &merged, c) {
            continue;
        }
        for &p in &block.predecessors {
            if sol.edges.get(&(p, m)) != Some(&State::Set)
                || p == c
                || check.predecessors.contains(&p)
                || plan.iter().any(|(q, _, _)| *q == p)
                || !matches!(
                    func.blocks[&p].terminator,
                    HirTerminator::Branch { .. } | HirTerminator::CondBranch { .. }
                )
            {
                continue;
            }
            plan.push((p, m, c));
        }
    }
    if plan.is_empty() {
        return 0;
    }
    let saved = EdgeBackup::new(func, plan.iter().flat_map(|&(p, c, arm)| [p, c, arm]));
    for &(p, m, c) in &plan {
        let from_p: HashMap<HirId, HirId> = func.blocks[&m]
            .phis
            .iter()
            .filter_map(|phi| {
                phi.incoming
                    .iter()
                    .find(|(_, from)| *from == p)
                    .map(|(v, _)| (phi.result, *v))
            })
            .collect();
        let check = func.blocks.get_mut(&c).expect("check");
        for phi in &mut check.phis {
            if let Some(&(v, _)) = phi.incoming.iter().find(|(_, from)| *from == m) {
                phi.incoming.push((from_p.get(&v).copied().unwrap_or(v), p));
            }
        }
        let merge = func.blocks.get_mut(&m).expect("merge");
        for phi in &mut merge.phis {
            phi.incoming.retain(|(_, from)| *from != p);
        }
        match &mut func.blocks.get_mut(&p).expect("pred").terminator {
            HirTerminator::Branch { target } => *target = c,
            HirTerminator::CondBranch {
                true_target,
                false_target,
                ..
            } => {
                if *true_target == m {
                    *true_target = c;
                }
                if *false_target == m {
                    *false_target = c;
                }
            }
            _ => unreachable!("planned only for branches"),
        }
    }
    func.rebuild_cfg_edges();
    if !dominance_holds(func) {
        saved.restore(func);
        return 0;
    }
    plan.len()
}

/// Whether any of `values` is read other than by a phi of `block`.
fn used_beyond_phis_of(func: &HirFunction, values: &HashSet<HirId>, block: HirId) -> bool {
    func.blocks.iter().any(|(&b, blk)| {
        blk.instructions.iter().any(|inst| {
            let mut used = false;
            inst.for_each_operand(|v| used |= values.contains(&v));
            used
        }) || {
            let mut used = false;
            blk.terminator
                .for_each_operand(|v| used |= values.contains(&v));
            used
        } || (b != block
            && blk
                .phis
                .iter()
                .any(|phi| phi.incoming.iter().any(|(v, _)| values.contains(v))))
    })
}

/// The values `block` defines.
fn defs_of(func: &HirFunction, block: HirId) -> HashSet<HirId> {
    let b = &func.blocks[&block];
    b.phis
        .iter()
        .map(|p| p.result)
        .chain(b.instructions.iter().filter_map(|i| i.result_id()))
        .collect()
}

/// Whether the check block `c` can be skipped: it does nothing but
/// compute values, and nothing before `load` touches the flag.
fn skippable_check(func: &HirFunction, c: HirId, load: HirId) -> bool {
    let mut seen_load = false;
    for inst in &func.blocks[&c].instructions {
        match inst {
            HirInstruction::Load {
                result, volatile, ..
            } => {
                if *volatile {
                    return false;
                }
                if *result == load {
                    seen_load = true;
                }
            }
            HirInstruction::Binary { .. }
            | HirInstruction::Unary { .. }
            | HirInstruction::Cast { .. }
            | HirInstruction::GetElementPtr { .. }
            | HirInstruction::Select { .. }
            | HirInstruction::ExtractValue { .. }
            | HirInstruction::InsertValue { .. } => {}
            _ => return false,
        }
    }
    seen_load
}

/// Whether a value `c` defines is used on a path from `arm` that does
/// not pass through `c`, which a threaded edge would reach without it.
fn uses_escape_past(func: &HirFunction, c: HirId, arm: HirId) -> bool {
    let defs = defs_of(func, c);
    let mut reach: HashSet<HirId> = HashSet::default();
    let mut stack = vec![arm];
    while let Some(b) = stack.pop() {
        if b == c || !reach.insert(b) {
            continue;
        }
        if let Some(block) = func.blocks.get(&b) {
            stack.extend(block.successors.iter().copied());
        }
    }
    reach.iter().any(|b| {
        let block = &func.blocks[b];
        let mut used = false;
        for inst in &block.instructions {
            inst.for_each_operand(|id| used |= defs.contains(&id));
        }
        block
            .terminator
            .for_each_operand(|id| used |= defs.contains(&id));
        used || block.phis.iter().any(|p| {
            p.incoming
                .iter()
                .any(|(v, from)| defs.contains(v) && reach.contains(from))
        })
    })
}

/// Every use in a reachable block is dominated by its definition.
pub(crate) fn dominance_holds(func: &HirFunction) -> bool {
    let dt = DominatorTree::of(func);
    let mut def_at: HashMap<HirId, (HirId, usize)> = HashMap::default();
    for (&b, block) in &func.blocks {
        for p in &block.phis {
            def_at.insert(p.result, (b, 0));
        }
        for (i, inst) in block.instructions.iter().enumerate() {
            if let Some(r) = inst.result_id() {
                def_at.insert(r, (b, i + 1));
            }
        }
    }
    let reachable: HashSet<HirId> = dt.rpo().iter().copied().collect();
    let ok = |id: HirId, b: HirId, pos: usize| match def_at.get(&id) {
        None => true,
        Some(&(db, dpos)) => {
            if db == b {
                dpos < pos
            } else {
                dt.dominates(db, b)
            }
        }
    };
    for &b in &reachable {
        let block = &func.blocks[&b];
        for p in &block.phis {
            for (v, from) in &p.incoming {
                if reachable.contains(from) && !ok(*v, *from, usize::MAX) {
                    return false;
                }
            }
        }
        for (i, inst) in block.instructions.iter().enumerate() {
            let mut good = true;
            inst.for_each_operand(|id| good &= ok(id, b, i + 1));
            if !good {
                return false;
            }
        }
        let mut good = true;
        block
            .terminator
            .for_each_operand(|id| good &= ok(id, b, usize::MAX));
        if !good {
            return false;
        }
    }
    true
}

/// Make each compare of the flag against null whose state is known a
/// constant, and drop the loads that leaves unused.
fn fold(func: &mut HirFunction, flow: &Flow, sol: &Solution) -> usize {
    let mut decided: Vec<(HirId, bool)> = Vec::new();
    for (&cmp, &(load, is_eq)) in &flow.compares {
        let value = match sol.at_load.get(&load) {
            Some(State::Clear) => is_eq,
            Some(State::Set) => !is_eq,
            _ => continue,
        };
        decided.push((cmp, value));
    }
    if decided.is_empty() {
        return 0;
    }
    let mut constants: [Option<HirId>; 2] = [None, None];
    let mut subs: HashMap<HirId, HirId> = HashMap::default();
    for (cmp, value) in &decided {
        let c = *constants[*value as usize].get_or_insert_with(|| {
            func.create_value(
                HirType::Bool,
                HirValueKind::Constant(HirConstant::Bool(*value)),
            )
        });
        subs.insert(*cmp, c);
    }
    crate::cse::apply_substitutions_public(func, &subs);
    crate::cse::remove_redundant_instructions_public(func, &subs);

    // A branch on a decided compare is a jump, made here so that the
    // round's cfg_simplify finishes the job without another round.
    let mut jumps: Vec<(HirId, HirId, HirId)> = Vec::new();
    for (&id, block) in &func.blocks {
        if let HirTerminator::CondBranch {
            condition,
            true_target,
            false_target,
        } = block.terminator
            && let Some(value) = constants.iter().position(|c| *c == Some(condition))
        {
            let (taken, dropped) = if value == 1 {
                (true_target, false_target)
            } else {
                (false_target, true_target)
            };
            jumps.push((id, taken, dropped));
        }
    }
    for (id, taken, dropped) in jumps {
        func.blocks[&id].terminator = HirTerminator::Branch { target: taken };
        if dropped != taken
            && let Some(other) = func.blocks.get_mut(&dropped)
        {
            for phi in &mut other.phis {
                phi.incoming.retain(|(_, from)| *from != id);
            }
        }
    }
    func.rebuild_cfg_edges();

    // Loads whose every compare folded.
    let mut used: HashSet<HirId> = HashSet::default();
    for block in func.blocks.values() {
        for inst in &block.instructions {
            inst.for_each_operand(|id| {
                used.insert(id);
            });
        }
        block.terminator.for_each_operand(|id| {
            used.insert(id);
        });
        for p in &block.phis {
            used.extend(p.incoming.iter().map(|(v, _)| *v));
        }
    }
    for block in func.blocks.values_mut() {
        block.instructions.retain(|inst| match inst {
            HirInstruction::Load { result, .. } => {
                !flow.loads.contains(result) || used.contains(result)
            }
            _ => true,
        });
    }
    decided.len()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hir::{
        FunctionAttributes, HirBlock, HirFunctionSignature, HirGlobal, HirPhi, HirValue, Linkage,
        Visibility,
    };
    use zyntax_typed_ast::InternedString;

    fn flag_ty() -> HirType {
        HirType::Ptr(std::sync::Arc::new(HirType::I8))
    }

    fn sig(params: Vec<HirType>) -> HirFunctionSignature {
        HirFunctionSignature {
            params: params
                .into_iter()
                .enumerate()
                .map(|(i, ty)| crate::hir::HirParam {
                    id: HirId::new(),
                    name: InternedString::new_global(&format!("p{i}")),
                    ty,
                    attributes: Default::default(),
                    ownership: Default::default(),
                })
                .collect(),
            returns: vec![HirType::I64],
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

    struct Module {
        module: HirModule,
        flag: HirId,
    }

    impl Module {
        fn new(with_flag: bool) -> Self {
            let mut module = HirModule::new(InternedString::new_global("m"));
            let flag = HirId::new();
            module.globals.insert(
                flag,
                HirGlobal {
                    id: flag,
                    name: InternedString::new_global("flag"),
                    ty: flag_ty(),
                    initializer: None,
                    is_const: false,
                    is_thread_local: false,
                    linkage: Linkage::Internal,
                    visibility: Visibility::Default,
                    error_flag: with_flag,
                },
            );
            Module { module, flag }
        }

        /// A bodiless callee with `attributes`.
        fn callee(&mut self, name: &str, attributes: FunctionAttributes) -> HirId {
            let mut f = HirFunction::new(InternedString::new_global(name), sig(vec![]));
            f.is_external = true;
            f.attributes = attributes;
            let id = f.id;
            self.module.functions.insert(id, f);
            id
        }
    }

    /// A function under construction.
    struct Body {
        f: HirFunction,
        flag_ptr: HirId,
        null: HirId,
    }

    impl Body {
        fn new(m: &Module) -> Self {
            let mut f = HirFunction::new(
                InternedString::new_global("caller"),
                sig(vec![
                    HirType::Bool,
                    HirType::Ptr(std::sync::Arc::new(HirType::I64)),
                ]),
            );
            f.blocks.clear();
            let flag_ptr = f.create_value(
                HirType::Ptr(std::sync::Arc::new(flag_ty())),
                HirValueKind::Global(m.flag),
            );
            let null = f.create_value(flag_ty(), HirValueKind::Constant(HirConstant::I64(0)));
            Body { f, flag_ptr, null }
        }

        fn param(&mut self, i: u32, ty: HirType) -> HirId {
            let id = HirId::new();
            self.f.values.insert(
                id,
                HirValue {
                    id,
                    ty,
                    kind: HirValueKind::Parameter(i),
                    span: None,
                },
            );
            id
        }

        fn int(&mut self, v: i64) -> HirId {
            self.f
                .create_value(HirType::I64, HirValueKind::Constant(HirConstant::I64(v)))
        }

        fn block(&mut self) -> HirId {
            let id = HirId::new();
            let mut b = HirBlock::new(id);
            b.terminator = HirTerminator::Unreachable;
            self.f.blocks.insert(id, b);
            if self.f.blocks.len() == 1 {
                self.f.entry_block = id;
            }
            id
        }

        fn push(&mut self, b: HirId, inst: HirInstruction) {
            self.f.blocks[&b].instructions.push(inst);
        }

        fn term(&mut self, b: HirId, t: HirTerminator) {
            self.f.blocks[&b].terminator = t;
        }

        fn call(&mut self, b: HirId, callee: HirId) {
            self.push(
                b,
                HirInstruction::Call {
                    result: None,
                    callee: HirCallable::Function(callee),
                    args: vec![],
                    type_args: vec![],
                    const_args: vec![],
                    is_tail: false,
                },
            );
        }

        /// `load flag; ne null; brcond -> raise, ok`, returning the compare.
        fn check(&mut self, b: HirId, raise: HirId, ok: HirId) -> HirId {
            let load = self.f.create_value(flag_ty(), HirValueKind::Instruction);
            let cmp = self
                .f
                .create_value(HirType::Bool, HirValueKind::Instruction);
            let ptr = self.flag_ptr;
            let null = self.null;
            self.push(
                b,
                HirInstruction::Load {
                    result: load,
                    ty: flag_ty(),
                    ptr,
                    align: 8,
                    volatile: false,
                },
            );
            self.push(
                b,
                HirInstruction::Binary {
                    op: BinaryOp::Ne,
                    result: cmp,
                    ty: HirType::Bool,
                    left: load,
                    right: null,
                },
            );
            self.term(
                b,
                HirTerminator::CondBranch {
                    condition: cmp,
                    true_target: raise,
                    false_target: ok,
                },
            );
            cmp
        }

        fn ret(&mut self, b: HirId, v: i64) {
            let v = self.int(v);
            self.term(b, HirTerminator::Return { values: vec![v] });
        }

        fn finish(mut self, m: &mut Module) -> HirId {
            self.f.rebuild_cfg_edges();
            let id = self.f.id;
            m.module.functions.insert(id, self.f);
            id
        }
    }

    fn run_all(module: &mut HirModule) -> ErrorFlagStats {
        let s = summaries(module);
        run_module(module, &s)
    }

    fn body(m: &Module, id: HirId) -> &HirFunction {
        &m.module.functions[&id]
    }

    /// Whether the check ending `block` was decided: `Some(true)` when
    /// it now jumps to `raise`, `Some(false)` when it jumps elsewhere.
    fn branch_constant(f: &HirFunction, block: HirId, raise: HirId) -> Option<bool> {
        match f.blocks[&block].terminator {
            HirTerminator::Branch { target } => Some(target == raise),
            _ => None,
        }
    }

    fn flag_loads(f: &HirFunction, block: HirId) -> usize {
        f.blocks[&block]
            .instructions
            .iter()
            .filter(|i| matches!(i, HirInstruction::Load { ty, .. } if *ty == flag_ty()))
            .count()
    }

    /// entry: call callee; check -> raise, ok.
    fn after_call(attributes: FunctionAttributes) -> (Module, HirId, HirId, HirId) {
        let mut m = Module::new(true);
        let callee = m.callee("callee", attributes);
        let mut b = Body::new(&m);
        let entry = b.block();
        let raise = b.block();
        let ok = b.block();
        b.call(entry, callee);
        b.check(entry, raise, ok);
        b.ret(raise, -1);
        b.ret(ok, 0);
        let f = b.finish(&mut m);
        run_all(&mut m.module);
        (m, f, entry, raise)
    }

    #[test]
    fn the_check_after_a_nothrow_call_folds_to_no_error() {
        let (m, f, entry, raise) = after_call(FunctionAttributes {
            nothrow: true,
            ..Default::default()
        });
        assert_eq!(branch_constant(body(&m, f), entry, raise), Some(false));
        assert_eq!(flag_loads(body(&m, f), entry), 0);
    }

    #[test]
    fn the_check_after_a_raiser_takes_the_raising_arm() {
        let (m, f, entry, raise) = after_call(FunctionAttributes {
            sets_error_flag: true,
            ..Default::default()
        });
        assert_eq!(branch_constant(body(&m, f), entry, raise), Some(true));
    }

    /// An inlined accessor: its raising arm and its normal path merge the
    /// value they produce, and the merge feeds the check after it. The
    /// raising arm skips the merge and the check, and the check folds for
    /// the normal path alone.
    #[test]
    fn a_raising_arm_skips_the_merge_before_its_check() {
        let mut m = Module::new(true);
        let raiser = m.callee(
            "raiser",
            FunctionAttributes {
                sets_error_flag: true,
                ..Default::default()
            },
        );
        let mut b = Body::new(&m);
        let entry = b.block();
        let arm = b.block();
        let normal = b.block();
        let merge = b.block();
        let check = b.block();
        let raise = b.block();
        let ok = b.block();
        let cond = b.param(0, HirType::Bool);
        b.term(
            entry,
            HirTerminator::CondBranch {
                condition: cond,
                true_target: arm,
                false_target: normal,
            },
        );
        b.call(arm, raiser);
        b.term(arm, HirTerminator::Branch { target: merge });
        b.term(normal, HirTerminator::Branch { target: merge });
        let (placeholder, value) = (b.int(-1), b.int(7));
        let merged = b.f.create_value(HirType::I64, HirValueKind::Instruction);
        b.f.blocks[&merge].phis.push(HirPhi {
            result: merged,
            ty: HirType::I64,
            incoming: vec![(placeholder, arm), (value, normal)],
        });
        b.term(merge, HirTerminator::Branch { target: check });
        let checked = b.f.create_value(HirType::I64, HirValueKind::Instruction);
        b.f.blocks[&check].phis.push(HirPhi {
            result: checked,
            ty: HirType::I64,
            incoming: vec![(merged, merge)],
        });
        b.check(check, raise, ok);
        b.ret(raise, -1);
        b.term(
            ok,
            HirTerminator::Return {
                values: vec![checked],
            },
        );
        let f = b.finish(&mut m);
        let stats = run_all(&mut m.module);
        let f = body(&m, f);
        assert_eq!(stats.threaded, 1);
        assert!(matches!(
            f.blocks[&arm].terminator,
            HirTerminator::Branch { target } if target == raise
        ));
        assert_eq!(branch_constant(f, check, raise), Some(false));
        assert_eq!(flag_loads(f, check), 0);
    }

    #[test]
    fn the_check_after_a_call_that_may_raise_is_kept() {
        let (m, f, entry, raise) = after_call(FunctionAttributes::default());
        assert_eq!(branch_constant(body(&m, f), entry, raise), None);
        assert_eq!(flag_loads(body(&m, f), entry), 1);
    }

    #[test]
    fn an_encoded_callee_uses_its_contract_until_its_body_is_read() {
        for (attributes, expected) in [
            (FunctionAttributes::default(), None),
            (
                FunctionAttributes {
                    nothrow: true,
                    ..Default::default()
                },
                Some(false),
            ),
            (
                FunctionAttributes {
                    sets_error_flag: true,
                    ..Default::default()
                },
                Some(true),
            ),
            (
                FunctionAttributes {
                    keeps_error_flag: true,
                    ..Default::default()
                },
                Some(false),
            ),
        ] {
            let mut m = Module::new(true);
            let callee = m.callee("encoded", attributes);
            let encoded = m.module.functions.get_mut(&callee).unwrap();
            encoded.is_external = false;
            encoded.attributes.deferred = true;
            encoded.blocks.clear();
            let mut b = Body::new(&m);
            let entry = b.block();
            let raise = b.block();
            let ok = b.block();
            b.call(entry, callee);
            b.check(entry, raise, ok);
            b.ret(raise, -1);
            b.ret(ok, 0);
            let f = b.finish(&mut m);
            run_all(&mut m.module);
            assert_eq!(branch_constant(body(&m, f), entry, raise), expected);
        }
    }

    /// The bodies of a module built with its flag unmarked are recorded
    /// as keeping it when they leave it alone: not when they store it,
    /// nor when they call what may.
    #[test]
    fn record_keeps_marks_the_bodies_that_leave_the_flag_alone() {
        let mut m = Module::new(false);
        let mut quiet = Body::new(&m);
        let e = quiet.block();
        quiet.ret(e, 0);
        let quiet = quiet.finish(&mut m);
        let mut stores = Body::new(&m);
        let e = stores.block();
        let (ptr, null) = (stores.flag_ptr, stores.null);
        stores.push(
            e,
            HirInstruction::Store {
                value: null,
                ptr,
                align: 8,
                volatile: false,
            },
        );
        stores.ret(e, 0);
        let stores = stores.finish(&mut m);
        let unknown = m.callee("unknown", FunctionAttributes::default());
        let mut calls = Body::new(&m);
        let e = calls.block();
        calls.call(e, unknown);
        calls.ret(e, 0);
        let calls = calls.finish(&mut m);

        record_keeps(&mut m.module, "flag");
        let keeps = |id: HirId| m.module.functions[&id].attributes.keeps_error_flag;
        assert!(keeps(quiet));
        assert!(!keeps(stores));
        assert!(!keeps(calls));
    }

    /// A body that raises and catches its own error is neither a raiser
    /// nor free of the flag: the check after it stays.
    #[test]
    fn a_callee_that_stores_the_flag_keeps_the_callers_check() {
        let mut m = Module::new(true);
        let mut inner = Body::new(&m);
        let e = inner.block();
        let one = inner.int(1);
        let (ptr, null) = (inner.flag_ptr, inner.null);
        inner.push(
            e,
            HirInstruction::Store {
                value: one,
                ptr,
                align: 8,
                volatile: false,
            },
        );
        inner.push(
            e,
            HirInstruction::Store {
                value: null,
                ptr,
                align: 8,
                volatile: false,
            },
        );
        inner.ret(e, 0);
        let catches = inner.finish(&mut m);
        let mut b = Body::new(&m);
        let entry = b.block();
        let raise = b.block();
        let ok = b.block();
        b.call(entry, catches);
        b.check(entry, raise, ok);
        b.ret(raise, -1);
        b.ret(ok, 0);
        let f = b.finish(&mut m);
        run_all(&mut m.module);
        assert_eq!(branch_constant(body(&m, f), entry, raise), None);
    }

    /// A store through another pointer between two checks leaves the
    /// flag as it was: the second check folds too.
    #[test]
    fn an_element_store_between_checks_keeps_the_state() {
        let mut m = Module::new(true);
        let nothrow = m.callee(
            "leaf",
            FunctionAttributes {
                nothrow: true,
                ..Default::default()
            },
        );
        let mut b = Body::new(&m);
        let p = b.param(1, HirType::Ptr(std::sync::Arc::new(HirType::I64)));
        let entry = b.block();
        let mid = b.block();
        let raise = b.block();
        let ok = b.block();
        b.call(entry, nothrow);
        b.check(entry, raise, mid);
        let v = b.int(7);
        b.push(
            mid,
            HirInstruction::Store {
                value: v,
                ptr: p,
                align: 8,
                volatile: false,
            },
        );
        b.check(mid, raise, ok);
        b.ret(raise, -1);
        b.ret(ok, 0);
        let f = b.finish(&mut m);
        run_all(&mut m.module);
        assert_eq!(branch_constant(body(&m, f), entry, raise), Some(false));
        assert_eq!(branch_constant(body(&m, f), mid, raise), Some(false));
    }

    /// entry: brcond p, a, b; a: call raiser; b: nothing; both reach a
    /// check whose raising arm returns a phi of the check block's phi.
    /// The raiser's edge goes straight to the arm with its own value, and
    /// the check, now reached only with the flag clear, folds.
    #[test]
    fn a_set_predecessor_threads_to_the_raising_arm() {
        let mut m = Module::new(true);
        let raiser = m.callee(
            "raiser",
            FunctionAttributes {
                sets_error_flag: true,
                ..Default::default()
            },
        );
        let mut b = Body::new(&m);
        let cond = b.param(0, HirType::Bool);
        let entry = b.block();
        let a = b.block();
        let other = b.block();
        let check = b.block();
        let raise = b.block();
        let ok = b.block();
        b.term(
            entry,
            HirTerminator::CondBranch {
                condition: cond,
                true_target: a,
                false_target: other,
            },
        );
        b.call(a, raiser);
        b.term(a, HirTerminator::Branch { target: check });
        b.term(other, HirTerminator::Branch { target: check });
        let (one, two) = (b.int(1), b.int(2));
        let merged = b.f.create_value(HirType::I64, HirValueKind::Instruction);
        b.f.blocks[&check].phis.push(HirPhi {
            result: merged,
            ty: HirType::I64,
            incoming: vec![(one, a), (two, other)],
        });
        b.check(check, raise, ok);
        let out = b.f.create_value(HirType::I64, HirValueKind::Instruction);
        b.f.blocks[&raise].phis.push(HirPhi {
            result: out,
            ty: HirType::I64,
            incoming: vec![(merged, check)],
        });
        b.term(raise, HirTerminator::Return { values: vec![out] });
        b.term(
            ok,
            HirTerminator::Return {
                values: vec![merged],
            },
        );
        let f = b.finish(&mut m);
        let stats = run_all(&mut m.module);
        assert_eq!(stats.threaded, 1);
        let func = body(&m, f);
        assert!(
            matches!(func.blocks[&a].terminator, HirTerminator::Branch { target } if target == raise)
        );
        assert!(func.blocks[&raise].phis[0].incoming.contains(&(one, a)));
        assert_eq!(func.blocks[&check].predecessors, vec![other]);
        assert_eq!(func.blocks[&check].phis[0].incoming, vec![(two, other)]);
        assert_eq!(branch_constant(func, check, raise), Some(false));
        assert!(dominance_holds(func));
    }

    #[test]
    fn edge_rollback_restores_phi_inputs_and_rebuilt_edges() {
        let m = Module::new(true);
        let mut b = Body::new(&m);
        let entry = b.block();
        let left = b.block();
        let right = b.block();
        let join = b.block();
        let cond = b.param(0, HirType::Bool);
        b.term(
            entry,
            HirTerminator::CondBranch {
                condition: cond,
                true_target: left,
                false_target: right,
            },
        );
        b.term(left, HirTerminator::Branch { target: join });
        b.term(right, HirTerminator::Branch { target: join });
        let (one, two) = (b.int(1), b.int(2));
        let value = b.f.create_value(HirType::I64, HirValueKind::Instruction);
        b.f.blocks[&join].phis.push(HirPhi {
            result: value,
            ty: HirType::I64,
            incoming: vec![(one, left), (two, right)],
        });
        let sum = b.f.create_value(HirType::I64, HirValueKind::Instruction);
        b.push(
            join,
            HirInstruction::Binary {
                result: sum,
                op: BinaryOp::Add,
                left: value,
                right: one,
                ty: HirType::I64,
            },
        );
        b.term(join, HirTerminator::Return { values: vec![sum] });
        b.f.rebuild_cfg_edges();
        let before = format!("{:?}", b.f.blocks);
        let instructions = b.f.blocks[&join].instructions.as_ptr();
        let saved = EdgeBackup::new(&b.f, [left, join, left]);
        b.f.blocks[&left].terminator = HirTerminator::Return { values: vec![one] };
        b.f.blocks[&join].phis[0]
            .incoming
            .retain(|(_, from)| *from != left);
        b.f.rebuild_cfg_edges();
        assert_eq!(b.f.blocks[&join].predecessors, vec![right]);
        saved.restore(&mut b.f);
        assert_eq!(format!("{:?}", b.f.blocks), before);
        assert_eq!(b.f.blocks[&join].instructions.as_ptr(), instructions);
        assert!(dominance_holds(&b.f));
    }

    #[test]
    fn many_raising_edges_keep_phi_inputs_and_cfg_consistent() {
        let mut m = Module::new(true);
        let raiser = m.callee(
            "raiser",
            FunctionAttributes {
                sets_error_flag: true,
                ..Default::default()
            },
        );
        let mut b = Body::new(&m);
        let cond = b.param(0, HirType::Bool);
        let mut entry = b.block();
        let mut expected = Vec::new();
        for i in 0..64 {
            let set = b.block();
            let clear = b.block();
            let check = b.block();
            let raise = b.block();
            let next = b.block();
            b.term(
                entry,
                HirTerminator::CondBranch {
                    condition: cond,
                    true_target: set,
                    false_target: clear,
                },
            );
            b.call(set, raiser);
            b.term(set, HirTerminator::Branch { target: check });
            b.term(clear, HirTerminator::Branch { target: check });
            let value = b.int(i);
            let other = b.int(-1);
            let merged = b.f.create_value(HirType::I64, HirValueKind::Instruction);
            b.f.blocks[&check].phis.push(HirPhi {
                result: merged,
                ty: HirType::I64,
                incoming: vec![(value, set), (other, clear)],
            });
            b.check(check, raise, next);
            let out = b.f.create_value(HirType::I64, HirValueKind::Instruction);
            b.f.blocks[&raise].phis.push(HirPhi {
                result: out,
                ty: HirType::I64,
                incoming: vec![(merged, check)],
            });
            b.term(raise, HirTerminator::Return { values: vec![out] });
            expected.push((set, clear, check, raise, value, other));
            entry = next;
        }
        b.ret(entry, 0);
        let id = b.finish(&mut m);
        let stats = run_all(&mut m.module);
        assert_eq!(stats.threaded, expected.len());
        let f = body(&m, id);
        for (set, clear, check, raise, value, other) in expected {
            assert!(matches!(f.blocks[&set].terminator,
                HirTerminator::Branch { target } if target == raise));
            assert_eq!(f.blocks[&check].predecessors, vec![clear]);
            assert_eq!(f.blocks[&check].phis[0].incoming, vec![(other, clear)]);
            assert!(f.blocks[&raise].phis[0].incoming.contains(&(value, set)));
            assert!(f.blocks[&raise].predecessors.contains(&set));
        }
        assert!(dominance_holds(f));
    }

    /// `e = malloc` at the end of `block`; returns `e`.
    fn allocation(b: &mut Body, block: HirId) -> HirId {
        let size = b.int(16);
        let e = b.f.create_value(flag_ty(), HirValueKind::Instruction);
        b.push(
            block,
            HirInstruction::Call {
                result: Some(e),
                callee: HirCallable::Intrinsic(Intrinsic::Malloc),
                args: vec![size],
                type_args: vec![],
                const_args: vec![],
                is_tail: false,
            },
        );
        e
    }

    /// Two raise sites merge what they store into one store of the flag,
    /// then reach the check beside a path that does not raise: the first
    /// allocates, the second allocates when `second_allocates` and loads
    /// a pointer it knows nothing of otherwise. Returns the module, the
    /// merge block and the raising arm.
    fn merged_raise(second_allocates: bool) -> (Module, HirId, HirId, HirId) {
        let mut m = Module::new(true);
        let mut b = Body::new(&m);
        let cond = b.param(0, HirType::Bool);
        let entry = b.block();
        let pre = b.block();
        let mk1 = b.block();
        let mk2 = b.block();
        let merge = b.block();
        let other = b.block();
        let check = b.block();
        let raise = b.block();
        let ok = b.block();
        b.term(
            entry,
            HirTerminator::CondBranch {
                condition: cond,
                true_target: pre,
                false_target: other,
            },
        );
        b.term(
            pre,
            HirTerminator::CondBranch {
                condition: cond,
                true_target: mk1,
                false_target: mk2,
            },
        );
        let e1 = allocation(&mut b, mk1);
        b.term(mk1, HirTerminator::Branch { target: merge });
        let e2 = if second_allocates {
            allocation(&mut b, mk2)
        } else {
            let slot = b.param(1, HirType::Ptr(std::sync::Arc::new(flag_ty())));
            let loaded = b.f.create_value(flag_ty(), HirValueKind::Instruction);
            b.push(
                mk2,
                HirInstruction::Load {
                    result: loaded,
                    ty: flag_ty(),
                    ptr: slot,
                    align: 8,
                    volatile: false,
                },
            );
            loaded
        };
        b.term(mk2, HirTerminator::Branch { target: merge });
        let e = b.f.create_value(flag_ty(), HirValueKind::Instruction);
        b.f.blocks[&merge].phis.push(HirPhi {
            result: e,
            ty: flag_ty(),
            incoming: vec![(e1, mk1), (e2, mk2)],
        });
        let flag_ptr = b.flag_ptr;
        b.push(
            merge,
            HirInstruction::Store {
                value: e,
                ptr: flag_ptr,
                align: 8,
                volatile: false,
            },
        );
        b.term(merge, HirTerminator::Branch { target: check });
        b.term(other, HirTerminator::Branch { target: check });
        b.check(check, raise, ok);
        b.ret(raise, 1);
        b.ret(ok, 0);
        let f = b.finish(&mut m);
        (m, f, merge, raise)
    }

    /// Storing a fresh allocation sets the flag, so the store's edge
    /// skips the check.
    #[test]
    fn storing_a_built_exception_threads_to_the_raising_arm() {
        let (mut m, f, merge, raise) = merged_raise(true);
        let stats = run_all(&mut m.module);
        assert_eq!(stats.threaded, 1);
        let func = body(&m, f);
        assert!(
            matches!(func.blocks[&merge].terminator, HirTerminator::Branch { target } if target == raise)
        );
        assert!(dominance_holds(func));
    }

    /// A pointer read from memory may be null, which would leave the
    /// flag clear: the store's edge keeps its check.
    #[test]
    fn storing_a_loaded_pointer_keeps_the_check() {
        let (mut m, _, _, _) = merged_raise(false);
        let stats = run_all(&mut m.module);
        assert_eq!(stats.threaded, 0);
    }

    /// A box the runtime made is never null: storing it sets the flag.
    #[test]
    fn storing_a_runtime_box_threads_to_the_raising_arm() {
        let mut m = Module::new(true);
        let maker = m.callee(
            "box_ptr",
            FunctionAttributes {
                nothrow: true,
                ..Default::default()
            },
        );
        let maker_fn = m.module.functions.get_mut(&maker).unwrap();
        maker_fn.link_name = Some("zyntax_box_ptr".to_string());
        maker_fn.signature.returns = vec![flag_ty()];
        let mut b = Body::new(&m);
        let cond = b.param(0, HirType::Bool);
        let entry = b.block();
        let a = b.block();
        let other = b.block();
        let check = b.block();
        let raise = b.block();
        let ok = b.block();
        b.term(
            entry,
            HirTerminator::CondBranch {
                condition: cond,
                true_target: a,
                false_target: other,
            },
        );
        let boxed = b.f.create_value(flag_ty(), HirValueKind::Instruction);
        b.push(
            a,
            HirInstruction::Call {
                result: Some(boxed),
                callee: HirCallable::Function(maker),
                args: vec![],
                type_args: vec![],
                const_args: vec![],
                is_tail: false,
            },
        );
        let flag_ptr = b.flag_ptr;
        b.push(
            a,
            HirInstruction::Store {
                value: boxed,
                ptr: flag_ptr,
                align: 8,
                volatile: false,
            },
        );
        b.term(a, HirTerminator::Branch { target: check });
        b.term(other, HirTerminator::Branch { target: check });
        b.check(check, raise, ok);
        b.ret(raise, 1);
        b.ret(ok, 0);
        let f = b.finish(&mut m);
        let stats = run_all(&mut m.module);
        assert_eq!(stats.threaded, 1);
        let func = body(&m, f);
        assert!(
            matches!(func.blocks[&a].terminator, HirTerminator::Branch { target } if target == raise)
        );
    }

    /// A module that names no error flag is left alone.
    #[test]
    fn a_module_without_an_error_flag_is_untouched() {
        let mut m = Module::new(false);
        let callee = m.callee(
            "leaf",
            FunctionAttributes {
                nothrow: true,
                ..Default::default()
            },
        );
        let mut b = Body::new(&m);
        let entry = b.block();
        let raise = b.block();
        let ok = b.block();
        b.call(entry, callee);
        b.check(entry, raise, ok);
        b.ret(raise, -1);
        b.ret(ok, 0);
        let f = b.finish(&mut m);
        assert_eq!(run_all(&mut m.module), ErrorFlagStats::default());
        assert_eq!(flag_loads(body(&m, f), entry), 1);
    }

    /// A callee with no attributes whose body never touches the flag
    /// keeps it: the check after it folds.
    #[test]
    fn a_callee_whose_body_keeps_the_flag_folds_the_check() {
        let mut m = Module::new(true);
        let mut leaf = Body::new(&m);
        let e = leaf.block();
        leaf.ret(e, 0);
        let leaf = leaf.finish(&mut m);
        let mut b = Body::new(&m);
        let entry = b.block();
        let raise = b.block();
        let ok = b.block();
        b.call(entry, leaf);
        b.check(entry, raise, ok);
        b.ret(raise, -1);
        b.ret(ok, 0);
        let f = b.finish(&mut m);
        run_all(&mut m.module);
        assert_eq!(branch_constant(body(&m, f), entry, raise), Some(false));
    }

    /// A helper whose body is a call to a raiser, then a return.
    fn helper(m: &mut Module, raiser: HirId, guard: bool) -> HirId {
        let mut h = Body::new(m);
        let cond = h.param(0, HirType::Bool);
        let entry = h.block();
        let raising = h.block();
        let quiet = h.block();
        if guard {
            h.term(
                entry,
                HirTerminator::CondBranch {
                    condition: cond,
                    true_target: raising,
                    false_target: quiet,
                },
            );
            h.call(raising, raiser);
            h.ret(raising, 0);
            h.ret(quiet, 0);
        } else {
            h.call(entry, raiser);
            h.ret(entry, 0);
        }
        h.finish(m)
    }

    /// entry: call helper; check -> raise, ok.
    fn after_helper(guard: bool) -> (Module, HirId, HirId, HirId) {
        let mut m = Module::new(true);
        let raiser = m.callee(
            "raiser",
            FunctionAttributes {
                sets_error_flag: true,
                ..Default::default()
            },
        );
        let helper = helper(&mut m, raiser, guard);
        let mut b = Body::new(&m);
        let entry = b.block();
        let raise = b.block();
        let ok = b.block();
        b.call(entry, helper);
        b.check(entry, raise, ok);
        b.ret(raise, -1);
        b.ret(ok, 0);
        let f = b.finish(&mut m);
        run_all(&mut m.module);
        (m, f, entry, raise)
    }

    #[test]
    fn the_check_after_a_helper_that_always_raises_takes_the_raising_arm() {
        let (m, f, entry, raise) = after_helper(false);
        assert_eq!(branch_constant(body(&m, f), entry, raise), Some(true));
    }

    #[test]
    fn the_check_after_a_helper_that_raises_on_one_path_is_kept() {
        let (m, f, entry, raise) = after_helper(true);
        assert_eq!(branch_constant(body(&m, f), entry, raise), None);
    }

    /// A callee the summaries predate is read from its body.
    #[test]
    fn a_callee_added_after_the_summaries_is_read_from_its_body() {
        let mut m = Module::new(true);
        let raiser = m.callee(
            "raiser",
            FunctionAttributes {
                sets_error_flag: true,
                ..Default::default()
            },
        );
        let s = summaries(&m.module);
        let helper = helper(&mut m, raiser, false);
        let mut b = Body::new(&m);
        let entry = b.block();
        let raise = b.block();
        let ok = b.block();
        b.call(entry, helper);
        b.check(entry, raise, ok);
        b.ret(raise, -1);
        b.ret(ok, 0);
        let f = b.finish(&mut m);
        run_module(&mut m.module, &s);
        assert_eq!(branch_constant(body(&m, f), entry, raise), Some(true));
    }
}
