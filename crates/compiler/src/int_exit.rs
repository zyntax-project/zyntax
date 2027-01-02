//! Ways out of code that holds its ints in machine words.
//!
//! Where an int operation does not fit its word, and where a call comes
//! back with an error pending, the function can be left for another body
//! that goes on from the same point. What that body needs is every value
//! live there. [`run_module`] gives each such arm a cold call that takes
//! them, behind a load of [`HOOK`]: null while no other body exists, and the
//! arm then does what it did.
//!
//! ```text
//!   br overflows, arm, next      br overflows, test, next
//!                           test: f = load hook; br f != 0, exit, arm
//!                           exit: r = int_exit(f, site, live...); return r
//! ```
//!
//! The live values are those on the edge to `next`. They are found once per
//! function, on the body as lowered.

use crate::hir::{
    BinaryOp, HirBlock, HirCallable, HirConstant, HirFunction, HirId, HirInstruction, HirModule,
    HirPhi, HirTerminator, HirType, HirValueKind, Intrinsic,
};
use crate::hir::{IdHashMap as HashMap, IdHashSet as HashSet};
use crate::osr::{LiveValues, OSR_MAX_LIVE_INS};
use crate::value_range::overflow_test;

/// The global whose word is the address an exit calls. A module that
/// declares it, as a 64-bit int, gets exits.
pub const HOOK: &str = "%int_exit_hook";

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct IntExitStats {
    /// Overflow arms given an exit.
    pub overflow: usize,
    /// Arms of a pending error given an exit.
    pub pending: usize,
    /// Calls those arms share.
    pub calls: usize,
    /// Values the calls carry.
    pub live: usize,
    /// Arms left alone.
    pub refused: usize,
}

/// `ZYNTAX_DISABLE_INT_EXIT=1` gives no function exits; safe to run with.
fn disabled() -> bool {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OFF.get_or_init(|| std::env::var_os("ZYNTAX_DISABLE_INT_EXIT").is_some())
}

/// `ZYNTAX_TRACE_INT_EXIT=1` prints each function's exits and the arms
/// refused; safe to run with.
fn trace() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("ZYNTAX_TRACE_INT_EXIT").is_some())
}

/// Gives exits to every function of `module` that has not been through
/// here. Those a call may be replaced by are among them, whether or not
/// they are to be optimised.
///
/// `reach` is what the calls of the module can come to, found here when the
/// caller has not found it of a larger one.
pub fn run_module(module: &mut HirModule, reach: Option<&Reach>) -> IntExitStats {
    let mut total = IntExitStats::default();
    if disabled() {
        return total;
    }
    let Some(hook) = hook_of(module) else {
        return total;
    };
    let computed;
    let reach = match reach {
        Some(reach) => reach,
        None => {
            computed = Reach::of(module);
            &computed
        }
    };
    let flag = module
        .globals
        .iter()
        .find(|(_, g)| g.error_flag)
        .map(|(id, _)| *id);
    let calls = Calls {
        leaving: module
            .functions
            .iter()
            .filter(|(id, f)| reach.may_leave(**id, f))
            .map(|(id, f)| (*id, f.name.as_str()))
            .collect(),
        reach,
    };
    for f in module.functions.values_mut() {
        if f.attributes.int_exits || f.is_external || f.blocks.is_empty() {
            continue;
        }
        f.attributes.int_exits = true;
        let s = run_function(f, hook, flag, &calls);
        total.overflow += s.overflow;
        total.pending += s.pending;
        total.calls += s.calls;
        total.live += s.live;
        total.refused += s.refused;
    }
    total
}

fn hook_of(module: &HirModule) -> Option<HirId> {
    module
        .globals
        .iter()
        .find(|(_, g)| g.name.as_str() == Some(HOOK))
        .map(|(id, _)| *id)
}

/// Which functions of a program can come back by way of another body: one
/// that tests for overflow, and one that calls it. Only after a call to one
/// has its caller to follow.
#[derive(Debug, Default)]
pub struct Reach {
    /// The functions with exits, and whether each can be left.
    own: HashMap<HirId, bool>,
    /// The names of those that can.
    named: std::collections::HashSet<String>,
    /// Whether one of them has its address taken, so that code a function
    /// is handed can be left.
    handed: bool,
}

fn has_exits(f: &HirFunction) -> bool {
    !f.attributes.int_exits && !f.is_external && !f.blocks.is_empty()
}

impl Reach {
    /// Of `module` as lowered. Empty where it declares no [`HOOK`].
    pub fn of(module: &HirModule) -> Self {
        let mut reach = Self::default();
        if hook_of(module).is_none() {
            return reach;
        }
        let mut by_name: std::collections::HashMap<&str, HirId> = Default::default();
        for (id, f) in module.functions.iter().filter(|(_, f)| has_exits(f)) {
            by_name.extend(f.name.as_str().map(|name| (name, *id)));
        }
        let mut callers: HashMap<HirId, Vec<HirId>> = HashMap::default();
        let mut handed: Vec<HirId> = Vec::new();
        let mut work: Vec<HirId> = Vec::new();
        for (&id, f) in module.functions.iter().filter(|(_, f)| has_exits(f)) {
            reach.own.insert(id, false);
            let (mut overflows, mut runs_handed) = (false, false);
            let mut calls = |callee: HirId| callers.entry(callee).or_default().push(id);
            for inst in f.blocks.values().flat_map(|b| &b.instructions) {
                overflows |= overflow_test(inst).is_some();
                runs_handed |= crate::error_flag::runs_handed(inst);
                if let Some(&callee) =
                    crate::error_flag::runs_named(inst).and_then(|name| by_name.get(name))
                {
                    calls(callee);
                }
                let Some(callee) = direct_callee(inst) else {
                    continue;
                };
                let Some(g) = module.functions.get(&callee) else {
                    runs_handed = true;
                    continue;
                };
                if has_exits(g) {
                    calls(callee);
                } else if g.is_external {
                    if let Some(&named) = g.name.as_str().and_then(|name| by_name.get(name)) {
                        calls(named);
                    }
                } else if let Some(unseen) = &g.attributes.unseen {
                    runs_handed |= unseen.handed;
                    let named = unseen.named.iter();
                    named
                        .filter_map(|name| by_name.get(name.as_str()))
                        .for_each(|&callee| calls(callee));
                } else {
                    runs_handed |= !g.attributes.int_exits;
                }
            }
            if overflows {
                work.push(id);
            }
            if runs_handed {
                handed.push(id);
            }
        }
        if work.is_empty() {
            return reach;
        }
        let taken = crate::dce::address_taken_functions(module);
        while let Some(id) = work.pop() {
            let Some(leaves) = reach.own.get_mut(&id) else {
                continue;
            };
            if std::mem::replace(leaves, true) {
                continue;
            }
            let name = module.functions[&id].name.as_str();
            reach.named.extend(name.map(str::to_string));
            work.extend(callers.get(&id).into_iter().flatten());
            if !reach.handed && taken.contains(&id) {
                reach.handed = true;
                work.append(&mut handed);
            }
        }
        reach
    }

    fn may_leave(&self, id: HirId, f: &HirFunction) -> bool {
        if let Some(leaves) = self.own.get(&id) {
            *leaves
        } else if f.is_external {
            f.name
                .as_str()
                .is_some_and(|name| self.named.contains(name))
        } else if let Some(unseen) = &f.attributes.unseen {
            (unseen.handed && self.handed) || unseen.named.iter().any(|n| self.named.contains(n))
        } else {
            self.handed && !f.attributes.int_exits
        }
    }
}

fn direct_callee(inst: &HirInstruction) -> Option<HirId> {
    match inst {
        HirInstruction::Call {
            callee: HirCallable::Function(id),
            ..
        } => Some(*id),
        _ => None,
    }
}

/// Records on each function of `module`, a library, what code the library
/// does not hold a call of it may run.
pub fn record_unseen(module: &mut HirModule) {
    use std::collections::BTreeSet;
    let mut callers: HashMap<HirId, Vec<HirId>> = HashMap::default();
    let mut found: HashMap<HirId, (BTreeSet<String>, bool)> = HashMap::default();
    for (&id, f) in &module.functions {
        let (mut named, mut handed) = (BTreeSet::new(), false);
        for inst in f.blocks.values().flat_map(|b| &b.instructions) {
            handed |= crate::error_flag::runs_handed(inst);
            named.extend(crate::error_flag::runs_named(inst).map(str::to_string));
            if let Some(callee) = direct_callee(inst) {
                match module.functions.get(&callee) {
                    Some(g) if g.is_external => {
                        named.extend(g.name.as_str().map(str::to_string));
                    }
                    Some(_) => callers.entry(callee).or_default().push(id),
                    None => handed = true,
                }
            }
        }
        if handed || !named.is_empty() {
            found.insert(id, (named, handed));
        }
    }
    let mut work: Vec<HirId> = found.keys().copied().collect();
    while let Some(id) = work.pop() {
        let (named, handed) = found[&id].clone();
        for &caller in callers.get(&id).into_iter().flatten() {
            let into = found.entry(caller).or_default();
            let before = (into.0.len(), into.1);
            into.0.extend(named.iter().cloned());
            into.1 |= handed;
            if before != (into.0.len(), into.1) {
                work.push(caller);
            }
        }
    }
    for (id, (named, handed)) in found {
        module.functions[&id].attributes.unseen = Some(Box::new(crate::hir::UnseenCode {
            named: named.into_iter().collect(),
            handed,
        }));
    }
}

/// What the calls of one module can come back from.
struct Calls<'a> {
    /// The functions that can be left, with their names.
    leaving: HashMap<HirId, Option<&'static str>>,
    reach: &'a Reach,
}

impl Calls<'_> {
    fn may_leave(&self, inst: &HirInstruction) -> bool {
        if let Some(callee) = direct_callee(inst) {
            return self.leaving.contains_key(&callee);
        }
        (self.reach.handed && crate::error_flag::runs_handed(inst))
            || crate::error_flag::runs_named(inst).is_some_and(|n| self.reach.named.contains(n))
    }
}

struct Site {
    /// The block that tests, the arm its test leads to, and the way on.
    from: HirId,
    arm: HirId,
    next: HirId,
    overflow: bool,
}

/// The arms of `func` that a wide body could go on from.
fn sites(func: &HirFunction, flag: Option<HirId>, calls: &Calls<'_>) -> Vec<Site> {
    let tests: HashSet<HirId> = func
        .blocks
        .values()
        .flat_map(|b| &b.instructions)
        .filter_map(|i| overflow_test(i).map(|(result, ..)| result))
        .collect();
    let mut found = Vec::new();
    if !tests.is_empty() {
        for (&from, block) in &func.blocks {
            if let HirTerminator::CondBranch {
                condition,
                true_target,
                false_target,
            } = block.terminator
                && tests.contains(&condition)
                && true_target != false_target
            {
                found.push(Site {
                    from,
                    arm: true_target,
                    next: false_target,
                    overflow: true,
                });
            }
        }
    }
    if let Some(flag) = flag {
        let checks = crate::error_flag::checks(func, flag);
        let checked: HashSet<HirId> = checks.iter().map(|(from, ..)| *from).collect();
        for (from, arm, next) in checks {
            if !follows_leaving(func, from, &checked, calls) {
                continue;
            }
            found.push(Site {
                from,
                arm,
                next,
                overflow: false,
            });
        }
    }
    found
}

/// Whether a call that can come back from another body lies between the
/// check in `from` and those before it.
fn follows_leaving(
    func: &HirFunction,
    from: HirId,
    checked: &HashSet<HirId>,
    calls: &Calls<'_>,
) -> bool {
    let mut seen: HashSet<HirId> = HashSet::default();
    let mut work = vec![from];
    while let Some(b) = work.pop() {
        let Some(block) = func.blocks.get(&b).filter(|_| seen.insert(b)) else {
            continue;
        };
        if let Some(call) = block.instructions.iter().find(|i| calls.may_leave(i)) {
            if trace() {
                let name = direct_callee(call).and_then(|id| calls.leaving[&id]);
                eprintln!("[int_exit] follows {}", name.unwrap_or("a pointer"));
            }
            return true;
        }
        let before = block.predecessors.iter().filter(|p| !checked.contains(*p));
        work.extend(before);
    }
    false
}

fn run_function(
    func: &mut HirFunction,
    hook: HirId,
    flag: Option<HirId>,
    calls: &Calls<'_>,
) -> IntExitStats {
    let mut stats = IntExitStats::default();
    // A test its operands' ranges decide has no arm to leave from.
    crate::overflow_fold::run_function(func);
    func.rebuild_cfg_edges();
    let sites = sites(func, flag, calls);
    if sites.is_empty() {
        return stats;
    }
    let name = || func.name.resolve_global().unwrap_or_default();
    if !crate::osr::region_supported(func) {
        stats.refused = sites.len();
        if trace() {
            eprintln!(
                "[int_exit] {}: {} arms refused, an instruction no region holds",
                name(),
                sites.len()
            );
        }
        return stats;
    }
    let live = LiveValues::compute(func);
    let storage = Storage::of(func);
    let mut plans = Vec::with_capacity(sites.len());
    for site in sites {
        let values = live.on_edge(func, site.from, site.next);
        let carried = values.map(|v| storage.carried(v));
        match carried {
            Some(c)
                if c.values.len() + c.stored.len() <= OSR_MAX_LIVE_INS
                    && func.blocks[&site.arm].predecessors == [site.from] =>
            {
                plans.push((site, c));
            }
            refused => {
                stats.refused += 1;
                if trace() {
                    eprintln!(
                        "[int_exit] {}: arm refused, {:?} live values",
                        func.name.resolve_global().unwrap_or_default(),
                        refused.map(|c| c.values.len() + c.stored.len())
                    );
                }
            }
        }
    }
    if plans.is_empty() {
        return stats;
    }

    let word = HirType::I64;
    let hook = func.create_value(
        HirType::Ptr(std::sync::Arc::new(word.clone())),
        HirValueKind::Global(hook),
    );
    let none = func.create_value(word.clone(), HirValueKind::Constant(HirConstant::I64(0)));
    let returns = match func.signature.returns.as_slice() {
        [] | [HirType::Void] => None,
        [ty] => Some(ty.clone()),
        _ => {
            stats.refused += plans.len();
            return stats;
        }
    };
    // Arms that hand over the same values share the call.
    let mut shared: Vec<(Carried, Vec<Site>)> = Vec::new();
    for (site, carried) in plans {
        if site.overflow {
            stats.overflow += 1;
        } else {
            stats.pending += 1;
        }
        match shared.iter_mut().find(|(c, _)| c.same(&carried)) {
            Some((_, sites)) => sites.push(site),
            None => shared.push((carried, vec![site])),
        }
    }
    let mut ordinal = 0;
    for (carried, sites) in shared {
        stats.calls += 1;
        stats.live += carried.values.len() + carried.stored.len();
        let exit = HirId::new();
        let mut targets = Vec::with_capacity(sites.len());
        let mut ordinals = Vec::with_capacity(sites.len());
        for site in &sites {
            let target = func.create_value(word.clone(), HirValueKind::Instruction);
            let asked = func.create_value(HirType::Bool, HirValueKind::Instruction);
            let test = HirId::new();
            let mut block = HirBlock::new(test);
            block.instructions = vec![
                // Read where it is asked for: another body can come to be
                // during any call.
                HirInstruction::Load {
                    result: target,
                    ty: word.clone(),
                    ptr: hook,
                    align: 8,
                    volatile: true,
                },
                HirInstruction::Binary {
                    op: BinaryOp::Ne,
                    result: asked,
                    ty: HirType::Bool,
                    left: target,
                    right: none,
                },
            ];
            block.terminator = HirTerminator::CondBranch {
                condition: asked,
                true_target: exit,
                false_target: site.arm,
            };
            func.blocks.insert(test, block);
            func.blocks[&site.from].terminator.retarget(site.arm, test);
            for phi in &mut func.blocks[&site.arm].phis {
                for (_, from) in &mut phi.incoming {
                    if *from == site.from {
                        *from = test;
                    }
                }
            }
            let number = HirValueKind::Constant(HirConstant::I64(ordinal));
            ordinals.push((func.create_value(word.clone(), number), test));
            targets.push((target, test));
            ordinal += 1;
        }

        let mut block = HirBlock::new(exit);
        let mut args = Vec::with_capacity(2 + carried.values.len() + carried.stored.len());
        for incoming in [targets, ordinals] {
            if let [(only, _)] = incoming[..] {
                args.push(only);
                continue;
            }
            let result = func.create_value(word.clone(), HirValueKind::Instruction);
            block.phis.push(HirPhi {
                result,
                ty: word.clone(),
                incoming,
            });
            args.push(result);
        }
        args.extend(carried.values);
        for (at, ty) in carried.stored {
            let held = func.create_value(ty.clone(), HirValueKind::Instruction);
            block.instructions.push(HirInstruction::Load {
                result: held,
                ty,
                ptr: at,
                align: 8,
                volatile: false,
            });
            args.push(held);
        }
        let (result, read) = match &returns {
            None => (None, None),
            Some(HirType::I64) => (
                Some(func.create_value(word.clone(), HirValueKind::Instruction)),
                None,
            ),
            // Any other result is read from where the call left it.
            Some(ty) => (
                Some(func.create_value(
                    HirType::Ptr(std::sync::Arc::new(ty.clone())),
                    HirValueKind::Instruction,
                )),
                Some((
                    func.create_value(ty.clone(), HirValueKind::Instruction),
                    ty.clone(),
                )),
            ),
        };
        block.instructions.push(HirInstruction::Call {
            result,
            callee: HirCallable::Intrinsic(Intrinsic::IntExit),
            args,
            type_args: Vec::new(),
            const_args: Vec::new(),
            is_tail: false,
        });
        let mut values: Vec<HirId> = result.into_iter().collect();
        if let (Some(ptr), Some((loaded, ty))) = (result, read) {
            block.instructions.push(HirInstruction::Load {
                result: loaded,
                ty,
                ptr,
                align: 8,
                volatile: false,
            });
            values = vec![loaded];
        }
        block.terminator = HirTerminator::Return { values };
        func.blocks.insert(exit, block);
    }
    func.rebuild_cfg_edges();
    if trace() {
        eprintln!(
            "[int_exit] {}: {} overflow, {} pending, {} calls, {} live values, {} refused",
            func.name.resolve_global().unwrap_or_default(),
            stats.overflow,
            stats.pending,
            stats.calls,
            stats.live,
            stats.refused
        );
    }
    stats
}

/// What an exit hands over.
struct Carried {
    values: Vec<HirId>,
    /// Stack storage whose contents go rather than its address, with what
    /// it holds.
    stored: Vec<(HirId, HirType)>,
}

impl Carried {
    fn same(&self, other: &Carried) -> bool {
        self.values.len() == other.values.len()
            && self.stored.len() == other.stored.len()
            && self.values.iter().all(|v| other.values.contains(v))
            && self
                .stored
                .iter()
                .all(|(at, _)| other.stored.iter().any(|(o, _)| o == at))
    }
}

/// The stack storage of a function, and the addresses into it.
struct Storage {
    /// Each address into an allocation, the allocation's own included.
    into: HashMap<HirId, HirId>,
    holds: HashMap<HirId, HirType>,
}

impl Storage {
    fn of(func: &HirFunction) -> Self {
        let mut holds = HashMap::default();
        let mut into = HashMap::default();
        for inst in func.blocks.values().flat_map(|b| &b.instructions) {
            if let HirInstruction::Alloca {
                result,
                ty,
                count: None,
                ..
            } = inst
            {
                holds.insert(*result, ty.clone());
                into.insert(*result, *result);
            }
        }
        let mut grew = !holds.is_empty();
        while grew {
            grew = false;
            for inst in func.blocks.values().flat_map(|b| &b.instructions) {
                let (result, from) = match inst {
                    HirInstruction::GetElementPtr { result, ptr, .. } => (result, ptr),
                    HirInstruction::Cast {
                        result, operand, ..
                    } => (result, operand),
                    _ => continue,
                };
                if let Some(&root) = into.get(from) {
                    grew |= into.insert(*result, root).is_none();
                }
            }
        }
        Self { into, holds }
    }

    fn carried(&self, live: Vec<HirId>) -> Carried {
        let mut carried = Carried {
            values: Vec::with_capacity(live.len()),
            stored: Vec::new(),
        };
        for v in live {
            match self.into.get(&v) {
                None => carried.values.push(v),
                Some(root) if carried.stored.iter().all(|(at, _)| at != root) => {
                    carried.stored.push((*root, self.holds[root].clone()));
                }
                Some(_) => {}
            }
        }
        carried
    }
}

/// Whether `block` calls the body gone to, for its function or for one
/// inlined into it.
pub(crate) fn calls_exit(block: &HirBlock) -> bool {
    block.instructions.iter().any(|i| {
        matches!(
            i,
            HirInstruction::Call {
                callee: HirCallable::Intrinsic(Intrinsic::IntExit),
                ..
            }
        )
    })
}

/// Whether `block` leaves its function through an exit.
pub(crate) fn is_exit(block: &HirBlock) -> bool {
    matches!(block.terminator, HirTerminator::Return { .. }) && calls_exit(block)
}

/// Whether `block` is the test ahead of an exit.
fn is_test(func: &HirFunction, block: &HirBlock) -> bool {
    matches!(
        &block.terminator,
        HirTerminator::CondBranch { true_target, .. }
            if func.blocks.get(true_target).is_some_and(calls_exit)
    )
}

/// Whether `block` is an exit or the test ahead of one, which run rarely.
pub(crate) fn is_way_out(func: &HirFunction, block: &HirBlock) -> bool {
    func.attributes.int_exits && (calls_exit(block) || is_test(func, block))
}

/// Every block of `func` that [`is_way_out`] names.
pub(crate) fn ways_out(func: &HirFunction) -> std::collections::HashSet<HirId> {
    let blocks = func.blocks.iter();
    blocks
        .filter(|(_, b)| is_way_out(func, b))
        .map(|(id, _)| *id)
        .collect()
}

/// Instructions of `block` that run while no exit is taken: none of an
/// exit's, nor of the test ahead of one. What prices a body by its size
/// counts these, so that exits decide nothing.
pub(crate) fn priced(func: &HirFunction, block: &HirBlock) -> usize {
    let len = block.instructions.len();
    if !func.attributes.int_exits {
        return len;
    }
    if is_test(func, block) {
        len.saturating_sub(2)
    } else if calls_exit(block) {
        0
    } else {
        len
    }
}
