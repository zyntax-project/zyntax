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
pub fn run_module(module: &mut HirModule) -> IntExitStats {
    let mut total = IntExitStats::default();
    if disabled() {
        return total;
    }
    let Some(hook) = module
        .globals
        .iter()
        .find(|(_, g)| g.name.as_str() == Some(HOOK))
        .map(|(id, _)| *id)
    else {
        return total;
    };
    let flag = module
        .globals
        .iter()
        .find(|(_, g)| g.error_flag)
        .map(|(id, _)| *id);
    for f in module.functions.values_mut() {
        if f.attributes.int_exits || f.is_external || f.blocks.is_empty() {
            continue;
        }
        f.attributes.int_exits = true;
        let s = run_function(f, hook, flag);
        total.overflow += s.overflow;
        total.pending += s.pending;
        total.calls += s.calls;
        total.live += s.live;
        total.refused += s.refused;
    }
    total
}

struct Site {
    /// The block that tests, the arm its test leads to, and the way on.
    from: HirId,
    arm: HirId,
    next: HirId,
    overflow: bool,
}

/// The arms of `func` that a wide body could go on from.
fn sites(func: &HirFunction, flag: Option<HirId>) -> Vec<Site> {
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
        for (from, arm, next) in crate::error_flag::checks(func, flag) {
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

pub fn run_function(func: &mut HirFunction, hook: HirId, flag: Option<HirId>) -> IntExitStats {
    let mut stats = IntExitStats::default();
    // A test its operands' ranges decide has no arm to leave from.
    crate::overflow_fold::run_function(func);
    let sites = sites(func, flag);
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
    func.rebuild_cfg_edges();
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

/// Whether `block` leaves through an exit.
pub(crate) fn is_exit(block: &HirBlock) -> bool {
    matches!(block.terminator, HirTerminator::Return { .. })
        && block.instructions.iter().any(|i| {
            matches!(
                i,
                HirInstruction::Call {
                    callee: HirCallable::Intrinsic(Intrinsic::IntExit),
                    ..
                }
            )
        })
}

/// Whether `block` is the test ahead of an exit.
fn is_test(func: &HirFunction, block: &HirBlock) -> bool {
    matches!(
        &block.terminator,
        HirTerminator::CondBranch { true_target, .. }
            if func.blocks.get(true_target).is_some_and(is_exit)
    )
}

/// Whether `block` is an exit or the test ahead of one, which run rarely.
pub(crate) fn is_way_out(func: &HirFunction, block: &HirBlock) -> bool {
    func.attributes.int_exits && (is_exit(block) || is_test(func, block))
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
    } else if is_exit(block) {
        0
    } else {
        len
    }
}
