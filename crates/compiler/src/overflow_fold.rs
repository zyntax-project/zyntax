//! Overflow tests decided before the program runs.
//!
//! A language whose ints raise past 64 bits tests each sum, difference and
//! product and branches to where it raises. [`run_function`] removes the
//! tests the operands' ranges decide. [`decided_in`] says which of the
//! rest a loop need not make once every int it takes from outside is known
//! to be small: [`crate::bounds_version`] asks that once ahead of the loop
//! and enters a copy without them.

use crate::analysis::{DominatorTree, LoopForest, NaturalLoop};
use crate::hir::{
    BinaryOp, HirConstant, HirFunction, HirId, HirInstruction, HirModule, HirTerminator, HirType,
    HirValueKind,
};
use crate::hir::{IdHashMap as HashMap, IdHashSet as HashSet};
use crate::value_range::{Range, Ranges, int_compare, overflow_test, swapped};

/// Magnitudes, as powers of two, a loop's ints may be held to. The first
/// that decides the most tests is taken: a product of products needs
/// smaller factors than an index does.
const MAGNITUDES: [u32; 5] = [31, 30, 28, 24, 20];

/// The most ints tested ahead of one loop.
const MAX_GUARDED: usize = 12;

/// `ZYNTAX_DISABLE_OVERFLOW_FOLD=1` keeps every overflow test; safe to run
/// with.
fn disabled() -> bool {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OFF.get_or_init(|| std::env::var_os("ZYNTAX_DISABLE_OVERFLOW_FOLD").is_some())
}

fn tests_in(func: &HirFunction, block: HirId) -> impl Iterator<Item = &HirInstruction> {
    func.blocks
        .get(&block)
        .into_iter()
        .flat_map(|b| &b.instructions)
        .filter(|i| overflow_test(i).is_some())
}

pub fn run_module(module: &mut HirModule) -> usize {
    if disabled() {
        return 0;
    }
    module
        .functions_to_optimize()
        .filter(|f| !f.is_external)
        .map(run_function)
        .sum()
}

/// Makes a constant of every overflow test that cannot hold and, in a
/// function that has such tests, of every compare of ints their ranges
/// decide. Returns how many.
pub fn run_function(func: &mut HirFunction) -> usize {
    if !has_tests(func) {
        return 0;
    }
    func.rebuild_cfg_edges();
    let decided = decided_by_ranges(func);
    fold(func, &decided);
    decided.len()
}

/// Folds in `region`, a part of `whole` that kept its values' ids, what
/// the ranges decide in all of `whole`: there a counter's start is known,
/// where the region takes its value from outside.
pub(crate) fn run_region(whole: &HirFunction, region: &mut HirFunction) -> usize {
    if disabled() || !has_tests(region) {
        return 0;
    }
    let mut whole = whole.clone();
    whole.rebuild_cfg_edges();
    let decided = decided_by_ranges(&whole);
    fold(region, &decided);
    decided.len()
}

fn has_tests(func: &HirFunction) -> bool {
    func.blocks.keys().any(|b| tests_in(func, *b).any(|_| true))
}

fn decided_by_ranges(func: &HirFunction) -> HashMap<HirId, bool> {
    let dt = DominatorTree::of(func);
    let loops = LoopForest::detect(func, &dt);
    let mut ranges = Ranges::new(func, &dt, &loops);
    settle_all(func, &mut ranges);
    let mut decided: HashMap<HirId, bool> = HashMap::default();
    for (id, block) in &func.blocks {
        for inst in &block.instructions {
            if let Some((result, op, l, r)) = overflow_test(inst) {
                if ranges.fits(op, l, r, *id) {
                    decided.insert(result, false);
                }
            } else if let Some((result, ..)) = int_compare(func, inst)
                && let Some(truth) = ranges.decided(inst, *id)
            {
                decided.insert(result, truth);
            }
        }
    }
    decided
}

fn fold(func: &mut HirFunction, decided: &HashMap<HirId, bool>) {
    let mut folded: Vec<HirId> = Vec::new();
    for block in func.blocks.values_mut() {
        block.instructions.retain(|i| {
            let known = i.result_id().filter(|r| decided.contains_key(r));
            folded.extend(known);
            known.is_none()
        });
    }
    for id in folded {
        if let Some(v) = func.values.get_mut(&id) {
            v.ty = HirType::Bool;
            v.kind = HirValueKind::Constant(HirConstant::Bool(decided[&id]));
        }
    }
}

/// Settles what every overflow test and int compare of `func` reads.
fn settle_all(func: &HirFunction, ranges: &mut Ranges<'_>) {
    let asked: Vec<HirId> = func
        .blocks
        .values()
        .flat_map(|b| &b.instructions)
        .filter_map(|i| {
            overflow_test(i)
                .map(|(_, _, l, r)| [l, r])
                .or_else(|| int_compare(func, i).map(|(_, _, l, r)| [l, r]))
        })
        .flatten()
        .collect();
    let slice = ranges.slice(asked, &|_| true);
    ranges.settle(&slice, &|_| true);
}

/// What a copy of a loop need not test.
pub(crate) struct Decided {
    pub(crate) tests: Vec<HirId>,
    /// Whether those are all it has.
    pub(crate) all: bool,
    /// Whether they are at least half of them.
    pub(crate) most: bool,
    /// The ints from outside the loop that must lie from `-2^magnitude` to
    /// `2^magnitude - 1` for that.
    pub(crate) small: Vec<HirId>,
    pub(crate) magnitude: u32,
    /// The ints from outside the loop that must be past zero as well.
    pub(crate) positive: Vec<HirId>,
    /// The conditions that decides, and what on.
    pub(crate) ways: Vec<(HirId, bool)>,
}

/// The overflow tests of `lp` that no round of it needs where the ints it
/// takes from outside are small.
pub(crate) fn decided_in(
    func: &HirFunction,
    dt: &DominatorTree,
    loops: &LoopForest,
    lp: &NaturalLoop,
) -> Option<Decided> {
    if disabled() || !lp.body.iter().any(|b| tests_in(func, *b).any(|_| true)) {
        return None;
    }
    let defined: HashSet<HirId> = lp
        .body
        .iter()
        .filter_map(|b| func.blocks.get(b))
        .flat_map(|b| {
            let phis = b.phis.iter().map(|p| p.result);
            phis.chain(b.instructions.iter().filter_map(|i| i.result_id()))
        })
        .collect();
    let signs = signs_asked(func, dt, lp, &defined);
    if signs.is_empty() {
        return decided_from(func, dt, loops, lp, &defined, &signs);
    }
    // A loop that steps by an int of unknown sign compares its counter one
    // way for each sign. What holds in it shows once one way is left.
    let mut one_way = func.clone();
    for b in &lp.body {
        if let Some(b) = one_way.blocks.get_mut(b)
            && let HirTerminator::CondBranch {
                condition,
                true_target,
                false_target,
            } = b.terminator
            && let Some((.., truth)) = signs.iter().find(|s| s.0 == condition)
        {
            b.terminator = HirTerminator::Branch {
                target: if *truth { true_target } else { false_target },
            };
        }
    }
    one_way.rebuild_cfg_edges();
    let dt = DominatorTree::of(&one_way);
    let loops = LoopForest::detect(&one_way, &dt);
    let left = loops.loops().iter().find(|l| l.header == lp.header)?;
    decided_from(&one_way, &dt, &loops, left, &defined, &signs)
}

/// The branch conditions of `lp` that ask the sign of an int from outside:
/// the condition, the int, and what it comes to for an int past zero.
fn signs_asked(
    func: &HirFunction,
    dt: &DominatorTree,
    lp: &NaturalLoop,
    defined: &HashSet<HirId>,
) -> Vec<(HirId, HirId, bool)> {
    let asked: HashSet<HirId> = lp
        .body
        .iter()
        .filter(|b| dt.rpo_position(**b).is_some())
        .filter_map(|b| match func.blocks.get(b)?.terminator {
            HirTerminator::CondBranch { condition, .. } => Some(condition),
            _ => None,
        })
        .collect();
    let constant = |v: HirId| match func.values.get(&v).map(|v| &v.kind) {
        Some(HirValueKind::Constant(c)) => Some(c),
        _ => None,
    };
    let zero = |v: HirId| matches!(constant(v), Some(HirConstant::I64(0)));
    let mut signs: Vec<(HirId, HirId, bool)> = func
        .blocks
        .values()
        .flat_map(|b| &b.instructions)
        .filter(|i| i.result_id().is_some_and(|r| asked.contains(&r)))
        .filter_map(|i| {
            let (result, op, left, right) = int_compare(func, i)?;
            let (op, v) = match (zero(left), zero(right)) {
                (false, true) => (op, left),
                (true, false) => (swapped(op), right),
                _ => return None,
            };
            let truth = match op {
                BinaryOp::Gt | BinaryOp::Ge => true,
                BinaryOp::Lt | BinaryOp::Le => false,
                _ => return None,
            };
            (!defined.contains(&v) && constant(v).is_none()).then_some((result, v, truth))
        })
        .collect();
    signs.sort_unstable();
    signs
}

fn decided_from(
    func: &HirFunction,
    dt: &DominatorTree,
    loops: &LoopForest,
    lp: &NaturalLoop,
    defined: &HashSet<HirId>,
    signs: &[(HirId, HirId, bool)],
) -> Option<Decided> {
    let mut ranges = Ranges::new(func, dt, loops);
    settle_all(func, &mut ranges);
    let inside = |b: HirId| lp.body.contains(&b);
    let tests: Vec<(HirId, &HirInstruction)> = lp
        .body
        .iter()
        .filter(|b| dt.rpo_position(**b).is_some())
        .flat_map(|b| tests_in(func, *b).map(|i| (*b, i)))
        .collect();
    let operands = |i: &HirInstruction| overflow_test(i).map(|(_, _, l, r)| [l, r]);
    let slice = ranges.slice(tests.iter().flat_map(|t| operands(t.1)).flatten(), &inside);
    let outer: HashMap<HirId, Range> = slice
        .iter()
        .filter(|v| !defined.contains(v) && !ranges.is_constant(**v))
        .map(|v| (*v, ranges.of(*v)))
        .collect();
    let mut positive: Vec<HirId> = signs.iter().map(|s| s.1).collect();
    positive.sort_unstable();
    positive.dedup();
    let held_to = |v: HirId, r: Range, magnitude: u32| {
        let least = if positive.contains(&v) {
            1
        } else {
            -(1 << magnitude)
        };
        let small = Range::new(least, (1 << magnitude) - 1);
        r.meet(small).unwrap_or(small)
    };
    let holds = |ranges: &Ranges<'_>, (block, i): &(HirId, &HirInstruction)| {
        overflow_test(i).is_some_and(|(_, op, l, r)| ranges.fits(op, l, r, *block))
    };
    let mut best: Option<(u32, Vec<(HirId, &HirInstruction)>)> = None;
    for magnitude in MAGNITUDES {
        for (v, r) in &outer {
            ranges.assume(*v, held_to(*v, *r, magnitude));
        }
        ranges.settle(&slice, &inside);
        let held: Vec<_> = tests
            .iter()
            .filter(|t| holds(&ranges, t))
            .copied()
            .collect();
        if best.as_ref().map_or(0, |b| b.1.len()) < held.len() {
            best = Some((magnitude, held));
        }
        if best.as_ref().is_some_and(|b| b.1.len() == tests.len()) {
            break;
        }
    }
    let (magnitude, mut held) = best?;
    let rests_on = ranges.slice(held.iter().flat_map(|t| operands(t.1)).flatten(), &inside);
    let small = Range::new(-(1 << magnitude), (1 << magnitude) - 1);
    // An int not asked to be small may have bounded one that is, through a
    // branch ahead of the loop. What holds without that stays.
    if outer
        .iter()
        .any(|(v, r)| !rests_on.contains(v) && !r.within(small))
    {
        for (v, r) in &outer {
            let asked = if rests_on.contains(v) {
                held_to(*v, *r, magnitude)
            } else if positive.contains(v) {
                let past_zero = Range::new(1, Range::ANY.hi);
                r.meet(past_zero).unwrap_or(past_zero)
            } else {
                *r
            };
            ranges.assume(*v, asked);
        }
        ranges.settle(&slice, &inside);
        held.retain(|t| holds(&ranges, t));
        if held.is_empty() {
            return None;
        }
    }
    let mut guarded: Vec<HirId> = rests_on
        .iter()
        .filter(|v| outer.get(v).is_some_and(|r| !r.within(small)))
        .copied()
        .collect();
    guarded.sort_unstable();
    (guarded.len() + positive.len() <= MAX_GUARDED).then(|| Decided {
        all: held.len() == tests.len(),
        most: held.len() * 2 >= tests.len(),
        tests: held
            .iter()
            .filter_map(|(_, i)| overflow_test(i).map(|t| t.0))
            .collect(),
        small: guarded,
        magnitude,
        positive,
        ways: signs.iter().map(|s| (s.0, s.2)).collect(),
    })
}
