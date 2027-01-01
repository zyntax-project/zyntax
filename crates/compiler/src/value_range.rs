//! The ints a 64-bit value of a function can be, by interval analysis.
//!
//! Asked for a set of values, the analysis visits what they are computed
//! from and nothing else. An interval starts empty and grows until the
//! definitions agree, so a value round a loop is bounded by what the loop
//! proves of it. Three things bound a value:
//!
//! * its definition, where the exact result fits 64 bits;
//! * the branches on the way to where it is read: a compare that held, or
//!   an overflow test that did not;
//! * the rounds of a counted loop, for a value the loop moves only by
//!   literals: after `k` rounds it is at most `k` such moves from where it
//!   entered, and a loop that counts `i` up to `N` has at most `N - i`.

use crate::analysis::{DominatorTree, LoopForest, NaturalLoop};
use crate::hir::{
    BinaryOp, CastOp, HirCallable, HirConstant, HirFunction, HirId, HirInstruction, HirPhi,
    HirTerminator, HirType, HirValueKind, Intrinsic,
};
use crate::hir::{IdHashMap as HashMap, IdHashSet as HashSet};

const LEAST: i128 = i64::MIN as i128;
const MOST: i128 = i64::MAX as i128;

/// The ints from `lo` to `hi`, both included.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Range {
    pub(crate) lo: i128,
    pub(crate) hi: i128,
}

impl Range {
    pub(crate) const ANY: Range = Range {
        lo: LEAST,
        hi: MOST,
    };

    pub(crate) fn new(lo: i128, hi: i128) -> Self {
        Range { lo, hi }
    }

    fn join(self, o: Range) -> Range {
        Range::new(self.lo.min(o.lo), self.hi.max(o.hi))
    }

    /// The ints in both, `None` when there are none.
    pub(crate) fn meet(self, o: Range) -> Option<Range> {
        let r = Range::new(self.lo.max(o.lo), self.hi.min(o.hi));
        (r.lo <= r.hi).then_some(r)
    }

    fn fits(self) -> bool {
        self.lo >= LEAST && self.hi <= MOST
    }

    pub(crate) fn within(self, o: Range) -> bool {
        self.lo >= o.lo && self.hi <= o.hi
    }
}

/// The exact results of `op` on two ranges.
fn exact(op: Exact, l: Range, r: Range) -> Range {
    match op {
        Exact::Add => Range::new(l.lo + r.lo, l.hi + r.hi),
        Exact::Sub => Range::new(l.lo - r.hi, l.hi - r.lo),
        Exact::Mul => {
            let ends = [l.lo * r.lo, l.lo * r.hi, l.hi * r.lo, l.hi * r.hi];
            Range::new(
                ends.into_iter().min().expect("four products"),
                ends.into_iter().max().expect("four products"),
            )
        }
    }
}

/// An operation with an overflow test.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) enum Exact {
    Add,
    Sub,
    Mul,
}

/// The operation and operands `inst` tests, and the test's result.
pub(crate) fn overflow_test(inst: &HirInstruction) -> Option<(HirId, Exact, HirId, HirId)> {
    let HirInstruction::Call {
        result: Some(result),
        callee: HirCallable::Intrinsic(intrinsic),
        args,
        ..
    } = inst
    else {
        return None;
    };
    let op = match intrinsic {
        Intrinsic::AddOverflows => Exact::Add,
        Intrinsic::SubOverflows => Exact::Sub,
        Intrinsic::MulOverflows => Exact::Mul,
        _ => return None,
    };
    match args[..] {
        [l, r] => Some((*result, op, l, r)),
        _ => None,
    }
}

/// The compare `inst` makes of two signed 64-bit ints of `func`.
pub(crate) fn int_compare(
    func: &HirFunction,
    inst: &HirInstruction,
) -> Option<(HirId, BinaryOp, HirId, HirId)> {
    let HirInstruction::Binary {
        op:
            op @ (BinaryOp::Lt
            | BinaryOp::Le
            | BinaryOp::Gt
            | BinaryOp::Ge
            | BinaryOp::Eq
            | BinaryOp::Ne),
        result,
        ty,
        left,
        right,
    } = inst
    else {
        return None;
    };
    // The instruction may name the type of its result instead.
    let int = |v: &HirId| func.values.get(v).is_some_and(|v| v.ty == HirType::I64);
    (*ty != HirType::U64 && int(left) && int(right)).then_some((*result, *op, *left, *right))
}

/// What a branch shows of two ints.
#[derive(Clone, Copy, Debug)]
enum Shown {
    /// `left op right`, signed or between the same bits unsigned.
    Compare {
        op: BinaryOp,
        left: HirId,
        right: HirId,
        unsigned: bool,
    },
    /// `left op right` is exact.
    Fits {
        op: Exact,
        left: HirId,
        right: HirId,
    },
}

/// A fact that holds in every block `from` dominates.
#[derive(Clone, Copy)]
struct Fact {
    from: HirId,
    shown: Shown,
}

/// A value a loop's header joins and its rounds move only by literals.
struct Moved {
    starts: Vec<(HirId, HirId)>,
    /// The least and the most one round adds.
    by: Range,
    counters: Vec<Counter>,
}

/// A count that bounds a loop's rounds: every round that reaches the back
/// edge saw `phi` short of `limit`.
#[derive(Clone)]
struct Counter {
    starts: Vec<(HirId, HirId)>,
    /// What it is short of. A limit the loop computes may be any int: its
    /// range would rest on the rounds it is to bound.
    limit: Option<HirId>,
    /// Where the compare is known to hold.
    from: HirId,
    up: bool,
    /// The least a round moves it, and the value it moves by when that is
    /// no literal.
    step: i128,
    /// The most a round moves it, when that is a literal.
    most: i128,
    step_value: Option<(HirId, HirId)>,
}

pub(crate) struct Ranges<'a> {
    func: &'a HirFunction,
    dt: &'a DominatorTree,
    defs: HashMap<HirId, (HirId, &'a HirInstruction)>,
    phis: HashMap<HirId, (HirId, &'a HirPhi)>,
    facts: HashMap<HirId, Vec<Fact>>,
    moved: HashMap<HirId, Moved>,
    headers: HashSet<HirId>,
    known: HashMap<HirId, Range>,
    /// `known` of a moved value in a round that is counted already.
    in_round: HashMap<HirId, Range>,
}

/// Where a growing interval end rests, so that few rounds settle it.
const RESTS: [u32; 11] = [0, 8, 16, 20, 31, 32, 33, 40, 48, 62, 63];
const MAX_ROUNDS: usize = 64;

impl<'a> Ranges<'a> {
    pub(crate) fn new(func: &'a HirFunction, dt: &'a DominatorTree, loops: &LoopForest) -> Self {
        let mut defs = HashMap::default();
        let mut phis = HashMap::default();
        for (id, block) in &func.blocks {
            for p in &block.phis {
                phis.insert(p.result, (*id, p));
            }
            for inst in &block.instructions {
                if let Some(r) = inst.result_id() {
                    defs.insert(r, (*id, inst));
                }
            }
        }
        let mut this = Ranges {
            func,
            dt,
            defs,
            phis,
            facts: HashMap::default(),
            moved: HashMap::default(),
            headers: loops.loops().iter().map(|l| l.header).collect(),
            known: HashMap::default(),
            in_round: HashMap::default(),
        };
        this.note_facts();
        for lp in loops.loops() {
            this.note_moved(lp);
        }
        this
    }

    fn constant(&self, v: HirId) -> Option<i128> {
        match self.func.values.get(&v).map(|v| &v.kind) {
            Some(HirValueKind::Constant(HirConstant::I64(n))) => Some(*n as i128),
            _ => None,
        }
    }

    fn is_int(&self, v: HirId) -> bool {
        match self.phis.get(&v) {
            Some((_, p)) => p.ty == HirType::I64,
            None => self
                .func
                .values
                .get(&v)
                .is_some_and(|v| v.ty == HirType::I64),
        }
    }

    /// The signed int whose bits `v` is.
    fn signed_of(&self, v: HirId) -> Option<HirId> {
        match self.defs.get(&v) {
            Some((
                _,
                HirInstruction::Cast {
                    op: CastOp::Bitcast,
                    operand,
                    ty: HirType::U64,
                    ..
                },
            )) => Some(*operand),
            _ => None,
        }
    }

    /// What `cond` being `truth` shows.
    fn shown(&self, cond: HirId, truth: bool, out: &mut Vec<Shown>) {
        let Some((_, inst)) = self.defs.get(&cond) else {
            return;
        };
        if let Some((_, op, left, right)) = overflow_test(inst) {
            if !truth {
                out.push(Shown::Fits { op, left, right });
            }
            return;
        }
        let HirInstruction::Binary {
            op,
            ty,
            left,
            right,
            ..
        } = inst
        else {
            return;
        };
        let op = match op {
            BinaryOp::And if *ty == HirType::Bool && truth => {
                self.shown(*left, true, out);
                self.shown(*right, true, out);
                return;
            }
            BinaryOp::Or if *ty == HirType::Bool && !truth => {
                self.shown(*left, false, out);
                self.shown(*right, false, out);
                return;
            }
            BinaryOp::Lt
            | BinaryOp::Le
            | BinaryOp::Gt
            | BinaryOp::Ge
            | BinaryOp::Eq
            | BinaryOp::Ne => {
                if truth {
                    *op
                } else {
                    negated(*op)
                }
            }
            _ => return,
        };
        if let Some((_, _, left, right)) = int_compare(self.func, inst) {
            out.push(Shown::Compare {
                op,
                left,
                right,
                unsigned: false,
            });
        } else if *ty == HirType::U64
            && let (Some(left), Some(right)) = (self.signed_of(*left), self.signed_of(*right))
        {
            out.push(Shown::Compare {
                op,
                left,
                right,
                unsigned: true,
            });
        }
    }

    /// What the edge from `from` to `to` shows.
    fn shown_by_edge(&self, from: HirId, to: HirId) -> Vec<Shown> {
        let mut out = Vec::new();
        if let Some(HirTerminator::CondBranch {
            condition,
            true_target,
            false_target,
        }) = self.func.blocks.get(&from).map(|b| &b.terminator)
            && true_target != false_target
        {
            self.shown(*condition, *true_target == to, &mut out);
        }
        out
    }

    /// Whether control can reach `block` at all.
    fn runs(&self, block: HirId) -> bool {
        self.dt.rpo_position(block).is_some()
    }

    fn note_facts(&mut self) {
        for (id, block) in &self.func.blocks {
            let mut preds = block.predecessors.iter().filter(|p| self.runs(**p));
            let (Some(pred), None) = (preds.next().copied(), preds.next()) else {
                continue;
            };
            if !self.runs(*id) {
                continue;
            }
            for shown in self.shown_by_edge(pred, *id) {
                let (left, right) = match shown {
                    Shown::Compare { left, right, .. } | Shown::Fits { left, right, .. } => {
                        (left, right)
                    }
                };
                let fact = Fact { from: *id, shown };
                self.facts.entry(left).or_default().push(fact);
                if right != left {
                    self.facts.entry(right).or_default().push(fact);
                }
            }
        }
    }

    fn note_moved(&mut self, lp: &NaturalLoop) {
        let Some(header) = self.func.blocks.get(&lp.header) else {
            return;
        };
        let inside = |b: &HirId| lp.body.contains(b);
        let split = |p: &HirPhi| {
            let run = p.incoming.iter().copied().filter(|(_, f)| self.runs(*f));
            run.partition::<Vec<_>, _>(|(_, f)| inside(f))
        };
        let fixed = |v: &HirId| {
            let phi = self.phis.get(v).map(|p| &p.0);
            !phi.or(self.defs.get(v).map(|d| &d.0)).is_some_and(inside)
        };
        let mut moved: Vec<(HirId, Vec<(HirId, HirId)>, Range)> = Vec::new();
        let mut counters: Vec<Counter> = Vec::new();
        for p in header.phis.iter().filter(|p| p.ty == HirType::I64) {
            let (back, starts) = split(p);
            if back.is_empty() || starts.is_empty() {
                continue;
            }
            let by = back
                .iter()
                .map(|(v, _)| self.offset(*v, p.result, lp, 0))
                .try_fold(None, |all: Option<Range>, one| {
                    let one = one?;
                    Some(Some(all.map_or(one, |a| a.join(one))))
                })
                .flatten();
            // By one value of no known size each round.
            let step_value = match back[..] {
                [(v, latch)] if by.is_none() => match self.defs.get(&v) {
                    Some((
                        _,
                        HirInstruction::Binary {
                            op: BinaryOp::Add,
                            left,
                            right,
                            ..
                        },
                    )) if *left == p.result && fixed(right) => Some((*right, latch)),
                    _ => None,
                },
                _ => None,
            };
            for (up, step, most) in [
                (true, by.map_or(1, |b| b.lo), by.map_or(1, |b| b.hi)),
                (false, by.map_or(0, |b| -b.hi), by.map_or(0, |b| -b.lo)),
            ] {
                if step < 1 || by.is_none() && step_value.is_none() {
                    continue;
                }
                for fact in self.facts.get(&p.result).into_iter().flatten() {
                    if inside(&fact.from)
                        && lp.latches.iter().all(|l| self.dt.dominates(fact.from, *l))
                        && let Some(limit) = short_of(fact.shown, p.result, up)
                    {
                        counters.push(Counter {
                            starts: starts.clone(),
                            limit: Some(limit).filter(fixed),
                            from: fact.from,
                            up,
                            step,
                            most,
                            step_value,
                        });
                    }
                }
            }
            if let Some(by) = by {
                moved.push((p.result, starts, by));
            }
        }
        if counters.is_empty() {
            return;
        }
        for (v, starts, by) in moved {
            self.moved.insert(
                v,
                Moved {
                    starts,
                    by,
                    counters: counters.clone(),
                },
            );
        }
    }

    /// `v` less the header's `phi` in the round that computes it, where
    /// only literals were added.
    fn offset(&self, v: HirId, phi: HirId, lp: &NaturalLoop, depth: usize) -> Option<Range> {
        if v == phi {
            return Some(Range::new(0, 0));
        }
        if depth > 12 {
            return None;
        }
        if let Some((block, p)) = self.phis.get(&v) {
            if !lp.body.contains(block) || self.headers.contains(block) {
                return None;
            }
            let mut all: Option<Range> = None;
            for (v, _) in p.incoming.iter().filter(|(_, f)| self.runs(*f)) {
                let one = self.offset(*v, phi, lp, depth + 1)?;
                all = Some(all.map_or(one, |a| a.join(one)));
            }
            return all;
        }
        match self.defs.get(&v)?.1 {
            HirInstruction::Binary {
                op: op @ (BinaryOp::Add | BinaryOp::Sub),
                ty: HirType::I64,
                left,
                right,
                ..
            } => {
                let (from, by) = match (self.constant(*left), self.constant(*right)) {
                    (None, Some(c)) if *op == BinaryOp::Add => (*left, c),
                    (None, Some(c)) => (*left, -c),
                    (Some(c), None) if *op == BinaryOp::Add => (*right, c),
                    _ => return None,
                };
                let r = self.offset(from, phi, lp, depth + 1)?;
                Some(Range::new(r.lo + by, r.hi + by))
            }
            HirInstruction::Select {
                true_val,
                false_val,
                ..
            } => Some(
                self.offset(*true_val, phi, lp, depth + 1)?
                    .join(self.offset(*false_val, phi, lp, depth + 1)?),
            ),
            _ => None,
        }
    }

    /// Every value the ranges of `asked` rest on, `asked` included.
    pub(crate) fn slice(
        &self,
        asked: impl IntoIterator<Item = HirId>,
        inside: &dyn Fn(HirId) -> bool,
    ) -> HashSet<HirId> {
        let mut seen: HashSet<HirId> = HashSet::default();
        let mut stack: Vec<HirId> = asked.into_iter().collect();
        while let Some(v) = stack.pop() {
            if self.constant(v).is_some() || !self.is_int(v) || !seen.insert(v) {
                continue;
            }
            let block = self
                .defs
                .get(&v)
                .map(|d| d.0)
                .or(self.phis.get(&v).map(|p| p.0));
            if !block.is_some_and(inside) {
                continue;
            }
            if let Some((_, inst)) = self.defs.get(&v)
                && computed(inst)
            {
                inst.for_each_operand(|o| stack.push(o));
                if let HirInstruction::Select { condition, .. } = inst {
                    for truth in [true, false] {
                        let mut shown = Vec::new();
                        self.shown(*condition, truth, &mut shown);
                        stack.extend(shown.iter().flat_map(sides));
                    }
                }
            }
            if let Some((to, p)) = self.phis.get(&v) {
                for (o, from) in p.incoming.iter().filter(|(_, from)| self.runs(*from)) {
                    stack.push(*o);
                    stack.extend(
                        self.shown_by_edge(*from, *to)
                            .iter()
                            .filter(|s| sides(s).contains(o))
                            .flat_map(sides),
                    );
                }
            }
            for fact in self.facts.get(&v).into_iter().flatten() {
                if inside(fact.from) {
                    stack.extend(sides(&fact.shown));
                }
            }
            if let Some(m) = self.moved.get(&v) {
                for c in &m.counters {
                    stack.extend(c.limit);
                    stack.extend(c.starts.iter().map(|s| s.0));
                    stack.extend(c.step_value.map(|s| s.0));
                }
            }
        }
        seen
    }

    /// Settles the ranges of `slice`. Blocks for which `inside` fails are
    /// left alone: what they define keeps the range `known` has for it.
    /// Returns whether the ranges settled; those of `slice` are dropped if
    /// they did not.
    pub(crate) fn settle(
        &mut self,
        slice: &HashSet<HirId>,
        inside: &dyn Fn(HirId) -> bool,
    ) -> bool {
        let order: Vec<(HirId, Vec<HirId>, Vec<HirId>)> = self
            .dt
            .rpo()
            .iter()
            .filter(|b| inside(**b))
            .filter_map(|b| {
                let block = self.func.blocks.get(b)?;
                let phis: Vec<HirId> = block
                    .phis
                    .iter()
                    .filter(|p| p.ty == HirType::I64 && slice.contains(&p.result))
                    .map(|p| p.result)
                    .collect();
                let insts: Vec<HirId> = block
                    .instructions
                    .iter()
                    .filter(|i| computed(i))
                    .filter_map(|i| i.result_id())
                    .filter(|r| slice.contains(r))
                    .collect();
                (!phis.is_empty() || !insts.is_empty()).then_some((*b, phis, insts))
            })
            .collect();
        for (_, phis, insts) in &order {
            for v in phis.iter().chain(insts) {
                self.known.insert(*v, EMPTY);
                self.in_round.remove(v);
            }
        }
        let mut settled = false;
        let mut narrowing = 0;
        for _ in 0..MAX_ROUNDS {
            let mut changed = false;
            for (b, phis, insts) in &order {
                for v in phis {
                    let old = self.known[v];
                    let round = self.in_round.get(v).copied();
                    let Some(mut new) = self.phi_range(*v, *b) else {
                        continue;
                    };
                    if narrowing > 0 {
                        new = new.meet(old).unwrap_or(new);
                    } else if old != EMPTY {
                        new = new.join(old);
                        if self.headers.contains(b) {
                            new = rested(old, new);
                        }
                    }
                    changed |= new != old || round != self.in_round.get(v).copied();
                    self.known.insert(*v, new);
                }
                for v in insts {
                    let Some(new) = self.computed_range(*v, *b) else {
                        continue;
                    };
                    changed |= self.known.insert(*v, new) != Some(new);
                }
            }
            if narrowing > 0 {
                narrowing += 1;
                if narrowing > 2 {
                    break;
                }
            } else if !changed {
                settled = true;
                narrowing = 1;
            }
        }
        if !settled {
            for (_, phis, insts) in &order {
                for v in phis.iter().chain(insts) {
                    self.known.insert(*v, Range::ANY);
                    self.in_round.remove(v);
                }
            }
        }
        settled
    }

    pub(crate) fn assume(&mut self, v: HirId, r: Range) {
        self.known.insert(v, r);
    }

    /// The range of `v` with no regard to where it is read; `EMPTY` while
    /// nothing is known to compute it.
    fn raw(&self, v: HirId) -> Range {
        match self.constant(v) {
            Some(c) => Range::new(c, c),
            None => self.known.get(&v).copied().unwrap_or(Range::ANY),
        }
    }

    pub(crate) fn of(&self, v: HirId) -> Range {
        match self.raw(v) {
            EMPTY => Range::ANY,
            r => r,
        }
    }

    pub(crate) fn is_constant(&self, v: HirId) -> bool {
        self.constant(v).is_some()
    }

    /// Whether `left op right` computed in `block` fits 64 bits.
    pub(crate) fn fits(&self, op: Exact, left: HirId, right: HirId, block: HirId) -> bool {
        if self.passed(op, left, right, block) {
            return true;
        }
        match (self.at(left, block), self.at(right, block)) {
            (Some(l), Some(r)) => exact(op, l, r).fits(),
            // Nothing computes the operand, so nothing runs the test.
            _ => false,
        }
    }

    /// What the compare `inst`, made in `block`, comes to when the ranges
    /// of its two ints say so.
    pub(crate) fn decided(&self, inst: &HirInstruction, block: HirId) -> Option<bool> {
        let (_, op, left, right) = int_compare(self.func, inst)?;
        let (l, r) = (self.at(left, block)?, self.at(right, block)?);
        let (below, above) = (l.hi < r.lo, l.lo > r.hi);
        match op {
            BinaryOp::Lt | BinaryOp::Ge => {
                let truth = if below {
                    true
                } else if l.lo >= r.hi {
                    false
                } else {
                    return None;
                };
                Some(truth == (op == BinaryOp::Lt))
            }
            BinaryOp::Gt | BinaryOp::Le => {
                let truth = if above {
                    true
                } else if l.hi <= r.lo {
                    false
                } else {
                    return None;
                };
                Some(truth == (op == BinaryOp::Gt))
            }
            _ => (below || above).then_some(op == BinaryOp::Ne),
        }
    }

    /// Whether a test of the same operation let control reach `block`.
    fn passed(&self, op: Exact, left: HirId, right: HirId, block: HirId) -> bool {
        self.facts.get(&left).into_iter().flatten().any(|f| {
            matches!(f.shown, Shown::Fits { op: o, left: l, right: r }
                if o == op
                    && ((l, r) == (left, right) || (r, l) == (left, right) && op != Exact::Sub))
                && self.dt.dominates(f.from, block)
        })
    }

    /// The range of `v` read in `block`; `None` while nothing is known to
    /// compute it.
    fn at(&self, v: HirId, block: HirId) -> Option<Range> {
        self.at_with(v, block, &[], 2)
    }

    fn at_with(&self, v: HirId, block: HirId, also: &[Shown], depth: usize) -> Option<Range> {
        let mut r = self.raw(v);
        if r == EMPTY {
            return None;
        }
        if let Some(&round) = self.in_round.get(&v)
            && self.moved[&v]
                .counters
                .iter()
                .all(|c| self.dt.dominates(c.from, block))
        {
            r = r.meet(round).unwrap_or(r);
        }
        if depth == 0 || self.constant(v).is_some() {
            return Some(r);
        }
        for f in self.facts.get(&v).into_iter().flatten() {
            if self.dt.dominates(f.from, block) {
                r = self.bounded(v, r, f.shown, f.from, depth)?;
            }
        }
        for s in also {
            r = self.bounded(v, r, *s, block, depth)?;
        }
        Some(r)
    }

    /// `r`, the range of `v`, as `shown` in `block` bounds it.
    fn bounded(
        &self,
        v: HirId,
        r: Range,
        shown: Shown,
        block: HirId,
        depth: usize,
    ) -> Option<Range> {
        let other = |o: HirId| self.at_with(o, block, &[], depth - 1);
        match shown {
            Shown::Compare {
                op,
                left,
                right,
                unsigned,
            } => {
                let (op, o) = if left == v {
                    (op, right)
                } else if right == v {
                    (swapped(op), left)
                } else {
                    return Some(r);
                };
                let o = other(o)?;
                if unsigned {
                    // Below a count that is not negative, `v` is not either.
                    return match op {
                        BinaryOp::Lt if o.lo >= 0 => r.meet(Range::new(0, o.hi - 1)),
                        BinaryOp::Le if o.lo >= 0 => r.meet(Range::new(0, o.hi)),
                        _ => Some(r),
                    };
                }
                match op {
                    BinaryOp::Lt => r.meet(Range::new(LEAST, o.hi - 1)),
                    BinaryOp::Le => r.meet(Range::new(LEAST, o.hi)),
                    BinaryOp::Gt => r.meet(Range::new(o.lo + 1, MOST)),
                    BinaryOp::Ge => r.meet(Range::new(o.lo, MOST)),
                    BinaryOp::Eq => r.meet(o),
                    BinaryOp::Ne if o.lo == o.hi && o.lo == r.lo => {
                        r.meet(Range::new(r.lo + 1, r.hi))
                    }
                    BinaryOp::Ne if o.lo == o.hi && o.lo == r.hi => {
                        r.meet(Range::new(r.lo, r.hi - 1))
                    }
                    _ => Some(r),
                }
            }
            Shown::Fits { left, right, .. } if left != v && right != v => Some(r),
            Shown::Fits { op, left, right } => {
                let first = left == v;
                let o = other(if first { right } else { left })?;
                match op {
                    Exact::Add => r.meet(Range::new(LEAST - o.hi, MOST - o.lo)),
                    Exact::Sub if first => r.meet(Range::new(LEAST + o.lo, MOST + o.hi)),
                    Exact::Sub => r.meet(Range::new(o.lo - MOST, o.hi - LEAST)),
                    Exact::Mul if o.lo >= 1 => {
                        // `LEAST / lo` rounds up, as the bound does.
                        r.meet(Range::new(LEAST / o.lo, MOST / o.lo))
                    }
                    Exact::Mul => Some(r),
                }
            }
        }
    }

    /// The rounds `m`'s loop can complete.
    fn rounds(&self, m: &Moved) -> Option<i128> {
        let mut least: Option<i128> = None;
        for c in &m.counters {
            let start = self.joined(&c.starts)?;
            // No round is known to run yet.
            let Some(limit) = c.limit.map_or(Some(Range::ANY), |l| self.at(l, c.from)) else {
                return Some(0);
            };
            let mut most = c.most;
            if let Some((step, latch)) = c.step_value {
                let Some(step) = self.at(step, latch) else {
                    return Some(0);
                };
                if step.lo < 1 {
                    continue;
                }
                most = step.hi;
            }
            // A count that could wrap bounds nothing.
            let wraps = if c.up {
                limit.hi - 1 + most > MOST
            } else {
                limit.lo + 1 - most < LEAST
            };
            if wraps {
                continue;
            }
            let way = if c.up {
                limit.hi - start.lo
            } else {
                start.hi - limit.lo
            };
            let rounds = if way <= 0 {
                0
            } else {
                (way + c.step - 1) / c.step
            };
            least = Some(least.map_or(rounds, |l| l.min(rounds)));
        }
        Some(least.unwrap_or(MOST - LEAST))
    }

    fn joined(&self, incoming: &[(HirId, HirId)]) -> Option<Range> {
        incoming
            .iter()
            .filter(|(_, from)| self.runs(*from))
            .filter_map(|(v, from)| self.at(*v, *from))
            .reduce(Range::join)
    }

    fn phi_range(&mut self, v: HirId, block: HirId) -> Option<Range> {
        if let Some(m) = self.moved.get(&v) {
            let start = self.joined(&m.starts)?;
            let rounds = self.rounds(m)?;
            let after = |n: i128| {
                Range::new(
                    start.lo.saturating_add(m.by.lo.min(0).saturating_mul(n)),
                    start.hi.saturating_add(m.by.hi.max(0).saturating_mul(n)),
                )
            };
            // The adds of the last round fit as well, so none wraps.
            if after(rounds).fits() {
                let round = after((rounds - 1).max(0));
                let all = after(rounds);
                self.in_round.insert(v, round);
                return Some(all);
            }
            self.in_round.remove(&v);
        }
        let (_, p) = self.phis[&v];
        p.incoming
            .iter()
            .filter(|(_, from)| self.runs(*from))
            .filter_map(|(o, from)| {
                let edge = self.shown_by_edge(*from, block);
                self.at_with(*o, *from, &edge, 2)
            })
            .reduce(Range::join)
    }

    /// The range of the instruction's result `v`, `None` while an operand
    /// has none.
    fn computed_range(&self, v: HirId, block: HirId) -> Option<Range> {
        let inst = self.defs[&v].1;
        match inst {
            HirInstruction::Binary {
                op, left, right, ..
            } => {
                let l = self.at(*left, block)?;
                let r = self.at(*right, block)?;
                let arithmetic = match op {
                    BinaryOp::Add => Some(Exact::Add),
                    BinaryOp::Sub => Some(Exact::Sub),
                    BinaryOp::Mul => Some(Exact::Mul),
                    _ => None,
                };
                if let Some(op) = arithmetic {
                    let e = exact(op, l, r);
                    return Some(if e.fits() {
                        e
                    } else if self.passed(op, *left, *right, block) {
                        e.meet(Range::ANY).unwrap_or(Range::ANY)
                    } else {
                        Range::ANY
                    });
                }
                Some(bitwise(*op, l, r))
            }
            HirInstruction::Select {
                condition,
                true_val,
                false_val,
                ..
            } => {
                let arm = |v: HirId, truth: bool| {
                    let mut shown = Vec::new();
                    self.shown(*condition, truth, &mut shown);
                    self.at_with(v, block, &shown, 2)
                };
                match (arm(*true_val, true), arm(*false_val, false)) {
                    (Some(a), Some(b)) => Some(a.join(b)),
                    (a, b) => a.or(b),
                }
            }
            HirInstruction::Cast { op, operand, .. } => {
                let from = self.func.values.get(operand).map(|v| &v.ty)?;
                Some(match (op, from) {
                    (CastOp::ZExt | CastOp::SExt, HirType::Bool) => Range::new(0, 1),
                    (CastOp::ZExt, HirType::I8 | HirType::U8) => Range::new(0, 255),
                    (CastOp::ZExt, HirType::I16 | HirType::U16) => Range::new(0, 65535),
                    (CastOp::ZExt, HirType::I32 | HirType::U32) => Range::new(0, (1 << 32) - 1),
                    (CastOp::SExt, HirType::I8) => Range::new(-128, 127),
                    (CastOp::SExt, HirType::I16) => Range::new(-32768, 32767),
                    (CastOp::SExt, HirType::I32) => Range::new(-(1 << 31), (1 << 31) - 1),
                    _ => Range::ANY,
                })
            }
            _ => Some(Range::ANY),
        }
    }
}

/// No int yet: what nothing has been seen to compute.
const EMPTY: Range = Range { lo: 1, hi: 0 };

/// Whether the range of `inst`'s result is read off its operands.
fn computed(inst: &HirInstruction) -> bool {
    matches!(
        inst,
        HirInstruction::Binary {
            op: BinaryOp::Add
                | BinaryOp::Sub
                | BinaryOp::Mul
                | BinaryOp::Div
                | BinaryOp::Rem
                | BinaryOp::And
                | BinaryOp::Or
                | BinaryOp::Xor
                | BinaryOp::Shl
                | BinaryOp::Shr,
            ty: HirType::I64,
            ..
        } | HirInstruction::Select {
            ty: HirType::I64,
            ..
        } | HirInstruction::Cast {
            op: CastOp::ZExt | CastOp::SExt,
            ty: HirType::I64,
            ..
        }
    )
}

/// The range of `l op r` for the operators with no overflow test.
fn bitwise(op: BinaryOp, l: Range, r: Range) -> Range {
    let all_ones = |v: i128| (1i128 << (128 - v.leading_zeros())) - 1;
    match op {
        BinaryOp::Div if r.lo == r.hi && r.lo > 0 => Range::new(l.lo / r.lo, l.hi / r.lo),
        BinaryOp::Rem if r.lo > 0 => {
            let most = r.hi - 1;
            Range::new(
                if l.lo < 0 { (-most).max(l.lo) } else { 0 },
                if l.hi > 0 { most.min(l.hi) } else { 0 },
            )
        }
        BinaryOp::And if l.lo >= 0 || r.lo >= 0 => {
            let most = match (l.lo >= 0, r.lo >= 0) {
                (true, true) => l.hi.min(r.hi),
                (true, false) => l.hi,
                _ => r.hi,
            };
            Range::new(0, most)
        }
        BinaryOp::Or | BinaryOp::Xor if l.lo >= 0 && r.lo >= 0 => {
            Range::new(0, all_ones(l.hi | r.hi))
        }
        BinaryOp::Shr if r.lo == r.hi && (0..64).contains(&r.lo) => {
            Range::new(l.lo >> r.lo, l.hi >> r.lo)
        }
        BinaryOp::Shl if r.lo == r.hi && (0..63).contains(&r.lo) => {
            let e = exact(Exact::Mul, l, Range::new(1 << r.lo, 1 << r.lo));
            if e.fits() { e } else { Range::ANY }
        }
        _ => Range::ANY,
    }
}

/// `new`, grown from `old` round a loop, with the ends that moved taken on
/// to where they rest.
fn rested(old: Range, new: Range) -> Range {
    let hi = if new.hi > old.hi {
        RESTS
            .iter()
            .map(|b| (1i128 << b) - 1)
            .find(|r| *r >= new.hi)
            .unwrap_or(MOST)
    } else {
        new.hi
    };
    let lo = if new.lo < old.lo {
        RESTS
            .iter()
            .map(|b| -(1i128 << b))
            .find(|r| *r <= new.lo)
            .unwrap_or(LEAST)
    } else {
        new.lo
    };
    Range::new(lo, hi)
}

fn sides(s: &Shown) -> [HirId; 2] {
    match s {
        Shown::Compare { left, right, .. } | Shown::Fits { left, right, .. } => [*left, *right],
    }
}

/// The limit `shown` says `v` is short of, counting `up` or down.
fn short_of(shown: Shown, v: HirId, up: bool) -> Option<HirId> {
    let Shown::Compare {
        op,
        left,
        right,
        unsigned: false,
    } = shown
    else {
        return None;
    };
    let (op, limit) = if left == v {
        (op, right)
    } else {
        (swapped(op), left)
    };
    let short = if up { BinaryOp::Lt } else { BinaryOp::Gt };
    (op == short && limit != v).then_some(limit)
}

fn negated(op: BinaryOp) -> BinaryOp {
    match op {
        BinaryOp::Lt => BinaryOp::Ge,
        BinaryOp::Le => BinaryOp::Gt,
        BinaryOp::Gt => BinaryOp::Le,
        BinaryOp::Ge => BinaryOp::Lt,
        BinaryOp::Eq => BinaryOp::Ne,
        _ => BinaryOp::Eq,
    }
}

pub(crate) fn swapped(op: BinaryOp) -> BinaryOp {
    match op {
        BinaryOp::Lt => BinaryOp::Gt,
        BinaryOp::Le => BinaryOp::Ge,
        BinaryOp::Gt => BinaryOp::Lt,
        BinaryOp::Ge => BinaryOp::Le,
        other => other,
    }
}
