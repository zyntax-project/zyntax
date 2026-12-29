//! Counted reduction loops replaced by their closed form behind a
//! version test.
//!
//! A loop of two blocks whose carried state is a counter stepped by one
//! and some accumulators, each advanced every iteration by values the
//! loop does not define:
//!
//! ```text
//!     i = i0; a = a0
//!     while i <= N { a = a + c1; a = a + c2; i = i + 1 }
//! ```
//!
//! runs `T = N - i0 + 1` times and leaves `a = a0 + T * (c1 + c2)` and
//! `i = i0 + T`. Stores whose address and value the loop does not
//! define, which the loop may carry (a line number kept in a global),
//! write the same bytes on every iteration, so one copy of them stands
//! for all.
//!
//! An integer accumulator wraps the same way in the loop and in the
//! closed form, so it needs no test. A float accumulator keeps the
//! serial result only when every partial sum is an exactly representable
//! integer. The version test reads the loop's inputs once, before it:
//!
//! ```text
//! -2^51 <= i0, N <= 2^51 and T >= 1
//! floor(x) == x                       for a0 and each c
//! |a0| + T * (|c1| + |c2|) <= 2^52    for each accumulator
//! ```
//!
//! and takes the closed form when all hold. Under them every partial sum
//! `a0 + k * c` and every sum inside one iteration is an integer of
//! magnitude at most 2^52, so serial addition and the closed form agree
//! to the bit, the sign of a zero included. The original loop stays as
//! the other branch of the test, so a fractional step, a value near the
//! limit, or an empty range runs as before.
//!
//! When every input is a constant the test is decided here, the loop is
//! removed and the closed form is constants; a test that fails is left
//! alone. Otherwise the test ends the preheader in a branch between the
//! fold block and the loop header. A second run takes that branch, which
//! ends at a block labelled for the fold, as a loop already versioned.
//!
//! Only loops of a header and one latch with one exit are taken. The
//! header holds the compare and nothing else; the latch holds the adds
//! and the invariant stores, so there is no load, call or other effect
//! to reorder. Values the loop defines and the code after it reads meet
//! in a phi at the exit block that dominates the read.

use crate::analysis::{DominatorTree, LoopForest, NaturalLoop};
use crate::hir::{
    BinaryOp, CastOp, HirBlock, HirCallable, HirConstant, HirFunction, HirId, HirInstruction,
    HirModule, HirPhi, HirTerminator, HirType, HirValue, HirValueKind, Intrinsic, UnaryOp,
};
use crate::hir::{IdHashMap as HashMap, IdHashSet as HashSet};
use indexmap::IndexMap;

/// Largest magnitude of a counter start or a bound the test accepts.
/// The trip count then fits an `i64` without wrapping and converts to
/// `f64` exactly.
const COUNT_LIMIT: i64 = 1 << 51;

/// Largest magnitude of a float partial sum that is still an exactly
/// representable integer, with a bit to spare for the test's own sums.
const EXACT_LIMIT: f64 = 4503599627370496.0;

/// Label of the block that holds the closed form.
const FOLD_LABEL: &str = "affine.fold";

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct AffineVersionStats {
    /// Loops removed, their inputs all constants.
    pub folded: usize,
    /// Loops given a version test.
    pub versioned: usize,
}

/// `ZYNTAX_DISABLE_AFFINE_VERSION=1` leaves every loop as it is; safe
/// to run with.
fn disabled() -> bool {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OFF.get_or_init(|| std::env::var_os("ZYNTAX_DISABLE_AFFINE_VERSION").is_some())
}

/// `ZYNTAX_TRACE_AFFINE_VERSION=1` prints each loop folded and why a
/// loop was kept; safe to run with.
fn trace() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("ZYNTAX_TRACE_AFFINE_VERSION").is_some())
}

pub fn run_module(module: &mut HirModule) -> AffineVersionStats {
    let mut total = AffineVersionStats::default();
    if disabled() {
        return total;
    }
    for func in module.functions_to_optimize() {
        if func.is_external {
            continue;
        }
        let s = run_function(func);
        total.folded += s.folded;
        total.versioned += s.versioned;
    }
    total
}

pub fn run_function(func: &mut HirFunction) -> AffineVersionStats {
    let mut stats = AffineVersionStats::default();
    let mut tried: HashSet<HirId> = HashSet::default();
    // A function with no loop to fold leaves exactly as it came, edge
    // lists included.
    let edges: Vec<(HirId, Vec<HirId>, Vec<HirId>)> = func
        .blocks
        .iter()
        .map(|(id, b)| (*id, b.predecessors.clone(), b.successors.clone()))
        .collect();
    loop {
        rebuild_cfg_edges(func);
        let dt = DominatorTree::of(func);
        let lf = LoopForest::detect(func, &dt);
        let next = lf.loops().iter().find(|lp| {
            !tried.contains(&lp.header)
                && lp.body.len() == 2
                && lf
                    .loops()
                    .iter()
                    .all(|other| other.header == lp.header || !lp.body.contains(&other.header))
        });
        let Some(lp) = next else { break };
        tried.insert(lp.header);
        let lp = lp.clone();
        match recognise(func, &dt, &lp) {
            Ok(plan) => {
                if apply(func, &lp, plan, &mut stats) {
                    if trace() {
                        eprintln!(
                            "[affine_version] {}: loop {:?} closed",
                            func.name.resolve_global().unwrap_or_default(),
                            lp.header
                        );
                    }
                } else if trace() {
                    eprintln!(
                        "[affine_version] {}: loop {:?} kept: its inputs fail the test",
                        func.name.resolve_global().unwrap_or_default(),
                        lp.header
                    );
                }
            }
            Err(why) => {
                if trace() {
                    eprintln!(
                        "[affine_version] {}: loop {:?} kept: {why}",
                        func.name.resolve_global().unwrap_or_default(),
                        lp.header
                    );
                }
            }
        }
    }
    if stats.folded + stats.versioned == 0 {
        for (id, preds, succs) in edges {
            if let Some(b) = func.blocks.get_mut(&id) {
                b.predecessors = preds;
                b.successors = succs;
            }
        }
    } else {
        rebuild_cfg_edges(func);
    }
    stats
}

/// An accumulator and what each iteration adds to it, in order.
struct Accumulator {
    phi: HirId,
    ty: HirType,
    init: HirId,
    /// The addend and whether it is subtracted.
    steps: Vec<(HirId, bool)>,
}

struct Plan {
    preheader: HirId,
    /// The preheader ends in a conditional branch; the loop's edge gets
    /// a block of its own for the test.
    split: bool,
    exit: HirId,
    counter: HirId,
    counter_init: HirId,
    bound: HirId,
    inclusive: bool,
    accumulators: Vec<Accumulator>,
    /// Carried values that are the same after any iteration: the phi and
    /// the value it holds from the first iteration on.
    held: Vec<(HirId, HirId)>,
    stores: Vec<HirInstruction>,
    /// Header phis read after the loop other than by an exit phi.
    merges: Vec<HirId>,
}

fn recognise(
    func: &HirFunction,
    dt: &DominatorTree,
    lp: &NaturalLoop,
) -> Result<Plan, &'static str> {
    if lp.latches.len() != 1 || lp.exits.len() != 1 {
        return Err("not one latch and one exit");
    }
    let header_id = lp.header;
    let latch_id = lp.latches[0];
    let exit = *lp.exits.iter().next().ok_or("no exit")?;
    if latch_id == header_id {
        return Err("a loop of one block");
    }
    let header = func.blocks.get(&header_id).ok_or("no header")?;
    let latch = func.blocks.get(&latch_id).ok_or("no latch")?;
    let HirTerminator::CondBranch {
        condition,
        true_target,
        false_target,
    } = header.terminator
    else {
        return Err("header does not end in a branch");
    };
    if true_target != latch_id || false_target != exit {
        return Err("header does not leave when its compare fails");
    }
    let [
        HirInstruction::Binary {
            op,
            result,
            left,
            right,
            ..
        },
    ] = &header.instructions[..]
    else {
        return Err("header holds more than its compare");
    };
    if *result != condition {
        return Err("header branch is not its compare");
    }
    let inclusive = match op {
        BinaryOp::Lt => false,
        BinaryOp::Le => true,
        _ => return Err("header compare is not a counted exit"),
    };
    let (counter, bound) = (*left, *right);
    if !matches!(&latch.terminator, HirTerminator::Branch { target } if *target == header_id) {
        return Err("latch does not branch back");
    }

    let mut inside: HashSet<HirId> = HashSet::default();
    let mut phi_tys: HashMap<HirId, HirType> = HashMap::default();
    for block in [header, latch] {
        for p in &block.phis {
            inside.insert(p.result);
        }
        for i in &block.instructions {
            if let Some(r) = i.result_id() {
                inside.insert(r);
            }
        }
    }
    for block in func.blocks.values() {
        for p in &block.phis {
            phi_tys.insert(p.result, p.ty.clone());
        }
    }
    let ty_of = |v: HirId| {
        func.values
            .get(&v)
            .map(|x| x.ty.clone())
            .or_else(|| phi_tys.get(&v).cloned())
    };
    if inside.contains(&bound) || ty_of(bound) != Some(HirType::I64) {
        return Err("bound varies or is not an i64");
    }

    let outside: Vec<HirId> = header
        .predecessors
        .iter()
        .copied()
        .filter(|p| !lp.body.contains(p))
        .collect();
    let [preheader] = outside[..] else {
        return Err("no unique preheader");
    };
    let is_fold = |b: HirId| {
        func.blocks.get(&b).is_some_and(|blk| {
            blk.label
                .as_ref()
                .is_some_and(|l| l.resolve_global().as_deref() == Some(FOLD_LABEL))
        })
    };
    let split = match func.blocks.get(&preheader).map(|b| &b.terminator) {
        Some(HirTerminator::Branch { target }) if *target == header_id => false,
        Some(HirTerminator::CondBranch {
            true_target,
            false_target,
            ..
        }) if (*true_target == header_id) != (*false_target == header_id) => {
            let other = if *true_target == header_id {
                *false_target
            } else {
                *true_target
            };
            if is_fold(other) {
                return Err("already versioned");
            }
            true
        }
        _ => return Err("preheader does not branch to the header alone"),
    };

    // Work nothing reads and that cannot trap is left behind when the
    // loop goes, so the loop's own readers are the others.
    let dead = dead_results(latch, header);
    let mut latch_defs: HashMap<HirId, &HirInstruction> = HashMap::default();
    let mut uses: HashMap<HirId, usize> = HashMap::default();
    for i in &latch.instructions {
        if i.result_id().is_some_and(|r| dead.contains(&r)) {
            continue;
        }
        if let Some(r) = i.result_id() {
            latch_defs.insert(r, i);
        }
        for o in i.operands() {
            *uses.entry(o).or_default() += 1;
        }
    }
    latch
        .terminator
        .for_each_operand(|o| *uses.entry(o).or_default() += 1);
    for p in &header.phis {
        for (v, from) in &p.incoming {
            if *from == latch_id {
                *uses.entry(*v).or_default() += 1;
            }
        }
    }

    let mut counter_init = None;
    let mut accumulators: Vec<Accumulator> = Vec::new();
    let mut held: Vec<(HirId, HirId)> = Vec::new();
    let mut accounted: HashSet<HirId> = HashSet::default();
    for phi in &header.phis {
        if phi.incoming.len() != 2 {
            return Err("a header phi without two edges");
        }
        let init = phi
            .incoming
            .iter()
            .find(|(_, from)| *from == preheader)
            .map(|(v, _)| *v)
            .ok_or("a header phi without the preheader edge")?;
        let next = phi
            .incoming
            .iter()
            .find(|(_, from)| *from == latch_id)
            .map(|(v, _)| *v)
            .ok_or("a header phi without the latch edge")?;
        if phi.result == counter {
            let Some(HirInstruction::Binary {
                op: BinaryOp::Add,
                left,
                right,
                ..
            }) = latch_defs.get(&next).copied()
            else {
                return Err("counter is not stepped by an add");
            };
            let step = if *left == counter { *right } else { *left };
            let one = matches!(
                func.values.get(&step).map(|v| &v.kind),
                Some(HirValueKind::Constant(HirConstant::I64(1)))
            );
            if !one || (*left != counter && *right != counter) || uses.get(&next) != Some(&1) {
                return Err("counter does not step by one");
            }
            if phi.ty != HirType::I64 {
                return Err("counter is not an i64");
            }
            accounted.insert(next);
            counter_init = Some(init);
        } else if next == phi.result {
            held.push((phi.result, init));
        } else if !inside.contains(&next) {
            held.push((phi.result, next));
        } else if latch_defs.contains_key(&next) {
            let (add, sub) = match phi.ty {
                HirType::F64 => (BinaryOp::FAdd, BinaryOp::FSub),
                HirType::I64 => (BinaryOp::Add, BinaryOp::Sub),
                _ => return Err("an accumulator that is neither an i64 nor an f64"),
            };
            let mut cur = next;
            let mut steps: Vec<(HirId, bool)> = Vec::new();
            while cur != phi.result {
                let Some(HirInstruction::Binary {
                    op, left, right, ..
                }) = latch_defs.get(&cur).copied()
                else {
                    return Err("an accumulator step that is not an add");
                };
                if uses.get(&cur) != Some(&1) {
                    return Err("a partial sum with another reader");
                }
                accounted.insert(cur);
                let continues = |v: HirId| v == phi.result || latch_defs.contains_key(&v);
                let invariant = |v: HirId| !inside.contains(&v) && ty_of(v) == Some(phi.ty.clone());
                let (prev, step, negated) = if *op == add {
                    if continues(*left) && invariant(*right) {
                        (*left, *right, false)
                    } else if continues(*right) && invariant(*left) {
                        (*right, *left, false)
                    } else {
                        return Err("an addend the loop defines");
                    }
                } else if *op == sub && continues(*left) && invariant(*right) {
                    (*left, *right, true)
                } else {
                    return Err("an accumulator step that is not an add");
                };
                steps.push((step, negated));
                cur = prev;
            }
            steps.reverse();
            accumulators.push(Accumulator {
                phi: phi.result,
                ty: phi.ty.clone(),
                init,
                steps,
            });
        } else {
            return Err("a carried value from the header");
        }
    }
    let counter_init = counter_init.ok_or("counter is not a header phi")?;

    let mut stores: Vec<HirInstruction> = Vec::new();
    for inst in &latch.instructions {
        if inst.result_id().is_some_and(|r| dead.contains(&r)) {
            continue;
        }
        match inst {
            HirInstruction::Store {
                value,
                ptr,
                volatile: false,
                ..
            } if !inside.contains(value) && !inside.contains(ptr) => stores.push(inst.clone()),
            _ => match inst.result_id() {
                Some(r) if accounted.contains(&r) => {}
                _ => return Err("work the closed form does not carry"),
            },
        }
    }

    let header_phi = |v: HirId| header.phis.iter().any(|p| p.result == v);
    let exit_block = func.blocks.get(&exit).ok_or("no exit block")?;
    for p in &exit_block.phis {
        for (v, from) in &p.incoming {
            if lp.body.contains(from)
                && (*from != header_id || (inside.contains(v) && !header_phi(*v)))
            {
                return Err("an exit phi reads a loop value it cannot close");
            }
        }
    }
    let mut merges: Vec<HirId> = Vec::new();
    let mut bad = false;
    for (b, block) in func.blocks.iter().filter(|(b, _)| !lp.body.contains(b)) {
        let mut note = |v: HirId, at: HirId| {
            if !inside.contains(&v) {
                return;
            }
            if !header_phi(v) || !dt.dominates(exit, at) {
                bad = true;
            } else if !merges.contains(&v) {
                merges.push(v);
            }
        };
        for p in &block.phis {
            for (v, from) in &p.incoming {
                if *b == exit && *from == header_id {
                    continue;
                }
                note(*v, *from);
            }
        }
        for i in &block.instructions {
            for o in i.operands() {
                note(o, *b);
            }
        }
        block.terminator.for_each_operand(|o| note(o, *b));
    }
    if bad {
        return Err("a loop value read where the exit does not dominate");
    }
    if !merges.is_empty() && exit_block.predecessors.len() != 1 {
        return Err("the exit has another way in");
    }

    Ok(Plan {
        preheader,
        split,
        exit,
        counter,
        counter_init,
        bound,
        inclusive,
        accumulators,
        held,
        stores,
        merges,
    })
}

/// The results of the latch's instructions that nothing live reads and
/// that have no effect: not a store, a call, a load or a division.
fn dead_results(latch: &HirBlock, header: &HirBlock) -> HashSet<HirId> {
    let pure = |i: &HirInstruction| {
        i.result_id().is_some()
            && match i {
                HirInstruction::Binary { op, .. } => !matches!(op, BinaryOp::Div | BinaryOp::Rem),
                HirInstruction::Cast { .. }
                | HirInstruction::Unary { .. }
                | HirInstruction::Select { .. }
                | HirInstruction::GetElementPtr { .. }
                | HirInstruction::ExtractValue { .. }
                | HirInstruction::InsertValue { .. } => true,
                _ => false,
            }
    };
    let defined: HashMap<HirId, usize> = latch
        .instructions
        .iter()
        .enumerate()
        .filter_map(|(n, i)| Some((i.result_id()?, n)))
        .collect();
    let mut live = vec![false; latch.instructions.len()];
    let mut stack: Vec<usize> = Vec::new();
    let mut mark = |v: HirId, live: &mut Vec<bool>, stack: &mut Vec<usize>| {
        if let Some(&n) = defined.get(&v)
            && !live[n]
        {
            live[n] = true;
            stack.push(n);
        }
    };
    for (n, i) in latch.instructions.iter().enumerate() {
        if !pure(i) && !live[n] {
            live[n] = true;
            stack.push(n);
        }
    }
    let mut roots: Vec<HirId> = Vec::new();
    latch.terminator.for_each_operand(|o| roots.push(o));
    for p in &header.phis {
        roots.extend(
            p.incoming
                .iter()
                .filter(|(_, from)| *from == latch.id)
                .map(|(v, _)| *v),
        );
    }
    for v in roots {
        mark(v, &mut live, &mut stack);
    }
    while let Some(n) = stack.pop() {
        for o in latch.instructions[n].operands() {
            mark(o, &mut live, &mut stack);
        }
    }
    latch
        .instructions
        .iter()
        .enumerate()
        .filter(|(n, _)| !live[*n])
        .filter_map(|(_, i)| i.result_id())
        .collect()
}

/// Builds the version test and the closed form. An operation on
/// constants is done here, with the semantics the backends give it, so a
/// loop of constants comes out as constants.
struct Emit<'a> {
    func: &'a mut HirFunction,
    out: Vec<HirInstruction>,
}

impl Emit<'_> {
    fn value(&mut self, ty: HirType, kind: HirValueKind) -> HirId {
        let id = HirId::new();
        self.func.values.insert(
            id,
            HirValue {
                id,
                ty,
                kind,
                span: None,
            },
        );
        id
    }

    fn constant(&self, id: HirId) -> Option<&HirConstant> {
        match &self.func.values.get(&id)?.kind {
            HirValueKind::Constant(c) => Some(c),
            _ => None,
        }
    }

    fn c_i64(&self, id: HirId) -> Option<i64> {
        match self.constant(id)? {
            HirConstant::I64(n) => Some(*n),
            _ => None,
        }
    }

    fn c_f64(&self, id: HirId) -> Option<f64> {
        match self.constant(id)? {
            HirConstant::F64(x) => Some(*x),
            _ => None,
        }
    }

    fn c_bool(&self, id: HirId) -> Option<bool> {
        match self.constant(id)? {
            HirConstant::Bool(b) => Some(*b),
            _ => None,
        }
    }

    fn i64(&mut self, n: i64) -> HirId {
        self.value(HirType::I64, HirValueKind::Constant(HirConstant::I64(n)))
    }

    fn f64(&mut self, x: f64) -> HirId {
        self.value(HirType::F64, HirValueKind::Constant(HirConstant::F64(x)))
    }

    fn bool(&mut self, b: bool) -> HirId {
        self.value(HirType::Bool, HirValueKind::Constant(HirConstant::Bool(b)))
    }

    fn binary(
        &mut self,
        op: BinaryOp,
        ty: HirType,
        result_ty: HirType,
        l: HirId,
        r: HirId,
    ) -> HirId {
        let result = self.value(result_ty, HirValueKind::Instruction);
        self.out.push(HirInstruction::Binary {
            op,
            result,
            ty,
            left: l,
            right: r,
        });
        result
    }

    fn int(&mut self, op: BinaryOp, l: HirId, r: HirId) -> HirId {
        if let (Some(a), Some(b)) = (self.c_i64(l), self.c_i64(r)) {
            let n = match op {
                BinaryOp::Add => a.wrapping_add(b),
                BinaryOp::Sub => a.wrapping_sub(b),
                _ => a.wrapping_mul(b),
            };
            return self.i64(n);
        }
        self.binary(op, HirType::I64, HirType::I64, l, r)
    }

    fn icmp(&mut self, op: BinaryOp, l: HirId, r: HirId) -> HirId {
        if let (Some(a), Some(b)) = (self.c_i64(l), self.c_i64(r)) {
            let t = match op {
                BinaryOp::Ge => a >= b,
                _ => a <= b,
            };
            return self.bool(t);
        }
        self.binary(op, HirType::I64, HirType::Bool, l, r)
    }

    fn float(&mut self, op: BinaryOp, l: HirId, r: HirId) -> HirId {
        if let (Some(a), Some(b)) = (self.c_f64(l), self.c_f64(r)) {
            let x = match op {
                BinaryOp::FAdd => a + b,
                BinaryOp::FSub => a - b,
                _ => a * b,
            };
            return self.f64(x);
        }
        self.binary(op, HirType::F64, HirType::F64, l, r)
    }

    fn fcmp(&mut self, op: BinaryOp, l: HirId, r: HirId) -> HirId {
        if let (Some(a), Some(b)) = (self.c_f64(l), self.c_f64(r)) {
            let t = match op {
                BinaryOp::FEq => a == b,
                _ => a <= b,
            };
            return self.bool(t);
        }
        self.binary(op, HirType::F64, HirType::Bool, l, r)
    }

    fn and(&mut self, l: HirId, r: HirId) -> HirId {
        match (self.c_bool(l), self.c_bool(r)) {
            (Some(false), _) => l,
            (_, Some(false)) => r,
            (Some(true), _) => r,
            (_, Some(true)) => l,
            _ => self.binary(BinaryOp::And, HirType::Bool, HirType::Bool, l, r),
        }
    }

    fn negate(&mut self, x: HirId) -> HirId {
        if let Some(a) = self.c_f64(x) {
            return self.f64(-a);
        }
        let result = self.value(HirType::F64, HirValueKind::Instruction);
        self.out.push(HirInstruction::Unary {
            op: UnaryOp::FNeg,
            result,
            ty: HirType::F64,
            operand: x,
        });
        result
    }

    fn intrinsic(&mut self, which: Intrinsic, x: HirId) -> HirId {
        let result = self.value(HirType::F64, HirValueKind::Instruction);
        self.out.push(HirInstruction::Call {
            result: Some(result),
            callee: HirCallable::Intrinsic(which),
            args: vec![x],
            type_args: vec![],
            const_args: vec![],
            is_tail: false,
        });
        result
    }

    fn abs(&mut self, x: HirId) -> HirId {
        match self.c_f64(x) {
            Some(a) => self.f64(a.abs()),
            None => self.intrinsic(Intrinsic::Fabs, x),
        }
    }

    fn floor(&mut self, x: HirId) -> HirId {
        match self.c_f64(x) {
            Some(a) => self.f64(a.floor()),
            None => self.intrinsic(Intrinsic::Floor, x),
        }
    }

    fn to_float(&mut self, x: HirId) -> HirId {
        if let Some(n) = self.c_i64(x) {
            return self.f64(n as f64);
        }
        let result = self.value(HirType::F64, HirValueKind::Instruction);
        self.out.push(HirInstruction::Cast {
            op: CastOp::SiToFp,
            result,
            ty: HirType::F64,
            operand: x,
        });
        result
    }

    /// `x` is an integer: `floor(x) == x`, false for a NaN.
    fn integral(&mut self, x: HirId) -> HirId {
        let below = self.floor(x);
        self.fcmp(BinaryOp::FEq, below, x)
    }
}

/// Fold the loop. Returns false, with the function untouched, when the
/// inputs are constants that fail the test.
fn apply(
    func: &mut HirFunction,
    lp: &NaturalLoop,
    plan: Plan,
    stats: &mut AffineVersionStats,
) -> bool {
    let header_id = lp.header;
    let exit = plan.exit;
    let mut e = Emit {
        func: &mut *func,
        out: Vec::new(),
    };

    // The test.
    let mut ok = e.bool(true);
    let limit = e.i64(COUNT_LIMIT);
    let negative_limit = e.i64(-COUNT_LIMIT);
    for v in [plan.counter_init, plan.bound] {
        let low = e.icmp(BinaryOp::Ge, v, negative_limit);
        ok = e.and(ok, low);
        let high = e.icmp(BinaryOp::Le, v, limit);
        ok = e.and(ok, high);
    }
    let one = e.i64(1);
    let span = e.int(BinaryOp::Sub, plan.bound, plan.counter_init);
    let trips = if plan.inclusive {
        e.int(BinaryOp::Add, span, one)
    } else {
        span
    };
    let some = e.icmp(BinaryOp::Ge, trips, one);
    ok = e.and(ok, some);
    let exact = e.f64(EXACT_LIMIT);
    let any_float = plan.accumulators.iter().any(|a| a.ty == HirType::F64);
    let trips_f = if any_float { e.to_float(trips) } else { trips };
    let mut integral: HashMap<HirId, HirId> = HashMap::default();
    for acc in plan.accumulators.iter().filter(|a| a.ty == HirType::F64) {
        let mut inputs = vec![acc.init];
        inputs.extend(acc.steps.iter().map(|(c, _)| *c));
        for v in inputs {
            if !integral.contains_key(&v) {
                let t = e.integral(v);
                integral.insert(v, t);
            }
            ok = e.and(ok, integral[&v]);
        }
        let mut sum = None;
        for (c, _) in &acc.steps {
            let m = e.abs(*c);
            sum = Some(match sum {
                Some(s) => e.float(BinaryOp::FAdd, s, m),
                None => m,
            });
        }
        let sum = sum.expect("an accumulator has a step");
        let reach = e.float(BinaryOp::FMul, trips_f, sum);
        let start = e.abs(acc.init);
        let top = e.float(BinaryOp::FAdd, start, reach);
        let fits = e.fcmp(BinaryOp::FLe, top, exact);
        ok = e.and(ok, fits);
    }
    if e.c_bool(ok) == Some(false) {
        return false;
    }
    let test = std::mem::take(&mut e.out);

    // The closed form.
    let mut closed: HashMap<HirId, HirId> = HashMap::default();
    closed.insert(plan.counter, e.int(BinaryOp::Add, plan.counter_init, trips));
    for acc in &plan.accumulators {
        let float = acc.ty == HirType::F64;
        let (add, sub, mul) = if float {
            (BinaryOp::FAdd, BinaryOp::FSub, BinaryOp::FMul)
        } else {
            (BinaryOp::Add, BinaryOp::Sub, BinaryOp::Mul)
        };
        let mut per_trip: Option<HirId> = None;
        for (c, negated) in &acc.steps {
            per_trip = Some(match (per_trip, *negated) {
                (None, false) => *c,
                (None, true) if float => e.negate(*c),
                (None, true) => {
                    let zero = e.i64(0);
                    e.int(BinaryOp::Sub, zero, *c)
                }
                (Some(p), false) if float => e.float(add, p, *c),
                (Some(p), true) if float => e.float(sub, p, *c),
                (Some(p), false) => e.int(add, p, *c),
                (Some(p), true) => e.int(sub, p, *c),
            });
        }
        let Some(per_trip) = per_trip else { continue };
        let value = if float {
            let reach = e.float(mul, trips_f, per_trip);
            e.float(add, acc.init, reach)
        } else {
            let reach = e.int(mul, trips, per_trip);
            e.int(add, acc.init, reach)
        };
        closed.insert(acc.phi, value);
    }
    for (phi, value) in &plan.held {
        closed.insert(*phi, *value);
    }
    let fold_code = std::mem::take(&mut e.out);
    let decided = e.c_bool(ok) == Some(true);

    // The loop's edge gets a block for the test when the preheader
    // chooses between two blocks.
    let mut preheader = plan.preheader;
    if plan.split {
        let edge = HirId::new();
        let mut block = HirBlock::new(edge);
        block.terminator = HirTerminator::Branch { target: header_id };
        func.blocks.insert(edge, block);
        func.blocks
            .get_mut(&preheader)
            .unwrap()
            .terminator
            .retarget(header_id, edge);
        for p in &mut func.blocks.get_mut(&header_id).unwrap().phis {
            for (_, from) in &mut p.incoming {
                if *from == preheader {
                    *from = edge;
                }
            }
        }
        preheader = edge;
    }

    let fold = HirId::new();
    let mut block = HirBlock::new(fold);
    block.label = Some(zyntax_typed_ast::InternedString::new_global(FOLD_LABEL));
    block.instructions = fold_code;
    block.instructions.extend(plan.stores);
    block.terminator = HirTerminator::Branch { target: exit };
    func.blocks.insert(fold, block);

    for p in &mut func.blocks.get_mut(&exit).unwrap().phis {
        let extra: Vec<(HirId, HirId)> = p
            .incoming
            .iter()
            .filter(|(_, from)| *from == header_id)
            .map(|(v, _)| (closed.get(v).copied().unwrap_or(*v), fold))
            .collect();
        p.incoming.extend(extra);
    }

    if decided {
        // The loop cannot run again: the fold block replaces it.
        let subs: IndexMap<HirId, HirId> = closed.iter().map(|(k, v)| (*k, *v)).collect();
        for (b, blk) in func.blocks.iter_mut() {
            if lp.body.contains(b) {
                continue;
            }
            for inst in &mut blk.instructions {
                inst.replace_uses(&subs);
            }
            blk.terminator.replace_uses(&subs);
            for p in &mut blk.phis {
                for (v, from) in &mut p.incoming {
                    if !lp.body.contains(from)
                        && let Some(n) = subs.get(v)
                    {
                        *v = *n;
                    }
                }
            }
        }
        for p in &mut func.blocks.get_mut(&exit).unwrap().phis {
            p.incoming.retain(|(_, from)| *from != header_id);
        }
        func.blocks.get_mut(&preheader).unwrap().terminator =
            HirTerminator::Branch { target: fold };
        for b in &lp.body {
            func.blocks.shift_remove(b);
        }
        stats.folded += 1;
        return true;
    }

    rebuild_cfg_edges(func);
    let dt = DominatorTree::of(func);
    for v in &plan.merges {
        let ty = func
            .blocks
            .values()
            .flat_map(|b| b.phis.iter())
            .find(|p| p.result == *v)
            .map(|p| p.ty.clone())
            .unwrap_or(HirType::I64);
        let merged = HirId::new();
        func.values.insert(
            merged,
            HirValue {
                id: merged,
                ty: ty.clone(),
                kind: HirValueKind::Instruction,
                span: None,
            },
        );
        let subst: IndexMap<HirId, HirId> = [(*v, merged)].into_iter().collect();
        let outside: Vec<HirId> = func
            .blocks
            .keys()
            .copied()
            .filter(|b| !lp.body.contains(b))
            .collect();
        for b in outside {
            let dominated = dt.dominates(exit, b);
            let blk = func.blocks.get_mut(&b).unwrap();
            for p in &mut blk.phis {
                for (val, from) in &mut p.incoming {
                    if *val == *v && !lp.body.contains(from) && dt.dominates(exit, *from) {
                        *val = merged;
                    }
                }
            }
            if dominated {
                for inst in &mut blk.instructions {
                    inst.replace_uses(&subst);
                }
                blk.terminator.replace_uses(&subst);
            }
        }
        let value = closed.get(v).copied().unwrap_or(*v);
        func.blocks.get_mut(&exit).unwrap().phis.push(HirPhi {
            result: merged,
            ty,
            incoming: vec![(*v, header_id), (value, fold)],
        });
    }
    let pre = func.blocks.get_mut(&preheader).unwrap();
    pre.instructions.extend(test);
    pre.terminator = HirTerminator::CondBranch {
        condition: ok,
        true_target: fold,
        false_target: header_id,
    };
    stats.versioned += 1;
    true
}

/// Rebuild every block's predecessor and successor lists from the
/// terminators, which are what the passes keep current.
fn rebuild_cfg_edges(func: &mut HirFunction) {
    let mut preds: HashMap<HirId, Vec<HirId>> = HashMap::default();
    let mut succs: HashMap<HirId, Vec<HirId>> = HashMap::default();
    for (id, block) in &func.blocks {
        let mut targets = block.terminator.targets();
        targets.dedup();
        for t in &targets {
            let p = preds.entry(*t).or_default();
            if !p.contains(id) {
                p.push(*id);
            }
        }
        succs.insert(*id, targets);
    }
    for (id, block) in func.blocks.iter_mut() {
        block.predecessors = preds.remove(id).unwrap_or_default();
        block.successors = succs.remove(id).unwrap_or_default();
    }
}
