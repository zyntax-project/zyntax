//! One copy of each way out of a function.
//!
//! A test that raises is followed by a block that says so and returns. A
//! function with many such tests holds many blocks that do the same, and
//! every pass and every tier pays for each. Two blocks that end the
//! function with the same instructions on the same values become one, which
//! both tests branch to.
//!
//! Only ways out are merged: a block that returns, or one that goes on to
//! a block that does. Merging others would join paths a later pass or the
//! branch predictor tells apart.

use crate::hir::IdHashMap as HashMap;
use crate::hir::{
    HirBlock, HirCallable, HirConstant, HirFunction, HirId, HirInstruction, HirModule,
    HirTerminator, HirValueKind,
};

/// Longer blocks are compared with nothing.
const MAX_INSTRUCTIONS: usize = 8;

pub fn run_module(module: &mut HirModule) -> usize {
    module
        .functions_to_optimize()
        .filter(|f| !f.is_external)
        .map(run_function)
        .sum()
}

/// Merges the equal exits of `func`. Returns how many blocks that removed.
pub fn run_function(func: &mut HirFunction) -> usize {
    let mut merged = 0;
    // A merged block can leave two that went on to it equal.
    for _ in 0..3 {
        let into = equal_exits(func);
        if into.is_empty() {
            break;
        }
        merged += into.len();
        for (gone, _) in &into {
            func.blocks.shift_remove(gone);
        }
        for block in func.blocks.values_mut() {
            for target in block.terminator.targets() {
                if let Some(kept) = into.get(&target) {
                    block.terminator.retarget(target, *kept);
                }
            }
            for phi in &mut block.phis {
                phi.incoming.retain(|(_, from)| !into.contains_key(from));
            }
        }
        func.rebuild_cfg_edges();
    }
    merged
}

/// What tells most blocks apart without comparing them.
#[derive(PartialEq, Eq, Hash)]
struct Outline {
    instructions: usize,
    target: Option<HirId>,
    called: Option<HirId>,
}

/// Blocks to drop, each with the one that stands for it.
fn equal_exits(func: &HirFunction) -> HashMap<HirId, HirId> {
    let returns = |b: HirId| {
        func.blocks
            .get(&b)
            .is_some_and(|b| matches!(b.terminator, HirTerminator::Return { .. }))
    };
    let mut kept: HashMap<Outline, Vec<HirId>> = HashMap::default();
    let mut into: HashMap<HirId, HirId> = HashMap::default();
    for (id, block) in &func.blocks {
        if *id == func.entry_block
            || !block.phis.is_empty()
            || block.instructions.is_empty()
            || block.instructions.len() > MAX_INSTRUCTIONS
        {
            continue;
        }
        let target = match &block.terminator {
            HirTerminator::Return { .. } => None,
            HirTerminator::Branch { target } if returns(*target) => Some(*target),
            _ => continue,
        };
        let outline = Outline {
            instructions: block.instructions.len(),
            target,
            called: block.instructions.iter().find_map(|i| match i {
                HirInstruction::Call {
                    callee: HirCallable::Function(f),
                    ..
                } => Some(*f),
                _ => None,
            }),
        };
        let same = kept.entry(outline).or_default();
        match same.iter().find(|k| equal(func, &func.blocks[*k], block)) {
            Some(k) => {
                into.insert(*id, *k);
            }
            None => same.push(*id),
        }
    }
    into
}

/// Whether `a` and `b` do the same: each instruction of one on what the
/// other has in its place.
fn equal(func: &HirFunction, a: &HirBlock, b: &HirBlock) -> bool {
    let mut made: HashMap<HirId, HirId> = HashMap::default();
    for (x, y) in a.instructions.iter().zip(&b.instructions) {
        if !equal_instruction(func, &made, x, y) {
            return false;
        }
        match (x.result_id(), y.result_id()) {
            (Some(x), Some(y)) => {
                made.insert(x, y);
            }
            (None, None) => {}
            _ => return false,
        }
    }
    let same = |x: &HirId, y: &HirId| equal_value(func, &made, *x, *y);
    match (&a.terminator, &b.terminator) {
        (HirTerminator::Return { values: x }, HirTerminator::Return { values: y }) => {
            x.len() == y.len() && x.iter().zip(y).all(|(x, y)| same(x, y))
        }
        (HirTerminator::Branch { target }, HirTerminator::Branch { target: other }) => {
            target == other
                && func.blocks[target].phis.iter().all(|p| {
                    let from = |b: HirId| p.incoming.iter().find(|(_, f)| *f == b).map(|i| i.0);
                    match (from(a.id), from(b.id)) {
                        (Some(x), Some(y)) => same(&x, &y),
                        _ => false,
                    }
                })
        }
        _ => false,
    }
}

fn equal_value(func: &HirFunction, made: &HashMap<HirId, HirId>, x: HirId, y: HirId) -> bool {
    if let Some(made) = made.get(&x) {
        return *made == y;
    }
    if x == y {
        return true;
    }
    let (Some(x), Some(y)) = (func.values.get(&x), func.values.get(&y)) else {
        return false;
    };
    x.ty == y.ty
        && match (&x.kind, &y.kind) {
            (HirValueKind::Undef, HirValueKind::Undef) => true,
            (HirValueKind::Global(x), HirValueKind::Global(y)) => x == y,
            (HirValueKind::Constant(x), HirValueKind::Constant(y)) => match (x, y) {
                // By their bits: the two zeros are different floats.
                (HirConstant::F64(x), HirConstant::F64(y)) => x.to_bits() == y.to_bits(),
                (HirConstant::F32(x), HirConstant::F32(y)) => x.to_bits() == y.to_bits(),
                (HirConstant::Array(_) | HirConstant::Struct(_), _) => false,
                _ => x == y,
            },
            _ => false,
        }
}

fn equal_instruction(
    func: &HirFunction,
    made: &HashMap<HirId, HirId>,
    x: &HirInstruction,
    y: &HirInstruction,
) -> bool {
    use HirInstruction as I;
    let same = |x: &HirId, y: &HirId| equal_value(func, made, *x, *y);
    match (x, y) {
        (
            I::Call {
                callee: f,
                args: xs,
                type_args: tx,
                const_args: cx,
                is_tail: false,
                ..
            },
            I::Call {
                callee: g,
                args: ys,
                type_args: ty,
                const_args: cy,
                is_tail: false,
                ..
            },
        ) => {
            let callee = match (f, g) {
                (HirCallable::Function(f), HirCallable::Function(g)) => f == g,
                (HirCallable::Intrinsic(f), HirCallable::Intrinsic(g)) => f == g,
                (HirCallable::Symbol(f), HirCallable::Symbol(g)) => f == g,
                _ => false,
            };
            callee
                && tx == ty
                && cx.is_empty()
                && cy.is_empty()
                && xs.len() == ys.len()
                && xs.iter().zip(ys).all(|(x, y)| same(x, y))
        }
        (
            I::InsertValue {
                ty: tx,
                aggregate: ax,
                value: vx,
                indices: ix,
                ..
            },
            I::InsertValue {
                ty,
                aggregate: ay,
                value: vy,
                indices: iy,
                ..
            },
        ) => tx == ty && ix == iy && same(ax, ay) && same(vx, vy),
        (
            I::ExtractValue {
                ty: tx,
                aggregate: ax,
                indices: ix,
                ..
            },
            I::ExtractValue {
                ty,
                aggregate: ay,
                indices: iy,
                ..
            },
        ) => tx == ty && ix == iy && same(ax, ay),
        (
            I::Cast {
                op: ox,
                ty: tx,
                operand: x,
                ..
            },
            I::Cast {
                op, ty, operand: y, ..
            },
        ) => ox == op && tx == ty && same(x, y),
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hir::{HirFunctionSignature, HirType, HirValue};
    use zyntax_typed_ast::InternedString;

    /// A branch on the parameter to two ways out, each raising the float
    /// it is given.
    fn two_raises(raised: [f64; 2]) -> HirFunction {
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
        let mut f = HirFunction::new(InternedString::new_global("f"), signature);
        let value = |f: &mut HirFunction, ty, kind| {
            let id = HirId::new();
            f.values.insert(
                id,
                HirValue {
                    id,
                    ty,
                    kind,
                    span: None,
                },
            );
            id
        };
        let condition = value(
            &mut f,
            HirType::Bool,
            HirValueKind::Constant(HirConstant::Bool(true)),
        );
        let ways: Vec<HirId> = raised
            .iter()
            .map(|x| {
                let x = value(
                    &mut f,
                    HirType::F64,
                    HirValueKind::Constant(HirConstant::F64(*x)),
                );
                let mut block = HirBlock::new(HirId::new());
                block.instructions.push(HirInstruction::Call {
                    result: None,
                    callee: HirCallable::Symbol("raise".into()),
                    args: vec![x],
                    type_args: vec![],
                    const_args: vec![],
                    is_tail: false,
                });
                block.terminator = HirTerminator::Return { values: vec![] };
                let id = block.id;
                f.blocks.insert(id, block);
                id
            })
            .collect();
        f.blocks.get_mut(&f.entry_block).unwrap().terminator = HirTerminator::CondBranch {
            condition,
            true_target: ways[0],
            false_target: ways[1],
        };
        f.rebuild_cfg_edges();
        f
    }

    #[test]
    fn equal_raises_become_one() {
        let mut f = two_raises([1.0, 1.0]);
        assert_eq!(run_function(&mut f), 1);
        let targets = f.blocks[&f.entry_block].terminator.targets();
        assert!(targets.iter().all(|t| f.blocks.contains_key(t)));
        assert_eq!(f.blocks.len(), 2);
    }

    #[test]
    fn raises_of_the_two_zeros_stay_apart() {
        let mut f = two_raises([0.0, -0.0]);
        assert_eq!(run_function(&mut f), 0);
        assert_eq!(f.blocks.len(), 3);
    }
}
