//! What every backend takes for granted of a function's SSA form.

use std::collections::{HashMap, HashSet};

use crate::analysis::DominatorTree;
use crate::hir::{HirFunction, HirId, HirInstruction, HirValueKind};

/// Everything wrong with `func`: reads that no definition reaches, then
/// joins whose phis do not name their predecessors.
pub fn faults(func: &HirFunction) -> Vec<String> {
    let mut found = use_faults(func);
    found.extend(join_faults(func));
    found
}

/// Every operand must have a definition (a parameter, a constant, a phi or
/// an instruction result) on every way to where it is read.
pub fn use_faults(func: &HirFunction) -> Vec<String> {
    let mut shape = func.clone();
    shape.rebuild_cfg_edges();
    let dt = DominatorTree::of(&shape);
    // Where each result is made, and how far into the block. A phi is made
    // ahead of its block's instructions.
    let mut made: HashMap<HirId, (HirId, usize)> = HashMap::new();
    for (bid, b) in &func.blocks {
        made.extend(b.phis.iter().map(|p| (p.result, (*bid, 0))));
        for (n, inst) in b.instructions.iter().enumerate() {
            made.extend(inst.result_id().map(|r| (r, (*bid, n + 1))));
        }
    }
    let mut found = Vec::new();
    let mut read = |what: &str, id: HirId, at: HirId, n: usize| {
        if func
            .values
            .get(&id)
            .is_some_and(|v| !matches!(v.kind, HirValueKind::Instruction))
        {
            return;
        }
        // What nothing reaches may read what it likes.
        if dt.rpo_position(at).is_none() {
            return;
        }
        let Some(&(block, from)) = made.get(&id) else {
            found.push(format!("reads {id:?} in {what}, which nothing defines"));
            return;
        };
        let before = if block == at {
            from < n
        } else {
            dt.dominates(block, at)
        };
        if !before {
            found.push(format!("reads {id:?} in {what}, which a way there skips"));
        }
    };
    for (bid, b) in &func.blocks {
        for p in &b.phis {
            for (v, from) in &p.incoming {
                read(&format!("a phi of {bid:?}"), *v, *from, usize::MAX);
            }
        }
        for (n, inst) in b.instructions.iter().enumerate() {
            let named = names(inst);
            inst.for_each_operand(|id| {
                if !named.contains(&id) {
                    read(&format!("`{inst:?}` of {bid:?}"), id, *bid, n + 1);
                }
            });
        }
        let what = format!("the terminator of {bid:?}");
        b.terminator
            .for_each_operand(|id| read(&what, id, *bid, usize::MAX));
    }
    found
}

/// The operands of `inst` that are not values: the functions, tables, effects,
/// handlers and blocks it names.
fn names(inst: &HirInstruction) -> Vec<HirId> {
    match inst {
        HirInstruction::CreateClosure { function, .. } => vec![*function],
        HirInstruction::CreateTraitObject { vtable_id, .. } => vec![*vtable_id],
        HirInstruction::UpcastTraitObject {
            super_vtable_id, ..
        } => vec![*super_vtable_id],
        HirInstruction::PerformEffect { effect_id, .. } => vec![*effect_id],
        HirInstruction::HandleEffect {
            handler_id,
            body_block,
            continuation_block,
            ..
        } => vec![*handler_id, *body_block, *continuation_block],
        HirInstruction::AbortEffect { handler_scope, .. } => vec![*handler_scope],
        _ => Vec::new(),
    }
}

/// Every phi must have one operand for each predecessor of its block, and
/// none for a block that is not one.
pub fn join_faults(func: &HirFunction) -> Vec<String> {
    let mut before: HashMap<HirId, HashSet<HirId>> = HashMap::new();
    for (bid, b) in &func.blocks {
        b.terminator.for_each_target(|t| {
            before.entry(t).or_default().insert(*bid);
        });
    }
    let none = HashSet::new();
    let mut found = Vec::new();
    for (bid, b) in &func.blocks {
        let preds = before.get(bid).unwrap_or(&none);
        for p in &b.phis {
            let result = p.result;
            let mut named = HashSet::new();
            for (_, from) in &p.incoming {
                if !named.insert(*from) {
                    found.push(format!("phi {result:?} of {bid:?} names {from:?} twice"));
                } else if !preds.contains(from) {
                    found.push(format!(
                        "phi {result:?} of {bid:?} names {from:?}, which does not branch to it"
                    ));
                }
            }
            for from in preds.difference(&named) {
                found.push(format!(
                    "phi {result:?} of {bid:?} has no operand for {from:?}"
                ));
            }
        }
    }
    found
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hir::{HirBlock, HirConstant, HirFunctionSignature, HirPhi, HirTerminator, HirType};
    use zyntax_typed_ast::InternedString;

    /// A loop that keeps one value: the function and the block of its phi.
    fn counted() -> (HirFunction, HirId) {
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
        let start = f.create_value(HirType::I64, HirValueKind::Constant(HirConstant::I64(0)));
        let kept = f.create_value(HirType::I64, HirValueKind::Instruction);
        let again = f.create_value(
            HirType::Bool,
            HirValueKind::Constant(HirConstant::Bool(true)),
        );
        let (entry, header, exit) = (f.entry_block, HirId::new(), HirId::new());
        let mut block = HirBlock::new(header);
        block.phis.push(HirPhi {
            result: kept,
            ty: HirType::I64,
            incoming: vec![(start, entry), (kept, header)],
        });
        block.terminator = HirTerminator::CondBranch {
            condition: again,
            true_target: header,
            false_target: exit,
        };
        f.blocks.insert(header, block);
        let mut last = HirBlock::new(exit);
        last.terminator = HirTerminator::Return { values: vec![] };
        f.blocks.insert(exit, last);
        f.blocks.get_mut(&entry).unwrap().terminator = HirTerminator::Branch { target: header };
        (f, header)
    }

    #[test]
    fn a_loop_that_names_both_ways_in_has_no_fault() {
        assert_eq!(faults(&counted().0), Vec::<String>::new());
    }

    #[test]
    fn a_join_without_an_operand_for_a_predecessor_is_a_fault() {
        let (mut f, header) = counted();
        f.blocks[&header].phis[0].incoming.pop();
        let found = faults(&f);
        assert_eq!(found.len(), 1, "{found:?}");
        assert!(found[0].contains("has no operand for"), "{found:?}");
    }

    #[test]
    fn an_operand_from_a_block_that_does_not_branch_here_is_a_fault() {
        let (mut f, header) = counted();
        f.blocks[&header].phis[0].incoming[1].1 = HirId::new();
        assert!(
            join_faults(&f)
                .iter()
                .any(|fault| fault.contains("does not branch to it"))
        );
    }

    #[test]
    fn an_operand_nothing_defines_is_a_fault() {
        let (mut f, header) = counted();
        f.blocks[&header].phis[0].incoming[0].0 = HirId::new();
        let found = faults(&f);
        assert_eq!(found.len(), 1, "{found:?}");
        assert!(found[0].contains("which nothing defines"), "{found:?}");
    }
}
