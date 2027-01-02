//! Positions in a list, and how many a loop goes through.
//!
//! A position that is not there stops the program. The test for one is
//! written in line as a guard, a marker call followed by the call that says
//! what was wrong, and [`split_guards`] turns each into a branch once the
//! body is built. So a check is made wherever an expression may be, and
//! nothing that holds the block it is in has to follow it to another.

use super::*;
use crate::hir::{BinaryOp, CastOp, HirCallable};
use crate::string_intrinsics::LIST_INDEX_ERROR;
use zyntax_typed_ast::TypedNode;
use zyntax_typed_ast::typed_ast::TypedExpression;

/// Marks that the next instruction, a call that does not return, runs only
/// when the argument is false. No call of it is left in a built body.
const GUARD: &str = "zyntax_guard";

type Expr = TypedNode<TypedExpression>;

impl SsaBuilder {
    /// Stop the program through `symbol` unless `holds`.
    fn guard(&mut self, block: HirId, holds: HirId, symbol: &str, args: Vec<HirId>) {
        self.add_instruction(
            block,
            HirInstruction::Call {
                result: None,
                callee: HirCallable::Symbol(GUARD.to_string()),
                args: vec![holds],
                type_args: vec![],
                const_args: vec![],
                is_tail: false,
            },
        );
        self.call_intrinsic(block, symbol, args, HirType::I32);
    }

    /// Compare two words as unsigned ones, where a negative number lies
    /// past every length.
    fn emit_unsigned(&mut self, block: HirId, op: BinaryOp, left: HirId, right: HirId) -> HirId {
        let [left, right] = [left, right].map(|operand| {
            let result = self.create_value(HirType::U64, HirValueKind::Instruction);
            self.add_instruction(
                block,
                HirInstruction::Cast {
                    op: CastOp::Bitcast,
                    result,
                    ty: HirType::U64,
                    operand,
                },
            );
            result
        });
        self.emit_bin(block, op, &HirType::U64, left, right)
    }

    /// `index` as a position in `list`, which is checked to be one.
    pub(super) fn emit_list_position(
        &mut self,
        block: HirId,
        list: HirId,
        index: HirId,
    ) -> CompilerResult<HirId> {
        let Some((at, signed)) = self.word_of(block, index) else {
            return Err(crate::CompilerError::Lowering(
                "a position in a list has to be an integer of at most 64 bits".to_string(),
            ));
        };
        let len = self.list_len(block, list);
        let inside = self.emit_unsigned(block, BinaryOp::Lt, at, len);
        let signed = self.i32_const(signed as i32);
        self.guard(block, inside, LIST_INDEX_ERROR, vec![at, signed, len]);
        Ok(at)
    }

    /// How many elements a loop over `sequence` has to go through.
    pub(super) fn emit_loop_length(
        &mut self,
        block: HirId,
        sequence: &Expr,
        ty: &Type,
    ) -> CompilerResult<HirId> {
        if characters::is_text(ty) {
            return self.emit_string_char_count(block, sequence);
        }
        if self.is_indexed_list(ty) {
            return self.emit_list_count(block, sequence);
        }
        Err(patterns::refuse(
            sequence.span,
            format!(
                "cannot loop over a value of type {}: a loop goes over a range, a list or text",
                self.type_text(ty)
            ),
        ))
    }

    pub(super) fn i32_const(&mut self, value: i32) -> HirId {
        self.create_value(
            HirType::I32,
            HirValueKind::Constant(HirConstant::I32(value)),
        )
    }
}

/// Give each guard of `func` its branch: on to the rest of its block, or to
/// a block of the call after it. A block keeps its id for its first part.
pub(super) fn split_guards(func: &mut HirFunction) {
    let is_guard = |inst: &HirInstruction| {
        matches!(inst, HirInstruction::Call { callee: HirCallable::Symbol(name), .. }
            if name == GUARD)
    };
    let guarded: Vec<(HirId, Vec<usize>)> = func
        .blocks
        .iter()
        .filter_map(|(id, block)| {
            let at: Vec<usize> = block
                .instructions
                .iter()
                .enumerate()
                .filter_map(|(at, inst)| is_guard(inst).then_some(at))
                .collect();
            (!at.is_empty()).then_some((*id, at))
        })
        .collect();
    for (id, guards) in guarded {
        // From the last, so that each part is moved once.
        for at in guards.into_iter().rev() {
            split_guard(func, id, at);
        }
    }
}

fn split_guard(func: &mut HirFunction, id: HirId, at: usize) {
    let (rest, stop) = (HirId::new(), HirId::new());
    let Some(block) = func.blocks.get_mut(&id) else {
        return;
    };
    let mut tail = block.instructions.split_off(at).into_iter();
    let (Some(HirInstruction::Call { args, .. }), Some(report)) = (tail.next(), tail.next()) else {
        return;
    };
    let terminator = std::mem::replace(
        &mut block.terminator,
        HirTerminator::CondBranch {
            condition: args[0],
            true_target: rest,
            false_target: stop,
        },
    );
    let successors = std::mem::replace(&mut block.successors, vec![rest, stop]);

    for successor in &successors {
        if let Some(next) = func.blocks.get_mut(successor) {
            for from in &mut next.predecessors {
                if *from == id {
                    *from = rest;
                }
            }
            for (_, from) in next.phis.iter_mut().flat_map(|phi| &mut phi.incoming) {
                if *from == id {
                    *from = rest;
                }
            }
        }
    }

    let mut after = HirBlock::new(rest);
    after.instructions = tail.collect();
    after.terminator = terminator;
    after.successors = successors;
    after.predecessors = vec![id];
    let mut stopped = HirBlock::new(stop);
    stopped.instructions = vec![report];
    stopped.terminator = HirTerminator::Unreachable;
    stopped.predecessors = vec![id];
    func.blocks.insert(rest, after);
    func.blocks.insert(stop, stopped);
}
