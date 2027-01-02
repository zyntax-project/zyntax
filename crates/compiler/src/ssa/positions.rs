//! Positions in a list, and the part of a list or of text between two.
//!
//! A position that is not there stops the program. The test for one is
//! written in line as a guard, a marker call followed by the call that says
//! what was wrong, and [`split_guards`] turns each into a branch once the
//! body is built. So a check is made wherever an expression may be, and
//! nothing that holds the block it is in has to follow it to another.

use super::*;
use crate::hir::{BinaryOp, CastOp, HirCallable, Intrinsic};
use crate::string_intrinsics::{
    LIST_INDEX_ERROR, SLICE_ERROR, SLICE_STEP_ERROR, STRING_CHAR_COUNT, STRING_SLICE, slice_flags,
};
use zyntax_typed_ast::typed_ast::TypedExpression;
use zyntax_typed_ast::{Span, TypedNode};

/// Marks that the next instruction, a call that does not return, runs only
/// when the argument is false. No call of it is left in a built body.
const GUARD: &str = "zyntax_guard";

type Expr = TypedNode<TypedExpression>;

/// What a slice takes: where it starts and ends, and every how many.
#[derive(Clone, Copy)]
pub(super) struct Part<'a> {
    pub start: Option<&'a Expr>,
    pub end: Option<&'a Expr>,
    /// Whether `end` is the last one taken, and not the one after it.
    pub inclusive: bool,
    pub step: Option<&'a Expr>,
}

impl<'a> Part<'a> {
    /// The part an index expression asks for, when it asks for one.
    pub(super) fn of_index(index: &'a Expr) -> Option<Self> {
        let TypedExpression::Range(range) = &index.node else {
            return None;
        };
        Some(Self {
            start: range.start.as_deref(),
            end: range.end.as_deref(),
            inclusive: range.inclusive,
            step: None,
        })
    }
}

impl SsaBuilder {
    /// The type of a part of a value of type `ty`, when it has parts.
    pub(super) fn part_type(&self, ty: &Type) -> Option<Type> {
        match ty {
            Type::Array {
                element_type,
                nullability,
                ..
            } => Some(Type::Array {
                element_type: element_type.clone(),
                size: None,
                nullability: *nullability,
            }),
            ty if characters::is_text(ty) || self.is_named_list(ty) => Some(ty.clone()),
            _ => None,
        }
    }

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

    /// One bound of a slice, as a word.
    fn emit_bound(&mut self, block: &mut HirId, bound: &Expr) -> CompilerResult<(HirId, bool)> {
        let value = self.translate_operand(block, bound)?;
        self.word_of(*block, value).ok_or_else(|| {
            patterns::refuse(
                bound.span,
                "a bound of a slice has to be an integer of at most 64 bits",
            )
        })
    }

    /// A new list, or new text, of the elements of `object` that `part`
    /// takes.
    pub(super) fn emit_slice(
        &mut self,
        started: HirId,
        object: &Expr,
        part: Part<'_>,
        span: Span,
    ) -> CompilerResult<HirId> {
        use BinaryOp as B;
        let word = HirType::I64;
        let ty = self.resolve_expr_type(object);
        let text = characters::is_text(&ty);
        let element = self.declared_element_type(&ty);
        if !text && element.is_none() {
            return Err(patterns::refuse(
                span,
                format!("a value of type {} has no slices", self.type_text(&ty)),
            ));
        }

        let mut block = started;
        let source = self.translate_operand(&mut block, object)?;
        let start = match part.start {
            Some(start) => self.emit_bound(&mut block, start)?,
            None => (self.i64_const(0), true),
        };
        let given_end = match part.end {
            Some(end) => Some(self.emit_bound(&mut block, end)?),
            None => None,
        };
        let step = match part.step {
            Some(step) => Some(self.emit_bound(&mut block, step)?),
            None => None,
        };
        let len = if text {
            self.call_intrinsic(block, STRING_CHAR_COUNT, vec![source], word.clone())
        } else {
            self.list_len(block, source)
        };

        let (start, start_signed) = start;
        let (end, end_signed) = given_end.unwrap_or((len, true));
        let inclusive = part.inclusive && given_end.is_some();
        let upper = if inclusive { B::Lt } else { B::Le };
        let inside = self.emit_unsigned(block, upper, end, len);
        let ordered = self.emit_unsigned(block, B::Le, start, end);
        let both = self.emit_bin(block, B::And, &HirType::Bool, ordered, inside);
        let flags = self.i32_const(slice_flags(start_signed, end_signed, inclusive, text));
        self.guard(block, both, SLICE_ERROR, vec![start, end, flags, len]);
        let one = self.i64_const(1);
        let end = if inclusive {
            self.emit_bin(block, B::Add, &word, end, one)
        } else {
            end
        };
        let zero = self.i64_const(0);
        let step = match step {
            Some((step, signed)) => {
                let positive = self.emit_bin(block, B::Gt, &word, step, zero);
                let signed = self.i32_const(signed as i32);
                self.guard(block, positive, SLICE_STEP_ERROR, vec![step, signed]);
                (self.const_integer_index(step) != Some(1)).then_some(step)
            }
            None => None,
        };

        let slice = match element.filter(|_| !text) {
            None => {
                let args = vec![source, start, end, step.unwrap_or(one)];
                let ty = HirType::Ptr(Arc::new(HirType::I8));
                self.call_intrinsic(block, STRING_SLICE, args, ty)
            }
            Some(element) => self.emit_list_part(&mut block, source, &element, start, end, step),
        };
        self.settle(started, block);
        Ok(slice)
    }

    /// A new list of the elements of `source` from `start` up to `end`,
    /// both checked, every `step` of them.
    fn emit_list_part(
        &mut self,
        block: &mut HirId,
        source: HirId,
        element: &Type,
        start: HirId,
        end: HirId,
        step: Option<HirId>,
    ) -> HirId {
        use BinaryOp as B;
        let word = HirType::I64;
        let elem = self.element_storage_type(element);
        let (zero, one) = (self.i64_const(0), self.i64_const(1));
        let span = self.emit_bin(*block, B::Sub, &word, end, start);
        let Some(step) = step else {
            let list = self.emit_list_new(*block, element, span);
            let data = self.list_data(*block, source, &elem);
            let from = self.emit_elem_gep(*block, data, start, elem.clone());
            let to = self.list_data(*block, list, &elem);
            let size = self.i64_const(hir_ty_size(&elem).max(1) as i64);
            let bytes = self.emit_bin(*block, B::Mul, &word, span, size);
            self.emit_intrinsic(
                *block,
                Intrinsic::Memcpy,
                vec![to, from, bytes],
                &HirType::Void,
            );
            self.list_set_len(*block, list, span);
            return list;
        };

        // One for each whole step before the last element, and the first.
        let before = self.emit_bin(*block, B::Sub, &word, span, one);
        let steps = self.emit_bin(*block, B::Div, &word, before, step);
        let some = self.emit_bin(*block, B::Add, &word, steps, one);
        let any = self.emit_bin(*block, B::Gt, &word, span, zero);
        let count = self.emit_select(*block, any, some, zero, &word);
        let list = self.emit_list_new(*block, element, count);
        let data = self.list_data(*block, source, &elem);
        let to = self.list_data(*block, list, &elem);

        let (head, body, done) = (self.new_block(), self.new_block(), self.new_block());
        let at = self.create_value(word.clone(), HirValueKind::Instruction);
        self.branch(*block, head);
        let more = self.emit_bin(head, B::Lt, &word, at, count);
        self.cond_branch(head, more, body, done);
        let skipped = self.emit_bin(body, B::Mul, &word, at, step);
        let position = self.emit_bin(body, B::Add, &word, start, skipped);
        let from = self.emit_elem_gep(body, data, position, elem.clone());
        let value = self.emit_load(body, from, elem.clone());
        let slot = self.emit_elem_gep(body, to, at, elem);
        self.emit_store(body, slot, value);
        let next = self.emit_bin(body, B::Add, &word, at, one);
        self.branch(body, head);
        if let Some(head) = self.function.blocks.get_mut(&head) {
            head.phis.push(HirPhi {
                result: at,
                ty: word,
                incoming: vec![(zero, *block), (next, body)],
            });
        }
        self.list_set_len(done, list, count);
        *block = done;
        list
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
