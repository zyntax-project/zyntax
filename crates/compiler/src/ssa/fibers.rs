//! Fibers: what one is given when it is made, and what it yields.
//!
//! A fiber's body is entered with no arguments, and each yield and resume
//! carries one machine word. Arguments reach the body through a block the
//! fiber is made with. A yielded value that is not a word travels as its
//! bits, or as the address of the place the suspended body keeps it in.

use super::*;
use crate::hir::{BinaryOp, HirCallable};

/// How a yielded value of some type becomes a word.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Carried {
    /// An integer or a bool, widened.
    Integer,
    /// The bits of a float, held as an `f64`.
    Float,
    /// An address, or anything else the size of one.
    Address,
    /// The address of the value in the body's frame, which stays as it is
    /// until the next resume.
    InFrame,
}

fn carried(ty: &HirType) -> Carried {
    match ty {
        HirType::Bool => Carried::Integer,
        HirType::F32 | HirType::F64 => Carried::Float,
        HirType::I128 | HirType::U128 => Carried::InFrame,
        other if SsaBuilder::scalar_class(other).is_some_and(|(float, ..)| !float) => {
            Carried::Integer
        }
        HirType::Struct(_) | HirType::Union(_) | HirType::Array(..) | HirType::Vector(..) => {
            Carried::InFrame
        }
        _ => Carried::Address,
    }
}

impl SsaBuilder {
    /// Whether a call of `name` makes a fiber.
    pub(super) fn makes_fiber(&self, name: InternedString) -> bool {
        self.fiber_fn_names.contains(&name)
            || name.resolve_global().is_some_and(|text| {
                !text.is_empty()
                    && self
                        .fiber_fn_names
                        .contains(&InternedString::new_global(&text))
            })
    }

    /// Make a paused fiber that runs `body` with `args`.
    pub(super) fn emit_fiber_new(
        &mut self,
        block: HirId,
        name: InternedString,
        body: HirId,
        args: &[HirId],
        call_ty: &Type,
    ) -> CompilerResult<HirId> {
        let text = name.resolve_global().unwrap_or_default();
        let taken = self
            .function_param_types
            .get(&name)
            .or_else(|| {
                self.function_param_types
                    .get(&InternedString::new_global(&text))
            })
            .map_or(args.len(), Vec::len);
        if taken != args.len() {
            return Err(crate::CompilerError::Lowering(format!(
                "the fiber '{text}' takes {taken} argument(s) and is made with {}",
                args.len()
            )));
        }
        let yielded = match call_ty {
            Type::Fiber(inner) => self.component_type(inner),
            other => self.component_type(other),
        };
        let stored_result = crate::abi::returns_through_destination(&yielded);

        let args: Vec<HirId> = args
            .iter()
            .map(|arg| self.shared_header(block, *arg))
            .collect();
        let types: Vec<HirType> = args.iter().map(|arg| self.hir_type_of(*arg)).collect();
        let (entry, environment) = if args.is_empty() && !stored_result {
            (body, None)
        } else {
            let (entry, offsets, size) = crate::closure_calls::fiber_entry(body, &types, &yielded);
            let entry_id = entry.id;
            self.closure_functions.push(entry);
            let size = self.i64_const(size as i64);
            let pointer = self.emit_intrinsic(
                block,
                crate::hir::Intrinsic::Malloc,
                vec![size],
                &crate::closure_calls::environment_type(),
            );
            for ((arg, ty), offset) in args.iter().zip(types).zip(offsets) {
                let bytes = self.i64_const(offset as i64);
                let field = self.emit_byte_gep(block, pointer, bytes, ty);
                self.emit_store(block, field, *arg);
            }
            (entry_id, Some(pointer))
        };

        let closure = self.emit_function_address(block, entry, HirType::USize);
        // The runtime picks the size of the stack.
        let stack_size = self.i64_const(0);
        let ty = HirType::Fiber(Box::new(yielded));
        let result = self.create_value(ty.clone(), HirValueKind::Instruction);
        self.add_instruction(
            block,
            HirInstruction::FiberNew {
                result,
                ty,
                closure,
                stack_size,
                environment,
            },
        );
        Ok(result)
    }

    /// Suspend this fiber, giving `value` to whoever resumed it.
    pub(super) fn emit_fiber_yield(
        &mut self,
        block: HirId,
        value: HirId,
        expr: &zyntax_typed_ast::TypedNode<zyntax_typed_ast::typed_ast::TypedExpression>,
    ) -> CompilerResult<()> {
        let value = self.meet_declared_return(block, value, expr)?;
        let value = self.shared_header(block, value);
        let ty = self.hir_type_of(value);
        let declared = self
            .original_return_type
            .clone()
            .map_or_else(|| ty.clone(), |ty| self.component_type(&ty));
        let carried_as = carried(&declared);
        let value = match carried_as {
            Carried::Integer if ty == HirType::Bool => {
                self.emit_cast(block, CastOp::ZExt, value, HirType::I64)
            }
            Carried::Integer => self.coerce_scalar_to(block, value, &HirType::I64),
            Carried::Float => {
                let wide = self.coerce_scalar_to(block, value, &HirType::F64);
                self.emit_cast(block, CastOp::Bitcast, wide, HirType::I64)
            }
            Carried::Address => value,
            Carried::InFrame => {
                let place = if matches!(ty, HirType::Ptr(_)) {
                    value
                } else {
                    let place = self.frame_slot(&ty);
                    self.emit_store(block, place, value);
                    place
                };
                self.emit_cast(block, CastOp::PtrToInt, place, HirType::I64)
            }
        };
        self.add_instruction(block, HirInstruction::FiberYield { value });
        Ok(())
    }

    /// `fiber.next()`: run the fiber to its next yield, and give what it
    /// yielded, or `None` when it has ended.
    pub(crate) fn emit_fiber_next(
        &mut self,
        block: HirId,
        receiver: &zyntax_typed_ast::TypedNode<zyntax_typed_ast::typed_ast::TypedExpression>,
        result_ty: &Type,
    ) -> CompilerResult<HirId> {
        let fiber = self.translate_expression(block, receiver)?;
        let step = self.create_value(HirType::I64, HirValueKind::Instruction);
        self.add_instruction(
            block,
            HirInstruction::FiberResume {
                result: step,
                ty: HirType::I64,
                fiber,
            },
        );
        let tags = self.i64_const((1 << crate::fiber_backend::FIBER_STEP_TAG_BITS) - 1);
        let tag = self.emit_bin(block, BinaryOp::And, &HirType::I64, step, tags);
        let yielded = self.i64_const(crate::fiber_backend::FIBER_STEP_YIELDED);
        let yielded = self.emit_bin(block, BinaryOp::Eq, &HirType::I64, tag, yielded);

        // The step has no room for a whole word beside its tag.
        let word = self.create_value(HirType::I64, HirValueKind::Instruction);
        self.add_instruction(
            block,
            HirInstruction::Call {
                result: Some(word),
                callee: HirCallable::Symbol("krio_fiber_yielded".to_string()),
                args: vec![],
                type_args: vec![],
                const_args: vec![],
                is_tail: false,
            },
        );

        let item = match result_ty {
            Type::Optional(inner) => self.component_type(inner),
            other => self.component_type(other),
        };
        let value = match carried(&item) {
            Carried::Integer if item == HirType::Bool => {
                let zero = self.i64_const(0);
                self.emit_bin(block, BinaryOp::Ne, &HirType::I64, word, zero)
            }
            Carried::Integer => self.coerce_scalar_to(block, word, &item),
            Carried::Float => {
                let wide = self.emit_cast(block, CastOp::Bitcast, word, HirType::F64);
                self.coerce_scalar_to(block, wide, &item)
            }
            Carried::Address if item == HirType::Void => word,
            Carried::Address => self.emit_cast(block, CastOp::IntToPtr, word, item.clone()),
            Carried::InFrame => {
                // Nothing was yielded at the end, and the read still needs
                // a place.
                let spare = self.frame_slot(&item);
                let spare = self.emit_cast(block, CastOp::PtrToInt, spare, HirType::I64);
                let place = self.create_value(HirType::I64, HirValueKind::Instruction);
                self.add_instruction(
                    block,
                    HirInstruction::Select {
                        result: place,
                        ty: HirType::I64,
                        condition: yielded,
                        true_val: word,
                        false_val: spare,
                    },
                );
                let place = self.emit_cast(
                    block,
                    CastOp::IntToPtr,
                    place,
                    HirType::Ptr(Arc::new(item.clone())),
                );
                self.emit_load(block, place, item.clone())
            }
        };

        let option = self.convert_type(result_ty);
        let mut variant = |this: &mut Self, variant_index, value| {
            let result = this.create_value(option.clone(), HirValueKind::Instruction);
            this.add_instruction(
                block,
                HirInstruction::CreateUnion {
                    result,
                    union_ty: option.clone(),
                    variant_index,
                    value,
                },
            );
            result
        };
        let some = variant(self, 1, value);
        let nothing = self.i64_const(0);
        let none = variant(self, 0, nothing);
        let result = self.create_value(option.clone(), HirValueKind::Instruction);
        self.add_instruction(
            block,
            HirInstruction::Select {
                result,
                ty: option,
                condition: yielded,
                true_val: some,
                false_val: none,
            },
        );
        Ok(result)
    }
}
