//! What is done with an optional or a result besides matching on it:
//! handing an absence or an error on, giving a default, and asking which
//! variant it holds.
//!
//! A payload is read only in a block the test of its variant leads to.

use super::patterns::{refuse, text};
use super::*;
use zyntax_typed_ast::Span;
use zyntax_typed_ast::typed_ast::BinaryOp as FrontendOp;

type Expr = TypedNode<TypedExpression>;

/// An optional or a result that is looked at.
struct Outcome {
    value: HirId,
    ty: Type,
    union: crate::hir::HirUnionType,
}

impl Outcome {
    /// The variant that holds the value wanted, `Some` or `Ok`. The
    /// other one is an absence or an error.
    fn kept(&self) -> usize {
        matches!(self.ty, Type::Optional(_)) as usize
    }

    fn payload(&self, index: usize) -> Type {
        match (&self.ty, index) {
            (Type::Optional(inner), 1) => (**inner).clone(),
            (Type::Result { ok_type, .. }, 0) => (**ok_type).clone(),
            (Type::Result { err_type, .. }, 1) => (**err_type).clone(),
            _ => Type::Primitive(zyntax_typed_ast::PrimitiveType::Unit),
        }
    }
}

impl SsaBuilder {
    /// The optional or result type that `ty` spells.
    fn outcome_type(&self, ty: &Type) -> Option<Type> {
        match ty {
            Type::Optional(_) | Type::Result { .. } => Some(ty.clone()),
            Type::Named { id, type_args, .. } => {
                let def = self.type_registry.get_type_by_id(*id)?;
                match (text(def.name), type_args.as_slice()) {
                    ("Option", [inner]) => Some(Type::Optional(Box::new(inner.clone()))),
                    ("Result", [ok, err]) => Some(Type::Result {
                        ok_type: Box::new(ok.clone()),
                        err_type: Box::new(err.clone()),
                    }),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// `value`, which `expr` evaluated to, when it is an optional or a
    /// result.
    fn outcome_of(&self, value: HirId, expr: &Expr) -> Option<Outcome> {
        let ty = self.outcome_type(&self.matched_type(expr, value))?;
        match self.hir_type_of(value) {
            HirType::Union(union) if union.variants.len() == 2 => Some(Outcome {
                value,
                ty,
                union: *union,
            }),
            _ => None,
        }
    }

    /// End `block` with a test for the variant at `index`. Returns the
    /// blocks for when the value holds it and for when it does not.
    fn split_outcome(&mut self, block: HirId, outcome: &Outcome, index: usize) -> (HirId, HirId) {
        let holds = self.emit_variant_test(block, outcome.value, &outcome.union, index);
        let (has, lacks) = (self.new_block(), self.new_block());
        self.set_pattern_cond_branch(block, holds, has, lacks);
        self.sealed_blocks.insert(has);
        self.sealed_blocks.insert(lacks);
        (has, lacks)
    }

    /// The payload of the variant at `index`, in a block where the value
    /// holds that variant.
    fn outcome_payload(&mut self, block: HirId, outcome: &Outcome, index: usize) -> HirId {
        let ty = outcome.union.variants[index].ty.clone();
        if ty == HirType::Void {
            return self.create_undef(ty);
        }
        let payload = self.create_value(ty.clone(), HirValueKind::Instruction);
        self.add_instruction(
            block,
            HirInstruction::ExtractUnionValue {
                result: payload,
                ty,
                union_val: outcome.value,
                variant_index: index as u32,
            },
        );
        payload
    }

    /// Go on in a new block where each `(value, block)` ends up, with
    /// the value of the one control came from.
    fn join_values(&mut self, incoming: Vec<(HirId, HirId)>, ty: HirType) -> (HirId, HirId) {
        let end = self.new_block();
        for (_, block) in &incoming {
            self.set_pattern_branch(*block, end);
        }
        self.sealed_blocks.insert(end);
        if ty == HirType::Void {
            return (self.create_undef(ty), end);
        }
        let result = self.create_value(ty.clone(), HirValueKind::Instruction);
        if let Some(block) = self.function.blocks.get_mut(&end) {
            block.phis.push(HirPhi {
                result,
                ty,
                incoming,
            });
        }
        (result, end)
    }

    /// Bring `value` to the lowered type `wanted`. `None` when it has
    /// another kind of value.
    fn as_payload(&mut self, block: HirId, value: HirId, wanted: &HirType) -> Option<HirId> {
        let value = self.coerce_scalar_to(block, value, wanted);
        let actual = self.hir_type_of(value);
        // Pointers differ in what the frontend knew of the pointee.
        let same = actual == *wanted
            || *wanted == HirType::Void
            || matches!((&actual, wanted), (HirType::Ptr(_), HirType::Ptr(_)));
        same.then_some(value)
    }

    /// Lower the operator that takes the value out of an optional or a
    /// result, and returns the absence or the error from the function
    /// when it holds that instead.
    pub(super) fn translate_try_operator(
        &mut self,
        started: HirId,
        operand: &Expr,
    ) -> CompilerResult<HirId> {
        let span = operand.span;
        let mut block = started;
        let value = self.translate_operand(&mut block, operand)?;
        let Some(outcome) = self.outcome_of(value, operand) else {
            return Err(refuse(
                span,
                format_args!(
                    "only an optional or a result can be propagated, not a value of type {}",
                    self.type_text(&self.matched_type(operand, value))
                ),
            ));
        };
        let declared = self.original_return_type.clone().unwrap_or(Type::Unknown);
        let returned = self.outcome_type(&declared);
        let kept = outcome.kept();
        let lost = 1 - kept;
        let (has, lacks) = self.split_outcome(block, &outcome, kept);

        let lowered = self.convert_type(&declared);
        let early = match (&outcome.ty, &returned, &lowered) {
            (Type::Optional(_), Some(Type::Optional(_)), HirType::Union(_)) => {
                self.create_undef(HirType::Void)
            }
            (Type::Result { .. }, Some(Type::Result { .. }), HirType::Union(union)) => {
                let error = self.outcome_payload(lacks, &outcome, lost);
                match self.as_payload(lacks, error, &union.variants[lost].ty) {
                    Some(error) => error,
                    None => {
                        return Err(refuse(
                            span,
                            format_args!(
                                "an error of {} is propagated from a function that returns {}",
                                self.type_text(&outcome.ty),
                                self.type_text(&declared)
                            ),
                        ));
                    }
                }
            }
            _ => {
                return Err(refuse(
                    span,
                    format_args!(
                        "propagating {} needs a function declared to return one, not {}",
                        self.type_text(&outcome.ty),
                        self.type_text(&declared)
                    ),
                ));
            }
        };
        let early = self.emit_union(lacks, lowered, lost as u32, early);
        self.term_dirty.push(lacks);
        if let Some(block) = self.function.blocks.get_mut(&lacks) {
            block.terminator = HirTerminator::Return {
                values: vec![early],
            };
        }

        let payload = self.outcome_payload(has, &outcome, kept);
        self.settle(started, has);
        Ok(payload)
    }

    /// Lower a default for an absent value: the value `left` holds, or
    /// `right`, which is evaluated only when there is none. A default
    /// that is itself an optional leaves the result one.
    pub(super) fn translate_or_else(
        &mut self,
        started: HirId,
        left: &Expr,
        right: &Expr,
    ) -> CompilerResult<HirId> {
        let mut block = started;
        let value = self.translate_operand(&mut block, left)?;
        let Some(outcome) = self.outcome_of(value, left) else {
            return Err(refuse(
                left.span,
                format_args!(
                    "a default is given for a value of type {}, which is always present",
                    self.type_text(&self.matched_type(left, value))
                ),
            ));
        };
        let kept = outcome.kept();
        let (has, mut lacks) = self.split_outcome(block, &outcome, kept);
        let inner = outcome.payload(kept);
        self.expected_ty = Self::enum_context(&inner);
        let other = self.translate_operand(&mut lacks, right)?;
        let whole = self.hir_type_of(value);
        let (held, other, ty) = if self.hir_type_of(other) == whole {
            (value, other, whole)
        } else {
            let held = self.outcome_payload(has, &outcome, kept);
            let ty = self.hir_type_of(held);
            let given = self.coerce_for_transfer(lacks, other, right, &inner);
            let Some(other) = self.as_payload(lacks, given, &ty) else {
                return Err(refuse(
                    right.span,
                    format_args!(
                        "a default of type {} is given for a value of type {}",
                        self.type_text(&self.matched_type(right, other)),
                        self.type_text(&inner)
                    ),
                ));
            };
            (held, other, ty)
        };
        let (result, end) = self.join_values(vec![(held, has), (other, lacks)], ty);
        self.settle(started, end);
        Ok(result)
    }

    /// The type of a default given with `translate_or_else`.
    pub(super) fn or_else_type(&self, left: &Expr, right: &Expr) -> Option<Type> {
        let whole = self.outcome_type(&self.resolve_expr_type(left))?;
        if self.outcome_type(&self.resolve_expr_type(right)).is_some() {
            return Some(whole);
        }
        Some(kept_type(whole))
    }

    /// The type an operand has once propagation took it apart.
    pub(super) fn propagated_type(&self, operand: &Expr) -> Option<Type> {
        self.outcome_type(&self.resolve_expr_type(operand))
            .map(kept_type)
    }

    /// The type of a method that optionals and results have without a
    /// declaration. `None` when `method` is not one.
    pub(super) fn outcome_method_type(
        &self,
        receiver: &Type,
        method: InternedString,
        args: &[Expr],
    ) -> Option<Type> {
        let bool_ty = Type::Primitive(zyntax_typed_ast::PrimitiveType::Bool);
        match (self.outcome_type(receiver)?, text(method), args) {
            (Type::Optional(_), "is_some" | "is_none", []) => Some(bool_ty),
            (Type::Result { .. }, "is_ok" | "is_err", []) => Some(bool_ty),
            (whole, "unwrap_or", [_]) => Some(kept_type(whole)),
            (Type::Result { ok_type, .. }, "ok", []) => Some(Type::Optional(ok_type)),
            (Type::Result { err_type, .. }, "err", []) => Some(Type::Optional(err_type)),
            (Type::Optional(inner), "ok_or", [error]) => Some(Type::Result {
                ok_type: inner,
                err_type: Box::new(self.resolve_expr_type(error)),
            }),
            _ => None,
        }
    }

    /// Lower a call of one of the methods of
    /// [`Self::outcome_method_type`]. `None` when it is not one.
    pub(super) fn translate_outcome_method(
        &mut self,
        started: HirId,
        receiver: &Expr,
        receiver_ty: &Type,
        method: InternedString,
        args: &[Expr],
        expected: Option<&Type>,
    ) -> CompilerResult<Option<HirId>> {
        if self
            .outcome_method_type(receiver_ty, method, args)
            .is_none()
        {
            return Ok(None);
        }
        let name = text(method);
        if let ("unwrap_or", [default]) = (name, args) {
            return self.translate_or_else(started, receiver, default).map(Some);
        }
        let mut block = started;
        let value = self.translate_operand(&mut block, receiver)?;
        let Some(outcome) = self.outcome_of(value, receiver) else {
            return Err(self.not_held(receiver.span, receiver_ty));
        };
        let index = matches!(name, "is_some" | "is_err" | "err" | "ok_or") as usize;
        if matches!(name, "is_some" | "is_none" | "is_ok" | "is_err") {
            let holds = self.emit_variant_test(block, value, &outcome.union, index);
            self.settle(started, block);
            return Ok(Some(holds));
        }

        let (has, mut lacks) = self.split_outcome(block, &outcome, index);
        let payload = self.outcome_payload(has, &outcome, index);
        let payload_ty = self.hir_type_of(payload);
        let (ty, held, other) = match args {
            [] => {
                let ty = crate::hir::optional_type(payload_ty);
                let nothing = self.create_undef(HirType::Void);
                let held = self.emit_union(has, ty.clone(), 1, payload);
                let other = self.emit_union(lacks, ty.clone(), 0, nothing);
                (ty, held, other)
            }
            [error, ..] => {
                let declared = match expected.and_then(|ty| self.outcome_type(ty)) {
                    Some(Type::Result { err_type, .. }) => Some(*err_type),
                    _ => None,
                };
                let error = match &declared {
                    Some(ty) => self.translate_into(&mut lacks, error, ty)?,
                    None => self.translate_operand(&mut lacks, error)?,
                };
                let ty = crate::hir::result_type(payload_ty, self.hir_type_of(error));
                let held = self.emit_union(has, ty.clone(), 0, payload);
                let other = self.emit_union(lacks, ty.clone(), 1, error);
                (ty, held, other)
            }
        };
        let (result, end) = self.join_values(vec![(held, has), (other, lacks)], ty);
        self.settle(started, end);
        Ok(Some(result))
    }

    fn not_held(&self, span: Span, ty: &Type) -> crate::CompilerError {
        refuse(
            span,
            format_args!(
                "a value of type {} is not held as an enum here",
                self.type_text(ty)
            ),
        )
    }

    /// The type of an operator that looks into an optional or a result,
    /// whatever its node says.
    pub(super) fn outcome_operator_type(&self, node: &TypedExpression) -> Option<Type> {
        match node {
            TypedExpression::Try(operand) => self.propagated_type(operand),
            TypedExpression::Binary(b) if b.op == FrontendOp::Orelse => {
                self.or_else_type(&b.left, &b.right)
            }
            _ => None,
        }
    }
}

/// The type of the value an optional or a result is wanted for.
fn kept_type(whole: Type) -> Type {
    match whole {
        Type::Optional(inner) => *inner,
        Type::Result { ok_type, .. } => *ok_type,
        other => other,
    }
}
