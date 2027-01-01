//! Equality of tuples, optionals and results: the same variant, and equal
//! parts.
//!
//! A payload is read only in a block where both sides hold its variant.

use super::patterns::refuse;
use super::*;
use crate::hir::BinaryOp;
use zyntax_typed_ast::Span;

impl SsaBuilder {
    /// Whether `left` and `right`, values of type `ty`, are equal, or are
    /// not when `op` is `Ne`. `None` when `ty` is not one this compares by
    /// its parts. Lowering goes on in the block left in `block`.
    pub(super) fn emit_comparison_by_parts(
        &mut self,
        block: &mut HirId,
        op: BinaryOp,
        ty: &Type,
        (left, right): (HirId, HirId),
        span: Span,
    ) -> CompilerResult<Option<HirId>> {
        let stated = self.has_comparable_parts(ty);
        let nameless = match self.hir_type_of(left) {
            HirType::Struct(s) => s.name.is_none(),
            HirType::Union(u) => u.name.is_none(),
            _ => false,
        };
        if !stated && !nameless {
            return Ok(None);
        }
        let (mut left, mut right) = (left, right);
        if stated {
            let lowered = self.convert_type(ty);
            left = self.read_aggregate(*block, left, &lowered);
            right = self.read_aggregate(*block, right, &lowered);
        }
        let equal = self.emit_equal(block, left, right, span)?;
        if op == BinaryOp::Eq {
            return Ok(Some(equal));
        }
        let no = self.truth(false);
        Ok(Some(self.emit_bin(
            *block,
            BinaryOp::Eq,
            &HirType::Bool,
            equal,
            no,
        )))
    }

    /// Whether `ty` is a type whose values are compared by their parts.
    pub(super) fn has_comparable_parts(&self, ty: &Type) -> bool {
        matches!(ty, Type::Tuple(_)) || self.outcome_type(ty).is_some()
    }

    fn truth(&mut self, value: bool) -> HirId {
        self.create_value(
            HirType::Bool,
            HirValueKind::Constant(HirConstant::Bool(value)),
        )
    }

    /// End `block` with a branch on `condition`, to the two blocks returned.
    fn split_on(&mut self, block: HirId, condition: HirId) -> (HirId, HirId) {
        let (yes, no) = (self.new_block(), self.new_block());
        self.set_pattern_cond_branch(block, condition, yes, no);
        self.sealed_blocks.insert(yes);
        self.sealed_blocks.insert(no);
        (yes, no)
    }

    fn emit_equal(
        &mut self,
        block: &mut HirId,
        left: HirId,
        right: HirId,
        span: Span,
    ) -> CompilerResult<HirId> {
        let ty = self.hir_type_of(left);
        if ty != self.hir_type_of(right) {
            return Err(refuse(span, "values of two different types are compared"));
        }
        match &ty {
            HirType::Struct(parts) if parts.name.is_none() => {
                let mut answers = Vec::new();
                for (index, part) in parts.fields.iter().enumerate() {
                    let left = self.emit_part(*block, left, part, index);
                    let right = self.emit_part(*block, right, part, index);
                    let equal = self.emit_equal(block, left, right, span)?;
                    let (yes, no) = self.split_on(*block, equal);
                    answers.push((self.truth(false), no));
                    *block = yes;
                }
                answers.push((self.truth(true), *block));
                let (answer, end) = self.join_values(answers, HirType::Bool);
                *block = end;
                Ok(answer)
            }
            HirType::Union(union) if union.name.is_none() => {
                let tag_ty = (*union.discriminant_type).clone();
                let mut tag = |union_val| {
                    let result = self.create_value(tag_ty.clone(), HirValueKind::Instruction);
                    self.add_instruction(
                        *block,
                        HirInstruction::GetUnionDiscriminant { result, union_val },
                    );
                    result
                };
                let (left_tag, right_tag) = (tag(left), tag(right));
                let same = self.emit_bin(*block, BinaryOp::Eq, &tag_ty, left_tag, right_tag);
                let (mut yes, no) = self.split_on(*block, same);
                let mut answers = vec![(self.truth(false), no)];
                for (index, variant) in union.variants.iter().enumerate() {
                    if variant.ty == HirType::Void {
                        continue;
                    }
                    let holds = self.emit_variant_test(yes, left, union, index);
                    let (mut has, lacks) = self.split_on(yes, holds);
                    let left = self.read_variant(has, left, variant, index);
                    let right = self.read_variant(has, right, variant, index);
                    let equal = self.emit_equal(&mut has, left, right, span)?;
                    answers.push((equal, has));
                    yes = lacks;
                }
                answers.push((self.truth(true), yes));
                let (answer, end) = self.join_values(answers, HirType::Bool);
                *block = end;
                Ok(answer)
            }
            HirType::Ptr(to) if **to == HirType::I8 => {
                let op = zyntax_typed_ast::typed_ast::BinaryOp::Eq;
                self.emit_string_comparison(*block, &op, left, right)
                    .ok_or_else(|| refuse(span, "these strings cannot be compared"))
            }
            HirType::F32 | HirType::F64 => {
                Ok(self.emit_bin(*block, BinaryOp::FEq, &ty, left, right))
            }
            HirType::Bool
            | HirType::I8
            | HirType::I16
            | HirType::I32
            | HirType::I64
            | HirType::I128
            | HirType::U8
            | HirType::U16
            | HirType::U32
            | HirType::U64
            | HirType::U128
            | HirType::ISize
            | HirType::USize => Ok(self.emit_bin(*block, BinaryOp::Eq, &ty, left, right)),
            _ => {
                if let Some(answer) =
                    self.emit_enum_comparison(*block, BinaryOp::Eq, left, right, span)?
                {
                    return Ok(answer);
                }
                Err(refuse(
                    span,
                    "what these values hold cannot be compared; compare their parts",
                ))
            }
        }
    }

    fn emit_part(&mut self, block: HirId, whole: HirId, ty: &HirType, index: usize) -> HirId {
        let result = self.create_value(ty.clone(), HirValueKind::Instruction);
        self.add_instruction(
            block,
            HirInstruction::ExtractValue {
                result,
                ty: ty.clone(),
                aggregate: whole,
                indices: vec![index as u32],
            },
        );
        result
    }
}
