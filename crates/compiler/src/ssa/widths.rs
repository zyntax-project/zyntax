//! Integers at the type declared for them.
//!
//! A literal takes the type its place asks for, and must fit it. An
//! operation the frontend left untyped happens at the type its operands
//! meet at and wraps there.

use super::patterns::{integer_fits, refuse};
use super::*;
use zyntax_typed_ast::PrimitiveType;
use zyntax_typed_ast::typed_ast::{BinaryOp as FrontendOp, TypedLiteral, UnaryOp};

type Expr = TypedNode<TypedExpression>;

/// The integer `expr` spells, a sign in front of it included.
pub(crate) fn literal_int(expr: &Expr) -> Option<i128> {
    match &expr.node {
        TypedExpression::Literal(TypedLiteral::Integer(n)) => Some(*n),
        TypedExpression::Unary(unary) if unary.op == UnaryOp::Minus => {
            literal_int(&unary.operand)?.checked_neg()
        }
        _ => None,
    }
}

fn fits(value: i128, ty: &HirType) -> bool {
    SsaBuilder::int_type_width_and_sign(ty)
        .is_some_and(|(width, signed)| integer_fits(value, width, signed))
}

/// Whether `op` answers by comparing its operands.
pub(super) fn is_comparison(op: &FrontendOp) -> bool {
    matches!(
        op,
        FrontendOp::Eq
            | FrontendOp::Ne
            | FrontendOp::Lt
            | FrontendOp::Le
            | FrontendOp::Gt
            | FrontendOp::Ge
    )
}

/// The type an untyped operation on two integers happens at, or `None`
/// when no one type holds both.
///
/// A literal takes the type beside it when it fits there. Two types
/// neither of which holds the other meet at `i64` when that holds both.
pub(super) fn operation_type(
    op: &FrontendOp,
    left: (&HirType, Option<i128>),
    right: (&HirType, Option<i128>),
) -> Option<HirType> {
    let ((l, l_literal), (r, r_literal)) = (left, right);
    let (l_width, l_signed) = SsaBuilder::int_type_width_and_sign(l)?;
    let (r_width, r_signed) = SsaBuilder::int_type_width_and_sign(r)?;
    match op {
        // What is shifted decides; the count only counts.
        FrontendOp::Shl | FrontendOp::Shr => return Some(l.clone()),
        FrontendOp::Add
        | FrontendOp::Sub
        | FrontendOp::Mul
        | FrontendOp::Div
        | FrontendOp::Rem
        | FrontendOp::BitAnd
        | FrontendOp::BitOr
        | FrontendOp::BitXor => {}
        _ if is_comparison(op) => {}
        _ => return None,
    }
    match (l_literal, r_literal) {
        (None, Some(n)) if fits(n, l) => return Some(l.clone()),
        (Some(n), None) if fits(n, r) => return Some(r.clone()),
        _ => {}
    }
    let (wider, wide_signed, narrow_signed) = if l_width >= r_width {
        (l, l_signed, r_signed)
    } else {
        (r, r_signed, l_signed)
    };
    if wide_signed == narrow_signed || (wide_signed && l_width != r_width) {
        return Some(wider.clone());
    }
    (l_width.max(r_width) < 64).then_some(HirType::I64)
}

/// The typed form of an integer type.
pub(super) fn integer_type(ty: &HirType) -> Option<Type> {
    Some(Type::Primitive(match ty {
        HirType::I8 => PrimitiveType::I8,
        HirType::I16 => PrimitiveType::I16,
        HirType::I32 => PrimitiveType::I32,
        HirType::I64 => PrimitiveType::I64,
        HirType::I128 => PrimitiveType::I128,
        HirType::U8 => PrimitiveType::U8,
        HirType::U16 => PrimitiveType::U16,
        HirType::U32 => PrimitiveType::U32,
        HirType::U64 => PrimitiveType::U64,
        HirType::U128 => PrimitiveType::U128,
        _ => return None,
    }))
}

/// [`operation_type`] for operands known by their declared types, which
/// the passes ahead of lowering type an operation by.
pub(crate) fn primitive_operation(
    op: &FrontendOp,
    left: (PrimitiveType, Option<i128>),
    right: (PrimitiveType, Option<i128>),
) -> Option<Type> {
    let (l, r) = (integer_storage(left.0)?, integer_storage(right.0)?);
    integer_type(&operation_type(op, (&l, left.1), (&r, right.1))?)
}

fn integer_storage(ty: PrimitiveType) -> Option<HirType> {
    Some(match ty {
        PrimitiveType::I8 => HirType::I8,
        PrimitiveType::I16 => HirType::I16,
        PrimitiveType::I32 => HirType::I32,
        PrimitiveType::I64 => HirType::I64,
        PrimitiveType::I128 => HirType::I128,
        PrimitiveType::U8 => HirType::U8,
        PrimitiveType::U16 => HirType::U16,
        PrimitiveType::U32 => HirType::U32,
        PrimitiveType::U64 => HirType::U64,
        PrimitiveType::U128 => HirType::U128,
        _ => return None,
    })
}

impl SsaBuilder {
    /// Refuse a literal the declared integer type does not hold. A
    /// literal its frontend already typed so is taken as it was typed.
    pub(super) fn refuse_unfit_literal(
        &self,
        expr: &Expr,
        declared: &HirType,
    ) -> CompilerResult<()> {
        if let TypedExpression::If(branches) = &expr.node {
            self.refuse_unfit_literal(&branches.then_branch, declared)?;
            return self.refuse_unfit_literal(&branches.else_branch, declared);
        }
        let Some(value) = literal_int(expr) else {
            return Ok(());
        };
        let Some((width, signed)) = Self::int_type_width_and_sign(declared) else {
            return Ok(());
        };
        if integer_fits(value, width, signed) || self.convert_type(&expr.ty) == *declared {
            return Ok(());
        }
        let sign = if signed { "a signed" } else { "an unsigned" };
        Err(refuse(
            expr.span,
            format_args!("{value} does not fit {sign} {width}-bit integer, which is declared here"),
        ))
    }

    /// `value` at the declared numeric type: a constant that fits is made
    /// again at that type, a wider integer wraps, and one of the other
    /// sign keeps its bits. Anything not numeric passes as it is.
    pub(super) fn hold_at(&mut self, block: HirId, value: HirId, declared: &HirType) -> HirId {
        if self.hir_type_of(value) == *declared {
            return value;
        }
        if let Some(n) = crate::loop_facts::const_int(&self.function, value)
            && fits(n, declared)
        {
            return self.create_value(
                declared.clone(),
                HirValueKind::Constant(int_const_for(declared, n)),
            );
        }
        self.coerce_scalar_to(block, value, declared)
    }

    /// Hand the value of `expr` to a place declared at `declared`. An
    /// initializer computes at its own width, so a number is brought to
    /// the one the place records.
    pub(super) fn meet_declared_number(
        &mut self,
        block: HirId,
        value: HirId,
        expr: &Expr,
        declared: &Type,
    ) -> CompilerResult<HirId> {
        if matches!(declared, Type::Any | Type::Unknown) {
            return Ok(value);
        }
        let lowered = self.convert_type(declared);
        self.refuse_unfit_literal(expr, &lowered)?;
        Ok(self.hold_at(block, value, &lowered))
    }

    /// Bring the integer operands of an operation with no recorded type
    /// to the type it happens at, given back when there is one.
    pub(super) fn meet_operands(
        &mut self,
        block: HirId,
        op: &FrontendOp,
        (left, left_val): (&Expr, HirId),
        (right, right_val): (&Expr, HirId),
    ) -> (HirId, HirId, Option<HirType>) {
        let (l, r) = (self.hir_type_of(left_val), self.hir_type_of(right_val));
        let Some(ty) = operation_type(op, (&l, literal_int(left)), (&r, literal_int(right))) else {
            return (left_val, right_val, None);
        };
        let left_val = self.hold_at(block, left_val, &ty);
        let right_val = self.hold_at(block, right_val, &ty);
        (left_val, right_val, Some(ty))
    }

    /// Bring the values of two branches, each given with its expression and
    /// the block it is in, to one type, given back when there is one.
    /// Numbers meet where an operation on them would happen; what else
    /// differs is left as it is.
    pub(super) fn meet_branches(
        &mut self,
        (then, then_val, then_block): (&Expr, HirId, HirId),
        (other, other_val, other_block): (&Expr, HirId, HirId),
    ) -> (HirId, HirId, Option<HirType>) {
        let (l, r) = (self.hir_type_of(then_val), self.hir_type_of(other_val));
        if l == r {
            return (then_val, other_val, (l != HirType::Void).then_some(l));
        }
        let (Some((l_float, l_width, _)), Some((r_float, r_width, _))) =
            (Self::scalar_class(&l), Self::scalar_class(&r))
        else {
            return (then_val, other_val, None);
        };
        let wider = if l_width >= r_width { &l } else { &r };
        let ty = match (l_float, r_float) {
            (true, true) => wider.clone(),
            (true, false) => l.clone(),
            (false, true) => r.clone(),
            (false, false) => operation_type(
                &FrontendOp::Add,
                (&l, literal_int(then)),
                (&r, literal_int(other)),
            )
            .unwrap_or_else(|| wider.clone()),
        };
        let then_val = self.hold_at(then_block, then_val, &ty);
        let other_val = self.hold_at(other_block, other_val, &ty);
        (then_val, other_val, Some(ty))
    }

    /// An integer in a form every printer shows by its value: one of
    /// four or eight signed bytes, or text for an unsigned one of eight.
    pub(super) fn printable_int(
        &mut self,
        block: HirId,
        value: HirId,
        span: zyntax_typed_ast::Span,
    ) -> CompilerResult<HirId> {
        match self.hir_type_of(value) {
            HirType::I8 | HirType::I16 | HirType::U8 | HirType::U16 => {
                Ok(self.hold_at(block, value, &HirType::I32))
            }
            HirType::U32 => Ok(self.hold_at(block, value, &HirType::I64)),
            HirType::U64 => {
                let shown = self.create_value(
                    HirType::Ptr(Arc::new(HirType::I8)),
                    HirValueKind::Instruction,
                );
                self.add_instruction(
                    block,
                    HirInstruction::Call {
                        result: Some(shown),
                        callee: crate::hir::HirCallable::Symbol("$IO$format_u64".to_string()),
                        args: vec![value],
                        type_args: vec![],
                        const_args: vec![],
                        is_tail: false,
                    },
                );
                Ok(shown)
            }
            HirType::I128 | HirType::U128 => Err(refuse(
                span,
                "a 128-bit integer cannot be printed; convert it to 64 bits first",
            )),
            _ => Ok(value),
        }
    }
}
