//! Whether a value can go where it is put.
//!
//! Only what is certain is refused: both types are known, and nothing the
//! compiler or the program has turns the one into the other. A number goes
//! anywhere a number does, and a type the compiler or a library lays out is
//! left to the code that handles it.

use super::walk::{Known, is_character, operator_method};
use super::{Expr, Instantiate, is_unknown};
use crate::CompilerResult;
use zyntax_typed_ast::source::Span;
use zyntax_typed_ast::typed_ast::{
    BinaryOp, TypedBlock, TypedExpression, TypedLiteral, TypedLoop, TypedStatement,
};
use zyntax_typed_ast::{InternedString, PrimitiveType, Type, TypeId, TypeKind};

/// How far apart two types can be told to be.
enum Sort {
    Number,
    Character,
    Text,
    Nothing,
    /// A struct the program declares, by its name.
    Struct(TypeId),
}

impl Instantiate {
    fn sort(&self, ty: &Type) -> Option<Sort> {
        Some(match ty {
            Type::Primitive(PrimitiveType::String) => Sort::Text,
            Type::Primitive(PrimitiveType::Char) => Sort::Character,
            Type::Primitive(PrimitiveType::Unit) => Sort::Nothing,
            Type::Primitive(_) => Sort::Number,
            Type::Named { id, .. } => {
                let def = self.registry.get_type_by_id(*id)?;
                let plain = matches!(def.kind, TypeKind::Struct { .. })
                    && def.type_params.is_empty()
                    && !self.converts(def.name);
                if !plain {
                    return None;
                }
                Sort::Struct(*id)
            }
            _ => return None,
        })
    }

    /// Whether the program says how to turn a type into another, or
    /// another into it.
    fn converts(&self, ty: InternedString) -> bool {
        self.blocks.get(&ty).into_iter().flatten().any(|index| {
            self.block(*index)
                .is_some_and(|b| matches!(b.trait_name.as_str(), Some("From" | "Into")))
        })
    }

    /// Whether a value of type `from` can never go where a `to` is.
    fn cannot_be(&self, from: &Type, to: &Type) -> bool {
        if is_unknown(from) || is_unknown(to) {
            return false;
        }
        match (self.sort(from), self.sort(to)) {
            // A place for no value takes any and leaves it.
            (Some(_), Some(Sort::Nothing))
            | (Some(Sort::Number), Some(Sort::Number))
            | (Some(Sort::Character), Some(Sort::Character))
            | (Some(Sort::Text), Some(Sort::Text)) => false,
            (Some(Sort::Struct(a)), Some(Sort::Struct(b))) => {
                let name = |id| self.registry.get_type_by_id(id).map(|def| def.name);
                a != b && name(a) != name(b)
            }
            (Some(_), Some(_)) => true,
            _ => false,
        }
    }

    /// Refuse a value of type `from` where a `to` is declared. `place` says
    /// what declares it.
    pub(super) fn goes(&self, from: &Type, to: &Type, place: &str) -> Result<(), String> {
        if !self.cannot_be(from, to) {
            return Ok(());
        }
        let what = match from {
            Type::Primitive(PrimitiveType::Unit) => "nothing".to_string(),
            ty => format!("a value of type {}", self.spell(ty)),
        };
        Err(format!(
            "{place} is {}, but is given {what}",
            self.spell(to)
        ))
    }

    /// Whether two known types lay a value out in different ways, so that one
    /// cannot be held as the other.
    pub(super) fn unlike(&self, a: &Type, b: &Type) -> bool {
        let laid_out = |ty: &Type| {
            matches!(ty, Type::Primitive(_) | Type::Tuple(_)) || self.item_of(ty).is_some()
        };
        if let (Type::Tuple(a), Type::Tuple(b)) = (a, b) {
            return a.len() != b.len() || a.iter().zip(b).any(|(a, b)| self.unlike(a, b));
        }
        match (self.item_of(a), self.item_of(b)) {
            (Some(a), Some(b)) => self.unlike(&a, &b),
            _ => a != b && laid_out(a) && laid_out(b),
        }
    }

    /// Refuse an operator between two values the program does not define it
    /// for. Only a struct of the program's own has no operator to begin
    /// with.
    pub(super) fn operator_applies(
        &self,
        symbol: &str,
        method: InternedString,
        left: &Type,
    ) -> Result<(), String> {
        let Some(Sort::Struct(id)) = self.sort(left) else {
            return Ok(());
        };
        // Two references are equal when they are to the same value.
        let same_value = matches!(symbol, "==" | "!=")
            && self
                .registry
                .get_type_by_id(id)
                .is_some_and(|def| def.metadata.is_reference);
        if same_value || self.find_method(id, method).is_some() {
            return Ok(());
        }
        Err(format!(
            "'{symbol}' is not defined for {}",
            self.spell(left)
        ))
    }

    /// Refuse a condition that is no truth value.
    pub(super) fn decides(&self, ty: &Type) -> Result<(), String> {
        if matches!(ty, Type::Primitive(PrimitiveType::Bool)) || self.sort(ty).is_none() {
            return Ok(());
        }
        Err(format!(
            "a condition has to be a bool, but is a value of type {}",
            self.spell(ty)
        ))
    }

    /// Refuse an operator between two values no type of its own defines it
    /// for. `negative` says which side is a literal below zero.
    pub(super) fn operands_apply(
        &self,
        op: BinaryOp,
        (left, right): (&Type, &Type),
        negative: [bool; 2],
    ) -> Result<(), String> {
        let symbol = match op {
            BinaryOp::Shl => "<<",
            BinaryOp::Shr => ">>",
            BinaryOp::FloorDiv => "//",
            BinaryOp::Pow => "**",
            _ => match operator_method(op) {
                Some((symbol, _)) => symbol,
                None => return Ok(()),
            },
        };
        let undefined = || {
            Err(format!(
                "'{symbol}' is not defined between {} and {}",
                self.spell(left),
                self.spell(right)
            ))
        };
        let equality = matches!(op, BinaryOp::Eq | BinaryOp::Ne);
        let compares = equality
            || matches!(
                op,
                BinaryOp::Lt | BinaryOp::Le | BinaryOp::Gt | BinaryOp::Ge
            );
        let is_list = |ty: &Type| match ty {
            Type::Array { .. } => true,
            Type::Named { .. } => self.item_of(ty).is_some(),
            _ => false,
        };
        match (left, right) {
            (Type::Primitive(_), Type::Primitive(_)) => {}
            // The type on the left is asked for an operator of its own.
            (Type::Primitive(_), _) if matches!(self.sort(right), Some(Sort::Struct(_))) => {
                return undefined();
            }
            (left, _) if compares && is_list(left) => return undefined(),
            (Type::Tuple(_) | Type::Optional(_) | Type::Result { .. }, _)
                if compares && !equality =>
            {
                return undefined();
            }
            _ => return Ok(()),
        }
        let (Type::Primitive(l), Type::Primitive(r)) = (left, right) else {
            return Ok(());
        };
        let either = |p: PrimitiveType| *l == p || *r == p;
        if either(PrimitiveType::Unit) {
            return undefined();
        }
        if either(PrimitiveType::String) {
            return if l == r && (compares || op == BinaryOp::Add) {
                Ok(())
            } else {
                undefined()
            };
        }
        if either(PrimitiveType::Char) {
            return if l == r && compares {
                Ok(())
            } else {
                undefined()
            };
        }
        if either(PrimitiveType::Bool) {
            let bitwise = matches!(op, BinaryOp::BitAnd | BinaryOp::BitOr | BinaryOp::BitXor);
            return if l == r && (equality || bitwise) {
                Ok(())
            } else {
                undefined()
            };
        }
        // No type holds every value of both, so these have no answer that
        // is right for all of them.
        let wide = |p: PrimitiveType| matches!(p, PrimitiveType::U64 | PrimitiveType::U128);
        let signed = |p: PrimitiveType| {
            matches!(
                p,
                PrimitiveType::I8 | PrimitiveType::I16 | PrimitiveType::I32 | PrimitiveType::I64
            )
        };
        let mixed =
            wide(*l) && (signed(*r) || negative[1]) || wide(*r) && (signed(*l) || negative[0]);
        if mixed && (compares || matches!(op, BinaryOp::Div | BinaryOp::Rem)) {
            return Err(format!(
                "'{symbol}' between {} and {} needs one of them converted first, since neither \
                 type holds the values of the other",
                self.spell(left),
                self.spell(right)
            ));
        }
        Ok(())
    }

    /// Refuse a position, which `what` names, that is no integer a word
    /// holds.
    pub(super) fn positions(&self, ty: &Type, what: &str) -> Result<(), String> {
        if is_word(ty) || self.sort(ty).is_none() {
            return Ok(());
        }
        Err(format!(
            "{what} has to be an integer of at most 64 bits, but is a value of type {}",
            self.spell(ty)
        ))
    }

    /// Refuse a conversion of a character, or into one, that has no meaning.
    /// A character turns into text and into an integer, and comes from an
    /// integer that is the number of one.
    pub(super) fn turns_into(&self, from: &Known, to: &Type) -> Result<(), String> {
        let integral = |ty: &Type| matches!(ty, Type::Primitive(p) if p.is_integral());
        let text = matches!(to, Type::Primitive(PrimitiveType::String));
        let fits = match (is_character(&from.ty), is_character(to)) {
            (true, true) | (false, false) => true,
            (true, false) => text || integral(to) || self.sort(to).is_none(),
            (false, true) => is_word(&from.ty) || self.sort(&from.ty).is_none(),
        };
        if !fits {
            let why = format!(
                "{} cannot be converted to {}",
                self.spell(&from.ty),
                self.spell(to)
            );
            return Err(why);
        }
        if let (false, true, Some(number)) = (is_character(&from.ty), is_character(to), from.spells)
            && u32::try_from(number)
                .ok()
                .and_then(char::from_u32)
                .is_none()
        {
            return Err(format!("{number} is not the number of a character"));
        }
        Ok(())
    }

    fn is_struct(&self, ty: &Type) -> bool {
        matches!(ty, Type::Named { id, .. } if self
            .registry
            .get_type_by_id(*id)
            .is_some_and(|def| matches!(def.kind, TypeKind::Struct { .. })))
    }

    /// Refuse to show a value that has no text.
    pub(super) fn has_text(&self, ty: &Type) -> Result<(), String> {
        let plain = match ty {
            Type::Primitive(PrimitiveType::Unit) => {
                return Err("there is no value here to show".to_string());
            }
            Type::Named { .. } => {
                if self.item_of(ty).is_none() && self.is_struct(ty) {
                    return Err(format!(
                        "a value of type {} cannot be shown, since it has no 'to_string'",
                        self.spell(ty)
                    ));
                }
                self.item_of(ty).is_none()
            }
            Type::Array { .. } | Type::Tuple(_) | Type::Function { .. } => false,
            _ => true,
        };
        if plain {
            return Ok(());
        }
        Err(format!(
            "a value of type {} cannot be shown; show what it holds",
            self.spell(ty)
        ))
    }

    /// Refuse a body that can end without the value its function returns.
    pub(super) fn ends_in_value(
        &self,
        returns: &Type,
        name: InternedString,
        body: &TypedBlock,
        span: Span,
    ) -> CompilerResult<()> {
        // A body with nothing in it only says what the function takes and
        // gives. Calling it is what is refused.
        let nothing = body.statements.is_empty()
            || is_unknown(returns)
            || matches!(returns, Type::Never | Type::Primitive(PrimitiveType::Unit));
        let only_value = matches!(body.statements.as_slice(),
            [only] if matches!(only.node, TypedStatement::Expression(_)));
        if nothing || only_value || !block_ends(body) {
            return Ok(());
        }
        Err(self.refuse(
            true,
            span,
            format!(
                "'{}' returns a value of type {}, but can end without one",
                name.as_str().unwrap_or("?"),
                self.spell(returns)
            ),
        ))
    }
}

/// Whether `ty` is an integer of at most 64 bits.
fn is_word(ty: &Type) -> bool {
    matches!(ty, Type::Primitive(p) if p.is_integral()
        && !matches!(p, PrimitiveType::I128 | PrimitiveType::U128))
}

/// Whether what follows a block can be reached through its end.
fn block_ends(block: &TypedBlock) -> bool {
    block.statements.iter().all(|s| statement_ends(&s.node))
}

fn statement_ends(statement: &TypedStatement) -> bool {
    match statement {
        TypedStatement::Return(_)
        | TypedStatement::Throw(_)
        | TypedStatement::Break(_)
        | TypedStatement::Continue => false,
        TypedStatement::Expression(e) => value_ends(e),
        TypedStatement::Block(block) => block_ends(block),
        TypedStatement::If(i) => {
            i.else_block.as_ref().is_none_or(block_ends) || block_ends(&i.then_block)
        }
        // A value no arm takes is refused where the match is built.
        TypedStatement::Match(m) => m.arms.iter().any(|arm| value_ends(&arm.body)),
        TypedStatement::With(w) => block_ends(&w.body),
        TypedStatement::While(w) => !is_true(&w.condition) || breaks(&w.body),
        TypedStatement::Loop(TypedLoop::Infinite { body }) => breaks(body),
        TypedStatement::Loop(TypedLoop::While { condition, body }) => {
            !is_true(condition) || breaks(body)
        }
        _ => true,
    }
}

fn value_ends(e: &Expr) -> bool {
    match &e.node {
        TypedExpression::Block(block) => block_ends(block),
        _ => e.ty != Type::Never,
    }
}

fn is_true(e: &Expr) -> bool {
    matches!(e.node, TypedExpression::Literal(TypedLiteral::Bool(true)))
}

/// Whether a loop's body has a way out of the loop.
fn breaks(block: &TypedBlock) -> bool {
    block.statements.iter().any(|s| match &s.node {
        TypedStatement::Break(_) => true,
        TypedStatement::Block(block) => breaks(block),
        TypedStatement::If(i) => breaks(&i.then_block) || i.else_block.as_ref().is_some_and(breaks),
        TypedStatement::Match(m) => m.arms.iter().any(|arm| match &arm.body.node {
            TypedExpression::Block(block) => breaks(block),
            _ => false,
        }),
        TypedStatement::With(w) => breaks(&w.body),
        _ => false,
    })
}
