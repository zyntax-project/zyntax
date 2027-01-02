//! The characters of text, and what a character turns into.
//!
//! A character is one Unicode scalar value, held as its number in 32 bits.
//! Every position in text counts characters.

use super::*;
use crate::hir::HirCallable;
use crate::string_intrinsics::{CHAR_FROM_INT, CHAR_TEXT, STRING_CHAR, STRING_CHAR_COUNT};
use zyntax_typed_ast::typed_ast::TypedExpression;
use zyntax_typed_ast::{PrimitiveType, TypedNode};

/// Why a character of text cannot be assigned to.
pub(crate) const UNCHANGING: &str =
    "the characters of a string cannot be assigned to: a string does not change";

pub(super) fn is_text(ty: &Type) -> bool {
    matches!(ty, Type::Primitive(PrimitiveType::String))
}

fn is_character(ty: &Type) -> bool {
    matches!(ty, Type::Primitive(PrimitiveType::Char))
}

impl SsaBuilder {
    /// The character of `text` at `index`.
    pub(super) fn emit_string_char(
        &mut self,
        block: HirId,
        text: HirId,
        index: HirId,
    ) -> CompilerResult<HirId> {
        let Some((index, signed)) = self.as_word(block, index) else {
            return Err(crate::CompilerError::Lowering(
                "a position in a string has to be an integer of at most 64 bits".to_string(),
            ));
        };
        Ok(self.call_for_character(block, STRING_CHAR, vec![text, index, signed]))
    }

    /// How many characters the text `receiver` has.
    pub(crate) fn emit_string_char_count(
        &mut self,
        block: HirId,
        receiver: &TypedNode<TypedExpression>,
    ) -> CompilerResult<HirId> {
        let mut cur = block;
        let text = self.translate_operand(&mut cur, receiver)?;
        let count = self.call_intrinsic(cur, STRING_CHAR_COUNT, vec![text], HirType::I64);
        self.settle(block, cur);
        Ok(count)
    }

    /// `value` as a `to`, when one of them is a character and the change is
    /// more than one of width.
    pub(super) fn character_cast(
        &mut self,
        block: HirId,
        value: HirId,
        from: &Type,
        to: &Type,
    ) -> CompilerResult<Option<HirId>> {
        if is_character(from) && is_character(to) {
            return Ok(Some(value));
        }
        if is_character(from) && is_text(to) {
            return Ok(Some(self.emit_char_text(block, value)));
        }
        let known = !matches!(from, Type::Any | Type::Unknown);
        let boxed = crate::cast_classify::is_any_type(from, &self.type_registry)
            && !Self::int_type_width_and_sign(&self.hir_type_of(value))
                .is_some_and(|(width, _)| width < 64);
        if !is_character(to) || boxed {
            return Ok(None);
        }
        match self.as_word(block, value) {
            Some((number, signed)) => Ok(Some(self.call_for_character(
                block,
                CHAR_FROM_INT,
                vec![number, signed],
            ))),
            None if known => Err(crate::CompilerError::Lowering(format!(
                "{} is not the number of a character",
                self.type_text(from)
            ))),
            None => Ok(None),
        }
    }

    /// `value` of `expr`, as text when it is a character.
    pub(super) fn text_of_character(
        &mut self,
        block: HirId,
        expr: &TypedNode<TypedExpression>,
        value: HirId,
    ) -> HirId {
        if is_character(&self.resolve_expr_type(expr)) {
            self.emit_char_text(block, value)
        } else {
            value
        }
    }

    fn emit_char_text(&mut self, block: HirId, character: HirId) -> HirId {
        let text = HirType::Ptr(std::sync::Arc::new(HirType::I8));
        self.call_intrinsic(block, CHAR_TEXT, vec![character], text)
    }

    /// An integer in 64 bits, and whether they are signed. `None` for one
    /// they do not hold, and for what is no integer.
    pub(super) fn word_of(&mut self, block: HirId, value: HirId) -> Option<(HirId, bool)> {
        let (width, signed) = Self::int_type_width_and_sign(&self.hir_type_of(value))?;
        if width > 64 {
            return None;
        }
        // One narrower fits the signed word whatever its own sign.
        let signed = signed || width < 64;
        Some((self.hold_at(block, value, &HirType::I64), signed))
    }

    /// [`Self::word_of`], with the sign as the number a runtime call takes.
    fn as_word(&mut self, block: HirId, value: HirId) -> Option<(HirId, HirId)> {
        let (word, signed) = self.word_of(block, value)?;
        Some((word, self.i32_const(signed as i32)))
    }

    /// Call an intrinsic that gives a character, which it does as a signed
    /// number.
    fn call_for_character(&mut self, block: HirId, symbol: &str, args: Vec<HirId>) -> HirId {
        let number = self.call_intrinsic(block, symbol, args, HirType::I32);
        self.hold_at(block, number, &HirType::U32)
    }

    pub(super) fn call_intrinsic(
        &mut self,
        block: HirId,
        symbol: &str,
        args: Vec<HirId>,
        gives: HirType,
    ) -> HirId {
        let result = self.create_value(gives, HirValueKind::Instruction);
        self.add_instruction(
            block,
            HirInstruction::Call {
                result: Some(result),
                callee: HirCallable::Symbol(symbol.to_string()),
                args,
                type_args: vec![],
                const_args: vec![],
                is_tail: false,
            },
        );
        result
    }
}
