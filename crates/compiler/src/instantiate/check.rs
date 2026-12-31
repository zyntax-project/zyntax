//! Whether a value can go where it is put.
//!
//! Only what is certain is refused: both types are known, and nothing the
//! compiler or the program has turns the one into the other. A number goes
//! anywhere a number does, and a type the compiler or a library lays out is
//! left to the code that handles it.

use super::{Instantiate, is_unknown};
use zyntax_typed_ast::{InternedString, PrimitiveType, Type, TypeId, TypeKind};

/// How far apart two types can be told to be.
enum Sort {
    Number,
    Text,
    Nothing,
    /// A struct the program declares, by its name.
    Struct(TypeId),
}

impl Instantiate {
    fn sort(&self, ty: &Type) -> Option<Sort> {
        Some(match ty {
            Type::Primitive(PrimitiveType::String) => Sort::Text,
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
        if self.find_method(id, method).is_some() {
            return Ok(());
        }
        Err(format!(
            "'{symbol}' is not defined for {}",
            self.spell(left)
        ))
    }
}
