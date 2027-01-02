//! Lowering of patterns: what each arm of a match tests and binds.
//!
//! A pattern is first resolved against the type of the value it is
//! matched with. That settles which names are variants and which are
//! bindings, orders the fields, and refuses what cannot match. The
//! resolved [`Shape`] is then lowered as control flow: a payload is read
//! only in a block its tag test leads to, so an inactive payload is
//! never looked at.

mod coverage;

use super::*;
use zyntax_typed_ast::type_registry::{ConstValue, TypeKind, VariantFields};
use zyntax_typed_ast::typed_ast::{
    BinaryOp as FrontendOp, TypedBinary, TypedFieldAccess, TypedIndex, TypedLiteral,
    TypedLiteralPattern, TypedMatchArm, TypedPattern, typed_node,
};
use zyntax_typed_ast::{PrimitiveType, Span};

type Pattern = TypedNode<TypedPattern>;

/// A match statement whose arms are being lowered.
#[derive(Debug, Clone)]
pub(super) struct ActiveMatch {
    value: HirId,
    ty: Type,
    scope: ArmScope,
}

/// The names the arms of one match bind.
#[derive(Debug, Clone, Default)]
pub(super) struct ArmScope {
    /// Those that hide a variable of the code around the match, with
    /// what that variable was when the match began.
    hidden: Vec<HiddenVariable>,
    /// Those that mean nothing outside the arms.
    local: Vec<InternedString>,
}

#[derive(Debug, Clone)]
struct HiddenVariable {
    name: InternedString,
    /// The arms that bind the name.
    arms: Vec<usize>,
    value: HirId,
    hir_ty: HirType,
    ty: Option<Type>,
    /// Whether it is a copy of a variable of the function around this one.
    captured: bool,
}

/// A pattern resolved against the type of the value it is matched with.
#[derive(Debug)]
enum Shape<'a> {
    Any,
    /// Bind the whole value, and match it.
    Bind(InternedString, Box<Shape<'a>>),
    /// One variant of an enum, by index, and its payload fields.
    Variant(usize, Vec<Part<'a>>),
    Tuple(Vec<Part<'a>>),
    /// Every declared field, in order.
    Struct(Vec<(InternedString, Part<'a>)>),
    Literal(&'a TypedLiteralPattern),
    Range {
        start: &'a TypedLiteralPattern,
        end: &'a TypedLiteralPattern,
        inclusive: bool,
    },
    /// Elements from the front and from the back. Without `rest` the
    /// length is exact.
    Sequence {
        front: Vec<Part<'a>>,
        rest: bool,
        back: Vec<Part<'a>>,
    },
    Deref(Box<Part<'a>>),
    Or(Vec<Shape<'a>>),
    Guarded(Box<Shape<'a>>, &'a TypedNode<TypedExpression>),
}

/// A component of a value: its shape and its declared type.
#[derive(Debug)]
struct Part<'a> {
    shape: Shape<'a>,
    ty: Type,
}

/// A variant of an enum type. A payload field has a name when the
/// variant is declared with named fields.
pub(super) struct Variant {
    pub(super) name: InternedString,
    pub(super) payload: Vec<(Option<InternedString>, Type)>,
}

pub(super) fn text(name: InternedString) -> &'static str {
    name.as_str().unwrap_or("?")
}

pub(super) fn refuse(span: Span, what: impl std::fmt::Display) -> crate::CompilerError {
    crate::CompilerError::Lowering(format!("{what} (at {}..{})", span.start, span.end))
}

/// The names a pattern may bind. One that turns out to be a variant is
/// listed too: which it is depends on the value's type.
pub(crate) fn pattern_names(pattern: &Pattern, names: &mut indexmap::IndexSet<InternedString>) {
    match &pattern.node {
        TypedPattern::Identifier { name, .. } => {
            if text(*name) != "_" {
                names.insert(*name);
            }
        }
        TypedPattern::At { name, pattern, .. } => {
            names.insert(*name);
            pattern_names(pattern, names);
        }
        TypedPattern::Rest {
            name: Some(name), ..
        } => {
            names.insert(*name);
        }
        TypedPattern::Tuple(parts)
        | TypedPattern::Array(parts)
        | TypedPattern::Or(parts)
        | TypedPattern::Enum { fields: parts, .. } => {
            for part in parts {
                pattern_names(part, names);
            }
        }
        TypedPattern::Path {
            args: Some(parts), ..
        } => {
            for part in parts {
                pattern_names(part, names);
            }
        }
        TypedPattern::Struct { fields, .. } => {
            for field in fields {
                pattern_names(&field.pattern, names);
            }
        }
        TypedPattern::Slice {
            prefix,
            middle,
            suffix,
        } => {
            for part in prefix.iter().chain(middle.as_deref()).chain(suffix) {
                pattern_names(part, names);
            }
        }
        TypedPattern::Reference { pattern, .. }
        | TypedPattern::Box(pattern)
        | TypedPattern::Guard { pattern, .. }
        | TypedPattern::When { pattern, .. }
        | TypedPattern::Typed { pattern, .. }
        | TypedPattern::Constructor { pattern, .. } => pattern_names(pattern, names),
        _ => {}
    }
}

impl Shape<'_> {
    /// The names this shape binds, one per binding, in order. The
    /// alternatives of an `Or` bind the same names, so one speaks for all.
    fn bindings(&self, names: &mut Vec<InternedString>) {
        match self {
            Shape::Any | Shape::Literal(_) | Shape::Range { .. } => {}
            Shape::Bind(name, inner) => {
                names.push(*name);
                inner.bindings(names);
            }
            Shape::Variant(_, parts) | Shape::Tuple(parts) => {
                for part in parts {
                    part.shape.bindings(names);
                }
            }
            Shape::Struct(fields) => {
                for (_, part) in fields {
                    part.shape.bindings(names);
                }
            }
            Shape::Sequence { front, back, .. } => {
                for part in front.iter().chain(back) {
                    part.shape.bindings(names);
                }
            }
            Shape::Deref(part) => part.shape.bindings(names),
            Shape::Or(alternatives) => {
                if let Some(first) = alternatives.first() {
                    first.bindings(names);
                }
            }
            Shape::Guarded(inner, _) => inner.bindings(names),
        }
    }
}

impl SsaBuilder {
    pub(super) fn hir_type_of(&self, value: HirId) -> HirType {
        self.function
            .values
            .get(&value)
            .map(|v| v.ty.clone())
            .unwrap_or(HirType::I64)
    }

    /// A type's name for a message.
    pub(super) fn type_text(&self, ty: &Type) -> String {
        match ty {
            Type::Named { id, .. } => self
                .type_registry
                .get_type_by_id(*id)
                .map(|def| text(def.name).to_string())
                .unwrap_or_else(|| "an unknown type".into()),
            Type::Unresolved(name) => text(*name).to_string(),
            Type::Optional(inner) => format!("optional {}", self.type_text(inner)),
            Type::Result { ok_type, err_type } => format!(
                "result of {} or {}",
                self.type_text(ok_type),
                self.type_text(err_type)
            ),
            Type::Primitive(prim) => format!("{prim:?}").to_lowercase(),
            Type::Tuple(types) => {
                let parts: Vec<_> = types.iter().map(|t| self.type_text(t)).collect();
                format!("({})", parts.join(", "))
            }
            Type::Any | Type::Unknown => "an undetermined type".into(),
            Type::Array { element_type, .. } => {
                format!("list of {}", self.type_text(element_type))
            }
            Type::Function { .. } => "a function".into(),
            other => format!("{other:?}"),
        }
    }

    /// Whether `ty` says nothing about the value that has it.
    pub(super) fn is_undetermined(&self, ty: &Type) -> bool {
        match ty {
            Type::Any | Type::Unknown | Type::TypeVar(_) => true,
            Type::Unresolved(name) => self.type_registry.get_type_by_name(*name).is_none(),
            _ => false,
        }
    }

    /// `ty` with what it leaves open, or states at another width than
    /// the value has, taken from the value's lowered type.
    pub(super) fn type_from_value(&self, ty: &Type, lowered: &HirType) -> Type {
        let open = self.is_undetermined(ty)
            || matches!(
                (ty, lowered),
                (Type::Primitive(PrimitiveType::Unit), t) if *t != HirType::Void
            );
        match (ty, lowered) {
            (Type::Tuple(types), HirType::Struct(s)) if types.len() == s.fields.len() => {
                Type::Tuple(
                    types
                        .iter()
                        .zip(s.fields.iter())
                        .map(|(t, h)| self.type_from_value(t, h))
                        .collect(),
                )
            }
            (Type::Optional(inner), HirType::Union(u)) if u.variants.len() == 2 => {
                Type::Optional(Box::new(self.type_from_value(inner, &u.variants[1].ty)))
            }
            (Type::Result { ok_type, err_type }, HirType::Union(u)) if u.variants.len() == 2 => {
                Type::Result {
                    ok_type: Box::new(self.type_from_value(ok_type, &u.variants[0].ty)),
                    err_type: Box::new(self.type_from_value(err_type, &u.variants[1].ty)),
                }
            }
            (Type::Primitive(_), _)
                if Self::scalar_class(lowered).is_some()
                    && Self::scalar_class(&self.convert_type(ty))
                        .is_some_and(|c| Some(c) != Self::scalar_class(lowered)) =>
            {
                self.hir_type_to_typed_ast_type(lowered)
            }
            _ if !open => ty.clone(),
            (_, HirType::Union(u)) => {
                if let Some(def) = u.name.and_then(|n| self.type_registry.get_type_by_name(n)) {
                    return named_type(def.id, self.type_args_from_value(def, u));
                }
                match u.variants.as_slice() {
                    [none, some] if text(none.name) == "None" && text(some.name) == "Some" => {
                        Type::Optional(Box::new(self.type_from_value(&Type::Any, &some.ty)))
                    }
                    [ok, err] if text(ok.name) == "Ok" && text(err.name) == "Err" => Type::Result {
                        ok_type: Box::new(self.type_from_value(&Type::Any, &ok.ty)),
                        err_type: Box::new(self.type_from_value(&Type::Any, &err.ty)),
                    },
                    _ => ty.clone(),
                }
            }
            (_, HirType::Struct(s)) if s.name.is_none() && !s.fields.is_empty() => Type::Tuple(
                s.fields
                    .iter()
                    .map(|h| self.type_from_value(&Type::Any, h))
                    .collect(),
            ),
            (_, HirType::Ptr(inner)) if **inner == HirType::I8 => {
                Type::Primitive(PrimitiveType::String)
            }
            // An object of reference type is held by address.
            (_, HirType::Ptr(inner)) if matches!(&**inner, HirType::Struct(s) if s.name.is_some()) => {
                self.hir_type_to_typed_ast_type(inner)
            }
            (_, lowered) if crate::zrtl::is_dynamic_box_pointer(lowered) => ty.clone(),
            (_, lowered) => self.hir_type_to_typed_ast_type(lowered),
        }
    }

    /// The type arguments of an enum value, read off the payloads that
    /// are a type parameter. Empty when some parameter is in none.
    fn type_args_from_value(
        &self,
        def: &zyntax_typed_ast::TypeDefinition,
        union: &crate::hir::HirUnionType,
    ) -> Vec<Type> {
        let TypeKind::Enum { variants } = &def.kind else {
            return vec![];
        };
        let argument = |param: InternedString| {
            variants.iter().zip(&union.variants).find_map(|(v, held)| {
                let types: Vec<&Type> = match &v.fields {
                    VariantFields::Unit => return None,
                    VariantFields::Tuple(types) => types.iter().collect(),
                    VariantFields::Named(fields) => fields.iter().map(|f| &f.ty).collect(),
                };
                let at = types.iter().position(|ty| match ty {
                    Type::Unresolved(name) => *name == param,
                    Type::TypeVar(var) => var.name == Some(param),
                    _ => false,
                })?;
                let single = types.len() == 1 && matches!(v.fields, VariantFields::Tuple(_));
                let lowered = match &held.ty {
                    HirType::Struct(s) if !single => s.fields.get(at)?,
                    whole => whole,
                };
                Some(self.type_from_value(&Type::Any, lowered))
            })
        };
        def.type_params
            .iter()
            .map(|param| argument(param.name))
            .collect::<Option<Vec<_>>>()
            .unwrap_or_default()
    }

    /// The variants of an enum type, in declaration order, their payload
    /// types with the type's arguments put in. `None` for any other type.
    pub(super) fn enum_variants(&self, ty: &Type) -> Option<Vec<Variant>> {
        let one = |name: &str, payload: Option<&Type>| Variant {
            name: InternedString::new_global(name),
            payload: payload.map(|t| (None, t.clone())).into_iter().collect(),
        };
        let (id, type_args): (_, &[Type]) = match ty {
            Type::Optional(inner) => {
                return Some(vec![one("None", None), one("Some", Some(&**inner))]);
            }
            Type::Result { ok_type, err_type } => {
                return Some(vec![
                    one("Ok", Some(&**ok_type)),
                    one("Err", Some(&**err_type)),
                ]);
            }
            Type::Union(members) => {
                return Some(
                    members
                        .iter()
                        .enumerate()
                        .map(|(index, member)| Variant {
                            name: crate::hir::union_variant_name(index),
                            payload: vec![(None, member.clone())],
                        })
                        .collect(),
                );
            }
            Type::Named { id, type_args, .. } => (self.declaring_type_id(*id), type_args),
            Type::Unresolved(name) => (self.type_registry.get_type_by_name(*name)?.id, &[]),
            _ => return None,
        };
        let def = self.type_registry.get_type_by_id(id)?;
        let TypeKind::Enum { variants } = &def.kind else {
            // The built-in enums, spelled by name.
            return match (text(def.name), type_args) {
                ("Option", [inner]) => Some(vec![one("None", None), one("Some", Some(inner))]),
                ("Result", [ok, err]) => Some(vec![one("Ok", Some(ok)), one("Err", Some(err))]),
                _ => None,
            };
        };
        let instantiated = |ty: &Type| {
            zyntax_typed_ast::TypeRegistry::substitute_type_params(ty, &def.type_params, type_args)
        };
        Some(
            variants
                .iter()
                .map(|variant| Variant {
                    name: variant.name,
                    payload: match &variant.fields {
                        VariantFields::Unit => vec![],
                        VariantFields::Tuple(types) => {
                            types.iter().map(|t| (None, instantiated(t))).collect()
                        }
                        VariantFields::Named(fields) => fields
                            .iter()
                            .map(|f| (Some(f.name), instantiated(&f.ty)))
                            .collect(),
                    },
                })
                .collect(),
        )
    }

    /// A struct type's name and fields, in declaration order.
    fn struct_fields(&self, ty: &Type) -> Option<(InternedString, Vec<(InternedString, Type)>)> {
        let (id, type_args): (_, &[Type]) = match ty {
            Type::Named { id, type_args, .. } => (self.declaring_type_id(*id), type_args),
            Type::Unresolved(name) => (self.type_registry.get_type_by_name(*name)?.id, &[]),
            Type::Struct { fields, .. } => {
                let fields = fields.iter().map(|f| (f.name, f.ty.clone())).collect();
                return Some((InternedString::new_global(""), fields));
            }
            _ => return None,
        };
        let def = self.type_registry.get_type_by_id(id)?;
        // An atomic type hides what it is made of.
        if matches!(def.kind, TypeKind::Enum { .. })
            || (def.fields.is_empty() && matches!(def.kind, TypeKind::Atomic))
        {
            return None;
        }
        let fields = def
            .fields
            .iter()
            .map(|f| {
                let ty = zyntax_typed_ast::TypeRegistry::substitute_type_params(
                    &f.ty,
                    &def.type_params,
                    type_args,
                );
                (f.name, ty)
            })
            .collect();
        Some((def.name, fields))
    }

    /// Resolve an arm's pattern and check that it binds no name twice.
    fn arm_shape<'a>(&self, pattern: &'a Pattern, ty: &Type) -> CompilerResult<Shape<'a>> {
        let shape = self.resolve_pattern(pattern, ty)?;
        let mut names = Vec::new();
        shape.bindings(&mut names);
        let mut seen: IdHashSet<InternedString> = IdHashSet::default();
        for name in names {
            if !seen.insert(name) {
                return Err(refuse(
                    pattern.span,
                    format_args!("a pattern binds `{}` twice", text(name)),
                ));
            }
        }
        Ok(shape)
    }

    fn resolve_pattern<'a>(&self, pattern: &'a Pattern, ty: &Type) -> CompilerResult<Shape<'a>> {
        let span = pattern.span;
        match &pattern.node {
            TypedPattern::Wildcard => Ok(Shape::Any),
            TypedPattern::Identifier { name, .. } => {
                if text(*name) == "_" {
                    return Ok(Shape::Any);
                }
                if let Some(variants) = self.enum_variants(ty) {
                    if variants.iter().any(|v| v.name == *name) {
                        return self.resolve_variant(None, *name, Some(&[]), ty, span);
                    }
                    // Taken as a binding, a misspelt variant would match
                    // every value.
                    if text(*name).starts_with(|c: char| c.is_ascii_uppercase()) {
                        return Err(self.unknown_variant(*name, ty, span));
                    }
                }
                Ok(Shape::Bind(*name, Box::new(Shape::Any)))
            }
            TypedPattern::At { name, pattern, .. } => Ok(Shape::Bind(
                *name,
                Box::new(self.resolve_pattern(pattern, ty)?),
            )),
            TypedPattern::Enum {
                name,
                variant,
                fields,
            } => self.resolve_variant(Some(*name), *variant, Some(fields.as_slice()), ty, span),
            TypedPattern::Path { path, args } => {
                let (Some(variant), owner) = (path.last(), path.iter().rev().nth(1)) else {
                    return Err(refuse(span, "a path pattern names nothing"));
                };
                let fields = args.as_deref().unwrap_or(&[]);
                self.resolve_variant(owner.copied(), *variant, Some(fields), ty, span)
            }
            // One inner pattern stands for the whole payload: a tuple of
            // patterns for a payload of several fields.
            TypedPattern::Constructor {
                constructor: Type::Unresolved(variant),
                pattern: inner,
            } => {
                let count = self
                    .enum_variants(ty)
                    .and_then(|vs| vs.into_iter().find(|v| v.name == *variant))
                    .map(|v| v.payload.len());
                let fields = match (&inner.node, count) {
                    (TypedPattern::Wildcard, _) => None,
                    (TypedPattern::Tuple(parts), Some(n)) if n != 1 => Some(parts.as_slice()),
                    _ => Some(std::slice::from_ref(&**inner)),
                };
                self.resolve_variant(None, *variant, fields, ty, span)
            }
            TypedPattern::Tuple(parts) => {
                let Type::Tuple(types) = ty else {
                    return Err(refuse(
                        span,
                        format_args!(
                            "a tuple pattern cannot match a value of type {}",
                            self.type_text(ty)
                        ),
                    ));
                };
                if parts.len() != types.len() {
                    return Err(refuse(
                        span,
                        format_args!(
                            "a tuple pattern of {} elements cannot match a tuple of {}",
                            parts.len(),
                            types.len()
                        ),
                    ));
                }
                Ok(Shape::Tuple(self.resolve_parts(
                    parts.iter().map(Some).zip(types.iter().cloned()),
                )?))
            }
            TypedPattern::Struct { name, fields } => {
                self.resolve_struct_pattern(*name, fields, ty, span)
            }
            TypedPattern::Array(parts) => {
                let rest = parts
                    .iter()
                    .position(|p| matches!(p.node, TypedPattern::Rest { .. }));
                match rest {
                    Some(at) => self.resolve_sequence(
                        &parts[..at],
                        Some(&parts[at]),
                        &parts[at + 1..],
                        ty,
                        span,
                    ),
                    None => self.resolve_sequence(parts, None, &[], ty, span),
                }
            }
            TypedPattern::Slice {
                prefix,
                middle,
                suffix,
            } => self.resolve_sequence(prefix, middle.as_deref(), suffix, ty, span),
            TypedPattern::Literal(TypedLiteralPattern::Null) if matches!(ty, Type::Optional(_)) => {
                Ok(Shape::Variant(0, vec![]))
            }
            TypedPattern::Literal(literal) => Ok(Shape::Literal(literal)),
            TypedPattern::Range {
                start,
                end,
                inclusive,
            } => {
                let empty = match (&start.node, &end.node) {
                    (TypedLiteralPattern::Integer(a), TypedLiteralPattern::Integer(b)) => {
                        a > b || (a == b && !inclusive)
                    }
                    (TypedLiteralPattern::Float(a), TypedLiteralPattern::Float(b)) => {
                        a > b || (a == b && !inclusive)
                    }
                    (TypedLiteralPattern::Char(a), TypedLiteralPattern::Char(b)) => {
                        a > b || (a == b && !inclusive)
                    }
                    (TypedLiteralPattern::Byte(a), TypedLiteralPattern::Byte(b)) => {
                        a > b || (a == b && !inclusive)
                    }
                    _ => {
                        return Err(refuse(
                            span,
                            "a range pattern needs two numbers or two characters",
                        ));
                    }
                };
                if empty {
                    return Err(refuse(span, "a range pattern holds no value"));
                }
                Ok(Shape::Range {
                    start: &start.node,
                    end: &end.node,
                    inclusive: *inclusive,
                })
            }
            TypedPattern::Reference { pattern, .. } => {
                let Type::Reference { ty: pointee, .. } = ty else {
                    return Err(refuse(
                        span,
                        format_args!(
                            "a reference pattern cannot match a value of type {}",
                            self.type_text(ty)
                        ),
                    ));
                };
                Ok(Shape::Deref(Box::new(Part {
                    shape: self.resolve_pattern(pattern, pointee)?,
                    ty: (**pointee).clone(),
                })))
            }
            TypedPattern::Or(alternatives) => {
                let shapes = alternatives
                    .iter()
                    .map(|p| self.resolve_pattern(p, ty))
                    .collect::<CompilerResult<Vec<_>>>()?;
                let names = |shape: &Shape| {
                    let mut names = Vec::new();
                    shape.bindings(&mut names);
                    names.sort_by_key(|n| text(*n));
                    names
                };
                let Some(first) = shapes.first().map(names) else {
                    return Err(refuse(span, "a pattern has no alternative"));
                };
                if shapes.iter().any(|s| names(s) != first) {
                    return Err(refuse(
                        span,
                        "the alternatives of a pattern must bind the same names",
                    ));
                }
                Ok(Shape::Or(shapes))
            }
            TypedPattern::Guard { pattern, condition }
            | TypedPattern::When { pattern, condition } => Ok(Shape::Guarded(
                Box::new(self.resolve_pattern(pattern, ty)?),
                condition,
            )),
            TypedPattern::Typed { pattern, ty: named } if named == ty => {
                self.resolve_pattern(pattern, ty)
            }
            other => {
                let kind = format!("{other:?}");
                let kind = kind
                    .split(|c: char| !c.is_ascii_alphanumeric())
                    .next()
                    .unwrap_or_default()
                    .to_lowercase();
                Err(refuse(
                    span,
                    format_args!("a pattern of kind `{kind}` is not supported here"),
                ))
            }
        }
    }

    /// Resolve the patterns given for the components of a value. `None`
    /// is a component the pattern leaves out.
    fn resolve_parts<'a>(
        &self,
        parts: impl Iterator<Item = (Option<&'a Pattern>, Type)>,
    ) -> CompilerResult<Vec<Part<'a>>> {
        parts
            .map(|(pattern, ty)| {
                let shape = match pattern {
                    Some(pattern) => self.resolve_pattern(pattern, &ty)?,
                    None => Shape::Any,
                };
                Ok(Part { shape, ty })
            })
            .collect()
    }

    pub(super) fn unknown_variant(
        &self,
        name: InternedString,
        ty: &Type,
        span: Span,
    ) -> crate::CompilerError {
        let known: Vec<_> = self
            .enum_variants(ty)
            .unwrap_or_default()
            .iter()
            .map(|v| format!("`{}`", text(v.name)))
            .collect();
        refuse(
            span,
            format_args!(
                "`{}` is not a variant of {}, which has {}",
                text(name),
                self.type_text(ty),
                known.join(", ")
            ),
        )
    }

    /// `fields` is `None` when the pattern does not look at the payload.
    fn resolve_variant<'a>(
        &self,
        owner: Option<InternedString>,
        name: InternedString,
        fields: Option<&'a [Pattern]>,
        ty: &Type,
        span: Span,
    ) -> CompilerResult<Shape<'a>> {
        let Some(variants) = self.enum_variants(ty) else {
            return Err(refuse(
                span,
                format_args!(
                    "the variant pattern `{}` cannot match a value of type {}",
                    text(name),
                    self.type_text(ty)
                ),
            ));
        };
        if let (Some(owner), Type::Named { .. }) = (owner, ty)
            && !names_type(text(owner), &self.type_text(ty))
        {
            return Err(refuse(
                span,
                format_args!(
                    "a pattern of {} cannot match a value of type {}",
                    text(owner),
                    self.type_text(ty)
                ),
            ));
        }
        let Some(index) = variants.iter().position(|v| v.name == name) else {
            return Err(self.unknown_variant(name, ty, span));
        };
        let payload = variants
            .into_iter()
            .nth(index)
            .map(|v| v.payload)
            .unwrap_or_default();
        let types = payload.into_iter().map(|(_, ty)| ty);
        let parts = match fields {
            None => self.resolve_parts(types.map(|ty| (None, ty)))?,
            Some(fields) if fields.len() == types.len() => {
                self.resolve_parts(fields.iter().map(Some).zip(types))?
            }
            Some(fields) => {
                return Err(refuse(
                    span,
                    format_args!(
                        "variant `{}` has {} fields but the pattern gives {}",
                        text(name),
                        types.len(),
                        fields.len()
                    ),
                ));
            }
        };
        Ok(Shape::Variant(index, parts))
    }

    /// A pattern that names fields: of a struct, or of an enum variant
    /// declared with named fields.
    fn resolve_struct_pattern<'a>(
        &self,
        name: InternedString,
        fields: &'a [zyntax_typed_ast::typed_ast::TypedFieldPattern],
        ty: &Type,
        span: Span,
    ) -> CompilerResult<Shape<'a>> {
        let (variant, declared) = match self.enum_variants(ty) {
            Some(variants) => {
                let Some(index) = variants.iter().position(|v| v.name == name) else {
                    return Err(self.unknown_variant(name, ty, span));
                };
                let mut declared = Vec::new();
                for (field, ty) in &variants[index].payload {
                    let Some(field) = field else {
                        return Err(refuse(
                            span,
                            format_args!("the fields of variant `{}` have no names", text(name)),
                        ));
                    };
                    declared.push((*field, ty.clone()));
                }
                (Some(index), declared)
            }
            None => {
                let Some((declared_name, declared)) = self.struct_fields(ty) else {
                    return Err(refuse(
                        span,
                        format_args!(
                            "a struct pattern cannot match a value of type {}",
                            self.type_text(ty)
                        ),
                    ));
                };
                // A pattern without a name takes the value's type.
                if text(name) != "" && text(declared_name) != "" && name != declared_name {
                    return Err(refuse(
                        span,
                        format_args!(
                            "a pattern of {} cannot match a value of type {}",
                            text(name),
                            text(declared_name)
                        ),
                    ));
                }
                (None, declared)
            }
        };
        for (i, field) in fields.iter().enumerate() {
            if !declared.iter().any(|(name, _)| *name == field.name) {
                return Err(refuse(
                    span,
                    format_args!(
                        "`{}` has no field `{}`",
                        if variant.is_some() {
                            text(name).to_string()
                        } else {
                            self.type_text(ty)
                        },
                        text(field.name)
                    ),
                ));
            }
            if fields[..i].iter().any(|f| f.name == field.name) {
                return Err(refuse(
                    span,
                    format_args!("a pattern names the field `{}` twice", text(field.name)),
                ));
            }
        }
        let names: Vec<_> = declared.iter().map(|(name, _)| *name).collect();
        let parts = self.resolve_parts(declared.into_iter().map(|(name, ty)| {
            let given = fields.iter().find(|f| f.name == name);
            (given.map(|f| &*f.pattern), ty)
        }))?;
        Ok(match variant {
            Some(index) => Shape::Variant(index, parts),
            None => Shape::Struct(names.into_iter().zip(parts).collect()),
        })
    }

    fn resolve_sequence<'a>(
        &self,
        front: &'a [Pattern],
        rest: Option<&'a Pattern>,
        back: &'a [Pattern],
        ty: &Type,
        span: Span,
    ) -> CompilerResult<Shape<'a>> {
        if !matches!(ty, Type::Array { .. }) && !self.declares_list(ty) {
            return Err(refuse(
                span,
                format_args!(
                    "a list pattern cannot match a value of type {}",
                    self.type_text(ty)
                ),
            ));
        }
        if let Some(rest) = rest
            && !matches!(
                rest.node,
                TypedPattern::Rest { name: None, .. } | TypedPattern::Wildcard
            )
        {
            return Err(refuse(
                rest.span,
                "the elements a list pattern leaves out cannot be bound to a name",
            ));
        }
        let element = self.declared_element_type(ty).unwrap_or(Type::Any);
        let each = |parts: &'a [Pattern]| {
            self.resolve_parts(
                parts
                    .iter()
                    .map(Some)
                    .zip(std::iter::repeat(element.clone())),
            )
        };
        Ok(Shape::Sequence {
            front: each(front)?,
            rest: rest.is_some(),
            back: each(back)?,
        })
    }

    // ---- match statements -------------------------------------------------

    /// Evaluate a match statement's value in the block that ends with
    /// the statement. `id` is that block's id in the typed CFG; the
    /// blocks testing the value refer to the match by it. Returns the
    /// block evaluation ended in.
    pub(super) fn begin_match(
        &mut self,
        id: HirId,
        mut block: HirId,
        matched: &zyntax_typed_ast::typed_ast::TypedMatch,
    ) -> CompilerResult<HirId> {
        let value = self.translate_operand(&mut block, &matched.scrutinee)?;
        let ty = self.matched_type(&matched.scrutinee, value);
        self.check_covered(&matched.arms, &ty, matched.scrutinee.span)?;
        let scope = self.enter_arms(block, &matched.arms)?;
        self.matches.insert(id, ActiveMatch { value, ty, scope });
        Ok(block)
    }

    pub(super) fn matched_type(
        &self,
        scrutinee: &TypedNode<TypedExpression>,
        value: HirId,
    ) -> Type {
        let lowered = self.hir_type_of(value);
        self.type_from_value(&self.resolve_expr_type(scrutinee), &lowered)
    }

    fn active_match(&self, id: HirId) -> CompilerResult<ActiveMatch> {
        self.matches.get(&id).cloned().ok_or_else(|| {
            crate::CompilerError::Lowering("a match arm is lowered before its value".into())
        })
    }

    /// Lower the test of one arm of the match `id`. See
    /// [`Self::test_pattern`] for the targets.
    pub(super) fn test_arm(
        &mut self,
        id: HirId,
        block: HirId,
        pattern: &Pattern,
        targets: (HirId, HirId),
        missed: HirId,
    ) -> CompilerResult<()> {
        let ActiveMatch { value, ty, scope } = self.active_match(id)?;
        // Control comes here from an earlier arm that did not match, and
        // its bindings are over.
        self.leave_arms(block, &scope);
        self.test_pattern(block, pattern, value, &ty, targets, missed)
    }

    /// The match `id` has no arm left.
    pub(super) fn end_match(&mut self, id: HirId, block: HirId) -> CompilerResult<()> {
        let active = self.active_match(id)?;
        self.leave_arms(block, &active.scope);
        self.unmatched_blocks.insert(block);
        Ok(())
    }

    /// Give back what the arm at position `arm` of the match `id` hides,
    /// on a jump that leaves it from `block`.
    pub(super) fn leave_match_arm(
        &mut self,
        id: HirId,
        arm: usize,
        block: HirId,
    ) -> CompilerResult<()> {
        let active = self.active_match(id)?;
        self.leave_arm(block, &active.scope, arm);
        Ok(())
    }

    /// Note what the names bound by `arms` mean before the match.
    pub(super) fn enter_arms(
        &mut self,
        block: HirId,
        arms: &[TypedMatchArm],
    ) -> CompilerResult<ArmScope> {
        let mut binders: indexmap::IndexMap<InternedString, Vec<usize>> = indexmap::IndexMap::new();
        for (index, arm) in arms.iter().enumerate() {
            let mut names = indexmap::IndexSet::new();
            pattern_names(&arm.pattern, &mut names);
            for name in names {
                binders.entry(name).or_default().push(index);
            }
        }
        let mut scope = ArmScope::default();
        for (name, arms) in binders {
            if !self.names_a_local(name) {
                scope.local.push(name);
                continue;
            }
            if self.stack_slots.contains_key(&name) {
                return Err(crate::CompilerError::Lowering(format!(
                    "a pattern binds `{0}`, which hides a variable whose address is taken; \
                     give the binding another name",
                    text(name)
                )));
            }
            let Some(hir_ty) = self.var_types.get(&name).cloned() else {
                scope.local.push(name);
                continue;
            };
            let value = self.read_variable(name, block);
            scope.hidden.push(HiddenVariable {
                name,
                arms,
                value,
                hir_ty,
                ty: self.var_typed_ast_types.get(&name).cloned(),
                captured: self.captured.contains(&name),
            });
        }
        Ok(scope)
    }

    /// End the bindings of one arm in `block`. A variable only another
    /// arm hides keeps what this one assigned to it.
    pub(super) fn leave_arm(&mut self, block: HirId, scope: &ArmScope, arm: usize) {
        for hidden in scope.hidden.iter().filter(|h| h.arms.contains(&arm)) {
            self.write_variable(hidden.name, block, hidden.value);
        }
    }

    /// End the bindings of every arm lowered so far in `block`, where
    /// none of them matched. No block of those arms is lowered after
    /// this one, so the names' types go back as well.
    pub(super) fn leave_arms(&mut self, block: HirId, scope: &ArmScope) {
        for hidden in &scope.hidden {
            self.write_variable(hidden.name, block, hidden.value);
            self.var_types.insert(hidden.name, hidden.hir_ty.clone());
            match &hidden.ty {
                Some(ty) => self.var_typed_ast_types.insert(hidden.name, ty.clone()),
                None => self.var_typed_ast_types.remove(&hidden.name),
            };
            if hidden.captured {
                self.captured.insert(hidden.name);
            }
        }
        self.ended_bindings.extend(scope.local.iter().copied());
    }

    // ---- tests ------------------------------------------------------------

    /// Branch from `block` to `matched` when `value` matches, with the
    /// names of the pattern bound, and to `missed` when not. `body` is
    /// the arm's body, which only `matched` leads to; it is the same
    /// block when the arm has no guard.
    pub(super) fn test_pattern(
        &mut self,
        block: HirId,
        pattern: &Pattern,
        value: HirId,
        ty: &Type,
        (matched, body): (HirId, HirId),
        missed: HirId,
    ) -> CompilerResult<()> {
        let shape = self.arm_shape(pattern, ty)?;
        let mut bound = Vec::new();
        self.test_shape(
            block,
            &shape,
            value,
            ty,
            pattern.span,
            (matched, missed),
            &mut bound,
        )?;
        // Every way to the matched block binds these, to one value. A
        // closure captures what its own block defines, so the body has
        // them as well.
        for (name, value) in bound {
            self.write_variable(name, matched, value);
            if body != matched {
                self.write_variable(name, body, value);
            }
        }
        Ok(())
    }

    /// `targets` is where to go on a match and on a miss. `bound` gets
    /// every name with a single value at the matched target.
    #[allow(clippy::too_many_arguments)]
    fn test_shape(
        &mut self,
        block: HirId,
        shape: &Shape,
        value: HirId,
        ty: &Type,
        span: Span,
        targets: (HirId, HirId),
        bound: &mut Vec<(InternedString, HirId)>,
    ) -> CompilerResult<()> {
        let (matched, missed) = targets;
        match shape {
            Shape::Any => self.set_pattern_branch(block, matched),
            Shape::Bind(name, inner) => {
                self.bind_name(block, *name, value, ty);
                if !self.stack_slots.contains_key(name) {
                    bound.push((*name, value));
                }
                self.test_shape(block, inner, value, ty, span, targets, bound)?;
            }
            Shape::Variant(index, parts) => {
                let HirType::Union(union) = self.hir_type_of(value) else {
                    return Err(refuse(
                        span,
                        format_args!(
                            "a value of type {} is not held as an enum here",
                            self.type_text(ty)
                        ),
                    ));
                };
                let Some(variant) = union.variants.get(*index) else {
                    return Err(refuse(span, "an enum value lacks the variant matched"));
                };
                let is_variant = self.emit_variant_test(block, value, &union, *index);
                if parts.iter().all(|p| matches!(p.shape, Shape::Any)) {
                    self.set_pattern_cond_branch(block, is_variant, matched, missed);
                    return Ok(());
                }
                let inside = self.create_pattern_block();
                self.set_pattern_cond_branch(block, is_variant, inside, missed);
                self.sealed_blocks.insert(inside);
                let read = self.read_payload(inside, value, variant, *index, parts, span)?;
                self.test_parts(inside, read, span, targets, bound)?;
            }
            Shape::Tuple(parts) => {
                let read = self.read_fields(block, value, parts, span)?;
                self.test_parts(block, read, span, targets, bound)?;
            }
            Shape::Struct(fields) => {
                let mut block = block;
                let read = self.read_named_fields(&mut block, value, ty, fields, span)?;
                self.test_parts(block, read, span, targets, bound)?;
            }
            Shape::Literal(literal) => {
                let mut block = block;
                let equal = self.emit_literal_test(&mut block, literal, value, ty, span)?;
                self.set_pattern_cond_branch(block, equal, matched, missed);
            }
            Shape::Range {
                start,
                end,
                inclusive,
            } => {
                use crate::hir::BinaryOp as Op;
                let at = self.hir_type_of(value);
                let start = self.pattern_number(start, &at, ty, span)?;
                let end = self.pattern_number(end, &at, ty, span)?;
                let float = Self::float_type_width(&at).is_some();
                let (from, to) = match (float, inclusive) {
                    (false, true) => (Op::Ge, Op::Le),
                    (false, false) => (Op::Ge, Op::Lt),
                    (true, true) => (Op::FGe, Op::FLe),
                    (true, false) => (Op::FGe, Op::FLt),
                };
                let from = self.emit_bin(block, from, &at, value, start);
                let to = self.emit_bin(block, to, &at, value, end);
                let inside = self.emit_bin(block, Op::And, &HirType::Bool, from, to);
                self.set_pattern_cond_branch(block, inside, matched, missed);
            }
            Shape::Sequence { front, rest, back } => {
                use crate::hir::BinaryOp as Op;
                let needed = (front.len() + back.len()) as i64;
                if needed == 0 && *rest {
                    self.set_pattern_branch(block, matched);
                    return Ok(());
                }
                let len = self.emit_sequence_len(block, value, ty, span)?;
                let needed_const = self.scalar_const(&HirType::I64, HirConstant::I64(needed));
                let op = if *rest { Op::Ge } else { Op::Eq };
                let fits = self.emit_bin(block, op, &HirType::I64, len, needed_const);
                let mut inside = self.create_pattern_block();
                self.set_pattern_cond_branch(block, fits, inside, missed);
                self.sealed_blocks.insert(inside);

                let i64_ty = Type::Primitive(PrimitiveType::I64);
                let object = self.hold(inside, value, ty, span);
                let mut read = Vec::new();
                for (i, part) in front.iter().chain(back).enumerate() {
                    if matches!(part.shape, Shape::Any) {
                        continue;
                    }
                    let index = if i < front.len() {
                        typed_node(
                            TypedExpression::Literal(TypedLiteral::Integer(i as i128)),
                            i64_ty.clone(),
                            span,
                        )
                    } else {
                        let from_end = needed - i as i64;
                        let from_end = self.scalar_const(&HirType::I64, HirConstant::I64(from_end));
                        let at = self.emit_bin(inside, Op::Sub, &HirType::I64, len, from_end);
                        self.hold(inside, at, &i64_ty, span)
                    };
                    let element = typed_node(
                        TypedExpression::Index(TypedIndex {
                            object: Box::new(object.clone()),
                            index: Box::new(index),
                            checked: false,
                        }),
                        Type::Unknown,
                        span,
                    );
                    let element = self.translate_operand(&mut inside, &element)?;
                    read.push((part, element));
                }
                self.test_parts(inside, read, span, targets, bound)?;
            }
            Shape::Deref(part) => {
                let pointee = self.read_pointee(block, value, &part.ty);
                self.test_shape(block, &part.shape, pointee, &part.ty, span, targets, bound)?;
            }
            Shape::Or(alternatives) => {
                let mut at = block;
                let mut types: Option<Vec<(InternedString, HirType)>> = None;
                for (i, alternative) in alternatives.iter().enumerate() {
                    let next = if i + 1 == alternatives.len() {
                        missed
                    } else {
                        self.create_pattern_block()
                    };
                    // The alternatives meet at the target, where a name
                    // is the phi of what each of them bound.
                    let mut own = Vec::new();
                    self.test_shape(at, alternative, value, ty, span, (matched, next), &mut own)?;
                    if next != missed {
                        self.sealed_blocks.insert(next);
                    }
                    let mut names = Vec::new();
                    alternative.bindings(&mut names);
                    names.sort_by_key(|n| text(*n));
                    let bound_types: Vec<_> = names
                        .into_iter()
                        .map(|n| (n, self.var_types.get(&n).cloned().unwrap_or(HirType::I64)))
                        .collect();
                    match &types {
                        None => types = Some(bound_types),
                        Some(first) if *first != bound_types => {
                            return Err(refuse(
                                span,
                                "the alternatives of a pattern bind a name at different types",
                            ));
                        }
                        Some(_) => {}
                    }
                    at = next;
                }
            }
            Shape::Guarded(inner, condition) => {
                let mut guard = self.create_pattern_block();
                self.test_shape(block, inner, value, ty, span, (guard, missed), bound)?;
                self.sealed_blocks.insert(guard);
                let holds = self.translate_operand(&mut guard, condition)?;
                self.set_pattern_cond_branch(guard, holds, matched, missed);
            }
        }
        Ok(())
    }

    /// Bind the names of a pattern that takes every value of its type.
    /// One that may not match is refused: nothing says what happens then.
    pub(super) fn bind_pattern(
        &mut self,
        block: &mut HirId,
        pattern: &Pattern,
        value: HirId,
        ty: &Type,
    ) -> CompilerResult<()> {
        let shape = self.arm_shape(pattern, ty)?;
        if let Some(missed) = self.missed_by(&shape, ty) {
            return Err(refuse(
                pattern.span,
                format_args!(
                    "this pattern does not take every value, such as `{missed}`; match on the \
                     value instead"
                ),
            ));
        }
        self.bind_shape(block, &shape, value, ty, pattern.span)
    }

    fn bind_shape(
        &mut self,
        block: &mut HirId,
        shape: &Shape,
        value: HirId,
        ty: &Type,
        span: Span,
    ) -> CompilerResult<()> {
        let read = match shape {
            Shape::Any | Shape::Literal(_) => return Ok(()),
            Shape::Bind(name, inner) => {
                self.bind_name(*block, *name, value, ty);
                return self.bind_shape(block, inner, value, ty, span);
            }
            Shape::Tuple(parts) => self.read_fields(*block, value, parts, span)?,
            Shape::Struct(fields) => self.read_named_fields(block, value, ty, fields, span)?,
            Shape::Variant(index, parts) => {
                let HirType::Union(union) = self.hir_type_of(value) else {
                    return Err(refuse(span, "the value is not held as an enum here"));
                };
                let Some(variant) = union.variants.get(*index) else {
                    return Err(refuse(span, "an enum value lacks the variant matched"));
                };
                self.read_payload(*block, value, variant, *index, parts, span)?
            }
            Shape::Deref(part) => vec![(&**part, self.read_pointee(*block, value, &part.ty))],
            Shape::Range { .. } | Shape::Sequence { .. } | Shape::Or(_) | Shape::Guarded(..) => {
                return Err(refuse(
                    span,
                    "a pattern of this kind binds names only in a match",
                ));
            }
        };
        for (part, value) in read {
            let ty = self.type_from_value(&part.ty, &self.hir_type_of(value));
            self.bind_shape(block, &part.shape, value, &ty, span)?;
        }
        Ok(())
    }

    fn read_pointee(&mut self, block: HirId, value: HirId, ty: &Type) -> HirId {
        let lowered = self.convert_type(ty);
        let pointee = self.create_value(lowered.clone(), HirValueKind::Instruction);
        self.add_instruction(
            block,
            HirInstruction::Load {
                result: pointee,
                ptr: value,
                align: crate::value_layout::align_of_hir_ty(&lowered) as u32,
                ty: lowered,
                volatile: false,
            },
        );
        pointee
    }

    /// The payload fields of `variant` that a pattern looks at. The
    /// caller knows `value` holds that variant.
    fn read_payload<'p, 'a>(
        &mut self,
        block: HirId,
        value: HirId,
        variant: &crate::hir::HirUnionVariant,
        index: usize,
        parts: &'p [Part<'a>],
        span: Span,
    ) -> CompilerResult<Vec<(&'p Part<'a>, HirId)>> {
        if parts.iter().all(|p| matches!(p.shape, Shape::Any)) {
            return Ok(vec![]);
        }
        let payload = self.read_variant(block, value, variant, index);
        // Named fields are held as a struct even when there is one.
        let single = !matches!(
            &variant.ty,
            HirType::Struct(s) if s.name == Some(variant.name) && s.fields.len() == 1
        );
        match parts {
            [part] if single => Ok(vec![(part, payload)]),
            _ => self.read_fields(block, payload, parts, span),
        }
    }

    /// The fields of a struct that a pattern looks at, read by name.
    fn read_named_fields<'p, 'a>(
        &mut self,
        block: &mut HirId,
        value: HirId,
        ty: &Type,
        fields: &'p [(InternedString, Part<'a>)],
        span: Span,
    ) -> CompilerResult<Vec<(&'p Part<'a>, HirId)>> {
        let object = self.hold(*block, value, ty, span);
        let mut read = Vec::new();
        for (name, part) in fields {
            if matches!(part.shape, Shape::Any) {
                continue;
            }
            let access = typed_node(
                TypedExpression::Field(TypedFieldAccess {
                    object: Box::new(object.clone()),
                    field: *name,
                }),
                Type::Unknown,
                span,
            );
            read.push((part, self.translate_operand(block, &access)?));
        }
        Ok(read)
    }

    /// The fields a pattern looks at of a value held as a struct without
    /// field names: a tuple, or a payload of several fields.
    fn read_fields<'p, 'a>(
        &mut self,
        block: HirId,
        value: HirId,
        parts: &'p [Part<'a>],
        span: Span,
    ) -> CompilerResult<Vec<(&'p Part<'a>, HirId)>> {
        let HirType::Struct(aggregate) = self.hir_type_of(value) else {
            return Err(refuse(span, "the value matched is not held as a tuple"));
        };
        let mut read = Vec::new();
        for (index, part) in parts.iter().enumerate() {
            if matches!(part.shape, Shape::Any) {
                continue;
            }
            let Some(field_ty) = aggregate.fields.get(index).cloned() else {
                return Err(refuse(
                    span,
                    "a pattern names more fields than the value has",
                ));
            };
            let field = self.create_value(field_ty.clone(), HirValueKind::Instruction);
            self.add_instruction(
                block,
                HirInstruction::ExtractValue {
                    result: field,
                    ty: field_ty,
                    aggregate: value,
                    indices: vec![index as u32],
                },
            );
            read.push((part, field));
        }
        Ok(read)
    }

    /// Test components already read, in order; one miss is a miss.
    fn test_parts(
        &mut self,
        block: HirId,
        parts: Vec<(&Part, HirId)>,
        span: Span,
        (matched, missed): (HirId, HirId),
        bound: &mut Vec<(InternedString, HirId)>,
    ) -> CompilerResult<()> {
        if parts.is_empty() {
            self.set_pattern_branch(block, matched);
            return Ok(());
        }
        let last = parts.len() - 1;
        let mut at = block;
        for (i, (part, value)) in parts.into_iter().enumerate() {
            let next = if i == last {
                matched
            } else {
                self.create_pattern_block()
            };
            let ty = self.type_from_value(&part.ty, &self.hir_type_of(value));
            self.test_shape(at, &part.shape, value, &ty, span, (next, missed), bound)?;
            if next != matched {
                self.sealed_blocks.insert(next);
            }
            at = next;
        }
        Ok(())
    }

    fn bind_name(&mut self, block: HirId, name: InternedString, value: HirId, ty: &Type) {
        self.ended_bindings.remove(&name);
        self.captured.remove(&name);
        self.var_typed_ast_types.insert(name, ty.clone());
        let hir_ty = self.hir_type_of(value);
        self.define_local(name, block, value, hir_ty);
    }

    /// An expression that reads `value`, for lowering the rest of a test
    /// the way the same operation is lowered elsewhere.
    fn hold(
        &mut self,
        block: HirId,
        value: HirId,
        ty: &Type,
        span: Span,
    ) -> TypedNode<TypedExpression> {
        self.pattern_temps += 1;
        let name = InternedString::new_global(&format!("__matched_{}", self.pattern_temps));
        let hir_ty = self.hir_type_of(value);
        self.var_types.insert(name, hir_ty);
        self.var_typed_ast_types.insert(name, ty.clone());
        self.write_variable(name, block, value);
        typed_node(TypedExpression::Variable(name), ty.clone(), span)
    }

    /// Whether the enum `value` holds the variant at `index`.
    pub(super) fn emit_variant_test(
        &mut self,
        block: HirId,
        value: HirId,
        union: &crate::hir::HirUnionType,
        index: usize,
    ) -> HirId {
        let tag_ty = (*union.discriminant_type).clone();
        let tag = self.create_value(tag_ty.clone(), HirValueKind::Instruction);
        self.add_instruction(
            block,
            HirInstruction::GetUnionDiscriminant {
                result: tag,
                union_val: value,
            },
        );
        let expected = int_const_for(&tag_ty, union.variants[index].discriminant as i128);
        let expected = self.scalar_const(&tag_ty, expected);
        self.emit_bin(block, crate::hir::BinaryOp::Eq, &tag_ty, tag, expected)
    }

    /// A number or character of a pattern as a constant of the type it
    /// is compared at.
    fn pattern_number(
        &mut self,
        literal: &TypedLiteralPattern,
        at: &HirType,
        ty: &Type,
        span: Span,
    ) -> CompilerResult<HirId> {
        let mismatch = || {
            refuse(
                span,
                format_args!(
                    "a pattern of another kind cannot match a value of type {}",
                    self.type_text(ty)
                ),
            )
        };
        // A character is no number to match with, though it is held as one.
        if let Type::Primitive(held) = ty
            && (*held == PrimitiveType::Char) != matches!(literal, TypedLiteralPattern::Char(_))
        {
            return Err(mismatch());
        }
        let integer = match literal {
            TypedLiteralPattern::Integer(i) => *i,
            TypedLiteralPattern::Char(c) => *c as i128,
            TypedLiteralPattern::Byte(b) => *b as i128,
            TypedLiteralPattern::Float(f) => {
                let constant = match at {
                    HirType::F32 => HirConstant::F32(*f as f32),
                    HirType::F64 => HirConstant::F64(*f),
                    _ => return Err(mismatch()),
                };
                return Ok(self.scalar_const(at, constant));
            }
            _ => return Err(mismatch()),
        };
        let constant = match at {
            HirType::F32 => HirConstant::F32(integer as f32),
            HirType::F64 => HirConstant::F64(integer as f64),
            _ => {
                let Some((width, signed)) = Self::int_type_width_and_sign(at) else {
                    return Err(mismatch());
                };
                if !integer_fits(integer, width, signed) {
                    return Err(refuse(
                        span,
                        format_args!(
                            "the pattern {integer} is outside the values of type {}",
                            self.type_text(ty)
                        ),
                    ));
                }
                int_const_for(at, integer)
            }
        };
        Ok(self.scalar_const(at, constant))
    }

    fn emit_literal_test(
        &mut self,
        block: &mut HirId,
        literal: &TypedLiteralPattern,
        value: HirId,
        ty: &Type,
        span: Span,
    ) -> CompilerResult<HirId> {
        use crate::hir::BinaryOp as Op;
        let at = self.hir_type_of(value);
        // What equality means for these is the language's, so they go
        // the way an equality in the source does.
        let compared = match literal {
            TypedLiteralPattern::String(s) if matches!(&at, HirType::Ptr(inner) if **inner == HirType::I8) => {
                Some((
                    TypedLiteral::String(*s),
                    Type::Primitive(PrimitiveType::String),
                ))
            }
            TypedLiteralPattern::Null if matches!(at, HirType::Ptr(_)) => {
                Some((TypedLiteral::Null, ty.clone()))
            }
            _ => None,
        };
        if let Some((literal, literal_ty)) = compared {
            let held = self.hold(*block, value, &literal_ty, span);
            let equal = typed_node(
                TypedExpression::Binary(TypedBinary {
                    op: FrontendOp::Eq,
                    left: Box::new(held),
                    right: Box::new(typed_node(
                        TypedExpression::Literal(literal),
                        literal_ty,
                        span,
                    )),
                }),
                Type::Primitive(PrimitiveType::Bool),
                span,
            );
            return self.translate_operand(block, &equal);
        }
        match (literal, &at) {
            (TypedLiteralPattern::Bool(b), HirType::Bool) => {
                let expected = self.scalar_const(&HirType::Bool, HirConstant::Bool(*b));
                Ok(self.emit_bin(*block, Op::Eq, &HirType::Bool, value, expected))
            }
            (TypedLiteralPattern::Unit, _)
                if matches!(ty, Type::Primitive(PrimitiveType::Unit)) =>
            {
                Ok(self.scalar_const(&HirType::Bool, HirConstant::Bool(true)))
            }
            _ => {
                let expected = self.pattern_number(literal, &at, ty, span)?;
                let op = if Self::float_type_width(&at).is_some() {
                    Op::FEq
                } else {
                    Op::Eq
                };
                Ok(self.emit_bin(*block, op, &at, value, expected))
            }
        }
    }

    /// The number of elements of a list or fixed-size array.
    fn emit_sequence_len(
        &mut self,
        block: HirId,
        value: HirId,
        ty: &Type,
        span: Span,
    ) -> CompilerResult<HirId> {
        let fixed = match self.hir_type_of(value) {
            HirType::Array(_, n) => Some(n),
            HirType::Ptr(inner) => match &*inner {
                HirType::Array(_, n) => Some(*n),
                HirType::Struct(_) => None,
                _ => match ty {
                    Type::Array {
                        size: Some(ConstValue::Int(n)),
                        ..
                    } => Some(*n as u64),
                    Type::Array {
                        size: Some(ConstValue::UInt(n)),
                        ..
                    } => Some(*n),
                    _ => None,
                },
            },
            HirType::Struct(_) => None,
            _ => {
                return Err(refuse(
                    span,
                    format_args!(
                        "the length of a value of type {} is not known here",
                        self.type_text(ty)
                    ),
                ));
            }
        };
        match fixed {
            Some(n) => Ok(self.scalar_const(&HirType::I64, HirConstant::I64(n as i64))),
            None => self.emit_list_len(block, value),
        }
    }

    fn create_pattern_block(&mut self) -> HirId {
        self.new_block()
    }

    pub(super) fn set_pattern_branch(&mut self, block_id: HirId, target: HirId) {
        self.term_dirty.push(block_id);
        self.function.blocks.get_mut(&block_id).unwrap().terminator =
            HirTerminator::Branch { target };
    }

    pub(super) fn set_pattern_cond_branch(
        &mut self,
        block_id: HirId,
        condition: HirId,
        true_target: HirId,
        false_target: HirId,
    ) {
        self.term_dirty.push(block_id);
        self.function.blocks.get_mut(&block_id).unwrap().terminator = HirTerminator::CondBranch {
            condition,
            true_target,
            false_target,
        };
    }
}

/// Whether a type written `written` is the one registered as
/// `registered`, which has its module before a `$` when imported.
pub(super) fn names_type(written: &str, registered: &str) -> bool {
    registered == written
        || registered
            .strip_suffix(written)
            .is_some_and(|module| module.ends_with('$'))
}

/// Whether `value` is one of the integers of `width` bits.
pub(super) fn integer_fits(value: i128, width: u8, signed: bool) -> bool {
    match (width, signed) {
        (128, true) => true,
        (128, false) => value >= 0,
        (width, true) => {
            let limit = 1i128 << (width - 1);
            (-limit..limit).contains(&value)
        }
        (width, false) => (0..1i128 << width).contains(&value),
    }
}

/// The type a registry entry declares, applied to `type_args`.
pub(super) fn named_type(id: zyntax_typed_ast::TypeId, type_args: Vec<Type>) -> Type {
    Type::Named {
        id,
        type_args,
        const_args: vec![],
        variance: vec![],
        nullability: zyntax_typed_ast::type_registry::NullabilityKind::NonNull,
    }
}
