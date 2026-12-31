//! Whether the arms of a match cover every value of its type.
//!
//! This is the matrix algorithm of Maranget, "Warnings for pattern
//! matching": each row is an arm, each column a component still to be
//! looked at. The first column is split by the variants its type has,
//! until some row takes every value or no row is left. In the second
//! case the way there spells out a value no arm takes.

use super::*;

type Row<'s, 'a> = Vec<&'s Shape<'a>>;

impl Shape<'_> {
    /// Whether matching this runs a condition, so that it may refuse a
    /// value its pattern takes.
    fn is_guarded(&self) -> bool {
        let any = |parts: &[Part]| parts.iter().any(|p| p.shape.is_guarded());
        match self {
            Shape::Guarded(..) => true,
            Shape::Any | Shape::Literal(_) | Shape::Range { .. } => false,
            Shape::Bind(_, inner) => inner.is_guarded(),
            Shape::Variant(_, parts) | Shape::Tuple(parts) => any(parts),
            Shape::Struct(fields) => fields.iter().any(|(_, p)| p.shape.is_guarded()),
            Shape::Sequence { front, back, .. } => any(front) || any(back),
            Shape::Deref(part) => part.shape.is_guarded(),
            Shape::Or(alternatives) => alternatives.iter().any(Shape::is_guarded),
        }
    }
}

/// One way a value of some type can be made, and what it is made of.
struct Form {
    name: String,
    /// The components' names, when they are given by name.
    fields: Option<Vec<InternedString>>,
    parts: Vec<Type>,
}

impl Form {
    fn plain(name: impl Into<String>, parts: Vec<Type>) -> Self {
        Form {
            name: name.into(),
            fields: None,
            parts,
        }
    }

    /// A value of this form with the given components, as source.
    fn spell(&self, parts: &[String]) -> String {
        match &self.fields {
            Some(names) => {
                let parts: Vec<_> = names
                    .iter()
                    .zip(parts)
                    .map(|(name, part)| format!("{}: {part}", text(*name)))
                    .collect();
                format!("{} {{ {} }}", self.name, parts.join(", "))
            }
            None if parts.is_empty() && !self.name.is_empty() => self.name.clone(),
            None => format!("{}({})", self.name, parts.join(", ")),
        }
    }
}

impl SsaBuilder {
    /// Refuse a match with a value none of its arms takes. A guard may
    /// say no, so a guarded arm takes no value for certain.
    pub(super) fn check_covered(
        &self,
        arms: &[TypedMatchArm],
        ty: &Type,
        span: Span,
    ) -> CompilerResult<()> {
        let any = Shape::Any;
        let shapes = arms
            .iter()
            .filter(|arm| arm.guard.is_none())
            .map(|arm| self.arm_shape(&arm.pattern, ty))
            .collect::<CompilerResult<Vec<_>>>()?;
        let rows: Vec<Row> = shapes
            .iter()
            .filter(|shape| !shape.is_guarded())
            .map(|shape| vec![shape])
            .collect();
        match self.uncovered(&rows, std::slice::from_ref(ty), &any) {
            None => Ok(()),
            Some(missed) => Err(refuse(
                span,
                format_args!("no arm of this match takes `{}`", missed.join(", ")),
            )),
        }
    }

    /// A value of type `ty` that `shape` alone does not take.
    pub(super) fn missed_by(&self, shape: &Shape, ty: &Type) -> Option<String> {
        let any = Shape::Any;
        let rows: Vec<Row> = if shape.is_guarded() {
            vec![]
        } else {
            vec![vec![shape]]
        };
        self.uncovered(&rows, std::slice::from_ref(ty), &any)
            .map(|missed| missed.join(", "))
    }

    /// Values for the columns, of types `types`, that no row takes.
    fn uncovered<'s, 'a>(
        &self,
        rows: &[Row<'s, 'a>],
        types: &[Type],
        any: &'s Shape<'a>,
    ) -> Option<Vec<String>> {
        let Some((first, rest)) = types.split_first() else {
            return rows.is_empty().then(Vec::new);
        };
        let mut split = Vec::new();
        for row in rows {
            Self::split_heads(row, any, &mut split);
        }
        let forms = if split.iter().all(|row| matches!(row[0], Shape::Any)) {
            None
        } else {
            self.forms(first)
        };
        let Some(forms) = forms else {
            // The type has too many values to list, or no row looks at
            // them: only rows that take every value count.
            let open: Vec<Row> = split
                .iter()
                .filter(|row| matches!(row[0], Shape::Any))
                .map(|row| row[1..].to_vec())
                .collect();
            let mut missed = self.uncovered(&open, rest, any)?;
            missed.insert(0, "_".into());
            return Some(missed);
        };
        for (index, form) in forms.iter().enumerate() {
            let width = form.parts.len();
            let rows: Vec<Row> = split
                .iter()
                .filter_map(|row| {
                    let mut parts: Row = match row[0] {
                        Shape::Any => vec![any; width],
                        Shape::Variant(at, parts) if *at == index => {
                            parts.iter().map(|p| &p.shape).collect()
                        }
                        Shape::Tuple(parts) => parts.iter().map(|p| &p.shape).collect(),
                        Shape::Struct(fields) => fields.iter().map(|(_, p)| &p.shape).collect(),
                        Shape::Deref(part) => vec![&part.shape],
                        Shape::Literal(TypedLiteralPattern::Bool(b)) if *b as usize == index => {
                            vec![]
                        }
                        Shape::Literal(TypedLiteralPattern::Unit) => vec![],
                        _ => return None,
                    };
                    parts.extend_from_slice(&row[1..]);
                    Some(parts)
                })
                .collect();
            let mut types = form.parts.clone();
            types.extend_from_slice(rest);
            if let Some(mut missed) = self.uncovered(&rows, &types, any) {
                let after = missed.split_off(width);
                let mut value = vec![form.spell(&missed)];
                value.extend(after);
                return Some(value);
            }
        }
        None
    }

    /// `row` with its first pattern bare: a binding is what it binds, and
    /// each alternative is a row.
    fn split_heads<'s, 'a>(row: &Row<'s, 'a>, any: &'s Shape<'a>, out: &mut Vec<Row<'s, 'a>>) {
        let with = |head: &'s Shape<'a>| {
            let mut row = row.clone();
            row[0] = head;
            row
        };
        match row[0] {
            Shape::Bind(_, inner) => Self::split_heads(&with(inner), any, out),
            Shape::Or(alternatives) => {
                for alternative in alternatives {
                    Self::split_heads(&with(alternative), any, out);
                }
            }
            Shape::Sequence { front, rest, back }
                if *rest && front.is_empty() && back.is_empty() =>
            {
                out.push(with(any));
            }
            _ => out.push(row.clone()),
        }
    }

    /// Every form a value of `ty` can have, in the order the patterns
    /// number them. `None` for a type with too many to list.
    fn forms(&self, ty: &Type) -> Option<Vec<Form>> {
        if let Some(variants) = self.enum_variants(ty) {
            return Some(
                variants
                    .into_iter()
                    .map(|variant| {
                        let fields: Option<Vec<_>> =
                            variant.payload.iter().map(|(name, _)| *name).collect();
                        Form {
                            name: text(variant.name).to_string(),
                            fields: fields.filter(|names| !names.is_empty()),
                            parts: variant.payload.into_iter().map(|(_, ty)| ty).collect(),
                        }
                    })
                    .collect(),
            );
        }
        match ty {
            Type::Primitive(PrimitiveType::Bool) => Some(vec![
                Form::plain("false", vec![]),
                Form::plain("true", vec![]),
            ]),
            Type::Primitive(PrimitiveType::Unit) => Some(vec![Form::plain("", vec![])]),
            Type::Tuple(types) => Some(vec![Form::plain("", types.clone())]),
            Type::Reference { ty, .. } => Some(vec![Form::plain("&", vec![(**ty).clone()])]),
            _ => {
                let (name, fields) = self.struct_fields(ty)?;
                let (names, parts) = fields.into_iter().unzip();
                Some(vec![Form {
                    name: text(name).to_string(),
                    fields: Some(names),
                    parts,
                }])
            }
        }
    }
}
