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

/// Which of its type's values a form stands for.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Of {
    /// Those of the variant the patterns number alike.
    Variant,
    /// Sequences of this many elements, or of at least as many.
    Length { count: usize, or_more: bool },
    /// The integers or characters from the first to the last.
    Span(i128, i128),
}

/// One way a value of some type can be made, and what it is made of.
struct Form {
    of: Of,
    name: String,
    /// The components' names, when they are given by name.
    fields: Option<Vec<InternedString>>,
    parts: Vec<Type>,
}

impl Form {
    fn plain(name: impl Into<String>, parts: Vec<Type>) -> Self {
        Form {
            of: Of::Variant,
            name: name.into(),
            fields: None,
            parts,
        }
    }

    /// The patterns `head` has for the parts of this form, when it takes
    /// values of the form at all. `index` is the form's place.
    fn parts_of<'s, 'a>(
        &self,
        index: usize,
        head: &'s Shape<'a>,
        any: &'s Shape<'a>,
    ) -> Option<Row<'s, 'a>> {
        let width = self.parts.len();
        let shapes = |parts: &'s [Part<'a>]| parts.iter().map(|p| &p.shape);
        Some(match head {
            Shape::Any => vec![any; width],
            Shape::Variant(at, parts) if *at == index => shapes(parts).collect(),
            Shape::Tuple(parts) => shapes(parts).collect(),
            Shape::Struct(fields) => fields.iter().map(|(_, p)| &p.shape).collect(),
            Shape::Deref(part) => vec![&part.shape],
            Shape::Sequence { front, rest, back } => {
                let Of::Length { count, or_more } = self.of else {
                    return None;
                };
                let given = front.len() + back.len();
                if given > count || (!rest && (given < count || or_more)) {
                    return None;
                }
                shapes(front)
                    .chain(std::iter::repeat_n(any, count - given))
                    .chain(shapes(back))
                    .collect()
            }
            Shape::Literal(TypedLiteralPattern::Bool(b)) if *b as usize == index => vec![],
            Shape::Literal(TypedLiteralPattern::Unit) => vec![],
            Shape::Literal(_) | Shape::Range { .. } => match (self.of, span_of(head)) {
                (Of::Span(first, last), Some((from, to))) if from <= first && last <= to => vec![],
                _ => return None,
            },
            _ => return None,
        })
    }

    /// A value of this form with the given components, as source.
    fn spell(&self, parts: &[String]) -> String {
        if let Of::Length { or_more, .. } = self.of {
            let rest = or_more.then(|| "..".to_string());
            let parts: Vec<_> = parts.iter().cloned().chain(rest).collect();
            return format!("[{}]", parts.join(", "));
        }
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

/// The integers or characters `shape` takes, when it is one or a range of
/// them.
fn span_of(shape: &Shape) -> Option<(i128, i128)> {
    let number = |literal: &TypedLiteralPattern| match literal {
        TypedLiteralPattern::Integer(n) => Some(*n),
        TypedLiteralPattern::Char(c) => Some(*c as i128),
        TypedLiteralPattern::Byte(b) => Some(*b as i128),
        _ => None,
    };
    match shape {
        Shape::Literal(literal) => number(literal).map(|n| (n, n)),
        Shape::Range {
            start,
            end,
            inclusive,
        } => Some((number(start)?, number(end)? - i128::from(!inclusive))),
        _ => None,
    }
}

/// The least and the greatest value of an integer type or of `char`.
fn bounds(ty: &Type) -> Option<(i128, i128)> {
    let Type::Primitive(prim) = ty else {
        return None;
    };
    let signed = |bits: u32| (-(1i128 << (bits - 1)), (1i128 << (bits - 1)) - 1);
    let unsigned = |bits: u32| (0, (1i128 << bits) - 1);
    let word = crate::target_pointer_size() as u32 * 8;
    Some(match prim {
        PrimitiveType::I8 => signed(8),
        PrimitiveType::I16 => signed(16),
        PrimitiveType::I32 => signed(32),
        PrimitiveType::I64 => signed(64),
        PrimitiveType::ISize => signed(word),
        PrimitiveType::U8 => unsigned(8),
        PrimitiveType::U16 => unsigned(16),
        PrimitiveType::U32 => unsigned(32),
        PrimitiveType::U64 => unsigned(64),
        PrimitiveType::USize => unsigned(word),
        PrimitiveType::Char => (0, char::MAX as i128),
        _ => return None,
    })
}

/// The values from `least` to `greatest`, cut wherever a range or literal
/// among `heads` starts or ends, so each takes all of a piece or none. What
/// lies between single values is spelled as any other value.
fn pieces<'s, 'a: 's>(
    heads: impl Iterator<Item = &'s Shape<'a>>,
    (least, greatest): (i128, i128),
    character: bool,
) -> Vec<Form> {
    let mut starts = vec![least];
    let mut ranges = false;
    for head in heads {
        if let Some((from, to)) = span_of(head) {
            starts.extend([from, to + 1]);
            ranges |= matches!(head, Shape::Range { .. });
        }
    }
    starts.retain(|at| (least..=greatest).contains(at));
    starts.sort_unstable();
    starts.dedup();
    let ends = starts.iter().skip(1).map(|next| next - 1).chain([greatest]);
    let spell = |n: i128| match char::from_u32(n as u32) {
        Some(c) if character => format!("{c:?}"),
        _ => n.to_string(),
    };
    // No character has a number from d800 to dfff.
    let none = |first: i128, last: i128| character && first >= 0xd800 && last <= 0xdfff;
    starts
        .iter()
        .zip(ends)
        .filter(|(first, last)| !none(**first, *last))
        .map(|(&first, last)| Form {
            of: Of::Span(first, last),
            name: if first == last {
                spell(first)
            } else if !ranges {
                "_".to_string()
            } else {
                format!("{}..={}", spell(first), spell(last))
            },
            fields: None,
            parts: vec![],
        })
        .collect()
}

/// Sequences of each length the patterns among `heads` tell apart, and
/// the longer ones as one form. `None` when no head is a sequence.
fn lengths<'s, 'a: 's>(heads: impl Iterator<Item = &'s Shape<'a>>) -> Option<Vec<Form>> {
    let mut element = None;
    let mut longest = None::<(usize, usize, usize)>;
    for head in heads {
        let Shape::Sequence { front, rest, back } = head else {
            continue;
        };
        element = element.or_else(|| front.iter().chain(back).next().map(|p| p.ty.clone()));
        let (exact, ahead, behind) = longest.get_or_insert((0, 0, 0));
        if *rest {
            *ahead = front.len().max(*ahead);
            *behind = back.len().max(*behind);
        } else {
            *exact = front.len().max(*exact);
        }
    }
    let (exact, ahead, behind) = longest?;
    let most = (exact + 1).max(ahead + behind);
    let element = element.unwrap_or(Type::Unknown);
    Some(
        (0..=most)
            .map(|count| Form {
                of: Of::Length {
                    count,
                    or_more: count == most,
                },
                name: String::new(),
                fields: None,
                parts: vec![element.clone(); count],
            })
            .collect(),
    )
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
            let heads = || split.iter().map(|row| row[0]);
            lengths(heads())
                .or_else(|| {
                    let character = matches!(first, Type::Primitive(PrimitiveType::Char));
                    Some(pieces(heads(), bounds(first)?, character))
                })
                .or_else(|| self.forms(first))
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
                    let mut parts = form.parts_of(index, row[0], any)?;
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
                            of: Of::Variant,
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
                    of: Of::Variant,
                    name: text(name).to_string(),
                    fields: Some(names),
                    parts,
                }])
            }
        }
    }
}
