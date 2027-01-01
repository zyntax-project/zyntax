//! A value shown by a format, as in `{x:>8.2f}` inside text.
//!
//! The format is read here, where the type it is for is known, so one
//! that cannot show the value is refused. The runtime gets it packed.

use super::patterns::refuse;
use super::*;
use crate::hir::{CastOp, HirCallable};
use zyntax_typed_ast::Span;
use zyntax_typed_ast::typed_ast::TypedLiteral;

/// What a call of a value and its format is called.
pub(super) const FORMAT_AS: &str = "__fstring_format_as__";

/// `[[fill]align][sign][0][width][.precision][type]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Format {
    fill: char,
    /// `<`, `>`, `^`, or `=` for between the sign and the digits.
    align: Option<u8>,
    /// `+` or a space, which a number that is not negative starts with.
    sign: Option<u8>,
    width: u16,
    precision: Option<u16>,
    kind: Option<u8>,
}

/// The widest field and the most digits after the point.
const WIDEST: u16 = 4095;

impl Format {
    fn read(text: &str) -> Result<Self, String> {
        let mut format = Self {
            fill: ' ',
            align: None,
            sign: None,
            width: 0,
            precision: None,
            kind: None,
        };
        let align = |c: Option<char>| c.filter(|c| "<>^=".contains(*c)).map(|c| c as u8);
        let mut rest = text.chars().peekable();
        let second = text.chars().nth(1);
        if let Some(side) = align(second) {
            format.fill = rest.next().unwrap_or(' ');
            rest.next();
            format.align = Some(side);
        } else if let Some(side) = align(rest.peek().copied()) {
            rest.next();
            format.align = Some(side);
        }
        if let Some(sign) = rest.next_if(|c| matches!(c, '+' | '-' | ' ')) {
            format.sign = (sign != '-').then_some(sign as u8);
        }
        if rest.next_if_eq(&'0').is_some() && format.align.is_none() {
            format.fill = '0';
            format.align = Some(b'=');
        }
        let mut number = |rest: &mut std::iter::Peekable<std::str::Chars<'_>>| {
            let mut n: Option<u16> = None;
            while let Some(digit) = rest.peek().and_then(|c| c.to_digit(10)) {
                rest.next();
                n = Some(
                    n.unwrap_or(0)
                        .saturating_mul(10)
                        .saturating_add(digit as u16),
                );
            }
            match n {
                Some(n) if n > WIDEST => Err(format!("{WIDEST} is the largest size")),
                n => Ok(n),
            }
        };
        format.width = number(&mut rest)?.unwrap_or(0);
        if rest.next_if_eq(&'.').is_some() {
            let digits = number(&mut rest)?.ok_or("a number has to follow the '.'")?;
            format.precision = Some(digits);
        }
        format.kind = rest.next_if(|c| "dxXobfeEs%".contains(*c)).map(|c| c as u8);
        match rest.next() {
            None => Ok(format),
            Some(c) => Err(format!(
                "'{c}' is not part of a format; one is written \
                 [[fill]align][sign][0][width][.precision][type], with the type one of \
                 d x X o b f e E % s"
            )),
        }
    }

    /// One word for the runtime: the fill in 21 bits, the alignment, the
    /// sign and the type in 7 each, the width in 12, and in 10 the
    /// precision plus one. Nothing stated is 0.
    fn packed(self) -> Option<i64> {
        let precision = match self.precision {
            None => 0,
            Some(n) => n + 1,
        };
        (precision < 1 << 9).then_some(())?;
        Some(
            self.fill as i64
                | i64::from(self.align.unwrap_or(0)) << 21
                | i64::from(self.sign.unwrap_or(0)) << 28
                | i64::from(self.kind.unwrap_or(0)) << 35
                | i64::from(self.width) << 42
                | i64::from(precision) << 54,
        )
    }
}

impl SsaBuilder {
    /// Text of `value` in the format `call` has as its second argument.
    pub(super) fn translate_format_as(
        &mut self,
        block: &mut HirId,
        args: &[TypedNode<TypedExpression>],
        span: Span,
    ) -> CompilerResult<HirId> {
        let [shown, format] = args else {
            return Err(refuse(span, "a format goes with one value"));
        };
        let TypedExpression::Literal(TypedLiteral::String(text)) = &format.node else {
            return Err(refuse(span, "a format has to be written out as text"));
        };
        let text = text.resolve_global().unwrap_or_default();
        let bad = |why: String| refuse(format.span, format!("the format '{text}': {why}"));
        let format = Format::read(&text).map_err(bad)?;
        let packed = format
            .packed()
            .ok_or_else(|| bad("at most 510 digits can follow the point".to_string()))?;

        let value = self.translate_operand(block, shown)?;
        let block = *block;
        let ty = self.hir_type_of(value);
        let integer = Self::int_type_width_and_sign(&ty);
        let float = matches!(ty, HirType::F32 | HirType::F64);
        let numeric = integer.is_some() || float;
        let takes = match format.kind {
            None => true,
            Some(b's') => !numeric,
            Some(b'd' | b'x' | b'X' | b'o' | b'b') => integer.is_some(),
            Some(_) => numeric,
        };
        if !takes {
            let what = match (integer, float) {
                (Some(_), _) => "an integer",
                (_, true) => "a float",
                _ => "a value that is not a number",
            };
            let kind = format.kind.map_or(' ', char::from);
            return Err(bad(format!("'{kind}' does not show {what}")));
        }
        if !numeric {
            if format.sign.is_some() || format.align == Some(b'=') {
                return Err(bad(
                    "a sign or padding after it goes with a number only".to_string()
                ));
            }
            if matches!(
                self.resolve_expr_type(shown),
                Type::Any | Type::Unknown | Type::Dynamic
            ) {
                return Err(bad(
                    "the type of the value is not known here; convert it with 'as' first"
                        .to_string(),
                ));
            }
        }
        let points = matches!(format.kind, Some(b'f' | b'e' | b'E' | b'%'));
        if numeric && !points && format.precision.is_some() {
            return Err(bad(
                "digits after the point go with 'f', 'e' or '%', as in .2f".to_string(),
            ));
        }

        let wide = match integer {
            Some((width, _)) if width > 64 => {
                return Err(refuse(
                    span,
                    "a 128-bit integer cannot be printed; convert it to 64 bits first",
                ));
            }
            Some((_, true)) => Some(HirType::I64),
            Some((_, false)) => Some(HirType::U64),
            None => None,
        };
        let (symbol, value) = match wide {
            Some(wide) => {
                let signed = wide == HirType::I64;
                let held = self.hold_at(block, value, &wide);
                if points {
                    let op = if signed {
                        CastOp::SiToFp
                    } else {
                        CastOp::UiToFp
                    };
                    let held = self.emit_cast(block, op, held, HirType::F64);
                    ("$IO$format_float_as", held)
                } else if signed {
                    ("$IO$format_int_as", held)
                } else {
                    ("$IO$format_uint_as", held)
                }
            }
            None if points => (
                "$IO$format_float_as",
                self.hold_at(block, value, &HirType::F64),
            ),
            None => {
                let value = self.printable(block, value, span)?;
                let text = self.text_from(block, "$IO$format_dynamic", vec![value]);
                let symbol = if float {
                    "$IO$format_digits_as"
                } else {
                    "$IO$format_text_as"
                };
                (symbol, text)
            }
        };
        let packed = self.create_value(
            HirType::I64,
            HirValueKind::Constant(crate::hir::HirConstant::I64(packed)),
        );
        Ok(self.text_from(block, symbol, vec![value, packed]))
    }

    /// Call the runtime's `symbol`, which gives text.
    fn text_from(&mut self, block: HirId, symbol: &str, args: Vec<HirId>) -> HirId {
        let text = self.create_value(
            HirType::Ptr(Arc::new(HirType::I8)),
            HirValueKind::Instruction,
        );
        self.add_instruction(
            block,
            HirInstruction::Call {
                result: Some(text),
                callee: HirCallable::Symbol(symbol.to_string()),
                args,
                type_args: vec![],
                const_args: vec![],
                is_tail: false,
            },
        );
        text
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_format_is_read_by_its_parts() {
        let read = |text| Format::read(text).unwrap();
        let plain = read("");
        assert_eq!(plain.packed(), Some(' ' as i64));
        assert_eq!(
            read("*^+12.3f"),
            Format {
                fill: '*',
                align: Some(b'^'),
                sign: Some(b'+'),
                width: 12,
                precision: Some(3),
                kind: Some(b'f'),
            }
        );
        assert_eq!(
            read("05d"),
            Format {
                fill: '0',
                align: Some(b'='),
                width: 5,
                kind: Some(b'd'),
                ..plain
            }
        );
        // A stated side keeps its fill, whatever a leading zero asks for.
        assert_eq!(
            read("<05"),
            Format {
                align: Some(b'<'),
                width: 5,
                ..plain
            }
        );
        assert_eq!(
            read("<<3"),
            Format {
                fill: '<',
                align: Some(b'<'),
                width: 3,
                ..plain
            }
        );
    }

    #[test]
    fn what_is_no_format_is_refused() {
        for text in ["q", ".f", "5 ", "d5", "99999", ",", "é"] {
            assert!(Format::read(text).is_err(), "{text}");
        }
        assert_eq!(Format::read(".600f").unwrap().packed(), None);
    }
}
