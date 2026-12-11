//! `string.byte(s, i)` and `s:byte(i)` as one value, read from an integer.

use super::*;

impl<'m, 'a> Lowerer<'m, 'a> {
    /// The call ending `suffixes` when it is `string.byte(s, i)` or
    /// `s:byte(i)` of a string `s` and an integer `i` (1 when absent),
    /// its first value as an integer or nil: a helper gives the byte or
    /// -1, and the value is built from that, with no box between. None
    /// for any other call, which the general path answers.
    pub(super) fn single_byte(
        &mut self,
        prefix: &Prefix,
        suffixes: &[&Suffix],
        span: Span,
    ) -> Result<Option<Val>> {
        if !self.typer().is_string_byte(prefix, suffixes) {
            return Ok(None);
        }
        let receiver;
        let (subject, position) = match suffixes.last() {
            Some(Suffix::Call(ast::Call::AnonymousCall(args))) => {
                match self.args_exprs(args).as_slice() {
                    [s] => (*s, None),
                    [s, i] => (*s, Some(*i)),
                    _ => return Ok(None),
                }
            }
            Some(Suffix::Call(ast::Call::MethodCall(m))) if suffixes.len() == 1 => {
                receiver = match prefix {
                    Prefix::Name(token) => Expression::Var(Var::Name(token.clone())),
                    Prefix::Expression(e) => (**e).clone(),
                    _ => return Ok(None),
                };
                match self.args_exprs(m.args()).as_slice() {
                    [] => (&receiver, None),
                    [i] => (&receiver, Some(*i)),
                    _ => return Ok(None),
                }
            }
            _ => return Ok(None),
        };
        let typer = self.typer();
        if typer.ty_of(subject) != Ty::Str || position.is_some_and(|e| typer.ty_of(e) != Ty::Int) {
            return Ok(None);
        }
        let s = self.expr(subject)?;
        let i = match position {
            Some(e) => self.expr(e)?,
            None => Val {
                node: int_lit(1, span),
                ty: Ty::Int,
            },
        };
        let (s, i) = (self.coerce(s, Ty::Str), self.coerce(i, Ty::Int));
        let int_t = prim(PrimitiveType::I64);
        let mut pre = Vec::new();
        let byte = self.hold(
            Val {
                node: call("zl_string_byte_int", vec![s, i], int_t, span),
                ty: Ty::Int,
            },
            &mut pre,
        );
        let none = binary(
            BinaryOp::Lt,
            byte.node.clone(),
            int_lit(0, span),
            prim(PrimitiveType::Bool),
            span,
        );
        let number = self.int_number(byte.node, span);
        let value = if_value(none, scalar_of_nil(span), number, number_type(), span);
        Ok(Some(Val {
            node: block_value(pre, value, span),
            ty: Ty::IntOrNil,
        }))
    }
}
