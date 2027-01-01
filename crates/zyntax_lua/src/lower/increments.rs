//! `t[k] = (t[k] or 0) + c`, the counting idiom, as one lookup.

use super::*;

/// The name `e` spells when it is a plain variable read.
fn name_of(e: &Expression) -> Option<&TokenReference> {
    match e {
        Expression::Var(Var::Name(token)) => Some(token),
        _ => None,
    }
}

/// `(a or 0)` or `a`: what is added to, and whether `or 0` was there.
fn added_to(e: &Expression) -> Option<&Expression> {
    let Expression::Parentheses { expression, .. } = e else {
        return Some(e);
    };
    let Expression::BinaryOperator {
        lhs,
        binop: BinOp::Or(_),
        rhs,
    } = &**expression
    else {
        return None;
    };
    let Expression::Number(zero) = &**rhs else {
        return None;
    };
    matches!(
        crate::host::parse_numeral(zero.token().to_string().trim()),
        crate::host::Numeral::Int(0)
    )
    .then_some(&**lhs)
}

impl<'m, 'a> Lowerer<'m, 'a> {
    /// The table and key names of `t[k]` for two local variables.
    fn local_index<'e>(
        &self,
        prefix: &'e Prefix,
        suffixes: &[&'e Suffix],
    ) -> Option<(&'e TokenReference, &'e TokenReference)> {
        let Prefix::Name(table) = prefix else {
            return None;
        };
        let [
            Suffix::Index(ast::Index::Brackets {
                expression: key, ..
            }),
        ] = suffixes
        else {
            return None;
        };
        let key = name_of(key)?;
        let local = |token: &TokenReference| {
            matches!(
                self.scopes().binding(token),
                Some(Binding::Local(_) | Binding::Upvalue(_))
            )
        };
        (local(table) && local(key)).then_some((table, key))
    }

    /// `target = value` when it is `t[k] = (t[k] or 0) + c` or
    /// `t[k] = t[k] + c` for local variables `t` and `k`, `k` a string
    /// and `c` an integer literal: a call that does it in one lookup
    /// for a table with no metatable whose `k` holds an integer, and
    /// the statement as written when the call says it did not.
    pub(super) fn fused_increment(
        &mut self,
        target: &Var,
        value: &Expression,
        span: Span,
    ) -> Result<Option<St>> {
        let Var::Expression(written) = target else {
            return Ok(None);
        };
        let written_suffixes: Vec<&Suffix> = written.suffixes().collect();
        let Some((table, key)) = self.local_index(written.prefix(), &written_suffixes) else {
            return Ok(None);
        };
        let Expression::BinaryOperator {
            lhs,
            binop: BinOp::Plus(_),
            rhs,
        } = value
        else {
            return Ok(None);
        };
        let Expression::Number(literal) = &**rhs else {
            return Ok(None);
        };
        let crate::host::Numeral::Int(delta) =
            crate::host::parse_numeral(literal.token().to_string().trim())
        else {
            return Ok(None);
        };
        let Some(Expression::Var(Var::Expression(read))) = added_to(lhs) else {
            return Ok(None);
        };
        let read_suffixes: Vec<&Suffix> = read.suffixes().collect();
        let Some((read_table, read_key)) = self.local_index(read.prefix(), &read_suffixes) else {
            return Ok(None);
        };
        let same = |a: &TokenReference, b: &TokenReference| {
            self.scopes().binding(a) == self.scopes().binding(b)
        };
        if !same(table, read_table) || !same(key, read_key) {
            return Ok(None);
        }
        let key_expr = Expression::Var(Var::Name(key.clone()));
        let table_expr = Expression::Var(Var::Name(table.clone()));
        if self.typer().ty_of(&key_expr) != Ty::Str {
            return Ok(None);
        }
        let table_ty = self.typer().ty_of(&table_expr);
        if !matches!(table_ty, Ty::Table | Ty::Shape(_) | Ty::Any | Ty::Unknown) {
            return Ok(None);
        }
        let t = self.expr(&table_expr)?;
        let k = self.expr(&key_expr)?;
        let (callee, receiver) = match t.ty {
            Ty::Table | Ty::Shape(_) => ("zl_table_incr_str", t.node),
            _ => ("zl_incr_str", self.boxed(t)),
        };
        let bool_t = prim(PrimitiveType::Bool);
        let done = call(
            callee,
            vec![receiver, k.node, int_lit(delta, span)],
            bool_t.clone(),
            span,
        );
        let v = self.expr(value)?;
        let original = self.assign_target(target, v, false, span)?;
        Ok(Some(if_(
            unary(UnaryOp::Not, done, bool_t, span),
            vec![original],
            None,
            span,
        )))
    }
}
