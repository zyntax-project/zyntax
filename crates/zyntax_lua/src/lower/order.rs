//! When an operand is read, against the code that runs around it.
//!
//! Lua's code generator copies a variable where a list or a call takes
//! it, and leaves a local where it is as an operand, a table or a key:
//! what runs in between may assign it. An upvalue or a global is copied
//! out either way.

use super::*;

/// The name `e` is, in parentheses or not.
pub(super) fn plain_name(e: &Expression) -> Option<&TokenReference> {
    match e {
        Expression::Parentheses { expression, .. } => plain_name(expression),
        Expression::Var(Var::Name(token)) => Some(token),
        _ => None,
    }
}

/// [`plain_name`] of the head of an index or a call.
pub(super) fn prefix_name(prefix: &Prefix) -> Option<&TokenReference> {
    match prefix {
        Prefix::Name(token) => Some(token),
        Prefix::Expression(e) => plain_name(e),
        _ => None,
    }
}

/// Whether `e` is a numeral that is plainly not zero.
fn nonzero_numeral(e: &Expression) -> bool {
    matches!(e, Expression::Number(token)
        if token.token().to_string().contains(|c| matches!(c, '1'..='9')))
}

/// Whether `test` holds of any key or value a constructor makes.
fn fields_any(t: &ast::TableConstructor, test: impl Fn(&Expression) -> bool) -> bool {
    t.fields().iter().any(|f| match f {
        ast::Field::NoKey(value) | ast::Field::NameKey { value, .. } => test(value),
        ast::Field::ExpressionKey { key, value, .. } => test(key) || test(value),
        _ => true,
    })
}

impl<'m, 'a> Lowerer<'m, 'a> {
    /// Whether evaluating `e` may run the program's code or raise: a
    /// call, or an operation its operands' types do not settle.
    pub(super) fn may_run_code(&self, e: &Expression) -> bool {
        self.may_run_within(e, 16)
    }

    /// [`Self::may_run_code`], looking `levels` deep: what is nested
    /// further may.
    fn may_run_within(&self, e: &Expression, levels: u32) -> bool {
        let Some(levels) = levels.checked_sub(1) else {
            return true;
        };
        let runs = |e: &Expression| self.may_run_within(e, levels);
        match e {
            Expression::Number(_)
            | Expression::String(_)
            | Expression::Symbol(_)
            | Expression::Function(_) => false,
            Expression::Parentheses { expression, .. } => runs(expression),
            Expression::Var(Var::Name(token)) => match self.scopes().binding(token) {
                Some(Binding::Local(_) | Binding::Upvalue(_)) => false,
                Some(Binding::Field(..)) => true,
                _ => self.scopes().dynamic_globals,
            },
            Expression::TableConstructor(t) => fields_any(t, runs),
            Expression::UnaryOperator { unop, expression } => {
                runs(expression)
                    || match unop {
                        UnOp::Not(_) => false,
                        UnOp::Hash(_) => self.typer().ty_of(expression) != Ty::Str,
                        UnOp::Tilde(_) => self.typer().ty_of(expression) != Ty::Int,
                        _ => !self.typer().ty_of(expression).is_number(),
                    }
            }
            Expression::BinaryOperator { lhs, binop, rhs } => {
                runs(lhs) || runs(rhs) || !self.settled_operation(lhs, binop, rhs)
            }
            _ => true,
        }
    }

    /// Whether the types of the operands leave no metamethod and no
    /// error to the operation.
    fn settled_operation(&self, lhs: &Expression, op: &BinOp, rhs: &Expression) -> bool {
        let (a, b) = (self.typer().ty_of(lhs), self.typer().ty_of(rhs));
        let both = |test: fn(Ty) -> bool| test(a) && test(b);
        match op {
            BinOp::And(_) | BinOp::Or(_) => true,
            BinOp::TwoEqual(_) | BinOp::TildeEqual(_) => both(|t| t.is_scalar() || t == Ty::Str),
            BinOp::TwoDots(_) => both(|t| t.is_number() || t == Ty::Str),
            BinOp::LessThan(_)
            | BinOp::LessThanEqual(_)
            | BinOp::GreaterThan(_)
            | BinOp::GreaterThanEqual(_) => both(Ty::is_number) || both(|t| t == Ty::Str),
            BinOp::Plus(_)
            | BinOp::Minus(_)
            | BinOp::Star(_)
            | BinOp::Slash(_)
            | BinOp::Caret(_) => both(Ty::is_number),
            // Two integers divide by zero with an error.
            BinOp::Percent(_) | BinOp::DoubleSlash(_) => {
                both(Ty::is_number) && (a == Ty::Float || b == Ty::Float || nonzero_numeral(rhs))
            }
            _ => both(|t| t == Ty::Int),
        }
    }

    /// [`Self::may_run_code`] of a call's arguments.
    pub(super) fn args_may_run(&self, args: &ast::FunctionArgs) -> bool {
        match args {
            ast::FunctionArgs::Parentheses { arguments, .. } => {
                arguments.iter().any(|e| self.may_run_code(e))
            }
            ast::FunctionArgs::String(_) => false,
            ast::FunctionArgs::TableConstructor(t) => fields_any(t, |e| self.may_run_code(e)),
            _ => true,
        }
    }

    /// Whether the node reads a variable other code may assign while an
    /// expression is evaluated.
    fn moves(&self, v: &Val) -> bool {
        let TypedExpression::Variable(name) = &v.node.node else {
            return false;
        };
        self.m.assigned_vars.borrow().contains(name)
            || (self.m.debug.as_ref().is_some_and(|d| d.setlocal) && self.bound.contains(name))
    }

    /// The value as it is now, readable again after any code has run.
    pub(super) fn capture(&mut self, v: Val, pre: &mut Vec<St>) -> Val {
        if self.moves(&v) {
            self.snapshot(v, pre)
        } else {
            self.hold(v, pre)
        }
    }

    /// The values of a list with each variable read in its turn: `runs`
    /// tells the values whose evaluation may run code.
    pub(super) fn capture_list(&mut self, vals: &mut [Val], runs: &[bool], pre: &mut Vec<St>) {
        let last = runs.iter().rposition(|r| *r).unwrap_or(0);
        let before = &vals[..last.min(vals.len())];
        let Some(moved) = before.iter().rposition(|v| self.moves(v)) else {
            return;
        };
        for v in &mut vals[..=moved] {
            *v = self.capture(v.clone(), pre);
        }
    }

    /// Whether `name` is a local another function may assign.
    fn shared_local(&self, token: &TokenReference) -> bool {
        let Some(Binding::Local(v)) = self.scopes().binding(token) else {
            return false;
        };
        let info = self.scopes().var(*v);
        (info.captured && info.assigned) || self.m.debug.as_ref().is_some_and(|d| d.setlocal)
    }

    /// Whether `e` is a local, in parentheses or not, whose operator
    /// reads it once the other operand has run.
    pub(super) fn read_late(&self, e: &Expression) -> bool {
        plain_name(e).is_some_and(|token| self.shared_local(token))
    }

    /// Whether one of `targets` is the variable `token` names.
    pub(super) fn assigned_among(&self, token: Option<&TokenReference>, targets: &[&Var]) -> bool {
        let binding = token.and_then(|t| self.scopes().binding(t));
        binding.is_some()
            && targets.iter().any(|target| match target {
                Var::Name(name) => self.scopes().binding(name) == binding,
                _ => false,
            })
    }

    /// Whether an index of `prefix` reads the table once the key, and
    /// the value of a store, have run: a local, and an upvalue indexed
    /// where it is, by `upvalue`.
    pub(super) fn table_read_late(&self, prefix: &Prefix, upvalue: bool) -> bool {
        match prefix {
            Prefix::Name(token) => match self.scopes().binding(token) {
                Some(Binding::Upvalue(v)) => upvalue && self.scopes().var(*v).assigned,
                _ => self.shared_local(token),
            },
            Prefix::Expression(e) => self.read_late(e),
            _ => false,
        }
    }

    /// Whether a store in `prefix` under a key that is no name reads the
    /// table between the key and the value: an upvalue is then copied
    /// out where the store begins.
    pub(super) fn table_read_after_key(&self, prefix: &Prefix, constant: bool) -> bool {
        !constant && !self.table_read_late(prefix, false) && self.table_read_late(prefix, true)
    }

    /// The operands of `op` as its code reads them, whatever order that
    /// takes them in: what has to run first goes to `pre`.
    pub(super) fn ordered_operands(
        &mut self,
        op: &BinOp,
        (lhs, a): (&Expression, Val),
        (rhs, b): (&Expression, Val),
        pre: &mut Vec<St>,
    ) -> (Val, Val) {
        let rhs_runs = self.may_run_code(rhs);
        // `..` takes its operands in consecutive registers, as a list.
        if rhs_runs && !matches!(op, BinOp::TwoDots(_)) && self.read_late(lhs) {
            let b = self.hold(b, pre);
            return (a, b);
        }
        // `a > b` is made as `b < a`.
        let swapped = matches!(op, BinOp::GreaterThan(_) | BinOp::GreaterThanEqual(_))
            && (!Self::is_simple(&b.node) || self.moves(&b))
            && (rhs_runs || self.may_run_code(lhs));
        let a = if swapped || (rhs_runs && self.moves(&a)) {
            self.capture(a, pre)
        } else {
            a
        };
        (a, b)
    }

    /// The table, key and value of a store as its code reads them, each
    /// with whether it is read late (a local, read by the store itself)
    /// and whether evaluating it may run code; `after_key` says the
    /// table is read once the key has run.
    pub(super) fn ordered_store(
        &mut self,
        (mut obj, obj_late): (Val, bool),
        (mut key, key_late, key_runs): (Val, bool, bool),
        (mut value, value_runs): (Val, bool),
        after_key: bool,
        pre: &mut Vec<St>,
    ) -> (Val, Val, Val) {
        if !key_runs && !value_runs {
            return (obj, key, value);
        }
        if after_key && key_runs {
            key = self.capture(key, pre);
            if value_runs {
                obj = self.capture(obj, pre);
                value = self.hold(value, pre);
            }
            return (obj, key, value);
        }
        // Nothing here is assigned meanwhile: the store's own order, the
        // table, the key, the value, will do.
        let settled = |this: &Self, v: &Val, late: bool| !late && !this.moves(v);
        if settled(self, &obj, obj_late) && settled(self, &key, key_late) {
            return (obj, key, value);
        }
        if !obj_late {
            obj = self.capture(obj, pre);
        }
        if !key_late {
            key = self.capture(key, pre);
        }
        value = self.hold(value, pre);
        (obj, key, value)
    }
}
