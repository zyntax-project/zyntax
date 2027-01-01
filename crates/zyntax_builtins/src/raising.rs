//! Leaving after a call that raised.
//!
//! With exceptions on, a call that raises comes back with a placeholder
//! and the error pending. A library body reads that result, or calls on,
//! as if it were a value, so [`guard`] rewrites every body to ask
//! `zb_hook_pending` after each call that may raise and to leave with a
//! placeholder of its own. A call nested in an expression is held in a
//! variable first, in evaluation order, so it is asked about before
//! anything uses it. The call a function returns needs no question: its
//! caller asks. Nor does one followed by a statement that asks: the body
//! does something else about it than leave with a placeholder.

use crate::build::*;
use std::collections::{BTreeMap, BTreeSet};
use zyntax_typed_ast::typed_ast::{TypedDeclaration, TypedExpression, TypedStatement};
use zyntax_typed_ast::{BinaryOp, PrimitiveType, Type};

/// The hooks that never leave an error pending.
const QUIET_HOOKS: &[&str] = &[
    "zb_hook_pending",
    "zb_hook_box_instance",
    "zb_hook_instance_type",
    "zb_hook_shaped_get",
    "zb_hook_shaped_items",
    "zb_hook_shaped_len",
];

/// Ends the program whatever happens on the way.
const ENDS_THE_PROGRAM: &str = "zb_uncaught";

/// The functions of `declarations` that can come back with an error
/// pending: `zb_fatal`, the hooks that run the program's code, and
/// whatever calls one of them or a function declared elsewhere of which
/// `elsewhere` says so. A local called for the function's address it
/// holds is such a one.
pub fn raising_functions(
    declarations: &[Decl],
    elsewhere: &dyn Fn(&str) -> bool,
) -> BTreeSet<String> {
    let mut calls: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::new();
    let mut externs: BTreeSet<&str> = BTreeSet::new();
    for d in declarations {
        let TypedDeclaration::Function(f) = &d.node else {
            continue;
        };
        let Some(name) = f.name.as_str() else {
            continue;
        };
        match &f.body {
            None => {
                externs.insert(name);
            }
            Some(body) => {
                let mut callees = BTreeSet::new();
                for s in &body.statements {
                    named_calls_of_stmt(s, &mut callees, &mut false);
                }
                calls.insert(name, callees);
            }
        }
    }
    let mut raising: BTreeSet<String> = externs
        .iter()
        .filter(|n| n.starts_with("zb_hook_") && !QUIET_HOOKS.contains(n))
        .map(|n| n.to_string())
        .collect();
    raising.extend(
        calls
            .values()
            .flatten()
            .filter(|c| !calls.contains_key(*c) && !externs.contains(*c) && elsewhere(c))
            .map(|c| c.to_string()),
    );
    raising.insert("zb_fatal".to_string());
    loop {
        let before = raising.len();
        for (name, callees) in &calls {
            if !QUIET_HOOKS.contains(name) && callees.iter().any(|c| raising.contains(*c)) {
                raising.insert(name.to_string());
            }
        }
        if raising.len() == before {
            return raising;
        }
    }
}

/// Makes every function of `declarations` leave after a call to one of
/// `raising` that raised.
pub fn guard(declarations: &mut [Decl], raising: &dyn Fn(&str) -> bool) {
    for d in declarations {
        let TypedDeclaration::Function(f) = &mut d.node else {
            continue;
        };
        let Some(body) = &mut f.body else {
            continue;
        };
        if f.name.as_str() == Some(ENDS_THE_PROGRAM) {
            continue;
        }
        let mut raises = false;
        for s in &body.statements {
            each_call_of_stmt(s, &mut |n| raises = raises || raising(n), &mut false);
        }
        if !raises {
            continue;
        }
        let mut g = Guard {
            raising,
            leave: leave_if_pending(&f.return_type),
            held: 0,
        };
        body.statements = g.block(std::mem::take(&mut body.statements), true);
    }
}

/// Whether an operand of the call `e` makes calls one of `raising`.
pub fn raises_within(e: &Expr, raising: &dyn Fn(&str) -> bool) -> bool {
    let any = |operands: &[Expr]| {
        operands
            .iter()
            .any(|o| !is_settled(o) && may_raise(o, raising))
    };
    match &e.node {
        TypedExpression::Cast(c) => raises_within(&c.expr, raising),
        TypedExpression::Unary(u) => raises_within(&u.operand, raising),
        TypedExpression::Binary(b) => {
            raises_within(&b.left, raising)
                || raises_within(&b.right, raising)
                || may_raise(&b.left, raising) && !is_settled(&b.right)
        }
        TypedExpression::Call(c) => any(&c.positional_args),
        TypedExpression::MethodCall(m) => {
            any(std::slice::from_ref(&*m.receiver)) || any(&m.positional_args)
        }
        _ => false,
    }
}

/// The statements that run ahead of `e` once each call it makes on the
/// way to its value is held and followed by `leave`, and what remains of
/// `e`. The last call it makes may still raise: that one is for whoever
/// uses the value to ask about. `held` counts the variables the function
/// around it has been given.
pub fn hold_raising(
    e: Expr,
    raising: &dyn Fn(&str) -> bool,
    leave: Stmt,
    held: &mut usize,
) -> (Vec<Stmt>, Expr) {
    let mut g = Guard {
        raising,
        leave,
        held: *held,
    };
    let mut out = Vec::new();
    let e = g.operand(e, &mut out);
    *held = g.held;
    (out, e)
}

struct Guard<'a> {
    raising: &'a dyn Fn(&str) -> bool,
    /// Leaves when an error is pending.
    leave: Stmt,
    /// How many variables this function has been given.
    held: usize,
}

impl Guard<'_> {
    /// The statements of a block, guarded. `last` is whether nothing of
    /// the function runs after them, or what runs asks first.
    fn block(&mut self, stmts: Vec<Stmt>, last: bool) -> Vec<Stmt> {
        let mut out = Vec::with_capacity(stmts.len());
        // A return that reads nothing through a placeholder needs no
        // question ahead of it.
        let (last, quiet_from) = match stmts.last().map(|s| &s.node) {
            Some(TypedStatement::Return(e)) if e.as_ref().is_none_or(|e| is_settled(e)) => {
                (true, stmts.len().saturating_sub(2))
            }
            _ => (last, stmts.len().saturating_sub(1)),
        };
        let mut stmts = stmts.into_iter().enumerate().peekable();
        while let Some((i, stmt)) = stmts.next() {
            let asked = stmts.peek().is_some_and(|(_, next)| asks(next));
            self.stmt(stmt, asked || last && i >= quiet_from, &mut out);
        }
        out
    }

    fn stmt(&mut self, mut stmt: Stmt, last: bool, out: &mut Vec<Stmt>) {
        match &mut stmt.node {
            TypedStatement::Expression(e) => {
                let quiet = !self.may_raise(e) || is_fatal(e);
                let taken = std::mem::replace(&mut **e, int(0));
                **e = self.operand(taken, out);
                let ask = !quiet && !last && self.may_raise(e);
                out.push(stmt);
                if ask {
                    out.push(self.leave.clone());
                }
            }
            TypedStatement::Let(l) => {
                let Some(init) = &mut l.initializer else {
                    out.push(stmt);
                    return;
                };
                let taken = std::mem::replace(&mut **init, int(0));
                **init = self.operand(taken, out);
                let ask = !last && self.may_raise(init);
                out.push(stmt);
                if ask {
                    out.push(self.leave.clone());
                }
            }
            TypedStatement::Return(Some(e)) => {
                let taken = std::mem::replace(&mut **e, int(0));
                **e = self.operand(taken, out);
                out.push(stmt);
            }
            TypedStatement::If(i) => {
                let taken = std::mem::replace(&mut *i.condition, int(0));
                *i.condition = self.used(taken, out);
                let then = std::mem::take(&mut i.then_block.statements);
                i.then_block.statements = self.block(then, last);
                if let Some(els) = &mut i.else_block {
                    let e = std::mem::take(&mut els.statements);
                    els.statements = self.block(e, last);
                }
                out.push(stmt);
            }
            TypedStatement::While(w) => {
                let body = std::mem::take(&mut w.body.statements);
                w.body.statements = self.block(body, false);
                if self.may_raise(&w.condition) {
                    // The condition is held before the loop and again at
                    // the end of each turn.
                    let taken = std::mem::replace(&mut *w.condition, int(0));
                    let go = self.fresh(boolean());
                    let mut first = Vec::new();
                    let value = self.used(taken.clone(), &mut first);
                    out.extend(first);
                    out.push(go.decl(value));
                    let again = self.used(taken, &mut w.body.statements);
                    w.body.statements.push(go.set(again));
                    *w.condition = go.e();
                }
                out.push(stmt);
            }
            TypedStatement::Block(b) => {
                let body = std::mem::take(&mut b.statements);
                b.statements = self.block(body, last);
                out.push(stmt);
            }
            // Forms the library does not write are the frontend's own to
            // check.
            _ => out.push(stmt),
        }
    }

    /// An expression whose value something goes on to use: no call left
    /// in it can have raised.
    fn used(&mut self, e: Expr, out: &mut Vec<Stmt>) -> Expr {
        let e = self.operand(e, out);
        if self.may_raise(&e) {
            self.hold(e, out)
        } else {
            e
        }
    }

    /// `e` with the calls it makes on the way held and asked about. The
    /// one it may still make is the last it makes, with nothing done to
    /// its result but arithmetic a placeholder survives.
    fn operand(&mut self, mut e: Expr, out: &mut Vec<Stmt>) -> Expr {
        if !self.may_raise(&e) {
            return e;
        }
        match &mut e.node {
            TypedExpression::Binary(b) if matches!(b.op, BinaryOp::And | BinaryOp::Or) => {
                let (op, left) = (b.op, std::mem::replace(&mut *b.left, int(0)));
                let left = self.used(left, out);
                if !self.may_raise(&b.right) {
                    *b.left = left;
                    return e;
                }
                // The right side runs only where the left did not decide.
                let right = std::mem::replace(&mut *b.right, int(0));
                let result = self.fresh(boolean());
                out.push(result.decl(left));
                let undecided = if op == BinaryOp::And {
                    result.e()
                } else {
                    not(result.e())
                };
                let mut then = Vec::new();
                let value = self.used(right, &mut then);
                then.push(result.set(value));
                out.push(when(undecided, then));
                result.e()
            }
            TypedExpression::Binary(b) if b.op == BinaryOp::Assign => {
                let stores = !matches!(b.left.node, TypedExpression::Variable(_));
                if stores {
                    let ahead = self.may_raise(&b.right);
                    self.place(&mut b.left, ahead, out);
                }
                let value = std::mem::replace(&mut *b.right, int(0));
                *b.right = if stores {
                    self.used(value, out)
                } else {
                    self.operand(value, out)
                };
                e
            }
            TypedExpression::Binary(b) => {
                let harmless = !matches!(
                    b.op,
                    BinaryOp::Div | BinaryOp::Rem | BinaryOp::FloorDiv | BinaryOp::FloorRem
                ) && is_plain(&b.left.ty)
                    && is_plain(&b.right.ty);
                let mut calls = BTreeSet::new();
                named_calls_of_expr(&b.right, &mut calls, &mut false);
                if harmless && calls.is_empty() {
                    let left = std::mem::replace(&mut *b.left, int(0));
                    *b.left = self.operand(left, out);
                } else {
                    let left = std::mem::replace(&mut *b.left, int(0));
                    *b.left = self.settled(left, out);
                    let right = std::mem::replace(&mut *b.right, int(0));
                    *b.right = if harmless {
                        self.operand(right, out)
                    } else {
                        self.used(right, out)
                    };
                }
                e
            }
            TypedExpression::Unary(u) => {
                let operand = std::mem::replace(&mut *u.operand, int(0));
                *u.operand = self.operand(operand, out);
                e
            }
            TypedExpression::Cast(c) => {
                let inner = std::mem::replace(&mut *c.expr, int(0));
                *c.expr = if is_plain(&inner.ty) && is_plain(&c.target_type) {
                    self.operand(inner, out)
                } else {
                    self.used(inner, out)
                };
                e
            }
            TypedExpression::If(i) => {
                let condition = std::mem::replace(&mut *i.condition, int(0));
                let condition = self.used(condition, out);
                let then = std::mem::replace(&mut *i.then_branch, int(0));
                let els = std::mem::replace(&mut *i.else_branch, int(0));
                let result = self.fresh(then.ty.clone());
                out.push(result.decl(placeholder(&then.ty).expect("a branch has a value")));
                let mut branch = |value: Expr| {
                    let mut stmts = Vec::new();
                    let value = self.used(value, &mut stmts);
                    stmts.push(result.set(value));
                    stmts
                };
                let (then, els) = (branch(then), branch(els));
                out.push(if_(condition, then, els));
                result.e()
            }
            TypedExpression::Call(c) => {
                let mut parts: Vec<&mut Expr> = c.positional_args.iter_mut().collect();
                self.in_order(&mut parts, out);
                e
            }
            TypedExpression::MethodCall(m) => {
                let mut parts: Vec<&mut Expr> = vec![&mut *m.receiver];
                parts.extend(m.positional_args.iter_mut());
                self.in_order(&mut parts, out);
                e
            }
            TypedExpression::Index(i) => {
                let mut parts = [&mut *i.object, &mut *i.index];
                self.in_order(&mut parts, out);
                e
            }
            TypedExpression::Field(f) => {
                let object = std::mem::replace(&mut *f.object, int(0));
                *f.object = self.used(object, out);
                e
            }
            TypedExpression::Array(items) | TypedExpression::Tuple(items) => {
                let mut parts: Vec<&mut Expr> = items.iter_mut().collect();
                self.in_order(&mut parts, out);
                e
            }
            TypedExpression::Struct(s) => {
                let mut parts: Vec<&mut Expr> =
                    s.fields.iter_mut().map(|f| &mut *f.value).collect();
                self.in_order(&mut parts, out);
                e
            }
            TypedExpression::Reference(r) => {
                let inner = std::mem::replace(&mut *r.expr, int(0));
                *r.expr = self.used(inner, out);
                e
            }
            TypedExpression::Dereference(d) => {
                let inner = std::mem::replace(&mut **d, int(0));
                **d = self.used(inner, out);
                e
            }
            // The statements of a block run ahead of its value.
            TypedExpression::Block(b)
                if matches!(
                    b.statements.last().map(|s| &s.node),
                    Some(TypedStatement::Expression(_))
                ) =>
            {
                let Some(TypedStatement::Expression(value)) = b.statements.pop().map(|s| s.node)
                else {
                    return e;
                };
                for s in std::mem::take(&mut b.statements) {
                    self.stmt(s, false, out);
                }
                self.operand(*value, out)
            }
            _ => e,
        }
    }

    /// The operands of the place an assignment stores to, which stays a
    /// place. `ahead` is whether a call that has to be held follows.
    fn place(&mut self, e: &mut Expr, ahead: bool, out: &mut Vec<Stmt>) {
        let mut operand = |g: &mut Self, part: &mut Expr| {
            let taken = std::mem::replace(part, int(0));
            *part = if ahead {
                g.settled(taken, out)
            } else {
                g.used(taken, out)
            };
        };
        match &mut e.node {
            TypedExpression::Index(i) => {
                operand(self, &mut i.object);
                operand(self, &mut i.index);
            }
            TypedExpression::Field(f) => match f.object.node {
                TypedExpression::Index(_) | TypedExpression::Field(_) => {
                    self.place(&mut f.object, ahead, out);
                }
                _ => operand(self, &mut f.object),
            },
            TypedExpression::Dereference(d) => operand(self, d),
            _ => {}
        }
    }

    /// The parts of one expression, evaluated left to right: those ahead
    /// of a call that has to be held are held with it.
    fn in_order(&mut self, parts: &mut [&mut Expr], out: &mut Vec<Stmt>) {
        let Some(last) = parts.iter().rposition(|p| self.may_raise(p)) else {
            return;
        };
        for (i, part) in parts.iter_mut().enumerate().take(last + 1) {
            let taken = std::mem::replace(&mut **part, int(0));
            **part = if i < last {
                self.settled(taken, out)
            } else {
                self.used(taken, out)
            };
        }
    }

    /// `e` held, unless it is settled already.
    fn settled(&mut self, e: Expr, out: &mut Vec<Stmt>) -> Expr {
        let e = self.used(e, out);
        if is_settled(&e) { e } else { self.hold(e, out) }
    }

    /// `e` in a variable of its own, asked about when it may raise.
    fn hold(&mut self, e: Expr, out: &mut Vec<Stmt>) -> Expr {
        let ask = self.may_raise(&e);
        let v = self.fresh(e.ty.clone());
        out.push(v.decl(e));
        if ask {
            out.push(self.leave.clone());
        }
        v.e()
    }

    fn fresh(&mut self, ty: Type) -> Local {
        self.held += 1;
        local(held_name(self.held), ty)
    }

    fn may_raise(&self, e: &Expr) -> bool {
        may_raise(e, self.raising)
    }
}

fn may_raise(e: &Expr, raising: &dyn Fn(&str) -> bool) -> bool {
    let mut found = false;
    each_call_of_expr(e, &mut |name| found = found || raising(name), &mut false);
    found
}

/// The name of a function's `n`th held value, shared by all functions.
fn held_name(n: usize) -> &'static str {
    static NAMES: std::sync::Mutex<Vec<&'static str>> = std::sync::Mutex::new(Vec::new());
    let mut names = NAMES.lock().unwrap_or_else(|e| e.into_inner());
    while names.len() < n {
        let name = format!("held${}", names.len() + 1);
        names.push(Box::leak(name.into_boxed_str()));
    }
    names[n - 1]
}

/// Whether `e` reads the same whatever runs next.
fn is_settled(e: &Expr) -> bool {
    matches!(
        e.node,
        TypedExpression::Literal(_) | TypedExpression::Variable(_)
    )
}

/// A number or a boolean, which a placeholder is a value of.
fn is_plain(ty: &Type) -> bool {
    matches!(ty, Type::Primitive(p) if !matches!(p, PrimitiveType::String | PrimitiveType::Unit))
}

/// Whether `s` begins by asking for a pending error.
fn asks(s: &Stmt) -> bool {
    matches!(&s.node, TypedStatement::If(i) if calls(&i.condition, "zb_hook_pending"))
}

fn is_fatal(e: &Expr) -> bool {
    calls(e, "zb_fatal")
}

/// Whether `e` is a call of the function `name`.
fn calls(e: &Expr, name: &str) -> bool {
    matches!(&e.node, TypedExpression::Call(c)
        if matches!(&c.callee.node, TypedExpression::Variable(n) if n.as_str() == Some(name)))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn guarded(params: &[&Local], ret_ty: Type, body: Vec<Stmt>) -> Vec<String> {
        let mut d = vec![define("zb_f", params, ret_ty, body)];
        guard(&mut d, &|name| name == "zb_raises");
        let TypedDeclaration::Function(f) = &d[0].node else {
            unreachable!()
        };
        let mut calls = Vec::new();
        for s in &f.body.as_ref().unwrap().statements {
            calls.push(shape(s));
        }
        calls
    }

    /// What a statement is, with the names it calls.
    fn shape(s: &Stmt) -> String {
        let mut calls = BTreeSet::new();
        named_calls_of_stmt(s, &mut calls, &mut false);
        let kind = match &s.node {
            TypedStatement::Let(_) => "let",
            TypedStatement::If(_) => "if",
            TypedStatement::While(_) => "while",
            TypedStatement::Return(_) => "return",
            _ => "do",
        };
        let calls: Vec<&str> = calls.into_iter().collect();
        format!("{kind} {}", calls.join(" ")).trim_end().to_string()
    }

    fn raises(args: Vec<Expr>) -> Expr {
        call("zb_raises", args, i64())
    }

    #[test]
    fn a_nested_call_is_asked_about_before_its_value_is_used() {
        let x = local("x", i64());
        let used = call("zb_uses", vec![x.e(), raises(vec![])], i64());
        assert_eq!(
            guarded(&[&x], i64(), vec![ret(used)]),
            ["let zb_raises", "if zb_hook_pending", "return zb_uses"]
        );
    }

    #[test]
    fn the_returned_call_and_quiet_calls_are_not_asked_about() {
        let y = local("y", i64());
        let body = vec![y.decl(call("zb_quiet", vec![], i64())), ret(raises(vec![]))];
        assert_eq!(
            guarded(&[], i64(), body),
            ["let zb_quiet", "return zb_raises"]
        );
        let body = vec![y.decl(raises(vec![])), ret(y.e())];
        assert_eq!(guarded(&[], i64(), body), ["let zb_raises", "return"]);
    }

    #[test]
    fn a_body_that_asks_for_itself_is_not_asked_ahead_of_it() {
        let y = local("y", i64());
        let body = vec![
            y.decl(raises(vec![])),
            leave_if_pending_with(int(-1)),
            expr(call("zb_quiet", vec![], unit())),
            ret(y.e()),
        ];
        assert_eq!(
            guarded(&[], i64(), body),
            [
                "let zb_raises",
                "if zb_hook_pending",
                "do zb_quiet",
                "return"
            ]
        );
    }

    #[test]
    fn a_short_circuit_still_skips_its_right_side() {
        let a = local("a", boolean());
        let both = and(a.e(), eq(raises(vec![]), int(1)));
        let body = vec![
            when(both, vec![expr(call("zb_quiet", vec![], unit()))]),
            ret(int(0)),
        ];
        assert_eq!(
            guarded(&[&a], i64(), body),
            [
                "let",
                "if zb_hook_pending zb_raises",
                "if zb_quiet",
                "return"
            ]
        );
    }

    #[test]
    fn a_store_through_an_index_stays_a_store() {
        let xs = local("xs", i64());
        let store = set_idx(xs.e(), call("zb_at", vec![], i64()), raises(vec![]));
        let mut d = vec![define("zb_f", &[&xs], unit(), vec![store, ret_void()])];
        guard(&mut d, &|name| name == "zb_raises");
        let TypedDeclaration::Function(f) = &d[0].node else {
            unreachable!()
        };
        let stores = f.body.as_ref().unwrap().statements.iter().any(|s| {
            matches!(&s.node, TypedStatement::Expression(e)
                if matches!(&e.node, TypedExpression::Binary(b)
                    if b.op == BinaryOp::Assign
                        && matches!(b.left.node, TypedExpression::Index(_))))
        });
        assert!(stores);
    }

    #[test]
    fn a_loop_condition_is_asked_about_each_turn() {
        let body = vec![
            while_(
                lt(raises(vec![]), int(3)),
                vec![expr(call("zb_quiet", vec![], unit()))],
            ),
            ret(int(1)),
        ];
        assert_eq!(
            guarded(&[], i64(), body),
            [
                "let zb_raises",
                "if zb_hook_pending",
                "let",
                "while zb_hook_pending zb_quiet zb_raises",
                "return"
            ]
        );
    }
}
