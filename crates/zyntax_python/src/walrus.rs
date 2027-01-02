//! `(name := value)` as an assignment before the statement that holds it.
//!
//! What the statement evaluates before the walrus is kept in a variable of
//! its own when the assignment, or anything hoisted with it, could change
//! it. The right of an `and` or `or` and the branches of a conditional
//! expression run their walrus under an `if`. A comprehension that holds
//! one is written out as the loops it stands for, its own variables
//! renamed, since the walrus binds in the body around it. A `while`
//! re-runs the assignment on each pass.

use crate::callables::parse_at;
use crate::{Error, Result};
use ruff_python_ast as py;
use ruff_python_ast::visitor::transformer::{Transformer, walk_expr as change_expr};
use ruff_text_size::{Ranged, TextRange};
use rustc_hash::{FxHashMap as HashMap, FxHashSet as HashSet};
use std::cell::{Cell, RefCell};

thread_local! {
    /// How many variables the program was given.
    static MADE: Cell<usize> = const { Cell::new(0) };
    /// The names some function declares `global` or `nonlocal`, which a call
    /// may bind anew.
    static REBOUND: RefCell<HashSet<String>> = RefCell::new(HashSet::default());
}

/// Rewrite every walrus of `body`.
pub(crate) fn rewrite(body: &mut Vec<py::Stmt>, origins: &mut Vec<Option<String>>) -> Result<()> {
    MADE.with(|m| m.set(0));
    REBOUND.with(|r| *r.borrow_mut() = rebound(body));
    let error: RefCell<Option<Error>> = RefCell::new(None);
    crate::walk::expand_module(body, origins, &mut |s| match statement(s) {
        Ok(stmts) => stmts,
        Err(e) => {
            error.borrow_mut().get_or_insert(e);
            Vec::new()
        }
    });
    match error.into_inner() {
        Some(e) => Err(e),
        None => Ok(()),
    }
}

fn rebound(body: &[py::Stmt]) -> HashSet<String> {
    use ruff_python_ast::visitor::{Visitor, walk_stmt};
    struct V(HashSet<String>);
    impl<'a> Visitor<'a> for V {
        fn visit_stmt(&mut self, s: &'a py::Stmt) {
            match s {
                py::Stmt::Global(g) => self.0.extend(g.names.iter().map(|n| n.to_string())),
                py::Stmt::Nonlocal(n) => self.0.extend(n.names.iter().map(|n| n.to_string())),
                s => walk_stmt(self, s),
            }
        }
    }
    let mut v = V(HashSet::default());
    v.visit_body(body);
    v.0
}

fn has_call(e: &py::Expr) -> bool {
    ruff_python_ast::helpers::any_over_expr(e, |e| e.is_call_expr() || e.is_await_expr())
}

/// Whether evaluating `later` leaves what `e` gives as it is.
fn steady(e: &py::Expr, later: &[&py::Expr]) -> bool {
    match e {
        py::Expr::Name(n) => {
            let n = n.id.as_str();
            !later.iter().any(|l| bound_in(l).contains(n))
                && !(REBOUND.with(|r| r.borrow().contains(n)) && later.iter().any(|l| has_call(l)))
        }
        e => e.is_literal_expr(),
    }
}

fn fresh(of: &str) -> String {
    MADE.with(|m| {
        m.set(m.get() + 1);
        format!("{of}$walrus{}", m.get())
    })
}

fn name_load(id: &str, range: TextRange) -> py::Expr {
    py::Expr::Name(py::ExprName {
        node_index: Default::default(),
        range,
        id: py::name::Name::new(id),
        ctx: py::ExprContext::Load,
    })
}

fn set_ctx(e: &mut py::Expr, ctx: py::ExprContext) {
    if let py::Expr::Name(n) = e {
        n.ctx = ctx;
    }
}

/// The names the walruses in `e` bind.
fn bound_in(e: &py::Expr) -> HashSet<String> {
    use ruff_python_ast::visitor::{Visitor, walk_expr};
    struct V(HashSet<String>);
    impl<'a> Visitor<'a> for V {
        fn visit_expr(&mut self, e: &'a py::Expr) {
            if let py::Expr::Named(n) = e
                && let py::Expr::Name(t) = &*n.target
            {
                self.0.insert(t.id.to_string());
            }
            walk_expr(self, e);
        }
    }
    let mut v = V(HashSet::default());
    v.visit_expr(e);
    v.0
}

/// Whether any walrus remains in `e`.
fn has_walrus(e: &py::Expr) -> bool {
    !bound_in(e).is_empty()
}

fn assign(target: py::Expr, value: py::Expr) -> py::Stmt {
    let range = value.range();
    py::Stmt::Assign(py::StmtAssign {
        node_index: Default::default(),
        range,
        targets: vec![target],
        value: Box::new(value),
    })
}

fn refuse<T>(at: &impl Ranged) -> Result<T> {
    Err(Error::unsupported(
        "an assignment expression inside a lambda or a generator expression",
        at,
    ))
}

/// Move the value of `e` to a variable of its own.
fn keep(e: &mut py::Expr, out: &mut Vec<py::Stmt>) -> String {
    let name = fresh("held");
    let range = e.range();
    let value = std::mem::replace(e, name_load(&name, range));
    let mut target = name_load(&name, range);
    set_ctx(&mut target, py::ExprContext::Store);
    out.push(assign(target, value));
    name
}

/// Hoist the walruses of `parts`, which run in this order.
fn in_order(parts: Vec<&mut py::Expr>, out: &mut Vec<py::Stmt>) -> Result<()> {
    let Some(last) = parts.iter().rposition(|p| has_walrus(p)) else {
        return Ok(());
    };
    let stays: Vec<bool> = (0..=last)
        .map(|i| {
            let later: Vec<&py::Expr> = parts[i + 1..=last].iter().map(|p| &**p).collect();
            steady(parts[i], &later)
        })
        .collect();
    for (i, part) in parts.into_iter().enumerate().take(last + 1) {
        take(part, out)?;
        if i == last || stays[i] {
            continue;
        }
        match part {
            py::Expr::Starred(s) => {
                keep(&mut s.value, out);
            }
            part => {
                keep(part, out);
            }
        }
    }
    Ok(())
}

/// Hoist every walrus of `e` into `out`, in the order they run.
fn take(e: &mut py::Expr, out: &mut Vec<py::Stmt>) -> Result<()> {
    if !has_walrus(e) {
        return Ok(());
    }
    let range = e.range();
    match e {
        py::Expr::Named(n) => {
            take(&mut n.value, out)?;
            let target = (*n.target).clone();
            let value = std::mem::replace(&mut *n.value, name_load("None", range));
            let mut read = target.clone();
            set_ctx(&mut read, py::ExprContext::Load);
            *e = read;
            out.push(assign(target, value));
            Ok(())
        }
        py::Expr::Compare(c) => {
            let mut parts = vec![&mut *c.left];
            parts.extend(c.comparators.iter_mut());
            // A chain stops at the first that fails.
            if parts.len() > 2 && parts[2..].iter().any(|p| has_walrus(p)) {
                return refuse(&range);
            }
            in_order(parts, out)
        }
        py::Expr::BinOp(b) => in_order(vec![&mut b.left, &mut b.right], out),
        py::Expr::UnaryOp(u) => take(&mut u.operand, out),
        py::Expr::Attribute(a) => take(&mut a.value, out),
        py::Expr::Starred(s) => take(&mut s.value, out),
        py::Expr::Subscript(s) => in_order(vec![&mut s.value, &mut s.slice], out),
        py::Expr::Slice(s) => in_order(
            [&mut s.lower, &mut s.upper, &mut s.step]
                .into_iter()
                .filter_map(|bound| bound.as_deref_mut())
                .collect(),
            out,
        ),
        py::Expr::Tuple(t) => in_order(t.elts.iter_mut().collect(), out),
        py::Expr::List(t) => in_order(t.elts.iter_mut().collect(), out),
        py::Expr::Set(t) => in_order(t.elts.iter_mut().collect(), out),
        py::Expr::Dict(d) => {
            let items = d.items.iter_mut();
            in_order(
                items
                    .flat_map(|i| i.key.as_mut().into_iter().chain([&mut i.value]))
                    .collect(),
                out,
            )
        }
        py::Expr::FString(f) => {
            let mut parts = Vec::new();
            for part in f.value.iter_mut() {
                if let py::FStringPart::FString(s) = part {
                    for el in s.elements.iter_mut() {
                        if let py::InterpolatedStringElement::Interpolation(i) = el {
                            parts.push(&mut *i.expression);
                        }
                    }
                }
            }
            in_order(parts, out)
        }
        py::Expr::Call(c) => {
            if let Some(made) = over_generator(c, out)? {
                *e = made;
                return Ok(());
            }
            let mut parts = match &mut *c.func {
                // The method is looked up once its object is made.
                py::Expr::Attribute(a) => vec![&mut *a.value],
                f => vec![f],
            };
            parts.extend(c.arguments.args.iter_mut());
            parts.extend(c.arguments.keywords.iter_mut().map(|k| &mut k.value));
            in_order(parts, out)
        }
        py::Expr::BoolOp(b) => {
            let mut values = std::mem::take(&mut b.values).into_iter();
            let Some(mut value) = values.next() else {
                return Ok(());
            };
            take(&mut value, out)?;
            let goes_on = match b.op {
                py::BoolOp::And => "if __held:\n    pass\n",
                py::BoolOp::Or => "if not __held:\n    pass\n",
            };
            let held = keep(&mut value, out);
            // Each value is reached when the ones before it let it.
            let mut nested = Vec::new();
            for mut value in values {
                let mut body = Vec::new();
                take(&mut value, &mut body)?;
                let mut target = name_load(&held, range);
                set_ctx(&mut target, py::ExprContext::Store);
                body.push(assign(target, value));
                nested.push(body);
            }
            let mut tail: Option<py::Stmt> = None;
            for mut body in nested.into_iter().rev() {
                body.extend(tail.take());
                tail = Some(under(goes_on, name_load(&held, range), range, body));
            }
            out.extend(tail);
            *e = name_load(&held, range);
            Ok(())
        }
        py::Expr::If(i) => {
            take(&mut i.test, out)?;
            let held = fresh("held");
            let branch = |value: &mut py::Expr| -> Result<Vec<py::Stmt>> {
                let mut body = Vec::new();
                take(value, &mut body)?;
                let value = std::mem::replace(value, name_load("None", range));
                let mut target = name_load(&held, range);
                set_ctx(&mut target, py::ExprContext::Store);
                body.push(assign(target, value));
                Ok(body)
            };
            let then = branch(&mut i.body)?;
            let other = branch(&mut i.orelse)?;
            let test = std::mem::replace(&mut *i.test, name_load("None", range));
            let mut s = under("if __held:\n    pass\nelse:\n    pass\n", test, range, then);
            if let py::Stmt::If(s) = &mut s {
                s.elif_else_clauses[0].body = other.into_iter().collect();
            }
            out.push(s);
            *e = name_load(&held, range);
            Ok(())
        }
        py::Expr::ListComp(c) => {
            let held = fresh("held");
            let elt = std::mem::replace(&mut *c.elt, name_load("None", range));
            let source = format!("{held} = []\n{held}.append(__value_0)\n");
            loops(&source, vec![elt], &mut c.generators, range, out)?;
            *e = name_load(&held, range);
            Ok(())
        }
        py::Expr::SetComp(c) => {
            let held = fresh("held");
            let elt = std::mem::replace(&mut *c.elt, name_load("None", range));
            let source = format!("{held} = set()\n{held}.add(__value_0)\n");
            loops(&source, vec![elt], &mut c.generators, range, out)?;
            *e = name_load(&held, range);
            Ok(())
        }
        py::Expr::DictComp(c) => {
            let held = fresh("held");
            let part = |e: &mut py::Expr| std::mem::replace(e, name_load("None", range));
            let Some(key) = &mut c.key else {
                return refuse(&range);
            };
            let values = vec![part(key), part(&mut c.value)];
            let source = format!(
                "{held} = {{}}\n{held}__key = __value_0\n{held}[{held}__key] = __value_1\n"
            );
            loops(&source, values, &mut c.generators, range, out)?;
            *e = name_load(&held, range);
            Ok(())
        }
        _ => refuse(&range),
    }
}

/// The `if` of `source` on `test`, with `body`.
fn under(source: &str, test: py::Expr, range: TextRange, body: Vec<py::Stmt>) -> py::Stmt {
    let fill = [("__held".to_string(), test)].into_iter().collect();
    let mut made = parse_at(source, range, fill).pop().expect("one statement");
    if let py::Stmt::If(i) = &mut made {
        i.body = body.into_iter().collect();
    }
    made
}

/// The loops of a comprehension around the statements of `source` after its
/// first, which comes ahead of them. `__value_0` in it is the first of `values`.
fn loops(
    source: &str,
    values: Vec<py::Expr>,
    generators: &mut Vec<py::Comprehension>,
    range: TextRange,
    out: &mut Vec<py::Stmt>,
) -> Result<()> {
    if generators.iter().any(|g| g.is_async) {
        return refuse(&range);
    }
    let mut own = Names::default();
    for g in generators.iter() {
        own.of_target(&g.target);
    }
    let named = Renamed(own.0.iter().map(|n| (n.clone(), fresh(n))).collect());
    // A name parsed from text holds no `$`.
    let plain = source.replace('$', "__");
    let mut values = values;
    values.iter_mut().for_each(|v| named.visit_expr(v));
    let fill = values.into_iter().enumerate();
    let fill = fill.map(|(i, v)| (format!("__value_{i}"), v)).collect();
    let mut made = parse_at(&plain, range, fill);
    if let Some(held) = source.split(' ').next() {
        let back = Renamed(
            [(held.replace('$', "__"), held.to_string())]
                .into_iter()
                .collect(),
        );
        made.iter_mut().for_each(|s| back.visit_stmt(s));
    }
    let mut body = made.split_off(1);
    out.extend(made);
    for (at, mut g) in std::mem::take(generators).into_iter().enumerate().rev() {
        named.visit_expr(&mut g.target);
        // The first is evaluated in the body around the comprehension.
        if at > 0 {
            named.visit_expr(&mut g.iter);
        }
        for mut test in g.ifs.into_iter().rev() {
            named.visit_expr(&mut test);
            body = vec![under("if __held:\n    pass\n", test, range, body)];
        }
        body = vec![py::Stmt::For(py::StmtFor {
            node_index: Default::default(),
            range,
            is_async: false,
            target: Box::new(g.target),
            iter: Box::new(g.iter),
            body: body.into_iter().collect(),
            orelse: Default::default(),
        })];
    }
    for s in body {
        out.extend(throughout(s)?);
    }
    Ok(())
}

/// [`statement`] of `s` and of every statement in it.
fn throughout(s: py::Stmt) -> Result<Vec<py::Stmt>> {
    let mut error = None;
    let mut made = Vec::new();
    for mut s in statement(s)? {
        crate::walk::lists(&mut s, &mut |body: &mut py::Suite| {
            for s in std::mem::take(body) {
                match throughout(s) {
                    Ok(stmts) => body.extend(stmts),
                    Err(e) => {
                        error.get_or_insert(e);
                    }
                }
            }
        });
        made.push(s);
    }
    match error {
        Some(e) => Err(e),
        None => Ok(made),
    }
}

/// A builtin over a generator expression that holds a walrus: `any` and
/// `all` as the loop that stops, the ones that use every item over a list.
fn over_generator(c: &mut py::ExprCall, out: &mut Vec<py::Stmt>) -> Result<Option<py::Expr>> {
    let [py::Expr::Generator(g)] = &mut *c.arguments.args else {
        return Ok(None);
    };
    let range = g.range;
    let joins = matches!(&*c.func, py::Expr::Attribute(a)
        if a.attr.as_str() == "join" && a.value.is_string_literal_expr());
    let builtin = match &*c.func {
        py::Expr::Name(n) => n.id.as_str(),
        _ if joins => "join",
        _ => return Ok(None),
    };
    match builtin {
        "any" | "all" if g.generators.len() == 1 => {
            let held = fresh("held");
            let elt = std::mem::replace(&mut *g.elt, name_load("None", range));
            let source = if builtin == "any" {
                format!("{held} = False\nif __value_0:\n    {held} = True\n    break\n")
            } else {
                format!("{held} = True\nif not __value_0:\n    {held} = False\n    break\n")
            };
            loops(&source, vec![elt], &mut g.generators, range, out)?;
            Ok(Some(name_load(&held, range)))
        }
        "sum" | "list" | "set" | "tuple" | "sorted" | "max" | "min" | "dict" | "join"
        | "frozenset" => {
            let mut list = py::Expr::ListComp(py::ExprListComp {
                node_index: Default::default(),
                range,
                elt: g.elt.clone(),
                generators: std::mem::take(&mut g.generators),
            });
            take(&mut list, out)?;
            c.arguments.args[0] = list;
            Ok(None)
        }
        _ => Ok(None),
    }
}

/// The names a comprehension binds.
#[derive(Default)]
struct Names(HashSet<String>);

impl Names {
    fn of_target(&mut self, t: &py::Expr) {
        match t {
            py::Expr::Name(n) => {
                self.0.insert(n.id.to_string());
            }
            py::Expr::Tuple(t) => t.elts.iter().for_each(|t| self.of_target(t)),
            py::Expr::List(l) => l.elts.iter().for_each(|t| self.of_target(t)),
            py::Expr::Starred(s) => self.of_target(&s.value),
            _ => {}
        }
    }
}

struct Renamed(HashMap<String, String>);

impl Transformer for Renamed {
    fn visit_parameter(&self, p: &mut py::Parameter) {
        if let Some(to) = self.0.get(p.name.as_str()) {
            p.name = py::Identifier::new(to.as_str(), p.name.range);
        }
    }

    fn visit_expr(&self, e: &mut py::Expr) {
        if let py::Expr::Name(n) = e
            && let Some(to) = self.0.get(n.id.as_str())
        {
            n.id = py::name::Name::new(to);
        }
        change_expr(self, e);
    }
}

/// Take every walrus out of `e`, in the order they run.
fn hoisted(e: &mut py::Expr) -> Result<Vec<py::Stmt>> {
    let mut out = Vec::new();
    take(e, &mut out)?;
    Ok(out)
}

/// `target op= value`, whose target is read before the value is made.
fn in_place(mut a: py::StmtAugAssign) -> Result<Vec<py::Stmt>> {
    let mut out = Vec::new();
    if !has_walrus(&a.value) {
        return Ok(vec![py::Stmt::AugAssign(a)]);
    }
    let value = (*a.value).clone();
    let moves = |e: &py::Expr| !steady(e, &[&value]);
    let read = match &mut *a.target {
        t @ py::Expr::Name(_) => moves(t),
        py::Expr::Attribute(t) => {
            if moves(&t.value) {
                keep(&mut t.value, &mut out);
            }
            has_call(&value)
        }
        py::Expr::Subscript(t) => {
            if t.slice.is_slice_expr() {
                return refuse(&*a.value);
            }
            for part in [&mut t.value, &mut t.slice] {
                if moves(part) {
                    keep(part, &mut out);
                }
            }
            has_call(&value)
        }
        _ => false,
    };
    if !read {
        take(&mut a.value, &mut out)?;
        out.push(py::Stmt::AugAssign(a));
        return Ok(out);
    }
    let target = (*a.target).clone();
    match &mut *a.target {
        py::Expr::Name(n) => n.ctx = py::ExprContext::Load,
        py::Expr::Attribute(t) => t.ctx = py::ExprContext::Load,
        py::Expr::Subscript(t) => t.ctx = py::ExprContext::Load,
        _ => {}
    }
    keep(&mut a.target, &mut out);
    take(&mut a.value, &mut out)?;
    let given = (*a.target).clone();
    set_ctx(&mut a.target, py::ExprContext::Store);
    out.push(py::Stmt::AugAssign(a));
    out.push(assign(target, given));
    Ok(out)
}

fn statement(s: py::Stmt) -> Result<Vec<py::Stmt>> {
    match s {
        py::Stmt::If(mut i) => {
            let mut before = hoisted(&mut i.test)?;
            // A walrus in an `elif` runs only when the tests before it
            // fail, so the clause becomes an `else` holding an `if`.
            let mut at = 0;
            while at < i.elif_else_clauses.len() {
                let clause = &mut i.elif_else_clauses[at];
                if let Some(test) = &mut clause.test
                    && has_walrus(test)
                {
                    let tail: Vec<py::ElifElseClause> = i.elif_else_clauses.drain(at..).collect();
                    let mut tail = tail.into_iter();
                    let head = tail.next().expect("a clause");
                    let mut nested = py::StmtIf {
                        node_index: Default::default(),
                        range: head.range,
                        test: Box::new(head.test.expect("an elif has a test")),
                        body: head.body,
                        elif_else_clauses: tail.collect(),
                    };
                    let mut stmts = hoisted(&mut nested.test)?;
                    let inner = statement(py::Stmt::If(nested))?;
                    stmts.extend(inner);
                    i.elif_else_clauses.push(py::ElifElseClause {
                        range: i.range,
                        node_index: Default::default(),
                        test: None,
                        body: stmts.into_iter().collect(),
                    });
                    break;
                }
                if let Some(test) = &clause.test
                    && has_walrus(test)
                {
                    return refuse(test);
                }
                at += 1;
            }
            before.push(py::Stmt::If(i));
            Ok(before)
        }
        py::Stmt::While(mut w) => {
            if !has_walrus(&w.test) {
                return Ok(vec![py::Stmt::While(w)]);
            }
            if !w.orelse.is_empty() {
                return refuse(&*w.test);
            }
            // `while test: body` is `while True: assign; if not test:
            // break; body`.
            let mut head = hoisted(&mut w.test)?;
            let range = w.range;
            let stop = py::Stmt::If(py::StmtIf {
                node_index: Default::default(),
                range,
                test: Box::new(py::Expr::UnaryOp(py::ExprUnaryOp {
                    node_index: Default::default(),
                    range,
                    op: py::UnaryOp::Not,
                    operand: Box::new(std::mem::replace(&mut *w.test, name_load("None", range))),
                })),
                body: vec![py::Stmt::Break(py::StmtBreak {
                    node_index: Default::default(),
                    range,
                })]
                .into_iter()
                .collect(),
                elif_else_clauses: Vec::new(),
            });
            head.push(stop);
            head.extend(std::mem::take(&mut w.body));
            w.body = head.into_iter().collect();
            *w.test = py::Expr::BooleanLiteral(py::ExprBooleanLiteral {
                node_index: Default::default(),
                range,
                value: true,
            });
            Ok(vec![py::Stmt::While(w)])
        }
        py::Stmt::Assign(mut a) => {
            let mut before = hoisted(&mut a.value)?;
            before.push(py::Stmt::Assign(a));
            Ok(before)
        }
        py::Stmt::AugAssign(a) => in_place(a),
        py::Stmt::Assert(mut a) => {
            let mut before = hoisted(&mut a.test)?;
            before.push(py::Stmt::Assert(a));
            Ok(before)
        }
        py::Stmt::For(mut f) => {
            let mut before = hoisted(&mut f.iter)?;
            before.push(py::Stmt::For(f));
            Ok(before)
        }
        py::Stmt::Raise(mut r) => {
            let mut before = match &mut r.exc {
                Some(e) => hoisted(e)?,
                None => Vec::new(),
            };
            before.push(py::Stmt::Raise(r));
            Ok(before)
        }
        py::Stmt::Expr(mut e) => {
            let mut before = hoisted(&mut e.value)?;
            before.push(py::Stmt::Expr(e));
            Ok(before)
        }
        py::Stmt::Return(mut r) => {
            let mut before = match &mut r.value {
                Some(v) => hoisted(v)?,
                None => Vec::new(),
            };
            before.push(py::Stmt::Return(r));
            Ok(before)
        }
        other => Ok(vec![other]),
    }
}
