//! Defaults that are made once. A default is evaluated where the function
//! is defined, and every call that leaves the argument out gets that one
//! value: `def f(x, seen=[])` becomes
//!
//! ```python
//! f$default0 = []
//! def f(x, seen=f$default0): ...
//! ```
//!
//! Only a default whose value can tell the calls apart is moved: one that
//! makes a list, dict, set or generator, or calls something. A method's go
//! before its class.

use ruff_python_ast as py;
use ruff_python_ast::visitor::transformer::{self, Transformer};
use ruff_python_ast::visitor::{Visitor, walk_expr};
use ruff_text_size::Ranged;
use std::collections::HashSet;

const MARK: &str = "$default";

pub(crate) fn rewrite(body: &mut Vec<py::Stmt>, origins: &mut Vec<Option<String>>) {
    let mut made = 0;
    crate::walk::expand_module(body, origins, &mut |s| match s {
        py::Stmt::FunctionDef(f) => function(f, &mut made),
        py::Stmt::ClassDef(c) => class(c),
        other => vec![other],
    });
}

fn function(mut f: py::StmtFunctionDef, made: &mut usize) -> Vec<py::Stmt> {
    let mut out = Vec::new();
    let ps = &mut *f.parameters;
    for p in ps
        .posonlyargs
        .iter_mut()
        .chain(ps.args.iter_mut())
        .chain(ps.kwonlyargs.iter_mut())
    {
        let Some(default) = &mut p.default else {
            continue;
        };
        if !makes_a_value(default) {
            continue;
        }
        let range = default.range();
        let id = py::name::Name::new(format!("{}{MARK}{made}", f.name));
        *made += 1;
        let name = |ctx| {
            py::Expr::Name(py::ExprName {
                node_index: Default::default(),
                range,
                id: id.clone(),
                ctx,
            })
        };
        let value = std::mem::replace(&mut **default, name(py::ExprContext::Load));
        out.push(py::Stmt::Assign(py::StmtAssign {
            node_index: Default::default(),
            range,
            targets: vec![name(py::ExprContext::Store)].into_iter().collect(),
            value: Box::new(value),
        }));
    }
    out.push(py::Stmt::FunctionDef(f));
    out
}

/// The class, after the defaults its methods moved out. One that reads a
/// variable of the class body goes back to its parameter, reading it as
/// the class's attribute.
fn class(mut c: py::StmtClassDef) -> Vec<py::Stmt> {
    let mut out = Vec::new();
    let mut own: HashSet<String> = HashSet::new();
    let mut back = Vec::new();
    let mut kept = Vec::new();
    for s in std::mem::take(&mut c.body) {
        match s {
            py::Stmt::Assign(a) if moved(&a).is_some() => {
                if reads_any(&a.value, &own) {
                    back.push((moved(&a).unwrap().to_string(), *a.value));
                } else {
                    out.push(py::Stmt::Assign(a));
                }
            }
            py::Stmt::FunctionDef(mut f) => {
                let ps = &mut *f.parameters;
                for p in ps
                    .posonlyargs
                    .iter_mut()
                    .chain(ps.args.iter_mut())
                    .chain(ps.kwonlyargs.iter_mut())
                {
                    if let Some(d) = &mut p.default
                        && let py::Expr::Name(n) = &**d
                        && let Some(at) = back.iter().position(|(id, _)| id == n.id.as_str())
                    {
                        **d = back.swap_remove(at).1;
                    }
                    // A call evaluates it outside the class body.
                    if let Some(d) = &mut p.default {
                        Qualify {
                            class: c.name.as_str(),
                            own: &own,
                        }
                        .visit_expr(d);
                    }
                }
                kept.push(py::Stmt::FunctionDef(f));
            }
            other => {
                match &other {
                    py::Stmt::Assign(a) => {
                        for t in &a.targets {
                            if let py::Expr::Name(n) = t {
                                own.insert(n.id.to_string());
                            }
                        }
                    }
                    py::Stmt::AnnAssign(a) => {
                        if let py::Expr::Name(n) = &*a.target {
                            own.insert(n.id.to_string());
                        }
                    }
                    _ => {}
                }
                kept.push(other);
            }
        }
    }
    c.body = kept.into_iter().collect();
    out.push(py::Stmt::ClassDef(c));
    out
}

/// Reads the variables `own` of a class body as attributes of the class.
struct Qualify<'c> {
    class: &'c str,
    own: &'c HashSet<String>,
}

impl Transformer for Qualify<'_> {
    fn visit_expr(&self, e: &mut py::Expr) {
        if let py::Expr::Name(n) = e {
            if self.own.contains(n.id.as_str()) {
                let attr = py::Identifier::new(n.id.clone(), n.range);
                let range = n.range;
                n.id = py::name::Name::new(self.class);
                *e = py::Expr::Attribute(py::ExprAttribute {
                    node_index: Default::default(),
                    range,
                    value: Box::new(e.clone()),
                    attr,
                    ctx: py::ExprContext::Load,
                });
            }
            return;
        }
        transformer::walk_expr(self, e);
    }
}

/// The name of a default moved out of a function's parameters.
fn moved(a: &py::StmtAssign) -> Option<&str> {
    match a.targets.first() {
        Some(py::Expr::Name(n)) if n.id.as_str().contains(MARK) => Some(n.id.as_str()),
        _ => None,
    }
}

fn makes_a_value(e: &py::Expr) -> bool {
    struct Makes(bool);
    impl<'a> Visitor<'a> for Makes {
        fn visit_expr(&mut self, e: &'a py::Expr) {
            match e {
                // Its body runs when it is called.
                py::Expr::Lambda(_) => {}
                py::Expr::List(_)
                | py::Expr::Dict(_)
                | py::Expr::Set(_)
                | py::Expr::ListComp(_)
                | py::Expr::DictComp(_)
                | py::Expr::SetComp(_)
                | py::Expr::Generator(_)
                | py::Expr::Call(_) => self.0 = true,
                _ => walk_expr(self, e),
            }
        }
    }
    let mut makes = Makes(false);
    makes.visit_expr(e);
    makes.0
}

fn reads_any(e: &py::Expr, names: &HashSet<String>) -> bool {
    struct Reads<'n>(&'n HashSet<String>, bool);
    impl<'a> Visitor<'a> for Reads<'_> {
        fn visit_expr(&mut self, e: &'a py::Expr) {
            if let py::Expr::Name(n) = e {
                self.1 |= self.0.contains(n.id.as_str());
            }
            walk_expr(self, e);
        }
    }
    let mut reads = Reads(names, false);
    reads.visit_expr(e);
    reads.1
}
