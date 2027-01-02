//! Classes written inside a class body, as classes of the module.
//!
//! `class Inner` in the body of `Outer` is the module's class `OuterǃInner`,
//! declared ahead of `Outer`. It is read by its own name in the rest of that
//! body, as `Outer.Inner` anywhere, and as `self.Inner`, `cls.Inner` and
//! `type(self).Inner` in the methods of `Outer` and of what derives from it.

use ruff_python_ast as py;
use ruff_python_ast::visitor::transformer::{Transformer, walk_expr, walk_stmt};
use rustc_hash::FxHashMap as HashMap;
use std::cell::RefCell;

use crate::{Error, Result};

/// Between the name of a class and that of one inside it. A letter to the
/// parser, which reads class names back from text.
const WITHIN: char = 'ǃ';

/// A class's `__name__`, from what the module calls it.
pub(crate) fn own_name(name: &str) -> &str {
    name.rsplit(['$', WITHIN]).next().unwrap_or(name)
}

/// The same with the classes around it, as `__qualname__` has them.
pub(crate) fn qualified(name: &str) -> String {
    let own = name.rsplit('$').next().unwrap_or(name);
    own.replace(WITHIN, ".")
}

/// The classes inside each class, by the name its body gives them.
type Inner = HashMap<String, HashMap<String, String>>;

pub(crate) fn rewrite(
    body: &mut Vec<py::Stmt>,
    origins: &mut Vec<Option<String>>,
    own: impl Fn(Option<&str>) -> bool,
) -> Result<()> {
    let nests = |s: &py::Stmt| matches!(s, py::Stmt::ClassDef(c) if c.body.iter().any(|s| s.is_class_def_stmt()));
    let mut inner = Inner::default();
    let mut at = 0;
    while at < body.len() {
        if !nests(&body[at]) || !own(origins[at].as_deref()) {
            at += 1;
            continue;
        }
        let py::Stmt::ClassDef(c) = &mut body[at] else {
            unreachable!("a class that nests others")
        };
        let outer = c.name.to_string();
        let mut names = HashMap::default();
        let mut lifted = Vec::new();
        let mut rest = Vec::new();
        for s in std::mem::take(&mut c.body) {
            match s {
                py::Stmt::ClassDef(mut i) => {
                    let name = i.name.to_string();
                    let full = format!("{outer}{WITHIN}{name}");
                    i.name = py::Identifier::new(full.as_str(), i.name.range);
                    names.insert(name, full);
                    lifted.push(py::Stmt::ClassDef(i));
                }
                s => rest.push(s),
            }
        }
        if rest.is_empty() {
            rest.push(py::Stmt::Pass(py::StmtPass {
                node_index: Default::default(),
                range: c.range,
            }));
        }
        c.body = rest.into_iter().collect();
        // What the class body itself reads; its methods do not see the name.
        let plain = Plain(&names);
        for s in c.body.iter_mut().chain(lifted.iter_mut()) {
            match s {
                py::Stmt::FunctionDef(f) => plain.signature(f),
                py::Stmt::ClassDef(i) => {
                    if let Some(a) = &mut i.arguments {
                        a.args.iter_mut().for_each(|e| plain.visit_expr(e));
                    }
                    i.decorator_list
                        .iter_mut()
                        .for_each(|d| plain.visit_expr(&mut d.expression));
                }
                s => plain.visit_stmt(s),
            }
        }
        inner.insert(outer, names);
        let origin = origins[at].clone();
        for (i, s) in lifted.into_iter().enumerate() {
            body.insert(at + i, s);
            origins.insert(at + i, origin.clone());
        }
    }
    if inner.is_empty() {
        return Ok(());
    }
    // A class has what its bases do.
    let mut above: HashMap<String, Vec<String>> = HashMap::default();
    for s in body.iter() {
        let py::Stmt::ClassDef(c) = s else { continue };
        for b in c.bases() {
            let py::Expr::Name(b) = b else { continue };
            let mut line = above.get(b.id.as_str()).cloned().unwrap_or_default();
            line.push(b.id.to_string());
            above.entry(c.name.to_string()).or_default().extend(line);
            if let Some(names) = inner.get(b.id.as_str()).cloned() {
                let own = inner.entry(c.name.to_string()).or_default();
                for (name, full) in names {
                    own.entry(name).or_insert(full);
                }
            }
        }
    }
    // The names a class below gives another class.
    let mut several: HashMap<String, Vec<String>> = HashMap::default();
    for (below, line) in &above {
        for base in line {
            let (Some(own), Some(names)) = (inner.get(below), inner.get(base)) else {
                continue;
            };
            let other = names.iter().filter(|(name, full)| own[*name] != **full);
            let other = other.map(|(name, _)| name.clone());
            several.entry(base.clone()).or_default().extend(other);
        }
    }
    let pass = ByClass {
        inner: &inner,
        several: &several,
        within: RefCell::new(None),
        error: RefCell::new(None),
    };
    for (s, origin) in body.iter_mut().zip(origins.iter()) {
        if own(origin.as_deref()) {
            pass.visit_stmt(s);
        }
    }
    match pass.error.into_inner() {
        Some(e) => Err(e),
        None => Ok(()),
    }
}

struct Plain<'a>(&'a HashMap<String, String>);

impl Plain<'_> {
    /// The parts of a method the class body evaluates.
    fn signature(&self, f: &mut py::StmtFunctionDef) {
        let parameters = &mut *f.parameters;
        let given = parameters.posonlyargs.iter_mut();
        let given = given.chain(&mut parameters.args);
        for p in given.chain(&mut parameters.kwonlyargs) {
            if let Some(d) = &mut p.default {
                self.visit_expr(d);
            }
        }
        struct Annotations<'a, 'b>(&'a Plain<'b>);
        impl Transformer for Annotations<'_, '_> {
            fn visit_annotation(&self, e: &mut py::Expr) {
                self.0.visit_expr(e);
            }
        }
        Annotations(self).visit_parameters(&mut f.parameters);
        if let Some(r) = &mut f.returns {
            self.visit_expr(r);
        }
    }
}

impl Transformer for Plain<'_> {
    fn visit_expr(&self, e: &mut py::Expr) {
        if let py::Expr::Name(n) = e
            && let Some(full) = self.0.get(n.id.as_str())
        {
            n.id = py::name::Name::new(full);
        }
        walk_expr(self, e);
    }
}

struct ByClass<'a> {
    inner: &'a Inner,
    /// The names of each class that mean another in a class below it.
    several: &'a HashMap<String, Vec<String>>,
    /// The class whose method is being visited, and what it calls its
    /// instance or class.
    within: RefCell<Option<(String, String)>>,
    error: RefCell<Option<Error>>,
}

impl Transformer for ByClass<'_> {
    fn visit_stmt(&self, s: &mut py::Stmt) {
        let py::Stmt::ClassDef(c) = s else {
            return walk_stmt(self, s);
        };
        let class = c.name.to_string();
        for s in c.body.iter_mut() {
            if let py::Stmt::FunctionDef(f) = s
                && let Some(this) = f.parameters.iter_non_variadic_params().next()
            {
                let this = this.parameter.name.to_string();
                *self.within.borrow_mut() = Some((class.clone(), this));
            }
            self.visit_stmt(s);
            *self.within.borrow_mut() = None;
        }
        if let Some(a) = &mut c.arguments {
            self.visit_arguments(a);
        }
        for d in c.decorator_list.iter_mut() {
            self.visit_decorator(d);
        }
    }

    fn visit_expr(&self, e: &mut py::Expr) {
        // The object first: `A.B.C` is `AǃB.C` by then.
        walk_expr(self, e);
        let py::Expr::Attribute(a) = e else { return };
        let of = match &*a.value {
            py::Expr::Call(c) if matches!(&*c.func, py::Expr::Name(n) if n.id.as_str() == "type") => {
                c.arguments.args.first()
            }
            py::Expr::Attribute(v) if v.attr.as_str() == "__class__" => Some(&*v.value),
            v => Some(v),
        };
        let Some(py::Expr::Name(n)) = of else { return };
        let within = self.within.borrow();
        let class = match &*within {
            Some((class, this)) if this == n.id.as_str() => {
                let several = self.several.get(class);
                if several.is_some_and(|s| s.iter().any(|name| name == a.attr.as_str())) {
                    self.error.borrow_mut().get_or_insert(Error::unsupported(
                        "a class of the instance's class that a derived class has its own of",
                        &*a,
                    ));
                }
                class
            }
            _ => n.id.as_str(),
        };
        if let Some(full) = self.inner.get(class).and_then(|i| i.get(a.attr.as_str())) {
            *e = py::Expr::Name(py::ExprName {
                node_index: Default::default(),
                range: a.range,
                id: py::name::Name::new(full),
                ctx: a.ctx,
            });
        }
    }
}
