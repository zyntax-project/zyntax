//! The class a class method is called on. `cls` in its body is the class
//! that defines it, said before calls are bound so that `cls(...)` binds as
//! a call of the class does.
//!
//! An inherited static or class method lowers to a function of the class that defines it, so
//! `D.make` is written as `B.make`. A class method that reads `cls` means
//! `D` there: it gets a copy `make$D` beside the original, a static method
//! with `cls` read as `D`. The copy stays in the class that wrote it, whose
//! file its positions are in.

use crate::sugar::{ClsRenamer, is_static_or_class_method};
use crate::{Error, Result};
use ruff_python_ast as py;
use ruff_python_ast::visitor::transformer::{Transformer, walk_expr, walk_stmt};
use ruff_python_ast::visitor::{Visitor, walk_expr as read_expr, walk_stmt as read_stmt};
use ruff_text_size::Ranged;
use rustc_hash::{FxHashMap as HashMap, FxHashSet as HashSet};
use std::cell::RefCell;

/// What a class body binds a name to.
enum Member {
    Static,
    /// A class method that reads the parameter that holds its class.
    OfClass(Box<py::StmtFunctionDef>),
    Other,
}

struct Class {
    at: usize,
    bases: Vec<String>,
    members: HashMap<String, Member>,
}

pub(crate) fn rewrite(body: &mut [py::Stmt]) -> Result<()> {
    let mut classes = HashMap::default();
    for (at, s) in body.iter().enumerate() {
        if let py::Stmt::ClassDef(c) = s {
            classes.insert(c.name.to_string(), class(at, c));
        }
    }
    for s in body.iter_mut() {
        let py::Stmt::ClassDef(c) = s else { continue };
        let class = c.name.to_string();
        for m in c.body.iter_mut() {
            if let py::Stmt::FunctionDef(f) = m
                && let Some(cls) = class_parameter(f)
            {
                name_super(f, &class, &class);
                name_class(f, cls, &class);
            }
        }
    }
    let inherits = |c: &Class| !c.bases.is_empty();
    let shares = |c: &Class| c.members.values().any(|m| !matches!(m, Member::Other));
    if !classes.values().any(inherits) || !classes.values().any(shares) {
        return Ok(());
    }
    let reads = Reads {
        classes: &classes,
        shadowed: RefCell::new(Vec::new()),
        wanted: RefCell::new(Vec::new()),
        error: RefCell::new(None),
    };
    for s in body.iter_mut() {
        reads.visit_stmt(s);
    }
    let mut made: HashSet<(String, String, String)> = HashSet::default();
    let mut copies: Vec<(usize, py::Stmt)> = Vec::new();
    loop {
        let Some((owner, method, through)) = reads.wanted.borrow_mut().pop() else {
            break;
        };
        if !made.insert((owner.clone(), method.clone(), through.clone())) {
            continue;
        }
        let Member::OfClass(f) = &classes[&owner].members[&method] else {
            unreachable!("a method that reads its class")
        };
        let mut copy = py::Stmt::FunctionDef(bound_to(f, &owner, &through));
        // A method it calls on its class may be inherited too.
        reads.visit_stmt(&mut copy);
        copies.push((classes[&owner].at, copy));
    }
    if let Some(e) = reads.error.into_inner() {
        return Err(e);
    }
    for (at, copy) in copies {
        if let py::Stmt::ClassDef(c) = &mut body[at] {
            c.body.push(copy);
        }
    }
    Ok(())
}

fn class(at: usize, c: &py::StmtClassDef) -> Class {
    let bases = c.arguments.iter().flat_map(|a| a.args.iter());
    let mut members = HashMap::default();
    for s in &c.body {
        match s {
            py::Stmt::FunctionDef(f) => {
                members.insert(f.name.to_string(), member(f));
            }
            _ => {
                let bound = crate::scope::Scope::of_body(std::slice::from_ref(s));
                members.extend(bound.bound.iter().map(|n| (n.clone(), Member::Other)));
            }
        }
    }
    Class {
        at,
        bases: bases
            .filter_map(|b| match b {
                py::Expr::Name(n) => Some(n.id.to_string()),
                _ => None,
            })
            .collect(),
        members,
    }
}

fn member(f: &py::StmtFunctionDef) -> Member {
    if !is_static_or_class_method(f) {
        return Member::Other;
    }
    match class_parameter(f) {
        Some(cls) if mentions(f, &cls) => Member::OfClass(Box::new(f.clone())),
        _ => Member::Static,
    }
}

/// The parameter of a class method that holds the class.
fn class_parameter(f: &py::StmtFunctionDef) -> Option<String> {
    let of_class = f
        .decorator_list
        .iter()
        .any(|d| matches!(&d.expression, py::Expr::Name(n) if n.id.as_str() == "classmethod"));
    let first = f.parameters.args.first().filter(|_| of_class)?;
    Some(first.parameter.name.to_string())
}

/// Whether the body of `f` depends on its class `cls`: it names it, or
/// calls `super()`.
fn mentions(f: &py::StmtFunctionDef, cls: &str) -> bool {
    struct V<'n>(&'n str, bool);
    impl<'a> Visitor<'a> for V<'_> {
        fn visit_expr(&mut self, e: &'a py::Expr) {
            if let py::Expr::Name(n) = e {
                self.1 |= n.id.as_str() == self.0
                    || n.id.as_str() == "super"
                    || super_of(n.id.as_str()).is_some();
            }
            read_expr(self, e);
        }
    }
    let mut v = V(cls, false);
    for s in &f.body {
        v.visit_stmt(s);
    }
    v.1
}

/// What keeps the body of `f` from being written twice: a nested function
/// is known by its position.
fn kept_single(f: &py::StmtFunctionDef) -> Option<&'static str> {
    struct V(Option<&'static str>);
    impl<'a> Visitor<'a> for V {
        fn visit_stmt(&mut self, s: &'a py::Stmt) {
            if matches!(s, py::Stmt::FunctionDef(_)) {
                self.0 = Some("defines a function");
            }
            read_stmt(self, s);
        }
        fn visit_expr(&mut self, e: &'a py::Expr) {
            match e {
                py::Expr::Lambda(_) => self.0 = Some("has a lambda"),
                _ => {}
            }
            read_expr(self, e);
        }
    }
    let mut v = V(None);
    for s in &f.body {
        v.visit_stmt(s);
    }
    v.0
}

fn copy_name(method: &str, class: &str) -> String {
    format!("{method}${class}")
}

/// Reads of `cls` in the body of `f` as reads of `class`.
fn name_class(f: &mut py::StmtFunctionDef, cls: String, class: &str) {
    let renamer = ClsRenamer {
        cls,
        class: class.to_string(),
    };
    for s in f.body.iter_mut() {
        renamer.visit_stmt(s);
    }
}

/// What `super()` is in a class method: the class that wrote the method
/// and the one it was called on.
fn super_name(writer: &str, through: &str) -> String {
    format!("super|{writer}|{through}")
}

/// The two classes [`super_name`] names.
fn super_of(name: &str) -> Option<(&str, &str)> {
    name.strip_prefix("super|")?.split_once('|')
}

/// `super()` in the body of the class method `f` of `writer`, called on
/// `through`.
fn name_super(f: &mut py::StmtFunctionDef, writer: &str, through: &str) {
    struct V(String);
    impl Transformer for V {
        fn visit_expr(&self, e: &mut py::Expr) {
            if let py::Expr::Call(c) = e
                && matches!(&*c.func, py::Expr::Name(n) if n.id.as_str() == "super")
            {
                let range = c.range();
                *e = py::Expr::Name(py::ExprName {
                    node_index: Default::default(),
                    range,
                    id: py::name::Name::new(&self.0),
                    ctx: py::ExprContext::Load,
                });
                return;
            }
            walk_expr(self, e);
        }
    }
    let name = V(super_name(writer, through));
    for s in f.body.iter_mut() {
        name.visit_stmt(s);
    }
}

/// The class method `f` of `writer` as a static one whose class is `class`.
fn bound_to(f: &py::StmtFunctionDef, writer: &str, class: &str) -> py::StmtFunctionDef {
    let mut f = f.clone();
    let cls = f.parameters.args.remove(0).parameter.name.to_string();
    name_super(&mut f, writer, class);
    name_class(&mut f, cls, class);
    if let Some(py::Expr::Name(n)) = f.decorator_list.first_mut().map(|d| &mut d.expression) {
        n.id = py::name::Name::new("staticmethod");
    }
    f.name = py::Identifier::new(copy_name(f.name.as_str(), class), f.name.range);
    f
}

/// Writes each read of an inherited method as one of the class that has
/// it.
struct Reads<'c> {
    classes: &'c HashMap<String, Class>,
    /// The names bound by the functions the walk is inside.
    shadowed: RefCell<Vec<HashSet<String>>>,
    /// The copies read: the class that has the method, the method, and the
    /// class it is reached through.
    wanted: RefCell<Vec<(String, String, String)>>,
    error: RefCell<Option<Error>>,
}

impl Reads<'_> {
    fn is_class(&self, id: &str) -> bool {
        self.classes.contains_key(id) && !self.shadowed.borrow().iter().any(|s| s.contains(id))
    }

    /// The class `class.method` comes from.
    fn owner(&self, class: &str, method: &str, depth: usize) -> Option<&str> {
        let (name, c) = self.classes.get_key_value(class)?;
        if c.members.contains_key(method) {
            return Some(name);
        }
        if depth > 16 {
            return None;
        }
        c.bases
            .iter()
            .find_map(|b| self.owner(b, method, depth + 1))
    }

    /// The class and the name `class.method` is read by, when `class`
    /// inherits it and it is a static or class method.
    fn read(&self, class: &str, a: &py::ExprAttribute) -> Option<(String, String)> {
        let method = a.attr.as_str();
        let owner = self.owner(class, method, 0)?;
        if owner == class {
            return None;
        }
        self.read_of(owner, class, a)
    }

    /// The same for `super().method` in a class method `writer` wrote,
    /// called on `through`.
    fn read_super(
        &self,
        writer: &str,
        through: &str,
        a: &py::ExprAttribute,
    ) -> Option<(String, String)> {
        let owner = self.classes[writer]
            .bases
            .iter()
            .find_map(|b| self.owner(b, a.attr.as_str(), 0));
        let Some(owner) = owner else {
            self.error.borrow_mut().get_or_insert_with(|| {
                Error::unsupported(
                    format!("`super().{}` in a class method, which no base has", a.attr),
                    a,
                )
            });
            return None;
        };
        self.read_of(owner, through, a)
            .or_else(|| Some((owner.to_string(), a.attr.to_string())))
    }

    /// The same for the method `owner` has, called on `class`.
    fn read_of(&self, owner: &str, class: &str, a: &py::ExprAttribute) -> Option<(String, String)> {
        let method = a.attr.as_str();
        match &self.classes[owner].members[method] {
            Member::Other => None,
            Member::Static => Some((owner.to_string(), method.to_string())),
            Member::OfClass(f) => {
                if let Some(why) = kept_single(f) {
                    self.error.borrow_mut().get_or_insert_with(|| {
                        Error::unsupported(
                            format!(
                                "the class method `{method}` of `{owner}`, which {why}, \
                                 called through `{class}`"
                            ),
                            a,
                        )
                    });
                    return None;
                }
                self.wanted.borrow_mut().push((
                    owner.to_string(),
                    method.to_string(),
                    class.to_string(),
                ));
                Some((owner.to_string(), copy_name(method, class)))
            }
        }
    }
}

impl Transformer for Reads<'_> {
    fn visit_stmt(&self, s: &mut py::Stmt) {
        let py::Stmt::FunctionDef(f) = s else {
            walk_stmt(self, s);
            return;
        };
        let mut names: HashSet<String> = crate::scope::Scope::of_function(f)
            .bound
            .iter()
            .cloned()
            .collect();
        names.extend(f.parameters.iter().map(|p| p.name().to_string()));
        self.shadowed.borrow_mut().push(names);
        for s in f.body.iter_mut() {
            self.visit_stmt(s);
        }
        self.shadowed.borrow_mut().pop();
    }

    fn visit_expr(&self, e: &mut py::Expr) {
        if let py::Expr::Attribute(a) = e
            && a.ctx == py::ExprContext::Load
            && let py::Expr::Name(n) = &*a.value
            && let Some((owner, method)) = match super_of(n.id.as_str()) {
                Some((writer, through)) => self.read_super(writer, through, a),
                None if self.is_class(n.id.as_str()) => self.read(n.id.as_str(), a),
                None => None,
            }
        {
            if let py::Expr::Name(n) = &mut *a.value {
                n.id = py::name::Name::new(owner);
            }
            a.attr = py::Identifier::new(method, a.attr.range);
            return;
        }
        walk_expr(self, e);
    }
}
