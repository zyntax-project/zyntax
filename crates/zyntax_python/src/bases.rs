//! A class with several bases, as one with a single base.
//!
//! One base stays, the primary. What instances take from the others, in the
//! method resolution order Python computes, is copied into the class. A
//! copy's `super()` goes to what follows its class in that order: to the
//! primary's side as `super()` does, or to another copy by a name of its
//! own. `isinstance` of a base that did not stay asks for the classes that
//! copied from it too, and an annotation that names one says nothing.

use ruff_python_ast as py;
use ruff_python_ast::visitor::transformer::{Transformer, walk_expr, walk_pattern, walk_stmt};
use rustc_hash::{FxHashMap as HashMap, FxHashSet as HashSet};
use std::cell::RefCell;
use std::collections::BTreeMap;

/// What a class body binds a name to: one statement, or the accessors of a
/// property.
type Member = Vec<py::Stmt>;

struct Class {
    /// Its own bases that the program defines, as written.
    bases: Vec<String>,
    /// Whether a base is not the program's.
    foreign: bool,
    decorated: bool,
    /// Python's order, itself first.
    order: Vec<String>,
    /// The one base kept.
    primary: Option<String>,
    /// As written.
    members: BTreeMap<String, Member>,
    /// Which class each name the finished body binds comes from.
    from: HashMap<String, String>,
}

pub(crate) fn rewrite(
    body: &mut [py::Stmt],
    origins: &[Option<String>],
    own: impl Fn(Option<&str>) -> bool,
) {
    let several = |s: &py::Stmt| matches!(s, py::Stmt::ClassDef(c) if c.bases().len() > 1);
    if !body.iter().any(several) {
        return;
    }
    let mut stored = Stored::default();
    ruff_python_ast::visitor::Visitor::visit_body(&mut stored, body);
    let mut classes: HashMap<String, Class> = HashMap::default();
    // The classes that copied from each base that did not stay.
    let mut copied: HashMap<String, Vec<String>> = HashMap::default();
    for (s, origin) in body.iter_mut().zip(origins) {
        let py::Stmt::ClassDef(c) = s else { continue };
        if !own(origin.as_deref()) {
            continue;
        }
        let name = c.name.to_string();
        let mut bases = Vec::new();
        let mut foreign = false;
        for b in c.bases() {
            match b {
                py::Expr::Name(n) if classes.contains_key(n.id.as_str()) => {
                    bases.push(n.id.to_string());
                }
                py::Expr::Name(n) if n.id.as_str() == "object" || n.id.ends_with("ABC") => {}
                _ => foreign = true,
            }
        }
        let order = order(&name, &bases, &classes);
        let members = members(&c.body);
        let from = members.keys().map(|n| (n.clone(), name.clone())).collect();
        let mut class = Class {
            primary: bases.first().cloned(),
            decorated: !c.decorator_list.is_empty(),
            order: Vec::new(),
            bases,
            foreign,
            members,
            from,
        };
        if let Some(order) = order {
            class.order = order;
            if class.bases.len() > 1 {
                merge(c, &name, &mut class, &classes, &stored, &mut copied);
            }
        }
        classes.insert(name, class);
    }
    if copied.is_empty() {
        return;
    }
    let pass = Kinds { copied };
    for (s, origin) in body.iter_mut().zip(origins) {
        if own(origin.as_deref()) {
            pass.visit_stmt(s);
        }
    }
}

/// The C3 linearisation of a class, `None` where Python refuses it.
fn order(name: &str, bases: &[String], classes: &HashMap<String, Class>) -> Option<Vec<String>> {
    let mut lists: Vec<Vec<String>> = Vec::new();
    for b in bases {
        let order = &classes[b].order;
        if order.is_empty() {
            return None;
        }
        lists.push(order.clone());
    }
    lists.push(bases.to_vec());
    let mut out = vec![name.to_string()];
    loop {
        lists.retain(|l| !l.is_empty());
        if lists.is_empty() {
            return Some(out);
        }
        let next = lists
            .iter()
            .map(|l| l[0].clone())
            .find(|n| !lists.iter().any(|l| l[1..].contains(n)))?;
        for l in &mut lists {
            l.retain(|n| *n != next);
        }
        out.push(next);
    }
}

fn members(body: &[py::Stmt]) -> BTreeMap<String, Member> {
    let mut out: BTreeMap<String, Member> = BTreeMap::new();
    for s in body {
        let name = match s {
            py::Stmt::FunctionDef(f) => f.name.to_string(),
            py::Stmt::Assign(a) => match &a.targets[..] {
                [py::Expr::Name(n)] => n.id.to_string(),
                _ => continue,
            },
            py::Stmt::AnnAssign(a) if a.value.is_some() => match &*a.target {
                py::Expr::Name(n) => n.id.to_string(),
                _ => continue,
            },
            _ => continue,
        };
        out.entry(name).or_default().push(s.clone());
    }
    out
}

/// The classes `name` and its primaries are, up to the root.
fn line<'a>(name: &'a str, classes: &'a HashMap<String, Class>) -> Vec<&'a str> {
    let mut out = vec![name];
    while let Some(p) = classes
        .get(out[out.len() - 1])
        .and_then(|c| c.primary.as_deref())
    {
        out.push(p);
    }
    out
}

fn merge(
    c: &mut py::StmtClassDef,
    name: &str,
    class: &mut Class,
    classes: &HashMap<String, Class>,
    stored: &Stored,
    copied: &mut HashMap<String, Vec<String>>,
) {
    let foreign = |b: &String| line(b, classes).iter().any(|k| classes[*k].foreign);
    let roots: Vec<&String> = class.bases.iter().filter(|b| foreign(b)).collect();
    let makes = |b: &&String| {
        let mut line = line(b, classes).into_iter();
        line.any(|k| classes[k].from.contains_key("__init__"))
    };
    // What is not the program's cannot be copied from, so its side stays;
    // else the side that makes the instances.
    let primary = match (&roots[..], class.foreign) {
        ([], false) => class.bases.iter().find(makes).unwrap_or(&class.bases[0]),
        ([one], false) => one,
        _ => return,
    }
    .clone();
    let stays = line(&primary, classes);
    let others: Vec<String> = class.order[1..]
        .iter()
        .filter(|k| !stays.contains(&k.as_str()))
        .cloned()
        .collect();
    if others
        .iter()
        .any(|k| classes[k].decorated || classes[k].foreign)
    {
        return;
    }
    // A copy of an attribute does not follow a store through its class.
    let moves = |k: &String| {
        let mut members = classes[k].members.iter();
        members.any(|(n, m)| !m[0].is_function_def_stmt() && stored.moves(k, n))
    };
    if others.iter().any(moves) {
        return;
    }
    class.primary = Some(primary.clone());
    let copies = RefCell::new(BTreeMap::new());
    let merger = Merger {
        order: &class.order,
        stays: &stays,
        classes,
        copies: &copies,
    };
    let mut made: Vec<py::Stmt> = Vec::new();
    for s in c.body.iter_mut() {
        merger.point(name, s);
    }
    let mut names: Vec<(&String, &String)> = Vec::new();
    let mut seen: HashSet<&String> = class.members.keys().collect();
    for k in &class.order[1..] {
        for n in classes[k].members.keys() {
            if seen.insert(n) {
                names.push((k, n));
            }
        }
    }
    let mut from = Vec::new();
    for (k, n) in names {
        if n == "__slots__" || merger.inherits(k, n) {
            continue;
        }
        for mut s in merger.member(k, n) {
            merger.point(k, &mut s);
            made.push(s);
        }
        from.push((n.clone(), k.clone()));
    }
    // A copy may ask for others.
    let mut done: HashSet<(String, String)> = HashSet::default();
    loop {
        let next = copies.borrow().keys().find(|k| !done.contains(*k)).cloned();
        let Some((k, n)) = next else { break };
        let called = copies.borrow()[&(k.clone(), n.clone())].clone();
        for mut s in merger.member(&k, &n) {
            merger.point(&k, &mut s);
            if let py::Stmt::FunctionDef(f) = &mut s {
                f.name = py::Identifier::new(called.as_str(), f.name.range);
            }
            made.push(s);
        }
        done.insert((k, n));
    }
    class.from.extend(from);
    for k in others {
        copied.entry(k).or_default().push(name.to_string());
    }
    c.body.extend(made);
    if let Some(a) = &mut c.arguments {
        let mut args = std::mem::take(&mut a.args).into_vec();
        args.retain(|b| match b {
            py::Expr::Name(n) => {
                n.id.as_str() == primary || !class.bases.contains(&n.id.to_string())
            }
            _ => true,
        });
        a.args = args.into_boxed_slice();
    }
}

/// Whether `e` in the body of another class gives what it did in its own:
/// a constant, a function, or what a name of the module holds.
fn is_same_again(e: &py::Expr) -> bool {
    match e {
        py::Expr::UnaryOp(u) => u.operand.is_literal_expr(),
        py::Expr::Tuple(t) => t.elts.iter().all(is_same_again),
        py::Expr::Call(c) => matches!(&*c.func, py::Expr::Name(n)
            if matches!(n.id.as_str(), "property" | "staticmethod" | "classmethod")),
        py::Expr::Name(_) | py::Expr::Lambda(_) => true,
        e => e.is_literal_expr(),
    }
}

/// The attributes the program stores through a class.
#[derive(Default)]
struct Stored {
    /// Through the class a name is of.
    by_name: HashSet<(String, String)>,
    /// Through whichever class a method runs for.
    by_any: HashSet<String>,
    /// The names called, or whose method is.
    used: HashSet<String>,
}

impl Stored {
    /// Whether `name` of the class `class` may be stored anew while another
    /// class has a copy of it.
    fn moves(&self, class: &str, name: &str) -> bool {
        self.by_name
            .contains(&(class.to_string(), name.to_string()))
            || self.by_any.contains(name) && self.used.contains(class)
    }
}

impl<'a> ruff_python_ast::visitor::Visitor<'a> for Stored {
    fn visit_expr(&mut self, e: &'a py::Expr) {
        match e {
            py::Expr::Attribute(a) => {
                let of_class = match &*a.value {
                    py::Expr::Name(n) => {
                        if a.ctx.is_store() {
                            let stored = (n.id.to_string(), a.attr.to_string());
                            self.by_name.insert(stored);
                        }
                        n.id.as_str() == "cls"
                    }
                    py::Expr::Attribute(v) => v.attr.as_str() == "__class__",
                    py::Expr::Call(c) => matches!(&*c.func, py::Expr::Name(n)
                        if n.id.as_str() == "type"),
                    _ => false,
                };
                if of_class && a.ctx.is_store() {
                    self.by_any.insert(a.attr.to_string());
                }
            }
            py::Expr::Call(c) => {
                let of = match &*c.func {
                    py::Expr::Attribute(a) => &*a.value,
                    f => f,
                };
                if let py::Expr::Name(n) = of {
                    self.used.insert(n.id.to_string());
                }
            }
            _ => {}
        }
        ruff_python_ast::visitor::walk_expr(self, e);
    }
}

struct Merger<'a> {
    order: &'a [String],
    stays: &'a [&'a str],
    classes: &'a HashMap<String, Class>,
    /// What is copied under another name, by class and name.
    copies: &'a RefCell<BTreeMap<(String, String), String>>,
}

impl Merger<'_> {
    /// What gives a copy of `name` of `class`. An attribute holds the one
    /// object the class made.
    fn member(&self, class: &str, name: &str) -> Member {
        let mut member = self.classes[class].members[name].clone();
        for s in &mut member {
            let value = match s {
                py::Stmt::Assign(a) => &mut a.value,
                py::Stmt::AnnAssign(a) => match &mut a.value {
                    Some(value) => value,
                    None => continue,
                },
                _ => continue,
            };
            if !is_same_again(value) {
                let range = ruff_text_size::Ranged::range(&**value);
                let of = py::ExprName {
                    node_index: Default::default(),
                    range,
                    id: py::name::Name::new(class),
                    ctx: py::ExprContext::Load,
                };
                **value = py::Expr::Attribute(py::ExprAttribute {
                    node_index: Default::default(),
                    range,
                    value: Box::new(py::Expr::Name(of)),
                    attr: py::Identifier::new(name, range),
                    ctx: py::ExprContext::Load,
                });
            }
        }
        member
    }

    /// The class after `class` in the order that has `name`.
    fn after(&self, class: &str, name: &str) -> Option<&str> {
        let at = self.order.iter().position(|k| k == class)?;
        self.order[at + 1..]
            .iter()
            .find(|k| self.classes[*k].members.contains_key(name))
            .map(|k| k.as_str())
    }

    /// Whether the class takes `name` of `class` from its primary, where
    /// it then does what it does in the order.
    fn inherits(&self, class: &str, name: &str) -> bool {
        let holder = self
            .stays
            .iter()
            .find(|k| self.classes[**k].from.contains_key(name));
        let Some(holder) = holder else { return false };
        if self.classes[*holder].from[name] != class {
            return false;
        }
        let mut supers = Supers::default();
        for s in &self.classes[class].members[name] {
            ruff_python_ast::visitor::Visitor::visit_stmt(&mut supers, s);
        }
        let order = &self.classes[*holder].order;
        supers.0.iter().all(|n| {
            let at = order.iter().position(|k| k == class).unwrap_or(0);
            let there = order[at + 1..]
                .iter()
                .find(|k| self.classes[*k].members.contains_key(n));
            there.map(|k| k.as_str()) == self.after(class, n)
        })
    }

    /// Points the `super()` calls of `s`, written in `class`, and its calls
    /// of a base by name at what the merged class has.
    fn point(&self, class: &str, s: &mut py::Stmt) {
        let py::Stmt::FunctionDef(f) = s else { return };
        let this = f.parameters.iter_non_variadic_params().next();
        let Some(this) = this.map(|p| p.parameter.name.to_string()) else {
            return;
        };
        let pass = Pointed {
            merger: self,
            class,
            this,
        };
        pass.visit_body(&mut f.body);
    }

    /// How a method in the merged class calls `name` of `class`.
    fn call(&self, class: &str, name: &str) -> Called {
        if self.inherits(class, name) {
            return Called::Super;
        }
        let key = (class.to_string(), name.to_string());
        let mut copies = self.copies.borrow_mut();
        let called = copies
            .entry(key)
            .or_insert_with(|| format!("_of_{}_{name}", class.replace('$', "_")));
        Called::Copy(called.clone())
    }
}

enum Called {
    Super,
    Copy(String),
}

struct Pointed<'a> {
    merger: &'a Merger<'a>,
    class: &'a str,
    this: String,
}

impl Transformer for Pointed<'_> {
    fn visit_expr(&self, e: &mut py::Expr) {
        walk_expr(self, e);
        let range = ruff_text_size::Ranged::range(e);
        let py::Expr::Call(c) = e else { return };
        let py::Expr::Attribute(a) = &mut *c.func else {
            return;
        };
        let name = a.attr.to_string();
        let this = || {
            py::Expr::Name(py::ExprName {
                node_index: Default::default(),
                range,
                id: py::name::Name::new(&self.this),
                ctx: py::ExprContext::Load,
            })
        };
        let (next, by_name) = if is_super(&a.value) {
            (self.merger.after(self.class, &name), false)
        } else if let py::Expr::Name(n) = &*a.value
            && self.merger.order[1..].iter().any(|k| *k == n.id.as_str())
            && !self.merger.stays.contains(&n.id.as_str())
            && matches!(c.arguments.args.first(), Some(py::Expr::Name(s)) if s.id.as_str() == self.this)
        {
            let order = &self.merger.classes[n.id.as_str()].order;
            let has = order
                .iter()
                .find(|k| self.merger.classes[*k].members.contains_key(&name));
            (has.map(|k| k.as_str()), true)
        } else {
            return;
        };
        let Some(next) = next else {
            // `object` has the constructor, which stores nothing.
            let foreign = self
                .merger
                .stays
                .iter()
                .any(|k| self.merger.classes[*k].foreign);
            if name == "__init__" && !foreign {
                *e = py::Expr::NoneLiteral(py::ExprNoneLiteral {
                    node_index: Default::default(),
                    range,
                });
            }
            return;
        };
        match self.merger.call(next, &name) {
            Called::Super if !by_name => {
                // The copy is in the merged class, whose base is the primary.
                if let py::Expr::Call(s) = &mut *a.value {
                    s.arguments.args = Default::default();
                }
            }
            Called::Super => {}
            Called::Copy(called) => {
                *a.value = this();
                a.attr = py::Identifier::new(called.as_str(), a.attr.range);
                if by_name {
                    let mut args = std::mem::take(&mut c.arguments.args).into_vec();
                    args.remove(0);
                    c.arguments.args = args.into_boxed_slice();
                }
            }
        }
    }
}

fn is_super(e: &py::Expr) -> bool {
    matches!(e, py::Expr::Call(c)
        if matches!(&*c.func, py::Expr::Name(n) if n.id.as_str() == "super"))
}

/// The names a body calls through `super()`.
#[derive(Default)]
struct Supers(HashSet<String>);

impl<'a> ruff_python_ast::visitor::Visitor<'a> for Supers {
    fn visit_expr(&mut self, e: &'a py::Expr) {
        if let py::Expr::Attribute(a) = e
            && is_super(&a.value)
        {
            self.0.insert(a.attr.to_string());
        }
        ruff_python_ast::visitor::walk_expr(self, e);
    }
}

/// Makes the tests and annotations that name a class others copied from
/// hold of those.
struct Kinds {
    copied: HashMap<String, Vec<String>>,
}

impl Transformer for Kinds {
    fn visit_annotation(&self, e: &mut py::Expr) {
        struct Any<'a>(&'a Kinds);
        impl Transformer for Any<'_> {
            fn visit_expr(&self, e: &mut py::Expr) {
                if let py::Expr::Name(n) = e
                    && self.0.copied.contains_key(n.id.as_str())
                {
                    n.id = py::name::Name::new("Any");
                }
                walk_expr(self, e);
            }
        }
        Any(self).visit_expr(e);
    }

    fn visit_stmt(&self, s: &mut py::Stmt) {
        walk_stmt(self, s);
    }

    fn visit_pattern(&self, p: &mut py::Pattern) {
        walk_pattern(self, p);
        let py::Pattern::MatchClass(c) = p else {
            return;
        };
        let py::Expr::Name(n) = &*c.cls else { return };
        let Some(others) = self.copied.get(n.id.as_str()) else {
            return;
        };
        let others = others.iter().map(|k| {
            let mut c = c.clone();
            if let py::Expr::Name(n) = &mut *c.cls {
                n.id = py::name::Name::new(k);
            }
            py::Pattern::MatchClass(c)
        });
        let own = py::Pattern::MatchClass(c.clone());
        let patterns = std::iter::once(own).chain(others).collect();
        *p = py::Pattern::MatchOr(py::PatternMatchOr {
            node_index: Default::default(),
            range: ruff_text_size::Ranged::range(p),
            patterns,
        });
    }

    fn visit_expr(&self, e: &mut py::Expr) {
        walk_expr(self, e);
        let py::Expr::Call(c) = e else { return };
        if !matches!(&*c.func, py::Expr::Name(n)
            if matches!(n.id.as_str(), "isinstance" | "issubclass"))
        {
            return;
        }
        let [_, of] = &mut *c.arguments.args else {
            return;
        };
        let given = match &*of {
            py::Expr::Tuple(t) => t.elts.clone(),
            one => vec![one.clone()],
        };
        let mut all = Vec::new();
        for g in &given {
            all.push(g.clone());
            if let py::Expr::Name(n) = g {
                for k in self.copied.get(n.id.as_str()).into_iter().flatten() {
                    let mut n = n.clone();
                    n.id = py::name::Name::new(k);
                    all.push(py::Expr::Name(n));
                }
            }
        }
        if all.len() > given.len() {
            *of = py::Expr::Tuple(py::ExprTuple {
                node_index: Default::default(),
                range: ruff_text_size::Ranged::range(of),
                elts: all,
                ctx: py::ExprContext::Load,
                parenthesized: true,
            });
        }
    }
}
