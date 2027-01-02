//! `vars(x)` and `x.__dict__` of an instance, as a dict made when read.
//!
//! CPython gives the dict the instance keeps its attributes in, so a store
//! into it is a store on the instance. Only reads that cannot store into it
//! or keep it are written as a call of the function making one. The stores
//! `x.__dict__[k] = v` and `x.__dict__.update(m)` are `setattr`.
//!
//! `setattr(self, name, v)` stores attributes the syntax does not show. The
//! class whose method does so declares every attribute the program reads
//! that no class is seen to have, and every keyword it is made with.

use ruff_python_ast as py;
use ruff_python_ast::visitor::transformer::{Transformer, walk_expr, walk_stmt};
use ruff_python_ast::visitor::{Visitor, walk_expr as read_expr, walk_stmt as read_stmt};
use ruff_text_size::{Ranged, TextRange};
use rustc_hash::{FxHashMap as HashMap, FxHashSet as HashSet};
use std::cell::{Cell, RefCell};

/// The function that makes the dict.
pub(crate) const DICT: &str = "__vars__";

/// `FIELDS(x)`: the names of the attributes stored on `x`, a comma after
/// each.
pub(crate) const FIELDS: &str = "__fields__";

const SOURCE: &str = r#"
def __vars__(x):
    held: dict[str, Any] = {}
    for name in __fields__(x).split(","):
        if name:
            held[name] = getattr(x, name)
    return held
"#;

/// Builtins that only read what they are given.
const READERS: [&str; 16] = [
    "print",
    "len",
    "str",
    "repr",
    "dict",
    "list",
    "tuple",
    "set",
    "sorted",
    "bool",
    "iter",
    "enumerate",
    "any",
    "all",
    "sum",
    "max",
];

pub(crate) fn rewrite(
    body: &mut Vec<py::Stmt>,
    origins: &mut Vec<Option<String>>,
    own: impl Fn(Option<&str>) -> bool,
) {
    let mut classes: HashSet<String> = HashSet::default();
    for s in body.iter() {
        if let py::Stmt::ClassDef(c) = s {
            classes.insert(c.name.to_string());
        }
    }
    let pass = Pass {
        classes,
        reads: Cell::new(false),
        made: Cell::new(false),
        hidden: RefCell::new(Vec::new()),
    };
    for (s, origin) in body.iter_mut().zip(origins.iter()) {
        if own(origin.as_deref()) {
            pass.visit_stmt(s);
        }
    }
    if !pass.made.get() {
        return;
    }
    let made = ruff_python_parser::parse_module(SOURCE)
        .expect("the source of vars parses")
        .into_syntax()
        .body;
    let at = origins
        .iter()
        .position(|o| o.as_deref() != Some(crate::PRELUDE))
        .unwrap_or(origins.len());
    for s in made {
        body.insert(at, s);
        origins.insert(at, Some(crate::PRELUDE.to_string()));
    }
}

struct Pass {
    classes: HashSet<String>,
    /// Whether the expression visited next is only read.
    reads: Cell<bool>,
    made: Cell<bool>,
    /// The functions around what is visited that name a `vars` of their own.
    hidden: RefCell<Vec<bool>>,
}

impl Pass {
    fn read(&self, e: &mut py::Expr) {
        self.reads.set(true);
        self.visit_expr(e);
        self.reads.set(false);
    }

    /// The instance whose dict `e` is.
    fn object<'e>(&self, e: &'e mut py::Expr) -> Option<&'e mut py::Expr> {
        let object = match e {
            py::Expr::Attribute(a) if a.attr.as_str() == "__dict__" && a.ctx.is_load() => {
                &mut *a.value
            }
            py::Expr::Call(c)
                if matches!(&*c.func, py::Expr::Name(n) if n.id.as_str() == "vars")
                    && !self.hidden.borrow().iter().any(|h| *h)
                    && c.arguments.keywords.is_empty()
                    && c.arguments.args.len() == 1
                    && !c.arguments.args[0].is_starred_expr() =>
            {
                &mut c.arguments.args[0]
            }
            _ => return None,
        };
        let class = matches!(&*object, py::Expr::Name(n) if self.classes.contains(n.id.as_str()));
        (!class).then_some(object)
    }
}

impl Transformer for Pass {
    fn visit_stmt(&self, s: &mut py::Stmt) {
        if let Some(stores) = stores_into_dict(s) {
            *s = stores;
        }
        match s {
            py::Stmt::FunctionDef(f) => {
                let hides = crate::scope::Scope::shared(&f.body).bound.contains("vars");
                self.hidden.borrow_mut().push(hides);
                walk_stmt(self, s);
                self.hidden.borrow_mut().pop();
            }
            py::Stmt::For(f) => {
                self.read(&mut f.iter);
                walk_stmt(self, s);
            }
            py::Stmt::Expr(e) => self.read(&mut e.value),
            _ => walk_stmt(self, s),
        }
    }

    fn visit_expr(&self, e: &mut py::Expr) {
        if self.reads.replace(false)
            && let Some(object) = self.object(e)
        {
            self.visit_expr(object);
            let range = object.range();
            let object = std::mem::replace(object, py::Expr::NoneLiteral(Default::default()));
            self.made.set(true);
            *e = py::Expr::Call(py::ExprCall {
                node_index: Default::default(),
                range_start: range.start(),
                func: Box::new(py::Expr::Name(py::ExprName {
                    node_index: Default::default(),
                    range,
                    id: DICT.into(),
                    ctx: py::ExprContext::Load,
                })),
                arguments: py::Arguments {
                    range,
                    node_index: Default::default(),
                    args: [object].into_iter().collect(),
                    keywords: Default::default(),
                },
            });
            return;
        }
        match e {
            py::Expr::Call(c) => {
                match &mut *c.func {
                    py::Expr::Attribute(a)
                        if matches!(
                            a.attr.as_str(),
                            "items" | "keys" | "values" | "get" | "copy"
                        ) =>
                    {
                        self.read(&mut a.value);
                    }
                    py::Expr::Attribute(a)
                        if matches!(a.attr.as_str(), "update" | "format" | "dumps") =>
                    {
                        self.visit_expr(&mut a.value);
                        c.arguments.args.iter_mut().for_each(|a| self.read(a));
                    }
                    py::Expr::Name(n)
                        if READERS.contains(&n.id.as_str())
                            || n.id.contains('$') && n.id.ends_with("dumps") =>
                    {
                        c.arguments.args.iter_mut().for_each(|a| self.read(a));
                    }
                    _ => {}
                }
                // `f(**vars(x))` copies it.
                for k in c.arguments.keywords.iter_mut().filter(|k| k.arg.is_none()) {
                    self.read(&mut k.value);
                }
            }
            py::Expr::Subscript(s) if s.ctx.is_load() => self.read(&mut s.value),
            py::Expr::Compare(c) => {
                self.read(&mut c.left);
                c.comparators.iter_mut().for_each(|e| self.read(e));
            }
            py::Expr::BinOp(b) => {
                self.read(&mut b.left);
                self.read(&mut b.right);
            }
            py::Expr::Dict(d) => {
                for item in d.items.iter_mut().filter(|i| i.key.is_none()) {
                    self.read(&mut item.value);
                }
            }
            py::Expr::FString(f) => {
                for part in f.value.iter_mut() {
                    if let py::FStringPart::FString(s) = part {
                        for el in s.elements.iter_mut() {
                            if let py::InterpolatedStringElement::Interpolation(i) = el {
                                self.read(&mut i.expression);
                            }
                        }
                    }
                }
            }
            py::Expr::ListComp(py::ExprListComp { generators, .. })
            | py::Expr::SetComp(py::ExprSetComp { generators, .. })
            | py::Expr::DictComp(py::ExprDictComp { generators, .. })
            | py::Expr::Generator(py::ExprGenerator { generators, .. }) => {
                generators.iter_mut().for_each(|g| self.read(&mut g.iter));
            }
            _ => {}
        }
        walk_expr(self, e);
    }
}

/// The statement `source` says, its `__value_0` and so on being `values`.
fn written(source: &str, values: Vec<py::Expr>, range: TextRange) -> Option<py::Stmt> {
    let values = values.into_iter().enumerate();
    let fill = values.map(|(i, v)| (format!("__value_{i}"), v)).collect();
    crate::callables::parse_at(source, range, fill).pop()
}

/// A store into the dict of an instance, as `setattr`.
fn stores_into_dict(s: &mut py::Stmt) -> Option<py::Stmt> {
    let range = s.range();
    let dict = |e: &py::Expr| match e {
        py::Expr::Attribute(a) if a.attr.as_str() == "__dict__" && a.value.is_name_expr() => {
            Some((*a.value).clone())
        }
        _ => None,
    };
    match s {
        py::Stmt::Assign(a) => {
            let [py::Expr::Subscript(t)] = &a.targets[..] else {
                return None;
            };
            let values = vec![dict(&t.value)?, (*t.slice).clone(), (*a.value).clone()];
            written("setattr(__value_0, __value_1, __value_2)\n", values, range)
        }
        py::Stmt::Expr(e) => {
            let py::Expr::Call(c) = &*e.value else {
                return None;
            };
            let py::Expr::Attribute(f) = &*c.func else {
                return None;
            };
            let object = dict(&f.value)?;
            if f.attr.as_str() != "update" {
                return None;
            }
            match (&*c.arguments.args, &*c.arguments.keywords) {
                ([given], []) => written(
                    "for __name, __held in dict(__value_1).items():\n    setattr(__value_0, __name, __held)\n",
                    vec![object, given.clone()],
                    range,
                ),
                ([], [k]) if k.arg.is_none() => written(
                    "for __name, __held in __value_1.items():\n    setattr(__value_0, __name, __held)\n",
                    vec![object, k.value.clone()],
                    range,
                ),
                _ => None,
            }
        }
        _ => None,
    }
}

/// Declare on the classes that store attributes by name those the program
/// reads and nothing else stores.
pub(crate) fn declare_named(
    body: &mut [py::Stmt],
    origins: &[Option<String>],
    own: impl Fn(Option<&str>) -> bool,
) {
    let named = |f: &py::StmtFunctionDef| {
        let this = f.parameters.iter_non_variadic_params().next()?;
        let mut find = ByName {
            this: this.parameter.name.as_str(),
            found: false,
        };
        find.visit_body(&f.body);
        find.found.then(|| this.parameter.name.to_string())
    };
    let mut named_by: HashMap<String, (usize, String)> = HashMap::default();
    for (s, origin) in body.iter().zip(origins) {
        let py::Stmt::ClassDef(c) = s else { continue };
        if !own(origin.as_deref()) {
            continue;
        }
        for (at, m) in c.body.iter().enumerate() {
            if let py::Stmt::FunctionDef(f) = m
                && let Some(this) = named(f)
            {
                named_by.insert(c.name.to_string(), (at, this));
                break;
            }
        }
    }
    if named_by.is_empty() {
        return;
    }
    let mut seen = Seen {
        reads: Default::default(),
        given: HashMap::default(),
        has: HashSet::default(),
    };
    for (s, origin) in body.iter().zip(origins) {
        if own(origin.as_deref()) {
            seen.visit_stmt(s);
        }
    }
    for s in body.iter_mut() {
        let py::Stmt::ClassDef(c) = s else { continue };
        let Some((at, this)) = named_by.get(c.name.as_str()) else {
            continue;
        };
        let given = seen.given.remove(c.name.as_str()).unwrap_or_default();
        let parameters = crate::scope::Scope::shared(&c.body).bound.clone();
        let names = seen.reads.iter().chain(&given);
        let mut names: Vec<&String> = names
            .filter(|n| {
                !seen.has.contains(*n) && !parameters.contains(n.as_str()) && !n.starts_with("__")
            })
            .collect();
        names.sort();
        names.dedup();
        let py::Stmt::FunctionDef(f) = &mut c.body[*at] else {
            continue;
        };
        let range = f.name.range;
        let declared = names
            .iter()
            .map(|n| format!("    {this}.{n}: Any = None\n"))
            .collect::<String>();
        if declared.is_empty() {
            continue;
        }
        if let Some(s) = written(&format!("while False:\n{declared}"), Vec::new(), range) {
            f.body.insert(0, s);
        }
    }
}

/// Whether a body stores an attribute of `this` by a name it computes.
struct ByName<'a> {
    this: &'a str,
    found: bool,
}

impl<'a> Visitor<'a> for ByName<'_> {
    fn visit_expr(&mut self, e: &'a py::Expr) {
        if let py::Expr::Call(c) = e
            && matches!(&*c.func, py::Expr::Name(n) if n.id.as_str() == "setattr")
            && let [py::Expr::Name(of), name, _] = &*c.arguments.args
            && of.id.as_str() == self.this
            && !name.is_string_literal_expr()
        {
            self.found = true;
        }
        read_expr(self, e);
    }
}

/// The attributes a program reads, those it stores or defines, and the
/// keywords each name is called with.
struct Seen {
    reads: std::collections::BTreeSet<String>,
    given: HashMap<String, Vec<String>>,
    has: HashSet<String>,
}

impl<'a> Visitor<'a> for Seen {
    fn visit_stmt(&mut self, s: &'a py::Stmt) {
        match s {
            py::Stmt::ClassDef(c) => {
                let bound = &crate::scope::Scope::shared(&c.body).bound;
                self.has.extend(bound.iter().map(|n| n.to_string()));
            }
            py::Stmt::Import(i) => {
                // `m.name` of a module is no instance's.
                self.has.extend(i.names.iter().map(|n| n.name.to_string()));
            }
            _ => {}
        }
        read_stmt(self, s);
    }

    fn visit_expr(&mut self, e: &'a py::Expr) {
        match e {
            py::Expr::Attribute(a) if a.ctx.is_store() => {
                self.has.insert(a.attr.to_string());
            }
            py::Expr::Attribute(a) => {
                self.reads.insert(a.attr.to_string());
            }
            py::Expr::Call(c) => {
                if let py::Expr::Name(n) = &*c.func {
                    let keywords = c.arguments.keywords.iter();
                    let given = keywords.filter_map(|k| k.arg.as_ref().map(|a| a.to_string()));
                    self.given
                        .entry(n.id.to_string())
                        .or_default()
                        .extend(given);
                }
                // `x.f(...)` calls a method; only `x` is read.
                if let py::Expr::Attribute(a) = &*c.func {
                    self.visit_expr(&a.value);
                    c.arguments.args.iter().for_each(|a| self.visit_expr(a));
                    c.arguments
                        .keywords
                        .iter()
                        .for_each(|k| self.visit_expr(&k.value));
                    return;
                }
            }
            _ => {}
        }
        read_expr(self, e);
    }
}
