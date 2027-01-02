//! What a program reaches through an instance that belongs to its class.
//!
//! - `x.__class__` is `type(x)`, and `type(x).a` of an attribute no
//!   instance is given is `x.a`.
//! - `type(self)(...)` in a method is a call of the class, or, where the
//!   class has others derived from it, of a method each of them has that
//!   calls its own.
//! - A static or class method `m` called through an instance is a method
//!   `m` that forwards to the static one, which is then named `of$m`, and
//!   so is what reads `m` from a class.

use crate::sugar::is_static_or_class_method;
use ruff_python_ast as py;
use ruff_python_ast::comparable::ComparableExpr;
use ruff_python_ast::visitor::transformer::{Transformer, walk_expr, walk_stmt};
use ruff_python_ast::visitor::{Visitor, walk_expr as read_expr, walk_stmt as read_stmt};
use ruff_text_size::{Ranged, TextRange};
use rustc_hash::{FxHashMap as HashMap, FxHashSet as HashSet};
use std::cell::RefCell;

/// The method that makes another instance of the receiver's class.
const AGAIN: &str = "again$";

struct Class {
    at: usize,
    base: Option<String>,
    /// The static and class methods it defines, and whether each has the
    /// class as its first parameter.
    shared: HashMap<String, bool>,
    methods: HashSet<String>,
}

struct Finds<'c> {
    classes: &'c HashMap<String, Class>,
    shared: HashSet<&'c str>,
    /// The names bound by the functions the walk is inside, with the
    /// parameter that holds a class.
    scopes: Vec<(HashSet<String>, Option<String>)>,
    /// The static and class methods read through an instance.
    through: HashSet<String>,
    /// Whether the walk met `__class__` or `type(...)` read from or called.
    typed: bool,
}

/// The parameter of the class method `f` that holds the class.
fn class_parameter(f: &py::StmtFunctionDef) -> Option<String> {
    let of_class = f
        .decorator_list
        .iter()
        .any(|d| matches!(&d.expression, py::Expr::Name(n) if n.id.as_str() == "classmethod"));
    let first = f.parameters.iter().next().filter(|_| of_class)?;
    Some(first.name().to_string())
}

fn scope_of(f: &py::StmtFunctionDef) -> (HashSet<String>, Option<String>) {
    let mut names: HashSet<String> = crate::scope::Scope::of_function(f)
        .bound
        .iter()
        .cloned()
        .collect();
    names.extend(f.parameters.iter().map(|p| p.name().to_string()));
    (names, class_parameter(f))
}

/// Whether `e`, where `scopes` are open, is a class.
fn is_class(
    e: &py::Expr,
    classes: &HashMap<String, Class>,
    scopes: &[(HashSet<String>, Option<String>)],
) -> bool {
    match e {
        py::Expr::Name(n) => {
            for (names, class) in scopes.iter().rev() {
                if class.as_deref() == Some(n.id.as_str()) {
                    return true;
                }
                if names.contains(n.id.as_str()) {
                    return false;
                }
            }
            classes.contains_key(n.id.as_str())
        }
        py::Expr::Call(c) => match &*c.func {
            py::Expr::Name(n) if n.id.as_str() == "super" => {
                scopes.last().is_some_and(|(_, class)| class.is_some())
            }
            _ => false,
        },
        _ => false,
    }
}

/// `x` of `x.__class__` and of `type(x)`.
fn instance_of(e: &py::Expr) -> Option<&py::Expr> {
    match e {
        py::Expr::Attribute(a) if a.attr.as_str() == "__class__" => Some(&a.value),
        py::Expr::Call(c)
            if matches!(&*c.func, py::Expr::Name(n) if n.id.as_str() == "type")
                && c.arguments.keywords.is_empty()
                && c.arguments.args.len() == 1 =>
        {
            Some(&c.arguments.args[0])
        }
        _ => None,
    }
}

impl<'a> Visitor<'a> for Finds<'_> {
    fn visit_stmt(&mut self, s: &'a py::Stmt) {
        if let py::Stmt::FunctionDef(f) = s {
            self.scopes.push(scope_of(f));
            read_stmt(self, s);
            self.scopes.pop();
        } else {
            read_stmt(self, s);
        }
    }

    fn visit_expr(&mut self, e: &'a py::Expr) {
        match e {
            py::Expr::Attribute(a) => {
                self.typed |= a.attr.as_str() == "__class__" || instance_of(&a.value).is_some();
                if let Some(name) = self.shared.get(a.attr.as_str())
                    && !is_class(&a.value, self.classes, &self.scopes)
                {
                    self.through.insert(name.to_string());
                }
            }
            py::Expr::Call(c) => self.typed |= instance_of(&c.func).is_some(),
            _ => {}
        }
        read_expr(self, e);
    }
}

pub(crate) fn rewrite(body: &mut [py::Stmt]) {
    let mut classes: HashMap<String, Class> = HashMap::default();
    for (at, s) in body.iter().enumerate() {
        if let py::Stmt::ClassDef(c) = s {
            let methods = || {
                c.body.iter().filter_map(|s| match s {
                    py::Stmt::FunctionDef(f) => Some(f),
                    _ => None,
                })
            };
            let base = c.bases().iter().find_map(|b| match b {
                py::Expr::Name(n) => Some(n.id.to_string()),
                _ => None,
            });
            classes.insert(
                c.name.to_string(),
                Class {
                    at,
                    base,
                    shared: methods()
                        .filter(|f| is_static_or_class_method(f))
                        .map(|f| (f.name.to_string(), class_parameter(f).is_some()))
                        .collect(),
                    methods: methods().map(|f| f.name.to_string()).collect(),
                },
            );
        }
    }
    let mut finds = Finds {
        shared: classes
            .values()
            .flat_map(|c| c.shared.keys().map(String::as_str))
            .collect(),
        classes: &classes,
        scopes: Vec::new(),
        through: HashSet::default(),
        typed: false,
    };
    for s in body.iter() {
        finds.visit_stmt(s);
    }
    let (through, typed) = (finds.through, finds.typed);
    if typed {
        name_classes(body, &classes);
    }
    if !through.is_empty() {
        forward(body, &classes, &through);
    }
    if classes.values().any(|c| c.base.is_some()) {
        agree(body);
    }
}

fn derives(classes: &HashMap<String, Class>, class: &str, from: &str) -> bool {
    let mut at = classes.get(class);
    for _ in 0..classes.len() {
        match at.and_then(|c| c.base.as_deref()) {
            Some(base) if base == from => return true,
            Some(base) => at = classes.get(base),
            None => return false,
        }
    }
    false
}

/// Gives each static and class method in `through` its forwarder.
fn forward(body: &mut [py::Stmt], classes: &HashMap<String, Class>, through: &HashSet<String>) {
    let shared_name = |m: &str| format!("of${m}");
    struct Names<'c, F: Fn(&str) -> String> {
        classes: &'c HashMap<String, Class>,
        through: &'c HashSet<String>,
        scopes: RefCell<Vec<(HashSet<String>, Option<String>)>>,
        name: F,
    }
    impl<F: Fn(&str) -> String> Transformer for Names<'_, F> {
        fn visit_stmt(&self, s: &mut py::Stmt) {
            if let py::Stmt::FunctionDef(f) = s {
                let scope = scope_of(f);
                self.scopes.borrow_mut().push(scope);
                walk_stmt(self, s);
                self.scopes.borrow_mut().pop();
            } else {
                walk_stmt(self, s);
            }
        }
        fn visit_expr(&self, e: &mut py::Expr) {
            walk_expr(self, e);
            if let py::Expr::Attribute(a) = e
                && self.through.contains(a.attr.as_str())
                && is_class(&a.value, self.classes, &self.scopes.borrow())
                && self.shares(&a.value, a.attr.as_str())
            {
                a.attr = py::Identifier::new((self.name)(a.attr.as_str()), a.attr.range);
            }
        }
    }
    impl<F: Fn(&str) -> String> Names<'_, F> {
        /// Whether `class.method` is a static or class method, which a
        /// class of no known name is taken to have.
        fn shares(&self, class: &py::Expr, method: &str) -> bool {
            let py::Expr::Name(n) = class else {
                return true;
            };
            let mut at = match self.classes.get(n.id.as_str()) {
                Some(c) => Some(c),
                None => return true,
            };
            for _ in 0..self.classes.len() {
                let Some(c) = at else { break };
                if c.shared.contains_key(method) {
                    return true;
                }
                if c.methods.contains(method) {
                    return false;
                }
                at = c.base.as_deref().and_then(|b| self.classes.get(b));
            }
            false
        }
    }
    let names = Names {
        classes,
        through,
        scopes: RefCell::new(Vec::new()),
        name: shared_name,
    };
    for s in body.iter_mut() {
        names.visit_stmt(s);
    }
    let mut added: Vec<(usize, py::Stmt)> = Vec::new();
    for (class, c) in classes {
        for (method, &of_class) in &c.shared {
            if !through.contains(method) {
                continue;
            }
            let py::Stmt::ClassDef(def) = &mut body[c.at] else {
                unreachable!("a class")
            };
            let f = def
                .body
                .iter_mut()
                .find_map(|s| match s {
                    py::Stmt::FunctionDef(f) if f.name.as_str() == method => Some(f),
                    _ => None,
                })
                .expect("the method");
            f.name = py::Identifier::new(shared_name(method), f.name.range);
            let f = f.clone();
            added.push((c.at, forwarder(&f, method, class, of_class)));
            // A class that inherits a class method is the one it is given.
            for (other, d) in classes.iter().filter(|_| of_class) {
                let nearest = std::iter::successors(Some(d), |d| {
                    d.base.as_deref().and_then(|b| classes.get(b))
                })
                .take(classes.len())
                .find(|d| d.methods.contains(method));
                if other != class
                    && derives(classes, other, class)
                    && nearest.is_some_and(|n| n.at == c.at)
                {
                    added.push((d.at, forwarder(&f, method, other, of_class)));
                }
            }
        }
    }
    added.sort_by_key(|(at, _)| *at);
    for (at, f) in added {
        if let py::Stmt::ClassDef(c) = &mut body[at] {
            c.body.push(f);
        }
    }
}

fn name(id: &str, range: TextRange) -> py::Expr {
    py::Expr::Name(py::ExprName {
        node_index: Default::default(),
        range,
        id: py::name::Name::new(id),
        ctx: py::ExprContext::Load,
    })
}

/// The parameters of `f`, less its first where `skip` is, as what a call
/// hands on.
fn handed_on(f: &py::StmtFunctionDef, skip: bool) -> (Vec<py::Expr>, Vec<py::Keyword>) {
    let p = &f.parameters;
    let range = f.name.range;
    let mut args: Vec<py::Expr> = p
        .posonlyargs
        .iter()
        .chain(p.args.iter())
        .skip(usize::from(skip))
        .map(|p| name(p.parameter.name.as_str(), range))
        .collect();
    if let Some(rest) = &p.vararg {
        args.push(py::Expr::Starred(py::ExprStarred {
            node_index: Default::default(),
            range,
            value: Box::new(name(rest.name.as_str(), range)),
            ctx: py::ExprContext::Load,
        }));
    }
    let keyword = |arg: Option<&str>, value: &str| py::Keyword {
        node_index: Default::default(),
        range,
        arg: arg.map(|a| py::Identifier::new(a, range)),
        value: name(value, range),
    };
    let keywords = p
        .kwonlyargs
        .iter()
        .map(|p| keyword(Some(&p.parameter.name), &p.parameter.name))
        .chain(p.kwarg.iter().map(|k| keyword(None, &k.name)))
        .collect();
    (args, keywords)
}

/// The receiver of a method written here.
const RECEIVER: &str = "self$";

fn forwarder(f: &py::StmtFunctionDef, method: &str, class: &str, of_class: bool) -> py::Stmt {
    let range = f.name.range;
    let (args, keywords) = handed_on(f, of_class);
    let shared = py::Expr::Attribute(py::ExprAttribute {
        node_index: Default::default(),
        range,
        value: Box::new(name(class, range)),
        attr: f.name.clone(),
        ctx: py::ExprContext::Load,
    });
    method_returning(f, method, of_class, call(shared, args, keywords, range))
}

fn call(
    func: py::Expr,
    args: Vec<py::Expr>,
    keywords: Vec<py::Keyword>,
    range: TextRange,
) -> py::Expr {
    py::Expr::Call(py::ExprCall {
        node_index: Default::default(),
        range_start: range.start(),
        func: Box::new(func),
        arguments: py::Arguments {
            node_index: Default::default(),
            range,
            args: args.into_boxed_slice(),
            keywords: keywords.into(),
        },
    })
}

/// The method `named` with the parameters of `f`, its first replaced by
/// the receiver where `first` is, that returns `value`.
fn method_returning(
    f: &py::StmtFunctionDef,
    named: &str,
    first: bool,
    value: py::Expr,
) -> py::Stmt {
    let range = f.name.range;
    let mut made = f.clone();
    made.name = py::Identifier::new(named, range);
    made.decorator_list = Default::default();
    let receiver = py::ParameterWithDefault {
        range,
        node_index: Default::default(),
        parameter: py::Parameter {
            range,
            node_index: Default::default(),
            name: py::Identifier::new(RECEIVER, range),
            annotation: None,
        },
        default: None,
    };
    let p = &mut made.parameters;
    let list = if p.posonlyargs.is_empty() {
        &mut p.args
    } else {
        &mut p.posonlyargs
    };
    if first && !list.is_empty() {
        list[0] = receiver;
    } else {
        list.insert(0, receiver);
    }
    made.body = std::iter::once(py::Stmt::Return(py::StmtReturn {
        node_index: Default::default(),
        range,
        value: Some(Box::new(value)),
    }))
    .collect();
    py::Stmt::FunctionDef(made)
}

/// Reads through `x.__class__` and `type(x)`.
fn name_classes(body: &mut [py::Stmt], classes: &HashMap<String, Class>) {
    /// The attributes the program stores on what is not a class.
    struct Stored<'c> {
        classes: &'c HashMap<String, Class>,
        scopes: Vec<(HashSet<String>, Option<String>)>,
        names: HashSet<String>,
    }
    impl<'a> Visitor<'a> for Stored<'_> {
        fn visit_stmt(&mut self, s: &'a py::Stmt) {
            if let py::Stmt::FunctionDef(f) = s {
                self.scopes.push(scope_of(f));
                read_stmt(self, s);
                self.scopes.pop();
            } else {
                read_stmt(self, s);
            }
        }
        fn visit_expr(&mut self, e: &'a py::Expr) {
            if let py::Expr::Attribute(a) = e
                && !a.ctx.is_load()
                && instance_of(&a.value).is_none()
                && !is_class(&a.value, self.classes, &self.scopes)
            {
                self.names.insert(a.attr.to_string());
            }
            read_expr(self, e);
        }
    }
    let mut stored = Stored {
        classes,
        scopes: Vec::new(),
        names: HashSet::default(),
    };
    for s in body.iter() {
        stored.visit_stmt(s);
    }
    let rewriter = Classes {
        classes,
        stored: stored.names,
        method_of: RefCell::new(Vec::new()),
        again: RefCell::new(HashSet::default()),
    };
    for s in body.iter_mut() {
        rewriter.visit_stmt(s);
    }
    let mut wanted: Vec<(&String, &Class)> = Vec::new();
    for root in rewriter.again.into_inner() {
        for (name, c) in classes {
            if (*name == root || derives(classes, name, &root))
                && !wanted.iter().any(|(n, _)| *n == name)
            {
                wanted.push((name, c));
            }
        }
    }
    let made: Vec<(usize, py::Stmt)> = wanted
        .into_iter()
        .filter_map(|(name_, c)| {
            let init =
                std::iter::successors(Some(c), |c| c.base.as_deref().and_then(|b| classes.get(b)))
                    .take(classes.len())
                    .find_map(|c| constructor(&body[c.at]))?;
            let (args, keywords) = handed_on(init, true);
            let value = call(
                name(name_, init.name.range),
                args,
                keywords,
                init.name.range,
            );
            Some((c.at, method_returning(init, AGAIN, true, value)))
        })
        .collect();
    for (at, f) in made {
        if let py::Stmt::ClassDef(c) = &mut body[at] {
            c.body.push(f);
        }
    }
}

fn constructor(class: &py::Stmt) -> Option<&py::StmtFunctionDef> {
    let py::Stmt::ClassDef(c) = class else {
        return None;
    };
    c.body.iter().find_map(|s| match s {
        py::Stmt::FunctionDef(f) if f.name.as_str() == "__init__" => Some(f),
        _ => None,
    })
}

struct Classes<'c> {
    classes: &'c HashMap<String, Class>,
    stored: HashSet<String>,
    /// The class and receiver of each function the walk is inside, where
    /// it is a method.
    method_of: RefCell<Vec<Option<(String, String)>>>,
    /// The classes a method of makes another instance of the receiver's.
    again: RefCell<HashSet<String>>,
}

impl Classes<'_> {
    /// The class whose method's receiver `e` is.
    fn receiver(&self, e: &py::Expr) -> Option<String> {
        let py::Expr::Name(n) = e else { return None };
        let inside = self.method_of.borrow();
        let (class, this) = inside.last()?.as_ref()?;
        (this == n.id.as_str()).then(|| class.clone())
    }
}

impl Transformer for Classes<'_> {
    fn visit_stmt(&self, s: &mut py::Stmt) {
        match s {
            py::Stmt::ClassDef(c) => {
                let class = c.name.to_string();
                for s in c.body.iter_mut() {
                    let py::Stmt::FunctionDef(f) = s else {
                        self.visit_stmt(s);
                        continue;
                    };
                    let this = f
                        .parameters
                        .iter()
                        .next()
                        .filter(|_| !is_static_or_class_method(f))
                        .map(|p| (class.clone(), p.name().to_string()));
                    self.method_of.borrow_mut().push(this);
                    walk_stmt(self, s);
                    self.method_of.borrow_mut().pop();
                }
            }
            py::Stmt::FunctionDef(_) => {
                self.method_of.borrow_mut().push(None);
                walk_stmt(self, s);
                self.method_of.borrow_mut().pop();
            }
            _ => walk_stmt(self, s),
        }
    }

    fn visit_expr(&self, e: &mut py::Expr) {
        walk_expr(self, e);
        let range = e.range();
        match e {
            py::Expr::Attribute(a) if a.attr.as_str() == "__class__" && a.ctx.is_load() => {
                let x = std::mem::replace(&mut *a.value, name("_", range));
                *e = call(name("type", range), vec![x], Vec::new(), range);
            }
            py::Expr::Attribute(a)
                if a.ctx.is_load()
                    && !a.attr.starts_with("__")
                    && a.attr.as_str() != "mro"
                    && !self.stored.contains(a.attr.as_str())
                    && let Some(x) = instance_of(&a.value) =>
            {
                *a.value = x.clone();
            }
            py::Expr::Call(c)
                if let Some(x) = instance_of(&c.func)
                    && let Some(class) = self.receiver(x) =>
            {
                if self
                    .classes
                    .keys()
                    .any(|c| derives(self.classes, c, &class))
                {
                    let x = x.clone();
                    self.again.borrow_mut().insert(class);
                    *c.func = py::Expr::Attribute(py::ExprAttribute {
                        node_index: Default::default(),
                        range,
                        value: Box::new(x),
                        attr: py::Identifier::new(AGAIN, range),
                        ctx: py::ExprContext::Load,
                    });
                } else {
                    *c.func = name(&class, range);
                }
            }
            _ => {}
        }
    }
}

/// Gives the methods that override one another parameters a call can fill
/// without knowing which of them it reaches. A default that is not the same
/// in all of them is settled in the body of the one called, and one that
/// takes fewer parameters says so where it is given the rest.
fn agree(body: &mut [py::Stmt]) {
    let mut at: HashMap<String, usize> = HashMap::default();
    let mut families: HashMap<(usize, String), Vec<(usize, usize)>> = HashMap::default();
    for (k, s) in body.iter().enumerate() {
        let py::Stmt::ClassDef(c) = s else { continue };
        at.insert(c.name.to_string(), k);
        let chain: Vec<usize> = std::iter::successors(Some(k), |&k| base_of(&body[k], &at))
            .take(at.len())
            .collect();
        for (m, s) in c.body.iter().enumerate() {
            let py::Stmt::FunctionDef(f) = s else {
                continue;
            };
            if f.name.starts_with("__") || !f.decorator_list.is_empty() {
                continue;
            }
            let root = chain
                .iter()
                .rev()
                .copied()
                .find(|&k| defines(&body[k], f.name.as_str()))
                .unwrap_or(k);
            families
                .entry((root, f.name.to_string()))
                .or_default()
                .push((k, m));
        }
    }
    for ((_, method), members) in families {
        if members.len() < 2 {
            continue;
        }
        let sigs: Vec<&py::Parameters> = members
            .iter()
            .map(|&(k, m)| &*method_at(body, k, m).parameters)
            .collect();
        let plain = |p: &&py::Parameters| {
            p.posonlyargs.is_empty()
                && p.kwonlyargs.is_empty()
                && p.vararg.is_none()
                && p.kwarg.is_none()
        };
        if !sigs.iter().all(plain) {
            continue;
        }
        let longest = *sigs
            .iter()
            .max_by_key(|p| p.args.len())
            .expect("two methods");
        let least = sigs.iter().map(|p| p.args.len()).min().unwrap_or(0);
        // A parameter some of them lack is one a call may leave out.
        if longest.args[least..].iter().any(|p| p.default.is_none()) {
            continue;
        }
        // How many a call may give each, by what the ones before it take.
        let taken: Vec<usize> = sigs
            .iter()
            .scan(0, |most, p| {
                *most = p.args.len().max(*most);
                Some(*most)
            })
            .collect();
        let lacks = |i: usize| {
            sigs.iter()
                .zip(&taken)
                .any(|(p, &taken)| p.args.len() <= i && i < taken)
        };
        let differs: Vec<bool> = (0..longest.args.len())
            .map(|i| {
                let mut given = sigs
                    .iter()
                    .filter_map(|p| p.args.get(i)?.default.as_deref())
                    .map(ComparableExpr::from);
                let first = given.next();
                given.any(|d| Some(d) != first) || lacks(i)
            })
            .collect();
        let lacking: Vec<py::ParameterWithDefault> = longest.args.iter().cloned().collect();
        if !differs.contains(&true) {
            continue;
        }
        for ((k, m), taken) in members.into_iter().zip(taken) {
            let py::Stmt::ClassDef(c) = &mut body[k] else {
                unreachable!("a class")
            };
            let py::Stmt::FunctionDef(f) = &mut c.body[m] else {
                unreachable!("a method")
            };
            let range = f.name.range;
            let missing = || {
                Some(Box::new(call(
                    name("__missing__", range),
                    vec![],
                    vec![],
                    range,
                )))
            };
            let mut first = String::new();
            let mut defaults = Vec::new();
            for (i, p) in f.parameters.args.iter_mut().enumerate() {
                if differs[i]
                    && let Some(d) = p.default.take()
                {
                    p.default = missing();
                    p.parameter.annotation = None;
                    first.push_str(&format!(
                        "if __absent__({0}):\n    {0} = __d{1}\n",
                        p.parameter.name,
                        defaults.len()
                    ));
                    defaults.push(*d);
                }
            }
            let own = f.parameters.args.len();
            for p in lacking.iter().take(taken).skip(own) {
                let mut p = p.clone();
                let named = format!("lacks_{}", p.parameter.name);
                p.parameter.name = py::Identifier::new(&named, range);
                p.parameter.annotation = None;
                p.default = missing();
                first.push_str(&format!(
                    "if not __absent__({named}):\n    raise TypeError(\"{}.{method}() takes {own} positional arguments but {} were given\")\n",
                    c.name,
                    f.parameters.args.len() + 1,
                ));
                f.parameters.args.push(p);
            }
            if first.is_empty() {
                continue;
            }
            let fill: HashMap<String, py::Expr> = defaults
                .into_iter()
                .enumerate()
                .map(|(i, d)| (format!("__d{i}"), d))
                .collect();
            let fill = crate::dataclass::Fill(fill);
            let mut made: Vec<py::Stmt> = ruff_python_parser::parse_module(&first)
                .expect("the tests written here parse")
                .into_syntax()
                .body
                .into_iter()
                .collect();
            for s in &mut made {
                crate::sugar::Relocate(range).visit_stmt(s);
                fill.visit_stmt(s);
            }
            let rest = std::mem::take(&mut f.body);
            f.body = made.into_iter().chain(rest).collect();
        }
    }
}

fn base_of(class: &py::Stmt, at: &HashMap<String, usize>) -> Option<usize> {
    let py::Stmt::ClassDef(c) = class else {
        return None;
    };
    c.bases().iter().find_map(|b| match b {
        py::Expr::Name(n) => at.get(n.id.as_str()).copied(),
        _ => None,
    })
}

fn defines(class: &py::Stmt, method: &str) -> bool {
    matches!(class, py::Stmt::ClassDef(c) if c.body.iter().any(|s| {
        matches!(s, py::Stmt::FunctionDef(f) if f.name.as_str() == method)
    }))
}

fn method_at(body: &[py::Stmt], k: usize, m: usize) -> &py::StmtFunctionDef {
    match &body[k] {
        py::Stmt::ClassDef(c) => match &c.body[m] {
            py::Stmt::FunctionDef(f) => f,
            _ => unreachable!("a method"),
        },
        _ => unreachable!("a class"),
    }
}
