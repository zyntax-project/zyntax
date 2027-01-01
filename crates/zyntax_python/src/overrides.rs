//! Class attributes a class and one it derives from both have. Each class
//! keeps its own variable. A class that declares the attribute has it from
//! the start; one that is only assigned it, `D.x = v`, goes by its base's
//! until then:
//!
//! - its body declares `x = B.x`, the value of the nearest base that has
//!   one, and `x$own = False` where the base is assigned anywhere else;
//! - an assignment `D.x = v` is followed by `D.x$own = True`;
//! - an assignment `B.x = v` is followed by a copy to each class below that
//!   has none of its own yet.
//!
//! The class of an instance, `self.__class__` or `type(self)`, may be one
//! derived from the class whose method says it. An assignment through it is
//! written once for each, and a read is one through the instance.

use crate::sugar::is_static_or_class_method;
use crate::{Error, Result};
use ruff_python_ast as py;
use ruff_python_ast::visitor::transformer::{Transformer, walk_expr, walk_stmt};
use ruff_text_size::Ranged;
use rustc_hash::{FxHashMap as HashMap, FxHashSet as HashSet};
use std::cell::RefCell;

struct Class {
    name: String,
    base: Option<usize>,
    declared: HashSet<String>,
}

struct Classes {
    all: Vec<Class>,
    index: HashMap<String, usize>,
}

impl Classes {
    fn of(body: &[py::Stmt]) -> Classes {
        let mut classes = Classes {
            all: Vec::new(),
            index: HashMap::default(),
        };
        for s in body {
            let py::Stmt::ClassDef(c) = s else { continue };
            let base = c
                .arguments
                .iter()
                .flat_map(|a| a.args.iter())
                .find_map(|b| {
                    let py::Expr::Name(n) = b else { return None };
                    classes.index.get(n.id.as_str()).copied()
                });
            classes.index.insert(c.name.to_string(), classes.all.len());
            classes.all.push(Class {
                name: c.name.to_string(),
                base,
                declared: declared(c),
            });
        }
        classes
    }

    /// The classes derived from `k`, those defined last first, so that one
    /// comes before its bases.
    fn derived(&self, k: usize) -> Vec<usize> {
        (k + 1..self.all.len())
            .rev()
            .filter(|&c| self.bases(c).any(|b| b == k))
            .collect()
    }

    fn bases(&self, k: usize) -> impl Iterator<Item = usize> {
        std::iter::successors(self.all[k].base, |&b| self.all[b].base)
    }
}

/// The names a class body gives a value.
fn declared(c: &py::StmtClassDef) -> HashSet<String> {
    let name = |e: &py::Expr| match e {
        py::Expr::Name(n) => Some(n.id.to_string()),
        _ => None,
    };
    c.body
        .iter()
        .flat_map(|s| match s {
            py::Stmt::Assign(a) => a.targets.iter().filter_map(name).collect(),
            py::Stmt::AnnAssign(a) if a.value.is_some() => name(&a.target).into_iter().collect(),
            _ => Vec::new(),
        })
        .collect()
}

/// A class attribute: the class and the name.
type Attr = (usize, String);

pub(crate) fn rewrite(
    body: &mut Vec<py::Stmt>,
    origins: &mut Vec<Option<String>>,
    program: impl Fn(Option<&str>) -> bool,
) -> Result<()> {
    let classes = Classes::of(body);
    let derives = |s: &py::Stmt| match s {
        py::Stmt::ClassDef(c) => classes.all[classes.index[c.name.as_str()]].base.is_some(),
        _ => false,
    };
    if !body
        .iter()
        .zip(origins.iter())
        .any(|(s, o)| program(o.as_deref()) && derives(s))
    {
        return Ok(());
    }
    // An assignment through an instance's class, one for each it may be.
    for (s, _) in body
        .iter_mut()
        .zip(origins.iter())
        .filter(|(_, o)| program(o.as_deref()))
    {
        let py::Stmt::ClassDef(c) = s else { continue };
        let k = classes.index[c.name.as_str()];
        let derived = classes.derived(k);
        if derived.is_empty() {
            continue;
        }
        for m in c.body.iter_mut() {
            let py::Stmt::FunctionDef(f) = m else {
                continue;
            };
            if is_static_or_class_method(f) {
                continue;
            }
            let Some(this) = f.parameters.args.first().map(|p| p.name().to_string()) else {
                continue;
            };
            crate::walk::block(&mut f.body, &mut |s| match through_instance(&s, &this) {
                true => by_class(s, &this, k, &derived, &classes),
                false => vec![s],
            });
        }
    }
    let writes = Writes {
        classes: &classes,
        shadowed: RefCell::new(Vec::new()),
        found: RefCell::new(HashSet::default()),
    };
    for (s, _) in body
        .iter_mut()
        .zip(origins.iter())
        .filter(|(_, o)| program(o.as_deref()))
    {
        writes.visit_stmt(s);
    }
    let written = writes.found.into_inner();
    let has = |k: usize, name: &str| {
        classes.all[k].declared.contains(name) || written.contains(&(k, name.to_string()))
    };
    // The nearest class above that has the attribute.
    let above = |k: usize, name: &str| classes.bases(k).find(|&b| has(b, name));
    // The classes that come to one a base has, and which base.
    let mut late: HashMap<Attr, usize> = HashMap::default();
    for (k, name) in &written {
        if !classes.all[*k].declared.contains(name)
            && let Some(base) = above(*k, name)
        {
            late.insert((*k, name.clone()), base);
        }
    }
    let mut shared: HashSet<String> = late.keys().map(|(_, name)| name.clone()).collect();
    for (k, c) in classes.all.iter().enumerate() {
        for name in &c.declared {
            if above(k, name).is_some() {
                shared.insert(name.clone());
            }
        }
    }
    if shared.is_empty() {
        return Ok(());
    }
    let reads = ClassReads {
        classes: &classes,
        shared: &shared,
        stored: RefCell::new(HashSet::default()),
        read: RefCell::new(Vec::new()),
    };
    for (s, _) in body
        .iter_mut()
        .zip(origins.iter())
        .filter(|(_, o)| program(o.as_deref()))
    {
        reads.visit_stmt(s);
    }
    // An instance with an attribute of its own answers with that one.
    let stored = reads.stored.into_inner();
    if let Some((name, at)) = reads
        .read
        .into_inner()
        .into_iter()
        .find(|(name, _)| stored.contains(name))
    {
        return Err(Error::unsupported(
            format!(
                "the attribute `{name}` of the class of an instance, where instances have one too"
            ),
            &at,
        ));
    }
    if late.is_empty() {
        return Ok(());
    }
    // A class whose value starts as its base's needs telling the two apart
    // only where the base's may change afterwards.
    let changes = |k: usize, name: &str| {
        let mut at = Some(k);
        while let Some(c) = at {
            if written.contains(&(c, name.to_string())) {
                return true;
            }
            at = late.get(&(c, name.to_string())).copied();
        }
        false
    };
    let flagged: HashSet<Attr> = late
        .iter()
        .filter(|((_, name), base)| changes(**base, name))
        .map(|(attr, _)| attr.clone())
        .collect();
    for s in body.iter_mut() {
        let py::Stmt::ClassDef(c) = s else { continue };
        let k = classes.index[c.name.as_str()];
        let mut names: Vec<&String> = late
            .keys()
            .filter(|(of, _)| *of == k)
            .map(|(_, name)| name)
            .collect();
        names.sort();
        let mut source = String::new();
        for name in names {
            let base = late[&(k, name.clone())];
            // One nothing declares has no value until it is assigned.
            let starts = std::iter::once(base)
                .chain(classes.bases(base))
                .any(|b| classes.all[b].declared.contains(name));
            if starts {
                source += &format!("{name} = {}.{name}\n", placeholder(0));
            }
            if flagged.contains(&(k, name.clone())) {
                source += &format!("{name}{OWN} = False\n").replace('$', DOLLAR);
            }
            let base = classes.all[base].name.clone();
            let made = parse(&source, c.name.range(), &[base]);
            let at = c.body.iter().take_while(|s| is_docstring(s)).count();
            for (i, s) in made.into_iter().enumerate() {
                c.body.insert(at + i, s);
            }
            source.clear();
        }
    }
    if flagged.is_empty() {
        return Ok(());
    }
    let follow = Follow {
        classes: &classes,
        late: &late,
        flagged: &flagged,
    };
    let mut refused = None;
    crate::walk::expand_module(body, origins, &mut |s| follow.statement(s, &mut refused));
    refused.map_or(Ok(()), Err)
}

const OWN: &str = "$own";
/// Stands for `$`, which no Python name holds, in parsed source.
const DOLLAR: &str = "__dollar__";

fn placeholder(i: usize) -> String {
    format!("__class_{i}__")
}

fn is_docstring(s: &py::Stmt) -> bool {
    matches!(s, py::Stmt::Expr(e) if matches!(*e.value, py::Expr::StringLiteral(_)))
}

/// The statements of `source` placed at `at`, its placeholders read as the
/// classes `named`.
fn parse(source: &str, at: ruff_text_size::TextRange, named: &[String]) -> Vec<py::Stmt> {
    struct Names<'a>(ruff_text_size::TextRange, &'a [String]);
    impl Transformer for Names<'_> {
        fn visit_stmt(&self, s: &mut py::Stmt) {
            walk_stmt(self, s);
            match s {
                py::Stmt::Assign(a) => a.range = self.0,
                py::Stmt::If(i) => i.range = self.0,
                _ => {}
            }
        }
        fn visit_expr(&self, e: &mut py::Expr) {
            walk_expr(self, e);
            match e {
                py::Expr::Name(n) => {
                    n.range = self.0;
                    let id = n.id.replace(DOLLAR, "$");
                    let class = (0..self.1.len()).find(|&i| placeholder(i) == id);
                    n.id = py::name::Name::new(class.map_or(id, |i| self.1[i].clone()));
                }
                py::Expr::Attribute(a) => {
                    a.range = self.0;
                    a.attr = py::Identifier::new(a.attr.replace(DOLLAR, "$"), self.0);
                }
                py::Expr::BooleanLiteral(b) => b.range = self.0,
                py::Expr::UnaryOp(u) => u.range = self.0,
                _ => {}
            }
        }
    }
    let mut parsed = ruff_python_parser::parse_module(source)
        .expect("the statements written here parse")
        .into_syntax()
        .body;
    let names = Names(at, named);
    for s in parsed.iter_mut() {
        names.visit_stmt(s);
    }
    parsed.into_iter().collect()
}

/// Whether `e` is the class of the instance `this`.
fn is_class_of(e: &py::Expr, this: &str) -> bool {
    let is_this = |e: &py::Expr| matches!(e, py::Expr::Name(n) if n.id.as_str() == this);
    instance_of_class(e).is_some_and(is_this)
}

/// `x` where `e` is `x.__class__` or `type(x)`.
fn instance_of_class(e: &py::Expr) -> Option<&py::Expr> {
    match e {
        py::Expr::Attribute(a) if a.attr.as_str() == "__class__" => Some(&a.value),
        py::Expr::Call(c)
            if matches!(&*c.func, py::Expr::Name(n) if n.id.as_str() == "type")
                && c.arguments.keywords.is_empty() =>
        {
            match &*c.arguments.args {
                [x] => Some(x),
                _ => None,
            }
        }
        _ => None,
    }
}

/// What `s` itself assigns to, and not the statements inside it.
fn targets(s: &py::Stmt) -> Vec<&py::Expr> {
    fn flat<'a>(t: &'a py::Expr, out: &mut Vec<&'a py::Expr>) {
        match t {
            py::Expr::Tuple(t) => t.elts.iter().for_each(|e| flat(e, out)),
            py::Expr::List(l) => l.elts.iter().for_each(|e| flat(e, out)),
            py::Expr::Starred(s) => flat(&s.value, out),
            _ => out.push(t),
        }
    }
    let mut out = Vec::new();
    match s {
        py::Stmt::Assign(a) => a.targets.iter().for_each(|t| flat(t, &mut out)),
        py::Stmt::AugAssign(a) => flat(&a.target, &mut out),
        py::Stmt::AnnAssign(a) if a.value.is_some() => flat(&a.target, &mut out),
        py::Stmt::For(f) => flat(&f.target, &mut out),
        py::Stmt::With(w) => w
            .items
            .iter()
            .filter_map(|i| i.optional_vars.as_deref())
            .for_each(|t| flat(t, &mut out)),
        _ => {}
    }
    out
}

/// Whether the simple statement `s` assigns through the class of `this`.
fn through_instance(s: &py::Stmt, this: &str) -> bool {
    targets(s)
        .iter()
        .any(|t| matches!(t, py::Expr::Attribute(a) if is_class_of(&a.value, this)))
}

/// `s` for each class the instance `this` may be of.
fn by_class(
    s: py::Stmt,
    this: &str,
    k: usize,
    derived: &[usize],
    classes: &Classes,
) -> Vec<py::Stmt> {
    struct Named<'a>(&'a str, &'a str);
    impl Transformer for Named<'_> {
        fn visit_expr(&self, e: &mut py::Expr) {
            if is_class_of(e, self.0) {
                *e = py::Expr::Name(py::ExprName {
                    node_index: Default::default(),
                    range: e.range(),
                    id: py::name::Name::new(self.1),
                    ctx: py::ExprContext::Load,
                });
                return;
            }
            walk_expr(self, e);
        }
    }
    let of = |class: usize| {
        let mut s = s.clone();
        Named(this, &classes.all[class].name).visit_stmt(&mut s);
        s
    };
    let mut source = String::new();
    let mut named = Vec::new();
    for (i, &d) in derived.iter().enumerate() {
        let word = if i == 0 { "if" } else { "elif" };
        source += &format!("{word} isinstance({this}, {}):\n    pass\n", placeholder(i));
        named.push(classes.all[d].name.clone());
    }
    source += "else:\n    pass\n";
    let mut made = parse(&source, s.range(), &named);
    if let Some(py::Stmt::If(i)) = made.first_mut() {
        i.body = [of(derived[0])].into_iter().collect();
        for (clause, &d) in i
            .elif_else_clauses
            .iter_mut()
            .zip(derived[1..].iter().chain([&k]))
        {
            clause.range = s.range();
            clause.body = [of(d)].into_iter().collect();
        }
    }
    made
}

/// The class attributes the program assigns, `C.x = v`.
struct Writes<'c> {
    classes: &'c Classes,
    /// The names bound by the functions the walk is inside.
    shadowed: RefCell<Vec<HashSet<String>>>,
    found: RefCell<HashSet<Attr>>,
}

impl Transformer for Writes<'_> {
    fn visit_stmt(&self, s: &mut py::Stmt) {
        for t in targets(s) {
            if let Some(attr) = self.classes.attr_of(t)
                && !self
                    .shadowed
                    .borrow()
                    .iter()
                    .any(|names| names.contains(&self.classes.all[attr.0].name))
            {
                self.found.borrow_mut().insert(attr);
            }
        }
        if let py::Stmt::FunctionDef(f) = s {
            let names = f.parameters.iter().map(|p| p.name().to_string()).collect();
            self.shadowed.borrow_mut().push(names);
            walk_stmt(self, s);
            self.shadowed.borrow_mut().pop();
            return;
        }
        walk_stmt(self, s);
    }

    // No statement is inside an expression.
    fn visit_expr(&self, _: &mut py::Expr) {}
}

impl Classes {
    /// The class attribute `e` names.
    fn attr_of(&self, e: &py::Expr) -> Option<Attr> {
        let py::Expr::Attribute(a) = e else {
            return None;
        };
        let py::Expr::Name(n) = &*a.value else {
            return None;
        };
        let k = *self.index.get(n.id.as_str())?;
        Some((k, a.attr.to_string()))
    }
}

/// Reads a shared attribute through the instance rather than through the
/// instance's class, and notes the names instances are given.
struct ClassReads<'a> {
    classes: &'a Classes,
    shared: &'a HashSet<String>,
    stored: RefCell<HashSet<String>>,
    read: RefCell<Vec<(String, ruff_text_size::TextRange)>>,
}

impl Transformer for ClassReads<'_> {
    fn visit_expr(&self, e: &mut py::Expr) {
        walk_expr(self, e);
        let py::Expr::Attribute(a) = e else { return };
        if !self.shared.contains(a.attr.as_str()) {
            return;
        }
        if a.ctx == py::ExprContext::Store {
            if self.classes.attr_of(e).is_none()
                && let py::Expr::Attribute(a) = e
            {
                self.stored.borrow_mut().insert(a.attr.to_string());
            }
            return;
        }
        if let Some(x) = instance_of_class(&a.value).cloned() {
            self.read.borrow_mut().push((a.attr.to_string(), a.range));
            *a.value = x;
        }
    }
}

/// Follows an assignment to a class attribute with what it means for the
/// classes that share it.
struct Follow<'a> {
    classes: &'a Classes,
    late: &'a HashMap<Attr, usize>,
    flagged: &'a HashSet<Attr>,
}

impl Follow<'_> {
    fn statement(&self, s: py::Stmt, refused: &mut Option<Error>) -> Vec<py::Stmt> {
        let mut source = String::new();
        let mut named = Vec::new();
        for t in targets(&s) {
            let Some((k, name)) = self.classes.attr_of(t) else {
                continue;
            };
            if self.flagged.contains(&(k, name.clone())) {
                let class = self.named(k, &mut named);
                source += &format!("{class}.{name}{OWN} = True\n");
            }
            self.copies(k, &name, 0, &mut source, &mut named);
        }
        if source.is_empty() {
            return vec![s];
        }
        if matches!(s, py::Stmt::For(_) | py::Stmt::With(_)) {
            refused.get_or_insert_with(|| {
                Error::unsupported(
                    "a class attribute a derived class has too, as the target of a `for` or a `with`",
                    &s,
                )
            });
        }
        let after = parse(&source.replace('$', DOLLAR), s.range(), &named);
        std::iter::once(s).chain(after).collect()
    }

    /// `k`'s value of `name` copied to each class that goes by it.
    fn copies(
        &self,
        k: usize,
        name: &str,
        depth: usize,
        source: &mut String,
        named: &mut Vec<String>,
    ) {
        let mut below: Vec<usize> = self
            .late
            .iter()
            .filter(|((_, n), base)| **base == k && n == name)
            .map(|((d, _), _)| *d)
            .collect();
        below.sort();
        for d in below {
            let (to, from) = (self.named(d, named), self.named(k, named));
            let pad = "    ".repeat(depth);
            *source +=
                &format!("{pad}if not {to}.{name}{OWN}:\n{pad}    {to}.{name} = {from}.{name}\n");
            self.copies(d, name, depth + 1, source, named);
        }
    }

    fn named(&self, k: usize, named: &mut Vec<String>) -> String {
        named.push(self.classes.all[k].name.clone());
        placeholder(named.len() - 1)
    }
}
