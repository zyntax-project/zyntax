//! The special methods a class may define, as the rest of the frontend
//! sees them:
//!
//! - a method Python would call and nothing here does is refused by name;
//! - `__init_subclass__` runs as a function of each subclass, called after
//!   its class statement;
//! - `object.__setattr__(o, n, v)`, and `super().__setattr__(n, v)` in a
//!   class whose bases define none, store past the class's `__setattr__`;
//! - `reversed(x)`, in a program with a class that defines
//!   `__reversed__` or is a sequence by its methods, asks `x` for them;
//! - the names of the operator methods that may answer `NotImplemented`
//!   are kept, so only an operator reaching one of them tests for it.

use crate::types::Ty;
use crate::{Error, Result};
use ruff_python_ast as py;
use ruff_python_ast::visitor::transformer::{Transformer, walk_expr, walk_stmt};
use ruff_python_ast::visitor::{self, Visitor};
use ruff_text_size::Ranged;
use rustc_hash::{FxHashMap as HashMap, FxHashSet as HashSet};
use std::cell::{Cell, RefCell};

/// The special methods nothing calls, which a class may not define.
const REFUSED: &[&str] = &[
    "__aenter__",
    "__aexit__",
    "__aiter__",
    "__anext__",
    "__await__",
    "__bytes__",
    "__ceil__",
    "__class_getitem__",
    "__complex__",
    "__del__",
    "__delattr__",
    "__delete__",
    "__divmod__",
    "__floor__",
    "__fspath__",
    "__get__",
    "__getattr__",
    "__getattribute__",
    "__instancecheck__",
    "__missing__",
    "__mro_entries__",
    "__new__",
    "__prepare__",
    "__rdivmod__",
    "__set__",
    "__set_name__",
    "__subclasscheck__",
    "__subclasshook__",
    "__trunc__",
];

fn does_nothing(body: &[py::Stmt]) -> bool {
    body.iter().all(|s| match s {
        py::Stmt::Pass(_) => true,
        py::Stmt::Expr(e) => e.value.is_literal_expr(),
        _ => false,
    })
}

/// A comparison is read for its truth, so a comparison method whose
/// result has more to say than that is refused.
pub(crate) fn answers_truth(def: &py::StmtFunctionDef, ret: Ty) -> Result<()> {
    if !matches!(
        def.name.as_str(),
        "__eq__" | "__ne__" | "__lt__" | "__le__" | "__gt__" | "__ge__"
    ) || !matches!(
        ret,
        Ty::Int
            | Ty::Float
            | Ty::Str
            | Ty::Bytes
            | Ty::List(_)
            | Ty::Tuple(_)
            | Ty::Dict(_)
            | Ty::Set(_)
            | Ty::Class(_)
    ) {
        return Ok(());
    }
    Err(Error::unsupported(
        format!("`{}` returning something other than a bool", def.name),
        &def.name,
    ))
}

/// The call a store past `__setattr__` with a computed name is.
pub(crate) const RAW_SET: &str = "$rawset";

/// The node index of an attribute store past `__setattr__`; no other node
/// has an index.
const RAW_STORE: u32 = 1;

const INIT_SUBCLASS: &str = "__init_subclass__";

thread_local! {
    /// The operator methods some class of the program answers
    /// `NotImplemented` from.
    static DECLINES: RefCell<HashSet<String>> = RefCell::new(HashSet::default());
}

/// Forget what the previous program was.
pub(crate) fn reset() {
    DECLINES.with(|d| d.borrow_mut().clear());
}

/// Whether a method called `name` may answer `NotImplemented`.
pub(crate) fn declines(name: &str) -> bool {
    DECLINES.with(|d| d.borrow().contains(name))
}

/// Whether some method may.
pub(crate) fn any_declines() -> bool {
    DECLINES.with(|d| !d.borrow().is_empty())
}

/// Whether the attribute store `target` goes past `__setattr__`.
pub(crate) fn is_raw_store(target: &py::ExprAttribute) -> bool {
    target.node_index == py::NodeIndex::from(RAW_STORE)
}

/// Mark the attribute store `target`.
fn mark_raw(target: &py::ExprAttribute) {
    target.node_index.set(py::NodeIndex::from(RAW_STORE));
}

/// Keep the names of the methods of `body` whose bodies name
/// `NotImplemented`.
pub(crate) fn note_declines(body: &[py::Stmt]) {
    struct Names(bool);
    impl<'a> Visitor<'a> for Names {
        fn visit_expr(&mut self, e: &'a py::Expr) {
            self.0 |= is_name(e, "NotImplemented");
            visitor::walk_expr(self, e);
        }
    }
    for s in body {
        let py::Stmt::ClassDef(c) = s else { continue };
        for m in &c.body {
            if let py::Stmt::FunctionDef(f) = m
                && is_special(f.name.as_str())
            {
                let mut names = Names(false);
                names.visit_body(&f.body);
                if names.0 {
                    DECLINES.with(|d| d.borrow_mut().insert(f.name.to_string()));
                }
            }
        }
    }
}

/// Rewrite the classes of `body`; see the module.
pub(crate) fn rewrite(
    body: &mut Vec<py::Stmt>,
    origins: &mut Vec<Option<String>>,
    own: impl Fn(Option<&str>) -> bool,
) -> Result<()> {
    let mut classes = HashSet::default();
    for (s, origin) in body.iter().zip(origins.iter()) {
        if own(origin.as_deref()) {
            // Every use of a class is bound to one definition.
            let once = match s {
                py::Stmt::ClassDef(c) if !classes.insert((origin, c.name.as_str())) => {
                    Err(Error::unsupported(
                        format!("a second class named `{}` in one module", c.name),
                        &c.name,
                    ))
                }
                _ => Ok(()),
            };
            once.and_then(|()| refuse(s)).map_err(|e| match origin {
                Some(m) => e.in_module(m),
                None => e,
            })?;
        }
    }
    reverses(body, origins);
    raw_stores(body);
    init_subclass(body, origins)
}

fn is_name(e: &py::Expr, name: &str) -> bool {
    matches!(e, py::Expr::Name(n) if n.id.as_str() == name)
}

fn is_special(name: &str) -> bool {
    name.len() > 4 && name.starts_with("__") && name.ends_with("__")
}

/// The error of a class, at any depth of `s`, defining a method of
/// [`REFUSED`].
fn refuse(s: &py::Stmt) -> Result<()> {
    struct Find(Option<Error>);
    impl<'a> Visitor<'a> for Find {
        fn visit_stmt(&mut self, s: &'a py::Stmt) {
            if self.0.is_some() {
                return;
            }
            if let py::Stmt::ClassDef(c) = s {
                for m in &c.body {
                    let name = match m {
                        py::Stmt::FunctionDef(f) => f.name.as_str(),
                        py::Stmt::Assign(a) => match a.targets.as_slice() {
                            [py::Expr::Name(n)] => n.id.as_str(),
                            _ => continue,
                        },
                        _ => continue,
                    };
                    // A finalizer that does nothing is one never called.
                    if name == "__del__"
                        && matches!(m, py::Stmt::FunctionDef(f) if does_nothing(&f.body))
                    {
                        continue;
                    }
                    if REFUSED.contains(&name) {
                        self.0 = Some(Error::unsupported(
                            format!("`{name}` of a class, which nothing would call,"),
                            m,
                        ));
                        return;
                    }
                }
            }
            visitor::walk_stmt(self, s);
        }
    }
    let mut find = Find(None);
    find.visit_stmt(s);
    match find.0 {
        Some(e) => Err(e),
        None => Ok(()),
    }
}

/// The names of the bases of `c`.
fn bases(c: &py::StmtClassDef) -> impl Iterator<Item = &str> {
    c.arguments
        .iter()
        .flat_map(|a| a.args.iter())
        .filter_map(|b| match b {
            py::Expr::Name(n) => Some(n.id.as_str()),
            _ => None,
        })
}

fn defines(c: &py::StmtClassDef, name: &str) -> bool {
    c.body
        .iter()
        .any(|m| matches!(m, py::Stmt::FunctionDef(f) if f.name.as_str() == name))
}

/// The nearest class above `class` in `body` that defines `name`.
fn above<'a>(body: &'a [py::Stmt], class: &str, name: &str) -> Option<&'a py::StmtClassDef> {
    let find = |class: &str| {
        body.iter().find_map(|s| match s {
            py::Stmt::ClassDef(c) if c.name.as_str() == class => Some(c),
            _ => None,
        })
    };
    let mut at = find(class)?;
    // A class names itself among its bases only in a program that fails.
    for _ in 0..body.len() {
        at = bases(at).find_map(find)?;
        if defines(at, name) {
            return Some(at);
        }
    }
    None
}

/// `super().name(...)`.
fn super_call<'a>(e: &'a py::Expr, name: &str) -> Option<&'a py::ExprCall> {
    let py::Expr::Call(call) = e else { return None };
    let py::Expr::Attribute(a) = &*call.func else {
        return None;
    };
    let py::Expr::Call(parent) = &*a.value else {
        return None;
    };
    (a.attr.as_str() == name && is_name(&parent.func, "super")).then_some(call)
}

/// Make the stores past `__setattr__` stores of their own.
fn raw_stores(body: &mut [py::Stmt]) {
    struct Raw {
        /// The receiver of the method being walked, when `super()` there
        /// reaches no `__setattr__` of the program.
        receiver: RefCell<Option<String>>,
    }
    impl Raw {
        /// The receiver, name and value of a store past `__setattr__`.
        fn parts(&self, e: &py::Expr) -> Option<[py::Expr; 3]> {
            if let Some(call) = super_call(e, "__setattr__") {
                let receiver = self.receiver.borrow().clone()?;
                let [name, value] = &*call.arguments.args else {
                    return None;
                };
                let this = py::Expr::Name(py::ExprName {
                    node_index: Default::default(),
                    range: call.range(),
                    id: py::name::Name::new(receiver),
                    ctx: py::ExprContext::Load,
                });
                return Some([this, name.clone(), value.clone()]);
            }
            let py::Expr::Call(call) = e else { return None };
            let py::Expr::Attribute(a) = &*call.func else {
                return None;
            };
            let [this, name, value] = &*call.arguments.args else {
                return None;
            };
            (a.attr.as_str() == "__setattr__" && is_name(&a.value, "object"))
                .then(|| [this.clone(), name.clone(), value.clone()])
        }
    }
    impl Transformer for Raw {
        fn visit_stmt(&self, s: &mut py::Stmt) {
            if let py::Stmt::Expr(e) = s
                && let Some([this, py::Expr::StringLiteral(name), value]) = self.parts(&e.value)
            {
                let target = py::ExprAttribute {
                    node_index: Default::default(),
                    range: e.range,
                    value: Box::new(this),
                    attr: py::Identifier::new(name.value.to_str(), name.range),
                    ctx: py::ExprContext::Store,
                };
                mark_raw(&target);
                *s = py::Stmt::Assign(py::StmtAssign {
                    node_index: Default::default(),
                    range: e.range,
                    targets: vec![py::Expr::Attribute(target)],
                    value: Box::new(value),
                });
            }
            walk_stmt(self, s);
        }
        fn visit_expr(&self, e: &mut py::Expr) {
            if let Some(args) = self.parts(e)
                && let py::Expr::Call(call) = e
            {
                *call.func = py::Expr::Name(py::ExprName {
                    node_index: Default::default(),
                    range: call.func.range(),
                    id: py::name::Name::new(RAW_SET),
                    ctx: py::ExprContext::Load,
                });
                call.arguments.args = Box::new(args);
            }
            walk_expr(self, e);
        }
    }
    let rooted: Vec<bool> = body
        .iter()
        .map(|s| match s {
            py::Stmt::ClassDef(c) => above(body, c.name.as_str(), "__setattr__").is_none(),
            _ => false,
        })
        .collect();
    let raw = Raw {
        receiver: RefCell::new(None),
    };
    for (s, rooted) in body.iter_mut().zip(rooted) {
        let py::Stmt::ClassDef(c) = s else {
            raw.visit_stmt(s);
            continue;
        };
        for m in &mut c.body {
            let receiver = match m {
                py::Stmt::FunctionDef(f) if rooted => f
                    .parameters
                    .posonlyargs
                    .first()
                    .or(f.parameters.args.first())
                    .map(|p| p.parameter.name.to_string()),
                _ => None,
            };
            raw.receiver.replace(receiver);
            raw.visit_stmt(m);
        }
        raw.receiver.replace(None);
    }
}

/// Mark every store on `this` in `body` as one past `__setattr__`.
pub(crate) fn mark_stores(body: &mut [py::Stmt], this: &str) {
    struct Mark<'a>(&'a str);
    impl<'a> Visitor<'a> for Mark<'_> {
        fn visit_expr(&mut self, e: &'a py::Expr) {
            if let py::Expr::Attribute(a) = e
                && matches!(a.ctx, py::ExprContext::Store)
                && is_name(&a.value, self.0)
            {
                mark_raw(a);
            }
            visitor::walk_expr(self, e);
        }
    }
    Mark(this).visit_body(body);
}

const REVERSED: &str = "reversed$asked";

/// The items of `x` from the last. It ends at the first, whatever
/// `__getitem__` does past the end.
const FROM_END_SOURCE: &str = "\
def __from_end(x: Any):
    at = len(x) - 1
    while at >= 0:
        yield x[at]
        at -= 1
";

/// Where a class has a `__reversed__`, or a length and items by position,
/// make `reversed(x)` a call of a function that asks `x` for them.
fn reverses(body: &mut Vec<py::Stmt>, origins: &mut Vec<Option<String>>) {
    struct Calls(Cell<bool>);
    impl Transformer for Calls {
        fn visit_expr(&self, e: &mut py::Expr) {
            walk_expr(self, e);
            if let py::Expr::Call(c) = e
                && c.arguments.args.len() == 1
                && c.arguments.keywords.is_empty()
                && !is_builtin_sequence(&c.arguments.args[0])
                && let py::Expr::Name(n) = &mut *c.func
                && n.id.as_str() == "reversed"
            {
                n.id = py::name::Name::new(REVERSED);
                self.0.set(true);
            }
        }
    }
    let has = |c: &py::StmtClassDef, method: &str| {
        defines(c, method) || above(body, c.name.as_str(), method).is_some()
    };
    let mut asks = false;
    let mut sequences = Vec::new();
    let mut fill = HashMap::default();
    for s in body.iter() {
        let py::Stmt::ClassDef(c) = s else { continue };
        asks |= defines(c, "__reversed__");
        if has(c, "__getitem__") && has(c, "__len__") {
            let stands = format!("__class{}", sequences.len());
            fill.insert(stands.clone(), class_name(c.name.as_str()));
            sequences.push(stands);
        }
    }
    if !asks && sequences.is_empty() {
        return;
    }
    let calls = Calls(Cell::new(false));
    for s in body.iter_mut() {
        calls.visit_stmt(s);
    }
    if !calls.0.get() {
        return;
    }
    let mut source = "def reverse(x: Any):\n".to_string();
    if asks {
        source += "    if hasattr(x, '__reversed__'):\n        return x.__reversed__()\n";
    }
    if !sequences.is_empty() {
        source += &format!(
            "    if isinstance(x, ({},)):\n        return __from_end(x)\n",
            sequences.join(", ")
        );
    }
    source += "    return reversed(x)\n";
    if !sequences.is_empty() {
        source += FROM_END_SOURCE;
    }
    let fill = crate::dataclass::Fill(fill);
    let parsed = ruff_python_parser::parse_module(&source).expect("the source parses");
    for mut s in parsed.into_syntax().body {
        fill.visit_stmt(&mut s);
        if let py::Stmt::FunctionDef(f) = &mut s
            && f.name.as_str() == "reverse"
        {
            f.name = py::Identifier::new(REVERSED, f.name.range);
        }
        body.push(s);
        origins.push(None);
    }
}

fn class_name(id: &str) -> py::Expr {
    py::Expr::Name(py::ExprName {
        node_index: Default::default(),
        range: Default::default(),
        id: py::name::Name::new(id),
        ctx: py::ExprContext::Load,
    })
}

/// Whether `e` is written as a sequence of a builtin type.
fn is_builtin_sequence(e: &py::Expr) -> bool {
    match e {
        py::Expr::List(_)
        | py::Expr::Tuple(_)
        | py::Expr::ListComp(_)
        | py::Expr::StringLiteral(_)
        | py::Expr::Dict(_) => true,
        py::Expr::Call(c) => matches!(&*c.func, py::Expr::Name(n)
            if matches!(n.id.as_str(), "range" | "sorted" | "list" | "tuple" | "str")),
        _ => false,
    }
}

/// `cls` as the class a method is run for.
struct ClassFor<'a> {
    cls: &'a str,
    class: &'a str,
}

impl Transformer for ClassFor<'_> {
    fn visit_expr(&self, e: &mut py::Expr) {
        if let py::Expr::Name(n) = e
            && n.id.as_str() == self.cls
        {
            n.id = py::name::Name::new(self.class);
            return;
        }
        walk_expr(self, e);
    }
}

/// The function each `__init_subclass__` is for each class it runs for,
/// and a call of the nearest one after that class.
fn init_subclass(body: &mut Vec<py::Stmt>, origins: &mut Vec<Option<String>>) -> Result<()> {
    if !body
        .iter()
        .any(|s| matches!(s, py::Stmt::ClassDef(c) if defines(c, INIT_SUBCLASS)))
    {
        return Ok(());
    }
    // What to add after each class, by its place.
    let mut added: HashMap<usize, Vec<py::Stmt>> = HashMap::default();
    for (at, s) in body.iter().enumerate() {
        let py::Stmt::ClassDef(c) = s else { continue };
        let class = c.name.as_str();
        let made = |owner: &str| format!("{class}${INIT_SUBCLASS}${owner}");
        let mut next = above(body, class, INIT_SUBCLASS);
        let Some(nearest) = next else { continue };
        let first = made(nearest.name.as_str());
        let mut out = Vec::new();
        while let Some(owner) = next {
            next = above(body, owner.name.as_str(), INIT_SUBCLASS);
            let f = owner
                .body
                .iter()
                .find_map(|m| match m {
                    py::Stmt::FunctionDef(f) if f.name.as_str() == INIT_SUBCLASS => Some(f),
                    _ => None,
                })
                .expect("the class defines it");
            let mut f = f.clone();
            f.decorator_list.clear();
            f.name = py::Identifier::new(made(owner.name.as_str()), f.name.range);
            let parameters = &mut f.parameters;
            let cls = if parameters.posonlyargs.is_empty() {
                if parameters.args.is_empty() {
                    return Err(Error::unsupported(
                        "an `__init_subclass__` without its class parameter",
                        &f,
                    ));
                }
                parameters.args.remove(0)
            } else {
                parameters.posonlyargs.remove(0)
            };
            let then = Parent(next.map(|c| made(c.name.as_str())));
            for s in &mut f.body {
                then.visit_stmt(s);
            }
            let class = ClassFor {
                cls: cls.parameter.name.as_str(),
                class,
            };
            for s in &mut f.body {
                class.visit_stmt(s);
            }
            out.push(py::Stmt::FunctionDef(f));
        }
        let range = c.name.range;
        let keywords: Vec<py::Keyword> = c
            .arguments
            .iter()
            .flat_map(|a| a.keywords.iter())
            .filter(|k| k.arg.as_ref().is_none_or(|a| a.as_str() != "metaclass"))
            .cloned()
            .collect();
        out.push(py::Stmt::Expr(py::StmtExpr {
            node_index: Default::default(),
            range,
            value: Box::new(py::Expr::Call(py::ExprCall {
                node_index: Default::default(),
                range_start: range.start(),
                func: Box::new(py::Expr::Name(py::ExprName {
                    node_index: Default::default(),
                    range,
                    id: py::name::Name::new(first),
                    ctx: py::ExprContext::Load,
                })),
                arguments: py::Arguments {
                    node_index: Default::default(),
                    range,
                    args: Default::default(),
                    keywords: keywords.into(),
                },
            })),
        }));
        added.insert(at, out);
    }
    let mut kept = Vec::with_capacity(body.len());
    let mut kept_origins = Vec::with_capacity(body.len());
    for (at, (mut s, origin)) in std::mem::take(body)
        .into_iter()
        .zip(origins.drain(..))
        .enumerate()
    {
        let after = added.remove(&at).unwrap_or_default();
        if let py::Stmt::ClassDef(c) = &mut s {
            let range = c.name.range;
            if !after.is_empty()
                && let Some(args) = &mut c.arguments
            {
                args.keywords = args
                    .keywords
                    .iter()
                    .filter(|k| k.arg.as_ref().is_some_and(|a| a.as_str() == "metaclass"))
                    .cloned()
                    .collect();
            }
            c.body.retain(
                |m| !matches!(m, py::Stmt::FunctionDef(f) if f.name.as_str() == INIT_SUBCLASS),
            );
            if c.body.is_empty() {
                c.body.push(py::Stmt::Pass(py::StmtPass {
                    node_index: Default::default(),
                    range,
                }));
            }
        }
        kept.push(s);
        kept_origins.push(origin.clone());
        for s in after {
            kept.push(s);
            kept_origins.push(origin.clone());
        }
    }
    *body = kept;
    *origins = kept_origins;
    Ok(())
}

/// `super().__init_subclass__(...)` as a call of the function above, or
/// nothing where only `object` is.
struct Parent(Option<String>);

impl Transformer for Parent {
    fn visit_stmt(&self, s: &mut py::Stmt) {
        if let py::Stmt::Expr(e) = s
            && super_call(&e.value, INIT_SUBCLASS).is_some()
        {
            if let (Some(name), py::Expr::Call(call)) = (&self.0, &mut *e.value) {
                *call.func = py::Expr::Name(py::ExprName {
                    node_index: Default::default(),
                    range: call.func.range(),
                    id: py::name::Name::new(name),
                    ctx: py::ExprContext::Load,
                });
            } else {
                *s = py::Stmt::Pass(py::StmtPass {
                    node_index: Default::default(),
                    range: e.range,
                });
            }
            return;
        }
        walk_stmt(self, s);
    }
}
