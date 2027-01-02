//! The builtins that give an iterator: `map`, `filter`, `zip`,
//! `enumerate` and `reversed`. Written where everything they give is read
//! at once (`list(map(f, xs))`, `sorted(zip(a, b))`), they stay as they
//! are, or become the comprehension they spell. Anywhere else the program
//! holds the iterator, which makes each item when it is asked for: the
//! call becomes a generator expression, or a call of a generator function
//! of the prelude's. A `for` loop over `map` or `filter` calls the
//! function in its own body.
//!
//! The views a dict gives (`d.keys()`, `d.values()`, `d.items()`) are
//! lists where they are read at once, and objects that read the dict
//! again each time where the program holds them.

use crate::dataclass::Fill;
use ruff_python_ast as py;
use ruff_python_ast::visitor::transformer::{Transformer, walk_expr, walk_stmt};
use ruff_python_ast::visitor::{self, Visitor};
use ruff_text_size::{Ranged, TextRange};
use rustc_hash::{FxHashMap as HashMap, FxHashSet as HashSet};
use std::cell::{Cell, RefCell};

const LAZY: [&str; 5] = ["map", "filter", "zip", "enumerate", "reversed"];

/// What the step of an iterator of a builtin is wrapped in: the iterator
/// goes on after the step raises, which a generator does not.
pub(crate) const RESUMED: &str = "__resumed__";

thread_local! {
    /// Whether the program has an iterator with such a step.
    static ANY_RESUMED: Cell<bool> = const { Cell::new(false) };
}

pub(crate) fn any_resumed() -> bool {
    ANY_RESUMED.with(Cell::get)
}

/// The step `e` is, when it is one of [`RESUMED`].
pub(crate) fn resumed(e: &py::Expr) -> Option<&py::Expr> {
    match e {
        py::Expr::Call(c) if matches!(&*c.func, py::Expr::Name(n) if n.id.as_str() == RESUMED) => {
            c.arguments.args.first()
        }
        _ => None,
    }
}

/// The generator functions, each under the name a program calls it by.
const SOURCES: [(&str, &str); 9] = [
    (
        "__iter_map",
        "def __iter_map(f, xs):\n    return (__resumed__(f(x)) for x in xs)\n",
    ),
    (
        "__iter_maps",
        "def __iter_maps(f, *its):\n    return (__resumed__(f(*row)) for row in __iter_zip(*its))\n",
    ),
    (
        "__iter_filter",
        "def __iter_filter(f, xs):\n    return (x for x in xs if __resumed__(f(x)))\n",
    ),
    (
        "__iter_reversed",
        "def __iter_reversed(xs):\n    if isinstance(xs, list):\n        return __iter_back(xs)\n    items: list = list(reversed(xs))\n    return (x for x in items)\n",
    ),
    (
        "__iter_back",
        "def __iter_back(xs):\n    at = len(xs) - 1\n    while at >= 0 and at < len(xs):\n        yield xs[at]\n        at -= 1\n",
    ),
    (
        "__iter_zip",
        r#"def __iter_zip(*its):
    sources: list = [__iter_one(it) for it in its]
    while len(sources) > 0:
        row: list = []
        for it in sources:
            item: Any = next(it, __ITER_END)
            if item is __ITER_END:
                return
            row.append(item)
        yield tuple(row)
"#,
    ),
    (
        "__iter_zip_strict",
        r#"def __iter_zip_strict(*its):
    sources: list = [__iter_one(it) for it in its]
    while len(sources) > 0:
        row: list = []
        at = 0
        for it in sources:
            item: Any = next(it, __ITER_END)
            if item is __ITER_END:
                if at > 0:
                    raise ValueError("zip() argument " + str(at + 1) + " is shorter than argument" + (" 1" if at == 1 else "s 1-" + str(at)))
                at = 1
                for other in sources[1:]:
                    if next(other, __ITER_END) is not __ITER_END:
                        raise ValueError("zip() argument " + str(at + 1) + " is longer than argument" + (" 1" if at == 1 else "s 1-" + str(at)))
                    at += 1
                return
            row.append(item)
            at += 1
        yield tuple(row)
"#,
    ),
    (
        "__iter_one",
        "class __IterEnd:\n    pass\n__ITER_END: Any = __IterEnd()\ndef __iter_one(xs):\n    for x in xs:\n        yield x\n",
    ),
    (VIEWS, include_str!("views.py")),
];

/// The source of the views; a view of `d` is made by `__view_keys(d)`.
const VIEWS: &str = "__view";

/// The functions and methods that read an iterable they are given to its
/// end before anything else of the program runs.
const WHOLE_CALLS: [&str; 11] = [
    "list",
    "tuple",
    "set",
    "frozenset",
    "dict",
    "sorted",
    "sum",
    "min",
    "max",
    "bytes",
    "bytearray",
];
const WHOLE_METHODS: [&str; 6] = [
    "join",
    "extend",
    "update",
    "union",
    "writelines",
    "fromkeys",
];

/// Builtins a program cannot see being called.
const SILENT: [&str; 10] = [
    "int", "float", "str", "bool", "len", "ord", "chr", "abs", "repr", "round",
];

pub(crate) fn rewrite(body: &mut Vec<py::Stmt>, origins: &mut Vec<Option<String>>) {
    ANY_RESUMED.with(|r| r.set(false));
    // The names each module binds, by how often and as what.
    let mut names: HashMap<Option<String>, Bindings> = HashMap::default();
    for (s, origin) in body.iter().zip(origins.iter()) {
        if !names.contains_key(origin) {
            names.insert(origin.clone(), Bindings::default());
        }
        if let Some(bindings) = names.get_mut(origin) {
            bindings.visit_stmt(s);
        }
    }
    let made = Cell::new(0);
    let called: RefCell<HashSet<&'static str>> = RefCell::new(HashSet::default());
    let mut out = Vec::with_capacity(body.len());
    let mut kept = Vec::with_capacity(body.len());
    for (s, origin) in std::mem::take(body)
        .into_iter()
        .zip(std::mem::take(origins))
    {
        let bindings = &names[&origin];
        if !bindings.uses_lazy {
            out.push(s);
            kept.push(origin);
            continue;
        }
        let pass = Lazy {
            bindings,
            made: &made,
            called: &called,
            whole: Cell::new(false),
            stepped: Cell::new(false),
        };
        let mut one = vec![s];
        crate::walk::block(&mut one, &mut |s| pass.for_loop(s));
        for s in one.iter_mut() {
            pass.visit_stmt(s);
        }
        kept.extend(std::iter::repeat_n(origin, one.len()));
        out.extend(one);
    }
    let mut called = called.into_inner();
    if ["__iter_map", "__iter_maps", "__iter_filter"]
        .iter()
        .any(|f| called.contains(f))
    {
        ANY_RESUMED.with(|r| r.set(true));
    }
    if called.contains("__iter_maps") {
        called.insert("__iter_zip");
    }
    if called.contains("__iter_reversed") {
        called.insert("__iter_back");
    }
    if called.contains("__iter_zip") || called.contains("__iter_zip_strict") {
        called.insert("__iter_one");
    }
    if !called.is_empty() {
        let at = kept
            .iter()
            .position(|o| o.as_deref() != Some(crate::PRELUDE))
            .unwrap_or(kept.len());
        let source: String = SOURCES
            .iter()
            .rev()
            .filter(|(name, _)| called.contains(name))
            .map(|(_, source)| *source)
            .collect();
        let added = parse(&source);
        kept.splice(
            at..at,
            std::iter::repeat_n(Some(crate::PRELUDE.to_string()), added.len()),
        );
        out.splice(at..at, added);
    }
    *body = out;
    *origins = kept;
}

fn parse(source: &str) -> Vec<py::Stmt> {
    ruff_python_parser::parse_module(source)
        .expect("a lazy rewrite parses")
        .into_syntax()
        .body
        .into_iter()
        .collect()
}

/// What binds each name of a module, in any scope.
#[derive(Default)]
struct Bindings {
    /// How many functions and classes are defined under the name.
    defined: HashMap<String, u32>,
    /// The names anything else binds.
    other: HashSet<String>,
    /// Whether the module calls any builtin that gives an iterator or
    /// takes a view of a dict.
    uses_lazy: bool,
    /// How many times each name is assigned.
    stores: HashMap<String, u32>,
    /// The names read where the value itself is wanted rather than an
    /// item, a length or a reading of it: what may write to a dict.
    escaping: HashSet<String>,
    /// The names whose text, type or operators are used.
    shown: HashSet<String>,
    /// Whether the name about to be read only gives something up.
    reading: bool,
}

/// Whether the prelude's class `name` is a view of a dict.
pub(crate) fn is_view_class(name: &str) -> bool {
    name.strip_prefix("dict_").is_some_and(view_method)
}

fn view_method(name: &str) -> bool {
    matches!(name, "keys" | "values" | "items")
}

impl Bindings {
    /// Whether the name is the builtin throughout the module.
    fn is_builtin(&self, name: &str) -> bool {
        !self.defined.contains_key(name) && !self.other.contains(name)
    }

    /// Whether the name stands for one function or class throughout.
    fn is_fixed(&self, name: &str) -> bool {
        !self.other.contains(name)
            && match self.defined.get(name) {
                Some(count) => *count == 1,
                None => crate::types::is_python_builtin(name),
            }
    }

    /// Whether the name is assigned in one place.
    fn is_single(&self, name: &str) -> bool {
        self.stores.get(name) == Some(&1)
    }

    /// Whether a list of what the view `value` has now reads as the view
    /// does wherever `target` is used: nothing writes to the dict, and
    /// nothing asks the view for more than its items.
    fn is_frozen(&self, target: &py::Expr, value: &py::Expr) -> bool {
        let (py::Expr::Name(t), py::Expr::Call(c)) = (target, value) else {
            return false;
        };
        let py::Expr::Attribute(a) = &*c.func else {
            return false;
        };
        let py::Expr::Name(d) = &*a.value else {
            return false;
        };
        view_method(a.attr.as_str())
            && self.is_single(t.id.as_str())
            && self.is_single(d.id.as_str())
            && !self.escaping.contains(d.id.as_str())
            && !self.shown.contains(t.id.as_str())
    }

    fn read(&mut self, e: &py::Expr) {
        self.reading = matches!(e, py::Expr::Name(_));
        self.visit_expr(e);
        self.reading = false;
    }

    fn show(&mut self, e: &py::Expr) {
        if let py::Expr::Name(n) = e {
            self.shown.insert(n.id.to_string());
        }
    }
}

impl<'a> Visitor<'a> for Bindings {
    fn visit_stmt(&mut self, s: &'a py::Stmt) {
        match s {
            py::Stmt::FunctionDef(f) => *self.defined.entry(f.name.to_string()).or_default() += 1,
            py::Stmt::ClassDef(c) => *self.defined.entry(c.name.to_string()).or_default() += 1,
            py::Stmt::For(l) => {
                self.read(&l.iter);
                self.visit_expr(&l.target);
                for s in l.body.iter().chain(&l.orelse) {
                    self.visit_stmt(s);
                }
                return;
            }
            py::Stmt::AugAssign(a) => self.show(&a.target),
            _ => {}
        }
        visitor::walk_stmt(self, s);
    }
    fn visit_expr(&mut self, e: &'a py::Expr) {
        let reading = std::mem::take(&mut self.reading);
        match e {
            py::Expr::Name(n) if !n.ctx.is_load() => {
                self.other.insert(n.id.to_string());
                *self.stores.entry(n.id.to_string()).or_default() += 1;
            }
            py::Expr::Name(n) => {
                self.uses_lazy |= LAZY.contains(&n.id.as_str());
                if !reading {
                    self.escaping.insert(n.id.to_string());
                }
            }
            py::Expr::Subscript(s) if s.ctx.is_load() => {
                self.read(&s.value);
                self.visit_expr(&s.slice);
            }
            py::Expr::Attribute(a) => {
                self.show(&a.value);
                self.uses_lazy |= view_method(a.attr.as_str());
                if view_method(a.attr.as_str()) || a.attr.as_str() == "get" {
                    self.read(&a.value);
                } else {
                    self.visit_expr(&a.value);
                }
            }
            py::Expr::Compare(c) => {
                self.show(&c.left);
                self.visit_expr(&c.left);
                for (op, e) in c.ops.iter().zip(&c.comparators) {
                    if matches!(op, py::CmpOp::In | py::CmpOp::NotIn) {
                        self.read(e);
                    } else {
                        self.show(e);
                        self.visit_expr(e);
                    }
                }
            }
            py::Expr::BinOp(b) => {
                self.show(&b.left);
                self.show(&b.right);
                visitor::walk_expr(self, e);
            }
            py::Expr::Call(c) => {
                let reads = matches!(&*c.func, py::Expr::Name(n)
                    if matches!(n.id.as_str(), "len" | "list" | "sorted" | "sum" | "min" | "max" | "enumerate"));
                let shows = matches!(&*c.func, py::Expr::Name(n)
                    if matches!(n.id.as_str(), "print" | "str" | "repr" | "type" | "format"
                        | "isinstance" | "next"));
                self.visit_expr(&c.func);
                for a in &c.arguments.args {
                    if shows {
                        self.show(a);
                    }
                    if reads {
                        self.read(a);
                    } else {
                        self.visit_expr(a);
                    }
                }
                for k in &c.arguments.keywords {
                    self.visit_expr(&k.value);
                }
            }
            _ => visitor::walk_expr(self, e),
        }
    }
    fn visit_interpolated_string_element(&mut self, p: &'a py::InterpolatedStringElement) {
        if let py::InterpolatedStringElement::Interpolation(i) = p {
            self.show(&i.expression);
        }
        visitor::walk_interpolated_string_element(self, p);
    }
    fn visit_comprehension(&mut self, c: &'a py::Comprehension) {
        self.read(&c.iter);
        self.visit_expr(&c.target);
        for e in &c.ifs {
            self.visit_expr(e);
        }
    }
    fn visit_parameter(&mut self, p: &'a py::Parameter) {
        *self.stores.entry(p.name.to_string()).or_default() += 1;
        self.other.insert(p.name.to_string());
        visitor::walk_parameter(self, p);
    }
    fn visit_alias(&mut self, a: &'a py::Alias) {
        let name = a.asname.as_ref().unwrap_or(&a.name);
        self.other.insert(name.to_string());
    }
    fn visit_except_handler(&mut self, h: &'a py::ExceptHandler) {
        let py::ExceptHandler::ExceptHandler(inner) = h;
        self.other
            .extend(inner.name.as_ref().map(|n| n.to_string()));
        visitor::walk_except_handler(self, h);
    }
    fn visit_pattern(&mut self, p: &'a py::Pattern) {
        let name = match p {
            py::Pattern::MatchAs(m) => m.name.as_ref(),
            py::Pattern::MatchStar(m) => m.name.as_ref(),
            py::Pattern::MatchMapping(m) => m.rest.as_ref(),
            _ => None,
        };
        self.other.extend(name.map(|n| n.to_string()));
        visitor::walk_pattern(self, p);
    }
}

struct Lazy<'a> {
    bindings: &'a Bindings,
    made: &'a Cell<usize>,
    called: &'a RefCell<HashSet<&'static str>>,
    /// Whether the expression about to be visited is read to its end
    /// where it stands.
    whole: Cell<bool>,
    /// Whether its items are, one by one, before anything else can hold it.
    stepped: Cell<bool>,
}

fn is_starred(e: &py::Expr) -> bool {
    matches!(e, py::Expr::Starred(_))
}

/// Whether a lambda's body can stand in a comprehension over its
/// parameter: nothing in it outlives the call.
fn stands_alone(l: &py::ExprLambda) -> bool {
    struct V(bool);
    impl<'a> Visitor<'a> for V {
        fn visit_expr(&mut self, e: &'a py::Expr) {
            match e {
                py::Expr::Lambda(_)
                | py::Expr::Generator(_)
                | py::Expr::Named(_)
                | py::Expr::Yield(_)
                | py::Expr::YieldFrom(_)
                | py::Expr::Await(_) => self.0 = false,
                _ => visitor::walk_expr(self, e),
            }
        }
    }
    let mut v = V(true);
    v.visit_expr(&l.body);
    v.0
}

fn reads(e: &py::Expr, name: &str) -> bool {
    struct V<'n>(&'n str, bool);
    impl<'a> Visitor<'a> for V<'_> {
        fn visit_expr(&mut self, e: &'a py::Expr) {
            if let py::Expr::Name(n) = e {
                self.1 |= n.id.as_str() == self.0;
            }
            visitor::walk_expr(self, e);
        }
    }
    let mut v = V(name, false);
    v.visit_expr(e);
    v.1
}

impl Lazy<'_> {
    fn fresh(&self) -> usize {
        let n = self.made.get();
        self.made.set(n + 1);
        n
    }

    /// The builtin that gives an iterator `e` calls, with its name.
    fn lazy_call<'e>(&self, e: &'e py::Expr) -> Option<(&'e py::ExprCall, &'static str)> {
        let py::Expr::Call(c) = e else {
            return None;
        };
        let py::Expr::Name(n) = &*c.func else {
            return None;
        };
        let name = LAZY.into_iter().find(|l| *l == n.id.as_str())?;
        self.bindings.is_builtin(name).then_some((c, name))
    }

    /// Whether reading all of `e` ahead of its use cannot be told from
    /// reading it item by item: it has an end, and making its items runs
    /// nothing of the program's.
    fn is_settled(&self, e: &py::Expr) -> bool {
        match e {
            py::Expr::List(_)
            | py::Expr::Tuple(_)
            | py::Expr::ListComp(_)
            | py::Expr::SetComp(_)
            | py::Expr::DictComp(_)
            | py::Expr::Set(_)
            | py::Expr::Dict(_)
            | py::Expr::StringLiteral(_) => true,
            py::Expr::Subscript(s) => matches!(&*s.slice, py::Expr::Slice(_)),
            py::Expr::Call(c) => match &*c.func {
                py::Expr::Attribute(a) => matches!(
                    a.attr.as_str(),
                    "split" | "rsplit" | "splitlines" | "strip" | "keys" | "values" | "items"
                ),
                py::Expr::Name(n) => match n.id.as_str() {
                    "range" | "sorted" | "list" | "tuple" | "set" | "dict" => {
                        self.bindings.is_builtin(n.id.as_str())
                    }
                    "map" if self.bindings.is_builtin("map") => {
                        matches!(&*c.arguments.args, [py::Expr::Name(f), xs]
                            if SILENT.contains(&f.id.as_str())
                                && self.bindings.is_builtin(f.id.as_str())
                                && self.is_settled(xs))
                    }
                    "reversed" => true,
                    _ => false,
                },
                _ => false,
            },
            _ => false,
        }
    }

    /// `template` with its placeholder names filled, standing at `range`.
    fn template(&self, template: &str, fill: Vec<(&str, py::Expr)>, range: TextRange) -> py::Expr {
        let mut made = *ruff_python_parser::parse_expression(template)
            .expect("a lazy rewrite parses")
            .into_syntax()
            .body;
        crate::sugar::Relocate(range).visit_expr(&mut made);
        Fill(
            fill.into_iter()
                .map(|(name, e)| (name.to_string(), e))
                .collect(),
        )
        .visit_expr(&mut made);
        made
    }

    /// `for` over `map` or `filter`: the loop is over what they read, and
    /// the function is called in the body.
    fn for_loop(&self, s: py::Stmt) -> Vec<py::Stmt> {
        let py::Stmt::For(mut l) = s else {
            return vec![s];
        };
        let mut out = Vec::new();
        while !l.is_async
            && let Some((c, name @ ("map" | "filter"))) = self.lazy_call(&l.iter)
            && c.arguments.keywords.is_empty()
            && !c.arguments.args.iter().any(is_starred)
            && match name {
                "map" => (2..=8).contains(&c.arguments.args.len()),
                _ => c.arguments.args.len() == 2,
            }
        {
            let range = l.iter.range();
            let n = self.fresh();
            let mut args = c.arguments.args.clone().into_vec();
            let f = args.remove(0);
            // The function is read once, ahead of what it is called on.
            let fixed = match &f {
                py::Expr::Name(g) => self.bindings.is_fixed(g.id.as_str()),
                py::Expr::NoneLiteral(_) => name == "filter",
                _ => false,
            };
            let held = format!("__loop_fn_{n}");
            let items: Vec<String> = (0..args.len()).map(|k| format!("__loop_{n}_{k}")).collect();
            let call = match (&f, name) {
                (py::Expr::NoneLiteral(_), _) => items[0].clone(),
                _ => format!("__f({})", items.join(", ")),
            };
            let source = match name {
                "map" => format!("for _ in _:\n    _ = {call}\n"),
                _ => format!("for _ in _:\n    if {call}:\n        _ = {}\n", items[0]),
            };
            let f = if fixed {
                f
            } else {
                let mut store = parse(&format!("{held} = _\n"));
                crate::sugar::Relocate(range).visit_stmt(&mut store[0]);
                if let py::Stmt::Assign(a) = &mut store[0] {
                    *a.value = f;
                }
                out.append(&mut store);
                self.template(&held, Vec::new(), range)
            };
            let mut made = parse(&source);
            crate::sugar::Relocate(range).visit_stmt(&mut made[0]);
            Fill([("__f".to_string(), f)].into_iter().collect()).visit_stmt(&mut made[0]);
            let Some(py::Stmt::For(mut inner)) = made.pop() else {
                unreachable!("parsed a for")
            };
            let target = std::mem::replace(&mut *l.target, self.template("_", Vec::new(), range));
            let body = std::mem::take(&mut l.body);
            let mut suite = &mut inner.body;
            if let Some(py::Stmt::If(_)) = suite.first() {
                let Some(py::Stmt::If(i)) = suite.first_mut() else {
                    unreachable!("just seen")
                };
                suite = &mut i.body;
            }
            if let Some(py::Stmt::Assign(a)) = suite.first_mut() {
                a.targets[0] = target;
            }
            suite.extend(body);
            let over = match args.len() {
                1 => args.pop().expect("one iterable"),
                _ => {
                    let mut zip = self.template("zip()", Vec::new(), range);
                    if let py::Expr::Call(z) = &mut zip {
                        z.arguments.args = args.into_boxed_slice();
                    }
                    zip
                }
            };
            let mut target = self.template(
                &match items.len() {
                    1 => items[0].clone(),
                    _ => format!("({})", items.join(", ")),
                },
                Vec::new(),
                range,
            );
            store(&mut target);
            *l.target = target;
            *l.iter = over;
            l.body = inner.body;
        }
        out.push(py::Stmt::For(l));
        out
    }

    /// The comprehension `map(f, ...)` or `filter(f, xs)` spells, in
    /// `open` and `close`, when `f` is one function throughout.
    fn spelled(
        &self,
        c: &py::ExprCall,
        name: &str,
        brackets: (&str, &str),
        range: TextRange,
    ) -> Option<py::Expr> {
        if !c.arguments.keywords.is_empty() || c.arguments.args.iter().any(is_starred) {
            return None;
        }
        let (f, its) = c.arguments.args.split_first()?;
        if its.is_empty() || its.len() > 8 || (name == "filter" && its.len() != 1) {
            return None;
        }
        let n = self.fresh();
        let mut items: Vec<String> = (0..its.len()).map(|k| format!("__item_{n}_{k}")).collect();
        let (call, f) = match f {
            py::Expr::NoneLiteral(_) if name == "filter" => (items[0].clone(), None),
            py::Expr::Name(g) if self.bindings.is_fixed(g.id.as_str()) => {
                (format!("__f({})", items.join(", ")), Some(f.clone()))
            }
            py::Expr::Lambda(l) => {
                let params = l.parameters.as_ref()?;
                if params.vararg.is_some()
                    || params.kwarg.is_some()
                    || !params.kwonlyargs.is_empty()
                    || params
                        .iter_non_variadic_params()
                        .any(|p| p.default.is_some())
                    || params.len() != its.len()
                    || !stands_alone(l)
                {
                    return None;
                }
                items = params
                    .iter_non_variadic_params()
                    .map(|p| p.parameter.name.to_string())
                    .collect();
                if items.iter().any(|p| its.iter().any(|e| reads(e, p))) {
                    return None;
                }
                ("__f".to_string(), Some((*l.body).clone()))
            }
            _ => return None,
        };
        let over = match its.len() {
            1 => "__x0".to_string(),
            k => format!(
                "zip({})",
                (0..k)
                    .map(|i| format!("__x{i}"))
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
        };
        let (open, close) = brackets;
        let call = if open == "(" {
            ANY_RESUMED.with(|r| r.set(true));
            format!("{RESUMED}({call})")
        } else {
            call
        };
        let template = match name {
            "map" => format!("{open}{call} for {} in {over}{close}", items.join(", ")),
            _ => format!("{open}{0} for {0} in {over} if {call}{close}", items[0]),
        };
        let mut fill: Vec<(String, py::Expr)> = its
            .iter()
            .enumerate()
            .map(|(i, e)| (format!("__x{i}"), e.clone()))
            .collect();
        fill.extend(f.map(|f| ("__f".to_string(), f)));
        Some(
            self.template(
                &template,
                fill.iter()
                    .map(|(name, e)| (name.as_str(), e.clone()))
                    .collect(),
                range,
            ),
        )
    }

    /// The iterator the call `c` of the builtin `name` gives, as an
    /// expression.
    fn iterator(&self, c: &py::ExprCall, name: &str) -> Option<py::Expr> {
        let range = c.range();
        let args = &c.arguments.args;
        let starred = args.iter().any(is_starred);
        let call = |function: &'static str, args: Vec<py::Expr>| {
            self.called.borrow_mut().insert(function);
            let mut made = self.template(&format!("{function}()"), Vec::new(), range);
            if let py::Expr::Call(m) = &mut made {
                m.arguments.args = args.into_boxed_slice();
            }
            Some(made)
        };
        match name {
            "map" | "filter" => {
                if let Some(made) = self.spelled(c, name, ("(", ")"), range) {
                    return Some(made);
                }
                if !c.arguments.keywords.is_empty() {
                    return None;
                }
                match (name, args.len()) {
                    ("map", 2) if !starred => call("__iter_map", args.to_vec()),
                    ("map", 2..) => call("__iter_maps", args.to_vec()),
                    ("filter", 2) if !starred => call("__iter_filter", args.to_vec()),
                    _ => None,
                }
            }
            "zip" => {
                let strict = match &*c.arguments.keywords {
                    [] => false,
                    [k] if k.arg.as_ref().is_some_and(|a| a == "strict") => match &k.value {
                        py::Expr::BooleanLiteral(b) => b.value,
                        _ => return None,
                    },
                    _ => return None,
                };
                if strict {
                    return call("__iter_zip_strict", args.to_vec());
                }
                if starred || !(2..=8).contains(&args.len()) {
                    return call("__iter_zip", args.to_vec());
                }
                let n = self.fresh();
                let join = |prefix: &str| {
                    (0..args.len())
                        .map(|k| format!("{prefix}{k}"))
                        .collect::<Vec<_>>()
                        .join(", ")
                };
                ANY_RESUMED.with(|r| r.set(true));
                let items = join(&format!("__item_{n}_"));
                let xs: Vec<String> = (0..args.len()).map(|k| format!("__x{k}")).collect();
                Some(
                    self.template(
                        &format!("({RESUMED}(({items})) for {items} in zip({}))", join("__x")),
                        xs.iter()
                            .map(String::as_str)
                            .zip(args.iter().cloned())
                            .collect(),
                        range,
                    ),
                )
            }
            "enumerate" => {
                let start = match (args.get(1), &*c.arguments.keywords) {
                    (Some(s), []) => Some(s.clone()),
                    (None, [k]) if k.arg.as_ref().is_some_and(|a| a == "start") => {
                        Some(k.value.clone())
                    }
                    (None, []) => None,
                    _ => return None,
                };
                if starred || args.is_empty() || args.len() > 2 {
                    return None;
                }
                let n = self.fresh();
                ANY_RESUMED.with(|r| r.set(true));
                let given = if start.is_some() { "__x, __s" } else { "__x" };
                let mut fill = vec![("__x", args[0].clone())];
                fill.extend(start.map(|s| ("__s", s)));
                Some(self.template(
                    &format!(
                        "({RESUMED}((__at_{n}, __item_{n})) for __at_{n}, __item_{n} in enumerate({given}))"
                    ),
                    fill,
                    range,
                ))
            }
            "reversed" if args.len() == 1 && !starred && c.arguments.keywords.is_empty() => {
                call("__iter_reversed", args.to_vec())
            }
            _ => None,
        }
    }

    /// Makes `e` a view the program holds, if it takes one of a dict.
    fn view(&self, e: &mut py::Expr) -> bool {
        let py::Expr::Call(c) = e else {
            return false;
        };
        let py::Expr::Attribute(a) = &mut *c.func else {
            return false;
        };
        if !view_method(a.attr.as_str()) || !c.arguments.is_empty() {
            return false;
        }
        // A class or a module has functions of its own by these names.
        if matches!(&*a.value, py::Expr::Name(n) if self.bindings.defined.contains_key(n.id.as_str()))
        {
            return false;
        }
        let range = a.range;
        let function = format!("__view_{}(__x)", a.attr);
        self.visit_expr(&mut a.value);
        let made = self.template(&function, vec![("__x", (*a.value).clone())], range);
        self.called.borrow_mut().insert(VIEWS);
        *e = made;
        true
    }

    fn visit_whole(&self, e: &mut py::Expr, whole: bool) {
        self.whole.set(whole);
        self.visit_expr(e);
        self.whole.set(false);
    }

    fn visit_step(&self, e: &mut py::Expr, whole: bool) {
        self.stepped.set(true);
        self.visit_whole(e, whole);
        self.stepped.set(false);
    }

    /// The arguments of a `zip` or `enumerate` whose items are read in
    /// step: each is an iterator, unless nothing can tell.
    fn visit_stepped(&self, c: &mut py::ExprCall) {
        for a in c.arguments.args.iter_mut() {
            let settled = self.is_settled(a);
            self.visit_step(a, settled);
        }
        for k in c.arguments.keywords.iter_mut() {
            self.visit_whole(&mut k.value, false);
        }
    }

    /// What a loop reads an item at a time: `zip` and `enumerate` stay
    /// for the loop to step, and so does the sequence `reversed` needs.
    fn visit_iterated(&self, iter: &mut py::Expr, in_step: bool) {
        match self.lazy_call(iter).map(|(_, name)| name) {
            Some("zip") if in_step => {}
            Some("enumerate") if in_step => {
                if let py::Expr::Call(c) = iter
                    && let Some(first) = c.arguments.args.first_mut()
                    && let Some((z, "zip")) = self.lazy_call(first)
                    && plain_zip(z)
                {
                    if let py::Expr::Call(z) = first {
                        self.visit_stepped(z);
                    }
                    for a in c.arguments.args.iter_mut().skip(1) {
                        self.visit_whole(a, false);
                    }
                    for k in c.arguments.keywords.iter_mut() {
                        self.visit_whole(&mut k.value, false);
                    }
                    return;
                }
            }
            Some("reversed") => {
                self.visit_whole(iter, true);
                return;
            }
            _ => {
                self.visit_step(iter, false);
                return;
            }
        }
        if let py::Expr::Call(c) = iter {
            self.visit_stepped(c);
        }
    }
}

fn plain_zip(c: &py::ExprCall) -> bool {
    c.arguments.keywords.is_empty()
        && (2..=8).contains(&c.arguments.args.len())
        && !c.arguments.args.iter().any(is_starred)
}

/// Whether `target` has a name for each item of the call `iter`, so that
/// the loop binds them without a tuple.
fn binds_each(target: &py::Expr, iter: &py::Expr) -> bool {
    let py::Expr::Tuple(t) = target else {
        return false;
    };
    if t.elts.iter().any(is_starred) {
        return false;
    }
    let py::Expr::Call(c) = iter else {
        return false;
    };
    if c.arguments.args.iter().any(is_starred) {
        return false;
    }
    match &*c.func {
        py::Expr::Name(n) if n.id.as_str() == "enumerate" => {
            t.elts.len() == 2
                && match c.arguments.args.first() {
                    Some(z @ py::Expr::Call(i)) if matches!(&*i.func, py::Expr::Name(n) if n.id.as_str() == "zip") => {
                        binds_each(&t.elts[1], z)
                    }
                    _ => true,
                }
        }
        _ => plain_zip(c) && t.elts.len() == c.arguments.args.len(),
    }
}

/// `e` as a target of an assignment.
fn store(e: &mut py::Expr) {
    match e {
        py::Expr::Name(n) => n.ctx = py::ExprContext::Store,
        py::Expr::Tuple(t) => {
            t.ctx = py::ExprContext::Store;
            t.elts.iter_mut().for_each(store);
        }
        _ => {}
    }
}

impl Transformer for Lazy<'_> {
    fn visit_stmt(&self, s: &mut py::Stmt) {
        self.whole.set(false);
        match s {
            py::Stmt::For(l) => {
                let in_step = !l.is_async && binds_each(&l.target, &l.iter);
                self.visit_iterated(&mut l.iter, in_step);
                self.visit_whole(&mut l.target, false);
                for s in l.body.iter_mut().chain(l.orelse.iter_mut()) {
                    self.visit_stmt(s);
                }
            }
            // Unpacking reads every item.
            py::Stmt::Assign(a)
                if a.targets
                    .iter()
                    .all(|t| matches!(t, py::Expr::Tuple(_) | py::Expr::List(_))) =>
            {
                self.visit_whole(&mut a.value, true);
                for t in a.targets.iter_mut() {
                    self.visit_whole(t, false);
                }
            }
            py::Stmt::Assign(a)
                if a.targets.len() == 1 && self.bindings.is_frozen(&a.targets[0], &a.value) => {}
            py::Stmt::AugAssign(a) => {
                self.visit_whole(&mut a.value, true);
                self.visit_whole(&mut a.target, false);
            }
            _ => walk_stmt(self, s),
        }
    }

    fn visit_expr(&self, e: &mut py::Expr) {
        let whole = self.whole.replace(false);
        let stepped = self.stepped.replace(false);
        if let Some((_, name)) = self.lazy_call(e) {
            let py::Expr::Call(c) = e else {
                unreachable!("matched a call")
            };
            let range = c.range();
            // `strict` is a check the eager reading does not make.
            if whole && (name != "zip" || c.arguments.keywords.is_empty()) {
                if let "map" | "filter" = name
                    && let Some(made) = self.spelled(c, name, ("[", "]"), range)
                {
                    *e = made;
                    walk_comprehension(self, e);
                    return;
                }
                if name == "zip" {
                    self.visit_stepped(c);
                    return;
                }
                for a in c.arguments.args.iter_mut() {
                    self.visit_whole(a, true);
                }
                for k in c.arguments.keywords.iter_mut() {
                    self.visit_whole(&mut k.value, false);
                }
                return;
            }
            if let Some(made) = self.iterator(c, name) {
                *e = made;
                match e {
                    py::Expr::Generator(_) => walk_comprehension(self, e),
                    _ => walk_expr(self, e),
                }
                return;
            }
            walk_expr(self, e);
            return;
        }
        if !whole && !stepped && self.view(e) {
            return;
        }
        match e {
            py::Expr::Call(c) => {
                let steps = matches!(&*c.func, py::Expr::Name(n)
                    if matches!(n.id.as_str(), "len" | "any" | "all" | "iter" | "next")
                        && self.bindings.is_builtin(n.id.as_str()));
                let reads_all = match &*c.func {
                    py::Expr::Name(n) => {
                        let name = n.id.as_str();
                        WHOLE_CALLS.contains(&name)
                            && self.bindings.is_builtin(name)
                            && (!matches!(name, "min" | "max") || c.arguments.args.len() == 1)
                    }
                    py::Expr::Attribute(a) => WHOLE_METHODS.contains(&a.attr.as_str()),
                    _ => false,
                };
                self.visit_expr(&mut c.func);
                for a in c.arguments.args.iter_mut() {
                    self.stepped.set(steps);
                    self.visit_whole(a, reads_all);
                }
                for k in c.arguments.keywords.iter_mut() {
                    self.visit_whole(&mut k.value, false);
                }
            }
            py::Expr::Compare(c) => {
                self.visit_expr(&mut c.left);
                for (op, e) in c.ops.iter().zip(c.comparators.iter_mut()) {
                    self.stepped
                        .set(matches!(op, py::CmpOp::In | py::CmpOp::NotIn));
                    self.visit_expr(e);
                }
            }
            // What is unpacked into a call or a display is read there.
            py::Expr::Starred(s) => self.visit_whole(&mut s.value, true),
            py::Expr::ListComp(_)
            | py::Expr::SetComp(_)
            | py::Expr::DictComp(_)
            | py::Expr::Generator(_) => walk_comprehension(self, e),
            _ => walk_expr(self, e),
        }
    }
}

/// The parts of a comprehension; what its loops read is stepped.
fn walk_comprehension(pass: &Lazy<'_>, e: &mut py::Expr) {
    let parts = |generators: &mut Vec<py::Comprehension>, parts: Vec<&mut py::Expr>| {
        for g in generators.iter_mut() {
            let in_step = binds_each(&g.target, &g.iter);
            pass.visit_iterated(&mut g.iter, in_step);
            for c in g.ifs.iter_mut() {
                pass.visit_whole(c, false);
            }
        }
        for p in parts {
            pass.visit_whole(p, false);
        }
    };
    match e {
        py::Expr::ListComp(c) => parts(&mut c.generators, vec![&mut c.elt]),
        py::Expr::SetComp(c) => parts(&mut c.generators, vec![&mut c.elt]),
        py::Expr::DictComp(c) => {
            let mut both = Vec::new();
            both.extend(c.key.as_deref_mut());
            both.push(&mut c.value);
            parts(&mut c.generators, both);
        }
        py::Expr::Generator(c) => parts(&mut c.generators, vec![&mut c.elt]),
        _ => {}
    }
}
