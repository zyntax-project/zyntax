//! `*args` as one tuple parameter. A function that takes `*rest` gets a
//! positional parameter `rest` after its others, and each call the
//! frontend can resolve to it packs the surplus arguments into a tuple
//! for that parameter. The program is rewritten to say so before
//! inference, so the rest of the frontend sees ordinary parameters.
//!
//! A call is resolved by name: a function, a class (its `__init__`),
//! `Class.method`, `super().method`, or a method name every definition
//! of which agrees. A function that takes `*args` and is used as a value
//! is refused, because a call through the value cannot be packed.

use crate::dataclass::Fill;
use crate::{Error, Result};
use ruff_python_ast as py;
use ruff_python_ast::visitor::transformer::{Transformer, walk_expr, walk_stmt};
use ruff_python_ast::visitor::{Visitor, walk_expr as read_expr, walk_stmt as read_stmt};
use ruff_text_size::{Ranged, TextRange};
use rustc_hash::{FxHashMap as HashMap, FxHashSet as HashSet};
use std::cell::RefCell;

/// Method names of the builtin types: a call to one of these cannot be
/// told from a call to a method of the same name that takes `*args`.
pub(crate) const BUILTIN_METHODS: &[&str] = &[
    "add",
    "append",
    "clear",
    "close",
    "copy",
    "count",
    "difference",
    "discard",
    "endswith",
    "extend",
    "find",
    "flush",
    "format",
    "get",
    "index",
    "insert",
    "intersection",
    "items",
    "join",
    "keys",
    "lower",
    "pop",
    "read",
    "readline",
    "readlines",
    "remove",
    "replace",
    "reverse",
    "setdefault",
    "sort",
    "split",
    "startswith",
    "strip",
    "union",
    "update",
    "upper",
    "values",
    "write",
];

/// A function that takes `*rest`, or `**kw` used as a dict.
#[derive(Clone, PartialEq, Debug)]
struct Variadic {
    /// The positional parameters before `*rest`.
    positional: usize,
    /// How many of them a call through an instance, or through the
    /// class, does not give: the receiver.
    via_instance: usize,
    via_class: usize,
    /// The parameter the surplus positional arguments go to, as a tuple.
    rest: Option<String>,
    /// The parameter the surplus keywords go to, as a dict.
    kw: Option<String>,
    /// The names a call may give by keyword, each with its default.
    named: Vec<(String, Option<py::Expr>)>,
}

#[derive(Default)]
struct ClassEntry {
    bases: Vec<String>,
    /// Each method of the class body, with its `*args` if it has one.
    methods: HashMap<String, Option<Variadic>>,
}

/// What the program defines, by name.
#[derive(Default)]
struct Tables {
    functions: HashMap<String, Vec<Option<Variadic>>>,
    classes: HashMap<String, ClassEntry>,
    methods: HashMap<String, Vec<Option<Variadic>>>,
}

impl Tables {
    /// The method `name` of `class` or of the first base that has one.
    fn lookup(&self, class: &str, name: &str, depth: usize) -> Option<Option<Variadic>> {
        let entry = self.classes.get(class)?;
        if let Some(m) = entry.methods.get(name) {
            return Some(m.clone());
        }
        if depth > 16 {
            return None;
        }
        entry
            .bases
            .iter()
            .find_map(|b| self.lookup(b, name, depth + 1))
    }
}

/// The `*args` and the dict-valued `**kwargs` of `f`, when it has them.
fn variadic(
    f: &py::StmtFunctionDef,
    method: bool,
    dicts: &HashSet<String>,
) -> Result<Option<Variadic>> {
    let rest = f.parameters.vararg.as_ref().map(|r| r.name.to_string());
    let kw = f
        .parameters
        .kwarg
        .as_ref()
        .filter(|_| dicts.contains(f.name.as_str()))
        .map(|k| k.name.to_string());
    if rest.is_none() && kw.is_none() {
        return Ok(None);
    }
    let (mut via_instance, mut via_class) = (usize::from(method), 0);
    for d in &f.decorator_list {
        match &d.expression {
            py::Expr::Name(n) if method && n.id.as_str() == "staticmethod" => via_instance = 0,
            py::Expr::Name(n) if method && n.id.as_str() == "classmethod" => via_class = 1,
            other => {
                return Err(Error::unsupported(
                    "a decorated function that takes *args or a dict of **kwargs",
                    other,
                ));
            }
        }
    }
    let named = f
        .parameters
        .posonlyargs
        .iter()
        .chain(f.parameters.args.iter())
        .chain(f.parameters.kwonlyargs.iter())
        .map(|p| (p.parameter.name.to_string(), p.default.as_deref().cloned()))
        .collect();
    Ok(Some(Variadic {
        positional: f.parameters.posonlyargs.len() + f.parameters.args.len(),
        via_instance,
        via_class,
        rest,
        kw,
        named,
    }))
}

/// The names of the functions whose `**kwargs` is a dict: those that
/// read it as one, and those that pass it on to one.
fn dict_kwargs(body: &[py::Stmt]) -> HashSet<String> {
    /// The keywords every function is given, by the name it is called by.
    struct Given<'a>(HashMap<&'a str, HashSet<&'a str>>);
    impl<'a> Visitor<'a> for Given<'a> {
        fn visit_expr(&mut self, e: &'a py::Expr) {
            if let py::Expr::Call(c) = e
                && !c.arguments.keywords.is_empty()
                && let Some(name) = match &*c.func {
                    py::Expr::Name(n) => Some(n.id.as_str()),
                    py::Expr::Attribute(a) => Some(a.attr.as_str()),
                    _ => None,
                }
            {
                let names = c.arguments.keywords.iter().filter_map(|k| k.arg.as_ref());
                let given = self.0.entry(name).or_default();
                given.extend(names.map(|k| k.as_str()));
            }
            read_expr(self, e);
        }
    }
    /// The functions with `**kwargs`, each with the class it is in.
    struct Takers<'a>(
        Vec<(&'a py::StmtFunctionDef, Option<&'a str>)>,
        Option<&'a str>,
    );
    impl<'a> Visitor<'a> for Takers<'a> {
        fn visit_stmt(&mut self, s: &'a py::Stmt) {
            let class = self.1;
            match s {
                py::Stmt::FunctionDef(f) => {
                    if f.parameters.kwarg.is_some() {
                        self.0.push((f, class));
                    }
                    self.1 = None;
                }
                py::Stmt::ClassDef(c) => self.1 = Some(c.name.as_str()),
                _ => {}
            }
            read_stmt(self, s);
            self.1 = class;
        }
    }
    let mut takers = Takers(Vec::new(), None);
    for s in body {
        takers.visit_stmt(s);
    }
    if takers.0.is_empty() {
        return HashSet::default();
    }
    // A class takes what its constructor takes.
    let classes: HashSet<&str> = body
        .iter()
        .filter_map(|s| match s {
            py::Stmt::ClassDef(c) => Some(c.name.as_str()),
            _ => None,
        })
        .collect();
    let taker = |name: String| match classes.contains(name.as_str()) {
        true => "__init__".to_string(),
        false => name,
    };
    let mut given = Given(HashMap::default());
    for s in body {
        given.visit_stmt(s);
    }
    // A constructor is called by its class's name, by that of a class
    // derived from it, or as `cls`.
    let derived = |class: &str| -> Vec<&str> {
        let mut all: Vec<&str> = classes.get(class).copied().into_iter().collect();
        for s in body {
            if let py::Stmt::ClassDef(c) = s
                && c.bases().iter().any(|b| {
                    b.as_name_expr()
                        .is_some_and(|b| all.contains(&b.id.as_str()))
                })
            {
                all.push(c.name.as_str());
            }
        }
        all
    };
    let given_to = |f: &py::StmtFunctionDef, class: Option<&str>| -> HashSet<&str> {
        let mut names = vec![f.name.as_str()];
        if f.name.as_str() == "__init__" {
            names.push("cls");
            names.extend(class.map(derived).unwrap_or_default());
        }
        names
            .iter()
            .filter_map(|n| given.0.get(n))
            .flatten()
            .copied()
            .collect()
    };
    let mut uses: Vec<(String, bool, Vec<String>)> = takers
        .0
        .into_iter()
        .filter_map(|(f, class)| {
            let (needs, forwards) = crate::kwargs::kwarg_use(f, &given_to(f, class))?;
            Some((f.name.to_string(), needs, forwards))
        })
        .collect();
    for (_, _, forwards) in &mut uses {
        for f in forwards.iter_mut() {
            *f = taker(std::mem::take(f));
        }
    }
    let bound: HashSet<String> = body
        .iter()
        .filter_map(|s| match s {
            py::Stmt::FunctionDef(f) => crate::callables::bound_by(f.name.as_str()),
            _ => None,
        })
        .map(taker)
        .collect();
    let takers: HashSet<&str> = uses.iter().map(|(n, _, _)| n.as_str()).collect();
    // What a value or a function without `**kwargs` is passed is a dict,
    // and so is what a binder passes on.
    let mut dicts: HashSet<String> = uses
        .iter()
        .filter(|(n, needs, forwards)| {
            *needs || bound.contains(n) || forwards.iter().any(|f| !takers.contains(f.as_str()))
        })
        .map(|(n, _, _)| n.clone())
        .collect();
    loop {
        let before = dicts.len();
        for (name, _, forwards) in &uses {
            if forwards.iter().any(|f| dicts.contains(f)) {
                dicts.insert(name.clone());
            }
            if dicts.contains(name) {
                dicts.extend(forwards.iter().cloned());
            }
        }
        if dicts.len() == before {
            return dicts;
        }
    }
}

/// Rewrite every function of `body` that takes `*args`, and the calls
/// to it.
pub(crate) fn rewrite(body: &mut [py::Stmt]) -> Result<()> {
    let dicts = dict_kwargs(body);
    let mut collect = Collect {
        tables: Tables::default(),
        dicts: &dicts,
        error: None,
    };
    for s in body.iter() {
        collect.visit_stmt(s);
    }
    if let Some(e) = collect.error {
        return Err(e);
    }
    let tables = collect.tables;
    let any = |defs: &HashMap<String, Vec<Option<Variadic>>>| {
        defs.iter()
            .filter(|(_, d)| d.iter().any(Option::is_some))
            .map(|(n, _)| n.clone())
            .collect::<HashSet<String>>()
    };
    let functions = any(&tables.functions);
    let methods = any(&tables.methods);
    // A method whose arguments a packed one binds may be a value.
    let refused: HashSet<String> = methods
        .iter()
        .filter(|m| {
            !tables
                .methods
                .contains_key(&crate::callables::packed_method(m))
        })
        .cloned()
        .collect();
    if functions.is_empty() && methods.is_empty() {
        return Ok(());
    }
    let mut values = Values {
        functions: &functions,
        methods: &refused,
        shadowed: Vec::new(),
        error: None,
    };
    for s in body.iter() {
        values.visit_stmt(s);
    }
    if let Some(e) = values.error {
        return Err(e);
    }
    let rewriter = Rewriter {
        tables: &tables,
        dicts: &dicts,
        classes: RefCell::new(Vec::new()),
        error: RefCell::new(None),
    };
    for s in body.iter_mut() {
        rewriter.visit_stmt(s);
    }
    match rewriter.error.into_inner() {
        Some(e) => Err(e),
        None => Ok(()),
    }
}

/// Finds the functions, classes and methods the program defines.
struct Collect<'d> {
    tables: Tables,
    dicts: &'d HashSet<String>,
    error: Option<Error>,
}

impl Collect<'_> {
    fn note(&mut self, f: &py::StmtFunctionDef, method: bool) -> Option<Variadic> {
        match variadic(f, method, self.dicts) {
            Ok(v) => v,
            Err(e) => {
                self.error.get_or_insert(e);
                None
            }
        }
    }
}

impl<'a> Visitor<'a> for Collect<'_> {
    fn visit_stmt(&mut self, s: &'a py::Stmt) {
        match s {
            py::Stmt::FunctionDef(f) => {
                let v = self.note(f, false);
                self.tables
                    .functions
                    .entry(f.name.to_string())
                    .or_default()
                    .push(v);
                read_stmt(self, s);
            }
            py::Stmt::ClassDef(c) => {
                let mut entry = ClassEntry::default();
                if let Some(args) = &c.arguments {
                    for b in &args.args {
                        if let py::Expr::Name(n) = b {
                            entry.bases.push(n.id.to_string());
                        }
                    }
                }
                for m in &c.body {
                    match m {
                        py::Stmt::FunctionDef(f) => {
                            let v = self.note(f, true);
                            entry.methods.insert(f.name.to_string(), v.clone());
                            if v.is_some() && crate::callables::is_static(f) {
                                // The function a read of it as a value names.
                                self.tables
                                    .functions
                                    .entry(format!("{}${}", c.name, f.name))
                                    .or_default()
                                    .push(v.clone());
                            }
                            self.tables
                                .methods
                                .entry(f.name.to_string())
                                .or_default()
                                .push(v);
                            for inner in &f.body {
                                self.visit_stmt(inner);
                            }
                        }
                        other => self.visit_stmt(other),
                    }
                }
                self.tables.classes.insert(c.name.to_string(), entry);
            }
            _ => read_stmt(self, s),
        }
    }
}

/// Refuses a function that takes `*args` named anywhere but as the
/// function of a call. A name a function binds itself, as a parameter
/// or by assignment, is not the module's.
struct Values<'t> {
    functions: &'t HashSet<String>,
    methods: &'t HashSet<String>,
    /// The names bound by the functions the walk is inside.
    shadowed: Vec<HashSet<String>>,
    error: Option<Error>,
}

impl Values<'_> {
    fn is_shadowed(&self, name: &str) -> bool {
        self.shadowed.iter().any(|s| s.contains(name))
    }
}

impl<'a> Visitor<'a> for Values<'_> {
    fn visit_stmt(&mut self, s: &'a py::Stmt) {
        if let py::Stmt::FunctionDef(f) = s {
            let mut names: HashSet<String> = f
                .parameters
                .iter_non_variadic_params()
                .map(|p| p.parameter.name.to_string())
                .collect();
            names.extend(f.parameters.vararg.iter().map(|v| v.name.to_string()));
            names.extend(f.parameters.kwarg.iter().map(|k| k.name.to_string()));
            names.extend(crate::scope::Scope::of_function(f).bound);
            self.shadowed.push(names);
            read_stmt(self, s);
            self.shadowed.pop();
            return;
        }
        read_stmt(self, s);
    }

    fn visit_expr(&mut self, e: &'a py::Expr) {
        match e {
            py::Expr::Call(c) => {
                match &*c.func {
                    py::Expr::Name(_) => {}
                    // `chain.from_iterable(x)` calls the module's function
                    // of that name.
                    py::Expr::Attribute(a) if is_chain_from_iterable(a) => {}
                    py::Expr::Attribute(a) => self.visit_expr(&a.value),
                    other => self.visit_expr(other),
                }
                for a in &c.arguments.args {
                    self.visit_expr(a);
                }
                for k in &c.arguments.keywords {
                    self.visit_expr(&k.value);
                }
            }
            py::Expr::Name(n)
                if n.ctx == py::ExprContext::Load
                    && self.functions.contains(n.id.as_str())
                    && !self.is_shadowed(n.id.as_str()) =>
            {
                self.error.get_or_insert(Error::unsupported(
                    "a function that takes *args or a dict of **kwargs used as a value",
                    e,
                ));
            }
            py::Expr::Attribute(a)
                if a.ctx == py::ExprContext::Load && self.methods.contains(a.attr.as_str()) =>
            {
                self.error.get_or_insert(Error::unsupported(
                    "a method that takes *args or a dict of **kwargs used as a value",
                    e,
                ));
            }
            _ => read_expr(self, e),
        }
    }
}

/// Replaces each `*rest` parameter and packs the arguments of the calls
/// to its function.
struct Rewriter<'t> {
    tables: &'t Tables,
    dicts: &'t HashSet<String>,
    /// The classes the walk is inside, innermost last.
    classes: RefCell<Vec<String>>,
    error: RefCell<Option<Error>>,
}

impl Rewriter<'_> {
    fn fail(&self, what: impl Into<String>, at: &impl Ranged) {
        self.error
            .borrow_mut()
            .get_or_insert_with(|| Error::unsupported(what.into(), at));
    }

    /// The `*args` all of `defs` share, when any has one.
    fn agree(&self, defs: &[Option<Variadic>], what: &str, at: &impl Ranged) -> Option<Variadic> {
        let first = defs.iter().flatten().next()?;
        if defs.iter().all(|d| d.as_ref() == Some(first)) {
            return Some(first.clone());
        }
        self.fail(
            format!("`{what}` defined with *args in one place and differently in another"),
            at,
        );
        None
    }

    /// What a call to `func` takes `*args` of, and how many positional
    /// arguments the call gives before them.
    fn resolve(&self, func: &py::Expr, at: &impl Ranged) -> Option<(Variadic, usize)> {
        let tables = self.tables;
        match func {
            py::Expr::Name(n) => {
                let id = n.id.as_str();
                if let Some(defs) = tables.functions.get(id) {
                    let v = self.agree(defs, id, at)?;
                    let fixed = v.positional;
                    return Some((v, fixed));
                }
                let v = tables.lookup(id, "__init__", 0)??;
                let fixed = v.positional - v.via_instance;
                Some((v, fixed))
            }
            py::Expr::Attribute(a) => {
                let attr = a.attr.as_str();
                match &*a.value {
                    py::Expr::Name(c) if tables.classes.contains_key(c.id.as_str()) => {
                        let v = tables.lookup(c.id.as_str(), attr, 0)??;
                        let fixed = v.positional - v.via_class;
                        Some((v, fixed))
                    }
                    py::Expr::Call(s) if is_super(s) => {
                        // `super(C, self)` names the class itself.
                        let class = match s.arguments.args.first() {
                            Some(py::Expr::Name(n)) => n.id.to_string(),
                            _ => self.classes.borrow().last().cloned()?,
                        };
                        let v = tables
                            .classes
                            .get(&class)?
                            .bases
                            .iter()
                            .find_map(|b| tables.lookup(b, attr, 0))??;
                        let fixed = v.positional - v.via_instance;
                        Some((v, fixed))
                    }
                    _ => {
                        let v = self.agree(tables.methods.get(attr)?, attr, at)?;
                        if BUILTIN_METHODS.contains(&attr) {
                            self.fail(
                                format!(
                                    "a method named `{attr}` that takes *args: builtin types have one of that name"
                                ),
                                at,
                            );
                            return None;
                        }
                        let fixed = v.positional - v.via_instance;
                        Some((v, fixed))
                    }
                }
            }
            _ => None,
        }
    }

    /// The call `f(a, *xs)` with `xs` a name or attribute path and `fixed`
    /// parameters before the tuple: `args` becomes `a, xs[0], ...` and
    /// the tuple is what follows.
    fn spread(&self, args: &mut Vec<py::Expr>, at: usize, fixed: usize) -> Option<py::Expr> {
        if at + 1 != args.len() {
            return None;
        }
        let Some(py::Expr::Starred(star)) = args.pop() else {
            return None;
        };
        let seq = *star.value;
        if !crate::sugar::is_pure_path(&seq) {
            return None;
        }
        let need = fixed - at;
        for i in 0..need {
            args.push(substitute(&format!("__vs[{i}]"), &seq));
        }
        Some(substitute(&format!("tuple(__vs[{need}:])"), &seq))
    }

    /// Replace the `*rest` parameter of `f` with a positional one, and a
    /// `**kw` that is read as a dict with a keyword-only one.
    fn parameter(&self, f: &mut py::StmtFunctionDef, method: bool) {
        let Some(v) = variadic(f, method, self.dicts).ok().flatten() else {
            return;
        };
        if v.rest.is_some()
            && let Some(rest) = f.parameters.vararg.take()
        {
            let range = rest.range;
            let ordered = f
                .parameters
                .posonlyargs
                .iter()
                .chain(f.parameters.args.iter())
                .any(|p| p.default.is_some());
            // `raise E` constructs with no arguments at all.
            let ordered = ordered || f.name.as_str() == "__init__";
            let default = ordered.then(|| {
                Box::new(py::Expr::Tuple(py::ExprTuple {
                    node_index: Default::default(),
                    range,
                    elts: Vec::new(),
                    ctx: py::ExprContext::Load,
                    parenthesized: true,
                }))
            });
            f.parameters.args.push(py::ParameterWithDefault {
                range,
                node_index: Default::default(),
                parameter: py::Parameter {
                    // An annotation is one argument's, not the tuple's.
                    annotation: rest
                        .annotation
                        .clone()
                        .filter(|a| crate::types::is_dynamic_annotation(a)),
                    ..*rest
                },
                default,
            });
        }
        if v.kw.is_some()
            && let Some(kw) = f.parameters.kwarg.take()
        {
            // Its values are of any kind: the dict is the dynamic one.
            let dynamic = py::Expr::Name(py::ExprName {
                node_index: Default::default(),
                range: kw.range,
                id: py::name::Name::new("dict"),
                ctx: py::ExprContext::Load,
            });
            f.parameters.kwonlyargs.push(py::ParameterWithDefault {
                range: kw.range,
                node_index: Default::default(),
                parameter: py::Parameter {
                    annotation: Some(Box::new(dynamic)),
                    ..*kw
                },
                default: None,
            });
        }
    }
}

/// `chain.from_iterable` of the bundled `itertools`, as the linked
/// program names it.
pub(crate) fn is_chain_from_iterable(a: &py::ExprAttribute) -> bool {
    a.attr.as_str() == "from_iterable"
        && matches!(&*a.value, py::Expr::Name(n) if n.id.as_str() == "itertools$chain")
}

fn is_super(c: &py::ExprCall) -> bool {
    matches!(&*c.func, py::Expr::Name(n) if n.id.as_str() == "super")
        && matches!(&*c.arguments.args, [] | [py::Expr::Name(_), _])
}

/// The expression `source` with `__vs` replaced by `value`.
fn substitute(source: &str, value: &py::Expr) -> py::Expr {
    let mut e = *ruff_python_parser::parse_expression(source)
        .expect("a spread argument parses")
        .into_syntax()
        .body;
    let mut fill = HashMap::default();
    fill.insert("__vs".to_string(), value.clone());
    Fill(fill).visit_expr(&mut e);
    e
}

/// The tuple of the surplus arguments of a call.
fn pack(extras: Vec<py::Expr>, range: TextRange) -> py::Expr {
    if !extras.iter().any(|e| matches!(e, py::Expr::Starred(_))) {
        return py::Expr::Tuple(py::ExprTuple {
            node_index: Default::default(),
            range,
            elts: extras,
            ctx: py::ExprContext::Load,
            parenthesized: true,
        });
    }
    crate::spreads::display_of(crate::spreads::Wrap::Tuple, extras, range)
}

impl Transformer for Rewriter<'_> {
    fn visit_stmt(&self, s: &mut py::Stmt) {
        match s {
            py::Stmt::ClassDef(c) => {
                for m in c.body.iter_mut() {
                    if let py::Stmt::FunctionDef(f) = m {
                        self.parameter(f, true);
                    }
                }
                self.classes.borrow_mut().push(c.name.to_string());
                walk_stmt(self, s);
                self.classes.borrow_mut().pop();
            }
            py::Stmt::FunctionDef(f) => {
                self.parameter(f, false);
                walk_stmt(self, s);
            }
            _ => walk_stmt(self, s),
        }
    }

    fn visit_expr(&self, e: &mut py::Expr) {
        walk_expr(self, e);
        let py::Expr::Call(c) = e else {
            return;
        };
        let range = c.range();
        if let py::Expr::Attribute(a) = &*c.func
            && is_chain_from_iterable(a)
        {
            *c.func = py::Expr::Name(py::ExprName {
                node_index: Default::default(),
                range,
                id: py::name::Name::new("itertools$chain_from_iterable"),
                ctx: py::ExprContext::Load,
            });
            return;
        }
        let Some((v, fixed)) = self.resolve(&c.func, &range) else {
            return;
        };
        // `f(*[1, 2])` is `f(1, 2)`.
        let mut flat: Vec<py::Expr> = Vec::new();
        for a in std::mem::take(&mut c.arguments.args).into_vec() {
            match a {
                py::Expr::Starred(star)
                    if matches!(&*star.value, py::Expr::List(l)
                        if !l.elts.iter().any(|x| matches!(x, py::Expr::Starred(_))))
                        || matches!(&*star.value, py::Expr::Tuple(t)
                        if !t.elts.iter().any(|x| matches!(x, py::Expr::Starred(_)))) =>
                {
                    match *star.value {
                        py::Expr::List(l) => flat.extend(l.elts),
                        py::Expr::Tuple(t) => flat.extend(t.elts),
                        _ => unreachable!("matched a display"),
                    }
                }
                other => flat.push(other),
            }
        }
        c.arguments.args = flat.into_boxed_slice();
        // The parameters left for keywords to give.
        let given = v.positional - fixed + c.arguments.args.len().min(fixed);
        let starred = c.arguments.args.iter().any(|a| a.is_starred_expr());
        let left = if starred { &[] } else { &v.named[given..] };
        let mut named_rest = None;
        if let Some(rest) = &v.rest {
            let mut args = std::mem::take(&mut c.arguments.args).into_vec();
            let packed = match args
                .iter()
                .position(|a| matches!(a, py::Expr::Starred(_)))
                .filter(|at| *at < fixed)
            {
                // `f(*xs)` gives the parameters before the tuple from the
                // front of `xs` and the tuple from the rest.
                Some(at) => match self.spread(&mut args, at, fixed) {
                    Some(rest) => rest,
                    None => {
                        c.arguments.args = args.into_boxed_slice();
                        self.fail(
                            "a `*` argument of a function that takes *args, unless it is a name and the last argument",
                            &range,
                        );
                        return;
                    }
                },
                None => {
                    let extras = args.split_off(fixed.min(args.len()));
                    pack(extras, range)
                }
            };
            if args.len() < fixed {
                // The parameters before the tuple are given by keyword.
                named_rest = Some(py::Keyword {
                    range,
                    node_index: Default::default(),
                    arg: Some(py::Identifier::new(rest.as_str(), range)),
                    value: packed,
                });
            } else {
                args.push(packed);
            }
            c.arguments.args = args.into_boxed_slice();
        }
        if let Some(kw) = &v.kw {
            self.keywords(c, &v, left, kw, range);
        }
        // Last, so it is not taken for a keyword the program wrote.
        if let Some(packed) = named_rest {
            c.arguments.keywords.push(packed);
        }
    }
}

impl Rewriter<'_> {
    /// The keywords of a call to a function whose `**kw` is a dict: the
    /// ones that name a parameter stay, the rest are the dict.
    /// What a spread holds of the parameters `left` is taken out of it.
    fn keywords(
        &self,
        c: &mut py::ExprCall,
        v: &Variadic,
        left: &[(String, Option<py::Expr>)],
        kw: &str,
        range: TextRange,
    ) {
        let mut kept: Vec<py::Keyword> = Vec::new();
        let mut items: Vec<py::DictItem> = Vec::new();
        let mut put = |name: String, value: py::Expr, kept: &mut Vec<py::Keyword>| {
            if v.named.iter().any(|(n, _)| *n == name) {
                kept.push(py::Keyword {
                    range,
                    node_index: Default::default(),
                    arg: Some(py::Identifier::new(name.as_str(), range)),
                    value,
                });
            } else {
                items.push(py::DictItem {
                    key: Some(crate::spreads::key(&name, range)),
                    value,
                });
            }
        };
        let mut spread: Vec<py::DictItem> = Vec::new();
        for k in std::mem::take(&mut c.arguments.keywords) {
            match k.arg {
                Some(arg) => put(arg.to_string(), k.value, &mut kept),
                None => match k.value {
                    // `**{"a": 1}` is the keyword `a=1`.
                    py::Expr::Dict(d)
                        if d.items
                            .iter()
                            .all(|i| matches!(&i.key, Some(py::Expr::StringLiteral(_)))) =>
                    {
                        for item in d.items {
                            let Some(py::Expr::StringLiteral(s)) = item.key else {
                                continue;
                            };
                            put(s.value.to_str().to_string(), item.value, &mut kept);
                        }
                    }
                    other => spread.push(py::DictItem {
                        key: None,
                        value: other,
                    }),
                },
            }
        }
        let left: Vec<_> = left
            .iter()
            .filter(|(n, _)| !kept.iter().any(|k| k.arg.as_deref() == Some(n.as_str())))
            .collect();
        if let [one] = &mut spread[..]
            && !left.is_empty()
            && crate::sugar::is_pure_path(&one.value)
        {
            let quoted: String = left.iter().map(|(n, _)| format!("\"{n}\", ")).collect();
            for (name, default) in left {
                let source = match default {
                    Some(_) => format!("__vs[\"{name}\"] if \"{name}\" in __vs else __default"),
                    None => format!("__vs[\"{name}\"]"),
                };
                let mut value = substitute(&source, &one.value);
                if let Some(default) = default {
                    let fill = [("__default".to_string(), default.clone())];
                    Fill(fill.into_iter().collect()).visit_expr(&mut value);
                }
                kept.push(py::Keyword {
                    range,
                    node_index: Default::default(),
                    arg: Some(py::Identifier::new(name.as_str(), range)),
                    value,
                });
            }
            let rest =
                format!("{{__k: __v for __k, __v in __vs.items() if __k not in ({quoted})}}");
            one.value = substitute(&rest, &one.value);
        }
        items.extend(spread);
        kept.push(py::Keyword {
            range,
            node_index: Default::default(),
            arg: Some(py::Identifier::new(kw, range)),
            value: py::Expr::Dict(py::ExprDict {
                node_index: Default::default(),
                range,
                items,
            }),
        });
        c.arguments.keywords = kept.into_iter().collect();
    }
}
