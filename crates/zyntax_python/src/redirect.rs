//! The parts of host modules that bundled modules supply. Before the
//! program is linked, `os.path.splitext`, `json.loads` and the other names
//! a bundled module defines become that module's, which is imported, and so
//! does the name in `from json import loads`. What the host module has
//! stays the host's: `os.path.join` of two names, `json.dumps` of a value
//! alone.

use ruff_python_ast as py;
use ruff_python_ast::visitor::transformer::{Transformer, walk_expr, walk_stmt};
use rustc_hash::{FxHashMap as HashMap, FxHashSet as HashSet};
use std::cell::RefCell;

/// The module for the text functions of `os.path`.
pub(crate) const OSPATH: &str = "__ospath";
/// The module for `json.loads` and `json.load`.
pub(crate) const JSON: &str = "__json";
/// The module for `int(text, base)`.
pub(crate) const INTBASE: &str = "__intbase";
/// The module for `format` of a template that is not written out.
pub(crate) const TEMPLATES: &str = "__templates";
/// The module for `bytearray`.
pub(crate) const BYTEARRAY: &str = "__bytearray";

/// The modules for what functools, contextlib and operator define that
/// makes functions and context managers.
pub(crate) const FUNCTOOLS: &str = "__functools";
pub(crate) const CONTEXTLIB: &str = "__contextlib";
pub(crate) const OPERATOR: &str = "__operator";
/// The module for the functions of `dataclasses`.
pub(crate) const DATACLASSES: &str = "__dataclasses";

/// The modules for what `math`, `random` and `os` have beside the host's.
pub(crate) const MATH: &str = "__math";
pub(crate) const RANDOM: &str = "__random";
pub(crate) const OS: &str = "__os";

const OSPATH_NAMES: &[&str] = &[
    "isabs",
    "split",
    "splitext",
    "normpath",
    "commonprefix",
    "isfile",
    "isdir",
    "getsize",
    "abspath",
    "relpath",
    "expanduser",
];
const JSON_NAMES: &[&str] = &["loads", "load", "dump", "JSONDecodeError"];

const FUNCTOOLS_NAMES: &[&str] = &["partial", "wraps", "update_wrapper", "cmp_to_key"];
const CACHE_NAMES: &[&str] = &["lru_cache", "cache"];
const CONTEXTLIB_NAMES: &[&str] = &["suppress", "nullcontext", "closing"];
const MANAGER_NAMES: &[&str] = &["contextmanager"];
const DATACLASSES_NAMES: &[&str] = &["asdict", "astuple", "replace", "fields", "is_dataclass"];
const OPERATOR_NAMES: &[&str] = &["itemgetter", "attrgetter"];
const MATH_NAMES: &[&str] = &[
    "perm", "fsum", "dist", "sumprod", "modf", "frexp", "ldexp", "cbrt", "expm1", "log1p", "asinh",
    "acosh", "atanh", "erf", "erfc", "exp2",
];
/// The functions of ints, which a program with big ints has its own of.
const WHOLE_NAMES: &[&str] = &["comb", "lcm", "prod", "isqrt"];
const RANDOM_NAMES: &[&str] = &[
    "Random",
    "shuffle",
    "sample",
    "choices",
    "gauss",
    "normalvariate",
    "lognormvariate",
    "gammavariate",
    "betavariate",
    "paretovariate",
    "weibullvariate",
    "expovariate",
    "triangular",
];
const OS_NAMES: &[&str] = &[
    "environ", "getenv", "name", "sep", "pathsep", "linesep", "curdir", "pardir", "extsep",
    "devnull", "getcwd", "getpid", "chdir", "listdir", "mkdir", "makedirs", "rmdir", "rename",
    "replace", "fspath", "walk",
];

/// The modules the program imports, at any depth.
fn imported(main: &[py::Stmt]) -> HashSet<String> {
    use ruff_python_ast::visitor::{Visitor, walk_stmt};
    struct V(HashSet<String>);
    impl<'a> Visitor<'a> for V {
        fn visit_stmt(&mut self, s: &'a py::Stmt) {
            match s {
                py::Stmt::Import(i) => {
                    self.0.extend(i.names.iter().map(|n| n.name.to_string()));
                }
                py::Stmt::ImportFrom(i) => {
                    self.0.extend(i.module.iter().map(|m| m.to_string()));
                }
                _ => walk_stmt(self, s),
            }
        }
        fn visit_expr(&mut self, _: &'a py::Expr) {}
    }
    let mut v = V(HashSet::default());
    for s in main {
        v.visit_stmt(s);
    }
    v.0
}

/// Whether the program uses one of the decorators `names` other than as
/// the only one of a module function, which `decorators` writes out, or
/// asks a cache what it holds.
fn needs_value(main: &[py::Stmt], names: &[&str]) -> bool {
    use ruff_python_ast::visitor::{Visitor, walk_expr, walk_stmt};
    struct V<'n>(&'n [&'n str], bool);
    let named = |e: &py::Expr, names: &[&str]| {
        let head = match e {
            py::Expr::Call(c) => &*c.func,
            other => other,
        };
        match head {
            py::Expr::Name(n) => names.contains(&n.id.as_str()),
            py::Expr::Attribute(a) => names.contains(&a.attr.as_str()),
            _ => false,
        }
    };
    impl<'a> Visitor<'a> for V<'_> {
        fn visit_stmt(&mut self, s: &'a py::Stmt) {
            walk_stmt(self, s);
        }
        fn visit_expr(&mut self, e: &'a py::Expr) {
            match e {
                py::Expr::Name(n) => self.1 |= self.0.contains(&n.id.as_str()),
                py::Expr::Attribute(a) => {
                    self.1 |= self.0.contains(&a.attr.as_str())
                        || matches!(
                            a.attr.as_str(),
                            "cache_info" | "cache_clear" | "__wrapped__"
                        );
                }
                _ => {}
            }
            walk_expr(self, e);
        }
    }
    let mut v = V(names, false);
    for s in main {
        match s {
            py::Stmt::FunctionDef(f) if matches!(&*f.decorator_list, [d] if named(&d.expression, names)) => {
                for s in &f.body {
                    v.visit_stmt(s);
                }
            }
            _ => v.visit_stmt(s),
        }
    }
    v.1
}

/// The host modules that have names here.
const HOSTS: [&str; 8] = [
    "dataclasses",
    "functools",
    "contextlib",
    "operator",
    "json",
    "math",
    "random",
    "os",
];

/// What of each host module is redirected in the program being rewritten.
struct Redirect {
    /// The module for each redirected name of a host module, and `os.path`.
    names: HashMap<(&'static str, &'static str), &'static str>,
    /// The host module each local name stands for.
    modules: HashMap<String, &'static str>,
    /// Local names for `os.path`.
    paths: HashSet<String>,
    used: RefCell<Vec<&'static str>>,
    /// The program has big ints, whose `int(text, base)` is the module's.
    big_ints: bool,
    /// The local name of `functools.partial`.
    partial: Option<String>,
    /// What a `.format` in the program is not the one of str on, `None`
    /// where the program defines its own.
    not_text: Option<HashSet<String>>,
}

/// The names `body` imports, and `str`, or `None` if it has a `format` of
/// its own.
fn without_format(body: &[py::Stmt]) -> Option<HashSet<String>> {
    use ruff_python_ast::visitor::{Visitor, walk_stmt};
    struct V(HashSet<String>, bool);
    impl<'a> Visitor<'a> for V {
        fn visit_stmt(&mut self, s: &'a py::Stmt) {
            let bound = match s {
                py::Stmt::Import(i) => &i.names,
                py::Stmt::ImportFrom(i) => &i.names,
                py::Stmt::FunctionDef(f) => {
                    self.1 |= f.name.as_str() == "format";
                    return walk_stmt(self, s);
                }
                _ => return walk_stmt(self, s),
            };
            self.0.extend(bound.iter().map(|a| {
                let name = a.asname.as_ref().unwrap_or(&a.name).as_str();
                name.split('.').next().expect("one part").to_string()
            }));
        }
        fn visit_expr(&mut self, _: &'a py::Expr) {}
    }
    let mut v = V(HashSet::default(), false);
    v.0.insert("str".to_string());
    for s in body {
        v.visit_stmt(s);
    }
    (!v.1).then_some(v.0)
}

/// Redirect the calls of `body`, and import the modules that were used.
/// The bundled modules name what they are made of themselves.
pub(crate) fn rewrite(body: &mut Vec<py::Stmt>, big_ints: bool) {
    let mut names: HashMap<(&'static str, &'static str), &'static str> = HashMap::default();
    let mut add = |host: &'static str, ours: &'static str, all: &[&'static str]| {
        for name in all {
            names.insert((host, name), ours);
        }
    };
    add("os.path", OSPATH, OSPATH_NAMES);
    add("os", OS, OS_NAMES);
    add("json", JSON, JSON_NAMES);
    add("dataclasses", DATACLASSES, DATACLASSES_NAMES);
    add("operator", OPERATOR, OPERATOR_NAMES);
    add("math", MATH, MATH_NAMES);
    if !big_ints {
        add("math", MATH, WHOLE_NAMES);
    }
    let imports = imported(body);
    add("random", RANDOM, RANDOM_NAMES);
    // The value `gauss` keeps for its next call goes when a seed is set.
    if imports.contains("random") && needs_value(body, &["gauss"]) {
        add("random", RANDOM, &["seed"]);
    }
    add("functools", FUNCTOOLS, FUNCTOOLS_NAMES);
    if imports.contains("functools") && needs_value(body, CACHE_NAMES) {
        add("functools", FUNCTOOLS, CACHE_NAMES);
    }
    add("contextlib", CONTEXTLIB, CONTEXTLIB_NAMES);
    if imports.contains("contextlib") && needs_value(body, MANAGER_NAMES) {
        add("contextlib", CONTEXTLIB, MANAGER_NAMES);
    }
    let mut rewriter = Redirect {
        not_text: without_format(body),
        names,
        modules: HOSTS.iter().map(|m| (m.to_string(), *m)).collect(),
        paths: HashSet::default(),
        used: RefCell::new(Vec::new()),
        big_ints,
        partial: body.iter().find_map(|s| match s {
            py::Stmt::ImportFrom(i) if i.module.as_deref() == Some("functools") => i
                .names
                .iter()
                .find(|a| a.name.as_str() == "partial")
                .map(|a| a.asname.as_ref().unwrap_or(&a.name).to_string()),
            _ => None,
        }),
    };
    collect_aliases(body, &mut rewriter.modules, &mut rewriter.paths);
    let mut out = Vec::with_capacity(body.len());
    for s in std::mem::take(body) {
        match s {
            py::Stmt::ImportFrom(i) => out.extend(rewriter.import_from(i)),
            other => out.push(other),
        }
    }
    *body = out;
    for s in body.iter_mut() {
        rewriter.visit_stmt(s);
    }
    let mut seen: Vec<&str> = Vec::new();
    for module in rewriter.used.into_inner() {
        if seen.contains(&module) {
            continue;
        }
        seen.push(module);
        let import = ruff_python_parser::parse_module(&format!("import {module}\n"))
            .expect("the import parses")
            .into_syntax()
            .body
            .into_iter()
            .next()
            .expect("one statement");
        body.insert(0, import);
    }
}

/// Add the names `import math as m` binds anywhere in `body`.
/// `os.path` has its own: it is read through `os`, which is then imported.
fn collect_aliases(
    body: &mut [py::Stmt],
    modules: &mut HashMap<String, &'static str>,
    paths: &mut HashSet<String>,
) {
    struct Aliases<'m> {
        modules: RefCell<&'m mut HashMap<String, &'static str>>,
        paths: RefCell<&'m mut HashSet<String>>,
    }
    fn as_os(a: &mut py::Alias) {
        a.name = py::Identifier::new("os", a.range);
        a.asname = None;
    }
    impl Transformer for Aliases<'_> {
        fn visit_stmt(&self, s: &mut py::Stmt) {
            match s {
                py::Stmt::Import(i) => {
                    for a in &mut i.names {
                        let Some(local) = a.asname.as_ref().map(|n| n.to_string()) else {
                            continue;
                        };
                        if a.name.as_str() == "os.path" {
                            self.paths.borrow_mut().insert(local);
                            as_os(a);
                        } else if let Some(host) = HOSTS.iter().find(|m| **m == a.name.as_str()) {
                            self.modules.borrow_mut().insert(local, host);
                        }
                    }
                }
                // `from os import path` is `import os`, and the import of
                // the other names.
                py::Stmt::ImportFrom(i)
                    if i.level == 0
                        && i.module.as_ref().is_some_and(|m| m.as_str() == "os")
                        && i.names.iter().any(|a| a.name.as_str() == "path") =>
                {
                    let (path, rest): (Vec<py::Alias>, Vec<py::Alias>) =
                        i.names.drain(..).partition(|a| a.name.as_str() == "path");
                    let mut os = Vec::new();
                    for mut a in path {
                        let local = a.asname.as_ref().unwrap_or(&a.name).to_string();
                        self.paths.borrow_mut().insert(local);
                        as_os(&mut a);
                        os.push(a);
                    }
                    let import = py::Stmt::Import(py::StmtImport {
                        node_index: Default::default(),
                        range: i.range,
                        names: os,
                        is_lazy: false,
                    });
                    if rest.is_empty() {
                        *s = import;
                    } else {
                        let range = i.range;
                        i.names = rest;
                        *s = both(vec![import, s.clone()], range);
                    }
                }
                _ => walk_stmt(self, s),
            }
        }
        fn visit_expr(&self, _: &mut py::Expr) {}
    }
    let aliases = Aliases {
        modules: RefCell::new(modules),
        paths: RefCell::new(paths),
    };
    for s in body {
        aliases.visit_stmt(s);
    }
}

/// The text `value` written out.
fn text(value: &str, range: ruff_text_size::TextRange) -> py::Expr {
    py::Expr::StringLiteral(py::ExprStringLiteral {
        node_index: Default::default(),
        range,
        value: py::StringLiteralValue::single(py::StringLiteral {
            range,
            node_index: Default::default(),
            value: value.into(),
            flags: py::StringLiteralFlags::empty(),
        }),
    })
}

/// `parts` as one statement.
fn both(parts: Vec<py::Stmt>, range: ruff_text_size::TextRange) -> py::Stmt {
    py::Stmt::If(py::StmtIf {
        node_index: Default::default(),
        range,
        test: Box::new(py::Expr::BooleanLiteral(py::ExprBooleanLiteral {
            node_index: Default::default(),
            range,
            value: true,
        })),
        body: parts.into_iter().collect(),
        elif_else_clauses: Default::default(),
    })
}

impl Redirect {
    /// The module that defines `name` of `host`.
    fn ours(&self, host: &str, name: &str) -> Option<&'static str> {
        self.names
            .iter()
            .find(|((h, n), _)| *h == host && *n == name)
            .map(|(_, ours)| *ours)
    }

    /// `i` as the import of what is the host's and the import of what is
    /// ours.
    fn import_from(&self, i: py::StmtImportFrom) -> Vec<py::Stmt> {
        let host = i.module.as_ref().map(|m| m.as_str().to_string());
        let Some(host) = host.filter(|_| i.level == 0) else {
            return vec![py::Stmt::ImportFrom(i)];
        };
        // The bundled module has all there is of `os.path`, the host's
        // functions too.
        if host == "os.path" {
            let mut bundled = i;
            bundled.module = Some(py::Identifier::new(OSPATH, bundled.range));
            return vec![py::Stmt::ImportFrom(bundled)];
        }
        let (ours, rest): (Vec<py::Alias>, Vec<py::Alias>) = i
            .names
            .iter()
            .cloned()
            .partition(|a| self.ours(&host, a.name.as_str()).is_some());
        let Some(first) = ours.first() else {
            return vec![py::Stmt::ImportFrom(i)];
        };
        let module = self.ours(&host, first.name.as_str()).expect("picked");
        let mut out = Vec::new();
        let mut bundled = i.clone();
        bundled.module = Some(py::Identifier::new(module, i.range));
        bundled.names = ours;
        out.push(py::Stmt::ImportFrom(bundled));
        if !rest.is_empty() {
            let mut kept = i;
            kept.names = rest;
            out.push(py::Stmt::ImportFrom(kept));
        }
        out
    }

    /// Whether `func` is `x.format` of what may be a str that is not
    /// written out. The module for those keeps every attribute of the
    /// program, so what is no str stays away from it.
    fn is_template(&self, func: &py::Expr) -> bool {
        let (py::Expr::Attribute(a), Some(others)) = (func, &self.not_text) else {
            return false;
        };
        a.attr.as_str() == "format"
            && match &*a.value {
                e if e.is_literal_expr() => false,
                py::Expr::Dict(_)
                | py::Expr::List(_)
                | py::Expr::Set(_)
                | py::Expr::Tuple(_)
                | py::Expr::DictComp(_)
                | py::Expr::ListComp(_)
                | py::Expr::SetComp(_)
                | py::Expr::Generator(_)
                | py::Expr::Lambda(_) => false,
                py::Expr::Name(n) => !others.contains(n.id.as_str()),
                _ => true,
            }
    }

    /// The host module `e` names, `os.path` included.
    fn host_of(&self, e: &py::Expr) -> Option<&'static str> {
        match e {
            py::Expr::Name(n) => self.modules.get(n.id.as_str()).copied(),
            py::Expr::Attribute(a) if a.attr.as_str() == "path" => {
                (self.host_of(&a.value)? == "os").then_some("os.path")
            }
            _ => None,
        }
    }

    /// `module.name`, with the module imported.
    fn named(
        &self,
        module: &'static str,
        name: &str,
        range: ruff_text_size::TextRange,
    ) -> py::Expr {
        self.used.borrow_mut().push(module);
        py::Expr::Attribute(py::ExprAttribute {
            node_index: Default::default(),
            range,
            value: Box::new(py::Expr::Name(py::ExprName {
                node_index: Default::default(),
                range,
                id: py::name::Name::new(module),
                ctx: py::ExprContext::Load,
            })),
            attr: py::Identifier::new(name, range),
            ctx: py::ExprContext::Load,
        })
    }

    /// Whether `e` is `functools.partial`.
    fn is_partial(&self, e: &py::Expr) -> bool {
        match e {
            py::Expr::Name(n) => self.partial.as_deref() == Some(n.id.as_str()),
            py::Expr::Attribute(a) => {
                a.attr.as_str() == "partial" && self.host_of(&a.value) == Some("functools")
            }
            _ => false,
        }
    }

    /// The module a call of the host's `name` with these arguments is of,
    /// where the host's own takes fewer forms.
    fn by_arguments(&self, host: &str, name: &str, args: &py::Arguments) -> Option<&'static str> {
        let plain = args.keywords.is_empty();
        let starred = args.args.iter().any(|a| matches!(a, py::Expr::Starred(_)));
        let pair = args.args.len() == 2 && !starred;
        match (host, name) {
            ("os.path", "join") if plain && !pair => Some(OSPATH),
            ("json", "dumps") if !plain => Some(JSON),
            ("math", "gcd") if plain && !pair && !self.big_ints => Some(MATH),
            ("math", "hypot") if plain && !pair => Some(MATH),
            _ => None,
        }
    }
}

impl Transformer for Redirect {
    fn visit_stmt(&self, s: &mut py::Stmt) {
        walk_stmt(self, s);
        // An import inside another statement stays one statement.
        if let py::Stmt::ImportFrom(i) = s {
            let range = i.range;
            let mut parts = self.import_from(i.clone());
            *s = match parts.len() {
                1 => parts.remove(0),
                _ => both(parts, range),
            };
        }
    }

    fn visit_expr(&self, e: &mut py::Expr) {
        if let py::Expr::Call(c) = e
            && self.is_partial(&c.func)
            && let Some(lambda) = crate::builtin_calls::partial(c)
        {
            *e = lambda;
        }
        walk_expr(self, e);
        match e {
            py::Expr::Name(n)
                if n.ctx == py::ExprContext::Load && self.paths.contains(n.id.as_str()) =>
            {
                let range = n.range;
                n.id = py::name::Name::new("os");
                let os = Box::new(e.clone());
                *e = py::Expr::Attribute(py::ExprAttribute {
                    node_index: Default::default(),
                    range,
                    value: os,
                    attr: py::Identifier::new("path", range),
                    ctx: py::ExprContext::Load,
                });
            }
            // `bytearray` is the module's class.
            py::Expr::Name(n) if n.id.as_str() == "bytearray" && n.ctx == py::ExprContext::Load => {
                *e = self.named(BYTEARRAY, "bytearray", n.range);
            }
            // What these modules define is a value as often as it is called.
            py::Expr::Attribute(a) if a.ctx == py::ExprContext::Load => {
                if let Some(host) = self.host_of(&a.value)
                    && let Some(ours) = self.ours(host, a.attr.as_str())
                {
                    let name = a.attr.to_string();
                    *e = self.named(ours, &name, a.range);
                }
            }
            // `template.format(...)`, unless it is read where it stands.
            py::Expr::Call(c) if self.is_template(&c.func) => {
                let py::Expr::Attribute(a) = &mut *c.func else {
                    unreachable!("a template's method");
                };
                let range = a.range;
                let template = (*a.value).clone();
                *c.func = self.named(TEMPLATES, "fill", range);
                let args = std::mem::take(&mut c.arguments.args);
                let named = std::mem::take(&mut c.arguments.keywords);
                c.arguments.args = Box::new([
                    template,
                    py::Expr::List(py::ExprList {
                        node_index: Default::default(),
                        range,
                        elts: args.into_vec(),
                        ctx: py::ExprContext::Load,
                    }),
                    py::Expr::Dict(py::ExprDict {
                        node_index: Default::default(),
                        range,
                        items: named
                            .into_iter()
                            .map(|k| py::DictItem {
                                key: k.arg.map(|n| text(n.as_str(), range)),
                                value: k.value,
                            })
                            .collect(),
                    }),
                ]);
            }
            // `int(text, base)`.
            py::Expr::Call(c)
                if !self.big_ints
                    && matches!(&*c.func, py::Expr::Name(n) if n.id.as_str() == "int") =>
            {
                crate::builtin_calls::by_position("int", c);
                if c.arguments.args.len() == 2 && c.arguments.keywords.is_empty() {
                    *c.func = self.named(INTBASE, "of_base", c.arguments.range);
                }
            }
            py::Expr::Call(c) => {
                if let py::Expr::Attribute(a) = &*c.func
                    && let Some(host) = self.host_of(&a.value)
                    && let Some(ours) = self.by_arguments(host, a.attr.as_str(), &c.arguments)
                {
                    let (name, range) = (a.attr.to_string(), a.range);
                    *c.func = self.named(ours, &name, range);
                }
            }
            _ => {}
        }
    }
}
