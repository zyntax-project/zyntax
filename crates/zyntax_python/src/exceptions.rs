//! What Python does around exceptions that is plain Python once written
//! out. `raise e from c` stores the cause in the exception and raises
//! it. A class deriving from an exception keeps the arguments it was made
//! with in `args`, whether or not its `__init__` calls its base's. An
//! `except` clause naming a module constant that is a tuple of classes
//! names the classes.

use ruff_python_ast as py;
use ruff_python_ast::visitor::transformer::{Transformer, walk_stmt};
use ruff_text_size::Ranged;
use rustc_hash::{FxHashMap as HashMap, FxHashSet as HashSet};

pub(crate) fn rewrite(body: &mut Vec<py::Stmt>, origins: &mut Vec<Option<String>>) {
    let raised = exception_classes(body);
    for s in body.iter_mut() {
        if let py::Stmt::ClassDef(c) = s
            && raised.contains(c.name.as_str())
            && c.name.as_str() != "BaseException"
        {
            keep_arguments(c);
        }
    }
    let groups = class_groups(body, &raised);
    if !groups.is_empty() {
        let clauses = Clauses(&groups);
        for s in body.iter_mut() {
            clauses.visit_stmt(s);
        }
    }
    let mut causes = 0;
    crate::walk::expand_module(body, origins, &mut |s| match s {
        py::Stmt::Raise(r) if r.cause.is_some() && r.exc.is_some() => {
            causes += 1;
            with_cause(r, causes, &raised)
        }
        other => vec![other],
    });
}

fn parse(source: &str) -> Vec<py::Stmt> {
    ruff_python_parser::parse_module(source)
        .expect("an exception rewrite parses")
        .into_syntax()
        .body
        .into_iter()
        .collect()
}

/// The classes of `body` that derive from `BaseException`.
fn exception_classes(body: &[py::Stmt]) -> HashSet<String> {
    let mut found: HashSet<String> = HashSet::default();
    found.insert("BaseException".to_string());
    for s in body {
        if let py::Stmt::ClassDef(c) = s
            && let Some(args) = &c.arguments
            && args
                .args
                .iter()
                .any(|b| matches!(b, py::Expr::Name(n) if found.contains(n.id.as_str())))
        {
            found.insert(c.name.to_string());
        }
    }
    found
}

/// Start an `__init__` that does not run its base's with
/// `self.args = (a, b, ...)`.
fn keep_arguments(c: &mut py::StmtClassDef) {
    for m in c.body.iter_mut() {
        let py::Stmt::FunctionDef(f) = m else {
            continue;
        };
        if f.name.as_str() != "__init__" || runs_base_init(&f.body) {
            continue;
        }
        let ps = &f.parameters;
        let mut names = ps.posonlyargs.iter().chain(ps.args.iter());
        let Some(receiver) = names.next() else {
            continue;
        };
        let receiver = receiver.parameter.name.to_string();
        let mut required: Vec<String> = Vec::new();
        let mut defaulted: Vec<(String, py::Expr)> = Vec::new();
        for p in names {
            let name = p.parameter.name.to_string();
            match &p.default {
                Some(d) if ps.vararg.is_none() && is_constant(d) => {
                    defaulted.push((name, (**d).clone()))
                }
                _ => required.push(name),
            }
        }
        if let Some(rest) = &ps.vararg {
            required.push(format!("*{}", rest.name));
        }
        let mut source = format!("{receiver}.args = {}\n", tuple_of(&required));
        // An argument holding its default counts as not given.
        for (name, _) in &defaulted {
            required.push(name.clone());
            source.push_str(&format!(
                "if {name} is not __default_{name}:\n    {receiver}.args = {}\n",
                tuple_of(&required)
            ));
        }
        let mut prologue = parse(&source);
        for ((_, default), check) in defaulted.into_iter().zip(prologue.iter_mut().skip(1)) {
            if let py::Stmt::If(i) = check
                && let py::Expr::Compare(test) = &mut *i.test
            {
                if !matches!(default, py::Expr::NoneLiteral(_)) {
                    test.ops = Box::new([py::CmpOp::NotEq]);
                }
                test.comparators = Box::new([default]);
            }
        }
        let old = std::mem::take(&mut f.body);
        // The docstring stays first.
        let doc = usize::from(matches!(old.first(), Some(py::Stmt::Expr(e))
            if matches!(&*e.value, py::Expr::StringLiteral(_))));
        let mut statements: Vec<py::Stmt> = old.into_iter().collect();
        statements.splice(doc..doc, prologue);
        f.body = statements.into_iter().collect();
    }
}

fn is_constant(e: &py::Expr) -> bool {
    matches!(
        e,
        py::Expr::NoneLiteral(_)
            | py::Expr::BooleanLiteral(_)
            | py::Expr::NumberLiteral(_)
            | py::Expr::StringLiteral(_)
    )
}

fn tuple_of(items: &[String]) -> String {
    match items {
        [] => "()".to_string(),
        [one] => format!("({one},)"),
        many => format!("({})", many.join(", ")),
    }
}

/// Whether a statement of `body` itself is a call of `super().__init__`
/// or of a class's `__init__`, or sets `args`.
fn runs_base_init(body: &[py::Stmt]) -> bool {
    body.iter().any(|s| match s {
        py::Stmt::Expr(e) => matches!(&*e.value, py::Expr::Call(c)
            if matches!(&*c.func, py::Expr::Attribute(a) if a.attr.as_str() == "__init__")),
        py::Stmt::Assign(a) => a
            .targets
            .iter()
            .any(|t| matches!(t, py::Expr::Attribute(a) if a.attr.as_str() == "args")),
        _ => false,
    })
}

/// The module's constants that are tuples of exception classes, each
/// bound once, as the classes they hold.
fn class_groups(body: &[py::Stmt], classes: &HashSet<String>) -> HashMap<String, Vec<py::Expr>> {
    let mut groups: HashMap<String, Vec<py::Expr>> = HashMap::default();
    let mut bound: HashSet<String> = HashSet::default();
    for s in body {
        let py::Stmt::Assign(a) = s else {
            continue;
        };
        for t in &a.targets {
            let py::Expr::Name(n) = t else {
                continue;
            };
            let name = n.id.to_string();
            if !bound.insert(name.clone()) {
                groups.remove(&name);
                continue;
            }
            if let py::Expr::Tuple(t) = &*a.value
                && let Some(members) = flatten(&t.elts, classes, &groups)
            {
                groups.insert(name, members);
            }
        }
    }
    groups
}

/// The classes `elts` name, a constant standing for its own.
fn flatten(
    elts: &[py::Expr],
    classes: &HashSet<String>,
    groups: &HashMap<String, Vec<py::Expr>>,
) -> Option<Vec<py::Expr>> {
    let mut out = Vec::new();
    for e in elts {
        match e {
            py::Expr::Name(n) if classes.contains(n.id.as_str()) => out.push(e.clone()),
            py::Expr::Name(n) => out.extend(groups.get(n.id.as_str())?.iter().cloned()),
            py::Expr::Starred(s) => match &*s.value {
                py::Expr::Name(n) => out.extend(groups.get(n.id.as_str())?.iter().cloned()),
                py::Expr::Tuple(t) => out.extend(flatten(&t.elts, classes, groups)?),
                _ => return None,
            },
            _ => return None,
        }
    }
    Some(out)
}

/// Writes the constants out in every `except` clause.
struct Clauses<'g>(&'g HashMap<String, Vec<py::Expr>>);

impl Transformer for Clauses<'_> {
    fn visit_stmt(&self, s: &mut py::Stmt) {
        if let py::Stmt::Try(t) = s {
            for h in t.handlers.iter_mut() {
                let py::ExceptHandler::ExceptHandler(h) = h;
                let Some(named) = h.type_.as_deref_mut() else {
                    continue;
                };
                let range = named.range();
                let members = match named {
                    py::Expr::Name(n) => match self.0.get(n.id.as_str()) {
                        Some(members) => members.clone(),
                        None => continue,
                    },
                    py::Expr::Tuple(t) => t
                        .elts
                        .iter()
                        .flat_map(|e| {
                            let inner = match e {
                                py::Expr::Starred(s) => &*s.value,
                                e => e,
                            };
                            match inner {
                                py::Expr::Name(n) => match self.0.get(n.id.as_str()) {
                                    Some(members) => members.clone(),
                                    None => vec![e.clone()],
                                },
                                _ => vec![e.clone()],
                            }
                        })
                        .collect(),
                    _ => continue,
                };
                *named = py::Expr::Tuple(py::ExprTuple {
                    node_index: Default::default(),
                    range,
                    elts: members,
                    ctx: py::ExprContext::Load,
                    parenthesized: true,
                });
            }
        }
        walk_stmt(self, s);
    }
}

/// `raise exc from cause`, the exception held by a name of its own while
/// its cause is stored.
fn with_cause(r: py::StmtRaise, n: usize, classes: &HashSet<String>) -> Vec<py::Stmt> {
    let made = |e: Box<py::Expr>| -> Box<py::Expr> {
        match &*e {
            // A class is raised as an instance of it.
            py::Expr::Name(name) if classes.contains(name.id.as_str()) => {
                Box::new(py::Expr::Call(py::ExprCall {
                    node_index: Default::default(),
                    range_start: e.range().start(),
                    func: e,
                    arguments: py::Arguments {
                        node_index: Default::default(),
                        range: r.range,
                        args: Box::new([]),
                        keywords: Default::default(),
                    },
                }))
            }
            _ => e,
        }
    };
    let (Some(exc), Some(cause)) = (r.exc, r.cause) else {
        return Vec::new();
    };
    let mut out = parse(&format!(
        "__raised_{n} = None\n__raised_{n}.__cause__ = None\nraise __raised_{n}\n"
    ));
    for (s, value) in out.iter_mut().zip([made(exc), made(cause)]) {
        if let py::Stmt::Assign(a) = s {
            a.value = value;
            a.range = r.range;
        }
    }
    if let Some(py::Stmt::Raise(last)) = out.last_mut() {
        last.range = r.range;
    }
    out
}
