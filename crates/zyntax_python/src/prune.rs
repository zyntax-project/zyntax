//! The part of the bundled libraries a program reaches. A library module
//! defines functions, classes and constants, so a definition nothing
//! reaches is dropped before typing, and a program pays for what it uses.
//!
//! Reachability is by name. A function or class is reached when kept
//! code reads its name. A method of a reached class is reached when kept
//! code reads an attribute of its name, or the frontend calls it without
//! the program naming it.

use ruff_python_ast as py;
use ruff_python_ast::visitor::{Visitor, walk_expr};
use rustc_hash::{FxHashMap as HashMap, FxHashSet as HashSet};

/// Methods the lowering calls by name, besides the dunders.
const PROTOCOL: [&str; 2] = ["items", "keys"];

/// Names through which a program reaches what it does not name.
const REFLECTS: [&str; 9] = [
    "eval",
    "exec",
    "globals",
    "vars",
    "locals",
    "dir",
    "attrgetter",
    "methodcaller",
    "__dict__",
];

/// The builtins reading an attribute by its text. A call naming it as a
/// literal reaches that attribute alone; any other use reaches any.
const BY_TEXT: [&str; 4] = ["getattr", "hasattr", "setattr", "delattr"];

/// Drop from `body` every function, class and method of a module in
/// `library` that the rest of `body` does not reach. `origins` names the
/// module each statement came from. `own` says whether a module is the
/// program's, whose reflection keeps the whole of every library.
pub(crate) fn libraries(
    body: &mut Vec<py::Stmt>,
    origins: &mut Vec<Option<String>>,
    library: &HashSet<String>,
    own: impl Fn(Option<&str>) -> bool,
) {
    if library.is_empty()
        || body
            .iter()
            .zip(origins.iter())
            .any(|(s, origin)| own(origin.as_deref()) && reflects(s))
    {
        return;
    }
    let in_library = |origin: &Option<String>| origin.as_ref().is_some_and(|m| library.contains(m));
    let Reached {
        definitions,
        attributes,
    } = reached(body, origins, &in_library);
    let mut kept = Vec::with_capacity(body.len());
    let mut kept_origins = Vec::with_capacity(origins.len());
    for (at, (mut s, origin)) in std::mem::take(body)
        .into_iter()
        .zip(std::mem::take(origins))
        .enumerate()
    {
        if in_library(&origin) {
            match &mut s {
                py::Stmt::FunctionDef(_) | py::Stmt::ClassDef(_) if !definitions.contains(&at) => {
                    continue;
                }
                py::Stmt::ClassDef(c) => drop_methods(c, &attributes),
                _ => {}
            }
        }
        kept.push(s);
        kept_origins.push(origin);
    }
    *body = kept;
    *origins = kept_origins;
}

/// Drop the methods of `c` that `attributes` does not reach.
fn drop_methods(c: &mut py::StmtClassDef, attributes: &HashSet<String>) {
    let range = c.range;
    let mut kept: Vec<py::Stmt> = std::mem::take(&mut c.body)
        .into_iter()
        .filter(|m| match m {
            py::Stmt::FunctionDef(f) => wanted(f.name.as_str(), attributes),
            _ => true,
        })
        .collect();
    if kept.is_empty() {
        kept.push(py::Stmt::Pass(py::StmtPass {
            node_index: Default::default(),
            range,
        }));
    }
    c.body = kept.into_iter().collect();
}

/// What kept code reaches of the libraries.
struct Reached {
    /// The library definitions, by statement index.
    definitions: HashSet<usize>,
    /// Every attribute name kept code reads.
    attributes: HashSet<String>,
}

/// Read every statement that is not a library definition, then each
/// definition and method that reading reaches.
fn reached(
    body: &[py::Stmt],
    origins: &[Option<String>],
    in_library: &impl Fn(&Option<String>) -> bool,
) -> Reached {
    let mut reach = Reach::default();
    for (at, (s, origin)) in body.iter().zip(origins).enumerate() {
        let name = match s {
            py::Stmt::FunctionDef(f) => Some(f.name.as_str()),
            py::Stmt::ClassDef(c) => Some(c.name.as_str()),
            _ => None,
        };
        match name.filter(|_| in_library(origin)) {
            Some(name) => reach.definitions.entry(name).or_default().push(at),
            None => reach.queue.push(s),
        }
    }
    let mut definitions: HashSet<usize> = HashSet::default();
    loop {
        while let Some(s) = reach.queue.pop() {
            reach.visit_stmt(s);
        }
        let Some(at) = reach.found.pop() else {
            break;
        };
        if definitions.insert(at) {
            match &body[at] {
                py::Stmt::ClassDef(c) => reach.class(c),
                s => reach.queue.push(s),
            }
        }
    }
    Reached {
        definitions,
        attributes: reach.attributes,
    }
}

/// The special methods only the module `copy` calls.
const COPIES: [&str; 2] = ["__copy__", "__deepcopy__"];

/// A property's accessors are reached by the property's name.
fn attribute_of(method: &str) -> &str {
    method
        .strip_suffix("$get")
        .or_else(|| method.strip_suffix("$set"))
        .unwrap_or(method)
}

fn wanted(method: &str, attributes: &HashSet<String>) -> bool {
    let name = attribute_of(method);
    (name.starts_with("__") && name.ends_with("__") && !COPIES.contains(&name))
        || PROTOCOL.contains(&name)
        || attributes.contains(name)
}

#[derive(Default)]
struct Reach<'a> {
    /// Each library definition's statements, by name.
    definitions: HashMap<&'a str, Vec<usize>>,
    /// Statements reached and not yet read.
    queue: Vec<&'a py::Stmt>,
    /// Definitions named and not yet entered.
    found: Vec<usize>,
    /// Every attribute name kept code reads.
    attributes: HashSet<String>,
    /// Methods of reached classes waiting for their name to be read.
    waiting: HashMap<&'a str, Vec<&'a py::Stmt>>,
}

impl<'a> Reach<'a> {
    fn attribute(&mut self, name: &str) {
        if !self.attributes.contains(name) {
            self.attributes.insert(name.to_string());
            if let Some(methods) = self.waiting.remove(name) {
                self.queue.extend(methods);
            }
        }
    }

    fn class(&mut self, c: &'a py::StmtClassDef) {
        for d in &c.decorator_list {
            self.visit_decorator(d);
        }
        if let Some(arguments) = &c.arguments {
            self.visit_arguments(arguments);
        }
        for member in &c.body {
            match member {
                py::Stmt::FunctionDef(f) => {
                    if wanted(f.name.as_str(), &self.attributes) {
                        self.queue.push(member);
                    } else {
                        self.waiting
                            .entry(attribute_of(f.name.as_str()))
                            .or_default()
                            .push(member);
                    }
                }
                other => {
                    // A class body names its own methods bare, as in an
                    // alias of one.
                    for name in names(other) {
                        self.attribute(&name);
                    }
                    self.queue.push(other);
                }
            }
        }
    }
}

impl<'a> Visitor<'a> for Reach<'a> {
    fn visit_expr(&mut self, e: &'a py::Expr) {
        match e {
            py::Expr::Name(n) => {
                if let Some(at) = self.definitions.remove(n.id.as_str()) {
                    self.found.extend(at);
                }
            }
            py::Expr::Attribute(a) => self.attribute(attribute_of(a.attr.as_str())),
            // An attribute named by its text.
            py::Expr::StringLiteral(s) => self.attribute(s.value.to_str()),
            _ => {}
        }
        walk_expr(self, e);
    }
}

/// Every bare name in `s`.
fn names(s: &py::Stmt) -> Vec<String> {
    #[derive(Default)]
    struct Names(Vec<String>);
    impl<'a> Visitor<'a> for Names {
        fn visit_expr(&mut self, e: &'a py::Expr) {
            if let py::Expr::Name(n) = e {
                self.0.push(n.id.to_string());
            }
            walk_expr(self, e);
        }
    }
    let mut found = Names::default();
    found.visit_stmt(s);
    found.0
}

/// Whether `s` can reach a definition or method it does not name.
fn reflects(s: &py::Stmt) -> bool {
    struct Reflects(bool);
    impl<'a> Visitor<'a> for Reflects {
        fn visit_expr(&mut self, e: &'a py::Expr) {
            match e {
                py::Expr::Name(n)
                    if REFLECTS.contains(&n.id.as_str()) || BY_TEXT.contains(&n.id.as_str()) =>
                {
                    self.0 = true;
                }
                py::Expr::Attribute(a) if REFLECTS.contains(&a.attr.as_str()) => self.0 = true,
                py::Expr::Call(c)
                    if matches!(&*c.func, py::Expr::Name(n) if BY_TEXT.contains(&n.id.as_str()))
                        && matches!(c.arguments.args.get(1), Some(py::Expr::StringLiteral(_))) =>
                {
                    for argument in &c.arguments.args {
                        self.visit_expr(argument);
                    }
                    return;
                }
                _ => {}
            }
            walk_expr(self, e);
        }
    }
    let mut found = Reflects(false);
    found.visit_stmt(s);
    found.0
}

#[cfg(test)]
mod tests {
    use super::*;

    const LIBRARY: &str = "
def used(x):
    return helper(x)

def helper(x):
    return x

def unused():
    return Unused()

class Unused:
    pass

class Box:
    def __init__(self):
        self.n = 0

    def take(self):
        return self.n

    def drop(self):
        pass

    def items(self):
        return []
";

    /// The names `program` keeps of [`LIBRARY`], methods as `Class.name`.
    fn kept(program: &str) -> Vec<String> {
        let parse = |source: &str| {
            ruff_python_parser::parse_module(source)
                .expect("parses")
                .into_syntax()
                .body
                .into_iter()
                .collect::<Vec<_>>()
        };
        let mut body = parse(LIBRARY);
        let mut origins = vec![Some("lib".to_string()); body.len()];
        for s in parse(program) {
            body.push(s);
            origins.push(None);
        }
        let library = std::iter::once("lib".to_string()).collect();
        libraries(&mut body, &mut origins, &library, |m| m.is_none());
        assert_eq!(body.len(), origins.len());
        let mut names = Vec::new();
        for (s, origin) in body.iter().zip(&origins) {
            if origin.is_none() {
                continue;
            }
            match s {
                py::Stmt::FunctionDef(f) => names.push(f.name.to_string()),
                py::Stmt::ClassDef(c) => {
                    names.push(c.name.to_string());
                    names.extend(c.body.iter().filter_map(|m| match m {
                        py::Stmt::FunctionDef(f) => Some(format!("{}.{}", c.name, f.name)),
                        _ => None,
                    }));
                }
                _ => {}
            }
        }
        names
    }

    #[test]
    fn what_is_reached_is_kept() {
        assert_eq!(kept("used(1)"), ["used", "helper"]);
        assert_eq!(
            kept("Box().take()"),
            ["Box", "Box.__init__", "Box.take", "Box.items"]
        );
        assert_eq!(
            kept("getattr(Box(), 'drop')()"),
            ["Box", "Box.__init__", "Box.drop", "Box.items"]
        );
    }

    #[test]
    fn a_program_that_reads_names_by_text_keeps_everything() {
        let all = kept("eval('1')");
        assert_eq!(kept("getattr(Box(), name)"), all);
        assert_eq!(kept("f = getattr"), all);
        assert_eq!(kept("Box().__dict__"), all);
        assert!(all.contains(&"Unused".to_string()));
        assert!(all.contains(&"Box.drop".to_string()));
    }
}
