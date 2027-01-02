//! `__getattr__`, as a property for each attribute the program reads that
//! the class and its relatives do not have: reading it calls the method with
//! its name. `hasattr` and a `getattr` with a default of such an attribute
//! are calls of functions that catch the AttributeError it may raise.

use crate::{Error, Result};
use ruff_python_ast as py;
use ruff_python_ast::visitor::transformer::{Transformer, walk_expr as change_expr};
use ruff_python_ast::visitor::{Visitor, walk_expr, walk_stmt};
use rustc_hash::{FxHashMap as HashMap, FxHashSet as HashSet};
use std::collections::BTreeSet;

const METHOD: &str = "__getattr__";

pub(crate) fn rewrite(
    body: &mut Vec<py::Stmt>,
    origins: &mut Vec<Option<String>>,
    own: impl Fn(Option<&str>) -> bool,
) -> Result<()> {
    let defines = |c: &py::StmtClassDef| {
        c.body
            .iter()
            .any(|s| matches!(s, py::Stmt::FunctionDef(f) if f.name.as_str() == METHOD))
    };
    let mut takes: Vec<usize> = Vec::new();
    for (at, (s, origin)) in body.iter().zip(origins.iter()).enumerate() {
        if let py::Stmt::ClassDef(c) = s
            && own(origin.as_deref())
            && defines(c)
        {
            takes.push(at);
        }
    }
    if takes.is_empty() {
        return Ok(());
    }
    let mut reads = Reads::default();
    for (s, origin) in body.iter().zip(origins.iter()) {
        if own(origin.as_deref()) {
            reads.visit_stmt(s);
        }
    }
    if let Some(at) = reads.computed {
        return Err(Error::unsupported(
            "getattr() by a computed name in a program with a `__getattr__`",
            &at,
        ));
    }
    let families = families(body);
    let mut made_for: BTreeSet<String> = BTreeSet::new();
    for at in takes {
        let py::Stmt::ClassDef(c) = &body[at] else {
            unreachable!("a class")
        };
        let family = families[c.name.as_str()];
        let mut has: HashSet<String> = reads.stored.clone();
        for s in body.iter() {
            if let py::Stmt::ClassDef(c) = s
                && families[c.name.as_str()] == family
            {
                has.extend(crate::scope::Scope::of_body(&c.body).bound.iter().cloned());
                let mut stores = Stores::default();
                c.body.iter().for_each(|s| stores.visit_stmt(s));
                has.extend(stores.0);
            }
        }
        let names = reads
            .names
            .iter()
            .filter(|n| !has.contains(*n) && !n.starts_with("__"));
        let names: Vec<&String> = names.collect();
        made_for.extend(names.iter().map(|n| n.to_string()));
        let source: String = names
            .iter()
            .map(|n| format!("@property\ndef {n}(self):\n    return self.{METHOD}(\"{n}\")\n"))
            .collect();
        let py::Stmt::ClassDef(c) = &mut body[at] else {
            unreachable!("a class")
        };
        let made = crate::callables::parse_at(&source, c.name.range, HashMap::default());
        c.body.extend(made);
    }
    let asks = Asks {
        names: &made_for,
        used: Default::default(),
    };
    for (s, origin) in body.iter_mut().zip(origins.iter()) {
        if own(origin.as_deref()) {
            asks.visit_stmt(s);
        }
    }
    let at = origins
        .iter()
        .position(|o| o.as_deref() != Some(crate::PRELUDE))
        .unwrap_or(origins.len());
    for (has, name) in asks.used.into_inner() {
        let source = if has {
            format!(
                "def {HAS}{name}(x):\n    try:\n        x.{name}\n    except AttributeError:\n        return False\n    return True\n"
            )
        } else {
            format!(
                "def {GET}{name}(x, default):\n    try:\n        return x.{name}\n    except AttributeError:\n        return default\n"
            )
        };
        let range = body.get(at).map(ruff_text_size::Ranged::range);
        for s in crate::callables::parse_at(&source, range.unwrap_or_default(), HashMap::default())
        {
            body.insert(at, s);
            origins.insert(at, None);
        }
    }
    Ok(())
}

const HAS: &str = "__has_attribute_";
const GET: &str = "__get_attribute_";

/// Points `hasattr` and `getattr` of `names` at their functions.
struct Asks<'a> {
    names: &'a BTreeSet<String>,
    used: std::cell::RefCell<BTreeSet<(bool, String)>>,
}

impl Transformer for Asks<'_> {
    fn visit_expr(&self, e: &mut py::Expr) {
        change_expr(self, e);
        let py::Expr::Call(c) = e else { return };
        let py::Expr::Name(f) = &mut *c.func else {
            return;
        };
        let has = f.id.as_str() == "hasattr";
        let count = c.arguments.args.len();
        if !(has && count == 2 || f.id.as_str() == "getattr" && count == 3) {
            return;
        }
        let Some(py::Expr::StringLiteral(s)) = c.arguments.args.get(1) else {
            return;
        };
        let name = s.value.to_str().to_string();
        if !self.names.contains(&name) {
            return;
        }
        f.id = py::name::Name::new(format!("{}{name}", if has { HAS } else { GET }));
        let mut args = std::mem::take(&mut c.arguments.args).into_vec();
        args.remove(1);
        c.arguments.args = args.into_boxed_slice();
        self.used.borrow_mut().insert((has, name));
    }
}

/// A number for each class that those related by inheritance share.
fn families(body: &[py::Stmt]) -> HashMap<String, usize> {
    let mut of: HashMap<String, usize> = HashMap::default();
    for (at, s) in body.iter().enumerate() {
        let py::Stmt::ClassDef(c) = s else { continue };
        let bases = c.bases().iter().filter_map(|b| match b {
            py::Expr::Name(n) => of.get(n.id.as_str()).copied(),
            _ => None,
        });
        let bases: Vec<usize> = bases.collect();
        let family = bases.first().copied().unwrap_or(at);
        for f in of.values_mut().filter(|f| bases.contains(f)) {
            *f = family;
        }
        of.insert(c.name.to_string(), family);
    }
    of
}

#[derive(Default)]
struct Reads {
    names: BTreeSet<String>,
    /// Attributes stored on what is not named `self`.
    stored: HashSet<String>,
    computed: Option<ruff_text_size::TextRange>,
}

impl<'a> Visitor<'a> for Reads {
    fn visit_expr(&mut self, e: &'a py::Expr) {
        match e {
            py::Expr::Attribute(a) if a.ctx.is_load() => {
                self.names.insert(a.attr.to_string());
            }
            py::Expr::Attribute(a) if !matches!(&*a.value, py::Expr::Name(n) if n.id.as_str() == "self") =>
            {
                self.stored.insert(a.attr.to_string());
            }
            py::Expr::Call(c)
                if matches!(&*c.func, py::Expr::Name(n)
                    if matches!(n.id.as_str(), "getattr" | "hasattr")) =>
            {
                match c.arguments.args.get(1) {
                    Some(py::Expr::StringLiteral(s)) => {
                        self.names.insert(s.value.to_str().to_string());
                    }
                    // A wrapper passes on the name it was asked for to what
                    // it wraps.
                    _ => {
                        if !matches!(c.arguments.args.first(), Some(py::Expr::Attribute(_))) {
                            self.computed
                                .get_or_insert(ruff_text_size::Ranged::range(&*c.func));
                        }
                    }
                }
            }
            _ => {}
        }
        walk_expr(self, e);
    }
}

/// The attributes stored on `self`.
#[derive(Default)]
struct Stores(HashSet<String>);

impl<'a> Visitor<'a> for Stores {
    fn visit_stmt(&mut self, s: &'a py::Stmt) {
        walk_stmt(self, s);
    }
    fn visit_expr(&mut self, e: &'a py::Expr) {
        if let py::Expr::Attribute(a) = e
            && a.ctx.is_store()
        {
            self.0.insert(a.attr.to_string());
        }
        walk_expr(self, e);
    }
}
