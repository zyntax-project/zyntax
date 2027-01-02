//! Attributes an instance may not have yet.
//!
//! An instance is laid out with a slot for every attribute any code stores
//! on it. An attribute that `__init__` stores on every path is always there
//! to read. Any other gets a second slot, a bool named after it, that says
//! whether it was stored: reading the attribute and `hasattr` ask it.

use crate::types::{Item, Module, Ty};
use ruff_python_ast as py;
use ruff_python_ast::visitor::{Visitor, walk_expr, walk_stmt};
use rustc_hash::{FxHashMap as HashMap, FxHashSet as HashSet};

/// What the slot saying whether attribute `a` is there is called after `a`.
const STORED: &str = "$set";

pub(crate) fn slot(attr: &str) -> String {
    format!("{attr}{STORED}")
}

/// What ends the slot saying whether an instance stored an attribute its
/// class has too.
const OWN: &str = "$own";

pub(crate) fn own_slot(attr: &str) -> String {
    format!("{attr}{OWN}")
}

pub(crate) fn is_own_slot(field: &str) -> bool {
    field.ends_with(OWN)
}

/// The attribute that `field` is the slot of.
pub(crate) fn of_slot(field: &str) -> Option<&str> {
    field.strip_suffix(STORED)
}

type Names = HashSet<String>;

/// Give each class of `module` the slots of the attributes its instances
/// may lack. `entry` is the module body.
pub(crate) fn add_slots(module: &mut Module, items: &[Item<'_>], entry: &[py::Stmt]) {
    let library = |m: &str| m == crate::PRELUDE || crate::modules::bundled(m).is_some();
    let count = module.classes.len();
    let own = |k: usize| {
        let class = &module.classes[k];
        !crate::records::is_record(k) && !class.module.as_deref().is_some_and(library)
    };
    if !(0..count).any(own) {
        return;
    }
    let mut deleted = Deleted {
        names: Names::default(),
        this: None,
        by_name: false,
    };
    for s in entry {
        deleted.visit_stmt(s);
    }
    let mut methods: HashMap<(usize, &str), &Item<'_>> = HashMap::default();
    for item in items {
        let first = item.def.parameters.iter_non_variadic_params().next();
        deleted.this = first
            .filter(|_| item.class.is_some())
            .map(|p| p.parameter.name.to_string());
        for s in &item.def.body {
            deleted.visit_stmt(s);
        }
        if let Some(k) = item.class {
            methods.insert((k, item.def.name.as_str()), item);
        }
    }
    let mut slots: Vec<Vec<String>> = vec![Vec::new(); count];
    // Which an instance stored of those its class has is asked by a program
    // that lists its attributes, or that also stores through the class.
    let lists = items.iter().any(|i| i.name == crate::vars::DICT);
    module.field_names.set(lists);
    module.stores_by_name.set(deleted.by_name);
    let mut stored: Vec<Option<Names>> = vec![None; count];
    for top in 0..count {
        if !own(top) {
            continue;
        }
        let base = module.classes[top].base;
        for (name, _) in &module.classes[top].fields {
            let inherited = base.is_some_and(|b| {
                let fields = &module.classes[b].fields;
                fields.iter().any(|(f, _)| f == name)
            });
            if inherited || name.contains('$') || name.ends_with(crate::callables::CACHED) {
                continue;
            }
            let mut of_class = false;
            let lacks = module.class_range(top).any(|k| {
                let shared = module.shared_attr(k, name);
                of_class |= shared.is_some();
                if shared.is_some_and(|a| !lists && !a.rewritten) {
                    return false;
                }
                let stored = stored[k].get_or_insert_with(|| {
                    Init {
                        module,
                        methods: &methods,
                        class: k,
                        open: Vec::new(),
                    }
                    .call(k, "__init__")
                });
                !stored.contains(name.as_str())
            });
            if lacks && of_class {
                slots[top].push(own_slot(name));
            } else if lacks || deleted.names.contains(name.as_str()) {
                slots[top].push(slot(name));
            }
        }
    }
    for (top, names) in slots.into_iter().enumerate() {
        for name in names {
            for k in module.class_range(top) {
                module.classes[k]
                    .fields
                    .push((crate::name::Name::new(&name), Ty::Bool));
            }
        }
    }
    crate::types::normalize_layouts(&mut module.classes);
}

/// The attributes `del` takes off an object, and whether any is stored by
/// a name the program computes on an object that is not `this`.
struct Deleted {
    names: Names,
    this: Option<String>,
    by_name: bool,
}

impl<'a> Visitor<'a> for Deleted {
    fn visit_expr(&mut self, e: &'a py::Expr) {
        if let py::Expr::Call(c) = e
            && matches!(&*c.func, py::Expr::Name(n) if n.id.as_str() == "setattr")
            && let [of, name, _] = &*c.arguments.args
            && !name.is_string_literal_expr()
        {
            let this =
                matches!(of, py::Expr::Name(n) if Some(n.id.as_str()) == self.this.as_deref());
            self.by_name |= !this;
        }
        walk_expr(self, e);
    }

    fn visit_stmt(&mut self, s: &'a py::Stmt) {
        if let py::Stmt::Delete(d) = s {
            for t in &d.targets {
                if let py::Expr::Attribute(a) = t {
                    self.names.insert(a.attr.to_string());
                }
            }
        }
        walk_stmt(self, s);
    }
}

/// Reads what the constructor of an instance of `class` stores on every
/// path.
struct Init<'a, 'm> {
    module: &'m Module,
    methods: &'m HashMap<(usize, &'a str), &'a Item<'a>>,
    class: usize,
    /// The methods being read, which a call of says nothing about.
    open: Vec<(usize, &'a str)>,
}

/// What a body has stored when it ends, or `None` where it does not.
type Ends = Option<Names>;

fn either(a: Ends, b: Ends) -> Ends {
    match (a, b) {
        (Some(a), Some(b)) => Some(a.intersection(&b).cloned().collect()),
        (a, b) => a.or(b),
    }
}

impl<'a> Init<'a, '_> {
    /// What `method`, found from class `from` up, stores on its instance.
    fn call(&mut self, from: usize, method: &'a str) -> Names {
        let mut at = Some(from);
        while let Some(k) = at {
            if let Some((&key, item)) = self.methods.get_key_value(&(k, method)) {
                if self.open.contains(&key) {
                    return Names::default();
                }
                let Some(this) = item.def.parameters.iter_non_variadic_params().next() else {
                    return Names::default();
                };
                self.open.push(key);
                let this = this.parameter.name.as_str();
                let mut returned = None;
                let end = self.body(&item.def.body, this, k, Names::default(), &mut returned);
                self.open.pop();
                return either(end, returned).unwrap_or_default();
            }
            at = self.module.classes[k].base;
        }
        Names::default()
    }

    fn body(
        &mut self,
        body: &'a [py::Stmt],
        this: &str,
        owner: usize,
        mut stored: Names,
        returned: &mut Ends,
    ) -> Ends {
        for s in body {
            match s {
                py::Stmt::Assign(a) => {
                    self.value(&a.value, this, owner, &mut stored);
                    a.targets.iter().for_each(|t| target(t, this, &mut stored));
                }
                py::Stmt::AnnAssign(a) => {
                    if let Some(value) = &a.value {
                        self.value(value, this, owner, &mut stored);
                        target(&a.target, this, &mut stored);
                    }
                }
                py::Stmt::Expr(e) => self.value(&e.value, this, owner, &mut stored),
                py::Stmt::If(i) => {
                    let mut end = self.body(&i.body, this, owner, stored.clone(), returned);
                    let mut closed = false;
                    for clause in &i.elif_else_clauses {
                        closed |= clause.test.is_none();
                        let other = self.body(&clause.body, this, owner, stored.clone(), returned);
                        end = either(end, other);
                    }
                    if !closed {
                        end = either(end, Some(stored));
                    }
                    stored = end?;
                }
                py::Stmt::With(w) => {
                    stored = self.body(&w.body, this, owner, stored, returned)?;
                }
                py::Stmt::Try(t) => {
                    let mut end = self.body(&t.body, this, owner, stored.clone(), returned);
                    if let Some(after) = end {
                        end = self.body(&t.orelse, this, owner, after, returned);
                    }
                    for py::ExceptHandler::ExceptHandler(h) in &t.handlers {
                        let other = self.body(&h.body, this, owner, stored.clone(), returned);
                        end = either(end, other);
                    }
                    let last = self.body(&t.finalbody, this, owner, stored, returned)?;
                    stored = end?;
                    stored.extend(last);
                }
                // A loop may run no turn at all.
                py::Stmt::For(f) => {
                    self.body(&f.body, this, owner, stored.clone(), returned);
                }
                py::Stmt::While(w) => {
                    self.body(&w.body, this, owner, stored.clone(), returned);
                }
                py::Stmt::Match(m) => {
                    for case in &m.cases {
                        self.body(&case.body, this, owner, stored.clone(), returned);
                    }
                }
                py::Stmt::Return(r) => {
                    if let Some(value) = &r.value {
                        self.value(value, this, owner, &mut stored);
                    }
                    *returned = either(returned.take(), Some(stored));
                    return None;
                }
                py::Stmt::Raise(_) => return None,
                // Leaves the turn of a loop, whose stores count for nothing.
                py::Stmt::Break(_) | py::Stmt::Continue(_) => return None,
                _ => {}
            }
        }
        Some(stored)
    }

    /// What the method call `e` stores on the instance it is made on.
    fn value(&mut self, e: &'a py::Expr, this: &str, owner: usize, stored: &mut Names) {
        let py::Expr::Call(c) = e else { return };
        let py::Expr::Attribute(a) = &*c.func else {
            return;
        };
        let first = c.arguments.args.first();
        let from = match &*a.value {
            py::Expr::Name(n) if n.id.as_str() == this => Some(self.class),
            py::Expr::Call(s) if matches!(&*s.func, py::Expr::Name(n) if n.id.as_str() == "super") => {
                self.module.classes[owner].base
            }
            of if matches!(first, Some(py::Expr::Name(n)) if n.id.as_str() == this) => {
                self.module.class_of_expr(of)
            }
            _ => None,
        };
        if let Some(from) = from {
            stored.extend(self.call(from, a.attr.as_str()));
        }
    }
}

fn target(t: &py::Expr, this: &str, stored: &mut Names) {
    match t {
        py::Expr::Attribute(a) if matches!(&*a.value, py::Expr::Name(n) if n.id.as_str() == this) =>
        {
            stored.insert(a.attr.to_string());
        }
        py::Expr::Tuple(t) => t.elts.iter().for_each(|t| target(t, this, stored)),
        py::Expr::List(l) => l.elts.iter().for_each(|t| target(t, this, stored)),
        _ => {}
    }
}
