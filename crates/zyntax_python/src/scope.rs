//! Python's scoping rules: which names a body binds, which it declares
//! global or nonlocal, and which it reads from an enclosing scope.

use ruff_python_ast as py;
use ruff_python_ast::visitor::{Visitor, walk_expr, walk_stmt};
use rustc_hash::FxHashSet as HashSet;
use std::rc::Rc;

thread_local! {
    static BODY_SCOPES: std::cell::RefCell<rustc_hash::FxHashMap<(usize, usize), Rc<Scope>>> =
        std::cell::RefCell::new(rustc_hash::FxHashMap::default());
}

/// Forget what is cached of the previous program's bodies.
pub(crate) fn reset_cache() {
    BODY_SCOPES.with(|c| c.borrow_mut().clear());
    crate::types::reset_body_facts();
}

/// What one body does with names.
#[derive(Debug, Default, Clone)]
pub(crate) struct Scope {
    /// Names assigned in this body, which makes them its locals.
    pub bound: HashSet<String>,
    /// Names declared `global`.
    pub globals: HashSet<String>,
    /// Names declared `nonlocal`.
    pub nonlocals: HashSet<String>,
    /// Names read here, or free in a nested body, that this body does
    /// not bind: they come from an enclosing scope or the module.
    pub free: HashSet<String>,
    /// Nested function bodies, by name.
    pub children: Vec<(String, Scope)>,
    /// The methods of classes defined in this body, by `Class.method`.
    /// They read the module as functions do, but share nothing with
    /// this body: a class's methods are the module's functions.
    pub methods: Vec<(String, Scope)>,
    /// The classes defined in this body. A class's name is the class
    /// wherever it is written, never a variable.
    pub classes: HashSet<String>,
}

impl Scope {
    pub(crate) fn of_function(f: &py::StmtFunctionDef) -> Scope {
        let params = f
            .parameters
            .iter_non_variadic_params()
            .map(|p| p.parameter.name.to_string())
            .collect();
        let mut collector = Collector::default();
        for s in &f.body {
            collector.visit_stmt(s);
        }
        // A default is evaluated where the function is defined, and a
        // call leaving the argument out evaluates it there too, so the
        // names it reads are the function's to reach.
        let mut defaults = Collector::default();
        for p in f.parameters.iter_non_variadic_params() {
            if let Some(d) = &p.default {
                defaults.visit_expr(d);
            }
        }
        let mut scope = collector.finish(params);
        scope.free.extend(defaults.loads);
        scope
    }

    pub(crate) fn of_lambda(l: &py::ExprLambda) -> Scope {
        let params = l
            .parameters
            .as_ref()
            .map(|ps| {
                ps.iter_non_variadic_params()
                    .map(|p| p.parameter.name.to_string())
                    .collect()
            })
            .unwrap_or_default();
        let mut collector = Collector::default();
        collector.visit_expr(&l.body);
        collector.finish(params)
    }

    /// A generator expression: its loop variables are its own. The first
    /// iterable is evaluated where the expression is, by the body around.
    pub(crate) fn of_generator(g: &py::ExprGenerator) -> Scope {
        Self::of_loops(&g.generators, &[&g.elt], 1)
    }

    fn of_comprehension(generators: &[py::Comprehension], values: &[&py::Expr]) -> Scope {
        Self::of_loops(generators, values, 0)
    }

    /// The scope of comprehension clauses, less the first `skip` iterables.
    fn of_loops(generators: &[py::Comprehension], values: &[&py::Expr], skip: usize) -> Scope {
        let mut collector = Collector::default();
        for (at, comp) in generators.iter().enumerate() {
            collector.visit_expr(&comp.target);
            if at >= skip {
                collector.visit_expr(&comp.iter);
            }
            for cond in &comp.ifs {
                collector.visit_expr(cond);
            }
        }
        for value in values {
            collector.visit_expr(value);
        }
        collector.finish(Vec::new())
    }

    /// The scope of a body, shared rather than copied. Cached by the
    /// body's address for the run of one program: the scope of a body is
    /// a property of its syntax, and inference reads it again every
    /// round. `reset_cache` clears it between programs, whose syntax
    /// trees may reuse addresses.
    /// Only for a tree that stays where it is: one still being rewritten
    /// or moved reads its scope with [`Self::of_body`].
    pub(crate) fn shared(body: &[py::Stmt]) -> Rc<Scope> {
        let key = (body.as_ptr() as usize, body.len());
        if let Some(scope) = BODY_SCOPES.with(|c| c.borrow().get(&key).cloned()) {
            return scope;
        }
        let scope = Rc::new(Self::of_body(body));
        BODY_SCOPES.with(|c| c.borrow_mut().insert(key, Rc::clone(&scope)));
        scope
    }

    pub(crate) fn of_body(body: &[py::Stmt]) -> Scope {
        let mut collector = Collector::default();
        for s in body {
            collector.visit_stmt(s);
        }
        collector.finish(Vec::new())
    }

    /// Every name declared `global` here or in a nested body.
    pub(crate) fn declared_globals(&self) -> HashSet<String> {
        let mut out = self.globals.clone();
        for (_, child) in self.children.iter().chain(&self.methods) {
            out.extend(child.declared_globals());
        }
        out
    }
}

#[derive(Default)]
struct Collector {
    loads: HashSet<String>,
    bound: HashSet<String>,
    globals: HashSet<String>,
    nonlocals: HashSet<String>,
    children: Vec<(String, Scope)>,
    methods: Vec<(String, Scope)>,
    classes: HashSet<String>,
}

impl Collector {
    fn finish(self, params: Vec<String>) -> Scope {
        let mut free: HashSet<String> = self.loads;
        // A name declared `nonlocal` is an enclosing body's whether or
        // not this one reads it: a write alone still needs the cell.
        free.extend(self.nonlocals.iter().cloned());
        for (_, child) in &self.children {
            free.extend(child.free.iter().cloned());
        }
        for name in params.iter().chain(&self.bound).chain(&self.globals) {
            free.remove(name);
        }
        Scope {
            bound: self.bound,
            globals: self.globals,
            nonlocals: self.nonlocals,
            free,
            children: self.children,
            methods: self.methods,
            classes: self.classes,
        }
    }

    /// A comprehension built in place: what it reads are this scope's
    /// reads, and the functions in it are nested here, less what they read
    /// of its own variables.
    fn inline(&mut self, comprehension: Scope) {
        self.loads.extend(comprehension.free);
        for (name, mut child) in comprehension.children {
            child.free.retain(|n| !comprehension.bound.contains(n));
            self.children.push((name, child));
        }
    }

    fn bind(&mut self, name: &str) {
        if !self.bound.contains(name)
            && !self.globals.contains(name)
            && !self.nonlocals.contains(name)
        {
            self.bound.insert(name.to_string());
        }
    }
}

impl<'a> Visitor<'a> for Collector {
    fn visit_stmt(&mut self, stmt: &'a py::Stmt) {
        match stmt {
            py::Stmt::FunctionDef(f) => {
                self.bind(f.name.as_str());
                for p in f.parameters.iter_non_variadic_params() {
                    if let Some(d) = &p.default {
                        self.visit_expr(d);
                    }
                }
                self.children
                    .push((f.name.to_string(), Scope::of_function(f)));
            }
            // A class's name is the class wherever it is written, never
            // a variable; its methods are bodies of their own, reading
            // the module the way any function does.
            py::Stmt::ClassDef(c) => {
                self.classes.insert(c.name.to_string());
                for s in &c.body {
                    if let py::Stmt::FunctionDef(m) = s {
                        self.methods.push((
                            format!("{}.{}", c.name.as_str(), m.name.as_str()),
                            Scope::of_function(m),
                        ));
                    }
                }
            }
            py::Stmt::Global(g) => {
                for n in &g.names {
                    self.globals.insert(n.to_string());
                    self.bound.remove(n.as_str());
                }
            }
            py::Stmt::Nonlocal(g) => {
                for n in &g.names {
                    self.nonlocals.insert(n.to_string());
                    self.bound.remove(n.as_str());
                }
            }
            py::Stmt::Import(_) | py::Stmt::ImportFrom(_) => {}
            _ => walk_stmt(self, stmt),
        }
    }

    fn visit_except_handler(&mut self, h: &'a py::ExceptHandler) {
        let py::ExceptHandler::ExceptHandler(handler) = h;
        if let Some(name) = &handler.name {
            self.bind(name.as_str());
        }
        ruff_python_ast::visitor::walk_except_handler(self, h);
    }

    fn visit_expr(&mut self, expr: &'a py::Expr) {
        match expr {
            py::Expr::Name(n) => match n.ctx {
                py::ExprContext::Load => {
                    // A tested read is of its flag as well.
                    if let Some(check) = crate::unbound::check_of(n) {
                        self.loads.insert(check.flag());
                    }
                    if !self.loads.contains(n.id.as_str()) {
                        self.loads.insert(n.id.to_string());
                    }
                }
                py::ExprContext::Store | py::ExprContext::Del => self.bind(n.id.as_str()),
                py::ExprContext::Invalid => {}
            },
            py::Expr::Lambda(l) => {
                self.children.push((String::new(), Scope::of_lambda(l)));
            }
            // A generator expression a builtin consumes whole is built in
            // place, as a list comprehension is: what it reads is this
            // scope's own reads.
            py::Expr::Call(c) if consumed_inline(c) => {
                self.visit_expr(&c.func);
                if let [py::Expr::Generator(g)] = c.arguments.args.as_ref() {
                    self.visit_expr(&g.generators[0].iter);
                    self.inline(Scope::of_generator(g));
                }
            }
            py::Expr::Generator(g) => {
                self.visit_expr(&g.generators[0].iter);
                self.children.push((String::new(), Scope::of_generator(g)));
            }
            py::Expr::ListComp(c) => {
                self.inline(Scope::of_comprehension(&c.generators, &[&c.elt]));
            }
            py::Expr::SetComp(c) => {
                self.inline(Scope::of_comprehension(&c.generators, &[&c.elt]));
            }
            py::Expr::DictComp(c) => {
                let mut values = Vec::new();
                if let Some(key) = c.key.as_deref() {
                    values.push(key);
                }
                values.push(c.value.as_ref());
                self.inline(Scope::of_comprehension(&c.generators, &values));
            }
            _ => walk_expr(self, expr),
        }
    }
}

/// The names of `names` that a function or generator expression nested in
/// one of `exprs` reads.
pub(crate) fn read_later<'e>(
    exprs: impl IntoIterator<Item = &'e py::Expr>,
    names: &std::collections::BTreeSet<String>,
) -> std::collections::BTreeSet<String> {
    struct Later<'n> {
        names: &'n std::collections::BTreeSet<String>,
        found: std::collections::BTreeSet<String>,
    }
    impl Later<'_> {
        fn note(&mut self, scope: &Scope) {
            self.found.extend(
                scope
                    .free
                    .iter()
                    .filter(|n| self.names.contains(*n))
                    .cloned(),
            );
        }
    }
    impl<'a> Visitor<'a> for Later<'_> {
        fn visit_expr(&mut self, e: &'a py::Expr) {
            match e {
                py::Expr::Lambda(l) => self.note(&Scope::of_lambda(l)),
                py::Expr::Generator(g) => self.note(&Scope::of_generator(g)),
                _ => {}
            }
            walk_expr(self, e);
        }
    }
    let mut later = Later {
        names,
        found: Default::default(),
    };
    for e in exprs {
        later.visit_expr(e);
    }
    later.found
}

/// Whether `c` is a call of a builtin the lowering builds its one
/// generator expression argument for in place.
fn consumed_inline(c: &py::ExprCall) -> bool {
    matches!(&*c.func, py::Expr::Name(n) if matches!(
        n.id.as_str(),
        "tuple" | "list" | "set" | "frozenset" | "sorted" | "sum" | "any" | "all" | "min" | "max" | "dict"
    )) && c.arguments.keywords.is_empty()
        && matches!(c.arguments.args.as_ref(), [py::Expr::Generator(_)])
}

/// Whether an `except` clause may still hold its exception once it has
/// run: it re-raises it with a bare `raise`, or it does something with
/// the name it bound the exception to other than read from it. Reading
/// is a field access, a conversion to text, or an argument to one of
/// the built-in functions that keep nothing.
pub(crate) fn handler_keeps_exception(body: &[py::Stmt], name: Option<&str>) -> bool {
    let mut k = Keeps { name, keeps: false };
    for s in body {
        k.visit_stmt(s);
    }
    k.keeps
}

struct Keeps<'n> {
    name: Option<&'n str>,
    keeps: bool,
}

impl Keeps<'_> {
    fn is_it(&self, e: &py::Expr) -> bool {
        matches!((e, self.name), (py::Expr::Name(n), Some(name)) if n.id.as_str() == name)
    }
}

/// Built-in functions that read an argument and keep nothing of it.
const READERS: &[&str] = &["print", "str", "repr", "len", "type", "isinstance", "bool"];

impl<'a> Visitor<'a> for Keeps<'_> {
    fn visit_stmt(&mut self, stmt: &'a py::Stmt) {
        match stmt {
            py::Stmt::Raise(r) if r.exc.is_none() => self.keeps = true,
            // A nested body that reads the name may run after the
            // clause is done.
            py::Stmt::FunctionDef(f) => {
                if self
                    .name
                    .is_some_and(|n| Scope::of_function(f).free.contains(n))
                {
                    self.keeps = true;
                }
            }
            _ => walk_stmt(self, stmt),
        }
    }

    fn visit_expr(&mut self, expr: &'a py::Expr) {
        if self.name.is_none() {
            return;
        }
        match expr {
            py::Expr::Name(n) => {
                if self.is_it(expr) && n.ctx == py::ExprContext::Load {
                    self.keeps = true;
                }
            }
            py::Expr::Attribute(a) if self.is_it(&a.value) => {}
            py::Expr::Call(c) => {
                // A method is handed the exception as its receiver.
                if matches!(&*c.func, py::Expr::Attribute(a) if self.is_it(&a.value)) {
                    self.keeps = true;
                    return;
                }
                let reader =
                    matches!(&*c.func, py::Expr::Name(f) if READERS.contains(&f.id.as_str()));
                if reader {
                    for arg in &c.arguments.args {
                        if !self.is_it(arg) {
                            self.visit_expr(arg);
                        }
                    }
                    for kw in &c.arguments.keywords {
                        self.visit_expr(&kw.value);
                    }
                } else {
                    walk_expr(self, expr);
                }
            }
            py::Expr::Lambda(l) => {
                if self
                    .name
                    .is_some_and(|n| Scope::of_lambda(l).free.contains(n))
                {
                    self.keeps = true;
                }
            }
            py::Expr::Generator(g) => {
                self.visit_expr(&g.generators[0].iter);
                if self
                    .name
                    .is_some_and(|n| Scope::of_generator(g).free.contains(n))
                {
                    self.keeps = true;
                }
            }
            _ => walk_expr(self, expr),
        }
    }

    fn visit_interpolated_string_element(&mut self, element: &'a py::InterpolatedStringElement) {
        // An interpolation is a conversion to text.
        if let py::InterpolatedStringElement::Interpolation(e) = element
            && self.is_it(&e.expression)
        {
            return;
        }
        ruff_python_ast::visitor::walk_interpolated_string_element(self, element);
    }
}

#[cfg(test)]
mod tests {
    use super::{Scope, handler_keeps_exception};

    fn scope_of(src: &str) -> std::rc::Rc<Scope> {
        let module = ruff_python_parser::parse_module(src).unwrap().into_syntax();
        Scope::shared(&module.body)
    }

    #[test]
    fn a_read_of_an_unbound_name_is_free() {
        let s = scope_of("x = a + 1\ny = x");
        assert!(s.bound.contains("x") && s.bound.contains("y"));
        assert!(s.free.contains("a"));
        assert!(!s.free.contains("x"));
    }

    #[test]
    fn a_nested_body_passes_its_free_names_up() {
        let s = scope_of("def f(n):\n    global total\n    total += n\n    return m");
        let (_, f) = &s.children[0];
        assert!(f.globals.contains("total"));
        assert!(!f.bound.contains("total"));
        assert!(f.free.contains("m"));
        assert!(s.free.contains("m"));
        assert!(s.declared_globals().contains("total"));
    }

    #[test]
    fn a_comprehension_target_does_not_bind_the_enclosing_body() {
        let s = scope_of("result = [p for p in pieces]");
        assert!(!s.bound.contains("p"));
        assert!(s.free.contains("pieces"));
    }

    fn keeps(handler_body: &str, name: Option<&str>) -> bool {
        let src = format!("try:\n    pass\nexcept E as e:\n{handler_body}");
        let module = ruff_python_parser::parse_module(&src)
            .unwrap()
            .into_syntax();
        let ruff_python_ast::Stmt::Try(t) = &module.body[0] else {
            panic!("a try statement");
        };
        let ruff_python_ast::ExceptHandler::ExceptHandler(h) = &t.handlers[0];
        handler_keeps_exception(&h.body, name)
    }

    #[test]
    fn a_handler_that_only_reads_its_exception_keeps_nothing() {
        assert!(!keeps(
            "    print(e)\n    m = e.message\n    s = f'{e}: {str(e)}'\n",
            Some("e")
        ));
        assert!(!keeps("    total += 1\n", None));
        assert!(!keeps("    return 0\n", Some("e")));
    }

    #[test]
    fn a_handler_that_stores_raises_or_captures_its_exception_keeps_it() {
        assert!(keeps("    raise\n", None));
        assert!(keeps("    saved = e\n", Some("e")));
        assert!(keeps("    errors.append(e)\n", Some("e")));
        assert!(keeps("    return e\n", Some("e")));
        assert!(keeps("    f = lambda: e\n", Some("e")));
        assert!(keeps("    e.register()\n", Some("e")));
    }
}
