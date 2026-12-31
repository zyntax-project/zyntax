//! Names read where nothing may have bound them. A walk over each body,
//! in the order it runs, finds the reads some path reaches before a
//! binding, or after a `del`. The variable of such a read gets a flag,
//! `x$bound`, set where the variable is bound and cleared where it is
//! deleted, and the lowering tests the flag ahead of the read: the read
//! raises UnboundLocalError, or NameError for a module variable. A
//! variable every read finds bound has no flag and costs nothing.
//!
//! A nested function is walked where its name is read: what it reads of
//! the enclosing body has to be bound by then, or is flagged.

use crate::scope::Scope;
use ruff_python_ast as py;
use ruff_python_ast::visitor::{Visitor, walk_expr, walk_stmt};
use ruff_text_size::TextSize;
use rustc_hash::{FxHashMap as HashMap, FxHashSet as HashSet};
use std::cell::RefCell;

const MARK: &str = "$bound";

/// What an unbound read of a variable raises.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Kind {
    Local,
    Free,
    Global,
}

impl Kind {
    pub(crate) fn class(self) -> &'static str {
        match self {
            Kind::Local => "UnboundLocalError",
            Kind::Free | Kind::Global => "NameError",
        }
    }

    pub(crate) fn message(self, name: &str) -> String {
        match self {
            Kind::Local => format!(
                "cannot access local variable '{name}' where it is not associated with a value"
            ),
            Kind::Free => format!(
                "cannot access free variable '{name}' where it is not associated with a value in enclosing scope"
            ),
            Kind::Global => format!("name '{name}' is not defined"),
        }
    }
}

/// A read to test: the variable as the module knows it, and its kind.
#[derive(Clone)]
pub(crate) struct Check {
    pub(crate) variable: String,
    pub(crate) kind: Kind,
    /// The name as the program wrote it.
    pub(crate) shown: String,
}

impl Check {
    pub(crate) fn flag(&self) -> String {
        flag(&self.variable)
    }
}

thread_local! {
    /// The reads to test, by where they are written.
    static CHECKS: RefCell<HashMap<TextSize, Vec<Check>>> = RefCell::new(HashMap::default());
}

/// Forget the reads of the previous program.
pub(crate) fn reset() {
    CHECKS.with(|c| c.borrow_mut().clear());
}

/// The test the read `n` needs, if any. A later pass may have given the
/// variable a version of its own, `x$1`.
pub(crate) fn check_of(n: &py::ExprName) -> Option<Check> {
    if is_flag(n.id.as_str()) {
        return None;
    }
    CHECKS.with(|c| {
        c.borrow()
            .get(&n.range.start())?
            .iter()
            .find(|c| {
                n.id.as_str()
                    .strip_prefix(c.variable.as_str())
                    .is_some_and(|rest| rest.is_empty() || rest.starts_with('$'))
            })
            .cloned()
    })
}

pub(crate) fn flag(variable: &str) -> String {
    format!("{variable}{MARK}")
}

pub(crate) fn is_flag(name: &str) -> bool {
    name.ends_with(MARK)
}

/// The variable `name` is a version of, and its flag.
pub(crate) fn flag_of(name: &str, has: impl Fn(&str) -> bool) -> Option<String> {
    let own = flag(name);
    if has(&own) {
        return Some(own);
    }
    let base = flag(name.rsplit_once('$')?.0);
    has(&base).then_some(base)
}

/// Flag the variables of the program's own statements; `own` tells them,
/// by the module they came from, from the library's.
pub(crate) fn rewrite(
    body: &mut Vec<py::Stmt>,
    origins: &mut Vec<Option<String>>,
    own: impl Fn(Option<&str>) -> bool,
) {
    let Some(first) = origins.iter().position(|o| own(o.as_deref())) else {
        return;
    };
    let mut checks = Vec::new();
    let tracked = module_variables(body, origins, &own);
    let mut flow = Flow::new(&tracked, HashSet::default());
    for (s, origin) in body.iter().zip(origins.iter()) {
        if own(origin.as_deref()) {
            flow.note_needs(std::slice::from_ref(s));
        }
    }
    flow.close_needs();
    for (s, origin) in body.iter().zip(origins.iter()) {
        if own(origin.as_deref()) {
            flow.stmt(s);
        }
    }
    let (found, late) = flow.finish(Kind::Global, &mut checks);
    if !late.is_empty() {
        let mut reads = LateReads {
            late: &late,
            shadowed: Vec::new(),
            kind: Kind::Global,
            checks: &mut checks,
        };
        for (s, origin) in body.iter().zip(origins.iter()) {
            if own(origin.as_deref()) {
                reads.nested_in(s);
            }
        }
    }
    let mut names = Active::default();
    for name in &found {
        names.module.insert(name.clone());
    }
    let marks = Marks {
        flagged: found.clone(),
    };
    let mut out = Vec::with_capacity(body.len());
    let mut out_origins = Vec::with_capacity(origins.len());
    let mut sorted: Vec<&String> = found.iter().collect();
    sorted.sort();
    for (at, (mut s, origin)) in std::mem::take(body)
        .into_iter()
        .zip(std::mem::take(origins))
        .enumerate()
    {
        if at == first {
            for name in &sorted {
                out.push(set(name, false));
                out_origins.push(origin.clone());
            }
        }
        if own(origin.as_deref()) {
            functions(&mut s, &names, &mut checks);
            let made = marks.stmt(s, &[]);
            out_origins.extend(std::iter::repeat_n(origin, made.len()));
            out.extend(made);
        } else {
            out.push(s);
            out_origins.push(origin);
        }
    }
    // The class the local reads raise, when no text named it.
    if checks.iter().any(|(_, c)| c.kind == Kind::Local)
        && !out
            .iter()
            .any(|s| matches!(s, py::Stmt::ClassDef(c) if c.name.as_str() == Kind::Local.class()))
    {
        let class =
            ruff_python_parser::parse_module("class UnboundLocalError(NameError):\n    pass\n")
                .expect("a class parses")
                .into_syntax()
                .body
                .into_iter()
                .next()
                .expect("one class");
        out.insert(first, class);
        out_origins.insert(first, out_origins[first.saturating_sub(1)].clone());
    }
    *body = out;
    *origins = out_origins;
    CHECKS.with(|c| {
        let mut c = c.borrow_mut();
        for (at, check) in checks {
            let here = c.entry(at).or_default();
            if !here.iter().any(|k| k.variable == check.variable) {
                here.push(check);
            }
        }
    });
}

/// The module variables of the program's own statements: what they or a
/// `global` in one of their functions bind, but for a name only a `def`
/// or a class of the module body has.
fn module_variables(
    body: &[py::Stmt],
    origins: &[Option<String>],
    own: &impl Fn(Option<&str>) -> bool,
) -> HashSet<String> {
    let mut out = HashSet::default();
    for (s, origin) in body.iter().zip(origins) {
        let origin = origin.as_deref();
        if !own(origin) {
            continue;
        }
        let mut names = Bound::default();
        match s {
            py::Stmt::FunctionDef(f) => names.0.extend(Scope::of_function(f).declared_globals()),
            py::Stmt::ClassDef(c) => {
                for m in &c.body {
                    if let py::Stmt::FunctionDef(f) = m {
                        names.0.extend(Scope::of_function(f).declared_globals());
                    }
                }
            }
            _ => {
                names.visit_stmt(s);
                names
                    .0
                    .extend(Scope::of_body(std::slice::from_ref(s)).declared_globals());
            }
        }
        out.extend(
            names
                .0
                .into_iter()
                .filter(|n| !shown_in(n, origin).contains('$')),
        );
    }
    for s in body {
        match s {
            py::Stmt::FunctionDef(f) => {
                out.remove(f.name.as_str());
            }
            py::Stmt::ClassDef(c) => {
                out.remove(c.name.as_str());
            }
            _ => {}
        }
    }
    out
}

/// `name` as module `origin` wrote it.
fn shown_in<'n>(name: &'n str, origin: Option<&str>) -> &'n str {
    origin
        .and_then(|m| name.strip_prefix(m)?.strip_prefix('$'))
        .unwrap_or(name)
}

/// What is in reach of a function: the flagged variables of the module
/// and of the bodies around it.
#[derive(Default, Clone)]
struct Active {
    module: HashSet<String>,
    around: HashSet<String>,
}

/// Flag the variables of every function in `s`.
fn functions(s: &mut py::Stmt, around: &Active, checks: &mut Vec<(TextSize, Check)>) {
    match s {
        py::Stmt::FunctionDef(f) => function(f, around, checks),
        py::Stmt::ClassDef(c) => {
            for m in c.body.iter_mut() {
                functions(m, around, checks);
            }
        }
        other => crate::walk::lists(other, &mut |stmts| {
            for s in stmts.iter_mut() {
                functions(s, around, checks);
            }
        }),
    }
}

fn function(f: &mut py::StmtFunctionDef, around: &Active, checks: &mut Vec<(TextSize, Check)>) {
    let scope = Scope::of_function(f);
    let params: HashSet<String> = params_of(f);
    let mut tracked = Bound::default();
    for s in &f.body {
        tracked.visit_stmt(s);
    }
    let mut tracked = tracked.0;
    tracked.extend(params.iter().cloned());
    tracked
        .retain(|n| !n.contains('$') && !scope.globals.contains(n) && !scope.nonlocals.contains(n));
    let mut flow = Flow::new(&tracked, params.clone());
    flow.note_needs(&f.body);
    flow.close_needs();
    for s in &f.body {
        flow.stmt(s);
    }
    let (found, late) = flow.finish(Kind::Local, checks);
    if !late.is_empty() {
        let mut reads = LateReads {
            late: &late,
            shadowed: Vec::new(),
            kind: Kind::Free,
            checks,
        };
        for s in &f.body {
            reads.nested_in(s);
        }
    }
    // A name this body declares is flagged where it belongs.
    let mut flagged = found.clone();
    let mut declared = |names: &mut Vec<py::Identifier>, of: &HashSet<String>| {
        let more: Vec<String> = names
            .iter()
            .filter(|n| of.contains(n.as_str()))
            .map(|n| n.to_string())
            .collect();
        for name in more {
            names.push(py::Identifier::new(flag(&name), Default::default()));
            flagged.insert(name);
        }
    };
    declare(&mut f.body, &mut |s| match s {
        py::Stmt::Global(g) => declared(&mut g.names, &around.module),
        py::Stmt::Nonlocal(n) => declared(&mut n.names, &around.around),
        _ => {}
    });
    let mut inside = around.clone();
    for name in &tracked {
        inside.around.remove(name);
    }
    inside.around.extend(found.iter().cloned());
    for s in f.body.iter_mut() {
        functions(s, &inside, checks);
    }
    if flagged.is_empty() {
        return;
    }
    let marks = Marks { flagged };
    let body = std::mem::take(&mut f.body);
    let mut body: Vec<py::Stmt> = marks.stmts(body.into_iter(), &[]);
    let mut own: Vec<&String> = found.iter().collect();
    own.sort();
    let at = usize::from(crate::lower::docstring(&body).is_some());
    for (i, name) in own.into_iter().enumerate() {
        body.insert(at + i, set(name, params.contains(name)));
    }
    f.body = body.into_iter().collect();
}

/// The `global` and `nonlocal` statements of a body.
fn declare<'s>(body: impl IntoIterator<Item = &'s mut py::Stmt>, f: &mut dyn FnMut(&mut py::Stmt)) {
    for s in body {
        match s {
            py::Stmt::Global(_) | py::Stmt::Nonlocal(_) => f(s),
            other => crate::walk::lists(other, &mut |stmts| declare(stmts.iter_mut(), f)),
        }
    }
}

fn params_of(f: &py::StmtFunctionDef) -> HashSet<String> {
    f.parameters.iter().map(|p| p.name().to_string()).collect()
}

/// `name$bound = value`.
fn set(name: &str, value: bool) -> py::Stmt {
    py::Stmt::Assign(py::StmtAssign {
        node_index: Default::default(),
        range: Default::default(),
        targets: vec![py::Expr::Name(py::ExprName {
            node_index: Default::default(),
            range: Default::default(),
            id: py::name::Name::new(flag(name)),
            ctx: py::ExprContext::Store,
        })],
        value: Box::new(py::Expr::BooleanLiteral(py::ExprBooleanLiteral {
            node_index: Default::default(),
            range: Default::default(),
            value,
        })),
    })
}

/// The names the statements of a body bind, nested bodies' own aside.
#[derive(Default)]
struct Bound(HashSet<String>);

impl<'a> Visitor<'a> for Bound {
    fn visit_stmt(&mut self, s: &'a py::Stmt) {
        match s {
            py::Stmt::FunctionDef(f) => {
                self.0.insert(f.name.to_string());
            }
            py::Stmt::ClassDef(_) => {}
            _ => walk_stmt(self, s),
        }
    }

    fn visit_except_handler(&mut self, h: &'a py::ExceptHandler) {
        let py::ExceptHandler::ExceptHandler(handler) = h;
        if let Some(name) = &handler.name {
            self.0.insert(name.to_string());
        }
        ruff_python_ast::visitor::walk_except_handler(self, h);
    }

    fn visit_expr(&mut self, e: &'a py::Expr) {
        match e {
            py::Expr::Name(n) if !matches!(n.ctx, py::ExprContext::Load) => {
                self.0.insert(n.id.to_string());
            }
            py::Expr::Lambda(_)
            | py::Expr::ListComp(_)
            | py::Expr::SetComp(_)
            | py::Expr::DictComp(_)
            | py::Expr::Generator(_) => {}
            _ => walk_expr(self, e),
        }
    }
}

/// The names of a target, in order.
fn target_names(t: &py::Expr, out: &mut Vec<String>) {
    match t {
        py::Expr::Name(n) => out.push(n.id.to_string()),
        py::Expr::Tuple(t) => t.elts.iter().for_each(|e| target_names(e, out)),
        py::Expr::List(l) => l.elts.iter().for_each(|e| target_names(e, out)),
        py::Expr::Starred(s) => target_names(&s.value, out),
        _ => {}
    }
}

/// The names not bound where the walk stands; `None` where nothing runs.
type State = Option<HashSet<String>>;

fn join(a: State, b: State) -> State {
    match (a, b) {
        (Some(mut a), Some(b)) => {
            a.extend(b);
            Some(a)
        }
        (a, b) => a.or(b),
    }
}

/// The walk over one body.
struct Flow<'t> {
    tracked: &'t HashSet<String>,
    state: State,
    /// For each loop around, what its breaks leave unbound, and how many
    /// `except` clauses were open where it starts.
    loops: Vec<(State, usize)>,
    /// The names the `except` clauses around bind.
    caught: Vec<String>,
    /// Names comprehensions around bind.
    hidden: Vec<HashSet<String>>,
    /// What each function defined in the body reads of it, itself or
    /// through the functions it names.
    needs: HashMap<String, HashSet<String>>,
    reads: Vec<(TextSize, String)>,
    late: HashSet<String>,
}

impl<'t> Flow<'t> {
    fn new(tracked: &'t HashSet<String>, bound: HashSet<String>) -> Self {
        Flow {
            tracked,
            state: Some(tracked.difference(&bound).cloned().collect()),
            loops: Vec::new(),
            caught: Vec::new(),
            hidden: Vec::new(),
            needs: HashMap::default(),
            reads: Vec::new(),
            late: HashSet::default(),
        }
    }

    /// The variables to flag, and those of them nested bodies read.
    fn finish(
        self,
        kind: Kind,
        checks: &mut Vec<(TextSize, Check)>,
    ) -> (HashSet<String>, HashSet<String>) {
        let mut found: HashSet<String> = self.late.clone();
        for (at, name) in self.reads {
            checks.push((
                at,
                Check {
                    kind,
                    shown: name.rsplit('$').next().unwrap_or(&name).to_string(),
                    variable: name.clone(),
                },
            ));
            found.insert(name);
        }
        (found, self.late)
    }

    fn note_needs(&mut self, stmts: &[py::Stmt]) {
        for s in stmts {
            match s {
                py::Stmt::FunctionDef(f) => {
                    let free = read_by(&Scope::of_function(f));
                    self.needs
                        .entry(f.name.to_string())
                        .or_default()
                        .extend(free);
                }
                py::Stmt::ClassDef(c) => {
                    let mut free: HashSet<String> = HashSet::default();
                    for b in c.bases() {
                        if let py::Expr::Name(n) = b {
                            free.insert(n.id.to_string());
                        }
                    }
                    for m in &c.body {
                        if let py::Stmt::FunctionDef(f) = m {
                            free.extend(read_by(&Scope::of_function(f)));
                        }
                    }
                    self.needs
                        .entry(c.name.to_string())
                        .or_default()
                        .extend(free);
                }
                other => {
                    let mut inner = Vec::new();
                    each_list(other, &mut |stmts| inner.push(stmts));
                    for stmts in inner {
                        self.note_needs(stmts);
                    }
                }
            }
        }
    }

    /// What a function needs, with what the functions it names need.
    fn close_needs(&mut self) {
        let names: Vec<String> = self.needs.keys().cloned().collect();
        let mut closed = HashMap::default();
        for name in names {
            let mut seen: HashSet<&str> = HashSet::default();
            let mut work = vec![name.as_str()];
            let mut all: HashSet<String> = HashSet::default();
            while let Some(at) = work.pop() {
                if !seen.insert(at) {
                    continue;
                }
                for n in &self.needs[at] {
                    if let Some((key, _)) = self.needs.get_key_value(n) {
                        work.push(key);
                    }
                    if self.tracked.contains(n) {
                        all.insert(n.clone());
                    }
                }
            }
            closed.insert(name, all);
        }
        self.needs = closed;
    }

    fn is_hidden(&self, name: &str) -> bool {
        self.hidden.iter().any(|h| h.contains(name))
    }

    fn load(&mut self, name: &str, at: TextSize) {
        if self.is_hidden(name) {
            return;
        }
        if let Some(state) = &mut self.state
            && state.remove(name)
        {
            self.reads.push((at, name.to_string()));
        }
        self.reach(name);
    }

    /// `name` may be called from here on.
    fn reach(&mut self, name: &str) {
        if let (Some(state), Some(needs)) = (&self.state, self.needs.get(name)) {
            self.late
                .extend(needs.iter().filter(|n| state.contains(*n)).cloned());
        }
    }

    /// A nested body made here reads `free`.
    fn captured(&mut self, free: &HashSet<String>) {
        for name in free {
            if self.is_hidden(name) {
                continue;
            }
            if self.state.as_ref().is_some_and(|s| s.contains(name)) {
                self.late.insert(name.clone());
            }
            self.reach(name);
        }
    }

    fn store(&mut self, name: &str) {
        if let Some(state) = &mut self.state {
            state.remove(name);
        }
    }

    fn unbind(&mut self, name: &str) {
        if let Some(state) = &mut self.state
            && self.tracked.contains(name)
        {
            state.insert(name.to_string());
        }
    }

    fn target(&mut self, t: &py::Expr) {
        match t {
            py::Expr::Name(n) => self.store(n.id.as_str()),
            py::Expr::Tuple(t) => t.elts.iter().for_each(|e| self.target(e)),
            py::Expr::List(l) => l.elts.iter().for_each(|e| self.target(e)),
            py::Expr::Starred(s) => self.target(&s.value),
            other => self.visit_expr(other),
        }
    }

    /// `f` where it may not run: what it binds is not bound after.
    fn maybe(&mut self, f: impl FnOnce(&mut Self)) {
        let before = self.state.clone();
        f(self);
        self.state = before;
    }

    fn body(&mut self, stmts: &[py::Stmt]) {
        for s in stmts {
            self.stmt(s);
        }
    }

    fn enter_loop(&mut self, stmts: &[py::Stmt]) {
        let mut gone = HashSet::default();
        unbound_in(stmts, &mut gone);
        for name in gone {
            self.unbind(&name);
        }
    }

    fn stmt(&mut self, s: &py::Stmt) {
        if self.state.is_none() {
            return;
        }
        match s {
            py::Stmt::Assign(a) => {
                self.visit_expr(&a.value);
                a.targets.iter().for_each(|t| self.target(t));
            }
            py::Stmt::AugAssign(a) => {
                if let py::Expr::Name(n) = &*a.target {
                    self.load(n.id.as_str(), n.range.start());
                } else {
                    self.visit_expr(&a.target);
                }
                self.visit_expr(&a.value);
                self.target(&a.target);
            }
            py::Stmt::AnnAssign(a) => {
                if let Some(v) = &a.value {
                    self.visit_expr(v);
                    self.target(&a.target);
                }
            }
            py::Stmt::For(f) => {
                self.visit_expr(&f.iter);
                self.enter_loop(&f.body);
                let head = self.state.clone();
                self.loops.push((None, self.caught.len()));
                self.target(&f.target);
                self.body(&f.body);
                let (breaks, _) = self.loops.pop().expect("this loop");
                self.state = join(self.state.take(), head);
                self.body(&f.orelse);
                self.state = join(self.state.take(), breaks);
            }
            py::Stmt::While(w) => {
                self.enter_loop(&w.body);
                self.visit_expr(&w.test);
                let done = if truth(&w.test) == Some(true) {
                    None
                } else {
                    self.state.clone()
                };
                self.loops.push((None, self.caught.len()));
                self.body(&w.body);
                let (breaks, _) = self.loops.pop().expect("this loop");
                self.state = done;
                self.body(&w.orelse);
                self.state = join(self.state.take(), breaks);
            }
            py::Stmt::If(i) => {
                self.visit_expr(&i.test);
                let mut after: State = None;
                let mut past = self.state.clone();
                match truth(&i.test) {
                    Some(true) => past = None,
                    Some(false) => self.state = None,
                    None => {}
                }
                self.body(&i.body);
                after = join(after, self.state.take());
                for clause in &i.elif_else_clauses {
                    self.state = past.take();
                    if let Some(test) = &clause.test {
                        self.visit_expr(test);
                        past = self.state.clone();
                    }
                    self.body(&clause.body);
                    after = join(after, self.state.take());
                }
                self.state = join(after, past);
            }
            py::Stmt::With(w) => {
                let mut swallows = false;
                for item in &w.items {
                    self.visit_expr(&item.context_expr);
                    if let Some(t) = &item.optional_vars {
                        self.target(t);
                    }
                    swallows |= !matches!(&item.context_expr, py::Expr::Call(c)
                        if matches!(&*c.func, py::Expr::Name(n) if n.id.as_str() == "open"));
                }
                self.enter_loop(&w.body);
                let before = self.state.clone();
                self.body(&w.body);
                if swallows {
                    self.state = join(self.state.take(), before);
                }
            }
            py::Stmt::Try(t) => {
                self.enter_loop(&t.body);
                let entry = self.state.clone();
                self.body(&t.body);
                self.body(&t.orelse);
                let mut after = self.state.take();
                for h in &t.handlers {
                    let py::ExceptHandler::ExceptHandler(h) = h;
                    self.state = entry.clone();
                    if let Some(kind) = &h.type_ {
                        self.visit_expr(kind);
                    }
                    if let Some(name) = &h.name {
                        self.store(name.as_str());
                        self.caught.push(name.to_string());
                    }
                    self.body(&h.body);
                    if let Some(name) = &h.name {
                        self.caught.pop();
                        self.unbind(name.as_str());
                    }
                    after = join(after, self.state.take());
                }
                if t.finalbody.is_empty() {
                    self.state = after;
                    return;
                }
                // It runs whichever way the rest was left; what follows it
                // runs only when the rest went through.
                let mut start = join(entry, after.clone()).unwrap_or_default();
                let mut gone = HashSet::default();
                for h in &t.handlers {
                    let py::ExceptHandler::ExceptHandler(h) = h;
                    unbound_in(&h.body, &mut gone);
                }
                unbound_in(&t.orelse, &mut gone);
                start.extend(gone.into_iter().filter(|n| self.tracked.contains(n)));
                let began = start.clone();
                self.state = Some(start);
                self.body(&t.finalbody);
                self.state = match (after, self.state.take()) {
                    (Some(mut after), Some(end)) => {
                        after.retain(|n| end.contains(n) || !began.contains(n));
                        after.extend(end.difference(&began).cloned());
                        Some(after)
                    }
                    _ => None,
                };
            }
            py::Stmt::FunctionDef(f) => {
                for d in &f.decorator_list {
                    self.visit_expr(&d.expression);
                }
                for p in f.parameters.iter_non_variadic_params() {
                    if let Some(d) = &p.default {
                        self.visit_expr(d);
                    }
                }
                self.store(f.name.as_str());
            }
            py::Stmt::ClassDef(c) => {
                for d in &c.decorator_list {
                    self.visit_expr(&d.expression);
                }
                for b in c.bases() {
                    self.visit_expr(b);
                }
                self.hidden.push(HashSet::default());
                for s in &c.body {
                    match s {
                        py::Stmt::FunctionDef(f) => {
                            for p in f.parameters.iter_non_variadic_params() {
                                if let Some(d) = &p.default {
                                    self.visit_expr(d);
                                }
                            }
                        }
                        py::Stmt::Assign(a) => {
                            self.visit_expr(&a.value);
                            let mut names = Vec::new();
                            a.targets.iter().for_each(|t| target_names(t, &mut names));
                            self.hidden.last_mut().expect("the class").extend(names);
                        }
                        py::Stmt::AnnAssign(a) => {
                            if let Some(v) = &a.value {
                                self.visit_expr(v);
                                let mut names = Vec::new();
                                target_names(&a.target, &mut names);
                                self.hidden.last_mut().expect("the class").extend(names);
                            }
                        }
                        _ => {}
                    }
                }
                self.hidden.pop();
            }
            py::Stmt::Delete(d) => {
                for t in &d.targets {
                    if let py::Expr::Name(n) = t {
                        self.load(n.id.as_str(), n.range.start());
                        self.unbind(n.id.as_str());
                    } else {
                        self.visit_expr(t);
                    }
                }
            }
            py::Stmt::Return(r) => {
                if let Some(v) = &r.value {
                    self.visit_expr(v);
                }
                self.state = None;
            }
            py::Stmt::Raise(r) => {
                for e in r.exc.iter().chain(&r.cause) {
                    self.visit_expr(e);
                }
                self.state = None;
            }
            py::Stmt::Break(_) => {
                let open = self.loops.last().map_or(0, |(_, open)| *open);
                let caught = std::mem::take(&mut self.caught);
                for name in &caught[open.min(caught.len())..] {
                    self.unbind(name);
                }
                self.caught = caught;
                let here = self.state.take();
                if let Some((breaks, _)) = self.loops.last_mut() {
                    *breaks = join(breaks.take(), here);
                }
            }
            py::Stmt::Continue(_) => self.state = None,
            py::Stmt::Assert(a) => {
                self.visit_expr(&a.test);
                if let Some(m) = &a.msg {
                    self.maybe(|f| f.visit_expr(m));
                }
            }
            py::Stmt::Expr(e) => self.visit_expr(&e.value),
            py::Stmt::Match(m) => {
                self.visit_expr(&m.subject);
                let before = self.state.clone();
                let mut after = before.clone();
                for case in &m.cases {
                    self.state = before.clone();
                    let mut names = Bound::default();
                    names.visit_pattern(&case.pattern);
                    for n in names.0 {
                        self.store(&n);
                    }
                    self.body(&case.body);
                    after = join(after, self.state.take());
                }
                self.state = after;
            }
            _ => {}
        }
    }

    fn comprehension(
        &mut self,
        generators: &[py::Comprehension],
        values: &[&py::Expr],
        deferred: Option<&HashSet<String>>,
    ) {
        let Some((first, rest)) = generators.split_first() else {
            return;
        };
        self.visit_expr(&first.iter);
        if let Some(free) = deferred {
            self.captured(free);
            return;
        }
        let mut names = Vec::new();
        for g in generators {
            target_names(&g.target, &mut names);
        }
        self.hidden.push(names.into_iter().collect());
        self.maybe(|f| {
            for cond in &first.ifs {
                f.visit_expr(cond);
            }
            for g in rest {
                f.visit_expr(&g.iter);
                for cond in &g.ifs {
                    f.visit_expr(cond);
                }
            }
            for v in values {
                f.visit_expr(v);
            }
        });
        self.hidden.pop();
    }
}

impl<'a> Visitor<'a> for Flow<'_> {
    fn visit_expr(&mut self, e: &'a py::Expr) {
        match e {
            py::Expr::Name(n) => match n.ctx {
                py::ExprContext::Load => self.load(n.id.as_str(), n.range.start()),
                _ => self.store(n.id.as_str()),
            },
            py::Expr::BoolOp(b) => {
                let (first, rest) = b.values.split_first().expect("an operand");
                self.visit_expr(first);
                self.maybe(|f| rest.iter().for_each(|v| f.visit_expr(v)));
            }
            py::Expr::Compare(c) => {
                self.visit_expr(&c.left);
                let (first, rest) = c.comparators.split_first().expect("an operand");
                self.visit_expr(first);
                self.maybe(|f| rest.iter().for_each(|v| f.visit_expr(v)));
            }
            py::Expr::If(i) => {
                self.visit_expr(&i.test);
                self.maybe(|f| f.visit_expr(&i.body));
                self.maybe(|f| f.visit_expr(&i.orelse));
            }
            py::Expr::Lambda(l) => {
                if let Some(ps) = &l.parameters {
                    for p in ps.iter_non_variadic_params() {
                        if let Some(d) = &p.default {
                            self.visit_expr(d);
                        }
                    }
                }
                let free = Scope::of_lambda(l).free;
                self.captured(&free);
            }
            py::Expr::Generator(g) => {
                let free = Scope::of_generator(g).free;
                self.comprehension(&g.generators, &[&g.elt], Some(&free));
            }
            py::Expr::ListComp(c) => self.comprehension(&c.generators, &[&c.elt], None),
            py::Expr::SetComp(c) => self.comprehension(&c.generators, &[&c.elt], None),
            py::Expr::DictComp(c) => {
                let mut values: Vec<&py::Expr> = c.key.as_deref().into_iter().collect();
                values.push(&c.value);
                self.comprehension(&c.generators, &values, None);
            }
            _ => walk_expr(self, e),
        }
    }
}

/// What a function reads of what is around it, the methods of its classes
/// included.
fn read_by(scope: &Scope) -> HashSet<String> {
    let mut out = scope.free.clone();
    for (_, m) in &scope.methods {
        out.extend(read_by(m));
    }
    for (_, child) in &scope.children {
        if !child.methods.is_empty() {
            out.extend(read_by(child));
        }
    }
    out
}

/// Whether a test is a constant one way.
fn truth(test: &py::Expr) -> Option<bool> {
    match test {
        py::Expr::BooleanLiteral(b) => Some(b.value),
        py::Expr::NumberLiteral(n) => match &n.value {
            py::Number::Int(i) => Some(i.as_i64() != Some(0)),
            _ => None,
        },
        _ => None,
    }
}

/// Each statement list directly inside `s`, but for a function's or a
/// class's own.
fn each_list<'s>(s: &'s py::Stmt, f: &mut dyn FnMut(&'s [py::Stmt])) {
    match s {
        py::Stmt::If(i) => {
            f(&i.body);
            i.elif_else_clauses.iter().for_each(|c| f(&c.body));
        }
        py::Stmt::For(l) => {
            f(&l.body);
            f(&l.orelse);
        }
        py::Stmt::While(w) => {
            f(&w.body);
            f(&w.orelse);
        }
        py::Stmt::With(w) => f(&w.body),
        py::Stmt::Try(t) => {
            f(&t.body);
            for h in &t.handlers {
                let py::ExceptHandler::ExceptHandler(h) = h;
                f(&h.body);
            }
            f(&t.orelse);
            f(&t.finalbody);
        }
        py::Stmt::Match(m) => m.cases.iter().for_each(|c| f(&c.body)),
        _ => {}
    }
}

/// The names the statements delete, or bind in an `except` clause, which
/// unbinds its name when it ends.
fn unbound_in(stmts: &[py::Stmt], out: &mut HashSet<String>) {
    for s in stmts {
        match s {
            py::Stmt::Delete(d) => {
                for t in &d.targets {
                    if let py::Expr::Name(n) = t {
                        out.insert(n.id.to_string());
                    }
                }
            }
            py::Stmt::Try(t) => {
                for h in &t.handlers {
                    let py::ExceptHandler::ExceptHandler(h) = h;
                    out.extend(h.name.iter().map(|n| n.to_string()));
                }
            }
            _ => {}
        }
        let mut inner = Vec::new();
        each_list(s, &mut |stmts| inner.push(stmts));
        for stmts in inner {
            unbound_in(stmts, out);
        }
    }
}

/// The reads of `late` names in the bodies nested in a statement.
struct LateReads<'n, 'c> {
    late: &'n HashSet<String>,
    /// For each body around, the names that are its own.
    shadowed: Vec<HashSet<String>>,
    kind: Kind,
    checks: &'c mut Vec<(TextSize, Check)>,
}

impl LateReads<'_, '_> {
    fn nested_in(&mut self, s: &py::Stmt) {
        self.visit_stmt(s);
    }

    fn inside(&mut self, own: HashSet<String>, f: impl FnOnce(&mut Self)) {
        self.shadowed.push(own);
        f(self);
        self.shadowed.pop();
    }

    fn read(&mut self, n: &py::ExprName) {
        let name = n.id.as_str();
        if self.shadowed.is_empty()
            || !self.late.contains(name)
            || self.shadowed.iter().any(|s| s.contains(name))
        {
            return;
        }
        self.checks.push((
            n.range.start(),
            Check {
                variable: name.to_string(),
                kind: self.kind,
                shown: name.rsplit('$').next().unwrap_or(name).to_string(),
            },
        ));
    }
}

impl<'a> Visitor<'a> for LateReads<'_, '_> {
    fn visit_stmt(&mut self, s: &'a py::Stmt) {
        match s {
            py::Stmt::FunctionDef(f) => {
                for p in f.parameters.iter_non_variadic_params() {
                    if let Some(d) = &p.default {
                        self.visit_expr(d);
                    }
                }
                let scope = Scope::of_function(f);
                let mut own: HashSet<String> = scope.bound.clone();
                own.extend(params_of(f));
                match self.kind {
                    Kind::Global => {
                        for n in &scope.globals {
                            own.remove(n);
                        }
                    }
                    _ => own.extend(scope.globals.iter().cloned()),
                }
                self.inside(own, |r| f.body.iter().for_each(|s| r.visit_stmt(s)));
            }
            py::Stmt::AugAssign(a) => {
                if let py::Expr::Name(n) = &*a.target {
                    self.read(n);
                }
                walk_stmt(self, s);
            }
            _ => walk_stmt(self, s),
        }
    }

    fn visit_expr(&mut self, e: &'a py::Expr) {
        match e {
            py::Expr::Name(n) => {
                if n.ctx == py::ExprContext::Load {
                    self.read(n);
                }
            }
            py::Expr::Lambda(l) => {
                let own = l
                    .parameters
                    .iter()
                    .flat_map(|ps| ps.iter())
                    .map(|p| p.name().to_string())
                    .collect();
                self.inside(own, |r| r.visit_expr(&l.body));
            }
            py::Expr::Generator(g) => {
                let mut names = Vec::new();
                for g in &g.generators {
                    target_names(&g.target, &mut names);
                }
                self.inside(names.into_iter().collect(), |r| walk_expr(r, e));
            }
            py::Expr::ListComp(py::ExprListComp { generators, .. })
            | py::Expr::SetComp(py::ExprSetComp { generators, .. })
            | py::Expr::DictComp(py::ExprDictComp { generators, .. })
                if !self.shadowed.is_empty() =>
            {
                let mut names = Vec::new();
                for g in generators {
                    target_names(&g.target, &mut names);
                }
                self.inside(names.into_iter().collect(), |r| walk_expr(r, e));
            }
            _ => walk_expr(self, e),
        }
    }
}

/// Sets the flags of `flagged` where one body binds and unbinds them.
struct Marks {
    flagged: HashSet<String>,
}

impl Marks {
    fn bind(&self, names: Vec<String>) -> Vec<py::Stmt> {
        let mut seen = HashSet::default();
        names
            .into_iter()
            .filter(|n| self.flagged.contains(n) && seen.insert(n.clone()))
            .map(|n| set(&n, true))
            .collect()
    }

    /// `caught` has the names bound by the `except` clauses between here
    /// and the nearest loop.
    fn stmts(&self, body: impl Iterator<Item = py::Stmt>, caught: &[String]) -> Vec<py::Stmt> {
        body.flat_map(|s| self.stmt(s, caught)).collect()
    }

    fn inside(&self, body: &mut py::Suite, caught: &[String], head: Vec<py::Stmt>) {
        let old = std::mem::take(body);
        *body = head
            .into_iter()
            .chain(self.stmts(old.into_iter(), caught))
            .collect();
    }

    fn stmt(&self, mut s: py::Stmt, caught: &[String]) -> Vec<py::Stmt> {
        if self.flagged.is_empty() {
            return vec![s];
        }
        let mut names = Vec::new();
        match &mut s {
            py::Stmt::Assign(a) => a.targets.iter().for_each(|t| target_names(t, &mut names)),
            py::Stmt::AugAssign(a) => target_names(&a.target, &mut names),
            py::Stmt::AnnAssign(a) if a.value.is_some() => target_names(&a.target, &mut names),
            py::Stmt::FunctionDef(f) => names.push(f.name.to_string()),
            py::Stmt::For(f) => {
                target_names(&f.target, &mut names);
                let head = self.bind(std::mem::take(&mut names));
                self.inside(&mut f.body, &[], head);
                self.inside(&mut f.orelse, caught, Vec::new());
            }
            py::Stmt::While(w) => {
                self.inside(&mut w.body, &[], Vec::new());
                self.inside(&mut w.orelse, caught, Vec::new());
            }
            py::Stmt::With(w) => {
                for item in &w.items {
                    if let Some(t) = &item.optional_vars {
                        target_names(t, &mut names);
                    }
                }
                let head = self.bind(std::mem::take(&mut names));
                self.inside(&mut w.body, caught, head);
            }
            py::Stmt::Try(t) => {
                self.inside(&mut t.body, caught, Vec::new());
                for h in t.handlers.iter_mut() {
                    let py::ExceptHandler::ExceptHandler(h) = h;
                    let own = h
                        .name
                        .iter()
                        .map(|n| n.to_string())
                        .filter(|n| self.flagged.contains(n))
                        .collect::<Vec<_>>();
                    let mut within = caught.to_vec();
                    within.extend(own.iter().cloned());
                    let head = self.bind(own.clone());
                    self.inside(&mut h.body, &within, head);
                    let leaves = matches!(
                        h.body.last(),
                        Some(
                            py::Stmt::Return(_)
                                | py::Stmt::Raise(_)
                                | py::Stmt::Break(_)
                                | py::Stmt::Continue(_)
                        )
                    );
                    if !leaves {
                        h.body.extend(own.iter().map(|n| set(n, false)));
                    }
                }
                self.inside(&mut t.orelse, caught, Vec::new());
                self.inside(&mut t.finalbody, caught, Vec::new());
            }
            py::Stmt::Break(_) | py::Stmt::Continue(_) => {
                let mut out: Vec<py::Stmt> = caught.iter().map(|n| set(n, false)).collect();
                out.push(s);
                return out;
            }
            py::Stmt::Delete(d) if d.targets.iter().any(|t| matches!(t, py::Expr::Name(_))) => {
                return self.delete(d);
            }
            other => crate::walk::lists(other, &mut |stmts| self.inside(stmts, caught, Vec::new())),
        }
        let after = self.bind(names);
        std::iter::once(s).chain(after).collect()
    }

    /// `del x` reads `x`, which raises when it is unbound, and clears its
    /// flag.
    fn delete(&self, d: &mut py::StmtDelete) -> Vec<py::Stmt> {
        let mut out = Vec::new();
        for t in std::mem::take(&mut d.targets) {
            let py::Expr::Name(mut n) = t else {
                out.push(py::Stmt::Delete(py::StmtDelete {
                    node_index: Default::default(),
                    range: d.range,
                    targets: vec![t],
                }));
                continue;
            };
            let name = n.id.to_string();
            n.ctx = py::ExprContext::Load;
            out.push(py::Stmt::Expr(py::StmtExpr {
                node_index: Default::default(),
                range: d.range,
                value: Box::new(py::Expr::Name(n)),
            }));
            if self.flagged.contains(&name) {
                out.push(set(&name, false));
            }
        }
        out
    }
}
