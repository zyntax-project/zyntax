//! Containers written with values of another kind than they were made
//! with. A list, dict or set takes one kind from where it is made, which
//! is what lets it be stored unboxed; a write of another kind is found
//! when the write is lowered, and the program is read again with every
//! expression that makes a container the write may reach wrapped in
//! [`WIDENED`], which makes one of dynamic values.
//!
//! What a write may reach is decided from the syntax alone: names,
//! fields, parameters and results that may hold the same object are one
//! node, and a container has one node for all it holds.

use ruff_python_ast as py;
use ruff_python_ast::visitor::transformer::{Transformer, walk_expr, walk_stmt};
use ruff_python_ast::visitor::{self, Visitor};
use ruff_text_size::{Ranged, TextRange};
use rustc_hash::{FxHashMap as HashMap, FxHashSet as HashSet};
use std::cell::RefCell;

use crate::types::{self, Ty};

/// The builtin a container made wide goes through.
pub(crate) const WIDENED: &str = "__widened__";

/// A place in the program: its file, and the range there.
pub(crate) type Place = (u32, u32, u32);

fn place(file: u32, range: TextRange) -> Place {
    (file, range.start().to_u32(), range.end().to_u32())
}

thread_local! {
    /// The containers the lowering found written with another kind.
    static WRITTEN: RefCell<HashSet<Place>> = RefCell::new(HashSet::default());
    /// The containers written with a value whose kind the lowering does
    /// not know, and the kinds they hold: one of any kind when that is
    /// not known either.
    static UNSURE: RefCell<HashMap<(Place, Part), u16>> = RefCell::new(HashMap::default());
    /// Where a container of one kind is made.
    static MADE: RefCell<HashSet<Place>> = RefCell::new(HashSet::default());
}

/// What of a container is written.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Part {
    Key,
    Item,
}

/// The kinds of value a syntax says.
mod kind {
    pub(super) const INT: u16 = 1;
    pub(super) const FLOAT: u16 = 2;
    pub(super) const BOOL: u16 = 4;
    pub(super) const STR: u16 = 8;
    pub(super) const NONE: u16 = 16;
    pub(super) const LIST: u16 = 32;
    pub(super) const TUPLE: u16 = 64;
    pub(super) const DICT: u16 = 128;
    pub(super) const SET: u16 = 256;
    pub(super) const HAS_METHODS: u16 = STR | LIST | TUPLE | DICT | SET;
}

/// The kind a slot of type `ty` holds, where syntax may tell another.
fn kind_of(ty: Ty) -> Option<u16> {
    Some(match ty {
        Ty::Int => kind::INT,
        Ty::Float => kind::FLOAT,
        Ty::Bool => kind::BOOL,
        Ty::Str => kind::STR,
        Ty::List(_) => kind::LIST,
        Ty::Tuple(_) => kind::TUPLE,
        Ty::Dict(_) => kind::DICT,
        Ty::Set(_) => kind::SET,
        _ => return None,
    })
}

/// The kinds a slot is widened from on the syntax alone. A container of
/// containers keeps its kind, which the code that reads it is typed by:
/// what the syntax says may be written there is often of another branch.
const PLAIN: u16 = kind::INT | kind::FLOAT | kind::BOOL | kind::STR;

/// Note a write into `receiver`, whose type is not known.
pub(crate) fn note_dynamic(receiver: &py::Expr) {
    let at = place(crate::lower::current_file(), receiver.range());
    UNSURE.with(|u| {
        u.borrow_mut().entry((at, Part::Item)).or_insert(0);
    });
}

/// Note that `e` makes a container of one kind, if it does.
pub(crate) fn note_made(e: &py::Expr, ty: Ty) {
    if let Ty::List(_) | Ty::Dict(_) | Ty::Set(_) = ty
        && !matches!(e, py::Expr::Name(_) | py::Expr::Attribute(_))
        && widened(ty) != ty
    {
        let at = place(crate::lower::current_file(), e.range());
        MADE.with(|m| m.borrow_mut().insert(at));
    }
}

/// Note a write into `receiver`, whose slots are of type `slot`, of a
/// value of type `value`.
pub(crate) fn note_write(receiver: &py::Expr, slot: Ty, value: Ty) {
    note(receiver, Part::Item, slot, value);
}

/// [`note_write`] of a dict's key.
pub(crate) fn note_key(receiver: &py::Expr, slot: Ty, key: Ty) {
    note(receiver, Part::Key, slot, key);
}

fn note(receiver: &py::Expr, part: Part, slot: Ty, value: Ty) {
    let at = place(crate::lower::current_file(), receiver.range());
    if value == Ty::Object {
        if let Some(kind) = kind_of(slot).filter(|k| k & PLAIN != 0) {
            UNSURE.with(|u| u.borrow_mut().insert((at, part), kind));
        }
    } else if !admits(slot, value) {
        WRITTEN.with(|w| w.borrow_mut().insert(at));
    }
}

/// Forget what an earlier program noted.
pub(crate) fn reset() {
    WRITTEN.with(|w| w.borrow_mut().clear());
    UNSURE.with(|u| u.borrow_mut().clear());
    MADE.with(|m| m.borrow_mut().clear());
}

/// Take the containers written with a value of no known kind for written
/// with another one, where the program shows them given one.
pub(crate) fn settle(body: &[py::Stmt], file_of: &dyn Fn(usize) -> u32) {
    let unsure = UNSURE.with(|u| std::mem::take(&mut *u.borrow_mut()));
    let made = MADE.with(|m| std::mem::take(&mut *m.borrow_mut()));
    if unsure.is_empty() || made.is_empty() {
        return;
    }
    let places: HashSet<Place> = unsure.keys().map(|(at, _)| *at).collect();
    let mut graph = Graph::read(body, &places, file_of);
    // Only a container made of one kind has one to lose.
    let sites = std::mem::take(&mut graph.sites);
    let typed: HashSet<u32> = sites
        .into_iter()
        .filter(|(_, at, _)| made.contains(at))
        .map(|(.., n)| graph.find(n))
        .collect();
    for (at, n) in std::mem::take(&mut graph.hit) {
        let root = graph.find(n);
        if !typed.contains(&root) {
            continue;
        }
        let other = [Part::Key, Part::Item].into_iter().any(|part| {
            let Some(holds) = unsure.get(&(at, part)).copied() else {
                return false;
            };
            let held = match part {
                Part::Key => graph.keyed(root),
                Part::Item => graph.holds(root),
            };
            let held = graph.find(held);
            let given = graph.kinds.get(&held).copied().unwrap_or(0);
            if holds == 0 {
                given.count_ones() > 1
            } else {
                given & !holds != 0
            }
        });
        if other {
            WRITTEN.with(|w| w.borrow_mut().insert(at));
        }
    }
}

/// The containers written with another kind, as noted since the last
/// call.
pub(crate) fn take_written() -> HashSet<Place> {
    WRITTEN.with(|w| std::mem::take(&mut *w.borrow_mut()))
}

/// Whether a slot of type `slot` holds a value of type `value` as it is.
fn admits(slot: Ty, value: Ty) -> bool {
    match (slot, value) {
        (Ty::Object | Ty::Unknown, _) | (_, Ty::Unknown) => true,
        (Ty::List(a), Ty::List(b)) => admits(a.ty(), b.ty()),
        (a, b) => a == b || a.join(b) == a,
    }
}

/// `ty` with dynamic contents, when it is a container.
pub(crate) fn widened(ty: Ty) -> Ty {
    match ty {
        Ty::List(e) if e.code().is_none() => Ty::List(types::Elem::Object),
        Ty::Dict(_) => types::dynamic_dict(),
        Ty::Set(k) => types::set_of(Ty::Object, types::set_shape(k).1),
        _ => ty,
    }
}

/// Wrap what makes the containers at `written`, and take away the
/// annotations that would give them one kind.
pub(crate) fn rewrite(
    body: &mut [py::Stmt],
    written: &HashSet<Place>,
    file_of: &dyn Fn(usize) -> u32,
) {
    let mut graph = Graph::read(body, written, file_of);
    let hit = std::mem::take(&mut graph.hit);
    let roots: HashSet<u32> = hit.into_iter().map(|(_, n)| graph.find(n)).collect();
    let sites = std::mem::take(&mut graph.sites);
    let typed = std::mem::take(&mut graph.typed);
    let marks = Marks {
        sites: sites
            .into_iter()
            .filter(|(.., n)| roots.contains(&graph.find(*n)))
            .map(|(at, ..)| at)
            .collect(),
        typed: typed
            .into_iter()
            .filter(|(_, n)| {
                // The annotation of a container names what it holds too.
                let mut level = vec![graph.find(*n)];
                for _ in 0..8 {
                    if level.iter().any(|n| roots.contains(n)) {
                        return true;
                    }
                    let inner: Vec<u32> = level
                        .iter()
                        .flat_map(|n| {
                            let parts = graph.parts.get(n).into_iter().flatten();
                            graph.elem.get(n).into_iter().chain(parts).copied()
                        })
                        .collect();
                    level = inner.into_iter().map(|n| graph.find(n)).collect();
                }
                false
            })
            .map(|(at, _)| at)
            .collect(),
    };
    for s in body.iter_mut() {
        marks.visit_stmt(s);
    }
}

fn address<T>(x: &T) -> usize {
    std::ptr::from_ref(x) as usize
}

/// The expressions to wrap and the annotations to drop, by address.
struct Marks {
    sites: HashSet<usize>,
    typed: HashSet<usize>,
}

impl Marks {
    fn open(&self, annotation: &mut py::Expr) {
        if self.typed.contains(&address(annotation)) {
            *annotation = name("Any", annotation.range());
        }
    }
}

fn name(id: &str, range: TextRange) -> py::Expr {
    py::Expr::Name(py::ExprName {
        node_index: Default::default(),
        range,
        id: py::name::Name::new(id),
        ctx: py::ExprContext::Load,
    })
}

impl Transformer for Marks {
    fn visit_stmt(&self, s: &mut py::Stmt) {
        match s {
            py::Stmt::FunctionDef(f) => {
                if let Some(r) = &mut f.returns {
                    self.open(r);
                }
            }
            py::Stmt::AnnAssign(a) => self.open(&mut a.annotation),
            _ => {}
        }
        walk_stmt(self, s);
    }

    fn visit_parameter(&self, p: &mut py::Parameter) {
        if let Some(a) = &mut p.annotation {
            self.open(a);
        }
    }

    fn visit_expr(&self, e: &mut py::Expr) {
        let wraps = self.sites.contains(&address(e));
        walk_expr(self, e);
        if wraps {
            let range = e.range();
            let made = std::mem::replace(e, name(WIDENED, range));
            let func = std::mem::replace(e, name(WIDENED, range));
            *e = py::Expr::Call(py::ExprCall {
                node_index: Default::default(),
                range_start: range.start(),
                func: Box::new(func),
                arguments: py::Arguments {
                    range,
                    node_index: Default::default(),
                    args: Box::new([made]),
                    keywords: Default::default(),
                },
            });
        }
    }
}

#[derive(Default)]
struct Scope {
    outer: Option<usize>,
    bound: HashSet<String>,
}

struct Function {
    scope: usize,
    /// The class a method is of.
    class: Option<String>,
    params: Vec<String>,
    result: u32,
}

/// A call of a method some class of the program has, bound once what the
/// receiver stands for is known.
struct MethodCall {
    receiver: u32,
    /// The methods it may reach and has not been bound to.
    ids: Vec<usize>,
    args: Vec<u32>,
    named: Vec<(String, u32)>,
    result: u32,
}

struct Graph<'a> {
    written: &'a HashSet<Place>,
    file: u32,
    parent: Vec<u32>,
    /// What the container a root stands for holds.
    elem: HashMap<u32, u32>,
    key: HashMap<u32, u32>,
    /// What each place of a tuple holds, where the program takes it apart
    /// by place alone. A root has these or `elem`, never both.
    parts: HashMap<u32, Vec<u32>>,
    /// The roots whose `parts` are those read so far, of a tuple that may
    /// have more.
    open: HashSet<u32>,
    names: HashMap<(usize, String), u32>,
    fields: HashMap<String, u32>,
    scopes: Vec<Scope>,
    functions: Vec<Function>,
    by_name: HashMap<(usize, String), usize>,
    methods: HashMap<String, Vec<usize>>,
    classes: HashMap<String, Vec<String>>,
    /// The names of the comprehensions and lambdas being read.
    inner: Vec<HashMap<String, u32>>,
    /// The expressions that make a container.
    sites: Vec<(usize, Place, u32)>,
    /// The containers written with another kind, and where.
    hit: Vec<(Place, u32)>,
    /// The kinds of value each root may stand for, as far as syntax says.
    kinds: HashMap<u32, u16>,
    /// The classes of the instances each root may stand for.
    instances: HashMap<u32, Vec<String>>,
    calls: Vec<MethodCall>,
    /// The annotations, with what each describes.
    typed: Vec<(usize, u32)>,
}

/// The places of a tuple told apart when read by number.
const PLACES: usize = 32;

/// Methods that give a new list, and builtins that make a container.
const MAKES: [&str; 11] = [
    "copy",
    "split",
    "rsplit",
    "splitlines",
    "readlines",
    "findall",
    "tolist",
    "union",
    "intersection",
    "difference",
    "symmetric_difference",
];
const MAKERS: [&str; 4] = ["list", "sorted", "set", "frozenset"];

impl<'a> Graph<'a> {
    fn read(
        body: &[py::Stmt],
        written: &'a HashSet<Place>,
        file_of: &dyn Fn(usize) -> u32,
    ) -> Graph<'a> {
        let mut graph = Graph {
            written,
            file: 0,
            parent: Vec::new(),
            elem: HashMap::default(),
            key: HashMap::default(),
            parts: HashMap::default(),
            open: HashSet::default(),
            names: HashMap::default(),
            fields: HashMap::default(),
            scopes: vec![Scope::default()],
            functions: Vec::new(),
            by_name: HashMap::default(),
            methods: HashMap::default(),
            classes: HashMap::default(),
            inner: Vec::new(),
            sites: Vec::new(),
            hit: Vec::new(),
            kinds: HashMap::default(),
            instances: HashMap::default(),
            calls: Vec::new(),
            typed: Vec::new(),
        };
        graph.declare(body, 0);
        for (i, s) in body.iter().enumerate() {
            graph.file = file_of(i);
            graph.stmt(s, 0, None);
        }
        graph.bind_calls();
        graph
    }

    /// A node for a value of one kind.
    fn of_kind(&mut self, kind: u16) -> u32 {
        let n = self.fresh();
        self.kinds.insert(n, kind);
        n
    }

    fn fresh(&mut self) -> u32 {
        let n = self.parent.len() as u32;
        self.parent.push(n);
        n
    }

    fn find(&mut self, mut n: u32) -> u32 {
        while self.parent[n as usize] != n {
            let up = self.parent[self.parent[n as usize] as usize];
            self.parent[n as usize] = up;
            n = up;
        }
        n
    }

    fn join(&mut self, a: u32, b: u32) {
        let mut todo = vec![(a, b)];
        while let Some((a, b)) = todo.pop() {
            let (a, b) = (self.find(a), self.find(b));
            if a == b {
                continue;
            }
            self.parent[b as usize] = a;
            if let Some(k) = self.kinds.remove(&b) {
                *self.kinds.entry(a).or_default() |= k;
            }
            if let Some(classes) = self.instances.remove(&b) {
                let all = self.instances.entry(a).or_default();
                all.extend(classes);
                all.sort();
                all.dedup();
            }
            let open = (self.open.remove(&a), self.open.remove(&b));
            match (self.parts.remove(&a), self.parts.remove(&b)) {
                (Some(x), Some(y))
                    if x.len() == y.len()
                        || open.0 && x.len() < y.len()
                        || open.1 && y.len() < x.len() =>
                {
                    todo.extend(x.iter().copied().zip(y.iter().copied()));
                    self.parts.insert(a, if x.len() < y.len() { y } else { x });
                    if open == (true, true) {
                        self.open.insert(a);
                    }
                }
                (Some(x), None) | (None, Some(x))
                    if !self.elem.contains_key(&a) && !self.elem.contains_key(&b) =>
                {
                    self.parts.insert(a, x);
                    if open.0 || open.1 {
                        self.open.insert(a);
                    }
                }
                (None, None) => {}
                (x, y) => {
                    let mut all = x.into_iter().chain(y).flatten();
                    let known = [&a, &b].into_iter().find_map(|n| self.elem.get(n).copied());
                    if let Some(first) = known.or_else(|| all.next()) {
                        todo.extend(all.map(|part| (first, part)));
                        self.elem.entry(a).or_insert(first);
                    }
                }
            }
            for held in [&mut self.elem, &mut self.key] {
                match (held.get(&a).copied(), held.remove(&b)) {
                    (Some(x), Some(y)) => todo.push((x, y)),
                    (None, Some(y)) => {
                        held.insert(a, y);
                    }
                    _ => {}
                }
            }
        }
    }

    fn holds(&mut self, n: u32) -> u32 {
        let n = self.find(n);
        if let Some(e) = self.elem.get(&n) {
            return *e;
        }
        let e = self.fresh();
        self.elem.insert(n, e);
        self.open.remove(&n);
        for part in self.parts.remove(&n).unwrap_or_default() {
            self.join(e, part);
        }
        e
    }

    /// What place `at` of `of` in `n` holds.
    fn part(&mut self, n: u32, at: usize, of: usize) -> u32 {
        let n = self.find(n);
        let len = self.parts.get(&n).map(Vec::len);
        let fits = len.is_none_or(|l| l == of || l < of && self.open.contains(&n));
        if self.elem.contains_key(&n) || !fits {
            return self.holds(n);
        }
        self.open.remove(&n);
        self.grow(n, of);
        self.parts[&n][at]
    }

    /// What is at the place `at` of `n`, read by its number alone.
    fn numbered(&mut self, n: u32, at: usize) -> u32 {
        let n = self.find(n);
        let len = self.parts.get(&n).map(Vec::len);
        let fits = len.is_none_or(|l| at < l || self.open.contains(&n));
        if self.elem.contains_key(&n) || !fits || at >= PLACES {
            return self.holds(n);
        }
        if len.is_none_or(|l| l <= at) {
            self.open.insert(n);
            self.grow(n, at + 1);
        }
        self.parts[&n][at]
    }

    /// Give the root `n` places up to `of`.
    fn grow(&mut self, n: u32, of: usize) {
        let mut parts = self.parts.remove(&n).unwrap_or_default();
        while parts.len() < of {
            parts.push(self.fresh());
        }
        self.parts.insert(n, parts);
    }

    /// Put the key and value pairs `row` stands for in the dict `n`.
    fn pairs(&mut self, n: u32, row: u32) {
        let (k, v) = (self.part(row, 0, 2), self.part(row, 1, 2));
        let (keyed, held) = (self.keyed(n), self.holds(n));
        self.join(keyed, k);
        self.join(held, v);
    }

    /// What the keys of the dict `n` stands for are.
    fn keyed(&mut self, n: u32) -> u32 {
        let n = self.find(n);
        if let Some(k) = self.key.get(&n) {
            return *k;
        }
        let k = self.fresh();
        self.key.insert(n, k);
        k
    }

    /// The functions and classes of `body`, ahead of any call of them.
    fn declare(&mut self, body: &[py::Stmt], scope: usize) {
        struct Defs<'a>(Vec<&'a py::Stmt>);
        impl<'a> Visitor<'a> for Defs<'a> {
            fn visit_stmt(&mut self, s: &'a py::Stmt) {
                match s {
                    py::Stmt::FunctionDef(_) | py::Stmt::ClassDef(_) => self.0.push(s),
                    _ => visitor::walk_stmt(self, s),
                }
            }
            fn visit_expr(&mut self, _: &'a py::Expr) {}
        }
        let mut defs = Defs(Vec::new());
        for s in body {
            defs.visit_stmt(s);
        }
        for s in defs.0 {
            match s {
                py::Stmt::FunctionDef(f) => {
                    let id = self.function(f, scope);
                    self.by_name.insert((scope, f.name.to_string()), id);
                }
                py::Stmt::ClassDef(c) => {
                    let bases = c
                        .bases()
                        .iter()
                        .filter_map(|b| match b {
                            py::Expr::Name(n) => Some(n.id.to_string()),
                            _ => None,
                        })
                        .collect();
                    self.classes.insert(c.name.to_string(), bases);
                    for m in &c.body {
                        if let py::Stmt::FunctionDef(f) = m {
                            let id = self.function(f, scope);
                            self.functions[id].class = Some(c.name.to_string());
                            self.by_name
                                .insert((scope, format!("{}.{}", c.name, f.name)), id);
                            self.methods.entry(f.name.to_string()).or_default().push(id);
                        }
                    }
                }
                _ => {}
            }
        }
    }

    fn function(&mut self, f: &py::StmtFunctionDef, outer: usize) -> usize {
        let names = crate::scope::Scope::of_function(f);
        let params: Vec<String> = f.parameters.iter().map(|p| p.name().to_string()).collect();
        let mut bound: HashSet<String> = names.bound;
        bound.extend(params.iter().cloned());
        for n in names.globals.iter().chain(&names.nonlocals) {
            bound.remove(n);
        }
        let scope = self.scopes.len();
        self.scopes.push(Scope {
            outer: Some(outer),
            bound,
        });
        let result = self.fresh();
        let id = self.functions.len();
        self.functions.push(Function {
            scope,
            class: None,
            params,
            result,
        });
        self.by_name
            .insert((usize::MAX, address(f).to_string()), id);
        self.declare(&f.body, scope);
        id
    }

    /// The scope `name` is bound in, read from `scope`.
    fn binding(&self, scope: usize, name: &str) -> usize {
        let mut at = scope;
        while let Some(outer) = self.scopes[at].outer {
            if self.scopes[at].bound.contains(name) {
                return at;
            }
            at = outer;
        }
        at
    }

    fn variable(&mut self, scope: usize, name: &str) -> u32 {
        if let Some(n) = self.inner.iter().rev().find_map(|names| names.get(name)) {
            return *n;
        }
        let key = (self.binding(scope, name), name.to_string());
        if let Some(n) = self.names.get(&key) {
            return *n;
        }
        let n = self.fresh();
        self.names.insert(key, n);
        n
    }

    fn field(&mut self, name: &str) -> u32 {
        if let Some(n) = self.fields.get(name) {
            return *n;
        }
        let n = self.fresh();
        self.fields.insert(name.to_string(), n);
        n
    }

    fn site(&mut self, e: &py::Expr) -> u32 {
        let n = self.fresh();
        self.sites
            .push((address(e), place(self.file, e.range()), n));
        n
    }

    fn body(&mut self, body: &[py::Stmt], scope: usize, function: Option<usize>) {
        for s in body {
            self.stmt(s, scope, function);
        }
    }

    fn annotated(&mut self, annotation: &py::Expr, n: u32) {
        self.typed.push((address(annotation), n));
    }

    fn stmt(&mut self, s: &py::Stmt, scope: usize, function: Option<usize>) {
        match s {
            py::Stmt::FunctionDef(f) => {
                let id = self.by_name[&(usize::MAX, address(f).to_string())];
                let inside = self.functions[id].scope;
                for p in f.parameters.iter() {
                    let n = self.variable(inside, p.name());
                    if let Some(d) = p.default() {
                        let given = self.expr(d, scope, function);
                        self.join(n, given);
                    }
                    if let Some(a) = p.annotation() {
                        self.annotated(a, n);
                    }
                }
                let result = self.functions[id].result;
                if let Some(r) = &f.returns {
                    self.annotated(r, result);
                }
                self.body(&f.body, inside, Some(id));
            }
            py::Stmt::ClassDef(c) => {
                for m in &c.body {
                    match m {
                        py::Stmt::Assign(a) => {
                            let v = self.expr(&a.value, scope, function);
                            for t in &a.targets {
                                if let py::Expr::Name(n) = t {
                                    let f = self.field(n.id.as_str());
                                    self.join(f, v);
                                }
                            }
                        }
                        py::Stmt::AnnAssign(a) => {
                            if let py::Expr::Name(n) = &*a.target {
                                let f = self.field(n.id.as_str());
                                self.annotated(&a.annotation, f);
                                if let Some(v) = &a.value {
                                    let v = self.expr(v, scope, function);
                                    self.join(f, v);
                                }
                            }
                        }
                        _ => self.stmt(m, scope, function),
                    }
                }
            }
            py::Stmt::Return(r) => {
                if let Some(v) = &r.value {
                    let v = self.expr(v, scope, function);
                    if let Some(f) = function {
                        let result = self.functions[f].result;
                        self.join(result, v);
                    }
                }
            }
            py::Stmt::Assign(a) => {
                let v = self.expr(&a.value, scope, function);
                for t in &a.targets {
                    self.target(t, v, scope, function);
                }
            }
            py::Stmt::AnnAssign(a) => {
                let t = self.expr(&a.target, scope, function);
                self.annotated(&a.annotation, t);
                if let Some(v) = &a.value {
                    let v = self.expr(v, scope, function);
                    self.join(t, v);
                }
            }
            py::Stmt::AugAssign(a) => {
                let t = self.expr(&a.target, scope, function);
                let v = self.expr(&a.value, scope, function);
                let (x, y) = (self.holds(t), self.holds(v));
                self.join(x, y);
            }
            py::Stmt::For(l) => {
                let over = self.expr(&l.iter, scope, function);
                let item = self.holds(over);
                self.target(&l.target, item, scope, function);
                self.body(&l.body, scope, function);
                self.body(&l.orelse, scope, function);
            }
            py::Stmt::With(w) => {
                for i in &w.items {
                    let v = self.expr(&i.context_expr, scope, function);
                    if let Some(t) = &i.optional_vars {
                        self.target(t, v, scope, function);
                    }
                }
                self.body(&w.body, scope, function);
            }
            py::Stmt::If(i) => {
                self.expr(&i.test, scope, function);
                self.body(&i.body, scope, function);
                for c in &i.elif_else_clauses {
                    if let Some(t) = &c.test {
                        self.expr(t, scope, function);
                    }
                    self.body(&c.body, scope, function);
                }
            }
            py::Stmt::While(w) => {
                self.expr(&w.test, scope, function);
                self.body(&w.body, scope, function);
                self.body(&w.orelse, scope, function);
            }
            py::Stmt::Try(t) => {
                self.body(&t.body, scope, function);
                for h in &t.handlers {
                    let py::ExceptHandler::ExceptHandler(h) = h;
                    self.body(&h.body, scope, function);
                }
                self.body(&t.orelse, scope, function);
                self.body(&t.finalbody, scope, function);
            }
            py::Stmt::Expr(e) => {
                self.expr(&e.value, scope, function);
            }
            py::Stmt::Raise(r) => {
                for e in r.exc.iter().chain(&r.cause) {
                    self.expr(e, scope, function);
                }
            }
            py::Stmt::Assert(a) => {
                self.expr(&a.test, scope, function);
            }
            py::Stmt::Delete(d) => {
                for t in &d.targets {
                    self.expr(t, scope, function);
                }
            }
            py::Stmt::Match(m) => {
                self.expr(&m.subject, scope, function);
                for c in &m.cases {
                    self.body(&c.body, scope, function);
                }
            }
            _ => {}
        }
    }

    /// Bind `target` to what node `v` stands for.
    fn target(&mut self, target: &py::Expr, v: u32, scope: usize, function: Option<usize>) {
        match target {
            py::Expr::Tuple(py::ExprTuple { elts, .. })
            | py::Expr::List(py::ExprList { elts, .. }) => {
                if !elts.iter().any(py::Expr::is_starred_expr) {
                    for (at, t) in elts.iter().enumerate() {
                        let item = self.part(v, at, elts.len());
                        self.target(t, item, scope, function);
                    }
                    return;
                }
                let item = self.holds(v);
                for t in elts {
                    if let py::Expr::Starred(s) = t {
                        let rest = self.fresh();
                        self.elem.insert(rest, item);
                        self.target(&s.value, rest, scope, function);
                    } else {
                        self.target(t, item, scope, function);
                    }
                }
            }
            py::Expr::Subscript(s) if matches!(&*s.slice, py::Expr::Slice(_)) => {
                let into = self.expr(&s.value, scope, function);
                let (x, y) = (self.holds(into), self.holds(v));
                self.join(x, y);
            }
            _ => {
                let t = self.expr(target, scope, function);
                self.join(t, v);
            }
        }
    }

    fn expr(&mut self, e: &py::Expr, scope: usize, function: Option<usize>) -> u32 {
        let n = self.value(e, scope, function);
        let at = place(self.file, e.range());
        if self.written.contains(&at) {
            self.hit.push((at, n));
        }
        n
    }

    /// The loops of a comprehension: their names stand for the items.
    fn loops(&mut self, generators: &[py::Comprehension], scope: usize, function: Option<usize>) {
        struct Names(Vec<String>);
        impl<'a> Visitor<'a> for Names {
            fn visit_expr(&mut self, e: &'a py::Expr) {
                if let py::Expr::Name(n) = e
                    && !n.ctx.is_load()
                {
                    self.0.push(n.id.to_string());
                }
                visitor::walk_expr(self, e);
            }
        }
        self.inner.push(HashMap::default());
        for g in generators {
            let over = self.expr(&g.iter, scope, function);
            let mut names = Names(Vec::new());
            names.visit_expr(&g.target);
            for name in names.0 {
                let n = self.fresh();
                self.inner.last_mut().expect("pushed").insert(name, n);
            }
            let item = self.holds(over);
            self.target(&g.target, item, scope, function);
            for test in &g.ifs {
                self.expr(test, scope, function);
            }
        }
    }

    fn value(&mut self, e: &py::Expr, scope: usize, function: Option<usize>) -> u32 {
        match e {
            py::Expr::Name(n) => self.variable(scope, n.id.as_str()),
            py::Expr::Attribute(a) => {
                self.expr(&a.value, scope, function);
                self.field(a.attr.as_str())
            }
            py::Expr::List(py::ExprList { elts, .. })
            | py::Expr::Set(py::ExprSet { elts, .. })
            | py::Expr::Tuple(py::ExprTuple { elts, .. }) => {
                let n = if matches!(e, py::Expr::Tuple(_)) {
                    self.fresh()
                } else {
                    self.site(e)
                };
                let kind = match e {
                    py::Expr::List(_) => kind::LIST,
                    py::Expr::Set(_) => kind::SET,
                    _ => kind::TUPLE,
                };
                self.kinds.insert(n, kind);
                if matches!(e, py::Expr::Tuple(_)) && !elts.iter().any(py::Expr::is_starred_expr) {
                    for (at, item) in elts.iter().enumerate() {
                        let v = self.expr(item, scope, function);
                        let held = self.part(n, at, elts.len());
                        self.join(held, v);
                    }
                    return n;
                }
                for item in elts {
                    let v = self.expr(item, scope, function);
                    let held = self.holds(n);
                    self.join(held, v);
                }
                n
            }
            py::Expr::Starred(s) => {
                let v = self.expr(&s.value, scope, function);
                self.holds(v)
            }
            py::Expr::Dict(d) => {
                let n = self.site(e);
                self.kinds.insert(n, kind::DICT);
                for item in &d.items {
                    let v = self.expr(&item.value, scope, function);
                    match &item.key {
                        Some(k) => {
                            let k = self.expr(k, scope, function);
                            let keyed = self.keyed(n);
                            self.join(keyed, k);
                            let held = self.holds(n);
                            self.join(held, v);
                        }
                        None => {
                            let (x, y) = (self.holds(n), self.holds(v));
                            self.join(x, y);
                        }
                    }
                }
                n
            }
            py::Expr::ListComp(py::ExprListComp {
                generators, elt, ..
            })
            | py::Expr::SetComp(py::ExprSetComp {
                generators, elt, ..
            })
            | py::Expr::Generator(py::ExprGenerator {
                generators, elt, ..
            }) => {
                let n = if matches!(e, py::Expr::Generator(_)) {
                    self.fresh()
                } else {
                    self.site(e)
                };
                match e {
                    py::Expr::ListComp(_) => self.kinds.insert(n, kind::LIST),
                    py::Expr::SetComp(_) => self.kinds.insert(n, kind::SET),
                    _ => None,
                };
                self.loops(generators, scope, function);
                let v = self.expr(elt, scope, function);
                self.inner.pop();
                let held = self.holds(n);
                self.join(held, v);
                n
            }
            py::Expr::DictComp(d) => {
                let n = self.site(e);
                self.kinds.insert(n, kind::DICT);
                self.loops(&d.generators, scope, function);
                if let Some(k) = &d.key {
                    let k = self.expr(k, scope, function);
                    let keyed = self.keyed(n);
                    self.join(keyed, k);
                }
                let v = self.expr(&d.value, scope, function);
                self.inner.pop();
                let held = self.holds(n);
                self.join(held, v);
                n
            }
            // A new container of what either operand holds.
            py::Expr::BinOp(b) => {
                let l = self.expr(&b.left, scope, function);
                let r = self.expr(&b.right, scope, function);
                let number = |e: &py::Expr| matches!(e, py::Expr::NumberLiteral(_));
                let repeats = b.op == py::Operator::Mult;
                // What a number is added to or taken from is one too.
                if !repeats && (number(&b.left) || number(&b.right)) {
                    return if b.op == py::Operator::Div {
                        self.of_kind(kind::FLOAT)
                    } else {
                        self.fresh()
                    };
                }
                let sides = match (&*b.left, &*b.right) {
                    // The other side says how often.
                    (py::Expr::List(_), _) if repeats => vec![l],
                    (_, py::Expr::List(_)) if repeats => vec![r],
                    _ => vec![l, r],
                };
                let n = match b.op {
                    py::Operator::Add
                    | py::Operator::Mult
                    | py::Operator::BitOr
                    | py::Operator::BitAnd
                    | py::Operator::BitXor
                    | py::Operator::Sub => self.site(e),
                    py::Operator::Div => return self.of_kind(kind::FLOAT),
                    _ => return self.fresh(),
                };
                for side in sides {
                    let (x, y) = (self.holds(n), self.holds(side));
                    self.join(x, y);
                }
                n
            }
            py::Expr::Subscript(s) => {
                let base = self.expr(&s.value, scope, function);
                if let py::Expr::Slice(slice) = &*s.slice {
                    for bound in slice.lower.iter().chain(&slice.upper).chain(&slice.step) {
                        self.expr(bound, scope, function);
                    }
                    let n = self.site(e);
                    let (x, y) = (self.holds(n), self.holds(base));
                    self.join(x, y);
                    return n;
                }
                let at = self.expr(&s.slice, scope, function);
                let keyed = self.keyed(base);
                self.join(keyed, at);
                if let py::Expr::NumberLiteral(at) = &*s.slice
                    && let py::Number::Int(at) = &at.value
                    && let Some(at) = at.as_usize()
                {
                    return self.numbered(base, at);
                }
                self.holds(base)
            }
            py::Expr::If(i) => {
                self.expr(&i.test, scope, function);
                let a = self.expr(&i.body, scope, function);
                let b = self.expr(&i.orelse, scope, function);
                self.join(a, b);
                a
            }
            py::Expr::BoolOp(b) => {
                let n = self.fresh();
                for v in &b.values {
                    let v = self.expr(v, scope, function);
                    self.join(n, v);
                }
                n
            }
            py::Expr::Named(n) => {
                let v = self.expr(&n.value, scope, function);
                self.target(&n.target, v, scope, function);
                v
            }
            py::Expr::Lambda(l) => {
                let names = l
                    .parameters
                    .iter()
                    .flat_map(|p| p.iter())
                    .map(|p| p.name().to_string())
                    .collect::<Vec<_>>();
                let names = names.into_iter().map(|p| (p, self.fresh())).collect();
                self.inner.push(names);
                self.expr(&l.body, scope, None);
                self.inner.pop();
                self.fresh()
            }
            py::Expr::Yield(y) => {
                if let Some(v) = &y.value {
                    let v = self.expr(v, scope, function);
                    if let Some(f) = function {
                        let result = self.functions[f].result;
                        let held = self.holds(result);
                        self.join(held, v);
                    }
                }
                self.fresh()
            }
            py::Expr::YieldFrom(y) => {
                let v = self.expr(&y.value, scope, function);
                if let Some(f) = function {
                    let result = self.functions[f].result;
                    let (x, y) = (self.holds(result), self.holds(v));
                    self.join(x, y);
                }
                self.fresh()
            }
            py::Expr::NumberLiteral(n) => match &n.value {
                py::Number::Int(i) if i.as_i64().is_some() => self.of_kind(kind::INT),
                py::Number::Int(_) => self.fresh(),
                py::Number::Float(_) => self.of_kind(kind::FLOAT),
                py::Number::Complex { .. } => self.fresh(),
            },
            py::Expr::StringLiteral(_) | py::Expr::FString(_) => self.of_kind(kind::STR),
            py::Expr::BooleanLiteral(_) => self.of_kind(kind::BOOL),
            py::Expr::NoneLiteral(_) => self.of_kind(kind::NONE),
            py::Expr::Await(a) => self.expr(&a.value, scope, function),
            py::Expr::UnaryOp(u) => {
                self.expr(&u.operand, scope, function);
                self.fresh()
            }
            py::Expr::Compare(c) => {
                self.expr(&c.left, scope, function);
                for e in &c.comparators {
                    self.expr(e, scope, function);
                }
                self.of_kind(kind::BOOL)
            }
            py::Expr::Call(c) => self.call(e, c, scope, function),
            _ => self.fresh(),
        }
    }

    /// Bind the arguments of a call of function `id`, whose first `skip`
    /// parameters are bound already, and give its result.
    fn enter(&mut self, id: usize, skip: usize, args: &[u32], named: &[(String, u32)]) -> u32 {
        let scope = self.functions[id].scope;
        let params = self.functions[id].params.clone();
        for (p, v) in params.iter().skip(skip).zip(args) {
            let n = self.variable_of(scope, p);
            self.join(n, *v);
        }
        for (p, v) in named {
            if params.contains(p) {
                let n = self.variable_of(scope, p);
                self.join(n, *v);
            }
        }
        self.functions[id].result
    }

    fn variable_of(&mut self, scope: usize, name: &str) -> u32 {
        let inner = std::mem::take(&mut self.inner);
        let n = self.variable(scope, name);
        self.inner = inner;
        n
    }

    /// The function `name` of a class or of one it derives from.
    fn method_of(&self, class: &str, name: &str) -> Option<usize> {
        let mut at = class.to_string();
        for _ in 0..64 {
            if let Some(id) = self.by_name.get(&(0, format!("{at}.{name}"))) {
                return Some(*id);
            }
            at = self.classes.get(&at)?.first()?.clone();
        }
        None
    }

    /// `class` and every class it derives from.
    fn line(&self, class: &str) -> HashSet<String> {
        let mut all: HashSet<String> = HashSet::default();
        let mut todo = vec![class.to_string()];
        while let Some(c) = todo.pop() {
            if let Some(bases) = self.classes.get(&c)
                && !all.contains(&c)
            {
                todo.extend(bases.iter().cloned());
            }
            all.insert(c);
        }
        all
    }

    /// The classes an instance whose method is of `class` may have its
    /// methods from: those of every class that derives from it.
    fn family(&self, class: &str) -> HashSet<String> {
        let mut family = self.line(class);
        for c in self.classes.keys() {
            let of = self.line(c);
            if of.contains(class) {
                family.extend(of);
            }
        }
        family
    }

    /// Bind the calls of methods, those whose receiver is known first:
    /// each may say what the receiver of another is. What is left is
    /// bound to every method of the name.
    fn bind_calls(&mut self) {
        let mut calls = std::mem::take(&mut self.calls);
        let mut unknown = false;
        loop {
            let mut bound = false;
            for call in &mut calls {
                let receiver = self.find(call.receiver);
                let kinds = self.kinds.get(&receiver).copied().unwrap_or(0);
                let builtin = kinds & kind::HAS_METHODS != 0;
                let ids = match self.instances.get(&receiver) {
                    Some(classes) => {
                        let classes: HashSet<String> =
                            classes.iter().flat_map(|c| self.line(c)).collect();
                        let functions = &self.functions;
                        let of = |id: &usize| functions[*id].class.as_ref();
                        call.ids
                            .extract_if(.., |id| of(id).is_some_and(|c| classes.contains(c)))
                            .collect()
                    }
                    None if builtin || !unknown => Vec::new(),
                    None => std::mem::take(&mut call.ids),
                };
                for id in ids {
                    let out = self.enter(id, 1, &call.args, &call.named);
                    self.join(call.result, out);
                    bound = true;
                }
            }
            if !bound {
                if unknown {
                    return;
                }
                unknown = true;
            }
        }
    }

    /// The methods called `name` that `receiver` may have: those of its own
    /// family for the `self` of a method, else those of any class.
    fn methods_of(&self, receiver: &py::Expr, name: &str, function: Option<usize>) -> Vec<usize> {
        let Some(ids) = self.methods.get(name) else {
            return Vec::new();
        };
        let within = function.map(|f| &self.functions[f]);
        if let Some(within) = within
            && let Some(class) = &within.class
            && let py::Expr::Name(n) = receiver
            && within.params.first().is_some_and(|p| p == n.id.as_str())
        {
            let family = self.family(class);
            let of = |id: &usize| self.functions[*id].class.as_ref();
            return ids
                .iter()
                .copied()
                .filter(|id| of(id).is_some_and(|c| family.contains(c)))
                .collect();
        }
        ids.clone()
    }

    fn call(
        &mut self,
        e: &py::Expr,
        c: &py::ExprCall,
        scope: usize,
        function: Option<usize>,
    ) -> u32 {
        let receiver = match &*c.func {
            py::Expr::Attribute(a) => Some(self.expr(&a.value, scope, function)),
            py::Expr::Name(_) => None,
            other => {
                self.expr(other, scope, function);
                None
            }
        };
        let args: Vec<u32> = c
            .arguments
            .args
            .iter()
            .map(|a| self.expr(a, scope, function))
            .collect();
        let named: Vec<(String, u32)> = c
            .arguments
            .keywords
            .iter()
            .filter_map(|k| {
                let v = self.expr(&k.value, scope, function);
                Some((k.arg.as_ref()?.to_string(), v))
            })
            .collect();
        match &*c.func {
            py::Expr::Name(n) => {
                let name = n.id.as_str();
                let at = self.binding(scope, name);
                if let Some(id) = self.by_name.get(&(at, name.to_string())).copied() {
                    return self.enter(id, 0, &args, &named);
                }
                if self.classes.contains_key(name) {
                    if let Some(id) = self.method_of(name, "__init__") {
                        self.enter(id, 1, &args, &named);
                    }
                    let n = self.fresh();
                    self.instances.insert(n, vec![name.to_string()]);
                    return n;
                }
                match name {
                    // The copy holds what the argument of the call does.
                    crate::builtin_calls::LIKE => {
                        let n = self.site(e);
                        if let Some(py::Expr::Call(made)) = c.arguments.args.first()
                            && let Some(of) = made.arguments.args.first()
                        {
                            let of = self.expr(of, scope, function);
                            let (x, y) = (self.holds(n), self.holds(of));
                            self.join(x, y);
                        }
                        n
                    }
                    "dict" => {
                        let n = self.site(e);
                        self.kinds.insert(n, kind::DICT);
                        for a in &args {
                            // Another dict, or pairs.
                            let of = self.find(*a);
                            let whole = self.kinds.get(&of).is_some_and(|k| k & kind::DICT != 0);
                            if let Some(k) = self.key.get(&of).copied()
                                && whole
                            {
                                let (x, y) = (self.keyed(n), self.holds(n));
                                let held = self.holds(*a);
                                self.join(x, k);
                                self.join(y, held);
                            } else {
                                let row = self.holds(*a);
                                self.pairs(n, row);
                            }
                        }
                        for (_, v) in &named {
                            let held = self.holds(n);
                            self.join(held, *v);
                        }
                        n
                    }
                    _ if MAKERS.contains(&name) => {
                        let n = self.site(e);
                        let kind = if name.ends_with("set") {
                            kind::SET
                        } else {
                            kind::LIST
                        };
                        self.kinds.insert(n, kind);
                        for a in &args {
                            let (x, y) = (self.holds(n), self.holds(*a));
                            self.join(x, y);
                        }
                        n
                    }
                    "iter" | "reversed" | "tuple" | "__iter_of__" | "filter" => {
                        let n = self.fresh();
                        if let Some(a) = args.last() {
                            let (x, y) = (self.holds(n), self.holds(*a));
                            self.join(x, y);
                        }
                        n
                    }
                    // Pairs of what each holds.
                    "zip" => {
                        let n = self.fresh();
                        let row = self.holds(n);
                        for (at, a) in args.iter().enumerate() {
                            let (x, y) = (self.part(row, at, args.len()), self.holds(*a));
                            self.join(x, y);
                        }
                        n
                    }
                    "enumerate" => {
                        let n = self.fresh();
                        let row = self.holds(n);
                        if let Some(a) = args.first() {
                            let (count, index) = (self.of_kind(kind::INT), self.part(row, 0, 2));
                            self.join(index, count);
                            let (x, y) = (self.part(row, 1, 2), self.holds(*a));
                            self.join(x, y);
                        }
                        n
                    }
                    "next" => match args.first() {
                        Some(a) => self.holds(*a),
                        None => self.fresh(),
                    },
                    crate::lazy::RESUMED if !args.is_empty() => args[0],
                    "min" | "max" => {
                        let n = self.fresh();
                        for a in &args {
                            if args.len() == 1 {
                                let held = self.holds(*a);
                                self.join(n, held);
                            } else {
                                self.join(n, *a);
                            }
                        }
                        n
                    }
                    _ => self.fresh(),
                }
            }
            py::Expr::Attribute(a) => {
                let r = receiver.expect("read above");
                let method = a.attr.as_str();
                let ids = self.methods_of(&a.value, method, function);
                if !ids.is_empty() {
                    let result = self.fresh();
                    // The receiver may still be a builtin container.
                    self.builtin_method(r, method, &args, result);
                    self.calls.push(MethodCall {
                        receiver: r,
                        ids,
                        args,
                        named,
                        result,
                    });
                    return result;
                }
                let n = if MAKES.contains(&method) {
                    self.site(e)
                } else {
                    self.fresh()
                };
                self.builtin_method(r, method, &args, n);
                n
            }
            _ => self.fresh(),
        }
    }

    /// What the method of a builtin container does with its arguments.
    fn builtin_method(&mut self, r: u32, method: &str, args: &[u32], result: u32) {
        let held = |this: &mut Self, v: u32| {
            let h = this.holds(r);
            this.join(h, v);
        };
        match (method, args) {
            ("append" | "add" | "appendleft", [v]) => held(self, *v),
            ("insert", [_, v]) => held(self, *v),
            ("extend" | "update" | "extendleft", all) => {
                for v in all {
                    let inner = self.holds(*v);
                    held(self, inner);
                }
            }
            ("pop" | "get" | "setdefault", all) => {
                held(self, result);
                if let [_, default] = all {
                    self.join(result, *default);
                }
            }
            ("popleft", _) => held(self, result),
            ("copy" | "values" | "tolist", _) => {
                let (x, y) = (self.holds(result), self.holds(r));
                self.join(x, y);
            }
            ("union" | "intersection" | "difference" | "symmetric_difference", all) => {
                for v in all.iter().chain([&r]) {
                    let (x, y) = (self.holds(result), self.holds(*v));
                    self.join(x, y);
                }
            }
            ("items", _) => {
                let row = self.holds(result);
                let (k, v) = (self.part(row, 0, 2), self.part(row, 1, 2));
                let (x, y) = (self.keyed(r), self.holds(r));
                self.join(k, x);
                self.join(v, y);
            }
            _ => {}
        }
    }
}
