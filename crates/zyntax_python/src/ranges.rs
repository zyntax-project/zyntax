//! `range` objects. A range that is only read from is a counted loop or a
//! list of ints. One the program can tell from a list, by its text, its
//! type, its bounds or a comparison, is an instance of the class here,
//! which the program has when one of its ranges is.

use crate::dataclass::Fill;
use ruff_python_ast as py;
use ruff_python_ast::visitor::transformer::{Transformer, walk_expr, walk_stmt};
use ruff_python_ast::visitor::{self, Visitor};
use ruff_text_size::{Ranged, TextRange};
use rustc_hash::FxHashSet as HashSet;
use std::cell::Cell;

/// The class. Its last part is what the program sees.
pub(crate) const CLASS: &str = "builtins$range";

const SOURCE: &str = r#"
class __range:
    def __init__(self, start: int, stop: int, step: int):
        if step == 0:
            raise ValueError("range() arg 3 must not be zero")
        self.start: int = start
        self.stop: int = stop
        self.step: int = step
    def __len__(self) -> int:
        if self.step > 0:
            return max((self.stop - self.start + self.step - 1) // self.step, 0)
        return max((self.stop - self.start + self.step + 1) // self.step, 0)
    def __iter__(self):
        return list(range(self.start, self.stop, self.step))
    def __reversed__(self):
        return list(range(self.start, self.stop, self.step))[::-1]
    def __contains__(self, x: Any) -> bool:
        if not isinstance(x, (int, float)) or int(x) != x:
            return False
        at = int(x) - self.start
        return at % self.step == 0 and 0 <= at // self.step < len(self)
    def __bool__(self) -> bool:
        return len(self) > 0
    def __repr__(self) -> str:
        if self.step == 1:
            return f"range({self.start}, {self.stop})"
        return f"range({self.start}, {self.stop}, {self.step})"
    def __eq__(self, other: Any) -> bool:
        if not isinstance(other, __range):
            return False
        n = len(self)
        return n == len(other) and (n == 0 or self.start == other.start and (n == 1 or self.step == other.step))
    def __hash__(self) -> int:
        n = len(self)
        if n == 0:
            return hash((0, None, None))
        return hash((n, self.start, None if n == 1 else self.step))
    def count(self, x: Any) -> int:
        return 1 if x in self else 0
    def index(self, x: Any) -> int:
        if x not in self:
            raise ValueError("range.index(x): x not in range")
        return (int(x) - self.start) // self.step
"#;

const AT: &str = r#"
def __getitem__(self, i: int) -> int:
    n = len(self)
    if i < 0:
        i += n
    if i < 0 or i >= n:
        raise IndexError("range object index out of range")
    return self.start + i * self.step
"#;

/// The same in a program that has slice objects.
const CUT: &str = r#"
def __getitem__(self, i: Any) -> Any:
    n = len(self)
    if isinstance(i, slice):
        low, high, by = i.indices(n)
        return __range(self.start + low * self.step, self.start + high * self.step, self.step * by)
    at = int(i)
    if at < 0:
        at += n
    if at < 0 or at >= n:
        raise IndexError("range object index out of range")
    return self.start + at * self.step
"#;

/// The builtins that show what they are given.
const SHOWS: [&str; 8] = [
    "print",
    "str",
    "repr",
    "type",
    "format",
    "isinstance",
    "hash",
    "ascii",
];
/// The builtins that only read the items.
const READS: [&str; 20] = [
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
    "len",
    "any",
    "all",
    "zip",
    "enumerate",
    "map",
    "filter",
    "reversed",
    "iter",
];

/// What the program does with its values, by name.
#[derive(Default)]
struct Uses {
    /// The names and attributes whose value is shown or compared.
    shown: HashSet<String>,
    /// The program asks for a range by its class or its bounds.
    aware: bool,
    /// The program calls `range`.
    calls: bool,
}

impl Uses {
    fn show(&mut self, e: &py::Expr) {
        match e {
            py::Expr::Name(n) => self.shown.insert(n.id.to_string()),
            py::Expr::Attribute(a) => self.shown.insert(a.attr.to_string()),
            _ => false,
        };
    }
}

fn is_name(e: &py::Expr, name: &str) -> bool {
    matches!(e, py::Expr::Name(n) if n.id.as_str() == name)
}

fn among(e: &py::Expr, names: &[&str]) -> bool {
    matches!(e, py::Expr::Name(n) if names.contains(&n.id.as_str()))
}

/// Whether `e`, which is a class or a tuple of them, has `range`.
fn names_class(e: &py::Expr) -> bool {
    match e {
        py::Expr::Tuple(t) => t.elts.iter().any(names_class),
        _ => is_name(e, "range"),
    }
}

fn compares(op: py::CmpOp) -> bool {
    matches!(
        op,
        py::CmpOp::Eq | py::CmpOp::NotEq | py::CmpOp::Is | py::CmpOp::IsNot
    )
}

impl<'a> Visitor<'a> for Uses {
    fn visit_expr(&mut self, e: &'a py::Expr) {
        match e {
            py::Expr::Call(c) => {
                if is_name(&c.func, "range") {
                    self.calls = true;
                } else if let py::Expr::Attribute(a) = &*c.func {
                    self.visit_expr(&a.value);
                } else {
                    self.visit_expr(&c.func);
                }
                self.aware |= is_name(&c.func, "isinstance")
                    && c.arguments.args.get(1).is_some_and(names_class);
                if among(&c.func, &SHOWS) {
                    for a in &c.arguments.args {
                        self.show(a);
                    }
                }
                self.visit_arguments(&c.arguments);
            }
            py::Expr::Attribute(a) => {
                self.aware |= matches!(a.attr.as_str(), "start" | "stop" | "step")
                    && a.ctx.is_load()
                    && !is_name(&a.value, "self");
                self.visit_expr(&a.value);
            }
            py::Expr::Compare(c) => {
                if c.ops.iter().any(|op| compares(*op)) {
                    self.aware |= c.comparators.iter().any(names_class);
                    self.show(&c.left);
                    c.comparators.iter().for_each(|e| self.show(e));
                }
                visitor::walk_expr(self, e);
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
}

struct Objects<'u> {
    uses: &'u Uses,
    made: Cell<bool>,
}

impl Objects<'_> {
    fn class(&self, range: TextRange) -> py::Expr {
        self.made.set(true);
        py::Expr::Name(py::ExprName {
            node_index: Default::default(),
            range,
            id: CLASS.into(),
            ctx: py::ExprContext::Load,
        })
    }

    /// Make `range` the class in `e`, a class or a tuple of them.
    fn name_class(&self, e: &mut py::Expr) {
        match e {
            py::Expr::Tuple(t) => t.elts.iter_mut().for_each(|e| self.name_class(e)),
            _ if is_name(e, "range") => *e = self.class(e.range()),
            _ => {}
        }
    }

    /// `e` where the program sees the value itself, when `seen`, or only
    /// reads its items.
    fn place(&self, e: &mut py::Expr, seen: bool) {
        match e {
            py::Expr::Call(c) if is_name(&c.func, "range") => {
                let plain = c.arguments.keywords.is_empty()
                    && (1..=3).contains(&c.arguments.args.len())
                    && !c.arguments.args.iter().any(|a| a.is_starred_expr());
                for a in &mut c.arguments.args {
                    self.visit_expr(a);
                }
                if !seen || !plain {
                    return;
                }
                let range = c.range();
                let int = |value: u8| {
                    py::Expr::NumberLiteral(py::ExprNumberLiteral {
                        node_index: Default::default(),
                        range,
                        value: py::Number::Int(value.into()),
                    })
                };
                let mut args = std::mem::take(&mut c.arguments.args).into_vec();
                if args.len() == 1 {
                    args.insert(0, int(0));
                }
                if args.len() == 2 {
                    args.push(int(1));
                }
                c.arguments.args = args.into_boxed_slice();
                *c.func = self.class(c.func.range());
            }
            py::Expr::Tuple(t) => t.elts.iter_mut().for_each(|e| self.place(e, seen)),
            py::Expr::List(l) => l.elts.iter_mut().for_each(|e| self.place(e, seen)),
            py::Expr::Set(s) => s.elts.iter_mut().for_each(|e| self.place(e, true)),
            py::Expr::Dict(d) => {
                for item in &mut d.items {
                    if let Some(key) = &mut item.key {
                        self.place(key, true);
                    }
                    self.place(&mut item.value, seen);
                }
            }
            py::Expr::If(i) => {
                self.visit_expr(&mut i.test);
                self.place(&mut i.body, seen);
                self.place(&mut i.orelse, seen);
            }
            py::Expr::Starred(s) => self.place(&mut s.value, false),
            // A cut of a range is a range.
            py::Expr::Subscript(s) if s.slice.is_slice_expr() => {
                self.place(&mut s.value, seen);
                self.visit_expr(&mut s.slice);
            }
            _ => self.visit_expr(e),
        }
    }

    /// Whether what `target` is given is seen.
    fn is_seen(&self, target: &py::Expr) -> bool {
        self.uses.aware
            || match target {
                py::Expr::Name(n) => self.uses.shown.contains(n.id.as_str()),
                py::Expr::Attribute(a) => self.uses.shown.contains(a.attr.as_str()),
                _ => false,
            }
    }
}

impl Transformer for Objects<'_> {
    fn visit_stmt(&self, s: &mut py::Stmt) {
        match s {
            py::Stmt::Assign(a) => {
                let seen = a.targets.iter().any(|t| self.is_seen(t));
                self.place(&mut a.value, seen);
                a.targets.iter_mut().for_each(|t| self.visit_expr(t));
            }
            py::Stmt::For(f) => {
                self.place(&mut f.iter, false);
                self.visit_expr(&mut f.target);
                self.visit_body(&mut f.body);
                self.visit_body(&mut f.orelse);
            }
            py::Stmt::Return(r) => {
                if let Some(value) = &mut r.value {
                    self.place(value, self.uses.aware);
                }
            }
            _ => walk_stmt(self, s),
        }
    }
    fn visit_expr(&self, e: &mut py::Expr) {
        match e {
            py::Expr::Call(c) if is_name(&c.func, "range") => self.place(e, self.uses.aware),
            py::Expr::Call(c) => {
                let seen = if among(&c.func, &SHOWS) {
                    true
                } else {
                    self.uses.aware
                        && !among(&c.func, &READS)
                        && !matches!(&*c.func, py::Expr::Attribute(a)
                            if matches!(a.attr.as_str(), "extend" | "update" | "join"))
                };
                if is_name(&c.func, "isinstance")
                    && let Some(class) = c.arguments.args.get_mut(1)
                {
                    self.name_class(class);
                }
                self.visit_expr(&mut c.func);
                for a in &mut c.arguments.args {
                    self.place(a, seen);
                }
                for k in &mut c.arguments.keywords {
                    self.place(&mut k.value, seen);
                }
            }
            py::Expr::Attribute(a) => self.place(&mut a.value, true),
            py::Expr::Subscript(s) => {
                self.place(&mut s.value, false);
                self.visit_expr(&mut s.slice);
            }
            py::Expr::BinOp(b) => {
                self.place(&mut b.left, false);
                self.place(&mut b.right, false);
            }
            py::Expr::Compare(c) => {
                let seen = c.ops.iter().any(|op| compares(*op));
                self.place(&mut c.left, seen);
                for e in &mut c.comparators {
                    if seen {
                        self.name_class(e);
                    }
                    self.place(e, seen);
                }
            }
            py::Expr::Tuple(_)
            | py::Expr::List(_)
            | py::Expr::Set(_)
            | py::Expr::Dict(_)
            | py::Expr::If(_) => self.place(e, self.uses.aware),
            _ => walk_expr(self, e),
        }
    }
    fn visit_interpolated_string_element(&self, p: &mut py::InterpolatedStringElement) {
        if let py::InterpolatedStringElement::Interpolation(i) = p {
            self.place(&mut i.expression, true);
        } else {
            ruff_python_ast::visitor::transformer::walk_interpolated_string_element(self, p);
        }
    }
    fn visit_comprehension(&self, c: &mut py::Comprehension) {
        self.place(&mut c.iter, false);
        self.visit_expr(&mut c.target);
        c.ifs.iter_mut().for_each(|e| self.visit_expr(e));
    }
}

/// Make the ranges the program can tell from a list objects, in the
/// statements `own` says are the program's.
pub(crate) fn rewrite(
    body: &mut Vec<py::Stmt>,
    origins: &mut Vec<Option<String>>,
    slices: bool,
    own: impl Fn(Option<&str>) -> bool,
) {
    let mut uses = Uses::default();
    for (s, origin) in body.iter().zip(origins.iter()) {
        if own(origin.as_deref()) {
            uses.visit_stmt(s);
        }
    }
    if !uses.calls && !uses.aware {
        return;
    }
    let pass = Objects {
        uses: &uses,
        made: Cell::new(false),
    };
    for (s, origin) in body.iter_mut().zip(origins.iter()) {
        if own(origin.as_deref()) {
            pass.visit_stmt(s);
        }
    }
    if !pass.made.get() {
        return;
    }
    let method = if slices { CUT } else { AT };
    let source = format!("{SOURCE}{}", method.replace('\n', "\n    "));
    let class = ruff_python_parser::parse_module(source.trim_end())
        .expect("the class of ranges parses")
        .into_syntax()
        .body
        .into_iter()
        .next();
    let Some(mut class) = class else {
        return;
    };
    let fill = Fill(
        [("__range".to_string(), pass.class(TextRange::default()))]
            .into_iter()
            .collect(),
    );
    fill.visit_stmt(&mut class);
    if let py::Stmt::ClassDef(c) = &mut class {
        c.name = py::Identifier::new(CLASS, TextRange::default());
    }
    let at = origins
        .iter()
        .position(|o| o.as_deref() != Some(crate::PRELUDE))
        .unwrap_or(origins.len());
    body.insert(at, class);
    origins.insert(at, Some(crate::PRELUDE.to_string()));
}
