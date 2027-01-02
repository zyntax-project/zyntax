//! `slice` objects. `slice` is a class of the prelude, there when a text
//! names it or when a lowering met a slice handed to an instance's own
//! `__getitem__`, `__setitem__` or `__delitem__`. A builtin sequence read
//! by a slice object is cut by the object's bounds, which the functions
//! here decide where the types do not.

use ruff_python_ast as py;
use ruff_python_ast::visitor::transformer::{Transformer, walk_expr};
use ruff_text_size::{Ranged, TextRange};
use std::cell::Cell;

/// The class, as the program names it.
pub(crate) const CLASS: &str = "slice";

pub(crate) const GET: &str = "__slice_get";
pub(crate) const SET: &str = "__slice_set";
pub(crate) const DEL: &str = "__slice_del";
pub(crate) const CUT: &str = "__slice_cut";
pub(crate) const SET_CUT: &str = "__slice_set_cut";
pub(crate) const DEL_CUT: &str = "__slice_del_cut";

/// Whether its argument is an instance of a class of the program.
pub(crate) const IS_INSTANCE: &str = "__is_instance__";

pub(crate) const SOURCE: &str = r#"
class slice:
    def __init__(self, start: Any, stop: Any, step: Any):
        self.start: Any = start
        self.stop: Any = stop
        self.step: Any = step
    def __repr__(self) -> str:
        return f"slice({self.start!r}, {self.stop!r}, {self.step!r})"
    def __eq__(self, other: Any) -> bool:
        return isinstance(other, slice) and self.start == other.start and self.stop == other.stop and self.step == other.step
    def __hash__(self) -> int:
        return hash((self.start, self.stop, self.step))
    def indices(self, length: int):
        if length < 0:
            raise ValueError("length should not be negative")
        step = 1 if self.step is None else int(self.step)
        if step == 0:
            raise ValueError("slice step cannot be zero")
        low = -1 if step < 0 else 0
        high = length - 1 if step < 0 else length
        start = high if step < 0 else low
        stop = low if step < 0 else high
        if self.start is not None:
            start = int(self.start)
            start = max(start + length, low) if start < 0 else min(start, high)
        if self.stop is not None:
            stop = int(self.stop)
            stop = max(stop + length, low) if stop < 0 else min(stop, high)
        return (start, stop, step)
def __slice_get(__sliced: Any, k: Any) -> Any:
    if isinstance(k, slice) and not __is_instance__(__sliced):
        return __sliced[k.start:k.stop:k.step]
    return __sliced[k]
def __slice_set(__sliced: Any, k: Any, v: Any) -> None:
    if isinstance(k, slice) and not __is_instance__(__sliced):
        __sliced[k.start:k.stop:k.step] = v
    else:
        __sliced[k] = v
def __slice_del(__sliced: Any, k: Any) -> None:
    if isinstance(k, slice) and not __is_instance__(__sliced):
        del __sliced[k.start:k.stop:k.step]
    else:
        del __sliced[k]
def __slice_cut(__sliced: Any, a: Any, b: Any, c: Any) -> Any:
    if __is_instance__(__sliced):
        return __sliced[slice(a, b, c)]
    return __sliced[a:b:c]
def __slice_set_cut(__sliced: Any, a: Any, b: Any, c: Any, v: Any) -> None:
    if __is_instance__(__sliced):
        __sliced[slice(a, b, c)] = v
    else:
        __sliced[a:b:c] = v
def __slice_del_cut(__sliced: Any, a: Any, b: Any, c: Any) -> None:
    if __is_instance__(__sliced):
        del __sliced[slice(a, b, c)]
    elif c is None:
        del __sliced[a:b]
    else:
        gone = set(range(len(__sliced))[a:b:c])
        __sliced[:] = [v for i, v in enumerate(__sliced) if i not in gone]
"#;

/// `slice(stop)` and `slice(start, stop)` with the bounds they leave out,
/// and a slice displayed among a subscript's keys as the object it is.
pub(crate) fn rewrite(body: &mut [py::Stmt]) {
    struct Objects;
    impl Transformer for Objects {
        fn visit_expr(&self, e: &mut py::Expr) {
            walk_expr(self, e);
            match e {
                py::Expr::Call(c)
                    if matches!(&*c.func, py::Expr::Name(n) if n.id.as_str() == CLASS)
                        && c.arguments.keywords.is_empty()
                        && matches!(c.arguments.args.len(), 1 | 2) =>
                {
                    let range = c.range();
                    let mut args = std::mem::take(&mut c.arguments.args).into_vec();
                    if args.len() == 1 {
                        args.insert(0, none(range));
                    }
                    args.push(none(range));
                    c.arguments.args = args.into_boxed_slice();
                }
                py::Expr::Subscript(s) => {
                    if let py::Expr::Tuple(t) = &mut *s.slice {
                        for key in &mut t.elts {
                            if let py::Expr::Slice(s) = key {
                                *key = object(s);
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }
    for s in body {
        Objects.visit_stmt(s);
    }
}

/// Whether a subscript of `receiver` is one in the functions above, which
/// have told slice objects from the rest.
pub(crate) fn is_told(receiver: &py::Expr) -> bool {
    matches!(receiver, py::Expr::Name(n) if n.id.as_str() == "__sliced")
}

thread_local! {
    static WANTED: Cell<bool> = const { Cell::new(false) };
}

/// Notes that a lowering met a slice an instance takes, so the program is
/// read again with the class.
pub(crate) fn note_wanted() {
    WANTED.with(|w| w.set(true));
}

/// Whether [`note_wanted`] ran since the last asking.
pub(crate) fn take_wanted() -> bool {
    WANTED.with(|w| w.take())
}

/// The bounds of `s` as written, None for one left out.
pub(crate) fn bounds(s: &py::ExprSlice) -> Vec<py::Expr> {
    [&s.lower, &s.upper, &s.step]
        .into_iter()
        .map(|bound| match bound {
            Some(e) => (**e).clone(),
            None => none(s.range),
        })
        .collect()
}

fn none(range: TextRange) -> py::Expr {
    py::Expr::NoneLiteral(py::ExprNoneLiteral {
        node_index: Default::default(),
        range,
    })
}

/// `name(args)`, written at `range`.
pub(crate) fn call(name: &str, args: Vec<py::Expr>, range: TextRange) -> py::Expr {
    py::Expr::Call(py::ExprCall {
        node_index: Default::default(),
        range_start: range.start(),
        func: Box::new(py::Expr::Name(py::ExprName {
            node_index: Default::default(),
            range,
            id: name.into(),
            ctx: py::ExprContext::Load,
        })),
        arguments: py::Arguments {
            node_index: Default::default(),
            range,
            args: args.into_boxed_slice(),
            keywords: Default::default(),
        },
    })
}

/// The slice object `s` is the display of.
pub(crate) fn object(s: &py::ExprSlice) -> py::Expr {
    call(CLASS, bounds(s), s.range)
}
