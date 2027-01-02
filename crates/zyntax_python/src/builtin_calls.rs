//! Calls through the name of a builtin type, rewritten to the code they
//! stand for before inference, so the rest of the frontend sees only the
//! shapes it models:
//!
//! - `str.upper(s)` is `s.upper()`: the type's method called on its
//!   first argument.
//! - `dict.fromkeys(xs, v)` is `{k: v for k in xs}`; a value that is not
//!   a constant or a name is evaluated once, as the call does, by
//!   iterating over a list that holds it.
//! - `str.maketrans(a, b, z)` is the dict `str.translate` reads: the
//!   ordinal of each character of `a` mapped to the ordinal of the one of
//!   `b` at its place, and each one of `z` to None.
//! - `int(x, base=b)` is `int(x, b)`, and so for every builtin whose
//!   keywords have a place, `str(b, "utf-8")` is `b.decode("utf-8")`, and
//!   `partial(int, base=2)` is a lambda with that default.
//! - `range(*xs)` is a lambda of the list `[*xs]` that gives the builtin as
//!   many arguments as the list has; `max(*xs, y)` is `max([*xs, y])`.
//! - `copy.copy(x)`, like `dataclasses.replace(x)`, gives a value of the kind `x` is, which its own
//!   function, typed for any value, does not say: the call goes in
//!   [`LIKE`].
//!
//! A builtin type name that the program binds itself is left alone.

use crate::dataclass::Fill;
use ruff_python_ast as py;
use ruff_python_ast::visitor::transformer::{Transformer, walk_expr, walk_stmt};
use ruff_text_size::Ranged;
use rustc_hash::{FxHashMap as HashMap, FxHashSet as HashSet};
use std::cell::Cell;

/// The module `copy`.
pub(crate) const COPY: &str = "copy";
/// `LIKE(f(x))`: the value of the call, as the type of its first argument.
pub(crate) const LIKE: &str = "__like__";
/// `CLONE(x)`: a new instance with the fields `x` has, `x` itself when it
/// is the one of its kind, the missing-argument marker when it is no
/// instance. `DEEPEN(x, memo)` puts copies of what they hold in them.
pub(crate) const CLONE: &str = "__clone__";
pub(crate) const DEEPEN: &str = "__deepen__";
/// The function a field's value is copied by.
pub(crate) const DEEP: &str = "copy$_deep";

/// The types whose methods can be called through the type's name.
const TYPES: [&str; 6] = ["str", "bytes", "list", "dict", "set", "tuple"];

/// The parameters of a builtin that may be given by keyword, with how many
/// come before them.
const KEYWORDS: [(&str, usize, &[&str]); 8] = [
    ("int", 1, &["base"]),
    ("round", 0, &["number", "ndigits"]),
    ("sum", 1, &["start"]),
    ("enumerate", 0, &["iterable", "start"]),
    ("pow", 0, &["base", "exp", "mod"]),
    ("str", 0, &["object", "encoding", "errors"]),
    ("bytes", 0, &["source", "encoding", "errors"]),
    ("complex", 0, &["real", "imag"]),
];

/// The builtins a call may spread its arguments into, with the fewest and
/// the most they take.
const SPREADS: [(&str, usize, usize); 14] = [
    ("range", 1, 3),
    ("round", 1, 2),
    ("divmod", 2, 2),
    ("pow", 2, 3),
    ("int", 0, 2),
    ("str", 0, 1),
    ("float", 0, 1),
    ("len", 1, 1),
    ("abs", 1, 1),
    ("sum", 1, 2),
    ("isinstance", 2, 2),
    ("sorted", 1, 1),
    ("enumerate", 1, 2),
    ("getattr", 2, 3),
];

/// A builtin with some of its arguments given ahead, as a lambda: its
/// parameters and its call.
const PARTIALS: [(&str, &str, &str); 7] = [
    ("int", "__x, base=10", "int(__x, base)"),
    ("round", "__x, ndigits=None", "round(__x, ndigits)"),
    ("sum", "__x, start=0", "sum(__x, start)"),
    (
        "sorted",
        "__x, *, key=None, reverse=False",
        "sorted(__x, key=key, reverse=reverse)",
    ),
    ("max", "__x, *, key=None", "max(__x, key=key)"),
    ("min", "__x, *, key=None", "min(__x, key=key)"),
    (
        "print",
        "*__x, sep=' ', end='\\n'",
        "print(*__x, sep=sep, end=end)",
    ),
];

/// Rewrite every such call of `body`.
pub(crate) fn rewrite(body: &mut [py::Stmt]) {
    let shadowed: HashSet<&'static str> = TYPES
        .into_iter()
        .chain(SPREADS.iter().map(|(n, ..)| *n))
        .chain(["enumerate", "complex", "min", "max", "zip", "print"])
        .filter(|t| crate::sugar::binds_module_name(body, t))
        .collect();
    let rewriter = Rewriter {
        shadowed,
        made: Cell::new(0),
        classes: body
            .iter()
            .filter_map(|s| match s {
                py::Stmt::ClassDef(c) => Some(c.name.to_string()),
                _ => None,
            })
            .collect(),
    };
    for s in body.iter_mut() {
        rewriter.visit_stmt(s);
    }
}

struct Rewriter {
    shadowed: HashSet<&'static str>,
    /// How many names have been made, for the next to differ.
    made: Cell<usize>,
    /// The classes of the program.
    classes: HashSet<String>,
}

fn name_expr(id: &str, range: ruff_text_size::TextRange, ctx: py::ExprContext) -> py::Expr {
    py::Expr::Name(py::ExprName {
        node_index: Default::default(),
        range,
        id: py::name::Name::new(id),
        ctx,
    })
}

impl Rewriter {
    /// The type and method of `T.method`, for `T` a builtin type name the
    /// program leaves alone.
    fn through_type<'e>(&self, func: &'e py::Expr) -> Option<(&'e str, &'e str)> {
        let py::Expr::Attribute(a) = func else {
            return None;
        };
        let py::Expr::Name(t) = &*a.value else {
            return None;
        };
        let ty = t.id.as_str();
        (TYPES.contains(&ty) && !self.shadowed.contains(ty)).then_some((ty, a.attr.as_str()))
    }

    fn fromkeys(&self, c: &mut py::ExprCall) -> py::Expr {
        let range = c.range();
        let n = self.made.get();
        self.made.set(n + 1);
        let (key, held) = (format!("fromkeys$key{n}"), format!("fromkeys$value{n}"));
        let mut args = std::mem::take(&mut c.arguments.args).into_vec();
        let value = (args.len() == 2).then(|| args.pop().expect("two arguments"));
        let iter = args.pop().expect("keys");
        let store = |id: &str| name_expr(id, range, py::ExprContext::Store);
        let comprehension = |target, iter| py::Comprehension {
            range,
            node_index: Default::default(),
            target,
            iter,
            ifs: Vec::new(),
            is_async: false,
        };
        let mut generators = Vec::new();
        let element = match value {
            None => py::Expr::NoneLiteral(py::ExprNoneLiteral {
                node_index: Default::default(),
                range,
            }),
            Some(v)
                if matches!(
                    v,
                    py::Expr::NumberLiteral(_)
                        | py::Expr::StringLiteral(_)
                        | py::Expr::BytesLiteral(_)
                        | py::Expr::BooleanLiteral(_)
                        | py::Expr::NoneLiteral(_)
                        | py::Expr::Name(_)
                ) =>
            {
                v
            }
            Some(v) => {
                generators.push(comprehension(
                    store(&held),
                    py::Expr::List(py::ExprList {
                        node_index: Default::default(),
                        range,
                        elts: vec![v],
                        ctx: py::ExprContext::Load,
                    }),
                ));
                name_expr(&held, range, py::ExprContext::Load)
            }
        };
        generators.push(comprehension(store(&key), iter));
        py::Expr::DictComp(py::ExprDictComp {
            node_index: Default::default(),
            range,
            key: Some(Box::new(name_expr(&key, range, py::ExprContext::Load))),
            value: Box::new(element),
            generators,
        })
    }

    fn maketrans(&self, c: &mut py::ExprCall) -> py::Expr {
        let mut args = std::mem::take(&mut c.arguments.args).into_vec();
        let deleted = (args.len() == 3).then(|| args.pop().expect("three arguments"));
        let to = args.pop().expect("two arguments");
        let from = args.pop().expect("two arguments");
        let empty =
            |e: &py::Expr| matches!(e, py::Expr::StringLiteral(s) if s.value.to_str().is_empty());
        let pairs = "{ord(__x): ord(__y) for __x, __y in zip(__a, __b)}";
        let drops = "{ord(__c): None for __c in __z}";
        let template = match (empty(&from) && empty(&to), deleted.is_some()) {
            (true, true) => drops.to_string(),
            (false, true) => format!("{{**{pairs}, **{drops}}}"),
            _ => pairs.to_string(),
        };
        let mut table = *ruff_python_parser::parse_expression(&template)
            .expect("a translation table template parses")
            .into_syntax()
            .body;
        let mut fill: HashMap<String, py::Expr> = HashMap::default();
        for (name, value) in [("__a", from), ("__b", to)]
            .into_iter()
            .chain(deleted.map(|z| ("__z", z)))
        {
            fill.insert(name.to_string(), value);
        }
        Fill(fill).visit_expr(&mut table);
        table
    }
}

/// `iter(f, sentinel)` as the call of the generator it is.
pub(crate) fn until(body: &mut [py::Stmt]) {
    struct Until;
    impl Transformer for Until {
        fn visit_expr(&self, e: &mut py::Expr) {
            walk_expr(self, e);
            if let py::Expr::Call(c) = e
                && c.arguments.args.len() == 2
                && let py::Expr::Name(f) = &mut *c.func
                && f.id.as_str() == "iter"
            {
                f.id = py::name::Name::new("__iter_until");
            }
        }
    }
    if crate::sugar::binds_module_name(body, "iter") {
        return;
    }
    for s in body {
        Until.visit_stmt(s);
    }
}

/// The keywords of a call of the builtin `name` moved to their places,
/// where they fill them without a gap.
pub(crate) fn by_position(name: &str, c: &mut py::ExprCall) {
    let Some((_, before, places)) = KEYWORDS.iter().find(|(n, ..)| *n == name) else {
        return;
    };
    let given = c.arguments.args.len();
    let n = c.arguments.keywords.len();
    if n == 0 || given < *before || c.arguments.args.iter().any(|a| a.is_starred_expr()) {
        return;
    }
    let place = |k: &py::Keyword| {
        let arg = k.arg.as_ref()?;
        let at = places.iter().position(|p| *p == arg.as_str())? + before;
        (given..given + n).contains(&at).then_some(at)
    };
    let places: Option<Vec<usize>> = c.arguments.keywords.iter().map(place).collect();
    if !places.is_some_and(|p| p.is_sorted()) {
        return;
    }
    let mut args = std::mem::take(&mut c.arguments.args).into_vec();
    args.extend(
        std::mem::take(&mut c.arguments.keywords)
            .into_iter()
            .map(|k| k.value),
    );
    c.arguments.args = args.into_boxed_slice();
}

/// `template` with the names of `fill` replaced, every node at `range`.
fn expression(
    template: &str,
    fill: Vec<(String, py::Expr)>,
    range: ruff_text_size::TextRange,
) -> py::Expr {
    let mut e = *ruff_python_parser::parse_expression(template)
        .expect("a call written here parses")
        .into_syntax()
        .body;
    py::relocate::relocate_expr(&mut e, range);
    Fill(fill.into_iter().collect()).visit_expr(&mut e);
    e
}

impl Rewriter {
    /// What the call `name(...)` of a builtin is written as, where its
    /// arguments are spread in or are an encoding.
    fn respelled(&self, name: &str, c: &mut py::ExprCall) -> Option<py::Expr> {
        let range = c.range();
        let args = &c.arguments.args;
        if let ("str" | "bytes", 2 | 3, true) = (name, args.len(), c.arguments.keywords.is_empty())
            && !args.iter().any(|a| a.is_starred_expr())
        {
            let mut args = std::mem::take(&mut c.arguments.args).into_vec();
            let object = args.remove(0);
            let method = if name == "str" { "decode" } else { "encode" };
            c.arguments.args = args.into_boxed_slice();
            *c.func = py::Expr::Attribute(py::ExprAttribute {
                node_index: Default::default(),
                range: c.func.range(),
                value: Box::new(object),
                attr: py::Identifier::new(method, c.func.range()),
                ctx: py::ExprContext::Load,
            });
            return None;
        }
        let starred = args.iter().position(|a| a.is_starred_expr())?;
        let list = |args: Vec<py::Expr>| {
            py::Expr::List(py::ExprList {
                node_index: Default::default(),
                range,
                elts: args,
                ctx: py::ExprContext::Load,
            })
        };
        match name {
            "min" | "max" => {
                let args = std::mem::take(&mut c.arguments.args).into_vec();
                c.arguments.args = Box::new([list(args)]);
                None
            }
            "zip" | "print" if starred + 1 < args.len() => {
                let args = std::mem::take(&mut c.arguments.args).into_vec();
                c.arguments.args = Box::new([py::Expr::Starred(py::ExprStarred {
                    node_index: Default::default(),
                    range,
                    value: Box::new(list(args)),
                    ctx: py::ExprContext::Load,
                })]);
                None
            }
            _ if c.arguments.keywords.is_empty() => {
                let (_, least, most) = SPREADS.iter().find(|(n, ..)| *n == name)?;
                let call = |n: usize| {
                    let args: Vec<String> = (0..n).map(|i| format!("__p[{i}]")).collect();
                    format!("{name}({})", args.join(", "))
                };
                let calls = (*least..*most).fold(String::new(), |text, n| {
                    format!("{text}{} if len(__p) == {n} else ", call(n))
                });
                let args = std::mem::take(&mut c.arguments.args).into_vec();
                Some(expression(
                    &format!("(lambda __p: {calls}{})(__args)", call(*most)),
                    vec![("__args".to_string(), list(args))],
                    range,
                ))
            }
            _ => None,
        }
    }
}

/// `partial(f, **given)` for a builtin `f`.
pub(crate) fn partial(c: &py::ExprCall) -> Option<py::Expr> {
    let [py::Expr::Name(f)] = &*c.arguments.args else {
        return None;
    };
    let (_, params, call) = PARTIALS.iter().find(|(n, ..)| *n == f.id.as_str())?;
    let mut params = params.to_string();
    let mut fill = Vec::new();
    for (i, k) in c.arguments.keywords.iter().enumerate() {
        let from = params.find(&format!("{}=", k.arg.as_ref()?))? + k.arg.as_ref()?.len() + 1;
        let to = params[from..].find(", ").map_or(params.len(), |n| from + n);
        params.replace_range(from..to, &format!("__given{i}"));
        fill.push((format!("__given{i}"), k.value.clone()));
    }
    Some(expression(
        &format!("lambda {params}: {call}"),
        fill,
        c.range(),
    ))
}

impl Transformer for Rewriter {
    fn visit_expr(&self, e: &mut py::Expr) {
        walk_expr(self, e);
        let py::Expr::Call(c) = e else {
            return;
        };
        if let py::Expr::Name(f) = &*c.func
            && matches!(
                f.id.as_str(),
                "copy$copy" | "copy$deepcopy" | "__dataclasses$replace"
            )
            && matches!(c.arguments.args.first(), Some(a) if !a.is_starred_expr())
        {
            let range = c.range();
            let made = std::mem::replace(e, name_expr(LIKE, range, py::ExprContext::Load));
            *e = crate::spreads::call(LIKE, vec![made], range);
            return;
        }
        // `fields(x)` of a class or an instance: the class says.
        if let py::Expr::Name(f) = &*c.func
            && f.id.as_str() == "__dataclasses$fields"
            && let [_] = &*c.arguments.args
        {
            let of = std::mem::take(&mut c.arguments.args).into_vec().remove(0);
            let of_class = matches!(&of, py::Expr::Name(n) if self.classes.contains(n.id.as_str()));
            let method = if of_class {
                "__fields__"
            } else {
                "__own_fields__"
            };
            *c.func = py::Expr::Attribute(py::ExprAttribute {
                node_index: Default::default(),
                range: c.range(),
                value: Box::new(of),
                attr: py::Identifier::new(method, c.range()),
                ctx: py::ExprContext::Load,
            });
            return;
        }
        if let py::Expr::Name(f) = &*c.func {
            let name = f.id.to_string();
            if !self.shadowed.contains(name.as_str()) {
                by_position(&name, c);
                if let Some(made) = self.respelled(&name, c) {
                    *e = made;
                }
            }
            return;
        }
        let Some((ty, method)) = self.through_type(&c.func) else {
            return;
        };
        let plain = c.arguments.keywords.is_empty()
            && !c
                .arguments
                .args
                .iter()
                .any(|a| matches!(a, py::Expr::Starred(_)));
        match (ty, method, c.arguments.args.len()) {
            ("dict", "fromkeys", 1 | 2) if plain => *e = self.fromkeys(c),
            ("str", "maketrans", 2 | 3) if plain => *e = self.maketrans(c),
            (_, _, 1..) if crate::diagnostics::is_unbound_method(ty, method) => {
                if matches!(c.arguments.args[0], py::Expr::Starred(_)) {
                    return;
                }
                let mut args = std::mem::take(&mut c.arguments.args).into_vec();
                let receiver = args.remove(0);
                c.arguments.args = args.into_boxed_slice();
                if let py::Expr::Attribute(a) = &mut *c.func {
                    *a.value = receiver;
                }
            }
            _ => {}
        }
    }

    fn visit_stmt(&self, s: &mut py::Stmt) {
        walk_stmt(self, s);
    }
}
