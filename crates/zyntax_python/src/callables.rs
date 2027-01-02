//! Functions as values that take their arguments in every way Python
//! has. A function value's code takes one dynamic value per parameter,
//! which leaves no room for `*args`, `**kwargs` or keyword-only
//! parameters. A function that has them and is used as a value gets a
//! binder: a function of one parameter, the list of what a call passed,
//! which finds each parameter in it. Keywords travel at the end of that
//! list, behind the missing-argument marker.
//!
//! Decorators are written here as the calls they are: `@d` over `def f`
//! is `f = d(f)`. A decorated method calls a module variable holding what
//! the decorator returned.

use crate::dataclass::Fill;
use crate::scope::Scope;
use crate::{Error, Result};
use ruff_python_ast as py;
use ruff_python_ast::visitor::transformer::{Transformer, walk_expr, walk_stmt};
use ruff_python_ast::visitor::{Visitor, walk_expr as read_expr, walk_stmt as read_stmt};
use ruff_text_size::{Ranged, TextRange, TextSize};
use rustc_hash::{FxHashMap as HashMap, FxHashSet as HashSet};
use std::cell::RefCell;

/// What a call through a value with keywords or `*` arguments calls, with
/// the function, the positional arguments, the keywords as a dict and the
/// `**` operands as a list.
pub(crate) const CALL_WITH: &str = "__call_with";
/// The parameter of a function that takes the list of its arguments.
pub(crate) const PACKED: &str = "__packed";
/// Ends the names of the attributes a cached property keeps its value in.
pub(crate) const CACHED: &str = "__cached";

/// The names a binder and a decorated function go by end in the
/// function's own, which is what `__name__` reads.
const BINDER: &str = "star$";
const DECORATED: &str = "decorated$";

const SOURCE: &str = r#"
def __bind(name: Any, names: Any, required: Any, positional: int, posonly: int, own: int, star: bool, extra: bool, packed: list) -> list:
    given: Any = None
    count = len(packed)
    if count > 1 and __absent__(packed[count - 2]):
        given = packed[count - 1]
        count = count - 2
    out: list = []
    lost: list = []
    lost_named: list = []
    misplaced: list = []
    total = len(names)
    used = 0
    for i in range(total):
        value: Any = __missing__()
        key: Any = names[i]
        if i < positional and i < count:
            value = packed[i]
            if given is not None and i >= posonly and key in given:
                raise TypeError(str(name) + "() got multiple values for argument '" + str(key) + "'")
        elif given is not None and i >= posonly and key in given:
            value = given[key]
            used += 1
        elif required[i]:
            if i < positional:
                lost.append(key)
            else:
                lost_named.append(key)
        out.append(value)
    if given is not None and not extra and used < len(given):
        for key in given:
            at = -1
            for i in range(total):
                if names[i] == key:
                    at = i
            if at < 0:
                raise TypeError(str(name) + "() got an unexpected keyword argument '" + str(key) + "'")
            if at < posonly:
                misplaced.append(key)
        if len(misplaced) > 0:
            raise TypeError(str(name) + "() got some positional-only arguments passed as keyword arguments: '" + ", ".join([str(k) for k in misplaced]) + "'")
    if count > positional and not star:
        least = 0
        for i in range(positional):
            if required[i]:
                least += 1
        most = positional + own
        text = str(most) if least == positional else "from " + str(least + own) + " to " + str(most)
        raise TypeError(str(name) + "() takes " + text + " positional argument" + ("" if most == 1 else "s") + " but " + __given(count + own, names[positional:], given) + " given")
    if len(lost) > 0:
        raise TypeError(str(name) + "() missing " + __named(lost, "positional"))
    if len(lost_named) > 0:
        raise TypeError(str(name) + "() missing " + __named(lost_named, "keyword-only"))
    if star:
        rest: list = packed[positional:count] if count > positional else []
        out.append(tuple(rest))
    if extra:
        others: dict = {}
        if given is not None:
            for key in given:
                at = -1
                for i in range(posonly, total):
                    if names[i] == key:
                        at = i
                if at < 0:
                    others[key] = given[key]
        out.append(others)
    return out
def __given(count: int, only: Any, given: Any) -> str:
    named = 0
    if given is not None:
        for key in only:
            if key in given:
                named += 1
    if named == 0:
        return str(count) + (" was" if count == 1 else " were")
    return str(count) + " positional argument" + ("" if count == 1 else "s") + " (and " + str(named) + " keyword-only argument" + ("" if named == 1 else "s") + ") were"
def __named(lost: list, kind: str) -> str:
    n = len(lost)
    texts = ["'" + str(k) + "'" for k in lost]
    if n == 1:
        return "1 required " + kind + " argument: " + texts[0]
    if n == 2:
        return "2 required " + kind + " arguments: " + texts[0] + " and " + texts[1]
    return str(n) + " required " + kind + " arguments: " + ", ".join(texts[:-1]) + ", and " + texts[-1]
def __star_args(packed: list) -> Any:
    count = len(packed)
    if count > 1 and __absent__(packed[count - 2]):
        rest: list = packed[:count - 2]
        return tuple(rest)
    return tuple(packed)
def __star_kw(packed: list) -> dict:
    out: dict = {}
    count = len(packed)
    if count > 1 and __absent__(packed[count - 2]):
        given: Any = packed[count - 1]
        for key in given:
            out[key] = given[key]
    return out
def __call_with(f: Any, args: list, named: Any, spreads: Any) -> Any:
    kw: dict = {}
    if named is not None:
        for key in named:
            kw[key] = named[key]
    if spreads is not None:
        for spread in spreads:
            for key in spread:
                if key in kw:
                    raise TypeError("got multiple values for keyword argument '" + str(key) + "'")
                kw[key] = spread[key]
    sig: Any = __signature__(f)
    if sig is None and hasattr(f, "__call__"):
        f = f.__call__
        sig = __signature__(f)
    if sig is None or sig[2] is False:
        if len(kw) > 0:
            raise TypeError(__callee(f) + "() takes no keyword arguments")
        return __apply(f, args)
    if len(kw) > 0:
        packed: list = list(args)
        packed.append(__missing__())
        packed.append(kw)
        args = packed
    if sig[1] is None:
        return __call_packed__(f, args)
    names: Any = sig[1]
    return __apply(f, __bind(sig[0], names, sig[2], len(names), 0, 0, False, False, args))
def __print_with(texts: list[str], kw: Any) -> None:
    sep = " "
    end = "\n"
    file: Any = None
    for key in kw:
        value: Any = kw[key]
        if key == "sep":
            sep = " " if value is None else str(value)
        elif key == "end":
            end = "\n" if value is None else str(value)
        elif key == "file":
            file = value
        elif key != "flush":
            raise TypeError("print() got an unexpected keyword argument '" + str(key) + "'")
    text = sep.join(texts) + end
    if file is None:
        print(text, end="")
    else:
        file.write(text)
def __callee(f: Any) -> str:
    if isinstance(f, str):
        return f
    return type(f)
def __apply(f: Any, args: list) -> Any:
    n = len(args)
    if n == 0:
        return f()
    if n == 1:
        return f(args[0])
    if n == 2:
        return f(args[0], args[1])
    if n == 3:
        return f(args[0], args[1], args[2])
    if n == 4:
        return f(args[0], args[1], args[2], args[3])
    if n == 5:
        return f(args[0], args[1], args[2], args[3], args[4])
    if n == 6:
        return f(args[0], args[1], args[2], args[3], args[4], args[5])
    if n == 7:
        return f(args[0], args[1], args[2], args[3], args[4], args[5], args[6])
    if n == 8:
        return f(args[0], args[1], args[2], args[3], args[4], args[5], args[6], args[7])
    raise TypeError("a call through a value passes at most 8 arguments, not " + str(n))
"#;

/// The parameters of a function as a call sees them.
#[derive(Clone, Default)]
struct Parameters {
    /// Positional ones first, then the keyword-only ones.
    names: Vec<String>,
    defaults: Vec<Option<py::Expr>>,
    posonly: usize,
    positional: usize,
    rest: Option<String>,
    kw: Option<String>,
    /// How many arguments before these a message counts: the instance a
    /// method is called on.
    own: usize,
}

impl Parameters {
    fn of(ps: &py::Parameters) -> Parameters {
        let mut out = Parameters {
            posonly: ps.posonlyargs.len(),
            positional: ps.posonlyargs.len() + ps.args.len(),
            rest: ps.vararg.as_ref().map(|r| r.name.to_string()),
            kw: ps.kwarg.as_ref().map(|k| k.name.to_string()),
            ..Default::default()
        };
        for p in ps
            .posonlyargs
            .iter()
            .chain(ps.args.iter())
            .chain(ps.kwonlyargs.iter())
        {
            out.names.push(p.parameter.name.to_string());
            out.defaults.push(p.default.as_deref().cloned());
        }
        out
    }

    /// A method's parameters without the first.
    fn without_receiver(mut self) -> Parameters {
        if self.positional > 0 {
            self.names.remove(0);
            self.defaults.remove(0);
            self.positional -= 1;
            self.posonly = self.posonly.saturating_sub(1);
            self.own = 1;
        }
        self
    }

    /// Whether a function value of one argument per parameter cannot
    /// carry what a call may pass.
    fn needs_binder(&self) -> bool {
        self.posonly > 0
            || self.names.len() > self.positional
            || self.rest.is_some()
            || self.kw.is_some()
    }

    /// Whether these arguments give every parameter one value.
    fn accepts(&self, args: &[py::Expr], keywords: &[py::Keyword]) -> bool {
        if args.len() > self.positional && self.rest.is_none() {
            return false;
        }
        let mut given: Vec<bool> = (0..self.names.len())
            .map(|i| i < self.positional && i < args.len())
            .collect();
        for k in keywords {
            let Some(arg) = &k.arg else { return false };
            match self.names.iter().position(|n| n == arg.as_str()) {
                Some(i) if i >= self.posonly => {
                    if std::mem::replace(&mut given[i], true) {
                        return false;
                    }
                }
                _ if self.kw.is_some() => {}
                _ => return false,
            }
        }
        given
            .iter()
            .zip(&self.defaults)
            .all(|(given, default)| *given || default.is_some())
    }

    /// `__bind(...)` of the list `packed`.
    fn bind(&self, name: &str) -> String {
        let names: Vec<String> = self.names.iter().map(|n| format!("{n:?}")).collect();
        let required: Vec<&str> = self
            .defaults
            .iter()
            .map(|d| if d.is_some() { "False" } else { "True" })
            .collect();
        let truth = |b: bool| if b { "True" } else { "False" };
        format!(
            "__bind({:?}, [{}], [{}], {}, {}, {}, {}, {}, __packed)",
            shown(name),
            names.join(", "),
            required.join(", "),
            self.positional,
            self.posonly,
            self.own,
            truth(self.rest.is_some()),
            truth(self.kw.is_some()),
        )
    }

    /// Parameter `i` read from what `__bind` found, its default filled in
    /// for `default` when it has one.
    fn read(&self, i: usize, default: &str) -> String {
        if self.defaults[i].is_some() {
            format!("({default} if __absent__(__s[{i}]) else __s[{i}])")
        } else {
            format!("__s[{i}]")
        }
    }
}

/// A function's own name: the part after its module and what this pass
/// puts before it.
pub(crate) fn shown(name: &str) -> &str {
    name.rsplit('$').next().unwrap_or(name)
}

/// `name` with `mark` before its last part, in the same module.
fn marked(name: &str, mark: &str) -> String {
    let own = shown(name);
    format!("{}{mark}{own}", &name[..name.len() - own.len()])
}

/// The function binding the arguments of the module function or class `f`.
pub(crate) fn binder_name(f: &str) -> String {
    marked(f, BINDER)
}

/// Whether the function called `name` takes the list of its arguments.
pub(crate) fn is_binder(name: &str) -> bool {
    name[..name.len() - shown(name).len()].ends_with(BINDER)
}

/// The module function `binder` binds the arguments of, when it is one.
pub(crate) fn bound_by(binder: &str) -> Option<String> {
    let own = shown(binder);
    let module = binder[..binder.len() - own.len()].strip_suffix(BINDER)?;
    Some(format!("{module}{own}"))
}

fn parse(source: &str) -> Vec<py::Stmt> {
    ruff_python_parser::parse_module(source)
        .expect("a function rewrite parses")
        .into_syntax()
        .body
        .into_iter()
        .collect()
}

/// `source` parsed with every node at `at` and the names in `fill`
/// replaced by what they stand for.
pub(crate) fn parse_at(
    source: &str,
    at: TextRange,
    fill: HashMap<String, py::Expr>,
) -> Vec<py::Stmt> {
    let mut stmts = parse(source);
    let fill = Fill(fill);
    for s in stmts.iter_mut() {
        crate::sugar::Relocate(at).visit_stmt(s);
        fill.visit_stmt(s);
    }
    stmts
}

fn name(id: &str, range: TextRange) -> py::Expr {
    py::Expr::Name(py::ExprName {
        node_index: Default::default(),
        range,
        id: py::name::Name::new(id),
        ctx: py::ExprContext::Load,
    })
}

/// `f(args, **keywords)` as the call of [`CALL_WITH`] that makes it.
pub(crate) fn general_call(
    f: py::Expr,
    args: Vec<py::Expr>,
    keywords: Vec<py::Keyword>,
    range: TextRange,
) -> py::Expr {
    let list = |elts: Vec<py::Expr>| {
        py::Expr::List(py::ExprList {
            node_index: Default::default(),
            range,
            elts,
            ctx: py::ExprContext::Load,
        })
    };
    let none = || {
        py::Expr::NoneLiteral(py::ExprNoneLiteral {
            node_index: Default::default(),
            range,
        })
    };
    let args = if args.iter().any(|a| matches!(a, py::Expr::Starred(_))) {
        crate::spreads::display_of(crate::spreads::Wrap::List, args, range)
    } else {
        list(args)
    };
    let mut items = Vec::new();
    let mut spreads = Vec::new();
    for k in keywords {
        match k.arg {
            Some(arg) => items.push(py::DictItem {
                key: Some(crate::spreads::key(arg.as_str(), range)),
                value: k.value,
            }),
            None => spreads.push(k.value),
        }
    }
    let named = if items.is_empty() {
        none()
    } else {
        py::Expr::Dict(py::ExprDict {
            node_index: Default::default(),
            range,
            items,
        })
    };
    let spreads = if spreads.is_empty() {
        none()
    } else {
        list(spreads)
    };
    py::Expr::Call(py::ExprCall {
        node_index: Default::default(),
        range_start: range.start(),
        func: Box::new(name(CALL_WITH, range)),
        arguments: py::Arguments {
            node_index: Default::default(),
            range,
            args: vec![f, args, named, spreads].into_boxed_slice(),
            keywords: Default::default(),
        },
    })
}

/// The functions of [`SOURCE`] that `body` calls, and what those call.
fn support(body: &[py::Stmt], late: bool) -> Vec<py::Stmt> {
    struct Named(HashSet<String>);
    impl<'a> Visitor<'a> for Named {
        fn visit_expr(&mut self, e: &'a py::Expr) {
            if let py::Expr::Name(n) = e
                && n.id.starts_with("__")
            {
                self.0.insert(n.id.to_string());
            }
            read_expr(self, e);
        }
    }
    let mut named = Named(HashSet::default());
    for s in body {
        named.visit_stmt(s);
    }
    if late {
        named.0.insert(CALL_WITH.to_string());
    }
    // Most programs name none of them, and the source is long to parse.
    let wanted = |n: &String| SOURCE.contains(&format!("def {n}("));
    if !named.0.iter().any(wanted) {
        return Vec::new();
    }
    let mut left = parse(SOURCE);
    let mut added = Vec::new();
    loop {
        let before = left.len();
        for s in std::mem::take(&mut left) {
            match &s {
                py::Stmt::FunctionDef(f) if named.0.contains(f.name.as_str()) => {
                    named.visit_stmt(&s);
                    added.push(s);
                }
                _ => left.push(s),
            }
        }
        if left.len() == before {
            return added;
        }
    }
}

thread_local! {
    static LATE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Notes that a lowering met a call only [`CALL_WITH`] can make, so the
/// program is read again with it.
pub(crate) fn note_late() {
    LATE.with(|l| l.set(true));
}

/// Whether [`note_late`] ran since the last asking.
pub(crate) fn take_late() -> bool {
    LATE.with(|l| l.take())
}

/// `late` is whether an earlier reading found a call that binds its
/// arguments when it runs.
pub(crate) fn rewrite(
    body: &mut Vec<py::Stmt>,
    origins: &mut Vec<Option<String>>,
    late: bool,
) -> Result<()> {
    let mut reads = Reads::default();
    for s in body.iter() {
        if let py::Stmt::ClassDef(c) = s {
            reads.own.insert(c.name.to_string());
            for m in &c.body {
                if let py::Stmt::FunctionDef(f) = m {
                    reads.methods.insert(f.name.to_string());
                }
            }
        }
    }
    for (s, origin) in body.iter().zip(origins.iter()) {
        reads.in_prelude = origin.as_deref() == Some(crate::PRELUDE);
        reads.visit_stmt(s);
    }
    if !reads.any && !late {
        return Ok(());
    }
    // Decorators and nested functions, which make values of functions.
    let mut maker = Maker {
        reads: &reads,
        functions: HashMap::default(),
        after: Vec::new(),
    };
    if reads.decorated {
        for s in body.iter() {
            if let py::Stmt::FunctionDef(f) = s {
                maker.functions.insert(f.name.to_string(), f.clone());
            }
        }
    }
    let mut out = Vec::with_capacity(body.len());
    let mut kept = Vec::with_capacity(body.len());
    for (s, origin) in std::mem::take(body)
        .into_iter()
        .zip(std::mem::take(origins))
    {
        let mut made = maker.stmt(s, false).map_err(|e| match &origin {
            Some(m) => e.in_module(m),
            None => e,
        })?;
        made.append(&mut maker.after);
        kept.extend(std::iter::repeat_n(origin, made.len()));
        out.extend(made);
    }
    let methods = Methods::of(&out, &reads.attrs);
    for s in out.iter_mut() {
        let py::Stmt::ClassDef(c) = s else { continue };
        let packed: Vec<py::Stmt> = c
            .body
            .iter()
            .filter_map(|m| match m {
                py::Stmt::FunctionDef(f) if methods.packed.contains(f.name.as_str()) => {
                    pack_method(c.name.as_str(), f)
                }
                _ => None,
            })
            .collect();
        c.body.extend(packed);
    }
    // The module's functions, whose calls can be checked here.
    let mut constructors: HashMap<String, Constructor> = HashMap::default();
    let mut functions: HashMap<String, Parameters> = HashMap::default();
    let mut classes: HashSet<String> = HashSet::default();
    let mut bound: HashMap<String, u32> = HashMap::default();
    for s in &out {
        match s {
            py::Stmt::FunctionDef(f) => {
                *bound.entry(f.name.to_string()).or_default() += 1;
                functions.insert(f.name.to_string(), Parameters::of(&f.parameters));
            }
            py::Stmt::ClassDef(c) => {
                *bound.entry(c.name.to_string()).or_default() += 1;
                classes.insert(c.name.to_string());
                constructors.insert(c.name.to_string(), Constructor::of(c));
            }
            other => {
                let one = std::slice::from_ref(other);
                for n in Scope::of_function(&holder(one)).bound {
                    *bound.entry(n).or_default() += 1;
                }
            }
        }
    }
    functions.retain(|n, _| bound.get(n) == Some(&1));
    classes.retain(|n| bound.get(n) == Some(&1));
    let mut docs: HashMap<String, Option<py::Expr>> = HashMap::default();
    if reads.docs {
        for s in &out {
            let (id, body) = match s {
                py::Stmt::FunctionDef(f) => (&f.name, &f.body),
                py::Stmt::ClassDef(c) => (&c.name, &c.body),
                _ => continue,
            };
            docs.insert(id.to_string(), docstring(body).cloned());
        }
    }
    let constructors: HashMap<String, Parameters> = classes
        .iter()
        .filter_map(|c| Some((c.clone(), Constructor::lookup(&constructors, c, 0)?)))
        .filter(|(_, ps)| ps.needs_binder())
        .collect();
    let statics = Statics::of(&out);
    let user = Uses {
        split: &methods.split,
        constructors: &constructors,
        statics: &statics,
        functions: &functions,
        classes: &classes,
        docs: &docs,
        shadowed: RefCell::new(Vec::new()),
        values: RefCell::new(HashSet::default()),
        unbound: Default::default(),
    };
    for s in out.iter_mut() {
        user.visit_stmt(s);
    }
    let values = user.values.into_inner();
    let unbound = user.unbound.into_inner();
    for (s, origin) in out.into_iter().zip(kept) {
        let of_class: Vec<py::Stmt> = match &s {
            py::Stmt::ClassDef(c) => unbound
                .values()
                .filter(|(owner, _)| owner == c.name.as_str())
                .map(|(_, f)| py::Stmt::FunctionDef(f.clone()))
                .collect(),
            _ => Vec::new(),
        };
        let mut binder = match &s {
            py::Stmt::FunctionDef(f) if values.contains(f.name.as_str()) => {
                binder(f.name.as_str(), &functions[f.name.as_str()], f.range)
            }
            py::Stmt::ClassDef(c) if values.contains(c.name.as_str()) => {
                // The class itself is the value; its adapter calls the
                // binder.
                let mut made = binder(
                    c.name.as_str(),
                    &constructors[c.name.as_str()],
                    c.name.range,
                );
                made.truncate(1);
                made
            }
            _ => Vec::new(),
        };
        binder.extend(of_class);
        origins.extend(std::iter::repeat_n(origin, binder.len() + 1));
        body.push(s);
        body.extend(binder);
    }
    let added = support(body, late);
    let at = origins
        .iter()
        .position(|o| o.as_deref() != Some(crate::PRELUDE))
        .unwrap_or(origins.len());
    origins.splice(
        at..at,
        std::iter::repeat_n(Some(crate::PRELUDE.to_string()), added.len()),
    );
    body.splice(at..at, added);
    Ok(())
}

/// What a class says of its own constructor.
struct Constructor {
    init: Option<Parameters>,
    bases: Vec<String>,
}

impl Constructor {
    fn of(c: &py::StmtClassDef) -> Constructor {
        let init = c.body.iter().find_map(|s| match s {
            py::Stmt::FunctionDef(f) if f.name.as_str() == "__init__" => {
                Some(Parameters::of(&f.parameters).without_receiver())
            }
            _ => None,
        });
        let bases = c
            .arguments
            .iter()
            .flat_map(|a| a.args.iter())
            .filter_map(|b| match b {
                py::Expr::Name(n) => Some(n.id.to_string()),
                _ => None,
            })
            .collect();
        Constructor { init, bases }
    }

    fn lookup(all: &HashMap<String, Constructor>, class: &str, depth: usize) -> Option<Parameters> {
        let own = all.get(class)?;
        if own.init.is_some() || depth > 16 {
            return own.init.clone();
        }
        own.bases
            .iter()
            .find_map(|b| Self::lookup(all, b, depth + 1))
    }
}

/// Whether `f` is a static or class method.
pub(crate) fn is_static(f: &py::StmtFunctionDef) -> bool {
    f.decorator_list.iter().any(|d| {
        matches!(&d.expression, py::Expr::Name(n)
            if matches!(n.id.as_str(), "staticmethod" | "classmethod"))
    })
}

/// What each class's own methods are, and its bases.
struct Statics(HashMap<String, (HashMap<String, Method>, Vec<String>)>);

enum Method {
    /// A static or class method, which is a function.
    Static,
    /// A method of an instance, by its parameters.
    Instance(Parameters),
    /// A property, or a method another decorator made.
    Other,
}

impl Statics {
    fn of(body: &[py::Stmt]) -> Statics {
        let mut all = HashMap::default();
        for s in body {
            let py::Stmt::ClassDef(c) = s else { continue };
            let methods = c
                .body
                .iter()
                .filter_map(|m| match m {
                    py::Stmt::FunctionDef(f) => Some((
                        f.name.to_string(),
                        if is_static(f) {
                            Method::Static
                        } else if f.decorator_list.is_empty() {
                            Method::Instance(Parameters::of(&f.parameters))
                        } else {
                            Method::Other
                        },
                    )),
                    _ => None,
                })
                .collect();
            all.insert(c.name.to_string(), (methods, Constructor::of(c).bases));
        }
        Statics(all)
    }

    /// The class `class.method` comes from, and what it is.
    fn method(&self, class: &str, method: &str, depth: usize) -> Option<(&str, &Method)> {
        let (methods, bases) = self.0.get(class)?;
        if let Some(found) = methods.get(method) {
            let (class, _) = self.0.get_key_value(class)?;
            return Some((class, found));
        }
        if depth > 16 {
            return None;
        }
        bases.iter().find_map(|b| self.method(b, method, depth + 1))
    }

    /// The function `class.method` is, when it is a static or class method.
    fn function(&self, class: &str, method: &str) -> Option<String> {
        match self.method(class, method, 0)? {
            (class, Method::Static) => Some(format!("{class}${method}")),
            _ => None,
        }
    }

    /// `class.method` of an instance's method, as a value: the class it is
    /// of, and the module function of the instance and the arguments that
    /// every such read is.
    fn unbound(&self, class: &str, method: &str, at: TextRange) -> Option<(String, py::Stmt)> {
        let (owner, Method::Instance(ps)) = self.method(class, method, 0)? else {
            return None;
        };
        if ps.needs_binder() || ps.names.is_empty() {
            return None;
        }
        let mut fill = HashMap::default();
        let mut params = Vec::new();
        for (i, default) in ps.defaults.iter().enumerate() {
            params.push(match default {
                Some(d) => {
                    fill.insert(format!("__d{i}"), d.clone());
                    format!("{}=__d{i}", ps.names[i])
                }
                None => ps.names[i].clone(),
            });
        }
        let source = format!(
            "def {method}({}):\n    return {owner}.{method}({})\n",
            params.join(", "),
            ps.names.join(", ")
        );
        let mut made = parse_at(&source, at, fill).pop()?;
        if let py::Stmt::FunctionDef(f) = &mut made {
            f.name.id = py::name::Name::new(format!("{owner}$unbound${method}"));
        }
        Some((owner.to_string(), made))
    }
}

/// A function around `body`, for what its scope binds.
fn holder(body: &[py::Stmt]) -> py::StmtFunctionDef {
    let Some(py::Stmt::FunctionDef(mut f)) = parse("def f():\n    pass\n").pop() else {
        unreachable!("a def")
    };
    f.body = body.iter().cloned().collect();
    f
}

fn docstring(body: &[py::Stmt]) -> Option<&py::Expr> {
    match body.first() {
        Some(py::Stmt::Expr(e)) if matches!(&*e.value, py::Expr::StringLiteral(_)) => {
            Some(&*e.value)
        }
        _ => None,
    }
}

/// The value of a module function `f` that needs a binder.
fn value_name(f: &str) -> String {
    format!("{f}$value")
}

/// Whether `function` is a method [`packed_method`] names.
pub(crate) fn is_packed(function: &str) -> bool {
    function.contains(BINDER)
}

/// The method that takes the arguments of `method` as one list, for the
/// calls that reach it through a value.
pub(crate) fn packed_method(method: &str) -> String {
    format!("{BINDER}{method}")
}

/// How the classes of a program define the methods of each name.
struct Methods {
    /// The names whose arguments one of the classes binds, and that are
    /// read as values or called through an instance.
    packed: HashSet<String>,
    /// The names the classes disagree about, so that what a call means is
    /// known when it runs.
    split: HashSet<String>,
}

impl Methods {
    fn of(body: &[py::Stmt], attrs: &HashSet<String>) -> Methods {
        let mut all: HashMap<&str, Vec<Parameters>> = HashMap::default();
        for s in body {
            let py::Stmt::ClassDef(c) = s else { continue };
            for m in &c.body {
                if let py::Stmt::FunctionDef(f) = m
                    && f.decorator_list.is_empty()
                    && f.name.as_str() != "__init__"
                {
                    all.entry(f.name.as_str())
                        .or_default()
                        .push(Parameters::of(&f.parameters));
                }
            }
        }
        let mut found = Methods {
            packed: HashSet::default(),
            split: HashSet::default(),
        };
        for (name, defs) in all {
            let shape = |ps: &Parameters| {
                (
                    ps.positional,
                    ps.names.clone(),
                    ps.rest.clone(),
                    ps.kw.clone(),
                )
            };
            let varies = defs.iter().any(|ps| ps.rest.is_some() || ps.kw.is_some())
                && defs.iter().any(|ps| shape(ps) != shape(&defs[0]));
            if varies {
                found.split.insert(name.to_string());
            }
            if (varies || name == "__call__" || attrs.contains(name))
                && defs.iter().any(Parameters::needs_binder)
            {
                found.packed.insert(name.to_string());
            }
        }
        found
    }
}

/// [`packed_method`] of the method `f` of `class`.
fn pack_method(class: &str, f: &py::StmtFunctionDef) -> Option<py::Stmt> {
    let ps = Parameters::of(&f.parameters);
    if !f.decorator_list.is_empty() || ps.positional == 0 {
        return None;
    }
    let ps = ps.without_receiver();
    let range = f.name.range;
    let callee = py::Expr::Attribute(py::ExprAttribute {
        node_index: Default::default(),
        range,
        value: Box::new(name(class, range)),
        attr: f.name.clone(),
        ctx: py::ExprContext::Load,
    });
    let shown = format!("{}.{}", shown(class), f.name);
    let mut code = binding_function(
        &packed_method(f.name.as_str()),
        &shown,
        callee,
        Some("self"),
        &ps,
        range,
    );
    if let py::Stmt::FunctionDef(d) = &mut code
        && let Some(py::Stmt::FunctionDef(own)) =
            parse_at("def f(self): pass\n", range, HashMap::default()).pop()
    {
        let packed = std::mem::take(&mut d.parameters.args);
        d.parameters.args = own.parameters.args.into_iter().chain(packed).collect();
    }
    Some(code)
}

/// The binder of the module function `f`, and the variable holding it.
fn binder(f: &str, ps: &Parameters, range: TextRange) -> Vec<py::Stmt> {
    let code = marked(f, BINDER);
    let fill = [("__star".to_string(), name(&code, range))];
    let mut value = parse_at(
        "__value = __variadic__(__star)\n",
        range,
        fill.into_iter().collect(),
    );
    if let py::Stmt::Assign(a) = &mut value[0]
        && let py::Expr::Name(n) = &mut a.targets[0]
    {
        n.id = py::name::Name::new(value_name(f));
    }
    let shown = match ps.own {
        0 => f.to_string(),
        _ => format!("{f}.__init__"),
    };
    value.insert(
        0,
        binding_function(&code, &shown, name(f, range), None, ps, range),
    );
    value
}

/// The function `code` of a list, which binds what it holds to `ps` and
/// calls `callee`, with `receiver` first when there is one. `shown` names
/// the callee in an error.
fn binding_function(
    code: &str,
    shown: &str,
    callee: py::Expr,
    receiver: Option<&str>,
    ps: &Parameters,
    range: TextRange,
) -> py::Stmt {
    let mut fill = HashMap::default();
    let mut args: Vec<String> = receiver.iter().map(|r| r.to_string()).collect();
    for (i, n) in ps.names.iter().enumerate() {
        if i == ps.positional && ps.rest.is_some() {
            args.push(format!("*__s[{}]", ps.names.len()));
        }
        let default = format!("__d{i}");
        if let Some(d) = &ps.defaults[i] {
            fill.insert(default.clone(), d.clone());
        }
        let read = ps.read(i, &default);
        args.push(if i < ps.positional {
            read
        } else {
            format!("{n}={read}")
        });
    }
    if ps.rest.is_some() && ps.names.len() == ps.positional {
        args.push(format!("*__s[{}]", ps.names.len()));
    }
    if ps.kw.is_some() {
        args.push(format!(
            "**__s[{}]",
            ps.names.len() + usize::from(ps.rest.is_some())
        ));
    }
    fill.insert("__f".to_string(), callee);
    let source = format!(
        "def __code(__packed: list):\n    __s = {}\n    return __f({})\n",
        ps.bind(shown),
        args.join(", ")
    );
    let Some(py::Stmt::FunctionDef(mut made)) = parse_at(&source, range, fill).pop() else {
        unreachable!("a def")
    };
    made.name = py::Identifier::new(code, range);
    py::Stmt::FunctionDef(made)
}

/// What the program's text asks of this pass.
#[derive(Default)]
struct Reads {
    /// Whether anything here applies.
    any: bool,
    /// Whether the statement is the prelude's: its classes apply only
    /// where something else names one.
    in_prelude: bool,
    decorated: bool,
    /// Whether `__doc__` is read.
    docs: bool,
    /// The classes, whose use as a value asks for a binder.
    own: HashSet<String>,
    /// The names of the classes' methods.
    methods: HashSet<String>,
    /// The attributes read anywhere but as the function of a call.
    attrs: HashSet<String>,
    /// The names read anywhere but as the function of a call.
    values: HashSet<String>,
    /// How many functions that need a binder go by each name.
    defined: HashMap<String, u32>,
}

/// Decorators another part of the frontend reads.
fn is_known_decorator(e: &py::Expr) -> bool {
    match e {
        py::Expr::Name(n) => matches!(
            n.id.as_str(),
            "property"
                | "staticmethod"
                | "classmethod"
                | "dataclass"
                | "unique"
                | "overload"
                | "final"
                | "override"
        ),
        py::Expr::Attribute(a) => {
            matches!(a.attr.as_str(), "setter" | "getter" | "deleter")
                || matches!(&*a.value, py::Expr::Name(m)
                    if matches!(m.id.as_str(), "dataclasses" | "abc" | "enum" | "typing"))
        }
        py::Expr::Call(c) => is_known_decorator(&c.func),
        _ => false,
    }
}

/// Whether `e` names `member` of functools, however it was imported.
pub(crate) fn is_functools(e: &py::Expr, member: &str) -> bool {
    match e {
        py::Expr::Name(n) => shown(n.id.as_str()) == member,
        py::Expr::Attribute(a) => {
            a.attr.as_str() == member
                && matches!(&*a.value, py::Expr::Name(m) if m.id.as_str() == "functools")
        }
        _ => false,
    }
}

impl<'a> Visitor<'a> for Reads {
    fn visit_annotation(&mut self, _: &'a py::Expr) {}

    fn visit_stmt(&mut self, s: &'a py::Stmt) {
        // A class named by a handler, a base list or a `raise` is not
        // used as a value.
        match s {
            py::Stmt::Try(t) => {
                for s in t.body.iter().chain(&t.orelse).chain(&t.finalbody) {
                    self.visit_stmt(s);
                }
                for h in &t.handlers {
                    let py::ExceptHandler::ExceptHandler(h) = h;
                    for s in &h.body {
                        self.visit_stmt(s);
                    }
                }
                return;
            }
            py::Stmt::Raise(r)
                if r.exc
                    .as_deref()
                    .is_none_or(|e| matches!(e, py::Expr::Name(_)))
                    && r.cause.is_none() =>
            {
                return;
            }
            _ => {}
        }
        let decorators = match s {
            py::Stmt::FunctionDef(f) => {
                if Parameters::of(&f.parameters).needs_binder() {
                    *self.defined.entry(f.name.to_string()).or_default() += 1;
                    self.any |= !self.in_prelude;
                }
                &f.decorator_list
            }
            py::Stmt::ClassDef(c) => &c.decorator_list,
            _ => return read_stmt(self, s),
        };
        if decorators
            .iter()
            .any(|d| !is_known_decorator(&d.expression))
        {
            self.decorated = true;
            self.any = true;
        }
        if let py::Stmt::ClassDef(c) = s {
            for s in &c.body {
                self.visit_stmt(s);
            }
            return;
        }
        read_stmt(self, s);
    }

    fn visit_expr(&mut self, e: &'a py::Expr) {
        match e {
            py::Expr::Call(c) => {
                // A class held in a variable may have a constructor that
                // takes `*args`, as every exception's does.
                self.any |= !c.arguments.keywords.is_empty()
                    || c.arguments.args.len() > zyntax_builtins::functions::MAX_CALL_ARITY
                    || c.arguments
                        .args
                        .iter()
                        .any(|a| matches!(a, py::Expr::Starred(_)));
                // A class a value is of may be called with any arguments.
                self.any |= matches!(&*c.func, py::Expr::Name(n) if n.id.as_str() == "type");
                let tests_class = match &*c.func {
                    py::Expr::Name(n) => {
                        matches!(n.id.as_str(), "isinstance" | "issubclass" | "type")
                    }
                    // The method of a class, called where it is named.
                    py::Expr::Attribute(a)
                        if matches!(&*a.value, py::Expr::Name(n)
                            if self.own.contains(n.id.as_str())) =>
                    {
                        false
                    }
                    other => {
                        let known = match other {
                            py::Expr::Attribute(a) => self.attrs.contains(a.attr.as_str()),
                            _ => true,
                        };
                        self.visit_expr(other);
                        if let (false, py::Expr::Attribute(a)) = (known, other) {
                            self.attrs.remove(a.attr.as_str());
                        }
                        false
                    }
                };
                for (i, a) in c.arguments.args.iter().enumerate() {
                    if !(tests_class && i == 1) {
                        self.visit_expr(a);
                    }
                }
                for k in &c.arguments.keywords {
                    self.visit_expr(&k.value);
                }
                return;
            }
            py::Expr::Lambda(l) => {
                self.any |= l
                    .parameters
                    .as_deref()
                    .is_some_and(|ps| Parameters::of(ps).needs_binder());
            }
            py::Expr::Name(n) if n.ctx == py::ExprContext::Load => {
                self.any |= self.own.contains(n.id.as_str());
                self.values.insert(n.id.to_string());
            }
            // `type(x) is C` compares names.
            py::Expr::Compare(c)
                if matches!(&*c.left, py::Expr::Call(t)
                if matches!(&*t.func, py::Expr::Name(n) if n.id.as_str() == "type")) =>
            {
                self.visit_expr(&c.left);
                return;
            }
            py::Expr::Attribute(a) => {
                self.attrs.insert(a.attr.to_string());
                match a.attr.as_str() {
                    "__doc__" => {
                        self.docs = true;
                        self.any = true;
                    }
                    "__name__" | "__qualname__" => self.any = true,
                    _ => {}
                }
                if let py::Expr::Name(n) = &*a.value {
                    if self.own.contains(n.id.as_str()) {
                        self.any |= self.methods.contains(a.attr.as_str());
                    } else {
                        self.values.insert(n.id.to_string());
                    }
                    return;
                }
            }
            _ => {}
        }
        read_expr(self, e);
    }
}

/// A lambda taking `*args`, `**kwargs` or keyword-only parameters as the
/// function of its packed arguments. A default that is not a constant is
/// evaluated where the lambda is made, which this cannot express.
fn bound_lambda(l: &py::ExprLambda) -> Option<py::Expr> {
    let ps = Parameters::of(l.parameters.as_deref()?);
    let constant = |d: &py::Expr| match d {
        py::Expr::UnaryOp(u) => u.operand.is_literal_expr(),
        d => d.is_literal_expr(),
    };
    if !ps.needs_binder() || !ps.defaults.iter().flatten().all(constant) {
        return None;
    }
    let mut fill = HashMap::default();
    let mut names = ps.names.clone();
    let mut args = Vec::new();
    for (i, d) in ps.defaults.iter().enumerate() {
        let default = format!("__d{i}");
        if let Some(d) = d {
            fill.insert(default.clone(), d.clone());
        }
        args.push(ps.read(i, &default));
    }
    for last in [&ps.rest, &ps.kw].into_iter().flatten() {
        args.push(format!("__s[{}]", names.len()));
        names.push(last.clone());
    }
    fill.insert("__body".to_string(), (*l.body).clone());
    let source = format!(
        "__variadic__(lambda {PACKED}: (lambda __s: (lambda {}: __body)({}))({}))\n",
        names.join(", "),
        args.join(", "),
        ps.bind("<lambda>"),
    );
    let Some(py::Stmt::Expr(made)) = parse_at(&source, l.range, fill).pop() else {
        return None;
    };
    // A lambda is known by where it starts, so each of the three starts at
    // a place of its own within the keyword.
    let mut made = *made.value;
    if let py::Expr::Call(outer) = &mut made
        && let Some(py::Expr::Lambda(packed)) = outer.arguments.args.first_mut()
        && let py::Expr::Call(bound) = &mut *packed.body
        && let py::Expr::Lambda(read) = &mut *bound.func
        && let py::Expr::Call(called) = &mut *read.body
        && let py::Expr::Lambda(own) = &mut *called.func
    {
        let start = l.range.start();
        read.range = TextRange::new(start + TextSize::from(1), l.range.end());
        own.range = TextRange::new(start + TextSize::from(2), l.range.end());
    }
    Some(made)
}

/// The elements of `*[...]` or `*(...)`.
fn starred_items(e: &py::Expr) -> Option<&[py::Expr]> {
    let py::Expr::Starred(s) = e else {
        return None;
    };
    match &*s.value {
        py::Expr::List(l) => Some(&l.elts),
        py::Expr::Tuple(t) => Some(&t.elts),
        _ => None,
    }
}

/// `print(a, *xs, sep=s)` as `print(s.join([str(v) for v in [a, *xs]]))`.
fn print_joined(c: &mut py::ExprCall) {
    let stars = |a: &py::Expr| matches!(a, py::Expr::Starred(_));
    let spread = match &*c.arguments.keywords {
        [k] if k.arg.is_none() => Some(k.value.clone()),
        _ => None,
    };
    if !c.arguments.args.iter().any(stars) && spread.is_none() {
        return;
    }
    let range = c.range();
    let mut fill = HashMap::default();
    let args = std::mem::take(&mut c.arguments.args).into_vec();
    let items = match args.as_slice() {
        [py::Expr::Starred(only)] => match &*only.value {
            py::Expr::Generator(g) => py::Expr::ListComp(py::ExprListComp {
                node_index: Default::default(),
                range: g.range,
                elt: g.elt.clone(),
                generators: g.generators.clone(),
            }),
            other => other.clone(),
        },
        _ => py::Expr::List(py::ExprList {
            node_index: Default::default(),
            range,
            elts: args.into_iter().collect(),
            ctx: py::ExprContext::Load,
        }),
    };
    fill.insert("__items".to_string(), items);
    if let Some(spread) = spread {
        fill.insert("__kw".to_string(), spread);
        let source = "__print_with([str(__v) for __v in __items], __kw)\n";
        if let Some(py::Stmt::Expr(e)) = parse_at(source, range, fill).pop()
            && let py::Expr::Call(call) = *e.value
        {
            *c = call;
        }
        return;
    }
    let mut source = "' '.join([str(__v) for __v in __items])\n";
    let mut kept = Vec::new();
    for k in std::mem::take(&mut c.arguments.keywords) {
        match k.arg.as_ref().map(|a| a.as_str()) {
            Some("sep") if matches!(k.value, py::Expr::NoneLiteral(_)) => {}
            Some("sep") => {
                source = "__sep.join([str(__v) for __v in __items])\n";
                fill.insert("__sep".to_string(), k.value);
            }
            _ => kept.push(k),
        }
    }
    let Some(py::Stmt::Expr(text)) = parse_at(source, range, fill).pop() else {
        unreachable!("an expression")
    };
    c.arguments.args = vec![*text.value].into_boxed_slice();
    c.arguments.keywords = kept.into_iter().collect();
}

/// Writes decorators as calls, and nested functions that need a binder as
/// their own binder.
struct Maker<'r> {
    reads: &'r Reads,
    /// The module's functions, for the decorators of classes.
    functions: HashMap<String, py::StmtFunctionDef>,
    /// What follows the module statement being rewritten.
    after: Vec<py::Stmt>,
}

impl Maker<'_> {
    fn list(&mut self, body: &mut py::Suite) -> Result<()> {
        let mut out = Vec::with_capacity(body.len());
        for s in std::mem::take(body) {
            out.extend(self.stmt(s, true)?);
        }
        *body = out.into_iter().collect();
        Ok(())
    }

    fn stmt(&mut self, mut s: py::Stmt, nested: bool) -> Result<Vec<py::Stmt>> {
        match s {
            py::Stmt::FunctionDef(mut f) => {
                self.list(&mut f.body)?;
                self.function(f, nested)
            }
            py::Stmt::ClassDef(c) => self.class(c, nested),
            _ => {
                let mut failed = None;
                crate::walk::lists(&mut s, &mut |body| {
                    if let Err(e) = self.list(body) {
                        failed.get_or_insert(e);
                    }
                });
                match failed {
                    Some(e) => Err(e),
                    None => Ok(vec![s]),
                }
            }
        }
    }

    fn function(&mut self, mut f: py::StmtFunctionDef, nested: bool) -> Result<Vec<py::Stmt>> {
        let own = f.name.to_string();
        let range = f.name.range;
        let mut calls = Vec::new();
        if f.decorator_list
            .iter()
            .any(|d| !is_known_decorator(&d.expression))
        {
            for d in std::mem::take(&mut f.decorator_list) {
                calls.push(d.expression);
            }
            f.name = py::Identifier::new(marked(&own, DECORATED), range);
        }
        let stored = f.name.to_string();
        let mut out = if nested && self.is_packed(&f, !calls.is_empty()) {
            packed(f)
        } else {
            vec![py::Stmt::FunctionDef(f)]
        };
        if !calls.is_empty() {
            out.push(assign(&own, applied(calls, name(&stored, range)), range));
        }
        Ok(out)
    }

    /// Whether a nested function is made its own binder: one used as a
    /// value, or whose calls cannot be told from another's.
    fn is_packed(&self, f: &py::StmtFunctionDef, decorated: bool) -> bool {
        Parameters::of(&f.parameters).needs_binder()
            && f.decorator_list.is_empty()
            && (decorated
                || self.reads.values.contains(f.name.as_str())
                || self
                    .reads
                    .defined
                    .get(f.name.as_str())
                    .is_some_and(|n| *n > 1))
    }

    fn class(&mut self, mut c: py::StmtClassDef, nested: bool) -> Result<Vec<py::Stmt>> {
        let class = c.name.to_string();
        let mut body = Vec::with_capacity(c.body.len());
        let mut after = Vec::new();
        for s in std::mem::take(&mut c.body) {
            let py::Stmt::FunctionDef(mut f) = s else {
                body.extend(self.stmt(s, true)?);
                continue;
            };
            self.list(&mut f.body)?;
            let general = f
                .decorator_list
                .iter()
                .any(|d| !is_known_decorator(&d.expression));
            if !general {
                body.push(py::Stmt::FunctionDef(f));
                continue;
            }
            if let [d] = &*f.decorator_list
                && is_functools(&d.expression, "cached_property")
            {
                body.extend(cached_property(f));
                continue;
            }
            if f.decorator_list
                .iter()
                .any(|d| is_known_decorator(&d.expression))
            {
                return Err(Error::unsupported(
                    "a decorator beside `property`, `staticmethod` or `classmethod`",
                    &f.name,
                ));
            }
            if nested {
                return Err(Error::unsupported(
                    "a decorated method of a class inside a function",
                    &f.name,
                ));
            }
            let takes = self.wrapper(&f);
            let (method, value) = decorated_method(&class, f, takes)?;
            body.extend(method);
            after.extend(value);
        }
        c.body = body.into_iter().collect();
        let mut kept = Vec::new();
        let mut calls = Vec::new();
        for d in std::mem::take(&mut c.decorator_list) {
            if is_functools(&d.expression, "total_ordering") {
                total_ordering(&mut c)?;
            } else if is_known_decorator(&d.expression) {
                kept.push(d);
            } else {
                match self.class_decorator(&class, &d.expression) {
                    Some(made) if !nested => calls.push(made),
                    _ => {
                        return Err(Error::unsupported(
                            "a class decorator, unless it is a module function that returns the class",
                            &d.expression,
                        ));
                    }
                }
            }
        }
        c.decorator_list = kept.into_iter().collect();
        let mut out = vec![py::Stmt::ClassDef(c)];
        out.extend(after);
        // The decorator nearest the class runs first.
        for made in calls.into_iter().rev() {
            out.extend(made);
        }
        Ok(out)
    }

    /// The parameters of what the decorators of `f` return, where the
    /// program shows them.
    fn wrapper(&self, f: &py::StmtFunctionDef) -> Option<py::Parameters> {
        let mut takes = (*f.parameters).clone();
        for d in f.decorator_list.iter().rev() {
            let (head, call) = match &d.expression {
                py::Expr::Call(c) => (&*c.func, true),
                other => (other, false),
            };
            let py::Expr::Name(n) = head else { return None };
            let mut made = self.functions.get(n.id.as_str())?;
            if call {
                made = returned_def(made)?;
            }
            if !made.decorator_list.is_empty() {
                return None;
            }
            let ps = Parameters::of(&made.parameters);
            if let [given] = &*ps.names
                && returns_only(&made.body, given)
                && !assigns(&made.body, given)
            {
                continue;
            }
            let w = returned_def(made)?;
            let wraps = |d: &py::Decorator| matches!(&d.expression, py::Expr::Call(c) if is_functools(&c.func, "wraps"));
            let constant = Parameters::of(&w.parameters)
                .defaults
                .iter()
                .flatten()
                .all(is_constant);
            if !w.decorator_list.iter().all(wraps) || !constant {
                return None;
            }
            takes = (*w.parameters).clone();
            // `w` checks its annotations, in the scope that has their names.
            unannotate(&mut takes);
        }
        Some(takes)
    }

    /// `@d class C` with `d` returning the class it is given: a copy of
    /// `d` for `C`, which it names, and the call of it.
    fn class_decorator(&self, class: &str, d: &py::Expr) -> Option<Vec<py::Stmt>> {
        let (head, call) = match d {
            py::Expr::Call(c) => (&*c.func, Some(c)),
            other => (other, None),
        };
        let py::Expr::Name(n) = head else { return None };
        let mut f = self.functions.get(n.id.as_str())?.clone();
        if !f.decorator_list.is_empty() {
            return None;
        }
        let made = format!("{}${}", n.id, shown(class));
        if call.is_some() {
            // The function it returns is the one given the class.
            let Some(py::Stmt::Return(r)) = f.body.last() else {
                return None;
            };
            let Some(py::Expr::Name(inner)) = r.value.as_deref() else {
                return None;
            };
            let inner = inner.id.to_string();
            let def = f.body.iter_mut().find_map(|s| match s {
                py::Stmt::FunctionDef(d) if d.name.as_str() == inner => Some(d),
                _ => None,
            })?;
            give_class(def, class)?;
        } else {
            give_class(&mut f, class)?;
        }
        let range = d.range();
        f.name = py::Identifier::new(made.as_str(), f.name.range);
        let mut run = py::ExprCall {
            node_index: Default::default(),
            range_start: range.start(),
            func: Box::new(name(&made, range)),
            arguments: py::Arguments {
                node_index: Default::default(),
                range,
                args: Default::default(),
                keywords: Default::default(),
            },
        };
        if let Some(c) = call {
            let outer = py::ExprCall {
                func: run.func.clone(),
                ..c.clone()
            };
            run.func = Box::new(py::Expr::Call(outer));
        }
        Some(vec![
            py::Stmt::FunctionDef(f),
            py::Stmt::Expr(py::StmtExpr {
                node_index: Default::default(),
                range,
                value: Box::new(py::Expr::Call(run)),
            }),
        ])
    }
}

fn unannotate(ps: &mut py::Parameters) {
    let named = ps
        .posonlyargs
        .iter_mut()
        .chain(ps.args.iter_mut())
        .chain(ps.kwonlyargs.iter_mut())
        .map(|p| &mut p.parameter);
    let rest = ps.vararg.iter_mut().chain(ps.kwarg.iter_mut());
    for p in named.chain(rest.map(|p| &mut **p)) {
        p.annotation = None;
    }
}

/// The function defined in `f` that is all it returns.
fn returned_def(f: &py::StmtFunctionDef) -> Option<&py::StmtFunctionDef> {
    let Some(py::Stmt::Return(r)) = f.body.last() else {
        return None;
    };
    let Some(py::Expr::Name(inner)) = r.value.as_deref() else {
        return None;
    };
    let id = inner.id.as_str();
    let mut defs = f.body.iter().filter_map(|s| match s {
        py::Stmt::FunctionDef(d) if d.name.as_str() == id => Some(d),
        _ => None,
    });
    let def = defs.next()?;
    let only = defs.next().is_none() && returns_only(&f.body, id) && !assigns(&f.body, id);
    only.then_some(def)
}

/// Make `f`, whose one parameter is a class it returns, name `class`.
fn give_class(f: &mut py::StmtFunctionDef, class: &str) -> Option<()> {
    let ps = Parameters::of(&f.parameters);
    let [param] = &*ps.names else { return None };
    let scope = Scope::of_function(f);
    if ps.positional != 1
        || ps.rest.is_some()
        || ps.kw.is_some()
        || scope.bound.contains(param) && assigns(&f.body, param)
    {
        return None;
    }
    if !returns_only(&f.body, param) {
        return None;
    }
    let mut fill = HashMap::default();
    fill.insert(param.clone(), name(class, f.name.range));
    let fill = Fill(fill);
    f.parameters.args.clear();
    f.parameters.posonlyargs.clear();
    for s in f.body.iter_mut() {
        fill.visit_stmt(s);
    }
    Some(())
}

/// Whether `body` assigns the name `id`.
fn assigns(body: &[py::Stmt], id: &str) -> bool {
    struct V<'n>(&'n str, bool);
    impl<'a> Visitor<'a> for V<'_> {
        fn visit_stmt(&mut self, s: &'a py::Stmt) {
            read_stmt(self, s);
        }
        fn visit_expr(&mut self, e: &'a py::Expr) {
            if matches!(e, py::Expr::Name(n)
                if n.ctx != py::ExprContext::Load && n.id.as_str() == self.0)
            {
                self.1 = true;
            }
            read_expr(self, e);
        }
    }
    let mut v = V(id, false);
    for s in body {
        v.visit_stmt(s);
    }
    v.1
}

/// Whether `body` ends by returning `id` and returns nothing else.
fn returns_only(body: &[py::Stmt], id: &str) -> bool {
    struct V<'n>(&'n str, bool);
    let is_it = |e: Option<&py::Expr>, id: &str| matches!(e, Some(py::Expr::Name(n)) if n.id.as_str() == id);
    impl<'a> Visitor<'a> for V<'_> {
        fn visit_stmt(&mut self, s: &'a py::Stmt) {
            match s {
                py::Stmt::FunctionDef(_) | py::Stmt::ClassDef(_) => {}
                py::Stmt::Return(r) => {
                    self.1 &= matches!(r.value.as_deref(), Some(py::Expr::Name(n))
                        if n.id.as_str() == self.0);
                }
                _ => read_stmt(self, s),
            }
        }
    }
    let mut v = V(id, true);
    for s in body {
        v.visit_stmt(s);
    }
    v.1 && matches!(body.last(), Some(py::Stmt::Return(r)) if is_it(r.value.as_deref(), id))
}

/// `target = value`.
fn assign(target: &str, value: py::Expr, range: TextRange) -> py::Stmt {
    let mut fill = HashMap::default();
    fill.insert("__v".to_string(), value);
    let mut s = parse_at("__t = __v\n", range, fill).remove(0);
    if let py::Stmt::Assign(a) = &mut s
        && let py::Expr::Name(n) = &mut a.targets[0]
    {
        n.id = py::name::Name::new(target);
    }
    s
}

/// `d1(d2(value))` for the decorators `[d1, d2]`.
fn applied(decorators: Vec<py::Expr>, value: py::Expr) -> py::Expr {
    let mut value = value;
    for d in decorators.into_iter().rev() {
        let range = d.range();
        value = py::Expr::Call(py::ExprCall {
            node_index: Default::default(),
            range_start: range.start(),
            func: Box::new(d),
            arguments: py::Arguments {
                node_index: Default::default(),
                range,
                args: vec![value].into_boxed_slice(),
                keywords: Default::default(),
            },
        });
    }
    value
}

/// A nested function that takes the list of its arguments itself. A
/// default that is not a constant is evaluated once, in a function around
/// it, where the definition stands.
fn packed(mut f: py::StmtFunctionDef) -> Vec<py::Stmt> {
    let own = f.name.to_string();
    let range = f.name.range;
    let ps = Parameters::of(&f.parameters);
    let code = marked(&own, BINDER);
    let mut fill = HashMap::default();
    let mut outside: Vec<(String, py::Expr)> = Vec::new();
    let mut lines = Vec::new();
    if ps.names.is_empty() {
        if let Some(rest) = &ps.rest {
            lines.push(format!("{rest} = __star_args(__packed)"));
        }
        if let Some(kw) = &ps.kw {
            lines.push(format!("{kw} = __star_kw(__packed)"));
        }
    } else {
        lines.push(format!("__s = {}", ps.bind(&own)));
        for (i, n) in ps.names.iter().enumerate() {
            let default = format!("__d{i}");
            if let Some(d) = &ps.defaults[i] {
                if is_constant(d) {
                    fill.insert(default.clone(), d.clone());
                } else {
                    outside.push((default.clone(), d.clone()));
                }
            }
            lines.push(format!("{n} = {}", ps.read(i, &default)));
        }
        let mut at = ps.names.len();
        if let Some(rest) = &ps.rest {
            lines.push(format!("{rest} = __s[{at}]"));
            at += 1;
        }
        if let Some(kw) = &ps.kw {
            lines.push(format!("{kw} = __s[{at}]"));
        }
    }
    if ps.names.is_empty() && ps.rest.is_none() {
        // Nothing positional is taken.
        lines.insert(0, format!("__s = {}", ps.bind(&own)));
    }
    if ps.names.is_empty() && ps.kw.is_none() {
        lines.insert(0, format!("__s = {}", ps.bind(&own)));
    }
    let mut out = Vec::new();
    let generator = crate::types::is_generator(&f.body);
    let mut start = parse_at(&(lines.join("\n") + "\n"), range, fill);
    let mut given = Vec::new();
    if generator {
        // The arguments are bound by the call, the body run later.
        let params: Vec<String> = ps
            .names
            .iter()
            .chain(&ps.rest)
            .chain(&ps.kw)
            .cloned()
            .collect();
        let list = params.join(", ");
        let inner = marked(&own, "body$");
        let mut made = parse_at(
            &format!("def __b({list}):\n    pass\nreturn __c({list})\n"),
            f.parameters.range,
            HashMap::from_iter([("__c".to_string(), name(&inner, range))]),
        );
        if let py::Stmt::FunctionDef(d) = &mut made[0] {
            d.name = py::Identifier::new(inner, f.parameters.range);
            d.body = std::mem::take(&mut f.body);
        }
        start.push(made.pop().expect("a return"));
        given.append(&mut made);
        f.body = start.into_iter().collect();
    } else {
        let doc = docstring(&f.body).is_some();
        let at = usize::from(doc);
        f.body.splice(at..at, start);
    }
    let Some(py::Stmt::FunctionDef(shape)) = parse("def f(__packed: list):\n    pass\n").pop()
    else {
        unreachable!("a def")
    };
    f.parameters = shape.parameters;
    f.returns = None;
    f.name = py::Identifier::new(code.as_str(), range);
    out.extend(given);
    out.push(py::Stmt::FunctionDef(f));
    let value = |id: &str| {
        let fill = HashMap::from_iter([("__c".to_string(), name(id, range))]);
        parse_at("__t = __variadic__(__c)\n", range, fill)
    };
    if outside.is_empty() {
        let mut made = value(&code);
        rename_target(&mut made[0], &own);
        out.extend(made);
        return out;
    }
    let maker = marked(&own, "maker$");
    let params: Vec<&str> = outside.iter().map(|(n, _)| n.as_str()).collect();
    let mut made = parse_at(
        &format!(
            "def __m({}):\n    return __variadic__(__c)\n",
            params.join(", ")
        ),
        f_maker_range(range),
        HashMap::from_iter([("__c".to_string(), name(&code, range))]),
    );
    if let py::Stmt::FunctionDef(d) = &mut made[0] {
        d.name = py::Identifier::new(maker.as_str(), range);
        out.append(&mut d.body.drain(..).collect());
        d.body = out.into_iter().collect();
    }
    let call = py::Expr::Call(py::ExprCall {
        node_index: Default::default(),
        range_start: range.start(),
        func: Box::new(name(&maker, range)),
        arguments: py::Arguments {
            node_index: Default::default(),
            range,
            args: outside
                .into_iter()
                .map(|(_, d)| d)
                .collect::<Vec<_>>()
                .into_boxed_slice(),
            keywords: Default::default(),
        },
    });
    made.push(assign(&own, call, range));
    made
}

/// Where the function around a nested one stands: apart from it, since a
/// nested function is known by its place.
fn f_maker_range(name: TextRange) -> TextRange {
    TextRange::empty(name.start())
}

fn rename_target(s: &mut py::Stmt, id: &str) {
    if let py::Stmt::Assign(a) = s
        && let py::Expr::Name(n) = &mut a.targets[0]
    {
        n.id = py::name::Name::new(id);
    }
}

fn is_constant(e: &py::Expr) -> bool {
    match e {
        py::Expr::NumberLiteral(_)
        | py::Expr::StringLiteral(_)
        | py::Expr::BytesLiteral(_)
        | py::Expr::BooleanLiteral(_)
        | py::Expr::NoneLiteral(_) => true,
        py::Expr::UnaryOp(u) => is_constant(&u.operand),
        py::Expr::Tuple(t) => t.elts.iter().all(is_constant),
        _ => false,
    }
}

/// `@d def m(self, a)` in class `C`: the method under its own name calls
/// the variable `C$m$value`, which holds `d` of a function calling the
/// body. The body stays a method, so `super()` in it is the class's. The
/// method has the parameters `takes` of what `d` returns, or passes on
/// all it is given when those are not known.
fn decorated_method(
    class: &str,
    mut f: py::StmtFunctionDef,
    takes: Option<py::Parameters>,
) -> Result<(Vec<py::Stmt>, Vec<py::Stmt>)> {
    let own = f.name.to_string();
    let range = f.name.range;
    let calls: Vec<py::Expr> = std::mem::take(&mut f.decorator_list)
        .into_iter()
        .map(|d| d.expression)
        .collect();
    let ps = Parameters::of(&f.parameters);
    let Some(this) = ps.names.first().filter(|_| ps.positional > 0).cloned() else {
        return Err(Error::unsupported(
            "a decorated method without a `self` parameter",
            &f.name,
        ));
    };
    // What passes on the parameters after the first `own`.
    let forward = |ps: &Parameters, own: usize| {
        let mut passed: Vec<String> = ps.names[own..ps.positional].to_vec();
        passed.extend(ps.rest.iter().map(|rest| format!("*{rest}")));
        passed.extend(ps.names[ps.positional..].iter().map(|n| format!("{n}={n}")));
        passed.extend(ps.kw.iter().map(|kw| format!("**{kw}")));
        passed
    };
    let passed = forward(&ps, 1);
    // A wrapper of `*args` has the instance first in them.
    let receives =
        |ps: &py::Parameters| ps.posonlyargs.len() + ps.args.len() > 0 || ps.vararg.is_some();
    let takes = match takes.filter(receives) {
        Some(takes) => takes,
        None => parameters("*args, **kw", range),
    };
    let wrapped = Parameters::of(&takes);
    let mut with_self = forward(&wrapped, 0);
    let mut takes = takes;
    if wrapped.positional == 0 {
        takes.args = parameters(WRAPPED_SELF, range).args;
        with_self.insert(0, WRAPPED_SELF.to_string());
    }
    let hidden = format!("{DECORATED}{}${own}", shown(class));
    let shim = format!("{class}$body${own}");
    let held = format!("{class}${own}$value");
    let fill = HashMap::from_iter([("__v".to_string(), name(&held, range))]);
    let mut made = parse_at(
        &format!(
            "def __m():\n    return __v({})\ndef __s():\n    return {this}.__h({})\n",
            with_self.join(", "),
            passed.join(", "),
        ),
        range,
        fill,
    );
    let stands = [
        (own.as_str(), Box::new(takes)),
        (shim.as_str(), f.parameters.clone()),
    ];
    for (s, (id, parameters)) in made.iter_mut().zip(stands) {
        if let py::Stmt::FunctionDef(d) = s {
            d.name = py::Identifier::new(id, range);
            d.parameters = parameters;
        }
    }
    if let Some(py::Stmt::FunctionDef(d)) = made.last_mut() {
        if let Some(py::Stmt::Return(r)) = d.body.first_mut()
            && let Some(py::Expr::Call(c)) = r.value.as_deref_mut()
            && let py::Expr::Attribute(a) = &mut *c.func
        {
            a.attr = py::Identifier::new(hidden.as_str(), range);
        }
        if let Some(p) = d
            .parameters
            .posonlyargs
            .iter_mut()
            .chain(d.parameters.args.iter_mut())
            .next()
        {
            p.parameter.annotation = Some(Box::new(name(class, range)));
        }
    }
    let shim_def = made.pop().expect("the shim");
    f.name = py::Identifier::new(hidden, range);
    let method = vec![py::Stmt::FunctionDef(f), made.remove(0)];
    let value = applied(calls, name(&shim, range));
    Ok((method, vec![shim_def, assign(&held, value, range)]))
}

/// The instance in a method whose wrapper takes `*args` alone.
const WRAPPED_SELF: &str = "__self";

fn parameters(source: &str, range: TextRange) -> py::Parameters {
    let source = format!("def f({source}): pass\n");
    let Some(py::Stmt::FunctionDef(f)) = parse_at(&source, range, HashMap::default()).pop() else {
        unreachable!("a def")
    };
    *f.parameters
}

/// `@cached_property`: a property that keeps what its body returned.
fn cached_property(mut f: py::StmtFunctionDef) -> Vec<py::Stmt> {
    let own = f.name.to_string();
    let range = f.name.range;
    f.decorator_list.clear();
    f.name = py::Identifier::new(format!("_compute_{own}"), range);
    let mut out = parse_at(
        &format!(
            "@property\ndef {own}(self):\n    if not self._has_{own}{CACHED}:\n        self._kept_{own}{CACHED}: Any = self._compute_{own}()\n        self._has_{own}{CACHED} = True\n    return self._kept_{own}{CACHED}\n"
        ),
        range,
        HashMap::default(),
    );
    out.push(py::Stmt::FunctionDef(f));
    out
}

/// `@total_ordering`: the orderings the class lacks, from the one it has.
fn total_ordering(c: &mut py::StmtClassDef) -> Result<()> {
    let has = |m: &str| {
        c.body
            .iter()
            .any(|s| matches!(s, py::Stmt::FunctionDef(f) if f.name.as_str() == m))
    };
    let derived: &[(&str, &str)] = if has("__lt__") {
        &[
            ("__gt__", "not (self < other) and not (self == other)"),
            ("__le__", "self < other or self == other"),
            ("__ge__", "not (self < other)"),
        ]
    } else if has("__le__") {
        &[
            ("__ge__", "not (self <= other) or self == other"),
            ("__lt__", "self <= other and not (self == other)"),
            ("__gt__", "not (self <= other)"),
        ]
    } else if has("__gt__") {
        &[
            ("__lt__", "not (self > other) and not (self == other)"),
            ("__ge__", "self > other or self == other"),
            ("__le__", "not (self > other)"),
        ]
    } else if has("__ge__") {
        &[
            ("__le__", "not (self >= other) or self == other"),
            ("__gt__", "self >= other and not (self == other)"),
            ("__lt__", "not (self >= other)"),
        ]
    } else {
        return Err(Error::unsupported(
            "`total_ordering` of a class that defines no ordering",
            &c.name,
        ));
    };
    let missing: Vec<String> = derived
        .iter()
        .filter(|(m, _)| !has(m))
        .map(|(m, e)| format!("def {m}(self, other):\n    return {e}\n"))
        .collect();
    let made = parse_at(&missing.concat(), c.name.range, HashMap::default());
    c.body.extend(made);
    Ok(())
}

/// Whether every key of `d` is a string literal.
fn is_literal(d: &py::ExprDict) -> bool {
    d.items
        .iter()
        .all(|i| matches!(&i.key, Some(py::Expr::StringLiteral(_))))
}

fn literal_spread(k: &py::Keyword) -> bool {
    k.arg.is_none() && matches!(&k.value, py::Expr::Dict(d) if is_literal(d))
}

/// Finds the module's functions used as values, and the calls that must
/// be bound when they run.
struct Uses<'f> {
    /// The constructors that need a binder, by class.
    constructors: &'f HashMap<String, Parameters>,
    statics: &'f Statics,
    /// The methods whose calls bind their arguments when they run.
    split: &'f HashSet<String>,
    functions: &'f HashMap<String, Parameters>,
    classes: &'f HashSet<String>,
    docs: &'f HashMap<String, Option<py::Expr>>,
    /// The names bound by the functions the walk is inside.
    shadowed: RefCell<Vec<HashSet<String>>>,
    /// The functions that need a binder and were used as values.
    values: RefCell<HashSet<String>>,
    /// The functions made for `class.method` read as a value, by name,
    /// each with its class.
    unbound: RefCell<std::collections::BTreeMap<String, (String, py::StmtFunctionDef)>>,
}

impl Uses<'_> {
    fn is_shadowed(&self, id: &str) -> bool {
        self.shadowed.borrow().iter().any(|s| s.contains(id))
    }

    fn function(&self, e: &py::Expr) -> Option<&Parameters> {
        match e {
            py::Expr::Name(n) if !self.is_shadowed(n.id.as_str()) => {
                self.functions.get(n.id.as_str())
            }
            _ => None,
        }
    }

    /// Whether `func` is a method through an instance, of a name the
    /// classes disagree about.
    fn is_split(&self, func: &py::Expr) -> bool {
        let py::Expr::Attribute(a) = func else {
            return false;
        };
        self.split.contains(a.attr.as_str())
            && match &*a.value {
                py::Expr::Name(n) => {
                    self.is_shadowed(n.id.as_str()) || !self.classes.contains(n.id.as_str())
                }
                py::Expr::Call(c) => {
                    !matches!(&*c.func, py::Expr::Name(n) if n.id.as_str() == "super")
                }
                _ => true,
            }
    }

    fn inside(&self, names: HashSet<String>, walk: impl FnOnce(&Self)) {
        self.shadowed.borrow_mut().push(names);
        walk(self);
        self.shadowed.borrow_mut().pop();
    }

    /// Whether a call of a function with `ps` binds its arguments here.
    fn is_plain(&self, ps: &Parameters, c: &py::ExprCall) -> bool {
        let args = &c.arguments.args;
        let keywords = &c.arguments.keywords;
        let stars = args
            .iter()
            .filter(|a| matches!(a, py::Expr::Starred(_)))
            .count();
        if stars == 0 {
            if keywords.iter().all(|k| k.arg.is_some()) {
                return ps.accepts(args, keywords);
            }
            // `**x` goes to a dict the function takes.
            return ps.kw.is_some();
        }
        let last = matches!(args.last(), Some(py::Expr::Starred(_)));
        if !last || stars > 1 {
            return ps.rest.is_some()
                && args
                    .iter()
                    .position(|a| matches!(a, py::Expr::Starred(_)))
                    .is_some_and(|at| at >= ps.positional);
        }
        let Some(py::Expr::Starred(star)) = args.last() else {
            return false;
        };
        let display = match &*star.value {
            py::Expr::List(l) => Some(&l.elts),
            py::Expr::Tuple(t) => Some(&t.elts),
            _ => None,
        };
        if display.is_some() && ps.rest.is_some() {
            return true;
        }
        if ps.rest.is_some() {
            return args.len() > ps.positional
                || crate::sugar::is_pure_path(&star.value)
                    && ps.defaults.iter().all(Option::is_none);
        }
        keywords.is_empty() && ps.defaults.iter().all(Option::is_none)
    }
}

impl Transformer for Uses<'_> {
    fn visit_stmt(&self, s: &mut py::Stmt) {
        if let py::Stmt::FunctionDef(f) = s {
            for d in f.decorator_list.iter_mut() {
                self.visit_expr(&mut d.expression);
            }
            for p in f
                .parameters
                .posonlyargs
                .iter_mut()
                .chain(f.parameters.args.iter_mut())
                .chain(f.parameters.kwonlyargs.iter_mut())
            {
                if let Some(d) = &mut p.default {
                    self.visit_expr(d);
                }
            }
            let mut names: HashSet<String> = Scope::of_function(f).bound;
            let ps = Parameters::of(&f.parameters);
            names.extend(ps.names);
            names.extend(ps.rest);
            names.extend(ps.kw);
            self.inside(names, |this| {
                for s in f.body.iter_mut() {
                    this.visit_stmt(s);
                }
            });
            return;
        }
        // The classes named by a handler, a base list or a `raise` are
        // not values.
        match s {
            py::Stmt::Try(t) => {
                let suites = [&mut t.body, &mut t.orelse, &mut t.finalbody];
                for body in suites {
                    for s in body.iter_mut() {
                        self.visit_stmt(s);
                    }
                }
                for h in t.handlers.iter_mut() {
                    let py::ExceptHandler::ExceptHandler(h) = h;
                    for s in h.body.iter_mut() {
                        self.visit_stmt(s);
                    }
                }
            }
            py::Stmt::ClassDef(c) => {
                for s in c.body.iter_mut() {
                    self.visit_stmt(s);
                }
            }
            py::Stmt::Raise(r) => {
                for e in [&mut r.exc, &mut r.cause].into_iter().flatten() {
                    if !matches!(&**e, py::Expr::Name(_)) {
                        self.visit_expr(e);
                    }
                }
            }
            _ => walk_stmt(self, s),
        }
    }

    fn visit_expr(&self, e: &mut py::Expr) {
        match e {
            py::Expr::Lambda(l) => {
                let mut names = HashSet::default();
                if let Some(ps) = &l.parameters {
                    let ps = Parameters::of(ps);
                    names.extend(ps.names);
                    names.extend(ps.rest);
                    names.extend(ps.kw);
                }
                self.inside(names, |this| walk_expr(this, e));
                let py::Expr::Lambda(l) = e else {
                    unreachable!("the arm's own")
                };
                if let Some(bound) = bound_lambda(l) {
                    *e = bound;
                }
                return;
            }
            py::Expr::ListComp(_)
            | py::Expr::SetComp(_)
            | py::Expr::DictComp(_)
            | py::Expr::Generator(_) => {
                let mut names = HashSet::default();
                struct Targets<'n>(&'n mut HashSet<String>);
                impl<'a> Visitor<'a> for Targets<'_> {
                    fn visit_expr(&mut self, e: &'a py::Expr) {
                        if let py::Expr::Name(n) = e
                            && n.ctx == py::ExprContext::Store
                        {
                            self.0.insert(n.id.to_string());
                        }
                        read_expr(self, e);
                    }
                }
                Targets(&mut names).visit_expr(e);
                self.inside(names, |this| walk_expr(this, e));
                return;
            }
            py::Expr::Call(c) => {
                let tests_class = matches!(&*c.func, py::Expr::Name(n)
                    if matches!(n.id.as_str(), "isinstance" | "issubclass"));
                for (i, a) in c.arguments.args.iter_mut().enumerate() {
                    if !(tests_class && i == 1) {
                        self.visit_expr(a);
                    }
                }
                // `*[1, 2]` is the arguments `1, 2`.
                if c.arguments.args.iter().any(|a| starred_items(a).is_some()) {
                    let mut out = Vec::new();
                    for a in std::mem::take(&mut c.arguments.args) {
                        match starred_items(&a) {
                            Some(items) => out.extend(items.iter().cloned()),
                            None => out.push(a),
                        }
                    }
                    c.arguments.args = out.into_boxed_slice();
                }
                if matches!(&*c.func, py::Expr::Name(n) if n.id.as_str() == "print"
                    && !self.is_shadowed("print")
                    && !self.functions.contains_key("print"))
                {
                    print_joined(c);
                }
                // `**{"a": 1}` is the keyword `a=1`.
                if c.arguments.keywords.iter().any(literal_spread) {
                    let mut out = Vec::new();
                    for k in std::mem::take(&mut c.arguments.keywords) {
                        match k.value {
                            py::Expr::Dict(d) if k.arg.is_none() && is_literal(&d) => {
                                for item in d.items {
                                    let Some(py::Expr::StringLiteral(key)) = item.key else {
                                        unreachable!("a literal dict")
                                    };
                                    out.push(py::Keyword {
                                        range: k.range,
                                        node_index: Default::default(),
                                        arg: Some(py::Identifier::new(key.value.to_str(), k.range)),
                                        value: item.value,
                                    });
                                }
                            }
                            value => out.push(py::Keyword { value, ..k }),
                        }
                    }
                    c.arguments.keywords = out.into_iter().collect();
                }
                for k in c.arguments.keywords.iter_mut() {
                    self.visit_expr(&mut k.value);
                }
                let range = c.range();
                let plain = match self.function(&c.func) {
                    Some(ps) => self.is_plain(ps, c),
                    None if self.is_split(&c.func) => {
                        if let py::Expr::Attribute(a) = &mut *c.func {
                            self.visit_expr(&mut a.value);
                        }
                        false
                    }
                    None => {
                        // A class's calls are bound by its `__init__`;
                        // only what no parameter list can take in place
                        // is bound when it runs.
                        let class = matches!(&*c.func, py::Expr::Name(n)
                            if self.classes.contains(n.id.as_str())
                                && !self.is_shadowed(n.id.as_str()));
                        let method = matches!(&*c.func, py::Expr::Attribute(a)
                            if matches!(&*a.value, py::Expr::Name(n)
                                if self.classes.contains(n.id.as_str())
                                    && !self.is_shadowed(n.id.as_str())));
                        if !method && !matches!(&*c.func, py::Expr::Name(_)) {
                            self.visit_expr(&mut c.func);
                        }
                        !class
                            || c.arguments
                                .keywords
                                .iter()
                                .all(|k| k.arg.is_some() || matches!(&k.value, py::Expr::Dict(_)))
                    }
                };
                if !plain {
                    let mut f = std::mem::replace(&mut *c.func, name("", range));
                    self.visit_expr(&mut f);
                    let args = std::mem::take(&mut c.arguments.args).into_vec();
                    let keywords = std::mem::take(&mut c.arguments.keywords)
                        .into_iter()
                        .collect();
                    *e = general_call(f, args, keywords, range);
                }
                return;
            }
            py::Expr::Attribute(a)
                if a.ctx == py::ExprContext::Load
                    && matches!(a.attr.as_str(), "__name__" | "__qualname__" | "__doc__") =>
            {
                if let py::Expr::Name(n) = &*a.value
                    && !self.is_shadowed(n.id.as_str())
                    && (self.functions.contains_key(n.id.as_str())
                        || self.classes.contains(n.id.as_str()))
                {
                    let id = n.id.as_str();
                    if a.attr.as_str() != "__doc__" {
                        *e = crate::spreads::key(shown(id), a.range);
                    } else if let Some(doc) = self.docs.get(id) {
                        *e = doc.clone().unwrap_or_else(|| {
                            py::Expr::NoneLiteral(py::ExprNoneLiteral {
                                node_index: Default::default(),
                                range: a.range,
                            })
                        });
                    }
                    return;
                }
            }
            // `C.m` for a static or class method is the function it is.
            py::Expr::Attribute(a)
                if a.ctx == py::ExprContext::Load
                    && let py::Expr::Name(class) = &*a.value
                    && !self.is_shadowed(class.id.as_str())
                    && let Some(function) =
                        self.statics.function(class.id.as_str(), a.attr.as_str()) =>
            {
                *e = name(&function, a.range);
                return;
            }
            py::Expr::Attribute(a)
                if a.ctx == py::ExprContext::Load
                    && let py::Expr::Name(class) = &*a.value
                    && !self.is_shadowed(class.id.as_str())
                    && let Some((owner, py::Stmt::FunctionDef(function))) = self
                        .statics
                        .unbound(class.id.as_str(), a.attr.as_str(), a.range) =>
            {
                *e = py::Expr::Name(py::ExprName {
                    node_index: Default::default(),
                    range: a.range,
                    id: function.name.id.clone(),
                    ctx: py::ExprContext::Load,
                });
                self.unbound
                    .borrow_mut()
                    .entry(function.name.to_string())
                    .or_insert((owner, function));
                return;
            }
            py::Expr::Attribute(a) if crate::varargs::is_chain_from_iterable(a) => return,
            // A class read for what it has is not a value.
            py::Expr::Attribute(a) if matches!(&*a.value, py::Expr::Name(_)) => {
                if self.function(&a.value).is_none() {
                    return;
                }
            }
            py::Expr::Name(n) if n.ctx == py::ExprContext::Load => {
                if let Some(ps) = self.functions.get(n.id.as_str())
                    && ps.needs_binder()
                    && !self.is_shadowed(n.id.as_str())
                {
                    self.values.borrow_mut().insert(n.id.to_string());
                    n.id = py::name::Name::new(value_name(n.id.as_str()));
                } else if self.constructors.contains_key(n.id.as_str())
                    && !self.is_shadowed(n.id.as_str())
                {
                    self.values.borrow_mut().insert(n.id.to_string());
                }
                return;
            }
            _ => {}
        }
        walk_expr(self, e);
    }
}
