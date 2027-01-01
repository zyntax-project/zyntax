//! What the `typing` module names, taken out of a module before it is
//! linked: names that only describe types are no values here.
//!
//! - `T = TypeVar("T")` goes, and so do `Generic[T]` and `Protocol` among
//!   the bases of a class; `Base[int]` there is `Base`.
//! - `cast(T, v)` is `v`, and so is `N(v)` of `N = NewType("N", T)`, whose
//!   name in an annotation is `T`.
//! - `Vector = list[float]` goes, an annotation that says `Vector` says what
//!   it stands for, and so does `type Vector = list[float]`.
//! - A `TypedDict` is a dict.
//! - A parameter of a protocol class takes any value, and `isinstance` of
//!   one asks for the members the protocol names.
//! - `if TYPE_CHECKING:` is not taken, an `@overload` is not defined, and
//!   `@final`, `@override` and `@runtime_checkable` say nothing.

use ruff_python_ast as py;
use ruff_python_ast::visitor::transformer::{Transformer, walk_expr, walk_stmt};
use ruff_text_size::Ranged;
use rustc_hash::{FxHashMap as HashMap, FxHashSet as HashSet};

const MODULES: [&str; 2] = ["typing", "typing_extensions"];
/// The generic types an alias may be made of.
const GENERIC: [&str; 24] = [
    "List",
    "Dict",
    "Set",
    "FrozenSet",
    "Tuple",
    "Optional",
    "Union",
    "Callable",
    "Iterable",
    "Iterator",
    "Sequence",
    "Mapping",
    "Type",
    "Literal",
    "MutableMapping",
    "MutableSequence",
    "Generator",
    "Collection",
    "Annotated",
    "Awaitable",
    "Coroutine",
    "AsyncIterator",
    "Deque",
    "DefaultDict",
];
const BUILTIN: [&str; 6] = ["list", "dict", "set", "frozenset", "tuple", "type"];

/// Rewrite the statements of one module. `keep_names` leaves a name bound
/// where another module may import it.
pub(crate) fn rewrite(body: &mut Vec<py::Stmt>, keep_names: bool) {
    let mut names = Names::default();
    names.collect(body);
    if names.is_idle(body) {
        return;
    }
    let typed_dicts = names.typed_dicts(body);
    let mut out = Vec::with_capacity(body.len());
    for s in std::mem::take(body) {
        let Some(local) = names.defined(&s, &typed_dicts) else {
            out.push(s);
            continue;
        };
        if keep_names {
            out.push(bound_to_none(&local, s.range()));
        }
    }
    *body = out;
    let checks = names.protocols(body);
    let declares = |s: &py::Stmt| {
        matches!(s, py::Stmt::FunctionDef(f) if f.decorator_list.iter()
            .any(|d| names.named(&d.expression) == Some("overload")))
    };
    body.retain(|s| !declares(s));
    for s in body.iter_mut() {
        if let py::Stmt::ClassDef(c) = s {
            c.body.retain(|s| !declares(s));
        }
        names.visit_stmt(s);
    }
    body.extend(checks);
}

fn bound_to_none(local: &str, range: ruff_text_size::TextRange) -> py::Stmt {
    py::Stmt::Assign(py::StmtAssign {
        node_index: Default::default(),
        range,
        targets: vec![py::Expr::Name(py::ExprName {
            node_index: Default::default(),
            range,
            id: py::name::Name::new(local),
            ctx: py::ExprContext::Store,
        })],
        value: Box::new(none(range)),
    })
}

fn none(range: ruff_text_size::TextRange) -> py::Expr {
    py::Expr::NoneLiteral(py::ExprNoneLiteral {
        node_index: Default::default(),
        range,
    })
}

#[derive(Default)]
struct Names {
    /// The name of `typing` each imported local name stands for.
    imported: HashMap<String, String>,
    /// Local names of the module itself.
    modules: HashSet<String>,
    /// What each alias of the module stands for.
    aliases: HashMap<String, py::Expr>,
    /// The `NewType`s, which a call gives its argument back from.
    new_types: HashSet<String>,
    /// The function that answers `isinstance` of each protocol.
    checks: HashMap<String, String>,
}

impl Names {
    fn collect(&mut self, body: &[py::Stmt]) {
        for s in body {
            match s {
                py::Stmt::Import(i) => {
                    for a in &i.names {
                        if MODULES.contains(&a.name.as_str()) {
                            let local = a.asname.as_ref().unwrap_or(&a.name);
                            self.modules.insert(local.to_string());
                        }
                    }
                }
                py::Stmt::ImportFrom(i)
                    if i.level == 0
                        && i.module
                            .as_ref()
                            .is_some_and(|m| MODULES.contains(&m.as_str())) =>
                {
                    for a in &i.names {
                        let local = a.asname.as_ref().unwrap_or(&a.name);
                        self.imported.insert(local.to_string(), a.name.to_string());
                    }
                }
                _ => {}
            }
        }
    }

    fn is_idle(&self, body: &[py::Stmt]) -> bool {
        self.imported.is_empty()
            && self.modules.is_empty()
            && !body.iter().any(|s| match s {
                py::Stmt::TypeAlias(_) => true,
                py::Stmt::Assign(a) => self.is_type(&a.value),
                py::Stmt::ClassDef(c) => c.bases().iter().any(|b| b.is_subscript_expr()),
                _ => false,
            })
    }

    /// The name of `typing` that `e` is.
    fn named<'n>(&'n self, e: &'n py::Expr) -> Option<&'n str> {
        match e {
            py::Expr::Name(n) => self.imported.get(n.id.as_str()).map(String::as_str),
            py::Expr::Attribute(a) => match &*a.value {
                py::Expr::Name(m) if self.modules.contains(m.id.as_str()) => Some(a.attr.as_str()),
                _ => None,
            },
            _ => None,
        }
    }

    /// Whether `e` can only be a type: a generic one of something, or a
    /// union of types.
    fn is_type(&self, e: &py::Expr) -> bool {
        match e {
            py::Expr::Subscript(s) => match &*s.value {
                py::Expr::Name(n) if BUILTIN.contains(&n.id.as_str()) => true,
                head => self.named(head).is_some_and(|n| GENERIC.contains(&n)),
            },
            py::Expr::BinOp(b) if b.op == py::Operator::BitOr => {
                let member = |e: &py::Expr| {
                    self.is_type(e)
                        || e.is_none_literal_expr()
                        || matches!(e, py::Expr::Name(n)
                            if matches!(n.id.as_str(), "int" | "str" | "float" | "bool" | "bytes"))
                };
                member(&b.left) && member(&b.right)
            }
            _ => false,
        }
    }

    /// The classes that describe a dict.
    fn typed_dicts(&self, body: &[py::Stmt]) -> HashSet<String> {
        let mut found: HashSet<String> = HashSet::default();
        for s in body {
            if let py::Stmt::ClassDef(c) = s
                && c.bases().iter().any(|b| {
                    self.named(b) == Some("TypedDict")
                        || matches!(b, py::Expr::Name(n) if found.contains(n.id.as_str()))
                })
            {
                found.insert(c.name.to_string());
            }
        }
        found
    }

    /// Note the protocols of `body`, and make the functions that test for
    /// them.
    fn protocols(&mut self, body: &[py::Stmt]) -> Vec<py::Stmt> {
        let mut members: HashMap<String, Vec<String>> = HashMap::default();
        let mut made = Vec::new();
        for s in body {
            let py::Stmt::ClassDef(c) = s else {
                continue;
            };
            let is_protocol = |b: &py::Expr| {
                let head = match b {
                    py::Expr::Subscript(s) => &*s.value,
                    other => other,
                };
                self.named(head) == Some("Protocol")
            };
            if !c.bases().iter().any(is_protocol) {
                continue;
            }
            let mut own: Vec<String> = Vec::new();
            for b in c.bases() {
                if let py::Expr::Name(n) = b
                    && let Some(of) = members.get(n.id.as_str())
                {
                    own.extend(of.iter().cloned());
                }
            }
            for m in &c.body {
                match m {
                    py::Stmt::FunctionDef(f) => own.push(f.name.to_string()),
                    py::Stmt::AnnAssign(a) => {
                        if let py::Expr::Name(n) = &*a.target {
                            own.push(n.id.to_string());
                        }
                    }
                    _ => {}
                }
            }
            let checked = c
                .decorator_list
                .iter()
                .any(|d| self.named(&d.expression) == Some("runtime_checkable"));
            let answer = if checked && own.is_empty() {
                "return True".to_string()
            } else if checked {
                let asks: Vec<String> = own
                    .iter()
                    .map(|m| format!("hasattr(value, {m:?})"))
                    .collect();
                format!("return {}", asks.join(" and "))
            } else {
                "raise TypeError(\"Instance and class checks can only be used with @runtime_checkable protocols\")".to_string()
            };
            let name = c.name.to_string();
            let check = format!("__has_members_of_{name}");
            made.extend(
                ruff_python_parser::parse_module(&format!(
                    "def {check}(value) -> bool:\n    {answer}\n"
                ))
                .expect("the test parses")
                .into_syntax()
                .body,
            );
            members.insert(name.clone(), own);
            self.checks.insert(name.clone(), check);
            self.aliases.insert(
                name,
                py::Expr::Name(py::ExprName {
                    node_index: Default::default(),
                    range: c.name.range(),
                    id: py::name::Name::new("Any"),
                    ctx: py::ExprContext::Load,
                }),
            );
        }
        made
    }

    /// The name `s` binds, when it only describes a type. What the name
    /// stands for is kept.
    fn defined(&mut self, s: &py::Stmt, typed_dicts: &HashSet<String>) -> Option<String> {
        match s {
            py::Stmt::ClassDef(c) if typed_dicts.contains(c.name.as_str()) => {
                let name = c.name.to_string();
                self.aliases.insert(
                    name.clone(),
                    py::Expr::Name(py::ExprName {
                        node_index: Default::default(),
                        range: c.name.range(),
                        id: py::name::Name::new("dict"),
                        ctx: py::ExprContext::Load,
                    }),
                );
                Some(name)
            }
            py::Stmt::TypeAlias(t) => {
                let py::Expr::Name(n) = &*t.name else {
                    return None;
                };
                let name = n.id.to_string();
                self.aliases.insert(name.clone(), (*t.value).clone());
                Some(name)
            }
            py::Stmt::Assign(a) => {
                let [py::Expr::Name(target)] = &a.targets[..] else {
                    return None;
                };
                self.described(target.id.as_str(), &a.value)
            }
            // `Vector: TypeAlias = list[float]`.
            py::Stmt::AnnAssign(a) if self.named(&a.annotation) == Some("TypeAlias") => {
                let (py::Expr::Name(target), Some(value)) = (&*a.target, &a.value) else {
                    return None;
                };
                self.aliases
                    .insert(target.id.to_string(), (**value).clone());
                Some(target.id.to_string())
            }
            _ => None,
        }
    }

    fn described(&mut self, name: &str, value: &py::Expr) -> Option<String> {
        if self.is_type(value) {
            self.aliases.insert(name.to_string(), value.clone());
            return Some(name.to_string());
        }
        let py::Expr::Call(c) = value else {
            return None;
        };
        match self.named(&c.func)? {
            "TypeVar" | "ParamSpec" | "TypeVarTuple" => Some(name.to_string()),
            "NewType" => {
                let of = c.arguments.args.get(1)?.clone();
                self.new_types.insert(name.to_string());
                self.aliases.insert(name.to_string(), of);
                Some(name.to_string())
            }
            _ => None,
        }
    }

    /// Put what an alias stands for where an annotation names it.
    fn describe(&self, e: &mut py::Expr) {
        struct Said<'n>(&'n HashMap<String, py::Expr>);
        impl Transformer for Said<'_> {
            fn visit_expr(&self, e: &mut py::Expr) {
                // An alias may be made of another.
                let mut left = self.0.len();
                while let py::Expr::Name(n) = &*e
                    && let Some(of) = self.0.get(n.id.as_str())
                    && left > 0
                {
                    *e = of.clone();
                    left -= 1;
                }
                if left > 0 || self.0.is_empty() {
                    walk_expr(self, e);
                }
            }
        }
        if !self.aliases.is_empty() {
            Said(&self.aliases).visit_expr(e);
        }
    }

    /// The classes of a union, as the tuple `isinstance` takes.
    fn members(&self, e: &py::Expr, out: &mut Vec<py::Expr>) -> bool {
        match e {
            py::Expr::BinOp(b) if b.op == py::Operator::BitOr => {
                self.members(&b.left, out) && self.members(&b.right, out)
            }
            py::Expr::Subscript(s) if self.named(&s.value) == Some("Union") => match &*s.slice {
                py::Expr::Tuple(t) => t.elts.iter().all(|e| self.members(e, out)),
                one => self.members(one, out),
            },
            py::Expr::Name(_) | py::Expr::Attribute(_) => {
                out.push(e.clone());
                true
            }
            _ => false,
        }
    }
}

impl Transformer for Names {
    fn visit_stmt(&self, s: &mut py::Stmt) {
        walk_stmt(self, s);
        match s {
            py::Stmt::FunctionDef(f) => {
                f.decorator_list.retain(|d| {
                    !matches!(
                        self.named(&d.expression),
                        Some("final" | "override" | "no_type_check")
                    )
                });
                if let Some(r) = &mut f.returns {
                    self.describe(r);
                }
            }
            py::Stmt::AnnAssign(a) => self.describe(&mut a.annotation),
            py::Stmt::ClassDef(c) => {
                c.decorator_list.retain(|d| {
                    !matches!(
                        self.named(&d.expression),
                        Some("final" | "runtime_checkable")
                    )
                });
                if let Some(args) = &mut c.arguments {
                    let bases = std::mem::take(&mut args.args).into_vec();
                    args.args = bases
                        .into_iter()
                        .map(|b| match b {
                            py::Expr::Subscript(s) => *s.value,
                            other => other,
                        })
                        .filter(|b| !matches!(self.named(b), Some("Generic" | "Protocol")))
                        .collect();
                }
            }
            _ => {}
        }
    }

    fn visit_parameter(&self, p: &mut py::Parameter) {
        if let Some(a) = &mut p.annotation {
            self.describe(a);
        }
    }

    fn visit_expr(&self, e: &mut py::Expr) {
        walk_expr(self, e);
        if self.named(e) == Some("TYPE_CHECKING") {
            *e = py::Expr::BooleanLiteral(py::ExprBooleanLiteral {
                node_index: Default::default(),
                range: e.range(),
                value: false,
            });
            return;
        }
        let py::Expr::Call(c) = e else {
            return;
        };
        let given = &mut c.arguments.args;
        let gives = match &*c.func {
            _ if self.named(&c.func) == Some("cast") && given.len() == 2 => Some(1),
            _ if self.named(&c.func) == Some("assert_type") && given.len() == 2 => Some(0),
            py::Expr::Name(n) if self.new_types.contains(n.id.as_str()) && given.len() == 1 => {
                Some(0)
            }
            _ => None,
        };
        if let Some(at) = gives {
            *e = std::mem::take(given).into_vec().swap_remove(at);
            return;
        }
        match &mut *c.func {
            // `M(a=1)` of a typed dict.
            func @ py::Expr::Name(_)
                if matches!(&*func, py::Expr::Name(n)
                    if matches!(self.aliases.get(n.id.as_str()),
                        Some(py::Expr::Name(d)) if d.id.as_str() == "dict")) =>
            {
                self.describe(func);
            }
            func @ py::Expr::Name(_)
                if matches!(&*func, py::Expr::Name(n) if n.id.as_str() == "isinstance")
                    && given.len() == 2
                    && matches!(&given[1], py::Expr::Name(n) if self.checks.contains_key(n.id.as_str())) =>
            {
                let py::Expr::Name(protocol) = &given[1] else {
                    unreachable!("matched a name")
                };
                *func = py::Expr::Name(py::ExprName {
                    node_index: Default::default(),
                    range: protocol.range,
                    id: py::name::Name::new(&self.checks[protocol.id.as_str()]),
                    ctx: py::ExprContext::Load,
                });
                let mut args = std::mem::take(given).into_vec();
                args.pop();
                *given = args.into_boxed_slice();
            }
            py::Expr::Name(n)
                if matches!(n.id.as_str(), "isinstance" | "issubclass") && given.len() == 2 =>
            {
                let mut of = given[1].clone();
                self.describe(&mut of);
                let mut members = Vec::new();
                if !of.is_name_expr() && self.members(&of, &mut members) {
                    given[1] = py::Expr::Tuple(py::ExprTuple {
                        node_index: Default::default(),
                        range: given[1].range(),
                        elts: members,
                        ctx: py::ExprContext::Load,
                        parenthesized: true,
                    });
                }
            }
            _ => {}
        }
    }
}
