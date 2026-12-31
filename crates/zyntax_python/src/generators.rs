//! Generators that are more than a source of values. A generator whose
//! `yield` is read, that returns a value, or that the program sends to,
//! throws into or closes is an instance of `generator`: a class of the
//! prelude's holding the fiber that runs the body, what was sent and what
//! was thrown. The function makes the instance; its body, a function of
//! its own that takes the instance first, asks it after each `yield` how
//! it was resumed. Any other generator stays the fiber itself, and its
//! `yield from` is a loop.

use crate::{Error, Result};
use ruff_python_ast as py;
use ruff_python_ast::visitor::transformer::Transformer;
use ruff_python_ast::visitor::{Visitor, walk_expr, walk_stmt};
use ruff_text_size::{Ranged, TextRange, TextSize};
use rustc_hash::FxHashSet as HashSet;

/// The class, as the prelude has it when a program needs it.
const SOURCE: &str = r#"
class _GeneratorEnd:
    pass
_GENERATOR_END = _GeneratorEnd()
class generator:
    def __init__(self) -> None:
        self.it: Any = None
        self.sent: Any = None
        self.thrown: Any = None
        self.value: Any = None
        self.state = 0
    def __iter__(self):
        return self
    def __next__(self) -> Any:
        return self._step()
    def send(self, value: Any) -> Any:
        if self.state == 0 and value is not None:
            raise TypeError("can't send non-None value to a just-started generator")
        self.sent = value
        return self._step()
    def throw(self, error: Any) -> Any:
        if self.state == 0:
            self.state = 3
        if self.state == 3:
            raise error
        self.thrown = error
        return self._step()
    def close(self) -> Any:
        if self.state == 0:
            self.state = 3
        if self.state == 3:
            return None
        self.thrown = GeneratorExit()
        try:
            self._step()
        except GeneratorExit:
            return None
        except StopIteration as e:
            return e.value
        raise RuntimeError("generator ignored GeneratorExit")
    def _step(self) -> Any:
        if self.state == 3:
            raise StopIteration
        if self.state == 2:
            raise ValueError("generator already executing")
        self.state = 2
        try:
            item: Any = next(self.it, _GENERATOR_END)
        except StopIteration as e:
            self.state = 3
            leaked: Any = RuntimeError("generator raised StopIteration")
            leaked.__cause__ = e
            raise leaked
        except BaseException:
            self.state = 3
            raise
        if item is _GENERATOR_END:
            self.state = 3
            if self.value is None:
                raise StopIteration
            raise StopIteration(self.value)
        self.state = 1
        return item
    def _resume(self) -> Any:
        error: Any = self.thrown
        if error is not None:
            self.thrown = None
            raise error
        value: Any = self.sent
        self.sent = None
        return value
"#;

const EXIT: &str = "class GeneratorExit(BaseException):\n    pass\n";

pub(crate) fn rewrite(
    body: &mut Vec<py::Stmt>,
    origins: &mut Vec<Option<String>>,
    own: impl Fn(Option<&str>) -> bool,
) -> Result<()> {
    let mut uses = Uses::default();
    for (s, origin) in body.iter().zip(origins.iter()) {
        uses.own = own(origin.as_deref());
        uses.visit_stmt(s);
    }
    if !uses.any {
        return Ok(());
    }
    let mut pass = Pass {
        uses: &uses,
        own: false,
        made: false,
        count: 0,
    };
    let mut out = Vec::with_capacity(body.len());
    let mut kept = Vec::with_capacity(body.len());
    for (s, origin) in std::mem::take(body)
        .into_iter()
        .zip(std::mem::take(origins))
    {
        pass.own = own(origin.as_deref());
        let made = pass.stmt(s, None).map_err(|e| match &origin {
            Some(m) => e.in_module(m),
            None => e,
        })?;
        kept.extend(std::iter::repeat_n(origin, made.len()));
        out.extend(made);
    }
    if pass.made {
        let at = kept
            .iter()
            .position(|o| o.as_deref() != Some(crate::PRELUDE))
            .unwrap_or(kept.len());
        let known = out[..at]
            .iter()
            .any(|s| matches!(s, py::Stmt::ClassDef(c) if c.name.as_str() == "GeneratorExit"));
        let mut added = if known { Vec::new() } else { parse(EXIT) };
        added.extend(parse(SOURCE));
        kept.splice(
            at..at,
            std::iter::repeat_n(Some(crate::PRELUDE.to_string()), added.len()),
        );
        out.splice(at..at, added);
    }
    *body = out;
    *origins = kept;
    Ok(())
}

fn parse(source: &str) -> Vec<py::Stmt> {
    ruff_python_parser::parse_module(source)
        .expect("a generator rewrite parses")
        .into_syntax()
        .body
        .into_iter()
        .collect()
}

/// `source` parsed, every node of it standing at `at`.
fn parse_at(source: &str, at: TextRange) -> Vec<py::Stmt> {
    let mut stmts = parse(source);
    for s in stmts.iter_mut() {
        crate::sugar::Relocate(at).visit_stmt(s);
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

/// How the program uses its generators.
#[derive(Default)]
struct Uses {
    /// Whether the statement being read is the program's own.
    own: bool,
    /// Whether anything yields.
    any: bool,
    /// Whether the program calls a method named `send` or `throw`.
    resumes: bool,
    /// What the program calls `close` on, by its last name.
    closed: HashSet<String>,
    /// The functions whose result is bound to each name, by last names.
    bound: Vec<(String, String)>,
}

/// The last name of a name or attribute path.
fn last_name(e: &py::Expr) -> Option<&str> {
    match e {
        py::Expr::Name(n) => Some(n.id.as_str()),
        py::Expr::Attribute(a) => Some(a.attr.as_str()),
        _ => None,
    }
}

impl<'a> Visitor<'a> for Uses {
    fn visit_stmt(&mut self, s: &'a py::Stmt) {
        if self.own
            && let py::Stmt::Assign(a) = s
            && let py::Expr::Call(c) = &*a.value
            && let Some(function) = last_name(&c.func)
        {
            for t in &a.targets {
                if let Some(target) = last_name(t) {
                    self.bound.push((target.to_string(), function.to_string()));
                }
            }
        }
        walk_stmt(self, s);
    }

    fn visit_expr(&mut self, e: &'a py::Expr) {
        match e {
            py::Expr::Yield(_) | py::Expr::YieldFrom(_) => self.any = true,
            py::Expr::Call(c) if self.own => {
                if let py::Expr::Attribute(a) = &*c.func {
                    match a.attr.as_str() {
                        "send" | "throw" => self.resumes = true,
                        "close" => {
                            let of = match &*a.value {
                                py::Expr::Call(made) => last_name(&made.func),
                                other => last_name(other),
                            };
                            self.closed.extend(of.map(str::to_string));
                        }
                        _ => {}
                    }
                }
            }
            _ => {}
        }
        walk_expr(self, e);
    }
}

impl Uses {
    /// Whether the program closes what the function `f` makes.
    fn closes(&self, f: &str) -> bool {
        self.closed.contains(f)
            || self
                .bound
                .iter()
                .any(|(target, function)| function == f && self.closed.contains(target))
    }
}

/// Whether the body reads what a `yield` gives it or returns a value.
fn converses(body: &[py::Stmt]) -> bool {
    #[derive(Default)]
    struct V(bool);
    impl<'a> Visitor<'a> for V {
        fn visit_stmt(&mut self, s: &'a py::Stmt) {
            match s {
                py::Stmt::FunctionDef(_) | py::Stmt::ClassDef(_) => {}
                py::Stmt::Expr(e) => match &*e.value {
                    py::Expr::Yield(y) => {
                        if let Some(v) = &y.value {
                            self.visit_expr(v);
                        }
                    }
                    py::Expr::YieldFrom(y) => self.visit_expr(&y.value),
                    other => self.visit_expr(other),
                },
                py::Stmt::Return(r) => {
                    self.0 |= r
                        .value
                        .as_deref()
                        .is_some_and(|v| !matches!(v, py::Expr::NoneLiteral(_)));
                }
                _ => walk_stmt(self, s),
            }
        }
        fn visit_expr(&mut self, e: &'a py::Expr) {
            match e {
                py::Expr::Yield(_) | py::Expr::YieldFrom(_) => self.0 = true,
                py::Expr::Lambda(_) => {}
                _ => walk_expr(self, e),
            }
        }
    }
    let mut v = V::default();
    for s in body {
        v.visit_stmt(s);
    }
    v.0
}

fn has_yield(e: &py::Expr) -> bool {
    struct V(bool);
    impl<'a> Visitor<'a> for V {
        fn visit_expr(&mut self, e: &'a py::Expr) {
            match e {
                py::Expr::Yield(_) | py::Expr::YieldFrom(_) => self.0 = true,
                py::Expr::Lambda(_) => {}
                _ => walk_expr(self, e),
            }
        }
    }
    let mut v = V(false);
    v.visit_expr(e);
    v.0
}

/// Whether `f` is a context manager written as a generator, which the
/// `with` statement throws into.
fn is_context_manager(f: &py::StmtFunctionDef) -> bool {
    f.decorator_list
        .iter()
        .any(|d| last_name(&d.expression) == Some("contextmanager"))
}

struct Pass<'u> {
    uses: &'u Uses,
    own: bool,
    /// Whether a function became a maker of `generator` instances.
    made: bool,
    count: usize,
}

type Block = Vec<py::Stmt>;

impl Pass<'_> {
    fn fresh(&mut self) -> usize {
        self.count += 1;
        self.count
    }

    /// `s` with every generator inside it rewritten; `class` is the class
    /// whose body it is a statement of.
    fn stmt(&mut self, mut s: py::Stmt, class: Option<&str>) -> Result<Block> {
        match &mut s {
            py::Stmt::ClassDef(c) => {
                let name = c.name.to_string();
                self.body(&mut c.body, Some(&name))?;
            }
            py::Stmt::FunctionDef(f) => {
                self.body(&mut f.body, None)?;
                if crate::types::is_generator(&f.body) {
                    let full = is_context_manager(f)
                        || converses(&f.body)
                        || (self.own && (self.uses.resumes || self.uses.closes(f.name.as_str())));
                    let py::Stmt::FunctionDef(f) = s else {
                        unreachable!("matched a function")
                    };
                    if full {
                        return self.split(f, class);
                    }
                    return Ok(vec![py::Stmt::FunctionDef(self.plain(f))]);
                }
            }
            other => {
                let mut failed = None;
                crate::walk::lists(other, &mut |list| {
                    if failed.is_none() {
                        failed = self.body(list, class).err();
                    }
                });
                if let Some(e) = failed {
                    return Err(e);
                }
            }
        }
        Ok(vec![s])
    }

    fn body(&mut self, body: &mut py::Suite, class: Option<&str>) -> Result<()> {
        let mut out = Vec::new();
        for s in std::mem::take(body) {
            out.extend(self.stmt(s, class)?);
        }
        *body = out.into_iter().collect();
        Ok(())
    }

    /// A generator that only gives values: `yield from e` as a loop, and
    /// `return None` as the plain `return` it is.
    fn plain(&mut self, mut f: py::StmtFunctionDef) -> py::StmtFunctionDef {
        fn go(pass: &mut Pass<'_>, body: &mut py::Suite) {
            let mut out: Block = Vec::new();
            for mut s in std::mem::take(body) {
                match &mut s {
                    py::Stmt::FunctionDef(_) | py::Stmt::ClassDef(_) => {}
                    py::Stmt::Return(r) => r.value = None,
                    py::Stmt::Expr(e) if matches!(&*e.value, py::Expr::YieldFrom(_)) => {
                        let range = e.range;
                        let py::Expr::YieldFrom(y) =
                            std::mem::replace(&mut *e.value, name("_", range))
                        else {
                            unreachable!("matched a yield from")
                        };
                        let n = pass.fresh();
                        let mut made = parse_at(
                            &format!("for __item_{n} in _:\n    yield __item_{n}\n"),
                            range,
                        );
                        if let Some(py::Stmt::For(l)) = made.first_mut() {
                            l.iter = y.value;
                        }
                        out.extend(made);
                        continue;
                    }
                    other => crate::walk::lists(other, &mut |list| go(pass, list)),
                }
                out.push(s);
            }
            *body = out.into_iter().collect();
        }
        go(self, &mut f.body);
        f
    }

    /// The body of `f` as a function of its own, and `f` making the
    /// instance that runs it.
    fn split(&mut self, mut f: py::StmtFunctionDef, class: Option<&str>) -> Result<Block> {
        self.made = true;
        let n = self.fresh();
        let range = f.range;
        // By name, so that a subclass with a generator of the same name
        // keeps its body apart.
        let inner = format!("_generator_body_{n}_{}", f.name);
        let ps = &f.parameters;
        let mut params: Vec<py::ParameterWithDefault> = ps
            .posonlyargs
            .iter()
            .chain(ps.args.iter())
            .cloned()
            .collect();
        let dynamic = |p: &py::Parameter| py::ParameterWithDefault {
            range: p.range,
            node_index: Default::default(),
            parameter: py::Parameter {
                annotation: None,
                ..p.clone()
            },
            default: None,
        };
        params.extend(ps.vararg.iter().map(|p| dynamic(p)));
        params.extend(ps.kwonlyargs.iter().cloned());
        params.extend(ps.kwarg.iter().map(|p| dynamic(p)));
        for p in params.iter_mut() {
            p.default = None;
        }
        let names: Vec<String> = params
            .iter()
            .map(|p| p.parameter.name.to_string())
            .collect();
        // How the maker reaches the body: through the receiver, through the
        // class for a static method, by name for a function.
        let decorated = |what: &str| {
            f.decorator_list
                .iter()
                .any(|d| last_name(&d.expression) == Some(what))
        };
        let receives = class.is_some() && !decorated("staticmethod");
        let place = usize::from(receives);
        let callee = match (class, names.first()) {
            (Some(_), Some(receiver)) if receives => format!("{receiver}.{inner}"),
            (Some(class), _) => format!("{class}.{inner}"),
            (None, _) => inner.clone(),
        };
        let given: Vec<&str> = std::iter::once("__gen")
            .chain(names.iter().skip(place).map(String::as_str))
            .collect();
        let maker = parse_at(
            &format!(
                "__gen = generator()\n__gen.it = {callee}({})\nreturn __gen\n",
                given.join(", ")
            ),
            range,
        );
        let mut body: Block = std::mem::take(&mut f.body).into_iter().collect();
        body = self.resumed(body)?;
        let own = parse_at("def f(__gen: generator): pass", range);
        let mut inner_params = params;
        if let Some(py::Stmt::FunctionDef(template)) = own.into_iter().next() {
            inner_params.splice(
                place..place,
                template.parameters.args.into_iter().collect::<Vec<_>>(),
            );
        }
        let decorators = f
            .decorator_list
            .iter()
            .filter(|d| {
                matches!(
                    last_name(&d.expression),
                    Some("staticmethod" | "classmethod")
                )
            })
            .cloned()
            .collect();
        let made = py::StmtFunctionDef {
            name: py::Identifier::new(inner, f.name.range),
            decorator_list: decorators,
            parameters: Box::new(py::Parameters {
                args: inner_params.into_iter().collect(),
                ..Default::default()
            }),
            body: body.into_iter().collect(),
            ..f.clone()
        };
        // Two functions at one place would be one to what tells them apart
        // by where they are.
        f.range = TextRange::new(range.start() + TextSize::from(1), range.end());
        f.returns = None;
        f.body = maker.into_iter().collect();
        Ok(vec![py::Stmt::FunctionDef(made), py::Stmt::FunctionDef(f)])
    }

    /// The statements of a body whose `yield`s ask how they were resumed.
    fn resumed(&mut self, body: Block) -> Result<Block> {
        let mut out = Vec::with_capacity(body.len());
        for s in body {
            self.resumed_stmt(s, &mut out)?;
        }
        Ok(out)
    }

    fn resumed_suite(&mut self, body: &mut py::Suite) -> Result<()> {
        let old: Block = std::mem::take(body).into_iter().collect();
        *body = self.resumed(old)?.into_iter().collect();
        Ok(())
    }

    fn resumed_stmt(&mut self, mut s: py::Stmt, out: &mut Block) -> Result<()> {
        let range = s.range();
        match &mut s {
            py::Stmt::FunctionDef(_) | py::Stmt::ClassDef(_) => {}
            // A `yield` whose value nothing reads.
            py::Stmt::Expr(e) if matches!(&*e.value, py::Expr::Yield(_)) => {
                if let py::Expr::Yield(y) = &mut *e.value
                    && let Some(v) = &mut y.value
                {
                    self.lift(v, out)?;
                }
                out.push(s);
                out.extend(parse_at("__gen._resume()\n", range));
                return Ok(());
            }
            py::Stmt::Expr(e) if matches!(&*e.value, py::Expr::YieldFrom(_)) => {
                self.lift(&mut e.value, out)?;
                return Ok(());
            }
            py::Stmt::Expr(e) => self.lift(&mut e.value, out)?,
            py::Stmt::Return(r) => {
                if let Some(mut v) = r.value.take() {
                    self.lift(&mut v, out)?;
                    let mut store = parse_at("__gen.value = _\n", range);
                    if let Some(py::Stmt::Assign(a)) = store.first_mut() {
                        a.value = v;
                    }
                    out.extend(store);
                }
            }
            py::Stmt::Assign(a) => self.lift(&mut a.value, out)?,
            py::Stmt::AugAssign(a) => {
                // The target is read first; a name read after the resume is
                // the same, since only this body assigns it.
                if has_yield(&a.value) && !matches!(&*a.target, py::Expr::Name(_)) {
                    return refuse(&*a);
                }
                self.lift(&mut a.value, out)?;
            }
            py::Stmt::AnnAssign(a) => {
                if let Some(v) = &mut a.value {
                    self.lift(v, out)?;
                }
            }
            py::Stmt::Raise(r) => {
                if let Some(v) = &mut r.exc {
                    self.lift(v, out)?;
                }
            }
            py::Stmt::If(i) => {
                self.lift(&mut i.test, out)?;
                self.resumed_suite(&mut i.body)?;
                for clause in i.elif_else_clauses.iter_mut() {
                    if let Some(t) = &clause.test
                        && has_yield(t)
                    {
                        return refuse(t);
                    }
                    self.resumed_suite(&mut clause.body)?;
                }
            }
            py::Stmt::While(w) => {
                self.resumed_suite(&mut w.body)?;
                if has_yield(&w.test) {
                    if !w.orelse.is_empty() {
                        return refuse(&*w.test);
                    }
                    let mut first = Vec::new();
                    self.lift(&mut w.test, &mut first)?;
                    let mut check = parse_at("if not _:\n    break\n", range);
                    let mut always = parse_at("while True: pass\n", range);
                    if let (Some(py::Stmt::If(i)), Some(py::Stmt::While(l))) =
                        (check.first_mut(), always.first_mut())
                    {
                        if let py::Expr::UnaryOp(not) = &mut *i.test {
                            std::mem::swap(&mut *not.operand, &mut *w.test);
                        }
                        std::mem::swap(&mut l.test, &mut w.test);
                    }
                    first.extend(check);
                    first.extend(std::mem::take(&mut w.body));
                    w.body = first.into_iter().collect();
                }
                self.resumed_suite(&mut w.orelse)?;
            }
            py::Stmt::For(l) => {
                self.lift(&mut l.iter, out)?;
                self.resumed_suite(&mut l.body)?;
                self.resumed_suite(&mut l.orelse)?;
            }
            py::Stmt::With(w) => {
                for (at, item) in w.items.iter_mut().enumerate() {
                    if at > 0 && has_yield(&item.context_expr) {
                        return refuse(&item.context_expr);
                    }
                    self.lift(&mut item.context_expr, out)?;
                }
                self.resumed_suite(&mut w.body)?;
            }
            other => {
                let mut failed = None;
                crate::walk::lists(other, &mut |list| {
                    if failed.is_none() {
                        failed = self.resumed_suite(list).err();
                    }
                });
                if let Some(e) = failed {
                    return Err(e);
                }
                if leftover(other) {
                    return refuse(&range);
                }
            }
        }
        out.push(s);
        Ok(())
    }

    /// Run the `yield`s of `e` ahead of it in `out`, each replaced by the
    /// name holding what it was resumed with. What `e` evaluates before a
    /// `yield` is evaluated before it still.
    fn lift(&mut self, e: &mut py::Expr, out: &mut Block) -> Result<()> {
        if !has_yield(e) {
            return Ok(());
        }
        let range = e.range();
        match e {
            py::Expr::Yield(y) => {
                if let Some(v) = &mut y.value {
                    self.lift(v, out)?;
                }
                let n = self.fresh();
                let given = std::mem::replace(e, name(&format!("__sent_{n}"), range));
                out.push(py::Stmt::Expr(py::StmtExpr {
                    node_index: Default::default(),
                    range,
                    value: Box::new(given),
                }));
                out.extend(parse_at(
                    &format!("__sent_{n}: Any = __gen._resume()\n"),
                    range,
                ));
                Ok(())
            }
            py::Expr::YieldFrom(y) => {
                self.lift(&mut y.value, out)?;
                let n = self.fresh();
                let given = std::mem::replace(e, name(&format!("__from_{n}"), range));
                let py::Expr::YieldFrom(y) = given else {
                    unreachable!("matched a yield from")
                };
                out.extend(delegate(n, *y.value, range));
                Ok(())
            }
            py::Expr::Call(c) => {
                match &mut *c.func {
                    py::Expr::Name(_) => {}
                    py::Expr::Attribute(a) => self.before(&mut a.value, out)?,
                    _ => return refuse(&range),
                }
                let mut parts: Vec<&mut py::Expr> = Vec::new();
                for a in c.arguments.args.iter_mut() {
                    parts.push(a);
                }
                for k in c.arguments.keywords.iter_mut() {
                    parts.push(&mut k.value);
                }
                self.in_order(parts, out)
            }
            py::Expr::BinOp(b) => {
                let parts = vec![&mut *b.left, &mut *b.right];
                self.in_order(parts, out)
            }
            py::Expr::UnaryOp(u) => self.lift(&mut u.operand, out),
            py::Expr::Compare(c) if c.ops.len() == 1 => {
                let parts = std::iter::once(&mut *c.left)
                    .chain(c.comparators.iter_mut())
                    .collect();
                self.in_order(parts, out)
            }
            py::Expr::BoolOp(b) => {
                if b.values.iter().skip(1).any(has_yield) {
                    return refuse(&range);
                }
                self.lift(&mut b.values[0], out)
            }
            py::Expr::If(i) => {
                if has_yield(&i.body) || has_yield(&i.orelse) {
                    return refuse(&range);
                }
                self.lift(&mut i.test, out)
            }
            py::Expr::Tuple(t) => self.in_order(t.elts.iter_mut().collect(), out),
            py::Expr::List(l) => self.in_order(l.elts.iter_mut().collect(), out),
            py::Expr::Attribute(a) => self.lift(&mut a.value, out),
            py::Expr::Subscript(s) => {
                let parts = vec![&mut *s.value, &mut *s.slice];
                self.in_order(parts, out)
            }
            _ => refuse(&range),
        }
    }

    /// Lift out of each of `parts`, which are evaluated in this order.
    fn in_order(&mut self, parts: Vec<&mut py::Expr>, out: &mut Block) -> Result<()> {
        let Some(last) = parts.iter().rposition(|p| has_yield(p)) else {
            return Ok(());
        };
        for (at, part) in parts.into_iter().enumerate() {
            match at.cmp(&last) {
                std::cmp::Ordering::Less => self.before(part, out)?,
                std::cmp::Ordering::Equal => self.lift(part, out)?,
                std::cmp::Ordering::Greater => {}
            }
        }
        Ok(())
    }

    /// Evaluate `e` now: a `yield` follows it.
    fn before(&mut self, e: &mut py::Expr, out: &mut Block) -> Result<()> {
        self.lift(e, out)?;
        if is_steady(e) {
            return Ok(());
        }
        if matches!(e, py::Expr::Starred(_)) {
            return refuse(&*e);
        }
        let n = self.fresh();
        let range = e.range();
        let mut hold = parse_at(&format!("__held_{n} = _\n"), range);
        if let Some(py::Stmt::Assign(a)) = hold.first_mut() {
            a.value = Box::new(std::mem::replace(e, name(&format!("__held_{n}"), range)));
        }
        out.extend(hold);
        Ok(())
    }
}

/// Whether `e` reads the same before and after a `yield`.
fn is_steady(e: &py::Expr) -> bool {
    matches!(
        e,
        py::Expr::Name(_)
            | py::Expr::NoneLiteral(_)
            | py::Expr::BooleanLiteral(_)
            | py::Expr::NumberLiteral(_)
            | py::Expr::StringLiteral(_)
            | py::Expr::BytesLiteral(_)
    )
}

/// Whether a `yield` is left in an expression of `s` itself.
fn leftover(s: &mut py::Stmt) -> bool {
    match s {
        py::Stmt::Assert(a) => has_yield(&a.test) || a.msg.as_deref().is_some_and(has_yield),
        py::Stmt::Match(m) => has_yield(&m.subject),
        py::Stmt::Delete(d) => d.targets.iter().any(has_yield),
        _ => false,
    }
}

fn refuse<T>(at: &impl Ranged) -> Result<T> {
    Err(
        Error::unsupported("a `yield` read in the middle of this expression", at)
            .with_help("Bind what the `yield` gives to a name first."),
    )
}

/// `__from_n = yield from source`: each value yielded on, and what the
/// generator is resumed with passed to `source` when it is a generator.
fn delegate(n: usize, source: py::Expr, range: TextRange) -> Block {
    let mut made = parse_at(
        &format!(
            r#"
__source_{n}: Any = _
__from_{n}: Any = None
if isinstance(__source_{n}, generator):
    __resumed_{n}: Any = None
    __error_{n}: Any = None
    while True:
        try:
            if __error_{n} is not None:
                __item_{n}: Any = __source_{n}.throw(__error_{n})
            else:
                __item_{n}: Any = __source_{n}.send(__resumed_{n})
        except StopIteration as __stop_{n}:
            __from_{n} = __stop_{n}.value
            break
        __error_{n} = None
        __resumed_{n} = None
        yield __item_{n}
        try:
            __resumed_{n} = __gen._resume()
        except GeneratorExit:
            __source_{n}.close()
            raise
        except BaseException as __raised_{n}:
            __error_{n} = __raised_{n}
else:
    for __each_{n} in __source_{n}:
        yield __each_{n}
        __gen._resume()
"#
        ),
        range,
    );
    if let Some(py::Stmt::AnnAssign(a)) = made.first_mut() {
        a.value = Some(Box::new(source));
    }
    made
}
