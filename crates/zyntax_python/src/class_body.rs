//! Class bodies written down to single declarations and methods.
//!
//! - `a, b = 1, 2` and `a = b = 0` are one declaration for each name.
//! - A value that names an attribute declared before it reads it through
//!   the class: after `xs = [1]`, `n = len(xs)` is `n = len(C.xs)`.
//! - `f = lambda self: e` is a method, and `staticmethod(lambda x: e)` a
//!   static one.
//! - `type(self).n` and `self.__class__.n`, in a class no other derives
//!   from, are `C.n`.
//! - `def __exit__(self, *args)` takes the three values it is always given.

use ruff_python_ast as py;
use ruff_python_ast::visitor::transformer::{Transformer, walk_expr, walk_stmt};
use ruff_text_size::Ranged;
use rustc_hash::FxHashSet as HashSet;

pub(crate) fn rewrite(
    body: &mut [py::Stmt],
    origins: &[Option<String>],
    names_class: bool,
    own: impl Fn(Option<&str>) -> bool,
) {
    let mut derived: HashSet<String> = HashSet::default();
    for s in body.iter() {
        if let py::Stmt::ClassDef(c) = s {
            for b in c.bases() {
                if let py::Expr::Name(n) = b {
                    derived.insert(n.id.to_string());
                }
            }
        }
    }
    for (s, origin) in body.iter_mut().zip(origins) {
        let py::Stmt::ClassDef(c) = s else { continue };
        if !own(origin.as_deref()) || !c.decorator_list.is_empty() {
            continue;
        }
        let class = c.name.to_string();
        for s in c.body.iter_mut() {
            if let py::Stmt::FunctionDef(f) = s
                && f.name.as_str() == "__exit__"
            {
                takes_three(f);
            }
        }
        declarations(c, &class);
        if names_class && !derived.contains(&class) {
            for s in c.body.iter_mut() {
                if let py::Stmt::FunctionDef(f) = s
                    && let Some(this) = receiver(f)
                {
                    OwnClass {
                        this,
                        class: &class,
                    }
                    .visit_body(&mut f.body);
                }
            }
        }
    }
}

/// Names what the `*args` of the `__exit__` `f` holds.
fn takes_three(f: &mut py::StmtFunctionDef) {
    let given = 4usize.saturating_sub(f.parameters.args.len() + f.parameters.posonlyargs.len());
    let Some(rest) = f.parameters.vararg.take() else {
        return;
    };
    let range = rest.range;
    let names: Vec<String> = (0..given).map(|i| format!("__exit_{i}")).collect();
    for n in &names {
        f.parameters.args.push(py::ParameterWithDefault {
            node_index: Default::default(),
            range,
            parameter: py::Parameter {
                node_index: Default::default(),
                range,
                name: py::Identifier::new(n.as_str(), range),
                annotation: None,
            },
            default: None,
        });
    }
    let held = py::Expr::Tuple(py::ExprTuple {
        node_index: Default::default(),
        range,
        elts: names
            .iter()
            .map(|n| name(n, range, py::ExprContext::Load))
            .collect(),
        ctx: py::ExprContext::Load,
        parenthesized: true,
    });
    let target = name(rest.name.as_str(), range, py::ExprContext::Store);
    f.body.insert(0, assign(target, held, range));
}

fn is_name(e: &py::Expr, name: &str) -> bool {
    matches!(e, py::Expr::Name(n) if n.id.as_str() == name)
}

/// The name a plain method calls its instance by, unless it assigns it.
fn receiver(f: &py::StmtFunctionDef) -> Option<String> {
    if !f.decorator_list.is_empty() {
        return None;
    }
    let first = f.parameters.iter_non_variadic_params().next()?;
    let this = first.parameter.name.to_string();
    let bound = &crate::scope::Scope::of_body(&f.body).bound;
    (!bound.contains(this.as_str())).then_some(this)
}

fn name(of: &str, range: ruff_text_size::TextRange, ctx: py::ExprContext) -> py::Expr {
    py::Expr::Name(py::ExprName {
        node_index: Default::default(),
        range,
        id: of.into(),
        ctx,
    })
}

fn assign(target: py::Expr, value: py::Expr, range: ruff_text_size::TextRange) -> py::Stmt {
    py::Stmt::Assign(py::StmtAssign {
        node_index: Default::default(),
        range,
        targets: [target].into_iter().collect(),
        value: Box::new(value),
    })
}

fn declarations(c: &mut py::StmtClassDef, class: &str) {
    let simple = |s: &py::Stmt| match s {
        py::Stmt::Assign(a) => {
            a.targets.len() == 1 && a.targets[0].is_name_expr() && a.value.is_literal_expr()
        }
        py::Stmt::AnnAssign(a) => a.value.as_ref().is_none_or(|v| v.is_literal_expr()),
        _ => true,
    };
    if c.body.iter().all(simple) {
        return;
    }
    let mut declared: HashSet<String> = HashSet::default();
    let mut out: Vec<py::Stmt> = Vec::with_capacity(c.body.len());
    for s in std::mem::take(&mut c.body) {
        match s {
            py::Stmt::Assign(mut a) => {
                Siblings {
                    declared: &declared,
                    class,
                }
                .visit_expr(&mut a.value);
                split(a, class, &mut out);
            }
            py::Stmt::AnnAssign(mut a) => {
                if let Some(value) = &mut a.value {
                    Siblings {
                        declared: &declared,
                        class,
                    }
                    .visit_expr(value);
                }
                out.push(py::Stmt::AnnAssign(a));
            }
            s => out.push(s),
        }
        for s in &out {
            let target = match s {
                py::Stmt::Assign(a) => a.targets.first(),
                py::Stmt::AnnAssign(a) if a.value.is_some() => Some(&*a.target),
                _ => None,
            };
            if let Some(py::Expr::Name(n)) = target {
                declared.insert(n.id.to_string());
            }
        }
    }
    c.body = out.into_iter().collect();
}

/// The declarations the assignment `a` makes.
fn split(a: py::StmtAssign, class: &str, out: &mut Vec<py::Stmt>) {
    let range = a.range;
    let mut targets: Vec<py::Expr> = a.targets.into_iter().collect();
    let value = *a.value;
    if !targets.iter().all(|t| match t {
        py::Expr::Name(_) => true,
        py::Expr::Tuple(t) => {
            t.elts.iter().all(|e| e.is_name_expr())
                && matches!(&value, py::Expr::Tuple(v)
                    if v.elts.len() == t.elts.len()
                        && !v.elts.iter().any(|e| e.is_starred_expr()))
        }
        _ => false,
    }) {
        out.push(py::Stmt::Assign(py::StmtAssign {
            node_index: a.node_index,
            range,
            targets: targets.into_iter().collect(),
            value: Box::new(value),
        }));
        return;
    }
    if let [py::Expr::Tuple(_)] = &targets[..] {
        if let (Some(py::Expr::Tuple(t)), py::Expr::Tuple(v)) = (targets.pop(), value) {
            out.extend(
                t.elts
                    .into_iter()
                    .zip(v.elts)
                    .map(|(t, v)| assign(t, v, range)),
            );
        }
        return;
    }
    if targets.len() == 1
        && let Some(method) = method(&targets[0], &value)
    {
        out.push(method);
        return;
    }
    // The first name holds what the others read.
    let first = targets
        .iter()
        .position(|t| t.is_name_expr())
        .map(|i| targets.remove(i));
    let Some(py::Expr::Name(first)) = first else {
        return;
    };
    let held = |range| {
        py::Expr::Attribute(py::ExprAttribute {
            node_index: Default::default(),
            range,
            value: Box::new(name(class, range, py::ExprContext::Load)),
            attr: py::Identifier::new(first.id.as_str(), range),
            ctx: py::ExprContext::Load,
        })
    };
    let literal = value.is_literal_expr();
    let mut rest = Vec::new();
    for t in targets {
        match t {
            py::Expr::Tuple(t) => {
                if let py::Expr::Tuple(v) = &value {
                    let pairs = t.elts.into_iter().zip(v.elts.iter().cloned());
                    rest.extend(pairs.map(|(t, v)| assign(t, v, range)));
                }
            }
            t => {
                let read = if literal {
                    value.clone()
                } else {
                    held(t.range())
                };
                rest.push(assign(t, read, range));
            }
        }
    }
    out.push(assign(py::Expr::Name(first.clone()), value, range));
    out.extend(rest);
}

/// The method `target = lambda ...` or `target = staticmethod(lambda ...)`
/// declares.
fn method(target: &py::Expr, value: &py::Expr) -> Option<py::Stmt> {
    let py::Expr::Name(target) = target else {
        return None;
    };
    let (lambda, decorators) = match value {
        py::Expr::Lambda(l) => (l, Vec::new()),
        py::Expr::Call(c)
            if is_name(&c.func, "staticmethod")
                && c.arguments.keywords.is_empty()
                && c.arguments.args.len() == 1 =>
        {
            let decorator = py::Decorator {
                node_index: Default::default(),
                range: c.func.range(),
                expression: (*c.func).clone(),
            };
            (c.arguments.args[0].as_lambda_expr()?, vec![decorator])
        }
        _ => return None,
    };
    let parameters = lambda.parameters.clone()?;
    let range = lambda.range;
    let body = py::Stmt::Return(py::StmtReturn {
        node_index: Default::default(),
        range: lambda.body.range(),
        value: Some(lambda.body.clone()),
    });
    Some(py::Stmt::FunctionDef(py::StmtFunctionDef {
        node_index: Default::default(),
        range,
        is_async: false,
        decorator_list: decorators.into(),
        name: py::Identifier::new(target.id.as_str(), target.range),
        type_params: None,
        parameters,
        returns: None,
        body: [body].into_iter().collect(),
    }))
}

/// Reads of the attributes `declared` so far, made through the class. A
/// lambda or the inside of a comprehension does not see them.
struct Siblings<'a> {
    declared: &'a HashSet<String>,
    class: &'a str,
}

impl Transformer for Siblings<'_> {
    fn visit_expr(&self, e: &mut py::Expr) {
        match e {
            py::Expr::Name(n) if n.ctx.is_load() && self.declared.contains(n.id.as_str()) => {
                *e = py::Expr::Attribute(py::ExprAttribute {
                    node_index: Default::default(),
                    range: n.range,
                    value: Box::new(name(self.class, n.range, py::ExprContext::Load)),
                    attr: py::Identifier::new(n.id.as_str(), n.range),
                    ctx: py::ExprContext::Load,
                });
            }
            py::Expr::Lambda(_) => {}
            py::Expr::ListComp(py::ExprListComp { generators, .. })
            | py::Expr::SetComp(py::ExprSetComp { generators, .. })
            | py::Expr::DictComp(py::ExprDictComp { generators, .. })
            | py::Expr::Generator(py::ExprGenerator { generators, .. }) => {
                if let Some(first) = generators.first_mut() {
                    self.visit_expr(&mut first.iter);
                }
            }
            _ => walk_expr(self, e),
        }
    }
}

/// `type(this).n` and `this.__class__.n` as `class.n`.
struct OwnClass<'a> {
    this: String,
    class: &'a str,
}

impl Transformer for OwnClass<'_> {
    fn visit_stmt(&self, s: &mut py::Stmt) {
        if !s.is_function_def_stmt() && !s.is_class_def_stmt() {
            walk_stmt(self, s);
        }
    }
    fn visit_expr(&self, e: &mut py::Expr) {
        if let py::Expr::Attribute(a) = e
            && !a.attr.as_str().starts_with("__")
        {
            let of_this = match &*a.value {
                py::Expr::Call(c) => {
                    is_name(&c.func, "type")
                        && c.arguments.keywords.is_empty()
                        && matches!(&*c.arguments.args, [e] if is_name(e, &self.this))
                }
                py::Expr::Attribute(v) => {
                    v.attr.as_str() == "__class__" && is_name(&v.value, &self.this)
                }
                _ => false,
            };
            if of_this {
                *a.value = name(self.class, a.value.range(), py::ExprContext::Load);
                return;
            }
        }
        walk_expr(self, e);
    }
}
