//! What a program reaches through an instance that belongs to its class.

use ruff_python_ast as py;
use ruff_python_ast::comparable::ComparableExpr;
use ruff_python_ast::visitor::transformer::Transformer;
use ruff_text_size::TextRange;
use rustc_hash::FxHashMap as HashMap;

pub(crate) fn rewrite(body: &mut [py::Stmt]) {
    if body
        .iter()
        .any(|s| matches!(s, py::Stmt::ClassDef(c) if !c.bases().is_empty()))
    {
        agree(body);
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

fn call(
    func: py::Expr,
    args: Vec<py::Expr>,
    keywords: Vec<py::Keyword>,
    range: TextRange,
) -> py::Expr {
    py::Expr::Call(py::ExprCall {
        node_index: Default::default(),
        range_start: range.start(),
        func: Box::new(func),
        arguments: py::Arguments {
            node_index: Default::default(),
            range,
            args: args.into_boxed_slice(),
            keywords: keywords.into(),
        },
    })
}

/// Gives the methods that override one another parameters a call can fill
/// without knowing which of them it reaches. A default that is not the same
/// in all of them is settled in the body of the one called, and one that
/// takes fewer parameters says so where it is given the rest.
fn agree(body: &mut [py::Stmt]) {
    let mut at: HashMap<String, usize> = HashMap::default();
    let mut families: HashMap<(usize, String), Vec<(usize, usize)>> = HashMap::default();
    for (k, s) in body.iter().enumerate() {
        let py::Stmt::ClassDef(c) = s else { continue };
        at.insert(c.name.to_string(), k);
        let chain: Vec<usize> = std::iter::successors(Some(k), |&k| base_of(&body[k], &at))
            .take(at.len())
            .collect();
        for (m, s) in c.body.iter().enumerate() {
            let py::Stmt::FunctionDef(f) = s else {
                continue;
            };
            if f.name.starts_with("__") || !f.decorator_list.is_empty() {
                continue;
            }
            let root = chain
                .iter()
                .rev()
                .copied()
                .find(|&k| defines(&body[k], f.name.as_str()))
                .unwrap_or(k);
            families
                .entry((root, f.name.to_string()))
                .or_default()
                .push((k, m));
        }
    }
    for ((_, method), members) in families {
        if members.len() < 2 {
            continue;
        }
        let sigs: Vec<&py::Parameters> = members
            .iter()
            .map(|&(k, m)| &*method_at(body, k, m).parameters)
            .collect();
        let plain = |p: &&py::Parameters| {
            p.posonlyargs.is_empty()
                && p.kwonlyargs.is_empty()
                && p.vararg.is_none()
                && p.kwarg.is_none()
        };
        if !sigs.iter().all(plain) {
            continue;
        }
        let longest = *sigs
            .iter()
            .max_by_key(|p| p.args.len())
            .expect("two methods");
        let least = sigs.iter().map(|p| p.args.len()).min().unwrap_or(0);
        // A parameter some of them lack is one a call may leave out.
        if longest.args[least..].iter().any(|p| p.default.is_none()) {
            continue;
        }
        // How many a call may give each, by what the ones before it take.
        let taken: Vec<usize> = sigs
            .iter()
            .scan(0, |most, p| {
                *most = p.args.len().max(*most);
                Some(*most)
            })
            .collect();
        let lacks = |i: usize| {
            sigs.iter()
                .zip(&taken)
                .any(|(p, &taken)| p.args.len() <= i && i < taken)
        };
        let differs: Vec<bool> = (0..longest.args.len())
            .map(|i| {
                let mut given = sigs
                    .iter()
                    .filter_map(|p| p.args.get(i)?.default.as_deref())
                    .map(ComparableExpr::from);
                let first = given.next();
                given.any(|d| Some(d) != first) || lacks(i)
            })
            .collect();
        let lacking: Vec<py::ParameterWithDefault> = longest.args.iter().cloned().collect();
        if !differs.contains(&true) {
            continue;
        }
        for ((k, m), taken) in members.into_iter().zip(taken) {
            let py::Stmt::ClassDef(c) = &mut body[k] else {
                unreachable!("a class")
            };
            let py::Stmt::FunctionDef(f) = &mut c.body[m] else {
                unreachable!("a method")
            };
            let range = f.name.range;
            let missing = || {
                Some(Box::new(call(
                    name("__missing__", range),
                    vec![],
                    vec![],
                    range,
                )))
            };
            let mut first = String::new();
            let mut defaults = Vec::new();
            for (i, p) in f.parameters.args.iter_mut().enumerate() {
                if differs[i]
                    && let Some(d) = p.default.take()
                {
                    p.default = missing();
                    p.parameter.annotation = None;
                    first.push_str(&format!(
                        "if __absent__({0}):\n    {0} = __d{1}\n",
                        p.parameter.name,
                        defaults.len()
                    ));
                    defaults.push(*d);
                }
            }
            let own = f.parameters.args.len();
            for p in lacking.iter().take(taken).skip(own) {
                let mut p = p.clone();
                let named = format!("lacks_{}", p.parameter.name);
                p.parameter.name = py::Identifier::new(&named, range);
                p.parameter.annotation = None;
                p.default = missing();
                first.push_str(&format!(
                    "if not __absent__({named}):\n    raise TypeError(\"{}.{method}() takes {own} positional arguments but {} were given\")\n",
                    c.name,
                    f.parameters.args.len() + 1,
                ));
                f.parameters.args.push(p);
            }
            if first.is_empty() {
                continue;
            }
            let fill: HashMap<String, py::Expr> = defaults
                .into_iter()
                .enumerate()
                .map(|(i, d)| (format!("__d{i}"), d))
                .collect();
            let fill = crate::dataclass::Fill(fill);
            let mut made: Vec<py::Stmt> = ruff_python_parser::parse_module(&first)
                .expect("the tests written here parse")
                .into_syntax()
                .body
                .into_iter()
                .collect();
            for s in &mut made {
                crate::sugar::Relocate(range).visit_stmt(s);
                fill.visit_stmt(s);
            }
            let rest = std::mem::take(&mut f.body);
            f.body = made.into_iter().chain(rest).collect();
        }
    }
}

fn base_of(class: &py::Stmt, at: &HashMap<String, usize>) -> Option<usize> {
    let py::Stmt::ClassDef(c) = class else {
        return None;
    };
    c.bases().iter().find_map(|b| match b {
        py::Expr::Name(n) => at.get(n.id.as_str()).copied(),
        _ => None,
    })
}

fn defines(class: &py::Stmt, method: &str) -> bool {
    matches!(class, py::Stmt::ClassDef(c) if c.body.iter().any(|s| {
        matches!(s, py::Stmt::FunctionDef(f) if f.name.as_str() == method)
    }))
}

fn method_at(body: &[py::Stmt], k: usize, m: usize) -> &py::StmtFunctionDef {
    match &body[k] {
        py::Stmt::ClassDef(c) => match &c.body[m] {
            py::Stmt::FunctionDef(f) => f,
            _ => unreachable!("a method"),
        },
        _ => unreachable!("a class"),
    }
}
