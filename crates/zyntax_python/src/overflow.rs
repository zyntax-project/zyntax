//! Ints past 64 bits. An int is a machine word, so an operator whose exact
//! result does not fit raises OverflowError. The test is left out where the
//! operands' ranges show that the result fits, and where what reads the
//! result is exact on a wrapped word. A program that asks for ints of any
//! size has them; see [`crate::bigint`].

use crate::lower::{Lowerer, Node, Stmt, Val, binary, call, cast, int_lit, int_literal_node, node};
use crate::types::{self, Ty};
use ruff_python_ast as py;
use ruff_python_ast::visitor::transformer::{Transformer, walk_expr};
use ruff_text_size::Ranged;
use zyntax_typed_ast::typed_ast::{
    TypedBlock, TypedExpression, TypedIf, TypedIfExpr, TypedLiteral, TypedNode, TypedStatement,
    TypedUnary,
};
use zyntax_typed_ast::{BinaryOp, Span, Type, UnaryOp};

const LEAST: i128 = i64::MIN as i128;
const MOST: i128 = i64::MAX as i128;

/// The digits of an int literal as the program spells it, and their base.
pub(crate) fn spelled(i: &py::Int) -> (String, u32) {
    let text = i.to_string().to_ascii_lowercase().replace('_', "");
    for (prefix, radix) in [("0x", 16), ("0o", 8), ("0b", 2)] {
        if let Some(digits) = text.strip_prefix(prefix) {
            return (digits.to_string(), radix);
        }
    }
    (text, 10)
}

/// An expression of int literals: its value, `None` past 127 bits, and
/// whether a step on the way is no machine int.
struct Constant {
    value: Option<i128>,
    wide: bool,
}

fn constant(e: &py::Expr) -> Option<Constant> {
    let made = |value: Option<i128>, wide: bool| {
        let fits = value.is_some_and(|v| (LEAST..=MOST).contains(&v));
        Some(Constant {
            value,
            wide: wide || !fits,
        })
    };
    match e {
        py::Expr::NumberLiteral(n) => match &n.value {
            py::Number::Int(i) => match i.as_i64() {
                Some(v) => made(Some(v.into()), false),
                None => {
                    let (digits, radix) = spelled(i);
                    made(i128::from_str_radix(&digits, radix).ok(), false)
                }
            },
            _ => None,
        },
        py::Expr::UnaryOp(u) => {
            let inner = constant(&u.operand)?;
            match u.op {
                // The magnitude of the least int is part of its spelling.
                py::UnaryOp::USub => {
                    let literal = matches!(&*u.operand, py::Expr::NumberLiteral(_));
                    made(
                        inner.value.and_then(i128::checked_neg),
                        inner.wide && !literal,
                    )
                }
                py::UnaryOp::UAdd => Some(inner),
                py::UnaryOp::Invert => made(inner.value.map(|v| !v), inner.wide),
                py::UnaryOp::Not => None,
            }
        }
        py::Expr::BinOp(b) => {
            let (l, r) = (constant(&b.left)?, constant(&b.right)?);
            let wide = l.wide || r.wide;
            let (Some(a), Some(c)) = (l.value, r.value) else {
                return made(None, true);
            };
            let value = match b.op {
                py::Operator::Add => a.checked_add(c),
                py::Operator::Sub => a.checked_sub(c),
                py::Operator::Mult => a.checked_mul(c),
                py::Operator::FloorDiv | py::Operator::Mod if c == 0 => return None,
                py::Operator::FloorDiv => {
                    let q = a.checked_div(c)?;
                    Some(q - i128::from(a % c != 0 && (a < 0) != (c < 0)))
                }
                py::Operator::Mod => {
                    let m = a.checked_rem(c)?;
                    Some(if m != 0 && (m < 0) != (c < 0) {
                        m + c
                    } else {
                        m
                    })
                }
                py::Operator::Pow | py::Operator::LShift | py::Operator::RShift if c < 0 => {
                    return None;
                }
                py::Operator::Pow => match a {
                    0 | 1 => Some(if c == 0 { 1 } else { a }),
                    -1 => Some(if c % 2 == 0 { 1 } else { -1 }),
                    _ => u32::try_from(c).ok().and_then(|c| a.checked_pow(c)),
                },
                py::Operator::LShift if a == 0 => Some(0),
                py::Operator::LShift => u32::try_from(c)
                    .ok()
                    .filter(|&c| c < 127)
                    .and_then(|c| a.checked_mul(1i128 << c)),
                py::Operator::RShift => Some(a >> c.min(127)),
                py::Operator::BitAnd => Some(a & c),
                py::Operator::BitOr => Some(a | c),
                py::Operator::BitXor => Some(a ^ c),
                py::Operator::Div | py::Operator::MatMult => return None,
            };
            made(value, wide)
        }
        _ => None,
    }
}

/// Whether `e`, an operation on int literals, has a value, or one on the
/// way to it, that no word holds; none for any other expression.
pub(crate) fn constant_is_wide(e: &py::Expr) -> Option<bool> {
    // A literal on the right first, which most operations do not have.
    match e {
        py::Expr::BinOp(b) if constant(&b.right).is_some() => constant(e).map(|c| c.wide),
        _ => None,
    }
}

/// The expression `text` spells, in the place of `at`.
fn written(text: &str, at: ruff_text_size::TextRange) -> py::Expr {
    let mut e = *ruff_python_parser::parse_expression(text)
        .expect("an int parses")
        .into_syntax()
        .body;
    ruff_python_ast::relocate::relocate_expr(&mut e, at);
    e
}

/// Write each constant computed through ints no word holds, which one
/// holds in the end, as its value.
pub(crate) fn settle(body: &mut [py::Stmt]) {
    struct Settle;
    impl Transformer for Settle {
        fn visit_expr(&self, e: &mut py::Expr) {
            let Some(c) = constant(e) else {
                walk_expr(self, e);
                return;
            };
            if let Some(v) = c.value
                && (LEAST..=MOST).contains(&v)
                && (c.wide || v == LEAST)
            {
                // The least int has no literal of its own.
                let text = if v == LEAST {
                    format!("-{MOST} - 1")
                } else {
                    v.to_string()
                };
                *e = written(&text, e.range());
            }
        }
    }
    for s in body {
        Settle.visit_stmt(s);
    }
}

/// The ints a value may be, both ends included.
pub(crate) type Range = (i128, i128);

pub(crate) const ANY: Range = (LEAST, MOST);

fn within(r: Range) -> Range {
    if r.0 >= LEAST && r.1 <= MOST { r } else { ANY }
}

/// The range of `op` on two ranges, past a word where it may be.
fn combined(op: BinaryOp, l: Range, r: Range) -> Range {
    match op {
        BinaryOp::Add => (l.0 + r.0, l.1 + r.1),
        BinaryOp::Sub => (l.0 - r.1, l.1 - r.0),
        _ => {
            let ends = [l.0 * r.0, l.0 * r.1, l.1 * r.0, l.1 * r.1];
            (
                ends.into_iter().min().expect("four products"),
                ends.into_iter().max().expect("four products"),
            )
        }
    }
}

fn fits(r: Range) -> bool {
    r.0 >= LEAST && r.1 <= MOST
}

impl Lowerer<'_> {
    /// The ints `n` may be.
    pub(crate) fn range_of(&self, n: &Node) -> Range {
        if let Some(v) = int_literal_node(n) {
            return (v, v);
        }
        match &n.node {
            TypedExpression::Variable(name) => self.ranges.get(name).copied().unwrap_or(ANY),
            TypedExpression::Cast(c) if c.expr.ty == crate::lower::ir(Ty::Bool) => (0, 1),
            TypedExpression::If(i) => {
                let (t, e) = (self.range_of(&i.then_branch), self.range_of(&i.else_branch));
                (t.0.min(e.0), t.1.max(e.1))
            }
            TypedExpression::MethodCall(m)
                if m.method.as_str() == Some("len") && m.positional_args.is_empty() =>
            {
                // No more items than addresses.
                (0, 1 << 48)
            }
            TypedExpression::Binary(b) => {
                let (l, r) = (&b.left, int_literal_node(&b.right));
                match (b.op, r) {
                    (BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul, _) => {
                        within(combined(b.op, self.range_of(l), self.range_of(&b.right)))
                    }
                    (BinaryOp::FloorRem, Some(c)) if c > 0 => (0, c - 1),
                    (BinaryOp::BitAnd, Some(c)) if c >= 0 => (0, c),
                    (BinaryOp::FloorDiv, Some(c)) if c > 0 => {
                        let l = self.range_of(l);
                        (l.0.div_euclid(c), l.1.div_euclid(c))
                    }
                    (BinaryOp::Shr, Some(c)) if (0..64).contains(&c) => {
                        let l = self.range_of(l);
                        (l.0 >> c, l.1 >> c)
                    }
                    _ => ANY,
                }
            }
            _ => ANY,
        }
    }

    /// Notes the operators under `e` whose wrapped word is as good as the
    /// exact result: what reads them takes the result modulo a power of two.
    /// An operand may wrap only where the operator over it is one on ints: a
    /// float or an instance beside it reads the whole value. `masked` says
    /// that the reader is a `&`, which takes no float.
    fn note_modular(&mut self, e: &py::Expr, masked: bool) {
        match e {
            py::Expr::BinOp(b)
                if matches!(
                    b.op,
                    py::Operator::Add
                        | py::Operator::Sub
                        | py::Operator::Mult
                        | py::Operator::BitAnd
                        | py::Operator::BitOr
                        | py::Operator::BitXor
                ) =>
            {
                self.note_wraps(e);
                if self.beside_int(&b.right, masked) {
                    self.note_modular(&b.left, masked);
                }
                if self.beside_int(&b.left, masked) {
                    self.note_modular(&b.right, masked);
                }
            }
            py::Expr::BinOp(b)
                if b.op == py::Operator::LShift
                    && types::int_literal(&b.right).is_some_and(|c| (0..64).contains(&c)) =>
            {
                self.note_wraps(e);
                self.note_modular(&b.left, masked);
            }
            _ => {}
        }
    }

    /// Whether an int operator with the operand `e` is one on ints, as far
    /// as its result is read: `e` is an int, or under a `&` a value that
    /// can be no instance with operators of its own.
    fn beside_int(&self, e: &py::Expr, masked: bool) -> bool {
        match self.ty_of(e) {
            Ty::Int | Ty::Bool => true,
            Ty::Num(_) => masked,
            Ty::Object => masked && !self.module.overloads_arithmetic(),
            _ => false,
        }
    }

    /// Notes the operators under `l op r` that may wrap, `op` a mask that
    /// is not negative or a remainder by a power of two.
    pub(crate) fn note_masked(&mut self, b: &py::ExprBinOp) {
        // The low 64 bits are all that is read under a mask no longer.
        let value = |e: &py::Expr| {
            let value = constant(e).and_then(|c| c.value);
            value.filter(|&v| v <= 1 << 64)
        };
        let mask = |m: i128| (0..1 << 64).contains(&m);
        match b.op {
            py::Operator::BitAnd => {
                if value(&b.right).is_some_and(mask) {
                    self.note_modular(&b.left, true);
                } else if value(&b.left).is_some_and(mask) {
                    self.note_modular(&b.right, true);
                }
            }
            py::Operator::Mod if value(&b.right).is_some_and(|m| m > 0 && m & (m - 1) == 0) => {
                self.note_modular(&b.left, false);
            }
            _ => {}
        }
    }

    /// Notes that `e` indexes a sequence. A small step past an index wraps
    /// only to where no sequence has an item, which the index check finds.
    pub(crate) fn note_index(&mut self, e: &py::Expr) {
        let small = |e: &py::Expr| types::int_literal(e).is_some_and(|c| c.abs() < 1 << 31);
        if let py::Expr::BinOp(b) = e
            && match b.op {
                py::Operator::Add => small(&b.left) || small(&b.right),
                py::Operator::Sub => small(&b.right),
                _ => false,
            }
        {
            self.note_wraps(e);
        }
    }

    fn note_wraps(&mut self, e: &py::Expr) {
        // What a pass wrote has no place of its own.
        if !e.range().is_empty() {
            self.wraps.insert(e.range());
        }
    }

    pub(crate) fn may_wrap(&self, b: &py::ExprBinOp) -> bool {
        self.wraps.contains(&b.range)
    }

    /// `if cond: check(args)`, the check a library function that raises.
    pub(crate) fn check_if(
        &mut self,
        cond: Node,
        check: &str,
        args: Vec<Node>,
        out: &mut Vec<Stmt>,
    ) {
        let span = cond.span;
        let asked = TypedNode::new(
            TypedStatement::Expression(Box::new(call(check, args, Ty::Int, span))),
            Type::Unknown,
            span,
        );
        let leave = self.pending_check(span);
        out.push(TypedNode::new(
            TypedStatement::If(TypedIf {
                condition: Box::new(cond),
                then_block: TypedBlock {
                    statements: vec![asked, leave],
                    span,
                },
                else_block: None,
                span,
            }),
            Type::Unknown,
            span,
        ));
    }

    /// An int operand read more than once, as it is when it is a variable
    /// or a literal.
    fn operand(&mut self, n: Node, out: &mut Vec<Stmt>) -> Node {
        if int_literal_node(&n).is_some() {
            return n;
        }
        let span = n.span;
        self.hold(
            Val {
                node: n,
                ty: Ty::Int,
            },
            out,
            span,
        )
        .node
    }

    /// `l op r` on ints, `op` one of `+ - *`, with the test that the
    /// result fits hoisted ahead of where it is used.
    pub(crate) fn checked_int(&mut self, op: BinaryOp, l: Node, r: Node, span: Span) -> Node {
        if fits(combined(op, self.range_of(&l), self.range_of(&r))) {
            return binary(op, l, r, Ty::Int, span);
        }
        let mut pre = Vec::new();
        let l = self.operand(l, &mut pre);
        let r = self.operand(r, &mut pre);
        let node = self.checked_int_into(op, l, r, span, &mut pre);
        self.hoisted.extend(pre);
        node
    }

    /// [`Self::checked_int`] of operands already held, into `out`.
    pub(crate) fn checked_int_into(
        &mut self,
        op: BinaryOp,
        l: Node,
        r: Node,
        span: Span,
        out: &mut Vec<Stmt>,
    ) -> Node {
        let (lr, rr) = (self.range_of(&l), self.range_of(&r));
        let value = binary(op, l.clone(), r.clone(), Ty::Int, span);
        if fits(combined(op, lr, rr)) {
            return value;
        }
        let wraps = Self::overflows(op, l, r, span);
        self.overflow_if(wraps, span, out);
        value
    }

    /// Whether `l op r` on ints leaves 64 bits, `op` one of `+ - *`.
    pub(crate) fn overflows(op: BinaryOp, l: Node, r: Node, span: Span) -> Node {
        use zyntax_builtins::overflow::{ADD_OVERFLOWS, MUL_OVERFLOWS, SUB_OVERFLOWS};
        let test = match op {
            BinaryOp::Add => ADD_OVERFLOWS,
            BinaryOp::Sub => SUB_OVERFLOWS,
            _ => MUL_OVERFLOWS,
        };
        call(test, vec![l, r], Ty::Bool, span)
    }

    pub(crate) fn overflow_if(&mut self, cond: Node, span: Span, out: &mut Vec<Stmt>) {
        let message = crate::policy::POLICY
            .int_overflow
            .expect("Python's ints do not wrap");
        self.raise_if(cond, "OverflowError", message, span, out);
    }

    /// The start, end and step of a counted loop, tested in `out` when a
    /// step past the last value could leave the ints.
    pub(crate) fn counter_fits(
        &mut self,
        [start, end, step]: [Node; 3],
        span: Span,
        out: &mut Vec<Stmt>,
    ) -> [Node; 3] {
        // By ones the counter ends on the end itself.
        let by_one = matches!(int_literal_node(&step), Some(1 | -1));
        if by_one
            || fits(combined(
                BinaryOp::Add,
                self.range_of(&end),
                self.range_of(&step),
            ))
        {
            return [start, end, step];
        }
        let start = self.operand(start, out);
        let end = self.operand(end, out);
        let step = self.operand(step, out);
        let past = Self::overflows(BinaryOp::Add, end.clone(), step.clone(), span);
        let args = vec![start.clone(), end.clone(), step.clone()];
        self.check_if(past, "zb_range_check", args, out);
        [start, end, step]
    }

    /// `l ** r` on ints, `r` not negative.
    pub(crate) fn int_power(&mut self, l: Node, r: Node, span: Span) -> Node {
        match int_literal_node(&r) {
            // A square or a cube is products, with no loop.
            Some(times @ (2 | 3)) => {
                let mut pre = Vec::new();
                let base = self.operand(l, &mut pre);
                let mut value = base.clone();
                for _ in 1..times {
                    value = self.operand(value, &mut pre);
                    value =
                        self.checked_int_into(BinaryOp::Mul, value, base.clone(), span, &mut pre);
                }
                self.hoisted.extend(pre);
                value
            }
            _ => self.raising("zb_pow_i64", vec![l, r], span),
        }
    }

    /// The int a raising library function returns, held and checked.
    fn raising(&mut self, name: &str, args: Vec<Node>, span: Span) -> Node {
        let ty = Ty::Int;
        let node = call(name, args, ty, span);
        self.guard(Val { node, ty }, span).node
    }

    /// `l << r` or `l >> r` on ints.
    pub(crate) fn int_shift(&mut self, op: BinaryOp, l: Node, r: Node, span: Span) -> Node {
        let count = int_literal_node(&r);
        if op == BinaryOp::Shr {
            return match count {
                Some(c) if c >= 0 => binary(op, l, int_lit(c.min(63) as i64, span), Ty::Int, span),
                _ if self.range_of(&r).0 >= 0 && self.range_of(&r).1 < 64 => {
                    binary(op, l, r, Ty::Int, span)
                }
                _ => self.shift_by(op, l, r, 63, "zb_shr_i64", span),
            };
        }
        if let Some(c) = count
            && (0..63).contains(&c)
        {
            return self.checked_int(BinaryOp::Mul, l, int_lit(1 << c, span), span);
        }
        // A positive literal has room for so many places.
        match int_literal_node(&l) {
            Some(v) if v > 0 => {
                let room = (v as i64).leading_zeros() as i64 - 1;
                self.shift_by(op, l, r, room, "zb_shl_i64", span)
            }
            _ => self.raising("zb_shl_i64", vec![l, r], span),
        }
    }

    /// A shift by 0 to `most` places here, by any other count in the
    /// library function `slow`.
    fn shift_by(
        &mut self,
        op: BinaryOp,
        l: Node,
        r: Node,
        most: i64,
        slow: &str,
        span: Span,
    ) -> Node {
        let mut pre = Vec::new();
        let l = self.operand(l, &mut pre);
        let r = self.operand(r, &mut pre);
        let counted = self.range_of(&r);
        let here = binary(op, l.clone(), r.clone(), Ty::Int, span);
        if counted.0 >= 0 && counted.1 <= most as i128 {
            self.hoisted.extend(pre);
            return here;
        }
        let test = |op, a: Node, b: Node| binary(op, a, b, Ty::Bool, span);
        let inside = binary(
            BinaryOp::And,
            test(BinaryOp::Ge, r.clone(), int_lit(0, span)),
            test(BinaryOp::Le, r.clone(), int_lit(most, span)),
            Ty::Bool,
            span,
        );
        self.hoisted.extend(pre);
        let saved = std::mem::take(&mut self.hoisted);
        let other = self.raising(slow, vec![l, r], span);
        let other_pre = std::mem::replace(&mut self.hoisted, saved);
        let mut pre = Vec::new();
        let node = self.conditional_value(
            inside,
            (Vec::new(), here),
            (other_pre, other),
            Ty::Int,
            span,
            &mut pre,
        );
        self.hoisted.extend(pre);
        node
    }

    /// `l // r` or `l % r` on ints, `r` not zero: the quotient of the least
    /// int and -1 is no machine int, and the machine may trap on it.
    pub(crate) fn int_division(&mut self, op: BinaryOp, l: Node, r: Node, span: Span) -> Node {
        let (lr, rr) = (self.range_of(&l), self.range_of(&r));
        if lr.0 > LEAST || rr.0 > -1 || rr.1 < -1 {
            return binary(op, l, r, Ty::Int, span);
        }
        let mut pre = Vec::new();
        let l = self.operand(l, &mut pre);
        let r = self.operand(r, &mut pre);
        let test = |op, a: Node, b: i64| binary(op, a, int_lit(b, span), Ty::Bool, span);
        let node = if op == BinaryOp::FloorRem {
            // By 1 nothing remains either.
            let divisor = node(
                TypedExpression::If(TypedIfExpr {
                    condition: Box::new(test(BinaryOp::Eq, r.clone(), -1)),
                    then_branch: Box::new(int_lit(1, span)),
                    else_branch: Box::new(r),
                }),
                Ty::Int,
                span,
            );
            binary(op, l, divisor, Ty::Int, span)
        } else {
            let worst = binary(
                BinaryOp::And,
                test(BinaryOp::Eq, r.clone(), -1),
                test(BinaryOp::Eq, l.clone(), i64::MIN),
                Ty::Bool,
                span,
            );
            self.overflow_if(worst, span, &mut pre);
            binary(op, l, r, Ty::Int, span)
        };
        self.hoisted.extend(pre);
        node
    }

    /// `a * b % m`, `(a * b + c) % m` and `(a * b - c) % m` on machine ints:
    /// the result is one whatever the product is, which is taken in 128
    /// bits where no word holds it.
    pub(crate) fn product_remainder(
        &mut self,
        b: &py::ExprBinOp,
        span: Span,
    ) -> crate::Result<Option<Val>> {
        fn product(e: &py::Expr) -> Option<&py::ExprBinOp> {
            match e {
                py::Expr::BinOp(p) if p.op == py::Operator::Mult => Some(p),
                _ => None,
            }
        }
        if b.op != py::Operator::Mod {
            return Ok(None);
        }
        // The product, and what is added to it with the product's side.
        let (p, added) = match (&*b.left, product(&b.left)) {
            (_, Some(p)) => (p, None),
            (py::Expr::BinOp(s), _) => match (s.op, product(&s.left), product(&s.right)) {
                (py::Operator::Add, Some(p), _) => (p, Some((BinaryOp::Add, &*s.right, true))),
                (py::Operator::Sub, Some(p), _) => (p, Some((BinaryOp::Sub, &*s.right, true))),
                (py::Operator::Add, _, Some(p)) => (p, Some((BinaryOp::Add, &*s.left, false))),
                _ => return Ok(None),
            },
            _ => return Ok(None),
        };
        let mut parts = vec![&*b.left, &*b.right, &*p.left, &*p.right];
        parts.extend(added.map(|(_, c, _)| c));
        let int = |e: &&py::Expr| matches!(self.ty_of(e), Ty::Int | Ty::Bool);
        if self.may_wrap(p) || !parts.iter().all(int) {
            return Ok(None);
        }
        let held = |this: &mut Self, e: &py::Expr| -> crate::Result<Node> {
            let n = this.expr_as(e, Ty::Int)?;
            Ok(this.held_operand(n))
        };
        let mut c = None;
        if let Some((op, e, false)) = added {
            c = Some((op, held(self, e)?));
        }
        let x = held(self, &p.left)?;
        let y = held(self, &p.right)?;
        if let Some((op, e, true)) = added {
            c = Some((op, held(self, e)?));
        }
        let m = held(self, &b.right)?;
        let m = self.nonzero(m, Ty::Int, "division by zero", span);

        let range = combined(BinaryOp::Mul, self.range_of(&x), self.range_of(&y));
        let mut past =
            (!fits(range)).then(|| Self::overflows(BinaryOp::Mul, x.clone(), y.clone(), span));
        let value = binary(BinaryOp::Mul, x.clone(), y.clone(), Ty::Int, span);
        let mut value = self.held_operand(value);
        if let Some((op, c)) = &c {
            if !fits(combined(*op, within(range), self.range_of(c))) {
                let sum = Self::overflows(*op, value.clone(), c.clone(), span);
                past = Some(match past {
                    Some(past) => binary(BinaryOp::Or, past, sum, Ty::Bool, span),
                    None => sum,
                });
            }
            value = binary(*op, value, c.clone(), Ty::Int, span);
        }
        let ty = Ty::Int;
        let Some(past) = past else {
            let node = self.int_division(BinaryOp::FloorRem, value, m, span);
            return Ok(Some(Val { node, ty }));
        };
        let (minus, c) = match c {
            Some((op, c)) => (i64::from(op == BinaryOp::Sub), c),
            None => (0, int_lit(0, span)),
        };
        let exact = call(
            "zb_mul_add_mod_i64",
            vec![x, y, c, int_lit(minus, span), m.clone()],
            ty,
            span,
        );
        let either = |condition: Node, then: Node, otherwise: Node| {
            node(
                TypedExpression::If(TypedIfExpr {
                    condition: Box::new(condition),
                    then_branch: Box::new(then),
                    else_branch: Box::new(otherwise),
                }),
                ty,
                span,
            )
        };
        let (least, most) = self.range_of(&m);
        let divisor = if least > -1 || most < -1 {
            m
        } else {
            // By 1 nothing remains either, and the machine's may trap.
            let trap = binary(BinaryOp::Eq, m.clone(), int_lit(-1, span), Ty::Bool, span);
            either(trap, int_lit(1, span), m)
        };
        let fast = binary(BinaryOp::FloorRem, value, divisor, ty, span);
        let found = self.held_operand(either(past, exact, fast));
        if least > 0
            && let TypedExpression::Variable(name) = &found.node
        {
            self.ranges.insert(*name, (0, most - 1));
        }
        Ok(Some(Val { node: found, ty }))
    }

    /// [`Self::operand`], held ahead of where it is used.
    fn held_operand(&mut self, n: Node) -> Node {
        let mut pre = Vec::new();
        let n = self.operand(n, &mut pre);
        self.hoisted.extend(pre);
        n
    }

    /// The first number of an `enumerate`, held: one so near the last int
    /// that the count could pass it is refused.
    pub(crate) fn enumerate_start(&mut self, start: Node, span: Span) -> Node {
        let most = 1i64 << 62;
        if self.range_of(&start).1 <= most as i128 {
            return start;
        }
        let mut pre = Vec::new();
        let start = self.operand(start, &mut pre);
        let far = binary(
            BinaryOp::Gt,
            start.clone(),
            int_lit(most, span),
            Ty::Bool,
            span,
        );
        self.overflow_if(far, span, &mut pre);
        self.hoisted.extend(pre);
        start
    }

    /// `n`, which has a magnitude: the least int has none.
    pub(crate) fn magnitude_fits(&mut self, n: Node, span: Span) -> Node {
        if self.range_of(&n).0 > LEAST {
            return n;
        }
        let mut pre = Vec::new();
        let n = self.operand(n, &mut pre);
        let least = int_lit(i64::MIN, span);
        let cond = binary(BinaryOp::Eq, n.clone(), least, Ty::Bool, span);
        self.overflow_if(cond, span, &mut pre);
        self.hoisted.extend(pre);
        n
    }

    /// `-n` of an int.
    pub(crate) fn int_negated(&mut self, n: Node, span: Span) -> Node {
        let minus = |n: Node| {
            node(
                TypedExpression::Unary(TypedUnary {
                    op: UnaryOp::Minus,
                    operand: Box::new(n),
                }),
                Ty::Int,
                span,
            )
        };
        let n = self.magnitude_fits(n, span);
        minus(n)
    }

    /// The whole part of a float, which raises for one no int holds.
    pub(crate) fn int_of_float(&mut self, f: Node, span: Span) -> Node {
        let mut pre = Vec::new();
        let f = self
            .hold(
                Val {
                    node: f,
                    ty: Ty::Float,
                },
                &mut pre,
                span,
            )
            .node;
        self.float_fits(f.clone(), None, span, &mut pre);
        self.hoisted.extend(pre);
        cast(f, Ty::Int, span)
    }

    /// Raises into `out` unless an int holds the whole part of `f`, asked
    /// where `when` says so.
    pub(crate) fn float_fits(
        &mut self,
        f: Node,
        when: Option<Node>,
        span: Span,
        out: &mut Vec<Stmt>,
    ) {
        let bound = |v: f64| {
            node(
                TypedExpression::Literal(TypedLiteral::Float(v)),
                Ty::Float,
                span,
            )
        };
        let test = |op, v: f64| binary(op, f.clone(), bound(v), Ty::Bool, span);
        let inside = binary(
            BinaryOp::And,
            test(BinaryOp::Ge, -9223372036854775808.0),
            test(BinaryOp::Lt, 9223372036854775808.0),
            Ty::Bool,
            span,
        );
        let mut outside = node(
            TypedExpression::Unary(TypedUnary {
                op: UnaryOp::Not,
                operand: Box::new(inside),
            }),
            Ty::Bool,
            span,
        );
        if let Some(when) = when {
            outside = binary(BinaryOp::And, when, outside, Ty::Bool, span);
        }
        self.check_if(outside, "zb_f64_check", vec![f], out);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn settled(source: &str) -> String {
        let mut body: Vec<py::Stmt> = ruff_python_parser::parse_module(source)
            .expect("the source parses")
            .into_syntax()
            .body
            .into_iter()
            .collect();
        settle(&mut body);
        let py::Stmt::Expr(e) = &body[0] else {
            panic!("an expression");
        };
        match &*e.value {
            py::Expr::NumberLiteral(n) => match &n.value {
                py::Number::Int(i) => i.to_string(),
                _ => "a float".into(),
            },
            py::Expr::BinOp(_) => "an operation".into(),
            _ => "another".into(),
        }
    }

    #[test]
    fn a_constant_is_the_int_it_comes_to() {
        for (source, text) in [
            ("2 ** 63 - 1", "9223372036854775807"),
            ("2 ** 64 % 1000007", "919788"),
            ("1 << 70 >> 68", "4"),
            ("-9223372036854775808", "an operation"),
            ("-2 ** 63", "an operation"),
            ("2 ** 62", "an operation"),
            ("2 ** 63", "an operation"),
            ("9223372036854775808", "9223372036854775808"),
            ("10 ** 400", "an operation"),
            ("x + 2 ** 64", "an operation"),
            ("2 ** -1", "an operation"),
            ("-(-(2 ** 126) * 2)", "another"),
        ] {
            assert_eq!(settled(source), text, "{source}");
        }
    }
}
