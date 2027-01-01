//! Int arithmetic that raises where the result does not fit 64 bits, for a
//! language whose ints have no width. A frontend that computes in place
//! calls these on the operands its own test cannot pass.

use crate::build::*;
use zyntax_typed_ast::BinaryOp;

/// The compiler's tests of whether `a op b` on two ints overflows.
pub const ADD_OVERFLOWS: &str = "%add_overflows";
pub const SUB_OVERFLOWS: &str = "%sub_overflows";
pub const MUL_OVERFLOWS: &str = "%mul_overflows";

/// What a result that does not fit does: raise, then leave with a
/// placeholder.
fn too_wide(placeholder: Expr) -> Vec<Stmt> {
    vec![
        expr(call("zb_int_overflow", Vec::new(), unit())),
        ret(placeholder),
    ]
}

/// The checked operations. `message` is what the OverflowError says.
pub(crate) fn declarations(message: &str) -> Vec<Decl> {
    let a = local("a", i64());
    let b = local("b", i64());
    let v = local("v", i64());
    let p = local("p", i64());
    let x = local("x", f64());
    let least = || int(i64::MIN);
    let mut d = vec![define_cold(
        "zb_int_overflow",
        &[],
        unit(),
        vec![fatal("OverflowError", text(message)), ret_void()],
    )];
    for (name, op, test) in [
        ("zb_add_i64", BinaryOp::Add, ADD_OVERFLOWS),
        ("zb_sub_i64", BinaryOp::Sub, SUB_OVERFLOWS),
        ("zb_mul_i64", BinaryOp::Mul, MUL_OVERFLOWS),
    ] {
        d.push(define(
            name,
            &[&a, &b],
            i64(),
            vec![
                when(call(test, vec![a.e(), b.e()], boolean()), too_wide(int(0))),
                ret(bin(op, a.e(), b.e())),
            ],
        ));
    }
    // The smallest int divided by -1, the one quotient that does not fit.
    d.push(define(
        "zb_floordiv_checked",
        &[&a, &b],
        i64(),
        vec![
            when(
                and(eq(b.e(), int(-1)), eq(a.e(), least())),
                too_wide(int(0)),
            ),
            ret(call("zb_floordiv_i64", vec![a.e(), b.e()], i64())),
        ],
    ));
    let negative_count = || {
        when(
            lt(b.e(), int(0)),
            vec![
                fatal("ValueError", text("negative shift count")),
                ret(int(0)),
            ],
        )
    };
    d.push(define(
        "zb_shl_i64",
        &[&a, &b],
        i64(),
        vec![
            negative_count(),
            when(eq(a.e(), int(0)), vec![ret(int(0))]),
            when(gt(b.e(), int(63)), too_wide(int(0))),
            v.decl(shl(a.e(), b.e())),
            when(ne(shr(v.e(), b.e()), a.e()), too_wide(int(0))),
            ret(v.e()),
        ],
    ));
    d.push(define(
        "zb_shr_i64",
        &[&a, &b],
        i64(),
        vec![
            negative_count(),
            ret(shr(a.e(), if_expr(gt(b.e(), int(63)), int(63), b.e()))),
        ],
    ));
    // The whole part of a float.
    d.push(define(
        "zb_f64_to_i64",
        &[&x],
        i64(),
        vec![
            when(
                and(
                    ge(x.e(), float(-9223372036854775808.0)),
                    lt(x.e(), float(9223372036854775808.0)),
                ),
                vec![ret(cast(x.e(), i64()))],
            ),
            when(
                ne(x.e(), x.e()),
                vec![
                    fatal("ValueError", text("cannot convert float NaN to integer")),
                    ret(int(0)),
                ],
            ),
            when(eq(sub(x.e(), x.e()), float(0.0)), too_wide(int(0))),
            fatal(
                "OverflowError",
                text("cannot convert float infinity to integer"),
            ),
            ret(int(0)),
        ],
    ));
    // The int a text spells. The parser gives 0 for one it cannot hold,
    // which the float of the same digits tells from a zero.
    let s = local("s", string());
    d.push(define(
        "zb_str_to_i64",
        &[&s],
        i64(),
        vec![
            v.decl(call("zb_str_parse_int", vec![s.e()], i64())),
            when(
                eq(v.e(), int(0)),
                vec![
                    x.decl(call("zb_str_parse_float", vec![s.e()], f64())),
                    when(
                        or(ge(x.e(), float(1.0)), le(x.e(), float(-1.0))),
                        too_wide(int(0)),
                    ),
                ],
            ),
            ret(v.e()),
        ],
    ));
    // What a test in place asks about a float no int holds. Cold, so the
    // asking weighs nothing where the conversion is inlined.
    d.push(define_cold(
        "zb_f64_check",
        &[&x],
        i64(),
        vec![ret(call("zb_f64_to_i64", vec![x.e()], i64()))],
    ));
    // `(a * b) % m` of two factors already reduced by a positive `m`, by
    // doubling where the product does not fit.
    let m = local("m", i64());
    let gap = local("gap", i64());
    d.push(define(
        "zb_mul_mod_i64",
        &[&a, &b, &m],
        i64(),
        vec![
            when(
                not(call(MUL_OVERFLOWS, vec![a.e(), b.e()], boolean())),
                vec![ret(rem(mul(a.e(), b.e()), m.e()))],
            ),
            p.decl(int(0)),
            while_(
                gt(b.e(), int(0)),
                vec![
                    gap.decl(sub(m.e(), a.e())),
                    when(
                        eq(bitand(b.e(), int(1)), int(1)),
                        vec![p.set(if_expr(
                            ge(p.e(), gap.e()),
                            sub(p.e(), gap.e()),
                            add(p.e(), a.e()),
                        ))],
                    ),
                    a.set(if_expr(
                        ge(a.e(), gap.e()),
                        sub(a.e(), gap.e()),
                        add(a.e(), a.e()),
                    )),
                    b.set(shr(b.e(), int(1))),
                ],
            ),
            ret(p.e()),
        ],
    ));
    // Raises where a loop that counts from `start` by `step` while it is
    // short of `stop` would step past the last int. Asked when `stop + step`
    // does not fit. A range down is the range up of the complements. In the
    // top `step` ints there is one value the counter can take: past it the
    // count wraps, if it lies before the stop. A loop that needs 2^40
    // rounds to get there is left alone: it ends by a break.
    let (start, stop, step) = (
        local("start", i64()),
        local("stop", i64()),
        local("step", i64()),
    );
    let top = local("top", i64());
    let rest = local("rest", i64());
    let last = local("last", i64());
    let all = || int(-1);
    let half_rounds = |v: Expr| div(div(v, step.e()), int(2));
    d.push(define_cold(
        "zb_range_check",
        &[&start, &stop, &step],
        i64(),
        vec![
            when(eq(step.e(), least()), too_wide(int(0))),
            when(
                lt(step.e(), int(0)),
                vec![
                    start.set(bin(BinaryOp::BitXor, start.e(), all())),
                    stop.set(bin(BinaryOp::BitXor, stop.e(), all())),
                    step.set(sub(int(0), step.e())),
                ],
            ),
            top.decl(add(sub(int(i64::MAX), step.e()), int(1))),
            rest.decl(sub(rem(start.e(), step.e()), rem(top.e(), step.e()))),
            while_(
                lt(rest.e(), int(0)),
                vec![rest.set(add(rest.e(), step.e()))],
            ),
            when(
                ge(rest.e(), step.e()),
                vec![rest.set(sub(rest.e(), step.e()))],
            ),
            last.decl(add(top.e(), rest.e())),
            when(
                and(
                    and(lt(start.e(), stop.e()), lt(last.e(), stop.e())),
                    lt(
                        sub(half_rounds(last.e()), half_rounds(start.e())),
                        int(1 << 39),
                    ),
                ),
                too_wide(int(0)),
            ),
            ret(int(0)),
        ],
    ));
    d
}
