//! Ints past 64 bits, as dynamic values of the [`BIG`] category, for a
//! language whose ints have no width. A box of this category is never an
//! int a word holds, so the code for machine ints stays as it is, and what
//! it does with an unknown category comes here. The limbs are the host's.

use crate::build::*;
use crate::bytes::BYTES;
use crate::dynamic::{BOOL, CUSTOM, FLOAT, INT, STR, UINT, category};
use zyntax_typed_ast::BinaryOp;

/// The box category of an int past 64 bits; see `dynamic`.
pub(crate) const BIG: i64 = 7;

/// The codes of the operations the host computes; see `zb_any_arith`.
pub(crate) const ADD: i64 = 0;
pub(crate) const SUB: i64 = 1;
pub(crate) const MUL: i64 = 2;
pub(crate) const FLOORDIV: i64 = 4;
pub(crate) const MOD: i64 = 5;
pub(crate) const POW: i64 = 6;
pub(crate) const SHL: i64 = 10;

const INDEX_SIZED: &str = "cannot fit 'int' into an index-sized integer";

pub(crate) fn is_big(x: Expr) -> Expr {
    eq(category(x), int(BIG))
}

/// `a op b` of two machine ints whose result no word holds.
pub(crate) fn of_words(code: i64, a: Expr, b: Expr) -> Expr {
    call("zb_wide_words", vec![int(code), a, b], any())
}

/// Whether the magnitude of a machine int is past those floats have all of.
pub(crate) fn past_f64(x: Expr) -> Expr {
    let most = 1 << 53;
    or(gt(x.clone(), int(most)), lt(x, int(-most)))
}

/// The whole part of a float, which may be no machine int.
pub(crate) fn of_f64(x: Expr) -> Expr {
    call("zb_wide_of_f64", vec![x], any())
}

/// An int in a dynamic value where one of any size is not taken.
pub(crate) fn not_index_sized(kind: &str) -> Stmt {
    fatal(kind, text(INDEX_SIZED))
}

pub(crate) fn declarations() -> Vec<Decl> {
    let x = local("x", any());
    let a = local("a", any());
    let b = local("b", any());
    let m = local("m", any());
    let ca = local("ca", i64());
    let cb = local("cb", i64());
    let code = local("code", i64());
    let f = local("f", f64());
    let out = local("out", any());
    let mut d = Vec::new();

    for (name, params, ret, symbol) in [
        (
            "zb_wide_arith_raw",
            vec![("code", i64()), ("a", any()), ("b", any())],
            any(),
            "arith",
        ),
        // The quotient; the remainder goes to the slot at `rest`.
        (
            "zb_wide_divmod_raw",
            vec![("a", any()), ("b", any()), ("rest", i64())],
            any(),
            "divmod",
        ),
        (
            "zb_wide_words_raw",
            vec![("code", i64()), ("a", i64()), ("b", i64())],
            any(),
            "arith_words",
        ),
        (
            "zb_wide_of_halves",
            vec![("high", i64()), ("low", i64())],
            any(),
            "of_halves",
        ),
        (
            "zb_wide_cmp",
            vec![("a", any()), ("b", any())],
            i64(),
            "cmp",
        ),
        (
            "zb_wide_cmp_f64",
            vec![("a", any()), ("f", f64())],
            i64(),
            "cmp_f64",
        ),
        ("zb_wide_f64_raw", vec![("a", any())], f64(), "f64"),
        (
            "zb_wide_truediv",
            vec![("a", any()), ("b", any())],
            f64(),
            "truediv",
        ),
        ("zb_wide_of_f64_raw", vec![("x", f64())], any(), "of_f64"),
        ("zb_wide_hash", vec![("a", any())], i64(), "hash"),
        (
            "zb_wide_digits",
            vec![("a", any()), ("radix", i64())],
            string(),
            "digits",
        ),
        ("zb_wide_str", vec![("a", any())], string(), "str"),
        (
            "zb_wide_parse",
            vec![("s", string()), ("radix", i64())],
            any(),
            "parse",
        ),
        (
            "zb_wide_bits",
            vec![("a", any()), ("set", i64())],
            i64(),
            "bits",
        ),
        (
            "zb_wide_powmod_raw",
            vec![("a", any()), ("n", any()), ("m", any())],
            any(),
            "powmod",
        ),
        ("zb_wide_isqrt_raw", vec![("a", any())], any(), "isqrt"),
        (
            "zb_mul_add_mod_i64",
            vec![
                ("a", i64()),
                ("b", i64()),
                ("c", i64()),
                ("minus", i64()),
                ("m", i64()),
            ],
            i64(),
            "mulmod",
        ),
        (
            "zb_wide_gcd_raw",
            vec![("a", any()), ("b", any())],
            any(),
            "gcd",
        ),
        (
            "zb_wide_round",
            vec![("a", any()), ("places", i64())],
            any(),
            "round",
        ),
        (
            "zb_wide_bytes",
            vec![
                ("a", any()),
                ("length", i64()),
                ("big", i64()),
                ("signed", i64()),
            ],
            string(),
            "bytes",
        ),
        (
            "zb_wide_of_bytes",
            vec![("b", string()), ("big", i64()), ("signed", i64())],
            any(),
            "of_bytes",
        ),
    ] {
        d.push(extern_fn(
            name,
            &params,
            ret,
            Some(&format!("$Host$big_int_{symbol}")),
        ));
    }

    // An int too long to hold has no box.
    let made = |value: Expr| {
        vec![
            out.decl(value),
            when(
                eq(out.e(), null(any())),
                vec![fatal("OverflowError", text("too many digits in integer"))],
            ),
            ret(out.e()),
        ]
    };
    let (i, j) = (local("a", i64()), local("b", i64()));
    d.push(define_cold(
        "zb_wide_words",
        &[&code, &i, &j],
        any(),
        made(call(
            "zb_wide_words_raw",
            vec![code.e(), i.e(), j.e()],
            any(),
        )),
    ));
    d.push(define_cold(
        "zb_wide_of_f64",
        &[&f],
        any(),
        vec![
            when(
                eq(sub(f.e(), f.e()), float(0.0)),
                vec![ret(call("zb_wide_of_f64_raw", vec![f.e()], any()))],
            ),
            // No int: the error is the one of a machine int.
            ret(call(
                "zb_box_i64",
                vec![call("zb_f64_to_i64", vec![f.e()], i64())],
                any(),
            )),
        ],
    ));
    d.push(define_cold(
        "zb_wide_f64",
        &[&a],
        f64(),
        vec![
            f.decl(call("zb_wide_f64_raw", vec![a.e()], f64())),
            when(
                ne(sub(f.e(), f.e()), float(0.0)),
                vec![fatal(
                    "OverflowError",
                    text("int too large to convert to float"),
                )],
            ),
            ret(f.e()),
        ],
    ));
    // Whether the category is one of an int of either size or a bool.
    let integral = |c: &Local| {
        or(
            eq(c.e(), int(BIG)),
            and(ge(c.e(), int(BOOL)), le(c.e(), int(UINT))),
        )
    };
    let zero = |v: &Local| {
        and(
            not(is_big(v.e())),
            eq(call("zb_num_int", vec![v.e()], i64()), int(0)),
        )
    };
    let negative = |v: &Local| {
        lt(
            call(
                "zb_wide_cmp",
                vec![v.e(), call("zb_box_i64", vec![int(0)], any())],
                i64(),
            ),
            int(0),
        )
    };
    let is_code = |c: i64| eq(code.e(), int(c));
    let to_f64 = |v: &Local| call("zb_wide_f64", vec![v.e()], f64());
    // `a op b` of two ints of any size, in boxes.
    d.push(define_cold("zb_wide_arith", &[&code, &a, &b], any(), {
        let mut body = vec![
            when(
                and(and(ge(code.e(), int(3)), le(code.e(), int(5))), zero(&b)),
                vec![
                    fatal("ZeroDivisionError", text("division by zero")),
                    ret(null(any())),
                ],
            ),
            when(
                is_code(3),
                vec![
                    f.decl(call("zb_wide_truediv", vec![a.e(), b.e()], f64())),
                    when(
                        ne(sub(f.e(), f.e()), float(0.0)),
                        vec![fatal(
                            "OverflowError",
                            text("integer division result too large for a float"),
                        )],
                    ),
                    ret(call("zb_box_f64", vec![f.e()], any())),
                ],
            ),
            when(
                and(ge(code.e(), int(SHL)), negative(&b)),
                vec![
                    fatal("ValueError", text("negative shift count")),
                    ret(null(any())),
                ],
            ),
            when(
                and(is_code(POW), negative(&b)),
                vec![
                    when(
                        zero(&a),
                        vec![
                            fatal("ZeroDivisionError", text("zero to a negative power")),
                            ret(null(any())),
                        ],
                    ),
                    ret(call(
                        "zb_box_f64",
                        vec![call("pow", vec![to_f64(&a), to_f64(&b)], f64())],
                        any(),
                    )),
                ],
            ),
        ];
        body.extend(made(call(
            "zb_wide_arith_raw",
            vec![code.e(), a.e(), b.e()],
            any(),
        )));
        body
    }));
    // Arithmetic with an int past 64 bits on a side. Whether anything was
    // computed: an operand that is no number has the other rules.
    let is_sequence = |c: &Local| {
        or(
            or(eq(c.e(), int(STR)), eq(c.e(), int(BYTES))),
            eq(c.e(), int(CUSTOM)),
        )
    };
    d.push(define_cold(
        "zb_wide_takes",
        &[&a, &b],
        boolean(),
        vec![
            ca.decl(category(a.e())),
            cb.decl(category(b.e())),
            ret(and(
                or(eq(ca.e(), int(BIG)), eq(cb.e(), int(BIG))),
                and(
                    or(integral(&ca), eq(ca.e(), int(FLOAT))),
                    or(integral(&cb), eq(cb.e(), int(FLOAT))),
                ),
            )),
        ],
    ));
    d.push(define_cold(
        "zb_wide_numbers",
        &[&code, &a, &b],
        any(),
        vec![
            when(
                or(
                    eq(category(a.e()), int(FLOAT)),
                    eq(category(b.e()), int(FLOAT)),
                ),
                vec![ret(call(
                    "zb_arith_f64",
                    vec![
                        code.e(),
                        call("zb_any_as_f64", vec![a.e()], f64()),
                        call("zb_any_as_f64", vec![b.e()], f64()),
                    ],
                    any(),
                ))],
            ),
            ret(call("zb_wide_arith", vec![code.e(), a.e(), b.e()], any())),
        ],
    ));
    // A sequence repeated by an int past 64 bits; whether it was one. An
    // instance has operators of its own.
    d.push(define_cold(
        "zb_wide_repeats",
        &[&a, &b],
        boolean(),
        vec![
            ca.decl(category(a.e())),
            cb.decl(category(b.e())),
            ret(or(
                and(
                    and(eq(ca.e(), int(BIG)), is_sequence(&cb)),
                    not(call("zb_any_is_instance", vec![b.e()], boolean())),
                ),
                and(
                    and(eq(cb.e(), int(BIG)), is_sequence(&ca)),
                    not(call("zb_any_is_instance", vec![a.e()], boolean())),
                ),
            )),
        ],
    ));
    // The order of two numbers, at least one an int past 64 bits: -1, 0, 1,
    // or 2 beside a NaN.
    let order = local("order", i64());
    let payload = |v: &Local| call("zb_box_get_f64", vec![v.e()], f64());
    d.push(define_cold(
        "zb_wide_order",
        &[&a, &b],
        i64(),
        vec![
            when(
                eq(category(b.e()), int(FLOAT)),
                vec![ret(call(
                    "zb_wide_cmp_f64",
                    vec![a.e(), payload(&b)],
                    i64(),
                ))],
            ),
            when(
                eq(category(a.e()), int(FLOAT)),
                vec![
                    order.decl(call("zb_wide_cmp_f64", vec![b.e(), payload(&a)], i64())),
                    ret(if_expr(
                        eq(order.e(), int(2)),
                        int(2),
                        bin(BinaryOp::Sub, int(0), order.e()),
                    )),
                ],
            ),
            ret(call("zb_wide_cmp", vec![a.e(), b.e()], i64())),
        ],
    ));
    // The hash a table uses: that of an equal float, where there is one.
    d.push(define_cold(
        "zb_wide_key_hash",
        &[&a],
        i64(),
        vec![
            f.decl(call("zb_wide_f64_raw", vec![a.e()], f64())),
            when(
                eq(call("zb_wide_cmp_f64", vec![a.e(), f.e()], i64()), int(0)),
                vec![ret(call("zb_hash_of_f64", vec![f.e()], i64()))],
            ),
            ret(call("zb_wide_hash", vec![a.e()], i64())),
        ],
    ));
    // A power of two machine ints, the second not negative.
    let (result, base, exp) = (
        local("result", i64()),
        local("base", i64()),
        local("exp", i64()),
    );
    let past = || vec![ret(of_words(POW, i.e(), j.e()))];
    let product = |into: &Local, by: &Local| {
        vec![
            when(
                call(
                    crate::overflow::MUL_OVERFLOWS,
                    vec![into.e(), by.e()],
                    boolean(),
                ),
                past(),
            ),
            into.set(mul(into.e(), by.e())),
        ]
    };
    d.push(define(
        "zb_wide_pow",
        &[&i, &j],
        any(),
        vec![
            result.decl(int(1)),
            base.decl(i.e()),
            exp.decl(j.e()),
            while_(
                gt(exp.e(), int(0)),
                vec![
                    when(eq(bitand(exp.e(), int(1)), int(1)), product(&result, &base)),
                    exp.set(shr(exp.e(), int(1))),
                    when(gt(exp.e(), int(0)), product(&base, &base)),
                ],
            ),
            ret(call("zb_box_i64", vec![result.e()], any())),
        ],
    ));
    // `int(x)` as an int of any size.
    let s = local("s", string());
    let of_text = |spelled: Expr| {
        vec![
            s.decl(call("zb_str_undivided", vec![spelled], string())),
            when(
                lt(call("zb_str_len", vec![s.e()], i64()), int(19)),
                vec![ret(call(
                    "zb_box_i64",
                    vec![call("zb_any_int", vec![x.e()], i64())],
                    any(),
                ))],
            ),
            out.decl(call("zb_wide_parse", vec![s.e(), int(10)], any())),
            when(ne(out.e(), null(any())), vec![ret(out.e())]),
        ]
    };
    let cat = local("cat", i64());
    d.push(define(
        "zb_wide_int",
        &[&x],
        any(),
        vec![
            cat.decl(category(x.e())),
            when(
                or(eq(cat.e(), int(INT)), eq(cat.e(), int(BIG))),
                vec![ret(x.e())],
            ),
            when(
                eq(cat.e(), int(FLOAT)),
                vec![ret(of_f64(call("zb_box_get_f64", vec![x.e()], f64())))],
            ),
            when(
                or(eq(cat.e(), int(STR)), eq(cat.e(), int(BYTES))),
                of_text(call("zb_box_get_str", vec![x.e()], string())),
            ),
            when(
                call("zb_any_is_instance", vec![x.e()], boolean()),
                vec![ret(call(
                    "zb_hook_instance_unary",
                    vec![int(3), x.e()],
                    any(),
                ))],
            ),
            ret(call(
                "zb_box_i64",
                vec![call("zb_any_int", vec![x.e()], i64())],
                any(),
            )),
        ],
    ));
    // The functions of whole numbers, which take nothing else.
    let whole = |v: &Local| {
        vec![
            ca.set(category(v.e())),
            when(
                not(integral(&ca)),
                vec![
                    // Raises unless an instance stands for an int.
                    v.set(call(
                        "zb_box_i64",
                        vec![if_expr(
                            call("zb_any_is_instance", vec![v.e()], boolean()),
                            call("zb_any_index", vec![v.e(), v.e()], i64()),
                            call("zb_any_as_i64", vec![v.e()], i64()),
                        )],
                        any(),
                    )),
                ],
            ),
        ]
    };
    // `math.floor`, `ceil` and `trunc`: an int is its own.
    let real = call("zb_any_real", vec![x.e()], f64());
    let down = |v: Expr| call("floor", vec![v], f64());
    for (name, rounded) in [
        ("zb_wide_floor", down(real.clone())),
        (
            "zb_wide_ceil",
            sub(float(0.0), down(sub(float(0.0), real.clone()))),
        ),
        ("zb_wide_trunc", real.clone()),
    ] {
        d.push(define(
            name,
            &[&x],
            any(),
            vec![
                ca.decl(category(x.e())),
                when(and(integral(&ca), ne(ca.e(), int(BOOL))), vec![ret(x.e())]),
                ret(of_f64(rounded)),
            ],
        ));
    }
    d.push(define("zb_wide_gcd", &[&a, &b], any(), {
        let mut body = vec![ca.decl(int(0))];
        for v in [&a, &b] {
            body.extend(whole(v));
        }
        body.push(ret(call("zb_wide_gcd_raw", vec![a.e(), b.e()], any())));
        body
    }));
    // Words are multiplied as long as the product is one.
    let (acc, part, n) = (local("acc", any()), local("part", i64()), local("n", i64()));
    let boxed_part = || call("zb_box_i64", vec![part.e()], any());
    let joined = || {
        call(
            "zb_wide_arith_raw",
            vec![int(MUL), acc.e(), boxed_part()],
            any(),
        )
    };
    d.push(define("zb_wide_factorial", &[&n], any(), {
        let mut body = vec![
            when(
                lt(n.e(), int(0)),
                vec![fatal(
                    "ValueError",
                    text("factorial() not defined for negative values"),
                )],
            ),
            acc.decl(call("zb_box_i64", vec![int(1)], any())),
            part.decl(int(1)),
        ];
        body.extend(for_range(
            &i,
            int(2),
            add(n.e(), int(1)),
            vec![if_(
                call(
                    crate::overflow::MUL_OVERFLOWS,
                    vec![part.e(), i.e()],
                    boolean(),
                ),
                vec![acc.set(joined()), part.set(i.e())],
                vec![part.set(mul(part.e(), i.e()))],
            )],
        ));
        body.extend(made(joined()));
        body
    }));
    // An int of any size, or the TypeError of anything else.
    d.push(define("zb_wide_whole", &[&x], any(), {
        let mut body = vec![ca.decl(int(0))];
        body.extend(whole(&x));
        body.push(ret(x.e()));
        body
    }));
    d.push(define("zb_wide_powmod", &[&a, &b, &m], any(), {
        let mut body = vec![ca.decl(int(0))];
        for v in [&a, &b, &m] {
            body.extend(whole(v));
        }
        body.extend([
            when(
                zero(&m),
                vec![
                    fatal("ValueError", text("pow() 3rd argument cannot be 0")),
                    ret(null(any())),
                ],
            ),
            when(
                negative(&b),
                vec![
                    a.set(call("zb_wide_inverse", vec![a.e(), m.e()], any())),
                    b.set(call(
                        "zb_wide_arith_raw",
                        vec![int(SUB), call("zb_box_i64", vec![int(0)], any()), b.e()],
                        any(),
                    )),
                ],
            ),
            ret(call("zb_wide_powmod_raw", vec![a.e(), b.e(), m.e()], any())),
        ]);
        body
    }));
    // `a` to the power -1 modulo `m`, by Euclid's division.
    let (r0, r1, s0, s1, q, t) = (
        local("r0", any()),
        local("r1", any()),
        local("s0", any()),
        local("s1", any()),
        local("q", any()),
        local("t", any()),
    );
    let raw = |code: i64, l: Expr, r: Expr| call("zb_wide_arith_raw", vec![int(code), l, r], any());
    let boxed = |v: i64| call("zb_box_i64", vec![int(v)], any());
    let step = |from: &Local, to: &Local| {
        vec![
            t.set(raw(SUB, from.e(), raw(MUL, q.e(), to.e()))),
            from.set(to.e()),
            to.set(t.e()),
        ]
    };
    d.push(define_cold("zb_wide_inverse", &[&a, &m], any(), {
        let mut round = vec![q.set(raw(FLOORDIV, r0.e(), r1.e()))];
        round.extend(step(&r0, &r1));
        round.extend(step(&s0, &s1));
        vec![
            // Modulo the size of `m`, so that what is left at the end is
            // the common divisor itself.
            r0.decl(m.e()),
            when(negative(&m), vec![r0.set(raw(SUB, boxed(0), m.e()))]),
            r1.decl(raw(MOD, a.e(), r0.e())),
            s0.decl(boxed(0)),
            s1.decl(boxed(1)),
            q.decl(null(any())),
            t.decl(null(any())),
            while_(not(zero(&r1)), round),
            when(
                ne(call("zb_wide_cmp", vec![r0.e(), boxed(1)], i64()), int(0)),
                vec![fatal(
                    "ValueError",
                    text("base is not invertible for the given modulus"),
                )],
            ),
            ret(s0.e()),
        ]
    }));
    d.push(define("zb_wide_isqrt", &[&a], any(), {
        let mut body = vec![ca.decl(int(0))];
        body.extend(whole(&a));
        body.extend([
            when(
                negative(&a),
                vec![
                    fatal("ValueError", text("isqrt() argument must be nonnegative")),
                    ret(null(any())),
                ],
            ),
            ret(call("zb_wide_isqrt_raw", vec![a.e()], any())),
        ]);
        body
    }));
    d
}
