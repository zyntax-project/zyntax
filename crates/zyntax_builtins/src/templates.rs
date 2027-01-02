//! Formats known only when the program runs: a spec of the format
//! mini-language read into its fields, and a `%` format with its values.
//! A literal one is read once by the frontend and reaches neither.

use crate::build::*;
use crate::{TUPLE_TAG, list_of};
use zyntax_typed_ast::TypeId;

const NOT_ENOUGH: &str = "not enough arguments for format string";

fn byte(s: &Local, i: &Local) -> Expr {
    if_expr(
        lt(i.e(), call("zb_str_len", vec![s.e()], i64())),
        call("zb_str_byte_at", vec![s.e(), i.e()], i64()),
        int(-1),
    )
}
fn slice(s: &Local, a: Expr, b: Expr) -> Expr {
    call("zb_str_bytes", vec![s.e(), a, b], string())
}
fn is(c: &Local, ch: char) -> Expr {
    eq(c.e(), int(ch as i64))
}
fn is_any(c: &Local, of: &str) -> Expr {
    of.chars()
        .map(|ch| is(c, ch))
        .reduce(or)
        .expect("at least one character")
}
fn category(x: Expr) -> Expr {
    call("zb_any_category", vec![x], i64())
}
fn is_kind(x: Expr, tag: i64) -> Expr {
    eq(call("zb_any_kind", vec![x], i64()), int(tag >> 8))
}
fn box_str(s: Expr) -> Expr {
    call("zb_box_str", vec![s], any())
}

/// The digits at `i` read into `into`, which stays as it is without any.
fn number(s: &Local, i: &Local, c: &Local, into: &Local) -> Vec<Stmt> {
    let digit = || and(ge(c.e(), int('0' as i64)), le(c.e(), int('9' as i64)));
    vec![
        c.set(byte(s, i)),
        when(digit(), vec![into.set(int(0))]),
        while_(
            digit(),
            vec![
                into.set(add(mul(into.e(), int(10)), sub(c.e(), int('0' as i64)))),
                i.add_assign(int(1)),
                c.set(byte(s, i)),
            ],
        ),
    ]
}

pub(crate) fn declarations(list_type: TypeId) -> Vec<Decl> {
    vec![by_spec(), percent(list_type)]
}

/// `zb_any_fmt_spec(x, spec)`: `x` formatted as `spec` asks.
fn by_spec() -> Decl {
    let x = local("x", any());
    let spec = local("spec", string());
    let i = local("i", i64());
    let c = local("c", i64());
    let first = local("first", i64());
    let fill = local("fill", string());
    let align = local("align", i64());
    let sign = local("sign", i64());
    let alt = local("alt", boolean());
    let zero = local("zero", boolean());
    let width = local("width", i64());
    let grouping = local("grouping", i64());
    let precision = local("precision", i64());
    let ty = local("ty", i64());
    let align_of = || {
        if_expr(
            is(&c, '<'),
            int(1),
            if_expr(
                is(&c, '>'),
                int(2),
                if_expr(is(&c, '^'), int(3), if_expr(is(&c, '='), int(4), int(0))),
            ),
        )
    };
    // One letter left is a presentation type there is not.
    let invalid = || {
        let left = || slice(&spec, i.e(), call("zb_str_len", vec![spec.e()], i64()));
        let one = eq(call("zb_str_chars_len", vec![left()], i64()), int(1));
        let message = [
            if_expr(
                one.clone(),
                text("Unknown format code '"),
                text("Invalid format specifier '"),
            ),
            if_expr(one, left(), spec.e()),
            text("' for object of type '"),
            call("zb_any_type", vec![x.e()], string()),
            text("'"),
        ]
        .into_iter()
        .reduce(add)
        .expect("the parts");
        vec![
            expr(call("zb_fatal", vec![text("ValueError"), message], unit())),
            ret(text("")),
        ]
    };
    // One character taken, and what it sets.
    let take = |cond: Expr, then: Vec<Stmt>| {
        let mut body = then;
        body.push(i.add_assign(int(1)));
        body.push(c.set(byte(&spec, &i)));
        when(cond, body)
    };
    let mut body = vec![
        when(
            eq(call("zb_str_len", vec![spec.e()], i64()), int(0)),
            vec![ret(call("zb_any_str", vec![x.e()], string()))],
        ),
        fill.decl(text(" ")),
        align.decl(int(0)),
        sign.decl(int(0)),
        alt.decl(bool(false)),
        zero.decl(bool(false)),
        width.decl(int(-1)),
        grouping.decl(int(0)),
        precision.decl(int(-1)),
        ty.decl(int(0)),
        // A character before the alignment fills.
        i.decl(call("zb_str_next_byte", vec![spec.e(), int(0)], i64())),
        first.decl(i.e()),
        c.decl(byte(&spec, &i)),
        align.set(align_of()),
        if_(
            ne(align.e(), int(0)),
            vec![
                fill.set(slice(&spec, int(0), first.e())),
                i.add_assign(int(1)),
            ],
            vec![
                i.set(int(0)),
                c.set(byte(&spec, &i)),
                align.set(align_of()),
                when(ne(align.e(), int(0)), vec![i.set(int(1))]),
            ],
        ),
        c.set(byte(&spec, &i)),
        if_(
            is(&c, '+'),
            vec![sign.set(int(1)), i.add_assign(int(1))],
            vec![if_(
                is(&c, ' '),
                vec![sign.set(int(2)), i.add_assign(int(1))],
                vec![when(is(&c, '-'), vec![i.add_assign(int(1))])],
            )],
        ),
        c.set(byte(&spec, &i)),
        take(is(&c, 'z'), vec![]),
        take(is(&c, '#'), vec![alt.set(bool(true))]),
        take(is(&c, '0'), vec![zero.set(bool(true))]),
    ];
    body.extend(number(&spec, &i, &c, &width));
    body.extend([
        if_(
            is(&c, ','),
            vec![grouping.set(int(1)), i.add_assign(int(1))],
            vec![when(
                is(&c, '_'),
                vec![grouping.set(int(2)), i.add_assign(int(1))],
            )],
        ),
        c.set(byte(&spec, &i)),
        when(is(&c, '.'), {
            let mut read = vec![i.add_assign(int(1))];
            read.extend(number(&spec, &i, &c, &precision));
            read.push(when(
                lt(precision.e(), int(0)),
                vec![
                    expr(call(
                        "zb_fatal",
                        vec![
                            text("ValueError"),
                            text("Format specifier missing precision"),
                        ],
                        unit(),
                    )),
                    ret(text("")),
                ],
            ));
            read
        }),
        take(is_any(&c, "bcdeEfFgGnosxX%"), vec![ty.set(c.e())]),
        when(
            lt(i.e(), call("zb_str_len", vec![spec.e()], i64())),
            invalid(),
        ),
        ret(call(
            "zb_any_fmt",
            vec![
                x.e(),
                fill.e(),
                align.e(),
                sign.e(),
                alt.e(),
                zero.e(),
                width.e(),
                grouping.e(),
                precision.e(),
                ty.e(),
            ],
            string(),
        )),
    ]);
    define("zb_any_fmt_spec", &[&x, &spec], string(), body)
}

/// `zb_str_percent(format, values)`: each conversion takes the next of
/// the values, a tuple or a value alone, or the one under its key.
fn percent(list_type: TypeId) -> Decl {
    let anys = list_of(list_type, any());
    let fmt = local("format", string());
    let values = local("values", any());
    let items = local("items", anys.clone());
    let out = local("out", string());
    let n = local("n", i64());
    let i = local("i", i64());
    let from = local("from", i64());
    let at = local("at", i64());
    let keyed = local("keyed", boolean());
    let c = local("c", i64());
    let arg = local("arg", any());
    let piece = local("piece", string());
    let left = local("left", boolean());
    let zero = local("zero", boolean());
    let plus = local("plus", boolean());
    let space = local("space", boolean());
    let alt = local("alt", boolean());
    let width = local("width", i64());
    let precision = local("precision", i64());
    let held = local("held", boolean());
    let fail = |kind: &str, message: Expr| {
        vec![
            expr(call("zb_fatal", vec![text(kind), message], unit())),
            ret(text("")),
        ]
    };
    let next = || {
        vec![
            when(
                ge(at.e(), mcall(items.e(), "len", vec![], i64())),
                fail("TypeError", text(NOT_ENOUGH)),
            ),
            arg.set(idx(items.e(), at.e(), any())),
            at.add_assign(int(1)),
        ]
    };
    // A number written out, or `*` for the next value.
    let star_or_number = |into: &Local| {
        let mut star = next();
        star.push(into.set(call("zb_any_as_i64", vec![arg.e()], i64())));
        star.push(i.add_assign(int(1)));
        vec![
            c.set(byte(&fmt, &i)),
            if_(is(&c, '*'), star, number(&fmt, &i, &c, into)),
        ]
    };
    let flag = |ch: char, of: &Local| when(is(&c, ch), vec![of.set(bool(true))]);
    let shown = |name: &str| call(name, vec![arg.e()], string());
    let align = || if_expr(left.e(), int(1), if_expr(zero.e(), int(4), int(2)));
    let fill = || if_expr(and(zero.e(), not(left.e())), text("0"), text(" "));
    let as_number = |value: Expr, alt: Expr| {
        piece.set(call(
            "zb_any_fmt",
            vec![
                value,
                fill(),
                align(),
                if_expr(plus.e(), int(1), if_expr(space.e(), int(2), int(0))),
                alt,
                zero.e(),
                width.e(),
                int(0),
                precision.e(),
                if_expr(or(is(&c, 'i'), is(&c, 'u')), int('d' as i64), c.e()),
            ],
            string(),
        ))
    };
    let as_text = || {
        piece.set(call(
            "zb_fmt_str",
            vec![
                piece.e(),
                text(" "),
                if_expr(left.e(), int(1), int(2)),
                width.e(),
                precision.e(),
            ],
            string(),
        ))
    };
    let whole = |name: &str| {
        call(
            "zb_box_i64",
            vec![call("zb_any_pct_integer", vec![arg.e(), text(name)], i64())],
            any(),
        )
    };
    let mut key = vec![
        i.add_assign(int(1)),
        from.set(i.e()),
        c.set(byte(&fmt, &i)),
        while_(
            and(not(is(&c, ')')), ge(c.e(), int(0))),
            vec![i.add_assign(int(1)), c.set(byte(&fmt, &i))],
        ),
        when(
            or(
                ne(category(values.e()), int(crate::dynamic::CUSTOM)),
                is_kind(values.e(), TUPLE_TAG),
            ),
            fail("TypeError", text("format requires a mapping")),
        ),
        when(
            lt(c.e(), int(0)),
            fail("ValueError", text("incomplete format key")),
        ),
    ];
    key.extend([
        arg.set(call(
            "zb_any_getitem",
            vec![values.e(), box_str(slice(&fmt, from.e(), i.e()))],
            any(),
        )),
        keyed.set(bool(true)),
        held.set(bool(true)),
        i.add_assign(int(1)),
    ]);
    let mut conversion = vec![
        held.decl(bool(false)),
        left.decl(bool(false)),
        zero.decl(bool(false)),
        plus.decl(bool(false)),
        space.decl(bool(false)),
        alt.decl(bool(false)),
        width.decl(int(-1)),
        precision.decl(int(-1)),
        c.set(byte(&fmt, &i)),
        when(is(&c, '('), key),
        c.set(byte(&fmt, &i)),
        while_(
            is_any(&c, "-0+ #"),
            vec![
                flag('-', &left),
                flag('0', &zero),
                flag('+', &plus),
                flag(' ', &space),
                flag('#', &alt),
                i.add_assign(int(1)),
                c.set(byte(&fmt, &i)),
            ],
        ),
    ];
    conversion.extend(star_or_number(&width));
    conversion.extend([
        // A negative width from the values aligns to the left.
        when(
            lt(width.e(), int(-1)),
            vec![left.set(bool(true)), width.set(sub(int(0), width.e()))],
        ),
        c.set(byte(&fmt, &i)),
        when(is(&c, '.'), {
            let mut read = vec![i.add_assign(int(1)), precision.set(int(0))];
            read.extend(star_or_number(&precision));
            read
        }),
        c.set(byte(&fmt, &i)),
        when(
            is_any(&c, "hlL"),
            vec![i.add_assign(int(1)), c.set(byte(&fmt, &i))],
        ),
        when(
            lt(c.e(), int(0)),
            fail("ValueError", text("incomplete format")),
        ),
        i.add_assign(int(1)),
        from.set(i.e()),
        when(not(held.e()), next()),
        if_(
            is_any(&c, "sra"),
            vec![
                if_(
                    is(&c, 's'),
                    vec![piece.set(shown("zb_any_str"))],
                    vec![piece.set(shown("zb_any_repr"))],
                ),
                as_text(),
            ],
            vec![if_(
                is_any(&c, "diu"),
                vec![as_number(
                    call("zb_any_pct_int", vec![arg.e()], any()),
                    alt.e(),
                )],
                vec![if_(
                    is_any(&c, "fegFEG"),
                    vec![
                        when(lt(precision.e(), int(0)), vec![precision.set(int(6))]),
                        as_number(
                            call(
                                "zb_box_f64",
                                vec![call("zb_any_real", vec![arg.e()], f64())],
                                any(),
                            ),
                            alt.e(),
                        ),
                    ],
                    vec![if_(
                        is_any(&c, "xX"),
                        vec![as_number(
                            if_expr(is(&c, 'x'), whole("%x"), whole("%X")),
                            alt.e(),
                        )],
                        vec![if_(
                            is(&c, 'o'),
                            vec![as_number(whole("%o"), alt.e())],
                            vec![if_(
                                is(&c, 'c'),
                                vec![
                                    if_(
                                        eq(category(arg.e()), int(crate::dynamic::STR)),
                                        vec![
                                            piece.set(shown("zb_any_str")),
                                            when(
                                                ne(
                                                    call(
                                                        "zb_str_chars_len",
                                                        vec![piece.e()],
                                                        i64(),
                                                    ),
                                                    int(1),
                                                ),
                                                fail(
                                                    "TypeError",
                                                    add(
                                                        text(concat!(
                                                            "%c requires an int or a unicode ",
                                                            "character, not a string of length "
                                                        )),
                                                        call(
                                                            "zb_str_of_int",
                                                            vec![call(
                                                                "zb_str_chars_len",
                                                                vec![piece.e()],
                                                                i64(),
                                                            )],
                                                            string(),
                                                        ),
                                                    ),
                                                ),
                                            ),
                                        ],
                                        vec![
                                            when(
                                                or(
                                                    lt(category(arg.e()), int(1)),
                                                    gt(category(arg.e()), int(crate::dynamic::INT)),
                                                ),
                                                fail(
                                                    "TypeError",
                                                    add(
                                                        text(concat!(
                                                            "%c requires an int or a ",
                                                            "unicode character, not "
                                                        )),
                                                        call(
                                                            "zb_any_type",
                                                            vec![arg.e()],
                                                            string(),
                                                        ),
                                                    ),
                                                ),
                                            ),
                                            piece.set(call(
                                                "zb_str_chr",
                                                vec![call("zb_any_as_i64", vec![arg.e()], i64())],
                                                string(),
                                            )),
                                        ],
                                    ),
                                    as_text(),
                                ],
                                fail(
                                    "ValueError",
                                    add(
                                        add(
                                            add(
                                                add(
                                                    text("unsupported format character '"),
                                                    call(
                                                        "zb_str_char_at_byte",
                                                        vec![fmt.e(), sub(i.e(), int(1))],
                                                        string(),
                                                    ),
                                                ),
                                                text("' (0x"),
                                            ),
                                            call(
                                                "zb_str_of_int_radix",
                                                vec![c.e(), int32(16)],
                                                string(),
                                            ),
                                        ),
                                        add(
                                            text(") at index "),
                                            call(
                                                "zb_str_of_int",
                                                vec![sub(i.e(), int(1))],
                                                string(),
                                            ),
                                        ),
                                    ),
                                ),
                            )],
                        )],
                    )],
                )],
            )],
        ),
        out.set(add(out.e(), piece.e())),
    ]);
    let step = vec![if_(
        is(&c, '%'),
        vec![
            out.set(add(out.e(), slice(&fmt, from.e(), i.e()))),
            i.add_assign(int(1)),
            c.set(byte(&fmt, &i)),
            if_(
                is(&c, '%'),
                // The second `%` starts the text that follows.
                vec![from.set(i.e()), i.add_assign(int(1))],
                conversion,
            ),
        ],
        vec![i.add_assign(int(1))],
    )];
    let mut walk = vec![c.set(byte(&fmt, &i))];
    walk.extend(step);
    let single = || {
        let named = |name: &str| {
            call(
                "zb_str_eq",
                vec![call("zb_any_type", vec![values.e()], string()), text(name)],
                boolean(),
            )
        };
        let of_mapping = or(named("dict"), named("list"));
        and(eq(at.e(), int(0)), or(keyed.e(), of_mapping))
    };
    define(
        "zb_str_percent",
        &[&fmt, &values],
        string(),
        vec![
            items.decl(list(Vec::new(), anys.clone())),
            if_(
                is_kind(values.e(), TUPLE_TAG),
                vec![items.set(call("zb_unbox_tuple", vec![values.e()], anys))],
                vec![expr(mcall(items.e(), "push", vec![values.e()], unit()))],
            ),
            n.decl(call("zb_str_len", vec![fmt.e()], i64())),
            out.decl(text("")),
            piece.decl(text("")),
            arg.decl(null(any())),
            keyed.decl(bool(false)),
            at.decl(int(0)),
            from.decl(int(0)),
            i.decl(int(0)),
            c.decl(int(0)),
            while_(lt(i.e(), n.e()), walk),
            out.set(add(out.e(), slice(&fmt, from.e(), n.e()))),
            when(
                and(
                    lt(at.e(), mcall(items.e(), "len", vec![], i64())),
                    not(single()),
                ),
                fail(
                    "TypeError",
                    text("not all arguments converted during string formatting"),
                ),
            ),
            ret(out.e()),
        ],
    )
}
