//! Strings: the primitives from the string plugin, and what every
//! language builds on them.

use crate::Policy;
use crate::build::*;

/// The primitives, bound to the string plugin's symbols.
const PRIMITIVES: &[(&str, &[(&str, &str)], &str, &str)] = &[
    ("zb_str_len", &[("s", "str")], "i64", "$String$length"),
    // The byte at a 0-based position the caller has checked.
    (
        "zb_str_byte_at",
        &[("s", "str"), ("i", "i64")],
        "i64",
        "$String$byte_at",
    ),
    (
        "zb_str_chars_len",
        &[("s", "str")],
        "i64",
        "$String$char_count",
    ),
    (
        "zb_str_index_of",
        &[("h", "str"), ("n", "str")],
        "i64",
        "$String$index_of",
    ),
    (
        "zb_str_index_of_from",
        &[("h", "str"), ("n", "str"), ("from", "i64")],
        "i64",
        "$String$index_of_from",
    ),
    ("zb_str_hash", &[("s", "str")], "i64", "$String$hash"),
    (
        "zb_str_substring",
        &[("s", "str"), ("a", "i64"), ("b", "i64")],
        "str",
        "$String$substring",
    ),
    (
        "zb_str_char_at",
        &[("s", "str"), ("i", "i64")],
        "str",
        "$String$char_at",
    ),
    // A cursor over the characters by byte offset, each step constant
    // time; indexing by character position scans from the start.
    (
        "zb_str_char_at_byte",
        &[("s", "str"), ("pos", "i64")],
        "str",
        "$String$char_at_byte",
    ),
    (
        "zb_str_next_byte",
        &[("s", "str"), ("pos", "i64")],
        "i64",
        "$String$next_byte",
    ),
    (
        "zb_str_bytes",
        &[("s", "str"), ("a", "i64"), ("b", "i64")],
        "str",
        "$String$bytes",
    ),
    (
        "zb_str_repeat_raw",
        &[("s", "str"), ("n", "i64")],
        "str",
        "$String$repeat",
    ),
    // The pieces of a formatted string in one allocation.
    (
        "zb_str_concat3",
        &[("a", "str"), ("b", "str"), ("c", "str")],
        "str",
        "$String$concat3",
    ),
    (
        "zb_str_concat4",
        &[("a", "str"), ("b", "str"), ("c", "str"), ("d", "str")],
        "str",
        "$String$concat4",
    ),
    (
        "zb_str_concat5",
        &[
            ("a", "str"),
            ("b", "str"),
            ("c", "str"),
            ("d", "str"),
            ("e", "str"),
        ],
        "str",
        "$String$concat5",
    ),
    (
        "zb_str_concat6",
        &[
            ("a", "str"),
            ("b", "str"),
            ("c", "str"),
            ("d", "str"),
            ("e", "str"),
            ("f", "str"),
        ],
        "str",
        "$String$concat6",
    ),
    (
        "zb_str_concat7",
        &[
            ("a", "str"),
            ("b", "str"),
            ("c", "str"),
            ("d", "str"),
            ("e", "str"),
            ("f", "str"),
            ("g", "str"),
        ],
        "str",
        "$String$concat7",
    ),
    (
        "zb_str_concat8",
        &[
            ("a", "str"),
            ("b", "str"),
            ("c", "str"),
            ("d", "str"),
            ("e", "str"),
            ("f", "str"),
            ("g", "str"),
            ("h", "str"),
        ],
        "str",
        "$String$concat8",
    ),
    ("zb_str_of_int", &[("n", "i64")], "str", "$String$from_int"),
    (
        "zb_str_code_at",
        &[("s", "str"), ("i", "i64")],
        "i32",
        "$String$char_code_at",
    ),
    (
        "zb_str_of_code",
        &[("code", "i32")],
        "str",
        "$String$from_char_code",
    ),
    (
        "zb_str_of_float_raw",
        &[("x", "f64")],
        "str",
        "$String$from_float",
    ),
    (
        "zb_str_eq",
        &[("a", "str"), ("b", "str")],
        "bool",
        "$String$equals",
    ),
    (
        "zb_str_cmp",
        &[("a", "str"), ("b", "str")],
        "i32",
        "$String$compare",
    ),
    (
        "zb_str_contains",
        &[("h", "str"), ("n", "str")],
        "bool",
        "$String$contains",
    ),
    ("zb_str_upper", &[("s", "str")], "str", "$String$to_upper"),
    ("zb_str_lower", &[("s", "str")], "str", "$String$to_lower"),
    ("zb_str_strip", &[("s", "str")], "str", "$String$trim"),
    (
        "zb_str_lstrip",
        &[("s", "str")],
        "str",
        "$String$trim_start",
    ),
    ("zb_str_rstrip", &[("s", "str")], "str", "$String$trim_end"),
    (
        "zb_str_startswith",
        &[("s", "str"), ("p", "str")],
        "bool",
        "$String$starts_with",
    ),
    (
        "zb_str_endswith",
        &[("s", "str"), ("p", "str")],
        "bool",
        "$String$ends_with",
    ),
    (
        "zb_str_replace",
        &[("s", "str"), ("a", "str"), ("b", "str")],
        "str",
        "$String$replace_all",
    ),
    (
        "zb_str_count",
        &[("s", "str"), ("n", "str")],
        "i64",
        "$String$count",
    ),
    (
        "zb_str_last_index_of",
        &[("h", "str"), ("n", "str")],
        "i64",
        "$String$last_index_of",
    ),
    ("zb_str_reverse", &[("s", "str")], "str", "$String$reverse"),
    ("zb_str_repr_py", &[("s", "str")], "str", "$String$repr_py"),
    (
        "zb_str_expandtabs",
        &[("s", "str"), ("size", "i64")],
        "str",
        "$String$expand_tabs",
    ),
    (
        "zb_str_next_line_break",
        &[("s", "str"), ("from", "i64")],
        "i64",
        "$String$next_line_break",
    ),
    (
        "zb_str_line_break_len",
        &[("s", "str"), ("at", "i64")],
        "i64",
        "$String$line_break_len",
    ),
    // The `str.is*()` predicates, `swapcase` and `casefold`, `ljust`
    // and its kin, and the methods that take a start and an end.
    (
        "zb_str_check",
        &[("s", "str"), ("kind", "i64")],
        "bool",
        "$String$check",
    ),
    (
        "zb_str_case_map",
        &[("s", "str"), ("kind", "i64")],
        "str",
        "$String$case_map",
    ),
    (
        "zb_str_justify_raw",
        &[("s", "str"), ("w", "i64"), ("fill", "str"), ("mode", "i64")],
        "str",
        "$String$justify",
    ),
    (
        "zb_str_find_range",
        &[
            ("s", "str"),
            ("n", "str"),
            ("a", "i64"),
            ("b", "i64"),
            ("mode", "i64"),
        ],
        "i64",
        "$String$find_range",
    ),
    (
        "zb_str_edge_range",
        &[
            ("s", "str"),
            ("p", "str"),
            ("a", "i64"),
            ("b", "i64"),
            ("ends", "i64"),
        ],
        "bool",
        "$String$edge_range",
    ),
    (
        "zb_str_replace_n",
        &[("s", "str"), ("a", "str"), ("b", "str"), ("n", "i64")],
        "str",
        "$String$replace_n",
    ),
    (
        "zb_str_parse_int",
        &[("s", "str")],
        "i64",
        "$String$parse_int",
    ),
    (
        "zb_str_parse_float",
        &[("s", "str")],
        "f64",
        "$String$parse_float",
    ),
];

fn ty(name: &str) -> zyntax_typed_ast::Type {
    match name {
        "i64" => i64(),
        "i32" => i32(),
        "f64" => f64(),
        "bool" => boolean(),
        "str" => string(),
        _ => any(),
    }
}

fn chars_len(s: Expr) -> Expr {
    call("zb_str_chars_len", vec![s], i64())
}
fn char_at(s: Expr, i: Expr) -> Expr {
    call("zb_str_char_at", vec![s, i], string())
}
fn substring(s: Expr, a: Expr, b: Expr) -> Expr {
    call("zb_str_substring", vec![s, a, b], string())
}
fn str_eq(a: Expr, b: Expr) -> Expr {
    call("zb_str_eq", vec![a, b], boolean())
}

pub(crate) fn declarations(policy: &Policy, list_type: zyntax_typed_ast::TypeId) -> Vec<Decl> {
    // Text built piece by piece is gathered in one of these and joined
    // once, so the cost is the text's length rather than its square.
    let strs = crate::list_of(list_type, string());
    let mut out = Vec::new();
    for (name, params, ret, symbol) in PRIMITIVES {
        let params: Vec<(&str, zyntax_typed_ast::Type)> =
            params.iter().map(|(n, t)| (*n, ty(t))).collect();
        out.push(extern_fn(name, &params, ty(ret), Some(symbol)));
    }
    // The compiler's own intrinsics, resolved by name.
    out.push(extern_fn("pow", &[("a", f64()), ("b", f64())], f64(), None));
    out.push(extern_fn("floor", &[("x", f64())], f64(), None));
    out.push(extern_fn(
        "fma",
        &[("a", f64()), ("b", f64()), ("c", f64())],
        f64(),
        None,
    ));

    let s = local("s", string());
    let a = local("a", string());
    let b = local("b", string());
    let i = local("i", i64());
    let j = local("j", i64());
    let n = local("n", i64());

    out.push(define(
        "zb_str_truthy",
        &[&s],
        boolean(),
        vec![ret(ne(call("zb_str_len", vec![s.e()], i64()), int(0)))],
    ));
    out.push(define(
        "zb_str_lt",
        &[&a, &b],
        boolean(),
        vec![ret(lt(
            call("zb_str_cmp", vec![a.e(), b.e()], i32()),
            int32(0),
        ))],
    ));
    out.push(define(
        "zb_str_repeat",
        &[&s, &n],
        string(),
        vec![
            when(le(n.e(), int(0)), vec![ret(text(""))]),
            ret(call("zb_str_repeat_raw", vec![s.e(), n.e()], string())),
        ],
    ));
    // ord: the code point of a string of one character.
    out.push(define(
        "zb_str_ord",
        &[&s],
        i64(),
        vec![
            when(
                ne(chars_len(s.e()), int(1)),
                vec![fatal(
                    "TypeError",
                    add(
                        add(
                            text("ord() expected a character, but string of length "),
                            call("zb_str_of_int", vec![chars_len(s.e())], string()),
                        ),
                        text(" found"),
                    ),
                )],
            ),
            ret(cast(
                call("zb_str_code_at", vec![s.e(), int(0)], i32()),
                i64(),
            )),
        ],
    ));
    // chr: the character with a code point.
    out.push(define(
        "zb_str_chr",
        &[&n],
        string(),
        vec![
            when(
                or(lt(n.e(), int(0)), gt(n.e(), int(0x10FFFF))),
                vec![fatal(
                    "ValueError",
                    text("chr() arg not in range(0x110000)"),
                )],
            ),
            ret(call("zb_str_of_code", vec![cast(n.e(), i32())], string())),
        ],
    ));

    // `s[i]` with a negative index counting from the end.
    out.push(define(
        "zb_str_get",
        &[&s, &i],
        string(),
        vec![
            n.decl(chars_len(s.e())),
            j.decl(i.e()),
            when(lt(j.e(), int(0)), vec![j.set(add(j.e(), n.e()))]),
            when(
                or(lt(j.e(), int(0)), ge(j.e(), n.e())),
                vec![fatal("IndexError", text("string index out of range"))],
            ),
            ret(char_at(s.e(), j.e())),
        ],
    ));

    // A slice bound clamped the way `slice.indices` clamps it.
    let step = local("step", i64());
    out.push(define(
        "zb_slice_bound",
        &[&i, &n, &step],
        i64(),
        vec![
            j.decl(i.e()),
            when(lt(j.e(), int(0)), vec![j.set(add(j.e(), n.e()))]),
            if_(
                gt(step.e(), int(0)),
                vec![
                    when(lt(j.e(), int(0)), vec![ret(int(0))]),
                    when(gt(j.e(), n.e()), vec![ret(n.e())]),
                    ret(j.e()),
                ],
                vec![
                    when(lt(j.e(), int(0)), vec![ret(int(-1))]),
                    when(gt(j.e(), sub(n.e(), int(1))), vec![ret(sub(n.e(), int(1)))]),
                    ret(j.e()),
                ],
            ),
        ],
    ));

    // s[start:stop:step]; `mask` bits 1, 2, 4 say which bounds were given.
    let start = local("start", i64());
    let stop = local("stop", i64());
    let mask = local("mask", i64());
    let st = local("st", i64());
    let lo = local("lo", i64());
    let hi = local("hi", i64());
    let pieces = local("pieces", strs.clone());
    let piece = |p: Expr| expr(mcall(pieces.e(), "push", vec![p], unit()));
    let joined = || call("zb_str_join", vec![text(""), pieces.e()], string());
    // The characters as a list, so a position is one read rather than a
    // scan from the start.
    let chars = local("chars", strs.clone());
    let char_list = |s: Expr| call("zb_str_chars", vec![s], strs.clone());
    let step_body = |f: &Local| {
        vec![
            piece(idx(chars.e(), f.e(), string())),
            f.set(add(f.e(), st.e())),
        ]
    };
    out.push(define(
        "zb_str_slice",
        &[&s, &start, &stop, &step, &mask],
        string(),
        vec![
            n.decl(chars_len(s.e())),
            st.decl(int(1)),
            when(ne(bitand(mask.e(), int(4)), int(0)), vec![st.set(step.e())]),
            when(
                eq(st.e(), int(0)),
                vec![fatal("ValueError", text("slice step cannot be zero"))],
            ),
            lo.decl(int(0)),
            hi.decl(n.e()),
            when(
                lt(st.e(), int(0)),
                vec![lo.set(sub(n.e(), int(1))), hi.set(int(-1))],
            ),
            when(
                ne(bitand(mask.e(), int(1)), int(0)),
                vec![lo.set(call(
                    "zb_slice_bound",
                    vec![start.e(), n.e(), st.e()],
                    i64(),
                ))],
            ),
            when(
                ne(bitand(mask.e(), int(2)), int(0)),
                vec![hi.set(call("zb_slice_bound", vec![stop.e(), n.e(), st.e()], i64()))],
            ),
            // A plain step of one is a substring.
            when(
                eq(st.e(), int(1)),
                vec![
                    when(ge(lo.e(), hi.e()), vec![ret(text(""))]),
                    ret(substring(s.e(), lo.e(), hi.e())),
                ],
            ),
            pieces.decl(list(Vec::new(), strs.clone())),
            chars.decl(char_list(s.e())),
            i.decl(lo.e()),
            if_(
                gt(st.e(), int(0)),
                vec![while_(lt(i.e(), hi.e()), step_body(&i))],
                vec![while_(gt(i.e(), hi.e()), step_body(&i))],
            ),
            ret(joined()),
        ],
    ));

    // repr(str): quoted with escapes, in the language's quote style.
    let quote = local("quote", string());
    let c = local("c", string());
    let (prefer, other) = if policy.single_quotes {
        ("'", "\"")
    } else {
        ("\"", "'")
    };
    let mut escapes: Vec<Stmt> = vec![piece(c.e())];
    escapes = vec![if_(
        str_eq(c.e(), quote.e()),
        vec![piece(text("\\")), piece(c.e())],
        escapes,
    )];
    for (ch, esc) in [("\t", "\\t"), ("\n", "\\n"), ("\\", "\\\\")] {
        escapes = vec![if_(
            str_eq(c.e(), text(ch)),
            vec![piece(text(esc))],
            escapes,
        )];
    }
    // Python's quoting and escapes come from the plugin.
    if policy.single_quotes {
        out.push(define(
            "zb_str_repr",
            &[&s],
            string(),
            vec![ret(call("zb_str_repr_py", vec![s.e()], string()))],
        ));
    } else {
        let mut repr_body = vec![quote.decl(text(prefer))];
        if policy.single_quotes {
            // A single quote inside and no double quote flips the style.
            repr_body.push(when(
                and(
                    call("zb_str_contains", vec![s.e(), text("'")], boolean()),
                    not(call("zb_str_contains", vec![s.e(), text("\"")], boolean())),
                ),
                vec![quote.set(text(other))],
            ));
        }
        repr_body.push(pieces.decl(list(Vec::new(), strs.clone())));
        repr_body.push(piece(quote.e()));
        repr_body.push(chars.decl(char_list(s.e())));
        repr_body.push(n.decl(mcall(chars.e(), "len", vec![], i64())));
        let mut loop_body = vec![c.decl(idx(chars.e(), i.e(), string()))];
        loop_body.extend(escapes);
        repr_body.extend(for_range(&i, int(0), n.e(), loop_body));
        repr_body.push(piece(quote.e()));
        repr_body.push(ret(joined()));
        out.push(define("zb_str_repr", &[&s], string(), repr_body));
    }

    // Casing: capitalize the first character, or the first of every word.
    let c = local("c", string());
    let lower = local("lower", string());
    let upper = local("upper", string());
    let start = local("start", boolean());
    let to_upper = |s: Expr| call("zb_str_upper", vec![s], string());
    let to_lower = |s: Expr| call("zb_str_lower", vec![s], string());
    out.push(define(
        "zb_str_capitalize",
        &[&s],
        string(),
        vec![
            n.decl(chars_len(s.e())),
            when(eq(n.e(), int(0)), vec![ret(s.e())]),
            ret(add(
                to_upper(char_at(s.e(), int(0))),
                to_lower(substring(s.e(), int(1), n.e())),
            )),
        ],
    ));
    out.push(define("zb_str_title", &[&s], string(), {
        let mut body = vec![
            pieces.decl(list(Vec::new(), strs.clone())),
            start.decl(bool(true)),
            chars.decl(char_list(s.e())),
            n.decl(mcall(chars.e(), "len", vec![], i64())),
        ];
        body.extend(for_range(
            &i,
            int(0),
            n.e(),
            vec![
                c.decl(idx(chars.e(), i.e(), string())),
                lower.decl(to_lower(c.e())),
                upper.decl(to_upper(c.e())),
                // A character without case separates words.
                if_(
                    str_eq(lower.e(), upper.e()),
                    vec![piece(c.e()), start.set(bool(true))],
                    vec![
                        if_(start.e(), vec![piece(upper.e())], vec![piece(lower.e())]),
                        start.set(bool(false)),
                    ],
                ),
            ],
        ));
        body.push(ret(joined()));
        body
    }));

    out.extend(strip_chars());
    // index: find, or the ValueError Python raises for a miss.
    let h2 = local("h", string());
    let n2 = local("n", string());
    let at2 = local("at", i64());
    out.push(define(
        "zb_str_index",
        &[&h2, &n2],
        i64(),
        vec![
            at2.decl(call("zb_str_find", vec![h2.e(), n2.e()], i64())),
            when(
                lt(at2.e(), int(0)),
                vec![fatal("ValueError", text("substring not found"))],
            ),
            ret(at2.e()),
        ],
    ));
    // The justifying methods take a fill of exactly one character.
    let js = local("s", string());
    let jw = local("w", i64());
    let jfill = local("fill", string());
    let jmode = local("mode", i64());
    out.push(define(
        "zb_str_justify",
        &[&js, &jw, &jfill, &jmode],
        string(),
        vec![
            when(
                ne(chars_len(jfill.e()), int(1)),
                vec![fatal(
                    "TypeError",
                    text("The fill character must be exactly one character long"),
                )],
            ),
            ret(call(
                "zb_str_justify_raw",
                vec![js.e(), jw.e(), jfill.e(), jmode.e()],
                string(),
            )),
        ],
    ));
    // `removeprefix` (`ends` 0) and `removesuffix` (1).
    let ra = local("s", string());
    let rp = local("p", string());
    let re = local("ends", i64());
    out.push(define(
        "zb_str_remove_affix",
        &[&ra, &rp, &re],
        string(),
        vec![
            when(
                and(
                    eq(re.e(), int(0)),
                    call("zb_str_startswith", vec![ra.e(), rp.e()], boolean()),
                ),
                vec![ret(substring(ra.e(), chars_len(rp.e()), chars_len(ra.e())))],
            ),
            when(
                and(
                    ne(re.e(), int(0)),
                    call("zb_str_endswith", vec![ra.e(), rp.e()], boolean()),
                ),
                vec![ret(substring(
                    ra.e(),
                    int(0),
                    sub(chars_len(ra.e()), chars_len(rp.e())),
                ))],
            ),
            ret(ra.e()),
        ],
    ));
    // `index` and `rindex` over a window: the search, or the ValueError.
    let is = local("s", string());
    let inn = local("n", string());
    let ia = local("a", i64());
    let ib = local("b", i64());
    let imode = local("mode", i64());
    let iat = local("at", i64());
    out.push(define(
        "zb_str_index_range",
        &[&is, &inn, &ia, &ib, &imode],
        i64(),
        vec![
            iat.decl(call(
                "zb_str_find_range",
                vec![is.e(), inn.e(), ia.e(), ib.e(), imode.e()],
                i64(),
            )),
            when(
                lt(iat.e(), int(0)),
                vec![fatal("ValueError", text("substring not found"))],
            ),
            ret(iat.e()),
        ],
    ));
    // find: the character index of the first match, from the byte
    // offset the search gives; -1 when absent.
    let h = local("h", string());
    let n = local("n", string());
    let at = local("at", i64());
    out.push(define(
        "zb_str_find",
        &[&h, &n],
        i64(),
        vec![
            at.decl(call("zb_str_index_of", vec![h.e(), n.e()], i64())),
            when(le(at.e(), int(0)), vec![ret(at.e())]),
            ret(chars_len(call(
                "zb_str_bytes",
                vec![h.e(), int(0), at.e()],
                string(),
            ))),
        ],
    ));
    out.push(float_repr(policy));
    out
}

/// `s.strip(chars)`, `lstrip`, `rstrip`: the ends shorn of characters
/// in `chars`, by byte cursor from the front and by stepping back over
/// UTF-8 continuation bytes from the end.
fn strip_chars() -> Vec<Decl> {
    let s = local("s", string());
    let chars = local("chars", string());
    let n = local("n", i64());
    let lo = local("lo", i64());
    let hi = local("hi", i64());
    let start = local("start", i64());
    let done = local("done", boolean());
    let c = local("c", string());
    let byte = |i: Expr| call("zb_bytes_at", vec![s.e(), i], i64());
    let in_chars = |ch: Expr| call("zb_str_contains", vec![chars.e(), ch], boolean());
    let front = || {
        vec![
            done.set(bool(false)),
            while_(
                and(lt(lo.e(), n.e()), not(done.e())),
                vec![
                    c.decl(call("zb_str_char_at_byte", vec![s.e(), lo.e()], string())),
                    if_(
                        in_chars(c.e()),
                        vec![lo.set(call("zb_str_next_byte", vec![s.e(), lo.e()], i64()))],
                        vec![done.set(bool(true))],
                    ),
                ],
            ),
        ]
    };
    let back = || {
        vec![
            done.set(bool(false)),
            while_(
                and(gt(hi.e(), lo.e()), not(done.e())),
                vec![
                    start.decl(sub(hi.e(), int(1))),
                    while_(
                        and(
                            gt(start.e(), lo.e()),
                            and(
                                ge(byte(start.e()), int(0x80)),
                                lt(byte(start.e()), int(0xC0)),
                            ),
                        ),
                        vec![start.set(sub(start.e(), int(1)))],
                    ),
                    c.decl(call(
                        "zb_str_bytes",
                        vec![s.e(), start.e(), hi.e()],
                        string(),
                    )),
                    if_(
                        in_chars(c.e()),
                        vec![hi.set(start.e())],
                        vec![done.set(bool(true))],
                    ),
                ],
            ),
        ]
    };
    let head = || {
        vec![
            n.decl(call("zb_str_len", vec![s.e()], i64())),
            lo.decl(int(0)),
            hi.decl(n.e()),
            done.decl(bool(false)),
        ]
    };
    let tail = || ret(call("zb_str_bytes", vec![s.e(), lo.e(), hi.e()], string()));
    let body = |front_too: bool, back_too: bool| {
        let mut b = head();
        if front_too {
            b.extend(front());
        }
        if back_too {
            b.extend(back());
        }
        b.push(tail());
        b
    };
    vec![
        define(
            "zb_str_strip_chars",
            &[&s, &chars],
            string(),
            body(true, true),
        ),
        define(
            "zb_str_lstrip_chars",
            &[&s, &chars],
            string(),
            body(true, false),
        ),
        define(
            "zb_str_rstrip_chars",
            &[&s, &chars],
            string(),
            body(false, true),
        ),
    ]
}

/// repr(float): the shortest digits that round-trip, positional when the
/// decimal exponent is in -4..16 and scientific otherwise, with a
/// fraction or an exponent so it reads as a float. The digits come from
/// the runtime's shortest formatting, which never uses an exponent; the
/// placement is decided here.
fn float_repr(policy: &Policy) -> Decl {
    let x = local("x", f64());
    let digits = local("digits", string());
    let sign = local("sign", string());
    let body = local("body", string());
    let dot = local("dot", i64());
    let int_part = local("int_part", string());
    let frac_part = local("frac_part", string());
    let mantissa = local("mantissa", string());
    let exponent = local("exponent", i64());
    let zeros = local("zeros", i64());
    let end = local("end", i64());
    let point = local("point", i64());
    let out = local("out", string());
    let exp_sign = local("exp_sign", string());
    let exp_abs = local("exp_abs", i64());
    let exp_digits = local("exp_digits", string());
    let zero_text = if policy.float_fraction { "0.0" } else { "0" };
    let frac = if policy.float_fraction { ".0" } else { "" };

    let mut stmts = vec![
        when(ne(x.e(), x.e()), vec![ret(text("nan"))]),
        digits.decl(call("zb_str_of_float_raw", vec![x.e()], string())),
    ];
    for inf in ["inf", "-inf"] {
        stmts.push(when(str_eq(digits.e(), text(inf)), vec![ret(text(inf))]));
    }
    stmts.extend(vec![
        sign.decl(text("")),
        body.decl(digits.e()),
        when(
            call("zb_str_startswith", vec![body.e(), text("-")], boolean()),
            vec![
                sign.set(text("-")),
                body.set(substring(body.e(), int(1), chars_len(body.e()))),
            ],
        ),
        dot.decl(call("zb_str_index_of", vec![body.e(), text(".")], i64())),
        int_part.decl(body.e()),
        frac_part.decl(text("")),
        when(
            ge(dot.e(), int(0)),
            vec![
                int_part.set(substring(body.e(), int(0), dot.e())),
                frac_part.set(substring(
                    body.e(),
                    add(dot.e(), int(1)),
                    chars_len(body.e()),
                )),
            ],
        ),
        mantissa.decl(text("")),
        exponent.decl(int(0)),
        if_(
            str_eq(int_part.e(), text("0")),
            // 0.000ddd: the exponent counts the zeros after the point.
            vec![
                zeros.decl(int(0)),
                while_(
                    and(
                        lt(zeros.e(), chars_len(frac_part.e())),
                        str_eq(char_at(frac_part.e(), zeros.e()), text("0")),
                    ),
                    vec![zeros.add_assign(int(1))],
                ),
                when(
                    eq(zeros.e(), chars_len(frac_part.e())),
                    vec![ret(add(sign.e(), text(zero_text)))],
                ),
                mantissa.set(substring(
                    frac_part.e(),
                    zeros.e(),
                    chars_len(frac_part.e()),
                )),
                exponent.set(sub(int(0), add(zeros.e(), int(1)))),
            ],
            vec![
                mantissa.set(add(int_part.e(), frac_part.e())),
                exponent.set(sub(chars_len(int_part.e()), int(1))),
            ],
        ),
        // Trailing zeros carry no information.
        end.decl(chars_len(mantissa.e())),
        while_(
            and(
                gt(end.e(), int(1)),
                str_eq(char_at(mantissa.e(), sub(end.e(), int(1))), text("0")),
            ),
            vec![end.set(sub(end.e(), int(1)))],
        ),
        mantissa.set(substring(mantissa.e(), int(0), end.e())),
        when(
            and(ge(exponent.e(), int(-4)), lt(exponent.e(), int(16))),
            vec![
                when(
                    ge(exponent.e(), int(0)),
                    vec![
                        point.decl(add(exponent.e(), int(1))),
                        when(
                            le(chars_len(mantissa.e()), point.e()),
                            vec![ret(add(
                                add(
                                    add(sign.e(), mantissa.e()),
                                    call(
                                        "zb_str_repeat",
                                        vec![text("0"), sub(point.e(), chars_len(mantissa.e()))],
                                        string(),
                                    ),
                                ),
                                text(frac),
                            ))],
                        ),
                        ret(add(
                            add(
                                add(sign.e(), substring(mantissa.e(), int(0), point.e())),
                                text("."),
                            ),
                            substring(mantissa.e(), point.e(), chars_len(mantissa.e())),
                        )),
                    ],
                ),
                ret(add(
                    add(
                        add(sign.e(), text("0.")),
                        call(
                            "zb_str_repeat",
                            vec![text("0"), sub(sub(int(0), exponent.e()), int(1))],
                            string(),
                        ),
                    ),
                    mantissa.e(),
                )),
            ],
        ),
        // Scientific: d.ddde+XX with at least two exponent digits.
        out.decl(add(sign.e(), char_at(mantissa.e(), int(0)))),
        when(
            gt(chars_len(mantissa.e()), int(1)),
            vec![out.set(add(
                add(out.e(), text(".")),
                substring(mantissa.e(), int(1), chars_len(mantissa.e())),
            ))],
        ),
        exp_sign.decl(text("+")),
        exp_abs.decl(exponent.e()),
        when(
            lt(exponent.e(), int(0)),
            vec![
                exp_sign.set(text("-")),
                exp_abs.set(sub(int(0), exponent.e())),
            ],
        ),
        exp_digits.decl(call("zb_str_of_int", vec![exp_abs.e()], string())),
        when(
            lt(exp_abs.e(), int(10)),
            vec![exp_digits.set(add(text("0"), exp_digits.e()))],
        ),
        ret(add(
            add(add(out.e(), text("e")), exp_sign.e()),
            exp_digits.e(),
        )),
    ]);
    define("zb_float_repr", &[&x], string(), stmts)
}
