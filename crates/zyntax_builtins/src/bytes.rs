//! Byte strings and files. A byte string is stored as a string is,
//! `[i32 length][bytes]`, and shares its release; every operation on
//! one is binary-safe, in the host, since nothing here reads it as
//! text. Boxed, it carries the [`BYTES`] category. A file is a record
//! of its path, its mode and a byte buffer: writes fill the buffer and
//! `close` hands it to the host whole, reads take the whole file.

use crate::build::*;
use crate::{FILE_TAG, list_of};
use zyntax_typed_ast::TypeId;

/// The box category of a byte string; see `dynamic`.
pub(crate) const BYTES: i64 = 6;

/// Mode bits of an open file.
const READ: i64 = 1;
const WRITE: i64 = 2;
const APPEND: i64 = 4;
/// A file that is only its buffer: `io.StringIO`.
const MEMORY: i64 = 8;
const CLOSED: i64 = 16;
/// A disk file whose contents have been read into the buffer.
const LOADED: i64 = 32;
/// A file opened in text mode: what it reads is text.
const TEXT: i64 = 64;
/// The process's own stdout and stderr: writes go straight out.
const STDOUT: i64 = 128;
const STDERR: i64 = 256;
/// A mode with `+` in it, while it is read.
const PLUS: i64 = 512;
/// A file opened `a+`: each write goes to its end, wherever it was read.
const AT_END: i64 = 1024;

/// The int a text already checked to be one spells.
pub(crate) fn parsed(policy: &crate::Policy, s: Expr) -> Expr {
    let parse = if policy.int_overflow.is_some() {
        "zb_str_to_i64"
    } else {
        "zb_str_parse_int"
    };
    call(
        parse,
        vec![call("zb_str_undivided", vec![s], string())],
        i64(),
    )
}

/// The float a text already checked to be a number spells.
pub(crate) fn parsed_float(s: Expr) -> Expr {
    call(
        "zb_str_parse_float",
        vec![call("zb_str_undivided", vec![s], string())],
        f64(),
    )
}

pub(crate) fn declarations(policy: &crate::Policy, list_type: TypeId) -> Vec<Decl> {
    let anys = list_of(list_type, any());
    let bytes_buf = list_of(list_type, u8());
    let mut d = Vec::new();

    for (name, params, ret, symbol) in [
        (
            "zb_bytes_of_byte_raw",
            vec![("v", i64())],
            string(),
            "$Host$bytes_of_byte",
        ),
        (
            "zb_box_bytes",
            vec![("a", string())],
            any(),
            "$Host$bytes_box",
        ),
        (
            "zb_bytes_repeat",
            vec![("a", string()), ("n", i64())],
            string(),
            "$Host$bytes_repeat",
        ),
        (
            "zb_bytes_at",
            vec![("a", string()), ("i", i64())],
            i64(),
            "$Host$bytes_at",
        ),
        (
            "zb_bytes_slice_raw",
            vec![("a", string()), ("start", i64()), ("end", i64())],
            string(),
            "$Host$bytes_slice",
        ),
        (
            "zb_bytes_eq",
            vec![("a", string()), ("b", string())],
            i32(),
            "$Host$bytes_eq",
        ),
        (
            "zb_bytes_hash",
            vec![("a", string())],
            i64(),
            "$Host$bytes_hash",
        ),
        (
            "zb_bytes_repr",
            vec![("a", string())],
            string(),
            "$Host$bytes_repr",
        ),
        (
            "zb_bytes_decode_raw",
            vec![("a", string())],
            string(),
            "$Host$bytes_decode",
        ),
        (
            "zb_bytes_from_ints_raw",
            vec![("xs", list_of(list_type, i64()))],
            string(),
            "$Host$bytes_from_ints",
        ),
        (
            "zb_bytes_zeros",
            vec![("n", i64())],
            string(),
            "$Host$bytes_zeros",
        ),
        // The list itself is passed, so it stays live past the read.
        (
            "zb_bytes_from_buffer",
            vec![("xs", list_of(list_type, u8()))],
            string(),
            "$Host$bytes_from_buffer",
        ),
        (
            "zb_bytes_of_storage",
            vec![("xs", list_of(list_type, u8())), ("width", i64())],
            string(),
            "$Host$bytes_of_storage",
        ),
        (
            "zb_bytes_from_buffer_range",
            vec![
                ("xs", list_of(list_type, u8())),
                ("start", i64()),
                ("end", i64()),
            ],
            string(),
            "$Host$bytes_from_buffer_range",
        ),
        (
            "zb_bytes_copy_out",
            vec![("a", string()), ("data", i64())],
            i64(),
            "$Host$bytes_copy_out",
        ),
        (
            "zb_file_write_raw",
            vec![("path", string()), ("data", string()), ("append", i64())],
            i64(),
            "$Host$file_write",
        ),
        (
            "zb_file_read_raw",
            vec![("path", string())],
            string(),
            "$Host$file_read",
        ),
        (
            "zb_file_exists",
            vec![("path", string())],
            i64(),
            "$Host$file_exists",
        ),
        (
            "zb_file_remove_raw",
            vec![("path", string())],
            i64(),
            "$Host$file_remove",
        ),
        ("zb_md5", vec![("a", string())], string(), "$Host$md5"),
        (
            "zb_bytes_hex",
            vec![("a", string())],
            string(),
            "$Host$bytes_hex",
        ),
        (
            "zb_bytes_from_hex_raw",
            vec![("a", string())],
            string(),
            "$Host$bytes_from_hex",
        ),
        (
            "zb_struct_int",
            vec![
                ("a", string()),
                ("offset", i64()),
                ("size", i64()),
                ("signed", i64()),
                ("big", i64()),
            ],
            i64(),
            "$Host$struct_int",
        ),
        (
            "zb_struct_float",
            vec![
                ("a", string()),
                ("offset", i64()),
                ("size", i64()),
                ("big", i64()),
            ],
            f64(),
            "$Host$struct_float",
        ),
        (
            "zb_path_join",
            vec![("a", string()), ("b", string())],
            string(),
            "$Host$path_join",
        ),
        (
            "zb_path_dirname",
            vec![("p", string())],
            string(),
            "$Host$path_dirname",
        ),
        (
            "zb_path_basename",
            vec![("p", string())],
            string(),
            "$Host$path_basename",
        ),
        // The `bytes` methods, over bytes and not text.
        (
            "zb_bytes_find",
            vec![
                ("s", string()),
                ("sub", string()),
                ("start", i64()),
                ("end", i64()),
                ("mode", i64()),
            ],
            i64(),
            "$Host$bytes_find",
        ),
        (
            "zb_bytes_edge",
            vec![
                ("s", string()),
                ("affix", string()),
                ("start", i64()),
                ("end", i64()),
                ("ends", i64()),
            ],
            boolean(),
            "$Host$bytes_edge",
        ),
        (
            "zb_bytes_replace_n",
            vec![
                ("s", string()),
                ("from", string()),
                ("to", string()),
                ("count", i64()),
            ],
            string(),
            "$Host$bytes_replace_n",
        ),
        (
            "zb_bytes_case_map",
            vec![("s", string()), ("kind", i64())],
            string(),
            "$Host$bytes_case_map",
        ),
        (
            "zb_bytes_check",
            vec![("s", string()), ("kind", i64())],
            boolean(),
            "$Host$bytes_check",
        ),
        (
            "zb_bytes_strip",
            vec![("s", string()), ("chars", string()), ("mode", i64())],
            string(),
            "$Host$bytes_strip",
        ),
        (
            "zb_bytes_justify",
            vec![
                ("s", string()),
                ("width", i64()),
                ("fill", string()),
                ("mode", i64()),
            ],
            string(),
            "$Host$bytes_justify",
        ),
        (
            "zb_bytes_cuts",
            vec![
                ("s", string()),
                ("sep", string()),
                ("limit", i64()),
                ("mode", i64()),
            ],
            string(),
            "$Host$bytes_cuts",
        ),
        (
            "zb_bytes_cut_at",
            vec![("packed", string()), ("k", i64())],
            i64(),
            "$Host$bytes_cut_at",
        ),
        (
            "zb_bytes_expandtabs",
            vec![("s", string()), ("size", i64())],
            string(),
            "$Host$bytes_expandtabs",
        ),
        (
            "zb_bytes_translate_raw",
            vec![("s", string()), ("table", string()), ("delete", string())],
            string(),
            "$Host$bytes_translate",
        ),
        (
            "zb_bytes_maketrans_raw",
            vec![("from", string()), ("to", string())],
            string(),
            "$Host$bytes_maketrans",
        ),
        (
            "zb_int_bit_length",
            vec![("v", i64())],
            i64(),
            "$Host$int_bit_length",
        ),
        (
            "zb_int_bit_count",
            vec![("v", i64())],
            i64(),
            "$Host$int_bit_count",
        ),
        (
            "zb_int_to_bytes_raw",
            vec![
                ("v", i64()),
                ("length", i64()),
                ("big", i64()),
                ("signed", i64()),
            ],
            string(),
            "$Host$int_to_bytes",
        ),
        (
            "zb_float_hash",
            vec![("v", f64())],
            i64(),
            "$Host$float_hash",
        ),
        (
            "zb_float_is_integer",
            vec![("v", f64())],
            i64(),
            "$Host$float_is_integer",
        ),
        ("zb_temp_dir", vec![], string(), "$Host$temp_dir"),
        // What `int()`, `float()` and `eval()` accept of a string.
        (
            "zb_str_is_int_literal",
            vec![("s", string())],
            i64(),
            "$Host$is_int_literal",
        ),
        (
            "zb_str_is_float_literal",
            vec![("s", string())],
            i64(),
            "$Host$is_float_literal",
        ),
    ] {
        d.push(extern_fn(name, &params, ret, Some(symbol)));
    }

    let b = local("b", string());
    let i = local("i", i64());
    let n = local("n", i64());
    let v = local("v", i64());
    let x = local("x", any());

    d.push(define(
        "zb_any_as_bytes",
        &[&x],
        string(),
        vec![
            when(
                ne(call("zb_any_category", vec![x.e()], i64()), int(BYTES)),
                vec![fatal("TypeError", text("a bytes-like object is required"))],
            ),
            ret(call("zb_box_get_str", vec![x.e()], string())),
        ],
    ));

    // b[i]: the byte, IndexError past either end.
    d.push(define(
        "zb_bytes_index",
        &[&b, &i],
        i64(),
        vec![
            v.decl(call("zb_bytes_at", vec![b.e(), i.e()], i64())),
            when(
                lt(v.e(), int(0)),
                vec![fatal("IndexError", text("index out of range"))],
            ),
            ret(v.e()),
        ],
    ));

    // bytes.fromhex / codecs.decode(b, 'hex'): a ValueError for a
    // non-hex digit or an odd count.
    d.push(define(
        "zb_bytes_from_hex",
        &[&b],
        string(),
        vec![
            v.decl(cast(
                call("zb_bytes_from_hex_raw", vec![b.e()], string()),
                i64(),
            )),
            when(
                eq(v.e(), int(0)),
                vec![fatal(
                    "ValueError",
                    text("non-hexadecimal number found in fromhex() arg"),
                )],
            ),
            ret(cast(v.e(), string())),
        ],
    ));

    // struct.unpack: the buffer must be exactly the format's size.
    d.push(define(
        "zb_struct_expect",
        &[&b, &n],
        unit(),
        vec![
            when(
                ne(call("zb_str_len", vec![b.e()], i64()), n.e()),
                vec![fatal(
                    "ValueError",
                    add(
                        add(
                            text("unpack requires a buffer of "),
                            call("zb_str_of_int", vec![n.e()], string()),
                        ),
                        text(" bytes"),
                    ),
                )],
            ),
            ret_void(),
        ],
    ));

    // ord(b): the value of a byte string of one byte; of a dynamic
    // value, that or the character's code.
    d.push(define(
        "zb_bytes_ord",
        &[&b],
        i64(),
        vec![
            when(
                ne(call("zb_str_len", vec![b.e()], i64()), int(1)),
                vec![fatal(
                    "TypeError",
                    text("ord() expected a character, but bytes of another length found"),
                )],
            ),
            ret(call("zb_bytes_at", vec![b.e(), int(0)], i64())),
        ],
    ));
    d.push(define(
        "zb_any_ord",
        &[&x],
        i64(),
        vec![
            when(
                eq(call("zb_any_category", vec![x.e()], i64()), int(BYTES)),
                vec![ret(call(
                    "zb_bytes_ord",
                    vec![call("zb_box_get_str", vec![x.e()], string())],
                    i64(),
                ))],
            ),
            ret(call(
                "zb_str_ord",
                vec![call("zb_any_as_str", vec![x.e()], string())],
                i64(),
            )),
        ],
    ));

    // `%c` of an int: the one byte, when it is one.
    d.push(define(
        "zb_bytes_byte",
        &[&v],
        string(),
        vec![
            when(
                or(lt(v.e(), int(0)), gt(v.e(), int(255))),
                vec![fatal("OverflowError", text("%c arg not in range(256)"))],
            ),
            ret(call("zb_bytes_of_byte_raw", vec![v.e()], string())),
        ],
    ));

    // b[start:stop:step]; `mask` bits 1, 2, 4 say which bounds were given.
    let start = local("start", i64());
    let stop = local("stop", i64());
    let step = local("step", i64());
    let mask = local("mask", i64());
    let lo = local("lo", i64());
    let hi = local("hi", i64());
    let st = local("st", i64());
    let out = local("out", bytes_buf.clone());
    let push_byte = |value: Expr| expr(mcall(out.e(), "push", vec![value], unit()));
    let bytes_of_buffer = || call("zb_bytes_from_buffer", vec![out.e()], string());
    d.push(define(
        "zb_bytes_slice",
        &[&b, &start, &stop, &step, &mask],
        string(),
        vec![
            n.decl(call("zb_str_len", vec![b.e()], i64())),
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
            when(
                eq(st.e(), int(1)),
                vec![ret(call(
                    "zb_bytes_slice_raw",
                    vec![b.e(), lo.e(), hi.e()],
                    string(),
                ))],
            ),
            out.decl(list(Vec::new(), bytes_buf.clone())),
            i.decl(lo.e()),
            if_(
                gt(st.e(), int(0)),
                vec![while_(
                    lt(i.e(), hi.e()),
                    vec![
                        push_byte(cast(call("zb_bytes_at", vec![b.e(), i.e()], i64()), u8())),
                        i.add_assign(st.e()),
                    ],
                )],
                vec![while_(
                    gt(i.e(), hi.e()),
                    vec![
                        push_byte(cast(call("zb_bytes_at", vec![b.e(), i.e()], i64()), u8())),
                        i.add_assign(st.e()),
                    ],
                )],
            ),
            ret(bytes_of_buffer()),
        ],
    ));

    // The bytes as a list of ints, for iteration.
    let ints = list_of(list_type, i64());
    let items = local("items", ints.clone());
    d.push(define(
        "zb_bytes_to_list",
        &[&b],
        ints.clone(),
        vec![
            items.decl(list(Vec::new(), ints.clone())),
            n.decl(call("zb_str_len", vec![b.e()], i64())),
            block_of(for_range(
                &i,
                int(0),
                n.e(),
                vec![expr(mcall(
                    items.e(),
                    "push",
                    vec![call("zb_bytes_at", vec![b.e(), i.e()], i64())],
                    unit(),
                ))],
            )),
            ret(items.e()),
        ],
    ));

    // bytes(ints): each 0 to 255.
    let xs = borrowed("xs", ints.clone());
    d.push(define(
        "zb_bytes_from_ints",
        &[&xs],
        string(),
        vec![
            b.decl(call("zb_bytes_from_ints_raw", vec![xs.e()], string())),
            when(
                eq(b.e(), null(string())),
                vec![fatal("ValueError", text("bytes must be in range(0, 256)"))],
            ),
            ret(b.e()),
        ],
    ));
    // b.decode(): text, when the bytes are UTF-8.
    let s = local("s", string());
    d.push(define(
        "zb_bytes_decode",
        &[&b],
        string(),
        vec![
            s.decl(call("zb_bytes_decode_raw", vec![b.e()], string())),
            when(
                eq(s.e(), null(string())),
                vec![fatal(
                    "UnicodeDecodeError",
                    text("'utf-8' codec can't decode the bytes"),
                )],
            ),
            ret(s.e()),
        ],
    ));

    // index and rindex: the offset `zb_bytes_find` gives, or a ValueError.
    {
        let hs = local("s", string());
        let nd = local("sub", string());
        let from = local("start", i64());
        let to = local("end", i64());
        let mode = local("mode", i64());
        let at = local("at", i64());
        d.push(define(
            "zb_bytes_index_range",
            &[&hs, &nd, &from, &to, &mode],
            i64(),
            vec![
                at.decl(call(
                    "zb_bytes_find",
                    vec![hs.e(), nd.e(), from.e(), to.e(), mode.e()],
                    i64(),
                )),
                when(
                    lt(at.e(), int(0)),
                    vec![fatal("ValueError", text("subsection not found"))],
                ),
                ret(at.e()),
            ],
        ));
    }

    // The pieces of a split, a splitlines or a partition as a list of
    // bytes. `mode` is that of `zb_bytes_cuts`; a separator is required
    // for the modes that cut at one.
    {
        let hs = local("s", string());
        let sep = local("sep", string());
        let limit = local("limit", i64());
        let mode = local("mode", i64());
        let cuts = local("cuts", string());
        let pieces = local("pieces", anys.clone());
        let k = local("k", i64());
        let count = local("count", i64());
        let at = |offset: i64| {
            call(
                "zb_bytes_cut_at",
                vec![cuts.e(), add(mul(k.e(), int(2)), int(offset))],
                i64(),
            )
        };
        let by_separator = or(
            or(eq(mode.e(), int(0)), eq(mode.e(), int(1))),
            or(eq(mode.e(), int(5)), eq(mode.e(), int(6))),
        );
        d.push(define(
            "zb_bytes_split",
            &[&hs, &sep, &limit, &mode],
            anys.clone(),
            vec![
                when(
                    and(
                        by_separator,
                        eq(call("zb_str_len", vec![sep.e()], i64()), int(0)),
                    ),
                    vec![fatal("ValueError", text("empty separator"))],
                ),
                cuts.decl(call(
                    "zb_bytes_cuts",
                    vec![hs.e(), sep.e(), limit.e(), mode.e()],
                    string(),
                )),
                count.decl(div(call("zb_str_len", vec![cuts.e()], i64()), int(16))),
                pieces.decl(list(Vec::new(), anys.clone())),
                block_of(for_range(
                    &k,
                    int(0),
                    count.e(),
                    vec![expr(mcall(
                        pieces.e(),
                        "push",
                        vec![call(
                            "zb_box_bytes",
                            vec![call(
                                "zb_bytes_slice_raw",
                                vec![hs.e(), at(0), at(1)],
                                string(),
                            )],
                            any(),
                        )],
                        unit(),
                    ))],
                )),
                ret(pieces.e()),
            ],
        ));
    }

    // sep.join(items): each item must be bytes.
    {
        let sep = local("sep", string());
        let items = borrowed("items", anys.clone());
        let strs = list_of(list_type, string());
        let parts = local("parts", strs.clone());
        let k = local("k", i64());
        d.push(define(
            "zb_bytes_join",
            &[&sep, &items],
            string(),
            vec![
                parts.decl(list(Vec::new(), strs.clone())),
                block_of(for_range(
                    &k,
                    int(0),
                    mcall(items.e(), "len", vec![], i64()),
                    vec![
                        when(
                            ne(
                                call("zb_any_category", vec![idx(items.e(), k.e(), any())], i64()),
                                int(BYTES),
                            ),
                            vec![fatal(
                                "TypeError",
                                add(
                                    add(
                                        add(
                                            text("sequence item "),
                                            call("zb_str_of_int", vec![k.e()], string()),
                                        ),
                                        text(": expected a bytes-like object, "),
                                    ),
                                    add(
                                        call(
                                            "zb_any_type",
                                            vec![idx(items.e(), k.e(), any())],
                                            string(),
                                        ),
                                        text(" found"),
                                    ),
                                ),
                            )],
                        ),
                        expr(mcall(
                            parts.e(),
                            "push",
                            vec![call(
                                "zb_any_as_bytes",
                                vec![idx(items.e(), k.e(), any())],
                                string(),
                            )],
                            unit(),
                        )),
                    ],
                )),
                ret(call("zb_str_join", vec![sep.e(), parts.e()], string())),
            ],
        ));
    }

    // removeprefix (`ends` 0) and removesuffix (1).
    {
        let hs = local("s", string());
        let affix = local("affix", string());
        let ends = local("ends", i64());
        let w = local("w", i64());
        let total = local("total", i64());
        d.push(define(
            "zb_bytes_remove_affix",
            &[&hs, &affix, &ends],
            string(),
            vec![
                when(
                    not(call(
                        "zb_bytes_edge",
                        vec![hs.e(), affix.e(), int(0), int(i64::MAX), ends.e()],
                        boolean(),
                    )),
                    vec![ret(hs.e())],
                ),
                w.decl(call("zb_str_len", vec![affix.e()], i64())),
                total.decl(call("zb_str_len", vec![hs.e()], i64())),
                if_(
                    eq(ends.e(), int(0)),
                    vec![ret(call(
                        "zb_bytes_slice_raw",
                        vec![hs.e(), w.e(), total.e()],
                        string(),
                    ))],
                    vec![ret(call(
                        "zb_bytes_slice_raw",
                        vec![hs.e(), int(0), sub(total.e(), w.e())],
                        string(),
                    ))],
                ),
            ],
        ));
    }

    // translate: `mapped` says a table was given, which must be 256 long.
    {
        let hs = local("s", string());
        let table = local("table", string());
        let delete = local("delete", string());
        let mapped = local("mapped", i64());
        d.push(define(
            "zb_bytes_translate",
            &[&hs, &table, &delete, &mapped],
            string(),
            vec![
                when(
                    and(
                        ne(mapped.e(), int(0)),
                        ne(call("zb_str_len", vec![table.e()], i64()), int(256)),
                    ),
                    vec![fatal(
                        "ValueError",
                        text("translation table must be 256 characters long"),
                    )],
                ),
                ret(call(
                    "zb_bytes_translate_raw",
                    vec![hs.e(), table.e(), delete.e()],
                    string(),
                )),
            ],
        ));
        let from = local("from", string());
        let to = local("to", string());
        d.push(define(
            "zb_bytes_maketrans",
            &[&from, &to],
            string(),
            vec![
                when(
                    ne(
                        call("zb_str_len", vec![from.e()], i64()),
                        call("zb_str_len", vec![to.e()], i64()),
                    ),
                    vec![fatal(
                        "ValueError",
                        text("maketrans arguments must have same length"),
                    )],
                ),
                ret(call(
                    "zb_bytes_maketrans_raw",
                    vec![from.e(), to.e()],
                    string(),
                )),
            ],
        ));
    }

    // int.to_bytes(length, byteorder, signed) and int.from_bytes(bytes,
    // byteorder, signed): the byte order is the text "big" or "little".
    {
        let value = local("v", i64());
        let length = local("length", i64());
        let order = local("order", string());
        let signed = local("signed", i64());
        let hs = local("b", string());
        let big = local("big", i64());
        let made = local("made", string());
        let order_check = |order: &Local| {
            vec![when(
                and(
                    not(call("zb_str_eq", vec![order.e(), text("big")], boolean())),
                    not(call(
                        "zb_str_eq",
                        vec![order.e(), text("little")],
                        boolean(),
                    )),
                ),
                vec![fatal(
                    "ValueError",
                    text("byteorder must be either 'little' or 'big'"),
                )],
            )]
        };
        let is_big = |order: &Local| call("zb_str_eq", vec![order.e(), text("big")], boolean());
        let to_bytes = |name: &str, raw: &str, value: &Local, negative: Expr| {
            let mut to = order_check(&order);
            to.push(big.decl(cast(is_big(&order), i64())));
            to.push(when(
                lt(length.e(), int(0)),
                vec![fatal(
                    "ValueError",
                    text("length argument must be non-negative"),
                )],
            ));
            to.push(when(
                and(negative, eq(signed.e(), int(0))),
                vec![fatal(
                    "OverflowError",
                    text("can't convert negative int to unsigned"),
                )],
            ));
            to.push(made.decl(call(
                raw,
                vec![value.e(), length.e(), big.e(), signed.e()],
                string(),
            )));
            to.push(when(
                eq(made.e(), null(string())),
                vec![fatal("OverflowError", text("int too big to convert"))],
            ));
            to.push(ret(made.e()));
            define(name, &[value, &length, &order, &signed], string(), to)
        };
        d.push(to_bytes(
            "zb_int_to_bytes",
            "zb_int_to_bytes_raw",
            &value,
            lt(value.e(), int(0)),
        ));
        if policy.int_overflow.is_some() {
            let wide = local("x", any());
            let order_of_zero = call(
                "zb_wide_cmp",
                vec![wide.e(), call("zb_box_i64", vec![int(0)], any())],
                i64(),
            );
            d.push(to_bytes(
                "zb_wide_to_bytes",
                "zb_wide_bytes",
                &wide,
                lt(order_of_zero, int(0)),
            ));
            let mut from = order_check(&order);
            from.push(ret(call(
                "zb_wide_of_bytes",
                vec![hs.e(), cast(is_big(&order), i64()), signed.e()],
                any(),
            )));
            d.push(define(
                "zb_wide_from_bytes",
                &[&hs, &order, &signed],
                any(),
                from,
            ));
        }
    }

    // b % args: %d %i %c %s %x %X %o %% with an optional `-`, `0` and a
    // width. The output is built in a byte buffer.
    let fmt = local("fmt", string());
    let args = borrowed("args", anys.clone());
    let at = local("at", i64());
    let c = local("c", i64());
    let arg = local("arg", any());
    let piece = local("piece", string());
    let left = local("left", i64());
    let zero = local("zero", i64());
    let width = local("width", i64());
    let pad = local("pad", i64());
    let j = local("j", i64());
    let next_arg = || {
        vec![
            when(
                ge(at.e(), mcall(args.e(), "len", vec![], i64())),
                vec![fatal(
                    "TypeError",
                    text("not enough arguments for format string"),
                )],
            ),
            arg.set(idx(args.e(), at.e(), any())),
            at.add_assign(int(1)),
        ]
    };
    let push_str_bytes = |s: Expr| {
        // Every byte of a blob, `piece` holding it.
        vec![
            piece.set(s),
            j.decl(int(0)),
            while_(
                lt(j.e(), call("zb_str_len", vec![piece.e()], i64())),
                vec![
                    push_byte(cast(
                        call("zb_bytes_at", vec![piece.e(), j.e()], i64()),
                        u8(),
                    )),
                    j.add_assign(int(1)),
                ],
            ),
        ]
    };
    // Zeros pad numbers alone.
    let zeros = || {
        let of_text = [97, 98, 99, 114, 115];
        of_text
            .into_iter()
            .fold(ne(zero.e(), int(0)), |all, conversion| {
                and(all, ne(c.e(), int(conversion)))
            })
    };
    let padded = |body: Vec<Stmt>| {
        // `piece` is set by `body`; pad it to `width` per the flags.
        let mut s = body;
        s.push(pad.set(sub(width.e(), call("zb_str_len", vec![piece.e()], i64()))));
        s.push(when(
            and(gt(pad.e(), int(0)), eq(left.e(), int(0))),
            vec![
                // A sign goes before the zeros.
                when(
                    and(
                        zeros(),
                        eq(call("zb_bytes_at", vec![piece.e(), int(0)], i64()), int(45)),
                    ),
                    vec![
                        push_byte(cast(int(45), u8())),
                        piece.set(call(
                            "zb_str_substring",
                            vec![
                                piece.e(),
                                int(1),
                                call("zb_str_len", vec![piece.e()], i64()),
                            ],
                            string(),
                        )),
                    ],
                ),
                j.decl(int(0)),
                while_(
                    lt(j.e(), pad.e()),
                    vec![
                        push_byte(cast(if_expr(zeros(), int(48), int(32)), u8())),
                        j.add_assign(int(1)),
                    ],
                ),
            ],
        ));
        s.extend(push_str_bytes(piece.e()));
        s.push(when(
            and(gt(pad.e(), int(0)), ne(left.e(), int(0))),
            vec![
                j.decl(int(0)),
                while_(
                    lt(j.e(), pad.e()),
                    vec![push_byte(cast(int(32), u8())), j.add_assign(int(1))],
                ),
            ],
        ));
        s
    };
    let decimal_arg = || {
        call(
            "zb_any_digits",
            vec![call("zb_any_pct_int", vec![arg.e()], any()), int(10)],
            string(),
        )
    };
    let digits_arg = |conversion: &str, radix: i64| {
        let whole = call("zb_any_pct_integer", vec![arg.e(), text(conversion)], any());
        call("zb_any_digits", vec![whole, int(radix)], string())
    };
    d.push(define(
        "zb_bytes_format",
        &[&fmt, &args],
        string(),
        vec![
            out.decl(list(Vec::new(), bytes_buf.clone())),
            n.decl(call("zb_str_len", vec![fmt.e()], i64())),
            at.decl(int(0)),
            arg.decl(null(any())),
            piece.decl(text("")),
            i.decl(int(0)),
            while_(
                lt(i.e(), n.e()),
                vec![
                    c.decl(call("zb_bytes_at", vec![fmt.e(), i.e()], i64())),
                    i.add_assign(int(1)),
                    if_(
                        ne(c.e(), int(37)),
                        vec![push_byte(cast(c.e(), u8()))],
                        vec![
                            // Flags and width.
                            left.decl(int(0)),
                            zero.decl(int(0)),
                            width.decl(int(0)),
                            c.set(call("zb_bytes_at", vec![fmt.e(), i.e()], i64())),
                            while_(
                                or(eq(c.e(), int(45)), eq(c.e(), int(48))),
                                vec![
                                    when(eq(c.e(), int(45)), vec![left.set(int(1))]),
                                    when(eq(c.e(), int(48)), vec![zero.set(int(1))]),
                                    i.add_assign(int(1)),
                                    c.set(call("zb_bytes_at", vec![fmt.e(), i.e()], i64())),
                                ],
                            ),
                            while_(
                                and(ge(c.e(), int(48)), le(c.e(), int(57))),
                                vec![
                                    width.set(add(mul(width.e(), int(10)), sub(c.e(), int(48)))),
                                    i.add_assign(int(1)),
                                    c.set(call("zb_bytes_at", vec![fmt.e(), i.e()], i64())),
                                ],
                            ),
                            i.add_assign(int(1)),
                            if_(
                                eq(c.e(), int(37)),
                                vec![push_byte(cast(int(37), u8()))],
                                vec![if_(
                                    or(eq(c.e(), int(100)), eq(c.e(), int(105))),
                                    {
                                        let mut s = next_arg();
                                        s.extend(padded(vec![piece.set(decimal_arg())]));
                                        s
                                    },
                                    vec![if_(
                                        eq(c.e(), int(99)),
                                        {
                                            let mut s = next_arg();
                                            s.push(v.decl(call(
                                                "zb_any_as_i64",
                                                vec![arg.e()],
                                                i64(),
                                            )));
                                            s.push(when(
                                                or(lt(v.e(), int(0)), gt(v.e(), int(255))),
                                                vec![fatal(
                                                    "OverflowError",
                                                    text("%c arg not in range(256)"),
                                                )],
                                            ));
                                            s.push(push_byte(cast(v.e(), u8())));
                                            s
                                        },
                                        vec![if_(
                                            or(eq(c.e(), int(120)), eq(c.e(), int(88))),
                                            {
                                                let mut s = next_arg();
                                                s.extend(padded(vec![
                                                    piece.set(digits_arg("%x", 16)),
                                                    when(
                                                        eq(c.e(), int(88)),
                                                        vec![piece.set(call(
                                                            "zb_str_upper",
                                                            vec![piece.e()],
                                                            string(),
                                                        ))],
                                                    ),
                                                ]));
                                                s
                                            },
                                            vec![if_(
                                                eq(c.e(), int(111)),
                                                {
                                                    let mut s = next_arg();
                                                    s.extend(padded(vec![
                                                        piece.set(digits_arg("%o", 8)),
                                                    ]));
                                                    s
                                                },
                                                vec![if_(
                                                    eq(c.e(), int(115)),
                                                    {
                                                        let mut s = next_arg();
                                                        s.extend(padded(vec![piece.set(call(
                                                            "zb_any_as_bytes",
                                                            vec![arg.e()],
                                                            string(),
                                                        ))]));
                                                        s
                                                    },
                                                    vec![fatal(
                                                        "ValueError",
                                                        text("unsupported format character"),
                                                    )],
                                                )],
                                            )],
                                        )],
                                    )],
                                )],
                            ),
                        ],
                    ),
                ],
            ),
            when(
                lt(at.e(), mcall(args.e(), "len", vec![], i64())),
                vec![fatal(
                    "TypeError",
                    text("not all arguments converted during bytes formatting"),
                )],
            ),
            ret(bytes_of_buffer()),
        ],
    ));

    // Files: [path, mode, buffer].
    let path = local("path", string());
    let mode = local("mode", string());
    let flags = local("flags", i64());
    let f = borrowed("f", anys.clone());
    let record = local("record", anys.clone());
    let buffer = local("buffer", bytes_buf.clone());
    // Text written is only copied into the buffer: the caller's to free.
    let written = borrowed("data", string());
    let mode_len = local("mode_len", i64());
    // `r+`: opened to read and write what is there.
    let updates = local("updates", boolean());
    let held = local("held", string());
    d.push(define(
        "zb_file_open",
        &[&path, &mode],
        anys.clone(),
        vec![
            flags.decl(int(TEXT)),
            mode_len.decl(call("zb_str_len", vec![mode.e()], i64())),
            block_of(for_range(
                &i,
                int(0),
                mode_len.e(),
                vec![
                    c.decl(call("zb_bytes_at", vec![mode.e(), i.e()], i64())),
                    when(
                        eq(c.e(), int(114)),
                        vec![flags.set(bitor(flags.e(), int(READ)))],
                    ),
                    when(
                        eq(c.e(), int(119)),
                        vec![flags.set(bitor(flags.e(), int(WRITE)))],
                    ),
                    when(
                        eq(c.e(), int(97)),
                        vec![flags.set(bitor(flags.e(), int(APPEND)))],
                    ),
                    when(
                        eq(c.e(), int(43)),
                        vec![flags.set(bitor(flags.e(), int(PLUS)))],
                    ),
                    when(
                        eq(c.e(), int(98)),
                        vec![flags.set(bitand(flags.e(), int(!TEXT)))],
                    ),
                ],
            )),
            when(
                eq(bitand(flags.e(), int(READ | WRITE | APPEND)), int(0)),
                vec![fatal("ValueError", text("invalid mode"))],
            ),
            updates.decl(eq(bitand(flags.e(), int(READ | PLUS)), int(READ | PLUS))),
            // `a+` is rewritten whole when it closes, so it is not
            // appended to then.
            when(
                eq(bitand(flags.e(), int(APPEND | PLUS)), int(APPEND | PLUS)),
                vec![flags.set(bitor(bitand(flags.e(), int(!APPEND)), int(WRITE | AT_END)))],
            ),
            // `w` starts empty and `a+` is read below.
            when(
                ne(bitand(flags.e(), int(WRITE)), int(0)),
                vec![flags.set(bitor(flags.e(), int(LOADED)))],
            ),
            when(
                ne(bitand(flags.e(), int(PLUS)), int(0)),
                vec![flags.set(bitor(bitand(flags.e(), int(!PLUS)), int(READ | WRITE)))],
            ),
            when(
                and(
                    or(
                        updates.e(),
                        eq(bitand(flags.e(), int(WRITE | APPEND)), int(0)),
                    ),
                    eq(call("zb_file_exists", vec![path.e()], i64()), int(0)),
                ),
                vec![fatal("FileNotFoundError", path.e())],
            ),
            record.decl(list(Vec::new(), anys.clone())),
            expr(mcall(
                record.e(),
                "push",
                vec![call("zb_box_str", vec![path.e()], any())],
                unit(),
            )),
            expr(mcall(
                record.e(),
                "push",
                vec![call("zb_box_i64", vec![flags.e()], any())],
                unit(),
            )),
            expr(mcall(
                record.e(),
                "push",
                vec![call(
                    "zb_list_box_u8",
                    vec![list(Vec::new(), bytes_buf.clone())],
                    any(),
                )],
                unit(),
            )),
            expr(mcall(
                record.e(),
                "push",
                vec![call("zb_box_i64", vec![int(0)], any())],
                unit(),
            )),
            // `r+` and `a+` write into what the file holds.
            when(
                or(
                    updates.e(),
                    and(
                        ne(bitand(flags.e(), int(AT_END)), int(0)),
                        ne(call("zb_file_exists", vec![path.e()], i64()), int(0)),
                    ),
                ),
                vec![
                    held.decl(call("zb_file_read_raw", vec![path.e()], string())),
                    when(
                        eq(held.e(), null(string())),
                        vec![fatal("FileNotFoundError", path.e())],
                    ),
                    expr(call("zb_file_fill", vec![record.e(), held.e()], unit())),
                    set_idx(
                        record.e(),
                        int(1),
                        call("zb_box_i64", vec![bitor(flags.e(), int(LOADED))], any()),
                    ),
                    when(
                        updates.e(),
                        vec![set_idx(
                            record.e(),
                            int(3),
                            call("zb_box_i64", vec![int(0)], any()),
                        )],
                    ),
                ],
            ),
            ret(record.e()),
        ],
    ));
    // io.StringIO(initial): a file that is its buffer, read and written
    // in memory; `getvalue()` is the buffer as text.
    let make_memory = |initial: Option<Expr>| {
        let mut buffer_items = vec![
            record.decl(list(Vec::new(), anys.clone())),
            expr(mcall(
                record.e(),
                "push",
                vec![call("zb_box_str", vec![text("")], any())],
                unit(),
            )),
            expr(mcall(
                record.e(),
                "push",
                vec![call(
                    "zb_box_i64",
                    vec![int(READ | WRITE | MEMORY | TEXT)],
                    any(),
                )],
                unit(),
            )),
            expr(mcall(
                record.e(),
                "push",
                vec![call(
                    "zb_list_box_u8",
                    vec![list(Vec::new(), bytes_buf.clone())],
                    any(),
                )],
                unit(),
            )),
            expr(mcall(
                record.e(),
                "push",
                vec![call("zb_box_i64", vec![int(0)], any())],
                unit(),
            )),
        ];
        // The initial text fills the buffer; the position stays at 0.
        if let Some(initial) = initial {
            buffer_items.push(expr(call(
                "zb_file_write",
                vec![record.e(), initial],
                unit(),
            )));
            buffer_items.push(set_idx(
                record.e(),
                int(3),
                call("zb_box_i64", vec![int(0)], any()),
            ));
        }
        buffer_items.push(ret(record.e()));
        buffer_items
    };
    d.push(define(
        "zb_stringio_empty",
        &[],
        anys.clone(),
        make_memory(None),
    ));
    d.push(define(
        "zb_stringio_new",
        &[&written],
        anys.clone(),
        make_memory(Some(written.e())),
    ));
    let file_flags = || call("zb_box_get_i64", vec![idx(f.e(), int(1), any())], i64());
    let file_path = || call("zb_box_get_str", vec![idx(f.e(), int(0), any())], string());
    let file_buffer = || {
        call(
            "zb_unbox_list_raw_u8",
            vec![idx(f.e(), int(2), any())],
            bytes_buf.clone(),
        )
    };
    let file_pos = || call("zb_box_get_i64", vec![idx(f.e(), int(3), any())], i64());
    let set_pos = |v: Expr| set_idx(f.e(), int(3), call("zb_box_i64", vec![v], any()));
    let set_flags = |v: Expr| set_idx(f.e(), int(1), call("zb_box_i64", vec![v], any()));
    let closed_check = || {
        when(
            ne(bitand(file_flags(), int(CLOSED)), int(0)),
            vec![fatal("ValueError", text("I/O operation on closed file"))],
        )
    };
    let pos = local("pos", i64());
    let end = local("end", i64());
    let count = local("count", i64());
    let loaded = local("loaded", string());
    let old_len = local("old_len", i64());
    // A write into the buffer; anything but an open file to write to is
    // told apart out of line.
    let state = local("state", i64());
    d.push(define(
        "zb_file_write",
        &[&f, &written],
        unit(),
        vec![
            state.decl(file_flags()),
            if_(
                and(
                    eq(
                        bitand(state.e(), int(CLOSED | STDOUT | STDERR | AT_END)),
                        int(0),
                    ),
                    ne(bitand(state.e(), int(WRITE | APPEND)), int(0)),
                ),
                vec![expr(call("zb_file_fill", vec![f.e(), written.e()], unit()))],
                vec![expr(call(
                    "zb_file_write_other",
                    vec![f.e(), written.e()],
                    unit(),
                ))],
            ),
            ret_void(),
        ],
    ));
    // A write to a closed file or one opened to read, which fail, to one
    // of the process's own streams, or to the end of a file.
    d.push(define_cold(
        "zb_file_write_other",
        &[&f, &written],
        unit(),
        vec![
            closed_check(),
            if_(
                ne(bitand(file_flags(), int(STDOUT)), int(0)),
                vec![expr(call("zb_print", vec![written.e()], unit()))],
                vec![if_(
                    ne(bitand(file_flags(), int(STDERR)), int(0)),
                    vec![expr(call("zb_eprint", vec![written.e()], unit()))],
                    vec![if_(
                        ne(bitand(file_flags(), int(AT_END)), int(0)),
                        vec![
                            set_pos(mcall(file_buffer(), "len", vec![], i64())),
                            expr(call("zb_file_fill", vec![f.e(), written.e()], unit())),
                        ],
                        vec![fatal("UnsupportedOperation", text("not writable"))],
                    )],
                )],
            ),
            ret_void(),
        ],
    ));
    // The bytes into the buffer at the position, unchecked: what a write
    // does once allowed, and how a disk file's contents are loaded.
    d.push(define(
        "zb_file_fill",
        &[&f, &written],
        unit(),
        vec![
            buffer.decl(file_buffer()),
            n.decl(call("zb_str_len", vec![written.e()], i64())),
            old_len.decl(mcall(buffer.e(), "len", vec![], i64())),
            pos.decl(file_pos()),
            // Room for the bytes past the end, then the copy at the
            // position; the position moves past what was written.
            end.decl(add(pos.e(), n.e())),
            when(
                gt(end.e(), old_len.e()),
                vec![expr(mcall(
                    buffer.e(),
                    "resize_filled",
                    vec![end.e(), int(0)],
                    unit(),
                ))],
            ),
            expr(call(
                "zb_bytes_copy_out",
                vec![written.e(), add(fld(buffer.e(), "data", i64()), pos.e())],
                i64(),
            )),
            set_pos(end.e()),
            ret_void(),
        ],
    ));
    d.push(define(
        "zb_file_getvalue",
        &[&f],
        string(),
        vec![
            closed_check(),
            ret(call("zb_bytes_from_buffer", vec![file_buffer()], string())),
        ],
    ));
    // A file as a dynamic value: the record under the file tag, which
    // the box then shares with whoever holds the record.
    let carried = kept("f", anys.clone());
    d.push(define(
        "zb_file_box",
        &[&carried],
        any(),
        vec![ret(call(
            "zb_box_list_raw_any",
            vec![carried.e(), int32(FILE_TAG as i32)],
            any(),
        ))],
    ));
    let x = local("x", any());
    d.push(define(
        "zb_file_unbox",
        &[&x],
        anys.clone(),
        vec![
            when(
                ne(
                    cast(call("zb_box_tag", vec![x.e()], i32()), i64()),
                    int(FILE_TAG),
                ),
                vec![fatal("TypeError", text("expected a file"))],
            ),
            ret(call("zb_unbox_list_raw_any", vec![x.e()], anys.clone())),
        ],
    ));
    // Whether a boxed file reads text, for the dynamic method arms.
    d.push(define(
        "zb_file_is_text",
        &[&x],
        boolean(),
        vec![ret(ne(
            bitand(
                call(
                    "zb_box_get_i64",
                    vec![idx(
                        call("zb_unbox_list_raw_any", vec![x.e()], anys.clone()),
                        int(1),
                        any(),
                    )],
                    i64(),
                ),
                int(TEXT),
            ),
            int(0),
        ))],
    ));
    // A disk file is read into the buffer once, on the first read;
    // reads then take from the position, `count` bytes or the rest.
    let load = || {
        when(
            eq(bitand(file_flags(), int(MEMORY | LOADED)), int(0)),
            vec![
                loaded.decl(call("zb_file_read_raw", vec![file_path()], string())),
                when(
                    eq(loaded.e(), null(string())),
                    vec![fatal("FileNotFoundError", file_path())],
                ),
                set_pos(int(0)),
                expr(call("zb_file_fill", vec![f.e(), loaded.e()], unit())),
                set_pos(int(0)),
                set_flags(bitor(file_flags(), int(LOADED))),
            ],
        )
    };
    let read_body = |count: Expr| {
        vec![
            closed_check(),
            when(
                eq(bitand(file_flags(), int(READ)), int(0)),
                vec![fatal("UnsupportedOperation", text("not readable"))],
            ),
            load(),
            buffer.decl(file_buffer()),
            pos.decl(file_pos()),
            n.decl(mcall(buffer.e(), "len", vec![], i64())),
            end.decl(n.e()),
            when(
                and(
                    ge(count.clone(), int(0)),
                    lt(add(pos.e(), count.clone()), n.e()),
                ),
                vec![end.set(add(pos.e(), count))],
            ),
            when(gt(pos.e(), end.e()), vec![pos.set(end.e())]),
            set_pos(end.e()),
            ret(call(
                "zb_bytes_from_buffer_range",
                vec![buffer.e(), pos.e(), end.e()],
                string(),
            )),
        ]
    };
    d.push(define("zb_file_read", &[&f], string(), read_body(int(-1))));
    d.push(define(
        "zb_file_read_n",
        &[&f, &count],
        string(),
        read_body(count.e()),
    ));
    // The next line, with its newline, or "" at the end.
    d.push(define(
        "zb_file_readline",
        &[&f],
        string(),
        vec![
            closed_check(),
            when(
                eq(bitand(file_flags(), int(READ)), int(0)),
                vec![fatal("UnsupportedOperation", text("not readable"))],
            ),
            load(),
            buffer.decl(file_buffer()),
            pos.decl(file_pos()),
            n.decl(mcall(buffer.e(), "len", vec![], i64())),
            end.decl(pos.e()),
            while_(
                and(
                    lt(end.e(), n.e()),
                    ne(cast(idx(buffer.e(), end.e(), u8()), i64()), int(10)),
                ),
                vec![end.set(add(end.e(), int(1)))],
            ),
            when(lt(end.e(), n.e()), vec![end.set(add(end.e(), int(1)))]),
            set_pos(end.e()),
            ret(call(
                "zb_bytes_from_buffer_range",
                vec![buffer.e(), pos.e(), end.e()],
                string(),
            )),
        ],
    ));
    // tell, seek and truncate act on the position in the buffer.
    let offset = local("offset", i64());
    let whence = local("whence", i64());
    let target = local("target", i64());
    let given = local("given", i64());
    d.push(define(
        "zb_file_tell",
        &[&f],
        i64(),
        vec![closed_check(), ret(file_pos())],
    ));
    d.push(define(
        "zb_file_seek",
        &[&f, &offset, &whence],
        i64(),
        vec![
            closed_check(),
            load(),
            buffer.decl(file_buffer()),
            when(
                or(lt(whence.e(), int(0)), gt(whence.e(), int(2))),
                vec![fatal(
                    "ValueError",
                    text("invalid whence, should be 0, 1 or 2"),
                )],
            ),
            target.decl(offset.e()),
            when(
                eq(whence.e(), int(1)),
                vec![target.set(add(file_pos(), offset.e()))],
            ),
            when(
                eq(whence.e(), int(2)),
                vec![target.set(add(mcall(buffer.e(), "len", vec![], i64()), offset.e()))],
            ),
            when(
                lt(target.e(), int(0)),
                vec![fatal(
                    "ValueError",
                    add(
                        text("negative seek value "),
                        call("zb_str_of_int", vec![target.e()], string()),
                    ),
                )],
            ),
            set_pos(target.e()),
            ret(target.e()),
        ],
    ));
    // truncate(size): `given` says a size was passed, else the position.
    d.push(define(
        "zb_file_truncate",
        &[&f, &offset, &given],
        i64(),
        vec![
            closed_check(),
            load(),
            buffer.decl(file_buffer()),
            target.decl(file_pos()),
            when(ne(given.e(), int(0)), vec![target.set(offset.e())]),
            when(
                lt(target.e(), int(0)),
                vec![fatal(
                    "ValueError",
                    add(
                        text("negative size value "),
                        call("zb_str_of_int", vec![target.e()], string()),
                    ),
                )],
            ),
            when(
                lt(target.e(), mcall(buffer.e(), "len", vec![], i64())),
                vec![expr(mcall(
                    buffer.e(),
                    "truncate",
                    vec![target.e()],
                    unit(),
                ))],
            ),
            ret(target.e()),
        ],
    ));
    // readable, writable and seekable, which closed files refuse.
    for (name, mask) in [
        ("zb_file_readable", READ),
        ("zb_file_writable", WRITE | APPEND),
        ("zb_file_seekable", -1),
    ] {
        d.push(define(
            name,
            &[&f],
            boolean(),
            vec![
                closed_check(),
                ret(if mask < 0 {
                    ne(int(0), int(1))
                } else {
                    ne(bitand(file_flags(), int(mask)), int(0))
                }),
            ],
        ));
    }
    d.push(define(
        "zb_file_closed",
        &[&f],
        boolean(),
        vec![ret(ne(bitand(file_flags(), int(CLOSED)), int(0)))],
    ));
    // A file made by `open` has the path it was opened with; one that
    // is only its buffer has no name.
    d.push(define(
        "zb_file_name",
        &[&f],
        string(),
        vec![
            when(
                ne(bitand(file_flags(), int(MEMORY)), int(0)),
                vec![fatal(
                    "AttributeError",
                    text("'_io.StringIO' object has no attribute 'name'"),
                )],
            ),
            ret(file_path()),
        ],
    ));
    d.push(define(
        "zb_file_close",
        &[&f],
        unit(),
        vec![
            when(
                ne(bitand(file_flags(), int(CLOSED)), int(0)),
                vec![ret_void()],
            ),
            flags.decl(file_flags()),
            when(
                and(
                    ne(bitand(flags.e(), int(WRITE | APPEND)), int(0)),
                    eq(bitand(flags.e(), int(MEMORY)), int(0)),
                ),
                vec![
                    buffer.decl(file_buffer()),
                    when(
                        lt(
                            call(
                                "zb_file_write_raw",
                                vec![
                                    file_path(),
                                    call("zb_bytes_from_buffer", vec![buffer.e()], string()),
                                    bitand(flags.e(), int(APPEND)),
                                ],
                                i64(),
                            ),
                            int(0),
                        ),
                        vec![fatal("OSError", add(text("cannot write "), file_path()))],
                    ),
                ],
            ),
            set_idx(
                f.e(),
                int(1),
                call("zb_box_i64", vec![bitor(flags.e(), int(CLOSED))], any()),
            ),
            ret_void(),
        ],
    ));
    // int(s) and float(s): the parse, or the ValueError Python raises.
    let s = local("s", string());
    // A number's text without the underscores between its digits.
    d.push(define(
        "zb_str_undivided",
        &[&s],
        string(),
        vec![
            when(
                lt(
                    call("zb_str_index_of", vec![s.e(), text("_")], i64()),
                    int(0),
                ),
                vec![ret(s.e())],
            ),
            ret(call(
                "zb_str_replace",
                vec![s.e(), text("_"), text("")],
                string(),
            )),
        ],
    ));
    d.push(define(
        "zb_int_of_str",
        &[&s],
        i64(),
        vec![
            when(
                eq(call("zb_str_is_int_literal", vec![s.e()], i64()), int(0)),
                vec![fatal(
                    "ValueError",
                    add(
                        text("invalid literal for int() with base 10: "),
                        call("zb_str_repr", vec![s.e()], string()),
                    ),
                )],
            ),
            ret(parsed(policy, s.e())),
        ],
    ));
    d.push(define(
        "zb_float_of_str",
        &[&s],
        f64(),
        vec![
            when(
                and(
                    eq(call("zb_str_is_float_literal", vec![s.e()], i64()), int(0)),
                    eq(call("zb_str_is_int_literal", vec![s.e()], i64()), int(0)),
                ),
                vec![fatal(
                    "ValueError",
                    add(
                        text("could not convert string to float: "),
                        call("zb_str_repr", vec![s.e()], string()),
                    ),
                )],
            ),
            ret(parsed_float(s.e())),
        ],
    ));
    // eval(s) of a number; the frontend handles the names it knows first.
    d.push(define(
        "zb_eval_literal",
        &[&s],
        any(),
        vec![
            when(
                ne(call("zb_str_is_int_literal", vec![s.e()], i64()), int(0)),
                vec![ret(call("zb_box_i64", vec![parsed(policy, s.e())], any()))],
            ),
            when(
                ne(call("zb_str_is_float_literal", vec![s.e()], i64()), int(0)),
                vec![ret(call("zb_box_f64", vec![parsed_float(s.e())], any()))],
            ),
            fatal(
                "NameError",
                add(add(text("name '"), s.e()), text("' is not defined")),
            ),
            ret(null(any())),
        ],
    ));

    // sys.stdout and sys.stderr. The target is null while a stream is the
    // process's own; else the file record that stands in for it. The
    // process's own is a file record too, made when the program asks.
    let target = local("zb_stdout_target", any());
    let own_out = local("zb_stdout_own", any());
    let err_target = local("zb_stderr_target", any());
    for global in [&target, &own_out, &err_target] {
        d.push(global_var(global.name, any()));
    }
    let name = local("name", string());
    let flag = local("flag", i64());
    d.push(define_cold(
        "zb_std_stream",
        &[&name, &flag],
        any(),
        vec![ret(call(
            "zb_file_box",
            vec![list(
                vec![
                    call("zb_box_str", vec![name.e()], any()),
                    call(
                        "zb_box_i64",
                        vec![bitor(flag.e(), int(WRITE | TEXT))],
                        any(),
                    ),
                    call(
                        "zb_list_box_u8",
                        vec![list(Vec::new(), bytes_buf.clone())],
                        any(),
                    ),
                    call("zb_box_i64", vec![int(0)], any()),
                ],
                anys.clone(),
            )],
            any(),
        ))],
    ));
    // The file is kept in the global for as long as it is the target.
    let redirect = kept("x", any());
    let raw = |x: Expr| call("zb_unbox_list_raw_any", vec![x], anys.clone());
    let checked = |own: i64| {
        vec![
            when(
                ne(
                    call("zb_any_kind", vec![redirect.e()], i64()),
                    int(crate::FILE_TAG >> 8),
                ),
                vec![fatal(
                    "TypeError",
                    text("a standard stream can only be replaced by a file"),
                )],
            ),
            // The process's own stream put back.
            when(
                ne(
                    bitand(
                        call(
                            "zb_box_get_i64",
                            vec![idx(raw(redirect.e()), int(1), any())],
                            i64(),
                        ),
                        int(own),
                    ),
                    int(0),
                ),
                vec![
                    if own == STDOUT { &target } else { &err_target }.set(null(any())),
                    ret_void(),
                ],
            ),
        ]
    };
    for (setter, var, own) in [
        ("zb_set_stdout", &target, STDOUT),
        ("zb_set_stderr", &err_target, STDERR),
    ] {
        d.push(define_cold(
            setter,
            &[&redirect],
            unit(),
            vec![
                when(ne(redirect.e(), null(any())), checked(own)),
                var.set(redirect.e()),
                ret_void(),
            ],
        ));
    }
    d.push(define("zb_stdout_file", &[], any(), vec![ret(target.e())]));
    d.push(define_cold(
        "zb_get_stdout",
        &[],
        anys.clone(),
        vec![
            when(ne(target.e(), null(any())), vec![ret(raw(target.e()))]),
            when(
                eq(own_out.e(), null(any())),
                vec![own_out.set(call(
                    "zb_std_stream",
                    vec![text("<stdout>"), int(STDOUT)],
                    any(),
                ))],
            ),
            ret(raw(own_out.e())),
        ],
    ));
    d.push(define_cold(
        "zb_get_stderr",
        &[],
        anys.clone(),
        vec![
            when(
                eq(err_target.e(), null(any())),
                vec![err_target.set(call(
                    "zb_std_stream",
                    vec![text("<stderr>"), int(STDERR)],
                    any(),
                ))],
            ),
            ret(raw(err_target.e())),
        ],
    ));
    // sys.stdin: a file holding all there is to read, read when the
    // program first asks for it. `input()` takes its lines from it then.
    let stdin_file = local("zb_stdin_own", any());
    d.push(global_var(stdin_file.name, any()));
    d.push(define_cold(
        "zb_get_stdin",
        &[],
        anys.clone(),
        vec![
            when(
                eq(stdin_file.e(), null(any())),
                vec![stdin_file.set(call(
                    "zb_file_box",
                    vec![call(
                        "zb_stringio_new",
                        vec![call("zb_stdin_rest", vec![], string())],
                        anys.clone(),
                    )],
                    any(),
                ))],
            ),
            ret(raw(stdin_file.e())),
        ],
    ));
    d.push(define(
        "zb_stdin_file",
        &[],
        any(),
        vec![ret(stdin_file.e())],
    ));
    let read = local("read", string());
    d.push(define_cold(
        "zb_stdin_line",
        &[],
        string(),
        vec![
            read.decl(call(
                "zb_file_readline",
                vec![raw(stdin_file.e())],
                string(),
            )),
            when(
                eq(read.e(), text("")),
                vec![fatal("EOFError", text("EOF when reading a line"))],
            ),
            ret(call(
                "zb_str_rstrip_chars",
                vec![read.e(), text("\n")],
                string(),
            )),
        ],
    ));
    let line = borrowed("line", string());
    d.push(define(
        "zb_stdout_capture",
        &[&line],
        unit(),
        vec![
            expr(call(
                "zb_file_write",
                vec![
                    call("zb_unbox_list_raw_any", vec![target.e()], anys.clone()),
                    line.e(),
                ],
                unit(),
            )),
            ret_void(),
        ],
    ));

    // os.path.exists(path)
    let path = local("path", string());
    d.push(define(
        "zb_path_exists",
        &[&path],
        boolean(),
        vec![ret(ne(
            call("zb_file_exists", vec![path.e()], i64()),
            int(0),
        ))],
    ));

    // os.remove(path)
    d.push(define(
        "zb_file_remove",
        &[&path],
        unit(),
        vec![when(
            lt(call("zb_file_remove_raw", vec![path.e()], i64()), int(0)),
            vec![fatal("FileNotFoundError", path.e())],
        )],
    ));
    d
}
