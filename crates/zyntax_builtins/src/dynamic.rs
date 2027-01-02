//! Dynamic values. An `Any` is a box with a type tag; the low byte of
//! the tag is the category (0 none, 1 bool, 2 signed int, 3 unsigned
//! int, 4 float, 5 string, 255 custom) and, for a boxed list or tuple,
//! the kind sits in the byte above. Every operation switches on the
//! category and then does what the typed code does.

use crate::bigval::{self, BIG, is_big};
use crate::build::*;
use crate::bytes::BYTES;
use crate::foreign::is_foreign;
use crate::{
    DICT_TAG, FILE_TAG, FUNC_TAG, GEN_TAG, INSTANCE_KIND_BASE, Kind, Policy, SET_TAG, TUPLE_TAG,
    list_of,
};
use zyntax_typed_ast::TypeId;

pub(crate) const NONE: i64 = 0;
pub(crate) const BOOL: i64 = 1;
pub(crate) const INT: i64 = 2;
pub(crate) const UINT: i64 = 3;
pub(crate) const FLOAT: i64 = 4;
pub(crate) const STR: i64 = 5;
pub(crate) const CUSTOM: i64 = 255;
/// The whole tag of a box of the width its category's readers assume:
/// the width in the byte above the category.
pub(crate) const I64_TAG: i64 = (4 << 8) | INT;
pub(crate) const F64_TAG: i64 = (4 << 8) | FLOAT;

fn tag(x: Expr) -> Expr {
    cast(call("zb_box_tag", vec![x], i32()), i64())
}
pub(crate) fn category(x: Expr) -> Expr {
    call("zb_any_category", vec![x], i64())
}
fn kind(x: Expr) -> Expr {
    call("zb_any_kind", vec![x], i64())
}
fn type_name(x: Expr) -> Expr {
    call("zb_any_type", vec![x], string())
}
fn box_i64(v: Expr) -> Expr {
    call("zb_box_i64", vec![v], any())
}
fn box_f64(v: Expr) -> Expr {
    call("zb_box_f64", vec![v], any())
}
fn box_str(v: Expr) -> Expr {
    call("zb_box_str", vec![v], any())
}
fn box_bytes(v: Expr) -> Expr {
    call("zb_box_bytes", vec![v], any())
}
fn get_i64(x: Expr) -> Expr {
    call("zb_box_get_i64", vec![x], i64())
}
fn get_f64(x: Expr) -> Expr {
    call("zb_box_get_f64", vec![x], f64())
}
/// The payload of a box whose tag has been read: the width is known,
/// and the read is two loads.
fn payload_i64(x: Expr) -> Expr {
    call("zb_box_payload_i64", vec![x], i64())
}
fn payload_f64(x: Expr) -> Expr {
    call("zb_box_payload_f64", vec![x], f64())
}
fn payload_bool(x: Expr) -> Expr {
    call("zb_box_payload_bool", vec![x], i32())
}
/// A bool box's value; the box has been checked to be one.
fn get_bool(x: Expr) -> Expr {
    ne(payload_bool(x), int32(0))
}
fn get_str(x: Expr) -> Expr {
    call("zb_box_get_str", vec![x], string())
}
fn is_number(cat: Expr) -> Expr {
    call("zb_is_number", vec![cat], boolean())
}
fn number_f64(x: Expr, cat: Expr) -> Expr {
    call("zb_number_f64", vec![x, cat], f64())
}
fn number_i64(x: Expr, cat: Expr) -> Expr {
    call("zb_number_i64", vec![x, cat], i64())
}
fn str_eq(a: Expr, b: Expr) -> Expr {
    call("zb_str_eq", vec![a, b], boolean())
}
fn is(cat: &Local, c: i64) -> Expr {
    eq(cat.e(), int(c))
}
fn is_int(cat: &Local) -> Expr {
    or(is(cat, INT), is(cat, UINT))
}
/// `then` where `cond`, which asks about an int past 64 bits, in a language
/// that has them.
fn when_big(policy: &Policy, cond: Expr, then: Vec<Stmt>) -> Stmt {
    if policy.int_overflow.is_some() {
        when(cond, then)
    } else {
        when(bool(false), vec![])
    }
}
/// Whether `a` and `b` are numbers, one of them an int past 64 bits. The
/// call is made only for such an int.
fn wide_numbers(a: &Local, b: &Local) -> Expr {
    and(
        or(is_big(a.e()), is_big(b.e())),
        call("zb_wide_takes", vec![a.e(), b.e()], boolean()),
    )
}
/// The OverflowError of an int past 64 bits read as a machine int.
fn past_word() -> Stmt {
    expr(call("zb_int_overflow", Vec::new(), unit()))
}
fn is_integral(cat: &Local) -> Expr {
    or(is(cat, BOOL), is_int(cat))
}
/// Whether a custom-category box holds an instance of a frontend class.
pub(crate) fn is_instance(x: Expr) -> Expr {
    and(
        ge(kind(x.clone()), int(INSTANCE_KIND_BASE)),
        lt(kind(x), int(crate::lists::SHAPE_KIND_BASE)),
    )
}

/// A boxed list whose elements are a tuple shape the frontend
/// registered; its elements are reached through the frontend's hooks.
fn is_shaped(x: Expr) -> Expr {
    and(
        eq(category(x.clone()), int(CUSTOM)),
        ge(kind(x), int(crate::lists::SHAPE_KIND_BASE)),
    )
}

/// A boxed dict or set of a shape the frontend registered, whose
/// operations are the frontend's hooks; of its dicts, or its sets.
/// A box's kind names none of these unless its category is custom: the
/// byte above another category is a width.
fn is_keyed(x: Expr) -> Expr {
    call("zb_any_is_keyed", vec![x], boolean())
}
fn is_keyed_dict(x: Expr) -> Expr {
    call("zb_any_is_keyed_dict", vec![x], boolean())
}
fn is_keyed_set(x: Expr) -> Expr {
    call("zb_any_is_keyed_set", vec![x], boolean())
}
/// Two boxes that are sets, at least one of a shape the frontend
/// registered: an operation on them is the frontend's hook.
/// Asked only of two custom-category boxes, and out of line, so the
/// number paths of the operators it guards stay as short as they were.
fn keyed_set_pair(a: Expr, b: Expr) -> Expr {
    call("zb_any_keyed_set_pair", vec![a, b], boolean())
}

fn shaped_items(x: Expr, anys: zyntax_typed_ast::Type) -> Expr {
    call("zb_hook_shaped_items", vec![x], anys)
}

/// The instance hooks as the frontend that defines them declares them.
pub(crate) fn extern_instance_hooks() -> Vec<Decl> {
    vec![
        extern_fn("zb_hook_instance_str", &[("x", any())], string(), None),
        extern_fn("zb_hook_instance_repr", &[("x", any())], string(), None),
        extern_fn(
            "zb_hook_instance_getitem",
            &[("x", any()), ("key", any())],
            any(),
            None,
        ),
        extern_fn(
            "zb_hook_instance_setitem",
            &[("x", any()), ("key", any()), ("v", any())],
            unit(),
            None,
        ),
        extern_fn(
            "zb_hook_instance_lt",
            &[("a", any()), ("b", any())],
            boolean(),
            None,
        ),
        extern_fn(
            "zb_hook_instance_unary",
            &[("code", i64()), ("x", any())],
            any(),
            None,
        ),
        extern_fn(
            "zb_hook_instance_le",
            &[("a", any()), ("b", any())],
            boolean(),
            None,
        ),
        extern_fn(
            "zb_hook_instance_gt",
            &[("a", any()), ("b", any())],
            boolean(),
            None,
        ),
        extern_fn(
            "zb_hook_instance_ge",
            &[("a", any()), ("b", any())],
            boolean(),
            None,
        ),
        extern_fn("zb_hook_instance_type", &[("x", any())], string(), None),
        extern_fn("zb_hook_instance_truthy", &[("x", any())], boolean(), None),
        extern_fn(
            "zb_hook_instance_eq",
            &[("a", any()), ("b", any())],
            boolean(),
            None,
        ),
        extern_fn(
            "zb_hook_instance_addr_eq",
            &[("a", usize()), ("b", usize())],
            boolean(),
            None,
        ),
        extern_fn("zb_hook_instance_hash", &[("x", any())], i64(), None),
        extern_fn(
            "zb_hook_instance_arith",
            &[("code", i64()), ("a", any()), ("b", any())],
            any(),
            None,
        ),
        extern_fn(
            "zb_hook_instance_contains",
            &[("x", any()), ("item", any())],
            boolean(),
            None,
        ),
    ]
}

/// What the library says about instances when the frontend defines no
/// hooks: nothing is equal to anything, and they print as objects.
pub(crate) fn default_instance_hooks(policy: &Policy) -> Vec<Decl> {
    let x = local("x", any());
    let a = local("a", any());
    let b = local("b", any());
    let code = local("code", i64());
    let p = local("p", usize());
    let q = local("q", usize());
    vec![
        define(
            "zb_hook_instance_truthy",
            &[&x],
            boolean(),
            vec![ret(bool(true))],
        ),
        define(
            "zb_hook_instance_str",
            &[&x],
            string(),
            vec![ret(text(&format!("<{}>", policy.type_names.object)))],
        ),
        define(
            "zb_hook_instance_repr",
            &[&x],
            string(),
            vec![ret(text(&format!("<{}>", policy.type_names.object)))],
        ),
        define(
            "zb_hook_instance_getitem",
            &[&x, &b],
            any(),
            vec![
                fatal("TypeError", text("object is not subscriptable")),
                ret(null(any())),
            ],
        ),
        define(
            "zb_hook_instance_setitem",
            &[&x, &a, &b],
            unit(),
            vec![fatal(
                "TypeError",
                text("object does not support item assignment"),
            )],
        ),
        define(
            "zb_hook_instance_lt",
            &[&a, &b],
            boolean(),
            vec![
                fatal("TypeError", text("'<' not supported between instances")),
                ret(bool(false)),
            ],
        ),
        define(
            "zb_hook_instance_unary",
            &[&code, &x],
            any(),
            vec![
                fatal("TypeError", text("bad operand type for unary operator")),
                ret(null(any())),
            ],
        ),
        define(
            "zb_hook_instance_le",
            &[&a, &b],
            boolean(),
            vec![
                fatal("TypeError", text("'<=' not supported between instances")),
                ret(bool(false)),
            ],
        ),
        define(
            "zb_hook_instance_gt",
            &[&a, &b],
            boolean(),
            vec![
                fatal("TypeError", text("'>' not supported between instances")),
                ret(bool(false)),
            ],
        ),
        define(
            "zb_hook_instance_ge",
            &[&a, &b],
            boolean(),
            vec![
                fatal("TypeError", text("'>=' not supported between instances")),
                ret(bool(false)),
            ],
        ),
        define(
            "zb_hook_instance_type",
            &[&x],
            string(),
            vec![ret(text(policy.type_names.object))],
        ),
        define(
            "zb_hook_instance_eq",
            &[&a, &b],
            boolean(),
            vec![ret(bool(false))],
        ),
        define(
            "zb_hook_instance_addr_eq",
            &[&p, &q],
            boolean(),
            vec![ret(eq(p.e(), q.e()))],
        ),
        define(
            "zb_hook_instance_hash",
            &[&x],
            i64(),
            vec![ret(call("zb_unbox_instance_raw", vec![x.e()], i64()))],
        ),
        define(
            "zb_hook_instance_arith",
            &[&code, &a, &b],
            any(),
            vec![
                fatal(
                    "TypeError",
                    text("unsupported operand type(s) for an object"),
                ),
                ret(null(any())),
            ],
        ),
        define(
            "zb_hook_instance_contains",
            &[&x, &a],
            boolean(),
            vec![ret(call(
                "zb_any_contains_iter",
                vec![x.e(), a.e()],
                boolean(),
            ))],
        ),
    ]
}

/// The whole part of a float as a dynamic int.
fn whole_any(policy: &Policy, x: Expr) -> Expr {
    if policy.int_overflow.is_some() {
        bigval::of_f64(x)
    } else {
        box_i64(crate::math::whole(policy, x))
    }
}

/// `a op b` of two numbers, each with its category, one of them a float:
/// an int beside a float exactly, where ints have no width.
fn float_order(policy: &Policy, op: &str, a: (&Local, &Local), b: (&Local, &Local)) -> Expr {
    let of = |(x, c): (&Local, &Local)| number_f64(x.e(), c.e());
    let (l, r) = (of(a), of(b));
    let plain = match op {
        "eq" => eq(l, r),
        "lt" => lt(l, r),
        "le" => le(l, r),
        "gt" => lt(r, l),
        _ => le(r, l),
    };
    if policy.int_overflow.is_none() {
        return plain;
    }
    let word = |(x, c): (&Local, &Local)| number_i64(x.e(), c.e());
    let mixed = |int_first: bool| {
        let (i, f) = if int_first { (a, b) } else { (b, a) };
        let (i, f) = (word(i), get_f64(f.0.e()));
        let (name, flip) = match op {
            "eq" => return call("zb_eq_if", vec![i, f], boolean()),
            "gt" => ("lt", true),
            "ge" => ("le", true),
            op => (op, false),
        };
        if int_first != flip {
            call(&format!("zb_{name}_if"), vec![i, f], boolean())
        } else {
            call(&format!("zb_{name}_fi"), vec![f, i], boolean())
        }
    };
    if_expr(
        eq(a.1.e(), b.1.e()),
        plain,
        if_expr(eq(a.1.e(), int(FLOAT)), mixed(false), mixed(true)),
    )
}

fn repr_of(x: Expr) -> Expr {
    call("zb_any_repr", vec![x], string())
}
fn quoted(x: Expr) -> Expr {
    add(add(text("'"), x), text("'"))
}
fn type_error(message: Expr) -> Stmt {
    fatal("TypeError", message)
}

pub(crate) fn declarations(policy: &Policy, list_type: TypeId) -> Vec<Decl> {
    let anys = list_of(list_type, any());
    let x = local("x", any());
    let a = local("a", any());
    let b = local("b", any());
    let cat = local("cat", i64());
    let ca = local("ca", i64());
    let cb = local("cb", i64());
    let mut d = Vec::new();

    // An instance travels as its address under the class's tag.
    d.push(extern_fn(
        "zb_box_instance_raw",
        &[("p", i64()), ("tag", i32())],
        any(),
        Some("zyntax_box_ptr"),
    ));
    d.push(extern_fn(
        "zb_unbox_instance_raw",
        &[("x", any())],
        i64(),
        Some("zyntax_box_pointer"),
    ));
    // A null instance is None, and None is a null box.
    let p = local("p", i64());
    let itag = local("tag", i32());
    d.push(define(
        "zb_box_instance",
        &[&p, &itag],
        any(),
        vec![
            when(eq(p.e(), int(0)), vec![ret(null(any()))]),
            ret(call("zb_box_instance_raw", vec![p.e(), itag.e()], any())),
        ],
    ));
    d.push(define(
        "zb_unbox_instance",
        &[&x],
        i64(),
        vec![
            when(eq(x.e(), null(any())), vec![ret(int(0))]),
            ret(call("zb_unbox_instance_raw", vec![x.e()], i64())),
        ],
    ));
    d.push(extern_fn(
        "zb_box_free",
        &[("x", any())],
        unit(),
        Some("zyntax_box_free"),
    ));
    // A caught exception the handler is done with: the instance, then
    // the box it travelled in. What the instance's fields hold stays.
    d.push(extern_fn("free", &[("p", string())], unit(), None));
    d.push(define(
        "zb_release_caught",
        &[&x],
        unit(),
        vec![
            when(eq(x.e(), null(any())), vec![ret_void()]),
            expr(call(
                "free",
                vec![cast(
                    call("zb_unbox_instance_raw", vec![x.e()], i64()),
                    string(),
                )],
                unit(),
            )),
            expr(call("zb_box_free", vec![x.e()], unit())),
            ret_void(),
        ],
    ));
    // The box accessors. The `data` and payload readers take a box that
    // is known to be one, and are the loads they name; the tag reader
    // answers None with the void tag first.
    d.push(extern_fn(
        "zb_box_header_tag",
        &[("x", any())],
        i32(),
        Some("zyntax_box_header_tag"),
    ));
    d.push(define(
        "zb_box_tag",
        &[&x],
        i32(),
        vec![
            when(eq(x.e(), null(any())), vec![ret(int32(0))]),
            ret(call("zb_box_header_tag", vec![x.e()], i32())),
        ],
    ));
    for (name, ty, link) in [
        ("zb_box_payload_i64", i64(), "zyntax_box_payload_i64"),
        ("zb_box_payload_f64", f64(), "zyntax_box_payload_f64"),
        ("zb_box_payload_bool", i32(), "zyntax_box_payload_bool"),
        ("zb_box_hash", i64(), "zyntax_box_hash"),
    ] {
        d.push(extern_fn(name, &[("x", any())], ty, Some(link)));
    }
    d.push(extern_fn(
        "zb_box_set_hash",
        &[("x", any()), ("h", i64())],
        unit(),
        Some("zyntax_box_set_hash"),
    ));
    d.push(define(
        "zb_box_payload_truth",
        &[&x],
        boolean(),
        vec![ret(get_bool(x.e()))],
    ));
    d.push(extern_fn(
        "zb_box_get_i64",
        &[("x", any())],
        i64(),
        Some("zyntax_box_get_i64"),
    ));
    d.push(extern_fn(
        "zb_box_get_f64",
        &[("x", any())],
        f64(),
        Some("zyntax_box_get_f64"),
    ));
    d.push(extern_fn(
        "zb_box_get_bool",
        &[("x", any())],
        i32(),
        Some("zyntax_box_get_bool"),
    ));
    d.push(extern_fn(
        "zb_box_get_str",
        &[("x", any())],
        string(),
        Some("zyntax_box_data"),
    ));

    // A typed value becomes a dynamic one by being returned as one. A
    // string's box holds its own copy and frees it with the box, so the
    // string given stays the caller's.
    for (name, ty) in [
        ("zb_box_i64", i64()),
        ("zb_box_f64", f64()),
        ("zb_box_bool", boolean()),
    ] {
        let v = local("v", ty);
        d.push(define(name, &[&v], any(), vec![ret(v.e())]));
    }
    // A run-time number of a frontend (tag NONE 0, FALSE 1, TRUE 2,
    // INT 3, FLOAT 4, then the int and the float) as the box a plain
    // value of its kind makes, and a box read back as one. `zb_num_tag`
    // is -1 for a box that is no number, bool or None.
    {
        let t = local("tag", i64());
        let i = local("int", i64());
        let f = local("float", f64());
        d.push(define(
            "zb_num_box",
            &[&t, &i, &f],
            any(),
            vec![
                when(eq(t.e(), int(0)), vec![ret(null(any()))]),
                when(
                    le(t.e(), int(2)),
                    vec![ret(call("zb_box_bool", vec![eq(t.e(), int(2))], any()))],
                ),
                when(eq(t.e(), int(3)), vec![ret(box_i64(i.e()))]),
                ret(box_f64(f.e())),
            ],
        ));
    }
    // The same over the value struct itself, for a tuple field or list
    // element of run-time numbers: its box, equality and order as the
    // numbers they are (None equal only to None, ordered through the
    // dynamic comparison, which raises), and a box read back as one of
    // the kinds `mask` names.
    {
        let num_ty = zyntax_typed_ast::Type::Tuple(vec![i64(), i64(), f64()]);
        let a = local("a", num_ty.clone());
        let b = local("b", num_ty.clone());
        let part = |v: &Local, i: i64, ty: zyntax_typed_ast::Type| idx(v.e(), int(i), ty);
        let as_f64 = |v: &Local| {
            if_expr(
                eq(part(v, 0, i64()), int(4)),
                part(v, 2, f64()),
                cast(part(v, 1, i64()), f64()),
            )
        };
        let boxed = |v: &Local| {
            call(
                "zb_num_box",
                vec![part(v, 0, i64()), part(v, 1, i64()), part(v, 2, f64())],
                any(),
            )
        };
        d.push(define("zb_num_boxed", &[&a], any(), vec![ret(boxed(&a))]));
        let neither_float = and(
            ne(part(&a, 0, i64()), int(4)),
            ne(part(&b, 0, i64()), int(4)),
        );
        let either_none = or(
            eq(part(&a, 0, i64()), int(0)),
            eq(part(&b, 0, i64()), int(0)),
        );
        d.push(define(
            "zb_num_eq",
            &[&a, &b],
            boolean(),
            vec![
                when(
                    either_none.clone(),
                    vec![ret(eq(part(&a, 0, i64()), part(&b, 0, i64())))],
                ),
                when(
                    neither_float.clone(),
                    vec![ret(eq(part(&a, 1, i64()), part(&b, 1, i64())))],
                ),
                ret(eq(as_f64(&a), as_f64(&b))),
            ],
        ));
        d.push(define(
            "zb_num_lt",
            &[&a, &b],
            boolean(),
            vec![
                when(
                    either_none,
                    vec![ret(call(
                        "zb_any_lt",
                        vec![boxed(&a), boxed(&b)],
                        boolean(),
                    ))],
                ),
                when(
                    neither_float,
                    vec![ret(lt(part(&a, 1, i64()), part(&b, 1, i64())))],
                ),
                ret(lt(as_f64(&a), as_f64(&b))),
            ],
        ));
        let mask = local("mask", i64());
        d.push(define(
            "zb_num_read",
            &[&x, &mask],
            num_ty.clone(),
            vec![ret(tuple(
                vec![
                    call("zb_num_tag_in", vec![x.e(), mask.e()], i64()),
                    call("zb_num_int", vec![x.e()], i64()),
                    call("zb_num_float", vec![x.e()], f64()),
                ],
                num_ty,
            ))],
        ));
    }
    d.push(define(
        "zb_num_tag",
        &[&x],
        i64(),
        vec![
            cat.decl(category(x.e())),
            when(is(&cat, NONE), vec![ret(int(0))]),
            when(
                is(&cat, BOOL),
                vec![ret(if_expr(get_bool(x.e()), int(2), int(1)))],
            ),
            when(is_int(&cat), vec![ret(int(3))]),
            when(is(&cat, FLOAT), vec![ret(int(4))]),
            ret(int(-1)),
        ],
    ));
    // The tag of `x` read as a number of the kinds `mask` names (bits
    // NONE 1, BOOL 2, INT 4, FLOAT 8), or the TypeError of reading it so.
    {
        let mask = local("mask", i64());
        let t = local("t", i64());
        d.push(define(
            "zb_num_tag_in",
            &[&x, &mask],
            i64(),
            vec![
                when_big(policy, is_big(x.e()), vec![past_word(), ret(int(0))]),
                t.decl(call("zb_num_tag", vec![x.e()], i64())),
                when(
                    and(
                        ge(t.e(), int(0)),
                        ne(
                            bitand(
                                mask.e(),
                                if_expr(
                                    eq(t.e(), int(0)),
                                    int(1),
                                    if_expr(
                                        le(t.e(), int(2)),
                                        int(2),
                                        shl(int(1), sub(t.e(), int(1))),
                                    ),
                                ),
                            ),
                            int(0),
                        ),
                    ),
                    vec![ret(t.e())],
                ),
                type_error(add(text("expected a number, not "), type_name(x.e()))),
                ret(int(0)),
            ],
        ));
    }
    // What `%x` and `%o` format: an integer, `code` naming the conversion
    // in the TypeError of anything else.
    let conversion = local("conversion", string());
    d.push(define(
        "zb_any_pct_integer",
        &[&x, &conversion],
        any(),
        vec![
            cat.decl(category(x.e())),
            when_big(policy, is(&cat, BIG), vec![ret(x.e())]),
            when(
                not(is_integral(&cat)),
                vec![type_error(add(
                    add(
                        conversion.e(),
                        text(" format: an integer is required, not "),
                    ),
                    type_name(x.e()),
                ))],
            ),
            ret(box_i64(number_i64(x.e(), cat.e()))),
        ],
    ));
    // The digits of an int in a base, its sign first.
    let radix = local("radix", i64());
    let below_zero = || {
        add(
            text("-"),
            call("zb_wide_digits", vec![x.e(), radix.e()], string()),
        )
    };
    d.push(define(
        "zb_any_digits",
        &[&x, &radix],
        string(),
        vec![
            cat.decl(category(x.e())),
            when_big(
                policy,
                is(&cat, BIG),
                vec![
                    when(
                        lt(
                            call("zb_wide_cmp_f64", vec![x.e(), float(0.0)], i64()),
                            int(0),
                        ),
                        vec![ret(below_zero())],
                    ),
                    ret(call("zb_wide_digits", vec![x.e(), radix.e()], string())),
                ],
            ),
            when_big(
                policy,
                lt(number_i64(x.e(), cat.e()), int(0)),
                vec![ret(below_zero())],
            ),
            ret(call(
                "zb_str_of_int_radix",
                vec![number_i64(x.e(), cat.e()), cast(radix.e(), i32())],
                string(),
            )),
        ],
    ));
    // What `%d` formats: an int or a bool as it is, a float truncated,
    // anything else the TypeError.
    d.push(define(
        "zb_any_pct_int",
        &[&x],
        any(),
        vec![
            cat.decl(category(x.e())),
            when(
                is(&cat, FLOAT),
                vec![ret(whole_any(policy, get_f64(x.e())))],
            ),
            when(is_integral(&cat), vec![ret(x.e())]),
            when_big(policy, is(&cat, BIG), vec![ret(x.e())]),
            type_error(add(
                text("%d format: a real number is required, not "),
                type_name(x.e()),
            )),
            ret(x.e()),
        ],
    ));
    d.push(define(
        "zb_num_int",
        &[&x],
        i64(),
        vec![
            cat.decl(category(x.e())),
            when(is_integral(&cat), vec![ret(number_i64(x.e(), cat.e()))]),
            ret(int(0)),
        ],
    ));
    d.push(define(
        "zb_num_float",
        &[&x],
        f64(),
        vec![
            cat.decl(category(x.e())),
            when(is(&cat, FLOAT), vec![ret(get_f64(x.e()))]),
            ret(float(0.0)),
        ],
    ));
    d.push(extern_fn(
        "zb_str_to_dynamic",
        &[("s", string())],
        any(),
        Some("$IO$string_to_dynamic"),
    ));
    // Two strings joined and boxed in one allocation.
    d.push(extern_fn(
        "zb_str_concat_boxed",
        &[("a", string()), ("b", string())],
        any(),
        Some("$IO$string_concat_boxed"),
    ));
    // A string and the decimal text of an integer joined and boxed so.
    d.push(extern_fn(
        "zb_str_concat_int_boxed",
        &[("a", string()), ("n", i64())],
        any(),
        Some("$IO$string_concat_int_boxed"),
    ));
    let s_in = local("v", string());
    d.push(define(
        "zb_box_str",
        &[&s_in],
        any(),
        vec![ret(call("zb_str_to_dynamic", vec![s_in.e()], any()))],
    ));

    d.push(define(
        "zb_any_category",
        &[&x],
        i64(),
        vec![ret(bitand(tag(x.e()), int(255)))],
    ));
    // The length of a dict or set of a shape, out of line: the length
    // of everything else is read without a call, and stays inlinable.
    d.push(define_cold(
        "zb_keyed_len",
        &[&x],
        i64(),
        vec![ret(call("zb_hook_shaped_len", vec![x.e()], i64()))],
    ));
    // Two custom boxes that are sets, at least one of a shape the
    // frontend registered.
    {
        let set_of = |x: Expr| or(eq(kind(x.clone()), int(SET_TAG >> 8)), is_keyed_set(x));
        d.push(define_cold(
            "zb_any_keyed_set_pair",
            &[&a, &b],
            boolean(),
            vec![
                when(
                    not(or(is_keyed_set(a.e()), is_keyed_set(b.e()))),
                    vec![ret(bool(false))],
                ),
                ret(and(set_of(a.e()), set_of(b.e()))),
            ],
        ));
    }
    // Whether the box holds a dict, or a set, of a shape the frontend
    // registered.
    let kind_of = local("kind", i64());
    let (first, last) = crate::dicts::keyed_kind_range();
    let sets_from = crate::dicts::set_kinds_from();
    let (frozen_from, frozen_to) = crate::dicts::frozen_kind_range();
    for (name, lo, hi) in [
        ("zb_any_is_keyed", first, last),
        ("zb_any_is_keyed_dict", first, sets_from),
        ("zb_any_is_keyed_set", sets_from, last),
        ("zb_any_is_keyed_frozen_set", frozen_from, frozen_to),
    ] {
        d.push(define(
            name,
            &[&x],
            boolean(),
            vec![
                kind_of.decl(kind(x.e())),
                ret(and(ge(kind_of.e(), int(lo)), lt(kind_of.e(), int(hi)))),
            ],
        ));
    }
    // Whether the box holds an instance of a frontend class.
    d.push(define(
        "zb_any_is_instance",
        &[&x],
        boolean(),
        vec![ret(and(
            eq(category(x.e()), int(CUSTOM)),
            is_instance(x.e()),
        ))],
    ));
    d.push(define(
        "zb_any_kind",
        &[&x],
        i64(),
        vec![ret(shr(tag(x.e()), int(8)))],
    ));
    d.push(define(
        "zb_is_number",
        &[&cat],
        boolean(),
        vec![ret(and(ge(cat.e(), int(BOOL)), le(cat.e(), int(FLOAT))))],
    ));
    // A number as f64 or i64, given its category. The boxes this library
    // and its frontends make are 64 bits wide or a bool byte, read as
    // loads; a box of another width comes from a plugin and goes through
    // the runtime's reader.
    d.push(define(
        "zb_number_f64",
        &[&x, &cat],
        f64(),
        vec![
            when(eq(tag(x.e()), int(F64_TAG)), vec![ret(payload_f64(x.e()))]),
            when(is(&cat, FLOAT), vec![ret(get_f64(x.e()))]),
            when(
                is(&cat, BOOL),
                vec![
                    when(get_bool(x.e()), vec![ret(float(1.0))]),
                    ret(float(0.0)),
                ],
            ),
            when(
                eq(tag(x.e()), int(I64_TAG)),
                vec![ret(cast(payload_i64(x.e()), f64()))],
            ),
            ret(cast(get_i64(x.e()), f64())),
        ],
    ));
    d.push(define(
        "zb_number_i64",
        &[&x, &cat],
        i64(),
        vec![
            when(
                is(&cat, BOOL),
                vec![when(get_bool(x.e()), vec![ret(int(1))]), ret(int(0))],
            ),
            when(eq(tag(x.e()), int(I64_TAG)), vec![ret(payload_i64(x.e()))]),
            ret(get_i64(x.e())),
        ],
    ));

    // Spellings.
    let flag = local("b", boolean());
    d.push(define(
        "zb_bool_repr",
        &[&flag],
        string(),
        vec![
            when(flag.e(), vec![ret(text(policy.true_text))]),
            ret(text(policy.false_text)),
        ],
    ));
    d.push(define(
        "zb_none_repr",
        &[],
        string(),
        vec![ret(text(policy.none_text))],
    ));
    let names = &policy.type_names;
    d.push(define(
        "zb_any_type",
        &[&x],
        string(),
        vec![
            cat.decl(category(x.e())),
            when(is(&cat, NONE), vec![ret(text(names.none))]),
            when(is(&cat, BOOL), vec![ret(text(names.bool))]),
            when(is_int(&cat), vec![ret(text(names.int))]),
            when(is(&cat, FLOAT), vec![ret(text(names.float))]),
            when(is(&cat, STR), vec![ret(text(names.str))]),
            when(is(&cat, BYTES), vec![ret(text(names.bytes))]),
            when(
                is(&cat, CUSTOM),
                vec![
                    when(is_foreign(x.e()), vec![ret(text(names.object))]),
                    when(
                        is_instance(x.e()),
                        vec![ret(call("zb_hook_instance_type", vec![x.e()], string()))],
                    ),
                    when(
                        eq(kind(x.e()), int(TUPLE_TAG >> 8)),
                        vec![ret(text(names.tuple))],
                    ),
                    when(
                        eq(kind(x.e()), int(FUNC_TAG >> 8)),
                        vec![ret(text(names.function))],
                    ),
                    when(
                        eq(kind(x.e()), int(DICT_TAG >> 8)),
                        vec![ret(text(names.dict))],
                    ),
                    when(
                        eq(kind(x.e()), int(SET_TAG >> 8)),
                        vec![ret(text(names.set))],
                    ),
                    when(eq(kind(x.e()), int(FILE_TAG >> 8)), vec![ret(text("file"))]),
                    when(
                        eq(kind(x.e()), int(GEN_TAG >> 8)),
                        vec![ret(text("generator"))],
                    ),
                    when(is_keyed_dict(x.e()), vec![ret(text(names.dict))]),
                    when(
                        call("zb_any_is_keyed_frozen_set", vec![x.e()], boolean()),
                        vec![ret(text(names.frozenset))],
                    ),
                    when(is_keyed_set(x.e()), vec![ret(text(names.set))]),
                    ret(text(names.list)),
                ],
            ),
            when_big(policy, is(&cat, BIG), vec![ret(text(names.int))]),
            ret(text(names.object)),
        ],
    ));

    d.push(define(
        "zb_any_truthy",
        &[&x],
        boolean(),
        vec![
            cat.decl(category(x.e())),
            when(is(&cat, NONE), vec![ret(bool(false))]),
            when(is(&cat, BOOL), vec![ret(get_bool(x.e()))]),
            when(is_int(&cat), vec![ret(ne(get_i64(x.e()), int(0)))]),
            when(is(&cat, FLOAT), vec![ret(ne(get_f64(x.e()), float(0.0)))]),
            when(
                is(&cat, STR),
                vec![ret(call("zb_str_truthy", vec![get_str(x.e())], boolean()))],
            ),
            when(
                is(&cat, BYTES),
                vec![ret(ne(
                    call("zb_str_len", vec![get_str(x.e())], i64()),
                    int(0),
                ))],
            ),
            when(
                and(
                    is(&cat, CUSTOM),
                    and(
                        and(ne(kind(x.e()), int(FUNC_TAG >> 8)), not(is_instance(x.e()))),
                        not(is_foreign(x.e())),
                    ),
                ),
                vec![ret(ne(call("zb_seq_len_any", vec![x.e()], i64()), int(0)))],
            ),
            // An instance asks its class.
            when(
                and(is(&cat, CUSTOM), is_instance(x.e())),
                vec![ret(call("zb_hook_instance_truthy", vec![x.e()], boolean()))],
            ),
            ret(bool(true)),
        ],
    ));
    d.push(define(
        "zb_any_str",
        &[&x],
        string(),
        vec![
            cat.decl(category(x.e())),
            when(is(&cat, NONE), vec![ret(text(policy.none_text))]),
            when(
                is(&cat, BOOL),
                vec![ret(call("zb_bool_repr", vec![get_bool(x.e())], string()))],
            ),
            when(
                is_int(&cat),
                vec![ret(call("zb_str_of_int", vec![get_i64(x.e())], string()))],
            ),
            when(
                is(&cat, FLOAT),
                vec![ret(call("zb_float_repr", vec![get_f64(x.e())], string()))],
            ),
            when(is(&cat, STR), vec![ret(get_str(x.e()))]),
            when(
                is(&cat, BYTES),
                vec![ret(call("zb_bytes_repr", vec![get_str(x.e())], string()))],
            ),
            when(
                is_foreign(x.e()),
                vec![ret(call("zb_foreign_str", vec![x.e()], string()))],
            ),
            when(
                is(&cat, CUSTOM),
                vec![ret(call("zb_seq_repr_any", vec![x.e()], string()))],
            ),
            when_big(
                policy,
                is(&cat, BIG),
                vec![ret(call("zb_wide_str", vec![x.e()], string()))],
            ),
            ret(call("zb_format_dynamic", vec![x.e()], string())),
        ],
    ));
    d.push(define(
        "zb_any_repr",
        &[&x],
        string(),
        vec![
            when(
                eq(category(x.e()), int(STR)),
                vec![ret(call("zb_str_repr", vec![get_str(x.e())], string()))],
            ),
            // An instance's `__repr__`, where str() would take `__str__`.
            when(
                and(eq(category(x.e()), int(CUSTOM)), is_instance(x.e())),
                vec![ret(call("zb_hook_instance_repr", vec![x.e()], string()))],
            ),
            ret(call("zb_any_str", vec![x.e()], string())),
        ],
    ));

    // Equality and ordering across categories: numbers compare by value,
    // strings by content, sequences elementwise, and nothing else is
    // equal to anything.
    let iter = |x: Expr| call("zb_any_iter", vec![x], anys.clone());
    let is_tuple = |x: Expr| eq(kind(x), int(TUPLE_TAG >> 8));
    let is_dict = |x: Expr| eq(kind(x), int(DICT_TAG >> 8));
    let is_set = |x: Expr| eq(kind(x), int(SET_TAG >> 8));
    let raw_any = |x: Expr| call("zb_unbox_list_raw_any", vec![x], anys.clone());
    let dict_ty = crate::dicts::dict_type(list_type);
    let raw_dict = |x: Expr| call("zb_dict_raw", vec![x], dict_ty.clone());
    let set_ty = crate::dicts::set_type(list_type);
    let raw_set = |x: Expr| call("zb_set_raw", vec![x], set_ty.clone());
    // Values of two categories: equal only where an instance among them
    // says so.
    d.push(define(
        "zb_any_eq_mixed",
        &[&a, &b],
        boolean(),
        vec![
            when(
                or(is_instance(a.e()), is_instance(b.e())),
                vec![ret(call(
                    "zb_hook_instance_eq",
                    vec![a.e(), b.e()],
                    boolean(),
                ))],
            ),
            ret(bool(false)),
        ],
    ));
    let mixed = |a: Expr, b: Expr| call("zb_any_eq_mixed", vec![a, b], boolean());
    d.push(define(
        "zb_any_eq",
        &[&a, &b],
        boolean(),
        vec![
            ca.decl(category(a.e())),
            cb.decl(category(b.e())),
            when(
                and(is(&ca, STR), is(&cb, STR)),
                vec![ret(str_eq(get_str(a.e()), get_str(b.e())))],
            ),
            when(
                if policy.bool_is_number {
                    and(is_number(ca.e()), is_number(cb.e()))
                } else {
                    and(
                        and(is_number(ca.e()), is_number(cb.e())),
                        and(ne(ca.e(), int(BOOL)), ne(cb.e(), int(BOOL))),
                    )
                },
                vec![
                    when(
                        or(is(&ca, FLOAT), is(&cb, FLOAT)),
                        vec![ret(float_order(policy, "eq", (&a, &ca), (&b, &cb)))],
                    ),
                    ret(eq(number_i64(a.e(), ca.e()), number_i64(b.e(), cb.e()))),
                ],
            ),
            ret(call("zb_any_eq_other", vec![a.e(), b.e()], boolean())),
        ],
    ));
    // `a == b` of values that are neither two numbers nor two strings.
    d.push(define(
        "zb_any_eq_other",
        &[&a, &b],
        boolean(),
        vec![
            ca.decl(category(a.e())),
            cb.decl(category(b.e())),
            when_big(
                policy,
                wide_numbers(&a, &b),
                vec![ret(eq(
                    call("zb_wide_order", vec![a.e(), b.e()], i64()),
                    int(0),
                ))],
            ),
            when(
                or(is(&ca, NONE), is(&cb, NONE)),
                vec![
                    when(eq(ca.e(), cb.e()), vec![ret(bool(true))]),
                    ret(mixed(a.e(), b.e())),
                ],
            ),
            when(
                or(is_foreign(a.e()), is_foreign(b.e())),
                vec![ret(and(
                    and(is_foreign(a.e()), is_foreign(b.e())),
                    call("zb_foreign_eq", vec![a.e(), b.e()], boolean()),
                ))],
            ),
            when(
                or(is(&ca, STR), is(&cb, STR)),
                vec![
                    when(
                        and(is(&ca, STR), is(&cb, STR)),
                        vec![ret(str_eq(get_str(a.e()), get_str(b.e())))],
                    ),
                    ret(mixed(a.e(), b.e())),
                ],
            ),
            // A boolean beside a number: equal by value where the
            // language counts a boolean as one, else never.
            if policy.bool_is_number {
                when(bool(false), vec![])
            } else {
                when(
                    or(is(&ca, BOOL), is(&cb, BOOL)),
                    vec![
                        when(
                            and(is(&ca, BOOL), is(&cb, BOOL)),
                            vec![ret(eq(get_bool(a.e()), get_bool(b.e())))],
                        ),
                        ret(bool(false)),
                    ],
                )
            },
            when(
                or(is(&ca, BYTES), is(&cb, BYTES)),
                vec![
                    when(
                        and(is(&ca, BYTES), is(&cb, BYTES)),
                        vec![ret(ne(
                            call("zb_bytes_eq", vec![get_str(a.e()), get_str(b.e())], i32()),
                            int32(0),
                        ))],
                    ),
                    ret(mixed(a.e(), b.e())),
                ],
            ),
            when(
                or(
                    and(is(&ca, CUSTOM), is_instance(a.e())),
                    and(is(&cb, CUSTOM), is_instance(b.e())),
                ),
                vec![ret(call(
                    "zb_hook_instance_eq",
                    vec![a.e(), b.e()],
                    boolean(),
                ))],
            ),
            when(
                and(is(&ca, CUSTOM), is(&cb, CUSTOM)),
                vec![
                    // A dict or set of a shape compares through its hooks,
                    // with a dict or set of any shape, before the kinds are
                    // told apart.
                    when(
                        or(is_keyed(a.e()), is_keyed(b.e())),
                        vec![ret(call(
                            "zb_hook_shaped_eq",
                            vec![a.e(), b.e()],
                            boolean(),
                        ))],
                    ),
                    // A function is equal to itself only.
                    when(
                        or(
                            eq(kind(a.e()), int(FUNC_TAG >> 8)),
                            eq(kind(b.e()), int(FUNC_TAG >> 8)),
                        ),
                        vec![ret(and(
                            eq(kind(a.e()), kind(b.e())),
                            if policy.bound_methods {
                                call("zb_func_eq", vec![a.e(), b.e()], boolean())
                            } else {
                                eq(
                                    call("zb_unbox_instance_raw", vec![a.e()], i64()),
                                    call("zb_unbox_instance_raw", vec![b.e()], i64()),
                                )
                            },
                        ))],
                    ),
                    when(
                        ne(kind(a.e()), kind(b.e())),
                        vec![
                            // Lists of different element kinds still compare
                            // as lists; anything else differs by kind.
                            when(
                                or(
                                    or(is_tuple(a.e()), is_tuple(b.e())),
                                    or(
                                        or(is_dict(a.e()), is_dict(b.e())),
                                        or(is_set(a.e()), is_set(b.e())),
                                    ),
                                ),
                                vec![ret(bool(false))],
                            ),
                        ],
                    ),
                    when(
                        is_dict(a.e()),
                        vec![ret(call(
                            "zb_dict_eq",
                            vec![raw_dict(a.e()), raw_dict(b.e())],
                            boolean(),
                        ))],
                    ),
                    when(
                        is_set(a.e()),
                        vec![ret(call(
                            "zb_set_eq",
                            vec![raw_set(a.e()), raw_set(b.e())],
                            boolean(),
                        ))],
                    ),
                    // Two tuples, or two lists of dynamic values, are
                    // their storage already.
                    when(
                        and(
                            or(
                                is_tuple(a.e()),
                                eq(kind(a.e()), int(Kind::Any.list_tag() >> 8)),
                            ),
                            or(
                                is_tuple(b.e()),
                                eq(kind(b.e()), int(Kind::Any.list_tag() >> 8)),
                            ),
                        ),
                        vec![ret(call(
                            "zb_list_eq_any",
                            vec![raw_any(a.e()), raw_any(b.e())],
                            boolean(),
                        ))],
                    ),
                    ret(call(
                        "zb_list_eq_any",
                        vec![iter(a.e()), iter(b.e())],
                        boolean(),
                    )),
                ],
            ),
            ret(bool(false)),
        ],
    ));
    // Equality as a container finds an element: an instance and a NaN are
    // equal to themselves whatever `==` says of them.
    let is_nan = |x: Expr| ne(get_f64(x.clone()), get_f64(x));
    d.push(define(
        "zb_any_elem_eq",
        &[&a, &b],
        boolean(),
        if policy.container_equality {
            vec![
                when(
                    and(
                        is_instance(a.e()),
                        and(
                            eq(kind(a.e()), kind(b.e())),
                            eq(cast(raw_any(a.e()), usize()), cast(raw_any(b.e()), usize())),
                        ),
                    ),
                    vec![ret(bool(true))],
                ),
                when(
                    call("zb_any_eq", vec![a.e(), b.e()], boolean()),
                    vec![ret(bool(true))],
                ),
                when(
                    and(
                        eq(category(a.e()), int(FLOAT)),
                        eq(category(b.e()), int(FLOAT)),
                    ),
                    vec![ret(and(is_nan(a.e()), is_nan(b.e())))],
                ),
                ret(bool(false)),
            ]
        } else {
            vec![ret(call("zb_any_eq", vec![a.e(), b.e()], boolean()))]
        },
    ));
    // Whether a stored key is the key looked up. An instance compares
    // through a method of its class, which is asked only about a key
    // that hashes as it does.
    let instance = |c: &Local, x: &Local| and(is(c, CUSTOM), is_instance(x.e()));
    let hashed = |x: &Local| call("zb_any_hash", vec![x.e()], i64());
    d.push(define(
        "zb_key_same",
        &[&a, &b],
        boolean(),
        if policy.container_equality {
            vec![
                ca.decl(category(a.e())),
                cb.decl(category(b.e())),
                when(
                    and(
                        or(instance(&ca, &a), instance(&cb, &b)),
                        ne(hashed(&a), hashed(&b)),
                    ),
                    vec![ret(bool(false))],
                ),
                ret(call("zb_any_elem_eq", vec![a.e(), b.e()], boolean())),
            ]
        } else {
            vec![ret(call("zb_any_eq", vec![a.e(), b.e()], boolean()))]
        },
    ));
    // The kind a sort key is compared as when every key shares it: 1
    // for an int, 2 for a float, 3 for a string, 0 for anything else.
    d.push(define(
        "zb_any_key_kind",
        &[&x],
        i64(),
        vec![
            cat.decl(category(x.e())),
            when(is_int(&cat), vec![ret(int(1))]),
            when(is(&cat, FLOAT), vec![ret(int(2))]),
            when(is(&cat, STR), vec![ret(int(3))]),
            ret(int(0)),
        ],
    ));

    // What a dict keys a value by: equal values hash equal, so a
    // number hashes as its integral value when it has one, a string by
    // its bytes, a tuple by its elements, an instance through its
    // class, and None as itself. A list, dict or set cannot be a key.
    let h = local("h", i64());
    let items = local("items", anys.clone());
    let elem = local("elem", any());
    let n = local("n", i64());
    let i = local("i", i64());
    // The hash of a float: an integral value hashes as the integer it
    // is, so it meets that integer in a table; anything else by its
    // value scaled into the integers. A value is only ever converted
    // where it fits, since the conversion traps otherwise.
    let fv = local("f", f64());
    let within = |bound: f64| and(gt(fv.e(), float(-bound)), lt(fv.e(), float(bound)));
    // A float that equals a machine int, converted without a trap.
    let past = 9_223_372_036_854_775_808.0;
    let whole_word = || {
        and(
            and(ge(fv.e(), float(-past)), lt(fv.e(), float(past))),
            eq(fv.e(), cast(cast(fv.e(), i64()), f64())),
        )
    };
    if policy.int_overflow.is_some() {
        // Whether `x` equals some machine int or some float, and which.
        d.push(define(
            "zb_any_same_i64",
            &[&x],
            boolean(),
            vec![
                cat.decl(category(x.e())),
                when(is_integral(&cat), vec![ret(bool(true))]),
                when(
                    is(&cat, FLOAT),
                    vec![fv.decl(get_f64(x.e())), ret(whole_word())],
                ),
                ret(bool(false)),
            ],
        ));
        d.push(define(
            "zb_any_word_i64",
            &[&x],
            i64(),
            vec![
                cat.decl(category(x.e())),
                when(is(&cat, FLOAT), vec![ret(cast(get_f64(x.e()), i64()))]),
                ret(number_i64(x.e(), cat.e())),
            ],
        ));
        d.push(define(
            "zb_any_same_f64",
            &[&x],
            boolean(),
            vec![
                cat.decl(category(x.e())),
                when(is(&cat, FLOAT), vec![ret(bool(true))]),
                when(
                    is_integral(&cat),
                    vec![
                        fv.decl(number_f64(x.e(), cat.e())),
                        ret(call(
                            "zb_eq_if",
                            vec![number_i64(x.e(), cat.e()), fv.e()],
                            boolean(),
                        )),
                    ],
                ),
                when(
                    is(&cat, BIG),
                    vec![
                        fv.decl(call("zb_wide_f64_raw", vec![x.e()], f64())),
                        ret(eq(
                            call("zb_wide_cmp_f64", vec![x.e(), fv.e()], i64()),
                            int(0),
                        )),
                    ],
                ),
                ret(bool(false)),
            ],
        ));
    }
    d.push(define(
        "zb_hash_of_f64",
        &[&fv],
        i64(),
        vec![
            when(whole_word(), vec![ret(cast(fv.e(), i64()))]),
            when(
                within(past),
                vec![
                    when(
                        within(8.0e12),
                        vec![ret(cast(mul(fv.e(), float(1_048_576.0)), i64()))],
                    ),
                    ret(cast(fv.e(), i64())),
                ],
            ),
            when(
                within(8.0e37),
                vec![ret(cast(
                    div(fv.e(), float(9_223_372_036_854_775_808.0)),
                    i64(),
                ))],
            ),
            when(
                within(1.0e300),
                vec![ret(cast(div(fv.e(), float(1.0e282)), i64()))],
            ),
            // An infinity, a NaN or what is left.
            ret(int(0x7ff0_0000_5a6e_0001)),
        ],
    ));
    // The hash of a string, never zero, which is what a string box
    // records as "not yet hashed".
    let sv = local("s", string());
    d.push(define(
        "zb_hash_of_str",
        &[&sv],
        i64(),
        vec![
            h.decl(call("zb_str_hash", vec![sv.e()], i64())),
            when(eq(h.e(), int(0)), vec![ret(int(1))]),
            ret(h.e()),
        ],
    ));
    d.push(define(
        "zb_any_hash",
        &[&x],
        i64(),
        vec![
            cat.decl(category(x.e())),
            when(is(&cat, NONE), vec![ret(int(0x5A6E_6F6E_6521))]),
            when(is_integral(&cat), vec![ret(number_i64(x.e(), cat.e()))]),
            when(
                is(&cat, FLOAT),
                vec![ret(call("zb_hash_of_f64", vec![get_f64(x.e())], i64()))],
            ),
            // A string box keeps its hash once computed, zero until then.
            when(
                is(&cat, STR),
                vec![
                    h.decl(call("zb_box_hash", vec![x.e()], i64())),
                    when(ne(h.e(), int(0)), vec![ret(h.e())]),
                    h.set(call("zb_hash_of_str", vec![get_str(x.e())], i64())),
                    expr(call("zb_box_set_hash", vec![x.e(), h.e()], unit())),
                    ret(h.e()),
                ],
            ),
            when(
                is(&cat, BYTES),
                vec![ret(call("zb_bytes_hash", vec![get_str(x.e())], i64()))],
            ),
            when_big(
                policy,
                is(&cat, BIG),
                vec![ret(call("zb_wide_key_hash", vec![x.e()], i64()))],
            ),
            when(
                is_foreign(x.e()),
                vec![ret(call("zb_foreign_hash", vec![x.e()], i64()))],
            ),
            when(
                is_instance(x.e()),
                vec![ret(call("zb_hook_instance_hash", vec![x.e()], i64()))],
            ),
            when(
                is_tuple(x.e()),
                vec![
                    items.decl(call("zb_unbox_tuple", vec![x.e()], anys.clone())),
                    n.decl(mcall(items.e(), "len", vec![], i64())),
                    h.decl(int(0x2545_F491_4F6C_DD1D)),
                    i.decl(int(0)),
                    while_(
                        lt(i.e(), n.e()),
                        vec![
                            elem.decl(idx(items.e(), i.e(), any())),
                            // An integer element hashes to itself, read
                            // without the dispatch.
                            if_(
                                eq(tag(elem.e()), int(I64_TAG)),
                                vec![h.set(add(mul(h.e(), int(1_000_003)), payload_i64(elem.e())))],
                                vec![h.set(add(
                                    mul(h.e(), int(1_000_003)),
                                    call("zb_any_hash", vec![elem.e()], i64()),
                                ))],
                            ),
                            i.add_assign(int(1)),
                        ],
                    ),
                    ret(h.e()),
                ],
            ),
            when(
                eq(kind(x.e()), int(FUNC_TAG >> 8)),
                vec![ret(if policy.bound_methods {
                    call("zb_func_hash", vec![x.e()], i64())
                } else {
                    call("zb_unbox_instance_raw", vec![x.e()], i64())
                })],
            ),
            // A frozenset hashes by its contents; a set is not told
            // apart from one.
            when(
                is_set(x.e()),
                vec![ret(call("zb_set_hash", vec![raw_set(x.e())], i64()))],
            ),
            // A frozen set of a shape hashes through its hooks; a dict of
            // one raises there.
            when(
                is_keyed(x.e()),
                vec![ret(call("zb_hook_shaped_hash", vec![x.e()], i64()))],
            ),
            expr(call("zb_unhashable", vec![type_name(x.e())], unit())),
            ret(int(0)),
        ],
    ));
    // `hash(x)`: the value a table uses, but never -1, which marks an
    // error to a C caller.
    // An int hashes as its value modulo 2 ** 61 - 1, with the sign of
    // the value, as Python's does; a table keys by the value itself.
    let wide = local("wide", i64());
    let rest = local("rest", i64());
    d.push(define(
        "zb_int_hash",
        &[&wide],
        i64(),
        vec![
            when(
                and(
                    ge(wide.e(), int(0)),
                    lt(wide.e(), int(2_305_843_009_213_693_951)),
                ),
                vec![ret(wide.e())],
            ),
            // 2 ** 63 is 4 modulo the modulus.
            when(eq(wide.e(), int(i64::MIN)), vec![ret(int(-4))]),
            if_(
                lt(wide.e(), int(0)),
                vec![
                    rest.decl(sub(
                        int(0),
                        rem(sub(int(0), wide.e()), int(2_305_843_009_213_693_951)),
                    )),
                    when(eq(rest.e(), int(-1)), vec![ret(int(-2))]),
                    ret(rest.e()),
                ],
                vec![ret(rem(wide.e(), int(2_305_843_009_213_693_951)))],
            ),
        ],
    ));
    d.push(define(
        "zb_hash_builtin",
        &[&x],
        i64(),
        vec![
            cat.decl(category(x.e())),
            when(
                is_integral(&cat),
                vec![ret(call(
                    "zb_int_hash",
                    vec![number_i64(x.e(), cat.e())],
                    i64(),
                ))],
            ),
            when_big(
                policy,
                is(&cat, BIG),
                vec![ret(call("zb_wide_hash", vec![x.e()], i64()))],
            ),
            when(
                is(&cat, FLOAT),
                vec![ret(call("zb_float_hash", vec![get_f64(x.e())], i64()))],
            ),
            h.decl(call("zb_any_hash", vec![x.e()], i64())),
            when(eq(h.e(), int(-1)), vec![ret(int(-2))]),
            ret(h.e()),
        ],
    ));
    // The spelling of an ordering: 0 <, 1 <=, 2 >, 3 >=.
    let op = local("op", i64());
    d.push(define_cold(
        "zb_order_error",
        &[&op, &a, &b],
        unit(),
        vec![type_error(add(
            add(
                add(
                    add(
                        add(
                            text("'"),
                            if_expr(
                                lt(op.e(), int(2)),
                                if_expr(eq(op.e(), int(0)), text("<"), text("<=")),
                                if_expr(eq(op.e(), int(2)), text(">"), text(">=")),
                            ),
                        ),
                        text("' not supported between instances of "),
                    ),
                    quoted(type_name(a.e())),
                ),
                text(" and "),
            ),
            quoted(type_name(b.e())),
        ))],
    ));
    // How a heap value orders: 1 for a tuple, 2 for a set, 3 for a list,
    // 0 for a value with no order.
    d.push(define(
        "zb_any_order_group",
        &[&x],
        i64(),
        vec![
            when(is_tuple(x.e()), vec![ret(int(1))]),
            when(or(is_set(x.e()), is_keyed_set(x.e())), vec![ret(int(2))]),
            when(
                or(
                    or(is_dict(x.e()), is_keyed_dict(x.e())),
                    or(
                        or(is_instance(x.e()), is_foreign(x.e())),
                        or(
                            eq(kind(x.e()), int(FUNC_TAG >> 8)),
                            or(
                                eq(kind(x.e()), int(GEN_TAG >> 8)),
                                eq(kind(x.e()), int(FILE_TAG >> 8)),
                            ),
                        ),
                    ),
                ),
                vec![ret(int(0))],
            ),
            ret(int(3)),
        ],
    ));
    // Whether two values that are not both numbers order at all; the
    // TypeError of the operator `op` when they do not.
    d.push(define(
        "zb_any_orderable",
        &[&op, &a, &b],
        boolean(),
        vec![
            ca.decl(category(a.e())),
            cb.decl(category(b.e())),
            when(
                or(
                    and(is_number(ca.e()), is_number(cb.e())),
                    and(eq(ca.e(), cb.e()), or(is(&ca, STR), is(&ca, BYTES))),
                ),
                vec![ret(bool(true))],
            ),
            when(
                and(is(&ca, CUSTOM), is(&cb, CUSTOM)),
                vec![
                    n.decl(call("zb_any_order_group", vec![a.e()], i64())),
                    when(
                        and(
                            ne(n.e(), int(0)),
                            eq(n.e(), call("zb_any_order_group", vec![b.e()], i64())),
                        ),
                        vec![ret(bool(true))],
                    ),
                ],
            ),
            expr(call("zb_order_error", vec![op.e(), a.e(), b.e()], unit())),
            ret(bool(false)),
        ],
    ));
    d.push(define(
        "zb_any_lt",
        &[&a, &b],
        boolean(),
        vec![
            ca.decl(category(a.e())),
            cb.decl(category(b.e())),
            when(
                and(is(&ca, STR), is(&cb, STR)),
                vec![ret(call(
                    "zb_str_lt",
                    vec![get_str(a.e()), get_str(b.e())],
                    boolean(),
                ))],
            ),
            when(
                and(is_number(ca.e()), is_number(cb.e())),
                vec![
                    when(
                        or(is(&ca, FLOAT), is(&cb, FLOAT)),
                        vec![ret(float_order(policy, "lt", (&a, &ca), (&b, &cb)))],
                    ),
                    ret(lt(number_i64(a.e(), ca.e()), number_i64(b.e(), cb.e()))),
                ],
            ),
            ret(call("zb_any_lt_other", vec![a.e(), b.e()], boolean())),
        ],
    ));
    // `a < b` of values that are neither two numbers nor two strings.
    d.push(define(
        "zb_any_lt_other",
        &[&a, &b],
        boolean(),
        vec![
            ca.decl(category(a.e())),
            cb.decl(category(b.e())),
            when_big(
                policy,
                wide_numbers(&a, &b),
                vec![ret(lt(
                    call("zb_wide_order", vec![a.e(), b.e()], i64()),
                    int(0),
                ))],
            ),
            when(
                and(is_set(a.e()), is_set(b.e())),
                vec![ret(and(
                    call(
                        "zb_set_issubset",
                        vec![raw_set(a.e()), raw_set(b.e())],
                        boolean(),
                    ),
                    not(call(
                        "zb_set_eq",
                        vec![raw_set(a.e()), raw_set(b.e())],
                        boolean(),
                    )),
                ))],
            ),
            when(
                or(
                    and(is(&ca, CUSTOM), is_instance(a.e())),
                    and(is(&cb, CUSTOM), is_instance(b.e())),
                ),
                vec![ret(call(
                    "zb_hook_instance_lt",
                    vec![a.e(), b.e()],
                    boolean(),
                ))],
            ),
            when(
                and(is(&ca, CUSTOM), is(&cb, CUSTOM)),
                vec![
                    when(
                        keyed_set_pair(a.e(), b.e()),
                        vec![ret(call(
                            "zb_hook_shaped_set_le",
                            vec![a.e(), b.e(), bool(true)],
                            boolean(),
                        ))],
                    ),
                    when(
                        not(call(
                            "zb_any_orderable",
                            vec![int(0), a.e(), b.e()],
                            boolean(),
                        )),
                        vec![ret(bool(false))],
                    ),
                    ret(call(
                        "zb_list_lt_any",
                        vec![iter(a.e()), iter(b.e())],
                        boolean(),
                    )),
                ],
            ),
            when(
                and(is(&ca, BYTES), is(&cb, BYTES)),
                vec![ret(call(
                    "zb_str_lt",
                    vec![get_str(a.e()), get_str(b.e())],
                    boolean(),
                ))],
            ),
            expr(call("zb_order_error", vec![int(0), a.e(), b.e()], unit())),
            ret(bool(false)),
        ],
    ));
    d.push(define(
        "zb_any_le",
        &[&a, &b],
        boolean(),
        vec![
            // Two numbers first, as zb_any_lt takes them.
            ca.decl(category(a.e())),
            cb.decl(category(b.e())),
            when(
                and(is_number(ca.e()), is_number(cb.e())),
                vec![
                    when(
                        or(is(&ca, FLOAT), is(&cb, FLOAT)),
                        vec![ret(float_order(policy, "le", (&a, &ca), (&b, &cb)))],
                    ),
                    ret(le(number_i64(a.e(), ca.e()), number_i64(b.e(), cb.e()))),
                ],
            ),
            when_big(
                policy,
                wide_numbers(&a, &b),
                vec![ret(le(
                    call("zb_wide_order", vec![a.e(), b.e()], i64()),
                    int(0),
                ))],
            ),
            when(
                and(is_set(a.e()), is_set(b.e())),
                vec![ret(call(
                    "zb_set_issubset",
                    vec![raw_set(a.e()), raw_set(b.e())],
                    boolean(),
                ))],
            ),
            when(
                or(
                    and(eq(category(a.e()), int(CUSTOM)), is_instance(a.e())),
                    and(eq(category(b.e()), int(CUSTOM)), is_instance(b.e())),
                ),
                vec![ret(call(
                    "zb_hook_instance_le",
                    vec![a.e(), b.e()],
                    boolean(),
                ))],
            ),
            when(
                and(is(&ca, CUSTOM), is(&cb, CUSTOM)),
                vec![when(
                    keyed_set_pair(a.e(), b.e()),
                    vec![ret(call(
                        "zb_hook_shaped_set_le",
                        vec![a.e(), b.e(), bool(false)],
                        boolean(),
                    ))],
                )],
            ),
            when(
                not(call(
                    "zb_any_orderable",
                    vec![int(1), a.e(), b.e()],
                    boolean(),
                )),
                vec![ret(bool(false))],
            ),
            ret(not(call("zb_any_lt", vec![b.e(), a.e()], boolean()))),
        ],
    ));
    // `a > b` and `a >= b`: the reverse of the two above, except that an
    // instance is asked for the operator itself first, and that an error
    // names it.
    for (name, code, reverse) in [("gt", 2, "zb_any_lt"), ("ge", 3, "zb_any_le")] {
        let other = format!("zb_any_{name}_other");
        let compare = |l: Expr, r: Expr| if code == 2 { lt(r, l) } else { le(r, l) };
        d.push(define(
            &format!("zb_any_{name}"),
            &[&a, &b],
            boolean(),
            vec![
                ca.decl(category(a.e())),
                cb.decl(category(b.e())),
                when(
                    and(is_number(ca.e()), is_number(cb.e())),
                    vec![
                        when(
                            or(is(&ca, FLOAT), is(&cb, FLOAT)),
                            vec![ret(float_order(policy, name, (&a, &ca), (&b, &cb)))],
                        ),
                        ret(compare(
                            number_i64(a.e(), ca.e()),
                            number_i64(b.e(), cb.e()),
                        )),
                    ],
                ),
                ret(call(&other, vec![a.e(), b.e()], boolean())),
            ],
        ));
        d.push(define(
            &other,
            &[&a, &b],
            boolean(),
            vec![
                when_big(
                    policy,
                    wide_numbers(&a, &b),
                    // The order with the operands exchanged, which has no
                    // answer that a NaN satisfies.
                    {
                        let order = call("zb_wide_order", vec![b.e(), a.e()], i64());
                        vec![ret(if code == 2 {
                            lt(order, int(0))
                        } else {
                            le(order, int(0))
                        })]
                    },
                ),
                when(
                    or(is_instance(a.e()), is_instance(b.e())),
                    vec![ret(call(
                        &format!("zb_hook_instance_{name}"),
                        vec![a.e(), b.e()],
                        boolean(),
                    ))],
                ),
                when(
                    not(call(
                        "zb_any_orderable",
                        vec![int(code), a.e(), b.e()],
                        boolean(),
                    )),
                    vec![ret(bool(false))],
                ),
                ret(call(reverse, vec![b.e(), a.e()], boolean())),
            ],
        ));
    }
    // Keep a known integer unboxed while comparing it with a dynamic
    // number. Other kinds retain the language's rich-comparison path.
    for op in ["eq", "lt", "le", "gt", "ge"] {
        for int_left in [true, false] {
            let n = local("n", i64());
            let value = local("value", any());
            let cat = local("cat", i64());
            let name = if int_left {
                format!("zb_i64_{op}_any")
            } else {
                format!("zb_any_{op}_i64")
            };
            let pair = |other: Expr| {
                if int_left {
                    (n.e(), other)
                } else {
                    (other, n.e())
                }
            };
            let (l, r) = pair(number_i64(value.e(), cat.e()));
            let integral = match op {
                "eq" => eq(l, r),
                "lt" => lt(l, r),
                "le" => le(l, r),
                "gt" => lt(r, l),
                _ => le(r, l),
            };
            let float_cmp = if op == "eq" {
                call("zb_eq_if", vec![n.e(), get_f64(value.e())], boolean())
            } else {
                let (l, r) = pair(get_f64(value.e()));
                let (op, l, r, int_first) = match op {
                    "gt" => ("lt", r, l, !int_left),
                    "ge" => ("le", r, l, !int_left),
                    _ => (op, l, r, int_left),
                };
                call(
                    &format!("zb_{op}_{}", if int_first { "if" } else { "fi" }),
                    vec![l, r],
                    boolean(),
                )
            };
            let boxed = box_i64(n.e());
            let args = if int_left {
                vec![boxed, value.e()]
            } else {
                vec![value.e(), boxed]
            };
            let params = if int_left { [&n, &value] } else { [&value, &n] };
            d.push(define(
                &name,
                &params,
                boolean(),
                vec![
                    cat.decl(category(value.e())),
                    when(
                        if policy.bool_is_number {
                            is_integral(&cat)
                        } else {
                            is_int(&cat)
                        },
                        vec![ret(integral)],
                    ),
                    when(is(&cat, FLOAT), vec![ret(float_cmp)]),
                    ret(call(&format!("zb_any_{op}"), args, boolean())),
                ],
            ));
        }
    }
    // Two boxed heap objects are the same when they hold the same
    // address; a box's own address means nothing, boxes are made freely.
    d.push(define(
        "zb_any_same",
        &[&a, &b],
        boolean(),
        vec![
            when(
                or(
                    ne(category(a.e()), int(CUSTOM)),
                    ne(category(b.e()), int(CUSTOM)),
                ),
                vec![ret(call("zb_any_is", vec![a.e(), b.e()], boolean()))],
            ),
            ret(eq(
                cast(raw_any(a.e()), usize()),
                cast(raw_any(b.e()), usize()),
            )),
        ],
    ));
    // Identity: the singletons compare by category, heap objects by
    // address, everything else by kind and value.
    let nan = |x: &Local| {
        let read = || call("zb_box_get_f64", vec![x.e()], f64());
        ne(read(), read())
    };
    d.push(define(
        "zb_any_is",
        &[&a, &b],
        boolean(),
        vec![
            ca.decl(category(a.e())),
            cb.decl(category(b.e())),
            when(
                or(is(&ca, NONE), is(&cb, NONE)),
                vec![ret(eq(ca.e(), cb.e()))],
            ),
            when(
                and(is(&ca, CUSTOM), is(&cb, CUSTOM)),
                vec![ret(eq(
                    cast(raw_any(a.e()), usize()),
                    cast(raw_any(b.e()), usize()),
                ))],
            ),
            // Values of two categories are two objects, however they
            // compare; an int of either sign is one category.
            when(
                and(ne(ca.e(), cb.e()), not(and(is_int(&ca), is_int(&cb)))),
                vec![ret(bool(false))],
            ),
            when(
                is(&ca, FLOAT),
                vec![when(and(nan(&a), nan(&b)), vec![ret(bool(true))])],
            ),
            ret(call("zb_any_eq", vec![a.e(), b.e()], boolean())),
        ],
    ));
    // A number for what [`zb_any_is`] tells apart: a heap object's address,
    // and an odd number for a value, which no address is.
    d.push(define_cold(
        "zb_any_id",
        &[&a],
        i64(),
        vec![
            when(
                eq(category(a.e()), int(CUSTOM)),
                vec![ret(cast(raw_any(a.e()), i64()))],
            ),
            ca.decl(category(a.e())),
            when(is_int(&ca), vec![ca.set(int(0))]),
            ret(add(
                mul(call("zb_any_hash", vec![a.e()], i64()), int(16)),
                add(mul(ca.e(), int(2)), int(1)),
            )),
        ],
    ));
    let container = local("container", any());
    let item = local("item", any());
    d.push(define(
        "zb_any_contains",
        &[&container, &item],
        boolean(),
        vec![
            cat.decl(category(container.e())),
            when(
                and(is(&cat, STR), eq(category(item.e()), int(STR))),
                vec![ret(call(
                    "zb_str_contains",
                    vec![get_str(container.e()), get_str(item.e())],
                    boolean(),
                ))],
            ),
            when(
                is_set(container.e()),
                vec![ret(call(
                    "zb_set_contains",
                    vec![raw_set(container.e()), item.e()],
                    boolean(),
                ))],
            ),
            when(
                is_dict(container.e()),
                vec![ret(call(
                    "zb_dict_contains",
                    vec![raw_dict(container.e()), item.e()],
                    boolean(),
                ))],
            ),
            // An instance answers through its class's `__contains__`.
            when(
                is_instance(container.e()),
                vec![ret(call(
                    "zb_hook_instance_contains",
                    vec![container.e(), item.e()],
                    boolean(),
                ))],
            ),
            when(
                is_keyed(container.e()),
                vec![ret(call(
                    "zb_hook_shaped_contains",
                    vec![container.e(), item.e()],
                    boolean(),
                ))],
            ),
            when(
                is(&cat, CUSTOM),
                vec![ret(call(
                    "zb_any_contains_iter",
                    vec![container.e(), item.e()],
                    boolean(),
                ))],
            ),
            type_error(add(
                add(text("argument of type "), quoted(type_name(container.e()))),
                text(" is not a container or iterable"),
            )),
            ret(bool(false)),
        ],
    ));
    // Membership by iterating: what a container with no membership
    // test of its own answers.
    let src = local("src", any());
    let one = local("one", anys.clone());
    d.push(define(
        "zb_any_contains_iter",
        &[&container, &item],
        boolean(),
        vec![
            src.decl(call("zb_iter_source", vec![container.e()], any())),
            when(
                not(call("zb_iter_is_lazy", vec![src.e()], boolean())),
                vec![ret(call(
                    "zb_list_contains_any",
                    vec![iter(src.e()), item.e()],
                    boolean(),
                ))],
            ),
            // Read no further than the item found.
            one.decl(list(Vec::new(), anys.clone())),
            while_(
                call("zb_iter_refill", vec![src.e(), one.e()], boolean()),
                vec![when(
                    call("zb_list_contains_any", vec![one.e(), item.e()], boolean()),
                    vec![ret(bool(true))],
                )],
            ),
            ret(bool(false)),
        ],
    ));
    d.push(define(
        "zb_any_len",
        &[&x],
        i64(),
        vec![
            cat.decl(category(x.e())),
            when(
                is(&cat, STR),
                vec![ret(call("zb_str_chars_len", vec![get_str(x.e())], i64()))],
            ),
            when(
                is(&cat, BYTES),
                vec![ret(call("zb_str_len", vec![get_str(x.e())], i64()))],
            ),
            when(
                is(&cat, CUSTOM),
                vec![
                    when(
                        is_instance(x.e()),
                        vec![ret(call(
                            "zb_any_as_i64",
                            vec![call("zb_hook_instance_unary", vec![int(8), x.e()], any())],
                            i64(),
                        ))],
                    ),
                    ret(call("zb_seq_len_any", vec![x.e()], i64())),
                ],
            ),
            type_error(add(
                add(text("object of type "), quoted(type_name(x.e()))),
                text(" has no len()"),
            )),
            ret(int(0)),
        ],
    ));

    // A value read back as the type it was declared to be. Unlike the
    // conversions below these change nothing: a box of another type
    // is a TypeError.
    d.push(define(
        "zb_any_as_i64",
        &[&x],
        i64(),
        vec![
            cat.decl(category(x.e())),
            when_big(policy, is(&cat, BIG), vec![past_word(), ret(int(0))]),
            when(
                not(is_integral(&cat)),
                vec![type_error(add(
                    quoted(type_name(x.e())),
                    text(" object cannot be interpreted as an integer"),
                ))],
            ),
            ret(number_i64(x.e(), cat.e())),
        ],
    ));
    d.push(define(
        "zb_any_as_f64",
        &[&x],
        f64(),
        vec![
            cat.decl(category(x.e())),
            when_big(
                policy,
                is(&cat, BIG),
                vec![ret(call("zb_wide_f64", vec![x.e()], f64()))],
            ),
            when(
                not(is_number(cat.e())),
                vec![type_error(add(
                    text("must be real number, not "),
                    type_name(x.e()),
                ))],
            ),
            ret(number_f64(x.e(), cat.e())),
        ],
    ));
    d.push(define(
        "zb_any_as_str",
        &[&x],
        string(),
        vec![
            cat.decl(category(x.e())),
            when(
                not(is(&cat, STR)),
                vec![type_error(add(
                    add(text("expected str instance, "), type_name(x.e())),
                    text(" found"),
                ))],
            ),
            ret(get_str(x.e())),
        ],
    ));
    d.push(define(
        "zb_any_as_bool",
        &[&x],
        boolean(),
        vec![
            cat.decl(category(x.e())),
            when_big(policy, is(&cat, BIG), vec![ret(bool(true))]),
            when(
                not(is_integral(&cat)),
                vec![type_error(add(
                    quoted(type_name(x.e())),
                    text(" object cannot be interpreted as an integer"),
                ))],
            ),
            ret(ne(number_i64(x.e(), cat.e()), int(0))),
        ],
    ));

    // Conversions.
    d.push(define(
        "zb_any_int",
        &[&x],
        i64(),
        vec![
            cat.decl(category(x.e())),
            when_big(policy, is(&cat, BIG), vec![past_word(), ret(int(0))]),
            when(
                is(&cat, FLOAT),
                vec![ret(crate::math::whole(policy, get_f64(x.e())))],
            ),
            when(
                and(is(&cat, CUSTOM), is_instance(x.e())),
                vec![ret(call(
                    "zb_any_as_i64",
                    vec![call("zb_hook_instance_unary", vec![int(3), x.e()], any())],
                    i64(),
                ))],
            ),
            when(
                is(&cat, STR),
                vec![ret(call("zb_int_of_str", vec![get_str(x.e())], i64()))],
            ),
            when(
                is(&cat, BYTES),
                vec![
                    when(
                        eq(
                            call("zb_str_is_int_literal", vec![get_str(x.e())], i64()),
                            int(0),
                        ),
                        vec![fatal(
                            "ValueError",
                            add(
                                text("invalid literal for int() with base 10: "),
                                repr_of(x.e()),
                            ),
                        )],
                    ),
                    ret(crate::bytes::parsed(policy, get_str(x.e()))),
                ],
            ),
            when(
                not(is_number(cat.e())),
                vec![type_error(add(
                    text(
                        "int() argument must be a string, a bytes-like object \
                         or a real number, not ",
                    ),
                    quoted(type_name(x.e())),
                ))],
            ),
            ret(number_i64(x.e(), cat.e())),
        ],
    ));
    d.push(define(
        "zb_any_float",
        &[&x],
        f64(),
        vec![
            cat.decl(category(x.e())),
            when_big(
                policy,
                is(&cat, BIG),
                vec![ret(call("zb_wide_f64", vec![x.e()], f64()))],
            ),
            when(
                is(&cat, STR),
                vec![ret(call("zb_float_of_str", vec![get_str(x.e())], f64()))],
            ),
            when(
                and(is(&cat, CUSTOM), is_instance(x.e())),
                vec![ret(call("zb_any_real", vec![x.e()], f64()))],
            ),
            when(
                is(&cat, BYTES),
                vec![
                    when(
                        and(
                            eq(
                                call("zb_str_is_float_literal", vec![get_str(x.e())], i64()),
                                int(0),
                            ),
                            eq(
                                call("zb_str_is_int_literal", vec![get_str(x.e())], i64()),
                                int(0),
                            ),
                        ),
                        vec![fatal(
                            "ValueError",
                            add(text("could not convert string to float: "), repr_of(x.e())),
                        )],
                    ),
                    ret(crate::bytes::parsed_float(get_str(x.e()))),
                ],
            ),
            when(
                not(is_number(cat.e())),
                vec![type_error(add(
                    text("float() argument must be a string or a real number, not "),
                    quoted(type_name(x.e())),
                ))],
            ),
            ret(number_f64(x.e(), cat.e())),
        ],
    ));
    // The number a function of real numbers is given: an instance
    // answers through its class.
    d.push(define(
        "zb_any_real",
        &[&x],
        f64(),
        vec![
            when(
                and(eq(category(x.e()), int(CUSTOM)), is_instance(x.e())),
                vec![ret(call(
                    "zb_any_as_f64",
                    vec![call("zb_hook_instance_unary", vec![int(4), x.e()], any())],
                    f64(),
                ))],
            ),
            ret(call("zb_any_as_f64", vec![x.e()], f64())),
        ],
    ));
    // The position `i` names in the sequence `x`.
    let at = local("i", any());
    let held = local("held", i64());
    d.push(define(
        "zb_any_index",
        &[&at, &x],
        i64(),
        vec![
            cat.decl(category(at.e())),
            when(is_integral(&cat), vec![ret(number_i64(at.e(), cat.e()))]),
            when_big(
                policy,
                is(&cat, BIG),
                vec![bigval::not_index_sized("IndexError"), ret(int(0))],
            ),
            when(
                and(is(&cat, CUSTOM), is_instance(at.e())),
                vec![ret(call(
                    "zb_any_as_i64",
                    vec![call("zb_hook_instance_unary", vec![int(7), at.e()], any())],
                    i64(),
                ))],
            ),
            held.decl(category(x.e())),
            when(
                is(&held, STR),
                vec![type_error(add(
                    text("string indices must be integers, not "),
                    quoted(type_name(at.e())),
                ))],
            ),
            type_error(add(
                add(
                    if_expr(is(&held, BYTES), text("byte"), type_name(x.e())),
                    text(" indices must be integers or slices, not "),
                ),
                type_name(at.e()),
            )),
            ret(int(0)),
        ],
    ));
    // A subscript of a typed sequence.
    d.push(define(
        "zb_any_position",
        &[&at],
        i64(),
        vec![
            cat.decl(category(at.e())),
            when(is_integral(&cat), vec![ret(number_i64(at.e(), cat.e()))]),
            when_big(
                policy,
                is(&cat, BIG),
                vec![bigval::not_index_sized("IndexError"), ret(int(0))],
            ),
            ret(call("zb_any_as_i64", vec![at.e()], i64())),
        ],
    ));
    // A slice's bound that may be None, as the position and as its bit in
    // the mask of those given.
    d.push(define(
        "zb_slice_bound_any",
        &[&at],
        i64(),
        vec![
            cat.decl(category(at.e())),
            when(is(&cat, NONE), vec![ret(int(0))]),
            // Past either end of anything there is.
            when_big(
                policy,
                is(&cat, BIG),
                vec![ret(if_expr(
                    lt(
                        call("zb_wide_cmp_f64", vec![at.e(), float(0.0)], i64()),
                        int(0),
                    ),
                    int(-(1 << 62)),
                    int(1 << 62),
                ))],
            ),
            when(
                or(
                    is_integral(&cat),
                    and(is(&cat, CUSTOM), is_instance(at.e())),
                ),
                vec![ret(call("zb_any_index", vec![at.e(), at.e()], i64()))],
            ),
            type_error(text(
                "slice indices must be integers or None or have an __index__ method",
            )),
            ret(int(0)),
        ],
    ));
    let bit = local("bit", i64());
    d.push(define(
        "zb_slice_given",
        &[&at, &bit],
        i64(),
        vec![ret(if_expr(
            eq(category(at.e()), int(NONE)),
            int(0),
            bit.e(),
        ))],
    ));
    // The least int negated has no machine int.
    let least_negated = |x: &Local, cat: &Local| {
        when_big(
            policy,
            and(
                is_integral(cat),
                eq(number_i64(x.e(), cat.e()), int(i64::MIN)),
            ),
            vec![ret(bigval::of_words(bigval::SUB, int(0), int(i64::MIN)))],
        )
    };
    let wide_from = |code: i64, from: i64, x: &Local| {
        call(
            "zb_wide_arith",
            vec![int(code), box_i64(int(from)), x.e()],
            any(),
        )
    };
    d.push(define(
        "zb_any_neg",
        &[&x],
        any(),
        vec![
            cat.decl(category(x.e())),
            when_big(
                policy,
                is(&cat, BIG),
                vec![ret(wide_from(bigval::SUB, 0, &x))],
            ),
            // Times -1, so that zero changes sign.
            when(
                is(&cat, FLOAT),
                vec![ret(box_f64(mul(float(-1.0), get_f64(x.e()))))],
            ),
            when(
                and(is(&cat, CUSTOM), is_instance(x.e())),
                vec![ret(call(
                    "zb_hook_instance_unary",
                    vec![int(0), x.e()],
                    any(),
                ))],
            ),
            when(
                not(is_number(cat.e())),
                vec![
                    type_error(add(
                        text("bad operand type for unary -: "),
                        quoted(type_name(x.e())),
                    )),
                    ret(null(any())),
                ],
            ),
            least_negated(&x, &cat),
            ret(box_i64(sub(int(0), number_i64(x.e(), cat.e())))),
        ],
    ));
    d.push(define(
        "zb_any_pos",
        &[&x],
        any(),
        vec![
            cat.decl(category(x.e())),
            when_big(policy, is(&cat, BIG), vec![ret(x.e())]),
            when(is(&cat, FLOAT), vec![ret(box_f64(get_f64(x.e())))]),
            when(
                and(is(&cat, CUSTOM), is_instance(x.e())),
                vec![ret(call(
                    "zb_hook_instance_unary",
                    vec![int(1), x.e()],
                    any(),
                ))],
            ),
            when(
                not(is_number(cat.e())),
                vec![type_error(add(
                    text("bad operand type for unary +: "),
                    quoted(type_name(x.e())),
                ))],
            ),
            ret(box_i64(number_i64(x.e(), cat.e()))),
        ],
    ));
    let f = local("f", f64());
    let n = local("n", i64());
    d.push(define(
        "zb_any_abs",
        &[&x],
        any(),
        vec![
            cat.decl(category(x.e())),
            when_big(
                policy,
                is(&cat, BIG),
                vec![ret(if_expr(
                    lt(
                        call("zb_wide_cmp_f64", vec![x.e(), float(0.0)], i64()),
                        int(0),
                    ),
                    wide_from(bigval::SUB, 0, &x),
                    x.e(),
                ))],
            ),
            when(
                is(&cat, FLOAT),
                vec![
                    f.decl(get_f64(x.e())),
                    when(lt(f.e(), float(0.0)), vec![f.set(sub(float(0.0), f.e()))]),
                    ret(box_f64(f.e())),
                ],
            ),
            when(
                and(is(&cat, CUSTOM), is_instance(x.e())),
                vec![ret(call(
                    "zb_hook_instance_unary",
                    vec![int(5), x.e()],
                    any(),
                ))],
            ),
            when(
                not(is_number(cat.e())),
                vec![type_error(add(
                    text("bad operand type for abs(): "),
                    quoted(type_name(x.e())),
                ))],
            ),
            least_negated(&x, &cat),
            n.decl(number_i64(x.e(), cat.e())),
            when(lt(n.e(), int(0)), vec![n.set(sub(int(0), n.e()))]),
            ret(box_i64(n.e())),
        ],
    ));
    d.push(define(
        "zb_any_invert",
        &[&x],
        any(),
        vec![
            cat.decl(category(x.e())),
            when_big(
                policy,
                is(&cat, BIG),
                vec![ret(wide_from(bigval::SUB, -1, &x))],
            ),
            when(
                and(is(&cat, CUSTOM), is_instance(x.e())),
                vec![ret(call(
                    "zb_hook_instance_unary",
                    vec![int(2), x.e()],
                    any(),
                ))],
            ),
            when(
                not(is_integral(&cat)),
                vec![type_error(add(
                    text("bad operand type for unary ~: "),
                    quoted(type_name(x.e())),
                ))],
            ),
            ret(box_i64(sub(int(-1), number_i64(x.e(), cat.e())))),
        ],
    ));

    d.extend(arithmetic(policy));

    // Operator codes: 0 +, 1 -, 2 *, 3 /, 4 //, 5 %, 6 **, 7 &, 8 |,
    // 9 ^, 10 <<, 11 >>.
    let code = local("code", i64());
    // The operation a typed operand reaches only when it is None, for the
    // TypeError: kept as a call on that path.
    d.push(define_cold(
        "zb_any_arith_cold",
        &[&code, &a, &b],
        any(),
        vec![ret(call(
            "zb_any_arith",
            vec![code.e(), a.e(), b.e()],
            any(),
        ))],
    ));
    let merged = local("merged", dict_ty.clone());
    // Two numbers compute here. What any other operands do is a function
    // of its own, so a caller that inlines this takes only the numbers.
    d.push(define(
        "zb_any_arith",
        &[&code, &a, &b],
        any(),
        vec![
            ca.decl(category(a.e())),
            cb.decl(category(b.e())),
            when(
                and(is_number(ca.e()), is_number(cb.e())),
                vec![
                    when(
                        or(is(&ca, FLOAT), is(&cb, FLOAT)),
                        vec![ret(call(
                            "zb_arith_f64",
                            vec![
                                code.e(),
                                number_f64(a.e(), ca.e()),
                                number_f64(b.e(), cb.e()),
                            ],
                            any(),
                        ))],
                    ),
                    ret(call(
                        "zb_arith_i64",
                        vec![
                            code.e(),
                            number_i64(a.e(), ca.e()),
                            number_i64(b.e(), cb.e()),
                        ],
                        any(),
                    )),
                ],
            ),
            ret(call(
                "zb_any_arith_other",
                vec![code.e(), a.e(), b.e()],
                any(),
            )),
        ],
    ));
    // Under a mask, where the low 64 bits of an int result are all that is
    // read: a sum, difference, product or left shift keeps just those.
    let (p, q) = (local("p", i64()), local("q", i64()));
    let on = |op: i64, value: Expr| when(eq(code.e(), int(op)), vec![ret(box_i64(value))]);
    d.push(define(
        "zb_any_arith_word",
        &[&code, &a, &b],
        any(),
        vec![
            ca.decl(category(a.e())),
            cb.decl(category(b.e())),
            when(
                and(is_integral(&ca), is_integral(&cb)),
                vec![
                    p.decl(number_i64(a.e(), ca.e())),
                    q.decl(number_i64(b.e(), cb.e())),
                    on(0, add(p.e(), q.e())),
                    on(1, sub(p.e(), q.e())),
                    on(2, mul(p.e(), q.e())),
                    when(
                        and(ge(q.e(), int(0)), lt(q.e(), int(64))),
                        vec![on(10, shl(p.e(), q.e()))],
                    ),
                ],
            ),
            ret(call("zb_any_arith", vec![code.e(), a.e(), b.e()], any())),
        ],
    ));
    let is_sequence = |cat: &Local, x: Expr| {
        or(
            or(is(cat, STR), is(cat, BYTES)),
            and(
                is(cat, CUSTOM),
                or(is_tuple(x.clone()), str_eq(type_name(x), text(names.list))),
            ),
        )
    };
    // What arithmetic without an operator for its operands raises. The
    // result is never read.
    d.push(define(
        "zb_any_arith_refused",
        &[&code, &a, &b],
        any(),
        vec![
            ca.decl(category(a.e())),
            cb.decl(category(b.e())),
            when(
                and(
                    eq(code.e(), int(0)),
                    or(
                        is(&ca, STR),
                        and(
                            is(&ca, CUSTOM),
                            or(is_tuple(a.e()), str_eq(type_name(a.e()), text(names.list))),
                        ),
                    ),
                ),
                vec![
                    type_error(
                        [
                            text("can only concatenate "),
                            type_name(a.e()),
                            text(" (not \""),
                            type_name(b.e()),
                            text("\") to "),
                            type_name(a.e()),
                        ]
                        .into_iter()
                        .reduce(add)
                        .expect("the parts"),
                    ),
                    ret(null(any())),
                ],
            ),
            when(
                and(is(&ca, BYTES), eq(code.e(), int(0))),
                vec![
                    type_error(add(
                        add(text("can't concat "), type_name(b.e())),
                        text(" to bytes"),
                    )),
                    ret(null(any())),
                ],
            ),
            when(
                and(
                    eq(code.e(), int(2)),
                    or(is_sequence(&ca, a.e()), is_sequence(&cb, b.e())),
                ),
                vec![
                    type_error(add(
                        text("can't multiply sequence by non-int of type "),
                        quoted(type_name(if_expr(is_sequence(&ca, a.e()), b.e(), a.e()))),
                    )),
                    ret(null(any())),
                ],
            ),
            type_error(add(
                add(
                    add(
                        add(
                            add(
                                text("unsupported operand type(s) for "),
                                call("zb_arith_op_text", vec![code.e()], string()),
                            ),
                            text(": "),
                        ),
                        quoted(type_name(a.e())),
                    ),
                    text(" and "),
                ),
                quoted(type_name(b.e())),
            )),
            ret(null(any())),
        ],
    ));
    // `a // b` and `a % b`, which two ints divide once for.
    let (quotient, rest) = (local("quotient", any()), local("rest", anys.clone()));
    let pair = zyntax_typed_ast::Type::Tuple(vec![any(), any()]);
    d.push(define(
        "zb_any_divmod",
        &[&a, &b],
        pair.clone(),
        vec![
            when_big(
                policy,
                and(
                    and(
                        wide_numbers(&a, &b),
                        and(
                            ne(category(a.e()), int(FLOAT)),
                            ne(category(b.e()), int(FLOAT)),
                        ),
                    ),
                    or(
                        is_big(b.e()),
                        ne(call("zb_num_int", vec![b.e()], i64()), int(0)),
                    ),
                ),
                vec![
                    rest.decl(list(vec![null(any())], anys.clone())),
                    quotient.decl(call(
                        "zb_wide_divmod_raw",
                        vec![a.e(), b.e(), fld(rest.e(), "data", i64())],
                        any(),
                    )),
                    ret(tuple(
                        vec![quotient.e(), idx(rest.e(), int(0), any())],
                        pair.clone(),
                    )),
                ],
            ),
            quotient.decl(call(
                "zb_any_arith",
                vec![int(bigval::FLOORDIV), a.e(), b.e()],
                any(),
            )),
            ret(tuple(
                vec![
                    quotient.e(),
                    call("zb_any_arith", vec![int(bigval::MOD), a.e(), b.e()], any()),
                ],
                pair,
            )),
        ],
    ));
    d.push(define(
        "zb_any_arith_other",
        &[&code, &a, &b],
        any(),
        vec![
            ca.decl(category(a.e())),
            cb.decl(category(b.e())),
            when_big(
                policy,
                and(
                    wide_numbers(&a, &b),
                    // No bit operation takes a float.
                    or(
                        lt(code.e(), int(7)),
                        and(ne(ca.e(), int(FLOAT)), ne(cb.e(), int(FLOAT))),
                    ),
                ),
                vec![ret(call(
                    "zb_wide_numbers",
                    vec![code.e(), a.e(), b.e()],
                    any(),
                ))],
            ),
            when_big(
                policy,
                and(
                    eq(code.e(), int(2)),
                    and(
                        or(is(&ca, BIG), is(&cb, BIG)),
                        call("zb_wide_repeats", vec![a.e(), b.e()], boolean()),
                    ),
                ),
                vec![bigval::not_index_sized("OverflowError"), ret(null(any()))],
            ),
            when(
                and(and(is(&ca, STR), is(&cb, STR)), eq(code.e(), int(0))),
                vec![ret(box_str(add(get_str(a.e()), get_str(b.e()))))],
            ),
            when(
                and(and(is(&ca, BYTES), is(&cb, BYTES)), eq(code.e(), int(0))),
                vec![ret(box_bytes(add(get_str(a.e()), get_str(b.e()))))],
            ),
            when(
                and(and(is(&ca, BYTES), eq(code.e(), int(2))), is_integral(&cb)),
                vec![ret(box_bytes(call(
                    "zb_bytes_repeat",
                    vec![get_str(a.e()), number_i64(b.e(), cb.e())],
                    string(),
                )))],
            ),
            when(
                and(and(is(&cb, BYTES), eq(code.e(), int(2))), is_integral(&ca)),
                vec![ret(box_bytes(call(
                    "zb_bytes_repeat",
                    vec![get_str(b.e()), number_i64(a.e(), ca.e())],
                    string(),
                )))],
            ),
            // A list or tuple repeated: `xs * n` and `n * xs`.
            when(
                and(
                    eq(code.e(), int(2)),
                    or(
                        and(is(&ca, CUSTOM), is_integral(&cb)),
                        and(is(&cb, CUSTOM), is_integral(&ca)),
                    ),
                ),
                {
                    let (seq, n) = (local("seq", any()), local("n", i64()));
                    let repeat = |k: Kind| {
                        let repeated = call(
                            &format!("zb_list_repeat_{}", k.suffix()),
                            vec![
                                call(
                                    &format!("zb_unbox_list_raw_{}", k.suffix()),
                                    vec![seq.e()],
                                    list_of(list_type, k.ty()),
                                ),
                                n.e(),
                            ],
                            list_of(list_type, k.ty()),
                        );
                        when(
                            eq(kind(seq.e()), int(k.list_tag() >> 8)),
                            vec![ret(call(
                                &format!("zb_list_box_{}", k.suffix()),
                                vec![repeated],
                                any(),
                            ))],
                        )
                    };
                    vec![
                        seq.decl(a.e()),
                        n.decl(int(0)),
                        if_(
                            is(&ca, CUSTOM),
                            vec![n.set(number_i64(b.e(), cb.e()))],
                            vec![seq.set(b.e()), n.set(number_i64(a.e(), ca.e()))],
                        ),
                        when(
                            is_tuple(seq.e()),
                            vec![ret(call(
                                "zb_box_tuple",
                                vec![call(
                                    "zb_list_repeat_any",
                                    vec![raw_any(seq.e()), n.e()],
                                    anys.clone(),
                                )],
                                any(),
                            ))],
                        ),
                        repeat(Kind::Any),
                        repeat(Kind::Int),
                        repeat(Kind::Float),
                        repeat(Kind::Str),
                    ]
                },
            ),
            when(
                and(is(&ca, STR), eq(code.e(), int(5))),
                vec![ret(box_str(call(
                    "zb_str_percent",
                    vec![get_str(a.e()), b.e()],
                    string(),
                )))],
            ),
            when(
                and(and(is(&ca, STR), eq(code.e(), int(2))), is_integral(&cb)),
                vec![ret(box_str(call(
                    "zb_str_repeat",
                    vec![get_str(a.e()), number_i64(b.e(), cb.e())],
                    string(),
                )))],
            ),
            when(
                and(and(is(&cb, STR), eq(code.e(), int(2))), is_integral(&ca)),
                vec![ret(box_str(call(
                    "zb_str_repeat",
                    vec![get_str(b.e()), number_i64(a.e(), ca.e())],
                    string(),
                )))],
            ),
            when(
                and(is(&ca, CUSTOM), is(&cb, CUSTOM)),
                vec![when(
                    keyed_set_pair(a.e(), b.e()),
                    vec![ret(call(
                        "zb_hook_shaped_set_arith",
                        vec![code.e(), a.e(), b.e()],
                        any(),
                    ))],
                )],
            ),
            when(
                and(is_set(a.e()), is_set(b.e())),
                vec![
                    when(
                        eq(code.e(), int(1)),
                        vec![ret(call(
                            "zb_set_box",
                            vec![call(
                                "zb_set_sub",
                                vec![raw_set(a.e()), raw_set(b.e())],
                                set_ty.clone(),
                            )],
                            any(),
                        ))],
                    ),
                    when(
                        eq(code.e(), int(7)),
                        vec![ret(call(
                            "zb_set_box",
                            vec![call(
                                "zb_set_and",
                                vec![raw_set(a.e()), raw_set(b.e())],
                                set_ty.clone(),
                            )],
                            any(),
                        ))],
                    ),
                    when(
                        eq(code.e(), int(8)),
                        vec![ret(call(
                            "zb_set_box",
                            vec![call(
                                "zb_set_or",
                                vec![raw_set(a.e()), raw_set(b.e())],
                                set_ty.clone(),
                            )],
                            any(),
                        ))],
                    ),
                    when(
                        eq(code.e(), int(9)),
                        vec![ret(call(
                            "zb_set_box",
                            vec![call(
                                "zb_set_xor",
                                vec![raw_set(a.e()), raw_set(b.e())],
                                set_ty.clone(),
                            )],
                            any(),
                        ))],
                    ),
                ],
            ),
            // An instance on either side takes part through its class.
            when(
                or(
                    and(is(&ca, CUSTOM), is_instance(a.e())),
                    and(is(&cb, CUSTOM), is_instance(b.e())),
                ),
                vec![ret(call(
                    "zb_hook_instance_arith",
                    vec![code.e(), a.e(), b.e()],
                    any(),
                ))],
            ),
            when(
                and(and(is(&ca, CUSTOM), is(&cb, CUSTOM)), eq(code.e(), int(0))),
                vec![
                    when(
                        and(is_tuple(a.e()), is_tuple(b.e())),
                        vec![ret(call(
                            "zb_box_tuple",
                            vec![call(
                                "zb_list_concat_any",
                                vec![
                                    call("zb_unbox_tuple", vec![a.e()], anys.clone()),
                                    call("zb_unbox_tuple", vec![b.e()], anys.clone()),
                                ],
                                anys.clone(),
                            )],
                            any(),
                        ))],
                    ),
                    when(
                        and(
                            str_eq(type_name(a.e()), text(names.list)),
                            str_eq(type_name(b.e()), text(names.list)),
                        ),
                        vec![ret(call(
                            "zb_list_box_any",
                            vec![call(
                                "zb_list_concat_any",
                                vec![iter(a.e()), iter(b.e())],
                                anys.clone(),
                            )],
                            any(),
                        ))],
                    ),
                ],
            ),
            when(
                and(
                    eq(code.e(), int(8)),
                    call("zb_any_dict_pair", vec![a.e(), b.e()], boolean()),
                ),
                vec![
                    merged.decl(call("zb_dict_from_any", vec![a.e()], dict_ty.clone())),
                    expr(call(
                        "zb_dict_update",
                        vec![
                            merged.e(),
                            call("zb_dict_from_any", vec![b.e()], dict_ty.clone()),
                        ],
                        unit(),
                    )),
                    ret(call("zb_dict_box", vec![merged.e()], any())),
                ],
            ),
            ret(call(
                "zb_any_arith_refused",
                vec![code.e(), a.e(), b.e()],
                any(),
            )),
        ],
    ));
    // The same with an integer on one side, which is then never boxed:
    // a number on the other side computes directly, anything else goes
    // the general way.
    let m = local("m", i64());
    d.push(define(
        "zb_any_arith_i64",
        &[&code, &a, &m],
        any(),
        vec![
            ca.decl(category(a.e())),
            when(
                is_number(ca.e()),
                vec![
                    when(
                        is(&ca, FLOAT),
                        vec![ret(call(
                            "zb_arith_f64",
                            vec![code.e(), get_f64(a.e()), cast(m.e(), f64())],
                            any(),
                        ))],
                    ),
                    ret(call(
                        "zb_arith_i64",
                        vec![code.e(), number_i64(a.e(), ca.e()), m.e()],
                        any(),
                    )),
                ],
            ),
            ret(call(
                "zb_any_arith",
                vec![code.e(), a.e(), box_i64(m.e())],
                any(),
            )),
        ],
    ));
    d.push(define(
        "zb_i64_arith_any",
        &[&code, &m, &b],
        any(),
        vec![
            cb.decl(category(b.e())),
            when(
                is_number(cb.e()),
                vec![
                    when(
                        is(&cb, FLOAT),
                        vec![ret(call(
                            "zb_arith_f64",
                            vec![code.e(), cast(m.e(), f64()), get_f64(b.e())],
                            any(),
                        ))],
                    ),
                    ret(call(
                        "zb_arith_i64",
                        vec![code.e(), m.e(), number_i64(b.e(), cb.e())],
                        any(),
                    )),
                ],
            ),
            ret(call(
                "zb_any_arith",
                vec![code.e(), box_i64(m.e()), b.e()],
                any(),
            )),
        ],
    ));

    // Sequences behind a box.
    let unbox = |k: Kind, x: Expr| {
        call(
            &format!("zb_unbox_list_raw_{}", k.suffix()),
            vec![x],
            list_of(list_type, k.ty()),
        )
    };
    let to_any = |k: Kind, xs: Expr| {
        call(
            &format!("zb_list_to_any_{}", k.suffix()),
            vec![xs],
            anys.clone(),
        )
    };
    let kind_is = |k: Kind, x: Expr| eq(kind(x), int(k.list_tag() >> 8));
    d.push(define(
        "zb_any_iter",
        &[&x],
        anys.clone(),
        vec![
            when(
                eq(tag(x.e()), int(Kind::Any.list_tag())),
                vec![ret(call(
                    "zb_unbox_list_raw_any",
                    vec![x.e()],
                    anys.clone(),
                ))],
            ),
            when(
                eq(tag(x.e()), int(TUPLE_TAG)),
                vec![ret(call("zb_unbox_tuple_raw", vec![x.e()], anys.clone()))],
            ),
            // A generator is run to exhaustion, by the frontend.
            when(
                eq(tag(x.e()), int(GEN_TAG)),
                vec![ret(call("zb_hook_gen_items", vec![x.e()], anys.clone()))],
            ),
            cat.decl(category(x.e())),
            when(
                is(&cat, STR),
                vec![ret(to_any(
                    Kind::Str,
                    call(
                        "zb_str_chars",
                        vec![get_str(x.e())],
                        list_of(list_type, string()),
                    ),
                ))],
            ),
            when(
                is(&cat, BYTES),
                vec![ret(to_any(
                    Kind::Int,
                    call(
                        "zb_bytes_to_list",
                        vec![get_str(x.e())],
                        list_of(list_type, i64()),
                    ),
                ))],
            ),
            // An instance is iterable by what its class says.
            when(
                is_instance(x.e()),
                vec![ret(call(
                    "zb_hook_instance_items",
                    vec![x.e()],
                    anys.clone(),
                ))],
            ),
            // An open text file's items are the lines left in it.
            when(
                eq(tag(x.e()), int(FILE_TAG)),
                if policy.files_iterate {
                    vec![when(
                        call("zb_file_is_text", vec![x.e()], boolean()),
                        vec![ret(to_any(
                            Kind::Str,
                            call(
                                "zb_str_splitlines_keep",
                                vec![call(
                                    "zb_file_read",
                                    vec![call("zb_unbox_list_raw_any", vec![x.e()], anys.clone())],
                                    string(),
                                )],
                                list_of(list_type, string()),
                            ),
                        ))],
                    )]
                } else {
                    vec![]
                },
            ),
            when(
                or(
                    or(ne(cat.e(), int(CUSTOM)), eq(tag(x.e()), int(FILE_TAG))),
                    eq(kind(x.e()), int(FUNC_TAG >> 8)),
                ),
                vec![type_error(add(
                    quoted(type_name(x.e())),
                    text(" object is not iterable"),
                ))],
            ),
            when(
                is_dict(x.e()),
                vec![ret(call(
                    "zb_dict_keys",
                    vec![raw_dict(x.e())],
                    anys.clone(),
                ))],
            ),
            when(
                is_set(x.e()),
                vec![ret(call(
                    "zb_set_items",
                    vec![raw_set(x.e())],
                    anys.clone(),
                ))],
            ),
            when(
                kind_is(Kind::Int, x.e()),
                vec![ret(to_any(Kind::Int, unbox(Kind::Int, x.e())))],
            ),
            when(
                kind_is(Kind::Float, x.e()),
                vec![ret(to_any(Kind::Float, unbox(Kind::Float, x.e())))],
            ),
            when(
                kind_is(Kind::Str, x.e()),
                vec![ret(to_any(Kind::Str, unbox(Kind::Str, x.e())))],
            ),
            when(
                kind_is(Kind::Ptr, x.e()),
                vec![ret(to_any(Kind::Ptr, unbox(Kind::Ptr, x.e())))],
            ),
            when(
                is_shaped(x.e()),
                vec![ret(shaped_items(x.e(), anys.clone()))],
            ),
            ret(unbox(Kind::Any, x.e())),
        ],
    ));

    // A loop over any value reads items from a list by position, and
    // refills the list when it runs out. What is held whole (a list, a
    // string, a dict) is that list and never refills; a source read an
    // item at a time (a generator, an iterator instance, a text file)
    // starts with an empty list that each refill leaves one item in.
    //
    // `zb_iter_source(x)`: what iterating `x` reads from, which for an
    // instance its class says.
    d.push(define_cold(
        "zb_iter_source",
        &[&x],
        any(),
        vec![
            when(
                is_instance(x.e()),
                vec![ret(call("zb_hook_instance_iter", vec![x.e()], any()))],
            ),
            ret(x.e()),
        ],
    ));
    // `zb_iter_open(x)`: the same, refusing what cannot be iterated.
    d.push(define(
        "zb_iter_open",
        &[&x],
        any(),
        vec![
            cat.decl(category(x.e())),
            when(
                and(
                    and(ne(cat.e(), int(CUSTOM)), ne(cat.e(), int(STR))),
                    ne(cat.e(), int(BYTES)),
                ),
                vec![type_error(add(
                    quoted(type_name(x.e())),
                    text(" object is not iterable"),
                ))],
            ),
            ret(call("zb_iter_source", vec![x.e()], any())),
        ],
    ));
    let is_text_file = |x: Expr| {
        and(
            eq(tag(x.clone()), int(FILE_TAG)),
            call("zb_file_is_text", vec![x], boolean()),
        )
    };
    d.push(define(
        "zb_iter_is_lazy",
        &[&x],
        boolean(),
        vec![
            when(eq(tag(x.e()), int(GEN_TAG)), vec![ret(bool(true))]),
            when(is_instance(x.e()), vec![ret(bool(true))]),
            ret(is_text_file(x.e())),
        ],
    ));
    d.push(define_cold(
        "zb_iter_items",
        &[&x],
        anys.clone(),
        vec![
            when(
                call("zb_iter_is_lazy", vec![x.e()], boolean()),
                vec![ret(list(Vec::new(), anys.clone()))],
            ),
            ret(iter(x.e())),
        ],
    ));
    let into = local("into", anys.clone());
    let given = kept("v", any());
    d.push(define(
        "zb_iter_put",
        &[&into, &given],
        unit(),
        vec![
            when(
                eq(mcall(into.e(), "len", vec![], i64()), int(0)),
                vec![
                    expr(mcall(into.e(), "push", vec![given.e()], unit())),
                    ret_void(),
                ],
            ),
            set_idx(into.e(), int(0), given.e()),
        ],
    ));
    let line = local("line", string());
    d.push(define_cold(
        "zb_iter_refill",
        &[&x, &into],
        boolean(),
        vec![
            when(
                not(call("zb_iter_is_lazy", vec![x.e()], boolean())),
                vec![ret(bool(false))],
            ),
            when(
                ne(tag(x.e()), int(FILE_TAG)),
                vec![ret(call(
                    "zb_hook_iter_step",
                    vec![x.e(), into.e()],
                    boolean(),
                ))],
            ),
            line.decl(call(
                "zb_file_readline",
                vec![call("zb_unbox_list_raw_any", vec![x.e()], anys.clone())],
                string(),
            )),
            when(
                eq(call("zb_str_len", vec![line.e()], i64()), int(0)),
                vec![ret(bool(false))],
            ),
            expr(call(
                "zb_iter_put",
                vec![into.e(), call("zb_box_str", vec![line.e()], any())],
                unit(),
            )),
            ret(bool(true)),
        ],
    ));

    // `dict(x)`: a copy of a dict, else the dict of a sequence of pairs.
    d.push(define(
        "zb_dict_from_any",
        &[&x],
        dict_ty.clone(),
        vec![
            when(
                is_dict(x.e()),
                vec![ret(call(
                    "zb_dict_copy",
                    vec![raw_dict(x.e())],
                    dict_ty.clone(),
                ))],
            ),
            when(is_keyed_dict(x.e()), {
                let keys = local("keys", anys.clone());
                let copied = local("copied", dict_ty.clone());
                let (at, key) = (local("i", i64()), local("k", any()));
                let mut s = vec![
                    keys.decl(shaped_items(x.e(), anys.clone())),
                    copied.decl(call("zb_dict_new", vec![], dict_ty.clone())),
                ];
                s.extend(for_range(
                    &at,
                    int(0),
                    mcall(keys.e(), "len", vec![], i64()),
                    vec![
                        key.decl(idx(keys.e(), at.e(), any())),
                        expr(call(
                            "zb_dict_set",
                            vec![
                                copied.e(),
                                key.e(),
                                call("zb_hook_shaped_getitem", vec![x.e(), key.e()], any()),
                            ],
                            unit(),
                        )),
                    ],
                ));
                s.push(ret(copied.e()));
                s
            }),
            ret(call(
                "zb_dict_from_tuples",
                vec![call("zb_any_iter", vec![x.e()], anys.clone())],
                dict_ty.clone(),
            )),
        ],
    ));

    // Whether every value in `items` is of category `wanted`.
    let wanted = local("wanted", i64());
    let items = local("items", anys.clone());
    let at = local("i", i64());
    let size = local("n", i64());
    d.push(define(
        "zb_any_items_of_category",
        &[&items, &wanted],
        boolean(),
        {
            let mut s = vec![size.decl(mcall(items.e(), "len", vec![], i64()))];
            s.extend(for_range(
                &at,
                int(0),
                size.e(),
                vec![when(
                    ne(category(idx(items.e(), at.e(), any())), wanted.e()),
                    vec![ret(bool(false))],
                )],
            ));
            s.push(ret(bool(true)));
            s
        },
    ));

    // The length check of unpacking `x` through `items`, the list of
    // what it yields: a string or a set gives no count when there are
    // too many.
    let source = local("source", any());
    let yielded = local("yielded", anys.clone());
    let want = local("want", i64());
    d.push(define(
        "zb_any_expect_len_of",
        &[&source, &yielded, &want],
        unit(),
        vec![
            when(
                or(
                    eq(category(source.e()), int(STR)),
                    and(
                        eq(category(source.e()), int(CUSTOM)),
                        or(
                            eq(kind(source.e()), int(SET_TAG >> 8)),
                            is_keyed_set(source.e()),
                        ),
                    ),
                ),
                vec![
                    expr(call(
                        "zb_list_expect_len_bare_any",
                        vec![yielded.e(), want.e()],
                        unit(),
                    )),
                    ret_void(),
                ],
            ),
            expr(call(
                "zb_list_expect_len_any",
                vec![yielded.e(), want.e()],
                unit(),
            )),
            ret_void(),
        ],
    ));

    let is_any_dict = |x: &Local| {
        and(
            eq(category(x.e()), int(CUSTOM)),
            or(is_dict(x.e()), is_keyed_dict(x.e())),
        )
    };
    d.push(define_cold(
        "zb_any_dict_pair",
        &[&a, &b],
        boolean(),
        vec![ret(and(is_any_dict(&a), is_any_dict(&b)))],
    ));
    // `a += b` and `a *= n` on a boxed list of the library's own kinds:
    // the list itself grows or empties, so every reference to it sees
    // the change, and is the result. A list of one kind grows in place
    // only by values of that kind; anything else computes `a op b`
    // afresh. Operator codes are `zb_any_arith`'s.
    let count = local("count", i64());
    let in_place = [Kind::Any, Kind::Int, Kind::Float, Kind::Str];
    let extend = |k: Kind| {
        let of_kind = match k {
            // `xs += xs`: the items are copied before the list grows.
            Kind::Any => if_expr(
                eq(cast(items.e(), usize()), cast(unbox(k, a.e()), usize())),
                call("zb_list_copy_any", vec![items.e()], anys.clone()),
                items.e(),
            ),
            _ => call(
                &format!("zb_list_from_any_{}", k.suffix()),
                vec![items.e()],
                list_of(list_type, k.ty()),
            ),
        };
        let fits = match k {
            Kind::Int => Some(INT),
            Kind::Float => Some(FLOAT),
            Kind::Str => Some(STR),
            _ => None,
        }
        .map(|c| {
            call(
                "zb_any_items_of_category",
                vec![items.e(), int(c)],
                boolean(),
            )
        });
        when(
            match fits {
                Some(fits) => and(kind_is(k, a.e()), fits),
                None => kind_is(k, a.e()),
            },
            vec![
                expr(call(
                    &format!("zb_list_extend_{}", k.suffix()),
                    vec![unbox(k, a.e()), of_kind],
                    unit(),
                )),
                ret(a.e()),
            ],
        )
    };
    let repeat = |k: Kind| {
        let copies = call(
            &format!("zb_list_repeat_{}", k.suffix()),
            vec![unbox(k, a.e()), sub(count.e(), int(1))],
            list_of(list_type, k.ty()),
        );
        when(
            kind_is(k, a.e()),
            vec![
                if_(
                    le(count.e(), int(0)),
                    vec![expr(mcall(unbox(k, a.e()), "clear", vec![], unit()))],
                    vec![expr(call(
                        &format!("zb_list_extend_{}", k.suffix()),
                        vec![unbox(k, a.e()), copies],
                        unit(),
                    ))],
                ),
                ret(a.e()),
            ],
        )
    };
    let is_plain_list = or(
        or(kind_is(Kind::Any, a.e()), kind_is(Kind::Int, a.e())),
        or(kind_is(Kind::Float, a.e()), kind_is(Kind::Str, a.e())),
    );
    d.push(define(
        "zb_any_arith_inplace",
        &[&code, &a, &b],
        any(),
        vec![
            ca.decl(category(a.e())),
            when(
                is(&ca, CUSTOM),
                vec![ret(call(
                    "zb_any_arith_inplace_other",
                    vec![code.e(), a.e(), b.e()],
                    any(),
                ))],
            ),
            ret(call("zb_any_arith", vec![code.e(), a.e(), b.e()], any())),
        ],
    ));
    // A list, a dict or an instance on the left.
    d.push(define(
        "zb_any_arith_inplace_other",
        &[&code, &a, &b],
        any(),
        vec![
            ca.decl(category(a.e())),
            cb.decl(category(b.e())),
            when(
                and(is(&ca, CUSTOM), is_plain_list.clone()),
                vec![
                    when(eq(code.e(), int(0)), {
                        let mut s = vec![items.decl(iter(b.e()))];
                        s.extend(in_place.iter().map(|k| extend(*k)));
                        s.push(ret(call(
                            "zb_list_box_any",
                            vec![call(
                                "zb_list_concat_any",
                                vec![iter(a.e()), items.e()],
                                anys.clone(),
                            )],
                            any(),
                        )));
                        s
                    }),
                    when(and(eq(code.e(), int(2)), is_integral(&cb)), {
                        let mut s = vec![count.decl(number_i64(b.e(), cb.e()))];
                        s.extend(in_place.iter().map(|k| repeat(*k)));
                        s
                    }),
                ],
            ),
            when(
                and(
                    eq(code.e(), int(8)),
                    and(is(&ca, CUSTOM), or(is_dict(a.e()), is_keyed_dict(a.e()))),
                ),
                {
                    let given = local("given", dict_ty.clone());
                    let keys = local("keys", anys.clone());
                    let (at, key) = (local("i", i64()), local("k", any()));
                    let mut s = vec![
                        given.decl(call("zb_dict_from_any", vec![b.e()], dict_ty.clone())),
                        when(
                            is_dict(a.e()),
                            vec![
                                expr(call(
                                    "zb_dict_update",
                                    vec![raw_dict(a.e()), given.e()],
                                    unit(),
                                )),
                                ret(a.e()),
                            ],
                        ),
                        keys.decl(call("zb_dict_keys", vec![given.e()], anys.clone())),
                    ];
                    s.extend(for_range(
                        &at,
                        int(0),
                        mcall(keys.e(), "len", vec![], i64()),
                        vec![
                            key.decl(idx(keys.e(), at.e(), any())),
                            expr(call(
                                "zb_hook_shaped_setitem",
                                vec![
                                    a.e(),
                                    key.e(),
                                    call("zb_dict_get", vec![given.e(), key.e()], any()),
                                ],
                                unit(),
                            )),
                        ],
                    ));
                    s.push(ret(a.e()));
                    s
                },
            ),
            ret(call("zb_any_arith", vec![code.e(), a.e(), b.e()], any())),
        ],
    ));
    // The same with an integer count, which is never boxed.
    d.push(define(
        "zb_any_arith_inplace_i64",
        &[&code, &a, &count],
        any(),
        vec![
            when(
                and(
                    and(eq(code.e(), int(2)), eq(category(a.e()), int(CUSTOM))),
                    is_plain_list,
                ),
                in_place.iter().map(|k| repeat(*k)).collect(),
            ),
            ret(call(
                "zb_any_arith_i64",
                vec![code.e(), a.e(), count.e()],
                any(),
            )),
        ],
    ));
    let repr_of = |k: Kind, x: Expr| {
        call(
            &format!("zb_list_repr_{}", k.suffix()),
            vec![unbox(k, x)],
            string(),
        )
    };
    d.push(define(
        "zb_seq_repr_any",
        &[&x],
        string(),
        vec![
            when(
                is_instance(x.e()),
                vec![ret(call("zb_hook_instance_str", vec![x.e()], string()))],
            ),
            when(
                eq(kind(x.e()), int(FUNC_TAG >> 8)),
                vec![ret(match policy.instance_hooks {
                    // The frontend knows what each of its functions is.
                    true => call("zb_hook_instance_str", vec![x.e()], string()),
                    false => add(add(text("<"), text(names.function)), text(">")),
                })],
            ),
            when(
                kind_is(Kind::Int, x.e()),
                vec![ret(repr_of(Kind::Int, x.e()))],
            ),
            when(
                kind_is(Kind::Float, x.e()),
                vec![ret(repr_of(Kind::Float, x.e()))],
            ),
            when(
                kind_is(Kind::Str, x.e()),
                vec![ret(repr_of(Kind::Str, x.e()))],
            ),
            when(
                kind_is(Kind::Ptr, x.e()),
                vec![ret(repr_of(Kind::Ptr, x.e()))],
            ),
            when(
                is_shaped(x.e()),
                vec![ret(call("zb_hook_shaped_repr", vec![x.e()], string()))],
            ),
            when(
                is_tuple(x.e()),
                vec![ret(call(
                    "zb_tuple_repr",
                    vec![call("zb_unbox_tuple", vec![x.e()], anys.clone())],
                    string(),
                ))],
            ),
            when(
                is_dict(x.e()),
                vec![ret(call("zb_dict_repr", vec![raw_dict(x.e())], string()))],
            ),
            when(
                is_set(x.e()),
                vec![ret(call("zb_set_repr", vec![raw_set(x.e())], string()))],
            ),
            ret(repr_of(Kind::Any, x.e())),
        ],
    ));
    let len_of = |k: Kind, x: Expr| mcall(unbox(k, x), "len", vec![], i64());
    // The kind read once; a list of dynamic values, the common case,
    // first, and every list read raw once its tag is known.
    let k_of = local("kind", i64());
    let raw_len = |k: Kind, x: Expr| {
        mcall(
            call(
                &format!("zb_unbox_list_raw_{}", k.suffix()),
                vec![x],
                list_of(list_type, k.ty()),
            ),
            "len",
            vec![],
            i64(),
        )
    };
    let is_kind = |k: i64| eq(k_of.e(), int(k));
    let mut len_arms = vec![k_of.decl(kind(x.e()))];
    for k in [Kind::Any, Kind::Int, Kind::Float, Kind::Str, Kind::Ptr] {
        len_arms.push(when(
            is_kind(k.list_tag() >> 8),
            vec![ret(raw_len(k, x.e()))],
        ));
    }
    len_arms.extend([
        when(
            is_kind(DICT_TAG >> 8),
            vec![ret(call("zb_dict_len", vec![raw_dict(x.e())], i64()))],
        ),
        when(
            is_kind(SET_TAG >> 8),
            vec![ret(call("zb_set_len", vec![raw_set(x.e())], i64()))],
        ),
        when(
            is_keyed(x.e()),
            vec![ret(call("zb_keyed_len", vec![x.e()], i64()))],
        ),
        ret(len_of(Kind::Any, x.e())),
    ]);
    d.push(define("zb_seq_len_any", &[&x], i64(), len_arms));
    let i = local("i", any());
    let index = |i: Expr, x: Expr| call("zb_any_index", vec![i, x], i64());
    let list_get = |k: Kind, x: Expr, i: Expr| {
        call(
            &format!("zb_list_get_{}", k.suffix()),
            vec![unbox(k, x.clone()), index(i, x)],
            k.ty(),
        )
    };
    // str.translate(table): each character's ordinal is looked up in the
    // table, which maps it to an ordinal, a string, or None to drop it.
    {
        let strs = list_of(list_type, string());
        let text_in = local("s", string());
        let table = local("table", any());
        let parts = local("parts", strs.clone());
        let n = local("n", i64());
        let pos = local("pos", i64());
        let ch = local("ch", string());
        let key = local("key", any());
        let mapped = local("mapped", any());
        let found = local("found", i64());
        let push = |piece: Expr| expr(mcall(parts.e(), "push", vec![piece], unit()));
        d.push(define(
            "zb_str_translate",
            &[&text_in, &table],
            string(),
            vec![
                parts.decl(list(Vec::new(), strs.clone())),
                n.decl(call("zb_str_len", vec![text_in.e()], i64())),
                pos.decl(int(0)),
                while_(
                    lt(pos.e(), n.e()),
                    vec![
                        ch.decl(call(
                            "zb_str_char_at_byte",
                            vec![text_in.e(), pos.e()],
                            string(),
                        )),
                        key.decl(box_i64(cast(
                            call("zb_str_code_at", vec![ch.e(), int(0)], i32()),
                            i64(),
                        ))),
                        if_(
                            call("zb_any_contains", vec![table.e(), key.e()], boolean()),
                            vec![
                                mapped.decl(call(
                                    "zb_any_getitem",
                                    vec![table.e(), key.e()],
                                    any(),
                                )),
                                found.decl(category(mapped.e())),
                                when(
                                    or(eq(found.e(), int(INT)), eq(found.e(), int(UINT))),
                                    vec![push(call(
                                        "zb_str_of_code",
                                        vec![cast(get_i64(mapped.e()), i32())],
                                        string(),
                                    ))],
                                ),
                                when(eq(found.e(), int(STR)), vec![push(get_str(mapped.e()))]),
                                when(
                                    and(
                                        and(ne(found.e(), int(INT)), ne(found.e(), int(UINT))),
                                        and(ne(found.e(), int(STR)), ne(found.e(), int(NONE))),
                                    ),
                                    vec![fatal(
                                        "TypeError",
                                        text("character mapping must return integer, None or str"),
                                    )],
                                ),
                            ],
                            vec![push(ch.e())],
                        ),
                        pos.set(call("zb_str_next_byte", vec![text_in.e(), pos.e()], i64())),
                    ],
                ),
                ret(call("zb_str_join", vec![text(""), parts.e()], string())),
            ],
        ));
    }
    d.push(define(
        "zb_any_getitem",
        &[&x, &i],
        any(),
        vec![
            cat.decl(category(x.e())),
            when(
                is(&cat, STR),
                vec![ret(box_str(call(
                    "zb_str_get",
                    vec![get_str(x.e()), index(i.e(), x.e())],
                    string(),
                )))],
            ),
            when(
                is(&cat, BYTES),
                vec![ret(box_i64(call(
                    "zb_bytes_index",
                    vec![get_str(x.e()), index(i.e(), x.e())],
                    i64(),
                )))],
            ),
            when(
                ne(cat.e(), int(CUSTOM)),
                vec![type_error(add(
                    quoted(type_name(x.e())),
                    text(" object is not subscriptable"),
                ))],
            ),
            when(
                is_instance(x.e()),
                vec![ret(call(
                    "zb_hook_instance_getitem",
                    vec![x.e(), i.e()],
                    any(),
                ))],
            ),
            when(
                is_keyed(x.e()),
                vec![ret(call(
                    "zb_hook_shaped_getitem",
                    vec![x.e(), i.e()],
                    any(),
                ))],
            ),
            when(
                is_dict(x.e()),
                vec![ret(call(
                    "zb_dict_get",
                    vec![raw_dict(x.e()), i.e()],
                    any(),
                ))],
            ),
            // A list of one kind is read in place, the element boxed.
            when(
                kind_is(Kind::Int, x.e()),
                vec![ret(box_i64(list_get(Kind::Int, x.e(), i.e())))],
            ),
            when(
                kind_is(Kind::Float, x.e()),
                vec![ret(box_f64(list_get(Kind::Float, x.e(), i.e())))],
            ),
            when(
                kind_is(Kind::Str, x.e()),
                vec![ret(box_str(list_get(Kind::Str, x.e(), i.e())))],
            ),
            when(
                kind_is(Kind::Ptr, x.e()),
                vec![ret(call(
                    "zb_hook_box_instance",
                    vec![list_get(Kind::Ptr, x.e(), i.e())],
                    any(),
                ))],
            ),
            when(
                is_shaped(x.e()),
                vec![ret(call(
                    "zb_hook_shaped_get",
                    vec![x.e(), index(i.e(), x.e())],
                    any(),
                ))],
            ),
            ret(call(
                "zb_list_get_any",
                vec![iter(x.e()), index(i.e(), x.e())],
                any(),
            )),
        ],
    ));
    // Positional indexing already has an unboxed integer in the Python
    // frontend (notably while unpacking nested tuples). Keep that integer
    // through the dispatch instead of allocating a box only to read it
    // back in every list branch. Dicts still need a boxed key.
    let position = local("position", i64());
    d.push(define(
        "zb_any_getitem_i64",
        &[&x, &position],
        any(),
        vec![
            // Tuple unpacking can read its backing list directly.
            when(
                eq(tag(x.e()), int(TUPLE_TAG)),
                vec![ret(call(
                    "zb_list_get_any",
                    vec![
                        call("zb_unbox_tuple_raw", vec![x.e()], anys.clone()),
                        position.e(),
                    ],
                    any(),
                ))],
            ),
            cat.decl(category(x.e())),
            when(
                is(&cat, STR),
                vec![ret(box_str(call(
                    "zb_str_get",
                    vec![get_str(x.e()), position.e()],
                    string(),
                )))],
            ),
            when(
                is(&cat, BYTES),
                vec![ret(box_i64(call(
                    "zb_bytes_index",
                    vec![get_str(x.e()), position.e()],
                    i64(),
                )))],
            ),
            when(
                ne(cat.e(), int(CUSTOM)),
                vec![type_error(add(
                    quoted(type_name(x.e())),
                    text(" object is not subscriptable"),
                ))],
            ),
            when(
                is_instance(x.e()),
                vec![ret(call(
                    "zb_hook_instance_getitem",
                    vec![x.e(), box_i64(position.e())],
                    any(),
                ))],
            ),
            when(
                is_keyed(x.e()),
                vec![ret(call(
                    "zb_hook_shaped_getitem",
                    vec![x.e(), box_i64(position.e())],
                    any(),
                ))],
            ),
            when(
                is_dict(x.e()),
                vec![ret(call(
                    "zb_dict_get",
                    vec![raw_dict(x.e()), box_i64(position.e())],
                    any(),
                ))],
            ),
            when(
                kind_is(Kind::Int, x.e()),
                vec![ret(box_i64(call(
                    "zb_list_get_i64",
                    vec![unbox(Kind::Int, x.e()), position.e()],
                    i64(),
                )))],
            ),
            when(
                kind_is(Kind::Float, x.e()),
                vec![ret(box_f64(call(
                    "zb_list_get_f64",
                    vec![unbox(Kind::Float, x.e()), position.e()],
                    f64(),
                )))],
            ),
            when(
                kind_is(Kind::Str, x.e()),
                vec![ret(box_str(call(
                    "zb_list_get_str",
                    vec![unbox(Kind::Str, x.e()), position.e()],
                    string(),
                )))],
            ),
            when(
                kind_is(Kind::Ptr, x.e()),
                vec![ret(call(
                    "zb_hook_box_instance",
                    vec![call(
                        "zb_list_get_ptr",
                        vec![unbox(Kind::Ptr, x.e()), position.e()],
                        Kind::Ptr.ty(),
                    )],
                    any(),
                ))],
            ),
            when(
                is_shaped(x.e()),
                vec![ret(call(
                    "zb_hook_shaped_get",
                    vec![x.e(), position.e()],
                    any(),
                ))],
            ),
            ret(call(
                "zb_list_get_any",
                vec![iter(x.e()), position.e()],
                any(),
            )),
        ],
    ));
    let mutable_list = |x: Expr| {
        and(
            eq(category(x.clone()), int(CUSTOM)),
            or(
                kind_is(Kind::Any, x.clone()),
                or(
                    kind_is(Kind::Int, x.clone()),
                    or(
                        kind_is(Kind::Float, x.clone()),
                        or(
                            kind_is(Kind::Str, x.clone()),
                            or(kind_is(Kind::Ptr, x.clone()), is_shaped(x)),
                        ),
                    ),
                ),
            ),
        )
    };
    // A value stored into a list of one kind must be of that kind.
    let list_set = |k: Kind, x: Expr, i: Expr, v: Expr| {
        expr(call(
            &format!("zb_list_set_{}", k.suffix()),
            vec![unbox(k, x.clone()), index(i, x), v],
            unit(),
        ))
    };
    let boxed_dict = |x: Expr| and(eq(category(x.clone()), int(CUSTOM)), is_dict(x));
    let v = kept("v", any());
    // A dict keeps the key it is stored under.
    let key = kept("i", any());
    d.push(define(
        "zb_any_setitem",
        &[&x, &key, &v],
        unit(),
        vec![
            when(
                is_keyed(x.e()),
                vec![
                    expr(call(
                        "zb_hook_shaped_setitem",
                        vec![x.e(), i.e(), v.e()],
                        unit(),
                    )),
                    ret_void(),
                ],
            ),
            when(
                boxed_dict(x.e()),
                vec![
                    expr(call(
                        "zb_dict_set",
                        vec![raw_dict(x.e()), i.e(), v.e()],
                        unit(),
                    )),
                    ret_void(),
                ],
            ),
            when(
                is_instance(x.e()),
                vec![
                    expr(call(
                        "zb_hook_instance_setitem",
                        vec![x.e(), i.e(), v.e()],
                        unit(),
                    )),
                    ret_void(),
                ],
            ),
            when(
                not(mutable_list(x.e())),
                vec![type_error(add(
                    quoted(type_name(x.e())),
                    text(" object does not support item assignment"),
                ))],
            ),
            when(
                kind_is(Kind::Int, x.e()),
                vec![
                    list_set(
                        Kind::Int,
                        x.e(),
                        i.e(),
                        call("zb_any_as_i64", vec![v.e()], i64()),
                    ),
                    ret_void(),
                ],
            ),
            when(
                kind_is(Kind::Float, x.e()),
                vec![
                    list_set(
                        Kind::Float,
                        x.e(),
                        i.e(),
                        call("zb_any_as_f64", vec![v.e()], f64()),
                    ),
                    ret_void(),
                ],
            ),
            when(
                kind_is(Kind::Str, x.e()),
                vec![
                    list_set(
                        Kind::Str,
                        x.e(),
                        i.e(),
                        call("zb_any_as_str", vec![v.e()], string()),
                    ),
                    ret_void(),
                ],
            ),
            when(
                is_shaped(x.e()),
                vec![
                    expr(call(
                        "zb_hook_shaped_set",
                        vec![x.e(), index(i.e(), x.e()), v.e()],
                        unit(),
                    )),
                    ret_void(),
                ],
            ),
            when(
                kind_is(Kind::Ptr, x.e()),
                vec![
                    when(
                        not(is_instance(v.e())),
                        vec![type_error(add(
                            text("expected an instance, got "),
                            quoted(type_name(v.e())),
                        ))],
                    ),
                    list_set(
                        Kind::Ptr,
                        x.e(),
                        i.e(),
                        cast(call("zb_unbox_instance_raw", vec![v.e()], i64()), usize()),
                    ),
                    ret_void(),
                ],
            ),
            expr(call(
                "zb_list_set_any",
                vec![unbox(Kind::Any, x.e()), index(i.e(), x.e()), v.e()],
                unit(),
            )),
            ret_void(),
        ],
    ));
    let list_set_i64 = |k: Kind, x: Expr, i: Expr, v: Expr| {
        expr(call(
            &format!("zb_list_set_{}", k.suffix()),
            vec![unbox(k, x), i, v],
            unit(),
        ))
    };
    d.push(define(
        "zb_any_setitem_i64",
        &[&x, &position, &v],
        unit(),
        vec![
            when(
                is_keyed(x.e()),
                vec![
                    expr(call(
                        "zb_hook_shaped_setitem",
                        vec![x.e(), box_i64(position.e()), v.e()],
                        unit(),
                    )),
                    ret_void(),
                ],
            ),
            when(
                boxed_dict(x.e()),
                vec![
                    expr(call(
                        "zb_dict_set",
                        vec![raw_dict(x.e()), box_i64(position.e()), v.e()],
                        unit(),
                    )),
                    ret_void(),
                ],
            ),
            when(
                is_instance(x.e()),
                vec![
                    expr(call(
                        "zb_hook_instance_setitem",
                        vec![x.e(), box_i64(position.e()), v.e()],
                        unit(),
                    )),
                    ret_void(),
                ],
            ),
            when(
                not(mutable_list(x.e())),
                vec![type_error(add(
                    quoted(type_name(x.e())),
                    text(" object does not support item assignment"),
                ))],
            ),
            when(
                kind_is(Kind::Int, x.e()),
                vec![
                    list_set_i64(
                        Kind::Int,
                        x.e(),
                        position.e(),
                        call("zb_any_as_i64", vec![v.e()], i64()),
                    ),
                    ret_void(),
                ],
            ),
            when(
                kind_is(Kind::Float, x.e()),
                vec![
                    list_set_i64(
                        Kind::Float,
                        x.e(),
                        position.e(),
                        call("zb_any_as_f64", vec![v.e()], f64()),
                    ),
                    ret_void(),
                ],
            ),
            when(
                kind_is(Kind::Str, x.e()),
                vec![
                    list_set_i64(
                        Kind::Str,
                        x.e(),
                        position.e(),
                        call("zb_any_as_str", vec![v.e()], string()),
                    ),
                    ret_void(),
                ],
            ),
            when(
                is_shaped(x.e()),
                vec![
                    expr(call(
                        "zb_hook_shaped_set",
                        vec![x.e(), position.e(), v.e()],
                        unit(),
                    )),
                    ret_void(),
                ],
            ),
            when(
                kind_is(Kind::Ptr, x.e()),
                vec![
                    when(
                        not(is_instance(v.e())),
                        vec![type_error(add(
                            text("expected an instance, got "),
                            quoted(type_name(v.e())),
                        ))],
                    ),
                    list_set_i64(
                        Kind::Ptr,
                        x.e(),
                        position.e(),
                        cast(call("zb_unbox_instance_raw", vec![v.e()], i64()), usize()),
                    ),
                    ret_void(),
                ],
            ),
            expr(call(
                "zb_list_set_any",
                vec![unbox(Kind::Any, x.e()), position.e(), v.e()],
                unit(),
            )),
            ret_void(),
        ],
    ));
    d.push(define(
        "zb_any_delitem",
        &[&x, &i],
        unit(),
        vec![
            when(
                is_keyed(x.e()),
                vec![
                    expr(call("zb_hook_shaped_delitem", vec![x.e(), i.e()], unit())),
                    ret_void(),
                ],
            ),
            when(
                boxed_dict(x.e()),
                vec![
                    expr(call("zb_dict_del", vec![raw_dict(x.e()), i.e()], unit())),
                    ret_void(),
                ],
            ),
            when(
                not(mutable_list(x.e())),
                vec![type_error(add(
                    quoted(type_name(x.e())),
                    text(" object does not support item deletion"),
                ))],
            ),
            expr(call(
                "zb_list_pop_any",
                vec![unbox(Kind::Any, x.e()), index(i.e(), x.e())],
                any(),
            )),
            ret_void(),
        ],
    ));
    let start = local("start", i64());
    let stop = local("stop", i64());
    let step = local("step", i64());
    let mask = local("mask", i64());
    let slice_any = |xs: Expr| {
        call(
            "zb_list_slice_any",
            vec![xs, start.e(), stop.e(), step.e(), mask.e()],
            anys.clone(),
        )
    };
    let slice_kind = |k: Kind| {
        let sliced = call(
            &format!("zb_list_slice_{}", k.suffix()),
            vec![unbox(k, x.e()), start.e(), stop.e(), step.e(), mask.e()],
            list_of(list_type, k.ty()),
        );
        let widened = call(
            &format!("zb_list_to_any_{}", k.suffix()),
            vec![sliced],
            anys.clone(),
        );
        when(
            kind_is(k, x.e()),
            vec![ret(call("zb_list_box_any", vec![widened], any()))],
        )
    };
    // `x[start:stop:step] = ys`: the values read as the list's kind.
    let ys = borrowed("ys", anys.clone());
    let assign_kind = |k: Kind| {
        let typed = match k {
            Kind::Any => ys.e(),
            _ => call(
                &format!("zb_list_from_any_{}", k.suffix()),
                vec![ys.e()],
                list_of(list_type, k.ty()),
            ),
        };
        when(
            kind_is(k, x.e()),
            vec![
                expr(call(
                    &format!("zb_list_assign_slice_{}", k.suffix()),
                    vec![
                        typed,
                        unbox(k, x.e()),
                        start.e(),
                        stop.e(),
                        step.e(),
                        mask.e(),
                    ],
                    unit(),
                )),
                ret_void(),
            ],
        )
    };
    d.push(define(
        "zb_any_assign_slice",
        &[&x, &ys, &start, &stop, &step, &mask],
        unit(),
        vec![
            when(
                or(ne(category(x.e()), int(CUSTOM)), is_tuple(x.e())),
                vec![type_error(add(
                    quoted(type_name(x.e())),
                    text(" object does not support item assignment"),
                ))],
            ),
            assign_kind(Kind::Any),
            assign_kind(Kind::Int),
            assign_kind(Kind::Float),
            assign_kind(Kind::Str),
            when(
                is_shaped(x.e()),
                vec![
                    expr(call(
                        "zb_hook_shaped_assign_slice",
                        vec![x.e(), ys.e(), start.e(), stop.e(), step.e(), mask.e()],
                        unit(),
                    )),
                    ret_void(),
                ],
            ),
            type_error(add(
                quoted(type_name(x.e())),
                text(" object does not support item assignment"),
            )),
        ],
    ));
    d.push(define(
        "zb_any_getslice",
        &[&x, &start, &stop, &step, &mask],
        any(),
        vec![
            cat.decl(category(x.e())),
            when(
                is(&cat, STR),
                vec![ret(box_str(call(
                    "zb_str_slice",
                    vec![get_str(x.e()), start.e(), stop.e(), step.e(), mask.e()],
                    string(),
                )))],
            ),
            when(
                is(&cat, BYTES),
                vec![ret(box_bytes(call(
                    "zb_bytes_slice",
                    vec![get_str(x.e()), start.e(), stop.e(), step.e(), mask.e()],
                    string(),
                )))],
            ),
            when(
                ne(cat.e(), int(CUSTOM)),
                vec![type_error(add(
                    quoted(type_name(x.e())),
                    text(" object is not subscriptable"),
                ))],
            ),
            // No slice value exists to hand its `__getitem__`.
            when(
                is_instance(x.e()),
                vec![type_error(add(
                    add(text("slicing a "), quoted(type_name(x.e()))),
                    text(" object is not supported"),
                ))],
            ),
            when(
                is_tuple(x.e()),
                vec![ret(call(
                    "zb_box_tuple",
                    vec![slice_any(call("zb_unbox_tuple", vec![x.e()], anys.clone()))],
                    any(),
                ))],
            ),
            // A typed list's slice copies only the slice's elements, and
            // is a List<Any> so it takes a later write of any kind.
            slice_kind(Kind::Int),
            slice_kind(Kind::Float),
            slice_kind(Kind::Str),
            when(
                is_shaped(x.e()),
                vec![ret(call(
                    "zb_hook_shaped_getslice",
                    vec![x.e(), start.e(), stop.e(), step.e(), mask.e()],
                    any(),
                ))],
            ),
            ret(call("zb_list_box_any", vec![slice_any(iter(x.e()))], any())),
        ],
    ));

    d.extend(rounding(policy));
    d
}

/// Floor division, remainder with the divisor's sign, integer powers,
/// and the operator-code dispatch over typed operands.
fn arithmetic(policy: &Policy) -> Vec<Decl> {
    let names = &policy.type_names;
    let checks = policy.int_overflow.is_some();
    // `f(a, b)` where ints must not wrap, `plain` where they do.
    let checked = |f: &str, a: Expr, b: Expr, plain: fn(Expr, Expr) -> Expr| {
        if checks {
            call(f, vec![a, b], i64())
        } else {
            plain(a, b)
        }
    };
    let a = local("a", i64());
    let b = local("b", i64());
    let q = local("q", i64());
    let r = local("r", i64());
    let fa = local("a", f64());
    let fb = local("b", f64());
    let fr = local("r", f64());
    let code = local("code", i64());
    let mut d = Vec::new();

    let sign_differs = |r: Expr, b: Expr, zero: Expr| {
        and(
            ne(r.clone(), zero.clone()),
            ne(lt(r, zero.clone()), lt(b, zero)),
        )
    };
    d.push(define(
        "zb_floordiv_i64",
        &[&a, &b],
        i64(),
        vec![
            q.decl(div(a.e(), b.e())),
            r.decl(rem(a.e(), b.e())),
            when(
                sign_differs(r.e(), b.e(), int(0)),
                vec![ret(sub(q.e(), int(1)))],
            ),
            ret(q.e()),
        ],
    ));
    d.push(define(
        "zb_mod_i64",
        &[&a, &b],
        i64(),
        vec![
            r.decl(rem(a.e(), b.e())),
            when(
                sign_differs(r.e(), b.e(), int(0)),
                vec![ret(add(r.e(), b.e()))],
            ),
            ret(r.e()),
        ],
    ));
    // Integral operands below 2^53 have an integer remainder, exact on
    // i64 and cheaper than fmod; a zero result keeps the dividend's
    // sign, as fmod's does.
    let integral = |x: Expr| {
        and(
            eq(call("floor", vec![x.clone()], f64()), x.clone()),
            and(
                gt(x.clone(), float(-9007199254740992.0)),
                lt(x, float(9007199254740992.0)),
            ),
        )
    };
    let (ai, bi, ri) = (local("ai", i64()), local("bi", i64()), local("ri", i64()));
    d.push(define(
        "zb_mod_f64",
        &[&fa, &fb],
        f64(),
        vec![
            when(
                and(
                    and(integral(fa.e()), integral(fb.e())),
                    ne(fb.e(), float(0.0)),
                ),
                vec![
                    ai.decl(cast(fa.e(), i64())),
                    bi.decl(cast(fb.e(), i64())),
                    ri.decl(rem(ai.e(), bi.e())),
                    when(
                        sign_differs(ri.e(), bi.e(), int(0)),
                        vec![ri.set(add(ri.e(), bi.e()))],
                    ),
                    ret(if_expr(
                        eq(ri.e(), int(0)),
                        mul(fa.e(), float(0.0)),
                        cast(ri.e(), f64()),
                    )),
                ],
            ),
            fr.decl(rem(fa.e(), fb.e())),
            when(
                sign_differs(fr.e(), fb.e(), float(0.0)),
                vec![ret(add(fr.e(), fb.e()))],
            ),
            ret(fr.e()),
        ],
    ));
    // A remainder that is zero has the sign of the divisor, and a
    // quotient is the whole number the remainder leaves: the rounded
    // quotient is that one except where it came out whole, since rounding
    // crosses no whole number.
    let (q, whole) = (local("q", f64()), local("whole", f64()));
    let signed_zero = |like: Expr| {
        if_expr(
            lt(div(float(1.0), like), float(0.0)),
            float(-0.0),
            float(0.0),
        )
    };
    d.push(define(
        "zb_rem_f64",
        &[&fa, &fb],
        f64(),
        vec![
            fr.decl(call("zb_mod_f64", vec![fa.e(), fb.e()], f64())),
            when(
                eq(fr.e(), float(0.0)),
                vec![ret(if_expr(
                    lt(fb.e(), float(0.0)),
                    float(-0.0),
                    float(0.0),
                ))],
            ),
            ret(fr.e()),
        ],
    ));
    d.push(define(
        "zb_floordiv_f64",
        &[&fa, &fb],
        f64(),
        vec![
            q.decl(div(fa.e(), fb.e())),
            whole.decl(call("floor", vec![q.e()], f64())),
            when(ne(whole.e(), q.e()), vec![ret(whole.e())]),
            fr.decl(rem(fa.e(), fb.e())),
            q.set(div(sub(fa.e(), fr.e()), fb.e())),
            when(
                sign_differs(fr.e(), fb.e(), float(0.0)),
                vec![q.set(sub(q.e(), float(1.0)))],
            ),
            when(
                eq(q.e(), float(0.0)),
                vec![
                    q.set(div(fa.e(), fb.e())),
                    ret(if_expr(
                        eq(q.e(), float(0.0)),
                        signed_zero(q.e()),
                        mul(q.e(), float(0.0)),
                    )),
                ],
            ),
            whole.set(call("floor", vec![q.e()], f64())),
            when(
                gt(sub(q.e(), whole.e()), float(0.5)),
                vec![ret(add(whole.e(), float(1.0)))],
            ),
            ret(whole.e()),
        ],
    ));
    // An int against a float, exactly: the float is brought to an int
    // when it has one in range, otherwise its side of the range decides.
    // An int within 2^53 compares as a float.
    let fl = local("f", f64());
    let (a, fa) = (local("i", i64()), local("x", f64()));
    let fits_float = |i: Expr| and(ge(i.clone(), int(-(1i64 << 53))), le(i, int(1i64 << 53)));
    let in_range = |x: Expr| {
        and(
            ge(x.clone(), float(-9223372036854775808.0)),
            lt(x, float(9223372036854775808.0)),
        )
    };
    let floor = |x: Expr| call("floor", vec![x], f64());
    let ceil = |x: Expr| sub(float(0.0), call("floor", vec![sub(float(0.0), x)], f64()));
    d.push(define(
        "zb_eq_if",
        &[&a, &fa],
        boolean(),
        vec![
            when(fits_float(a.e()), vec![ret(eq(cast(a.e(), f64()), fa.e()))]),
            when(ne(fa.e(), fa.e()), vec![ret(bool(false))]),
            when(ne(floor(fa.e()), fa.e()), vec![ret(bool(false))]),
            when(not(in_range(fa.e())), vec![ret(bool(false))]),
            ret(eq(a.e(), cast(fa.e(), i64()))),
        ],
    ));
    // `i < f` with the float's ceiling, `i <= f` with its floor, and the
    // mirrors with the other.
    let ordered = |name: &str, int_left: bool, strict: bool| {
        let (lf, rf) = if int_left {
            (cast(a.e(), f64()), fa.e())
        } else {
            (fa.e(), cast(a.e(), f64()))
        };
        let rounded = if int_left == strict {
            ceil(fa.e())
        } else {
            floor(fa.e())
        };
        let (li, ri) = if int_left {
            (a.e(), cast(fl.e(), i64()))
        } else {
            (cast(fl.e(), i64()), a.e())
        };
        let cmp = |x: Expr, y: Expr| if strict { lt(x, y) } else { le(x, y) };
        // Out of range, a float above every int is greater than it.
        let beyond = if int_left {
            gt(fa.e(), float(0.0))
        } else {
            lt(fa.e(), float(0.0))
        };
        let params: [&Local; 2] = if int_left { [&a, &fa] } else { [&fa, &a] };
        define(
            name,
            &params,
            boolean(),
            vec![
                when(ne(fa.e(), fa.e()), vec![ret(bool(false))]),
                when(fits_float(a.e()), vec![ret(cmp(lf, rf))]),
                fl.decl(rounded),
                when(in_range(fl.e()), vec![ret(cmp(li, ri))]),
                ret(beyond),
            ],
        )
    };
    d.push(ordered("zb_lt_if", true, true));
    d.push(ordered("zb_le_if", true, false));
    d.push(ordered("zb_lt_fi", false, true));
    d.push(ordered("zb_le_fi", false, false));

    let result = local("result", i64());
    let base = local("base", i64());
    let exp = local("exp", i64());
    d.push(define(
        "zb_pow_i64",
        &[&a, &b],
        i64(),
        vec![
            result.decl(int(1)),
            base.decl(a.e()),
            exp.decl(b.e()),
            while_(
                gt(exp.e(), int(0)),
                vec![
                    when(
                        eq(bitand(exp.e(), int(1)), int(1)),
                        vec![result.set(checked("zb_mul_i64", result.e(), base.e(), mul))],
                    ),
                    exp.set(shr(exp.e(), int(1))),
                    // The last square is not part of the result.
                    when(
                        gt(exp.e(), int(0)),
                        vec![base.set(checked("zb_mul_i64", base.e(), base.e(), mul))],
                    ),
                ],
            ),
            ret(result.e()),
        ],
    ));

    let box_i64 = |v: Expr| call("zb_box_i64", vec![v], any());
    let box_f64 = |v: Expr| call("zb_box_f64", vec![v], any());
    let is_code = |c: i64| eq(code.e(), int(c));
    // ZeroDivisionError with CPython's text for `code` on a zero divisor,
    // checked after the arms that cannot raise it.
    let zero_division = |c: i64, divisor_zero: Expr, message: &str| {
        when(
            and(is_code(c), divisor_zero),
            vec![fatal("ZeroDivisionError", text(message)), ret(null(any()))],
        )
    };
    let negative_power = |zero_base: Expr, negative: Expr| {
        when(
            and(is_code(6), and(zero_base, negative)),
            vec![
                fatal("ZeroDivisionError", text("zero to a negative power")),
                ret(null(any())),
            ],
        )
    };
    // Two numbers of the kind `of` with no operator for `code`.
    let no_operator = |of: &str| {
        let message = add(
            add(
                text("unsupported operand type(s) for "),
                call("zb_arith_op_text", vec![code.e()], string()),
            ),
            text(&format!(": '{of}' and '{of}'")),
        );
        vec![fatal("TypeError", message), ret(null(any()))]
    };
    // `a op b` boxed, after the box of the exact int where `past` says that
    // no word holds it.
    let exact = |code: i64, past: Expr, value: Expr| {
        let wide = bigval::of_words(code, a.e(), b.e());
        vec![when_big(policy, past, vec![ret(wide)]), ret(box_i64(value))]
    };
    let overflows = |test: &str| call(test, vec![a.e(), b.e()], boolean());
    use crate::overflow::{ADD_OVERFLOWS, MUL_OVERFLOWS, SUB_OVERFLOWS};
    let mut int_ops: Vec<Stmt> = vec![
        when(
            is_code(0),
            exact(bigval::ADD, overflows(ADD_OVERFLOWS), add(a.e(), b.e())),
        ),
        when(
            is_code(1),
            exact(bigval::SUB, overflows(SUB_OVERFLOWS), sub(a.e(), b.e())),
        ),
        when(
            is_code(2),
            exact(bigval::MUL, overflows(MUL_OVERFLOWS), mul(a.e(), b.e())),
        ),
        zero_division(3, eq(b.e(), int(0)), "division by zero"),
        zero_division(4, eq(b.e(), int(0)), "division by zero"),
        zero_division(5, eq(b.e(), int(0)), "division by zero"),
        negative_power(eq(a.e(), int(0)), lt(b.e(), int(0))),
        when(
            is_code(3),
            vec![
                // Rounded once, where an operand is no float itself.
                when_big(
                    policy,
                    or(bigval::past_f64(a.e()), bigval::past_f64(b.e())),
                    vec![ret(box_f64(call(
                        "zb_wide_truediv",
                        vec![box_i64(a.e()), box_i64(b.e())],
                        f64(),
                    )))],
                ),
                ret(box_f64(div(cast(a.e(), f64()), cast(b.e(), f64())))),
            ],
        ),
        when(
            is_code(4),
            exact(
                bigval::FLOORDIV,
                and(eq(b.e(), int(-1)), eq(a.e(), int(i64::MIN))),
                call("zb_floordiv_i64", vec![a.e(), b.e()], i64()),
            ),
        ),
        when(
            is_code(5),
            vec![
                // Nothing remains, and the machine's quotient may trap.
                when(eq(b.e(), int(-1)), vec![ret(box_i64(int(0)))]),
                ret(box_i64(call("zb_mod_i64", vec![a.e(), b.e()], i64()))),
            ],
        ),
        when(
            is_code(6),
            vec![
                when(
                    lt(b.e(), int(0)),
                    vec![ret(box_f64(call(
                        "pow",
                        vec![cast(a.e(), f64()), cast(b.e(), f64())],
                        f64(),
                    )))],
                ),
                ret(if checks {
                    call("zb_wide_pow", vec![a.e(), b.e()], any())
                } else {
                    box_i64(call("zb_pow_i64", vec![a.e(), b.e()], i64()))
                }),
            ],
        ),
        when(is_code(7), vec![ret(box_i64(bitand(a.e(), b.e())))]),
        when(is_code(8), vec![ret(box_i64(bitor(a.e(), b.e())))]),
        when(is_code(9), vec![ret(box_i64(bitxor(a.e(), b.e())))]),
        when(
            is_code(10),
            if checks {
                let moved = shl(a.e(), b.e());
                vec![
                    when(
                        and(
                            and(ge(b.e(), int(0)), lt(b.e(), int(63))),
                            eq(shr(moved.clone(), b.e()), a.e()),
                        ),
                        vec![ret(box_i64(moved))],
                    ),
                    when(
                        lt(b.e(), int(0)),
                        vec![
                            fatal("ValueError", text("negative shift count")),
                            ret(null(any())),
                        ],
                    ),
                    ret(bigval::of_words(bigval::SHL, a.e(), b.e())),
                ]
            } else {
                vec![ret(box_i64(shl(a.e(), b.e())))]
            },
        ),
    ];
    int_ops.push(when(
        is_code(11),
        vec![ret(box_i64(checked("zb_shr_i64", a.e(), b.e(), shr)))],
    ));
    int_ops.extend(no_operator(names.int));
    d.push(define("zb_arith_i64", &[&code, &a, &b], any(), int_ops));
    // The operator a `zb_any_arith` code names, as Python writes it.
    let mut symbols: Vec<Stmt> = [
        "+",
        "-",
        "*",
        "/",
        "//",
        "%",
        "** or pow()",
        "&",
        "|",
        "^",
        "<<",
        ">>",
    ]
    .iter()
    .enumerate()
    .map(|(c, sym)| when(is_code(c as i64), vec![ret(text(sym))]))
    .collect();
    symbols.push(ret(text("@")));
    d.push(define_cold("zb_arith_op_text", &[&code], string(), symbols));

    d.push(define(
        "zb_arith_f64",
        &[&code, &fa, &fb],
        any(),
        vec![
            when(is_code(0), vec![ret(box_f64(add(fa.e(), fb.e())))]),
            when(is_code(1), vec![ret(box_f64(sub(fa.e(), fb.e())))]),
            when(is_code(2), vec![ret(box_f64(mul(fa.e(), fb.e())))]),
            zero_division(3, eq(fb.e(), float(0.0)), "division by zero"),
            zero_division(4, eq(fb.e(), float(0.0)), "division by zero"),
            zero_division(5, eq(fb.e(), float(0.0)), "division by zero"),
            negative_power(eq(fa.e(), float(0.0)), lt(fb.e(), float(0.0))),
            when(is_code(3), vec![ret(box_f64(div(fa.e(), fb.e())))]),
            when(
                is_code(4),
                vec![ret(box_f64(call(
                    "zb_floordiv_f64",
                    vec![fa.e(), fb.e()],
                    f64(),
                )))],
            ),
            when(
                is_code(5),
                vec![ret(box_f64(call(
                    "zb_rem_f64",
                    vec![fa.e(), fb.e()],
                    f64(),
                )))],
            ),
            when(
                is_code(6),
                vec![ret(box_f64(call("pow", vec![fa.e(), fb.e()], f64())))],
            ),
        ]
        .into_iter()
        .chain(no_operator(names.float))
        .collect(),
    ));
    d
}

/// Rounding half to even, to an integer or to a number of digits.
fn rounding(policy: &Policy) -> Vec<Decl> {
    let x = local("x", f64());
    let whole = local("whole", f64());
    let diff = local("diff", f64());
    let r = local("r", f64());
    let half = local("half", i64());
    let digits = local("digits", i64());
    let scale = local("scale", f64());
    let scaled = local("scaled", f64());
    // Round `value` to the nearest whole, ties to even. `err` is the
    // sign of what rounding `value` itself lost, when it came from a
    // computation: a half that was rounded up to is not a tie.
    let err = local("err", f64());
    let round_up = |value: &Local, err: Option<&Local>| {
        let tie = match err {
            None => vec![
                half.decl(cast(whole.e(), i64())),
                when(
                    ne(rem(half.e(), int(2)), int(0)),
                    vec![r.set(add(whole.e(), float(1.0)))],
                ),
            ],
            Some(err) => vec![if_(
                gt(err.e(), float(0.0)),
                vec![r.set(add(whole.e(), float(1.0)))],
                vec![when(
                    eq(err.e(), float(0.0)),
                    vec![
                        half.decl(cast(whole.e(), i64())),
                        when(
                            ne(rem(half.e(), int(2)), int(0)),
                            vec![r.set(add(whole.e(), float(1.0)))],
                        ),
                    ],
                )],
            )],
        };
        vec![
            whole.decl(call("floor", vec![value.e()], f64())),
            diff.decl(sub(value.e(), whole.e())),
            r.decl(whole.e()),
            if_(
                gt(diff.e(), float(0.5)),
                vec![r.set(add(whole.e(), float(1.0)))],
                vec![when(eq(diff.e(), float(0.5)), tie)],
            ),
        ]
    };
    let mut d = Vec::new();
    let mut body = round_up(&x, None);
    body.push(ret(crate::math::whole(policy, r.e())));
    d.push(define("zb_round_half_even", &[&x], i64(), body));
    // Scaling by a power of ten is inexact, so the tie test reads the
    // exact residual of the scaling through a fused multiply-add: a
    // scaled value that landed on a half from below is not a tie.
    let magnitude = local("magnitude", i64());
    let mut body = vec![
        magnitude.decl(if_expr(
            lt(digits.e(), int(0)),
            sub(int(0), digits.e()),
            digits.e(),
        )),
        scale.decl(call(
            "pow",
            vec![float(10.0), cast(magnitude.e(), f64())],
            f64(),
        )),
        scaled.decl(if_expr(
            lt(digits.e(), int(0)),
            div(x.e(), scale.e()),
            mul(x.e(), scale.e()),
        )),
        err.decl(if_expr(
            lt(digits.e(), int(0)),
            call(
                "fma",
                vec![scaled.e(), sub(float(0.0), scale.e()), x.e()],
                f64(),
            ),
            call(
                "fma",
                vec![x.e(), scale.e(), sub(float(0.0), scaled.e())],
                f64(),
            ),
        )),
    ];
    body.extend(round_up(&scaled, Some(&err)));
    body.push(ret(if_expr(
        lt(digits.e(), int(0)),
        mul(r.e(), scale.e()),
        div(r.e(), scale.e()),
    )));
    d.push(define("zb_round_digits", &[&x, &digits], f64(), body));
    let v = local("x", any());
    let cat = local("cat", i64());
    let no_round = |v: Expr| {
        type_error(add(
            add(text("type "), type_name(v)),
            text(" doesn't define __round__ method"),
        ))
    };
    d.push(define(
        "zb_any_round",
        &[&v],
        any(),
        vec![
            cat.decl(category(v.e())),
            when(
                is(&cat, FLOAT),
                vec![
                    // A float this large is whole.
                    when_big(
                        policy,
                        or(
                            ge(get_f64(v.e()), float(9007199254740992.0)),
                            le(get_f64(v.e()), float(-9007199254740992.0)),
                        ),
                        vec![ret(bigval::of_f64(get_f64(v.e())))],
                    ),
                    ret(box_i64(call(
                        "zb_round_half_even",
                        vec![get_f64(v.e())],
                        i64(),
                    ))),
                ],
            ),
            when(
                and(is(&cat, CUSTOM), is_instance(v.e())),
                vec![ret(call(
                    "zb_hook_instance_unary",
                    vec![int(6), v.e()],
                    any(),
                ))],
            ),
            when_big(policy, is(&cat, BIG), vec![ret(v.e())]),
            when(not(is_integral(&cat)), vec![no_round(v.e())]),
            ret(box_i64(number_i64(v.e(), cat.e()))),
        ],
    ));
    // An int rounded to tens, half to even, without leaving the ints: the
    // rest past the last kept digit has the sign of the int, so taking it
    // off cannot overflow, only adding a whole ten can.
    let digits = local("digits", i64());
    let n = local("n", i64());
    let scale = local("scale", i64());
    let rest = local("rest", i64());
    let size = local("size", i64());
    let i = local("i", i64());
    let past_half = policy.int_overflow.map_or_else(Vec::new, |_| {
        let half = 5_000_000_000_000_000_000;
        vec![when(
            and(
                eq(digits.e(), int(-19)),
                or(gt(n.e(), int(half)), lt(n.e(), int(-half))),
            ),
            vec![expr(call("zb_int_overflow", Vec::new(), unit()))],
        )]
    });
    let step = if_expr(lt(n.e(), int(0)), neg(scale.e()), scale.e());
    let kept = sub(n.e(), rest.e());
    let mut body = vec![when(ge(digits.e(), int(0)), vec![ret(n.e())])];
    // No int has a digit that far up.
    let mut far = past_half;
    far.push(ret(int(0)));
    body.extend([
        when(lt(digits.e(), int(-18)), far),
        scale.decl(int(1)),
        i.decl(digits.e()),
        while_(
            lt(i.e(), int(0)),
            vec![
                scale.set(mul(scale.e(), int(10))),
                i.set(add(i.e(), int(1))),
            ],
        ),
        rest.decl(rem(n.e(), scale.e())),
        size.decl(if_expr(
            lt(rest.e(), int(0)),
            neg(mul(rest.e(), int(2))),
            mul(rest.e(), int(2)),
        )),
        when(
            or(
                gt(size.e(), scale.e()),
                and(
                    eq(size.e(), scale.e()),
                    ne(bitand(div(kept.clone(), scale.e()), int(1)), int(0)),
                ),
            ),
            vec![ret(if policy.int_overflow.is_some() {
                call("zb_add_i64", vec![kept.clone(), step], i64())
            } else {
                add(kept.clone(), step)
            })],
        ),
        ret(kept),
    ]);
    d.push(define("zb_round_int_digits", &[&n, &digits], i64(), body));
    // With digits: a float stays a float, and an int an int.
    d.push(define(
        "zb_any_round_digits",
        &[&v, &digits],
        any(),
        vec![
            cat.decl(category(v.e())),
            when(
                is(&cat, FLOAT),
                vec![ret(box_f64(call(
                    "zb_round_digits",
                    vec![get_f64(v.e()), digits.e()],
                    f64(),
                )))],
            ),
            // By the host where rounding up may leave 64 bits.
            when_big(
                policy,
                or(
                    is(&cat, BIG),
                    and(
                        is_integral(&cat),
                        or(
                            lt(digits.e(), int(-17)),
                            and(
                                lt(digits.e(), int(0)),
                                or(
                                    gt(number_i64(v.e(), cat.e()), int(1 << 62)),
                                    lt(number_i64(v.e(), cat.e()), int(-(1 << 62))),
                                ),
                            ),
                        ),
                    ),
                ),
                vec![ret(if_expr(
                    ge(digits.e(), int(0)),
                    v.e(),
                    call("zb_wide_round", vec![v.e(), neg(digits.e())], any()),
                ))],
            ),
            when(not(is_integral(&cat)), vec![no_round(v.e())]),
            ret(box_i64(call(
                "zb_round_int_digits",
                vec![number_i64(v.e(), cat.e()), digits.e()],
                i64(),
            ))),
        ],
    ));
    d
}
