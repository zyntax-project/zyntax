//! Functions as values. A function value is a dynamic value under
//! [`FUNC_TAG`] holding a record: a list of dynamic values whose first
//! element is the code address, second the arity, and the rest the
//! variables the function shares with the scope that made it. The code
//! takes the record and every argument as dynamic values and returns
//! one, so a call through a value has one shape whatever it reaches.

use crate::build::*;
use crate::{CODE_TAG, FUNC_TAG, GEN_TAG, list_of};
use zyntax_typed_ast::type_registry::{AsyncKind, CallingConvention, NullabilityKind, ParamInfo};
use zyntax_typed_ast::{Type, TypeId};

/// The most arguments a call through a value passes.
pub const MAX_CALL_ARITY: usize = 8;

/// A record whose code takes the record and a boxed list of arguments.
pub const VARIADIC_ARITY: i64 = -1;
/// What is left of [`VARIADIC_ARITY`] in a word with more above it.
pub const VARIADIC_WORD: i64 = 0xFFFF;

/// The arity word of a record whose function takes `min` to `max`
/// arguments: the code takes `max`, and a call passing fewer fills the
/// rest with the missing-argument marker for the code to replace by
/// the defaults kept in the record. A word without the high half is a
/// function taking exactly `max`.
pub fn arity_word(min: usize, max: usize) -> i64 {
    if min == max {
        max as i64
    } else {
        (max as i64) | (((min as i64) + 1) << 16)
    }
}

/// The word of a method bound to the receiver its record holds first:
/// `word`, with the program's number for the method above bit 32. Two
/// such records are equal when their methods and their receivers are the
/// same.
pub fn bound_word(word: i64, method: u16) -> i64 {
    word | ((i64::from(method) + 1) << 32)
}

/// `word` of a record holding the frontend's code number `code`, kept
/// above bit 48. An address does not tell functions apart: a function
/// compiled again has a new one, and a record keeps the old.
pub fn numbered_word(word: i64, code: u16) -> i64 {
    assert!(code <= 0x7FFF, "too many functions used as values");
    let word = if word == VARIADIC_ARITY {
        VARIADIC_WORD
    } else {
        word
    };
    word | (i64::from(code) << 48)
}

/// Whether the code of a record of this word takes a list of arguments:
/// [`VARIADIC_ARITY`], or a numbered one.
pub(crate) fn is_variadic(word: Expr) -> Expr {
    eq(bitand(word, int(0xFFFF)), int(VARIADIC_WORD))
}

/// The type of a function value's code: the record, then `arity`
/// dynamic arguments, to a dynamic result.
pub fn code_type(list_type: TypeId, arity: usize) -> Type {
    let param = |ty: Type| ParamInfo {
        name: None,
        ty,
        is_optional: false,
        is_varargs: false,
        is_keyword_only: false,
        is_positional_only: false,
        is_out: false,
        is_ref: false,
        is_inout: false,
    };
    let mut params = vec![param(list_of(list_type, any()))];
    params.extend((0..arity).map(|_| param(any())));
    Type::Function {
        params,
        return_type: Box::new(any()),
        is_varargs: false,
        has_named_params: false,
        has_default_params: false,
        async_kind: AsyncKind::Sync,
        calling_convention: CallingConvention::Default,
        nullability: NullabilityKind::NonNull,
    }
}

/// A fiber yielding dynamic values.
pub fn fiber_type() -> Type {
    Type::Fiber(Box::new(any()))
}

pub(crate) fn declarations(list_type: TypeId) -> Vec<Decl> {
    let anys = list_of(list_type, any());
    let mut d = vec![
        extern_fn(
            "zb_box_fnptr_raw",
            &[("f", usize()), ("tag", i32())],
            any(),
            Some("zyntax_box_ptr"),
        ),
        // The marker a call through a value passes for an argument it
        // leaves out: one address, compared by identity.
        extern_fn("zb_missing_arg", &[], any(), Some("$Host$missing_arg")),
    ];

    // A fiber body takes nothing; what it needs travels as an
    // environment it reads back when it starts.
    d.push(extern_fn(
        "zb_fiber_new_raw",
        &[("code", usize()), ("env", any()), ("stack", i64())],
        fiber_type(),
        Some("krio_fiber_new_with_env"),
    ));
    d.push(extern_fn(
        "zb_fiber_env",
        &[],
        any(),
        Some("krio_fiber_env"),
    ));
    // A fiber nothing will resume again: its stack and record go.
    d.push(extern_fn(
        "zb_fiber_free",
        &[("f", fiber_type())],
        unit(),
        Some("krio_fiber_free"),
    ));
    let code = local("code", usize());
    let env = kept("env", any());
    d.push(define(
        "zb_fiber_start",
        &[&code, &env],
        fiber_type(),
        vec![ret(call(
            "zb_fiber_new_raw",
            vec![code.e(), env.e(), int(0)],
            fiber_type(),
        ))],
    ));

    // A generator as a dynamic value: its fiber and its type in one
    // record under the generator tag.
    let gen_record = kept("rec", anys.clone());
    d.push(define(
        "zb_gen_box",
        &[&gen_record],
        any(),
        vec![ret(call(
            "zb_box_list_raw_any",
            vec![gen_record.e(), int32(GEN_TAG as i32)],
            any(),
        ))],
    ));
    let gen_x = local("x", any());
    d.push(define(
        "zb_gen_unbox",
        &[&gen_x],
        anys.clone(),
        vec![
            when(
                ne(
                    cast(call("zb_box_tag", vec![gen_x.e()], i32()), i64()),
                    int(GEN_TAG),
                ),
                vec![fatal("TypeError", text("expected a generator"))],
            ),
            ret(call("zb_unbox_list_raw_any", vec![gen_x.e()], anys.clone())),
        ],
    ));

    // A record from a code address, an arity and the shared cells.
    let code = local("code", usize());
    let arity = local("arity", i64());
    let most = local("most", i64());
    let least = local("least", i64());
    let cells = local("cells", anys.clone());
    let rec = local("rec", anys.clone());
    d.push(define(
        "zb_func_new",
        &[&code, &arity, &cells],
        any(),
        vec![
            rec.decl(list(
                vec![
                    call(
                        "zb_box_fnptr_raw",
                        vec![code.e(), int32(CODE_TAG as i32)],
                        any(),
                    ),
                    call("zb_box_i64", vec![arity.e()], any()),
                ],
                anys.clone(),
            )),
            expr(call("zb_list_extend_any", vec![rec.e(), cells.e()], unit())),
            ret(call(
                "zb_box_list_raw_any",
                vec![rec.e(), int32(FUNC_TAG as i32)],
                any(),
            )),
        ],
    ));

    // `a == b` of two functions: one record, or one method of one receiver.
    let a = local("a", any());
    let b = local("b", any());
    let other = local("other", anys.clone());
    let word = local("word", i64());
    let word_of = |rec: &Local| call("zb_box_get_i64", vec![idx(rec.e(), int(1), any())], i64());
    // The number of the method bound. The word also holds the number of the
    // code, which differs between two reads of one method.
    let method = |word: Expr| bitand(shr(word, int(32)), int(0xFFFF));
    let bound = || {
        and(
            ne(word.e(), int(VARIADIC_ARITY)),
            ne(method(word.e()), int(0)),
        )
    };
    let address = |x: &Local| call("zb_unbox_instance_raw", vec![x.e()], i64());
    let held = |x: &Local| call("zb_unbox_list_raw_any", vec![x.e()], anys.clone());
    d.push(define(
        "zb_func_eq",
        &[&a, &b],
        boolean(),
        vec![
            when(eq(address(&a), address(&b)), vec![ret(bool(true))]),
            rec.decl(held(&a)),
            other.decl(held(&b)),
            word.decl(word_of(&rec)),
            when(
                or(not(bound()), ne(method(word.e()), method(word_of(&other)))),
                vec![ret(bool(false))],
            ),
            ret(call(
                "zb_any_same",
                vec![idx(rec.e(), int(2), any()), idx(other.e(), int(2), any())],
                boolean(),
            )),
        ],
    ));
    d.push(define(
        "zb_func_hash",
        &[&a],
        i64(),
        vec![
            rec.decl(held(&a)),
            word.decl(word_of(&rec)),
            when(not(bound()), vec![ret(address(&a))]),
            b.decl(idx(rec.e(), int(2), any())),
            ret(add(method(word.e()), address(&b))),
        ],
    ));

    let f = local("f", any());
    let tag = local("tag", i64());
    // The number of the code a function record holds, zero when the
    // frontend gave it none: see `numbered_word`.
    d.push(define(
        "zb_func_code",
        &[&f],
        i64(),
        vec![
            rec.decl(call("zb_func_unbox", vec![f.e()], anys.clone())),
            word.decl(word_of(&rec)),
            when(eq(word.e(), int(VARIADIC_ARITY)), vec![ret(int(0))]),
            ret(shr(word.e(), int(48))),
        ],
    ));
    d.push(define(
        "zb_func_unbox",
        &[&f],
        anys.clone(),
        vec![
            tag.decl(cast(call("zb_box_tag", vec![f.e()], i32()), i64())),
            when(
                ne(tag.e(), int(FUNC_TAG)),
                vec![fatal(
                    "TypeError",
                    add(
                        add(text("'"), call("zb_any_type", vec![f.e()], string())),
                        text("' object is not callable"),
                    ),
                )],
            ),
            ret(call("zb_unbox_list_raw_any", vec![f.e()], anys.clone())),
        ],
    ));

    // What a program sets on a function: a dynamic dict behind a missing
    // marker, at the end of the record, past the cells and defaults the
    // code reads by position.
    let name = local("name", string());
    let value = kept("value", any());
    let size = local("size", i64());
    let marked = |rec: &Local, size: &Local| {
        call(
            "zb_any_same",
            vec![
                idx(rec.e(), sub(size.e(), int(2)), any()),
                call("zb_missing_arg", vec![], any()),
            ],
            boolean(),
        )
    };
    let dict = crate::dicts::dict_type(list_type);
    let attrs = local("attrs", dict.clone());
    let opened = |rec: &Local, size: &Local| {
        call(
            "zb_dict_unbox",
            vec![idx(rec.e(), sub(size.e(), int(1)), any())],
            dict.clone(),
        )
    };
    let boxed_name = || call("zb_box_str", vec![name.e()], any());
    d.push(define(
        "zb_func_attr",
        &[&f, &name],
        any(),
        vec![
            rec.decl(call("zb_func_unbox", vec![f.e()], anys.clone())),
            size.decl(mcall(rec.e(), "len", vec![], i64())),
            when(
                ge(size.e(), int(4)),
                vec![when(
                    marked(&rec, &size),
                    vec![
                        attrs.decl(opened(&rec, &size)),
                        ret(call(
                            "zb_dict_get_default",
                            vec![
                                attrs.e(),
                                boxed_name(),
                                call("zb_missing_arg", vec![], any()),
                            ],
                            any(),
                        )),
                    ],
                )],
            ),
            ret(call("zb_missing_arg", vec![], any())),
        ],
    ));
    d.push(define(
        "zb_func_set_attr",
        &[&f, &name, &value],
        unit(),
        vec![
            rec.decl(call("zb_func_unbox", vec![f.e()], anys.clone())),
            size.decl(mcall(rec.e(), "len", vec![], i64())),
            when(
                ge(size.e(), int(4)),
                vec![when(
                    marked(&rec, &size),
                    vec![
                        attrs.decl(opened(&rec, &size)),
                        expr(call(
                            "zb_dict_set",
                            vec![attrs.e(), boxed_name(), value.e()],
                            unit(),
                        )),
                        ret_void(),
                    ],
                )],
            ),
            attrs.decl(call("zb_dict_new", vec![], dict.clone())),
            expr(call(
                "zb_dict_set",
                vec![attrs.e(), boxed_name(), value.e()],
                unit(),
            )),
            expr(mcall(
                rec.e(),
                "push",
                vec![call("zb_missing_arg", vec![], any())],
                unit(),
            )),
            expr(mcall(
                rec.e(),
                "push",
                vec![call("zb_dict_box", vec![attrs.e()], any())],
                unit(),
            )),
        ],
    ));
    // The function whose one parameter is the list of its arguments,
    // called with any number of them.
    d.push(define(
        "zb_func_variadic",
        &[&f],
        any(),
        vec![
            rec.decl(call("zb_func_unbox", vec![f.e()], anys.clone())),
            set_idx(
                rec.e(),
                int(1),
                call("zb_box_i64", vec![bitor(word_of(&rec), int(0xFFFF))], any()),
            ),
            ret(f.e()),
        ],
    ));

    let packed = local("packed", anys.clone());
    let packed_fp = local("packed_fp", code_type(list_type, 1));
    d.push(define(
        "zb_call_packed",
        &[&f, &packed],
        any(),
        vec![
            rec.decl(call("zb_func_unbox", vec![f.e()], anys.clone())),
            packed_fp.decl(call(
                "zb_unbox_fnptr_raw_1",
                vec![idx(rec.e(), int(0), any())],
                code_type(list_type, 1),
            )),
            ret(call(
                "packed_fp",
                vec![rec.e(), call("zb_list_box_any", vec![packed.e()], any())],
                any(),
            )),
        ],
    ));

    // One entry point per arity: check the arity, then jump to the code.
    // The code may keep or return any argument.
    let args: Vec<Local> = (0..MAX_CALL_ARITY)
        .map(|i| {
            let name: &'static str = Box::leak(format!("a{i}").into_boxed_str());
            kept(name, any())
        })
        .collect();
    let fp_name = |n: usize| format!("zb_unbox_fnptr_raw_{n}");
    for n in 0..=MAX_CALL_ARITY {
        let code_ty = code_type(list_type, n);
        d.push(extern_fn(
            &fp_name(n),
            &[("x", any())],
            code_ty.clone(),
            Some("zyntax_box_pointer"),
        ));
        let fp = local("fp", code_ty.clone());
        let mut params: Vec<&Local> = vec![&f];
        params.extend(args[..n].iter());
        let mut call_args = vec![rec.e()];
        call_args.extend(args[..n].iter().map(|a| a.e()));
        d.push(define(
            &format!("zb_call_{n}"),
            &params,
            any(),
            vec![
                // A foreign object is called by the embedder.
                when(
                    crate::foreign::is_foreign(f.e()),
                    vec![ret(call(
                        &format!("zb_foreign_call_{n}"),
                        {
                            let mut passed = vec![f.e()];
                            passed.extend(args[..n].iter().map(|a| a.e()));
                            passed
                        },
                        any(),
                    ))],
                ),
                // A builtin type is its name: called, it builds a value.
                when(
                    eq(call("zb_any_category", vec![f.e()], i64()), int(5)),
                    vec![ret(call(
                        "zb_builtin_name_call",
                        vec![
                            call("zb_any_as_str", vec![f.e()], string()),
                            list(args[..n].iter().map(|a| a.e()).collect(), anys.clone()),
                        ],
                        any(),
                    ))],
                ),
                rec.decl(call("zb_func_unbox", vec![f.e()], anys.clone())),
                arity.decl(call(
                    "zb_box_get_i64",
                    vec![idx(rec.e(), int(1), any())],
                    i64(),
                )),
                when(is_variadic(arity.e()), {
                    let packed_fp = local("packed_fp", code_type(list_type, 1));
                    vec![
                        packed_fp.decl(call(
                            &fp_name(1),
                            vec![idx(rec.e(), int(0), any())],
                            code_type(list_type, 1),
                        )),
                        ret(call(
                            "packed_fp",
                            vec![
                                rec.e(),
                                call(
                                    "zb_list_box_any",
                                    vec![list(
                                        args[..n].iter().map(|a| a.e()).collect(),
                                        anys.clone(),
                                    )],
                                    any(),
                                ),
                            ],
                            any(),
                        )),
                    ]
                }),
                // The word is `max`, with `min + 1` above bit 16 when
                // the function has defaults.
                most.decl(bitand(arity.e(), int(0xFFFF))),
                least.decl(bitand(shr(arity.e(), int(16)), int(0xFFFF))),
                if_(
                    eq(least.e(), int(0)),
                    vec![least.set(most.e())],
                    vec![least.set(sub(least.e(), int(1)))],
                ),
                when(
                    or(lt(int(n as i64), least.e()), gt(int(n as i64), most.e())),
                    vec![fatal(
                        "TypeError",
                        add(
                            add(
                                text("function takes "),
                                call("zb_str_of_int", vec![most.e()], string()),
                            ),
                            text(&format!(" positional arguments but {n} were given")),
                        ),
                    )],
                ),
            ]
            .into_iter()
            .chain((n + 1..=MAX_CALL_ARITY).map(|m| {
                // A function taking more than was passed gets the marker
                // for the rest.
                let wide_ty = code_type(list_type, m);
                let wide = local("wide", wide_ty.clone());
                let mut wide_args = vec![rec.e()];
                wide_args.extend(args[..n].iter().map(|a| a.e()));
                for _ in n..m {
                    wide_args.push(call("zb_missing_arg", vec![], any()));
                }
                when(
                    eq(most.e(), int(m as i64)),
                    vec![
                        wide.decl(call(
                            &fp_name(m),
                            vec![idx(rec.e(), int(0), any())],
                            wide_ty,
                        )),
                        ret(call("wide", wide_args, any())),
                    ],
                )
            }))
            .chain([
                fp.decl(call(
                    &fp_name(n),
                    vec![idx(rec.e(), int(0), any())],
                    code_ty,
                )),
                ret(call("fp", call_args, any())),
            ])
            .collect(),
        ));
    }
    d
}
