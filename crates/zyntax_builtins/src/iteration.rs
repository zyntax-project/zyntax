//! Iteration over sequences of dynamic values: pairing (`enumerate`,
//! `zip`), applying a function value (`map`, `filter`), and quantifying
//! (`any`, `all`). Each takes and returns a `List<Any>`; a frontend with
//! a typed list boxes it first and unboxes what comes back. An eager list
//! stands in for the lazy iterator: the two are told apart only by an
//! infinite or side-effecting source.

use crate::build::*;
use crate::list_of;
use zyntax_typed_ast::TypeId;

pub(crate) fn declarations(policy: &crate::Policy, list_type: TypeId) -> Vec<Decl> {
    let anys = list_of(list_type, any());
    let empty = || list(Vec::new(), anys.clone());
    let pair = |a: Expr, b: Expr| call("zb_box_tuple", vec![list(vec![a, b], anys.clone())], any());
    let push = |out: &Local, v: Expr| expr(mcall(out.e(), "push", vec![v], unit()));
    let box_int = |v: Expr| call("zb_box_i64", vec![v], any());
    let truthy = |v: Expr| call("zb_any_truthy", vec![v], boolean());
    let call1 = |f: &Local, v: Expr| call("zb_call_1", vec![f.e(), v], any());

    let xs = local("xs", anys.clone());
    let ys = local("ys", anys.clone());
    let zs = local("zs", anys.clone());
    let out = local("out", anys.clone());
    let f = local("f", any());
    let i = local("i", i64());
    let n = local("n", i64());
    let start = local("start", i64());
    let len = |xs: &Local| mcall(xs.e(), "len", vec![], i64());
    let at = |xs: &Local, i: Expr| idx(xs.e(), i, any());
    let mut d = Vec::new();

    let env = local("env", anys.clone());
    let packed = local("packed", any());
    let stop = local("stop", i64());
    let step = local("step", i64());
    let bound = |at: i64| call("zb_any_as_i64", vec![idx(xs.e(), int(at), any())], i64());
    d.push(define(
        "zb_range_call",
        &[&env, &packed],
        any(),
        vec![
            xs.decl(call("zb_list_unbox_any", vec![packed.e()], anys.clone())),
            n.decl(len(&xs)),
            when(
                lt(n.e(), int(1)),
                vec![fatal(
                    "TypeError",
                    text("range expected at least 1 argument, got 0"),
                )],
            ),
            when(
                gt(n.e(), int(3)),
                vec![fatal(
                    "TypeError",
                    text("range expected at most 3 arguments"),
                )],
            ),
            start.decl(int(0)),
            stop.decl(bound(0)),
            step.decl(int(1)),
            when(
                gt(n.e(), int(1)),
                vec![start.set(stop.e()), stop.set(bound(1))],
            ),
            when(eq(n.e(), int(3)), vec![step.set(bound(2))]),
            when(
                eq(step.e(), int(0)),
                vec![fatal("ValueError", text("range() arg 3 must not be zero"))],
            ),
            ret(call(
                "zb_list_box_i64",
                vec![call(
                    "zb_list_range",
                    vec![start.e(), stop.e(), step.e()],
                    list_of(list_type, i64()),
                )],
                any(),
            )),
        ],
    ));

    let frozen_args = local("frozen_args", anys.clone());
    let frozen_items = local("frozen_items", anys.clone());
    d.push(define(
        "zb_frozenset_call",
        &[&env, &packed],
        any(),
        vec![
            frozen_args.decl(call("zb_list_unbox_any", vec![packed.e()], anys.clone())),
            n.decl(len(&frozen_args)),
            when(
                gt(n.e(), int(1)),
                vec![fatal(
                    "TypeError",
                    text("frozenset expected at most 1 argument"),
                )],
            ),
            frozen_items.decl(empty()),
            when(
                eq(n.e(), int(1)),
                vec![frozen_items.set(call(
                    "zb_any_iter",
                    vec![at(&frozen_args, int(0))],
                    anys.clone(),
                ))],
            ),
            ret(call(
                "zb_set_box",
                vec![call(
                    "zb_set_from",
                    vec![frozen_items.e()],
                    crate::dicts::set_type(list_type),
                )],
                any(),
            )),
        ],
    ));

    // A builtin type or function named as a value: `factory = list`, or
    // `defaultdict(int)`. A frontend that makes a type's name its value
    // calls it by `zb_builtin_name_call`; a function of the builtins is a
    // record whose third word is its name, called through
    // `zb_builtin_value_call`. The types a program uses as factories
    // answer with what they build; any other is a TypeError.
    let held = local("held", string());
    let given = local("given", anys.clone());
    let made = local("made", anys.clone());
    let named = |what: &str| call("zb_str_eq", vec![held.e(), text(what)], boolean());
    let first = || at(&given, int(0));
    let copied = || {
        vec![
            made.decl(empty()),
            expr(call(
                "zb_list_extend_any",
                vec![made.e(), call("zb_any_iter", vec![first()], anys.clone())],
                unit(),
            )),
        ]
    };
    let none = || eq(len(&given), int(0));
    let one = |build: Expr, empty_value: Expr| if_expr(none(), empty_value, build);
    let constructor = [
        "list", "tuple", "dict", "set", "int", "float", "str", "bool",
    ]
    .iter()
    .map(|b| named(b))
    .reduce(or)
    .expect("a constructor");
    let mut body = vec![
        when(
            and(constructor, gt(len(&given), int(1))),
            vec![fatal(
                "TypeError",
                add(held.e(), text(" expected at most 1 argument")),
            )],
        ),
        // The functions a program passes as values to a call that
        // takes one.
        when(
            and(named("len"), eq(len(&given), int(1))),
            vec![ret(call(
                "zb_box_i64",
                vec![call("zb_any_len", vec![first()], i64())],
                any(),
            ))],
        ),
        when(
            and(named("abs"), eq(len(&given), int(1))),
            vec![ret(call("zb_any_abs", vec![first()], any()))],
        ),
        when(
            and(named("repr"), eq(len(&given), int(1))),
            vec![ret(call(
                "zb_box_str",
                vec![call("zb_any_repr", vec![first()], string())],
                any(),
            ))],
        ),
        when(
            and(named("round"), eq(len(&given), int(1))),
            vec![ret(call("zb_any_round", vec![first()], any()))],
        ),
    ];
    // The least or greatest of the arguments, or of what a lone one
    // iterates.
    for (builtin, function) in [("min", "zb_list_min_any"), ("max", "zb_list_max_any")] {
        body.push(when(
            and(named(builtin), gt(len(&given), int(0))),
            vec![
                when(
                    gt(len(&given), int(1)),
                    vec![ret(call(function, vec![given.e()], any()))],
                ),
                ret(call(
                    function,
                    vec![call("zb_any_iter", vec![first()], anys.clone())],
                    any(),
                )),
            ],
        ));
    }
    let mut sorted = copied();
    sorted.push(expr(call("zb_list_sort_any", vec![made.e()], unit())));
    sorted.push(ret(call("zb_list_box_any", vec![made.e()], any())));
    body.push(when(and(named("sorted"), eq(len(&given), int(1))), sorted));
    // list(x) and tuple(x) copy what x iterates.
    for (builtin, boxer) in [("list", "zb_list_box_any"), ("tuple", "zb_box_tuple")] {
        let mut arm = vec![when(none(), vec![ret(call(boxer, vec![empty()], any()))])];
        arm.extend(copied());
        arm.push(ret(call(boxer, vec![made.e()], any())));
        body.push(when(named(builtin), arm));
    }
    body.push(when(
        named("dict"),
        vec![ret(one(
            call(
                "zb_dict_box",
                vec![call(
                    "zb_dict_from_any",
                    vec![first()],
                    crate::dicts::dict_type(list_type),
                )],
                any(),
            ),
            call(
                "zb_dict_box",
                vec![call(
                    "zb_dict_new",
                    vec![],
                    crate::dicts::dict_type(list_type),
                )],
                any(),
            ),
        ))],
    ));
    body.push(when(
        named("set"),
        vec![ret(call(
            "zb_set_box",
            vec![call(
                "zb_set_from",
                vec![if_expr(
                    none(),
                    empty(),
                    call("zb_any_iter", vec![first()], anys.clone()),
                )],
                crate::dicts::set_type(list_type),
            )],
            any(),
        ))],
    ));
    body.push(when(
        named("int"),
        vec![ret(one(
            call(
                "zb_box_i64",
                vec![call("zb_any_int", vec![first()], i64())],
                any(),
            ),
            call("zb_box_i64", vec![int(0)], any()),
        ))],
    ));
    body.push(when(
        named("float"),
        vec![ret(one(
            call(
                "zb_box_f64",
                vec![call("zb_any_float", vec![first()], f64())],
                any(),
            ),
            call("zb_box_f64", vec![float(0.0)], any()),
        ))],
    ));
    body.push(when(
        named("str"),
        vec![ret(one(
            call(
                "zb_box_str",
                vec![call("zb_any_str", vec![first()], string())],
                any(),
            ),
            call("zb_box_str", vec![text("")], any()),
        ))],
    ));
    body.push(when(
        named("bool"),
        vec![ret(one(
            call("zb_box_bool", vec![truthy(first())], any()),
            call("zb_box_bool", vec![bool(false)], any()),
        ))],
    ));
    body.push(fatal(
        "TypeError",
        add(
            add(text("calling "), held.e()),
            text(" through a value is not supported here"),
        ),
    ));
    d.push(define(
        "zb_builtin_name_call",
        &[&held, &given],
        any(),
        body,
    ));
    d.push(define(
        "zb_builtin_value_call",
        &[&env, &packed],
        any(),
        vec![ret(call(
            "zb_builtin_name_call",
            vec![
                call("zb_any_as_str", vec![idx(env.e(), int(2), any())], string()),
                call("zb_list_unbox_any", vec![packed.e()], anys.clone()),
            ],
            any(),
        ))],
    ));

    // A `bisect` imported as a value (for example, a function default)
    // searches the iterable's dynamic elements without changing it.
    for side in ["left", "right"] {
        let name = format!("zb_bisect_{side}_call");
        let args = local("args", anys.clone());
        let items = local("items", anys.clone());
        let lo = local("lo", i64());
        let hi = local("hi", i64());
        d.push(define(
            &name,
            &[&env, &packed],
            any(),
            vec![
                args.decl(call("zb_list_unbox_any", vec![packed.e()], anys.clone())),
                n.decl(len(&args)),
                when(
                    or(lt(n.e(), int(2)), gt(n.e(), int(4))),
                    vec![fatal("TypeError", text("bisect expected 2 to 4 arguments"))],
                ),
                items.decl(call("zb_any_iter", vec![at(&args, int(0))], anys.clone())),
                lo.decl(int(0)),
                hi.decl(len(&items)),
                when(
                    gt(n.e(), int(2)),
                    vec![lo.set(call("zb_any_as_i64", vec![at(&args, int(2))], i64()))],
                ),
                when(
                    gt(n.e(), int(3)),
                    vec![hi.set(call("zb_any_as_i64", vec![at(&args, int(3))], i64()))],
                ),
                ret(call(
                    "zb_box_i64",
                    vec![call(
                        &format!("zb_list_bisect_{side}_any"),
                        vec![items.e(), at(&args, int(1)), lo.e(), hi.e()],
                        i64(),
                    )],
                    any(),
                )),
            ],
        ));
    }

    d.push(define("zb_list_enumerate", &[&xs, &start], anys.clone(), {
        let mut s = vec![out.decl(empty()), n.decl(len(&xs))];
        s.extend(for_range(
            &i,
            int(0),
            n.e(),
            vec![push(
                &out,
                pair(
                    box_int(if policy.int_overflow.is_some() {
                        call("zb_add_i64", vec![start.e(), i.e()], i64())
                    } else {
                        add(start.e(), i.e())
                    }),
                    at(&xs, i.e()),
                ),
            )],
        ));
        s.push(ret(out.e()));
        s
    }));

    // The shortest input decides the length.
    let shorter = |a: Expr, b: Expr| if_expr(lt(a.clone(), b.clone()), a, b);
    d.push(define("zb_list_zip2", &[&xs, &ys], anys.clone(), {
        let mut s = vec![out.decl(empty()), n.decl(shorter(len(&xs), len(&ys)))];
        s.extend(for_range(
            &i,
            int(0),
            n.e(),
            vec![push(&out, pair(at(&xs, i.e()), at(&ys, i.e())))],
        ));
        s.push(ret(out.e()));
        s
    }));
    d.push(define("zb_list_zip3", &[&xs, &ys, &zs], anys.clone(), {
        let mut s = vec![
            out.decl(empty()),
            n.decl(shorter(shorter(len(&xs), len(&ys)), len(&zs))),
        ];
        s.extend(for_range(
            &i,
            int(0),
            n.e(),
            vec![push(
                &out,
                call(
                    "zb_box_tuple",
                    vec![list(
                        vec![at(&xs, i.e()), at(&ys, i.e()), at(&zs, i.e())],
                        anys.clone(),
                    )],
                    any(),
                ),
            )],
        ));
        s.push(ret(out.e()));
        s
    }));

    // `zip(*rows)`: the columns of a list of iterables, as tuples.
    let rows = local("rows", anys.clone());
    let row = local("row", anys.clone());
    let parts = local("parts", anys.clone());
    let j = local("j", i64());
    let m = local("m", i64());
    let of_row = |at_row: Expr| call("zb_any_iter", vec![at_row], anys.clone());
    d.push(define("zb_list_zip_rows", &[&rows], anys.clone(), {
        let mut s = vec![
            out.decl(empty()),
            m.decl(len(&rows)),
            when(eq(m.e(), int(0)), vec![ret(out.e())]),
            row.decl(of_row(at(&rows, int(0)))),
            n.decl(len(&row)),
        ];
        s.extend(for_range(
            &j,
            int(1),
            m.e(),
            vec![
                row.set(of_row(at(&rows, j.e()))),
                when(lt(len(&row), n.e()), vec![n.set(len(&row))]),
            ],
        ));
        let mut column = vec![parts.decl(empty())];
        column.extend(for_range(
            &j,
            int(0),
            m.e(),
            vec![
                row.set(of_row(at(&rows, j.e()))),
                push(&parts, at(&row, i.e())),
            ],
        ));
        column.push(push(&out, call("zb_box_tuple", vec![parts.e()], any())));
        s.extend(for_range(&i, int(0), n.e(), column));
        s.push(ret(out.e()));
        s
    }));

    // Each call back into the program may raise; the loop stops at the
    // first that does.
    let y = local("y", any());
    d.push(define("zb_list_map1", &[&f, &xs], anys.clone(), {
        let mut s = vec![out.decl(empty()), n.decl(len(&xs))];
        s.extend(for_range(
            &i,
            int(0),
            n.e(),
            vec![y.decl(call1(&f, at(&xs, i.e()))), push(&out, y.e())],
        ));
        s.push(ret(out.e()));
        s
    }));
    // What a sort compares: `f` of each element, or the elements for None.
    d.push(define(
        "zb_list_keys",
        &[&f, &xs],
        anys.clone(),
        vec![
            when(
                eq(crate::dynamic::category(f.e()), int(crate::dynamic::NONE)),
                vec![ret(xs.e())],
            ),
            ret(call("zb_list_map1", vec![f.e(), xs.e()], anys.clone())),
        ],
    ));
    d.push(define("zb_list_map2", &[&f, &xs, &ys], anys.clone(), {
        let mut s = vec![out.decl(empty()), n.decl(shorter(len(&xs), len(&ys)))];
        s.extend(for_range(
            &i,
            int(0),
            n.e(),
            vec![
                y.decl(call(
                    "zb_call_2",
                    vec![f.e(), at(&xs, i.e()), at(&ys, i.e())],
                    any(),
                )),
                push(&out, y.e()),
            ],
        ));
        s.push(ret(out.e()));
        s
    }));

    // functools.reduce: `f` applied left to right, from `start`, or from
    // the first element when none is given (an empty list is an error).
    let acc = local("acc", any());
    let start = local("start", any());
    d.push(define("zb_list_reduce", &[&f, &xs, &start], any(), {
        let mut s = vec![acc.decl(start.e()), n.decl(len(&xs))];
        s.extend(for_range(
            &i,
            int(0),
            n.e(),
            vec![acc.set(call(
                "zb_call_2",
                vec![f.e(), acc.e(), at(&xs, i.e())],
                any(),
            ))],
        ));
        s.push(ret(acc.e()));
        s
    }));
    d.push(define("zb_list_reduce_first", &[&f, &xs], any(), {
        let mut s = vec![
            n.decl(len(&xs)),
            when(
                eq(n.e(), int(0)),
                vec![fatal(
                    "TypeError",
                    text("reduce() of empty iterable with no initial value"),
                )],
            ),
            acc.decl(at(&xs, int(0))),
        ];
        s.extend(for_range(
            &i,
            int(1),
            n.e(),
            vec![acc.set(call(
                "zb_call_2",
                vec![f.e(), acc.e(), at(&xs, i.e())],
                any(),
            ))],
        ));
        s.push(ret(acc.e()));
        s
    }));

    let x = local("x", any());
    d.push(define("zb_list_filter", &[&f, &xs], anys.clone(), {
        let mut s = vec![out.decl(empty()), n.decl(len(&xs))];
        s.extend(for_range(
            &i,
            int(0),
            n.e(),
            vec![
                x.decl(at(&xs, i.e())),
                y.decl(call1(&f, x.e())),
                when(truthy(y.e()), vec![push(&out, x.e())]),
            ],
        ));
        s.push(ret(out.e()));
        s
    }));
    d.push(define("zb_list_filter_truthy", &[&xs], anys.clone(), {
        let mut s = vec![out.decl(empty()), n.decl(len(&xs))];
        s.extend(for_range(
            &i,
            int(0),
            n.e(),
            vec![
                x.decl(at(&xs, i.e())),
                when(truthy(x.e()), vec![push(&out, x.e())]),
            ],
        ));
        s.push(ret(out.e()));
        s
    }));

    d.push(define("zb_list_any", &[&xs], boolean(), {
        let mut s = vec![n.decl(len(&xs))];
        s.extend(for_range(
            &i,
            int(0),
            n.e(),
            vec![when(truthy(at(&xs, i.e())), vec![ret(bool(true))])],
        ));
        s.push(ret(bool(false)));
        s
    }));
    d.push(define("zb_list_all", &[&xs], boolean(), {
        let mut s = vec![n.decl(len(&xs))];
        s.extend(for_range(
            &i,
            int(0),
            n.e(),
            vec![when(not(truthy(at(&xs, i.e()))), vec![ret(bool(false))])],
        ));
        s.push(ret(bool(true)));
        s
    }));

    // The same over any iterable, each item read when it is wanted: what
    // a source makes as it is read, and where it stops being read, are as
    // the program wrote them.
    let src = local("src", any());
    let pulled = local("pulled", anys.clone());
    let at_item = local("at_item", i64());
    let more = local("more", boolean());
    let source = local("x", any());
    let each = |item: &Local, body: Vec<Stmt>| {
        let mut step = vec![
            item.decl(at(&pulled, at_item.e())),
            at_item.add_assign(int(1)),
        ];
        step.extend(body);
        vec![
            src.decl(call("zb_iter_source", vec![source.e()], any())),
            pulled.decl(call("zb_iter_items", vec![src.e()], anys.clone())),
            at_item.decl(int(0)),
            more.decl(bool(true)),
            while_(
                more.e(),
                vec![
                    when(
                        ge(at_item.e(), len(&pulled)),
                        vec![
                            more.set(call("zb_iter_refill", vec![src.e(), pulled.e()], boolean())),
                            at_item.set(int(0)),
                        ],
                    ),
                    when(more.e(), step),
                ],
            ),
        ]
    };
    d.push(define("zb_iter_map", &[&f, &source], anys.clone(), {
        let mut s = vec![out.decl(empty())];
        s.extend(each(&x, vec![y.decl(call1(&f, x.e())), push(&out, y.e())]));
        s.push(ret(out.e()));
        s
    }));
    // No function keeps the items that are true.
    let kept_item = local("kept_item", boolean());
    d.push(define("zb_iter_filter", &[&f, &source], anys.clone(), {
        let none = eq(call("zb_any_category", vec![f.e()], i64()), int(0));
        let mut s = vec![out.decl(empty())];
        s.extend(each(
            &x,
            vec![
                y.decl(x.e()),
                when(not(none), vec![y.set(call1(&f, x.e()))]),
                kept_item.decl(truthy(y.e())),
                when(kept_item.e(), vec![push(&out, x.e())]),
            ],
        ));
        s.push(ret(out.e()));
        s
    }));
    for (name, stops_at) in [("zb_iter_any", true), ("zb_iter_all", false)] {
        d.push(define(name, &[&source], boolean(), {
            let mut s = each(
                &x,
                vec![
                    kept_item.decl(truthy(x.e())),
                    when(
                        if stops_at {
                            kept_item.e()
                        } else {
                            not(kept_item.e())
                        },
                        vec![ret(bool(stops_at))],
                    ),
                ],
            );
            s.push(ret(bool(!stops_at)));
            s
        }));
    }

    // `zip` and `map` over any number of iterables, which end with the
    // first to run out: an item is the row as a tuple, or what `f` makes
    // of it.
    let its = local("its", anys.clone());
    let sources = local("sources", anys.clone());
    let buffers = local("buffers", anys.clone());
    let places = local("places", list_of(list_type, i64()));
    let buffer = local("buffer", anys.clone());
    for (name, of_row) in [("zb_iter_zip", None), ("zb_iter_map_rows", Some(&f))] {
        let params: Vec<&Local> = of_row.into_iter().chain([&its]).collect();
        d.push(define(name, &params, anys.clone(), {
            let mut s = vec![
                out.decl(empty()),
                n.decl(len(&its)),
                when(eq(n.e(), int(0)), vec![ret(out.e())]),
                sources.decl(empty()),
                buffers.decl(empty()),
                places.decl(list(Vec::new(), list_of(list_type, i64()))),
            ];
            s.extend(for_range(
                &i,
                int(0),
                n.e(),
                vec![
                    src.decl(call("zb_iter_source", vec![at(&its, i.e())], any())),
                    buffer.decl(call("zb_iter_items", vec![src.e()], anys.clone())),
                    push(&sources, src.e()),
                    push(&buffers, call("zb_list_box_any", vec![buffer.e()], any())),
                    expr(mcall(places.e(), "push", vec![int(0)], unit())),
                ],
            ));
            let mut round = vec![parts.decl(empty())];
            round.extend(for_range(
                &j,
                int(0),
                n.e(),
                vec![
                    buffer.decl(call(
                        "zb_list_unbox_any",
                        vec![at(&buffers, j.e())],
                        anys.clone(),
                    )),
                    when(
                        ge(idx(places.e(), j.e(), i64()), len(&buffer)),
                        vec![
                            more.decl(call(
                                "zb_iter_refill",
                                vec![at(&sources, j.e()), buffer.e()],
                                boolean(),
                            )),
                            when(not(more.e()), vec![ret(out.e())]),
                            set_idx(places.e(), j.e(), int(0)),
                        ],
                    ),
                    push(&parts, at(&buffer, idx(places.e(), j.e(), i64()))),
                    set_idx(
                        places.e(),
                        j.e(),
                        add(idx(places.e(), j.e(), i64()), int(1)),
                    ),
                ],
            ));
            match of_row {
                None => round.push(push(&out, call("zb_box_tuple", vec![parts.e()], any()))),
                Some(f) => {
                    round.push(y.decl(call("zb_call_unpacked", vec![f.e(), parts.e()], any())));
                    round.push(push(&out, y.e()));
                }
            }
            s.push(while_(bool(true), round));
            s.push(ret(out.e()));
            s
        }));
    }
    // `f(*parts)`, for as many as a call through a value passes.
    d.push(define("zb_call_unpacked", &[&f, &parts], any(), {
        let mut s = vec![n.decl(len(&parts))];
        for count in 1..=crate::functions::MAX_CALL_ARITY {
            let mut passed = vec![f.e()];
            passed.extend((0..count).map(|k| at(&parts, int(k as i64))));
            s.push(when(
                eq(n.e(), int(count as i64)),
                vec![ret(call(&format!("zb_call_{count}"), passed, any()))],
            ));
        }
        s.push(fatal("TypeError", text("too many arguments for a call")));
        s.push(ret(null(any())));
        s
    }));

    // A dict from a list of pairs, later pairs winning.
    let items = local("items", anys.clone());
    let kv = local("kv", anys.clone());
    let dict_ty = crate::dicts::dict_type(list_type);
    let made = local("out", dict_ty.clone());
    d.push(define("zb_dict_from_tuples", &[&items], dict_ty.clone(), {
        let mut s = vec![
            made.decl(call("zb_dict_new", vec![], dict_ty.clone())),
            n.decl(len(&items)),
        ];
        s.extend(for_range(
            &i,
            int(0),
            n.e(),
            vec![
                // Any iterable of two items is a pair.
                kv.decl(call("zb_any_iter", vec![at(&items, i.e())], anys.clone())),
                when(
                    ne(len(&kv), int(2)),
                    vec![fatal(
                        "ValueError",
                        add(
                            add(
                                add(
                                    text("dictionary update sequence element #"),
                                    call("zb_str_of_int", vec![i.e()], string()),
                                ),
                                text(" has length "),
                            ),
                            add(
                                call("zb_str_of_int", vec![len(&kv)], string()),
                                text("; 2 is required"),
                            ),
                        ),
                    )],
                ),
                expr(call(
                    "zb_dict_set",
                    vec![made.e(), at(&kv, int(0)), at(&kv, int(1))],
                    unit(),
                )),
            ],
        ));
        s.push(ret(made.e()));
        s
    }));

    // pow(base, exp, m) by squaring; the result takes the sign of m.
    let base = local("base", i64());
    let exp = local("exp", i64());
    let m = local("m", i64());
    let acc = local("acc", i64());
    let b = local("b", i64());
    let e = local("e", i64());
    let below = local("below", boolean());
    let (product, magnitude): (Box<dyn Fn(&Local, &Local) -> Expr>, Expr) =
        if policy.int_overflow.is_some() {
            (
                Box::new(|a, b| call("zb_mul_mod_i64", vec![a.e(), b.e(), m.e()], i64())),
                call("zb_sub_i64", vec![int(0), m.e()], i64()),
            )
        } else {
            (
                Box::new(|a, b| rem(mul(a.e(), b.e()), m.e())),
                sub(int(0), m.e()),
            )
        };
    let boxed = |v: &Local| call("zb_box_i64", vec![v.e()], any());
    let rare = if policy.int_overflow.is_some() {
        // An inverse, or a modulus whose magnitude no word holds.
        when(
            or(lt(exp.e(), int(0)), eq(m.e(), int(i64::MIN))),
            vec![ret(call(
                "zb_any_as_i64",
                vec![call(
                    "zb_wide_powmod",
                    vec![boxed(&base), boxed(&exp), boxed(&m)],
                    any(),
                )],
                i64(),
            ))],
        )
    } else {
        when(
            lt(exp.e(), int(0)),
            vec![fatal(
                "ValueError",
                text("pow() with a negative exponent and a modulus is not supported"),
            )],
        )
    };
    d.push(define(
        "zb_int_pow_mod",
        &[&base, &exp, &m],
        i64(),
        vec![
            when(
                eq(m.e(), int(0)),
                vec![fatal("ValueError", text("pow() 3rd argument cannot be 0"))],
            ),
            rare,
            // By the magnitude of the modulus; the result takes its sign.
            below.decl(lt(m.e(), int(0))),
            when(below.e(), vec![m.set(magnitude)]),
            acc.decl(rem(int(1), m.e())),
            b.decl(call("zb_mod_i64", vec![base.e(), m.e()], i64())),
            e.decl(exp.e()),
            while_(
                gt(e.e(), int(0)),
                vec![
                    when(
                        eq(bitand(e.e(), int(1)), int(1)),
                        vec![acc.set(product(&acc, &b))],
                    ),
                    b.set(product(&b, &b)),
                    e.set(shr(e.e(), int(1))),
                ],
            ),
            when(
                and(below.e(), ne(acc.e(), int(0))),
                vec![acc.set(sub(acc.e(), m.e()))],
            ),
            ret(acc.e()),
        ],
    ));
    d
}
