//! Table declarations.

use super::*;

pub(super) fn append(context: &Context, t: &Types, d: &mut Vec<Decl>) {
    let Context {
        anys,
        args,
        i,
        j,
        k,
        n,
        out,
        s,
        sep,
        table,
        tb,
        ..
    } = context;
    // `table.unpack(t, i, j)`: the values `t[i]..t[j]`, `j` the
    // length when not given; any integer may be given.
    let ok = local("ok", boolean());
    let last = kept("last", any());
    let is_int_box = |x: Expr| {
        let c = category(x);
        or(eq(c.clone(), int(INT)), eq(c, int(UINT)))
    };

    // ─── table ──────────────────────────────────────────────────
    // `table.insert(t, v)` appends; `table.insert(t, pos, v)` shifts
    // what follows up.
    let arr = borrowed("arr", anys.clone());
    let v = kept("v", any());
    // The shifts of insert and remove on a flat array, in place; a
    // value of another kind makes the array generic first.
    let flat_cat = local("flat_cat", i64());
    let mut insert_flat = Vec::new();
    let mut remove_flat = Vec::new();
    for f in Flat::ALL {
        let (ins_name, rem_name) = match f {
            Flat::Int => ("ins_flat_i", "rem_flat_i"),
            Flat::Float => ("ins_flat_f", "rem_flat_f"),
        };
        let ins = local(ins_name, f.list_ty(t));
        let rem = local(rem_name, f.list_ty(t));
        insert_flat.push(when(
            and(f.is(tb.e()), is_cat(&flat_cat, f.category())),
            vec![
                ins.decl(f.list(tb.e(), t)),
                when(
                    eq(len(ins.e()), n.e()),
                    vec![
                        expr(mcall(
                            ins.e(),
                            "insert_at",
                            vec![sub(i.e(), int(1)), f.unboxed(v.e())],
                            unit(),
                        )),
                        ret_void(),
                    ],
                ),
            ],
        ));
        remove_flat.push(when(
            and(f.is(tb.e()), le(i.e(), n.e())),
            vec![
                rem.decl(f.list(tb.e(), t)),
                when(
                    eq(len(rem.e()), n.e()),
                    vec![
                        when(
                            gt(n.e(), crate::library::high_of(tb.e())),
                            vec![set_field(tb.e(), "high", n.e())],
                        ),
                        expr(mcall(
                            rem.e(),
                            "remove_at",
                            vec![sub(i.e(), int(1))],
                            f.elem(),
                        )),
                        ret(v.e()),
                    ],
                ),
            ],
        ));
    }
    let mut flat_insert_body = vec![flat_cat.decl(category(v.e()))];
    flat_insert_body.extend(insert_flat);
    let insert_flat = when(
        and(
            eq(crate::library::meta_of(tb.e(), t), null(table.clone())),
            is_nil(hash_field(tb.e())),
        ),
        vec![when(not(is_nil(v.e())), flat_insert_body)],
    );
    let remove_flat = when(
        eq(crate::library::meta_of(tb.e(), t), null(table.clone())),
        remove_flat,
    );
    d.push(define(
        "zl_table_insert",
        &[tb, args],
        unit(),
        vec![
            n.decl(call("zl_table_len", vec![tb.e()], i64())),
            when(
                eq(len(args.e()), int(1)),
                vec![
                    expr(call(
                        "zl_table_seti",
                        vec![tb.e(), add(n.e(), int(1)), at(args.e(), int(0))],
                        unit(),
                    )),
                    ret_void(),
                ],
            ),
            when(
                ne(len(args.e()), int(2)),
                vec![lua_error(text("wrong number of arguments to 'insert'"))],
            ),
            i.decl(call(
                "zl_arg_int",
                vec![at(args.e(), int(0)), bad_arg(2, "insert")],
                i64(),
            )),
            when(
                or(lt(i.e(), int(1)), gt(i.e(), add(n.e(), int(1)))),
                vec![lua_error(text(
                    "bad argument #2 to 'insert' (position out of bounds)",
                ))],
            ),
            v.decl(at(args.e(), int(1))),
            when(
                eq(i.e(), add(n.e(), int(1))),
                vec![
                    expr(call("zl_table_seti", vec![tb.e(), i.e(), v.e()], unit())),
                    ret_void(),
                ],
            ),
            insert_flat,
            // Within the array part of a table without a metatable:
            // shift in place.
            arr.decl(call("zl_arr_own", vec![tb.e()], t.anys())),
            when(
                and(
                    eq(len(arr.e()), n.e()),
                    eq(crate::library::meta_of(tb.e(), t), null(table.clone())),
                ),
                vec![
                    expr(mcall(
                        arr.e(),
                        "insert_at",
                        vec![sub(i.e(), int(1)), v.e()],
                        unit(),
                    )),
                    expr(call("zl_migrate", vec![tb.e()], unit())),
                    ret_void(),
                ],
            ),
            k.decl(n.e()),
            while_(
                ge(k.e(), i.e()),
                vec![
                    expr(call(
                        "zl_table_seti",
                        vec![
                            tb.e(),
                            add(k.e(), int(1)),
                            call("zl_table_geti", vec![tb.e(), k.e()], any()),
                        ],
                        unit(),
                    )),
                    k.set(sub(k.e(), int(1))),
                ],
            ),
            expr(call("zl_table_seti", vec![tb.e(), i.e(), v.e()], unit())),
            ret_void(),
        ],
    ));
    d.push(define(
        "zl_table_remove",
        &[tb, i],
        any(),
        vec![
            n.decl(call("zl_table_len", vec![tb.e()], i64())),
            when(eq(i.e(), int(i64::MIN)), vec![i.set(n.e())]),
            // An empty table: the entry at 0 or 1, taken out as well.
            when(
                and(eq(n.e(), int(0)), or(eq(i.e(), int(0)), eq(i.e(), n.e()))),
                vec![
                    v.decl(call("zl_table_geti", vec![tb.e(), i.e()], any())),
                    expr(call("zl_table_seti", vec![tb.e(), i.e(), nil()], unit())),
                    ret(v.e()),
                ],
            ),
            when(
                or(lt(i.e(), int(1)), gt(i.e(), add(n.e(), int(1)))),
                vec![lua_error(text(
                    "bad argument #2 to 'remove' (position out of bounds)",
                ))],
            ),
            v.decl(call("zl_table_geti", vec![tb.e(), i.e()], any())),
            remove_flat,
            arr.decl(call("zl_arr_own", vec![tb.e()], t.anys())),
            if_(
                and(
                    and(eq(len(arr.e()), n.e()), le(i.e(), n.e())),
                    eq(crate::library::meta_of(tb.e(), t), null(table.clone())),
                ),
                vec![
                    when(
                        gt(n.e(), crate::library::high_of(tb.e())),
                        vec![set_field(tb.e(), "high", n.e())],
                    ),
                    expr(mcall(arr.e(), "remove_at", vec![sub(i.e(), int(1))], any())),
                    while_(
                        and(
                            gt(len(arr.e()), int(0)),
                            is_nil(at(arr.e(), sub(len(arr.e()), int(1)))),
                        ),
                        vec![expr(mcall(arr.e(), "pop_last", vec![], any()))],
                    ),
                ],
                vec![
                    k.decl(i.e()),
                    while_(
                        lt(k.e(), n.e()),
                        vec![
                            expr(call(
                                "zl_table_seti",
                                vec![
                                    tb.e(),
                                    k.e(),
                                    call("zl_table_geti", vec![tb.e(), add(k.e(), int(1))], any()),
                                ],
                                unit(),
                            )),
                            k.add_assign(int(1)),
                        ],
                    ),
                    when(
                        le(i.e(), n.e()),
                        vec![expr(call(
                            "zl_table_seti",
                            vec![tb.e(), n.e(), nil()],
                            unit(),
                        ))],
                    ),
                ],
            ),
            ret(v.e()),
        ],
    ));
    // `table.concat(t, sep, i, j)`: the last index defaults to the
    // length; the loop stops on reaching it rather than passing it, so
    // an index at either end of the integers is fine. The pieces are
    // gathered and joined in one allocation of the result's length.
    let parts = borrowed("parts", zyntax_builtins::list_of(t.list_type, string()));
    d.push(define(
        "zl_table_concat",
        &[tb, sep, i, &last],
        string(),
        vec![
            j.decl(if_expr(
                is_nil(last.e()),
                call("zl_table_len", vec![tb.e()], i64()),
                call("zl_arg_int", vec![last.e(), bad_arg(4, "concat")], i64()),
            )),
            when(gt(i.e(), j.e()), vec![ret(text(""))]),
            parts.decl(list(Vec::new(), parts.ty.clone())),
            k.decl(i.e()),
            ok.decl(bool(true)),
            while_(
                ok.e(),
                vec![
                    v.decl(call("zl_table_geti", vec![tb.e(), k.e()], any())),
                    when(
                        or(
                            is_nil(v.e()),
                            not(or(
                                eq(category(v.e()), int(STR)),
                                or(is_int_box(v.e()), eq(category(v.e()), int(FLOAT))),
                            )),
                        ),
                        vec![lua_error(concat(vec![
                            text("invalid value ("),
                            call("zl_type", vec![v.e()], string()),
                            text(") at index "),
                            call("zb_str_of_int", vec![k.e()], string()),
                            text(" in table for 'concat'"),
                        ]))],
                    ),
                    push(parts.e(), call("zl_concat_text", vec![v.e()], string())),
                    if_(
                        eq(k.e(), j.e()),
                        vec![ok.set(bool(false))],
                        vec![k.add_assign(int(1))],
                    ),
                ],
            ),
            ret(call("zb_str_join", vec![sep.e(), parts.e()], string())),
        ],
    ));
    d.push(define(
        "zl_table_pack",
        &[args],
        table.clone(),
        vec![
            tb.decl(call(
                "zl_table_with_arr",
                vec![call("zb_list_copy_any", vec![args.e()], anys.clone())],
                table.clone(),
            )),
            expr(call(
                "zl_rawset_str",
                vec![tb.e(), text("n"), box_i64(len(args.e()))],
                unit(),
            )),
            ret(tb.e()),
        ],
    ));
    // `table.move(a1, f, e, t, a2)`: `a1[f..e]` copied to `a2[t..]`,
    // `a2` being `a1` when not given; the destination is returned.
    // Overlapping ranges in one table are copied from the end when
    // the move is forward, so nothing is overwritten before it is
    // read.
    let from = local("from", i64());
    let to = local("to", i64());
    let at_i = local("at_i", i64());
    let dest = kept("dest", any());
    let target = kept("target", table.clone());
    d.push(define(
        "zl_table_move",
        &[tb, &from, &to, &at_i, &dest],
        any(),
        vec![
            target.decl(if_expr(
                is_nil(dest.e()),
                tb.e(),
                call(
                    "zl_as_table",
                    vec![dest.e(), bad_arg(5, "move")],
                    table.clone(),
                ),
            )),
            when(
                ge(to.e(), from.e()),
                vec![
                    when(
                        and(
                            le(from.e(), int(0)),
                            ge(to.e(), add(int(i64::MAX), from.e())),
                        ),
                        vec![lua_error(text(
                            "bad argument #3 to 'move' (too many elements to move)",
                        ))],
                    ),
                    n.decl(add(sub(to.e(), from.e()), int(1))),
                    when(
                        gt(at_i.e(), add(sub(int(i64::MAX), n.e()), int(1))),
                        vec![lua_error(text(
                            "bad argument #4 to 'move' (destination wrap around)",
                        ))],
                    ),
                    // A metamethod's error ends the move.
                    if_(
                        or(
                            or(gt(at_i.e(), to.e()), le(at_i.e(), from.e())),
                            ne(target.e(), tb.e()),
                        ),
                        vec![
                            i.decl(int(0)),
                            while_(
                                and(lt(i.e(), n.e()), is_nil(pending())),
                                vec![
                                    expr(call(
                                        "zl_table_seti",
                                        vec![
                                            target.e(),
                                            add(at_i.e(), i.e()),
                                            call(
                                                "zl_table_geti",
                                                vec![tb.e(), add(from.e(), i.e())],
                                                any(),
                                            ),
                                        ],
                                        unit(),
                                    )),
                                    i.add_assign(int(1)),
                                ],
                            ),
                        ],
                        vec![
                            i.decl(sub(n.e(), int(1))),
                            while_(
                                and(ge(i.e(), int(0)), is_nil(pending())),
                                vec![
                                    expr(call(
                                        "zl_table_seti",
                                        vec![
                                            target.e(),
                                            add(at_i.e(), i.e()),
                                            call(
                                                "zl_table_geti",
                                                vec![tb.e(), add(from.e(), i.e())],
                                                any(),
                                            ),
                                        ],
                                        unit(),
                                    )),
                                    i.set(sub(i.e(), int(1))),
                                ],
                            ),
                        ],
                    ),
                ],
            ),
            ret(box_table(target.e())),
        ],
    ));
    // `table.sort(t, comp)`: a quicksort over the array part, ordering
    // by `comp` or `<`. The elements are compared in the order the
    // reference compares them, which a comparator sees and which decides
    // where equal elements end.
    let comp = kept("comp", any());
    let pivot = kept("pivot", any());
    let less = |a: Expr, b: Expr| {
        if_expr(
            is_nil(comp.e()),
            call("zl_lt", vec![a.clone(), b.clone()], boolean()),
            call(
                "zl_truthy",
                vec![call(
                    "zl_first",
                    vec![call("zl_call_2", vec![comp.e(), a, b], any())],
                    any(),
                )],
                boolean(),
            ),
        )
    };
    // `line` is the sort's own, for the error it raises after the
    // comparator has moved the line elsewhere.
    let line = local("line", i64());
    let unordered = || {
        vec![
            set_global(LINE, line.e()),
            lua_error(text("invalid order function for sorting")),
        ]
    };
    d.push(quicksort(Quicksort {
        name: "zl_sort_range",
        arr: &arr,
        elem: any(),
        pivot: &pivot,
        held: [
            "swap_ends",
            "swap_first",
            "swap_last",
            "swap_pivot",
            "swap_pair",
        ],
        less: &less,
        given: &[&comp, &line],
        raises: true,
        unordered: &unordered,
    }));
    // The same quicksort over a flat array, ordered by `<`.
    let mut flat_sorts = Vec::new();
    for f in Flat::ALL {
        let (name, array, pivot_name, held) = match f {
            Flat::Int => (
                "zl_sort_range_i",
                "flat_arr_i",
                "flat_pivot_i",
                ["ends_i", "first_i", "last_i", "pivot_i", "pair_i"],
            ),
            Flat::Float => (
                "zl_sort_range_f",
                "flat_arr_f",
                "flat_pivot_f",
                ["ends_f", "first_f", "last_f", "pivot_f", "pair_f"],
            ),
        };
        d.push(quicksort(Quicksort {
            name,
            arr: &borrowed(array, f.list_ty(t)),
            elem: f.elem(),
            pivot: &local(pivot_name, f.elem()),
            held,
            less: &lt,
            given: &[&line],
            raises: false,
            unordered: &unordered,
        }));
        let sorted = local(
            match f {
                Flat::Int => "sorted_i",
                Flat::Float => "sorted_f",
            },
            f.list_ty(t),
        );
        flat_sorts.push(when(
            f.is(tb.e()),
            vec![
                sorted.decl(f.list(tb.e(), t)),
                expr(call(
                    name,
                    vec![sorted.e(), int(0), sub(len(sorted.e()), int(1)), line.e()],
                    unit(),
                )),
                ret_void(),
            ],
        ));
    }
    // A comparator is looked at only when there is something to compare.
    let check_comparator = |count: Expr| {
        when(
            and(
                gt(count, int(1)),
                not(or(is_nil(comp.e()), is_func(comp.e()))),
            ),
            vec![lua_error(concat(vec![
                text("bad argument #2 to 'sort' (function expected, got "),
                arg_type_name(comp.e()),
                text(")"),
            ]))],
        )
    };
    d.push(define(
        "zl_table_sort",
        &[tb, &comp],
        unit(),
        vec![
            line.decl(read_global(LINE, i64())),
            when(
                eq(crate::library::meta_of(tb.e(), t), null(table.clone())),
                vec![
                    // A flat array under the default order sorts as it is.
                    when(is_nil(comp.e()), flat_sorts),
                    arr.decl(call("zl_arr_own", vec![tb.e()], t.anys())),
                    check_comparator(len(arr.e())),
                    expr(call(
                        "zl_sort_range",
                        vec![
                            arr.e(),
                            int(0),
                            sub(len(arr.e()), int(1)),
                            comp.e(),
                            line.e(),
                        ],
                        unit(),
                    )),
                    ret_void(),
                ],
            ),
            // With a metatable, `t[1..n]` are read and written back
            // through it, sorted in between.
            n.decl(call("zl_table_len", vec![tb.e()], i64())),
            when(
                ge(n.e(), int(i32::MAX as i64)),
                vec![lua_error(text("bad argument #1 to 'sort' (array too big)"))],
            ),
            check_comparator(n.e()),
            out.decl(list(vec![], anys.clone())),
            k.decl(int(1)),
            while_(
                le(k.e(), n.e()),
                vec![
                    push(out.e(), call("zl_table_geti", vec![tb.e(), k.e()], any())),
                    k.add_assign(int(1)),
                ],
            ),
            expr(call(
                "zl_sort_range",
                vec![out.e(), int(0), sub(n.e(), int(1)), comp.e(), line.e()],
                unit(),
            )),
            k.set(int(1)),
            while_(
                le(k.e(), n.e()),
                vec![
                    expr(call(
                        "zl_table_seti",
                        vec![tb.e(), k.e(), at(out.e(), sub(k.e(), int(1)))],
                        unit(),
                    )),
                    k.add_assign(int(1)),
                ],
            ),
            ret_void(),
        ],
    ));
    // `package.searchpath(name, path [, sep [, rep]])`: the file found,
    // or nil and the list of files tried.
    let sep = kept("sep", string());
    let repeated = kept("repeated", string());
    d.push(define(
        "zl_string_rep_of",
        &[s, n, &sep],
        string(),
        vec![
            repeated.decl(call("zl_string_rep", vec![s.e(), n.e(), sep.e()], string())),
            when(
                eq(repeated.e(), null(string())),
                vec![lua_error(text("resulting string too large"))],
            ),
            ret(repeated.e()),
        ],
    ));
}

/// What tells one sort of a range from another.
struct Quicksort<'a> {
    name: &'static str,
    arr: &'a Local,
    /// The elements' type.
    elem: Type,
    pivot: &'a Local,
    /// A variable for each exchange.
    held: [&'static str; 5],
    less: &'a dyn Fn(Expr, Expr) -> Expr,
    /// The parameters after the range, handed on as they are.
    given: &'a [&'a Local],
    /// Whether a comparison may raise, which ends the sort.
    raises: bool,
    /// What an order function that is not one raises.
    unordered: &'a dyn Fn() -> Vec<Stmt>,
}

/// A sort of `arr[lo..=hi]` by the reference's quicksort, comparison by
/// comparison.
fn quicksort(sort: Quicksort<'_>) -> Decl {
    let Quicksort {
        name,
        arr,
        elem,
        pivot,
        held,
        less,
        given,
        raises,
        unordered,
    } = sort;
    let [lo, hi, first, last, mid, i, j] =
        ["lo", "hi", "first", "last", "mid", "i", "j"].map(|name| local(name, i64()));
    let split = local("split", boolean());
    let at = |x: Expr| idx(arr.e(), x, elem.clone());
    let swap = |k: usize, a: Expr, b: Expr| {
        let held = kept(held[k], elem.clone());
        vec![
            held.decl(at(a.clone())),
            set_idx(arr.e(), a, at(b.clone())),
            set_idx(arr.e(), b, held.e()),
        ]
    };
    let failed = || when(not(is_nil(pending())), vec![ret_void()]);
    let checked = |mut stmts: Vec<Stmt>| {
        if raises {
            stmts.push(failed());
        }
        stmts
    };
    let sort_side = |from: Expr, to: Expr| {
        let mut args = vec![arr.e(), from, to];
        args.extend(given.iter().map(|g| g.e()));
        expr(call(name, args, unit()))
    };
    let before_last = || sub(last.e(), int(1));

    // The ends and the middle in order, the middle the pivot.
    let mut round = checked(vec![when(
        less(at(last.e()), at(first.e())),
        swap(0, first.e(), last.e()),
    )]);
    round.push(when(eq(sub(last.e(), first.e()), int(1)), vec![ret_void()]));
    round.push(mid.decl(div(add(first.e(), last.e()), int(2))));
    let mut mid_or_last = checked(Vec::new());
    mid_or_last.push(when(
        less(at(last.e()), at(mid.e())),
        swap(2, mid.e(), last.e()),
    ));
    round.extend(checked(vec![if_(
        less(at(mid.e()), at(first.e())),
        swap(1, mid.e(), first.e()),
        mid_or_last,
    )]));
    round.push(when(eq(sub(last.e(), first.e()), int(2)), vec![ret_void()]));
    // The pivot waits before the last element, which is no less than it.
    round.push(pivot.decl(at(mid.e())));
    round.push(set_idx(arr.e(), mid.e(), at(before_last())));
    round.push(set_idx(arr.e(), before_last(), pivot.e()));
    round.push(i.decl(first.e()));
    round.push(j.decl(before_last()));
    round.push(split.decl(bool(false)));
    // An order that never settles walks off the range: the comparator is
    // not one.
    let mut partition = vec![i.add_assign(int(1))];
    partition.extend(checked(vec![while_(
        less(at(i.e()), pivot.e()),
        vec![
            when(eq(i.e(), before_last()), unordered()),
            i.add_assign(int(1)),
        ],
    )]));
    partition.push(j.set(sub(j.e(), int(1))));
    partition.extend(checked(vec![while_(
        less(pivot.e(), at(j.e())),
        vec![
            when(lt(j.e(), i.e()), unordered()),
            j.set(sub(j.e(), int(1))),
        ],
    )]));
    let mut settled = swap(3, before_last(), i.e());
    settled.push(split.set(bool(true)));
    partition.push(if_(lt(j.e(), i.e()), settled, swap(4, i.e(), j.e())));
    round.push(while_(not(split.e()), partition));
    // The smaller side apart, the larger one next.
    round.push(if_(
        lt(sub(i.e(), first.e()), sub(last.e(), i.e())),
        vec![
            sort_side(first.e(), sub(i.e(), int(1))),
            first.set(add(i.e(), int(1))),
        ],
        vec![
            sort_side(add(i.e(), int(1)), last.e()),
            last.set(sub(i.e(), int(1))),
        ],
    ));
    // Either side may have raised that its order is none.
    round.push(failed());

    let mut params = vec![arr, &lo, &hi];
    params.extend(given);
    define(
        name,
        &params,
        unit(),
        vec![
            first.decl(lo.e()),
            last.decl(hi.e()),
            while_(lt(first.e(), last.e()), round),
            ret_void(),
        ],
    )
}
