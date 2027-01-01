//! Sort for Lua lowering.

use super::*;

impl<'m, 'a> Lowerer<'m, 'a> {
    /// The sort for `table.sort` over tables of shape `k` by the
    /// function `f`: the library's quicksort over the array part, the
    /// comparator called directly with the elements as their type.
    /// `lua$sort$<k>$<f>(arr, lo, hi, line, rec)`, `line` the sort's
    /// own for the error it raises, `rec` the comparator's record.
    pub(super) fn sort_helper(&mut self, k: ShapeId, f: FuncId, span: Span) -> String {
        let key = (k, f);
        if let Some(helper) = self.m.sorts.borrow().get(&key) {
            return helper.clone();
        }
        let helper = format!("lua${}sort${}${}", self.m.tag, k.0, f.0);
        let mut lowerer = Lowerer::new(self.m, CHUNK);
        lowerer.returns = Returns::Fixed(Vec::new());
        let anys = self.m.anys();
        let i64_t = prim(PrimitiveType::I64);
        let bool_t = prim(PrimitiveType::Bool);
        let unit = prim(PrimitiveType::Unit);
        let arr = || var(intern("arr"), anys.clone(), span);
        let lo = || var(intern("lo"), i64_t.clone(), span);
        let hi = || var(intern("hi"), i64_t.clone(), span);
        let line = || var(intern("line"), i64_t.clone(), span);
        let rec = || var(intern("rec"), Type::Any, span);
        let [first, last, mid, i, j] = ["first", "last", "mid", "i", "j"].map(intern);
        let pivot = intern("pivot");
        let split = intern("split");
        let int_v = |name: InternedString| var(name, i64_t.clone(), span);
        let (first_v, last_v, mid_v) = (|| int_v(first), || int_v(last), || int_v(mid));
        let (iv, jv) = (|| int_v(i), || int_v(j));
        let pivot_v = || var(pivot, Type::Any, span);
        let at = |x: Node| index(arr(), x, Type::Any, span);
        let record = Val {
            node: rec(),
            ty: Ty::Any,
        };
        // `less(a, b)`: the comparator's first result, as a truth.
        let less = |lowerer: &mut Lowerer<'m, 'a>, a: Node, b: Node| -> Node {
            let multi = lowerer.direct_call_vals(
                f,
                Some(record.clone()),
                Vec::new(),
                vec![
                    Val {
                        node: a,
                        ty: Ty::Any,
                    },
                    Val {
                        node: b,
                        ty: Ty::Any,
                    },
                ],
                None,
                &None,
                span,
            );
            let first = match multi {
                Multi::Fixed(vals) => vals
                    .into_iter()
                    .next()
                    .unwrap_or_else(|| lowerer.nil_val(span)),
                Multi::Dynamic(node) => Val {
                    node: call("zl_first", vec![node], Type::Any, span),
                    ty: Ty::Any,
                },
                Multi::None(node) => Val {
                    node: block_value(vec![expr_stmt(node)], nil(span), span),
                    ty: Ty::Nil,
                },
            };
            lowerer.truthy(first)
        };
        let step =
            |x: Node, by: i64| binary(BinaryOp::Add, x, int_lit(by, span), i64_t.clone(), span);
        let cmp = |op: BinaryOp, a: Node, b: Node| binary(op, a, b, bool_t.clone(), span);
        let gap = |to: Node, from: Node| binary(BinaryOp::Sub, to, from, i64_t.clone(), span);
        let swap = |name: &str, a: Node, b: Node| {
            let held = intern(name);
            vec![
                let_(held, Type::Any, at(a.clone()), span),
                assign(at(a), at(b.clone()), span),
                assign(at(b), var(held, Type::Any, span), span),
            ]
        };
        // An error in a comparison ends the sort.
        let failed = || {
            if_(
                binary(
                    BinaryOp::Ne,
                    Lowerer::pending(span),
                    nil(span),
                    bool_t.clone(),
                    span,
                ),
                vec![ret(None, span)],
                None,
                span,
            )
        };
        let unordered = || {
            vec![
                assign(
                    var(intern(library::LINE), i64_t.clone(), span),
                    line(),
                    span,
                ),
                expr_stmt(call(
                    "zb_fatal",
                    vec![
                        str_lit("error", span),
                        str_lit("invalid order function for sorting", span),
                    ],
                    unit.clone(),
                    span,
                )),
                ret(None, span),
            ]
        };
        let done_at = |size: i64| {
            if_(
                cmp(BinaryOp::Eq, gap(last_v(), first_v()), int_lit(size, span)),
                vec![ret(None, span)],
                None,
                span,
            )
        };
        let sort_side = |from: Node, to: Node| {
            expr_stmt(call(
                &helper,
                vec![arr(), from, to, line(), rec()],
                unit.clone(),
                span,
            ))
        };
        // The library's own sort, comparison by comparison.
        let ends_wrong = less(&mut lowerer, at(last_v()), at(first_v()));
        let mid_low = less(&mut lowerer, at(mid_v()), at(first_v()));
        let mid_high = less(&mut lowerer, at(last_v()), at(mid_v()));
        let less_i = less(&mut lowerer, at(iv()), pivot_v());
        let less_j = less(&mut lowerer, pivot_v(), at(jv()));
        let mut settle = swap("swap_pivot", step(last_v(), -1), iv());
        settle.push(assign(
            var(split, bool_t.clone(), span),
            bool_lit(true, span),
            span,
        ));
        let partition = vec![
            // An order that never settles walks off the range: the
            // comparator is not one.
            assign(iv(), step(iv(), 1), span),
            while_(
                less_i,
                vec![
                    if_(
                        cmp(BinaryOp::Eq, iv(), step(last_v(), -1)),
                        unordered(),
                        None,
                        span,
                    ),
                    assign(iv(), step(iv(), 1), span),
                ],
                span,
            ),
            failed(),
            assign(jv(), step(jv(), -1), span),
            while_(
                less_j,
                vec![
                    if_(cmp(BinaryOp::Lt, jv(), iv()), unordered(), None, span),
                    assign(jv(), step(jv(), -1), span),
                ],
                span,
            ),
            failed(),
            if_(
                cmp(BinaryOp::Lt, jv(), iv()),
                settle,
                Some(swap("swap_pair", iv(), jv())),
                span,
            ),
        ];
        let sides = vec![
            // The ends and the middle in order, the middle the pivot.
            if_(
                ends_wrong,
                swap("swap_ends", first_v(), last_v()),
                None,
                span,
            ),
            failed(),
            done_at(1),
            let_(
                mid,
                i64_t.clone(),
                binary(
                    BinaryOp::Div,
                    binary(BinaryOp::Add, first_v(), last_v(), i64_t.clone(), span),
                    int_lit(2, span),
                    i64_t.clone(),
                    span,
                ),
                span,
            ),
            if_(
                mid_low,
                swap("swap_first", mid_v(), first_v()),
                Some(vec![
                    failed(),
                    if_(mid_high, swap("swap_last", mid_v(), last_v()), None, span),
                ]),
                span,
            ),
            failed(),
            done_at(2),
            // The pivot waits before the last element, which is no
            // less than it.
            let_(pivot, Type::Any, at(mid_v()), span),
            assign(at(mid_v()), at(step(last_v(), -1)), span),
            assign(at(step(last_v(), -1)), pivot_v(), span),
            let_(i, i64_t.clone(), first_v(), span),
            let_(j, i64_t.clone(), step(last_v(), -1), span),
            let_(split, bool_t.clone(), bool_lit(false, span), span),
            while_(
                unary(
                    UnaryOp::Not,
                    var(split, bool_t.clone(), span),
                    bool_t.clone(),
                    span,
                ),
                partition,
                span,
            ),
            // The smaller side apart, the larger one next.
            if_(
                cmp(BinaryOp::Lt, gap(iv(), first_v()), gap(last_v(), iv())),
                vec![
                    sort_side(first_v(), step(iv(), -1)),
                    assign(first_v(), step(iv(), 1), span),
                ],
                Some(vec![
                    sort_side(step(iv(), 1), last_v()),
                    assign(last_v(), step(iv(), -1), span),
                ]),
                span,
            ),
            failed(),
        ];
        let body = vec![
            let_(first, i64_t.clone(), lo(), span),
            let_(last, i64_t.clone(), hi(), span),
            while_(cmp(BinaryOp::Lt, first_v(), last_v()), sides, span),
            ret(None, span),
        ];
        let params = vec![
            parameter(intern("arr"), anys, span),
            parameter(intern("lo"), i64_t.clone(), span),
            parameter(intern("hi"), i64_t.clone(), span),
            parameter(intern("line"), i64_t, span),
            parameter(intern("rec"), Type::Any, span),
        ];
        self.m.functions.borrow_mut().push(typed_function(
            &helper,
            params,
            prim(PrimitiveType::Unit),
            body,
            span,
        ));
        self.m.sorts.borrow_mut().insert(key, helper.clone());
        helper
    }
}
