//! Constructors for Lua lowering.

use super::*;

/// How many positional values a constructor gathers before it stores
/// them.
const FIELDS_PER_STORE: usize = 50;

/// The values of a constructor's fields, made ahead of the table.
struct FieldValues {
    /// The values without a key.
    items: Vec<Val>,
    /// The values the last field supplies beyond those, when how many is
    /// not known.
    tail: Option<Node>,
    keyed: Vec<Entry>,
}

/// A field with a key.
struct Entry {
    /// The key, when it is a constant string.
    literal: Option<String>,
    key: Val,
    value: Val,
    /// How many positional values are in the table ahead of the field's.
    stored: i64,
}

impl<'m, 'a> Lowerer<'m, 'a> {
    pub(super) fn table_constructor(
        &mut self,
        t: &ast::TableConstructor,
        span: Span,
    ) -> Result<Val> {
        self.table_constructor_with(t, None, span)
    }

    /// A constructor; with `meta`, the table is born with that
    /// metatable, which the caller has checked the constructor's shape
    /// has slots for.
    pub(super) fn table_constructor_with(
        &mut self,
        t: &ast::TableConstructor,
        meta: Option<&Expression>,
        span: Span,
    ) -> Result<Val> {
        let fields: Vec<&ast::Field> = t.fields().iter().collect();
        // A constructor of a slotted shape lays its table out itself.
        if let Some(k) = types::constructor_shape(self.m.inferred, t)
            && self.m.layout(k).is_some()
        {
            return self.shaped_constructor(k, &fields, meta, span);
        }
        debug_assert!(meta.is_none(), "a metatable at birth needs a slotted shape");
        let table_t = self.ir(Ty::Table);
        let positional: Vec<&Expression> = fields
            .iter()
            .filter_map(|f| match f {
                ast::Field::NoKey(e) => Some(e),
                _ => None,
            })
            .collect();
        if positional.len() == fields.len() {
            let arr = if positional.is_empty() {
                None
            } else {
                Some(self.packed_list(&positional, span)?)
            };
            return Ok(Val {
                node: self.table_over(arr, span),
                ty: Ty::Table,
            });
        }
        let name = self.temp();
        let table = var(name, table_t.clone(), span);
        // Without positional values each field is stored as it is made;
        // with some, every value is made in source order first.
        let mut pre = Vec::new();
        if positional.is_empty() {
            pre.push(let_(
                name,
                table_t.clone(),
                self.table_over(None, span),
                span,
            ));
            for f in fields {
                if let Some((k, v)) = self.keyed_field(f, &mut pre, span)? {
                    pre.push(self.raw_store(table.clone(), k, v, span));
                }
            }
        } else {
            let made = self.constructor_values(&fields, &mut pre, span)?;
            let (arr, count) = self.array_part(made.items, made.tail, &mut pre, span);
            pre.push(let_(
                name,
                table_t.clone(),
                self.table_over(arr, span),
                span,
            ));
            for entry in made.keyed {
                let store = self.entry_store(table.clone(), entry, &count, span);
                pre.extend(store);
            }
        }
        Ok(Val {
            node: block_value(pre, table, span),
            ty: Ty::Table,
        })
    }

    /// A plain table over the values of its array part, as
    /// [`Self::packed_list`] gives them; without any, over the shared
    /// empty one.
    fn table_over(&mut self, arr: Option<(Node, Option<Ty>)>, span: Span) -> Node {
        let table_t = self.ir(Ty::Table);
        let (make, args) = match arr {
            Some((arr, Some(Ty::Int))) => ("zl_table_with_flat", vec![arr]),
            Some((arr, Some(_))) => ("zl_table_with_flat_float", vec![arr]),
            Some((arr, None)) => ("zl_table_with_arr", vec![arr]),
            None => ("zl_table_new", vec![]),
        };
        call(make, args, table_t, span)
    }

    /// The key and value of a field that has a key, read as the store
    /// of it reads them: a local key once the value is made.
    fn keyed_field(
        &mut self,
        f: &ast::Field,
        pre: &mut Vec<St>,
        span: Span,
    ) -> Result<Option<(Val, Val)>> {
        Ok(match f {
            ast::Field::NameKey { key, value, .. } => {
                let v = self.expr(value)?;
                let k = Val {
                    node: str_lit(&ident(key), span),
                    ty: Ty::Str,
                };
                Some((k, v))
            }
            ast::Field::ExpressionKey { key, value, .. } => {
                let k = self.expr(key)?;
                let v = self.expr(value)?;
                if !self.may_run_code(value) {
                    return Ok(Some((k, v)));
                }
                if self.read_late(key) {
                    let v = self.hold(v, pre);
                    return Ok(Some((k, v)));
                }
                Some((self.capture(k, pre), v))
            }
            _ => None,
        })
    }

    /// Every value of a constructor made in source order, into `pre`.
    /// Only a last field without a key supplies all its values.
    fn constructor_values(
        &mut self,
        fields: &[&ast::Field],
        pre: &mut Vec<St>,
        span: Span,
    ) -> Result<FieldValues> {
        let mut made = FieldValues {
            items: Vec::new(),
            tail: None,
            keyed: Vec::new(),
        };
        for (i, f) in fields.iter().enumerate() {
            if let Some((k, v)) = self.keyed_field(f, pre, span)? {
                let value = self.capture(v, pre);
                let key = self.capture(k, pre);
                let literal = match f {
                    ast::Field::NameKey { key, .. } => Some(ident(key).into_owned()),
                    ast::Field::ExpressionKey { key, .. } => crate::scope::literal_string(key),
                    _ => None,
                };
                made.keyed.push(Entry {
                    literal,
                    key,
                    value,
                    stored: (made.items.len() / FIELDS_PER_STORE * FIELDS_PER_STORE) as i64,
                });
                continue;
            }
            let ast::Field::NoKey(e) = f else {
                return unsupported("this table field", span);
            };
            let multi = if i + 1 == fields.len() {
                self.expr_multi(e)?
            } else {
                Multi::Fixed(vec![self.expr(e)?])
            };
            match multi {
                Multi::Fixed(vals) => {
                    for v in vals {
                        let v = self.capture(v, pre);
                        made.items.push(v);
                    }
                }
                Multi::Dynamic(node) => {
                    let held = self.hold(Val { node, ty: Ty::Any }, pre);
                    made.tail = Some(held.node);
                }
                Multi::None(node) => pre.push(expr_stmt(node)),
            }
        }
        Ok(made)
    }

    /// The positional values as an array part, none without any, and
    /// how many there are.
    fn array_part(
        &mut self,
        items: Vec<Val>,
        tail: Option<Node>,
        pre: &mut Vec<St>,
        span: Span,
    ) -> (Option<(Node, Option<Ty>)>, Node) {
        let open = tail.is_some();
        let fixed = int_lit(items.len() as i64, span);
        if items.is_empty() && !open {
            return (None, fixed);
        }
        let (arr, kind) = self.pack(Vec::new(), items, tail, span);
        if !open {
            return (Some((arr, kind)), fixed);
        }
        let name = self.temp();
        pre.push(let_(name, self.m.anys(), arr, span));
        let arr = var(name, self.m.anys(), span);
        let count = self.hold(
            Val {
                node: list_len(arr.clone(), span),
                ty: Ty::Int,
            },
            pre,
        );
        (Some((arr, kind)), count.node)
    }

    /// The store of a field with a key, made once the `count` positional
    /// values are in place: nothing for a key one of them takes that the
    /// constructor stores after the field.
    fn entry_store(&mut self, table: Node, entry: Entry, count: &Node, span: Span) -> Option<St> {
        let Entry {
            key, value, stored, ..
        } = entry;
        let constant = |n: &Node| match &n.node {
            TypedExpression::Literal(TypedLiteral::Integer(n)) => Some(*n as i64),
            _ => None,
        };
        let bool_t = prim(PrimitiveType::Bool);
        let taken = match key.ty {
            _ if constant(count).is_some_and(|n| n <= stored) => None,
            Ty::Int => match (constant(&key.node), constant(count)) {
                (Some(k), _) if k <= stored => None,
                (Some(k), Some(n)) if k <= n => return None,
                (Some(_), Some(_)) => None,
                _ => Some(binary(
                    BinaryOp::And,
                    binary(
                        BinaryOp::Gt,
                        key.node.clone(),
                        int_lit(stored, span),
                        bool_t.clone(),
                        span,
                    ),
                    binary(
                        BinaryOp::Le,
                        key.node.clone(),
                        count.clone(),
                        bool_t.clone(),
                        span,
                    ),
                    bool_t,
                    span,
                )),
            },
            Ty::Nil | Ty::Bool | Ty::Str | Ty::Table | Ty::Shape(_) | Ty::Func(_) => None,
            _ => {
                let boxed = self.boxed(key.clone());
                Some(call(
                    "zl_key_between",
                    vec![boxed, int_lit(stored, span), count.clone()],
                    bool_t,
                    span,
                ))
            }
        };
        let store = self.raw_store(table, key, value, span);
        Some(match taken {
            Some(taken) => if_(taken, Vec::new(), Some(vec![store]), span),
            None => store,
        })
    }

    /// A constructor whose tables have shape `k`, laid out with its
    /// slots: the header, then each constant-key field in its slot,
    /// present when its value is not nil. Fields under other keys are
    /// stored afterwards, as into a plain table. `meta`, evaluated
    /// after the fields, is the metatable the table is born with.
    pub(super) fn shaped_constructor(
        &mut self,
        k: ShapeId,
        fields: &[&ast::Field],
        meta: Option<&Expression>,
        span: Span,
    ) -> Result<Val> {
        let table_t = self.ir(Ty::Table);
        let i64_t = prim(PrimitiveType::I64);
        let layout = self.m.layout(k).expect("a slotted shape");
        let shape_ty = self.m.shape_ty(layout);
        let gid = layout.gid;
        let slot_of = |name: &str| layout.slots.iter().find(|s| s.name == name).cloned();
        // The values, in source order, kept apart from the slots they
        // go in.
        let mut pre = Vec::new();
        let made = self.constructor_values(fields, &mut pre, span)?;
        let mut slot_values: Vec<(Slot, Val)> = Vec::new();
        let mut other: Vec<Entry> = Vec::new();
        for entry in made.keyed {
            match entry.literal.as_deref().and_then(slot_of) {
                Some(slot) => slot_values.push((slot, entry.value)),
                None => other.push(entry),
            }
        }
        let (arr, count) = self.array_part(made.items, made.tail, &mut pre, span);
        // A table the lowering has just made has no metatable to
        // protect: `setmetatable` of it with a class that holds neither
        // `__gc` nor `__mode` is the header's store; anything else goes
        // through the library, which checks it and tells the collector.
        let (meta, meta_checked) = match meta {
            Some(e) => {
                let m = self.expr(e)?;
                let m = self.hold(m, &mut pre);
                let inferred = self.m.inferred;
                match m.ty {
                    Ty::Shape(c)
                        if !inferred.class_may_hold(c, "__gc")
                            && !inferred.class_may_hold(c, "__mode") =>
                    {
                        (m.node, None)
                    }
                    _ => (null(table_t.clone(), span), Some(self.boxed(m))),
                }
            }
            None => (null(table_t.clone(), span), None),
        };
        // A key given twice: the last value stands, as in a plain table.
        let mut inits: Vec<TypedFieldInit> = Vec::new();
        let mut present: Node = int_lit(0, span);
        let mut filled: Vec<usize> = Vec::new();
        let layout = self.m.layout(k).expect("a slotted shape");
        for slot in &layout.slots {
            let value = slot_values
                .iter()
                .rev()
                .find(|(s, _)| s.bit == slot.bit)
                .map(|(_, v)| v.clone());
            if slot.kind == SlotKind::Number {
                let (bits, words) = self.number_slot_init(slot, value, &mut pre, span);
                present = binary(BinaryOp::BitOr, present, bits, i64_t.clone(), span);
                inits.extend(words);
                continue;
            }
            let stored = match value {
                Some(v) => {
                    filled.push(slot.bit);
                    let stored = self.coerce(v, slot.stored_ty());
                    let stored = self
                        .hold(
                            Val {
                                node: stored,
                                ty: slot.stored_ty(),
                            },
                            &mut pre,
                        )
                        .node;
                    let bit = match self.slot_nil(&stored, slot, span) {
                        Some(is_nil) => if_value(
                            is_nil,
                            int_lit(0, span),
                            int_lit(slot.mask(), span),
                            i64_t.clone(),
                            span,
                        ),
                        None => int_lit(slot.mask(), span),
                    };
                    present = binary(BinaryOp::BitOr, present, bit, i64_t.clone(), span);
                    stored
                }
                // An absent slot holds nothing: null for a table, never
                // a table made for it.
                None => match slot.kind {
                    SlotKind::Table => null(table_t.clone(), span),
                    _ => self.zero_of(slot.stored_ty(), span),
                },
            };
            match slot.kind {
                SlotKind::Scalar => {
                    let parts = NumberParts::of(&stored, span);
                    for (suffix, part) in [("t", parts.tag), ("i", parts.int), ("f", parts.float)] {
                        inits.push(TypedFieldInit {
                            name: intern_fmt(format_args!("s{}{suffix}", slot.bit)),
                            value: Box::new(part),
                        });
                    }
                }
                _ => inits.push(TypedFieldInit {
                    name: intern_fmt(format_args!("s{}", slot.bit)),
                    value: Box::new(stored),
                }),
            }
        }
        // The struct's initializers are plain reads: the presence word
        // and the array part are settled ahead of it.
        let present = self
            .hold(
                Val {
                    node: present,
                    ty: Ty::Int,
                },
                &mut pre,
            )
            .node;
        let arr = match arr {
            Some((arr, Some(Ty::Int))) => call("zl_arr_box_flat", vec![arr], Type::Any, span),
            Some((arr, Some(_))) => call("zl_arr_box_flat_float", vec![arr], Type::Any, span),
            Some((arr, None)) => call("zl_arr_box", vec![arr], Type::Any, span),
            // The shared empty one, made at state entry.
            None => var(intern(library::ARR_EMPTY), Type::Any, span),
        };
        let arr = self
            .hold(
                Val {
                    node: arr,
                    ty: Ty::Any,
                },
                &mut pre,
            )
            .node;
        let header = [
            ("arr", arr),
            ("hash", nil(span)),
            ("meta", meta),
            ("high", count.clone()),
            ("shape", int_lit(gid, span)),
            ("present", present),
        ];
        let mut all: Vec<TypedFieldInit> = header
            .into_iter()
            .map(|(name, value)| TypedFieldInit {
                name: intern(name),
                value: Box::new(value),
            })
            .collect();
        all.extend(inits);
        let object = node(
            TypedExpression::Struct(TypedStructLiteral {
                name: intern(&layout.name),
                fields: all,
            }),
            shape_ty,
            span,
        );
        // The table as every holder sees it.
        let table = as_shape(object, table_t.clone(), span);
        let _ = filled;
        if other.is_empty() && meta_checked.is_none() {
            return Ok(Val {
                node: block_value(pre, table, span),
                ty: Ty::Shape(k),
            });
        }
        let name = self.temp();
        pre.push(let_(name, table_t.clone(), table, span));
        for entry in other {
            let tb = var(name, table_t.clone(), span);
            let store = self.entry_store(tb, entry, &count, span);
            pre.extend(store);
        }
        if let Some(m) = meta_checked {
            let set = call(
                "zl_setmetatable",
                vec![var(name, table_t.clone(), span), m],
                table_t.clone(),
                span,
            );
            pre.push(self.guarded_stmt(set, &Described::NONE));
        }
        Ok(Val {
            node: block_value(pre, var(name, table_t, span), span),
            ty: Ty::Shape(k),
        })
    }

    /// `t[k] = v` without metamethods, on a table.
    pub(super) fn raw_store(&mut self, tb: Node, k: Val, v: Val, span: Span) -> St {
        let v = self.boxed(v);
        let unit = prim(PrimitiveType::Unit);
        let node = if let Some(kb) = self.constant_key(&k) {
            call("zl_rawset_key", vec![tb, kb, v], unit, span)
        } else {
            match k.ty {
                Ty::Int => call("zl_rawseti", vec![tb, k.node, v], unit, span),
                Ty::Str => call("zl_rawset_str", vec![tb, k.node, v], unit, span),
                _ => {
                    let k = self.boxed(k);
                    call("zl_rawset", vec![tb, k, v], unit, span)
                }
            }
        };
        self.guarded_stmt(node, &Described::NONE)
    }
}
