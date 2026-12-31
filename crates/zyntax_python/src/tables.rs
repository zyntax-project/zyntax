//! Dicts and sets as the lowering builds them: the functions a dict or
//! set of a shape is lowered to, how its keys, values and elements go
//! in and come out, and how a key of one kind probes a table of another.
//!
//! A shape's store is how it holds its keys and values (see
//! [`types::table_stored`]); shapes of one store share their storage, so
//! a dict read as one of them is the same dict read as another. The
//! library's own dict and set are the store of dynamic values; every
//! other store has its functions generated with the program, suffixed
//! `d<i>` or `s<i>`, and its own box tag. A frozenset is a set of its
//! store under a tag of its own.

use super::{
    Lowerer, Node, Stmt, Val, binary, call, cast, field_of, int_lit, int32_lit, list_fn,
    list_type_id, node, str_lit,
};
use crate::Result;
use crate::types::{self, Elem, Ty};
use ruff_python_ast as py;
use zyntax_builtins::lists::keyed_fn;
use zyntax_typed_ast::source::Span;
use zyntax_typed_ast::typed_ast::{TypedExpression, TypedLiteral, TypedStatement};
use zyntax_typed_ast::{BinaryOp, Type, TypedNode};

/// The suffix of the functions of the store of dict or set type `ty`,
/// empty for the library's own.
pub(crate) fn table_suffix(ty: Ty) -> String {
    match ty {
        Ty::Dict(k) => match types::dict_store(k) {
            None => String::new(),
            Some(i) => format!("d{i}"),
        },
        Ty::Set(k) => match types::set_store(k) {
            (_, Ty::Object) => String::new(),
            (i, _) => format!("s{i}"),
        },
        other => unreachable!("a dict or set type, not {other:?}"),
    }
}

/// Function `op` of dict type `ty`.
pub(crate) fn dict_fn(op: &str, ty: Ty) -> String {
    keyed_fn("dict", op, &table_suffix(ty))
}

/// Function `op` of set type `ty`.
pub(crate) fn set_fn(op: &str, ty: Ty) -> String {
    keyed_fn("set", op, &table_suffix(ty))
}

/// Function `op` of dict or set type `ty`.
pub(crate) fn table_fn(op: &str, ty: Ty) -> String {
    match ty {
        Ty::Dict(_) => dict_fn(op, ty),
        _ => set_fn(op, ty),
    }
}

/// Whether set type `ty` is a frozenset.
pub(crate) fn frozen(ty: Ty) -> bool {
    matches!(ty, Ty::Set(k) if types::set_shape(k).1)
}

/// Whether set type `ty` is a frozenset boxed under a tag of its own.
pub(crate) fn frozen_tagged(ty: Ty) -> bool {
    frozen(ty) && types::typed_tables()
}

/// The tag a dict or set of type `ty` is boxed under.
pub(crate) fn table_tag(ty: Ty) -> i64 {
    match ty {
        Ty::Dict(k) => match types::dict_store(k) {
            None => zyntax_builtins::DICT_TAG,
            Some(i) => zyntax_builtins::dicts::dict_shape_tag(i),
        },
        Ty::Set(k) => {
            let (i, stored) = types::set_store(k);
            if frozen_tagged(ty) {
                zyntax_builtins::dicts::frozen_set_shape_tag(i)
            } else if stored == Ty::Object {
                zyntax_builtins::SET_TAG
            } else {
                zyntax_builtins::dicts::set_shape_tag(i)
            }
        }
        other => unreachable!("a dict or set type, not {other:?}"),
    }
}

/// The tag of the sets of `ty`'s store, frozen or not.
pub(crate) fn table_tag_as(ty: Ty, frozen: bool) -> i64 {
    let Ty::Set(k) = ty else {
        unreachable!("a set type")
    };
    let (i, stored) = types::set_store(k);
    if frozen && types::typed_tables() {
        zyntax_builtins::dicts::frozen_set_shape_tag(i)
    } else if stored == Ty::Object {
        zyntax_builtins::SET_TAG
    } else {
        zyntax_builtins::dicts::set_shape_tag(i)
    }
}

/// How dict type `ty` stores its keys and its values.
pub(crate) fn dict_stored(ty: Ty) -> (Ty, Ty) {
    match ty {
        Ty::Dict(k) => match types::dict_store(k) {
            None => (Ty::Object, Ty::Object),
            Some(i) => types::dict_stores()[i as usize],
        },
        other => unreachable!("a dict type, not {other:?}"),
    }
}

/// How set type `ty` stores its elements.
pub(crate) fn set_stored(ty: Ty) -> Ty {
    match ty {
        Ty::Set(k) => types::set_store(k).1,
        other => unreachable!("a set type, not {other:?}"),
    }
}

/// How a table of type `ty` stores its keys.
pub(crate) fn key_stored(ty: Ty) -> Ty {
    match ty {
        Ty::Dict(_) => dict_stored(ty).0,
        _ => set_stored(ty),
    }
}

/// Whether two dict or set types share their storage, frozenness
/// aside.
pub(crate) fn same_store(a: Ty, b: Ty) -> bool {
    match (a, b) {
        (Ty::Dict(x), Ty::Dict(y)) => types::dict_store(x) == types::dict_store(y),
        (Ty::Set(x), Ty::Set(y)) => types::set_store(x) == types::set_store(y),
        _ => false,
    }
}

/// The IR type of a dict or set of type `ty`: the entry list of its
/// store.
pub(crate) fn table_ir(ty: Ty) -> Type {
    use zyntax_builtins::dicts;
    match ty {
        Ty::Dict(k) => match types::dict_store(k) {
            None => dicts::dict_type(list_type_id()),
            Some(i) => {
                let (key, value) = types::dict_stores()[i as usize];
                zyntax_builtins::list_of(
                    list_type_id(),
                    dicts::dict_entry_type(&field_of(key), &field_of(value)),
                )
            }
        },
        Ty::Set(k) => match types::set_store(k) {
            (_, Ty::Object) => dicts::set_type(list_type_id()),
            (_, stored) => {
                zyntax_builtins::list_of(list_type_id(), dicts::set_entry_type(&field_of(stored)))
            }
        },
        other => unreachable!("a dict or set type, not {other:?}"),
    }
}

/// A dict or set of type `ty` boxed by reference under its store's tag.
pub(crate) fn box_table_node(ty: Ty, value: Node, span: Span) -> Node {
    if frozen_tagged(ty) {
        return call(
            &set_fn("box_raw", ty),
            vec![value, int32_lit(table_tag(ty) as i32, span)],
            Ty::Object,
            span,
        );
    }
    call(&table_fn("box", ty), vec![value], Ty::Object, span)
}

/// How a slot of a table stored as `stored` holds its value: a list,
/// dict or set as the box of its kind, anything else as itself.
pub(crate) fn slot_ty(stored: Ty) -> Ty {
    match stored {
        Ty::List(_) | Ty::Dict(_) | Ty::Set(_) => Ty::Object,
        t => t,
    }
}

/// How a key of type `key` meets a table whose keys are stored as
/// `stored`, by the rule values of two kinds are equal by.
enum Probe {
    /// As the stored kind: the typed lookup.
    Typed(Node),
    /// Equal to no stored key; the key is still evaluated.
    Absent(Val),
    /// As a dynamic value: the lookup that applies the rule at run time.
    Any(Node),
}

/// A value the IR does not need, evaluated for what it does.
fn effect(v: Node, span: Span) -> Stmt {
    TypedNode::new(TypedStatement::Expression(Box::new(v)), Type::Unknown, span)
}

fn bool_lit(b: bool, span: Span) -> Node {
    node(
        TypedExpression::Literal(TypedLiteral::Bool(b)),
        Ty::Bool,
        span,
    )
}

fn not(v: Node, span: Span) -> Node {
    node(
        TypedExpression::Unary(zyntax_typed_ast::typed_ast::TypedUnary {
            op: zyntax_typed_ast::UnaryOp::Not,
            operand: Box::new(v),
        }),
        Ty::Bool,
        span,
    )
}

/// The name of a key type that cannot hash, if `ty` is one.
/// A set looked up in a set (`in`, `remove`, `discard`) is read as the
/// frozenset of its elements, so `lookup_in` leaves it alone.
fn unhashable_name(ty: Ty, lookup_in: Ty) -> Option<Unhashable> {
    let name = match ty {
        Ty::List(Elem::Array(_)) => "array.array",
        Ty::List(_) => "list",
        Ty::Dict(_) => "dict",
        Ty::Set(_) if !frozen(ty) && !matches!(lookup_in, Ty::Set(_)) => "set",
        // A tuple hashes by its items.
        Ty::Tuple(k) => {
            let inner = types::tuple_shape(k)
                .iter()
                .find_map(|&item| unhashable_name(item, Ty::None))?;
            return Some(Unhashable {
                key: "tuple",
                inner: inner.inner,
            });
        }
        _ => return None,
    };
    Some(Unhashable {
        key: name,
        inner: name,
    })
}

/// The type that keeps a value of type `ty` from hashing, if one does.
pub(crate) fn hashless(ty: Ty) -> Option<&'static str> {
    unhashable_name(ty, Ty::None).map(|name| name.inner)
}

/// Whether hashing a key of type `ty` never raises.
fn always_hashes(ty: Ty) -> bool {
    matches!(
        ty,
        Ty::Int | Ty::Float | Ty::Bool | Ty::Str | Ty::Bytes | Ty::None
    )
}

/// What the TypeError of a key that cannot hash names: the key's type,
/// and the type that has no hash.
#[derive(Clone, Copy)]
struct Unhashable {
    key: &'static str,
    inner: &'static str,
}

impl Lowerer<'_> {
    /// A dict or set boxed by reference under its store's tag.
    pub(crate) fn box_table(&mut self, v: Val, span: Span) -> Node {
        box_table_node(v.ty, v.node, span)
    }

    /// A dynamic value read as a dict or set of type `target`, checked
    /// to be one of its store (and, for a set, of its frozenness): the
    /// storage itself, never a copy.
    pub(crate) fn unbox_table(&mut self, v: Val, target: Ty, span: Span) -> Node {
        let checked = if frozen_tagged(target) {
            call(
                &set_fn("unbox_tagged", target),
                vec![v.node, int_lit(table_tag(target), span)],
                target,
                span,
            )
        } else {
            call(&table_fn("unbox", target), vec![v.node], target, span)
        };
        let checked = Val {
            node: checked,
            ty: target,
        };
        if self.guards {
            self.guard(checked, span).node
        } else {
            checked.node
        }
    }

    /// A box the lowering itself made of a dict or set of type `target`,
    /// read back unchecked.
    pub(crate) fn raw_table(&mut self, v: Node, target: Ty, span: Span) -> Node {
        call(&table_fn("raw", target), vec![v], target, span)
    }

    /// A dict or set of one type as one of another: the same storage
    /// when their stores agree (a set becoming a frozenset or the other
    /// way is a copy), else a copy converted value by value.
    pub(crate) fn convert_table(&mut self, v: Val, target: Ty, span: Span) -> Node {
        if v.ty == target {
            return v.node;
        }
        if same_store(v.ty, target) {
            if frozen(v.ty) == frozen(target) {
                return v.node;
            }
            return call(&set_fn("copy", target), vec![v.node], target, span);
        }
        let boxed = self.box_table(v, span);
        let converted = Val {
            node: call(&table_fn("from_dyn", target), vec![boxed], target, span),
            ty: target,
        };
        if self.guards {
            self.guard(converted, span).node
        } else {
            converted.node
        }
    }

    /// A value going into a slot of a table stored as `stored`: a list,
    /// dict or set as the box of its kind, by reference; a box already,
    /// checked to be one.
    pub(crate) fn table_in(&mut self, v: Val, stored: Ty) -> Node {
        let span = v.node.span;
        match stored {
            Ty::List(_) | Ty::Dict(_) | Ty::Set(_) if v.ty == Ty::Object => {
                let checked = match stored {
                    Ty::List(e) => call(&list_fn("as_box", e), vec![v.node], Ty::Object, span),
                    _ => call(
                        &table_fn("as_box_tagged", stored),
                        vec![v.node, int_lit(table_tag(stored), span)],
                        Ty::Object,
                        span,
                    ),
                };
                let checked = Val {
                    node: checked,
                    ty: Ty::Object,
                };
                if self.guards {
                    self.guard(checked, span).node
                } else {
                    checked.node
                }
            }
            Ty::List(_) | Ty::Dict(_) | Ty::Set(_) => {
                let typed = Val {
                    node: self.coerce(v, stored),
                    ty: stored,
                };
                self.coerce(typed, Ty::Object)
            }
            _ => self.coerce(v, stored),
        }
    }

    /// A value read out of a slot of a table stored as `stored`, as `ty`;
    /// a call that can raise is checked before its value is read.
    pub(crate) fn table_out(&mut self, v: Node, stored: Ty, ty: Ty, span: Span) -> Node {
        let v = match stored {
            Ty::List(_) | Ty::Dict(_) | Ty::Set(_) => {
                let boxed = self.checked(Val {
                    node: v,
                    ty: Ty::Object,
                });
                Val {
                    node: self.trusted(boxed, stored),
                    ty: stored,
                }
            }
            _ => Val {
                node: v,
                ty: stored,
            },
        };
        if v.ty == ty {
            return v.node;
        }
        self.read_as(v, ty, span)
    }

    /// The TypeError a table raises for a key whose type cannot hash,
    /// after its operands run.
    fn raise_unhashable(
        &mut self,
        name: Unhashable,
        table: Ty,
        operands: Vec<Node>,
        ty: Ty,
        span: Span,
    ) -> Node {
        let role = if matches!(table, Ty::Dict(_)) {
            "dict key"
        } else {
            "set element"
        };
        let Unhashable { key, inner } = name;
        let message = format!("cannot use '{key}' as a {role} (unhashable type: '{inner}')");
        self.raised_value(operands, "TypeError", &message, ty, span)
    }

    /// `key` as a lookup in the set `table` reads it: a set stands for
    /// the frozenset of its elements.
    fn set_lookup_key(&mut self, table: Ty, key: Val, span: Span) -> Val {
        if !matches!(table, Ty::Set(_))
            || !matches!(key.ty, Ty::Set(_))
            || frozen(key.ty)
            || !types::typed_tables()
        {
            return key;
        }
        let tag = int32_lit(table_tag_as(key.ty, true) as i32, span);
        Val {
            node: call(
                &set_fn("box_raw", key.ty),
                vec![key.node, tag],
                Ty::Object,
                span,
            ),
            ty: Ty::Object,
        }
    }

    /// How `key` probes a typed table of type `table` (not the library's
    /// own, which [`Self::dict_key_of`] probes). A key of the stored kind
    /// is typed; a bool is the int it stands for; a string, None or an
    /// instance is never a number or a tuple, nor a number or a tuple a
    /// string; anything else is boxed and meets the stored keys by the
    /// rule the runtime applies.
    fn probe(&mut self, table: Ty, key: Val, span: Span) -> Probe {
        let stored = key_stored(table);
        let never_number = |t: Ty| matches!(t, Ty::Str | Ty::None | Ty::Class(_) | Ty::Bytes);
        match (stored, key.ty) {
            (s, k) if s == k => Probe::Typed(self.table_in(key, stored)),
            (Ty::Int, Ty::Bool) => Probe::Typed(cast(key.node, Ty::Int, span)),
            (Ty::Float, Ty::Bool) => {
                Probe::Typed(cast(cast(key.node, Ty::Int, span), Ty::Float, span))
            }
            (Ty::Int | Ty::Float | Ty::Tuple(_), k) if never_number(k) => Probe::Absent(key),
            (Ty::Str, Ty::Int | Ty::Float | Ty::Bool | Ty::None | Ty::Tuple(_) | Ty::Class(_)) => {
                Probe::Absent(key)
            }
            _ => Probe::Any(self.coerce(key, Ty::Object)),
        }
    }

    /// `d[k]` read as `ty`.
    pub(crate) fn dict_get(&mut self, d: Val, key: Val, ty: Ty, span: Span) -> Val {
        if let Some(name) = unhashable_name(key.ty, Ty::None) {
            let node = self.raise_unhashable(name, d.ty, vec![d.node, key.node], ty, span);
            return Val { node, ty };
        }
        let (_, sv) = dict_stored(d.ty);
        if sv == Ty::Object && key_stored(d.ty) == Ty::Object {
            let (k, by) = self.dict_key_of(key);
            let value = Val {
                node: call(
                    &format!("zb_dict_get{by}"),
                    vec![d.node, k],
                    Ty::Object,
                    span,
                ),
                ty: Ty::Object,
            };
            return Val {
                node: self.read_as(value, ty, span),
                ty,
            };
        }
        let slot = slot_ty(sv);
        let got = match self.probe(d.ty, key, span) {
            Probe::Typed(k) => call(&dict_fn("get", d.ty), vec![d.node, k], slot, span),
            Probe::Absent(k) => {
                let k = self.coerce(k, Ty::Object);
                call(&dict_fn("get_any", d.ty), vec![d.node, k], slot, span)
            }
            Probe::Any(k) => call(&dict_fn("get_any", d.ty), vec![d.node, k], slot, span),
        };
        Val {
            node: self.table_out(got, sv, ty, span),
            ty,
        }
    }

    /// `d[k] = v`.
    pub(crate) fn dict_set(&mut self, d: Val, key: Val, value: Val, span: Span) -> Node {
        if let Some(name) = unhashable_name(key.ty, Ty::None) {
            let operands = vec![d.node, key.node, value.node];
            return self.raise_unhashable(name, d.ty, operands, Ty::None, span);
        }
        let (sk, sv) = dict_stored(d.ty);
        if sk == Ty::Object && sv == Ty::Object {
            let (k, by) = self.dict_key_of(key);
            let v = self.coerce(value, Ty::Object);
            return call(
                &format!("zb_dict_set{by}"),
                vec![d.node, k, v],
                Ty::None,
                span,
            );
        }
        let k = self.table_in(key, sk);
        let v = self.table_in(value, sv);
        call(&dict_fn("set", d.ty), vec![d.node, k, v], Ty::None, span)
    }

    /// `del d[k]`.
    pub(crate) fn dict_del(&mut self, d: Val, key: Val, span: Span) -> Node {
        if let Some(name) = unhashable_name(key.ty, Ty::None) {
            return self.raise_unhashable(name, d.ty, vec![d.node, key.node], Ty::None, span);
        }
        if dict_stored(d.ty) == (Ty::Object, Ty::Object) {
            let k = self.coerce(key, Ty::Object);
            return call("zb_dict_del", vec![d.node, k], Ty::None, span);
        }
        match self.probe(d.ty, key, span) {
            Probe::Typed(k) => call(&dict_fn("del", d.ty), vec![d.node, k], Ty::None, span),
            Probe::Absent(k) => {
                let k = self.coerce(k, Ty::Object);
                call(&dict_fn("del_any", d.ty), vec![d.node, k], Ty::None, span)
            }
            Probe::Any(k) => call(&dict_fn("del_any", d.ty), vec![d.node, k], Ty::None, span),
        }
    }

    /// `k in t` for a dict or set `t`.
    pub(crate) fn table_contains(&mut self, table: Val, key: Val, span: Span) -> Node {
        if let Some(name) = unhashable_name(key.ty, table.ty) {
            let operands = vec![key.node, table.node];
            return self.raise_unhashable(name, table.ty, operands, Ty::Bool, span);
        }
        let key = self.set_lookup_key(table.ty, key, span);
        if key_stored(table.ty) == Ty::Object {
            return match table.ty {
                Ty::Dict(_) => {
                    let (k, by) = self.dict_key_of(key);
                    call(
                        &format!("zb_dict_contains{by}"),
                        vec![table.node, k],
                        Ty::Bool,
                        span,
                    )
                }
                // A tuple of known shape probes by its fields, no box.
                _ => match key.ty {
                    Ty::Tuple(k) => call(
                        &format!("zb_set_contains_{}", types::tuple_suffix(k)),
                        vec![table.node, key.node],
                        Ty::Bool,
                        span,
                    ),
                    _ => {
                        let item = self.coerce(key, Ty::Object);
                        call("zb_set_contains", vec![table.node, item], Ty::Bool, span)
                    }
                },
            };
        }
        let ty = table.ty;
        match self.probe(ty, key, span) {
            Probe::Typed(k) => call(
                &table_fn("contains", ty),
                vec![table.node, k],
                Ty::Bool,
                span,
            ),
            Probe::Absent(k) => {
                let pre = vec![effect(table.node, span), effect(k.node, span)];
                Self::block_value(pre, bool_lit(false, span), Ty::Bool, span)
            }
            Probe::Any(k) => call(
                &table_fn("contains_any", ty),
                vec![table.node, k],
                Ty::Bool,
                span,
            ),
        }
    }

    /// `d.get(k)` and `d.get(k, default)`, read as `ty`: the value as
    /// it is stored when the default is of its kind, else boxed.
    pub(crate) fn dict_get_default(
        &mut self,
        d: Val,
        key: Val,
        default: Val,
        ty: Ty,
        span: Span,
    ) -> Val {
        if let Some(name) = unhashable_name(key.ty, Ty::None) {
            let operands = vec![d.node, key.node, default.node];
            let node = self.raise_unhashable(name, d.ty, operands, ty, span);
            return Val { node, ty };
        }
        let (sk, sv) = dict_stored(d.ty);
        if sk == Ty::Object && sv == Ty::Object {
            let (k, by) = self.dict_key_of(key);
            let default = self.coerce(default, Ty::Object);
            let got = call(
                &format!("zb_dict_get_default{by}"),
                vec![d.node, k, default],
                Ty::Object,
                span,
            );
            return Val {
                node: self.read_as(
                    Val {
                        node: got,
                        ty: Ty::Object,
                    },
                    ty,
                    span,
                ),
                ty,
            };
        }
        let typed_default = default.ty == sv && slot_ty(sv) == sv && sv != Ty::Object;
        let got = match self.probe(d.ty, key, span) {
            Probe::Typed(k) if typed_default => Val {
                node: call(
                    &dict_fn("get_default", d.ty),
                    vec![d.node, k, default.node],
                    sv,
                    span,
                ),
                ty: sv,
            },
            Probe::Typed(k) => {
                let default = self.coerce(default, Ty::Object);
                Val {
                    node: call(
                        &dict_fn("get_boxed", d.ty),
                        vec![d.node, k, default],
                        Ty::Object,
                        span,
                    ),
                    ty: Ty::Object,
                }
            }
            Probe::Absent(k) => {
                let pre = vec![effect(d.node, span), effect(k.node, span)];
                Val {
                    node: Self::block_value(pre, default.node, default.ty, span),
                    ty: default.ty,
                }
            }
            Probe::Any(k) => {
                let default = self.coerce(default, Ty::Object);
                Val {
                    node: call(
                        &dict_fn("get_default_any", d.ty),
                        vec![d.node, k, default],
                        Ty::Object,
                        span,
                    ),
                    ty: Ty::Object,
                }
            }
        };
        Val {
            node: self.read_as(got, ty, span),
            ty,
        }
    }

    /// `d.pop(k)` and `d.pop(k, default)`, read as `ty`.
    pub(crate) fn dict_pop(
        &mut self,
        d: Val,
        key: Val,
        default: Option<Val>,
        ty: Ty,
        span: Span,
    ) -> Val {
        if let Some(name) = unhashable_name(key.ty, Ty::None) {
            let mut operands = vec![d.node, key.node];
            operands.extend(default.map(|v| v.node));
            let node = self.raise_unhashable(name, d.ty, operands, ty, span);
            return Val { node, ty };
        }
        let (sk, sv) = dict_stored(d.ty);
        if sk == Ty::Object && sv == Ty::Object {
            let k = self.coerce(key, Ty::Object);
            let got = match default {
                None => call("zb_dict_pop", vec![d.node, k], Ty::Object, span),
                Some(default) => {
                    let default = self.coerce(default, Ty::Object);
                    call(
                        "zb_dict_pop_default",
                        vec![d.node, k, default],
                        Ty::Object,
                        span,
                    )
                }
            };
            return Val {
                node: self.read_as(
                    Val {
                        node: got,
                        ty: Ty::Object,
                    },
                    ty,
                    span,
                ),
                ty,
            };
        }
        // A key of another kind is found by the runtime's rule, and
        // removed through the same lookup: the value first, then the
        // entry.
        let key = match self.probe(d.ty, key, span) {
            Probe::Typed(k) => Ok(k),
            Probe::Absent(k) => Err(self.coerce(k, Ty::Object)),
            Probe::Any(k) => Err(k),
        };
        let got = match (key, default) {
            (Ok(k), None) => {
                let got = call(&dict_fn("pop", d.ty), vec![d.node, k], slot_ty(sv), span);
                return Val {
                    node: self.table_out(got, sv, ty, span),
                    ty,
                };
            }
            (Ok(k), Some(default)) if default.ty == sv && slot_ty(sv) == sv && sv != Ty::Object => {
                Val {
                    node: call(
                        &dict_fn("pop_default", d.ty),
                        vec![d.node, k, default.node],
                        sv,
                        span,
                    ),
                    ty: sv,
                }
            }
            (Ok(k), Some(default)) => {
                let default = self.coerce(default, Ty::Object);
                Val {
                    node: call(
                        &dict_fn("pop_boxed", d.ty),
                        vec![d.node, k, default],
                        Ty::Object,
                        span,
                    ),
                    ty: Ty::Object,
                }
            }
            // A key of another kind is found by the rule the runtime
            // applies.
            (Err(k), None) => Val {
                node: call(&dict_fn("pop_any", d.ty), vec![d.node, k], Ty::Object, span),
                ty: Ty::Object,
            },
            (Err(k), Some(default)) => {
                let default = self.coerce(default, Ty::Object);
                Val {
                    node: call(
                        &dict_fn("pop_default_any", d.ty),
                        vec![d.node, k, default],
                        Ty::Object,
                        span,
                    ),
                    ty: Ty::Object,
                }
            }
        };
        Val {
            node: self.read_as(got, ty, span),
            ty,
        }
    }

    /// `d.setdefault(k, v)`, read as `ty`.
    pub(crate) fn dict_setdefault(
        &mut self,
        d: Val,
        key: Val,
        value: Val,
        ty: Ty,
        span: Span,
    ) -> Val {
        if let Some(name) = unhashable_name(key.ty, Ty::None) {
            let operands = vec![d.node, key.node, value.node];
            let node = self.raise_unhashable(name, d.ty, operands, ty, span);
            return Val { node, ty };
        }
        let (sk, sv) = dict_stored(d.ty);
        let k = self.table_in(key, sk);
        let v = self.table_in(value, sv);
        let got = call(
            &dict_fn("setdefault", d.ty),
            vec![d.node, k, v],
            slot_ty(sv),
            span,
        );
        Val {
            node: self.table_out(got, sv, ty, span),
            ty,
        }
    }

    /// The number of entries of a dict or set.
    pub(crate) fn table_len(&mut self, v: Val, span: Span) -> Node {
        call(&table_fn("len", v.ty), vec![v.node], Ty::Int, span)
    }

    /// A dict or set as `repr` prints it; a frozenset as
    /// `frozenset({..})`.
    pub(crate) fn table_repr(&mut self, v: Val, span: Span) -> Node {
        if !frozen(v.ty) {
            return call(&table_fn("repr", v.ty), vec![v.node], Ty::Str, span);
        }
        let mut pre = Vec::new();
        let held = self.hold(v, &mut pre, span);
        let empty = binary(
            BinaryOp::Eq,
            self.table_len(held.clone(), span),
            int_lit(0, span),
            Ty::Bool,
            span,
        );
        let text = call(&set_fn("repr", held.ty), vec![held.node], Ty::Str, span);
        let wrapped = binary(
            BinaryOp::Add,
            binary(
                BinaryOp::Add,
                str_lit("frozenset(", span),
                text,
                Ty::Str,
                span,
            ),
            str_lit(")", span),
            Ty::Str,
            span,
        );
        let picked = node(
            TypedExpression::If(zyntax_typed_ast::typed_ast::TypedIfExpr {
                condition: Box::new(empty),
                then_branch: Box::new(str_lit("frozenset()", span)),
                else_branch: Box::new(wrapped),
            }),
            Ty::Str,
            span,
        );
        Self::block_value(pre, picked, Ty::Str, span)
    }

    /// The keys of a dict or the elements of a set as a list, of the
    /// kind the store lists them as: numbers and strings unboxed,
    /// anything else as dynamic values.
    pub(crate) fn table_items(&mut self, v: Val, span: Span) -> Val {
        let listed = match key_stored(v.ty) {
            t @ (Ty::Int | Ty::Float | Ty::Str) => Ty::List(Elem::of(t)),
            _ => Ty::List(Elem::Object),
        };
        let op = match v.ty {
            Ty::Dict(_) => "keys",
            _ => "items",
        };
        Val {
            node: call(&table_fn(op, v.ty), vec![v.node], listed, span),
            ty: listed,
        }
    }

    /// The values of a dict as a list, as [`Self::table_items`] lists.
    pub(crate) fn dict_values(&mut self, v: Val, span: Span) -> Val {
        let listed = match dict_stored(v.ty).1 {
            t @ (Ty::Int | Ty::Float | Ty::Str) => Ty::List(Elem::of(t)),
            _ => Ty::List(Elem::Object),
        };
        Val {
            node: call(&dict_fn("values", v.ty), vec![v.node], listed, span),
            ty: listed,
        }
    }

    /// Element `i` of a set by position, as `iter_len` left it, of the
    /// kind [`Self::table_items`] lists it as.
    pub(crate) fn set_iter_at(&mut self, s: Val, i: Node, span: Span) -> Val {
        let at = match set_stored(s.ty) {
            t @ (Ty::Int | Ty::Float | Ty::Str) => t,
            _ => Ty::Object,
        };
        Val {
            node: call(&set_fn("iter_at", s.ty), vec![s.node, i], at, span),
            ty: at,
        }
    }

    /// `s.remove(x)` (`remove`) or `s.discard(x)`: a value of a kind no
    /// element is equal to is a missing value.
    pub(crate) fn set_discard(&mut self, s: Val, item: Val, remove: bool, span: Span) -> Node {
        if let Some(name) = unhashable_name(item.ty, s.ty) {
            return self.raise_unhashable(name, s.ty, vec![s.node, item.node], Ty::None, span);
        }
        let item = self.set_lookup_key(s.ty, item, span);
        let op = if remove { "remove" } else { "discard" };
        if set_stored(s.ty) == Ty::Object {
            let item = self.coerce(item, Ty::Object);
            return call(&set_fn(op, s.ty), vec![s.node, item], Ty::None, span);
        }
        let ty = s.ty;
        match self.probe(ty, item, span) {
            Probe::Typed(k) => call(&set_fn(op, ty), vec![s.node, k], Ty::None, span),
            Probe::Absent(k) if !remove => {
                let pre = vec![effect(s.node, span), effect(k.node, span)];
                let none = node(TypedExpression::Literal(TypedLiteral::Null), Ty::None, span);
                Self::block_value(pre, none, Ty::None, span)
            }
            Probe::Absent(k) => {
                let k = self.coerce(k, Ty::Object);
                call(&set_fn("remove_any", ty), vec![s.node, k], Ty::None, span)
            }
            Probe::Any(k) => call(
                &set_fn(&format!("{op}_any"), ty),
                vec![s.node, k],
                Ty::None,
                span,
            ),
        }
    }

    /// An empty dict or set of type `ty`.
    pub(crate) fn new_table(&mut self, ty: Ty, span: Span) -> Node {
        call(&table_fn("new", ty), vec![], ty, span)
    }

    /// `s.add(x)` into a set of type `s.ty`.
    pub(crate) fn set_add(&mut self, s: Val, item: Val, span: Span) -> Node {
        if let Some(name) = unhashable_name(item.ty, Ty::None) {
            return self.raise_unhashable(name, s.ty, vec![s.node, item.node], Ty::None, span);
        }
        let stored = set_stored(s.ty);
        let item = self.table_in(item, stored);
        call(&set_fn("add", s.ty), vec![s.node, item], Ty::None, span)
    }

    /// A dict literal of type `ty`. Keys that are distinct string
    /// literals, or distinct int literals, need no search for an earlier
    /// equal key: the literal lays out the dict's entries itself, each
    /// hash left zero for the index to fill if the dict takes one. Any
    /// other literal stores its pairs in order, later ones winning.
    pub(crate) fn dict_display(&mut self, d: &py::ExprDict, ty: Ty, span: Span) -> Result<Val> {
        let (sk, sv) = dict_stored(ty);
        let mut items = Vec::with_capacity(d.items.len());
        for item in &d.items {
            let Some(key) = &item.key else {
                return super::unsupported("`**` in a dict literal", d);
            };
            items.push((key, &item.value));
        }
        if distinct_literal_keys(d) && (sk == Ty::Object || distinct_kind_fits(d, sk)) {
            let entry_ty = zyntax_builtins::dicts::dict_entry_type(&field_of(sk), &field_of(sv));
            let mut entries = Vec::with_capacity(items.len());
            for (key, value) in items {
                let k = self.expr(key)?;
                let k = self.table_in(k, sk);
                let v = self.expr(value)?;
                let v = self.table_in(v, sv);
                entries.push(TypedNode::new(
                    TypedExpression::Tuple(vec![int_lit(0, span), k, v]),
                    entry_ty.clone(),
                    span,
                ));
            }
            let storage = TypedNode::new(TypedExpression::Array(entries), table_ir(ty), span);
            return Ok(Val {
                node: call(&dict_fn("from_distinct", ty), vec![storage], ty, span),
                ty,
            });
        }
        if sk == Ty::Object && sv == Ty::Object {
            let mut flat = Vec::with_capacity(items.len() * 2);
            let mut hashes = true;
            for (key, value) in items {
                let key = self.expr(key)?;
                hashes &= always_hashes(key.ty);
                flat.push(key);
                flat.push(self.expr(value)?);
            }
            let pairs = self.list_of(flat, Elem::Object, span);
            let made = Val {
                node: call("zb_dict_from_pairs", vec![pairs], ty, span),
                ty,
            };
            return Ok(if hashes || !self.guards {
                made
            } else {
                self.guard(made, span)
            });
        }
        // Each pair stored as it is evaluated, as Python does.
        let outer = std::mem::take(&mut self.hoisted);
        let mut pre = Vec::new();
        let new = self.new_table(ty, span);
        let held = self.hold(Val { node: new, ty }, &mut pre, span);
        let mut hashes = true;
        for (key, value) in items {
            let k = self.expr(key)?;
            hashes &= always_hashes(k.ty);
            let v = self.expr(value)?;
            pre.append(&mut self.hoisted);
            let store = self.dict_set(held.clone(), k, v, span);
            pre.append(&mut self.hoisted);
            pre.push(effect(store, span));
        }
        self.hoisted = outer;
        let made = Val {
            node: Self::block_value(pre, held.node, ty, span),
            ty,
        };
        Ok(if hashes || !self.guards {
            made
        } else {
            self.guard(made, span)
        })
    }

    /// A set literal of type `ty`, its elements added in order.
    pub(crate) fn set_display(&mut self, s: &py::ExprSet, ty: Ty, span: Span) -> Result<Val> {
        if set_stored(ty) == Ty::Object && !frozen(ty) {
            let mut items = Vec::with_capacity(s.elts.len());
            for e in &s.elts {
                items.push(self.expr(e)?);
            }
            let hashes = items.iter().all(|v| always_hashes(v.ty));
            let elements = self.list_of(items, Elem::Object, span);
            let made = Val {
                node: call("zb_set_from", vec![elements], ty, span),
                ty,
            };
            return Ok(if hashes || !self.guards {
                made
            } else {
                self.guard(made, span)
            });
        }
        let outer = std::mem::take(&mut self.hoisted);
        let mut pre = Vec::new();
        let new = self.new_table(ty, span);
        let held = self.hold(Val { node: new, ty }, &mut pre, span);
        let mut hashes = true;
        for e in &s.elts {
            let v = self.expr(e)?;
            pre.append(&mut self.hoisted);
            hashes &= always_hashes(v.ty);
            let add = self.set_add(held.clone(), v, span);
            pre.append(&mut self.hoisted);
            pre.push(effect(add, span));
        }
        self.hoisted = outer;
        let made = Val {
            node: Self::block_value(pre, held.node, ty, span),
            ty,
        };
        Ok(if hashes || !self.guards {
            made
        } else {
            self.guard(made, span)
        })
    }

    /// A new set of type `ty` holding what iterating `v` yields: a copy
    /// of a set, the elements of a list of the stored kind at once, and
    /// anything else through its items.
    pub(crate) fn set_from(&mut self, v: Val, ty: Ty, span: Span) -> Node {
        let stored = set_stored(ty);
        match v.ty {
            Ty::Set(_) if same_store(v.ty, ty) => call(&set_fn("copy", ty), vec![v.node], ty, span),
            Ty::Set(_) | Ty::Dict(_) if stored != Ty::Object => self.convert_items(v, ty, span),
            _ => {
                let listed = matches!(stored, Ty::Int | Ty::Float | Ty::Str | Ty::Object);
                let items = match v.ty {
                    Ty::List(e) if listed && e.ty() == stored && e.code().is_none() => v,
                    Ty::List(_)
                    | Ty::Tuple(_)
                    | Ty::Set(_)
                    | Ty::Dict(_)
                    | Ty::Str
                    | Ty::Gen(_) => Val {
                        node: self.iterable(v, span),
                        ty: Ty::List(Elem::Object),
                    },
                    _ => {
                        let o = self.coerce(v, Ty::Object);
                        self.checked(Val {
                            node: call("zb_any_iter", vec![o], Ty::List(Elem::Object), span),
                            ty: Ty::List(Elem::Object),
                        })
                    }
                };
                match stored {
                    Ty::Object => call("zb_set_from", vec![items.node], ty, span),
                    Ty::Int | Ty::Float | Ty::Str => {
                        let typed = Ty::List(Elem::of(stored));
                        let items = self.coerce(items, typed);
                        call(&set_fn("from_list", ty), vec![items], ty, span)
                    }
                    _ => {
                        let library = types::dynamic_set(false);
                        let set = Val {
                            node: call("zb_set_from", vec![items.node], library, span),
                            ty: library,
                        };
                        self.convert_items(set, ty, span)
                    }
                }
            }
        }
    }

    /// A new dict or set of type `ty` from the entries of another of
    /// any store, each converted.
    fn convert_items(&mut self, v: Val, ty: Ty, span: Span) -> Node {
        let boxed = self.coerce(v, Ty::Object);
        let converted = Val {
            node: call(&table_fn("from_dyn", ty), vec![boxed], ty, span),
            ty,
        };
        if self.guards {
            self.guard(converted, span).node
        } else {
            converted.node
        }
    }

    /// `a op b` for two sets, as the set type `ty` inference gave the
    /// result: each operand in the result's store, converted when its
    /// own is another.
    pub(crate) fn set_arith(&mut self, op: &str, a: Val, b: Val, ty: Ty, span: Span) -> Node {
        let a = if same_store(a.ty, ty) {
            a.node
        } else {
            self.convert_items(a, ty, span)
        };
        let b = if same_store(b.ty, ty) {
            b.node
        } else {
            self.convert_items(b, ty, span)
        };
        call(&set_fn(op, ty), vec![a, b], ty, span)
    }

    /// Two sets compared by inclusion or equality: in one store, the
    /// left's when the right shares it, else the store of both kinds.
    pub(crate) fn set_compare(
        &mut self,
        op: py::CmpOp,
        a: Val,
        b: Val,
        span: Span,
    ) -> Option<Node> {
        let (Ty::Set(x), Ty::Set(y)) = (a.ty, b.ty) else {
            return None;
        };
        let shape = if same_store(a.ty, b.ty) {
            a.ty
        } else {
            types::set_of(types::set_shape(x).0.join(types::set_shape(y).0), false)
        };
        let mut pre = Vec::new();
        let a = if same_store(a.ty, shape) {
            a
        } else {
            Val {
                node: self.convert_items(a, shape, span),
                ty: shape,
            }
        };
        let b = if same_store(b.ty, shape) {
            b
        } else {
            Val {
                node: self.convert_items(b, shape, span),
                ty: shape,
            }
        };
        let a = self.hold(a, &mut pre, span);
        let b = self.hold(b, &mut pre, span);
        let f = |op: &str| set_fn(op, shape);
        let subset = |x: &Val, y: &Val| {
            call(
                &f("issubset"),
                vec![x.node.clone(), y.node.clone()],
                Ty::Bool,
                span,
            )
        };
        let len = |x: &Val| call(&f("len"), vec![x.node.clone()], Ty::Int, span);
        let proper = |x: &Val, y: &Val| {
            binary(
                BinaryOp::And,
                binary(BinaryOp::Lt, len(x), len(y), Ty::Bool, span),
                subset(x, y),
                Ty::Bool,
                span,
            )
        };
        let equal = call(
            &f("eq"),
            vec![a.node.clone(), b.node.clone()],
            Ty::Bool,
            span,
        );
        let value = match op {
            py::CmpOp::LtE => subset(&a, &b),
            py::CmpOp::GtE => subset(&b, &a),
            py::CmpOp::Lt => proper(&a, &b),
            py::CmpOp::Gt => proper(&b, &a),
            py::CmpOp::Eq => equal,
            py::CmpOp::NotEq => not(equal, span),
            _ => return None,
        };
        Some(Self::block_value(pre, value, Ty::Bool, span))
    }

    /// `s op x` for a set `s` and a dynamic value `x` (`op` a set
    /// function taking one, `sub_any` or `and_any`), as set type `ty`.
    pub(crate) fn set_with_dynamic(
        &mut self,
        op: &str,
        s: Val,
        x: Val,
        ty: Ty,
        span: Span,
    ) -> Node {
        let s = if same_store(s.ty, ty) {
            s.node
        } else {
            self.convert_items(s, ty, span)
        };
        let x = self.coerce(x, Ty::Object);
        let result = Val {
            node: call(
                &set_fn(op, ty),
                vec![
                    s,
                    x,
                    int_lit(frozen_tag_of(ty), span),
                    bool_lit(frozen(ty), span),
                ],
                ty,
                span,
            ),
            ty,
        };
        if self.guards {
            self.guard(result, span).node
        } else {
            result.node
        }
    }

    /// `len(a & b)` or `len(a - b)` (`op` "and" or "sub") for a set `a`
    /// and a set or dynamic value `b`, counted without making the set.
    pub(crate) fn set_arith_len(&mut self, op: &str, a: Val, b: Val, span: Span) -> Node {
        let ty = a.ty;
        if b.ty == Ty::Object {
            let b = self.coerce(b, Ty::Object);
            let counted = Val {
                node: call(
                    &set_fn(&format!("{op}_len_any"), ty),
                    vec![
                        a.node,
                        b,
                        int_lit(frozen_tag_of(ty), span),
                        bool_lit(frozen(ty), span),
                    ],
                    Ty::Int,
                    span,
                ),
                ty: Ty::Int,
            };
            return if self.guards {
                self.guard(counted, span).node
            } else {
                counted.node
            };
        }
        call(
            &set_fn(&format!("{op}_len"), ty),
            vec![a.node, b.node],
            Ty::Int,
            span,
        )
    }

    /// A set ordered against a dynamic value, either side.
    pub(crate) fn set_order_dynamic(&mut self, op: py::CmpOp, a: Val, b: Val, span: Span) -> Node {
        let set_left = matches!(a.ty, Ty::Set(_));
        let (s, x) = if set_left { (a, b) } else { (b, a) };
        // With the set on the left, `<=` asks whether it is a subset of
        // the other; with it on the right, a superset.
        let subset = matches!(
            (op, set_left),
            (py::CmpOp::LtE | py::CmpOp::Lt, true) | (py::CmpOp::GtE | py::CmpOp::Gt, false)
        );
        let strict = matches!(op, py::CmpOp::Lt | py::CmpOp::Gt);
        let ty = s.ty;
        if !set_fn_typed(ty) {
            let l = self.coerce(if set_left { s.clone() } else { x.clone() }, Ty::Object);
            let r = self.coerce(if set_left { x } else { s }, Ty::Object);
            let name = match op {
                py::CmpOp::LtE => "zb_any_le",
                py::CmpOp::Lt => "zb_any_lt",
                py::CmpOp::GtE => "zb_any_ge",
                _ => "zb_any_gt",
            };
            return call(name, vec![l, r], Ty::Bool, span);
        }
        // Held ahead, with what the operands hoisted, so the checked
        // test that reads them twice follows them.
        let x = Val {
            node: self.coerce(x, Ty::Object),
            ty: Ty::Object,
        };
        let mut pre = Vec::new();
        let s = self.hold(s, &mut pre, span);
        let x = self.hold(x, &mut pre, span);
        self.hoisted.append(&mut pre);
        let test = if subset {
            "issubset_any"
        } else {
            "issuperset_any"
        };
        let included = Val {
            node: call(
                &set_fn(test, ty),
                vec![
                    s.node.clone(),
                    x.node.clone(),
                    int_lit(frozen_tag_of(ty), span),
                    bool_lit(frozen(ty), span),
                ],
                Ty::Bool,
                span,
            ),
            ty: Ty::Bool,
        };
        let included = if self.guards {
            self.guard(included, span).node
        } else {
            included.node
        };
        if !strict {
            return included;
        }
        // Proper: included and of another size.
        let other_len = call("zb_any_len", vec![x.node], Ty::Int, span);
        let own_len = self.table_len(s, span);
        binary(
            BinaryOp::And,
            included,
            binary(BinaryOp::Ne, own_len, other_len, Ty::Bool, span),
            Ty::Bool,
            span,
        )
    }

    /// `for target in t` over a dict's keys, values or pairs (`walk`) or
    /// a set's values, reading the entries in place. The length is taken
    /// before the loop and compared at every step, the last included, so
    /// a change of size through any alias raises as Python does.
    pub(crate) fn for_table(
        &mut self,
        f: &py::StmtFor,
        table: Val,
        walk: Walk,
        extra: Vec<Stmt>,
        span: Span,
    ) -> Result<zyntax_typed_ast::typed_ast::TypedStatement> {
        use zyntax_typed_ast::typed_ast::{TypedBlock, TypedFor, TypedPattern, TypedRange};
        let ty = table.ty;
        let mut prologue = std::mem::take(&mut self.hoisted);
        let t = self.hold(table, &mut prologue, span);
        let first_len = Val {
            node: self.table_len(t.clone(), span),
            ty: Ty::Int,
        };
        let n0 = self.hold(first_len, &mut prologue, span);
        let count = Val {
            node: call(
                &table_fn("pair_count", ty),
                vec![t.node.clone()],
                Ty::Int,
                span,
            ),
            ty: Ty::Int,
        };
        let count = self.hold(count, &mut prologue, span);
        let counter = self.temp();
        let at = super::var(counter, Ty::Int, span);
        let message = match ty {
            Ty::Dict(_) => "dictionary changed size during iteration",
            _ => "Set changed size during iteration",
        };
        let mut body = Vec::new();
        self.in_loop(|this| -> Result<()> {
            // The size at every step; past the last entry, only that.
            let changed = binary(
                BinaryOp::Ne,
                this.table_len(t.clone(), span),
                n0.node.clone(),
                Ty::Bool,
                span,
            );
            let mut raise = Vec::new();
            this.raise_named("RuntimeError", str_lit(message, span), span, &mut raise);
            body.push(when_stmt(changed, raise, span));
            body.push(when_stmt(
                binary(BinaryOp::Ge, at.clone(), count.node.clone(), Ty::Bool, span),
                vec![TypedNode::new(
                    TypedStatement::Break(None),
                    Type::Unknown,
                    span,
                )],
                span,
            ));
            // A live entry binds and runs the body; a deleted one is
            // passed over.
            let mut live = Vec::new();
            let key_slot = slot_ty(key_stored(ty));
            let key = call(
                &table_fn("key_at", ty),
                vec![t.node.clone(), at.clone()],
                key_slot,
                span,
            );
            let key = Val {
                node: this.table_out(key, key_stored(ty), key_stored(ty), span),
                ty: key_stored(ty),
            };
            let value = || {
                let sv = dict_stored(ty).1;
                call(
                    &dict_fn("value_at", ty),
                    vec![t.node.clone(), at.clone()],
                    slot_ty(sv),
                    span,
                )
            };
            match walk {
                Walk::Keys => this.bind_after(&f.target, key, span, &mut live)?,
                Walk::Values => {
                    let sv = dict_stored(ty).1;
                    let v = value();
                    let v = Val {
                        node: this.table_out(v, sv, sv, span),
                        ty: sv,
                    };
                    this.bind_after(&f.target, v, span, &mut live)?;
                }
                Walk::Items => {
                    let py::Expr::Tuple(pair) = &*f.target else {
                        unreachable!("a pair target for the items of a dict");
                    };
                    let sv = dict_stored(ty).1;
                    let v = value();
                    let v = Val {
                        node: this.table_out(v, sv, sv, span),
                        ty: sv,
                    };
                    this.bind_after(&pair.elts[0], key, span, &mut live)?;
                    this.bind_after(&pair.elts[1], v, span, &mut live)?;
                }
            }
            for s in &f.body {
                this.stmt(s, &mut live)?;
            }
            live.extend(extra);
            let is_live = call(
                &table_fn("live_at", ty),
                vec![t.node.clone(), at.clone()],
                Ty::Bool,
                span,
            );
            body.push(when_stmt(is_live, live, span));
            Ok(())
        })?;
        let loop_stmt = TypedStatement::For(TypedFor {
            pattern: Box::new(TypedNode::new(
                TypedPattern::Identifier {
                    name: counter,
                    mutability: zyntax_typed_ast::Mutability::Mutable,
                },
                super::ir(Ty::Int),
                span,
            )),
            iterator: Box::new(TypedNode::new(
                TypedExpression::Range(TypedRange {
                    start: Some(Box::new(int_lit(0, span))),
                    end: Some(Box::new(binary(
                        BinaryOp::Add,
                        count.node,
                        int_lit(1, span),
                        Ty::Int,
                        span,
                    ))),
                    inclusive: false,
                }),
                Type::Unknown,
                span,
            )),
            body: TypedBlock {
                statements: body,
                span,
            },
        });
        prologue.push(TypedNode::new(loop_stmt, Type::Unknown, span));
        Ok(TypedStatement::Block(TypedBlock {
            statements: prologue,
            span,
        }))
    }

    /// Two dicts compared for equality.
    pub(crate) fn dict_equal(&mut self, a: Val, b: Val, span: Span) -> Node {
        if same_store(a.ty, b.ty) {
            return call(&dict_fn("eq", a.ty), vec![a.node, b.node], Ty::Bool, span);
        }
        // The library's own dict has no comparison with a box: the other
        // side's store compares, or both go through the dynamic layer.
        let (typed, other) = if types::dict_store_of(a.ty).is_some() {
            (a, b)
        } else if types::dict_store_of(b.ty).is_some() {
            (b, a)
        } else {
            let (x, y) = (self.coerce(a, Ty::Object), self.coerce(b, Ty::Object));
            return call("zb_any_eq", vec![x, y], Ty::Bool, span);
        };
        let other = self.coerce(other, Ty::Object);
        call(
            &dict_fn("eq_any", typed.ty),
            vec![typed.node, other],
            Ty::Bool,
            span,
        )
    }

    /// A set method whose other operand is any iterable: that operand as
    /// a set of the receiver's store, the receiver's own storage when it
    /// is one already.
    pub(crate) fn as_set_of(&mut self, v: Val, ty: Ty, span: Span) -> Node {
        if matches!(v.ty, Ty::Set(_)) && same_store(v.ty, ty) {
            return v.node;
        }
        self.set_from(v, ty, span)
    }
}

/// What a loop over a dict reads of each entry.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Walk {
    Keys,
    Values,
    Items,
}

/// An `if` with no else.
fn when_stmt(condition: Node, then: Vec<Stmt>, span: Span) -> Stmt {
    use zyntax_typed_ast::typed_ast::{TypedBlock, TypedIf};
    TypedNode::new(
        TypedStatement::If(TypedIf {
            condition: Box::new(condition),
            then_block: TypedBlock {
                statements: then,
                span,
            },
            else_block: None,
            span,
        }),
        Type::Unknown,
        span,
    )
}

/// The tag of the frozensets of `ty`'s store.
fn frozen_tag_of(ty: Ty) -> i64 {
    table_tag_as(ty, true)
}

/// Whether set type `ty` has functions of its own, generated for its
/// store, rather than the library's.
fn set_fn_typed(ty: Ty) -> bool {
    set_stored(ty) != Ty::Object
}

/// Whether every key of a dict literal is a string literal, no two
/// equal, or every key an int literal (not a bool, a float or a negated
/// literal), no two equal: its pairs are then the dict's pairs as
/// written.
pub(crate) fn distinct_literal_keys(d: &py::ExprDict) -> bool {
    let mut texts: Vec<String> = Vec::with_capacity(d.items.len());
    let mut ints: Vec<i64> = Vec::with_capacity(d.items.len());
    for item in &d.items {
        match &item.key {
            Some(py::Expr::StringLiteral(s)) if ints.is_empty() => {
                let text = s.value.to_str().to_string();
                if texts.contains(&text) {
                    return false;
                }
                texts.push(text);
            }
            Some(py::Expr::NumberLiteral(n)) if texts.is_empty() => {
                let py::Number::Int(i) = &n.value else {
                    return false;
                };
                let Some(i) = i.as_i64() else {
                    return false;
                };
                if ints.contains(&i) {
                    return false;
                }
                ints.push(i);
            }
            _ => return false,
        }
    }
    true
}

/// Whether the distinct literal keys of `d` are of the kind its dict
/// stores its keys as.
fn distinct_kind_fits(d: &py::ExprDict, stored: Ty) -> bool {
    match d.items.first().and_then(|i| i.key.as_ref()) {
        Some(py::Expr::StringLiteral(_)) => stored == Ty::Str,
        Some(py::Expr::NumberLiteral(_)) => stored == Ty::Int,
        _ => true,
    }
}
