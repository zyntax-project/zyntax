//! Python statements and expressions to typed nodes.
//!
//! Every node this emits carries the IR type the inference in
//! [`crate::types`] assigned, and every place a value crosses between
//! two types gets an explicit conversion: a cast between numbers, a box
//! into `Any`, a checked unbox out of it. Nothing is left for the
//! compiler to guess. Python's own semantics that the IR does not have
//! (how a bool prints, what `"a" * 3` is) are calls into the shared
//! built-in library.

use crate::scope::Scope;
use crate::stdlib;
use crate::types::{self, Elem, Locals, Module, Sig, Ty, Typer};
use crate::{Error, Result, intern, prim, span_of};
use ruff_python_ast as py;
use ruff_python_ast::visitor::transformer::{Transformer, walk_expr};
use ruff_text_size::Ranged;
use rustc_hash::FxHashMap as HashMap;
use rustc_hash::FxHashSet as HashSet;
use std::collections::BTreeSet;
use zyntax_typed_ast::source::Span;
use zyntax_typed_ast::typed_ast::{
    ParameterAttribute, TypedAnnotation, TypedBinary, TypedBlock, TypedCall, TypedCast,
    TypedExpression, TypedFieldAccess, TypedFor, TypedFunction, TypedIf, TypedIfExpr, TypedIndex,
    TypedLet, TypedLiteral, TypedMatch, TypedMatchArm, TypedMethodCall, TypedParameter,
    TypedPattern, TypedRange, TypedStatement, TypedUnary, TypedWhile,
};
use zyntax_typed_ast::{
    BinaryOp, InternedString, Mutability, ParamOwnership, ParameterKind, PrimitiveType, Type,
    TypedNode, UnaryOp, Visibility,
};

#[path = "num.rs"]
pub(crate) mod num;
#[path = "record_lower.rs"]
mod record_lower;
#[path = "tables.rs"]
pub(crate) mod tables;

pub(crate) type Node = TypedNode<TypedExpression>;
pub(crate) type Stmt = TypedNode<TypedStatement>;

pub(crate) fn strict_fp_annotation(span: Span) -> TypedAnnotation {
    TypedAnnotation {
        name: intern("strict_fp"),
        args: Vec::new(),
        span,
    }
}

/// Keep Python module variables separate from the built-in library's
/// constants and globals, which share the compiler's symbol table.
const GLOBAL_PREFIX: &str = "py$global$";

pub(crate) fn global_symbol(name: &str) -> InternedString {
    intern(&format!("{GLOBAL_PREFIX}{name}"))
}

thread_local! {
    /// The built-in library's `List<T>`, for spelling list types. Set
    /// once per program before any lowering.
    static LIST_TYPE: std::cell::Cell<Option<zyntax_typed_ast::TypeId>> =
        const { std::cell::Cell::new(None) };
}

pub(crate) fn set_list_type(id: zyntax_typed_ast::TypeId) {
    LIST_TYPE.with(|c| c.set(Some(id)));
}

thread_local! {
    /// The program's file the statement being lowered came from, as an
    /// index into its source files; every span made while it is set
    /// names that file.
    static CURRENT_FILE: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

pub(crate) fn set_current_file(file: u32) {
    CURRENT_FILE.with(|c| c.set(file));
}

pub(crate) fn current_file() -> u32 {
    CURRENT_FILE.with(|c| c.get())
}

thread_local! {
    /// The struct type of each class, by class index.
    static CLASS_TYPES: std::cell::RefCell<Vec<zyntax_typed_ast::TypeId>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

pub(crate) fn set_class_types(ids: Vec<zyntax_typed_ast::TypeId>) {
    CLASS_TYPES.with(|c| *c.borrow_mut() = ids);
}

/// The struct type of class `k`.
pub(crate) fn class_type(k: usize) -> Type {
    let id = CLASS_TYPES.with(|c| c.borrow()[k]);
    Type::Named {
        id,
        type_args: Vec::new(),
        const_args: Vec::new(),
        variance: Vec::new(),
        nullability: zyntax_typed_ast::type_registry::NullabilityKind::NonNull,
    }
}

/// A field holds its own scalar, the pointer to an instance, or the
/// address of a list's header or of a dict's or set's entry list (a
/// word, as a list of lists holds its inner lists), so a list field is
/// one shared header; anything else on the heap is stored boxed.
pub(crate) fn field_storage(ty: Ty) -> Ty {
    match ty {
        Ty::Int | Ty::Float | Ty::Bool | Ty::Str | Ty::Class(_) | Ty::Num(_) => ty,
        Ty::Dict(_) | Ty::Set(_) | Ty::List(_) | Ty::MaybeList(_) | Ty::TupleOf(_) => Ty::Int,
        _ => Ty::Object,
    }
}

/// The library's `List<T>` type id.
pub(crate) fn list_type_id() -> zyntax_typed_ast::TypeId {
    LIST_TYPE
        .with(|c| c.get())
        .expect("the library's List<T> is known before lowering")
}

/// `List<elem>` as the library declares it.
fn list_type(elem: Type) -> Type {
    zyntax_builtins::list_of(list_type_id(), elem)
}

/// How a tuple stores a field of type `ty`: a scalar, an instance or a
/// nested tuple as itself; a list, dict or set boxed, since their
/// headers have an identity a copy inside the tuple would lose; anything
/// dynamic as the box it is.
pub(crate) fn tuple_field_storage(ty: Ty) -> Ty {
    match ty {
        Ty::Int
        | Ty::Float
        | Ty::Bool
        | Ty::Str
        | Ty::Class(_)
        | Ty::Classes(_)
        | Ty::Tuple(_)
        | Ty::Num(_) => ty,
        _ => Ty::Object,
    }
}

/// How the library handles a tuple's field of type `ty`: as
/// [`field_of`] says, and an instance of one of several classes by its
/// address, read back from a box by the set's unboxer.
fn tuple_field_of(ty: Ty) -> zyntax_builtins::lists::Field {
    match ty {
        Ty::Classes(s) => {
            types::note_class_set_unbox(s);
            zyntax_builtins::lists::Field::Instances {
                ty: addr_type(),
                unbox: class_set_unbox_name(s),
            }
        }
        ty => field_of(ty),
    }
}

/// How the library compares, prints, boxes and reads back a tuple's
/// field of type `ty`, stored as [`tuple_field_storage`] says.
fn field_of(ty: Ty) -> zyntax_builtins::lists::Field {
    use zyntax_builtins::lists::Field;
    match ty {
        Ty::Num(m) => Field::Num { mask: i64::from(m) },
        Ty::Int => Field::Int,
        Ty::Float => Field::Float,
        Ty::Bool => Field::Bool,
        Ty::Str => Field::Str,
        Ty::Dict(_) | Ty::Set(_) => {
            let (suffix, tag) = (tables::table_suffix(ty), tables::table_tag(ty));
            match ty {
                Ty::Dict(_) => Field::Dict {
                    ty: ir(ty),
                    suffix,
                    tag,
                },
                _ => Field::Set {
                    ty: ir(ty),
                    suffix,
                    tag,
                    frozen: tables::frozen(ty),
                },
            }
        }
        Ty::Class(k) => Field::Instance {
            ty: class_type(k as usize),
            tag: zyntax_builtins::instance_tag(k as usize) as i32,
        },
        Ty::List(e @ Elem::Array(c)) => {
            types::note_array_kind(c.storage());
            Field::Array {
                suffix: e.suffix(),
                ty: ir(ty),
                tag: c.tag(),
                letter: c.letter().to_string(),
            }
        }
        Ty::List(e) => {
            note_list_kind(e);
            Field::List {
                suffix: e.suffix(),
                ty: ir(ty),
            }
        }
        Ty::Tuple(k) => Field::Tuple {
            suffix: types::tuple_suffix(k),
            ty: ir(ty),
        },
        Ty::None
        | Ty::Bytes
        | Ty::File(_)
        | Ty::Gen(_)
        | Ty::Closure(_)
        | Ty::Func(_)
        | Ty::Funcs(_)
        | Ty::Bound(_)
        | Ty::Builtin(_)
        | Ty::HostModule(_)
        | Ty::HostClass(_, _)
        | Ty::HostObject(_, _)
        | Ty::HostFunction(_, _)
        | Ty::HostFloatCallable(_)
        | Ty::MaybeList(_)
        | Ty::MaybeTuple(_)
        | Ty::TupleOf(_)
        | Ty::Classes(_)
        | Ty::Object
        | Ty::Unknown => Field::Any,
    }
}

/// The library functions of the program's tuple shapes: every shape gets
/// its own (equality, order, repr, boxing, reading back), and a shape
/// the lowering used as a list's element gets the list functions too,
/// as does a list the lowering held as a list's element. Shapes are
/// declared in interning order, which puts a shape after the shapes its
/// fields name, and element kinds in the order they were noted, which
/// puts an inner list's after the kinds it holds.
pub(crate) fn shape_declarations(
    module: &Module,
    list_type: zyntax_typed_ast::TypeId,
) -> Vec<TypedNode<zyntax_typed_ast::typed_ast::TypedDeclaration>> {
    use zyntax_builtins::lists::Field;
    let _ = module;
    // Every field and inner list is described first: describing one
    // notes the kinds whose functions it calls.
    let shapes: Vec<(String, Type, Vec<Field>)> = (0..types::tuple_shape_count() as u16)
        .map(|k| {
            let fields = types::tuple_shape(k)
                .into_iter()
                .map(|t| tuple_field_of(t.settled()))
                .collect();
            (types::tuple_suffix(k), ir(Ty::Tuple(k)), fields)
        })
        .collect();
    let mut inner: Vec<Option<Field>> = Vec::new();
    while inner.len() < types::elem_lists().len() {
        let e = types::elem_lists()[inner.len()];
        inner.push(match e {
            Elem::List(k) => Some(field_of(Ty::List(types::list_shape(k)))),
            Elem::Dict(_) | Elem::Set(_) => Some(field_of(e.ty())),
            _ => None,
        });
    }
    // The dict and set stores, each described until describing them
    // notes no more: a store of stores notes its own.
    let mut dict_fields: Vec<(Field, Field)> = Vec::new();
    let mut set_fields: Vec<Field> = Vec::new();
    loop {
        let (dicts, sets) = (types::dict_stores(), types::set_stores());
        if dict_fields.len() == dicts.len() && set_fields.len() == sets.len() {
            break;
        }
        for &(key, value) in &dicts[dict_fields.len()..] {
            dict_fields.push((field_of(key), field_of(value)));
        }
        for &stored in &sets[set_fields.len()..] {
            set_fields.push(field_of(stored));
        }
    }
    let mut out = Vec::new();
    // The storage kinds the library does not carry, before anything
    // that calls their functions.
    for kind in types::array_kinds() {
        if !zyntax_builtins::Kind::LIBRARY.contains(&kind) {
            out.extend(zyntax_builtins::lists::array_kind_declarations(
                kind, list_type,
            ));
        }
    }
    for (suffix, tuple_ty, fields) in &shapes {
        out.extend(zyntax_builtins::lists::tuple_declarations(
            list_type,
            suffix,
            tuple_ty.clone(),
            fields,
        ));
    }
    // A store's functions after the tuple shapes its keys name; the
    // library's own set is the store of dynamic values.
    for (i, (key, value)) in dict_fields.iter().enumerate() {
        out.extend(zyntax_builtins::dicts::dict_declarations(
            list_type,
            &format!("d{i}"),
            zyntax_builtins::dicts::dict_shape_tag(i as u16),
            key,
            value,
        ));
    }
    for (i, key) in set_fields.iter().enumerate() {
        if matches!(key, Field::Any) {
            continue;
        }
        out.extend(zyntax_builtins::dicts::set_declarations(
            list_type,
            &format!("s{i}"),
            zyntax_builtins::dicts::set_shape_tag(i as u16),
            key,
        ));
    }
    for (i, (e, inner)) in types::elem_lists().into_iter().zip(inner).enumerate() {
        let suffix = e.suffix();
        match (e, inner) {
            (Elem::Tuple(k), _) => {
                out.extend(zyntax_builtins::lists::tuple_list_declarations(
                    list_type,
                    i as u16,
                    &suffix,
                    ir(Ty::Tuple(k)),
                ));
            }
            (Elem::Num(m), _) => {
                out.extend(zyntax_builtins::lists::num_list_declarations(
                    list_type,
                    i as u16,
                    &suffix,
                    i64::from(m),
                ));
            }
            (Elem::List(_), Some(inner)) => {
                out.extend(zyntax_builtins::lists::nested_list_declarations(
                    list_type, i as u16, &suffix, &inner,
                ));
            }
            (Elem::Dict(_) | Elem::Set(_), Some(inner)) => {
                out.extend(zyntax_builtins::lists::keyed_list_declarations(
                    list_type, i as u16, &suffix, &inner,
                ));
            }
            _ => {}
        }
    }
    out
}

/// The IR type a static type is carried as.
pub(crate) fn ir(ty: Ty) -> Type {
    match ty {
        Ty::Int => prim(PrimitiveType::I64),
        Ty::Float => prim(PrimitiveType::F64),
        Ty::Bool => prim(PrimitiveType::Bool),
        Ty::Str | Ty::Bytes => prim(PrimitiveType::String),
        Ty::None => prim(PrimitiveType::Unit),
        Ty::List(e) | Ty::MaybeList(e) | Ty::TupleOf(e) => list_type(elem_ir(e)),
        // A shape is a value struct with one field per element, each
        // stored as `tuple_field_storage` says.
        Ty::Tuple(k) => Type::Tuple(
            types::tuple_shape(k)
                .into_iter()
                .map(|t| ir(tuple_field_storage(t)))
                .collect(),
        ),
        // A tuple or None: whether it is there, then the tuple.
        Ty::MaybeTuple(k) => Type::Tuple(vec![prim(PrimitiveType::I64), ir(Ty::Tuple(k))]),
        Ty::Dict(_) | Ty::Set(_) => tables::table_ir(ty),
        // A file is the record the library keeps: a list of its parts.
        Ty::File(_) => list_type(Type::Any),
        Ty::Class(k) => class_type(k as usize),
        // An instance of one of several classes, by its address.
        Ty::Classes(_) => addr_type(),
        Ty::HostObject(_, _) => prim(PrimitiveType::I64),
        // A fiber handle, whatever the fiber's steps carry.
        Ty::Gen(_) => Type::Fiber(Box::new(Type::Any)),
        // A known function value is still the record every function
        // value is.
        Ty::Closure(_)
        | Ty::Func(_)
        | Ty::Funcs(_)
        | Ty::Bound(_)
        | Ty::Builtin(_)
        | Ty::HostModule(_)
        | Ty::HostClass(_, _)
        | Ty::HostFunction(_, _)
        | Ty::HostFloatCallable(_)
        | Ty::Object
        | Ty::Unknown => Type::Any,
        // The tag, the int and the float: see `num`.
        Ty::Num(_) => Type::Tuple(vec![
            prim(PrimitiveType::I64),
            prim(PrimitiveType::I64),
            prim(PrimitiveType::F64),
        ]),
    }
}

/// The IR type a list of `e` holds per element: an instance is held by
/// address, an array's element at its typecode's width, everything
/// else as itself.
pub(crate) fn elem_ir(e: Elem) -> Type {
    match e {
        Elem::Class(_) => addr_type(),
        Elem::Tuple(k) => {
            types::note_elem_list(e);
            ir(Ty::Tuple(k))
        }
        Elem::Num(m) => {
            types::note_elem_list(e);
            ir(Ty::Num(m))
        }
        Elem::List(_) | Elem::Dict(_) | Elem::Set(_) => {
            types::note_elem_list(e);
            addr_type()
        }
        Elem::Array(c) => c.storage().ty(),
        other => ir(other.ty()),
    }
}

/// A call whose result has IR type `ty`.
fn typed_call(name: &str, args: Vec<Node>, ty: Type, span: Span) -> Node {
    TypedNode::new(
        TypedExpression::Call(TypedCall {
            callee: Box::new(var(intern(name), Ty::Unknown, span)),
            positional_args: args,
            named_args: Vec::new(),
            type_args: Vec::new(),
        }),
        ty,
        span,
    )
}

/// A call to a list function that returns an element of kind `e`,
/// typed as the element: an address comes back as the instance, an
/// array's element widened to the number it reads as.
fn elem_call(op: &str, e: Elem, args: Vec<Node>, span: Span) -> Node {
    match e {
        Elem::Class(k) => cast(addr_call(&list_fn(op, e), args, span), Ty::Class(k), span),
        Elem::List(_) | Elem::Dict(_) | Elem::Set(_) => {
            cast(addr_call(&list_fn(op, e), args, span), e.ty(), span)
        }
        Elem::Array(c) => {
            let stored = typed_call(&list_fn(op, e), args, c.storage().ty(), span);
            if c.narrows() {
                cast(stored, c.item(), span)
            } else {
                stored
            }
        }
        other => call(&list_fn(op, other), args, other.ty(), span),
    }
}

pub(crate) fn method_call(
    receiver: Node,
    method: &str,
    args: Vec<Node>,
    ty: Ty,
    span: Span,
) -> Node {
    node(
        TypedExpression::MethodCall(TypedMethodCall {
            receiver: Box::new(receiver),
            method: intern(method),
            type_args: Vec::new(),
            positional_args: args,
            named_args: Vec::new(),
        }),
        ty,
        span,
    )
}

fn bind_names(vars: &mut HashMap<String, Ty>, target: &py::Expr, ty: Ty) {
    types::bind_target(vars, target, ty)
}

/// Element `i` of list `xs` of kind `e`, as the element reads.
pub(crate) fn element_get(e: Elem, xs: Node, i: Node, span: Span) -> Node {
    elem_call("get", e, vec![xs, i], span)
}

/// An element of a tuple or list kind, as it reads, boxed: a tuple as
/// the tagged list of its fields, a list by reference.
pub(crate) fn box_element(e: Elem, value: Node, span: Span) -> Node {
    match e {
        Elem::Tuple(_) => call(
            &format!("zb_tuple_box_{}", e.suffix()),
            vec![value],
            Ty::Object,
            span,
        ),
        Elem::List(k) => box_list(types::list_shape(k), value, span),
        Elem::Dict(_) | Elem::Set(_) => tables::box_table_node(e.ty(), value, span),
        Elem::Num(_) => call(
            &format!("zb_num_box_{}", e.suffix()),
            vec![value],
            Ty::Object,
            span,
        ),
        other => unreachable!("an element boxed by its kind's functions, not {other:?}"),
    }
}

/// A dynamic value read back as an element of a tuple or list kind, as
/// the list stores it, or the TypeError of the wrong kind.
pub(crate) fn read_element(e: Elem, v: Node, span: Span) -> Node {
    match e {
        Elem::Tuple(k) => call(
            &format!("zb_tuple_read_{}", e.suffix()),
            vec![v],
            Ty::Tuple(k),
            span,
        ),
        Elem::List(k) => as_addr(unbox_list(types::list_shape(k), v, span), span),
        Elem::Dict(_) | Elem::Set(_) => {
            let ty = e.ty();
            let raw = call(
                &tables::table_fn("unbox_tagged", ty),
                vec![v, int_lit(tables::table_tag(ty), span)],
                ty,
                span,
            );
            as_addr(raw, span)
        }
        Elem::Num(m) => call(
            &format!("zb_num_read_{}", e.suffix()),
            vec![v],
            Ty::Num(m),
            span,
        ),
        other => unreachable!("an element read by its kind's functions, not {other:?}"),
    }
}

/// A list of kind `e` boxed by reference: an array under its
/// typecode's tag, any other list under its kind's.
pub(crate) fn box_list(e: Elem, list: Node, span: Span) -> Node {
    match e {
        Elem::Array(c) => call(
            &list_fn("box_tagged", e),
            vec![list, int_lit(c.tag(), span)],
            Ty::Object,
            span,
        ),
        _ => call(&list_fn("box", e), vec![list], Ty::Object, span),
    }
}

/// A box read back as a list of kind `e`, checked: an array by its
/// typecode's tag, any other list by its kind's (a list of dynamic
/// values converted).
pub(crate) fn unbox_list(e: Elem, v: Node, span: Span) -> Node {
    match e {
        Elem::Array(c) => call(
            &list_fn("unbox_tagged", e),
            vec![v, int_lit(c.tag(), span), str_lit(c.letter(), span)],
            Ty::List(e),
            span,
        ),
        _ => call(&list_fn("unbox", e), vec![v], Ty::List(e), span),
    }
}

/// `zb_list_<op>_<kind>`. A list of tuples has its functions generated
/// for the shape, and an array's storage kind its functions and its
/// hook arms, so both are noted.
pub(crate) fn list_fn(op: &str, elem: Elem) -> String {
    note_list_kind(elem);
    format!("zb_list_{op}_{}", elem.suffix())
}

/// Record that the list functions of kind `elem` are called, where
/// they are generated with the program.
fn note_list_kind(elem: Elem) {
    match elem {
        Elem::Tuple(_) | Elem::List(_) | Elem::Num(_) => {
            types::note_elem_list(elem);
        }
        Elem::Array(c) => types::note_array_kind(c.storage()),
        _ => {}
    }
}

/// Element `i` of a list the lowering built itself and so knows the
/// length of: a cell, a record. Nothing checks the index. On a tuple
/// value the same expression is the field at `i`.
fn slot(list: Node, i: usize, ty: Ty, span: Span) -> Node {
    node(
        TypedExpression::Index(TypedIndex {
            object: Box::new(list),
            index: Box::new(int_lit(i as i64, span)),
            checked: false,
        }),
        ty,
        span,
    )
}

/// Element `j` of a list of kind `e`, read from its slot with no check:
/// an address comes back as the instance or container it points to, an
/// array's element widened to the number it reads as.
fn list_slot(xs: Node, j: Node, e: Elem, span: Span) -> Node {
    note_list_kind(e);
    let read = TypedNode::new(
        TypedExpression::Index(TypedIndex {
            object: Box::new(xs),
            index: Box::new(j),
            checked: false,
        }),
        elem_ir(e),
        span,
    );
    match e {
        Elem::Class(k) => cast(read, Ty::Class(k), span),
        Elem::List(_) | Elem::Dict(_) | Elem::Set(_) => cast(read, e.ty(), span),
        Elem::Array(c) if c.narrows() => cast(read, c.item(), span),
        _ => read,
    }
}

/// A tuple value of shape `ty` from its elements, each already of the
/// shape's element type and stored as `tuple_field_storage` says.
fn tuple_value(items: Vec<Node>, ty: Ty, span: Span) -> Node {
    node(TypedExpression::Tuple(items), ty, span)
}

/// Where the hold of a value read more than once goes.
enum Hold<'a> {
    /// Into this statement list, which the reads follow.
    Into(&'a mut Vec<Stmt>),
    /// Ahead of the statement, with everything else the expression
    /// hoists, in the order it is emitted: a hold of a part comes after
    /// the hold of its whole. Where nothing hoists, back to the caller,
    /// to put in front of the reads.
    Ahead,
}

/// What a comprehension builds.
#[derive(Clone, Copy)]
enum Produce<'a> {
    List(Elem, &'a py::Expr),
    /// A set or dict of the type given.
    Set(Ty, &'a py::Expr),
    Dict(Ty, &'a py::Expr, &'a py::Expr),
    /// A generator body: each element yielded.
    Yield(&'a py::Expr),
    /// Whether an element is the truth value given: the loops end at the
    /// first that is.
    Found(bool, &'a py::Expr),
}

/// Something a test can settle the nullness of: a variable, or a field
/// of a variable.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Place {
    Var(InternedString),
    Field(InternedString, String),
}

/// A lowered expression and the static type it has.
#[derive(Clone)]
pub(crate) struct Val {
    pub(crate) node: Node,
    pub(crate) ty: Ty,
}

pub(crate) fn node(x: TypedExpression, ty: Ty, span: Span) -> Node {
    TypedNode::new(x, ir(ty), span)
}

pub(crate) fn var(name: InternedString, ty: Ty, span: Span) -> Node {
    node(TypedExpression::Variable(name), ty, span)
}

pub(crate) fn int_lit(v: i64, span: Span) -> Node {
    node(
        TypedExpression::Literal(TypedLiteral::Integer(v as i128)),
        Ty::Int,
        span,
    )
}

/// The value of an integer literal node, possibly negated.
pub(crate) fn int_literal_node(n: &Node) -> Option<i128> {
    match &n.node {
        TypedExpression::Literal(TypedLiteral::Integer(v)) => Some(*v),
        TypedExpression::Unary(TypedUnary {
            op: UnaryOp::Minus,
            operand,
        }) => int_literal_node(operand).map(|v| -v),
        TypedExpression::Unary(TypedUnary {
            op: UnaryOp::Plus,
            operand,
        }) => int_literal_node(operand),
        _ => None,
    }
}

/// Whether `n` is an int or float literal other than zero.
fn nonzero_literal(n: &Node) -> bool {
    fn float_of(n: &Node) -> Option<f64> {
        match &n.node {
            TypedExpression::Literal(TypedLiteral::Float(f)) => Some(*f),
            TypedExpression::Unary(TypedUnary {
                op: UnaryOp::Minus | UnaryOp::Plus,
                operand,
            }) => float_of(operand),
            TypedExpression::Cast(c) => {
                float_of(&c.expr).or_else(|| int_literal_node(&c.expr).map(|v| v as f64))
            }
            _ => None,
        }
    }
    int_literal_node(n).is_some_and(|v| v != 0) || float_of(n).is_some_and(|f| f != 0.0)
}

/// Whether `n` is a float literal, or an int literal cast to float,
/// that is not negative.
fn nonnegative_float_literal(n: &Node) -> bool {
    match &n.node {
        TypedExpression::Literal(TypedLiteral::Float(f)) => *f >= 0.0,
        TypedExpression::Cast(c) => int_literal_node(&c.expr).is_some_and(|v| v >= 0),
        _ => false,
    }
}

pub(crate) fn str_lit(s: &str, span: Span) -> Node {
    node(
        TypedExpression::Literal(TypedLiteral::String(intern(s))),
        Ty::Str,
        span,
    )
}

pub(crate) fn binary(op: BinaryOp, left: Node, right: Node, ty: Ty, span: Span) -> Node {
    node(
        TypedExpression::Binary(TypedBinary {
            op,
            left: Box::new(left),
            right: Box::new(right),
        }),
        ty,
        span,
    )
}

pub(crate) fn call(name: &str, args: Vec<Node>, ty: Ty, span: Span) -> Node {
    node(
        TypedExpression::Call(TypedCall {
            callee: Box::new(node(
                TypedExpression::Variable(intern(name)),
                Ty::Unknown,
                span,
            )),
            positional_args: args,
            named_args: Vec::new(),
            type_args: Vec::new(),
        }),
        ty,
        span,
    )
}

pub(crate) fn cast(value: Node, ty: Ty, span: Span) -> Node {
    node(
        TypedExpression::Cast(TypedCast {
            expr: Box::new(value),
            target_type: ir(ty),
        }),
        ty,
        span,
    )
}

/// `isinstance(x, t)` and `issubclass(c, t)` of a `t` held in a variable:
/// a class, the name of a builtin type, or a tuple of them.
pub(crate) const IS_A_HOOK: &str = "py$isinstance";
/// Whether a class held in a variable is one of the pending exception's.
pub(crate) const CATCHES: &str = "py$catches";
pub(crate) const SUBCLASS_HOOK: &str = "py$issubclass";
/// The class of an exception as a value, for `__exit__`.
pub(crate) const CLASS_OF_HOOK: &str = "py$class";
/// What `str()` of an instance's class is.
pub(crate) const CLASS_TEXT_HOOK: &str = "py$class_text";

/// `op=` on a value that may be an instance with a method in place.
pub(crate) const IN_PLACE_HOOK: &str = "py$inplace";
/// `del x[k]` in a program with a class that defines `__delitem__`.
pub(crate) const DELITEM_HOOK: &str = "py$delitem";
/// Whether a value's class defines `__format__`, and what that gives.
pub(crate) const HAS_FORMAT_HOOK: &str = "py$has_format";
pub(crate) const FORMAT_HOOK: &str = "py$format";
/// `!=` in a program with a class that defines `__ne__`.
pub(crate) const NE_HOOK: &str = "py$ne";

/// The function for `getattr`, `hasattr` or `setattr` given `count`
/// arguments whose attribute name is known when it runs.
pub(crate) fn named_attr_hook(builtin: &str, count: usize) -> String {
    format!("py$named${builtin}${count}")
}

/// What constructing an instance of class `k` takes.
fn constructor_sig(module: &Module, k: usize) -> Sig {
    match module.method_sig(k, "__init__") {
        Some((sig, _)) => without_self(sig),
        None => Sig {
            none_params: Vec::new(),
            params: Vec::new(),
            ret: Ty::None,
            defaults: Vec::new(),
        },
    }
}

/// The function that gives the record of `code`, made the first time.
pub(crate) fn held_name(code: &str) -> String {
    format!("{code}$held")
}

/// What the name of a builtin follows where the code of its record would
/// stand.
pub(crate) const BUILTIN_CODE: &str = "builtin$";

/// Have the record of `NotImplemented` made.
pub(crate) fn hold_not_implemented(module: &Module) {
    module.held_values.borrow_mut().insert(
        format!("{BUILTIN_CODE}NotImplemented"),
        Lowerer::builtin_sig(),
    );
}

/// The variable holding the record of `code`, and the function reading it.
pub(crate) fn held_record(
    module: &Module,
    code: &str,
    sig: &Sig,
) -> Result<[zyntax_typed_ast::TypedDeclaration; 2]> {
    let span = Span::new(0, 0);
    let scope = Scope::default();
    let mut lowerer = Lowerer::new(
        module,
        code,
        sig.clone(),
        Locals::default(),
        &scope,
        Vec::new(),
        HashMap::default(),
    );
    lowerer.guards = false;
    // The code of a class whose constructor has a binder takes the list
    // of arguments; a binder itself is made so where it is defined.
    let variadic = module
        .classes
        .iter()
        .any(|c| class_adapter_name(&c.name) == code)
        && module
            .signatures
            .borrow()
            .get(code)
            .is_some_and(|s| s.params.is_none());
    let held = || var(intern(&format!("{code}$record")), Ty::Object, span);
    let mut made = match code.strip_prefix(BUILTIN_CODE) {
        Some(name) => lowerer.builtin_record(name, span),
        None => {
            let defaults = lowerer.default_values(sig)?;
            lowerer
                .record(code, sig.params.len(), Vec::new(), defaults, span)
                .node
        }
    };
    if variadic {
        made = call("zb_func_variadic", vec![made], Ty::Object, span);
    }
    let mut make = std::mem::take(&mut lowerer.hoisted);
    make.push(TypedNode::new(
        TypedStatement::Expression(Box::new(binary(
            BinaryOp::Assign,
            held(),
            made,
            Ty::None,
            span,
        ))),
        Type::Unknown,
        span,
    ));
    let absent = binary(
        BinaryOp::Eq,
        as_addr(held(), span),
        int_lit(0, span),
        Ty::Bool,
        span,
    );
    let statements = vec![
        TypedNode::new(
            TypedStatement::If(TypedIf {
                condition: Box::new(absent),
                then_block: TypedBlock {
                    statements: make,
                    span,
                },
                else_block: None,
                span,
            }),
            Type::Unknown,
            span,
        ),
        TypedNode::new(
            TypedStatement::Return(Some(Box::new(held()))),
            Type::Unknown,
            span,
        ),
    ];
    let function = TypedFunction {
        name: intern(&held_name(code)),
        annotations: Vec::new(),
        effects: Vec::new(),
        with_handlers: Vec::new(),
        type_params: Vec::new(),
        params: Vec::new(),
        return_type: ir(Ty::Object),
        body: Some(TypedBlock { statements, span }),
        visibility: Visibility::Public,
        is_async: false,
        is_fiber: false,
        is_pure: false,
        is_external: false,
        calling_convention: zyntax_typed_ast::type_registry::CallingConvention::Default,
        link_name: None,
        module: None,
    };
    let variable = zyntax_typed_ast::typed_ast::TypedVariable {
        name: intern(&format!("{code}$record")),
        ty: Type::Any,
        mutability: Mutability::Mutable,
        initializer: None,
        visibility: Visibility::Public,
    };
    Ok([
        zyntax_typed_ast::TypedDeclaration::Variable(variable),
        zyntax_typed_ast::TypedDeclaration::Function(function),
    ])
}

/// The function that gives a function value's name, parameters, which of
/// them a call must give, and docstring.
pub(crate) const SIGNATURE_HOOK: &str = "py$signature";

/// The text of a body's docstring.
pub(crate) fn docstring(body: &[py::Stmt]) -> Option<String> {
    let Some(py::Stmt::Expr(e)) = body.first() else {
        return None;
    };
    match &*e.value {
        py::Expr::StringLiteral(s) => Some(s.value.to_str().to_string()),
        _ => None,
    }
}

/// The name of a module function's value adapter.
pub(crate) fn adapter_name(name: &str) -> String {
    format!("{name}$fn")
}

pub(crate) fn new_name(class: &str) -> String {
    format!("{class}$new")
}
pub(crate) fn dispatch_name(method_fn: &str) -> String {
    format!("{method_fn}$dispatch")
}
pub(crate) fn getattr_name(attr: &str) -> String {
    format!("py$getattr${attr}")
}
/// Whether a value has an attribute: settled by its type, or to be
/// tested when the program runs.
enum Presence {
    Known(bool),
    Test(Box<Node>),
}

pub(crate) fn hasattr_name(attr: &str) -> String {
    format!("py$hasattr${attr}")
}
pub(crate) fn setattr_name(attr: &str, raw: bool) -> String {
    let kind = if raw { "rawset" } else { "setattr" };
    format!("py${kind}${attr}")
}
pub(crate) fn callm_name(method: &str, arity: usize) -> String {
    format!("py$call${method}${arity}")
}

/// A method's signature as its callers see it: without `self`.
pub(crate) fn without_self(sig: &Sig) -> Sig {
    Sig {
        none_params: sig
            .none_params
            .get(1..)
            .map(|d| d.to_vec())
            .unwrap_or_default(),
        params: sig.params[1..].to_vec(),
        ret: sig.ret,
        defaults: sig
            .defaults
            .get(1..)
            .map(|d| d.to_vec())
            .unwrap_or_default(),
    }
}

/// A loop of one pass: its body leaves it with `break`.
fn one_pass(body: Vec<Stmt>, span: Span) -> Stmt {
    TypedNode::new(
        TypedStatement::While(TypedWhile {
            condition: Box::new(node(
                TypedExpression::Literal(TypedLiteral::Bool(true)),
                Ty::Bool,
                span,
            )),
            body: TypedBlock {
                statements: body,
                span,
            },
            span,
        }),
        Type::Unknown,
        span,
    )
}

fn cmp_text(op: py::CmpOp) -> &'static str {
    match op {
        py::CmpOp::Lt => "<",
        py::CmpOp::LtE => "<=",
        py::CmpOp::Gt => ">",
        py::CmpOp::GtE => ">=",
        py::CmpOp::Eq => "==",
        py::CmpOp::NotEq => "!=",
        py::CmpOp::In => "in",
        py::CmpOp::NotIn => "not in",
        py::CmpOp::Is => "is",
        py::CmpOp::IsNot => "is not",
    }
}

fn op_text(op: py::Operator) -> &'static str {
    match op {
        py::Operator::Add => "+",
        py::Operator::Sub => "-",
        py::Operator::Mult => "*",
        py::Operator::MatMult => "@",
        py::Operator::Div => "/",
        py::Operator::Mod => "%",
        py::Operator::Pow => "**",
        py::Operator::LShift => "<<",
        py::Operator::RShift => ">>",
        py::Operator::BitOr => "|",
        py::Operator::BitXor => "^",
        py::Operator::BitAnd => "&",
        py::Operator::FloorDiv => "//",
    }
}

/// An address as a number, sized by the target.
pub(crate) fn addr_type() -> Type {
    Type::Primitive(PrimitiveType::USize)
}

/// The address of function `name`.
pub(crate) fn code_of(name: &str, span: Span) -> Node {
    TypedNode::new(TypedExpression::Variable(intern(name)), addr_type(), span)
}

/// The number of the code `name` a function record may hold.
pub(crate) fn code_number(module: &Module, name: &str) -> u16 {
    let mut numbers = module.code_numbers.borrow_mut();
    let next = numbers.len() as u16 + 1;
    *numbers.entry(name.to_string()).or_insert(next)
}

/// The function reading a box back as an instance of class set `s`.
pub(crate) fn class_set_unbox_name(s: u16) -> String {
    format!("py$classes$unbox${s}")
}

/// `value` as an address.
pub(crate) fn as_addr(value: Node, span: Span) -> Node {
    TypedNode::new(
        TypedExpression::Cast(TypedCast {
            expr: Box::new(value),
            target_type: addr_type(),
        }),
        addr_type(),
        span,
    )
}

/// A call whose result is an address.
pub(crate) fn addr_call(name: &str, args: Vec<Node>, span: Span) -> Node {
    TypedNode::new(
        TypedExpression::Call(TypedCall {
            callee: Box::new(var(intern(name), Ty::Unknown, span)),
            positional_args: args,
            named_args: Vec::new(),
            type_args: Vec::new(),
        }),
        addr_type(),
        span,
    )
}

pub(crate) fn int32_lit(v: i32, span: Span) -> Node {
    node(
        TypedExpression::Literal(TypedLiteral::Integer(v as i128)),
        Ty::Int,
        span,
    )
}

/// A Python function may keep anything it is handed: store it in a
/// list, capture it, return it. So a caller keeps no claim on a heap
/// value it passes.
/// A heap value is shared between caller and callee: the callee may keep
/// it, so the caller does not release it, and the same value may arrive
/// twice in one call.
fn ownership_of(ty: Ty) -> ParamOwnership {
    match ty {
        Ty::Int | Ty::Float | Ty::Bool | Ty::None => ParamOwnership::Copied,
        _ => ParamOwnership::Shared,
    }
}

/// Whether a generator expression is the start of a fresh generator,
/// which whoever drains it owns, rather than a name for one held
/// elsewhere.
/// What a step of a fiber of the generator type `Gen(k)` carries: a box,
/// or for a typed generator the address of what it yields.
fn step_ir(k: u16) -> Type {
    match k {
        0 => Type::Any,
        _ => prim(PrimitiveType::I64),
    }
}

/// What the step a generator type `Gen(k)` bound to `item` stands for.
pub(crate) fn gen_item(item: InternedString, k: u16, span: Span) -> Val {
    match k {
        0 => Val {
            node: var(item, Ty::Object, span),
            ty: Ty::Object,
        },
        k => {
            let ty = types::gen_yield(k);
            Val {
                node: cast(var(item, Ty::Int, span), ty, span),
                ty,
            }
        }
    }
}

fn is_generator_start(r#gen: &Node) -> bool {
    started_code(r#gen).is_some()
}

/// The function whose body the generator runs, when it is started there.
fn started_code(r#gen: &Node) -> Option<String> {
    let TypedExpression::Call(c) = &r#gen.node else {
        return None;
    };
    match (&c.callee.node, &c.positional_args.first()?.node) {
        (TypedExpression::Variable(f), TypedExpression::Variable(code))
            if f.as_str() == Some("zb_fiber_start") =>
        {
            code.resolve_global()
        }
        _ => None,
    }
}

/// `zb_fiber_free(gen)`: a drained generator's fiber released.
fn free_generator(r#gen: Node, span: Span) -> Stmt {
    TypedNode::new(
        TypedStatement::Expression(Box::new(call("zb_fiber_free", vec![r#gen], Ty::None, span))),
        Type::Unknown,
        span,
    )
}

/// `zb_release_caught(caught)`: the exception's instance and box freed.
/// Whether the library function `name` calls back into the program: a
/// function value it is handed, or an ordering hook of the elements it
/// sorts. What the program raises there is pending when it returns.
fn calls_back(name: &str) -> bool {
    if matches!(
        name,
        "zb_list_map1"
            | "zb_list_keys"
            | "zb_list_map2"
            | "zb_list_filter"
            | "zb_list_reduce"
            | "zb_list_reduce_first"
            | IN_PLACE_HOOK
            | NE_HOOK
    ) || name.starts_with("zb_list_sort_by_")
    {
        return true;
    }
    name.strip_prefix("zb_list_sort_")
        .is_some_and(|suffix| !matches!(suffix, "i64" | "f64" | "str") && !is_array_storage(suffix))
}

/// Whether `suffix` names an array storage kind, whose elements are numbers.
fn is_array_storage(suffix: &str) -> bool {
    zyntax_builtins::Kind::ALL.iter().any(|k| {
        k.suffix() == suffix
            && !matches!(k, zyntax_builtins::Kind::Ptr | zyntax_builtins::Kind::Any)
    })
}

fn release_caught(caught: InternedString, span: Span) -> Stmt {
    TypedNode::new(
        TypedStatement::Expression(Box::new(call(
            "zb_release_caught",
            vec![var(caught, Ty::Object, span)],
            Ty::None,
            span,
        ))),
        Type::Unknown,
        span,
    )
}

/// Whether a body's end can be reached: it neither leaves the function
/// on every path nor ends by leaving a loop.
fn falls_through(body: &[py::Stmt]) -> bool {
    !types::terminates(body)
        && !matches!(
            body.last(),
            Some(py::Stmt::Break(_) | py::Stmt::Continue(_))
        )
}

fn parameter(name: &str, ty: Ty, span: Span) -> TypedParameter {
    TypedParameter {
        name: intern(name),
        ty: ir(ty),
        mutability: Mutability::Mutable,
        kind: ParameterKind::Regular,
        default_value: None,
        attributes: dynamic_attribute(ty, span),
        ownership: ownership_of(ty),
        span,
    }
}

/// The `dynamic` attribute on a parameter Python types dynamically: an
/// unannotated parameter is dynamic by the language's rules, not by
/// omission, and the lowering does not warn about it.
pub(crate) fn dynamic_attribute(ty: Ty, span: Span) -> Vec<ParameterAttribute> {
    if matches!(
        ty,
        Ty::Object | Ty::Closure(_) | Ty::Func(_) | Ty::Funcs(_) | Ty::Bound(_) | Ty::Builtin(_)
    ) {
        vec![ParameterAttribute {
            name: intern("dynamic"),
            args: Vec::new(),
            span,
        }]
    } else {
        Vec::new()
    }
}

/// A module function in the shape of a function value: the record is
/// ignored, each argument is unboxed to the declared type, the result
/// is boxed.
/// The name of the dispatcher for a method of `class` that only its
/// subclasses define.
pub(crate) fn abstract_name(class: &str, method: &str) -> String {
    format!("{class}${method}$abstract")
}

/// The name of the function a class is called through as a value.
pub(crate) fn class_adapter_name(class: &str) -> String {
    format!("{class}$value")
}

/// `C$value(env, a0, ...)`: the class constructed from boxed arguments,
/// the instance boxed. What a class is as a value.
pub(crate) fn class_adapter(module: &Module, k: usize) -> TypedFunction {
    let span = Span::new(0, 0);
    let scope = Scope::default();
    let class = &module.classes[k];
    let binder = crate::callables::binder_name(&class.name);
    let bound = module.funcs.get(&binder);
    let sig = bound.cloned().unwrap_or_else(|| constructor_sig(module, k));
    let mut lowerer = Lowerer::new(
        module,
        &class_adapter_name(&class.name),
        sig.clone(),
        Locals::default(),
        &scope,
        Vec::new(),
        HashMap::default(),
    );
    lowerer.guards = false;
    let mut params = vec![parameter("env", Ty::List(Elem::Object), span)];
    let mut args = Vec::new();
    let first_default = sig.params.len() - sig.defaults.iter().flatten().count();
    for (i, (_, ty)) in sig.params.iter().enumerate() {
        let arg = format!("a{i}");
        params.push(parameter(&arg, Ty::Object, span));
        let given = var(intern(&arg), Ty::Object, span);
        let given = if i >= first_default {
            lowerer.or_default(given, RECORD_CELLS_AT + (i - first_default), span)
        } else {
            given
        };
        args.push(lowerer.coerce(
            Val {
                node: given,
                ty: Ty::Object,
            },
            *ty,
        ));
    }
    let instance = match bound {
        Some(sig) => Val {
            node: call(&binder, args, sig.ret, span),
            ty: sig.ret,
        },
        None => Val {
            node: call(&new_name(&class.name), args, Ty::Class(k as u16), span),
            ty: Ty::Class(k as u16),
        },
    };
    let boxed = lowerer.coerce(instance, Ty::Object);
    // What the conversions hold runs ahead of the value.
    let mut statements = std::mem::take(&mut lowerer.hoisted);
    statements.push(TypedNode::new(
        TypedStatement::Return(Some(Box::new(boxed))),
        Type::Unknown,
        span,
    ));
    TypedFunction {
        name: intern(&class_adapter_name(&class.name)),
        annotations: Vec::new(),
        effects: Vec::new(),
        with_handlers: Vec::new(),
        type_params: Vec::new(),
        params,
        return_type: ir(Ty::Object),
        body: Some(TypedBlock { statements, span }),
        visibility: Visibility::Public,
        is_async: false,
        is_fiber: false,
        is_pure: false,
        is_external: false,
        calling_convention: zyntax_typed_ast::type_registry::CallingConvention::Default,
        link_name: None,
        module: None,
    }
}

pub(crate) fn adapter(module: &Module, name: &str, sig: &Sig) -> TypedFunction {
    let span = Span::new(0, 0);
    let scope = Scope::default();
    let mut lowerer = Lowerer::new(
        module,
        name,
        Sig {
            ret: Ty::Object,
            ..sig.clone()
        },
        Locals::default(),
        &scope,
        Vec::new(),
        HashMap::default(),
    );
    lowerer.guards = false;
    let mut params = vec![parameter("env", Ty::List(Elem::Object), span)];
    let mut args = Vec::new();
    let first_default = sig.params.len() - sig.defaults.iter().flatten().count();
    for (i, (_, ty)) in sig.params.iter().enumerate() {
        let arg = format!("a{i}");
        params.push(parameter(&arg, Ty::Object, span));
        let given = var(intern(&arg), Ty::Object, span);
        // An argument left out takes the default kept in the record.
        let given = if i >= first_default {
            lowerer.or_default(given, RECORD_CELLS_AT + (i - first_default), span)
        } else {
            given
        };
        args.push(lowerer.coerce(
            Val {
                node: given,
                ty: Ty::Object,
            },
            *ty,
        ));
    }
    // A generator function's value starts its fiber, as a call does.
    let result = if let Ty::Gen(_) = sig.ret {
        lowerer.start_generator(name, sig, args, Vec::new(), span)
    } else {
        Val {
            node: call(name, args, sig.ret, span),
            ty: sig.ret,
        }
    };
    let value = if sig.ret == Ty::None {
        lowerer.hoisted.push(TypedNode::new(
            TypedStatement::Expression(Box::new(result.node)),
            Type::Unknown,
            span,
        ));
        Val {
            node: node(TypedExpression::Literal(TypedLiteral::Null), Ty::None, span),
            ty: Ty::None,
        }
    } else {
        result
    };
    let boxed = lowerer.coerce(value, Ty::Object);
    // What the conversions hold runs ahead of the value.
    let mut statements = std::mem::take(&mut lowerer.hoisted);
    statements.push(TypedNode::new(
        TypedStatement::Return(Some(Box::new(boxed))),
        Type::Unknown,
        span,
    ));
    TypedFunction {
        name: intern(&adapter_name(name)),
        annotations: Vec::new(),
        effects: Vec::new(),
        with_handlers: Vec::new(),
        type_params: Vec::new(),
        params,
        return_type: ir(Ty::Object),
        body: Some(TypedBlock { statements, span }),
        visibility: Visibility::Public,
        is_async: false,
        is_fiber: false,
        is_pure: false,
        is_external: false,
        calling_convention: zyntax_typed_ast::type_registry::CallingConvention::Default,
        link_name: None,
        module: None,
    }
}

/// The instance `spec` as a call of its item's own function: each
/// argument as the item's parameter, the result as the instance's,
/// checked for a raise as any call is. What stands for an instance
/// whose body does not lower against its types. The instance's trusted
/// variant, where it has one, the same. Each with what its lowering
/// found about its raising.
pub(crate) fn forwarders(
    module: &Module,
    spec: &types::SpecInfo,
    item_sig: &Sig,
) -> Vec<(TypedFunction, types::RaiseFact)> {
    let span = Span::new(0, 0);
    let mut names = vec![spec.name.clone()];
    if module.trusted.contains(&spec.name) {
        names.push(types::trusted_name(&spec.name));
    }
    names
        .into_iter()
        .map(|name| {
            let scope = Scope::default();
            let mut lowerer = Lowerer::new(
                module,
                &name,
                spec.sig.clone(),
                Locals::default(),
                &scope,
                Vec::new(),
                HashMap::default(),
            );
            let mut params = Vec::new();
            let mut args = Vec::new();
            for ((p, ty), (_, item_ty)) in spec.sig.params.iter().zip(&item_sig.params) {
                params.push(parameter(p, *ty, span));
                args.push(lowerer.coerce(
                    Val {
                        node: var(intern(p), *ty, span),
                        ty: *ty,
                    },
                    *item_ty,
                ));
            }
            let result = Val {
                node: call(&spec.item, args, item_sig.ret, span),
                ty: item_sig.ret,
            };
            let held = lowerer.guard_named(result, &spec.item, span);
            let mut statements = std::mem::take(&mut lowerer.hoisted);
            if spec.sig.ret == Ty::None {
                statements.push(TypedNode::new(
                    TypedStatement::Expression(Box::new(held.node)),
                    Type::Unknown,
                    span,
                ));
                statements.push(TypedNode::new(
                    TypedStatement::Return(None),
                    Type::Unknown,
                    span,
                ));
            } else {
                let value = lowerer.coerce(held, spec.sig.ret);
                statements.append(&mut lowerer.hoisted);
                statements.push(TypedNode::new(
                    TypedStatement::Return(Some(Box::new(value))),
                    Type::Unknown,
                    span,
                ));
            }
            let fact = lowerer.raise_fact();
            let function = TypedFunction {
                name: intern(&name),
                annotations: vec![strict_fp_annotation(span)],
                effects: Vec::new(),
                with_handlers: Vec::new(),
                type_params: Vec::new(),
                params,
                return_type: ir(spec.sig.ret),
                body: Some(TypedBlock { statements, span }),
                visibility: Visibility::Public,
                is_async: false,
                is_fiber: false,
                is_pure: false,
                is_external: false,
                calling_convention: zyntax_typed_ast::type_registry::CallingConvention::Default,
                link_name: None,
                module: None,
            };
            (function, fact)
        })
        .collect()
}

pub(crate) fn unsupported<T>(what: impl Into<String>, at: &impl Ranged) -> Result<T> {
    Err(Error::unsupported(what.into(), at))
}

/// One function's lowering state.
pub(crate) struct Lowerer<'m> {
    pub(crate) module: &'m Module,
    /// The function's name, which nested functions prefix theirs with.
    name: String,
    pub(crate) sig: Sig,
    locals: Locals,
    /// Names already bound in emission order, so the first sight of a
    /// name is its `let` and later ones are assignments.
    bound: Vec<InternedString>,
    temps: usize,
    /// How many results of nested library calls were held.
    held: usize,
    /// The ints each variable may hold, where less than any.
    pub(crate) ranges: HashMap<InternedString, crate::overflow::Range>,
    /// The operators whose int result may wrap, by place.
    pub(crate) wraps: HashSet<ruff_text_size::TextRange>,
    /// Whether the arithmetic about to be lowered may wrap.
    wrapping: bool,
    /// Compiler names for comprehension targets, scoped to their expression.
    comp_symbols: HashMap<String, InternedString>,
    /// Statements an expression needs run before the statement it is
    /// part of: a comprehension's loop, which the IR cannot hold inside
    /// an expression. Drained in front of each statement.
    pub(crate) hoisted: Vec<Stmt>,
    /// Class-typed variables known not to be None where the lowering
    /// stands: assigned from a constructor, or checked since. A
    /// compound statement keeps only those it does not assign.
    nonnull: HashSet<InternedString>,
    /// Parameters the body assigns somewhere: what the caller passed is
    /// not what they hold from then on, so neither `self` nor a trusted
    /// instance parameter is one once the body assigns it.
    reassigned_params: HashSet<InternedString>,
    /// See [`Typer::none_params`].
    none_params: HashSet<String>,
    /// Variables that hold an instance for the whole function: assigned
    /// a constructor's result before anything reads them, and assigned
    /// nothing else anywhere; see [`Self::always_instances`].
    always_instance: HashSet<InternedString>,
    /// Fields `v.f` of a known instance `v` known not to be None where
    /// the lowering stands, from a test the control flow has settled.
    /// Cleared with `nonnull`, at any call (which may store to the
    /// field), and at a store to a field of that name.
    nonnull_fields: HashSet<(InternedString, String)>,
    /// Whether the attribute store being lowered goes past `__setattr__`.
    raw_store: bool,
    /// Whether this is the variant of the function that takes its
    /// instance-typed parameters to be instances; see
    /// [`types::trusted_name`].
    pub(crate) trusted: bool,
    /// How many cells the record of this lifted function holds before
    /// the defaults of its parameters.
    defaults_after_cells: usize,
    /// Variables shared with nested functions. Each lives in a
    /// one-element list, the cell, that every function using it holds.
    cells: HashMap<String, InternedString>,
    /// The enclosing function's variables this one uses, in the order
    /// their cells sit in the function record after code and arity.
    captured: Vec<String>,
    /// The types of the captured variables, as the owner has them.
    captured_types: HashMap<String, Ty>,
    /// The class whose method this is, for `super()`.
    pub(crate) class: Option<usize>,
    /// How control leaves when an exception is pending: out of the
    /// innermost loop when inside a `try`, out of the function otherwise.
    escapes: Vec<Escape>,
    /// Whether the statement being lowered emitted a pending check, so a
    /// loop containing it re-checks once the loop is left.
    raised: bool,
    /// The value being unpacked is a `range()`, which gives no count
    /// when it has too many values.
    unpacking_range: bool,
    /// Whether this function raises anywhere itself: a `raise`, or a
    /// check after anything but a call to a function of the program.
    /// Those calls are listed in `raise_callees` instead, and the
    /// function raises only if one of them does; see
    /// [`types::RaiseFact`].
    pub(crate) may_raise_own: bool,
    pub(crate) raise_callees: BTreeSet<String>,
    /// The variable holding the exception being handled, for a bare
    /// `raise`.
    caught: Option<InternedString>,
    /// The `try` bodies being lowered, innermost last. A `return`,
    /// `break` or `continue` inside one records what it wants in the
    /// body's flag and leaves the body; the flag is acted on after
    /// `finally`.
    try_ctls: Vec<TryCtl>,
    /// The innermost loop's `else` flag, if it has an `else` suite.
    loop_elses: Vec<Option<InternedString>>,
    /// The `else` flag of the `for` about to be lowered, which its body
    /// takes as it enters the loop.
    for_else: Option<InternedString>,
    /// This lowerer builds a dispatcher, which asks by lowering a method
    /// call whether a type has the method.
    pub(crate) probing: bool,
    /// The loop being lowered is the one of an iterator of a builtin,
    /// which goes on after its source raises.
    resuming: bool,
    /// The `except` clauses being lowered that release their exception
    /// on the way out, innermost last.
    handler_ctls: Vec<HandlerCtl>,
    /// Whether the statement being lowered recorded such a flag, so a
    /// loop containing it leaves again once the loop is left.
    redirected: bool,
    /// Whether this function yields: it lowers to a fiber of dynamic
    /// values, and `return` ends it.
    is_generator: bool,
    /// Whether a checked read this lowerer emits is followed by its
    /// pending check. A lowerer building a function by hand drains no
    /// hoisted statements; its callers check after calling it.
    pub(crate) guards: bool,
    /// Above zero while boxing into a cell or a generator's environment,
    /// which only this program's code reads back, as the type it was:
    /// such a box does not hold an instance as a dynamic value.
    in_env: u32,
    /// Whether the function carries its parameters' defaults. Every
    /// call the lowering makes fills a default at the call site; an
    /// instance made for other argument types than a default's does
    /// not carry it, since the default may not be one of them.
    pub(crate) callee_defaults: bool,
}

/// One `try` body's control flag: 0 fell through, 1 return, 2 break,
/// 3 continue.
struct TryCtl {
    flag: InternedString,
    /// Where a `return` inside the body parks its value.
    ret: Option<InternedString>,
    /// How many loops of the body's own the statement being lowered is
    /// inside; a `break` at depth 0 is the body's to redirect.
    loop_depth: usize,
}

/// One `except` clause that keeps nothing of its exception, which is
/// released wherever control leaves the clause.
struct HandlerCtl {
    /// The variable holding the caught exception.
    caught: InternedString,
    /// How many loops of the clause's own the statement being lowered
    /// is inside, a `try` body's single pass counted as one: an exit
    /// from a loop at depth 0 leaves the clause.
    loop_depth: usize,
}

/// Where a pending exception sends control.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Escape {
    /// Return a placeholder from the function; the caller checks.
    Return,
    /// Leave the innermost loop: a `try` body's own loop, or a loop
    /// inside it, whose following check leaves the next.
    Break,
}

pub(crate) use crate::policy::PENDING;

/// The function record's fixed prefix: code address and arity.
const RECORD_CELLS_AT: usize = 2;

/// What unpacking None raises, ahead of iterating it.
const UNPACK_NONE: &str = "cannot unpack non-iterable NoneType object";

impl<'m> Lowerer<'m> {
    pub(crate) fn new(
        module: &'m Module,
        name: &str,
        sig: Sig,
        locals: Locals,
        scope: &Scope,
        captured: Vec<String>,
        captured_types: HashMap<String, Ty>,
    ) -> Self {
        let bound = sig.params.iter().map(|(n, _)| intern(n)).collect();
        let is_generator = matches!(sig.ret, Ty::Gen(_));
        // A variable a nested function reads or assigns is shared
        // through a cell, as is everything captured from further out.
        let mut cells: BTreeSet<String> = captured.iter().cloned().collect();
        for (_, child) in &scope.children {
            for n in &child.free {
                let own = scope.bound.contains(n)
                    || sig.params.iter().any(|(p, _)| p == n)
                    || captured.contains(n);
                // A module variable the module's functions read is the
                // global they read, not a cell of the body that sets it.
                let global = module.globals.contains_key(n)
                    && !locals.vars.contains_key(n)
                    && !captured.contains(n);
                // The module's body binds its functions, which are no cells.
                let function = name == crate::ENTRY && module.funcs.contains_key(n);
                if own && !global && !function {
                    cells.insert(n.clone());
                }
            }
        }
        // Assigned by this body, or shared with a nested one that may.
        let reassigned_params = sig
            .params
            .iter()
            .filter(|(n, _)| scope.bound.contains(n) || cells.contains(n))
            .map(|(n, _)| intern(n))
            .collect();
        let none_params = types::none_params(&sig, scope);
        Self {
            module,
            name: name.to_string(),
            none_params,
            sig,
            locals,
            bound,
            temps: 0,
            held: 0,
            ranges: HashMap::default(),
            wraps: HashSet::default(),
            wrapping: false,
            comp_symbols: HashMap::default(),
            hoisted: Vec::new(),
            nonnull: HashSet::default(),
            reassigned_params,
            always_instance: HashSet::default(),
            nonnull_fields: HashSet::default(),
            raw_store: false,
            trusted: false,
            defaults_after_cells: 0,
            guards: true,
            in_env: 0,
            callee_defaults: true,
            cells: cells
                .into_iter()
                .map(|n| {
                    let cell = intern(&format!("{n}$cell"));
                    (n, cell)
                })
                .collect(),
            captured,
            captured_types,
            class: None,
            escapes: vec![Escape::Return],
            raised: false,
            unpacking_range: false,
            may_raise_own: false,
            raise_callees: BTreeSet::new(),
            caught: None,
            try_ctls: Vec::new(),
            loop_elses: Vec::new(),
            for_else: None,
            resuming: false,
            probing: false,
            handler_ctls: Vec::new(),
            redirected: false,
            is_generator,
        }
    }

    /// `return value`, or the `try` body's way of recording one.
    /// The None a body returns when control reaches its end.
    fn body_end(&mut self, body: &[py::Stmt], span: Span, out: &mut Vec<Stmt>) {
        let ret = self.sig.ret;
        if self.is_generator || ret == Ty::None || types::terminates(body) {
            return;
        }
        let none = node(TypedExpression::Literal(TypedLiteral::Null), Ty::None, span);
        let none = self.coerce(
            Val {
                node: none,
                ty: Ty::None,
            },
            ret,
        );
        out.append(&mut self.hoisted);
        self.emit_return(Some(none), span, out);
    }

    fn emit_return(&mut self, value: Option<Node>, span: Span, out: &mut Vec<Stmt>) {
        if let Some(ctl) = self.try_ctls.last() {
            let flag = ctl.flag;
            if let (Some(slot), Some(v)) = (ctl.ret, value) {
                out.push(TypedNode::new(
                    TypedStatement::Expression(Box::new(binary(
                        BinaryOp::Assign,
                        var(slot, self.sig.ret, span),
                        v,
                        Ty::None,
                        span,
                    ))),
                    Type::Unknown,
                    span,
                ));
            }
            // The body's pass is left; the return itself happens after
            // the `try`, where the clauses outside the body are left.
            self.release_left_handlers(false, span, out);
            self.set_flag_and_leave(flag, 1, span, out);
            return;
        }
        // The value is computed while the exception is still there.
        let value = match value {
            Some(v) if !self.handler_ctls.is_empty() => Some(
                self.hold(
                    Val {
                        node: v,
                        ty: self.sig.ret,
                    },
                    out,
                    span,
                )
                .node,
            ),
            other => other,
        };
        self.release_left_handlers(true, span, out);
        out.push(TypedNode::new(
            TypedStatement::Return(value.map(Box::new)),
            Type::Unknown,
            span,
        ));
    }

    /// Release the exceptions of the `except` clauses an exit leaves:
    /// every one for a return, else those the loop being left encloses.
    fn release_left_handlers(&mut self, all: bool, span: Span, out: &mut Vec<Stmt>) {
        for ctl in &self.handler_ctls {
            if all || ctl.loop_depth == 0 {
                out.push(release_caught(ctl.caught, span));
            }
        }
    }

    /// `break` or `continue` (`code` 2 or 3), or the `try` body's way of
    /// recording one when the loop it means is outside the body.
    fn emit_loop_exit(&mut self, code: i64, span: Span, out: &mut Vec<Stmt>) {
        self.release_left_handlers(false, span, out);
        if let Some(ctl) = self.try_ctls.last()
            && ctl.loop_depth == 0
        {
            let flag = ctl.flag;
            self.set_flag_and_leave(flag, code, span, out);
            return;
        }
        if code == 2
            && let Some(Some(flag)) = self.loop_elses.last()
        {
            out.push(TypedNode::new(
                TypedStatement::Expression(Box::new(binary(
                    BinaryOp::Assign,
                    var(*flag, Ty::Bool, span),
                    node(
                        TypedExpression::Literal(TypedLiteral::Bool(false)),
                        Ty::Bool,
                        span,
                    ),
                    Ty::None,
                    span,
                ))),
                Type::Unknown,
                span,
            ));
        }
        let st = if code == 2 {
            TypedStatement::Break(None)
        } else {
            TypedStatement::Continue
        };
        out.push(TypedNode::new(st, Type::Unknown, span));
    }

    fn set_flag_and_leave(
        &mut self,
        flag: InternedString,
        code: i64,
        span: Span,
        out: &mut Vec<Stmt>,
    ) {
        out.push(TypedNode::new(
            TypedStatement::Expression(Box::new(binary(
                BinaryOp::Assign,
                var(flag, Ty::Int, span),
                int_lit(code, span),
                Ty::None,
                span,
            ))),
            Type::Unknown,
            span,
        ));
        out.push(TypedNode::new(
            TypedStatement::Break(None),
            Type::Unknown,
            span,
        ));
        self.redirected = true;
    }

    /// Lower a loop body that sits inside a `try`, counting the loop so
    /// a `break` inside it is the loop's own.
    fn in_loop<T>(&mut self, f: impl FnOnce(&mut Self) -> T) -> T {
        let flag = self.for_else.take();
        self.in_loop_else(flag, f)
    }

    fn in_loop_else<T>(
        &mut self,
        else_flag: Option<InternedString>,
        f: impl FnOnce(&mut Self) -> T,
    ) -> T {
        self.loop_elses.push(else_flag);
        if let Some(ctl) = self.try_ctls.last_mut() {
            ctl.loop_depth += 1;
        }
        let r = self.in_handler_loop(f);
        if let Some(ctl) = self.try_ctls.last_mut() {
            ctl.loop_depth -= 1;
        }
        self.loop_elses.pop();
        r
    }

    /// Lower a loop body, or a `try` body's single pass, counting it
    /// for every `except` clause it sits in.
    fn in_handler_loop<T>(&mut self, f: impl FnOnce(&mut Self) -> T) -> T {
        for ctl in &mut self.handler_ctls {
            ctl.loop_depth += 1;
        }
        let r = f(self);
        for ctl in &mut self.handler_ctls {
            ctl.loop_depth -= 1;
        }
        r
    }

    /// Whether an exception is pending.
    fn pending(&self, span: Span) -> Node {
        // No exception is the null dynamic value, so the check is a
        // load and a compare.
        binary(
            BinaryOp::Ne,
            var(intern(PENDING), Ty::Object, span),
            node(
                TypedExpression::Literal(TypedLiteral::Null),
                Ty::Object,
                span,
            ),
            Ty::Bool,
            span,
        )
    }

    /// `py$exc = value`.
    fn set_pending(&mut self, value: Node, span: Span) -> Stmt {
        self.may_raise_own = true;
        TypedNode::new(
            TypedStatement::Expression(Box::new(binary(
                BinaryOp::Assign,
                var(intern(PENDING), Ty::Object, span),
                value,
                Ty::None,
                span,
            ))),
            Type::Unknown,
            span,
        )
    }

    /// Leave, the way the current context leaves, releasing the
    /// exceptions of the `except` clauses left on the way.
    fn escape_into(&mut self, span: Span, out: &mut Vec<Stmt>) {
        let how = self.escapes.last().copied().unwrap_or(Escape::Return);
        self.release_left_handlers(how == Escape::Return, span, out);
        if self.is_generator && how == Escape::Return {
            self.module.generators_raise.set(true);
            out.push(expression_stmt(
                call(crate::classes::LEAVE_GENERATOR, Vec::new(), Ty::None, span),
                span,
            ));
        }
        let st = match how {
            Escape::Break => TypedStatement::Break(None),
            Escape::Return => TypedStatement::Return(self.placeholder(span).map(Box::new)),
        };
        out.push(TypedNode::new(st, Type::Unknown, span));
    }

    /// The value a function returns when it leaves with an exception
    /// pending, which its caller never reads.
    fn placeholder(&mut self, span: Span) -> Option<Node> {
        if self.is_generator {
            return None;
        }
        if self.sig.ret == Ty::None {
            return None;
        }
        Some(self.zero_of(self.sig.ret, span))
    }

    /// A value of `ty` that stands for nothing: what a variable holds
    /// before the branch that assigns it runs.
    pub(crate) fn zero_of(&mut self, ty: Ty, span: Span) -> Node {
        match ty {
            Ty::Int => int_lit(0, span),
            Ty::Float => node(
                TypedExpression::Literal(TypedLiteral::Float(0.0)),
                Ty::Float,
                span,
            ),
            Ty::Bool => node(
                TypedExpression::Literal(TypedLiteral::Bool(false)),
                Ty::Bool,
                span,
            ),
            Ty::Str => str_lit("", span),
            Ty::Object
            | Ty::Unknown
            | Ty::Closure(_)
            | Ty::Func(_)
            | Ty::Funcs(_)
            | Ty::Bound(_)
            | Ty::Builtin(_) => {
                let none = Val {
                    node: node(TypedExpression::Literal(TypedLiteral::Null), Ty::None, span),
                    ty: Ty::None,
                };
                self.coerce(none, Ty::Object)
            }
            // A tuple is a value struct: each field's nothing.
            Ty::Tuple(k) => {
                let fields = types::tuple_shape(k)
                    .into_iter()
                    .map(|elem| self.zero_of(tuple_field_storage(elem.settled()), span))
                    .collect();
                tuple_value(fields, ty, span)
            }
            // A tuple or None's nothing is None.
            Ty::MaybeTuple(k) => {
                let tuple = self.zero_of(Ty::Tuple(k), span);
                tuple_value(vec![int_lit(0, span), tuple], ty, span)
            }
            // A run-time number's nothing is None's parts.
            Ty::Num(_) => {
                let none = Val {
                    node: node(TypedExpression::Literal(TypedLiteral::Null), Ty::None, span),
                    ty: Ty::None,
                };
                self.coerce_to_num(none, ty)
            }
            other => cast(int_lit(0, span), other, span),
        }
    }

    /// A value one of two branches computes, when a branch has statements
    /// of its own to run first. Those cannot sit in a block expression (a
    /// loop there is not lowered), so the choice is an `if` statement
    /// assigning a temp, appended to `out`, and the value is the temp.
    pub(crate) fn conditional_value(
        &mut self,
        condition: Node,
        then: (Vec<Stmt>, Node),
        otherwise: (Vec<Stmt>, Node),
        ty: Ty,
        span: Span,
        out: &mut Vec<Stmt>,
    ) -> Node {
        let t = self.temp();
        let initial = self.zero_of(ty, span);
        out.push(TypedNode::new(
            TypedStatement::Let(TypedLet {
                name: t,
                ty: ir(ty),
                mutability: Mutability::Mutable,
                initializer: Some(Box::new(initial)),
                span,
            }),
            Type::Unknown,
            span,
        ));
        let assign = |value: Node| {
            TypedNode::new(
                TypedStatement::Expression(Box::new(binary(
                    BinaryOp::Assign,
                    var(t, ty, span),
                    value,
                    Ty::None,
                    span,
                ))),
                Type::Unknown,
                span,
            )
        };
        let (mut then_statements, then_value) = then;
        then_statements.push(assign(then_value));
        let (mut else_statements, else_value) = otherwise;
        else_statements.push(assign(else_value));
        out.push(TypedNode::new(
            TypedStatement::If(TypedIf {
                condition: Box::new(condition),
                then_block: TypedBlock {
                    statements: then_statements,
                    span,
                },
                else_block: Some(TypedBlock {
                    statements: else_statements,
                    span,
                }),
                span,
            }),
            Type::Unknown,
            span,
        ));
        var(t, ty, span)
    }

    /// `if <pending> { <escape> }`.
    pub(crate) fn pending_check(&mut self, span: Span) -> Stmt {
        self.raised = true;
        self.may_raise_own = true;
        let cond = self.pending(span);
        let mut leave = Vec::new();
        self.escape_into(span, &mut leave);
        TypedNode::new(
            TypedStatement::If(TypedIf {
                condition: Box::new(cond),
                then_block: TypedBlock {
                    statements: leave,
                    span,
                },
                else_block: None,
                span,
            }),
            Type::Unknown,
            span,
        )
    }

    /// An owned host-object word, returning from this function on failure.
    fn guard_host_word(&mut self, value: Val, span: Span) -> Val {
        let mut pre = Vec::new();
        let held = self.hold(value, &mut pre, span);
        self.raised = true;
        self.may_raise_own = true;
        let mut fail = vec![TypedNode::new(
            TypedStatement::Expression(Box::new(call(
                "zb_foreign_raise_reported",
                Vec::new(),
                Ty::None,
                span,
            ))),
            Type::Unknown,
            span,
        )];
        self.escape_into(span, &mut fail);
        pre.push(TypedNode::new(
            TypedStatement::If(TypedIf {
                condition: Box::new(binary(
                    BinaryOp::Eq,
                    held.node.clone(),
                    int_lit(0, span),
                    Ty::Bool,
                    span,
                )),
                then_block: TypedBlock {
                    statements: fail,
                    span,
                },
                else_block: None,
                span,
            }),
            Type::Unknown,
            span,
        ));
        self.hoisted.extend(pre);
        held
    }

    /// [`Self::guard`] for a call to function `name` of the program: no
    /// check when the function is known not to raise, and otherwise a
    /// check attributed to the callee rather than to this function.
    fn guard_named(&mut self, v: Val, name: &str, span: Span) -> Val {
        if self.module.non_raising.contains(name) {
            return v;
        }
        self.raise_callees.insert(name.to_string());
        let own = self.may_raise_own;
        let held = self.guard(v, span);
        self.may_raise_own = own;
        held
    }

    /// What this function's lowering found about its raising, for the
    /// module-wide fixed point.
    pub(crate) fn raise_fact(&self) -> types::RaiseFact {
        types::RaiseFact {
            own: self.may_raise_own,
            callees: self.raise_callees.clone(),
        }
    }

    /// A value from a call that may have raised: held, then checked
    /// before anything uses it.
    pub(crate) fn guard(&mut self, v: Val, span: Span) -> Val {
        let mut pre = Vec::new();
        let held = if v.ty == Ty::None {
            pre.push(TypedNode::new(
                TypedStatement::Expression(Box::new(v.node)),
                Type::Unknown,
                span,
            ));
            Val {
                node: node(TypedExpression::Literal(TypedLiteral::Null), Ty::None, span),
                ty: Ty::None,
            }
        } else {
            self.hold(v, &mut pre, span)
        };
        pre.push(self.pending_check(span));
        self.hoisted.extend(pre);
        held
    }

    /// `raise Class(message)` built here: pending set, control leaving.
    pub(crate) fn raise_named(
        &mut self,
        class: &str,
        message: Node,
        span: Span,
        out: &mut Vec<Stmt>,
    ) {
        if !self.module.class_index.contains_key(class) {
            return;
        }
        // The instance is built and left pending by a cold function, so
        // the path here is an error path to everything downstream: not
        // inlined into, and compiled only if it runs.
        self.module.raisers.borrow_mut().insert(class.to_string());
        out.push(TypedNode::new(
            TypedStatement::Expression(Box::new(call(
                &types::raiser_name(class),
                vec![message],
                Ty::None,
                span,
            ))),
            Type::Unknown,
            span,
        ));
        self.may_raise_own = true;
        self.raised = true;
        self.escape_into(span, out);
    }

    /// The class and arguments of `raise C` or `raise C(a, b)` for a `C`
    /// whose instances one cold function makes.
    fn plain_raise<'e>(&self, e: &'e py::Expr) -> Option<(usize, &'e [py::Expr])> {
        let (name, args) = match e {
            py::Expr::Name(n) => (n, &[][..]),
            py::Expr::Call(c) if c.arguments.keywords.is_empty() => {
                let py::Expr::Name(n) = &*c.func else {
                    return None;
                };
                // The arguments of an exception arrive packed.
                let [py::Expr::Tuple(packed)] = &c.arguments.args[..] else {
                    return None;
                };
                (n, &packed.elts[..])
            }
            _ => return None,
        };
        let name = name.id.as_str();
        let &k = self.module.class_index.get(name)?;
        let plain = !self.locals.vars.contains_key(name)
            && !args.iter().any(|a| matches!(a, py::Expr::Starred(_)))
            && crate::classes::is_plain_exception(self.module, k);
        plain.then_some((k, args))
    }

    /// Raise the plain exception `k` of `args` through a cold call, so a
    /// function that raises stays as small as its other paths.
    fn raise_plain(
        &mut self,
        k: usize,
        args: &[py::Expr],
        span: Span,
        out: &mut Vec<Stmt>,
    ) -> Result<()> {
        let mut values = Vec::with_capacity(args.len());
        for a in args {
            let v = self.expr(a)?;
            values.push(if args.len() > 1 {
                self.hold_ahead(v, span)
            } else {
                v
            });
        }
        // Its raiser takes no text for no argument.
        let class = self.module.classes[k].name.to_string();
        if let [v] = &values[..]
            && v.ty == Ty::Str
            && !crate::classes::raises_silently(&class)
        {
            self.raise_named(&class, v.node.clone(), span, out);
            return Ok(());
        }
        out.append(&mut self.hoisted);
        out.push(if values.is_empty() {
            crate::classes::raise_bare(k, span)
        } else {
            let list = self.list_of(values, Elem::Object, span);
            let args = call("zb_box_tuple", vec![list], Ty::Object, span);
            crate::classes::raise_plain(k, args, span)
        });
        self.may_raise_own = true;
        self.raised = true;
        self.escape_into(span, out);
        Ok(())
    }

    /// An instance of the exception class `k` holding the tuple `args`,
    /// boxed. `text` is for a class that takes one besides: what a
    /// library error said.
    pub(crate) fn new_exception(&mut self, k: usize, args: Node, text: Node, span: Span) -> Node {
        let class = &self.module.classes[k].name;
        let takes_text = self
            .module
            .method_sig(k, "__init__")
            .is_some_and(|(sig, _)| sig.params.len() > 2);
        let mut given = vec![args];
        if takes_text {
            given.push(text);
        }
        let instance = Val {
            node: call(&new_name(class), given, Ty::Class(k as u16), span),
            ty: Ty::Class(k as u16),
        };
        self.coerce(instance, Ty::Object)
    }

    /// `raise Class(*args)` of values the program computed.
    fn raise_with(&mut self, class: &str, args: Vec<Val>, span: Span, out: &mut Vec<Stmt>) {
        let k = self.module.class_index[class];
        let list = self.list_of(args, Elem::Object, span);
        let args = call("zb_box_tuple", vec![list], Ty::Object, span);
        let boxed = self.new_exception(k, args, str_lit("", span), span);
        out.push(self.set_pending(boxed, span));
        self.raised = true;
        self.escape_into(span, out);
    }

    /// An expression Python always raises at: the operands are
    /// evaluated for their effects, the exception is raised, and the
    /// value stands for nothing.
    pub(crate) fn raised_value(
        &mut self,
        operands: Vec<Node>,
        class: &str,
        message: &str,
        ty: Ty,
        span: Span,
    ) -> Node {
        let mut pre: Vec<Stmt> = operands
            .into_iter()
            .map(|n| TypedNode::new(TypedStatement::Expression(Box::new(n)), Type::Unknown, span))
            .collect();
        self.raise_named(class, str_lit(message, span), span, &mut pre);
        self.hoisted.extend(pre);
        self.zero_of(ty, span)
    }

    /// The test of a read some path reaches with the variable unbound.
    fn check_bound(&mut self, n: &py::ExprName, span: Span) -> Result<()> {
        let Some(check) = crate::unbound::check_of(n) else {
            return Ok(());
        };
        let flag = check.flag();
        if self.comp_symbols.contains_key(n.id.as_str()) || !self.is_visible(&flag) {
            return Ok(());
        }
        let bound = self
            .expr_unchecked(&py::Expr::Name(py::ExprName {
                node_index: Default::default(),
                range: n.range,
                id: py::name::Name::new(flag),
                ctx: py::ExprContext::Load,
            }))?
            .node;
        let unbound = node(
            TypedExpression::Unary(TypedUnary {
                op: UnaryOp::Not,
                operand: Box::new(bound),
            }),
            Ty::Bool,
            span,
        );
        let mut pre = Vec::new();
        self.raise_if(
            unbound,
            check.kind.class(),
            &check.kind.message(&check.shown),
            span,
            &mut pre,
        );
        self.hoisted.extend(pre);
        Ok(())
    }

    /// The variables of this body that may be read unbound, each holding a
    /// value that stands for nothing until it is bound.
    fn flagged_locals(&mut self, span: Span) -> Vec<Stmt> {
        let mut names: Vec<(String, Ty)> = self
            .locals
            .vars
            .iter()
            .filter(|(name, _)| {
                !crate::unbound::is_flag(name)
                    && !self.cells.contains_key(*name)
                    && !self.is_global(name)
                    && !self.bound.contains(&intern(name))
                    && crate::unbound::flag_of(name, |f| self.locals.vars.contains_key(f)).is_some()
            })
            .map(|(name, ty)| (name.clone(), *ty))
            .collect();
        names.sort_by(|a, b| a.0.cmp(&b.0));
        let mut out = Vec::new();
        for (name, ty) in names {
            let value = self.zero_of(ty, span);
            let name = intern(&name);
            self.bound.push(name);
            out.append(&mut self.hoisted);
            out.push(TypedNode::new(
                TypedStatement::Let(TypedLet {
                    name,
                    ty: ir(ty),
                    mutability: Mutability::Mutable,
                    initializer: Some(Box::new(value)),
                    span,
                }),
                Type::Unknown,
                span,
            ));
        }
        out
    }

    /// A divisor checked against zero ahead of its division: a zero
    /// raises ZeroDivisionError(`message`). A non-zero literal needs no
    /// check. `ty` is the divisor's type, Int or Float.
    pub(crate) fn nonzero(&mut self, divisor: Node, ty: Ty, message: &str, span: Span) -> Node {
        if nonzero_literal(&divisor) {
            return divisor;
        }
        let mut pre = Vec::new();
        let held = self.hold(Val { node: divisor, ty }, &mut pre, span);
        let zero = if ty == Ty::Float {
            node(
                TypedExpression::Literal(TypedLiteral::Float(0.0)),
                Ty::Float,
                span,
            )
        } else {
            int_lit(0, span)
        };
        self.raise_if(
            binary(BinaryOp::Eq, held.node.clone(), zero, Ty::Bool, span),
            "ZeroDivisionError",
            message,
            span,
            &mut pre,
        );
        self.hoisted.extend(pre);
        held.node
    }

    /// `if cond: raise Class(message)`, appended to `out`.
    pub(crate) fn raise_if(
        &mut self,
        cond: Node,
        class: &str,
        message: &str,
        span: Span,
        out: &mut Vec<Stmt>,
    ) {
        let mut raise = Vec::new();
        self.raise_named(class, str_lit(message, span), span, &mut raise);
        out.push(TypedNode::new(
            TypedStatement::If(TypedIf {
                condition: Box::new(cond),
                then_block: TypedBlock {
                    statements: raise,
                    span,
                },
                else_block: None,
                span,
            }),
            Type::Unknown,
            span,
        ));
    }

    /// Float `base ** exponent` operands, checked: a zero base raised
    /// to a negative power raises ZeroDivisionError.
    fn zero_to_negative_power(&mut self, base: Node, exponent: Node, span: Span) -> (Node, Node) {
        let mut pre = Vec::new();
        let b = self
            .hold(
                Val {
                    node: base,
                    ty: Ty::Float,
                },
                &mut pre,
                span,
            )
            .node;
        let e = self
            .hold(
                Val {
                    node: exponent,
                    ty: Ty::Float,
                },
                &mut pre,
                span,
            )
            .node;
        let zero = || {
            node(
                TypedExpression::Literal(TypedLiteral::Float(0.0)),
                Ty::Float,
                span,
            )
        };
        let cond = binary(
            BinaryOp::And,
            binary(BinaryOp::Eq, b.clone(), zero(), Ty::Bool, span),
            binary(BinaryOp::Lt, e.clone(), zero(), Ty::Bool, span),
            Ty::Bool,
            span,
        );
        self.raise_if(
            cond,
            "ZeroDivisionError",
            "zero to a negative power",
            span,
            &mut pre,
        );
        self.hoisted.extend(pre);
        (b, e)
    }

    /// An int against a float, compared exactly, or None when converting
    /// the int to float cannot change the answer: a bool, an int literal
    /// within 2^53, or a float literal below 2^53 or not finite.
    fn exact_int_float_compare(
        &mut self,
        op: py::CmpOp,
        left: Val,
        right: Val,
        span: Span,
    ) -> Option<Node> {
        let int_left = match (left.ty, right.ty) {
            (Ty::Int, Ty::Float) => true,
            (Ty::Float, Ty::Int) => false,
            _ => return None,
        };
        let (i, f) = if int_left {
            (&left, &right)
        } else {
            (&right, &left)
        };
        const EXACT: f64 = 9007199254740992.0;
        if int_literal_node(&i.node).is_some_and(|v| (v as f64).abs() <= EXACT) {
            return None;
        }
        let float_literal = match &f.node.node {
            TypedExpression::Literal(TypedLiteral::Float(v)) => Some(*v),
            TypedExpression::Unary(TypedUnary {
                op: UnaryOp::Minus,
                operand,
            }) => match &operand.node {
                TypedExpression::Literal(TypedLiteral::Float(v)) => Some(-*v),
                _ => None,
            },
            _ => None,
        };
        if float_literal.is_some_and(|v| !v.is_finite() || v.abs() < EXACT) {
            return None;
        }
        let mut pre = Vec::new();
        let l = self.hold(left, &mut pre, span).node;
        let r = self.hold(right, &mut pre, span).node;
        let (i, f) = if int_left { (l, r) } else { (r, l) };
        let name = |n: &str| n.to_string();
        // `a op b` as one of the exact helpers, with its operands in the
        // helper's order.
        let (helper, args, negated) = match (op, int_left) {
            (py::CmpOp::Eq, _) => (name("zb_eq_if"), vec![i, f], false),
            (py::CmpOp::NotEq, _) => (name("zb_eq_if"), vec![i, f], true),
            (py::CmpOp::Lt, true) | (py::CmpOp::Gt, false) => (name("zb_lt_if"), vec![i, f], false),
            (py::CmpOp::LtE, true) | (py::CmpOp::GtE, false) => {
                (name("zb_le_if"), vec![i, f], false)
            }
            (py::CmpOp::Lt, false) | (py::CmpOp::Gt, true) => (name("zb_lt_fi"), vec![f, i], false),
            (py::CmpOp::LtE, false) | (py::CmpOp::GtE, true) => {
                (name("zb_le_fi"), vec![f, i], false)
            }
            _ => return None,
        };
        let mut n = call(&helper, args, Ty::Bool, span);
        if negated {
            n = node(
                TypedExpression::Unary(TypedUnary {
                    op: UnaryOp::Not,
                    operand: Box::new(n),
                }),
                Ty::Bool,
                span,
            );
        }
        self.hoisted.extend(pre);
        Some(n)
    }

    fn typer(&self) -> Typer<'_> {
        Typer {
            module: self.module,
            vars: &self.locals.vars,
            outer: &self.captured_types,
            nonnone: None,
            inferring: false,
            none_params: Some(&self.none_params),
        }
    }

    /// [`Self::typer`] with what tests settled where the lowering
    /// stands: for the expression being lowered here and nothing read
    /// elsewhere. A comprehension's own names are typed without them.
    fn typer_here(&self) -> Typer<'_> {
        Typer {
            nonnone: self.comp_symbols.is_empty().then_some(&self.nonnull),
            ..self.typer()
        }
    }

    pub(crate) fn ty_of(&self, e: &py::Expr) -> Ty {
        self.typer().expr(e)
    }

    /// An argument a builtin consumes whole. A generator expression
    /// written there is never seen as a generator: it is built as the
    /// list of its elements, typed by them, since a fiber and a box
    /// per element buy nothing for a value read once and thrown away.
    /// Anything else is lowered as it is.
    fn consumed(&mut self, e: &py::Expr, span: Span) -> Result<Val> {
        if let py::Expr::Generator(g) = e {
            let elem = Elem::of(
                self.typer()
                    .comprehension_elem(&g.generators, &g.elt)
                    .settled(),
            );
            return self.comprehension(&g.generators, Produce::List(elem, &g.elt), span);
        }
        // A tuple held as its list is read as the list.
        let v = self.expr_num(e)?;
        if let Ty::TupleOf(_) = v.ty {
            return Ok(self.tuple_as_list(v));
        }
        Ok(self.boxed_num(v))
    }

    fn var_ty(&self, name: &str) -> Ty {
        self.locals
            .vars
            .get(name)
            .or_else(|| self.captured_types.get(name))
            .or_else(|| self.module.globals.get(name))
            .copied()
            .unwrap_or(Ty::Object)
    }

    /// Whether `name` is a variable this body can read: any kind of
    /// variable, or a parameter.
    fn is_visible(&self, name: &str) -> bool {
        self.is_variable(name)
            || self.bound.contains(&intern(name))
            || self.sig.params.iter().any(|(p, _)| p == name)
    }

    /// Whether nothing binds `name` here: no variable, function, class,
    /// builtin or import.
    fn is_unbound(&self, name: &str) -> bool {
        !self.is_visible(name)
            && !self.module.funcs.contains_key(name)
            && !self.module.class_index.contains_key(name)
            && !types::is_python_builtin(name)
            && self.module.imported_name(name).is_none()
    }

    /// Whether `name` here is the module's variable rather than a local.
    fn is_global(&self, name: &str) -> bool {
        !self.comp_symbols.contains_key(name)
            && !self.locals.vars.contains_key(name)
            && !self.cells.contains_key(name)
            && self.module.globals.contains_key(name)
    }

    /// Whether `name` is a variable of some kind here, as opposed to a
    /// module function or a builtin.
    /// `issubclass(x, y)` for classes named in the source: a class of
    /// the module, or a builtin type; `y` may be a tuple of them.
    fn static_subclass(&self, x: &py::Expr, y: &py::Expr) -> Option<bool> {
        enum Named {
            User(usize),
            Builtin(&'static str),
        }
        const BUILTINS: &[&str] = &[
            "object",
            "int",
            "float",
            "bool",
            "str",
            "bytes",
            "list",
            "tuple",
            "dict",
            "set",
            "frozenset",
        ];
        let named = |e: &py::Expr| -> Option<Named> {
            let py::Expr::Name(n) = e else {
                return None;
            };
            let id = n.id.as_str();
            if self.is_variable(id) {
                return None;
            }
            match self.module.class_index.get(id) {
                Some(k) => Some(Named::User(*k)),
                None => BUILTINS
                    .iter()
                    .find(|b| **b == id)
                    .map(|b| Named::Builtin(b)),
            }
        };
        let derives = |x: &Named, y: &Named| match (x, y) {
            (_, Named::Builtin("object")) => true,
            (Named::User(k), Named::User(base)) => self.module.is_subclass(*k, *base),
            (Named::Builtin(a), Named::Builtin(b)) => a == b || (*a == "bool" && *b == "int"),
            _ => false,
        };
        let x = named(x)?;
        match y {
            py::Expr::Tuple(t) => {
                let mut any = false;
                for e in &t.elts {
                    any |= derives(&x, &named(e)?);
                }
                Some(any)
            }
            other => Some(derives(&x, &named(other)?)),
        }
    }

    fn is_variable(&self, name: &str) -> bool {
        self.comp_symbols.contains_key(name)
            || self.cells.contains_key(name)
            || self.locals.vars.contains_key(name)
            || self.module.globals.contains_key(name)
    }

    /// The statements that set up this function's cells: a captured one
    /// comes out of the record, a parameter's starts holding the
    /// parameter, any other starts empty.
    fn cell_prologue(&mut self, span: Span) -> Vec<Stmt> {
        let mut out = Vec::new();
        let names: Vec<String> = self.cells.keys().cloned().collect();
        for name in names {
            let cell = self.cells[&name];
            let init = if let Some(i) = self.captured.iter().position(|c| *c == name) {
                let element = slot(
                    var(intern("env"), Ty::List(Elem::Object), span),
                    RECORD_CELLS_AT + i,
                    Ty::Object,
                    span,
                );
                call(
                    "zb_unbox_list_raw_any",
                    vec![element],
                    Ty::List(Elem::Object),
                    span,
                )
            } else if let Some((_, ty)) = self.sig.params.iter().find(|(p, _)| *p == name) {
                let value = Val {
                    node: var(intern(&name), *ty, span),
                    ty: *ty,
                };
                self.in_env += 1;
                let cell = self.list_of(vec![value], Elem::Object, span);
                self.in_env -= 1;
                cell
            } else {
                let none = Val {
                    node: node(TypedExpression::Literal(TypedLiteral::Null), Ty::None, span),
                    ty: Ty::None,
                };
                self.list_of(vec![none], Elem::Object, span)
            };
            self.bound.push(cell);
            // What boxing the value holds runs ahead of the cell.
            out.append(&mut self.hoisted);
            out.push(TypedNode::new(
                TypedStatement::Let(TypedLet {
                    name: cell,
                    ty: ir(Ty::List(Elem::Object)),
                    mutability: Mutability::Mutable,
                    initializer: Some(Box::new(init)),
                    span,
                }),
                Type::Unknown,
                span,
            ));
        }
        out
    }

    /// Read the shared variable `name` out of its cell.
    fn cell_read(&mut self, name: &str, span: Span) -> Val {
        let ty = self.var_ty(name);
        let cell = var(self.cells[name], Ty::List(Elem::Object), span);
        let element = slot(cell, 0, Ty::Object, span);
        let node = self.trusted(
            Val {
                node: element,
                ty: Ty::Object,
            },
            ty,
        );
        Val { node, ty }
    }

    /// A global holds its own scalar type; anything else is stored boxed,
    /// so a list global is one heap header shared by every reader.
    /// How a module variable of type `ty` is stored: primitives,
    /// strings and instances as themselves, the rest boxed.
    pub(crate) fn storage(ty: Ty) -> Ty {
        match ty {
            Ty::Int | Ty::Float | Ty::Bool | Ty::Str | Ty::Class(_) => ty,
            _ => Ty::Object,
        }
    }

    /// Read the module variable `name`.
    fn global_read(&mut self, name: &str, span: Span) -> Val {
        let ty = self.var_ty(name);
        let stored = Self::storage(ty);
        let node = self.trusted(
            Val {
                node: var(global_symbol(name), stored, span),
                ty: stored,
            },
            ty,
        );
        Val { node, ty }
    }

    /// Read the class attribute `attr`: its constant, or its module
    /// variable.
    pub(crate) fn class_attr_read(
        &mut self,
        attr: &crate::class_attrs::ClassAttr,
        span: Span,
    ) -> Val {
        use crate::class_attrs::Constant as C;
        match &attr.constant {
            Some(c) => {
                let (lit, ty) = match c {
                    C::Int(i) => (TypedLiteral::Integer(*i as i128), Ty::Int),
                    C::Float(f) => (TypedLiteral::Float(*f), Ty::Float),
                    C::Bool(b) => (TypedLiteral::Bool(*b), Ty::Bool),
                    C::Str(text) => {
                        return Val {
                            node: str_lit(text, span),
                            ty: Ty::Str,
                        };
                    }
                    C::None => (TypedLiteral::Null, Ty::None),
                };
                Val {
                    node: node(TypedExpression::Literal(lit), ty, span),
                    ty,
                }
            }
            None => {
                let global = attr.global.clone();
                self.global_read(&global, span)
            }
        }
    }

    /// The module function that is the static or class method `method` of
    /// class `k`.
    fn static_method_of(&self, k: usize, method: &str) -> Option<String> {
        if self.module.field(k, method).is_some() || self.module.class_attr(k, method).is_some() {
            return None;
        }
        let mut at = Some(k);
        while let Some(c) = at {
            let class = &self.module.classes[c];
            let function = types::method_fn(&class.name, method);
            if self.module.funcs.contains_key(&function) {
                return Some(function);
            }
            at = class.base;
        }
        None
    }

    /// What the program calls class `k`, when neither it nor a base comes
    /// from a library.
    fn program_class(&self, k: usize) -> Option<String> {
        let library = |m: &str| m == crate::PRELUDE || crate::modules::bundled(m).is_some();
        let mut at = Some(k);
        while let Some(c) = at {
            let class = &self.module.classes[c];
            if class.module.as_deref().is_some_and(library) {
                return None;
            }
            at = class.base;
        }
        let name = &self.module.classes[k].name;
        Some(crate::nested_classes::own_name(name).to_string())
    }

    /// The same, when nothing in the class or under it is named `attr`.
    fn surely_without(&self, k: usize, attr: &str) -> Option<String> {
        let held = |c: usize| {
            self.module.field(c, attr).is_some()
                || self.module.shared_attr(c, attr).is_some()
                || self.module.method_owner(c, attr).is_some()
        };
        if attr.starts_with("__")
            || self.module.stores_by_name.get()
            || self.module.class_range(k).any(held)
        {
            return None;
        }
        self.program_class(k)
    }

    /// The class attribute `attr` read through class `k`, or an error
    /// naming what the class lacks.
    fn class_attr_of(
        &self,
        k: usize,
        attr: &str,
        of_class: bool,
        span: Span,
    ) -> Result<crate::class_attrs::ClassAttr> {
        if let Some(found) = self.module.shared_attr(k, attr) {
            return Ok(found.clone());
        }
        if let Some(class) = self.surely_without(k, attr) {
            let message = if of_class {
                format!("type object '{class}' has no attribute '{attr}'")
            } else {
                format!("'{class}' object has no attribute '{attr}'")
            };
            return Err(Error::raises_span("AttributeError", message, span));
        }
        Err(Error::unsupported_span(
            format!(
                "attribute `{attr}` of {}, which has no such field or class attribute",
                self.module.classes[k].name
            ),
            span,
        ))
    }

    /// Store `value` in the module variable `name`, typed `ty`.
    fn store_global(&mut self, name: &str, value: Val, ty: Ty, span: Span, out: &mut Vec<Stmt>) {
        let stored = Self::storage(ty);
        let value = self.coerce(value, ty);
        let value = self.coerce(Val { node: value, ty }, stored);
        let assign = binary(
            BinaryOp::Assign,
            var(global_symbol(name), stored, span),
            value,
            Ty::None,
            span,
        );
        out.push(TypedNode::new(
            TypedStatement::Expression(Box::new(assign)),
            Type::Unknown,
            span,
        ));
    }

    /// A local no Python program can spell.
    pub(crate) fn temp(&mut self) -> InternedString {
        self.temps += 1;
        intern(&format!("__tmp{}", self.temps))
    }

    pub(crate) fn local_symbol(&self, name: &str) -> InternedString {
        self.comp_symbols
            .get(name)
            .copied()
            .unwrap_or_else(|| intern(name))
    }

    // ─── Functions ──────────────────────────────────────────────────

    /// A `def` as a function, under `name`: its own for a module
    /// function, `Class$m` for a method.
    /// A function of this signature whose body raises `message` as a
    /// TypeError: what stands in for a method the frontend cannot
    /// compile and the program never names, so that calling it reports
    /// the form rather than the program failing to build.
    pub(crate) fn stub_function(&mut self, name: &str, message: &str, span: Span) -> TypedFunction {
        let params = self
            .sig
            .params
            .iter()
            .map(|(p, ty)| parameter(p, *ty, span))
            .collect();
        let mut statements = Vec::new();
        self.raise_named("TypeError", str_lit(message, span), span, &mut statements);
        let ret = self.sig.ret;
        let value = if ret == Ty::None {
            None
        } else {
            Some(Box::new(self.zero_of(ret, span)))
        };
        statements.push(TypedNode::new(
            TypedStatement::Return(value),
            Type::Unknown,
            span,
        ));
        TypedFunction {
            name: intern(name),
            annotations: vec![strict_fp_annotation(span)],
            effects: Vec::new(),
            with_handlers: Vec::new(),
            type_params: Vec::new(),
            params,
            return_type: ir(ret),
            body: Some(TypedBlock { statements, span }),
            visibility: Visibility::Public,
            is_async: false,
            is_fiber: false,
            is_pure: false,
            is_external: false,
            calling_convention: zyntax_typed_ast::type_registry::CallingConvention::Default,
            link_name: None,
            module: None,
        }
    }

    pub(crate) fn function_named(
        &mut self,
        f: &py::StmtFunctionDef,
        name: &str,
    ) -> Result<TypedFunction> {
        types::in_body(&f.body, || self.function_named_in(f, name))
    }

    fn function_named_in(&mut self, f: &py::StmtFunctionDef, name: &str) -> Result<TypedFunction> {
        if !f.decorator_list.is_empty() {
            return unsupported("decorators", f);
        }
        if f.is_async {
            return unsupported("async def", f);
        }
        if f.parameters.vararg.is_some() || f.parameters.kwarg.is_some() {
            return unsupported("*args / **kwargs", &*f.parameters);
        }
        let mut params = Vec::new();
        let mut prologue = Vec::new();
        if self.is_generator {
            prologue.extend(self.generator_prologue(span_of(f)));
        }
        for (p, (_, declared)) in f
            .parameters
            .iter_non_variadic_params()
            .zip(self.sig.params.clone())
        {
            let name = intern(p.parameter.name.as_str());
            if self.is_generator {
                let value = self.fiber_argument(params.len(), declared, span_of(p));
                params.push(parameter(p.parameter.name.as_str(), declared, span_of(p)));
                let local = self.var_ty(p.parameter.name.as_str());
                let value = self.coerce(
                    Val {
                        node: value,
                        ty: declared,
                    },
                    local,
                );
                // What the conversions hold runs ahead of the binding.
                prologue.append(&mut self.hoisted);
                prologue.push(TypedNode::new(
                    TypedStatement::Let(TypedLet {
                        name,
                        ty: ir(local),
                        mutability: Mutability::Mutable,
                        initializer: Some(Box::new(value)),
                        span: span_of(p),
                    }),
                    Type::Unknown,
                    span_of(p),
                ));
                continue;
            }
            // A default the parameter's type does not admit is one no
            // call leaves out: every call fills its arguments itself.
            let default_value = match &p.default {
                Some(d)
                    if self.callee_defaults
                        && self.module.join_classes(declared, self.ty_of(d)) == declared =>
                {
                    let v = self.expr(d)?;
                    Some(Box::new(self.coerce(v, declared)))
                }
                _ => None,
            };
            params.push(TypedParameter {
                name,
                ty: ir(declared),
                mutability: Mutability::Mutable,
                kind: if default_value.is_some() {
                    ParameterKind::Optional
                } else {
                    ParameterKind::Regular
                },
                default_value,
                attributes: dynamic_attribute(declared, span_of(p)),
                ownership: ownership_of(declared),
                span: span_of(p),
            });
            // A parameter the body also assigns another type to lives as
            // an object from the start.
            let local = self.var_ty(p.parameter.name.as_str());
            if local != declared {
                let span = span_of(p);
                let value = self.coerce(
                    Val {
                        node: var(name, declared, span),
                        ty: declared,
                    },
                    local,
                );
                // What the conversion holds runs ahead of the binding.
                prologue.append(&mut self.hoisted);
                prologue.push(TypedNode::new(
                    TypedStatement::Let(TypedLet {
                        name,
                        ty: ir(local),
                        mutability: Mutability::Mutable,
                        initializer: Some(Box::new(value)),
                        span,
                    }),
                    Type::Unknown,
                    span,
                ));
            }
        }

        let span = span_of(f);
        let mut statements = prologue;
        statements.extend(self.cell_prologue(span));
        if name == self.name || name == types::trusted_name(&self.name) {
            self.guarded_class_entries(span, &mut statements);
        }
        self.always_instance = self.always_instances(&f.body);
        statements.extend(self.flagged_locals(span));
        for s in &f.body {
            self.stmt(s, &mut statements)?;
        }
        self.body_end(&f.body, span, &mut statements);
        // A generator is a fiber whose declared type is what it yields
        // and whose arguments arrive in its environment.
        let return_type = if self.is_generator {
            self.yield_ir()
        } else {
            ir(self.sig.ret)
        };
        let params = if self.is_generator {
            Vec::new()
        } else {
            params
        };
        Ok(TypedFunction {
            name: intern(name),
            annotations: vec![strict_fp_annotation(span)],
            effects: Vec::new(),
            with_handlers: Vec::new(),
            type_params: Vec::new(),
            params,
            return_type,
            body: Some(TypedBlock { statements, span }),
            visibility: Visibility::Public,
            is_async: false,
            is_fiber: self.is_generator,
            is_pure: false,
            is_external: false,
            calling_convention: zyntax_typed_ast::type_registry::CallingConvention::Default,
            link_name: None,
            module: None,
        })
    }

    // ─── Conversions ────────────────────────────────────────────────

    /// Enter a class instance only when every narrowed parameter's
    /// box belongs to that class's hierarchy; all other values run the
    /// original body, including None and unrelated duck types.
    fn guarded_class_entries(&mut self, span: Span, out: &mut Vec<Stmt>) {
        let specs: Vec<_> = self
            .module
            .specs
            .iter()
            .enumerate()
            .filter(|(i, s)| {
                s.item == self.name
                    && self.module.guarded_specs.contains(i)
                    && !self.module.failed_specs.borrow().contains(&s.name)
            })
            .map(|(_, s)| s.clone())
            .collect();
        for spec in specs {
            let mut condition: Option<Node> = None;
            let mut args = Vec::new();
            let mut pre = Vec::new();
            for ((name, own), (_, target)) in self.sig.params.clone().iter().zip(&spec.sig.params) {
                let value = var(intern(name), *own, span);
                if own == target {
                    args.push(value);
                    continue;
                }
                let Ty::Class(k) = *target else {
                    return;
                };
                if *own != Ty::Object {
                    return;
                }
                let kind = self
                    .hold(
                        Val {
                            node: call("zb_any_kind", vec![value.clone()], Ty::Int, span),
                            ty: Ty::Int,
                        },
                        &mut pre,
                        span,
                    )
                    .node;
                let range = self.module.class_range(k as usize);
                let test = binary(
                    BinaryOp::And,
                    binary(
                        BinaryOp::Ge,
                        kind.clone(),
                        int_lit(
                            zyntax_builtins::INSTANCE_KIND_BASE + range.start as i64,
                            span,
                        ),
                        Ty::Bool,
                        span,
                    ),
                    binary(
                        BinaryOp::Lt,
                        kind,
                        int_lit(zyntax_builtins::INSTANCE_KIND_BASE + range.end as i64, span),
                        Ty::Bool,
                        span,
                    ),
                    Ty::Bool,
                    span,
                );
                condition = Some(match condition {
                    None => test,
                    Some(previous) => binary(BinaryOp::And, previous, test, Ty::Bool, span),
                });
                args.push(cast(
                    addr_call("zb_unbox_instance_raw", vec![value], span),
                    *target,
                    span,
                ));
            }
            let Some(condition) = condition else {
                continue;
            };
            let result = self.guard_named(
                Val {
                    node: call(&spec.name, args, spec.sig.ret, span),
                    ty: spec.sig.ret,
                },
                &spec.name,
                span,
            );
            let mut branch = std::mem::take(&mut self.hoisted);
            if self.sig.ret == Ty::None {
                branch.push(TypedNode::new(
                    TypedStatement::Expression(Box::new(result.node)),
                    Type::Unknown,
                    span,
                ));
                branch.push(TypedNode::new(
                    TypedStatement::Return(None),
                    Type::Unknown,
                    span,
                ));
            } else {
                let result = self.coerce(result, self.sig.ret);
                branch.append(&mut self.hoisted);
                branch.push(TypedNode::new(
                    TypedStatement::Return(Some(Box::new(result))),
                    Type::Unknown,
                    span,
                ));
            }
            out.extend(pre);
            out.push(TypedNode::new(
                TypedStatement::If(TypedIf {
                    condition: Box::new(condition),
                    then_block: TypedBlock {
                        statements: branch,
                        span,
                    },
                    else_block: None,
                    span,
                }),
                Type::Unknown,
                span,
            ));
        }
    }

    /// `v` as a value of type `target`, converting where the two differ.
    pub(crate) fn coerce(&mut self, v: Val, target: Ty) -> Node {
        let span = v.node.span;
        if v.ty != target && target != Ty::Unknown {
            crate::records::demote_converted(self.module, v.ty, target);
        }
        if v.ty != target && target != Ty::Unknown && self.in_env == 0 {
            types::note_held(self.module, v.ty, target);
            types::note_hold_site(|| {
                format!(
                    "{} at {:?}, {:?} to {target:?}",
                    self.name, v.node.span, v.ty
                )
            });
        }
        match (v.ty, target) {
            (a, b) if a == b => v.node,
            (_, Ty::Unknown) => v.node,
            (Ty::Num(_), _) => self.coerce_from_num(v, target),
            (_, Ty::Num(_)) => self.coerce_to_num(v, target),
            (Ty::MaybeList(_), _) | (_, Ty::MaybeList(_)) => self.coerce_nullable_list(v, target),
            (Ty::MaybeTuple(_), _) | (_, Ty::MaybeTuple(_)) => {
                self.coerce_nullable_tuple(v, target)
            }
            // A tuple held as its list is boxed as a tuple of its elements.
            (Ty::TupleOf(e), _) => {
                let items = self.coerce(
                    Val {
                        node: v.node,
                        ty: Ty::List(e),
                    },
                    Ty::List(Elem::Object),
                );
                let boxed = Val {
                    node: call("zb_box_tuple", vec![items], Ty::Object, span),
                    ty: Ty::Object,
                };
                self.coerce(boxed, target)
            }
            // A known function value is a dynamic value already.
            (Ty::Closure(_), Ty::Object | Ty::Closure(_)) | (Ty::Object, Ty::Closure(_)) => v.node,
            (Ty::Func(_) | Ty::Funcs(_), Ty::Object | Ty::Func(_) | Ty::Funcs(_))
            | (Ty::Object, Ty::Func(_) | Ty::Funcs(_)) => v.node,
            (Ty::Bound(_), Ty::Object | Ty::Bound(_)) | (Ty::Object, Ty::Bound(_)) => v.node,
            (Ty::Builtin(_), Ty::Object | Ty::Builtin(_)) | (Ty::Object, Ty::Builtin(_)) => v.node,
            (Ty::HostObject(_, _), Ty::Object) => call(
                "zb_foreign_box_retained_word_raw",
                vec![v.node],
                Ty::Object,
                span,
            ),
            (Ty::Object, Ty::HostObject(_, _)) => {
                self.guard_host_word(
                    Val {
                        node: call("zb_foreign_retain_box_word_raw", vec![v.node], target, span),
                        ty: target,
                    },
                    span,
                )
                .node
            }
            (
                Ty::HostModule(_)
                | Ty::HostClass(_, _)
                | Ty::HostFunction(_, _)
                | Ty::HostFloatCallable(_),
                Ty::Object,
            )
            | (
                Ty::Object,
                Ty::HostModule(_)
                | Ty::HostClass(_, _)
                | Ty::HostFunction(_, _)
                | Ty::HostFloatCallable(_),
            ) => v.node,
            (Ty::Int, Ty::Float) => cast(v.node, Ty::Float, span),
            // A bool widens to its 0 or 1 before converting.
            (Ty::Bool, Ty::Float) => cast(cast(v.node, Ty::Int, span), Ty::Float, span),
            (Ty::Bool, Ty::Int) => cast(v.node, Ty::Int, span),
            (Ty::Int, Ty::Bool) => binary(BinaryOp::Ne, v.node, int_lit(0, span), Ty::Bool, span),
            // An array is boxed by reference under a tag of its typecode,
            // and read back by checking that tag: a list stored the same
            // way is not an array, nor is an array of another typecode.
            (Ty::List(e @ Elem::Array(c)), Ty::Object) => call(
                &list_fn("box_tagged", e),
                vec![v.node, int_lit(c.tag(), span)],
                Ty::Object,
                span,
            ),
            (Ty::Object, Ty::List(e @ Elem::Array(c))) => {
                let checked = Val {
                    node: call(
                        &list_fn("unbox_tagged", e),
                        vec![v.node, int_lit(c.tag(), span), str_lit(c.letter(), span)],
                        target,
                        span,
                    ),
                    ty: target,
                };
                if self.guards {
                    self.guard(checked, span).node
                } else {
                    checked.node
                }
            }
            // A list is boxed by reference under a tag of its kind, and
            // read back by checking that tag.
            (Ty::List(e), Ty::Object) => call(&list_fn("box", e), vec![v.node], Ty::Object, span),
            // A tuple is boxed as the tagged list of its boxed elements,
            // and read back field by field once the tag and the length
            // are checked.
            (Ty::Tuple(_), Ty::Object) => self.box_tuple(v, span),
            (Ty::Object, Ty::Tuple(k)) => self.unbox_tuple(v, k, false, span),
            // Between two shapes of one arity, element by element; of
            // different arities, through the box, whose length check
            // is the ValueError.
            (Ty::Tuple(a), Ty::Tuple(k)) => {
                let to = types::tuple_shape(k);
                if types::tuple_shape(a).len() != to.len() {
                    let boxed = self.box_tuple(v, span);
                    return self.unbox_tuple(
                        Val {
                            node: boxed,
                            ty: Ty::Object,
                        },
                        k,
                        false,
                        span,
                    );
                }
                let (fields, pre) = self.tuple_fields(v, span, Hold::Ahead);
                let value = self.tuple_of_items(fields, target, span);
                if pre.is_empty() {
                    value
                } else {
                    Self::block_value(pre, value, target, span)
                }
            }
            // A dict or set is boxed by reference under its store's tag,
            // and is the same storage as any shape of its store.
            (Ty::Dict(_) | Ty::Set(_), Ty::Object) => self.box_table(v, span),
            (Ty::Dict(_), Ty::Dict(_)) | (Ty::Set(_), Ty::Set(_)) => {
                self.convert_table(v, target, span)
            }
            // Bytes box under their own category, so a box of text is
            // never read as them; a file is boxed as the list it is.
            (Ty::Bytes, Ty::Object) => call("zb_box_bytes", vec![v.node], Ty::Object, span),
            (Ty::Object, Ty::Bytes) => {
                let checked = Val {
                    node: call("zb_any_as_bytes", vec![v.node], target, span),
                    ty: target,
                };
                if self.guards {
                    self.guard(checked, span).node
                } else {
                    checked.node
                }
            }
            // A generator held as a dynamic value is its fiber and its
            // type in a record, which dynamic iteration runs.
            (Ty::Gen(k), Ty::Object) => {
                let fiber = Val {
                    node: cast(v.node, Ty::Object, span),
                    ty: Ty::Object,
                };
                let kind = Val {
                    node: int_lit(i64::from(k), span),
                    ty: Ty::Int,
                };
                let record = self.list_of(vec![fiber, kind], Elem::Object, span);
                call("zb_gen_box", vec![record], Ty::Object, span)
            }
            (Ty::Object, Ty::Gen(_)) => {
                let record = call("zb_gen_unbox", vec![v.node], Ty::List(Elem::Object), span);
                let record = Val {
                    node: record,
                    ty: Ty::List(Elem::Object),
                };
                let record = if self.guards {
                    self.guard(record, span)
                } else {
                    record
                };
                let fiber = call(
                    "zb_list_get_unchecked_any",
                    vec![record.node, int_lit(0, span)],
                    Ty::Object,
                    span,
                );
                cast(fiber, target, span)
            }
            (Ty::File(_), Ty::File(_)) => v.node,
            (Ty::File(_), Ty::Object) => call("zb_file_box", vec![v.node], Ty::Object, span),
            (Ty::Object, Ty::File(_)) => {
                let checked = Val {
                    node: call("zb_file_unbox", vec![v.node], target, span),
                    ty: target,
                };
                if self.guards {
                    self.guard(checked, span).node
                } else {
                    checked.node
                }
            }
            // Bytes iterate as their values.
            (Ty::Bytes, Ty::List(Elem::Int)) => {
                call("zb_bytes_to_list", vec![v.node], target, span)
            }
            (Ty::Bytes, Ty::List(Elem::Object)) => {
                let ints = call("zb_bytes_to_list", vec![v.node], Ty::List(Elem::Int), span);
                call(&list_fn("to_any", Elem::Int), vec![ints], target, span)
            }
            // A list read out of a box is checked like a primitive: a box
            // of anything else is a TypeError raised where it is used.
            (Ty::Object, Ty::List(e)) => {
                let checked = Val {
                    node: call(&list_fn("unbox", e), vec![v.node], target, span),
                    ty: target,
                };
                if self.guards {
                    self.guard(checked, span).node
                } else {
                    checked.node
                }
            }
            // A primitive read out of a box is checked: a box of another
            // type is a TypeError, raised where the value is used.
            (Ty::Object, Ty::Int | Ty::Float | Ty::Str | Ty::Bool) => {
                let read = match target {
                    Ty::Int => "zb_any_as_i64",
                    Ty::Float => "zb_any_as_f64",
                    Ty::Str => "zb_any_as_str",
                    _ => "zb_any_as_bool",
                };
                let checked = Val {
                    node: call(read, vec![v.node], target, span),
                    ty: target,
                };
                if self.guards {
                    self.guard(checked, span).node
                } else {
                    checked.node
                }
            }
            (Ty::Object, Ty::Dict(_) | Ty::Set(_)) => self.unbox_table(v, target, span),
            // Evaluate a None-producing expression before representing its result.
            (Ty::None, Ty::Class(_) | Ty::Classes(_) | Ty::Object) => {
                let result = if target == Ty::Object {
                    node(TypedExpression::Literal(TypedLiteral::Null), target, span)
                } else {
                    cast(int_lit(0, span), target, span)
                };
                Self::block_value(
                    vec![TypedNode::new(
                        TypedStatement::Expression(Box::new(v.node)),
                        Type::Unknown,
                        span,
                    )],
                    result,
                    target,
                    span,
                )
            }
            // An instance of one of several classes: the same address as a
            // single class holds, boxed under the tag its own class index
            // gives, and read back checked against every class of the set.
            (Ty::Class(_), Ty::Classes(_)) => as_addr(v.node, span),
            (Ty::Classes(_), Ty::Classes(_)) => v.node,
            (Ty::Classes(_), Ty::Class(_)) => cast(v.node, target, span),
            (Ty::Classes(_), Ty::Object) => {
                call("zb_hook_box_instance", vec![v.node], Ty::Object, span)
            }
            (Ty::Object, Ty::Classes(s)) => {
                types::note_class_set_unbox(s);
                let checked = Val {
                    node: addr_call(&class_set_unbox_name(s), vec![v.node], span),
                    ty: target,
                };
                if self.guards {
                    self.guard(checked, span).node
                } else {
                    checked.node
                }
            }
            // An instance is boxed as its address under its class's tag,
            // and read back with a check; a subclass instance is its base.
            // A null instance boxes as None. A value typed as a class with
            // subclasses may be any of them, so its tag is read from it.
            (Ty::Class(k), Ty::Object) => {
                let address = as_addr(v.node, span);
                if self.module.classes[k as usize].descendants > 1 {
                    call("zb_hook_box_instance", vec![address], Ty::Object, span)
                } else {
                    call(
                        "zb_box_instance",
                        vec![
                            address,
                            int32_lit(zyntax_builtins::instance_tag(k as usize) as i32, span),
                        ],
                        Ty::Object,
                        span,
                    )
                }
            }
            // A value of another class is a TypeError, raised where the
            // instance is wanted.
            (Ty::Object, Ty::Class(k)) => {
                let address = addr_call(
                    &format!("{}$unbox", self.module.classes[k as usize].name),
                    vec![v.node],
                    span,
                );
                let checked = Val {
                    node: cast(address, target, span),
                    ty: target,
                };
                if self.guards {
                    self.guard(checked, span).node
                } else {
                    checked.node
                }
            }
            // Up or down one chain, the instance is the same address.
            (Ty::Class(a), Ty::Class(b))
                if self.module.is_subclass(a as usize, b as usize)
                    || self.module.is_subclass(b as usize, a as usize) =>
            {
                if a != b && self.module.is_subclass(b as usize, a as usize) {
                    self.module.downcasts.borrow_mut().insert(b as usize);
                }
                cast(v.node, target, span)
            }
            // A dict iterates as its keys and a set as its elements, as
            // a list of the kind wanted; a generator is run to
            // exhaustion.
            (Ty::Dict(_) | Ty::Set(_), Ty::List(e)) => {
                let items = self.table_items(v, span);
                if items.ty == target {
                    items.node
                } else {
                    self.coerce(items, Ty::List(e))
                }
            }
            (Ty::Gen(k), Ty::List(Elem::Object)) => self.generator_to_list(v.node, k, span),
            // Run-time numbers of fewer kinds are stored as those of more.
            (Ty::List(Elem::Num(from)), Ty::List(Elem::Num(to))) if from & !to == 0 => {
                let mut n = v.node;
                n.ty = ir(target);
                n
            }
            // Lists of one kind into lists of dynamic values.
            (Ty::List(e), Ty::List(Elem::Object)) => {
                call(&list_fn("to_any", e), vec![v.node], target, span)
            }
            // An array from the numbers it reads as, or into them, or
            // from an array reading as the same: converted directly,
            // each value checked on its way into a narrower typecode.
            (Ty::List(from), Ty::List(to))
                if from.code().is_some_and(|c| Elem::listed(c.item()) == to)
                    || to.code().is_some_and(|c| Elem::listed(c.item()) == from)
                    || from
                        .code()
                        .zip(to.code())
                        .is_some_and(|(a, b)| a.item() == b.item()) =>
            {
                let mut node = v.node;
                // Out of the array's storage first, when it is narrow.
                if let Some(c) = from.code().filter(|c| c.narrows()) {
                    let wide = Ty::List(Elem::listed(c.item()));
                    node = call(&list_fn("to_wide", from), vec![node], wide, span);
                }
                match to.code().filter(|c| c.narrows()) {
                    Some(_) => {
                        let converted = Val {
                            node: call(&list_fn("from_wide", to), vec![node], target, span),
                            ty: target,
                        };
                        if self.guards {
                            self.guard(converted, span).node
                        } else {
                            converted.node
                        }
                    }
                    // The same storage: the copy every conversion is.
                    None => call(&list_fn("copy", to), vec![node], target, span),
                }
            }
            // Lists of dynamic values into lists of one kind: each element
            // read back checked. Between two kinds, through the dynamic
            // list.
            (Ty::List(from), Ty::List(to)) => {
                let anys = if from == Elem::Object {
                    v.node
                } else {
                    call(
                        &list_fn("to_any", from),
                        vec![v.node],
                        Ty::List(Elem::Object),
                        span,
                    )
                };
                let mut args = vec![anys];
                if let Elem::Class(k) = to {
                    args.push(int32_lit(
                        zyntax_builtins::instance_tag(k as usize) as i32,
                        span,
                    ));
                }
                let converted = Val {
                    node: call(&list_fn("from_any", to), args, target, span),
                    ty: target,
                };
                if self.guards {
                    self.guard(converted, span).node
                } else {
                    converted.node
                }
            }
            // A tuple's elements as a list of the kind wanted.
            (Ty::Tuple(_), Ty::List(e)) => {
                let (fields, pre) = self.tuple_fields(v, span, Hold::Ahead);
                let list = self.list_of(fields, e, span);
                if pre.is_empty() {
                    list
                } else {
                    Self::block_value(pre, list, target, span)
                }
            }
            // A string's box holds a copy of it, released with the box.
            (Ty::Str, Ty::Object) => call("zb_box_str", vec![v.node], Ty::Object, span),
            // Into the dynamic world: a box. Out of it: a checked read.
            (_, Ty::Object) => cast(v.node, Ty::Object, span),
            (Ty::Object, _) => cast(v.node, target, span),
            // Two types with no conversion between them (a float where an
            // int is needed, a string where a float is). Python does not
            // convert either; the value goes through a box and the read
            // back is the TypeError.
            (_, _) => {
                let boxed = self.coerce(v, Ty::Object);
                self.coerce(
                    Val {
                        node: boxed,
                        ty: Ty::Object,
                    },
                    target,
                )
            }
        }
    }

    /// A field's stored value read as its type `ty`: a list, dict or set
    /// from its address.
    pub(crate) fn field_out(&mut self, stored: Node, ty: Ty, span: Span) -> Node {
        match ty {
            Ty::Dict(_) | Ty::Set(_) | Ty::List(_) | Ty::MaybeList(_) | Ty::TupleOf(_) => {
                cast(stored, ty, span)
            }
            _ => self.trusted(
                Val {
                    node: stored,
                    ty: field_storage(ty),
                },
                ty,
            ),
        }
    }

    /// A value going into a field of type `ty`, as the field stores it.
    pub(crate) fn field_in(&mut self, v: Val, ty: Ty) -> Node {
        let span = v.node.span;
        let typed = self.coerce(v, ty);
        match ty {
            Ty::Dict(_) | Ty::Set(_) | Ty::List(_) | Ty::MaybeList(_) | Ty::TupleOf(_) => {
                cast(typed, Ty::Int, span)
            }
            _ => self.coerce(Val { node: typed, ty }, field_storage(ty)),
        }
    }

    /// `e` about to be read or written as a list: a list or None
    /// ([`Ty::MaybeList`]) checked, None raising TypeError with `message`,
    /// and read as the list; anything else as [`Self::expr`] gives it.
    fn expr_list_read(&mut self, e: &py::Expr, message: &str) -> Result<Val> {
        let v = self.expr_num(e)?;
        match v.ty {
            Ty::MaybeList(elem) => {
                let span = v.node.span;
                let held = self.checked_instance_as(v, "TypeError", message, span);
                Ok(Val {
                    node: held.node,
                    ty: Ty::List(elem),
                })
            }
            Ty::MaybeTuple(_) => Ok(self.tuple_present(v, message)),
            Ty::TupleOf(_) => Ok(v),
            _ => Ok(self.boxed_num(v)),
        }
    }

    /// The tuple a tuple or None (`v`) holds, with the raise of
    /// TypeError(`message`) ahead of it for None.
    fn tuple_present(&mut self, v: Val, message: &str) -> Val {
        let span = v.node.span;
        let Ty::MaybeTuple(k) = v.ty else {
            return v;
        };
        let mut pre = Vec::new();
        let held = self.hold(v, &mut pre, span);
        let absent = binary(
            BinaryOp::Eq,
            slot(held.node.clone(), 0, Ty::Int, span),
            int_lit(0, span),
            Ty::Bool,
            span,
        );
        let mut raise = Vec::new();
        self.raise_named("TypeError", str_lit(message, span), span, &mut raise);
        pre.push(TypedNode::new(
            TypedStatement::If(TypedIf {
                condition: Box::new(absent),
                then_block: TypedBlock {
                    statements: raise,
                    span,
                },
                else_block: None,
                span,
            }),
            Type::Unknown,
            span,
        ));
        self.hoisted.extend(pre);
        Val {
            node: slot(held.node, 1, Ty::Tuple(k), span),
            ty: Ty::Tuple(k),
        }
    }

    /// A conversion from or to a tuple or None ([`Ty::MaybeTuple`]): the
    /// word says whether the tuple is there; a box is None or the
    /// tuple's box.
    fn coerce_nullable_tuple(&mut self, v: Val, target: Ty) -> Node {
        let span = v.node.span;
        let make = |present: i64, tuple: Node, ty: Ty| {
            tuple_value(vec![int_lit(present, span), tuple], ty, span)
        };
        match (v.ty, target) {
            (Ty::MaybeTuple(k), _)
                if target != Ty::Object && !matches!(target, Ty::MaybeTuple(_)) =>
            {
                let tuple = self.tuple_present(v, "'NoneType' object is not subscriptable");
                let _ = k;
                self.coerce(tuple, target)
            }
            (Ty::Tuple(_), Ty::MaybeTuple(k)) => {
                let tuple = self.coerce(v, Ty::Tuple(k));
                make(1, tuple, target)
            }
            (Ty::None, Ty::MaybeTuple(k)) => {
                let tuple = self.zero_of(Ty::Tuple(k), span);
                Self::after_none(v.node, make(0, tuple, target), target)
            }
            (Ty::MaybeTuple(a), Ty::MaybeTuple(b)) => {
                let mut pre = Vec::new();
                let held = self.hold(v, &mut pre, span);
                self.hoisted.extend(pre);
                let present = binary(
                    BinaryOp::Ne,
                    slot(held.node.clone(), 0, Ty::Int, span),
                    int_lit(0, span),
                    Ty::Bool,
                    span,
                );
                let outer = std::mem::take(&mut self.hoisted);
                let inner = Val {
                    node: slot(held.node, 1, Ty::Tuple(a), span),
                    ty: Ty::Tuple(a),
                };
                let converted = self.coerce(inner, Ty::Tuple(b));
                let then = std::mem::replace(&mut self.hoisted, outer);
                let none = self.zero_of(target, span);
                let mut out = Vec::new();
                let node = self.conditional_value(
                    present,
                    (then, make(1, converted, target)),
                    (Vec::new(), none),
                    target,
                    span,
                    &mut out,
                );
                self.hoisted.extend(out);
                node
            }
            (Ty::MaybeTuple(k), _) => {
                let mut pre = Vec::new();
                let held = self.hold(v, &mut pre, span);
                self.hoisted.extend(pre);
                let present = binary(
                    BinaryOp::Ne,
                    slot(held.node.clone(), 0, Ty::Int, span),
                    int_lit(0, span),
                    Ty::Bool,
                    span,
                );
                let outer = std::mem::take(&mut self.hoisted);
                let inner = Val {
                    node: slot(held.node, 1, Ty::Tuple(k), span),
                    ty: Ty::Tuple(k),
                };
                let boxed = self.coerce(inner, Ty::Object);
                let then = std::mem::replace(&mut self.hoisted, outer);
                let none = node(
                    TypedExpression::Literal(TypedLiteral::Null),
                    Ty::Object,
                    span,
                );
                let mut out = Vec::new();
                let node = self.conditional_value(
                    present,
                    (then, boxed),
                    (Vec::new(), none),
                    Ty::Object,
                    span,
                    &mut out,
                );
                self.hoisted.extend(out);
                node
            }
            (_, Ty::MaybeTuple(k)) => {
                // A box: None, or the tuple read back from it.
                let boxed = self.coerce(v, Ty::Object);
                let mut pre = Vec::new();
                let held = self.hold(
                    Val {
                        node: boxed,
                        ty: Ty::Object,
                    },
                    &mut pre,
                    span,
                );
                self.hoisted.extend(pre);
                let is_none = binary(
                    BinaryOp::Eq,
                    call("zb_any_category", vec![held.node.clone()], Ty::Int, span),
                    int_lit(zyntax_builtins::NONE_CATEGORY, span),
                    Ty::Bool,
                    span,
                );
                let none = self.zero_of(target, span);
                let outer = std::mem::take(&mut self.hoisted);
                let tuple = self.coerce(held, Ty::Tuple(k));
                let then = std::mem::replace(&mut self.hoisted, outer);
                let mut out = Vec::new();
                let node = self.conditional_value(
                    is_none,
                    (Vec::new(), none),
                    (then, make(1, tuple, target)),
                    target,
                    span,
                    &mut out,
                );
                self.hoisted.extend(out);
                node
            }
            _ => v.node,
        }
    }

    /// A conversion from or to a list or None ([`Ty::MaybeList`]): a list
    /// of the kind is the same header and None the null one; a box is
    /// None or checked as the list; anything else goes through the box.
    fn coerce_nullable_list(&mut self, v: Val, target: Ty) -> Node {
        let span = v.node.span;
        match (v.ty, target) {
            (Ty::MaybeList(e), Ty::Object) => {
                let none = node(
                    TypedExpression::Literal(TypedLiteral::Null),
                    Ty::Object,
                    span,
                );
                self.unless_null(v, none, Ty::Object, |_, held| box_list(e, held.node, span))
            }
            // The same header either way.
            (Ty::List(e), Ty::MaybeList(f)) => {
                if e == f {
                    v.node
                } else {
                    self.coerce(v, Ty::List(f))
                }
            }
            (Ty::None, Ty::MaybeList(_)) => Self::block_value(
                vec![TypedNode::new(
                    TypedStatement::Expression(Box::new(v.node)),
                    Type::Unknown,
                    span,
                )],
                cast(int_lit(0, span), target, span),
                target,
                span,
            ),
            (Ty::Object, Ty::MaybeList(e)) => {
                let mut pre = Vec::new();
                let held = self.hold(v, &mut pre, span);
                self.hoisted.extend(pre);
                let is_none = binary(
                    BinaryOp::Eq,
                    call("zb_any_category", vec![held.node.clone()], Ty::Int, span),
                    int_lit(zyntax_builtins::NONE_CATEGORY, span),
                    Ty::Bool,
                    span,
                );
                // What the checked read hoists runs only when it is read.
                let outer = std::mem::take(&mut self.hoisted);
                let list = self.coerce(held, Ty::List(e));
                let inner = std::mem::replace(&mut self.hoisted, outer);
                let mut out = Vec::new();
                let picked = self.conditional_value(
                    is_none,
                    (Vec::new(), cast(int_lit(0, span), target, span)),
                    (inner, list),
                    target,
                    span,
                    &mut out,
                );
                self.hoisted.extend(out);
                picked
            }
            _ => {
                let boxed = self.coerce(v, Ty::Object);
                self.coerce(
                    Val {
                        node: boxed,
                        ty: Ty::Object,
                    },
                    target,
                )
            }
        }
    }

    /// [`Self::bind`] of a value that statements already in `out`
    /// produced: whatever the binding hoists is placed in `out` just
    /// ahead of the binding's own statements, since the statement-wide
    /// hoist would run before the value exists.
    pub(crate) fn bind_after(
        &mut self,
        target: &py::Expr,
        value: Val,
        span: Span,
        out: &mut Vec<Stmt>,
    ) -> Result<()> {
        let saved = std::mem::take(&mut self.hoisted);
        let at = out.len();
        let result = self.bind(target, value, span, out);
        let hoisted = std::mem::replace(&mut self.hoisted, saved);
        out.splice(at..at, hoisted);
        result
    }

    /// A value the lowering itself stored, read back as the type it was
    /// stored with: a cell's content, a global's box, an argument in a
    /// generator's environment. Nothing checks it, since nothing else
    /// writes there.
    pub(crate) fn trusted(&mut self, v: Val, target: Ty) -> Node {
        let span = v.node.span;
        let read = match (v.ty, target) {
            (Ty::Object, Ty::Int) => "zb_box_payload_i64",
            (Ty::Object, Ty::Float) => "zb_box_payload_f64",
            (Ty::Object, Ty::Bool) => "zb_box_payload_truth",
            (Ty::Object, Ty::Str | Ty::Bytes) => "zb_box_get_str",
            // The box holds an instance of the class, or is the null box
            // None stores as.
            (Ty::Object, Ty::Class(_)) => {
                let address = addr_call("zb_unbox_instance", vec![v.node], span);
                return cast(address, target, span);
            }
            (Ty::Object, Ty::Classes(_)) => {
                return addr_call("zb_unbox_instance", vec![v.node], span);
            }
            (Ty::Object, Ty::Tuple(k)) => return self.unbox_tuple(v, k, true, span),
            // The box is known to hold a list of the kind, or the
            // header a dict or set is.
            (Ty::Object, Ty::List(e)) => {
                return call(
                    &format!("zb_unbox_list_raw_{}", e.suffix()),
                    vec![v.node],
                    target,
                    span,
                );
            }
            (Ty::Object, Ty::Dict(_) | Ty::Set(_)) => {
                return self.raw_table(v.node, target, span);
            }
            (Ty::Object, Ty::File(_)) => {
                return call("zb_unbox_list_raw_any", vec![v.node], target, span);
            }
            _ => return self.coerce(v, target),
        };
        call(read, vec![v.node], target, span)
    }

    /// A list just made, bound where a dynamic value is wanted: built
    /// as a list of dynamic values, which takes a write of any kind in
    /// place. Nothing else holds it yet, so the copy is not seen.
    fn dynamic_list(&mut self, v: Val) -> Val {
        match v.ty {
            Ty::List(e) if e != Elem::Object && e.code().is_none() => Val {
                node: self.coerce(v, Ty::List(Elem::Object)),
                ty: Ty::List(Elem::Object),
            },
            _ => v,
        }
    }

    pub(crate) fn expr_as(&mut self, e: &py::Expr, target: Ty) -> Result<Node> {
        let v = self.expr_num(e)?;
        Ok(self.coerce(v, target))
    }

    /// A tuple as the list of its elements, of the one kind they all
    /// are when they are; anything else as it is.
    fn tuple_as_list(&mut self, v: Val) -> Val {
        match v.ty {
            Ty::TupleOf(e) => Val {
                node: v.node,
                ty: Ty::List(e),
            },
            Ty::Tuple(_) => {
                let list = Ty::List(Elem::of(v.ty.element().unwrap_or(Ty::Object)));
                Val {
                    node: self.coerce(v, list),
                    ty: list,
                }
            }
            _ => v,
        }
    }

    /// The fields of a tuple value, each as its own type. A tuple read
    /// more than once is held first, where `place` says; a hold that
    /// comes back is for the caller to put in front of the fields' use.
    fn tuple_fields(&mut self, v: Val, span: Span, place: Hold<'_>) -> (Vec<Val>, Vec<Stmt>) {
        let shape = v.ty.tuple_elems().expect("a tuple value");
        let mut pre = Vec::new();
        let held = if shape.len() > 1 {
            self.hold(v, &mut pre, span)
        } else {
            v
        };
        match place {
            Hold::Into(out) => out.append(&mut pre),
            Hold::Ahead if self.guards => self.hoisted.append(&mut pre),
            Hold::Ahead => {}
        }
        let fields = shape
            .into_iter()
            .enumerate()
            .map(|(i, ty)| {
                let ty = ty.settled();
                let stored = tuple_field_storage(ty);
                let read = Val {
                    node: slot(held.node.clone(), i, stored, span),
                    ty: stored,
                };
                Val {
                    node: self.trusted(read, ty),
                    ty,
                }
            })
            .collect();
        (fields, pre)
    }

    /// The elements of a tuple of shape `ty`, each as the shape's element
    /// type, stored as the shape stores them.
    fn tuple_of_items(&mut self, items: Vec<Val>, ty: Ty, span: Span) -> Node {
        let shape = ty.tuple_elems().expect("a shape");
        let stored: Vec<Node> = items
            .into_iter()
            .zip(shape)
            .map(|(item, elem)| {
                let elem = elem.settled();
                // A box going into a slot that stores boxes keeps its
                // identity: checked, not unboxed and boxed again.
                if item.ty == Ty::Object && tuple_field_storage(elem) == Ty::Object {
                    let checked = match elem {
                        Ty::List(e) => {
                            call(&list_fn("as_box", e), vec![item.node], Ty::Object, span)
                        }
                        Ty::Dict(_) | Ty::Set(_) => call(
                            &tables::table_fn("as_box_tagged", elem),
                            vec![item.node, int_lit(tables::table_tag(elem), span)],
                            Ty::Object,
                            span,
                        ),
                        _ => return item.node,
                    };
                    let checked = Val {
                        node: checked,
                        ty: Ty::Object,
                    };
                    return if self.guards {
                        self.guard(checked, span).node
                    } else {
                        checked.node
                    };
                }
                let as_elem = Val {
                    node: self.coerce(item, elem),
                    ty: elem,
                };
                self.coerce(as_elem, tuple_field_storage(elem))
            })
            .collect();
        tuple_value(stored, ty, span)
    }

    /// A tuple value as a dynamic value: the tagged list of its boxed
    /// elements.
    fn box_tuple(&mut self, v: Val, span: Span) -> Node {
        let (fields, pre) = self.tuple_fields(v, span, Hold::Ahead);
        let list = self.list_of(fields, Elem::Object, span);
        let boxed = call("zb_box_tuple", vec![list], Ty::Object, span);
        if pre.is_empty() {
            boxed
        } else {
            Self::block_value(pre, boxed, Ty::Object, span)
        }
    }

    /// A dynamic value as a tuple of shape `k`: the box is checked to
    /// hold a tuple of that length, and each element is read back as
    /// the shape says. A `trusted` value is one the lowering boxed
    /// itself, so nothing is checked.
    fn unbox_tuple(&mut self, v: Val, k: u16, trusted: bool, span: Span) -> Node {
        let shape = types::tuple_shape(k);
        let target = Ty::Tuple(k);
        let anys = Ty::List(Elem::Object);
        // A checked read raises as the unpack it stands for and yields
        // nothing, so the elements are read only from a tuple of the
        // length.
        let read = if trusted {
            call("zb_unbox_tuple_raw", vec![v.node], anys, span)
        } else {
            call(
                "zb_unbox_tuple_len",
                vec![v.node, int_lit(shape.len() as i64, span)],
                anys,
                span,
            )
        };
        let mut pre = Vec::new();
        let held = self.hold(
            Val {
                node: read,
                ty: anys,
            },
            &mut pre,
            span,
        );
        if !trusted && self.guards {
            pre.push(self.pending_check(span));
        }
        if self.guards {
            self.hoisted.append(&mut pre);
        }
        let items = shape
            .into_iter()
            .enumerate()
            .map(|(i, ty)| {
                let item = Val {
                    node: call(
                        "zb_list_get_unchecked_any",
                        vec![held.node.clone(), int_lit(i as i64, span)],
                        Ty::Object,
                        span,
                    ),
                    ty: Ty::Object,
                };
                let ty = ty.settled();
                let node = if trusted {
                    self.trusted(item, ty)
                } else {
                    self.coerce(item, ty)
                };
                Val { node, ty }
            })
            .collect();
        let value = self.tuple_of_items(items, target, span);
        // Where no check leaves the function, the caller checks after
        // it: a read that raised yields a value nothing reads. `pre`
        // stays inside the block value here, so the choice is an `if`
        // expression: an `if` statement inside a block expression does
        // not carry its assignments past itself.
        let value = if !trusted && !self.guards {
            let is_tuple = binary(
                BinaryOp::Ne,
                as_addr(held.node.clone(), span),
                int_lit(0, span),
                Ty::Bool,
                span,
            );
            let none = self.zero_of(target, span);
            node(
                TypedExpression::If(TypedIfExpr {
                    condition: Box::new(is_tuple),
                    then_branch: Box::new(value),
                    else_branch: Box::new(none),
                }),
                target,
                span,
            )
        } else {
            value
        };
        if pre.is_empty() {
            value
        } else {
            Self::block_value(pre, value, target, span)
        }
    }

    /// Whether a value of type `ty` can equal an element of kind `e`:
    /// a dynamic value, one of the kind, or a number in a list of
    /// numbers, which compare by value across int, bool and float.
    fn may_be_element(ty: Ty, e: Elem) -> bool {
        let numeric = |t: Ty| t.is_numeric();
        match e {
            Elem::Object => true,
            Elem::Int | Elem::Float => numeric(ty) || matches!(ty, Ty::Object | Ty::Unknown),
            Elem::Array(c) => {
                (numeric(ty) && numeric(c.item())) || matches!(ty, Ty::Object | Ty::Unknown)
            }
            _ => Elem::of(ty) == e || matches!(ty, Ty::Object | Ty::Unknown),
        }
    }

    /// A value as an element of a list of kind `e`: an instance goes in
    /// by address.
    /// A value as an element of kind `e`: converted to what the kind
    /// reads as, an instance to its address, an array's element to its
    /// stored width, which for an integer typecode checks the range and
    /// raises OverflowError where it is used.
    fn elem_arg(&mut self, v: Val, e: Elem) -> Node {
        let span = v.node.span;
        let node = self.coerce(v, e.ty());
        match e {
            Elem::Class(_) | Elem::List(_) | Elem::Dict(_) | Elem::Set(_) => as_addr(node, span),
            Elem::Array(c) if c.narrows() => self.narrowed(node, c, span),
            _ => node,
        }
    }

    /// `value`, a number of what typecode `c` reads as, at the width
    /// `c` stores.
    fn narrowed(&mut self, value: Node, c: types::Code, span: Span) -> Node {
        let stored = c.storage().ty();
        if c.storage() == zyntax_builtins::Kind::F32 {
            return TypedNode::new(
                TypedExpression::Cast(TypedCast {
                    expr: Box::new(value),
                    target_type: stored.clone(),
                }),
                stored,
                span,
            );
        }
        let narrowed = typed_call(
            &list_fn("narrow", Elem::Array(c)),
            vec![value],
            stored.clone(),
            span,
        );
        // Held at the stored width, then checked before anything uses
        // it, as `guard` holds a value of one of the frontend's types.
        let name = self.temp();
        self.hoisted.push(TypedNode::new(
            TypedStatement::Let(TypedLet {
                name,
                ty: stored.clone(),
                mutability: Mutability::Immutable,
                initializer: Some(Box::new(narrowed)),
                span,
            }),
            Type::Unknown,
            span,
        ));
        let check = self.pending_check(span);
        self.hoisted.push(check);
        TypedNode::new(TypedExpression::Variable(name), stored, span)
    }

    /// The list function that looks for `v` among elements of kind `e` as
    /// `op` does, and `v` as it takes it: a dynamic value may equal none.
    fn searched(&mut self, op: &str, v: Val, e: Elem) -> (String, Node) {
        if v.ty == Ty::Object && matches!(e, Elem::Int | Elem::Float | Elem::Str) {
            return (format!("{op}_dyn"), v.node);
        }
        (op.to_string(), self.elem_arg(v, e))
    }

    fn expr_as_elem(&mut self, expr: &py::Expr, e: Elem) -> Result<Node> {
        let v = self.expr(expr)?;
        Ok(self.elem_arg(v, e))
    }

    /// A search of array `xs` for `probe`: `contains`, `count`,
    /// `index_or_neg`. A number the storage cannot hold is in no array,
    /// so it is not narrowed but answered as absent; a value of another
    /// type is absent too.
    fn array_search(
        &mut self,
        probe: Val,
        xs: Node,
        e: Elem,
        c: types::Code,
        op: &str,
        span: Span,
    ) -> Result<Node> {
        let (ty, absent) = match op {
            "contains" => (Ty::Bool, TypedLiteral::Bool(false)),
            "count" => (Ty::Int, TypedLiteral::Integer(0)),
            _ => (Ty::Int, TypedLiteral::Integer(-1)),
        };
        let absent = node(TypedExpression::Literal(absent), ty, span);
        let numeric = match (c.item(), probe.ty) {
            (Ty::Int, Ty::Int | Ty::Bool) | (Ty::Float, Ty::Int | Ty::Float | Ty::Bool) => true,
            (Ty::Int, Ty::Float) => {
                return Err(Error::unsupported_span(
                    "a float searched for in an integer array",
                    span,
                ));
            }
            (_, Ty::Object | Ty::Unknown) => {
                return Err(Error::unsupported_span(
                    "a dynamic value searched for in an array",
                    span,
                ));
            }
            _ => false,
        };
        if !numeric {
            return Ok(Self::block_value(
                vec![
                    TypedNode::new(
                        TypedStatement::Expression(Box::new(probe.node)),
                        Type::Unknown,
                        span,
                    ),
                    TypedNode::new(
                        TypedStatement::Expression(Box::new(xs)),
                        Type::Unknown,
                        span,
                    ),
                ],
                absent,
                ty,
                span,
            ));
        }
        let wide = self.coerce(probe, c.item());
        if !c.narrows() {
            return Ok(call(&list_fn(op, e), vec![xs, wide], ty, span));
        }
        let mut pre = Vec::new();
        let held = self.hold(
            Val {
                node: wide,
                ty: c.item(),
            },
            &mut pre,
            span,
        );
        let fits = call(
            &list_fn("in_range", e),
            vec![held.node.clone()],
            Ty::Bool,
            span,
        );
        let stored = c.storage().ty();
        let narrowed = TypedNode::new(
            TypedExpression::Cast(TypedCast {
                expr: Box::new(held.node),
                target_type: stored.clone(),
            }),
            stored,
            span,
        );
        let found = call(&list_fn(op, e), vec![xs, narrowed], ty, span);
        let value = node(
            TypedExpression::If(TypedIfExpr {
                condition: Box::new(fits),
                then_branch: Box::new(found),
                else_branch: Box::new(absent),
            }),
            ty,
            span,
        );
        Ok(Self::block_value(pre, value, ty, span))
    }

    /// `bool(v)`: the value as a condition.
    pub(crate) fn truthy(&mut self, v: Val) -> Node {
        let span = v.node.span;
        match v.ty {
            Ty::Bool => v.node,
            Ty::Int => binary(BinaryOp::Ne, v.node, int_lit(0, span), Ty::Bool, span),
            Ty::Float => binary(
                BinaryOp::Ne,
                v.node,
                node(
                    TypedExpression::Literal(TypedLiteral::Float(0.0)),
                    Ty::Float,
                    span,
                ),
                Ty::Bool,
                span,
            ),
            Ty::Str => call("zb_str_truthy", vec![v.node], Ty::Bool, span),
            Ty::Bytes => binary(
                BinaryOp::Ne,
                call("zb_str_len", vec![v.node], Ty::Int, span),
                int_lit(0, span),
                Ty::Bool,
                span,
            ),
            Ty::File(_) => Self::after_none(
                v.node,
                node(
                    TypedExpression::Literal(TypedLiteral::Bool(true)),
                    Ty::Bool,
                    span,
                ),
                Ty::Bool,
            ),
            Ty::Dict(_) | Ty::Set(_) => binary(
                BinaryOp::Ne,
                self.table_len(v, span),
                int_lit(0, span),
                Ty::Bool,
                span,
            ),
            Ty::TupleOf(_) => binary(
                BinaryOp::Ne,
                method_call(v.node, "len", vec![], Ty::Int, span),
                int_lit(0, span),
                Ty::Bool,
                span,
            ),
            Ty::Gen(_)
            | Ty::Closure(_)
            | Ty::Func(_)
            | Ty::Funcs(_)
            | Ty::Bound(_)
            | Ty::Builtin(_) => node(
                TypedExpression::Literal(TypedLiteral::Bool(true)),
                Ty::Bool,
                span,
            ),
            // None is false; an instance is true unless a class says, in
            // which case its box asks.
            Ty::Classes(s) => {
                let dunder = types::class_set_members(s).into_iter().any(|k| {
                    self.module.method_sig(k as usize, "__bool__").is_some()
                        || self.module.method_sig(k as usize, "__len__").is_some()
                });
                if dunder {
                    let boxed = Val {
                        node: self.coerce(v, Ty::Object),
                        ty: Ty::Object,
                    };
                    return self.truthy(boxed);
                }
                binary(BinaryOp::Ne, v.node, int_lit(0, span), Ty::Bool, span)
            }
            // None is false; an instance is true unless its class says.
            Ty::Class(k) => {
                let k = k as usize;
                let has_dunder = self.module.method_sig(k, "__bool__").is_some()
                    || self.module.method_sig(k, "__len__").is_some();
                if !has_dunder {
                    return binary(
                        BinaryOp::Ne,
                        as_addr(v.node, span),
                        int_lit(0, span),
                        Ty::Bool,
                        span,
                    );
                }
                let no = node(
                    TypedExpression::Literal(TypedLiteral::Bool(false)),
                    Ty::Bool,
                    span,
                );
                self.unless_null(v, no, Ty::Bool, |this, held| {
                    if let Some(r) = this.dunder(k, "__bool__", held.node.clone(), vec![], span) {
                        this.truthy(r)
                    } else if let Some(r) = this.dunder(k, "__len__", held.node, vec![], span) {
                        this.truthy(r)
                    } else {
                        node(
                            TypedExpression::Literal(TypedLiteral::Bool(true)),
                            Ty::Bool,
                            span,
                        )
                    }
                })
            }
            Ty::List(_) => binary(
                BinaryOp::Ne,
                method_call(v.node, "len", vec![], Ty::Int, span),
                int_lit(0, span),
                Ty::Bool,
                span,
            ),
            // A shape has at least one element.
            Ty::Tuple(_) => Self::after_none(
                v.node,
                node(
                    TypedExpression::Literal(TypedLiteral::Bool(true)),
                    Ty::Bool,
                    span,
                ),
                Ty::Bool,
            ),
            Ty::None => Self::after_none(
                v.node,
                node(
                    TypedExpression::Literal(TypedLiteral::Bool(false)),
                    Ty::Bool,
                    span,
                ),
                Ty::Bool,
            ),
            Ty::HostObject(_, _) => binary(BinaryOp::Ne, v.node, int_lit(0, span), Ty::Bool, span),
            Ty::HostModule(_)
            | Ty::HostClass(_, _)
            | Ty::HostFunction(_, _)
            | Ty::HostFloatCallable(_)
            | Ty::Object
            | Ty::Unknown => call("zb_any_truthy", vec![v.node], Ty::Bool, span),
            Ty::Num(_) => self.num_truthy(v),
            // None is false; a tuple of a shape has elements.
            Ty::MaybeTuple(_) => binary(
                BinaryOp::Ne,
                slot(v.node, 0, Ty::Int, span),
                int_lit(0, span),
                Ty::Bool,
                span,
            ),
            // None is false; a list is true when it has elements.
            Ty::MaybeList(e) => {
                let no = node(
                    TypedExpression::Literal(TypedLiteral::Bool(false)),
                    Ty::Bool,
                    span,
                );
                self.unless_null(v, no, Ty::Bool, |this, held| {
                    this.truthy(Val {
                        node: held.node,
                        ty: Ty::List(e),
                    })
                })
            }
        }
    }

    /// `result`, after evaluating a None-typed expression whose value is
    /// known but whose effects are not: a call of a method that returns
    /// nothing still runs.
    fn after_none(none: Node, result: Node, ty: Ty) -> Node {
        if matches!(
            none.node,
            TypedExpression::Literal(_) | TypedExpression::Variable(_)
        ) {
            return result;
        }
        let span = none.span;
        Self::block_value(
            vec![TypedNode::new(
                TypedStatement::Expression(Box::new(none)),
                Type::Unknown,
                span,
            )],
            result,
            ty,
            span,
        )
    }

    /// `str(v)`.
    pub(crate) fn str_of(&mut self, v: Val) -> Node {
        let span = v.node.span;
        crate::records::demote_reached(self.module, v.ty);
        match v.ty {
            Ty::Num(_) | Ty::MaybeList(_) | Ty::MaybeTuple(_) | Ty::TupleOf(_) => {
                let boxed = self.boxed_num(v);
                self.str_of(boxed)
            }
            Ty::Classes(_) => {
                let boxed = Val {
                    node: self.coerce(v, Ty::Object),
                    ty: Ty::Object,
                };
                self.str_of(boxed)
            }
            Ty::Int => call("zb_str_of_int", vec![v.node], Ty::Str, span),
            Ty::Float => call("zb_float_repr", vec![v.node], Ty::Str, span),
            Ty::Bool => call("zb_bool_repr", vec![v.node], Ty::Str, span),
            Ty::Str => v.node,
            Ty::Bytes => call("zb_bytes_repr", vec![v.node], Ty::Str, span),
            Ty::File(_) => str_lit("<file>", span),
            Ty::None => {
                Self::after_none(v.node, call("zb_none_repr", vec![], Ty::Str, span), Ty::Str)
            }
            // An array prints under its typecode: `array('i', [1, 2])`,
            // and `array('i')` when empty.
            Ty::List(e @ Elem::Array(c)) => {
                let mut pre = Vec::new();
                let held = self.hold(v, &mut pre, span);
                let empty = binary(
                    BinaryOp::Eq,
                    method_call(held.node.clone(), "len", vec![], Ty::Int, span),
                    int_lit(0, span),
                    Ty::Bool,
                    span,
                );
                let text = node(
                    TypedExpression::If(TypedIfExpr {
                        condition: Box::new(empty),
                        then_branch: Box::new(str_lit(&format!("array('{}')", c.letter()), span)),
                        else_branch: Box::new(call(
                            &list_fn("items", e),
                            vec![
                                held.node,
                                str_lit(&format!("array('{}', [", c.letter()), span),
                                str_lit("])", span),
                            ],
                            Ty::Str,
                            span,
                        )),
                    }),
                    Ty::Str,
                    span,
                );
                Self::block_value(pre, text, Ty::Str, span)
            }
            Ty::List(e) => call(&list_fn("repr", e), vec![v.node], Ty::Str, span),
            Ty::Tuple(_) => {
                let items = self.coerce(v, Ty::List(Elem::Object));
                call("zb_tuple_repr", vec![items], Ty::Str, span)
            }
            Ty::Dict(_) | Ty::Set(_) => self.table_repr(v, span),
            Ty::Gen(_) => str_lit("<generator object>", span),
            Ty::Closure(_) => {
                let boxed = self.coerce(v, Ty::Object);
                call("zb_any_str", vec![boxed], Ty::Str, span)
            }
            Ty::Bound(_) => str_lit("<bound method>", span),
            Ty::Builtin(k) => str_lit(
                &format!("<built-in function {}>", types::BUILTIN_VALUES[k as usize]),
                span,
            ),
            Ty::Class(k) => {
                let k = k as usize;
                let none = str_lit(crate::policy::POLICY.none_text, span);
                self.unless_null(v, none, Ty::Str, |this, held| {
                    match this
                        .dunder(k, "__str__", held.node.clone(), vec![], span)
                        .or_else(|| this.dunder(k, "__repr__", held.node.clone(), vec![], span))
                    {
                        Some(r) => this.coerce(r, Ty::Str),
                        None => {
                            let name = this.module.classes[k].name.to_string();
                            crate::classes::default_text(&name, held.node, span)
                        }
                    }
                })
            }
            Ty::HostObject(_, _) => {
                let dynamic = self.coerce(v, Ty::Object);
                call("zb_any_str", vec![dynamic], Ty::Str, span)
            }
            Ty::HostModule(_)
            | Ty::HostClass(_, _)
            | Ty::HostFunction(_, _)
            | Ty::HostFloatCallable(_)
            | Ty::Object
            | Ty::Func(_)
            | Ty::Funcs(_)
            | Ty::Unknown => call("zb_any_str", vec![v.node], Ty::Str, span),
        }
    }

    /// `repr(v)`.
    pub(crate) fn repr_of(&mut self, v: Val) -> Node {
        crate::records::demote_reached(self.module, v.ty);
        let span = v.node.span;
        match v.ty {
            Ty::Str => call("zb_str_repr", vec![v.node], Ty::Str, span),
            Ty::Bytes => call("zb_bytes_repr", vec![v.node], Ty::Str, span),
            Ty::Class(k) => {
                let k = k as usize;
                if self.module.method_sig(k, "__repr__").is_none() {
                    return self.str_of(v);
                }
                let none = str_lit(crate::policy::POLICY.none_text, span);
                self.unless_null(v, none, Ty::Str, |this, held| {
                    match this.dunder(k, "__repr__", held.node.clone(), vec![], span) {
                        Some(r) => this.coerce(r, Ty::Str),
                        None => this.str_of(held),
                    }
                })
            }
            Ty::Object | Ty::Unknown => call("zb_any_repr", vec![v.node], Ty::Str, span),
            Ty::Num(_) | Ty::MaybeList(_) => {
                let boxed = self.boxed_num(v);
                self.repr_of(boxed)
            }
            Ty::Classes(_) => {
                let boxed = Val {
                    node: self.coerce(v, Ty::Object),
                    ty: Ty::Object,
                };
                self.repr_of(boxed)
            }
            _ => self.str_of(v),
        }
    }

    /// A list literal of `elem` kind from already lowered elements.
    pub(crate) fn list_of(&mut self, items: Vec<Val>, elem: Elem, span: Span) -> Node {
        let items = items.into_iter().map(|v| self.elem_arg(v, elem)).collect();
        node(TypedExpression::Array(items), Ty::List(elem), span)
    }

    /// Bind a value to a hidden local and hand back the name, so it is
    /// evaluated once.
    /// The primitive every target of an unpacking is a plain local of,
    /// when they all are: `x, y, z = p` with `x`, `y`, `z` floats.
    fn unpacks_primitive_names(&self, elts: &[py::Expr]) -> Option<Ty> {
        let mut kind = None;
        for elt in elts {
            let py::Expr::Name(n) = elt else { return None };
            let name = n.id.as_str();
            if self.is_global(name)
                || self.cells.contains_key(name)
                || self.comp_symbols.contains_key(name)
            {
                return None;
            }
            let ty = self.var_ty(name);
            if !matches!(ty, Ty::Int | Ty::Float) {
                return None;
            }
            if kind.is_some_and(|k| k != ty) {
                return None;
            }
            kind = Some(ty);
        }
        kind
    }

    /// `x, y, z = p` where `p` is a dynamic value and the targets are
    /// locals of one primitive: when the box holds a list of that kind
    /// the elements are read from it directly, with no boxes made for
    /// them; any other value goes the general way, unpacked through a
    /// list of dynamic values and converted one by one.
    fn bind_unpacked_primitives(
        &mut self,
        t: &py::ExprTuple,
        value: Val,
        kind: Ty,
        span: Span,
        out: &mut Vec<Stmt>,
    ) -> Result<()> {
        let elem = Elem::of(kind);
        let list_kind = match kind {
            Ty::Int => zyntax_builtins::Kind::Int,
            _ => zyntax_builtins::Kind::Float,
        };
        // Every target is declared before the branch, so both arms
        // assign it.
        for elt in &t.elts {
            let py::Expr::Name(n) = elt else { continue };
            let name = self.local_symbol(n.id.as_str());
            if !self.bound.contains(&name) {
                self.bound.push(name);
                let initial = self.zero_of(kind, span);
                out.push(TypedNode::new(
                    TypedStatement::Let(TypedLet {
                        name,
                        ty: ir(kind),
                        mutability: Mutability::Mutable,
                        initializer: Some(Box::new(initial)),
                        span,
                    }),
                    Type::Unknown,
                    span,
                ));
            }
        }
        let source = self.hold(value, out, span);
        // The kind above the category byte of the box's tag.
        let is_kind = binary(
            BinaryOp::Eq,
            call("zb_any_kind", vec![source.node.clone()], Ty::Int, span),
            int_lit(list_kind.list_tag() >> 8, span),
            Ty::Bool,
            span,
        );
        let n = t.elts.len() as i64;

        // The direct arm: the list read as itself.
        let mut direct = Vec::new();
        let xs = self.hold(
            Val {
                node: call(
                    &format!("zb_unbox_list_raw_{}", list_kind.suffix()),
                    vec![source.node.clone()],
                    Ty::List(elem),
                    span,
                ),
                ty: Ty::List(elem),
            },
            &mut direct,
            span,
        );
        direct.push(TypedNode::new(
            TypedStatement::Expression(Box::new(call(
                &list_fn("expect_len", elem),
                vec![xs.node.clone(), int_lit(n, span)],
                Ty::None,
                span,
            ))),
            Type::Unknown,
            span,
        ));
        direct.push(self.pending_check(span));
        for (i, elt) in t.elts.iter().enumerate() {
            let item = Val {
                node: elem_call(
                    "get_unchecked",
                    elem,
                    vec![xs.node.clone(), int_lit(i as i64, span)],
                    span,
                ),
                ty: kind,
            };
            self.bind(elt, item, span, &mut direct)?;
        }

        // The general arm: what any other dynamic value goes through.
        let mut general = Vec::new();
        self.raise_if_none(&source.node, "TypeError", UNPACK_NONE, &mut general);
        let items = Val {
            node: call(
                "zb_any_iter",
                vec![source.node.clone()],
                Ty::List(Elem::Object),
                span,
            ),
            ty: Ty::List(Elem::Object),
        };
        let seq = self.hold(items, &mut general, span);
        general.push(self.pending_check(span));
        general.push(TypedNode::new(
            TypedStatement::Expression(Box::new(call(
                "zb_any_expect_len_of",
                vec![source.node.clone(), seq.node.clone(), int_lit(n, span)],
                Ty::None,
                span,
            ))),
            Type::Unknown,
            span,
        ));
        general.push(self.pending_check(span));
        for (i, elt) in t.elts.iter().enumerate() {
            let item = Val {
                node: call(
                    "zb_list_get_unchecked_any",
                    vec![seq.node.clone(), int_lit(i as i64, span)],
                    Ty::Object,
                    span,
                ),
                ty: Ty::Object,
            };
            let item = self.hold(item, &mut general, span);
            self.bind(elt, item, span, &mut general)?;
        }

        out.push(TypedNode::new(
            TypedStatement::If(TypedIf {
                condition: Box::new(is_kind),
                then_block: TypedBlock {
                    statements: direct,
                    span,
                },
                else_block: Some(TypedBlock {
                    statements: general,
                    span,
                }),
                span,
            }),
            Type::Unknown,
            span,
        ));
        Ok(())
    }

    pub(crate) fn hold(&mut self, v: Val, out: &mut Vec<Stmt>, span: Span) -> Val {
        let name = self.temp();
        let ty = v.ty;
        if ty == Ty::Int {
            let range = self.range_of(&v.node);
            if range != crate::overflow::ANY {
                self.ranges.insert(name, range);
            }
        }
        out.push(TypedNode::new(
            TypedStatement::Let(TypedLet {
                name,
                ty: ir(ty),
                mutability: Mutability::Immutable,
                initializer: Some(Box::new(v.node)),
                span,
            }),
            Type::Unknown,
            span,
        ));
        Val {
            node: var(name, ty, span),
            ty,
        }
    }

    /// A block expression: statements, then the value.
    /// [`Self::block_value`], unless a statement calls back into the
    /// program: then the statements are hoisted and checked before the
    /// value is used, so nothing after the call runs with an exception
    /// pending.
    fn value_after_calls(
        &mut self,
        statements: Vec<Stmt>,
        value: Node,
        ty: Ty,
        span: Span,
    ) -> Node {
        let reenters = statements.iter().any(|s| match &s.node {
            TypedStatement::Expression(e) => match &e.node {
                TypedExpression::Call(c) => self.is_fallible_callee(&c.callee),
                _ => false,
            },
            _ => false,
        });
        if !reenters {
            return Self::block_value(statements, value, ty, span);
        }
        self.hoisted.extend(statements);
        let check = self.pending_check(span);
        self.hoisted.push(check);
        value
    }

    pub(crate) fn block_value(statements: Vec<Stmt>, value: Node, ty: Ty, span: Span) -> Node {
        let mut statements = statements;
        statements.push(TypedNode::new(
            TypedStatement::Expression(Box::new(value)),
            Type::Unknown,
            span,
        ));
        node(
            TypedExpression::Block(TypedBlock { statements, span }),
            ty,
            span,
        )
    }

    // ─── Statements ─────────────────────────────────────────────────

    fn block(&mut self, stmts: &[py::Stmt], span: Span) -> Result<TypedBlock> {
        let mut statements = Vec::new();
        for s in stmts {
            self.stmt(s, &mut statements)?;
        }
        Ok(TypedBlock { statements, span })
    }

    pub(crate) fn stmt(&mut self, s: &py::Stmt, out: &mut Vec<Stmt>) -> Result<()> {
        let raised_before = self.raised;
        self.raised = false;
        // What is known about instances holds within one straight run of
        // statements: a branch or a loop may reach here from elsewhere.
        let compound = matches!(
            s,
            py::Stmt::If(_)
                | py::Stmt::While(_)
                | py::Stmt::For(_)
                | py::Stmt::Try(_)
                | py::Stmt::With(_)
                | py::Stmt::Match(_)
                | py::Stmt::FunctionDef(_)
                | py::Stmt::ClassDef(_)
        );
        // A variable the statement assigns may be None on some path
        // through it, or at the top of its loop's next pass; one it
        // never assigns holds what it held, into the statement and out
        // of it. A field is written by whatever the statement calls.
        let kept = if compound {
            let scope = Scope::shared(std::slice::from_ref(s));
            // What an `except` or a pattern binds is not a stored name,
            // and a nested body may write through `nonlocal`.
            let binds_unseen =
                matches!(s, py::Stmt::Try(_) | py::Stmt::Match(_)) || !scope.children.is_empty();
            if binds_unseen {
                self.nonnull.clear();
            } else {
                self.nonnull
                    .retain(|v| !v.resolve_global().is_some_and(|n| scope.bound.contains(&n)));
            }
            self.nonnull_fields.clear();
            Some(self.nonnull.clone())
        } else {
            None
        };
        let mut own = Vec::new();
        self.stmt_into(s, &mut own)?;
        if let Some(kept) = kept {
            self.nonnull = kept;
            self.nonnull_fields.clear();
            // `if x is None: return` settles `x` for what follows: the
            // only way past is the branch the test failed in.
            if let py::Stmt::If(i) = s {
                let leaves = |body: &[py::Stmt]| types::terminates(body);
                if let Some((place, holds_means_instance)) = self.instance_test(&i.test) {
                    let then_leaves = leaves(&i.body);
                    let else_leaves = i.elif_else_clauses.len() == 1
                        && i.elif_else_clauses[0].test.is_none()
                        && leaves(&i.elif_else_clauses[0].body);
                    if (then_leaves && !holds_means_instance && i.elif_else_clauses.is_empty())
                        || (else_leaves && holds_means_instance)
                    {
                        self.assume_place(&place);
                    }
                }
            }
        }
        // Whatever the statement's expressions hoisted runs first.
        out.append(&mut self.hoisted);
        out.append(&mut own);
        // A check inside a loop left that loop; inside a `try`, the
        // statement after the loop leaves the next.
        if self.raised
            && matches!(s, py::Stmt::For(_) | py::Stmt::While(_))
            && self.escapes.last() == Some(&Escape::Break)
        {
            let check = self.pending_check(span_of(s));
            out.push(check);
        }
        // Likewise a `return`, `break` or `continue` recorded inside a
        // loop: leave this level too.
        if self.redirected
            && matches!(s, py::Stmt::For(_) | py::Stmt::While(_))
            && let Some(ctl) = self.try_ctls.last()
        {
            let flag = ctl.flag;
            let sp = span_of(s);
            out.push(TypedNode::new(
                TypedStatement::If(TypedIf {
                    condition: Box::new(binary(
                        BinaryOp::Ne,
                        var(flag, Ty::Int, sp),
                        int_lit(0, sp),
                        Ty::Bool,
                        sp,
                    )),
                    then_block: TypedBlock {
                        statements: vec![TypedNode::new(
                            TypedStatement::Break(None),
                            Type::Unknown,
                            sp,
                        )],
                        span: sp,
                    },
                    else_block: None,
                    span: sp,
                }),
                Type::Unknown,
                sp,
            ));
        }
        self.raised |= raised_before;
        Ok(())
    }

    fn stmt_into(&mut self, s: &py::Stmt, out: &mut Vec<Stmt>) -> Result<()> {
        let span = span_of(s);
        let push = |out: &mut Vec<Stmt>, st: TypedStatement| {
            out.push(TypedNode::new(st, Type::Unknown, span));
        };
        match s {
            py::Stmt::Pass(_) => {}
            py::Stmt::Return(r) if self.is_generator => {
                if r.value.is_some() {
                    return unsupported("a value returned from a generator", r);
                }
                self.emit_return(None, span, out);
            }
            py::Stmt::Return(r) => {
                let value = match &r.value {
                    Some(v) if self.sig.ret == Ty::Object && types::fresh_list(v) => {
                        let val = self.expr(v)?;
                        let val = self.dynamic_list(val);
                        Some(Box::new(self.coerce(val, Ty::Object)))
                    }
                    Some(v) => {
                        let ret = self.sig.ret;
                        Some(Box::new(self.expr_as(v, ret)?))
                    }
                    None if self.sig.ret == Ty::None => None,
                    None => {
                        let none = Val {
                            node: node(
                                TypedExpression::Literal(TypedLiteral::Null),
                                Ty::None,
                                span,
                            ),
                            ty: Ty::None,
                        };
                        let ret = self.sig.ret;
                        Some(Box::new(self.coerce(none, ret)))
                    }
                };
                self.emit_return(value.map(|b| *b), span, out);
            }
            py::Stmt::Expr(e) if matches!(&*e.value, py::Expr::Yield(_)) => {
                let py::Expr::Yield(y) = &*e.value else {
                    unreachable!()
                };
                let value = match &y.value {
                    // What a fiber step carries as itself goes as its address.
                    Some(v) => match self.sig.ret {
                        Ty::Gen(k) if k > 0 => {
                            let held = self.expr_as(v, types::gen_yield(k))?;
                            cast(held, Ty::Int, span)
                        }
                        _ => self.expr_as(v, Ty::Object)?,
                    },
                    None => {
                        let none = Val {
                            node: node(
                                TypedExpression::Literal(TypedLiteral::Null),
                                Ty::None,
                                span,
                            ),
                            ty: Ty::None,
                        };
                        self.coerce(none, Ty::Object)
                    }
                };
                push(out, TypedStatement::Yield(Box::new(value)));
            }
            py::Stmt::Expr(e) => {
                // A bare name of a builtin as a statement does nothing.
                if let py::Expr::Name(n) = &*e.value
                    && !self.is_variable(n.id.as_str())
                    && !self.module.funcs.contains_key(n.id.as_str())
                    && !self.module.class_index.contains_key(n.id.as_str())
                    && types::builtin_index(n.id.as_str()).is_some()
                {
                    return Ok(());
                }
                let v = self.expr(&e.value)?;
                push(out, TypedStatement::Expression(Box::new(v.node)));
            }
            py::Stmt::Assign(a) => {
                if a.targets.len() == 1
                    && self.reversed_slice_assign(&a.targets[0], &a.value, span, out)?
                {
                    return Ok(());
                }
                // A tuple literal consumed immediately by an unpacking
                // assignment has no observable tuple identity. Evaluate
                // every RHS expression first, then bind the targets in
                // order, retaining each element's inferred type.
                if let ([target], py::Expr::Tuple(source)) = (a.targets.as_slice(), &*a.value) {
                    let targets = match target {
                        py::Expr::Tuple(t) => Some(&t.elts),
                        py::Expr::List(l) => Some(&l.elts),
                        _ => None,
                    };
                    if let Some(targets) = targets.filter(|t| {
                        t.len() == source.elts.len()
                            && t.iter().all(|target| {
                                !matches!(target, py::Expr::Tuple(_) | py::Expr::List(_))
                            })
                    }) {
                        let mut values = Vec::with_capacity(source.elts.len());
                        for expr in &source.elts {
                            let value = self.expr(expr)?;
                            out.append(&mut self.hoisted);
                            values.push(self.hold(value, out, span));
                        }
                        // What a binding hoists (a `__setitem__` call
                        // checked for a raise) follows the holds it reads.
                        for (target, value) in targets.iter().zip(values) {
                            self.bind_after(target, value, span, out)?;
                        }
                        return Ok(());
                    }
                }
                // A literal that says nothing of its elements is built
                // as the list its name or field holds, which inference
                // typed by what the program puts in it.
                if let [target] = a.targets.as_slice()
                    && let Some(count) = types::unkinded_list(&a.value)
                {
                    let kind = match target {
                        py::Expr::Name(n) => match self.var_ty(n.id.as_str()) {
                            Ty::List(e) if e != Elem::Object => Some(e),
                            _ => None,
                        },
                        py::Expr::Attribute(attr) => match self.ty_of(&attr.value) {
                            Ty::Class(k) => {
                                match self.module.field(k as usize, attr.attr.as_str()) {
                                    Some((_, Ty::List(e))) if e != Elem::Object => Some(e),
                                    _ => None,
                                }
                            }
                            _ => None,
                        },
                        _ => None,
                    };
                    if let Some(e) = kind {
                        let items = if types::is_empty_list(&a.value) {
                            Vec::new()
                        } else {
                            let none =
                                node(TypedExpression::Literal(TypedLiteral::Null), Ty::None, span);
                            vec![Val {
                                node: none,
                                ty: Ty::None,
                            }]
                        };
                        let mut value = Val {
                            node: self.list_of(items, e, span),
                            ty: Ty::List(e),
                        };
                        if let Some(n) = count {
                            let times = self.expr(n)?;
                            value = self.arithmetic(py::Operator::Mult, value, times, n, span)?;
                        }
                        return self.bind(target, value, span, out);
                    }
                }
                if let ([py::Expr::Tuple(_) | py::Expr::List(_)], py::Expr::Call(c)) =
                    (a.targets.as_slice(), &*a.value)
                    && types::is_name(&c.func, "range")
                    && !self.is_variable("range")
                {
                    let value = self.expr(&a.value)?;
                    self.unpacking_range = true;
                    let bound = self.bind(&a.targets[0], value, span, out);
                    self.unpacking_range = false;
                    return bound;
                }
                // `a = b = v` evaluates `v` once and binds each target
                // to it, left to right. A local takes a run-time number
                // as itself, as inference typed it.
                let value = if let [py::Expr::Name(n)] = a.targets.as_slice()
                    && types::fresh_list(&a.value)
                    && self.var_ty(n.id.as_str()) == Ty::Object
                {
                    let v = self.expr(&a.value)?;
                    self.dynamic_list(v)
                } else if a.targets.iter().all(|t| matches!(t, py::Expr::Name(_))) {
                    self.expr_num(&a.value)?
                } else if a
                    .targets
                    .iter()
                    .all(|t| matches!(t, py::Expr::Attribute(_)))
                {
                    // A field holds a list or None as itself, and a
                    // run-time number as itself where the field is one.
                    let v = self.expr_num(&a.value)?;
                    if let Ty::Num(_) = v.ty
                        && !a.targets.iter().all(|t| self.is_num_field(t))
                    {
                        self.boxed_num(v)
                    } else {
                        v
                    }
                } else if a
                    .targets
                    .iter()
                    .all(|t| matches!(t, py::Expr::Tuple(_) | py::Expr::List(_)))
                {
                    // A tuple or None unpacked is the tuple: None raises.
                    let v = self.expr_num(&a.value)?;
                    match v.ty {
                        Ty::MaybeTuple(_) => {
                            self.tuple_present(v, "cannot unpack non-iterable NoneType object")
                        }
                        _ => self.boxed_num(v),
                    }
                } else {
                    self.expr(&a.value)?
                };
                if a.targets.len() == 1 {
                    self.bind(&a.targets[0], value, span, out)?;
                } else {
                    let held = self.hold(value, out, span);
                    for target in &a.targets {
                        let again = Val {
                            node: held.node.clone(),
                            ty: held.ty,
                        };
                        self.bind(target, again, span, out)?;
                    }
                }
            }
            py::Stmt::AnnAssign(a) => {
                let Some(v) = &a.value else {
                    // It binds nothing.
                    return Ok(());
                };
                // An annotation converts nothing: `x: float = 3` binds the
                // int 3. A dynamic value is read back as the annotation
                // says, with the check a parameter's annotation gets.
                if let Some(e) =
                    types::annotated_empty_list(&self.module.class_index, &a.annotation, v)
                {
                    let value = Val {
                        node: self.list_of(Vec::new(), e, span),
                        ty: Ty::List(e),
                    };
                    return self.bind(&a.target, value, span, out);
                }
                let value = self.expr(v)?;
                let declared =
                    types::annotated_value(&self.module.class_index, &a.annotation, value.ty);
                let value = if declared != value.ty {
                    Val {
                        node: self.coerce(value, declared),
                        ty: declared,
                    }
                } else {
                    value
                };
                self.bind(&a.target, value, span, out)?;
            }
            py::Stmt::AugAssign(a) => self.aug_assign(a, span, out)?,
            py::Stmt::If(i) => {
                self.if_chain(&i.test, &i.body, &i.elif_else_clauses, span, out)?;
            }
            py::Stmt::While(w) => {
                let cond = self.expr_num(&w.test)?;
                let condition = self.truthy(cond);
                // A test that hoists work re-does it every pass: the loop
                // becomes `while true { work; if not test: break; body }`.
                let pre = std::mem::take(&mut self.hoisted);
                // The body runs only when the test held.
                if let Some((place, true)) = self.instance_test(&w.test) {
                    self.assume_place(&place);
                }
                let else_flag = if w.orelse.is_empty() {
                    None
                } else {
                    let flag = self.temp();
                    out.push(TypedNode::new(
                        TypedStatement::Let(TypedLet {
                            name: flag,
                            ty: ir(Ty::Bool),
                            mutability: Mutability::Mutable,
                            initializer: Some(Box::new(node(
                                TypedExpression::Literal(TypedLiteral::Bool(true)),
                                Ty::Bool,
                                span,
                            ))),
                            span,
                        }),
                        Type::Unknown,
                        span,
                    ));
                    Some(flag)
                };
                let body = self.in_loop_else(else_flag, |this| this.block(&w.body, span))?;
                if pre.is_empty() {
                    push(
                        out,
                        TypedStatement::While(TypedWhile {
                            condition: Box::new(condition),
                            body,
                            span,
                        }),
                    );
                } else {
                    let mut statements = pre;
                    let stop = node(
                        TypedExpression::Unary(TypedUnary {
                            op: UnaryOp::Not,
                            operand: Box::new(condition),
                        }),
                        Ty::Bool,
                        span,
                    );
                    statements.push(TypedNode::new(
                        TypedStatement::If(TypedIf {
                            condition: Box::new(stop),
                            then_block: TypedBlock {
                                statements: vec![TypedNode::new(
                                    TypedStatement::Break(None),
                                    Type::Unknown,
                                    span,
                                )],
                                span,
                            },
                            else_block: None,
                            span,
                        }),
                        Type::Unknown,
                        span,
                    ));
                    statements.extend(body.statements);
                    push(
                        out,
                        TypedStatement::While(TypedWhile {
                            condition: Box::new(node(
                                TypedExpression::Literal(TypedLiteral::Bool(true)),
                                Ty::Bool,
                                span,
                            )),
                            body: TypedBlock { statements, span },
                            span,
                        }),
                    );
                }
                if let Some(flag) = else_flag {
                    let suite = self.loop_else(flag, &w.orelse, span)?;
                    out.push(suite);
                }
            }
            py::Stmt::For(f) => {
                let st = self.for_loop(f, span)?;
                push(out, st);
            }
            py::Stmt::Delete(d) => {
                for target in &d.targets {
                    if let py::Expr::Attribute(a) = target
                        && let Ty::Class(k) = self.ty_of(&a.value)
                        && self.module.class_range(k as usize).len() == 1
                        && self.slot_of(k as usize, a.attr.as_str())
                    {
                        let object = self.expr(&a.value)?;
                        let object = self.checked_instance(object, a.attr.as_str(), span);
                        let mut pre = std::mem::take(&mut self.hoisted);
                        let object = self.hold(object, &mut pre, span);
                        out.extend(pre);
                        self.check_stored(&object.node, k as usize, a.attr.as_str(), span);
                        out.append(&mut self.hoisted);
                        let attr = a.attr.as_str();
                        out.extend(self.mark_stored(&object.node, k as usize, attr, false, span));
                        continue;
                    }
                    // No path reads the name once it is deleted, or it would
                    // have a flag and the statement be written out.
                    if target.is_name_expr() {
                        // Python closes a generator nothing holds any more.
                        if let Ty::Gen(_) = self.ty_of(target) {
                            return unsupported("del of a generator", target);
                        }
                        continue;
                    }
                    let py::Expr::Subscript(sub) = target else {
                        return unsupported("del of anything but an item", target);
                    };
                    let stepped = matches!(&*sub.slice, py::Expr::Slice(s) if s.step.is_some());
                    if stepped && self.module.slice_class.is_none() {
                        crate::slices::note_wanted();
                        return unsupported("del of a slice with a step", target);
                    }
                    if stepped || self.changes_by_slice(sub, "__delitem__")? {
                        self.change_by_slice(sub, None, span, out)?;
                        continue;
                    }
                    if let py::Expr::Slice(slice) = &*sub.slice {
                        // The items between two places go as an empty list
                        // takes theirs.
                        if slice.lower.is_some() || slice.upper.is_some() {
                            let elem = self.ty_of(&sub.value).element().unwrap_or(Ty::Object);
                            let elem = Elem::of(elem);
                            let none = Val {
                                node: self.list_of(Vec::new(), elem, span),
                                ty: Ty::List(elem),
                            };
                            self.bind(target, none, span, out)?;
                            continue;
                        }
                        let seq = self.expr(&sub.value)?;
                        if !matches!(seq.ty, Ty::List(_)) {
                            return unsupported("del of a non-list slice", target);
                        }
                        push(
                            out,
                            TypedStatement::Expression(Box::new(method_call(
                                seq.node,
                                "clear",
                                vec![],
                                Ty::None,
                                span,
                            ))),
                        );
                        continue;
                    }
                    let seq = self.expr(&sub.value)?;
                    let stmt = match seq.ty {
                        Ty::List(e) => {
                            let i = self.expr_as(&sub.slice, Ty::Int)?;
                            elem_call("pop", e, vec![seq.node, i], span)
                        }
                        Ty::Dict(_) => {
                            let k = self.expr(&sub.slice)?;
                            self.dict_del(seq, k, span)
                        }
                        _ if self.module.any_has("__delitem__") => {
                            let key = self.expr_as(&sub.slice, Ty::Object)?;
                            let seq = self.coerce(seq, Ty::Object);
                            let done = call(DELITEM_HOOK, vec![seq, key], Ty::None, span);
                            push(out, TypedStatement::Expression(Box::new(done)));
                            let check = self.pending_check(span);
                            out.push(check);
                            continue;
                        }
                        _ => {
                            let key = self.expr_as(&sub.slice, Ty::Object)?;
                            let seq = self.coerce(seq, Ty::Object);
                            call("zb_any_delitem", vec![seq, key], Ty::None, span)
                        }
                    };
                    let fallible = match &stmt.node {
                        TypedExpression::Call(c) => self.is_fallible_callee(&c.callee),
                        _ => false,
                    };
                    push(out, TypedStatement::Expression(Box::new(stmt)));
                    if fallible {
                        let check = self.pending_check(span);
                        out.push(check);
                    }
                }
            }
            py::Stmt::Break(_) => self.emit_loop_exit(2, span, out),
            py::Stmt::Continue(_) => self.emit_loop_exit(3, span, out),
            py::Stmt::Raise(r) => {
                if r.cause.is_some() {
                    return unsupported("raise ... from ... of no exception", r);
                }
                match &r.exc {
                    None => {
                        let Some(caught) = self.caught else {
                            return unsupported("a bare `raise` outside an except clause", r);
                        };
                        let again = var(caught, Ty::Object, span);
                        out.push(self.set_pending(again, span));
                    }
                    Some(e) => {
                        if let Some((k, args)) = self.plain_raise(e) {
                            return self.raise_plain(k, args, span, out);
                        }
                        // `raise E` with a bare class is `raise E()`.
                        let value = match &**e {
                            py::Expr::Name(n)
                                if self.module.class_index.contains_key(n.id.as_str()) =>
                            {
                                let k = self.module.class_index[n.id.as_str()];
                                self.construct(k, &[], &[], &**e, span)?
                            }
                            _ => self.expr(e)?,
                        };
                        let boxed = self.coerce(value, Ty::Object);
                        out.push(self.set_pending(boxed, span));
                    }
                }
                self.raised = true;
                self.escape_into(span, out);
            }
            py::Stmt::Assert(a) => {
                // `assert isinstance(x, C)` right after `x = v`: the
                // binding checked already.
                if let py::Expr::Call(c) = &*a.test
                    && types::is_name(&c.func, "isinstance")
                    && c.arguments.args.len() == 2
                    && let py::Expr::Name(x) = &c.arguments.args[0]
                    && self.locals.narrowed.contains_key(x.id.as_str())
                {
                    return Ok(());
                }
                let test = self.expr(&a.test)?;
                let cond = self.truthy(test);
                // The message is evaluated only once the test failed.
                let mut raise = Vec::new();
                let outer_hoisted = std::mem::take(&mut self.hoisted);
                let message = match &a.msg {
                    Some(m) => Some(self.expr(m)?),
                    None => None,
                };
                raise.append(&mut std::mem::replace(&mut self.hoisted, outer_hoisted));
                match message {
                    None => {
                        self.raise_named("AssertionError", str_lit("", span), span, &mut raise);
                    }
                    Some(text) if text.ty == Ty::Str => {
                        self.raise_named("AssertionError", text.node, span, &mut raise);
                    }
                    Some(value) => {
                        self.raise_with("AssertionError", vec![value], span, &mut raise);
                    }
                }
                let failed = node(
                    TypedExpression::Unary(TypedUnary {
                        op: UnaryOp::Not,
                        operand: Box::new(cond),
                    }),
                    Ty::Bool,
                    span,
                );
                push(
                    out,
                    TypedStatement::If(TypedIf {
                        condition: Box::new(failed),
                        then_block: TypedBlock {
                            statements: raise,
                            span,
                        },
                        else_block: None,
                        span,
                    }),
                );
            }
            py::Stmt::Try(t) => self.try_stmt(t, span, out)?,
            // Any other `with` was written out before inference.
            py::Stmt::With(w) => return unsupported("async with", w),
            // Scope analysis already made the names module variables.
            py::Stmt::Global(_) => {}
            // The cells this body shares are already set up.
            py::Stmt::Nonlocal(_) => {}
            py::Stmt::FunctionDef(f) => {
                if !f.decorator_list.is_empty() {
                    return unsupported("decorators", f);
                }
                let value = self.nested_def(f, span)?;
                let target = py::Expr::Name(py::ExprName {
                    node_index: Default::default(),
                    range: f.range(),
                    id: f.name.id.clone(),
                    ctx: py::ExprContext::Store,
                });
                self.bind(&target, value, span, out)?;
            }
            // Imports were resolved when the module was collected; the
            // statement itself does nothing at run time.
            py::Stmt::Import(_) | py::Stmt::ImportFrom(_) => {}
            // A class statement of the module body: its methods are the
            // module's functions, its attributes not fixed as constants
            // are stored now, in order.
            py::Stmt::ClassDef(c) if self.module.class_index.contains_key(c.name.as_str()) => {
                let k = self.module.class_index[c.name.as_str()];
                let declared = crate::class_attrs::declared_in(c)?;
                let names: Vec<String> = declared.iter().map(|d| d.name.clone()).collect();
                for d in &declared {
                    let attr = self.class_attr_of(k, &d.name, true, span)?;
                    if attr.constant.is_some() {
                        continue;
                    }
                    // A sibling read here would be the class's, not the
                    // module's; only constants are read that way.
                    if crate::class_attrs::reads_any(d.value, &names) {
                        return unsupported(
                            format!(
                                "class attribute `{}` computed from another attribute that is not a constant",
                                d.name
                            ),
                            d.value,
                        );
                    }
                    let value = self.expr(d.value)?;
                    let ty = self.var_ty(&attr.global);
                    let value_span = crate::span_of(d.value);
                    let mut store = Vec::new();
                    self.store_global(&attr.global, value, ty, value_span, &mut store);
                    // What a value hoists may read the ones stored before.
                    out.append(&mut self.hoisted);
                    out.extend(store);
                }
            }
            other => return unsupported(types::stmt_kind(other), other),
        }
        Ok(())
    }

    /// `xs[a:b] = xs[c:d:-1]` over one list name, with bounds that
    /// cannot rebind the name: lowered as one call that reverses the
    /// elements in place when the two ranges name the same ones, so the
    /// flip of a permutation copies nothing. Anything else is left to
    /// the general slice assignment; says whether it was taken.
    fn reversed_slice_assign(
        &mut self,
        target: &py::Expr,
        value: &py::Expr,
        span: Span,
        out: &mut Vec<Stmt>,
    ) -> Result<bool> {
        let (py::Expr::Subscript(t), py::Expr::Subscript(v)) = (target, value) else {
            return Ok(false);
        };
        let (py::Expr::Name(tn), py::Expr::Name(vn)) = (&*t.value, &*v.value) else {
            return Ok(false);
        };
        let (py::Expr::Slice(ts), py::Expr::Slice(vs)) = (&*t.slice, &*v.slice) else {
            return Ok(false);
        };
        let minus_one = |e: &Option<Box<py::Expr>>| {
            matches!(e.as_deref(), Some(py::Expr::UnaryOp(u))
                if u.op == py::UnaryOp::USub
                    && matches!(&*u.operand, py::Expr::NumberLiteral(n)
                        if matches!(&n.value, py::Number::Int(i) if i.as_u64() == Some(1))))
        };
        fn pure_bound(e: &Option<Box<py::Expr>>) -> bool {
            fn pure(e: &py::Expr) -> bool {
                match e {
                    py::Expr::Name(_) | py::Expr::NumberLiteral(_) => true,
                    py::Expr::BinOp(b) => pure(&b.left) && pure(&b.right),
                    py::Expr::UnaryOp(u) => pure(&u.operand),
                    _ => false,
                }
            }
            e.as_deref().is_none_or(pure)
        }
        if tn.id != vn.id
            || ts.step.is_some()
            || !minus_one(&vs.step)
            || !pure_bound(&ts.lower)
            || !pure_bound(&ts.upper)
            || !pure_bound(&vs.lower)
            || !pure_bound(&vs.upper)
        {
            return Ok(false);
        }
        let seq = self.expr(&t.value)?;
        let Ty::List(e) = seq.ty else {
            return Ok(false);
        };
        let bounds = |this: &mut Self,
                      lower: &Option<Box<py::Expr>>,
                      upper: &Option<Box<py::Expr>>|
         -> Result<(Node, Node, Node)> {
            let mut mask = 0;
            let mut bound = |this: &mut Self, e: &Option<Box<py::Expr>>, bit: i64| match e {
                Some(e) => {
                    mask |= bit;
                    this.expr_as(e, Ty::Int)
                }
                None => Ok(int_lit(0, span)),
            };
            let lo = bound(this, lower, 1)?;
            let hi = bound(this, upper, 2)?;
            Ok((lo, hi, int_lit(mask, span)))
        };
        let (start, stop, mask) = bounds(self, &ts.lower, &ts.upper)?;
        let (rstart, rstop, rmask) = bounds(self, &vs.lower, &vs.upper)?;
        let call = call(
            &list_fn("assign_reversed_slice", e),
            vec![seq.node, start, stop, mask, rstart, rstop, rmask],
            Ty::None,
            span,
        );
        out.push(TypedNode::new(
            TypedStatement::Expression(Box::new(call)),
            Type::Unknown,
            span,
        ));
        out.push(self.pending_check(span));
        Ok(true)
    }

    /// `target op= value`. An item or attribute target has its container
    /// and index evaluated once and held; the held value is read,
    /// combined with `value` and stored back through the same holds. A
    /// name binds the combined value as an assignment does.
    fn aug_assign(&mut self, a: &py::StmtAugAssign, span: Span, out: &mut Vec<Stmt>) -> Result<()> {
        enum Place {
            Item(Box<(Val, Val)>),
            Attr(Box<Val>),
            Target,
        }
        let ty = self.ty_of(&a.target);
        let (held, place) = match &*a.target {
            py::Expr::Subscript(sub) if !matches!(&*sub.slice, py::Expr::Slice(_)) => {
                let seq =
                    self.expr_list_read(&sub.value, "'NoneType' object is not subscriptable")?;
                if !Self::stores_items(seq.ty) {
                    return unsupported(
                        format!("item assignment on {}", types::expr_kind(&sub.value)),
                        &*a.target,
                    );
                }
                let seq = self.hold_unless_plain(seq, &sub.value, span);
                let index = self.index_val(seq.ty, &sub.slice)?;
                let index = self.hold_unless_plain(index, &sub.slice, span);
                let read = self.read_item(seq.clone(), index.clone(), ty, span)?;
                let read = self.checked(read);
                // A list's item comes back held already.
                let held = if matches!(read.node.node, TypedExpression::Variable(_)) {
                    read
                } else {
                    self.hold_ahead(read, span)
                };
                (held, Place::Item(Box::new((seq, index))))
            }
            py::Expr::Attribute(attr)
                if self
                    .module_member_of(&attr.value, attr.attr.as_str())
                    .is_none()
                    && self.module.class_of_expr(&attr.value).is_none() =>
            {
                let object = self.expr(&attr.value)?;
                let object = self.hold_unless_plain(object, &attr.value, span);
                let set = self.receiver_set_of(&attr.value, object.ty);
                let read = self.attribute_via(object.clone(), attr.attr.as_str(), set, span)?;
                let read = self.checked(read);
                (self.hold_ahead(read, span), Place::Attr(Box::new(object)))
            }
            _ => {
                let read = if matches!(&*a.target, py::Expr::Name(_)) {
                    self.expr_num(&a.target)?
                } else {
                    self.expr(&a.target)?
                };
                (self.hold_unless_plain(read, &a.target, span), Place::Target)
            }
        };
        let value = if matches!(&*a.target, py::Expr::Name(_)) {
            self.expr_num(&a.value)?
        } else {
            self.expr(&a.value)?
        };
        if a.op == py::Operator::Add
            && let Ty::List(e) = held.ty
            && e.code().is_none()
        {
            let item = value.ty.element().unwrap_or(Ty::Object);
            crate::widen::note_write(&a.target, e.ty(), item);
        }
        // A number extends no container.
        let number = matches!(value.ty, Ty::Int | Ty::Float | Ty::Bool);
        if a.op == py::Operator::Add && held.ty == Ty::Object && !number {
            crate::widen::note_dynamic(&a.target);
        }
        let combined = self.combine_in_place(a.op, held, value, &a.value, span)?;
        let combined = self.checked(combined);
        if let (Place::Item(held), py::Expr::Subscript(sub)) = (&place, &*a.target) {
            note_store(&sub.value, held.0.ty, held.1.ty, combined.ty);
        }
        match place {
            Place::Item(held) => {
                let (seq, index) = *held;
                self.store_item(seq, index, combined, span, out)
            }
            Place::Attr(object) => {
                let py::Expr::Attribute(attr) = &*a.target else {
                    unreachable!()
                };
                let set = self.receiver_set_of(&attr.value, object.ty);
                let stmt =
                    self.set_attribute_via(*object, attr.attr.as_str(), combined, set, span)?;
                out.push(TypedNode::new(
                    TypedStatement::Expression(Box::new(stmt)),
                    Type::Unknown,
                    span,
                ));
                Ok(())
            }
            Place::Target => self.bind(&a.target, combined, span, out),
        }
    }

    /// Whether `target` is a field of an instance of known class that
    /// holds a run-time number.
    fn is_num_field(&self, target: &py::Expr) -> bool {
        let py::Expr::Attribute(attr) = target else {
            return false;
        };
        match self.ty_of(&attr.value) {
            Ty::Class(k) => matches!(
                self.module.field(k as usize, attr.attr.as_str()),
                Some((_, Ty::Num(_)))
            ),
            _ => false,
        }
    }

    /// `v`, the value of `e`, held as [`Self::hold_ahead`] holds it. A
    /// literal or a plain local reads the same twice and stays as it
    /// is; a cell or a global may be rebound by what runs in between.
    fn hold_unless_plain(&mut self, v: Val, e: &py::Expr, span: Span) -> Val {
        let plain = match e {
            py::Expr::NumberLiteral(_) | py::Expr::StringLiteral(_) => true,
            py::Expr::Name(n) => {
                let name = n.id.as_str();
                self.comp_symbols.contains_key(name)
                    || (self.locals.vars.contains_key(name) && !self.cells.contains_key(name))
            }
            _ => false,
        };
        if plain {
            return v;
        }
        self.hold_ahead(v, span)
    }

    /// `v` held in a temporary bound ahead of the statement, after
    /// whatever `v` itself hoisted, so it is evaluated once and before
    /// anything the statement hoists later.
    pub(crate) fn hold_ahead(&mut self, v: Val, span: Span) -> Val {
        let mut pre = Vec::new();
        let held = self.hold(v, &mut pre, span);
        self.hoisted.extend(pre);
        held
    }

    /// Keeps operands in the order they are written. `earlier` were lowered
    /// before the statements hoisted from `mark` on, which now run first: an
    /// operand those could change is held ahead of them.
    fn settle_before<'n>(&mut self, mark: usize, earlier: impl IntoIterator<Item = &'n mut Node>) {
        if self.hoisted.len() == mark {
            return;
        }
        let unsettled: Vec<&mut Node> = earlier.into_iter().filter(|n| reads_state(n)).collect();
        if unsettled.is_empty() || !self.hoisted[mark..].iter().any(runs_calls) {
            return;
        }
        let mut pre = Vec::with_capacity(unsettled.len());
        for n in unsettled {
            self.hold_node(n, &mut pre);
        }
        self.hoisted.splice(mark..mark, pre);
    }

    /// `n` bound to a temporary in `out`, and read from it.
    fn hold_node(&mut self, n: &mut Node, out: &mut Vec<Stmt>) {
        let name = self.temp();
        let (ty, span) = (n.ty.clone(), n.span);
        let read = TypedNode::new(TypedExpression::Variable(name), ty.clone(), span);
        let value = std::mem::replace(n, read);
        out.push(TypedNode::new(
            TypedStatement::Let(TypedLet {
                name,
                ty,
                mutability: Mutability::Immutable,
                initializer: Some(Box::new(value)),
                span,
            }),
            Type::Unknown,
            span,
        ));
    }

    /// `held.update(value)` of two dicts, ahead of the statement.
    fn dict_update(&mut self, held: Val, value: Val, span: Span) {
        let other = self.coerce(value, held.ty);
        let update = call(
            &tables::dict_fn("update", held.ty),
            vec![held.node, other],
            Ty::None,
            span,
        );
        self.hoisted.push(TypedNode::new(
            TypedStatement::Expression(Box::new(update)),
            Type::Unknown,
            span,
        ));
    }

    /// `held op value` for an augmented assignment. A list extends or
    /// repeats in place, so every alias of it sees the change, and is
    /// itself the result, whether the list is typed or found behind a
    /// dynamic value at run time; anything else is `held op value`.
    fn combine_in_place(
        &mut self,
        op: py::Operator,
        held: Val,
        value: Val,
        value_expr: &py::Expr,
        span: Span,
    ) -> Result<Val> {
        let method = types::in_place_dunder_name(op);
        let asks = match held.ty {
            Ty::Object => self.module.any_has(method),
            Ty::Class(k) => self.module.reaches(k as usize, method),
            Ty::Classes(s) => types::class_set_members(s)
                .into_iter()
                .any(|k| self.module.reaches(k as usize, method)),
            _ => false,
        };
        if asks {
            if let Ty::Class(k) = held.ty
                && !self.may_decline(k as usize, method, value.ty)
            {
                let this = self.checked_instance_as(
                    held.clone(),
                    "TypeError",
                    &format!(
                        "unsupported operand type(s) for {}=: 'NoneType'",
                        op_text(op)
                    ),
                    span,
                );
                if let Some(v) =
                    self.dunder(k as usize, method, this.node, vec![value.clone()], span)
                {
                    return Ok(v);
                }
            }
            let code = int_lit(types::arith_code(op), span);
            let held = self.coerce(held, Ty::Object);
            let value = self.coerce(value, Ty::Object);
            return Ok(Val {
                node: call(IN_PLACE_HOOK, vec![code, held, value], Ty::Object, span),
                ty: Ty::Object,
            });
        }
        // A dynamic value that may be a list: `+` by a sequence or a
        // dynamic value, `*` by an integer or a dynamic value. Beside
        // anything else it combines as `held op value` does.
        if held.ty == Ty::Object {
            let code = int_lit(types::arith_code(op), span);
            let node = match (op, value.ty) {
                (py::Operator::Add | py::Operator::Mult, Ty::Object) => {
                    self.object_pair_arith(op, held, value, "zb_any_arith_inplace", span)
                }
                // `d |= other`: a dict of the library's takes the items.
                (py::Operator::BitOr, Ty::Object | Ty::Dict(_) | Ty::List(_)) => {
                    let other = self.coerce(value, Ty::Object);
                    call(
                        "zb_any_arith_inplace",
                        vec![code, held.node, other],
                        Ty::Object,
                        span,
                    )
                }
                (
                    py::Operator::Add,
                    Ty::List(_)
                    | Ty::Tuple(_)
                    | Ty::Str
                    | Ty::Bytes
                    | Ty::Dict(_)
                    | Ty::Set(_)
                    | Ty::Gen(_),
                ) => {
                    let other = self.coerce(value, Ty::Object);
                    call(
                        "zb_any_arith_inplace",
                        vec![code, held.node, other],
                        Ty::Object,
                        span,
                    )
                }
                (py::Operator::Mult, Ty::Int | Ty::Bool) => {
                    let count = self.coerce(value, Ty::Int);
                    call(
                        "zb_any_arith_inplace_i64",
                        vec![code, held.node, count],
                        Ty::Object,
                        span,
                    )
                }
                _ => return self.arithmetic(op, held, value, value_expr, span),
            };
            return Ok(Val {
                node,
                ty: Ty::Object,
            });
        }
        if let (py::Operator::BitOr, Ty::Dict(_), Ty::Dict(_)) = (op, held.ty, value.ty) {
            let held = self.hold_ahead(held, span);
            self.dict_update(held.clone(), value, span);
            return Ok(held);
        }
        let Ty::List(e) = held.ty else {
            return self.arithmetic(op, held, value, value_expr, span);
        };
        let list_ty = held.ty;
        if op == py::Operator::Add && matches!(value.ty, Ty::Int | Ty::Float | Ty::Bool | Ty::None)
        {
            let message = format!("'{}' object is not iterable", self.type_name(value.ty));
            let node = self.raised_value(
                vec![held.node, value.node],
                "TypeError",
                &message,
                list_ty,
                span,
            );
            return Ok(Val { node, ty: list_ty });
        }
        // `+=` takes the items of anything iterable.
        let value = match (op, value.ty) {
            (py::Operator::Add, Ty::Str | Ty::Bytes | Ty::Dict(_) | Ty::Set(_) | Ty::Gen(_))
                if e.code().is_none() =>
            {
                Val {
                    node: self.iterable(value, span),
                    ty: Ty::List(Elem::Object),
                }
            }
            _ => value,
        };
        let statement =
            |n: Node| TypedNode::new(TypedStatement::Expression(Box::new(n)), Type::Unknown, span);
        match op {
            py::Operator::Add if matches!(value.ty, Ty::List(_) | Ty::Tuple(_) | Ty::Object) => {
                let mut pre = Vec::new();
                let list = self.hold(held, &mut pre, span);
                let items = self.coerce(value, list_ty);
                pre.push(statement(call(
                    &list_fn("extend", e),
                    vec![list.node.clone(), items],
                    Ty::None,
                    span,
                )));
                self.hoisted.extend(pre);
                Ok(list)
            }
            // `xs *= n`: the list grows by `n - 1` copies of itself, or
            // empties when `n` is not positive.
            py::Operator::Mult if matches!(value.ty, Ty::Int | Ty::Bool) => {
                let mut pre = Vec::new();
                let list = self.hold(held, &mut pre, span);
                let count = Val {
                    node: self.coerce(value, Ty::Int),
                    ty: Ty::Int,
                };
                let n = self.hold(count, &mut pre, span);
                let more = binary(
                    BinaryOp::Sub,
                    n.node.clone(),
                    int_lit(1, span),
                    Ty::Int,
                    span,
                );
                let copies = call(
                    &list_fn("repeat", e),
                    vec![list.node.clone(), more],
                    list_ty,
                    span,
                );
                let grow = call(
                    &list_fn("extend", e),
                    vec![list.node.clone(), copies],
                    Ty::None,
                    span,
                );
                let empty = method_call(list.node.clone(), "clear", vec![], Ty::None, span);
                pre.push(TypedNode::new(
                    TypedStatement::If(TypedIf {
                        condition: Box::new(binary(
                            BinaryOp::Le,
                            n.node,
                            int_lit(0, span),
                            Ty::Bool,
                            span,
                        )),
                        then_block: TypedBlock {
                            statements: vec![statement(empty)],
                            span,
                        },
                        else_block: Some(TypedBlock {
                            statements: vec![statement(grow)],
                            span,
                        }),
                        span,
                    }),
                    Type::Unknown,
                    span,
                ));
                self.hoisted.extend(pre);
                Ok(list)
            }
            _ => self.arithmetic(op, held, value, value_expr, span),
        }
    }

    /// `target = value`: a `let` the first time a name is seen in this
    /// function, an assignment afterwards; the value converted to the
    /// type inference gave the name.
    pub(crate) fn bind(
        &mut self,
        target: &py::Expr,
        value: Val,
        span: Span,
        out: &mut Vec<Stmt>,
    ) -> Result<()> {
        let n = match target {
            // A name the next statement asserts to be an instance of a
            // class: the assert's check happens here, on the value, and
            // the name holds the instance.
            py::Expr::Name(n)
                if self
                    .locals
                    .narrowed
                    .get(n.id.as_str())
                    .is_some_and(|&k| value.ty != Ty::Class(k)) =>
            {
                let k = self.locals.narrowed[n.id.as_str()];
                // The check and the value it reads run ahead of the
                // statement, with whatever the checked read hoists after
                // them.
                let mut pre = Vec::new();
                let held = self.hold(value, &mut pre, span);
                self.hoisted.append(&mut pre);
                let class = py::Expr::Name(py::ExprName {
                    node_index: Default::default(),
                    range: target.range(),
                    id: py::name::Name::new(self.module.classes[k as usize].name),
                    ctx: py::ExprContext::Load,
                });
                let test = self.isinstance(
                    Val {
                        node: held.node.clone(),
                        ty: held.ty,
                    },
                    &class,
                    span,
                )?;
                let mut raise = Vec::new();
                self.raise_named("AssertionError", str_lit("", span), span, &mut raise);
                let failed = node(
                    TypedExpression::Unary(TypedUnary {
                        op: UnaryOp::Not,
                        operand: Box::new(self.truthy(test)),
                    }),
                    Ty::Bool,
                    span,
                );
                self.hoisted.push(TypedNode::new(
                    TypedStatement::If(TypedIf {
                        condition: Box::new(failed),
                        then_block: TypedBlock {
                            statements: raise,
                            span,
                        },
                        else_block: None,
                        span,
                    }),
                    Type::Unknown,
                    span,
                ));
                let instance = Val {
                    node: self.coerce(held, Ty::Class(k)),
                    ty: Ty::Class(k),
                };
                return self.bind(target, instance, span, out);
            }
            py::Expr::Name(n) => n,
            // `C.X = v`: the class attribute's module variable.
            // `sys.stdout = f`: print writes to `f` from here on; the
            // value read from `sys.stdout` before restores it.
            py::Expr::Attribute(a)
                if self.module_member_of(&a.value, a.attr.as_str()).is_some() =>
            {
                if !matches!(&*a.value, py::Expr::Name(m) if m.id.as_str() == "sys")
                    || !matches!(a.attr.as_str(), "stdout" | "stderr")
                {
                    return unsupported("assignment to a module attribute", target);
                }
                let v = self.coerce(value, Ty::Object);
                out.push(TypedNode::new(
                    TypedStatement::Expression(Box::new(call(
                        &format!("zb_set_{}", a.attr),
                        vec![v],
                        Ty::None,
                        span,
                    ))),
                    Type::Unknown,
                    span,
                ));
                return Ok(());
            }
            py::Expr::Attribute(a) if let Some(k) = self.module.class_of_expr(&a.value) => {
                let attr = self.class_attr_of(k, a.attr.as_str(), true, span)?;
                let ty = self.var_ty(&attr.global);
                self.store_global(&attr.global, value, ty, span, out);
                return Ok(());
            }
            // `obj.attr = v`
            py::Expr::Attribute(a) => {
                let object = self.expr(&a.value)?;
                let set = self.receiver_set_of(&a.value, object.ty);
                self.raw_store = crate::protocol::is_raw_store(a);
                let stmt = self.set_attribute_via(object, a.attr.as_str(), value, set, span)?;
                out.push(TypedNode::new(
                    TypedStatement::Expression(Box::new(stmt)),
                    Type::Unknown,
                    span,
                ));
                return Ok(());
            }
            // `xs[i] = v`
            py::Expr::Subscript(sub) if self.changes_by_slice(sub, "__setitem__")? => {
                // What the value reads is made ahead of it.
                out.append(&mut self.hoisted);
                let value = self.hold(value, out, span);
                let value = self.name_of(&value, target.range());
                self.change_by_slice(sub, Some(value), span, out)?;
                return Ok(());
            }
            py::Expr::Subscript(sub) => {
                if let py::Expr::Slice(sl) = &*sub.slice {
                    let rhs_pre = std::mem::take(&mut self.hoisted);
                    let seq = self.expr_list_read(
                        &sub.value,
                        "'NoneType' object does not support item assignment",
                    )?;
                    let target_pre = std::mem::take(&mut self.hoisted);
                    self.hoisted = rhs_pre;
                    let seq_node = if target_pre.is_empty() {
                        seq.node
                    } else {
                        Self::block_value(target_pre, seq.node, seq.ty, span)
                    };
                    let elem = match seq.ty {
                        Ty::List(e) => Some(e),
                        Ty::Object => None,
                        _ => return unsupported("slice assignment on a non-list", target),
                    };
                    let source = if matches!(value.ty, Ty::List(_)) {
                        value
                    } else {
                        Val {
                            node: self.iterable(value, span),
                            ty: Ty::List(Elem::Object),
                        }
                    };
                    if let Some(e) = elem
                        && e.code().is_none()
                    {
                        let item = source.ty.element().unwrap_or(Ty::Object);
                        crate::widen::note_write(&sub.value, e.ty(), item);
                    }
                    let typed = match elem {
                        Some(e) => self.coerce(source, Ty::List(e)),
                        None => self.coerce(source, Ty::List(Elem::Object)),
                    };
                    let outer = std::mem::take(&mut self.hoisted);
                    let bounds = self.slice_bounds(sl, span)?;
                    let pre = std::mem::replace(&mut self.hoisted, outer);
                    let [start, stop, step, mask] = bounds;
                    let start = if pre.is_empty() {
                        start
                    } else {
                        Self::block_value(pre, start, Ty::Int, span)
                    };
                    let call = match elem {
                        Some(e) => call(
                            &list_fn("assign_slice", e),
                            vec![typed, seq_node, start, stop, step, mask],
                            Ty::None,
                            span,
                        ),
                        // A dynamic sequence: the runtime picks the kind.
                        None => call(
                            "zb_any_assign_slice",
                            vec![seq_node, typed, start, stop, step, mask],
                            Ty::None,
                            span,
                        ),
                    };
                    out.push(TypedNode::new(
                        TypedStatement::Expression(Box::new(call)),
                        Type::Unknown,
                        span,
                    ));
                    out.push(self.pending_check(span));
                    return Ok(());
                }
                let seq = self.expr_list_read(
                    &sub.value,
                    "'NoneType' object does not support item assignment",
                )?;
                if !Self::stores_items(seq.ty) {
                    return unsupported(
                        format!("item assignment on {}", types::expr_kind(&sub.value)),
                        target,
                    );
                }
                let index = self.index_val(seq.ty, &sub.slice)?;
                note_store(&sub.value, seq.ty, index.ty, value.ty);
                return self.store_item(seq, index, value, span, out);
            }
            // `a, b = value`: the value once, then each name an element.
            // `[a, b] = v` unpacks as `a, b = v` does.
            py::Expr::List(l) => {
                let elts: Vec<py::Expr> = l.elts.clone();
                let as_tuple = py::Expr::Tuple(py::ExprTuple {
                    elts,
                    ctx: l.ctx,
                    parenthesized: true,
                    range: l.range,
                    node_index: l.node_index.clone(),
                });
                return self.bind(&as_tuple, value, span, out);
            }
            py::Expr::Tuple(t) => {
                let starred = t.elts.iter().any(|e| matches!(e, py::Expr::Starred(_)));
                // A tuple of the targets' own arity is taken apart field
                // by field, each held before any target is bound; one of
                // another arity is unpacked as the list of its elements,
                // whose length check raises.
                if let Some(shape) = value.ty.tuple_elems()
                    && shape.len() == t.elts.len()
                    && !starred
                {
                    let (fields, _) = self.tuple_fields(value, span, Hold::Into(out));
                    let mut items = Vec::with_capacity(fields.len());
                    for field in fields {
                        items.push(self.hold(field, out, span));
                    }
                    for (elt, item) in t.elts.iter().zip(items) {
                        self.bind_after(elt, item, span, out)?;
                    }
                    return Ok(());
                }
                // A set unpacks as the list of its values, a string as
                // the list of its characters, a dict as whatever
                // iterating it yields. Too many from a set or a string
                // raises without the count.
                let bare = matches!(value.ty, Ty::Set(_) | Ty::Str)
                    || std::mem::take(&mut self.unpacking_range);
                let value = match value.ty {
                    Ty::Set(_) | Ty::Tuple(_) => Val {
                        node: self.coerce(value, Ty::List(Elem::Object)),
                        ty: Ty::List(Elem::Object),
                    },
                    Ty::Str => Val {
                        node: self.iterable(value, span),
                        ty: Ty::List(Elem::Object),
                    },
                    Ty::List(_) | Ty::Object => value,
                    // What iterating it yields, or the error that it
                    // has nothing to yield.
                    _ => Val {
                        node: self.coerce(value, Ty::Object),
                        ty: Ty::Object,
                    },
                };
                // Resolve a dynamic iterable once before reading its fields.
                let dynamic = value.ty == Ty::Object;
                if dynamic && let Some(kind) = self.unpacks_primitive_names(&t.elts) {
                    return self.bind_unpacked_primitives(t, value, kind, span, out);
                }
                let (value, source) = if dynamic {
                    let source = self.hold(value, out, span);
                    self.raise_if_none(&source.node, "TypeError", UNPACK_NONE, out);
                    let items = Val {
                        node: call(
                            "zb_any_iter",
                            vec![source.node.clone()],
                            Ty::List(Elem::Object),
                            span,
                        ),
                        ty: Ty::List(Elem::Object),
                    };
                    (items, Some(source.node))
                } else {
                    (value, None)
                };
                let elem_ty = value.ty.element().unwrap_or(Ty::Object);
                let seq = self.hold(value, out, span);
                if dynamic {
                    out.push(self.pending_check(span));
                }
                let n = t.elts.len() as i64;
                let check = match (seq.ty, source) {
                    (Ty::List(_), Some(source)) => Some(call(
                        "zb_any_expect_len_of",
                        vec![source, seq.node.clone(), int_lit(n, span)],
                        Ty::None,
                        span,
                    )),
                    (Ty::List(e), None) => Some(call(
                        &list_fn(
                            if bare {
                                "expect_len_bare"
                            } else {
                                "expect_len"
                            },
                            e,
                        ),
                        vec![seq.node.clone(), int_lit(n, span)],
                        Ty::None,
                        span,
                    )),
                    _ => None,
                };
                if let Some(check) = check {
                    out.push(TypedNode::new(
                        TypedStatement::Expression(Box::new(check)),
                        Type::Unknown,
                        span,
                    ));
                    out.push(self.pending_check(span));
                }
                let mut items = Vec::with_capacity(t.elts.len());
                for i in 0..t.elts.len() {
                    let index = int_lit(i as i64, span);
                    let item = match seq.ty {
                        Ty::List(e) => Val {
                            node: elem_call(
                                "get_unchecked",
                                e,
                                vec![seq.node.clone(), index],
                                span,
                            ),
                            ty: elem_ty,
                        },
                        _ => self.index_value(
                            Val {
                                node: seq.node.clone(),
                                ty: seq.ty,
                            },
                            index,
                            elem_ty,
                            span,
                        ),
                    };
                    items.push(self.hold(item, out, span));
                }
                for (elt, item) in t.elts.iter().zip(items) {
                    self.bind_after(elt, item, span, out)?;
                }
                return Ok(());
            }
            other => {
                return unsupported(format!("assignment to {}", types::expr_kind(other)), other);
            }
        };
        let ty = self.var_ty(n.id.as_str());
        let name = self.local_symbol(n.id.as_str());
        // A checked read here depends on the preceding unpack statements.
        // Emit its pending-exception check after the store, not in the
        // statement-wide hoist that runs before those statements.
        let check_after = self.guards
            && value.ty == Ty::Object
            && matches!(
                ty,
                Ty::Int | Ty::Float | Ty::Bool | Ty::Str | Ty::List(_) | Ty::Class(_)
            );
        // An instance assigned from its constructor is known to be one
        // until the block ends or the variable is assigned again.
        match ty {
            Ty::Class(_) => {
                if value.ty != Ty::None && self.known_instance(&value.node) {
                    self.nonnull.insert(name);
                } else {
                    self.nonnull.remove(&name);
                }
            }
            // A number stored is not None; anything else may be.
            Ty::Num(_) => {
                if value.ty.mask().is_some_and(|m| m & Ty::NUM_NONE == 0) {
                    self.nonnull.insert(name);
                } else {
                    self.nonnull.remove(&name);
                }
            }
            _ => {}
        }
        if !self.comp_symbols.contains_key(n.id.as_str())
            && let Some(cell) = self.cells.get(n.id.as_str()).copied()
        {
            if check_after {
                self.guards = false;
            }
            let value = self.coerce(value, ty);
            if check_after {
                self.guards = true;
            }
            self.in_env += 1;
            let boxed = self.coerce(Val { node: value, ty }, Ty::Object);
            self.in_env -= 1;
            let set = binary(
                BinaryOp::Assign,
                slot(var(cell, Ty::List(Elem::Object), span), 0, Ty::Object, span),
                boxed,
                Ty::None,
                span,
            );
            out.push(TypedNode::new(
                TypedStatement::Expression(Box::new(set)),
                Type::Unknown,
                span,
            ));
            if check_after {
                out.push(self.pending_check(span));
            }
            return Ok(());
        }
        if self.is_global(n.id.as_str()) {
            if check_after {
                self.guards = false;
            }
            self.store_global(n.id.as_str(), value, ty, span, out);
            if check_after {
                self.guards = true;
                out.push(self.pending_check(span));
            }
            return Ok(());
        }
        if check_after {
            self.guards = false;
        }
        let value = self.coerce(value, ty);
        if check_after {
            self.guards = true;
        }
        if !self.bound.contains(&name) {
            self.bound.push(name);
            out.push(TypedNode::new(
                TypedStatement::Let(TypedLet {
                    name,
                    ty: ir(ty),
                    mutability: Mutability::Mutable,
                    initializer: Some(Box::new(value)),
                    span,
                }),
                Type::Unknown,
                span,
            ));
            if check_after {
                out.push(self.pending_check(span));
            }
            return Ok(());
        }
        let assign = binary(BinaryOp::Assign, var(name, ty, span), value, Ty::None, span);
        out.push(TypedNode::new(
            TypedStatement::Expression(Box::new(assign)),
            Type::Unknown,
            span,
        ));
        if check_after {
            out.push(self.pending_check(span));
        }
        Ok(())
    }

    /// An `if` with its `elif`/`else` tail. What the test hoists runs
    /// before the statement, in `out`, not inside a branch.
    fn if_chain(
        &mut self,
        test: &py::Expr,
        body: &[py::Stmt],
        rest: &[py::ElifElseClause],
        span: Span,
        out: &mut Vec<Stmt>,
    ) -> Result<()> {
        // A branch the types decide is not lowered: a body written for
        // another class need not lower against this one.
        match types::static_isinstance(self.module, test, |e| self.ty_of(e)) {
            Some(true) => {
                let block = self.block(body, span)?;
                out.push(TypedNode::new(
                    TypedStatement::Block(block),
                    Type::Unknown,
                    span,
                ));
                return Ok(());
            }
            Some(false) => {
                let Some((clause, tail)) = rest.split_first() else {
                    return Ok(());
                };
                let clause_span = span_of(clause);
                return match &clause.test {
                    Some(t) => self.if_chain(t, &clause.body, tail, clause_span, out),
                    None => {
                        let block = self.block(&clause.body, clause_span)?;
                        out.push(TypedNode::new(
                            TypedStatement::Block(block),
                            Type::Unknown,
                            clause_span,
                        ));
                        Ok(())
                    }
                };
            }
            None => {}
        }
        let cond = self.expr_num(test)?;
        let condition = Box::new(self.truthy(cond));
        out.append(&mut self.hoisted);
        // What the test settles holds in the branch it selects.
        let vars = self.nonnull.clone();
        let fields = self.nonnull_fields.clone();
        for place in self.settled_places(test, true) {
            self.assume_place(&place);
        }
        let then_block = self.block(body, span)?;
        self.nonnull = vars.clone();
        self.nonnull_fields = fields.clone();
        for place in self.settled_places(test, false) {
            self.assume_place(&place);
        }
        let else_block = match rest.split_first() {
            None => None,
            Some((clause, tail)) => {
                let clause_span = span_of(clause);
                match &clause.test {
                    Some(t) => {
                        let mut statements = Vec::new();
                        self.if_chain(t, &clause.body, tail, clause_span, &mut statements)?;
                        Some(TypedBlock {
                            statements,
                            span: clause_span,
                        })
                    }
                    None => Some(self.block(&clause.body, clause_span)?),
                }
            }
        };
        self.nonnull = vars;
        self.nonnull_fields = fields;
        out.push(TypedNode::new(
            TypedStatement::If(TypedIf {
                condition,
                then_block,
                else_block,
                span,
            }),
            Type::Unknown,
            span,
        ));
        Ok(())
    }

    /// Whether list subscripts check their index here and raise
    /// IndexError themselves, reading and storing the slot directly.
    fn checks_list_index(&self) -> bool {
        self.module.class_index.contains_key("IndexError")
    }

    /// Held `seq` and the position `index` names in it, in Python's
    /// order: the list, the index, then its length. A negative index
    /// counts from the end; one out of range raises IndexError(`message`)
    /// and leaves, so the position is in bounds wherever it is used.
    ///
    /// The position is a select and the test one unsigned compare of it
    /// against the length, so an access adds only the raise arm's
    /// blocks; bounds versioning decides the select's condition and the
    /// compare. A loop carries every name bound
    /// here, so a plain list or index is used as it is.
    fn list_position(
        &mut self,
        seq: Val,
        index: Node,
        message: &str,
        span: Span,
        out: &mut Vec<Stmt>,
    ) -> (Node, Node) {
        let plain = |n: &Node| {
            matches!(
                n.node,
                TypedExpression::Variable(_) | TypedExpression::Literal(_)
            )
        };
        let xs = if plain(&seq.node) {
            seq.node
        } else {
            self.hold(seq, out, span).node
        };
        let lt = |a, b| binary(BinaryOp::Lt, a, b, Ty::Bool, span);
        let ge = |a, b| binary(BinaryOp::Ge, a, b, Ty::Bool, span);
        let zero = || int_lit(0, span);
        // A literal index at or past zero is its own position.
        if let Some(k) = int_literal_node(&index)
            && k >= 0
        {
            let len = method_call(xs.clone(), "len", vec![], Ty::Int, span);
            self.raise_if(ge(index.clone(), len), "IndexError", message, span, out);
            return (xs, index);
        }
        let i = if plain(&index) {
            index
        } else {
            self.hold(
                Val {
                    node: index,
                    ty: Ty::Int,
                },
                out,
                span,
            )
            .node
        };
        let n = self
            .hold(
                Val {
                    node: method_call(xs.clone(), "len", vec![], Ty::Int, span),
                    ty: Ty::Int,
                },
                out,
                span,
            )
            .node;
        let from_end = || binary(BinaryOp::Add, i.clone(), n.clone(), Ty::Int, span);
        let position = node(
            TypedExpression::If(TypedIfExpr {
                condition: Box::new(lt(i.clone(), zero())),
                then_branch: Box::new(from_end()),
                else_branch: Box::new(i.clone()),
            }),
            Ty::Int,
            span,
        );
        let j = self
            .hold(
                Val {
                    node: position,
                    ty: Ty::Int,
                },
                out,
                span,
            )
            .node;
        // One unsigned compare: a position still negative reads as
        // past any length.
        let unsigned = |v: Node| {
            TypedNode::new(
                TypedExpression::Cast(TypedCast {
                    expr: Box::new(v),
                    target_type: prim(PrimitiveType::U64),
                }),
                prim(PrimitiveType::U64),
                span,
            )
        };
        let outside = TypedNode::new(
            TypedExpression::Binary(TypedBinary {
                op: BinaryOp::Ge,
                left: Box::new(unsigned(j.clone())),
                right: Box::new(unsigned(n)),
            }),
            ir(Ty::Bool),
            span,
        );
        self.raise_if(outside, "IndexError", message, span, out);
        (xs, j)
    }

    /// `seq[i]` for a sequence value and an int index already lowered.
    fn index_value(&mut self, seq: Val, index: Node, elem_ty: Ty, span: Span) -> Val {
        self.index_value_as(seq, index, elem_ty, "list", span)
    }

    /// [`Self::index_value`], an out-of-range index of a list naming
    /// `what` the list stands for: `list`, or `tuple` for a tuple read
    /// as the list of its elements.
    fn index_value_as(
        &mut self,
        seq: Val,
        index: Node,
        elem_ty: Ty,
        what: &str,
        span: Span,
    ) -> Val {
        if let Ty::List(e) = seq.ty
            && self.checks_list_index()
        {
            let what = if matches!(e, Elem::Array(_)) {
                "array"
            } else {
                what
            };
            let mut pre = Vec::new();
            let (xs, j) = self.list_position(
                seq,
                index,
                &format!("{what} index out of range"),
                span,
                &mut pre,
            );
            // Read where it is checked: a call later in the expression
            // runs before the expression does, and may shrink the list.
            let read = self.hold(
                Val {
                    node: list_slot(xs, j, e, span),
                    ty: e.ty(),
                },
                &mut pre,
                span,
            );
            self.hoisted.extend(pre);
            if e.ty() == elem_ty {
                return read;
            }
            return Val {
                node: self.coerce(read, elem_ty),
                ty: elem_ty,
            };
        }
        // A list's element comes out as the list's kind, then as the
        // type wanted when that differs (a dict's keys, read as they are
        // typed).
        if let Ty::List(e) = seq.ty
            && e.ty() != elem_ty
        {
            let read = Val {
                node: elem_call("get", e, vec![seq.node, index], span),
                ty: e.ty(),
            };
            return Val {
                node: self.coerce(read, elem_ty),
                ty: elem_ty,
            };
        }
        let node = match seq.ty {
            Ty::List(e) => elem_call("get", e, vec![seq.node, index], span),
            // An index only the runtime knows reads the tuple as the
            // list of its elements.
            Ty::Tuple(_) => {
                let e = Elem::of(elem_ty);
                let items = Val {
                    node: self.coerce(seq, Ty::List(e)),
                    ty: Ty::List(e),
                };
                return self.index_value_as(items, index, elem_ty, "tuple", span);
            }
            Ty::Str => call("zb_str_get", vec![seq.node, index], Ty::Str, span),
            Ty::Bytes => call("zb_bytes_index", vec![seq.node, index], Ty::Int, span),
            // A set by position, as `iter_len` left it.
            Ty::Set(_) => {
                let at = self.set_iter_at(seq, index, span);
                return Val {
                    node: self.coerce(at, elem_ty),
                    ty: elem_ty,
                };
            }
            _ => call(
                "zb_any_getitem_i64",
                vec![seq.node, index],
                Ty::Object,
                span,
            ),
        };
        Val { node, ty: elem_ty }
    }

    /// `for x in <sequence>`: an index loop over the sequence held once,
    /// with the element bound at the top of each iteration.
    fn for_sequence(
        &mut self,
        f: &py::StmtFor,
        extra: Vec<Stmt>,
        span: Span,
    ) -> Result<TypedStatement> {
        let seq = self.expr_list_read(&f.iter, "'NoneType' object is not iterable")?;
        if let Ty::Gen(_) = seq.ty {
            return self.for_generator(f, seq, extra, span);
        }
        // An instance is read through what its `__iter__` gives; one
        // without the method is an iterator itself.
        let mut seq = seq;
        if let Ty::Class(k) = seq.ty
            && self.module.method_sig(k as usize, "__iter__").is_some()
        {
            let obj = self.checked_instance_as(
                seq,
                "TypeError",
                "'NoneType' object is not iterable",
                span,
            );
            let mut pre = Vec::new();
            let held = self.hold(obj, &mut pre, span);
            self.hoisted.extend(pre);
            let iterator = self.dunder(k as usize, "__iter__", held.node.clone(), Vec::new(), span);
            let Some(iterator) = iterator else {
                return unsupported(
                    "iterating an instance whose __iter__ takes arguments",
                    &*f.iter,
                );
            };
            seq = iterator;
        }
        match seq.ty {
            Ty::Gen(_) => return self.for_generator(f, seq, extra, span),
            Ty::Class(k) if self.is_iterator_class(k) => {
                return self.for_iterator(f, seq, k, extra, span);
            }
            _ => {}
        }
        self.for_items(f, seq, None, extra, span)
    }

    /// Whether the instances of class `k` are iterators.
    fn is_iterator_class(&self, k: u16) -> bool {
        self.module
            .method_sig(k as usize, "__next__")
            .is_some_and(|(sig, _)| sig.params.len() == 1)
    }

    /// `while True { x = it.__next__(); if StopIteration { break }; body }`
    /// for an iterator of class `k`.
    fn for_iterator(
        &mut self,
        f: &py::StmtFor,
        it: Val,
        k: u16,
        extra: Vec<Stmt>,
        span: Span,
    ) -> Result<TypedStatement> {
        let it = self.checked_instance_as(
            it,
            "TypeError",
            "'NoneType' object is not an iterator",
            span,
        );
        let mut prologue = std::mem::take(&mut self.hoisted);
        let held = self.hold(it, &mut prologue, span);
        let item = self
            .invoke(k as usize, "__next__", held.node, Vec::new(), span)
            .expect("an iterator class");
        let mut body = std::mem::take(&mut self.hoisted);
        let item = self.hold(item, &mut body, span);
        let ended = vec![TypedNode::new(
            TypedStatement::Break(None),
            Type::Unknown,
            span,
        )];
        let ended = self.take_exhausted(ended, span);
        body.extend(ended);
        body.push(self.pending_check(span));
        self.bind_after(&f.target, item, span, &mut body)?;
        self.in_loop(|this| -> Result<()> {
            for s in &f.body {
                this.stmt(s, &mut body)?;
            }
            Ok(())
        })?;
        body.extend(extra);
        prologue.push(one_pass(body, span));
        Ok(TypedStatement::Block(TypedBlock {
            statements: prologue,
            span,
        }))
    }

    /// Whether a loop over a value of type `ty` reads it an item at a
    /// time, as what it is when it runs says.
    fn is_pulled(ty: Ty) -> bool {
        matches!(
            ty,
            Ty::Object
                | Ty::Unknown
                | Ty::Gen(_)
                | Ty::Class(_)
                | Ty::Classes(_)
                | Ty::File(types::Mode::Text)
                // Refused when it runs.
                | Ty::Int
                | Ty::Float
                | Ty::Bool
                | Ty::None
        )
    }

    /// What follows a read of a source that may have raised: the loop is
    /// left, or an iterator that goes on gives its turn to what was raised.
    fn source_raised(&mut self, span: Span) -> Stmt {
        if !self.resuming {
            return self.pending_check(span);
        }
        let statements = vec![
            TypedStatement::Yield(Box::new(self.zero_of(Ty::Object, span))),
            TypedStatement::Continue,
        ];
        TypedNode::new(
            TypedStatement::If(TypedIf {
                condition: Box::new(self.pending(span)),
                then_block: TypedBlock {
                    statements: statements
                        .into_iter()
                        .map(|s| TypedNode::new(s, Type::Unknown, span))
                        .collect(),
                    span,
                },
                else_block: None,
                span,
            }),
            Type::Unknown,
            span,
        )
    }

    /// A loop over `sources` in step, which ends with the first to run
    /// out. Each is a list read by position; one that gives its items one
    /// at a time refills its list when it is read past the end (see
    /// `zb_iter_source`). The target binds the item of a lone source, or
    /// one target each; with `index_from`, the pair of the position
    /// counted from there and that.
    fn for_pulled(
        &mut self,
        f: &py::StmtFor,
        sources: Vec<Val>,
        index_from: Option<Node>,
        extra: Vec<Stmt>,
        span: Span,
    ) -> Result<TypedStatement> {
        struct Cursor {
            items: Node,
            elem: Elem,
            /// What refills `items`, for a source that is not a list.
            source: Option<Node>,
            at: InternedString,
        }
        let assign = |name: InternedString, value: Node| {
            expression_stmt(
                binary(
                    BinaryOp::Assign,
                    var(name, Ty::Int, span),
                    value,
                    Ty::None,
                    span,
                ),
                span,
            )
        };
        let counter = |name: InternedString, from: Node| {
            TypedNode::new(
                TypedStatement::Let(TypedLet {
                    name,
                    ty: ir(Ty::Int),
                    mutability: Mutability::Mutable,
                    initializer: Some(Box::new(from)),
                    span,
                }),
                Type::Unknown,
                span,
            )
        };
        let plus_one = |name: InternedString| {
            binary(
                BinaryOp::Add,
                var(name, Ty::Int, span),
                int_lit(1, span),
                Ty::Int,
                span,
            )
        };
        let leave = || TypedNode::new(TypedStatement::Break(None), Type::Unknown, span);
        let when = |condition: Node, statements: Vec<Stmt>| {
            TypedNode::new(
                TypedStatement::If(TypedIf {
                    condition: Box::new(condition),
                    then_block: TypedBlock { statements, span },
                    else_block: None,
                    span,
                }),
                Type::Unknown,
                span,
            )
        };
        let mut prologue = std::mem::take(&mut self.hoisted);
        // Every source is evaluated before any is read from.
        let given: Vec<Val> = sources
            .into_iter()
            .map(|v| {
                let v = match v.ty {
                    Ty::List(_) => v,
                    ty if Self::is_pulled(ty) => Val {
                        node: self.coerce(v, Ty::Object),
                        ty: Ty::Object,
                    },
                    _ => Val {
                        node: self.iterable(v, span),
                        ty: Ty::List(Elem::Object),
                    },
                };
                prologue.append(&mut self.hoisted);
                self.hold(v, &mut prologue, span)
            })
            .collect();
        let index = index_from.map(|start| {
            let name = self.temp();
            prologue.push(counter(name, start));
            name
        });
        let mut cursors = Vec::with_capacity(given.len());
        for v in given {
            let at = self.temp();
            let (items, elem, source) = match v.ty {
                Ty::List(e) => (v.node, e, None),
                _ => {
                    let mut held = |node: Node, ty: Ty| {
                        let held = self.hold(Val { node, ty }, &mut prologue, span);
                        prologue.push(self.pending_check(span));
                        held.node
                    };
                    let source = held(
                        call("zb_iter_source", vec![v.node], Ty::Object, span),
                        Ty::Object,
                    );
                    let anys = Ty::List(Elem::Object);
                    let items = held(
                        call("zb_iter_items", vec![source.clone()], anys, span),
                        anys,
                    );
                    (items, Elem::Object, Some(source))
                }
            };
            prologue.push(counter(at, int_lit(0, span)));
            cursors.push(Cursor {
                items,
                elem,
                source,
                at,
            });
        }
        let mut body = Vec::new();
        let mut items = Vec::with_capacity(cursors.len());
        for c in cursors {
            let past = binary(
                BinaryOp::Ge,
                var(c.at, Ty::Int, span),
                method_call(c.items.clone(), "len", vec![], Ty::Int, span),
                Ty::Bool,
                span,
            );
            let refill = match c.source {
                None => vec![leave()],
                Some(source) => {
                    let more = self.temp();
                    let more_let = TypedNode::new(
                        TypedStatement::Let(TypedLet {
                            name: more,
                            ty: ir(Ty::Bool),
                            mutability: Mutability::Immutable,
                            initializer: Some(Box::new(call(
                                "zb_iter_refill",
                                vec![source, c.items.clone()],
                                Ty::Bool,
                                span,
                            ))),
                            span,
                        }),
                        Type::Unknown,
                        span,
                    );
                    let none_left = node(
                        TypedExpression::Unary(TypedUnary {
                            op: UnaryOp::Not,
                            operand: Box::new(var(more, Ty::Bool, span)),
                        }),
                        Ty::Bool,
                        span,
                    );
                    let raised = self.source_raised(span);
                    vec![
                        more_let,
                        raised,
                        when(none_left, vec![leave()]),
                        assign(c.at, int_lit(0, span)),
                    ]
                }
            };
            body.push(when(past, refill));
            let read = Val {
                node: list_slot(c.items, var(c.at, Ty::Int, span), c.elem, span),
                ty: c.elem.ty(),
            };
            items.push(self.hold(read, &mut body, span));
            body.push(assign(c.at, plus_one(c.at)));
        }
        let index = index.map(|name| {
            let held = self.hold(
                Val {
                    node: var(name, Ty::Int, span),
                    ty: Ty::Int,
                },
                &mut body,
                span,
            );
            body.push(assign(name, plus_one(name)));
            held
        });
        let target = match index {
            Some(index) => {
                let py::Expr::Tuple(t) = &*f.target else {
                    unreachable!("an enumerate loop binds a pair");
                };
                self.bind_after(&t.elts[0], index, span, &mut body)?;
                &t.elts[1]
            }
            None => &*f.target,
        };
        if let [item] = &items[..] {
            self.bind_after(target, item.clone(), span, &mut body)?;
        } else {
            let py::Expr::Tuple(targets) = target else {
                unreachable!("a zip loop binds a tuple");
            };
            for (target, item) in targets.elts.iter().zip(items) {
                self.bind_after(target, item, span, &mut body)?;
            }
        }
        self.in_loop(|this| -> Result<()> {
            for s in &f.body {
                this.stmt(s, &mut body)?;
            }
            Ok(())
        })?;
        body.extend(extra);
        prologue.push(one_pass(body, span));
        Ok(TypedStatement::Block(TypedBlock {
            statements: prologue,
            span,
        }))
    }

    /// A loop over the items of `seq` by position. With `index_from`,
    /// the target is a pair bound to the position counted from there
    /// and the item, as `enumerate` yields them.
    fn for_items(
        &mut self,
        f: &py::StmtFor,
        seq: Val,
        index_from: Option<Node>,
        extra: Vec<Stmt>,
        span: Span,
    ) -> Result<TypedStatement> {
        if Self::is_pulled(seq.ty) {
            return self.for_pulled(f, vec![seq], index_from, extra, span);
        }
        // A tuple iterates as the list of its elements, whose kind is
        // the element the loop variable takes.
        let seq = self.tuple_as_list(seq);
        let elem_ty = seq.ty.element().unwrap_or(Ty::Object);
        // The iterator is evaluated once, before the loop.
        let mut prologue = std::mem::take(&mut self.hoisted);
        let seq = match seq.ty {
            // A dict iterates over a snapshot of its keys.
            Ty::Dict(_) => {
                let keys = self.table_items(seq, span);
                self.hold(keys, &mut prologue, span)
            }
            _ => self.hold(seq, &mut prologue, span),
        };
        // The index origin is evaluated once as well.
        let index_from = index_from.map(|start| {
            self.hold(
                Val {
                    node: start,
                    ty: Ty::Int,
                },
                &mut prologue,
                span,
            )
        });
        let counter = self.temp();
        if let Ty::List(e) = seq.ty {
            return self.for_list_items(
                f, seq, e, elem_ty, counter, index_from, extra, prologue, span,
            );
        }
        let len = match seq.ty {
            Ty::Str => call("zb_str_chars_len", vec![seq.node.clone()], Ty::Int, span),
            Ty::Bytes => call("zb_str_len", vec![seq.node.clone()], Ty::Int, span),
            Ty::Set(_) => call(
                &tables::set_fn("iter_len", seq.ty),
                vec![seq.node.clone()],
                Ty::Int,
                span,
            ),
            _ => method_call(seq.node.clone(), "len", vec![], Ty::Int, span),
        };
        let item = self.index_value(
            Val {
                node: seq.node.clone(),
                ty: seq.ty,
            },
            var(counter, Ty::Int, span),
            elem_ty,
            span,
        );
        // What reading the item hoists (a checked read of a dynamic
        // element) runs inside the body, ahead of the binding.
        let mut body = std::mem::take(&mut self.hoisted);
        match index_from {
            Some(start) => {
                let py::Expr::Tuple(t) = &*f.target else {
                    unreachable!("an enumerate loop binds a pair");
                };
                let index = Val {
                    node: binary(
                        BinaryOp::Add,
                        start.node,
                        var(counter, Ty::Int, span),
                        Ty::Int,
                        span,
                    ),
                    ty: Ty::Int,
                };
                self.bind_after(&t.elts[0], index, span, &mut body)?;
                self.bind_after(&t.elts[1], item, span, &mut body)?;
            }
            None => self.bind_after(&f.target, item, span, &mut body)?,
        }
        self.in_loop(|this| -> Result<()> {
            for s in &f.body {
                this.stmt(s, &mut body)?;
            }
            Ok(())
        })?;
        body.extend(extra);
        let loop_stmt = TypedStatement::For(TypedFor {
            pattern: Box::new(TypedNode::new(
                TypedPattern::Identifier {
                    name: counter,
                    mutability: Mutability::Mutable,
                },
                prim(PrimitiveType::I64),
                span,
            )),
            iterator: Box::new(TypedNode::new(
                TypedExpression::Range(TypedRange {
                    start: Some(Box::new(int_lit(0, span))),
                    end: Some(Box::new(len)),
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

    /// [`Self::for_items`] over a list `seq` of kind `e`, held: `i = 0;
    /// while i < len(seq) { x = seq[i]; i += 1; body }`. The length is
    /// read on every step, as a list iterator does, so items appended in
    /// the body are visited; the header's `0 <= i < len` is all the read
    /// needs, since nothing runs between the test and the read.
    #[allow(clippy::too_many_arguments)]
    fn for_list_items(
        &mut self,
        f: &py::StmtFor,
        seq: Val,
        e: Elem,
        elem_ty: Ty,
        counter: InternedString,
        index_from: Option<Val>,
        extra: Vec<Stmt>,
        mut prologue: Vec<Stmt>,
        span: Span,
    ) -> Result<TypedStatement> {
        let int_let = |name, mutability, ty: Type, value: Node| {
            TypedNode::new(
                TypedStatement::Let(TypedLet {
                    name,
                    ty,
                    mutability,
                    initializer: Some(Box::new(value)),
                    span,
                }),
                Type::Unknown,
                span,
            )
        };
        let i = || var(counter, Ty::Int, span);
        prologue.push(int_let(
            counter,
            Mutability::Mutable,
            ir(Ty::Int),
            int_lit(0, span),
        ));
        let test = binary(
            BinaryOp::Lt,
            i(),
            method_call(seq.node.clone(), "len", vec![], Ty::Int, span),
            Ty::Bool,
            span,
        );
        let read = Val {
            node: list_slot(seq.node.clone(), i(), e, span),
            ty: e.ty(),
        };
        let read = if e.ty() == elem_ty {
            read
        } else {
            Val {
                node: self.coerce(read, elem_ty),
                ty: elem_ty,
            }
        };
        let mut body = std::mem::take(&mut self.hoisted);
        let item = self.hold(read, &mut body, span);
        let index = index_from.map(|start| {
            self.hold(
                Val {
                    node: binary(BinaryOp::Add, start.node, i(), Ty::Int, span),
                    ty: Ty::Int,
                },
                &mut body,
                span,
            )
        });
        body.push(TypedNode::new(
            TypedStatement::Expression(Box::new(binary(
                BinaryOp::Assign,
                i(),
                binary(BinaryOp::Add, i(), int_lit(1, span), Ty::Int, span),
                Ty::None,
                span,
            ))),
            Type::Unknown,
            span,
        ));
        match index {
            Some(index) => {
                let py::Expr::Tuple(t) = &*f.target else {
                    unreachable!("an enumerate loop binds a pair");
                };
                self.bind_after(&t.elts[0], index, span, &mut body)?;
                self.bind_after(&t.elts[1], item, span, &mut body)?;
            }
            None => self.bind_after(&f.target, item, span, &mut body)?,
        }
        self.in_loop(|this| -> Result<()> {
            for s in &f.body {
                this.stmt(s, &mut body)?;
            }
            Ok(())
        })?;
        body.extend(extra);
        prologue.push(TypedNode::new(
            TypedStatement::While(TypedWhile {
                condition: Box::new(test),
                body: TypedBlock {
                    statements: body,
                    span,
                },
                span,
            }),
            Type::Unknown,
            span,
        ));
        Ok(TypedStatement::Block(TypedBlock {
            statements: prologue,
            span,
        }))
    }

    /// `for a, b, ... in zip(xs, ys, ...)` over lists: one counter, the
    /// loop running while every list still has an element at it (each
    /// length read again every round, as a list's iterator reads it),
    /// each element read in place and bound to its target.
    fn for_zip(
        &mut self,
        f: &py::StmtFor,
        seqs: Vec<Val>,
        extra: Vec<Stmt>,
        span: Span,
    ) -> Result<TypedStatement> {
        let py::Expr::Tuple(targets) = &*f.target else {
            unreachable!("a zip loop binds a tuple");
        };
        let mut prologue = std::mem::take(&mut self.hoisted);
        let held: Vec<Val> = seqs
            .into_iter()
            .map(|seq| self.hold(seq, &mut prologue, span))
            .collect();
        let counter = self.temp();
        let i = || var(counter, Ty::Int, span);
        prologue.push(TypedNode::new(
            TypedStatement::Let(TypedLet {
                name: counter,
                ty: ir(Ty::Int),
                mutability: Mutability::Mutable,
                initializer: Some(Box::new(int_lit(0, span))),
                span,
            }),
            Type::Unknown,
            span,
        ));
        let mut test: Option<Node> = None;
        for seq in &held {
            let more = binary(
                BinaryOp::Lt,
                i(),
                method_call(seq.node.clone(), "len", vec![], Ty::Int, span),
                Ty::Bool,
                span,
            );
            test = Some(match test {
                None => more,
                Some(t) => binary(BinaryOp::And, t, more, Ty::Bool, span),
            });
        }
        let mut body = Vec::new();
        let mut items = Vec::with_capacity(held.len());
        for seq in &held {
            let Ty::List(e) = seq.ty else {
                unreachable!("a zip loop over lists");
            };
            let read = Val {
                node: list_slot(seq.node.clone(), i(), e, span),
                ty: e.ty(),
            };
            items.push(self.hold(read, &mut body, span));
        }
        body.push(TypedNode::new(
            TypedStatement::Expression(Box::new(binary(
                BinaryOp::Assign,
                i(),
                binary(BinaryOp::Add, i(), int_lit(1, span), Ty::Int, span),
                Ty::None,
                span,
            ))),
            Type::Unknown,
            span,
        ));
        for (target, item) in targets.elts.iter().zip(items) {
            self.bind_after(target, item, span, &mut body)?;
        }
        self.in_loop(|this| -> Result<()> {
            for s in &f.body {
                this.stmt(s, &mut body)?;
            }
            Ok(())
        })?;
        body.extend(extra);
        prologue.push(TypedNode::new(
            TypedStatement::While(TypedWhile {
                condition: Box::new(test.expect("two or more sequences")),
                body: TypedBlock {
                    statements: body,
                    span,
                },
                span,
            }),
            Type::Unknown,
            span,
        ));
        Ok(TypedStatement::Block(TypedBlock {
            statements: prologue,
            span,
        }))
    }

    fn for_loop(&mut self, f: &py::StmtFor, span: Span) -> Result<TypedStatement> {
        if f.orelse.is_empty() {
            return self.for_with_body(f, Vec::new(), span);
        }
        // `for/else` as `while/else`: a flag every `break` clears, and
        // the `else` suite after the loop when it still stands and no
        // exception is pending.
        let flag = self.temp();
        let mut statements = vec![TypedNode::new(
            TypedStatement::Let(TypedLet {
                name: flag,
                ty: ir(Ty::Bool),
                mutability: Mutability::Mutable,
                initializer: Some(Box::new(node(
                    TypedExpression::Literal(TypedLiteral::Bool(true)),
                    Ty::Bool,
                    span,
                ))),
                span,
            }),
            Type::Unknown,
            span,
        )];
        self.for_else = Some(flag);
        let loop_stmt = self.for_with_body(f, Vec::new(), span)?;
        statements.push(TypedNode::new(loop_stmt, Type::Unknown, span));
        statements.push(self.loop_else(flag, &f.orelse, span)?);
        Ok(TypedStatement::Block(TypedBlock { statements, span }))
    }

    /// The `else` suite of a loop: run when the loop's flag still stands
    /// (no `break` cleared it) and no exception is leaving.
    fn loop_else(&mut self, flag: InternedString, orelse: &[py::Stmt], span: Span) -> Result<Stmt> {
        let not_pending = node(
            TypedExpression::Unary(TypedUnary {
                op: UnaryOp::Not,
                operand: Box::new(self.pending(span)),
            }),
            Ty::Bool,
            span,
        );
        let condition = binary(
            BinaryOp::And,
            var(flag, Ty::Bool, span),
            not_pending,
            Ty::Bool,
            span,
        );
        Ok(TypedNode::new(
            TypedStatement::If(TypedIf {
                condition: Box::new(condition),
                then_block: self.block(orelse, span)?,
                else_block: None,
                span,
            }),
            Type::Unknown,
            span,
        ))
    }

    /// The dict or set a loop reads in place, and what of each entry:
    /// `for k in d`, `d.keys()`, `d.values()`, `for k, v in d.items()`,
    /// `for x in s`.
    fn table_walk(&mut self, f: &py::StmtFor) -> Result<Option<(Val, tables::Walk)>> {
        let pair = matches!(&*f.target, py::Expr::Tuple(t)
            if t.elts.len() == 2 && !t.elts.iter().any(|e| matches!(e, py::Expr::Starred(_))));
        let (receiver, walk) = match &*f.iter {
            py::Expr::Call(c) if c.arguments.args.is_empty() && c.arguments.keywords.is_empty() => {
                let py::Expr::Attribute(a) = &*c.func else {
                    return Ok(None);
                };
                let walk = match a.attr.as_str() {
                    "keys" => tables::Walk::Keys,
                    "values" => tables::Walk::Values,
                    "items" if pair => tables::Walk::Items,
                    _ => return Ok(None),
                };
                if !matches!(self.ty_of(&a.value), Ty::Dict(_)) {
                    return Ok(None);
                }
                (&*a.value, walk)
            }
            e if matches!(self.ty_of(e), Ty::Dict(_) | Ty::Set(_)) => (e, tables::Walk::Keys),
            _ => return Ok(None),
        };
        let table = self.expr(receiver)?;
        if !matches!(table.ty, Ty::Dict(_) | Ty::Set(_)) {
            return Err(Error::unsupported_span(
                "a loop over a dict or set typed otherwise when lowered",
                span_of(receiver),
            ));
        }
        Ok(Some((table, walk)))
    }

    /// The call `iter` is when it is `zip` of several iterables and
    /// `target` has a name for the item of each.
    fn zip_bound_by<'e>(&self, iter: &'e py::Expr, target: &py::Expr) -> Option<&'e py::ExprCall> {
        let py::Expr::Call(c) = iter else {
            return None;
        };
        let py::Expr::Tuple(targets) = target else {
            return None;
        };
        let starred = |es: &[py::Expr]| es.iter().any(|e| matches!(e, py::Expr::Starred(_)));
        (types::is_name(&c.func, "zip")
            && self.names_builtin("zip")
            && c.arguments.keywords.is_empty()
            && (2..=8).contains(&c.arguments.args.len())
            && targets.elts.len() == c.arguments.args.len()
            && !starred(&targets.elts)
            && !starred(&c.arguments.args))
        .then_some(c)
    }

    /// `for x in range(...)` as a counted loop; anything else iterates
    /// by index over a sequence. `extra` statements follow the body.
    fn for_with_body(
        &mut self,
        f: &py::StmtFor,
        extra: Vec<Stmt>,
        span: Span,
    ) -> Result<TypedStatement> {
        if f.is_async {
            return unsupported("async for", f);
        }
        // `for i, x in enumerate(xs)` counts alongside the sequence: no
        // list of pairs is built.
        if let py::Expr::Call(c) = &*f.iter
            && types::is_name(&c.func, "enumerate")
            && self.names_builtin("enumerate")
            && matches!(c.arguments.args.len(), 1 | 2)
            && c.arguments
                .keywords
                .iter()
                .all(|k| k.arg.as_ref().is_some_and(|a| a == "start"))
            && c.arguments.args.len() + c.arguments.keywords.len() <= 2
            && !matches!(c.arguments.args[0], py::Expr::Starred(_))
            && matches!(&*f.target, py::Expr::Tuple(t) if t.elts.len() == 2 && !t.elts.iter().any(|e| matches!(e, py::Expr::Starred(_))))
        {
            let py::Expr::Tuple(pair) = &*f.target else {
                unreachable!("matched a pair");
            };
            // `for i, (a, b) in enumerate(zip(xs, ys))` the same way.
            let zipped = self.zip_bound_by(&c.arguments.args[0], &pair.elts[1]);
            let read: &[py::Expr] = match zipped {
                Some(z) => &z.arguments.args,
                None => &c.arguments.args[..1],
            };
            let mut seqs = Vec::with_capacity(read.len());
            for a in read {
                let v = self.expr(a)?;
                seqs.push(self.hold_ahead(v, span));
            }
            let start = match (c.arguments.args.get(1), c.arguments.keywords.first()) {
                (Some(s), _) => self.expr_as(s, Ty::Int)?,
                (None, Some(kw)) => self.expr_as(&kw.value, Ty::Int)?,
                (None, None) => int_lit(0, span),
            };
            let start = self.enumerate_start(start, span);
            if zipped.is_some() {
                return self.for_pulled(f, seqs, Some(start), extra, span);
            }
            let seq = seqs.pop().expect("one sequence");
            return self.for_items(f, seq, Some(start), extra, span);
        }
        // `for a, b in zip(xs, ys)` reads them all in step: no pair is
        // built.
        if let Some(c) = self.zip_bound_by(&f.iter, &f.target) {
            let mut seqs = Vec::with_capacity(c.arguments.args.len());
            for a in c.arguments.args.iter() {
                let v = self.expr(a)?;
                seqs.push(self.hold_ahead(v, span));
            }
            if seqs.len() > 1 && seqs.iter().all(|v| matches!(v.ty, Ty::List(_))) {
                return self.for_zip(f, seqs, extra, span);
            }
            return self.for_pulled(f, seqs, None, extra, span);
        }
        // A dict's keys, values or pairs, or a set's values, read in
        // place.
        if let Some((table, walk)) = self.table_walk(f)? {
            return self.for_table(f, table, walk, extra, span);
        }
        fn is_range(e: &py::Expr) -> Option<&py::ExprCall> {
            match e {
                py::Expr::Call(c)
                    if types::is_name(&c.func, "range") && c.arguments.keywords.is_empty() =>
                {
                    Some(c)
                }
                _ => None,
            }
        }
        // `reversed(range(a, b))` counts down from `b - 1` to `a`.
        let reversed = match &*f.iter {
            py::Expr::Call(r)
                if types::is_name(&r.func, "reversed")
                    && r.arguments.keywords.is_empty()
                    && r.arguments.args.len() == 1 =>
            {
                is_range(&r.arguments.args[0]).filter(|c| (1..=2).contains(&c.arguments.args.len()))
            }
            _ => None,
        };
        let reversed = reversed.filter(|_| self.names_builtin("reversed"));
        let range = is_range(&f.iter)
            .or(reversed)
            .filter(|_| self.names_builtin("range"));
        let (Some(c), py::Expr::Name(target)) = (range, &*f.target) else {
            return self.for_sequence(f, extra, span);
        };
        let (start, end, step) = match c.arguments.args.as_ref() {
            // Each bound is read once, the first before the second.
            _ if reversed.is_some() => {
                let (low, high) = match c.arguments.args.as_ref() {
                    [end] => (None, end),
                    [start, end] => (Some(start), end),
                    _ => unreachable!("reversed ranges take one or two bounds"),
                };
                let mut held = Vec::new();
                let low = match low {
                    Some(low) => {
                        let low = self.expr_as(low, Ty::Int)?;
                        let low = self.hold(
                            Val {
                                node: low,
                                ty: Ty::Int,
                            },
                            &mut held,
                            span,
                        );
                        self.hoisted.append(&mut held);
                        Some(low.node)
                    }
                    None => None,
                };
                let high = self.expr_as(high, Ty::Int)?;
                let high = self.hold(
                    Val {
                        node: high,
                        ty: Ty::Int,
                    },
                    &mut held,
                    span,
                );
                self.hoisted.append(&mut held);
                let less_one = |n: Node| binary(BinaryOp::Sub, n, int_lit(1, span), Ty::Int, span);
                (
                    less_one(high.node),
                    low.map(less_one).unwrap_or_else(|| int_lit(-1, span)),
                    Some(int_lit(-1, span)),
                )
            }
            [end] => (int_lit(0, span), self.expr_as(end, Ty::Int)?, None),
            [start, end] => (
                self.expr_as(start, Ty::Int)?,
                self.expr_as(end, Ty::Int)?,
                None,
            ),
            [start, end, step] => (
                self.expr_as(start, Ty::Int)?,
                self.expr_as(end, Ty::Int)?,
                Some(self.expr_as(step, Ty::Int)?),
            ),
            _ => return unsupported("range() with more than three arguments", &*f.iter),
        };
        // The bounds are evaluated once, before the loop.
        let mut pre = std::mem::take(&mut self.hoisted);
        // A step that is not a non-zero literal is checked once, at
        // entry: range() raises on a zero step before the first
        // iteration. The bounds are held first so they keep their order.
        let (start, end, step) = match step {
            Some(s) if !int_literal_node(&s).is_some_and(|v| v != 0) => {
                let mut held = [start, end, s].map(|n| {
                    self.hold(
                        Val {
                            node: n,
                            ty: Ty::Int,
                        },
                        &mut pre,
                        span,
                    )
                    .node
                });
                let mut raise = Vec::new();
                self.raise_named(
                    "ValueError",
                    str_lit("range() arg 3 must not be zero", span),
                    span,
                    &mut raise,
                );
                pre.push(TypedNode::new(
                    TypedStatement::If(TypedIf {
                        condition: Box::new(binary(
                            BinaryOp::Eq,
                            held[2].clone(),
                            int_lit(0, span),
                            Ty::Bool,
                            span,
                        )),
                        then_block: TypedBlock {
                            statements: raise,
                            span,
                        },
                        else_block: None,
                        span,
                    }),
                    Type::Unknown,
                    span,
                ));
                let step = std::mem::replace(&mut held[2], int_lit(0, span));
                let [start, end, _] = held;
                (start, end, Some(step))
            }
            other => (start, end, other),
        };
        let (start, end, step) = match step {
            Some(s) => {
                let [start, end, s] = self.counter_fits([start, end, s], span, &mut pre);
                (start, end, Some(s))
            }
            None => (start, end, None),
        };
        // The loop counts in the target itself when the target is a
        // plain int local the body never assigns and the step's sign is
        // known; a shared, global or object-typed target, or one the
        // body writes (a nested loop over the same name), is assigned
        // from a hidden counter each time round, since the range runs on
        // regardless.
        let body_writes_target = Scope::shared(&f.body).bound.contains(target.id.as_str());
        let step_sign = match c.arguments.args.get(2) {
            _ if reversed.is_some() => Some(-1),
            None => Some(1),
            Some(e) => types::int_literal(e).map(|v| v.signum()),
        };
        let direct = !self.cells.contains_key(target.id.as_str())
            && !self.is_global(target.id.as_str())
            && self.var_ty(target.id.as_str()) == Ty::Int
            && !body_writes_target
            && step_sign.is_some_and(|sign| sign != 0);
        // A direct loop assigns the target the start and leaves it one
        // step past the last value it ran with; Python leaves the target
        // as it was when the range is empty, else the last value. The
        // bounds are held so the loop runs only when the range is not
        // empty and its end can be put right.
        let (start, end, step, ran, fixup) = if direct {
            let held_start = self.hold(
                Val {
                    node: start,
                    ty: Ty::Int,
                },
                &mut pre,
                span,
            );
            let held_end = self.hold(
                Val {
                    node: end,
                    ty: Ty::Int,
                },
                &mut pre,
                span,
            );
            let step_node = step.map(|step| {
                self.hold(
                    Val {
                        node: step,
                        ty: Ty::Int,
                    },
                    &mut pre,
                    span,
                )
                .node
            });
            let name = self.local_symbol(target.id.as_str());
            let counter = || var(name, Ty::Int, span);
            let (past_end, ran) = if step_sign == Some(1) {
                (
                    binary(
                        BinaryOp::Ge,
                        counter(),
                        held_end.node.clone(),
                        Ty::Bool,
                        span,
                    ),
                    binary(
                        BinaryOp::Gt,
                        held_end.node.clone(),
                        held_start.node.clone(),
                        Ty::Bool,
                        span,
                    ),
                )
            } else {
                (
                    binary(
                        BinaryOp::Le,
                        counter(),
                        held_end.node.clone(),
                        Ty::Bool,
                        span,
                    ),
                    binary(
                        BinaryOp::Lt,
                        held_end.node.clone(),
                        held_start.node.clone(),
                        Ty::Bool,
                        span,
                    ),
                )
            };
            let back = binary(
                BinaryOp::Sub,
                counter(),
                step_node.clone().unwrap_or_else(|| int_lit(1, span)),
                Ty::Int,
                span,
            );
            // A `break` leaves the counter at the value it ran with,
            // short of the end; only a run to the end steps back.
            let fixup = TypedNode::new(
                TypedStatement::If(TypedIf {
                    condition: Box::new(past_end),
                    then_block: TypedBlock {
                        statements: vec![TypedNode::new(
                            TypedStatement::Expression(Box::new(binary(
                                BinaryOp::Assign,
                                counter(),
                                back,
                                Ty::None,
                                span,
                            ))),
                            Type::Unknown,
                            span,
                        )],
                        span,
                    },
                    else_block: None,
                    span,
                }),
                Type::Unknown,
                span,
            );
            (
                held_start.node,
                held_end.node,
                step_node,
                Some(ran),
                Some(fixup),
            )
        } else {
            (start, end, step, None, None)
        };
        let name = if direct {
            let name = self.local_symbol(target.id.as_str());
            if !self.bound.contains(&name) {
                self.bound.push(name);
            }
            name
        } else {
            self.temp()
        };
        // The target stays short of the end, the other way round for a
        // step down.
        if direct {
            let (from, to) = (self.range_of(&start), self.range_of(&end));
            let range = if step_sign == Some(1) {
                (from.0, to.1 - 1)
            } else {
                (to.0 + 1, from.1)
            };
            self.ranges.insert(name, range);
        }
        let mut statements = Vec::new();
        if !direct {
            let counter = Val {
                node: var(name, Ty::Int, span),
                ty: Ty::Int,
            };
            self.bind(&f.target, counter, span, &mut statements)?;
        }
        self.in_loop(|this| -> Result<()> {
            for s in &f.body {
                this.stmt(s, &mut statements)?;
            }
            Ok(())
        })?;
        self.ranges.remove(&name);
        statements.extend(extra);
        let body = TypedBlock { statements, span };
        let loop_stmt = TypedStatement::For(TypedFor {
            pattern: Box::new(TypedNode::new(
                TypedPattern::Identifier {
                    name,
                    mutability: Mutability::Mutable,
                },
                prim(PrimitiveType::I64),
                span_of(target),
            )),
            // The IR's range has no step; a stepped `range(...)` is kept
            // as the call, which the counted-loop lowering reads as well.
            iterator: Box::new(TypedNode::new(
                match step {
                    None => TypedExpression::Range(TypedRange {
                        start: Some(Box::new(start)),
                        end: Some(Box::new(end)),
                        inclusive: false,
                    }),
                    Some(step) => TypedExpression::Call(TypedCall {
                        callee: Box::new(var(intern("range"), Ty::Unknown, span_of(&*c.func))),
                        positional_args: vec![start, end, step],
                        named_args: Vec::new(),
                        type_args: Vec::new(),
                    }),
                },
                Type::Unknown,
                span_of(&*f.iter),
            )),
            body,
        });
        let Some(ran) = ran else {
            if pre.is_empty() {
                return Ok(loop_stmt);
            }
            let mut statements = pre;
            statements.push(TypedNode::new(loop_stmt, Type::Unknown, span));
            return Ok(TypedStatement::Block(TypedBlock { statements, span }));
        };
        let mut guarded = vec![TypedNode::new(loop_stmt, Type::Unknown, span)];
        guarded.extend(fixup);
        let mut statements = pre;
        statements.push(TypedNode::new(
            TypedStatement::If(TypedIf {
                condition: Box::new(ran),
                then_block: TypedBlock {
                    statements: guarded,
                    span,
                },
                else_block: None,
                span,
            }),
            Type::Unknown,
            span,
        ));
        Ok(TypedStatement::Block(TypedBlock { statements, span }))
    }

    // ─── Imported modules ──────────────────────────────────────────

    /// The member `value.attr` names when `value` is an imported
    /// module's name that no variable shadows.
    fn module_member_of(&self, value: &py::Expr, attr: &str) -> Option<stdlib::Member> {
        if !types::rooted_at_import(&self.module.imports, value) {
            return None;
        }
        // `os.path.join`: the submodule's member, named through it.
        if let py::Expr::Attribute(sub) = value {
            return self.module_member_of(&sub.value, &format!("{}.{attr}", sub.attr.as_str()));
        }
        let py::Expr::Name(m) = value else {
            return None;
        };
        if self.is_variable(m.id.as_str()) {
            return None;
        }
        self.module.module_member(m.id.as_str(), attr)
    }

    /// The AttributeError of a name the imported module does not have.
    fn absent_member(&mut self, a: &py::ExprAttribute, ty: Ty, span: Span) -> Option<Val> {
        let py::Expr::Name(m) = &*a.value else {
            return None;
        };
        if self.is_variable(m.id.as_str()) {
            return None;
        }
        let module = self.module.imports.get(m.id.as_str())?;
        let submodule = module == "os" && a.attr.as_str() == "path";
        if !stdlib::is_known(module)
            || submodule
            || matches!(module.as_str(), "typing" | "__future__")
            || self
                .module
                .module_member(m.id.as_str(), a.attr.as_str())
                .is_some()
        {
            return None;
        }
        let message = format!("module '{module}' has no attribute '{}'", a.attr);
        let node = self.raised_value(Vec::new(), "AttributeError", &message, ty, span);
        Some(Val { node, ty })
    }

    /// A module member read as a value: a constant, or what the library
    /// computes for it. A function is not a value here.
    fn member_value(
        &mut self,
        member: stdlib::Member,
        name: &str,
        e: &py::Expr,
        span: Span,
    ) -> Result<Val> {
        Ok(match member {
            stdlib::Member::Float(f) => Val {
                node: node(
                    TypedExpression::Literal(TypedLiteral::Float(f)),
                    Ty::Float,
                    span,
                ),
                ty: Ty::Float,
            },
            stdlib::Member::Int(i) => Val {
                node: int_lit(i, span),
                ty: Ty::Int,
            },
            stdlib::Member::Str(s) => Val {
                node: str_lit(s, span),
                ty: Ty::Str,
            },
            stdlib::Member::Value { ty, zb } => Val {
                node: call(zb, Vec::new(), ty, span),
                ty,
            },
            stdlib::Member::ArrayType => {
                return unsupported(format!("`{name}` as a value"), e);
            }
            stdlib::Member::Binary(_) => Val {
                node: self.callable_value(e)?,
                ty: Ty::Object,
            },
            stdlib::Member::Func { zb, .. } if zb.starts_with("zb_bisect_") => Val {
                node: call(
                    "zb_func_new",
                    vec![
                        code_of(&format!("{zb}_call"), span),
                        int_lit(zyntax_builtins::functions::VARIADIC_ARITY, span),
                        self.list_of(Vec::new(), Elem::Object, span),
                    ],
                    Ty::Object,
                    span,
                ),
                ty: Ty::Object,
            },
            stdlib::Member::Func { .. } => {
                return unsupported(format!("`{name}` of a module as a value"), e);
            }
        })
    }

    /// `array(typecode[, initializer])`: the array of the typecode,
    /// filled from the initializer's items, which are converted as the
    /// typecode requires and copied, so the array shares nothing with
    /// what it was made from. The typecode is the array's static type,
    /// so it has to be spelled out.
    fn array_new(
        &mut self,
        args: &[py::Expr],
        keywords: &[py::Keyword],
        c: &py::ExprCall,
        span: Span,
    ) -> Result<Val> {
        if !keywords.is_empty() {
            return Err(Error::unsupported("keyword arguments to array()", c)
                .with_help(crate::diagnostics::KEYWORD_HELP));
        }
        let (Some(first), true) = (args.first(), args.len() <= 2) else {
            return unsupported(format!("array() with {} argument(s)", args.len()), c);
        };
        let py::Expr::StringLiteral(code) = first else {
            return unsupported(
                "array() with a typecode that is not a string literal; the typecode is the array's type",
                first,
            );
        };
        let typecode = code.value.to_str();
        let code = match stdlib::array_code(typecode) {
            Ok(code) => code,
            Err(why) => {
                return unsupported(format!("array typecode {typecode:?}: {why}"), first);
            }
        };
        let elem = Elem::Array(code);
        let target = Ty::List(elem);
        let Some(init) = args.get(1) else {
            return Ok(Val {
                node: self.list_of(Vec::new(), elem, span),
                ty: target,
            });
        };
        let source = self.expr(init)?;
        let node = match source.ty {
            // The same typecode: a copy of its own.
            Ty::List(e) if e == elem => {
                call(&list_fn("copy", elem), vec![source.node], target, span)
            }
            Ty::List(_) | Ty::Tuple(_) => self.coerce(source, target),
            // A set or a generator: its items first.
            Ty::Set(_) | Ty::Gen(_) => {
                let items = Val {
                    node: self.iterable(source, span),
                    ty: Ty::List(Elem::Object),
                };
                self.coerce(items, target)
            }
            // A dynamic value: bytes are copied as the typed bytes are,
            // anything else goes through its items.
            Ty::Object => {
                let mut pre = Vec::new();
                let x = self.hold(source, &mut pre, span);
                self.hoisted.extend(pre);
                let is_bytes = binary(
                    BinaryOp::Eq,
                    call("zb_any_category", vec![x.node.clone()], Ty::Int, span),
                    int_lit(zyntax_builtins::BYTES_CATEGORY, span),
                    Ty::Bool,
                    span,
                );
                let bytes = Val {
                    node: call("zb_box_get_str", vec![x.node.clone()], Ty::Bytes, span),
                    ty: Ty::Bytes,
                };
                // What a branch hoists runs only when that branch does.
                let outer = std::mem::take(&mut self.hoisted);
                let mut copy = Vec::new();
                let copied = self.array_from_bytes(bytes, code, span, &mut copy);
                let mut then_pre = std::mem::take(&mut self.hoisted);
                then_pre.append(&mut copy);
                let items = Val {
                    node: self.iterable(x, span),
                    ty: Ty::List(Elem::Object),
                };
                let converted = self.coerce(items, target);
                let else_pre = std::mem::replace(&mut self.hoisted, outer);
                let mut out = Vec::new();
                let value = self.conditional_value(
                    is_bytes,
                    (then_pre, copied),
                    (else_pre, converted),
                    target,
                    span,
                    &mut out,
                );
                self.hoisted.extend(out);
                value
            }
            Ty::Bytes => {
                let mut pre = Vec::new();
                let value = self.array_from_bytes(source, code, span, &mut pre);
                Self::block_value(pre, value, target, span)
            }
            Ty::Str => {
                return unsupported("array() from a string", init);
            }
            _ => {
                return unsupported("array() from a value that is not iterable", init);
            }
        };
        Ok(Val { node, ty: target })
    }

    /// The array of `code` holding `data`'s bytes as `frombytes` reads
    /// them: a list of zeros of the length they fill, then the copy. The
    /// statements go to `out`; the value is the list.
    fn array_from_bytes(
        &mut self,
        data: Val,
        code: crate::types::Code,
        span: Span,
        out: &mut Vec<Stmt>,
    ) -> Node {
        let elem = Elem::Array(code);
        let target = Ty::List(elem);
        let data = self.hold(data, out, span);
        let size = call("zb_str_len", vec![data.node.clone()], Ty::Int, span);
        let count = binary(
            BinaryOp::Div,
            size.clone(),
            int_lit(code.itemsize(), span),
            Ty::Int,
            span,
        );
        let ragged = binary(
            BinaryOp::Ne,
            binary(
                BinaryOp::Rem,
                size,
                int_lit(code.itemsize(), span),
                Ty::Int,
                span,
            ),
            int_lit(0, span),
            Ty::Bool,
            span,
        );
        let mut raise = Vec::new();
        self.raise_named(
            "ValueError",
            str_lit("bytes length not a multiple of item size", span),
            span,
            &mut raise,
        );
        out.push(TypedNode::new(
            TypedStatement::If(TypedIf {
                condition: Box::new(ragged),
                then_block: TypedBlock {
                    statements: raise,
                    span,
                },
                else_block: None,
                span,
            }),
            Type::Unknown,
            span,
        ));
        let zero = Val {
            node: int_lit(0, span),
            ty: Ty::Int,
        };
        let one = self.list_of(vec![zero], elem, span);
        let zeros = call(&list_fn("repeat", elem), vec![one, count], target, span);
        let xs = self.hold(
            Val {
                node: zeros,
                ty: target,
            },
            out,
            span,
        );
        out.push(TypedNode::new(
            TypedStatement::Expression(Box::new(call(
                "zb_bytes_copy_out",
                vec![
                    data.node,
                    crate::bytes::field(xs.node.clone(), "data", Ty::Int, span),
                ],
                Ty::Int,
                span,
            ))),
            Type::Unknown,
            span,
        ));
        xs.node
    }

    /// A call to a module's function: arguments converted to the
    /// declared parameter types, the library function called.
    fn stdlib_call(
        &mut self,
        member: stdlib::Member,
        name: &str,
        args: &[py::Expr],
        keywords: &[py::Keyword],
        c: &py::ExprCall,
        span: Span,
    ) -> Result<Val> {
        if let stdlib::Member::ArrayType = member {
            return self.array_new(args, keywords, c, span);
        }
        // `operator.add(a, b)`: the operator itself.
        if let stdlib::Member::Binary(op) = member {
            if args.len() != 2 || !keywords.is_empty() {
                return unsupported(format!("calling `{name}` with these arguments"), c);
            }
            let l = self.expr(&args[0])?;
            let r = self.expr(&args[1])?;
            return self.arithmetic(op, l, r, &args[1], span);
        }
        let ints = |a: &py::Expr| matches!(self.ty_of(a), Ty::Int | Ty::Bool | Ty::Unknown);
        let member = stdlib::of_any_size(member, args.iter().all(ints));
        let stdlib::Member::Func { params, ret, zb } = member else {
            return unsupported(format!("calling `{name}`, which is not a function"), c);
        };
        // A function with keywords or defaults is called with every
        // argument in its place.
        let filled;
        let (args, keywords) = match stdlib::keyword_params(zb) {
            Some(table) => {
                let Some(all) = types::keywords_positional(table, 0, true, args, keywords) else {
                    return unsupported(format!("calling `{name}` with these arguments"), c);
                };
                filled = all;
                (&filled[..], &[][..])
            }
            None => (args, keywords),
        };
        if !keywords.is_empty() {
            return Err(
                Error::unsupported(format!("keyword arguments to `{name}`"), c)
                    .with_help(crate::diagnostics::KEYWORD_HELP),
            );
        }
        if let Some(op) = zb
            .strip_prefix("zb_bisect_")
            .map(|side| format!("bisect_{side}"))
            .or_else(|| {
                zb.strip_prefix("zb_insort_")
                    .map(|side| format!("insort_{side}"))
            })
        {
            if !(2..=4).contains(&args.len()) {
                return unsupported(
                    format!("calling `{name}` with {} argument(s)", args.len()),
                    c,
                );
            }
            let source = self.expr(&args[0])?;
            let Ty::List(elem) = source.ty else {
                return unsupported("bisect on a non-list", &args[0]);
            };
            let mut pre = std::mem::take(&mut self.hoisted);
            let source = self.hold(source, &mut pre, span);
            self.hoisted.extend(pre);
            let value = self.expr_as(&args[1], elem.ty())?;
            let low = if let Some(arg) = args.get(2) {
                self.expr_as(arg, Ty::Int)?
            } else {
                int_lit(0, span)
            };
            let high = if let Some(arg) = args.get(3) {
                self.expr_as(arg, Ty::Int)?
            } else {
                method_call(source.node.clone(), "len", vec![], Ty::Int, span)
            };
            let result = Val {
                node: call(
                    &list_fn(&op, elem),
                    vec![source.node, value, low, high],
                    ret,
                    span,
                ),
                ty: ret,
            };
            return Ok(self.guard(result, span));
        }
        // Forms with a default or a second signature.
        let (params, zb): (Vec<Ty>, &str) = match (zb, args.len()) {
            // With the class in the program, leaving is raising it.
            ("zb_exit", 0 | 1) if self.module.class_index.contains_key("SystemExit") => {
                let mut pre = Vec::new();
                let code = match args.first() {
                    Some(a) => vec![self.expr(a)?],
                    None => Vec::new(),
                };
                self.raise_with("SystemExit", code, span, &mut pre);
                self.hoisted.extend(pre);
                return Ok(Val {
                    node: node(TypedExpression::Literal(TypedLiteral::Null), Ty::None, span),
                    ty: Ty::None,
                });
            }
            ("zb_exit", 0) => {
                return Ok(Val {
                    node: call("zb_exit", vec![int_lit(0, span)], Ty::None, span),
                    ty: Ty::None,
                });
            }
            ("zb_exit", 1) if matches!(&args[0], py::Expr::NoneLiteral(_)) => {
                return Ok(Val {
                    node: call("zb_exit", vec![int_lit(0, span)], Ty::None, span),
                    ty: Ty::None,
                });
            }
            ("zb_math_log", 2) => (vec![Ty::Float, Ty::Float], "zb_math_log_base"),
            ("zb_random_seed", 0) => (Vec::new(), "zb_random_seed_clock"),
            ("zb_stringio_new", 0) => (Vec::new(), "zb_stringio_empty"),
            ("zb_struct_unpack", 2) | ("zb_struct_calcsize", 1) => {
                let Some(py::Expr::StringLiteral(fmt)) = args.first() else {
                    return unsupported("struct with a format that is not a literal", c);
                };
                let text = fmt.value.to_str();
                let Some((big, fields, size)) = stdlib::struct_format(text) else {
                    return unsupported(format!("the struct format {text:?}"), c);
                };
                if zb == "zb_struct_calcsize" {
                    return Ok(Val {
                        node: int_lit(size, span),
                        ty: Ty::Int,
                    });
                }
                return self.struct_unpack(&args[1], big, &fields, size, span);
            }
            // The one codec here is hex, named by a literal.
            ("zb_codecs_decode", 2) => {
                let Some(py::Expr::StringLiteral(codec)) = args.get(1) else {
                    return unsupported("codecs.decode with a codec that is not a literal", c);
                };
                let codec = codec.value.to_str().to_lowercase();
                if codec != "hex" && codec != "hex_codec" {
                    return unsupported(format!("the `{codec}` codec"), c);
                }
                let data = self.expr_as(&args[0], Ty::Bytes)?;
                return Ok(Val {
                    node: call("zb_bytes_from_hex", vec![data], Ty::Bytes, span),
                    ty: Ty::Bytes,
                });
            }
            ("zb_random_seed", 1) if matches!(&args[0], py::Expr::NoneLiteral(_)) => {
                return Ok(Val {
                    node: call("zb_random_seed_clock", vec![], Ty::None, span),
                    ty: Ty::None,
                });
            }
            ("zb_random_randrange", 2) => (vec![Ty::Int, Ty::Int], "zb_random_randrange2"),
            ("zb_random_randrange", 3) => (vec![Ty::Int, Ty::Int, Ty::Int], "zb_random_randrange3"),
            ("zb_list_reduce", 2) => (
                vec![Ty::Object, Ty::List(Elem::Object)],
                "zb_list_reduce_first",
            ),
            _ => (params.to_vec(), zb),
        };
        if args.len() != params.len() {
            return unsupported(
                format!(
                    "calling `{name}` with {} argument(s); it takes {}",
                    args.len(),
                    params.len()
                ),
                c,
            );
        }
        let mut lowered = Vec::with_capacity(args.len());
        for (a, &want) in args.iter().zip(params.iter()) {
            // The function `reduce` applies: a value it can be called
            // through, whatever spells it.
            if zb.starts_with("zb_list_reduce") && lowered.is_empty() {
                lowered.push(self.callable_value(a)?);
                continue;
            }
            let v = self.expr_num(a)?;
            if num::argument_converts(v.ty, want) {
                lowered.push(self.coerce(v, want));
                continue;
            }
            let v = self.boxed_num(v);
            let node = match (v.ty, want) {
                (Ty::Object, Ty::Float) => call("zb_any_real", vec![v.node], Ty::Float, span),
                // A sequence of dynamic values: a string's characters,
                // a typed list boxed.
                (t, Ty::List(Elem::Object)) if t != Ty::List(Elem::Object) => {
                    self.iterable(v, span)
                }
                _ => self.coerce(v, want),
            };
            lowered.push(node);
        }
        Ok(Val {
            node: call(zb, lowered, ret, span),
            ty: ret,
        })
    }

    // ─── Iteration builtins ────────────────────────────────────────

    /// A value as a `List<Any>` to iterate: a typed list boxed, a string
    /// its characters, a dynamic value whatever it iterates as.
    /// The class an expression names: a bare name of one of the
    /// program's classes that no variable shadows.
    fn class_named(&self, e: &py::Expr) -> Option<usize> {
        let py::Expr::Name(n) = e else {
            return None;
        };
        if self.is_variable(n.id.as_str()) {
            return None;
        }
        self.module.class_index.get(n.id.as_str()).copied()
    }

    /// Whether a call of the builtin `name` with these arguments is one
    /// the direct lowering handles: the arity the builtin has, no
    /// keywords, and integer bounds for `range`.
    fn builtin_takes(&self, name: &str, c: &py::ExprCall) -> bool {
        let args = &c.arguments.args;
        if !c.arguments.keywords.is_empty()
            || args.iter().any(|a| matches!(a, py::Expr::Starred(_)))
        {
            return false;
        }
        match name {
            "range" => {
                (1..=3).contains(&args.len())
                    && args.iter().all(|a| {
                        matches!(self.ty_of(a), Ty::Int | Ty::Bool | Ty::Object | Ty::Unknown)
                    })
            }
            "len" | "abs" | "repr" | "hash" | "ord" | "chr" | "id" | "iter" | "next" => {
                args.len() == 1
            }
            "str" | "int" | "float" | "bool" | "list" | "tuple" | "set" | "frozenset" | "dict" => {
                args.len() <= 1
            }
            "format" => matches!(args.len(), 1 | 2),
            "sorted" | "reversed" | "enumerate" | "sum" | "any" | "all" => {
                (1..=2).contains(&args.len())
            }
            "min" | "max" | "zip" | "map" | "filter" | "print" => !args.is_empty(),
            "round" | "divmod" | "pow" | "isinstance" => (1..=3).contains(&args.len()),
            _ => false,
        }
    }

    /// The key `index_val` evaluated for a dict, as the lookup takes it.
    fn dict_key_of(&mut self, key: Val) -> (Node, String) {
        match key.ty {
            Ty::Str => (key.node, "_str".to_string()),
            Ty::Tuple(k) => (key.node, format!("_{}", types::tuple_suffix(k))),
            _ => (self.coerce(key, Ty::Object), String::new()),
        }
    }

    /// The index `slice` evaluated as a container of type `container`
    /// reads and stores by it: an int for a sequence, a dict's key as
    /// its own type when that is a string or a shape, else as it is.
    fn index_val(&mut self, container: Ty, slice: &py::Expr) -> Result<Val> {
        match container {
            Ty::List(_) | Ty::Tuple(_) | Ty::TupleOf(_) | Ty::Str | Ty::Bytes => {
                self.note_index(slice);
                if let Some(refused) = self.refused_index(container, slice) {
                    return Ok(refused);
                }
                let at = self.expr_num(slice)?;
                let node = if at.ty == Ty::Object {
                    let span = at.node.span;
                    let node = call("zb_any_position", vec![at.node], Ty::Int, span);
                    let checked = Val { node, ty: Ty::Int };
                    if self.guards {
                        self.guard(checked, span).node
                    } else {
                        checked.node
                    }
                } else {
                    self.coerce(at, Ty::Int)
                };
                Ok(Val { node, ty: Ty::Int })
            }
            // A typed dict's key as it is, for the probe rule to take;
            // the library dict's as a string, a shape, or a box.
            Ty::Dict(_) if tables::key_stored(container) != Ty::Object => self.expr(slice),
            Ty::Dict(_) => match self.ty_of(slice) {
                Ty::Str => Ok(Val {
                    node: self.expr_as(slice, Ty::Str)?,
                    ty: Ty::Str,
                }),
                Ty::Tuple(_) => self.expr(slice),
                // A key that cannot hash stays as it is, for the table
                // operation to raise on.
                Ty::List(_) | Ty::Dict(_) | Ty::Set(_) => self.expr(slice),
                _ => Ok(Val {
                    node: self.expr_as(slice, Ty::Object)?,
                    ty: Ty::Object,
                }),
            },
            _ => self.expr(slice),
        }
    }

    /// What raises for `slice`, a literal or a variable that is no
    /// position in a `container`.
    fn refused_index(&mut self, container: Ty, slice: &py::Expr) -> Option<Val> {
        if !matches!(
            slice,
            py::Expr::Name(_)
                | py::Expr::StringLiteral(_)
                | py::Expr::NumberLiteral(_)
                | py::Expr::Tuple(_)
                | py::Expr::NoneLiteral(_)
        ) {
            return None;
        }
        let given = self.ty_of(slice);
        if !matches!(
            given,
            Ty::Str | Ty::Float | Ty::None | Ty::List(_) | Ty::Tuple(_) | Ty::Dict(_)
        ) {
            return None;
        }
        let (of, given) = (self.type_name(container), self.type_name(given));
        let message = match container {
            Ty::Str => format!("string indices must be integers, not '{given}'"),
            Ty::Bytes => format!("byte indices must be integers or slices, not {given}"),
            _ => format!("{of} indices must be integers or slices, not {given}"),
        };
        let span = span_of(slice);
        let node = self.raised_value(Vec::new(), "TypeError", &message, Ty::Int, span);
        Some(Val { node, ty: Ty::Int })
    }

    /// `seq[index]` read as `ty`, `index` from `index_val`.
    fn read_item(&mut self, seq: Val, index: Val, ty: Ty, span: Span) -> Result<Val> {
        match seq.ty {
            Ty::List(_) | Ty::Tuple(_) | Ty::Str | Ty::Bytes => {
                Ok(self.index_value(seq, index.node, ty, span))
            }
            Ty::TupleOf(e) => Ok(self.index_value_as(
                Val {
                    node: seq.node,
                    ty: Ty::List(e),
                },
                index.node,
                ty,
                "tuple",
                span,
            )),
            Ty::Dict(_) => Ok(self.dict_get(seq, index, ty, span)),
            Ty::Class(k) if crate::records::is_record(k as usize) => {
                self.record_read(k as usize, seq, index, span)
            }
            // An instance answers through its class's `__getitem__`.
            Ty::Class(k) => {
                match self.dunder(k as usize, "__getitem__", seq.node, vec![index], span) {
                    Some(r) => Ok(r),
                    None => Err(crate::diagnostics::no_protocol(
                        &self.module.classes[k as usize].name,
                        "__getitem__",
                        span,
                    )),
                }
            }
            _ => {
                let o = self.coerce(seq, Ty::Object);
                let node = if index.ty == Ty::Int {
                    call("zb_any_getitem_i64", vec![o, index.node], Ty::Object, span)
                } else {
                    let key = self.coerce(index, Ty::Object);
                    call("zb_any_getitem", vec![o, key], Ty::Object, span)
                };
                Ok(Val {
                    node,
                    ty: Ty::Object,
                })
            }
        }
    }

    /// Whether `seq[i] = v` is lowered for a `seq` of type `ty`: a list,
    /// dict, instance or dynamic value.
    fn stores_items(ty: Ty) -> bool {
        matches!(ty, Ty::List(_) | Ty::Dict(_) | Ty::Object | Ty::Class(_))
    }

    /// `seq[index] = value`, `index` from `index_val`, into `out`.
    fn store_item(
        &mut self,
        seq: Val,
        index: Val,
        value: Val,
        span: Span,
        out: &mut Vec<Stmt>,
    ) -> Result<()> {
        let stmt = match seq.ty {
            // The value, the list, the index, then the check, and the
            // slot stored directly.
            Ty::List(e) if self.checks_list_index() => {
                // An integer array narrows the value to its width after
                // the index is checked, as CPython's array does.
                let narrow = match e {
                    Elem::Array(c) if c.narrows() && c.storage() != zyntax_builtins::Kind::F32 => {
                        Some(c)
                    }
                    _ => None,
                };
                // Anything in the value that calls out was hoisted ahead
                // of the statement; what is left reads nothing the check
                // can change.
                let v = match narrow {
                    Some(c) => self.coerce(value, c.item()),
                    None => self.elem_arg(value, e),
                };
                let what = if matches!(e, Elem::Array(_)) {
                    "array"
                } else {
                    "list"
                };
                let (xs, j) = self.list_position(
                    seq,
                    index.node,
                    &format!("{what} assignment index out of range"),
                    span,
                    out,
                );
                let v = match narrow {
                    Some(c) => {
                        let outer = std::mem::take(&mut self.hoisted);
                        let narrowed = self.narrowed(v, c, span);
                        out.extend(std::mem::replace(&mut self.hoisted, outer));
                        narrowed
                    }
                    None => v,
                };
                let slot = TypedNode::new(
                    TypedExpression::Index(TypedIndex {
                        object: Box::new(xs),
                        index: Box::new(j),
                        checked: false,
                    }),
                    elem_ir(e),
                    span,
                );
                out.push(TypedNode::new(
                    TypedStatement::Expression(Box::new(TypedNode::new(
                        TypedExpression::Binary(TypedBinary {
                            op: BinaryOp::Assign,
                            left: Box::new(slot),
                            right: Box::new(v),
                        }),
                        elem_ir(e),
                        span,
                    ))),
                    Type::Unknown,
                    span,
                ));
                return Ok(());
            }
            Ty::List(e) => {
                let v = self.elem_arg(value, e);
                call(
                    &list_fn("set", e),
                    vec![seq.node, index.node, v],
                    Ty::None,
                    span,
                )
            }
            Ty::Dict(_) => self.dict_set(seq, index, value, span),
            Ty::Class(k) if crate::records::is_record(k as usize) => {
                self.record_store(k as usize, seq, index, value, span)?
            }
            // An instance stores through its class's `__setitem__`.
            Ty::Class(k) => {
                match self.dunder(
                    k as usize,
                    "__setitem__",
                    seq.node,
                    vec![index, value],
                    span,
                ) {
                    Some(r) => r.node,
                    None => {
                        return Err(crate::diagnostics::no_protocol(
                            &self.module.classes[k as usize].name,
                            "__setitem__",
                            span,
                        ));
                    }
                }
            }
            _ => {
                let o = self.coerce(seq, Ty::Object);
                let v = self.coerce(value, Ty::Object);
                if index.ty == Ty::Int {
                    call("zb_any_setitem_i64", vec![o, index.node, v], Ty::None, span)
                } else {
                    let i = self.coerce(index, Ty::Object);
                    call("zb_any_setitem", vec![o, i, v], Ty::None, span)
                }
            }
        };
        let fallible = match &stmt.node {
            TypedExpression::Call(c) => self.is_fallible_callee(&c.callee),
            _ => false,
        };
        out.push(TypedNode::new(
            TypedStatement::Expression(Box::new(stmt)),
            Type::Unknown,
            span,
        ));
        if fallible {
            let check = self.pending_check(span);
            out.push(check);
        }
        Ok(())
    }

    fn iterable(&mut self, v: Val, span: Span) -> Node {
        let node = match v.ty {
            // A text file yields its lines.
            Ty::File(types::Mode::Text) => {
                let lines = self.file_lines(v.node, span);
                call(
                    &list_fn("to_any", Elem::Str),
                    vec![lines],
                    Ty::List(Elem::Object),
                    span,
                )
            }
            Ty::Str => {
                let chars = call("zb_str_chars", vec![v.node], Ty::List(Elem::Str), span);
                call(
                    &list_fn("to_any", Elem::Str),
                    vec![chars],
                    Ty::List(Elem::Object),
                    span,
                )
            }
            Ty::Object => call("zb_any_iter", vec![v.node], Ty::List(Elem::Object), span),
            // An instance iterates by its class, found from the box.
            Ty::Class(_) | Ty::Classes(_) | Ty::Int | Ty::Float | Ty::Bool | Ty::None => {
                let boxed = self.coerce(v, Ty::Object);
                call("zb_any_iter", vec![boxed], Ty::List(Elem::Object), span)
            }
            _ => self.coerce(v, Ty::List(Elem::Object)),
        };
        self.checked(Val {
            node,
            ty: Ty::List(Elem::Object),
        })
        .node
    }

    /// The name Python gives the type of a value, for what an error says.
    /// An argument of a `bytes` method that must be bytes, or, where
    /// `byte` is set, an int standing for one byte.
    fn bytes_arg(&mut self, method: &str, e: &py::Expr, byte: bool, span: Span) -> Result<Node> {
        let v = self.consumed(e, span)?;
        match v.ty {
            Ty::Bytes => Ok(v.node),
            Ty::Object => Ok(self.coerce(v, Ty::Bytes)),
            Ty::Int | Ty::Bool if byte => {
                let byte = call(
                    "zb_bytes_byte",
                    vec![self.coerce(v, Ty::Int)],
                    Ty::Bytes,
                    span,
                );
                Ok(self
                    .guard(
                        Val {
                            node: byte,
                            ty: Ty::Bytes,
                        },
                        span,
                    )
                    .node)
            }
            other => Err(crate::diagnostics::bytes_needed(
                method,
                &self.type_name(other),
                span,
            )),
        }
    }

    /// An optional int argument: `none` when it is absent or `None`.
    fn bytes_bound(&mut self, e: Option<&py::Expr>, none: i64, span: Span) -> Result<Node> {
        match e {
            Some(e) if !matches!(e, py::Expr::NoneLiteral(_)) => self.expr_as(e, Ty::Int),
            _ => Ok(int_lit(none, span)),
        }
    }

    /// The `bytes` methods: searches, edits, case and character
    /// classes, and the splits, all over bytes and not text.
    fn bytes_method(
        &mut self,
        receiver: Val,
        name: &str,
        args: &[py::Expr],
        ty: Ty,
        span: Span,
    ) -> Result<Val> {
        let b = receiver.node;
        let int = |n: i64| int_lit(n, span);
        let node = match (name, args.len()) {
            ("decode", 0) => call("zb_bytes_decode", vec![b], Ty::Str, span),
            ("decode", 1) if self.is_utf8_name(&args[0]) => {
                call("zb_bytes_decode", vec![b], Ty::Str, span)
            }
            // A digest is bytes; its spelling is theirs.
            ("hex" | "hexdigest", 0) => call("zb_bytes_hex", vec![b], Ty::Str, span),
            ("digest", 0) => b,
            ("find" | "rfind" | "count" | "index" | "rindex", 1..=3) => {
                let sub = self.bytes_arg(name, &args[0], true, span)?;
                let from = self.bytes_bound(args.get(1), 0, span)?;
                let to = self.bytes_bound(args.get(2), i64::MAX, span)?;
                let mode = match name {
                    "find" | "index" => 0,
                    "rfind" | "rindex" => 1,
                    _ => 2,
                };
                let f = if matches!(name, "index" | "rindex") {
                    "zb_bytes_index_range"
                } else {
                    "zb_bytes_find"
                };
                let found = call(f, vec![b, sub, from, to, int(mode)], Ty::Int, span);
                if f == "zb_bytes_index_range" {
                    return Ok(self.guard(
                        Val {
                            node: found,
                            ty: Ty::Int,
                        },
                        span,
                    ));
                }
                found
            }
            ("startswith" | "endswith", 1..=3) => {
                let ends = i64::from(name == "endswith");
                let from = self.bytes_bound(args.get(1), 0, span)?;
                let to = self.bytes_bound(args.get(2), i64::MAX, span)?;
                // Any one of a tuple of affixes, each evaluated before
                // the test as a call's arguments are.
                if let [py::Expr::Tuple(t), ..] = args
                    && !t.elts.is_empty()
                {
                    let mut pre = Vec::new();
                    let held = self.hold(
                        Val {
                            node: b,
                            ty: Ty::Bytes,
                        },
                        &mut pre,
                        span,
                    );
                    let mut affixes = Vec::new();
                    for e in &t.elts {
                        let a = self.bytes_arg(name, e, false, span)?;
                        let a = self.hold(
                            Val {
                                node: a,
                                ty: Ty::Bytes,
                            },
                            &mut pre,
                            span,
                        );
                        affixes.push(a.node);
                    }
                    let mut any: Option<Node> = None;
                    for a in affixes {
                        let test = call(
                            "zb_bytes_edge",
                            vec![held.node.clone(), a, from.clone(), to.clone(), int(ends)],
                            Ty::Bool,
                            span,
                        );
                        any = Some(match any {
                            Some(prev) => binary(BinaryOp::Or, prev, test, Ty::Bool, span),
                            None => test,
                        });
                    }
                    let node = Self::block_value(pre, any.expect("one"), Ty::Bool, span);
                    return Ok(Val { node, ty });
                }
                let affix = self.bytes_arg(name, &args[0], false, span)?;
                call(
                    "zb_bytes_edge",
                    vec![b, affix, from, to, int(ends)],
                    Ty::Bool,
                    span,
                )
            }
            ("replace", 2 | 3) => {
                let old = self.bytes_arg(name, &args[0], false, span)?;
                let new = self.bytes_arg(name, &args[1], false, span)?;
                let count = self.bytes_bound(args.get(2), -1, span)?;
                call(
                    "zb_bytes_replace_n",
                    vec![b, old, new, count],
                    Ty::Bytes,
                    span,
                )
            }
            ("upper" | "lower" | "swapcase" | "capitalize" | "title", 0) => {
                let kind = ["upper", "lower", "swapcase", "capitalize", "title"]
                    .iter()
                    .position(|k| *k == name)
                    .unwrap_or(0);
                call(
                    "zb_bytes_case_map",
                    vec![b, int(kind as i64)],
                    Ty::Bytes,
                    span,
                )
            }
            (
                "isalpha" | "isalnum" | "isdigit" | "isspace" | "isupper" | "islower" | "istitle"
                | "isascii",
                0,
            ) => {
                let kind = [
                    "isalpha", "isalnum", "isdigit", "isspace", "isupper", "islower", "istitle",
                    "isascii",
                ]
                .iter()
                .position(|k| *k == name)
                .unwrap_or(0);
                call("zb_bytes_check", vec![b, int(kind as i64)], Ty::Bool, span)
            }
            ("strip" | "lstrip" | "rstrip", 0 | 1) => {
                let sides = match name {
                    "lstrip" => 1,
                    "rstrip" => 2,
                    _ => 3,
                };
                // No set of bytes, or None, strips whitespace.
                let (chars, mode) = match args.first() {
                    Some(e) if !matches!(e, py::Expr::NoneLiteral(_)) => {
                        (self.bytes_arg(name, e, false, span)?, sides)
                    }
                    _ => (str_lit("", span), sides | 4),
                };
                call("zb_bytes_strip", vec![b, chars, int(mode)], Ty::Bytes, span)
            }
            ("ljust" | "rjust" | "center", 1 | 2) | ("zfill", 1) => {
                let mode = ["ljust", "rjust", "center", "zfill"]
                    .iter()
                    .position(|m| *m == name)
                    .unwrap_or(0);
                let width = self.expr_as(&args[0], Ty::Int)?;
                let fill = match args.get(1) {
                    Some(e) => self.bytes_arg(name, e, false, span)?,
                    None => str_lit(if mode == 3 { "0" } else { " " }, span),
                };
                call(
                    "zb_bytes_justify",
                    vec![b, width, fill, int(mode as i64)],
                    Ty::Bytes,
                    span,
                )
            }
            ("expandtabs", 0 | 1) => {
                let size = self.bytes_bound(args.first(), 8, span)?;
                call("zb_bytes_expandtabs", vec![b, size], Ty::Bytes, span)
            }
            ("translate", 1 | 2) => {
                // A table of None only deletes.
                let (table, mapped) = match &args[0] {
                    py::Expr::NoneLiteral(_) => (str_lit("", span), 0),
                    e => (self.bytes_arg(name, e, false, span)?, 1),
                };
                let delete = match args.get(1) {
                    Some(e) => self.bytes_arg(name, e, false, span)?,
                    None => str_lit("", span),
                };
                let out = call(
                    "zb_bytes_translate",
                    vec![b, table, delete, int(mapped)],
                    Ty::Bytes,
                    span,
                );
                return Ok(self.guard(
                    Val {
                        node: out,
                        ty: Ty::Bytes,
                    },
                    span,
                ));
            }
            ("removeprefix" | "removesuffix", 1) => {
                let affix = self.bytes_arg(name, &args[0], false, span)?;
                let ends = i64::from(name == "removesuffix");
                call(
                    "zb_bytes_remove_affix",
                    vec![b, affix, int(ends)],
                    Ty::Bytes,
                    span,
                )
            }
            ("split" | "rsplit", 0..=2) => {
                let right = name == "rsplit";
                // No separator, or None, splits on whitespace.
                let by_space = args
                    .first()
                    .is_none_or(|a| matches!(a, py::Expr::NoneLiteral(_)));
                let sep = if by_space {
                    str_lit("", span)
                } else {
                    self.bytes_arg(name, &args[0], false, span)?
                };
                let limit = self.bytes_bound(args.get(1), -1, span)?;
                let mode = match (by_space, right) {
                    (false, false) => 0,
                    (false, true) => 1,
                    (true, false) => 2,
                    (true, true) => 3,
                };
                let list = Ty::List(Elem::Object);
                let pieces = call("zb_bytes_split", vec![b, sep, limit, int(mode)], list, span);
                return Ok(self.guard(
                    Val {
                        node: pieces,
                        ty: list,
                    },
                    span,
                ));
            }
            ("splitlines", 0 | 1) => {
                let keep = match args.first() {
                    Some(e) => {
                        let v = self.expr_as(e, Ty::Bool)?;
                        let as_int = |n: i64| int_lit(n, span);
                        node(
                            TypedExpression::If(TypedIfExpr {
                                condition: Box::new(v),
                                then_branch: Box::new(as_int(1)),
                                else_branch: Box::new(as_int(0)),
                            }),
                            Ty::Int,
                            span,
                        )
                    }
                    None => int(0),
                };
                call(
                    "zb_bytes_split",
                    vec![b, str_lit("", span), keep, int(4)],
                    Ty::List(Elem::Object),
                    span,
                )
            }
            ("partition" | "rpartition", 1) => {
                let sep = self.bytes_arg(name, &args[0], false, span)?;
                let mode = if name == "rpartition" { 6 } else { 5 };
                let list = Ty::List(Elem::Object);
                let parts = Val {
                    node: call(
                        "zb_bytes_split",
                        vec![b, sep, int(-1), int(mode)],
                        list,
                        span,
                    ),
                    ty: list,
                };
                let parts = self.guard(parts, span);
                let mut pre = Vec::new();
                let held = self.hold(parts, &mut pre, span);
                let items: Vec<Val> = (0..3)
                    .map(|i| Val {
                        node: call(
                            "zb_any_as_bytes",
                            vec![elem_call(
                                "get",
                                Elem::Object,
                                vec![held.node.clone(), int(i)],
                                span,
                            )],
                            Ty::Bytes,
                            span,
                        ),
                        ty: Ty::Bytes,
                    })
                    .collect();
                let tuple = self.tuple_of_items(items, ty, span);
                return Ok(Val {
                    node: Self::block_value(pre, tuple, ty, span),
                    ty,
                });
            }
            ("join", 1) => {
                let items = self.consumed(&args[0], span)?;
                let items = self.iterable(items, span);
                let guarded = Val {
                    node: call("zb_bytes_join", vec![b, items], Ty::Bytes, span),
                    ty: Ty::Bytes,
                };
                return Ok(self.guard(guarded, span));
            }
            _ => {
                return Err(crate::diagnostics::unsupported_method(
                    "bytes",
                    name,
                    args.len(),
                    span,
                ));
            }
        };
        Ok(Val { node, ty })
    }

    pub(crate) fn type_name(&self, ty: Ty) -> String {
        match ty {
            Ty::Int => "int".to_string(),
            Ty::Bool => "bool".to_string(),
            Ty::Float => "float".to_string(),
            Ty::Str => "str".to_string(),
            Ty::Bytes => "bytes".to_string(),
            Ty::File(_) => "file".to_string(),
            Ty::None => "NoneType".to_string(),
            Ty::List(_) => "list".to_string(),
            Ty::Tuple(_) | Ty::TupleOf(_) => "tuple".to_string(),
            Ty::Dict(_) => "dict".to_string(),
            Ty::Set(_) => "set".to_string(),
            Ty::Class(k) => self.module.class_label(k as usize),
            _ => "object".to_string(),
        }
    }

    /// Whether class `k` has a method called `name`.
    pub(crate) fn class_defines(&self, k: usize, name: &str) -> bool {
        self.module.method_sig(k, name).is_some()
    }

    /// Whether a list of this element kind holds instances of a class
    /// whose equality the program defines, which a search must call.
    fn calls_eq(&self, e: Elem) -> bool {
        matches!(e, Elem::Class(_))
            && (0..self.module.classes.len()).any(|c| self.module.method_sig(c, "__eq__").is_some())
    }

    /// The lines left in a text file, each with its newline, as the list
    /// a `for` over the file reads.
    fn file_lines(&mut self, f: Node, span: Span) -> Node {
        let rest = call("zb_file_read", vec![f], Ty::Str, span);
        call(
            "zb_str_splitlines_keep",
            vec![rest],
            Ty::List(Elem::Str),
            span,
        )
    }

    /// Whether some class of the module has a method called `name` that
    /// takes no argument.
    fn has_method_named(&self, name: &str) -> bool {
        (0..self.module.classes.len()).any(|c| {
            self.module
                .method_sig(c, name)
                .is_some_and(|(sig, _)| sig.params.len() == 1)
        })
    }

    /// The pairs of the mapping object `value`, as a list of dynamic
    /// values: what its `items()` returns.
    fn mapping_items(&mut self, value: Node, span: Span) -> Node {
        self.module
            .dyn_methods
            .borrow_mut()
            .insert(("items".to_string(), 0));
        let items = call(&callm_name("items", 0), vec![value], Ty::Object, span);
        call("zb_any_iter", vec![items], Ty::List(Elem::Object), span)
    }

    /// The typed list an iterable argument stands for: a `range(...)` is
    /// its ints, a string its characters, anything else what it holds.
    fn sequence(&mut self, e: &py::Expr, span: Span) -> Result<Val> {
        if let py::Expr::Call(rc) = e
            && types::is_name(&rc.func, "range")
            && rc.arguments.keywords.is_empty()
        {
            let mut bounds = Vec::new();
            for a in rc.arguments.args.iter() {
                bounds.push(self.expr_as(a, Ty::Int)?);
            }
            let (start, stop, step) = match bounds.len() {
                1 => (int_lit(0, span), bounds.remove(0), int_lit(1, span)),
                2 => {
                    let stop = bounds.remove(1);
                    (bounds.remove(0), stop, int_lit(1, span))
                }
                3 => {
                    let step = bounds.remove(2);
                    let stop = bounds.remove(1);
                    (bounds.remove(0), stop, step)
                }
                _ => return unsupported("range() with more than three arguments", rc),
            };
            return Ok(Val {
                node: call(
                    "zb_list_range",
                    vec![start, stop, step],
                    Ty::List(Elem::Int),
                    span,
                ),
                ty: Ty::List(Elem::Int),
            });
        }
        let v = self.expr(e)?;
        Ok(match v.ty {
            Ty::List(_) => v,
            Ty::Str => Val {
                node: call("zb_str_chars", vec![v.node], Ty::List(Elem::Str), span),
                ty: Ty::List(Elem::Str),
            },
            _ => Val {
                node: self.iterable(v, span),
                ty: Ty::List(Elem::Object),
            },
        })
    }

    /// An argument in a position that takes a function: a lambda, a def,
    /// a variable holding one, or a builtin's name, which becomes a
    /// function over one dynamic argument.
    fn callable_value(&mut self, e: &py::Expr) -> Result<Node> {
        const BUILTINS: [&str; 9] = [
            "str", "int", "float", "bool", "len", "abs", "repr", "type", "eval",
        ];
        // A module's function (`math.sqrt`) or a name brought in from one
        // becomes the lambda that calls it.
        let imported = match e {
            py::Expr::Attribute(a) => {
                match (&*a.value, self.module_member_of(&a.value, a.attr.as_str())) {
                    (py::Expr::Name(m), Some(member)) => {
                        Some((member, format!("{}.{}", m.id.as_str(), a.attr.as_str())))
                    }
                    _ => None,
                }
            }
            py::Expr::Name(n)
                if !self.is_variable(n.id.as_str())
                    && !self.module.funcs.contains_key(n.id.as_str()) =>
            {
                self.module
                    .imported_name(n.id.as_str())
                    .map(|m| (m, n.id.to_string()))
            }
            _ => None,
        };
        let arity = match imported {
            Some((stdlib::Member::Func { params, .. }, _)) => Some(params.len()),
            Some((stdlib::Member::Binary(_), _)) => Some(2),
            _ => None,
        };
        if let (Some(arity), Some((_, source))) = (arity, imported) {
            let args: Vec<String> = (0..arity).map(|i| format!("a{i}")).collect();
            let text = format!("lambda {}: {source}({})", args.join(", "), args.join(", "));
            let parsed = ruff_python_parser::parse_expression(&text).expect("a module call parses");
            let py::Expr::Lambda(lambda) = &*parsed.into_syntax().body else {
                unreachable!("the source is a lambda")
            };
            let span = span_of(e);
            return Ok(self.lambda(lambda, span)?.node);
        }
        if let py::Expr::Name(n) = e {
            let name = n.id.as_str();
            if !self.is_variable(name)
                && !self.module.funcs.contains_key(name)
                && !self.module.class_index.contains_key(name)
                && BUILTINS.contains(&name)
            {
                // The builtin as a function value is the lambda that
                // applies it.
                let source = format!("lambda a0: {name}(a0)");
                let parsed = ruff_python_parser::parse_expression(&source)
                    .expect("a builtin applied to a name parses");
                let py::Expr::Lambda(lambda) = &*parsed.into_syntax().body else {
                    unreachable!("the source is a lambda")
                };
                let span = span_of(e);
                return Ok(self.lambda(lambda, span)?.node);
            }
        }
        self.expr_as(e, Ty::Object)
    }

    /// `key=` and `reverse=` on an ordering call; anything else is refused.
    fn ordering_keywords(
        &mut self,
        keywords: &[py::Keyword],
        c: &py::ExprCall,
    ) -> Result<(Option<Node>, Option<Node>)> {
        let mut key = None;
        let mut reverse = None;
        for kw in keywords {
            match kw.arg.as_ref().map(|a| a.as_str()) {
                Some("key") if matches!(&kw.value, py::Expr::NoneLiteral(_)) => {}
                Some("key") => key = Some(self.callable_value(&kw.value)?),
                Some("reverse") => reverse = Some(self.expr_as(&kw.value, Ty::Bool)?),
                Some(other) => {
                    return unsupported(format!("the keyword argument `{other}` here"), c);
                }
                None => return unsupported("** in a call", c),
            }
        }
        Ok((key, reverse))
    }

    /// Sort a list in place by `key` and `reverse`, appending to `out`.
    fn sort_in_place(
        &mut self,
        list: Node,
        e: Elem,
        key: Option<Node>,
        reverse: Option<Node>,
        out: &mut Vec<Stmt>,
        span: Span,
    ) -> Result<()> {
        let statement = |node: Node| {
            TypedNode::new(
                TypedStatement::Expression(Box::new(node)),
                Type::Unknown,
                span,
            )
        };
        if key.is_none() && reverse.is_none() {
            out.push(statement(call(
                &list_fn("sort", e),
                vec![list],
                Ty::None,
                span,
            )));
            return Ok(());
        }
        // Keys are computed once, in a list parallel to the elements.
        let boxed = self.coerce(
            Val {
                node: list.clone(),
                ty: Ty::List(e),
            },
            Ty::List(Elem::Object),
        );
        // A key function that raised leaves no keys to sort by.
        let keys = match key {
            Some(f) => {
                let keys = Val {
                    node: call("zb_list_keys", vec![f, boxed], Ty::List(Elem::Object), span),
                    ty: Ty::List(Elem::Object),
                };
                let held = self.hold(keys, out, span);
                out.push(self.pending_check(span));
                held.node
            }
            None => boxed,
        };
        let descending = reverse.unwrap_or_else(|| {
            node(
                TypedExpression::Literal(TypedLiteral::Bool(false)),
                Ty::Bool,
                span,
            )
        });
        out.push(statement(call(
            &list_fn("sort_by", e),
            vec![list, keys, descending],
            Ty::None,
            span,
        )));
        Ok(())
    }

    /// The builtins that produce or consume sequences: `enumerate`, `zip`,
    /// `map`, `filter`, `any`, `all`, and `sorted`, `min`, `max` with a
    /// key. `None` when `name` is not one of them.
    fn iteration_builtin(
        &mut self,
        name: &str,
        args: &[py::Expr],
        keywords: &[py::Keyword],
        ty: Ty,
        c: &py::ExprCall,
        span: Span,
    ) -> Result<Option<Val>> {
        let anys = Ty::List(Elem::Object);
        let node = match (name, args.len()) {
            ("enumerate", 1 | 2) => {
                let v = self.expr(&args[0])?;
                let xs = self.iterable(v, span);
                let start = match (args.get(1), keywords.first()) {
                    (Some(s), _) => self.expr_as(s, Ty::Int)?,
                    (None, Some(kw)) if kw.arg.as_ref().map(|a| a.as_str()) == Some("start") => {
                        self.expr_as(&kw.value, Ty::Int)?
                    }
                    (None, Some(_)) => return unsupported("this keyword on enumerate()", c),
                    (None, None) => int_lit(0, span),
                };
                call("zb_list_enumerate", vec![xs, start], anys, span)
            }
            ("zip", _) if keywords.is_empty() => {
                let mut given = Vec::with_capacity(args.len());
                for a in args {
                    let v = self.expr(a)?;
                    given.push(self.hold_ahead(v, span));
                }
                self.rows(None, given, ["zb_list_zip2", "zb_list_zip3"], span)
            }
            ("map", 2..) if keywords.is_empty() => {
                // Read before the sequence, which may bind the name anew.
                let f = Val {
                    node: self.callable_value(&args[0])?,
                    ty: Ty::Object,
                };
                let f = self.hold_ahead(f, span).node;
                let mut given = Vec::with_capacity(args.len() - 1);
                for a in &args[1..] {
                    let v = self.expr(a)?;
                    given.push(self.hold_ahead(v, span));
                }
                if let [only] = &given[..] {
                    let only = only.clone();
                    if Self::is_pulled(only.ty) {
                        let x = self.coerce(only, Ty::Object);
                        call("zb_iter_map", vec![f, x], anys, span)
                    } else {
                        let xs = self.iterable(only, span);
                        call("zb_list_map1", vec![f, xs], anys, span)
                    }
                } else {
                    self.rows(Some(f), given, ["zb_list_map2", ""], span)
                }
            }
            ("filter", 2) => {
                let f = match &args[0] {
                    py::Expr::NoneLiteral(_) => None,
                    f => {
                        let f = Val {
                            node: self.callable_value(f)?,
                            ty: Ty::Object,
                        };
                        Some(self.hold_ahead(f, span).node)
                    }
                };
                let v = self.expr(&args[1])?;
                if Self::is_pulled(v.ty) {
                    let x = self.coerce(v, Ty::Object);
                    let f = f.unwrap_or_else(|| {
                        node(
                            TypedExpression::Literal(TypedLiteral::Null),
                            Ty::Object,
                            span,
                        )
                    });
                    call("zb_iter_filter", vec![f, x], anys, span)
                } else {
                    let xs = self.iterable(v, span);
                    match f {
                        None => call("zb_list_filter_truthy", vec![xs], anys, span),
                        Some(f) => call("zb_list_filter", vec![f, xs], anys, span),
                    }
                }
            }
            ("any" | "all", 1) => {
                let sought = name == "any";
                let found = if let py::Expr::Generator(g) = &args[0] {
                    let found =
                        self.comprehension(&g.generators, Produce::Found(sought, &g.elt), span)?;
                    if sought {
                        found
                    } else {
                        Val {
                            node: node(
                                TypedExpression::Unary(TypedUnary {
                                    op: UnaryOp::Not,
                                    operand: Box::new(found.node),
                                }),
                                Ty::Bool,
                                span,
                            ),
                            ty: Ty::Bool,
                        }
                    }
                } else {
                    let v = self.consumed(&args[0], span)?;
                    let (f, xs) = if Self::is_pulled(v.ty) {
                        let x = self.coerce(v, Ty::Object);
                        (if sought { "zb_iter_any" } else { "zb_iter_all" }, x)
                    } else {
                        let xs = self.iterable(v, span);
                        (if sought { "zb_list_any" } else { "zb_list_all" }, xs)
                    };
                    Val {
                        node: call(f, vec![xs], Ty::Bool, span),
                        ty: Ty::Bool,
                    }
                };
                return Ok(Some(Val {
                    node: self.coerce(found, ty),
                    ty,
                }));
            }
            ("sorted", 1) if !keywords.is_empty() => {
                let source = self.sequence(&args[0], span)?;
                let Ty::List(e) = source.ty else {
                    unreachable!()
                };
                let (key, reverse) = self.ordering_keywords(keywords, c)?;
                let mut statements = Vec::new();
                let copy = call(&list_fn("copy", e), vec![source.node], Ty::List(e), span);
                let held = self.hold(
                    Val {
                        node: copy,
                        ty: Ty::List(e),
                    },
                    &mut statements,
                    span,
                );
                self.sort_in_place(held.node.clone(), e, key, reverse, &mut statements, span)?;
                return Ok(Some(Val {
                    node: self.value_after_calls(statements, held.node, Ty::List(e), span),
                    ty: Ty::List(e),
                }));
            }
            ("min" | "max", _) if !keywords.is_empty() => {
                let default = types::keyword(c, "default");
                if default.is_some() && args.len() > 1 {
                    let message = format!(
                        "Cannot specify a default for {name}() with multiple positional arguments"
                    );
                    let node = self.raised_value(Vec::new(), "TypeError", &message, ty, span);
                    return Ok(Some(Val { node, ty }));
                }
                let list = if args.len() == 1 {
                    self.sequence(&args[0], span)?
                } else {
                    let mut items = Vec::with_capacity(args.len());
                    for a in args.iter() {
                        items.push(self.expr(a)?);
                    }
                    let elem = Elem::of(ty);
                    Val {
                        node: self.list_of(items, elem, span),
                        ty: Ty::List(elem),
                    }
                };
                let Ty::List(e) = list.ty else { unreachable!() };
                let held = self.hold_ahead(list, span);
                let ordering: Vec<py::Keyword> = keywords
                    .iter()
                    .filter(|k| k.arg.as_ref().is_none_or(|a| a.as_str() != "default"))
                    .cloned()
                    .collect();
                let (key, reverse) = self.ordering_keywords(&ordering, c)?;
                if reverse.is_some() {
                    return unsupported(format!("reverse= on {name}()"), c);
                }
                let default = match default {
                    Some(d) => {
                        let d = Val {
                            node: self.expr_as(d, ty)?,
                            ty,
                        };
                        Some(self.hold_ahead(d, span).node)
                    }
                    None => None,
                };
                let outer = std::mem::take(&mut self.hoisted);
                let best = match key {
                    None => elem_call(name, e, vec![held.node.clone()], span),
                    Some(f) => {
                        let boxed = self.coerce(held.clone(), Ty::List(Elem::Object));
                        let keys = Val {
                            node: call("zb_list_keys", vec![f, boxed], anys, span),
                            ty: anys,
                        };
                        let keys = self.guard(keys, span).node;
                        elem_call(
                            &format!("{name}_by"),
                            e,
                            vec![held.node.clone(), keys],
                            span,
                        )
                    }
                };
                let best = Val {
                    node: best,
                    ty: e.ty(),
                };
                let best = self.coerce(best, ty);
                let pre = std::mem::replace(&mut self.hoisted, outer);
                let node = match default {
                    None => {
                        self.hoisted.extend(pre);
                        best
                    }
                    Some(default) => {
                        let empty = binary(
                            BinaryOp::Eq,
                            method_call(held.node, "len", vec![], Ty::Int, span),
                            int_lit(0, span),
                            Ty::Bool,
                            span,
                        );
                        let mut out = Vec::new();
                        let node = self.conditional_value(
                            empty,
                            (Vec::new(), default),
                            (pre, best),
                            ty,
                            span,
                            &mut out,
                        );
                        self.hoisted.extend(out);
                        node
                    }
                };
                return Ok(Some(Val { node, ty }));
            }
            _ => return Ok(None),
        };
        Ok(Some(Val { node, ty: anys }))
    }

    /// Note what the method call `receiver.name(args)` puts in a container
    /// that is not of the kind it holds.
    fn note_method_write(&self, receiver: &py::Expr, ty: Ty, name: &str, args: &[py::Expr]) {
        let item = |e: &py::Expr| {
            let given = self.ty_of(e);
            given.element().unwrap_or(Ty::Object)
        };
        let note = |slot: Ty, value: Ty| crate::widen::note_write(receiver, slot, value);
        match (ty, name, args) {
            (Ty::Object, "append" | "insert" | "extend" | "add" | "update" | "setdefault", _) => {
                crate::widen::note_dynamic(receiver);
            }
            (Ty::List(e), _, _) if e.code().is_some() => {}
            (Ty::List(e), "append", [v]) | (Ty::List(e), "insert", [_, v]) => {
                note(e.ty(), self.ty_of(v));
            }
            (Ty::List(e), "extend", [v]) => note(e.ty(), item(v)),
            (Ty::Set(k), "add", [v]) => note(types::set_shape(k).0, self.ty_of(v)),
            (Ty::Set(k), "update", all) => {
                for v in all {
                    note(types::set_shape(k).0, item(v));
                }
            }
            (Ty::Dict(_), "setdefault", [key, rest @ ..]) => {
                let value = rest.first().map_or(Ty::None, |v| self.ty_of(v));
                note_store(receiver, ty, self.ty_of(key), value);
            }
            (Ty::Dict(k), "update", [other]) => {
                if let Ty::Dict(j) = self.ty_of(other) {
                    let (a, b) = (types::dict_shape(k), types::dict_shape(j));
                    note(a.0, b.0);
                    note(a.1, b.1);
                }
            }
            _ => {}
        }
    }

    /// The rows `zip` makes of `given`, or `f` of each row. Two or three
    /// lists are read by the library function `over_lists` has for that
    /// many, when it has one; what is read an item at a time is stepped.
    fn rows(
        &mut self,
        f: Option<Node>,
        given: Vec<Val>,
        over_lists: [&str; 2],
        span: Span,
    ) -> Node {
        let anys = Ty::List(Elem::Object);
        let function = match given.len() {
            n @ (2 | 3) => over_lists[n - 2],
            _ => "",
        };
        if !function.is_empty() && !given.iter().any(|v| Self::is_pulled(v.ty)) {
            let mut lowered = Vec::with_capacity(given.len() + 1);
            lowered.extend(f);
            for v in given {
                lowered.push(self.iterable(v, span));
            }
            return call(function, lowered, anys, span);
        }
        let its = self.list_of(given, Elem::Object, span);
        match f {
            Some(f) => {
                let f = Node {
                    ty: ir(Ty::Object),
                    ..f
                };
                call("zb_iter_map_rows", vec![f, its], anys, span)
            }
            None => call("zb_iter_zip", vec![its], anys, span),
        }
    }

    // ─── Expressions ────────────────────────────────────────────────

    pub(crate) fn expr(&mut self, e: &py::Expr) -> Result<Val> {
        let v = self.expr_num(e)?;
        if let Ty::Num(_) | Ty::MaybeList(_) | Ty::MaybeTuple(_) | Ty::TupleOf(_) = v.ty {
            let node = self.coerce(v, Ty::Object);
            return Ok(Val {
                node,
                ty: Ty::Object,
            });
        }
        Ok(v)
    }

    /// `e`, a run-time number as the value struct it is rather than its
    /// box: for the readers that compute on its parts.
    pub(crate) fn expr_num(&mut self, e: &py::Expr) -> Result<Val> {
        let mark = self.hoisted.len();
        let v = match self.expr_unchecked(e) {
            // A dispatcher built by hand leaves out what it cannot lower.
            Err(Error::Raises {
                exception, message, ..
            }) if !self.probing => {
                self.hoisted.truncate(mark);
                self.refused(e, exception, &message)?
            }
            v => v?,
        };
        // Whatever a call did to an object's fields, nothing settled
        // about them before it holds after.
        if matches!(e, py::Expr::Call(_)) {
            self.nonnull_fields.clear();
        }
        Ok(self.checked(v))
    }

    /// `e`, which raises whenever it runs: its operands, then the raise.
    fn refused(&mut self, e: &py::Expr, exception: &str, message: &str) -> Result<Val> {
        let mut operands: Vec<&py::Expr> = Vec::new();
        match e {
            py::Expr::BinOp(b) => operands.extend([&*b.left, &*b.right]),
            py::Expr::UnaryOp(u) => operands.push(&u.operand),
            py::Expr::Attribute(a) => operands.push(&a.value),
            py::Expr::Subscript(s) => operands.extend([&*s.value, &*s.slice]),
            py::Expr::Call(c) => {
                if let py::Expr::Attribute(a) = &*c.func {
                    operands.push(&a.value);
                }
                operands.extend(&c.arguments.args);
                operands.extend(c.arguments.keywords.iter().map(|k| &k.value));
            }
            _ => {}
        }
        let span = span_of(e);
        let mut pre = Vec::new();
        for operand in operands {
            if !runs_nothing(operand) && !operand.is_starred_expr() && !operand.is_slice_expr() {
                let v = self.expr(operand)?;
                pre.append(&mut self.hoisted);
                self.hold(v, &mut pre, span);
            }
        }
        self.hoisted.extend(pre);
        let node = self.raised_value(Vec::new(), exception, message, Ty::Object, span);
        Ok(Val {
            node,
            ty: Ty::Object,
        })
    }

    /// A lowered value as an expression yields it.
    pub(crate) fn checked(&mut self, mut v: Val) -> Val {
        // A function value whose function is known is the record every
        // function value is; only a call reads the type, off the callee
        // expression itself.
        if let Ty::Closure(_) | Ty::Func(_) | Ty::Funcs(_) | Ty::Bound(_) | Ty::Builtin(_) = v.ty {
            v.ty = Ty::Object;
        }
        // A library call that can raise is checked before its value is
        // used, wherever the lowering above produced it: as an argument
        // of another call, too.
        if self.guards {
            v.node = self.hold_nested(v.node);
        }
        let fallible = self.may_raise(&v.node);
        if fallible {
            let span = v.node.span;
            return self.guard(v, span);
        }
        v
    }

    /// Whether `n` is the result of a library call that can raise, or of
    /// operators on one, not yet checked.
    fn may_raise(&self, n: &Node) -> bool {
        match &n.node {
            TypedExpression::Call(c) => self.is_fallible_callee(&c.callee),
            TypedExpression::Cast(c) => self.may_raise(&c.expr),
            TypedExpression::Unary(u) => self.may_raise(&u.operand),
            TypedExpression::Binary(b) => self.may_raise(&b.left) || self.may_raise(&b.right),
            _ => false,
        }
    }

    /// `e` with the library calls among its operands that can raise held
    /// and checked ahead of it.
    fn hold_nested(&mut self, e: Node) -> Node {
        let raising = |name: &str| name.starts_with("zb_") && self.is_fallible_name(name);
        if !zyntax_builtins::raises_within(&e, &raising) {
            return e;
        }
        let leave = self.pending_check(e.span);
        let mut held = self.held;
        let raising = |name: &str| name.starts_with("zb_") && self.is_fallible_name(name);
        let (pre, e) = zyntax_builtins::hold_raising(e, &raising, leave, &mut held);
        self.held = held;
        self.hoisted.extend(pre);
        e
    }

    /// A library result read as `ty`: a call that can raise is checked
    /// before its value is read, so a raised lookup is not also the
    /// TypeError of reading nothing as the value.
    fn read_as(&mut self, v: Val, ty: Ty, span: Span) -> Node {
        let fallible = match &v.node.node {
            TypedExpression::Call(c) => self.is_fallible_callee(&c.callee),
            _ => false,
        };
        let v = if fallible && self.guards && v.ty != ty {
            self.guard(v, span)
        } else {
            v
        };
        self.coerce(v, ty)
    }

    fn is_fallible_callee(&self, callee: &Node) -> bool {
        match &callee.node {
            TypedExpression::Variable(n) => {
                n.as_str().is_some_and(|name| self.is_fallible_name(name))
            }
            _ => false,
        }
    }

    /// Whether the library function `name` can raise. The functions
    /// generated for a tuple shape raise where their dynamic-list
    /// counterparts do; reading a tuple back and ordering tuples can.
    fn is_fallible_name(&self, name: &str) -> bool {
        if crate::fallible::contains(name) {
            return true;
        }
        if calls_back(name) {
            return true;
        }
        if let Some(rest) = name.strip_prefix("zb_tuple_") {
            return rest.starts_with("read_") || rest.starts_with("lt_");
        }
        if let Some(rest) = name.strip_prefix("zb_list_")
            && let Some((op, suffix)) = rest.rsplit_once('_')
            && suffix.starts_with('t')
            && suffix[1..].chars().all(|c| c.is_ascii_digit())
        {
            return crate::fallible::contains_joined(&["zb_list_", op, "_any"]);
        }
        // An array storage kind's functions are generated with the
        // program and raise where the library's kinds do; narrowing and
        // the checked unbox raise on their own.
        if let Some(rest) = name.strip_prefix("zb_list_")
            && let Some((op, suffix)) = rest.rsplit_once('_')
            && zyntax_builtins::Kind::ALL
                .iter()
                .any(|k| !zyntax_builtins::Kind::LIBRARY.contains(k) && k.suffix() == suffix)
        {
            return matches!(op, "narrow" | "from_wide" | "unbox_tagged")
                || crate::fallible::contains_joined(&["zb_list_", op, "_i64"])
                || crate::fallible::contains_joined(&["zb_list_", op, "_f64"]);
        }
        // A set or dict probed by a shape hashes the fields as their
        // boxes would be hashed, and raises where the boxed lookup does.
        if let Some(suffix) = name.strip_prefix("zb_set_contains_")
            && suffix.starts_with('t')
            && suffix[1..].chars().all(|c| c.is_ascii_digit())
        {
            return crate::fallible::contains("zb_set_contains");
        }
        if let Some(rest) = name.strip_prefix("zb_dict_")
            && let Some((op, suffix)) = rest.rsplit_once('_')
            && suffix.starts_with('t')
            && suffix[1..].chars().all(|c| c.is_ascii_digit())
        {
            return crate::fallible::contains_joined(&["zb_dict_", op]);
        }
        if let Some(fallible) = self.store_fn_fallible(name) {
            return fallible;
        }
        false
    }

    /// Whether function `name` of a typed dict or set store
    /// (`zb_dict_<op>_d<i>`, `zb_set_<op>_s<i>`) can raise, when it is
    /// one: an operation that raises on its own (a missing key, a box of
    /// another kind) does; one that compares or hashes only numbers and
    /// strings does not; any other raises where the library's own does.
    fn store_fn_fallible(&self, name: &str) -> Option<bool> {
        let (family, rest) = if let Some(rest) = name.strip_prefix("zb_dict_") {
            ("dict", rest)
        } else {
            ("set", name.strip_prefix("zb_set_")?)
        };
        let (op, suffix) = rest.rsplit_once('_')?;
        let letter = if family == "dict" { 'd' } else { 's' };
        let index: usize = suffix.strip_prefix(letter)?.parse().ok()?;
        const RAISE: &[&str] = &[
            "get",
            "del",
            "pop",
            "popitem",
            "remove",
            "missing",
            "unbox",
            "unbox_tagged",
            "as_box_tagged",
            "from_dyn",
            "get_any",
            "del_any",
            "remove_any",
            "contains_any",
            "get_default_any",
            "pop_default_any",
            "pop_any",
            "issubset_any",
            "issuperset_any",
            "eq_any",
            "hash",
            "min",
        ];
        if RAISE.contains(&op) {
            return Some(true);
        }
        let scalar = |t: Ty| matches!(t, Ty::Int | Ty::Float | Ty::Str | Ty::Bool);
        let (key, value) = if family == "dict" {
            *types::dict_stores().get(index)?
        } else {
            (*types::set_stores().get(index)?, Ty::Int)
        };
        if op.ends_with("_any") {
            return Some(!scalar(key));
        }
        if scalar(key) && (scalar(value) || !matches!(op, "eq" | "repr")) {
            return Some(false);
        }
        Some(
            crate::fallible::contains_joined(&["zb_", family, "_", op])
                || !matches!(op, "len" | "new" | "box" | "raw" | "box_raw" | "clear"),
        )
    }

    fn expr_unchecked(&mut self, e: &py::Expr) -> Result<Val> {
        let span = span_of(e);
        if let py::Expr::Name(n) = e {
            self.check_bound(n, span)?;
        }
        let ty = self.typer_here().expr_num(e);
        crate::widen::note_made(e, ty);
        let lit = |x: TypedExpression, ty: Ty| Val {
            node: node(x, ty, span),
            ty,
        };
        Ok(match e {
            py::Expr::NumberLiteral(n) => match &n.value {
                py::Number::Int(i) => {
                    let Some(v) = i.as_i64() else {
                        return Ok(self.wide_literal(i, span));
                    };
                    lit(
                        TypedExpression::Literal(TypedLiteral::Integer(v as i128)),
                        Ty::Int,
                    )
                }
                py::Number::Float(f) => {
                    lit(TypedExpression::Literal(TypedLiteral::Float(*f)), Ty::Float)
                }
                py::Number::Complex { .. } => return unsupported("complex literal", n),
            },
            py::Expr::BooleanLiteral(b) => lit(
                TypedExpression::Literal(TypedLiteral::Bool(b.value)),
                Ty::Bool,
            ),
            py::Expr::NoneLiteral(_) => lit(TypedExpression::Literal(TypedLiteral::Null), Ty::None),
            py::Expr::StringLiteral(s) => lit(
                TypedExpression::Literal(TypedLiteral::String(intern(s.value.to_str()))),
                Ty::Str,
            ),
            py::Expr::BytesLiteral(b) => {
                let bytes: Vec<u8> = b.value.bytes().collect();
                self.bytes_lit(&bytes, span)
            }
            py::Expr::Name(n)
                if !self.locals.vars.contains_key(n.id.as_str())
                    && matches!(
                        n.id.as_str(),
                        "int"
                            | "float"
                            | "str"
                            | "bytes"
                            | "bool"
                            | "list"
                            | "tuple"
                            | "dict"
                            | "set"
                    ) =>
            {
                Val {
                    node: str_lit(n.id.as_str(), span),
                    ty: Ty::Str,
                }
            }
            py::Expr::Name(n) if n.id.as_str() == "__name__" && !self.is_variable("__name__") => {
                Val {
                    node: str_lit(&self.module.name, span),
                    ty: Ty::Str,
                }
            }
            // The path of the source file this code is written in.
            py::Expr::Name(n) if n.id.as_str() == "__file__" && !self.is_variable("__file__") => {
                let path = self
                    .module
                    .file_names
                    .get(current_file() as usize)
                    .cloned()
                    .unwrap_or_default();
                Val {
                    node: str_lit(&path, span),
                    ty: Ty::Str,
                }
            }
            py::Expr::Name(n)
                if !self.is_variable(n.id.as_str())
                    && !self.module.funcs.contains_key(n.id.as_str())
                    && self.module.imported_name(n.id.as_str()).is_some() =>
            {
                let member = self.module.imported_name(n.id.as_str()).expect("checked");
                self.member_value(member, n.id.as_str(), e, span)?
            }
            py::Expr::Name(n) if self.comp_symbols.contains_key(n.id.as_str()) => Val {
                node: var(self.local_symbol(n.id.as_str()), ty, span),
                ty,
            },
            py::Expr::Name(n) if self.cells.contains_key(n.id.as_str()) => {
                self.cell_read(n.id.as_str(), span)
            }
            py::Expr::Name(n) if self.is_global(n.id.as_str()) => {
                self.global_read(n.id.as_str(), span)
            }
            // A module function named as a value.
            py::Expr::Name(n)
                if !self.is_variable(n.id.as_str())
                    && self.module.funcs.contains_key(n.id.as_str()) =>
            {
                self.function_value(n.id.as_str(), span)?
            }
            py::Expr::Name(n)
                if n.id.as_str() == "range"
                    && !self.is_variable("range")
                    && !self.module.class_index.contains_key("range") =>
            {
                self.held_builtin("range", span)
            }
            py::Expr::Name(n)
                if n.id.as_str() == "frozenset"
                    && !self.is_variable("frozenset")
                    && !self.module.class_index.contains_key("frozenset") =>
            {
                self.held_builtin("frozenset", span)
            }
            // Any other builtin as a value: the name it is bound to is
            // typed as the builtin, so a call through the name is the
            // builtin's own; the record is for a call that is not.
            py::Expr::Name(n)
                if !self.is_variable(n.id.as_str())
                    && !self.module.class_index.contains_key(n.id.as_str())
                    && let Some(k) = types::builtin_index(n.id.as_str()) =>
            {
                Val {
                    ty: Ty::Builtin(k),
                    ..self.held_builtin(n.id.as_str(), span)
                }
            }
            // A module class named as a value constructs when called.
            py::Expr::Name(n)
                if !self.is_variable(n.id.as_str())
                    && let Some(&k) = self.module.class_index.get(n.id.as_str()) =>
            {
                self.class_value(k, span)?
            }
            py::Expr::Name(n)
                if n.id.as_str() == "NotImplemented" && !self.is_visible("NotImplemented") =>
            {
                self.held_builtin("NotImplemented", span)
            }
            py::Expr::Name(n)
                if types::is_python_builtin(n.id.as_str())
                    && !self.is_visible(n.id.as_str())
                    && self.module.imported_name(n.id.as_str()).is_none() =>
            {
                // A function is what its record is, whether or not a call
                // through it is supported; a constant would be read.
                if n.id.starts_with("__") || n.id.as_str() == "Ellipsis" {
                    return unsupported(format!("the builtin `{}` as a value", n.id), n);
                }
                self.held_builtin(n.id.as_str(), span)
            }
            // A name nothing binds: a NameError where it is read.
            py::Expr::Name(n) if self.is_unbound(n.id.as_str()) => {
                let message = format!("name '{}' is not defined", n.id);
                let node = self.raised_value(Vec::new(), "NameError", &message, ty, span);
                Val { node, ty }
            }
            py::Expr::Name(n) => {
                let name = self.local_symbol(n.id.as_str());
                // A number a test has shown is not None is held as the
                // number or None it is stored as.
                match self.locals.vars.get(n.id.as_str()).copied() {
                    Some(stored @ Ty::Num(m))
                        if m & Ty::NUM_NONE != 0 && self.nonnull.contains(&name) =>
                    {
                        self.num_not_none(Val {
                            node: var(name, stored, span),
                            ty: stored,
                        })
                    }
                    // A tuple or None a test has shown is there.
                    Some(stored @ Ty::MaybeTuple(k)) if self.nonnull.contains(&name) => Val {
                        node: slot(var(name, stored, span), 1, Ty::Tuple(k), span),
                        ty: Ty::Tuple(k),
                    },
                    _ => Val {
                        node: var(name, ty, span),
                        ty,
                    },
                }
            }
            py::Expr::Lambda(l) => self.lambda(l, span)?,
            py::Expr::Generator(g) => self.generator_expr(g, span)?,
            py::Expr::Attribute(a) => {
                if let Some(member) = self.module_member_of(&a.value, a.attr.as_str()) {
                    return self.member_value(member, a.attr.as_str(), e, span);
                }
                if let Some(v) = self.unbound_builtin_method(a, span)? {
                    return Ok(v);
                }
                // `C.X`: the class's attribute.
                if let Some(k) = self.module.class_of_expr(&a.value) {
                    let attr = self.class_attr_of(k, a.attr.as_str(), true, span)?;
                    return Ok(self.class_attr_read(&attr, span));
                }
                if let Some(missing) = self.absent_member(a, ty, span) {
                    return Ok(missing);
                }
                // `type(v).__name__`: `type(v)` evaluates to the name.
                if a.attr.as_str() == "__name__"
                    && let py::Expr::Call(c) = &*a.value
                    && types::is_name(&c.func, "type")
                    && c.arguments.args.len() == 1
                    && c.arguments.keywords.is_empty()
                    && !self.is_variable("type")
                {
                    return self.expr(&a.value);
                }
                let object = self.expr(&a.value)?;
                let set = self.receiver_set_of(&a.value, object.ty);
                self.attribute_via(object, a.attr.as_str(), set, span)?
            }
            // `"..." % values` with a literal format.
            py::Expr::BinOp(b)
                if b.op == py::Operator::Mod && matches!(&*b.left, py::Expr::StringLiteral(_)) =>
            {
                let py::Expr::StringLiteral(l) = &*b.left else {
                    unreachable!()
                };
                let template = l.value.to_str().to_string();
                self.percent_format(&template, &b.right, span)?
            }
            // `b"..." % values` with a literal format.
            py::Expr::BinOp(b)
                if b.op == py::Operator::Mod && matches!(&*b.left, py::Expr::BytesLiteral(_)) =>
            {
                let py::Expr::BytesLiteral(l) = &*b.left else {
                    unreachable!()
                };
                let template: Vec<u8> = l.value.bytes().collect();
                self.percent_format_bytes(&template, &b.right, span)?
            }
            py::Expr::BinOp(b) => {
                self.note_masked(b);
                if let Some(v) = self.product_remainder(b, span)? {
                    return Ok(v);
                }
                let mut l = self.expr_num(&b.left)?;
                let mark = self.hoisted.len();
                let r = self.expr_num(&b.right)?;
                self.settle_before(mark, [&mut l.node]);
                self.wrapping = self.may_wrap(b);
                if ty == Ty::Object
                    && matches!((l.ty, r.ty), (Ty::Int | Ty::Bool, Ty::Int | Ty::Bool))
                {
                    self.wrapping = false;
                    self.exact_int(b.op, l, r, span)
                } else {
                    self.arithmetic(b.op, l, r, &b.right, span)?
                }
            }
            py::Expr::UnaryOp(u) => self.unary(u, ty, span)?,
            py::Expr::Compare(c) => self.compare(c, span)?,
            py::Expr::BoolOp(b) => self.bool_op(b, ty, span)?,
            py::Expr::If(i) => {
                // The branch never taken may hold what its type cannot do.
                if let Some(holds) = self.typer().taken(&i.test) {
                    let taken = if holds { &i.body } else { &i.orelse };
                    return Ok(Val {
                        node: self.expr_as(taken, ty)?,
                        ty,
                    });
                }
                let cond = self.expr_num(&i.test)?;
                let condition = self.truthy(cond);
                // What a branch hoists runs only when that branch does,
                // and knows what the test settled.
                let outer = std::mem::take(&mut self.hoisted);
                let (vars, fields) = (self.nonnull.clone(), self.nonnull_fields.clone());
                for place in self.settled_places(&i.test, true) {
                    self.assume_place(&place);
                }
                let then_value = self.expr_as(&i.body, ty);
                self.nonnull = vars.clone();
                self.nonnull_fields = fields.clone();
                let then_value = then_value?;
                let then_pre = std::mem::take(&mut self.hoisted);
                for place in self.settled_places(&i.test, false) {
                    self.assume_place(&place);
                }
                let else_value = self.expr_as(&i.orelse, ty);
                self.nonnull = vars;
                self.nonnull_fields = fields;
                let else_value = else_value?;
                let else_pre = std::mem::replace(&mut self.hoisted, outer);
                if then_pre.is_empty() && else_pre.is_empty() {
                    Val {
                        node: node(
                            TypedExpression::If(TypedIfExpr {
                                condition: Box::new(condition),
                                then_branch: Box::new(then_value),
                                else_branch: Box::new(else_value),
                            }),
                            ty,
                            span,
                        ),
                        ty,
                    }
                } else {
                    let mut out = Vec::new();
                    let picked = self.conditional_value(
                        condition,
                        (then_pre, then_value),
                        (else_pre, else_value),
                        ty,
                        span,
                        &mut out,
                    );
                    self.hoisted.extend(out);
                    Val { node: picked, ty }
                }
            }
            py::Expr::Call(c) => self.call(c, ty, span)?,
            py::Expr::List(l) => {
                let Ty::List(elem) = ty else { unreachable!() };
                let mut items: Vec<Val> = Vec::with_capacity(l.elts.len());
                for e in &l.elts {
                    let mark = self.hoisted.len();
                    let v = self.expr(e)?;
                    self.settle_before(mark, items.iter_mut().map(|v| &mut v.node));
                    items.push(v);
                }
                Val {
                    node: self.list_of(items, elem, span),
                    ty,
                }
            }
            // A literal of a shape is the value struct; one of no shape
            // (empty, or spreading a sequence) is a boxed tuple.
            py::Expr::Tuple(t) => {
                let mut items: Vec<Val> = Vec::with_capacity(t.elts.len());
                for e in &t.elts {
                    // A field holds a run-time number as itself.
                    let mark = self.hoisted.len();
                    let v = self.expr_num(e)?;
                    let v = if matches!(v.ty, Ty::Num(_)) {
                        v
                    } else {
                        self.boxed_num(v)
                    };
                    self.settle_before(mark, items.iter_mut().map(|v| &mut v.node));
                    items.push(v);
                }
                match ty.tuple_elems() {
                    Some(shape) if shape.len() == items.len() => Val {
                        node: self.tuple_of_items(items, ty, span),
                        ty,
                    },
                    _ => {
                        let list = self.list_of(items, Elem::Object, span);
                        Val {
                            node: call("zb_box_tuple", vec![list], Ty::Object, span),
                            ty: Ty::Object,
                        }
                    }
                }
            }
            py::Expr::Subscript(sub) => self.subscript(sub, ty, span)?,
            py::Expr::ListComp(c) => {
                let elem = match ty {
                    Ty::List(elem) => elem,
                    // No item has a type: none is ever made.
                    _ => Elem::Object,
                };
                self.comprehension(&c.generators, Produce::List(elem, &c.elt), span)?
            }
            py::Expr::SetComp(c) => {
                let set_ty = match ty {
                    Ty::Set(_) => ty.settled(),
                    _ => types::dynamic_set(false),
                };
                self.comprehension(&c.generators, Produce::Set(set_ty, &c.elt), span)?
            }
            py::Expr::DictComp(c) => {
                let Some(key) = &c.key else {
                    return unsupported("`**` in a dict comprehension", c);
                };
                let dict_ty = match ty {
                    Ty::Dict(_) => ty.settled(),
                    _ => types::dynamic_dict(),
                };
                self.comprehension(&c.generators, Produce::Dict(dict_ty, key, &c.value), span)?
            }
            py::Expr::Dict(d) if let Some(k) = crate::records::of_literal(d) => Val {
                node: self.record_literal(k, d, span)?,
                ty: Ty::Class(k as u16),
            },
            py::Expr::Dict(d) => {
                let dict_ty = match ty {
                    Ty::Dict(_) => ty.settled(),
                    _ => types::dynamic_dict(),
                };
                self.dict_display(d, dict_ty, span)?
            }
            py::Expr::Set(st) => {
                let set_ty = match ty {
                    Ty::Set(_) => ty.settled(),
                    _ => types::dynamic_set(false),
                };
                self.set_display(st, set_ty, span)?
            }
            py::Expr::FString(f) => self.fstring(f, span)?,
            other => return unsupported(types::expr_kind(other), other),
        })
    }

    fn unary(&mut self, u: &py::ExprUnaryOp, ty: Ty, span: Span) -> Result<Val> {
        // `not` reads a run-time number's parts; the others its box.
        let operand = if matches!(
            u.op,
            py::UnaryOp::Not | py::UnaryOp::USub | py::UnaryOp::UAdd
        ) {
            self.expr_num(&u.operand)?
        } else {
            self.expr(&u.operand)?
        };
        if u.op != py::UnaryOp::Not
            && let Ty::Num(_) = operand.ty
        {
            let Some(ty) = num::num_unary(operand.ty) else {
                // A Num that may be None reads as its box.
                let operand = self.boxed_num(operand);
                let name = if u.op == py::UnaryOp::USub {
                    "zb_any_neg"
                } else {
                    "zb_any_pos"
                };
                return Ok(Val {
                    node: call(name, vec![operand.node], Ty::Object, span),
                    ty: Ty::Object,
                });
            };
            let node = self.num_negate(operand, u.op == py::UnaryOp::USub, ty, span);
            return Ok(Val { node, ty });
        }
        if u.op == py::UnaryOp::USub && ty == Ty::Object && operand.ty == Ty::Int {
            let zero = Val {
                node: int_lit(0, span),
                ty: Ty::Int,
            };
            return Ok(self.exact_int(py::Operator::Sub, zero, operand, span));
        }
        Ok(match u.op {
            py::UnaryOp::Not => {
                let cond = self.truthy(operand);
                Val {
                    node: node(
                        TypedExpression::Unary(TypedUnary {
                            op: UnaryOp::Not,
                            operand: Box::new(cond),
                        }),
                        Ty::Bool,
                        span,
                    ),
                    ty: Ty::Bool,
                }
            }
            py::UnaryOp::UAdd | py::UnaryOp::USub | py::UnaryOp::Invert => {
                // Only a number computes in place; any other value goes
                // to the operator of dynamic ones, which raises.
                let computes = match operand.ty {
                    Ty::Int | Ty::Bool | Ty::Unknown | Ty::Class(_) => true,
                    Ty::Float => u.op != py::UnaryOp::Invert,
                    _ => false,
                };
                let operand = if computes {
                    operand
                } else {
                    Val {
                        node: self.coerce(operand, Ty::Object),
                        ty: Ty::Object,
                    }
                };
                let op = match u.op {
                    py::UnaryOp::USub => UnaryOp::Minus,
                    py::UnaryOp::Invert => UnaryOp::BitNot,
                    _ => UnaryOp::Plus,
                };
                match operand.ty {
                    Ty::Object | Ty::Unknown => {
                        let name = match op {
                            UnaryOp::Minus => "zb_any_neg",
                            UnaryOp::BitNot => "zb_any_invert",
                            _ => "zb_any_pos",
                        };
                        Val {
                            node: call(name, vec![operand.node], Ty::Object, span),
                            ty: Ty::Object,
                        }
                    }
                    // An instance answers through its class's dunder.
                    Ty::Class(k) => {
                        let name = match op {
                            UnaryOp::Minus => "__neg__",
                            UnaryOp::BitNot => "__invert__",
                            _ => "__pos__",
                        };
                        match self.dunder(k as usize, name, operand.node, vec![], span) {
                            Some(r) => r,
                            None => {
                                return Err(crate::diagnostics::no_unary(
                                    match op {
                                        UnaryOp::Minus => "-",
                                        UnaryOp::BitNot => "~",
                                        _ => "+",
                                    },
                                    &self.module.classes[k as usize].name,
                                    name,
                                    span,
                                ));
                            }
                        }
                    }
                    _ => {
                        // Bools count as ints under arithmetic.
                        let ty = if operand.ty == Ty::Bool {
                            Ty::Int
                        } else {
                            operand.ty
                        };
                        let inner = self.coerce(operand, ty);
                        if op == UnaryOp::Minus && ty == Ty::Int {
                            return Ok(Val {
                                node: self.int_negated(inner, span),
                                ty,
                            });
                        }
                        Val {
                            node: node(
                                TypedExpression::Unary(TypedUnary {
                                    op,
                                    operand: Box::new(inner),
                                }),
                                ty,
                                span,
                            ),
                            ty,
                        }
                    }
                }
            }
        })
    }

    /// `left op right` with both sides dynamic, `op` one of `+ - * /`:
    /// two floats compute in the caller, any other pair goes to the
    /// dispatcher `slow`, whose result is checked.
    fn object_pair_arith(
        &mut self,
        op: py::Operator,
        left: Val,
        right: Val,
        slow: &str,
        span: Span,
    ) -> Node {
        let code = int_lit(types::arith_code(op), span);
        // Numeric containers lose their element type when boxed.
        // Keep the common float operation in the caller and use
        // the full dispatcher for every other pair of values.
        const FLOAT_CATEGORY: i64 = 4;
        let bin = match op {
            py::Operator::Add => BinaryOp::Add,
            py::Operator::Sub => BinaryOp::Sub,
            py::Operator::Mult => BinaryOp::Mul,
            py::Operator::Div => BinaryOp::Div,
            _ => unreachable!(),
        };
        let mut pre = Vec::new();
        let l = self.hold(left, &mut pre, span);
        let r = self.hold(right, &mut pre, span);
        let is_float = |v: &Val| {
            binary(
                BinaryOp::Eq,
                call("zb_any_category", vec![v.node.clone()], Ty::Int, span),
                int_lit(FLOAT_CATEGORY, span),
                Ty::Bool,
                span,
            )
        };
        let both_float = binary(BinaryOp::And, is_float(&l), is_float(&r), Ty::Bool, span);
        let lf = call("zb_box_get_f64", vec![l.node.clone()], Ty::Float, span);
        let rf = call("zb_box_get_f64", vec![r.node.clone()], Ty::Float, span);
        let mut fast_pre = Vec::new();
        let rf = if op == py::Operator::Div {
            let saved = std::mem::take(&mut self.hoisted);
            let checked = self.nonzero(rf, Ty::Float, "division by zero", span);
            fast_pre = std::mem::replace(&mut self.hoisted, saved);
            checked
        } else {
            rf
        };
        let fast = call(
            "zb_box_f64",
            vec![binary(bin, lf, rf, Ty::Float, span)],
            Ty::Object,
            span,
        );
        let slow = call(slow, vec![code, l.node, r.node], Ty::Object, span);
        let mut slow_pre = Vec::new();
        let slow = self.hold(
            Val {
                node: slow,
                ty: Ty::Object,
            },
            &mut slow_pre,
            span,
        );
        slow_pre.push(self.pending_check(span));
        let chosen = self.conditional_value(
            both_float,
            (fast_pre, fast),
            (slow_pre, slow.node),
            Ty::Object,
            span,
            &mut pre,
        );
        self.hoisted.extend(pre);
        chosen
    }

    /// `left op right`, on the operands' types.
    fn arithmetic(
        &mut self,
        op: py::Operator,
        left: Val,
        right: Val,
        right_expr: &py::Expr,
        span: Span,
    ) -> Result<Val> {
        let wrapping = std::mem::take(&mut self.wrapping);
        if let Some(ty) = num::num_binop(op, left.ty, right.ty, right_expr) {
            self.wrapping = wrapping;
            return self.num_arith(op, left, right, right_expr, ty, span);
        }
        // Any other operation reads a run-time number as its box.
        let (left, right) = (self.boxed_num(left), self.boxed_num(right));
        let (left_ty, right_ty) = (left.ty, right.ty);
        // A method that may answer `NotImplemented`, or an operand on the
        // right that may be asked: the runtime tries one side, then the
        // other.
        let reflected = types::reflected_dunder_name(op);
        let asks = match (left.ty, right.ty) {
            (Ty::Class(k), other) => {
                let own = types::dunder_name(op);
                if self.module.method_owner(k as usize, own).is_some() {
                    self.may_decline(k as usize, own, other)
                } else {
                    self.module.reaches(k as usize, own)
                        || match other {
                            Ty::Class(j) => self.module.reaches(j as usize, reflected),
                            Ty::Object | Ty::Classes(_) => self.module.any_has(reflected),
                            _ => false,
                        }
                }
            }
            (Ty::Classes(_), _) => crate::protocol::declines(types::dunder_name(op)),
            (Ty::Object, _) => false,
            (_, Ty::Classes(_)) => crate::protocol::declines(reflected),
            (other, Ty::Class(k)) => self.may_decline(k as usize, reflected, other),
            (Ty::Set(_), Ty::Object) => self.module.any_has(reflected),
            _ => false,
        };
        if asks {
            let code = int_lit(types::arith_code(op), span);
            let l = self.coerce(left, Ty::Object);
            let r = self.coerce(right, Ty::Object);
            return Ok(Val {
                node: call("zb_any_arith", vec![code, l, r], Ty::Object, span),
                ty: Ty::Object,
            });
        }
        if let Ty::Class(k) = left.ty {
            let name = types::dunder_name(op);
            let left = if self.module.method_owner(k as usize, name).is_some() {
                let message = format!(
                    "unsupported operand type(s) for {}: 'NoneType' and '{}'",
                    op_text(op),
                    self.type_name(right.ty)
                );
                self.checked_instance_as(left, "TypeError", &message, span)
            } else {
                left
            };
            if let Some(r) = self.dunder(k as usize, name, left.node, vec![right], span) {
                return Ok(r);
            }
            let (left_name, right_name) = (
                self.module.classes[k as usize].name.to_string(),
                self.type_name(right_ty),
            );
            return Err(crate::diagnostics::no_binary(
                op_text(op),
                &left_name,
                &right_name,
                name,
                span,
            ));
        }
        // An instance of one of several classes: each class's method,
        // its own operand on the left or, reflected, on the right.
        if let Ty::Classes(s) = left.ty {
            return self.class_set_operation(op, left, right, s, false, span);
        }
        if let Ty::Classes(s) = right.ty
            && left.ty != Ty::Object
        {
            return self.class_set_operation(op, right, left, s, true, span);
        }
        // `3 * d` with `d` an instance: the reflected method on the right.
        if let Ty::Class(k) = right.ty
            && left.ty != Ty::Object
        {
            let name = types::reflected_dunder_name(op);
            let right = if self.module.method_owner(k as usize, name).is_some() {
                let message = format!(
                    "unsupported operand type(s) for {}: '{}' and 'NoneType'",
                    op_text(op),
                    self.type_name(left.ty)
                );
                self.checked_instance_as(right, "TypeError", &message, span)
            } else {
                right
            };
            if let Some(r) = self.dunder(k as usize, name, right.node, vec![left], span) {
                return Ok(r);
            }
            let (left_name, right_name) = (
                self.type_name(left_ty),
                self.module.classes[k as usize].name.to_string(),
            );
            return Err(crate::diagnostics::no_binary(
                op_text(op),
                &left_name,
                &right_name,
                name,
                span,
            ));
        }
        // A sequence repeated by a dynamic count: the count is an int
        // or the TypeError Python raises, and the repeat stays typed.
        let repeatable = |t: Ty| matches!(t, Ty::List(_) | Ty::Str | Ty::Bytes | Ty::Tuple(_));
        if op == py::Operator::Mult
            && ((repeatable(left.ty) && right.ty == Ty::Object)
                || (left.ty == Ty::Object && repeatable(right.ty)))
        {
            let (left, right) = if right.ty == Ty::Object {
                let n = self.coerce(right, Ty::Int);
                (
                    left,
                    Val {
                        node: n,
                        ty: Ty::Int,
                    },
                )
            } else {
                let n = self.coerce(left, Ty::Int);
                (
                    Val {
                        node: n,
                        ty: Ty::Int,
                    },
                    right,
                )
            };
            return self.arithmetic(op, left, right, right_expr, span);
        }
        let ty = types::binop(op, left.ty, right.ty, right_expr);
        // Strings have their own operators.
        if left.ty == Ty::Str || right.ty == Ty::Str {
            match (op, left.ty, right.ty) {
                (py::Operator::Add, Ty::Str, Ty::Str) => {
                    let node =
                        crate::format::concat_pieces(vec![left.node, right.node], Ty::Str, span)
                            .expect("two pieces");
                    return Ok(Val { node, ty: Ty::Str });
                }
                (py::Operator::Mult, Ty::Str, Ty::Int | Ty::Bool) => {
                    let n = self.coerce(right, Ty::Int);
                    return Ok(Val {
                        node: call("zb_str_repeat", vec![left.node, n], Ty::Str, span),
                        ty: Ty::Str,
                    });
                }
                (py::Operator::Mult, Ty::Int | Ty::Bool, Ty::Str) => {
                    let n = self.coerce(left, Ty::Int);
                    return Ok(Val {
                        node: call("zb_str_repeat", vec![right.node, n], Ty::Str, span),
                        ty: Ty::Str,
                    });
                }
                _ => {}
            }
        }
        // A format known only at run time.
        if op == py::Operator::Mod && left.ty == Ty::Str {
            let values = self.coerce(right, Ty::Object);
            let made = Val {
                node: call("zb_str_percent", vec![left.node, values], Ty::Str, span),
                ty: Ty::Str,
            };
            return Ok(self.checked(made));
        }
        // Bytes concatenate, repeat and format.
        if left.ty == Ty::Bytes || right.ty == Ty::Bytes {
            match (op, left.ty, right.ty) {
                // Concatenation copies bytes, as it does for strings.
                (py::Operator::Add, Ty::Bytes, Ty::Bytes) => {
                    let node =
                        crate::format::concat_pieces(vec![left.node, right.node], Ty::Bytes, span)
                            .expect("two pieces");
                    return Ok(Val {
                        node,
                        ty: Ty::Bytes,
                    });
                }
                (py::Operator::Mult, Ty::Bytes, Ty::Int | Ty::Bool) => {
                    let n = self.coerce(right, Ty::Int);
                    return Ok(Val {
                        node: call("zb_bytes_repeat", vec![left.node, n], Ty::Bytes, span),
                        ty: Ty::Bytes,
                    });
                }
                (py::Operator::Mult, Ty::Int | Ty::Bool, Ty::Bytes) => {
                    let n = self.coerce(left, Ty::Int);
                    return Ok(Val {
                        node: call("zb_bytes_repeat", vec![right.node, n], Ty::Bytes, span),
                        ty: Ty::Bytes,
                    });
                }
                // A computed format: the values boxed, converted at run
                // time.
                (py::Operator::Mod, Ty::Bytes, _) => {
                    let args = match right.ty {
                        Ty::Tuple(_) => self.coerce(right, Ty::List(Elem::Object)),
                        _ => {
                            let one = self.coerce(right, Ty::Object);
                            node(
                                TypedExpression::Array(vec![one]),
                                Ty::List(Elem::Object),
                                span,
                            )
                        }
                    };
                    return Ok(Val {
                        node: call("zb_bytes_format", vec![left.node, args], Ty::Bytes, span),
                        ty: Ty::Bytes,
                    });
                }
                _ => {}
            }
        }
        // A set less, or cut to, a dynamic value: through the set's own
        // functions when the value is a set of its store.
        if let (Ty::Set(_), Ty::Object, py::Operator::Sub | py::Operator::BitAnd) =
            (left.ty, right.ty, op)
        {
            let name = if op == py::Operator::Sub {
                "sub_any"
            } else {
                "and_any"
            };
            let ty = left.ty.settled();
            return Ok(Val {
                node: self.set_with_dynamic(name, left, right, ty, span),
                ty,
            });
        }
        // Set algebra, in the store of the set inference made of the
        // result: the left one's kind, of either's elements.
        if let (Ty::Set(a), Ty::Set(b)) = (left.ty, right.ty) {
            let name = match op {
                py::Operator::BitAnd => Some("and"),
                py::Operator::BitOr => Some("or"),
                py::Operator::Sub => Some("sub"),
                py::Operator::BitXor => Some("xor"),
                _ => None,
            };
            if let Some(name) = name {
                let ((ea, frozen), (eb, _)) = (types::set_shape(a), types::set_shape(b));
                let ty = types::set_of(ea.join(eb), frozen).settled();
                return Ok(Val {
                    node: self.set_arith(name, left, right, ty, span),
                    ty,
                });
            }
        }
        if let (py::Operator::BitOr, Ty::Dict(a), Ty::Dict(b)) = (op, left.ty, right.ty) {
            let ((ka, va), (kb, vb)) = (types::dict_shape(a), types::dict_shape(b));
            let ty = types::dict_of(ka.join(kb), va.join(vb)).settled();
            let right = self.hold_ahead(right, span);
            let node = call(
                &tables::dict_fn("copy", ty),
                vec![self.coerce(left, ty)],
                ty,
                span,
            );
            let made = self.hold_ahead(Val { node, ty }, span);
            self.dict_update(made.clone(), right, span);
            return Ok(made);
        }
        // Sequences concatenate and repeat. An array concatenates with
        // an array of its own typecode and nothing else.
        match (op, left.ty, right.ty) {
            (py::Operator::Add, Ty::List(a), Ty::List(b))
                if a != b && (a.code().is_some() || b.code().is_some()) =>
            {
                let message = match (a.code(), b.code()) {
                    (Some(_), Some(_)) => "bad argument type for built-in operation".to_string(),
                    (Some(_), None) => "can only append array (not \"list\") to array".to_string(),
                    _ => "can only concatenate list (not \"array.array\") to list".to_string(),
                };
                let node =
                    self.raised_value(vec![left.node, right.node], "TypeError", &message, ty, span);
                return Ok(Val { node, ty });
            }
            (py::Operator::Add, Ty::List(_), Ty::Tuple(_))
            | (py::Operator::Add, Ty::Tuple(_), Ty::List(_)) => {
                let name = |t: Ty| {
                    if matches!(t, Ty::List(_)) {
                        "list"
                    } else {
                        "tuple"
                    }
                };
                let message = format!(
                    "can only concatenate {0} (not \"{1}\") to {0}",
                    name(left.ty),
                    name(right.ty)
                );
                let node =
                    self.raised_value(vec![left.node, right.node], "TypeError", &message, ty, span);
                return Ok(Val { node, ty });
            }
            // Lists of numbers of two kinds, each as the list of run-time
            // numbers the result is.
            (py::Operator::Add, Ty::List(_), Ty::List(_))
                if matches!(ty, Ty::List(Elem::Num(_))) && (left.ty != ty || right.ty != ty) =>
            {
                let (l, r) = (self.coerce(left, ty), self.coerce(right, ty));
                let Ty::List(e) = ty else { unreachable!() };
                return Ok(Val {
                    node: call(&list_fn("concat", e), vec![l, r], ty, span),
                    ty,
                });
            }
            (py::Operator::Add, Ty::List(e), Ty::List(_)) if ty == left.ty => {
                return Ok(Val {
                    node: call(&list_fn("concat", e), vec![left.node, right.node], ty, span),
                    ty,
                });
            }
            // Two shapes concatenate into the wider one.
            (py::Operator::Add, Ty::Tuple(_), Ty::Tuple(_)) if matches!(ty, Ty::Tuple(_)) => {
                let (mut fields, mut pre) = self.tuple_fields(left, span, Hold::Ahead);
                let (more, mut pre_right) = self.tuple_fields(right, span, Hold::Ahead);
                fields.extend(more);
                pre.append(&mut pre_right);
                let value = self.tuple_of_items(fields, ty, span);
                return Ok(Val {
                    node: if pre.is_empty() {
                        value
                    } else {
                        Self::block_value(pre, value, ty, span)
                    },
                    ty,
                });
            }
            // A repeated tuple is a boxed tuple of the repeated elements.
            (py::Operator::Mult, Ty::Tuple(_), Ty::Int | Ty::Bool)
            | (py::Operator::Mult, Ty::Int | Ty::Bool, Ty::Tuple(_)) => {
                let (seq, times) = if matches!(left.ty, Ty::Tuple(_)) {
                    (left, right)
                } else {
                    (right, left)
                };
                let items = self.coerce(seq, Ty::List(Elem::Object));
                let n = self.coerce(times, Ty::Int);
                let repeated = call(
                    &list_fn("repeat", Elem::Object),
                    vec![items, n],
                    Ty::List(Elem::Object),
                    span,
                );
                return Ok(Val {
                    node: call("zb_box_tuple", vec![repeated], Ty::Object, span),
                    ty: Ty::Object,
                });
            }
            (py::Operator::Mult, Ty::List(_), Ty::Int | Ty::Bool)
            | (py::Operator::Mult, Ty::Int | Ty::Bool, Ty::List(_)) => {
                let (seq, times) = if matches!(left.ty, Ty::List(_)) {
                    (left, right)
                } else {
                    (right, left)
                };
                let Ty::List(elem) = seq.ty else {
                    unreachable!()
                };
                let n = self.coerce(times, Ty::Int);
                let seq_ty = seq.ty;
                return Ok(Val {
                    node: call(&list_fn("repeat", elem), vec![seq.node, n], seq_ty, span),
                    ty: seq_ty,
                });
            }
            _ => {}
        }
        if ty == Ty::Object {
            // At least one side is dynamic: the runtime picks the
            // operation from the tags. An integer on the other side
            // travels as itself.
            let code = int_lit(types::arith_code(op), span);
            let in_word = wrapping
                && matches!(
                    op,
                    py::Operator::Add
                        | py::Operator::Sub
                        | py::Operator::Mult
                        | py::Operator::LShift
                );
            let node = match (left.ty, right.ty) {
                _ if in_word => {
                    let l = self.coerce(left, Ty::Object);
                    let r = self.coerce(right, Ty::Object);
                    call("zb_any_arith_word", vec![code, l, r], Ty::Object, span)
                }
                (Ty::Int | Ty::Bool, Ty::Int | Ty::Bool) => {
                    return Ok(self.exact_int(op, left, right, span));
                }
                (Ty::Object, Ty::Int | Ty::Bool) => {
                    let r = self.coerce(right, Ty::Int);
                    call(
                        "zb_any_arith_i64",
                        vec![code, left.node, r],
                        Ty::Object,
                        span,
                    )
                }
                (Ty::Int | Ty::Bool, Ty::Object) => {
                    let l = self.coerce(left, Ty::Int);
                    call(
                        "zb_i64_arith_any",
                        vec![code, l, right.node],
                        Ty::Object,
                        span,
                    )
                }
                (Ty::Object, Ty::Object)
                    if matches!(
                        op,
                        py::Operator::Add
                            | py::Operator::Sub
                            | py::Operator::Mult
                            | py::Operator::Div
                    ) =>
                {
                    self.object_pair_arith(op, left, right, "zb_any_arith", span)
                }
                _ => {
                    let l = self.coerce(left, Ty::Object);
                    let r = self.coerce(right, Ty::Object);
                    call("zb_any_arith", vec![code, l, r], Ty::Object, span)
                }
            };
            return Ok(Val {
                node,
                ty: Ty::Object,
            });
        }
        // Numbers. Operands meet at the result's type, except that a
        // comparison-free `/` computes in float regardless.
        let operand_ty = match op {
            py::Operator::Div => Ty::Float,
            _ if ty == Ty::Float => Ty::Float,
            _ => Ty::Int,
        };
        let l = self.coerce(left, operand_ty);
        let r = self.coerce(right, operand_ty);
        let divides = matches!(
            op,
            py::Operator::Div | py::Operator::FloorDiv | py::Operator::Mod
        );
        let (l, r) = match divides.then_some("division by zero") {
            Some(text) => (l, self.nonzero(r, operand_ty, text, span)),
            None if op == py::Operator::Pow
                && operand_ty == Ty::Float
                && !int_literal_node(&r).is_some_and(|v| v >= 0)
                && !nonnegative_float_literal(&r) =>
            {
                self.zero_to_negative_power(l, r, span)
            }
            None => (l, r),
        };
        let bin = match op {
            py::Operator::Add => BinaryOp::Add,
            py::Operator::Sub => BinaryOp::Sub,
            py::Operator::Mult => BinaryOp::Mul,
            py::Operator::MatMult => BinaryOp::MatMul,
            py::Operator::Div => BinaryOp::Div,
            py::Operator::FloorDiv => BinaryOp::FloorDiv,
            py::Operator::Mod => BinaryOp::FloorRem,
            py::Operator::Pow => BinaryOp::Pow,
            py::Operator::LShift => BinaryOp::Shl,
            py::Operator::RShift => BinaryOp::Shr,
            py::Operator::BitOr => BinaryOp::BitOr,
            py::Operator::BitXor => BinaryOp::BitXor,
            py::Operator::BitAnd => BinaryOp::BitAnd,
        };
        // A float square is the operand times itself, with no loop.
        let result = if op == py::Operator::Pow
            && operand_ty == Ty::Float
            && int_literal_node(&r) == Some(2)
        {
            let mut pre = Vec::new();
            let base = self.hold(
                Val {
                    node: l,
                    ty: operand_ty,
                },
                &mut pre,
                span,
            );
            self.hoisted.extend(pre);
            binary(
                BinaryOp::Mul,
                base.node.clone(),
                base.node,
                operand_ty,
                span,
            )
        } else if operand_ty == Ty::Float && op == py::Operator::FloorDiv {
            call("zb_floordiv_f64", vec![l, r], Ty::Float, span)
        } else if operand_ty == Ty::Float && op == py::Operator::Mod {
            call("zb_rem_f64", vec![l, r], Ty::Float, span)
        } else if operand_ty == Ty::Int && !wrapping {
            match op {
                py::Operator::Add | py::Operator::Sub | py::Operator::Mult => {
                    self.checked_int(bin, l, r, span)
                }
                py::Operator::LShift | py::Operator::RShift => self.int_shift(bin, l, r, span),
                py::Operator::FloorDiv | py::Operator::Mod => self.int_division(bin, l, r, span),
                py::Operator::Pow => self.int_power(l, r, span),
                _ => binary(bin, l, r, operand_ty, span),
            }
        } else {
            binary(bin, l, r, operand_ty, span)
        };
        // `**` with a negative exponent is a float in Python even for
        // integer operands; the lowering computes it as one.
        let result = if ty == Ty::Float && operand_ty == Ty::Int {
            cast(result, Ty::Float, span)
        } else if ty == Ty::Bool {
            // `& | ^` of two bools: the int result's truth.
            binary(BinaryOp::Ne, result, int_lit(0, span), Ty::Bool, span)
        } else {
            result
        };
        Ok(Val { node: result, ty })
    }

    /// An int literal no word holds.
    fn wide_literal(&mut self, i: &py::Int, span: Span) -> Val {
        let (digits, radix) = crate::overflow::spelled(i);
        let node = match i128::from_str_radix(&digits, radix) {
            Ok(v) => {
                let halves = [(v >> 64) as i64, v as i64];
                let halves = halves.map(|h| int_lit(h, span)).to_vec();
                call("zb_wide_of_halves", halves, Ty::Object, span)
            }
            Err(_) => call(
                "zb_wide_parse",
                vec![str_lit(&digits, span), int_lit(radix.into(), span)],
                Ty::Object,
                span,
            ),
        };
        Val {
            node,
            ty: Ty::Object,
        }
    }

    /// `left op right` of two ints as an int of any size.
    pub(crate) fn exact_int(&mut self, op: py::Operator, left: Val, right: Val, span: Span) -> Val {
        let l = self.coerce(left, Ty::Int);
        let r = self.coerce(right, Ty::Int);
        let code = int_lit(types::arith_code(op), span);
        Val {
            node: call("zb_arith_i64", vec![code, l, r], Ty::Object, span),
            ty: Ty::Object,
        }
    }

    /// Whether `method` of class `k`, given an argument of type `arg`, may
    /// answer `NotImplemented`: one that can returns any value.
    fn may_decline(&self, k: usize, method: &str, arg: Ty) -> bool {
        if !crate::protocol::declines(method) {
            return false;
        }
        let Some((sig, fn_name)) = self.module.method_sig(k, method) else {
            return false;
        };
        let owner = self.module.method_owner(k, method).unwrap_or(k);
        !self.module.overriders(owner, method).is_empty()
            || self.module.instance_ret(fn_name, sig, &[Ty::Unknown, arg]) == Ty::Object
    }

    /// `left op right` for two values as the runtime compares them, asking
    /// an instance on either side.
    fn compare_boxed(&mut self, op: py::CmpOp, left: Val, right: Val, span: Span) -> Node {
        let l = self.coerce(left, Ty::Object);
        let r = self.coerce(right, Ty::Object);
        let name = match op {
            py::CmpOp::NotEq if self.module.any_has("__ne__") => NE_HOOK,
            py::CmpOp::Eq | py::CmpOp::NotEq => "zb_any_eq",
            py::CmpOp::Lt => "zb_any_lt",
            py::CmpOp::LtE => "zb_any_le",
            py::CmpOp::Gt => "zb_any_gt",
            py::CmpOp::GtE => "zb_any_ge",
            _ => unreachable!("an ordering or equality"),
        };
        let answer = call(name, vec![l, r], Ty::Bool, span);
        if op == py::CmpOp::NotEq && name != NE_HOOK {
            return node(
                TypedExpression::Unary(TypedUnary {
                    op: UnaryOp::Not,
                    operand: Box::new(answer),
                }),
                Ty::Bool,
                span,
            );
        }
        answer
    }

    /// `nothing op right` for an equality, `nothing` being None: it asks
    /// the right operand, typed where its class is known.
    fn compare_none(
        &mut self,
        op: py::CmpOp,
        nothing: Val,
        right: Val,
        span: Span,
    ) -> Result<Node> {
        let Ty::Class(j) = right.ty else {
            return Ok(self.compare_boxed(op, nothing, right, span));
        };
        let j = j as usize;
        if self.compares_boxed(op, j, Ty::None) {
            return Ok(self.compare_boxed(op, nothing, right, span));
        }
        if self.module.method_owner(j, "__eq__").is_some()
            || self.module.method_owner(j, "__ne__").is_some()
        {
            return self.compare_one(op, right, nothing, span);
        }
        let op = if op == py::CmpOp::Eq {
            BinaryOp::Eq
        } else {
            BinaryOp::Ne
        };
        let address = as_addr(right.node, span);
        Ok(binary(op, address, int_lit(0, span), Ty::Bool, span))
    }

    /// Whether `left op right`, `left` an instance of class `k`, is left to
    /// [`Self::compare_boxed`]: its method may decline, or only the right
    /// operand, or a derived class, has one.
    fn compares_boxed(&self, op: py::CmpOp, k: usize, right: Ty) -> bool {
        let (own, reflected) = match op {
            py::CmpOp::Eq => ("__eq__", "__eq__"),
            py::CmpOp::NotEq => ("__ne__", "__ne__"),
            _ => match order_methods(op) {
                Some(names) => names,
                None => return false,
            },
        };
        let asks = |own: &str, reflected: &str| {
            if self.module.method_owner(k, own).is_some() {
                return self.may_decline(k, own, right);
            }
            self.module.reaches(k, own)
                || match right {
                    Ty::Class(j) => self.module.reaches(j as usize, reflected),
                    Ty::Object | Ty::Classes(_) => self.module.any_has(reflected),
                    _ => false,
                }
        };
        asks(own, reflected)
            || op == py::CmpOp::NotEq
                && self.module.method_owner(k, own).is_none()
                && asks("__eq__", "__eq__")
    }

    /// One comparison between two typed values.
    fn compare_one(&mut self, op: py::CmpOp, left: Val, right: Val, span: Span) -> Result<Node> {
        if let Some(n) = self.num_compare(op, left.clone(), right.clone(), span) {
            return Ok(n);
        }
        let (left, right) = if matches!(op, py::CmpOp::Is | py::CmpOp::IsNot) {
            (left, right)
        } else {
            crate::records::demote_reached(self.module, left.ty);
            crate::records::demote_reached(self.module, right.ty);
            (self.boxed_num(left), self.boxed_num(right))
        };
        let negate = |n: Node| {
            node(
                TypedExpression::Unary(TypedUnary {
                    op: UnaryOp::Not,
                    operand: Box::new(n),
                }),
                Ty::Bool,
                span,
            )
        };
        // The value a set is compared with may be an instance that answers.
        if let (Ty::Set(_), Ty::Object) | (Ty::Object, Ty::Set(_)) = (left.ty, right.ty)
            && let Some((own, reflected)) = order_methods(op)
            && (self.module.any_has(own) || self.module.any_has(reflected))
        {
            return Ok(self.compare_boxed(op, left, right, span));
        }
        if let Ty::Class(k) = left.ty {
            if self.compares_boxed(op, k as usize, right.ty) {
                return Ok(self.compare_boxed(op, left, right, span));
            }
            // None in place of the instance has no method to ask.
            if matches!(op, py::CmpOp::Eq | py::CmpOp::NotEq)
                && !self.known_instance(&left.node)
                && (self.module.method_owner(k as usize, "__eq__").is_some()
                    || self.module.method_owner(k as usize, "__ne__").is_some())
            {
                let mut pre = Vec::new();
                let left = self.hold(left, &mut pre, span);
                let right = self.hold(right, &mut pre, span);
                self.hoisted.extend(pre);
                let present = binary(
                    BinaryOp::Ne,
                    as_addr(left.node.clone(), span),
                    int_lit(0, span),
                    Ty::Bool,
                    span,
                );
                let outer = std::mem::take(&mut self.hoisted);
                let nothing = Val {
                    node: node(TypedExpression::Literal(TypedLiteral::Null), Ty::None, span),
                    ty: Ty::None,
                };
                let absent = self.compare_none(op, nothing, right.clone(), span)?;
                let when_absent = std::mem::take(&mut self.hoisted);
                let temp = self.temp();
                self.assume_instance(temp);
                let mut when_present = vec![TypedNode::new(
                    TypedStatement::Let(TypedLet {
                        name: temp,
                        ty: ir(left.ty),
                        mutability: Mutability::Immutable,
                        initializer: Some(Box::new(left.node.clone())),
                        span,
                    }),
                    Type::Unknown,
                    span,
                )];
                let instance = Val {
                    node: var(temp, left.ty, span),
                    ty: left.ty,
                };
                let answer = self.compare_one(op, instance, right, span)?;
                when_present.append(&mut self.hoisted);
                self.hoisted = outer;
                let mut out = Vec::new();
                let result = self.conditional_value(
                    present,
                    (when_present, answer),
                    (when_absent, absent),
                    Ty::Bool,
                    span,
                    &mut out,
                );
                self.hoisted.extend(out);
                return Ok(result);
            }
            let dunder = match op {
                py::CmpOp::Eq => Some(("__eq__", false)),
                py::CmpOp::NotEq => Some(("__ne__", false)),
                py::CmpOp::Lt => Some(("__lt__", false)),
                py::CmpOp::LtE => Some(("__le__", false)),
                py::CmpOp::Gt => Some(("__gt__", false)),
                py::CmpOp::GtE => Some(("__ge__", false)),
                _ => None,
            };
            if let Some((name, _)) = dunder {
                let right_ty = right.ty;
                let right_node = right.node.clone();
                if let Some(r) = self.dunder(
                    k as usize,
                    name,
                    left.node.clone(),
                    vec![right.clone()],
                    span,
                ) {
                    return Ok(self.truthy(r));
                }
                if name == "__ne__"
                    && let Some(r) = self.dunder(
                        k as usize,
                        "__eq__",
                        left.node.clone(),
                        vec![right.clone()],
                        span,
                    )
                {
                    let t = self.truthy(r);
                    return Ok(negate(t));
                }
                if matches!(op, py::CmpOp::Eq | py::CmpOp::NotEq) {
                    // No `__eq__`: identity.
                    let l = self.coerce(left, Ty::Object);
                    let other = self.coerce(right, Ty::Object);
                    let same = call("zb_any_same", vec![l, other], Ty::Bool, span);
                    return Ok(if op == py::CmpOp::NotEq {
                        negate(same)
                    } else {
                        same
                    });
                }
                let (left_name, right_name) = (
                    self.module.classes[k as usize].name.to_string(),
                    self.type_name(right_ty),
                );
                return Err(crate::diagnostics::no_ordering(
                    cmp_text(op),
                    &left_name,
                    &right_name,
                    name,
                    right_node.span,
                ));
            }
        }
        match op {
            // Against None, a value of a type no None belongs to is
            // decided here; the other operand still runs.
            py::CmpOp::Eq | py::CmpOp::NotEq
                if (left.ty == Ty::None && never_none(right.ty))
                    || (right.ty == Ty::None && never_none(left.ty)) =>
            {
                let other = if left.ty == Ty::None { right } else { left };
                let answer = node(
                    TypedExpression::Literal(TypedLiteral::Bool(op == py::CmpOp::NotEq)),
                    Ty::Bool,
                    span,
                );
                return Ok(Self::after_none(other.node, answer, Ty::Bool));
            }
            py::CmpOp::In | py::CmpOp::NotIn => {
                let n = if left.ty == Ty::Str && right.ty == Ty::Str {
                    call(
                        "zb_str_contains",
                        vec![right.node, left.node],
                        Ty::Bool,
                        span,
                    )
                } else if let Ty::List(e @ Elem::Array(c)) = right.ty {
                    self.array_search(left, right.node, e, c, "contains", span)?
                } else if let Ty::List(e) = right.ty
                    && Self::may_be_element(left.ty, e)
                    && !self.calls_eq(e)
                {
                    let (search, item) = self.searched("contains", left, e);
                    call(&list_fn(&search, e), vec![right.node, item], Ty::Bool, span)
                } else if matches!(right.ty, Ty::List(_)) {
                    // A value of a kind the list does not hold compares
                    // as boxes do: never equal to an element, not a
                    // conversion that raises.
                    let item = self.coerce(left, Ty::Object);
                    let items = self.coerce(right, Ty::List(Elem::Object));
                    call(
                        &list_fn("contains", Elem::Object),
                        vec![items, item],
                        Ty::Bool,
                        span,
                    )
                } else if matches!(right.ty, Ty::Set(_) | Ty::Dict(_)) {
                    self.table_contains(right, left, span)
                } else if matches!(right.ty, Ty::Tuple(_)) {
                    // Through the list of the elements, of the one kind
                    // they all are when they are.
                    let e = Elem::of(right.ty.element().unwrap_or(Ty::Object));
                    let e = if left.ty == e.ty() { e } else { Elem::Object };
                    let items = self.coerce(right, Ty::List(e));
                    let item = self.elem_arg(left, e);
                    call(&list_fn("contains", e), vec![items, item], Ty::Bool, span)
                } else if let Ty::Class(k) = right.ty
                    && self.module.method_sig(k as usize, "__contains__").is_some()
                {
                    // An instance answers through its class's
                    // `__contains__`, whose result is read for its truth.
                    let container = self.checked_instance(right, "__contains__", span);
                    match self.dunder(k as usize, "__contains__", container.node, vec![left], span)
                    {
                        Some(result) => self.truthy(result),
                        None => {
                            return Err(Error::unsupported_span(
                                "`in` on an instance whose __contains__ takes another number of arguments",
                                span,
                            ));
                        }
                    }
                } else {
                    let item = self.coerce(left, Ty::Object);
                    let container = self.coerce(right, Ty::Object);
                    call("zb_any_contains", vec![container, item], Ty::Bool, span)
                };
                return Ok(if op == py::CmpOp::NotIn { negate(n) } else { n });
            }
            py::CmpOp::Is | py::CmpOp::IsNot => {
                let (left, right) = match (left.ty, right.ty) {
                    (Ty::Num(_) | Ty::MaybeList(_) | Ty::MaybeTuple(_), Ty::None)
                    | (Ty::None, Ty::Num(_) | Ty::MaybeList(_) | Ty::MaybeTuple(_))
                    | (Ty::TupleOf(_), Ty::TupleOf(_)) => (left, right),
                    _ => (self.boxed_num(left), self.boxed_num(right)),
                };
                let n = match (left.ty, right.ty) {
                    // Tuples held as their lists are one when their
                    // headers are; a box of either would be a new object.
                    (Ty::TupleOf(_), Ty::TupleOf(_)) => binary(
                        BinaryOp::Eq,
                        cast(left.node, Ty::Int, span),
                        cast(right.node, Ty::Int, span),
                        Ty::Bool,
                        span,
                    ),
                    (Ty::Num(_), Ty::None) => {
                        let none = Self::after_none(
                            right.node,
                            node(
                                TypedExpression::Literal(TypedLiteral::Bool(true)),
                                Ty::Bool,
                                span,
                            ),
                            Ty::Bool,
                        );
                        let test = self.num_is_none(left);
                        binary(BinaryOp::And, test, none, Ty::Bool, span)
                    }
                    (Ty::None, Ty::Num(_)) => {
                        let none = Self::after_none(
                            left.node,
                            node(
                                TypedExpression::Literal(TypedLiteral::Bool(true)),
                                Ty::Bool,
                                span,
                            ),
                            Ty::Bool,
                        );
                        let test = self.num_is_none(right);
                        binary(BinaryOp::And, none, test, Ty::Bool, span)
                    }
                    (Ty::None, Ty::None) => node(
                        TypedExpression::Literal(TypedLiteral::Bool(true)),
                        Ty::Bool,
                        span,
                    ),
                    // A tuple or None is None when its word says so.
                    (Ty::MaybeTuple(_), Ty::None) => {
                        let test = binary(
                            BinaryOp::Eq,
                            slot(left.node, 0, Ty::Int, span),
                            int_lit(0, span),
                            Ty::Bool,
                            span,
                        );
                        Self::after_none(right.node, test, Ty::Bool)
                    }
                    (Ty::None, Ty::MaybeTuple(_)) => {
                        let test = binary(
                            BinaryOp::Eq,
                            slot(right.node, 0, Ty::Int, span),
                            int_lit(0, span),
                            Ty::Bool,
                            span,
                        );
                        Self::after_none(left.node, test, Ty::Bool)
                    }
                    // A list or None is None when its address is null.
                    (Ty::MaybeList(_), Ty::None) => {
                        let test = binary(
                            BinaryOp::Eq,
                            as_addr(left.node, span),
                            int_lit(0, span),
                            Ty::Bool,
                            span,
                        );
                        Self::after_none(right.node, test, Ty::Bool)
                    }
                    (Ty::None, Ty::MaybeList(_)) => {
                        let test = binary(
                            BinaryOp::Eq,
                            as_addr(right.node, span),
                            int_lit(0, span),
                            Ty::Bool,
                            span,
                        );
                        Self::after_none(left.node, test, Ty::Bool)
                    }
                    // An instance is None when its pointer is null.
                    (Ty::None, Ty::Class(_)) => binary(
                        BinaryOp::Eq,
                        as_addr(right.node, span),
                        int_lit(0, span),
                        Ty::Bool,
                        span,
                    ),
                    (Ty::Class(_), Ty::None) => binary(
                        BinaryOp::Eq,
                        as_addr(left.node, span),
                        int_lit(0, span),
                        Ty::Bool,
                        span,
                    ),
                    (Ty::Class(_), Ty::Class(_)) => binary(
                        BinaryOp::Eq,
                        as_addr(left.node, span),
                        as_addr(right.node, span),
                        Ty::Bool,
                        span,
                    ),
                    // Instances of class sets are the same when their
                    // addresses are; None is the null one.
                    (Ty::None, Ty::Classes(_)) => {
                        binary(BinaryOp::Eq, right.node, int_lit(0, span), Ty::Bool, span)
                    }
                    (Ty::Classes(_), Ty::None) => {
                        binary(BinaryOp::Eq, left.node, int_lit(0, span), Ty::Bool, span)
                    }
                    (Ty::Classes(_) | Ty::Class(_), Ty::Classes(_) | Ty::Class(_)) => binary(
                        BinaryOp::Eq,
                        as_addr(left.node, span),
                        as_addr(right.node, span),
                        Ty::Bool,
                        span,
                    ),
                    (Ty::None, t) | (t, Ty::None) if t != Ty::Object => node(
                        TypedExpression::Literal(TypedLiteral::Bool(false)),
                        Ty::Bool,
                        span,
                    ),
                    // Containers are identical when they are the same heap object.
                    (Ty::List(_) | Ty::Tuple(_) | Ty::Dict(_) | Ty::Set(_), _)
                    | (_, Ty::List(_) | Ty::Tuple(_) | Ty::Dict(_) | Ty::Set(_)) => {
                        let l = self.coerce(left, Ty::Object);
                        let r = self.coerce(right, Ty::Object);
                        call("zb_any_same", vec![l, r], Ty::Bool, span)
                    }
                    _ => {
                        let l = self.coerce(left, Ty::Object);
                        let r = self.coerce(right, Ty::Object);
                        call("zb_any_is", vec![l, r], Ty::Bool, span)
                    }
                };
                return Ok(if op == py::CmpOp::IsNot { negate(n) } else { n });
            }
            _ => {}
        }
        // A set ordered against a dynamic value: through the set's own
        // functions when the value is a set of its store.
        if let (
            (Ty::Set(_), Ty::Object) | (Ty::Object, Ty::Set(_)),
            py::CmpOp::LtE | py::CmpOp::Lt | py::CmpOp::GtE | py::CmpOp::Gt,
        ) = ((left.ty, right.ty), op)
        {
            return Ok(self.set_order_dynamic(op, left, right, span));
        }
        // Sets order by inclusion.
        if matches!((left.ty, right.ty), (Ty::Set(_), Ty::Set(_))) {
            return match self.set_compare(op, left, right, span) {
                Some(n) => Ok(n),
                None => Err(Error::unsupported_span(
                    "this comparison of sets".to_string(),
                    span,
                )),
            };
        }
        // Two dicts of one store compare by their functions; of two, one
        // as the other's dynamic value.
        if let (Ty::Dict(_), Ty::Dict(_), py::CmpOp::Eq | py::CmpOp::NotEq) =
            (left.ty, right.ty, op)
        {
            let equal = self.dict_equal(left, right, span);
            return Ok(if op == py::CmpOp::NotEq {
                negate(equal)
            } else {
                equal
            });
        }
        // A tuple and a list are never equal and have no order.
        let tuple_sides = (
            matches!(left.ty, Ty::Tuple(_)),
            matches!(right.ty, Ty::Tuple(_)),
        );
        if matches!(
            (tuple_sides, left.ty, right.ty),
            ((true, false), _, Ty::List(_)) | ((false, true), Ty::List(_), _)
        ) {
            let lit = |b: bool| {
                node(
                    TypedExpression::Literal(TypedLiteral::Bool(b)),
                    Ty::Bool,
                    span,
                )
            };
            return Ok(match op {
                py::CmpOp::Eq => Self::after_none(
                    left.node,
                    Self::after_none(right.node, lit(false), Ty::Bool),
                    Ty::Bool,
                ),
                py::CmpOp::NotEq => Self::after_none(
                    left.node,
                    Self::after_none(right.node, lit(true), Ty::Bool),
                    Ty::Bool,
                ),
                _ => {
                    return Err(Error::unsupported_span(
                        "ordering a tuple against a list".to_string(),
                        span,
                    ));
                }
            });
        }
        // A tuple against a dynamic value or an instance compares as its
        // tuple box: as a list it would equal no tuple.
        if let ((true, false), _, Ty::Object | Ty::Class(_) | Ty::Classes(_))
        | ((false, true), Ty::Object | Ty::Class(_) | Ty::Classes(_), _) =
            (tuple_sides, left.ty, right.ty)
        {
            let object = |this: &mut Self, v: Val| Val {
                node: this.coerce(v, Ty::Object),
                ty: Ty::Object,
            };
            let (left, right) = (object(self, left), object(self, right));
            return self.compare_one(op, left, right, span);
        }
        // Two sequences compare element by element; tuples as the lists
        // of their elements.
        let left = self.tuple_as_list(left);
        let right = self.tuple_as_list(right);
        let seq_kind = |t: Ty| match t {
            Ty::List(e) => Some(e),
            _ => None,
        };
        // An array equals no list, and is ordered against none; two
        // arrays reading as the same number compare as those numbers.
        if let (Some(e), Some(f)) = (seq_kind(left.ty), seq_kind(right.ty))
            && e != f
            && (e.code().is_some() || f.code().is_some())
        {
            let (mut left, mut right) = (left, right);
            for side in [&mut left, &mut right] {
                if let Some(c) = seq_kind(side.ty).and_then(Elem::code) {
                    // As the list of the numbers it reads as: the same
                    // header where the storage is already that wide.
                    let wide = Ty::List(Elem::listed(c.item()));
                    if c.narrows() {
                        let e = Elem::Array(c);
                        side.node =
                            call(&list_fn("to_wide", e), vec![side.node.clone()], wide, span);
                    }
                    side.ty = wide;
                }
            }
            let both_arrays = e.code().is_some() && f.code().is_some();
            if both_arrays && left.ty == right.ty {
                let Ty::List(w) = left.ty else { unreachable!() };
                let eq = |l: Node, r: Node| call(&list_fn("eq", w), vec![l, r], Ty::Bool, span);
                let lt = |l: Node, r: Node| call(&list_fn("lt", w), vec![l, r], Ty::Bool, span);
                let (l, r) = (left.node, right.node);
                return Ok(match op {
                    py::CmpOp::Eq => eq(l, r),
                    py::CmpOp::NotEq => negate(eq(l, r)),
                    py::CmpOp::Lt => lt(l, r),
                    py::CmpOp::Gt => lt(r, l),
                    py::CmpOp::LtE => negate(lt(r, l)),
                    py::CmpOp::GtE => negate(lt(l, r)),
                    _ => unreachable!(),
                });
            }
            if !both_arrays {
                let lit = |b: bool| {
                    node(
                        TypedExpression::Literal(TypedLiteral::Bool(b)),
                        Ty::Bool,
                        span,
                    )
                };
                let effects = vec![
                    TypedNode::new(
                        TypedStatement::Expression(Box::new(left.node.clone())),
                        Type::Unknown,
                        span,
                    ),
                    TypedNode::new(
                        TypedStatement::Expression(Box::new(right.node.clone())),
                        Type::Unknown,
                        span,
                    ),
                ];
                return Ok(match op {
                    py::CmpOp::Eq => Self::block_value(effects, lit(false), Ty::Bool, span),
                    py::CmpOp::NotEq => Self::block_value(effects, lit(true), Ty::Bool, span),
                    _ => {
                        let (a, b) = if e.code().is_some() {
                            ("array.array", "list")
                        } else {
                            ("list", "array.array")
                        };
                        self.raised_value(
                            vec![left.node, right.node],
                            "TypeError",
                            &format!(
                                "'{}' not supported between instances of '{a}' and '{b}'",
                                match op {
                                    py::CmpOp::Lt => "<",
                                    py::CmpOp::Gt => ">",
                                    py::CmpOp::LtE => "<=",
                                    _ => ">=",
                                }
                            ),
                            Ty::Bool,
                            span,
                        )
                    }
                });
            }
            // Two arrays of different numbers compare as dynamic values.
            let (l, r) = (
                self.coerce(left, Ty::List(Elem::Object)),
                self.coerce(right, Ty::List(Elem::Object)),
            );
            let eq = |l: Node, r: Node| call("zb_list_eq_any", vec![l, r], Ty::Bool, span);
            let lt = |l: Node, r: Node| call("zb_list_lt_any", vec![l, r], Ty::Bool, span);
            return Ok(match op {
                py::CmpOp::Eq => eq(l, r),
                py::CmpOp::NotEq => negate(eq(l, r)),
                py::CmpOp::Lt => lt(l, r),
                py::CmpOp::Gt => lt(r, l),
                py::CmpOp::LtE => negate(lt(r, l)),
                py::CmpOp::GtE => negate(lt(l, r)),
                _ => unreachable!(),
            });
        }
        if let (Some(e), Some(f)) = (seq_kind(left.ty), seq_kind(right.ty)) {
            let (l, r, e) = if e == f && !self.calls_eq(e) {
                (left.node, right.node, e)
            } else {
                (
                    self.coerce(left, Ty::List(Elem::Object)),
                    self.coerce(right, Ty::List(Elem::Object)),
                    Elem::Object,
                )
            };
            let eq = |l: Node, r: Node| call(&list_fn("eq", e), vec![l, r], Ty::Bool, span);
            let lt = |l: Node, r: Node| call(&list_fn("lt", e), vec![l, r], Ty::Bool, span);
            return Ok(match op {
                py::CmpOp::Eq => eq(l, r),
                py::CmpOp::NotEq => negate(eq(l, r)),
                py::CmpOp::Lt => lt(l, r),
                py::CmpOp::Gt => lt(r, l),
                py::CmpOp::LtE => negate(lt(r, l)),
                py::CmpOp::GtE => negate(lt(l, r)),
                _ => unreachable!(),
            });
        }
        if left.ty == Ty::Bytes && right.ty == Ty::Bytes {
            let eq = || {
                binary(
                    BinaryOp::Ne,
                    call(
                        "zb_bytes_eq",
                        vec![left.node.clone(), right.node.clone()],
                        Ty::Int,
                        span,
                    ),
                    int_lit(0, span),
                    Ty::Bool,
                    span,
                )
            };
            return match op {
                py::CmpOp::Eq => Ok(eq()),
                py::CmpOp::NotEq => Ok(negate(eq())),
                _ => {
                    let less = |l: Node, r: Node| call("zb_str_lt", vec![l, r], Ty::Bool, span);
                    let mut pre = Vec::new();
                    let l = self.hold(left, &mut pre, span).node;
                    let r = self.hold(right, &mut pre, span).node;
                    self.hoisted.extend(pre);
                    Ok(match op {
                        py::CmpOp::Lt => less(l, r),
                        py::CmpOp::Gt => less(r, l),
                        py::CmpOp::LtE => negate(less(r, l)),
                        _ => negate(less(l, r)),
                    })
                }
            };
        }
        if left.ty == Ty::Str && right.ty == Ty::Str {
            let n = match op {
                py::CmpOp::Eq => call("zb_str_eq", vec![left.node, right.node], Ty::Bool, span),
                py::CmpOp::NotEq => negate(call(
                    "zb_str_eq",
                    vec![left.node, right.node],
                    Ty::Bool,
                    span,
                )),
                py::CmpOp::Lt => call("zb_str_lt", vec![left.node, right.node], Ty::Bool, span),
                py::CmpOp::Gt => call("zb_str_lt", vec![right.node, left.node], Ty::Bool, span),
                py::CmpOp::LtE => negate(call(
                    "zb_str_lt",
                    vec![right.node, left.node],
                    Ty::Bool,
                    span,
                )),
                py::CmpOp::GtE => negate(call(
                    "zb_str_lt",
                    vec![left.node, right.node],
                    Ty::Bool,
                    span,
                )),
                _ => unreachable!(),
            };
            return Ok(n);
        }
        if left.ty.is_numeric() && right.ty.is_numeric() {
            let operand_ty = if left.ty == Ty::Float || right.ty == Ty::Float {
                Ty::Float
            } else {
                Ty::Int
            };
            if operand_ty == Ty::Float
                && let Some(n) = self.exact_int_float_compare(op, left.clone(), right.clone(), span)
            {
                return Ok(n);
            }
            let l = self.coerce(left, operand_ty);
            let r = self.coerce(right, operand_ty);
            let bin = match op {
                py::CmpOp::Eq => BinaryOp::Eq,
                py::CmpOp::NotEq => BinaryOp::Ne,
                py::CmpOp::Lt => BinaryOp::Lt,
                py::CmpOp::LtE => BinaryOp::Le,
                py::CmpOp::Gt => BinaryOp::Gt,
                py::CmpOp::GtE => BinaryOp::Ge,
                _ => unreachable!(),
            };
            return Ok(binary(bin, l, r, Ty::Bool, span));
        }
        if matches!(
            (left.ty, right.ty),
            (Ty::Int, Ty::Object) | (Ty::Object, Ty::Int)
        ) {
            let mut pre = Vec::new();
            let l = self.hold(left, &mut pre, span);
            let r = self.hold(right, &mut pre, span);
            let (op_name, negated) = match op {
                py::CmpOp::Eq => ("eq", false),
                py::CmpOp::NotEq => ("eq", true),
                py::CmpOp::Lt => ("lt", false),
                py::CmpOp::Gt => ("gt", false),
                py::CmpOp::LtE => ("le", false),
                py::CmpOp::GtE => ("ge", false),
                _ => unreachable!(),
            };
            let name = if l.ty == Ty::Int {
                format!("zb_i64_{op_name}_any")
            } else {
                format!("zb_any_{op_name}_i64")
            };
            let n = call(&name, vec![l.node, r.node], Ty::Bool, span);
            self.hoisted.extend(pre);
            return Ok(if negated { negate(n) } else { n });
        }
        // Mixed with None or dynamic: `==` is answered by the runtime
        // and ordering too.
        Ok(self.compare_boxed(op, left, right, span))
    }

    /// `a < b < c` is `a < b and b < c` with `b` evaluated once: a
    /// middle operand that is not a name or a literal is bound to a
    /// hidden local first, and the whole comparison becomes a block
    /// whose value is the chain.
    fn compare(&mut self, c: &py::ExprCompare, span: Span) -> Result<Val> {
        // `x is None` reads a run-time number's tag, and an ordering or
        // equality its parts.
        let parts = c
            .ops
            .iter()
            .all(|op| !matches!(op, py::CmpOp::In | py::CmpOp::NotIn));
        let operand = |this: &mut Self, e: &py::Expr| {
            if parts {
                this.expr_num(e)
            } else {
                this.expr(e)
            }
        };
        let mut left = operand(self, &c.left)?;
        // What an operand past the second settles holds only where it is
        // reached.
        let mut settled = None;
        // Each comparison with what runs ahead of it: what its right
        // operand hoists, and the binding of one the next comparison reads
        // again. Only the first comparison's runs regardless.
        let mut steps: Vec<ComparisonStep> = Vec::with_capacity(c.ops.len());
        for (i, (op, x)) in c.ops.iter().zip(c.comparators.iter()).enumerate() {
            let outer = (i > 0).then(|| std::mem::take(&mut self.hoisted));
            if i == 1 {
                settled = Some((self.nonnull.clone(), self.nonnull_fields.clone()));
            }
            let mark = self.hoisted.len();
            let step = operand(self, x).and_then(|mut right| {
                self.settle_before(mark, [&mut left.node]);
                let mut bound = Vec::new();
                let read_again = i + 1 < c.ops.len();
                if read_again
                    && !matches!(
                        right.node.node,
                        TypedExpression::Variable(_) | TypedExpression::Literal(_)
                    )
                {
                    // Held behind the left operand, which was read first.
                    if reads_state(&left.node) {
                        self.hold_node(&mut left.node, &mut bound);
                    }
                    right = self.hold(right, &mut bound, span);
                }
                let mark = self.hoisted.len();
                let mut test = self.compare_one(*op, left.clone(), right.clone(), span)?;
                // One that raised decides nothing.
                if c.ops.len() > 1 {
                    let ty = Ty::Bool;
                    test = self.checked(Val { node: test, ty }).node;
                }
                // The comparison's own statements read what was bound.
                if self.hoisted.len() > mark {
                    self.hoisted.splice(mark..mark, bound.drain(..));
                }
                Ok((bound, test, right))
            });
            let hoisted = match outer {
                Some(outer) => std::mem::replace(&mut self.hoisted, outer),
                None => Vec::new(),
            };
            if (step.is_err() || i + 1 == c.ops.len())
                && let Some((vars, fields)) = settled.take()
            {
                self.nonnull = vars;
                self.nonnull_fields = fields;
            }
            let (bound, test, right) = step?;
            left = right;
            steps.push(ComparisonStep {
                hoisted,
                bound,
                test,
            });
        }
        // Right to left: each comparison decides whether the rest runs.
        let mut rest: Option<(Vec<Stmt>, Node)> = None;
        for step in steps.into_iter().rev() {
            let (mut statements, mut bound) = (step.hoisted, step.bound);
            let value = match rest {
                None => step.test,
                Some((pre, value)) if pre.is_empty() => {
                    binary(BinaryOp::And, step.test, value, Ty::Bool, span)
                }
                Some(rest) => {
                    statements.append(&mut bound);
                    self.conditional_value(
                        step.test,
                        rest,
                        (Vec::new(), truth_lit(false, span)),
                        Ty::Bool,
                        span,
                        &mut statements,
                    )
                }
            };
            let value = if bound.is_empty() {
                value
            } else {
                Self::block_value(bound, value, Ty::Bool, span)
            };
            rest = Some((statements, value));
        }
        let (statements, node) = rest.expect("a comparison has at least one operator");
        self.hoisted.extend(statements);
        Ok(Val { node, ty: Ty::Bool })
    }

    /// `a and b` / `a or b`. Between bools it is the IR's short-circuit
    /// operator. Otherwise Python's value semantics: the result is the
    /// operand that decided, so `a` is bound once, tested, and either it
    /// or `b` is the value, both at the join type.
    fn bool_op(&mut self, b: &py::ExprBoolOp, ty: Ty, span: Span) -> Result<Val> {
        let is_and = b.op == py::BoolOp::And;
        // Each operand with what it hoists; a later operand's statements
        // run only if it is reached. The first operand's run regardless.
        let mut vals: Vec<(Vec<Stmt>, Val)> = Vec::with_capacity(b.values.len());
        // An operand runs only after the ones before it chose to go on:
        // what their tests settle holds in it.
        let (vars, fields) = (self.nonnull.clone(), self.nonnull_fields.clone());
        for (i, v) in b.values.iter().enumerate() {
            if i > 0 {
                for place in self.settled_places(&b.values[i - 1], is_and) {
                    self.assume_place(&place);
                }
            }
            let outer = std::mem::take(&mut self.hoisted);
            let val = self.expr(v);
            if val.is_err() {
                self.nonnull = vars.clone();
                self.nonnull_fields = fields.clone();
            }
            let val = val?;
            let mine = std::mem::replace(&mut self.hoisted, outer);
            if i == 0 {
                self.hoisted.extend(mine);
                vals.push((Vec::new(), val));
            } else {
                vals.push((mine, val));
            }
        }
        self.nonnull = vars;
        self.nonnull_fields = fields;
        let needs_statements = vals.iter().any(|(pre, _)| !pre.is_empty());
        if needs_statements {
            // Right to left: each step chooses between its operand and
            // the rest, and the rest's statements go under the choice.
            let mut it = vals.into_iter().rev();
            let (last_pre, last) = it.next().expect("a bool op has operands");
            let mut rest = (last_pre, self.coerce(last, ty));
            for (pre, v) in it {
                let mut statements = pre;
                let coerced = self.coerce(v, ty);
                let bound = self.hold(Val { node: coerced, ty }, &mut statements, span);
                let test = self.truthy(Val {
                    node: bound.node.clone(),
                    ty,
                });
                let own = (Vec::new(), bound.node);
                let (then, otherwise) = if is_and { (rest, own) } else { (own, rest) };
                let picked =
                    self.conditional_value(test, then, otherwise, ty, span, &mut statements);
                rest = (statements, picked);
            }
            let (statements, picked) = rest;
            self.hoisted.extend(statements);
            return Ok(Val { node: picked, ty });
        }
        let vals: Vec<Val> = vals.into_iter().map(|(_, v)| v).collect();
        if ty == Ty::Bool {
            let op = if is_and { BinaryOp::And } else { BinaryOp::Or };
            let mut it = vals.into_iter();
            let mut acc = it.next().expect("a bool op has operands").node;
            for v in it {
                acc = binary(op, acc, v.node, Ty::Bool, span);
            }
            return Ok(Val {
                node: acc,
                ty: Ty::Bool,
            });
        }
        // Right to left, so `a or b or c` nests as `a or (b or c)`.
        let mut it = vals.into_iter().rev();
        let last = it.next().expect("a bool op has operands");
        let mut acc = self.coerce(last, ty);
        for v in it {
            let name = self.temp();
            let first = self.coerce(v, ty);
            let bound = Val {
                node: var(name, ty, span),
                ty,
            };
            let test = self.truthy(Val {
                node: var(name, ty, span),
                ty,
            });
            let (then_branch, else_branch) = if is_and {
                (acc, bound.node)
            } else {
                (bound.node, acc)
            };
            let pick = node(
                TypedExpression::If(TypedIfExpr {
                    condition: Box::new(test),
                    then_branch: Box::new(then_branch),
                    else_branch: Box::new(else_branch),
                }),
                ty,
                span,
            );
            acc = node(
                TypedExpression::Block(TypedBlock {
                    statements: vec![
                        TypedNode::new(
                            TypedStatement::Let(TypedLet {
                                name,
                                ty: ir(ty),
                                mutability: Mutability::Immutable,
                                initializer: Some(Box::new(first)),
                                span,
                            }),
                            Type::Unknown,
                            span,
                        ),
                        TypedNode::new(
                            TypedStatement::Expression(Box::new(pick)),
                            Type::Unknown,
                            span,
                        ),
                    ],
                    span,
                }),
                ty,
                span,
            );
        }
        Ok(Val { node: acc, ty })
    }

    /// Refuses the slice `sub` of an instance in a program read without
    /// slice objects, and has it read again with them. A dynamic value does
    /// not ask for that: nearly every one is a sequence, and the builtins
    /// refuse an instance when it runs.
    fn wants_slices(&self, seq: Ty, sub: &py::ExprSubscript) -> Result<()> {
        let taken = match seq {
            Ty::Class(k) => !crate::records::is_record(k as usize),
            _ => false,
        };
        if taken && self.module.slice_class.is_none() {
            crate::slices::note_wanted();
            return unsupported("slicing an instance", sub);
        }
        Ok(())
    }

    /// `seq[key]` where the key is, or may be, a slice object, or `seq`
    /// an instance handed one.
    fn read_by_slice(
        &mut self,
        seq: Val,
        sub: &py::ExprSubscript,
        ty: Ty,
        span: Span,
    ) -> Result<Val> {
        if let (Ty::Class(_), py::Expr::Slice(s)) = (seq.ty, &*sub.slice) {
            let index = self.expr(&crate::slices::object(s))?;
            return self.read_item(seq, index, ty, span);
        }
        let mut pre = Vec::new();
        let seq = self.hold(seq, &mut pre, span);
        self.hoisted.extend(pre);
        let mut args = vec![self.name_of(&seq, sub.value.range())];
        let name = match &*sub.slice {
            py::Expr::Slice(s) => {
                args.extend(crate::slices::bounds(s));
                crate::slices::CUT
            }
            key => {
                args.push(key.clone());
                crate::slices::GET
            }
        };
        let read = self.expr(&crate::slices::call(name, args, sub.range))?;
        Ok(Val {
            node: self.coerce(read, ty),
            ty,
        })
    }

    /// Whether a store to or deletion of `sub` goes by a slice object:
    /// the key is or may be one, or the receiver is an instance that
    /// takes one through `method`.
    fn changes_by_slice(&self, sub: &py::ExprSubscript, method: &str) -> Result<bool> {
        if crate::slices::is_told(&sub.value) {
            return Ok(false);
        }
        let seq = self.ty_of(&sub.value);
        if matches!(&*sub.slice, py::Expr::Slice(_)) {
            let sliced = self.module.slice_class.is_some();
            let taken = match seq {
                Ty::Class(k) => !crate::records::is_record(k as usize),
                Ty::Object => sliced && self.module.own_has(method),
                _ => false,
            };
            if taken && !sliced {
                crate::slices::note_wanted();
                return unsupported("slicing an instance", sub);
            }
            return Ok(taken);
        }
        Ok(self.typer().by_slice_object(seq, sub).is_some())
    }

    /// `seq[key] = value`, or `del seq[key]` for no value, where
    /// [`Self::changes_by_slice`] holds or the slice has a step.
    fn change_by_slice(
        &mut self,
        sub: &py::ExprSubscript,
        value: Option<py::Expr>,
        span: Span,
        out: &mut Vec<Stmt>,
    ) -> Result<()> {
        let mut args = vec![(*sub.value).clone()];
        let sliced = match &*sub.slice {
            py::Expr::Slice(s) => {
                args.extend(crate::slices::bounds(s));
                true
            }
            key => {
                args.push(key.clone());
                false
            }
        };
        let name = match (sliced, value.is_some()) {
            (true, true) => crate::slices::SET_CUT,
            (true, false) => crate::slices::DEL_CUT,
            (false, true) => crate::slices::SET,
            (false, false) => crate::slices::DEL,
        };
        args.extend(value);
        let done = self.expr(&crate::slices::call(name, args, sub.range))?;
        out.append(&mut self.hoisted);
        out.push(TypedNode::new(
            TypedStatement::Expression(Box::new(done.node)),
            Type::Unknown,
            span,
        ));
        let check = self.pending_check(span);
        out.push(check);
        Ok(())
    }

    /// The bounds of a slice and the mask of those given, None being one
    /// left out.
    fn slice_bounds(&mut self, s: &py::ExprSlice, span: Span) -> Result<[Node; 4]> {
        let mut mask = 0;
        let mut given: Vec<Node> = Vec::new();
        let mut bounds = Vec::with_capacity(3);
        for (i, e) in [&s.lower, &s.upper, &s.step].into_iter().enumerate() {
            let bit = 1 << i;
            let Some(e) = e else {
                bounds.push(int_lit(0, span));
                continue;
            };
            let mark = self.hoisted.len();
            let v = self.expr(e)?;
            self.settle_before(mark, bounds.iter_mut());
            bounds.push(match v.ty {
                Ty::None => {
                    let mut pre = Vec::new();
                    self.hold(v, &mut pre, span);
                    self.hoisted.extend(pre);
                    int_lit(0, span)
                }
                Ty::Int | Ty::Bool => {
                    mask |= bit;
                    self.coerce(v, Ty::Int)
                }
                _ => {
                    let v = Val {
                        node: self.coerce(v, Ty::Object),
                        ty: Ty::Object,
                    };
                    let mut pre = Vec::new();
                    let v = self.hold(v, &mut pre, span);
                    self.hoisted.extend(pre);
                    given.push(call(
                        "zb_slice_given",
                        vec![v.node.clone(), int_lit(bit, span)],
                        Ty::Int,
                        span,
                    ));
                    call("zb_slice_bound_any", vec![v.node], Ty::Int, span)
                }
            });
        }
        let mask = given.into_iter().fold(int_lit(mask, span), |mask, bit| {
            binary(BinaryOp::Add, mask, bit, Ty::Int, span)
        });
        let [start, stop, step] = <[Node; 3]>::try_from(bounds).expect("three bounds");
        Ok([start, stop, step, mask])
    }

    /// `seq[i]` and `seq[a:b:c]`.
    fn subscript(&mut self, sub: &py::ExprSubscript, ty: Ty, span: Span) -> Result<Val> {
        // `globals()[name]`: the module variable the string names.
        if let py::Expr::Call(c) = &*sub.value
            && matches!(&*c.func, py::Expr::Name(n) if n.id.as_str() == "globals" && !self.is_variable("globals"))
            && c.arguments.args.is_empty()
        {
            return self.globals_lookup(&sub.slice, span);
        }
        let seq = self.expr_list_read(&sub.value, "'NoneType' object is not subscriptable")?;
        if self.typer().by_slice_object(seq.ty, sub).is_some() {
            return self.read_by_slice(seq, sub, ty, span);
        }
        if let py::Expr::Slice(sl) = &*sub.slice {
            self.wants_slices(seq.ty, sub)?;
            let [start, stop, step, mask] = self.slice_bounds(sl, span)?;
            let node = match seq.ty {
                // The slice holds what the list does, which may be less
                // settled than the inferred kind: a set's items come boxed.
                Ty::List(e) if ty != seq.ty => {
                    let sliced = Val {
                        node: call(
                            &list_fn("slice", e),
                            vec![seq.node, start, stop, step, mask],
                            seq.ty,
                            span,
                        ),
                        ty: seq.ty,
                    };
                    if !matches!(ty, Ty::List(_)) {
                        return Ok(sliced);
                    }
                    self.coerce(sliced, ty)
                }
                Ty::List(e) | Ty::TupleOf(e) => call(
                    &list_fn("slice", e),
                    vec![seq.node, start, stop, step, mask],
                    ty,
                    span,
                ),
                // Literal bounds cut a shape out of a shape; any other
                // slice is a tuple of a length only the runtime knows.
                Ty::Tuple(k) => {
                    let shape = types::tuple_shape(k);
                    if let Some(picked) = types::tuple_slice(shape.len(), sl)
                        && ty == types::tuple_of(picked.iter().map(|&i| shape[i]).collect())
                    {
                        let (fields, pre) = self.tuple_fields(seq, span, Hold::Ahead);
                        let items = picked
                            .iter()
                            .map(|&i| Val {
                                node: fields[i].node.clone(),
                                ty: fields[i].ty,
                            })
                            .collect();
                        let value = self.tuple_of_items(items, ty, span);
                        return Ok(Val {
                            node: if pre.is_empty() {
                                value
                            } else {
                                Self::block_value(pre, value, ty, span)
                            },
                            ty,
                        });
                    }
                    let items = self.coerce(seq, Ty::List(Elem::Object));
                    let sliced = call(
                        "zb_list_slice_any",
                        vec![items, start, stop, step, mask],
                        Ty::List(Elem::Object),
                        span,
                    );
                    call("zb_box_tuple", vec![sliced], Ty::Object, span)
                }
                Ty::Str => call(
                    "zb_str_slice",
                    vec![seq.node, start, stop, step, mask],
                    Ty::Str,
                    span,
                ),
                Ty::Bytes => call(
                    "zb_bytes_slice",
                    vec![seq.node, start, stop, step, mask],
                    Ty::Bytes,
                    span,
                ),
                _ => {
                    let o = self.coerce(seq, Ty::Object);
                    call(
                        "zb_any_getslice",
                        vec![o, start, stop, step, mask],
                        Ty::Object,
                        span,
                    )
                }
            };
            return Ok(Val { node, ty });
        }
        match seq.ty {
            // A literal index into a shape is that field, read as the
            // shape stores it.
            Ty::Tuple(k)
                if let Some(i) = types::constant_index(&sub.slice, types::tuple_shape(k).len()) =>
            {
                let field = types::tuple_shape(k)[i].settled();
                let stored = tuple_field_storage(field);
                let read = Val {
                    node: slot(seq.node, i, stored, span),
                    ty: stored,
                };
                Ok(Val {
                    node: self.trusted(read, field),
                    ty: field,
                })
            }
            _ => {
                let index = self.index_val(seq.ty, &sub.slice)?;
                self.read_item(seq, index, ty, span)
            }
        }
    }

    /// `[e for x in it if c]`, `{e for ...}`, `{k: v for ...}`: a fresh
    /// collection, a loop adding to it, the collection as the value.
    fn comprehension(
        &mut self,
        generators: &[py::Comprehension],
        produce: Produce<'_>,
        span: Span,
    ) -> Result<Val> {
        let ty = match produce {
            Produce::List(elem, _) => Ty::List(elem),
            Produce::Set(ty, _) | Produce::Dict(ty, ..) => ty,
            Produce::Yield(_) => Ty::None,
            Produce::Found(..) => Ty::Bool,
        };
        let out = self.temp();
        // Loop variables are the comprehension's own; they shadow the
        // function's for the body and are forgotten after.
        let saved_vars = self.locals.vars.clone();
        let saved_symbols = self.comp_symbols.clone();
        let mut target_names = BTreeSet::new();
        for g in generators {
            let mut names = HashMap::default();
            bind_names(&mut names, &g.target, Ty::Object);
            target_names.extend(names.into_keys());
        }
        // A target a nested function reads is shared with it through one
        // cell for the whole comprehension, as Python shares it.
        let saved_cells = self.cells.clone();
        let read = match produce {
            Produce::List(_, e) | Produce::Set(_, e) | Produce::Yield(e) | Produce::Found(_, e) => {
                vec![e]
            }
            Produce::Dict(_, k, v) => vec![k, v],
        };
        let inner_parts = generators
            .iter()
            .flat_map(|g| std::iter::once(&g.iter).chain(&g.ifs))
            .chain(read);
        let shared = crate::scope::read_later(inner_parts, &target_names);
        let mut cells = Vec::new();
        for name in target_names {
            let symbol = self.temp();
            self.comp_symbols.insert(name.clone(), symbol);
            if shared.contains(&name) {
                let cell = self.temp();
                let none = Val {
                    node: node(TypedExpression::Literal(TypedLiteral::Null), Ty::None, span),
                    ty: Ty::None,
                };
                let made = self.list_of(vec![none], Elem::Object, span);
                cells.push(TypedNode::new(
                    TypedStatement::Let(TypedLet {
                        name: cell,
                        ty: ir(Ty::List(Elem::Object)),
                        mutability: Mutability::Mutable,
                        initializer: Some(Box::new(made)),
                        span,
                    }),
                    Type::Unknown,
                    span,
                ));
                self.cells.insert(name, cell);
            } else {
                self.cells.remove(&name);
            }
        }
        let mut statements = if matches!(produce, Produce::Yield(_)) {
            Vec::new()
        } else {
            vec![TypedNode::new(
                TypedStatement::Let(TypedLet {
                    name: out,
                    ty: ir(ty),
                    mutability: Mutability::Immutable,
                    initializer: Some(Box::new(self.list_of(Vec::new(), Elem::Object, span))),
                    span,
                }),
                Type::Unknown,
                span,
            )]
        };
        let initializer = match produce {
            Produce::List(elem, _) => Some(self.list_of(Vec::new(), elem, span)),
            Produce::Set(..) | Produce::Dict(..) => Some(self.new_table(ty, span)),
            Produce::Found(..) => Some(truth_lit(false, span)),
            Produce::Yield(_) => None,
        };
        if let Some(initializer) = initializer {
            statements[0] = TypedNode::new(
                TypedStatement::Let(TypedLet {
                    name: out,
                    ty: ir(ty),
                    mutability: match produce {
                        Produce::Found(..) => Mutability::Mutable,
                        _ => Mutability::Immutable,
                    },
                    initializer: Some(Box::new(initializer)),
                    span,
                }),
                Type::Unknown,
                span,
            );
        }
        // Build innermost first: the add, wrapped in each `if`, wrapped
        // in each `for`, from the last generator outwards.
        for g in generators {
            let item_ty = self.typer().item_ty(&g.iter).settled();
            bind_names(&mut self.locals.vars, &g.target, item_ty);
        }
        // What the element and the conditions hoist belongs inside the
        // loop, where they are evaluated.
        let outer_hoisted = std::mem::take(&mut self.hoisted);
        let raised_before = self.raised;
        self.raised = false;
        let add = match produce {
            Produce::List(elem, elt) => {
                let value = self.expr_as_elem(elt, elem)?;
                method_call(var(out, ty, span), "push", vec![value], Ty::None, span)
            }
            Produce::Set(_, elt) => {
                let value = self.expr(elt)?;
                self.set_add(
                    Val {
                        node: var(out, ty, span),
                        ty,
                    },
                    value,
                    span,
                )
            }
            Produce::Dict(_, key, value) => {
                let k = self.expr(key)?;
                let v = self.expr(value)?;
                let (sk, sv) = tables::dict_stored(ty);
                let k = self.table_in(k, sk);
                let v = self.table_in(v, sv);
                call(
                    &tables::dict_fn("set", ty),
                    vec![var(out, ty, span), k, v],
                    Ty::None,
                    span,
                )
            }
            Produce::Yield(elt) => match crate::lazy::resumed(elt) {
                Some(elt) => {
                    self.escapes.push(Escape::Break);
                    let value = self.expr_as(elt, Ty::Object);
                    self.escapes.pop();
                    value?
                }
                None => self.expr_as(elt, Ty::Object)?,
            },
            Produce::Found(sought, elt) => {
                let test = self.expr_num(elt)?;
                let test = self.truthy(test);
                if sought {
                    test
                } else {
                    node(
                        TypedExpression::Unary(TypedUnary {
                            op: UnaryOp::Not,
                            operand: Box::new(test),
                        }),
                        Ty::Bool,
                        span,
                    )
                }
            }
        };
        let mut inner: Vec<Stmt> = std::mem::take(&mut self.hoisted);
        let add = match produce {
            Produce::Yield(elt)
                if crate::lazy::resumed(elt).is_some_and(|e| !e.is_tuple_expr()) =>
            {
                let (pass, value) = self.attempt(inner, add, Ty::Object, span);
                inner = pass;
                value
            }
            _ => add,
        };
        inner.push(TypedNode::new(
            match produce {
                Produce::Yield(_) => TypedStatement::Yield(Box::new(add)),
                Produce::Found(..) => TypedStatement::If(TypedIf {
                    condition: Box::new(add),
                    then_block: TypedBlock {
                        statements: vec![
                            expression_stmt(
                                binary(
                                    BinaryOp::Assign,
                                    var(out, Ty::Bool, span),
                                    truth_lit(true, span),
                                    Ty::None,
                                    span,
                                ),
                                span,
                            ),
                            TypedNode::new(TypedStatement::Break(None), Type::Unknown, span),
                        ],
                        span,
                    },
                    else_block: None,
                    span,
                }),
                _ => TypedStatement::Expression(Box::new(add)),
            },
            Type::Unknown,
            span,
        ));
        for (depth, g) in generators.iter().enumerate().rev() {
            for cond in g.ifs.iter().rev() {
                let resumed = crate::lazy::resumed(cond);
                if resumed.is_some() {
                    self.escapes.push(Escape::Break);
                }
                let test = self.expr_num(resumed.unwrap_or(cond));
                let condition = test.map(|test| self.truthy(test));
                if resumed.is_some() {
                    self.escapes.pop();
                }
                let mut condition = condition?;
                let mut with_test = std::mem::take(&mut self.hoisted);
                let mut otherwise = None;
                if resumed.is_some() {
                    (with_test, condition) = self.attempt(with_test, condition, Ty::Bool, span);
                    // The step that raised gives its turn.
                    let nothing = self.zero_of(Ty::Object, span);
                    otherwise = Some(TypedBlock {
                        statements: vec![TypedNode::new(
                            TypedStatement::If(TypedIf {
                                condition: Box::new(self.pending(span)),
                                then_block: TypedBlock {
                                    statements: vec![TypedNode::new(
                                        TypedStatement::Yield(Box::new(nothing)),
                                        Type::Unknown,
                                        span,
                                    )],
                                    span,
                                },
                                else_block: None,
                                span,
                            }),
                            Type::Unknown,
                            span,
                        )],
                        span,
                    });
                }
                with_test.push(TypedNode::new(
                    TypedStatement::If(TypedIf {
                        condition: Box::new(condition),
                        then_block: TypedBlock {
                            statements: inner,
                            span,
                        },
                        else_block: otherwise,
                        span,
                    }),
                    Type::Unknown,
                    span,
                ));
                inner = with_test;
            }
            let mut names = HashMap::default();
            bind_names(&mut names, &g.target, Ty::Object);
            let mut names: Vec<String> = names.into_keys().filter(|n| shared.contains(n)).collect();
            names.sort();
            let mut stores = Vec::new();
            for name in names {
                let ty = self.var_ty(&name);
                self.in_env += 1;
                let boxed = self.coerce(
                    Val {
                        node: var(self.local_symbol(&name), ty, span),
                        ty,
                    },
                    Ty::Object,
                );
                self.in_env -= 1;
                stores.append(&mut self.hoisted);
                let cell = var(self.cells[&name], Ty::List(Elem::Object), span);
                stores.push(TypedNode::new(
                    TypedStatement::Expression(Box::new(binary(
                        BinaryOp::Assign,
                        slot(cell, 0, Ty::Object, span),
                        boxed,
                        Ty::None,
                        span,
                    ))),
                    Type::Unknown,
                    span,
                ));
            }
            if !stores.is_empty() {
                stores.append(&mut inner);
                inner = stores;
            }
            let for_stmt = py::StmtFor {
                node_index: Default::default(),
                range: g.range,
                is_async: g.is_async,
                target: Box::new(g.target.clone()),
                iter: Box::new(g.iter.clone()),
                body: Default::default(),
                orelse: Default::default(),
            };
            self.resuming = matches!(produce, Produce::Yield(elt)
                if crate::lazy::resumed(elt).is_some()
                    || g.ifs.iter().any(|c| crate::lazy::resumed(c).is_some()));
            let for_stmt = self.for_with_body(&for_stmt, inner, span);
            self.resuming = false;
            inner = vec![TypedNode::new(for_stmt?, Type::Unknown, span)];
            // What ended an inner loop ends the one around it.
            if matches!(produce, Produce::Found(..)) && depth > 0 {
                inner.push(TypedNode::new(
                    TypedStatement::If(TypedIf {
                        condition: Box::new(var(out, Ty::Bool, span)),
                        then_block: TypedBlock {
                            statements: vec![TypedNode::new(
                                TypedStatement::Break(None),
                                Type::Unknown,
                                span,
                            )],
                            span,
                        },
                        else_block: None,
                        span,
                    }),
                    Type::Unknown,
                    span,
                ));
            }
        }
        self.locals.vars = saved_vars;
        self.comp_symbols = saved_symbols;
        self.cells = saved_cells;
        statements.extend(cells);
        statements.extend(inner);
        // A check inside the loop left the loop; where leaving is a
        // break, the value must not be used before the check is made
        // again outside it.
        if self.raised
            && !matches!(produce, Produce::Yield(_))
            && self.escapes.last() == Some(&Escape::Break)
        {
            let check = self.pending_check(span);
            statements.push(check);
        }
        self.raised |= raised_before;
        self.hoisted = outer_hoisted;
        self.hoisted.extend(statements);
        Ok(Val {
            node: var(out, ty, span),
            ty,
        })
    }

    /// `value`, made by `pre`, in a loop of one pass that an exception
    /// leaves: what runs it, and the value, which is nothing when one is
    /// pending.
    fn attempt(
        &mut self,
        mut pre: Vec<Stmt>,
        value: Node,
        ty: Ty,
        span: Span,
    ) -> (Vec<Stmt>, Node) {
        let out = self.temp();
        let made = TypedNode::new(
            TypedStatement::Let(TypedLet {
                name: out,
                ty: ir(ty),
                mutability: Mutability::Mutable,
                initializer: Some(Box::new(self.zero_of(ty, span))),
                span,
            }),
            Type::Unknown,
            span,
        );
        pre.push(expression_stmt(
            binary(BinaryOp::Assign, var(out, ty, span), value, Ty::None, span),
            span,
        ));
        pre.push(TypedNode::new(
            TypedStatement::Break(None),
            Type::Unknown,
            span,
        ));
        (vec![made, one_pass(pre, span)], var(out, ty, span))
    }

    /// A method call on a value whose type is known.
    fn method(
        &mut self,
        receiver: Val,
        name: &str,
        args: &[py::Expr],
        ty: Ty,
        span: Span,
    ) -> Result<Val> {
        let expect = |n: usize, this: &Self| -> Result<()> {
            let _ = this;
            if args.len() == n {
                Ok(())
            } else {
                Err(Error::unsupported_span(
                    format!("{name}() with {} argument(s)", args.len()),
                    span,
                ))
            }
        };
        match receiver.ty {
            Ty::Gen(k) if name == "__next__" && args.is_empty() => {
                Ok(self.next_of(receiver.node, k, None, span))
            }
            Ty::List(e @ Elem::Array(c)) if !matches!(name, "append" | "pop" | "insert") => {
                let list = receiver.node;
                let node = match name {
                    // The storage as it lies in memory; the host reads
                    // it through the header, at the element width.
                    "tobytes" => {
                        expect(0, self)?;
                        let bytes = Ty::List(Elem::Array(types::Code::UB));
                        let storage = cast(list, bytes, span);
                        return Ok(Val {
                            node: call(
                                "zb_bytes_of_storage",
                                vec![storage, int_lit(c.itemsize(), span)],
                                Ty::Bytes,
                                span,
                            ),
                            ty: Ty::Bytes,
                        });
                    }
                    // A number the storage cannot hold is in no array.
                    "count" => {
                        expect(1, self)?;
                        let v = self.expr(&args[0])?;
                        self.array_search(v, list, e, c, "count", span)?
                    }
                    "index" | "remove" => {
                        expect(1, self)?;
                        let v = self.expr(&args[0])?;
                        let at = self.array_search(v, list.clone(), e, c, "index_or_neg", span)?;
                        let mut pre = Vec::new();
                        let held = self.hold(
                            Val {
                                node: at,
                                ty: Ty::Int,
                            },
                            &mut pre,
                            span,
                        );
                        let mut raise = Vec::new();
                        self.raise_named(
                            "ValueError",
                            str_lit(&format!("array.{name}(x): x not in array"), span),
                            span,
                            &mut raise,
                        );
                        pre.push(TypedNode::new(
                            TypedStatement::If(TypedIf {
                                condition: Box::new(binary(
                                    BinaryOp::Lt,
                                    held.node.clone(),
                                    int_lit(0, span),
                                    Ty::Bool,
                                    span,
                                )),
                                then_block: TypedBlock {
                                    statements: raise,
                                    span,
                                },
                                else_block: None,
                                span,
                            }),
                            Type::Unknown,
                            span,
                        ));
                        self.hoisted.extend(pre);
                        if name == "index" {
                            held.node
                        } else {
                            method_call(list, "remove_at", vec![held.node], e.ty(), span)
                        }
                    }
                    // From an array of the typecode, or from anything
                    // else whose items become elements; an array of
                    // another typecode is refused as CPython refuses it.
                    "extend" | "fromlist" => {
                        expect(1, self)?;
                        let other = self.expr(&args[0])?;
                        match other.ty {
                            Ty::List(f) if f.code().is_some() && f != e => self.raised_value(
                                vec![list, other.node],
                                "TypeError",
                                "can only extend with array of same kind",
                                Ty::None,
                                span,
                            ),
                            Ty::List(_) | Ty::Tuple(_) | Ty::Object if name == "extend" => {
                                let items = self.coerce(other, receiver.ty);
                                call(&list_fn("extend", e), vec![list, items], Ty::None, span)
                            }
                            Ty::List(_) => {
                                let items = self.coerce(other, receiver.ty);
                                call(&list_fn("extend", e), vec![list, items], Ty::None, span)
                            }
                            _ if name == "fromlist" => self.raised_value(
                                vec![list, other.node],
                                "TypeError",
                                "arg must be list",
                                Ty::None,
                                span,
                            ),
                            _ => {
                                let items = Val {
                                    node: self.iterable(other, span),
                                    ty: Ty::List(Elem::Object),
                                };
                                let items = self.coerce(items, receiver.ty);
                                call(&list_fn("extend", e), vec![list, items], Ty::None, span)
                            }
                        }
                    }
                    "reverse" => {
                        expect(0, self)?;
                        call(&list_fn(name, e), vec![list], ty, span)
                    }
                    "tolist" => {
                        expect(0, self)?;
                        self.coerce(
                            Val {
                                node: list,
                                ty: receiver.ty,
                            },
                            ty,
                        )
                    }
                    "frombytes" | "tofile" | "fromfile" | "tounicode" | "fromunicode"
                    | "buffer_info" | "byteswap" => {
                        return Err(Error::unsupported_span(format!("array.{name}"), span));
                    }
                    _ => {
                        return Err(Error::unsupported_span(
                            format!("array.{name}, which an array does not have"),
                            span,
                        ));
                    }
                };
                Ok(Val { node, ty })
            }
            Ty::List(e) => {
                let list = receiver.node;
                let node = match name {
                    "append" => {
                        expect(1, self)?;
                        let v = self.expr_as_elem(&args[0], e)?;
                        method_call(list, "push", vec![v], Ty::None, span)
                    }
                    "pop" => {
                        let i = if args.is_empty() {
                            int_lit(-1, span)
                        } else {
                            self.expr_as(&args[0], Ty::Int)?
                        };
                        elem_call("pop", e, vec![list, i], span)
                    }
                    "insert" => {
                        expect(2, self)?;
                        let i = self.expr_as(&args[0], Ty::Int)?;
                        let v = self.expr_as_elem(&args[1], e)?;
                        call(&list_fn("insert", e), vec![list, i, v], Ty::None, span)
                    }
                    // Instances of a class that defines `__eq__` are found
                    // by it, as boxes are.
                    "index" | "count" if self.calls_eq(e) => {
                        expect(1, self)?;
                        let item = self.expr_as(&args[0], Ty::Object)?;
                        let boxed = self.coerce(
                            Val {
                                node: list,
                                ty: Ty::List(e),
                            },
                            Ty::List(Elem::Object),
                        );
                        call(&list_fn(name, Elem::Object), vec![boxed, item], ty, span)
                    }
                    "remove" if self.calls_eq(e) => {
                        expect(1, self)?;
                        let item = self.expr_as(&args[0], Ty::Object)?;
                        let mut pre = Vec::new();
                        let held = self.hold(
                            Val {
                                node: list,
                                ty: Ty::List(e),
                            },
                            &mut pre,
                            span,
                        );
                        let boxed = self.coerce(held.clone(), Ty::List(Elem::Object));
                        let at = call(
                            &list_fn("index", Elem::Object),
                            vec![boxed, item],
                            Ty::Int,
                            span,
                        );
                        pre.push(TypedNode::new(
                            TypedStatement::Expression(Box::new(elem_call(
                                "pop",
                                e,
                                vec![held.node, at],
                                span,
                            ))),
                            Type::Unknown,
                            span,
                        ));
                        let none =
                            node(TypedExpression::Literal(TypedLiteral::Null), Ty::None, span);
                        return Ok(Val {
                            node: self.value_after_calls(pre, none, Ty::None, span),
                            ty: Ty::None,
                        });
                    }
                    "remove" | "index" | "count" => {
                        expect(1, self)?;
                        let v = self.expr(&args[0])?;
                        let (name, v) = self.searched(name, v, e);
                        call(&list_fn(&name, e), vec![list, v], ty, span)
                    }
                    // An array extends from a list as a list does.
                    "extend" | "fromlist" => {
                        expect(1, self)?;
                        let other = self.expr(&args[0])?;
                        let other = match other.ty {
                            Ty::List(_) => other,
                            // What is read once the iterable is.
                            _ => {
                                let node = self.iterable(other, span);
                                self.checked(Val {
                                    node,
                                    ty: Ty::List(Elem::Object),
                                })
                            }
                        };
                        let other = self.coerce(other, Ty::List(e));
                        call(&list_fn("extend", e), vec![list, other], Ty::None, span)
                    }
                    "sort" | "reverse" | "copy" => {
                        expect(0, self)?;
                        call(&list_fn(name, e), vec![list], ty, span)
                    }
                    "tolist" => {
                        expect(0, self)?;
                        call(&list_fn("copy", e), vec![list], ty, span)
                    }
                    "clear" => {
                        expect(0, self)?;
                        method_call(list, "clear", vec![], Ty::None, span)
                    }
                    _ => {
                        return unsupported(
                            format!("list.{name}"),
                            &args.first().map(|a| a.range()).unwrap_or(
                                ruff_text_size::TextRange::empty(ruff_text_size::TextSize::from(
                                    span.start as u32,
                                )),
                            ),
                        );
                    }
                };
                Ok(Val { node, ty })
            }
            // What comes out is read as the shape says.
            Ty::Dict(_) => {
                let dict_ty = receiver.ty;
                let none = || Val {
                    node: node(TypedExpression::Literal(TypedLiteral::Null), Ty::None, span),
                    ty: Ty::None,
                };
                match (name, args.len()) {
                    ("get", 1 | 2) => {
                        let k = self.expr(&args[0])?;
                        let default = match args.get(1) {
                            Some(a) => self.expr(a)?,
                            None => none(),
                        };
                        return Ok(self.dict_get_default(receiver, k, default, ty, span));
                    }
                    ("setdefault", 1 | 2) => {
                        let k = self.expr(&args[0])?;
                        let v = match args.get(1) {
                            Some(a) => self.expr(a)?,
                            None => none(),
                        };
                        return Ok(self.dict_setdefault(receiver, k, v, ty, span));
                    }
                    ("pop", 1 | 2) => {
                        let k = self.expr(&args[0])?;
                        let default = match args.get(1) {
                            Some(a) => Some(self.expr(a)?),
                            None => None,
                        };
                        return Ok(self.dict_pop(receiver, k, default, ty, span));
                    }
                    _ => {}
                }
                let d = receiver.node;
                let value = match (name, args.len()) {
                    ("keys", 0) => self.table_items(
                        Val {
                            node: d,
                            ty: dict_ty,
                        },
                        span,
                    ),
                    ("values", 0) => self.dict_values(
                        Val {
                            node: d,
                            ty: dict_ty,
                        },
                        span,
                    ),
                    ("items", 0) => Val {
                        node: call(
                            &tables::dict_fn("items", dict_ty),
                            vec![d],
                            Ty::List(Elem::Object),
                            span,
                        ),
                        ty: Ty::List(Elem::Object),
                    },
                    ("copy", 0) => Val {
                        node: call(&tables::dict_fn("copy", dict_ty), vec![d], dict_ty, span),
                        ty: dict_ty,
                    },
                    ("clear", 0) => Val {
                        node: call(&tables::dict_fn("clear", dict_ty), vec![d], Ty::None, span),
                        ty: Ty::None,
                    },
                    ("popitem", 0) => Val {
                        node: call(
                            &tables::dict_fn("popitem", dict_ty),
                            vec![d],
                            Ty::Object,
                            span,
                        ),
                        ty: Ty::Object,
                    },
                    ("update", 1) => {
                        let given = self.expr(&args[0])?;
                        let other = match given.ty {
                            Ty::Dict(_) => self.coerce(given, dict_ty),
                            Ty::Object => {
                                let library = types::dynamic_dict();
                                let made = Val {
                                    node: call("zb_dict_from_any", vec![given.node], library, span),
                                    ty: library,
                                };
                                let made = self.checked(made);
                                self.convert_table(made, dict_ty, span)
                            }
                            // Anything else is a sequence of pairs.
                            _ => {
                                let items = self.iterable(given, span);
                                let library = types::dynamic_dict();
                                let pairs = Val {
                                    node: call("zb_dict_from_tuples", vec![items], library, span),
                                    ty: library,
                                };
                                let pairs = self.checked(pairs);
                                self.convert_table(pairs, dict_ty, span)
                            }
                        };
                        Val {
                            node: call(
                                &tables::dict_fn("update", dict_ty),
                                vec![d, other],
                                Ty::None,
                                span,
                            ),
                            ty: Ty::None,
                        }
                    }
                    _ => {
                        return Err(crate::diagnostics::unsupported_method(
                            "dict",
                            name,
                            args.len(),
                            span,
                        ));
                    }
                };
                Ok(Val {
                    node: self.read_as(value, ty, span),
                    ty,
                })
            }
            Ty::Set(_) => {
                let set_ty = receiver.ty;
                let mutators = [
                    "add",
                    "remove",
                    "discard",
                    "clear",
                    "pop",
                    "update",
                    "intersection_update",
                    "difference_update",
                    "symmetric_difference_update",
                ];
                // A frozenset has none of the methods that change a set.
                if tables::frozen(set_ty) && mutators.contains(&name) {
                    let mut operands = vec![receiver.node];
                    for a in args {
                        operands.push(self.expr(a)?.node);
                    }
                    let message = format!("'frozenset' object has no attribute '{name}'");
                    return Ok(Val {
                        node: self.raised_value(operands, "AttributeError", &message, ty, span),
                        ty,
                    });
                }
                let st = receiver;
                let elem_arg = |this: &mut Self, a: &py::Expr| -> Result<Val> { this.expr(a) };
                let node = match (name, args.len()) {
                    ("add", 1) => {
                        let v = elem_arg(self, &args[0])?;
                        self.set_add(st, v, span)
                    }
                    ("remove" | "discard", 1) => {
                        let v = elem_arg(self, &args[0])?;
                        self.set_discard(st, v, name == "remove", span)
                    }
                    ("clear", 0) => call(
                        &tables::set_fn("clear", set_ty),
                        vec![st.node],
                        Ty::None,
                        span,
                    ),
                    ("copy", 0) => {
                        call(&tables::set_fn("copy", set_ty), vec![st.node], set_ty, span)
                    }
                    ("pop", 0) => {
                        let stored = tables::set_stored(set_ty);
                        let popped = call(
                            &tables::set_fn("pop", set_ty),
                            vec![st.node],
                            tables::slot_ty(stored),
                            span,
                        );
                        self.table_out(popped, stored, ty, span)
                    }
                    ("update", _) => {
                        let outer = std::mem::take(&mut self.hoisted);
                        let mut pre = Vec::new();
                        let held = self.hold(st, &mut pre, span);
                        for a in args {
                            let other = self.expr(a)?;
                            pre.append(&mut self.hoisted);
                            let other = self.as_set_of(other, set_ty, span);
                            pre.append(&mut self.hoisted);
                            pre.push(TypedNode::new(
                                TypedStatement::Expression(Box::new(call(
                                    &tables::set_fn("update", set_ty),
                                    vec![held.node.clone(), other],
                                    Ty::None,
                                    span,
                                ))),
                                Type::Unknown,
                                span,
                            ));
                        }
                        self.hoisted = outer;
                        let none =
                            node(TypedExpression::Literal(TypedLiteral::Null), Ty::None, span);
                        Self::block_value(pre, none, Ty::None, span)
                    }
                    // The in-place forms: the result of the operation
                    // replaces the contents, so every holder sees it.
                    (
                        "intersection_update" | "difference_update" | "symmetric_difference_update",
                        1..,
                    ) => {
                        let op = match name {
                            "intersection_update" => "and",
                            "difference_update" => "sub",
                            _ => "xor",
                        };
                        let outer = std::mem::take(&mut self.hoisted);
                        let mut pre = Vec::new();
                        let held = self.hold(st, &mut pre, span);
                        for a in args {
                            let other = self.expr(a)?;
                            pre.append(&mut self.hoisted);
                            let other = Val {
                                node: self.as_set_of(other, set_ty, span),
                                ty: set_ty,
                            };
                            pre.append(&mut self.hoisted);
                            let fresh = self.set_arith(op, held.clone(), other, set_ty, span);
                            pre.append(&mut self.hoisted);
                            let fresh = self.hold(
                                Val {
                                    node: fresh,
                                    ty: set_ty,
                                },
                                &mut pre,
                                span,
                            );
                            for (f, operand) in [("clear", None), ("update", Some(fresh.node))] {
                                let mut operands = vec![held.node.clone()];
                                operands.extend(operand);
                                pre.push(TypedNode::new(
                                    TypedStatement::Expression(Box::new(call(
                                        &tables::set_fn(f, set_ty),
                                        operands,
                                        Ty::None,
                                        span,
                                    ))),
                                    Type::Unknown,
                                    span,
                                ));
                            }
                        }
                        self.hoisted = outer;
                        let none =
                            node(TypedExpression::Literal(TypedLiteral::Null), Ty::None, span);
                        Self::block_value(pre, none, Ty::None, span)
                    }
                    ("union" | "intersection" | "difference" | "symmetric_difference", 1) => {
                        let result = match ty {
                            Ty::Set(_) => ty.settled(),
                            _ => set_ty,
                        };
                        let other = self.expr(&args[0])?;
                        let other = Val {
                            node: self.as_set_of(other, result, span),
                            ty: result,
                        };
                        let op = match name {
                            "union" => "or",
                            "intersection" => "and",
                            "difference" => "sub",
                            _ => "xor",
                        };
                        let node = self.set_arith(op, st, other, result, span);
                        return Ok(Val {
                            node: self.coerce(Val { node, ty: result }, ty),
                            ty,
                        });
                    }
                    ("issubset" | "issuperset" | "isdisjoint", 1) => {
                        let other = self.expr(&args[0])?;
                        let other = Val {
                            node: self.as_set_of(other, set_ty, span),
                            ty: set_ty,
                        };
                        let (a, b) = if name == "issuperset" {
                            (other.node, st.node)
                        } else {
                            (st.node, other.node)
                        };
                        let f = if name == "isdisjoint" {
                            "isdisjoint"
                        } else {
                            "issubset"
                        };
                        call(&tables::set_fn(f, set_ty), vec![a, b], Ty::Bool, span)
                    }
                    _ => {
                        return Err(crate::diagnostics::unsupported_method(
                            "set",
                            name,
                            args.len(),
                            span,
                        ));
                    }
                };
                Ok(Val { node, ty })
            }
            Ty::Str => {
                // A tuple held in a variable is the display of its
                // elements.
                if matches!(name, "startswith" | "endswith")
                    && let [py::Expr::Name(n)] = args
                    && let Ty::Tuple(k) = self.ty_of(&args[0])
                {
                    let range = n.range;
                    let elts = (0..types::tuple_shape(k).len())
                        .map(|i| {
                            py::Expr::Subscript(py::ExprSubscript {
                                node_index: Default::default(),
                                range,
                                value: Box::new(args[0].clone()),
                                slice: Box::new(py::Expr::NumberLiteral(py::ExprNumberLiteral {
                                    node_index: Default::default(),
                                    range,
                                    value: py::Number::Int(py::Int::from(i as u64)),
                                })),
                                ctx: py::ExprContext::Load,
                            })
                        })
                        .collect();
                    let display = py::Expr::Tuple(py::ExprTuple {
                        elts,
                        ctx: py::ExprContext::Load,
                        parenthesized: true,
                        range,
                        node_index: Default::default(),
                    });
                    return self.method(receiver, name, &[display], ty, span);
                }
                // A tuple of affixes: any one of them is the answer, each
                // evaluated before the test as a call's arguments are.
                if matches!(name, "startswith" | "endswith")
                    && let [py::Expr::Tuple(t)] = args
                    && !t.elts.is_empty()
                {
                    let mut pre = Vec::new();
                    let held = self.hold(receiver, &mut pre, span);
                    let mut affixes = Vec::new();
                    for e in &t.elts {
                        let v = self.expr(e)?;
                        let a = self.coerce(v, Ty::Str);
                        let a = self.hold(
                            Val {
                                node: a,
                                ty: Ty::Str,
                            },
                            &mut pre,
                            span,
                        );
                        affixes.push(a.node);
                    }
                    let mut any: Option<Node> = None;
                    for a in affixes {
                        let test = call(
                            &format!("zb_str_{name}"),
                            vec![held.node.clone(), a],
                            Ty::Bool,
                            span,
                        );
                        any = Some(match any {
                            Some(prev) => binary(BinaryOp::Or, prev, test, Ty::Bool, span),
                            None => test,
                        });
                    }
                    let node = Self::block_value(pre, any.expect("one"), Ty::Bool, span);
                    return Ok(Val { node, ty });
                }
                let s = receiver.node;
                let mut lowered = Vec::with_capacity(args.len());
                for a in args {
                    lowered.push(self.consumed(a, span)?);
                }
                let node = match (name, lowered.len()) {
                    (
                        "upper" | "lower" | "strip" | "lstrip" | "rstrip" | "capitalize" | "title",
                        0,
                    ) => call(&format!("zb_str_{name}"), vec![s], Ty::Str, span),
                    ("startswith" | "endswith", 1) => {
                        let a = self.coerce(lowered.pop().unwrap(), Ty::Str);
                        call(&format!("zb_str_{name}"), vec![s, a], Ty::Bool, span)
                    }
                    ("strip" | "lstrip" | "rstrip", 1) => {
                        let a = self.coerce(lowered.pop().unwrap(), Ty::Str);
                        call(&format!("zb_str_{name}_chars"), vec![s, a], Ty::Str, span)
                    }
                    ("find", 1) => {
                        let a = self.coerce(lowered.pop().unwrap(), Ty::Str);
                        call("zb_str_find", vec![s, a], Ty::Int, span)
                    }
                    ("index", 1) => {
                        let a = self.coerce(lowered.pop().unwrap(), Ty::Str);
                        call("zb_str_index", vec![s, a], Ty::Int, span)
                    }
                    ("count", 1) => {
                        let a = self.coerce(lowered.pop().unwrap(), Ty::Str);
                        call("zb_str_count", vec![s, a], Ty::Int, span)
                    }
                    ("replace", 2) => {
                        let b = self.coerce(lowered.pop().unwrap(), Ty::Str);
                        let a = self.coerce(lowered.pop().unwrap(), Ty::Str);
                        call("zb_str_replace", vec![s, a, b], Ty::Str, span)
                    }
                    ("split" | "rsplit", 0..=2) => {
                        let right = name == "rsplit";
                        // No separator, or None, splits on whitespace.
                        let by_space = args
                            .first()
                            .is_none_or(|a| matches!(a, py::Expr::NoneLiteral(_)));
                        let limit = if lowered.len() == 2 {
                            Some(self.coerce(lowered.pop().unwrap(), Ty::Int))
                        } else {
                            None
                        };
                        let sep = if by_space {
                            None
                        } else {
                            Some(self.coerce(lowered.remove(0), Ty::Str))
                        };
                        let list = Ty::List(Elem::Str);
                        match (sep, limit, right) {
                            (None, None, false) => call("zb_str_split_ws", vec![s], list, span),
                            (Some(sep), None, false) => {
                                call("zb_str_split", vec![s, sep], list, span)
                            }
                            (None, limit, _) => {
                                let f = if right {
                                    "zb_str_rsplit_ws_n"
                                } else {
                                    "zb_str_split_ws_n"
                                };
                                let limit = limit.unwrap_or_else(|| int_lit(-1, span));
                                call(f, vec![s, limit], list, span)
                            }
                            (Some(sep), limit, _) => {
                                let f = if right {
                                    "zb_str_rsplit_n"
                                } else {
                                    "zb_str_split_n"
                                };
                                let limit = limit.unwrap_or_else(|| int_lit(-1, span));
                                call(f, vec![s, sep, limit], list, span)
                            }
                        }
                    }
                    ("splitlines", 0) => {
                        call("zb_str_splitlines", vec![s], Ty::List(Elem::Str), span)
                    }
                    ("splitlines", 1) => {
                        let keep = self.coerce(lowered.pop().unwrap(), Ty::Bool);
                        let list = Ty::List(Elem::Str);
                        let kept = call("zb_str_splitlines_keep", vec![s.clone()], list, span);
                        let plain = call("zb_str_splitlines", vec![s], list, span);
                        node(
                            TypedExpression::If(TypedIfExpr {
                                condition: Box::new(keep),
                                then_branch: Box::new(kept),
                                else_branch: Box::new(plain),
                            }),
                            list,
                            span,
                        )
                    }
                    ("expandtabs", 0 | 1) => {
                        let size = match lowered.pop() {
                            Some(v) => self.coerce(v, Ty::Int),
                            None => int_lit(8, span),
                        };
                        call("zb_str_expandtabs", vec![s, size], Ty::Str, span)
                    }
                    ("partition" | "rpartition", 1) => {
                        let sep = self.coerce(lowered.pop().unwrap(), Ty::Str);
                        let right = i64::from(name == "rpartition");
                        let parts = Val {
                            node: call(
                                "zb_str_partition",
                                vec![s, sep, int_lit(right, span)],
                                Ty::List(Elem::Str),
                                span,
                            ),
                            ty: Ty::List(Elem::Str),
                        };
                        let parts = self.guard(parts, span);
                        let mut pre = Vec::new();
                        let held = self.hold(parts, &mut pre, span);
                        let items: Vec<Val> = (0..3)
                            .map(|i| Val {
                                node: elem_call(
                                    "get",
                                    Elem::Str,
                                    vec![held.node.clone(), int_lit(i, span)],
                                    span,
                                ),
                                ty: Ty::Str,
                            })
                            .collect();
                        let tuple = self.tuple_of_items(items, ty, span);
                        return Ok(Val {
                            node: Self::block_value(pre, tuple, ty, span),
                            ty,
                        });
                    }
                    ("join", 1) => {
                        let arg = lowered.pop().unwrap();
                        // A dynamic operand may be a tuple, which only
                        // iteration reads.
                        let items = if Self::is_pulled(arg.ty) {
                            let each = self.iterable(arg, span);
                            call(
                                &list_fn("from_any", Elem::Str),
                                vec![each],
                                Ty::List(Elem::Str),
                                span,
                            )
                        } else {
                            self.coerce(arg, Ty::List(Elem::Str))
                        };
                        call("zb_str_join", vec![s, items], Ty::Str, span)
                    }
                    (
                        "isalpha" | "isalnum" | "isdigit" | "isdecimal" | "isnumeric" | "isspace"
                        | "isupper" | "islower" | "istitle" | "isascii" | "isidentifier"
                        | "isprintable",
                        0,
                    ) => {
                        const KINDS: [&str; 12] = [
                            "isalpha",
                            "isalnum",
                            "isdigit",
                            "isdecimal",
                            "isnumeric",
                            "isspace",
                            "isupper",
                            "islower",
                            "istitle",
                            "isascii",
                            "isidentifier",
                            "isprintable",
                        ];
                        let kind = KINDS.iter().position(|k| *k == name).unwrap_or(0);
                        call(
                            "zb_str_check",
                            vec![s, int_lit(kind as i64, span)],
                            Ty::Bool,
                            span,
                        )
                    }
                    ("swapcase" | "casefold", 0) => {
                        let kind = i64::from(name == "casefold");
                        call(
                            "zb_str_case_map",
                            vec![s, int_lit(kind, span)],
                            Ty::Str,
                            span,
                        )
                    }
                    ("ljust" | "rjust" | "center", 1 | 2) | ("zfill", 1) => {
                        let mode = ["ljust", "rjust", "center", "zfill"]
                            .iter()
                            .position(|m| *m == name)
                            .unwrap_or(0);
                        let width = self.coerce(lowered.remove(0), Ty::Int);
                        let fill = match lowered.pop() {
                            Some(f) => self.coerce(f, Ty::Str),
                            None if mode == 3 => str_lit("0", span),
                            None => str_lit(" ", span),
                        };
                        call(
                            "zb_str_justify",
                            vec![s, width, fill, int_lit(mode as i64, span)],
                            Ty::Str,
                            span,
                        )
                    }
                    ("removeprefix" | "removesuffix", 1) => {
                        let affix = self.coerce(lowered.pop().unwrap(), Ty::Str);
                        let ends = i64::from(name == "removesuffix");
                        call(
                            "zb_str_remove_affix",
                            vec![s, affix, int_lit(ends, span)],
                            Ty::Str,
                            span,
                        )
                    }
                    // Searches over a window of the string: the sought
                    // text, then where the window starts and ends.
                    (
                        "find" | "rfind" | "index" | "rindex" | "count" | "startswith" | "endswith",
                        1..=3,
                    ) if !(lowered.len() == 1 && matches!(name, "find" | "index" | "count")) => {
                        let mut it = lowered.drain(..);
                        let needle = self.coerce(it.next().unwrap(), Ty::Str);
                        let bounds: Vec<Val> = it.collect();
                        let bound = |this: &mut Self, at: usize, none: i64| match bounds.get(at) {
                            Some(v) if !matches!(args[at + 1], py::Expr::NoneLiteral(_)) => {
                                this.coerce(v.clone(), Ty::Int)
                            }
                            _ => int_lit(none, span),
                        };
                        let from = bound(self, 0, 0);
                        let to = bound(self, 1, i64::MAX);
                        let (f, mode, result) = match name {
                            "find" => ("zb_str_find_range", 0, Ty::Int),
                            "rfind" => ("zb_str_find_range", 1, Ty::Int),
                            "count" => ("zb_str_find_range", 2, Ty::Int),
                            "index" => ("zb_str_index_range", 0, Ty::Int),
                            "rindex" => ("zb_str_index_range", 1, Ty::Int),
                            "startswith" => ("zb_str_edge_range", 0, Ty::Bool),
                            _ => ("zb_str_edge_range", 1, Ty::Bool),
                        };
                        let node = call(
                            f,
                            vec![s, needle, from, to, int_lit(mode, span)],
                            result,
                            span,
                        );
                        if f == "zb_str_index_range" {
                            let v = Val { node, ty: result };
                            return Ok(self.guard(v, span));
                        }
                        node
                    }
                    ("replace", 3) => {
                        let count = self.coerce(lowered.pop().unwrap(), Ty::Int);
                        let b = self.coerce(lowered.pop().unwrap(), Ty::Str);
                        let a = self.coerce(lowered.pop().unwrap(), Ty::Str);
                        call("zb_str_replace_n", vec![s, a, b, count], Ty::Str, span)
                    }
                    // Each character looked up in a table of ordinals.
                    ("translate", 1) => {
                        let table = self.consumed(&args[0], span)?;
                        let table = self.coerce(table, Ty::Object);
                        let made = call("zb_str_translate", vec![s, table], Ty::Str, span);
                        return Ok(self.guard(
                            Val {
                                node: made,
                                ty: Ty::Str,
                            },
                            span,
                        ));
                    }
                    // A string is its UTF-8 already; any other encoding
                    // is refused below.
                    ("encode", 0) => s,
                    ("encode", 1) if self.is_utf8_name(&args[0]) => s,
                    _ => {
                        return Err(crate::diagnostics::unsupported_method(
                            "str",
                            name,
                            args.len(),
                            span,
                        ));
                    }
                };
                Ok(Val { node, ty })
            }
            Ty::Bytes => self.bytes_method(receiver, name, args, ty, span),
            Ty::File(mode) => {
                let f = receiver.node;
                let node = match (name, args.len()) {
                    ("write", 1) => {
                        let data = self.expr_as(&args[0], mode.content())?;
                        call("zb_file_write", vec![f, data], Ty::None, span)
                    }
                    ("read", 0) => call("zb_file_read", vec![f], mode.content(), span),
                    ("read", 1) => {
                        let count = self.expr_as(&args[0], Ty::Int)?;
                        call("zb_file_read_n", vec![f, count], mode.content(), span)
                    }
                    ("readline", 0) if mode == types::Mode::Text => {
                        call("zb_file_readline", vec![f], Ty::Str, span)
                    }
                    ("readlines", 0) if mode == types::Mode::Text => self.file_lines(f, span),
                    ("writelines", 1) if mode == types::Mode::Text => {
                        let lines = self.expr(&args[0])?;
                        let lines = self.iterable(lines, span);
                        let joined = call(
                            "zb_str_join",
                            vec![
                                str_lit("", span),
                                self.coerce(
                                    Val {
                                        node: lines,
                                        ty: Ty::List(Elem::Object),
                                    },
                                    Ty::List(Elem::Str),
                                ),
                            ],
                            Ty::Str,
                            span,
                        );
                        call("zb_file_write", vec![f, joined], Ty::None, span)
                    }
                    ("getvalue", 0) => call("zb_file_getvalue", vec![f], mode.content(), span),
                    ("close", 0) => call("zb_file_close", vec![f], Ty::None, span),
                    ("tell", 0) => call("zb_file_tell", vec![f], Ty::Int, span),
                    ("seek", 1 | 2) => {
                        let offset = self.expr_as(&args[0], Ty::Int)?;
                        let whence = match args.get(1) {
                            Some(w) => self.expr_as(w, Ty::Int)?,
                            None => int_lit(0, span),
                        };
                        call("zb_file_seek", vec![f, offset, whence], Ty::Int, span)
                    }
                    ("truncate", 0 | 1) => {
                        let (size, given) = match args.first() {
                            Some(e) if !matches!(e, py::Expr::NoneLiteral(_)) => {
                                (self.expr_as(e, Ty::Int)?, 1)
                            }
                            _ => (int_lit(0, span), 0),
                        };
                        call(
                            "zb_file_truncate",
                            vec![f, size, int_lit(given, span)],
                            Ty::Int,
                            span,
                        )
                    }
                    ("readable" | "writable" | "seekable", 0) => {
                        call(&format!("zb_file_{name}"), vec![f], Ty::Bool, span)
                    }
                    ("isatty", 0) => Self::after_none(
                        f,
                        node(
                            TypedExpression::Literal(TypedLiteral::Bool(false)),
                            Ty::Bool,
                            span,
                        ),
                        Ty::Bool,
                    ),
                    ("__enter__", 0) => f,
                    ("__exit__", 3) => call("zb_file_close", vec![f], Ty::None, span),
                    ("flush", 0) => Self::after_none(
                        f,
                        node(TypedExpression::Literal(TypedLiteral::Null), Ty::None, span),
                        Ty::None,
                    ),
                    _ => {
                        return Err(crate::diagnostics::unsupported_method(
                            "file",
                            name,
                            args.len(),
                            span,
                        ));
                    }
                };
                Ok(Val { node, ty })
            }
            // A tuple answers its two methods as the list of its elements.
            Ty::Tuple(_) if matches!(name, "count" | "index") => {
                expect(1, self)?;
                let v = self.expr(&args[0])?;
                let e = Elem::of(receiver.ty.element().unwrap_or(Ty::Object));
                let e = if v.ty == e.ty() { e } else { Elem::Object };
                let items = self.coerce(receiver, Ty::List(e));
                let v = self.elem_arg(v, e);
                Ok(Val {
                    node: call(&list_fn(name, e), vec![items, v], ty, span),
                    ty,
                })
            }
            Ty::Int | Ty::Bool => {
                let v = self.coerce(receiver, Ty::Int);
                let node = match (name, args.len()) {
                    ("bit_length", 0) => call("zb_int_bit_length", vec![v], Ty::Int, span),
                    ("bit_count", 0) => call("zb_int_bit_count", vec![v], Ty::Int, span),
                    ("conjugate", 0) => v,
                    ("is_integer", 0) => Self::after_none(
                        v,
                        node(
                            TypedExpression::Literal(TypedLiteral::Bool(true)),
                            Ty::Bool,
                            span,
                        ),
                        Ty::Bool,
                    ),
                    ("as_integer_ratio", 0) => {
                        let items = vec![
                            Val {
                                node: v,
                                ty: Ty::Int,
                            },
                            Val {
                                node: int_lit(1, span),
                                ty: Ty::Int,
                            },
                        ];
                        return Ok(Val {
                            node: self.tuple_of_items(items, ty, span),
                            ty,
                        });
                    }
                    ("to_bytes", 0..=3) => {
                        let length = match args.first() {
                            Some(e) => self.expr_as(e, Ty::Int)?,
                            None => int_lit(1, span),
                        };
                        let order = match args.get(1) {
                            Some(e) => self.expr_as(e, Ty::Str)?,
                            None => str_lit("big", span),
                        };
                        let signed = match args.get(2) {
                            Some(e) => self.expr_as(e, Ty::Int)?,
                            None => int_lit(0, span),
                        };
                        let made = call(
                            "zb_int_to_bytes",
                            vec![v, length, order, signed],
                            Ty::Bytes,
                            span,
                        );
                        return Ok(self.guard(
                            Val {
                                node: made,
                                ty: Ty::Bytes,
                            },
                            span,
                        ));
                    }
                    _ => {
                        return Err(crate::diagnostics::unsupported_number_method(
                            "int", name, span,
                        ));
                    }
                };
                Ok(Val { node, ty })
            }
            Ty::Float => {
                let v = receiver.node;
                let node = match (name, args.len()) {
                    ("conjugate", 0) => v,
                    ("is_integer", 0) => binary(
                        BinaryOp::Ne,
                        call("zb_float_is_integer", vec![v], Ty::Int, span),
                        int_lit(0, span),
                        Ty::Bool,
                        span,
                    ),
                    _ => {
                        return Err(crate::diagnostics::unsupported_number_method(
                            "float", name, span,
                        ));
                    }
                };
                Ok(Val { node, ty })
            }
            Ty::Object => Err(Error::unsupported_span(
                format!("method `{name}` on a dynamic value"),
                span,
            )),
            other => Err(Error::unsupported_span(
                format!("the `{}` method `{name}()`", self.type_name(other)),
                span,
            )),
        }
    }

    /// `f(a, *rest)` with `rest` a dynamic value: its items, as many as
    /// the callee has parameters left, read into temporaries the call is
    /// then made with. A callee whose parameter count is not known, or
    /// a starred argument that is not last, is refused.
    fn spread_dynamic(&mut self, c: &py::ExprCall, span: Span) -> Result<Vec<py::Expr>> {
        let args = &c.arguments.args;
        let starred = args
            .iter()
            .filter(|a| matches!(a, py::Expr::Starred(_)))
            .count();
        let Some(py::Expr::Starred(s)) = args.last().filter(|_| starred == 1) else {
            return unsupported("a starred argument that is not the last", c);
        };
        let given = args.len() - 1;
        let Some(want) = self.spread_count(&c.func, given) else {
            return unsupported(
                "a starred argument to a call whose parameter count is not known",
                c,
            );
        };
        let value = self.expr(&s.value)?;
        let items = Val {
            node: self.iterable(value, span),
            ty: Ty::List(Elem::Object),
        };
        let mut pre = Vec::new();
        let held = self.hold(items, &mut pre, span);
        pre.push(TypedNode::new(
            TypedStatement::Expression(Box::new(call(
                "zb_list_expect_len_any",
                vec![held.node.clone(), int_lit(want as i64, span)],
                Ty::None,
                span,
            ))),
            Type::Unknown,
            span,
        ));
        pre.push(self.pending_check(span));
        let mut out: Vec<py::Expr> = args[..given].to_vec();
        for i in 0..want {
            let item = Val {
                node: call(
                    "zb_list_get_unchecked_any",
                    vec![held.node.clone(), int_lit(i as i64, span)],
                    Ty::Object,
                    span,
                ),
                ty: Ty::Object,
            };
            let temp = self.hold(item, &mut pre, span);
            let TypedExpression::Variable(name) = temp.node.node else {
                unreachable!("a held value is a variable");
            };
            let id = name.resolve_global().expect("a temporary's name");
            self.locals.vars.insert(id.clone(), Ty::Object);
            out.push(py::Expr::Name(py::ExprName {
                node_index: Default::default(),
                range: s.range,
                id: py::name::Name::new(id),
                ctx: py::ExprContext::Load,
            }));
        }
        self.hoisted.extend(pre);
        Ok(out)
    }

    /// Whether `func` is a value rather than a function, class or method
    /// known by name.
    fn binds_late(&self, func: &py::Expr) -> bool {
        match func {
            py::Expr::Name(n) => self.is_variable(n.id.as_str()),
            py::Expr::Attribute(a) => match self.ty_of(&a.value) {
                Ty::Class(k) => self
                    .module
                    .method_sig(k as usize, a.attr.as_str())
                    .is_none(),
                _ => false,
            },
            _ => true,
        }
    }

    /// How many parameters a call of `func` with `given` positional
    /// arguments has left: from the function's or method's signature,
    /// or from the classes defining the method when they agree.
    fn spread_count(&self, func: &py::Expr, given: usize) -> Option<usize> {
        let left = |params: usize, skip: usize| params.checked_sub(skip + given);
        match func {
            py::Expr::Name(n) if !self.is_variable(n.id.as_str()) => {
                let name = n.id.as_str();
                if let Some(&k) = self.module.class_index.get(name) {
                    let (sig, _) = self.module.method_sig(k, "__init__")?;
                    return left(sig.params.len(), 1);
                }
                left(self.module.funcs.get(name)?.params.len(), 0)
            }
            py::Expr::Attribute(a) => match self.ty_of(&a.value) {
                Ty::Class(k) => {
                    let (sig, _) = self.module.method_sig(k as usize, a.attr.as_str())?;
                    left(sig.params.len(), 1)
                }
                Ty::Object => {
                    let mut counts = (0..self.module.classes.len())
                        .filter_map(|k| self.module.method_sig(k, a.attr.as_str()))
                        .map(|(sig, _)| sig.params.len());
                    let first = counts.next()?;
                    counts.all(|n| n == first).then_some(())?;
                    left(first, 1)
                }
                _ => None,
            },
            _ => None,
        }
    }

    /// A call: `print`, a conversion builtin, or a function the module
    /// defines.
    fn call(&mut self, c: &py::ExprCall, ty: Ty, span: Span) -> Result<Val> {
        if let py::Expr::Name(n) = &*c.func {
            self.check_bound(n, span)?;
        }
        // `max(*xs)` and `min(*xs)` are those of `xs`; `zip(*rows)` is
        // the columns of `rows`.
        if let py::Expr::Name(n) = &*c.func
            && matches!(n.id.as_str(), "max" | "min" | "zip")
            && !self.is_variable(n.id.as_str())
            && let [py::Expr::Starred(star)] = &*c.arguments.args
        {
            if n.id.as_str() == "zip" {
                if !c.arguments.keywords.is_empty() {
                    return unsupported("zip() with keywords", c);
                }
                let rows = self.expr(&star.value)?;
                let rows = self.iterable(rows, span);
                let node = call("zb_list_zip_rows", vec![rows], Ty::List(Elem::Object), span);
                return Ok(Val {
                    node: self.coerce(
                        Val {
                            node,
                            ty: Ty::List(Elem::Object),
                        },
                        ty,
                    ),
                    ty,
                });
            }
            let expanded = py::ExprCall {
                arguments: py::Arguments {
                    args: vec![(*star.value).clone()].into_boxed_slice(),
                    ..c.arguments.clone()
                },
                ..c.clone()
            };
            return self.call(&expanded, ty, span);
        }
        // `f(*t)` with `t` a tuple of known shape is `f(t[0], t[1], ...)`.
        if c.arguments
            .args
            .iter()
            .any(|a| matches!(a, py::Expr::Starred(_)))
        {
            let spread = match types::spread_starred(&c.arguments.args, |e| self.ty_of(e)) {
                Some(spread) => spread,
                None if self.binds_late(&c.func) => {
                    let callee = self.expr(&c.func)?;
                    let v = self.call_bound_late(
                        callee,
                        &c.arguments.args,
                        &c.arguments.keywords,
                        c,
                        span,
                    )?;
                    return Ok(Val {
                        node: self.coerce(v, ty),
                        ty,
                    });
                }
                None => self.spread_dynamic(c, span)?,
            };
            let expanded = py::ExprCall {
                arguments: py::Arguments {
                    args: spread.into_boxed_slice(),
                    ..c.arguments.clone()
                },
                ..c.clone()
            };
            return self.call(&expanded, ty, span);
        }
        let args = &c.arguments.args;
        let keywords = &c.arguments.keywords;
        // `int.from_bytes(data, byteorder, signed=...)`.
        if let py::Expr::Attribute(a) = &*c.func
            && types::is_name(&a.value, "int")
            && a.attr.as_str() == "from_bytes"
            && !self.is_variable("int")
            && let Some(positional) = types::keywords_positional(
                &[("bytes", ""), ("byteorder", "'big'"), ("signed", "False")],
                0,
                true,
                args,
                keywords,
            )
        {
            let data = self.bytes_arg("from_bytes", &positional[0], false, span)?;
            let order = self.expr_as(&positional[1], Ty::Str)?;
            let signed = self.expr_as(&positional[2], Ty::Int)?;
            let made = call(
                "zb_wide_from_bytes",
                vec![data, order, signed],
                Ty::Object,
                span,
            );
            return Ok(self.guard(
                Val {
                    node: made,
                    ty: Ty::Object,
                },
                span,
            ));
        }
        // `bytes.fromhex(text)` and `bytes.maketrans(old, new)`.
        if let py::Expr::Attribute(a) = &*c.func
            && types::is_name(&a.value, "bytes")
            && !self.is_variable("bytes")
            && keywords.is_empty()
        {
            match (a.attr.as_str(), args.len()) {
                ("fromhex", 1) => {
                    // The digits are text, which a string holds as bytes.
                    let v = self.expr(&args[0])?;
                    let data = match v.ty {
                        Ty::Str | Ty::Bytes => v.node,
                        _ => self.coerce(v, Ty::Str),
                    };
                    let made = call("zb_bytes_from_hex", vec![data], Ty::Bytes, span);
                    return Ok(self.guard(
                        Val {
                            node: made,
                            ty: Ty::Bytes,
                        },
                        span,
                    ));
                }
                ("maketrans", 2) => {
                    let from = self.bytes_arg("maketrans", &args[0], false, span)?;
                    let to = self.bytes_arg("maketrans", &args[1], false, span)?;
                    let made = call("zb_bytes_maketrans", vec![from, to], Ty::Bytes, span);
                    return Ok(self.guard(
                        Val {
                            node: made,
                            ty: Ty::Bytes,
                        },
                        span,
                    ));
                }
                _ => {}
            }
        }
        // A method of a builtin type that is not a call on a value.
        if let py::Expr::Attribute(a) = &*c.func
            && let py::Expr::Name(t) = &*a.value
            && matches!(
                t.id.as_str(),
                "int" | "float" | "str" | "bytes" | "list" | "dict" | "set" | "tuple"
            )
            && !self.is_variable(t.id.as_str())
            && !a.attr.as_str().starts_with("__")
        {
            return Err(crate::diagnostics::unsupported_class_call(
                t.id.as_str(),
                a.attr.as_str(),
                span,
            ));
        }
        if let py::Expr::Attribute(a) = &*c.func
            && types::is_name(&a.value, "frozenset")
            && a.attr.as_str() == "union"
            && !self.is_variable("frozenset")
            && keywords.is_empty()
            && !args.is_empty()
        {
            // One copy of the first set, the rest added into it.
            let set_ty = match ty {
                Ty::Set(_) => ty.settled(),
                _ => types::dynamic_set(true),
            };
            let outer = std::mem::take(&mut self.hoisted);
            let first = self.expr(&args[0])?;
            let result = self.set_from(first, set_ty, span);
            let mut pre = std::mem::take(&mut self.hoisted);
            let held = self.hold(
                Val {
                    node: result,
                    ty: set_ty,
                },
                &mut pre,
                span,
            );
            for arg in &args[1..] {
                let other = self.expr(arg)?;
                pre.append(&mut self.hoisted);
                let other = self.as_set_of(other, set_ty, span);
                pre.append(&mut self.hoisted);
                pre.push(TypedNode::new(
                    TypedStatement::Expression(Box::new(call(
                        &tables::set_fn("update", set_ty),
                        vec![held.node.clone(), other],
                        Ty::None,
                        span,
                    ))),
                    Type::Unknown,
                    span,
                ));
            }
            self.hoisted = outer;
            let result = Self::block_value(pre, held.node, set_ty, span);
            return Ok(Val {
                node: self.coerce(
                    Val {
                        node: result,
                        ty: set_ty,
                    },
                    ty,
                ),
                ty,
            });
        }
        // `"...{name}".format_map(d)` reads each field from the mapping.
        if let py::Expr::Attribute(a) = &*c.func
            && a.attr.as_str() == "format_map"
            && let py::Expr::StringLiteral(template) = &*a.value
            && let [mapping] = &args[..]
            && keywords.is_empty()
        {
            if !crate::sugar::is_pure_path(mapping) {
                return unsupported("format_map of a mapping that is not a plain name", c);
            }
            let template = template.value.to_str().to_string();
            let range = c.range();
            let fields: Vec<py::Keyword> = crate::format::template_names(&template)
                .into_iter()
                .map(|name| py::Keyword {
                    range,
                    node_index: Default::default(),
                    arg: Some(py::Identifier::new(name.as_str(), range)),
                    value: py::Expr::Subscript(py::ExprSubscript {
                        node_index: Default::default(),
                        range,
                        value: Box::new(mapping.clone()),
                        slice: Box::new(py::Expr::StringLiteral(py::ExprStringLiteral {
                            node_index: Default::default(),
                            range,
                            value: py::StringLiteralValue::single(py::StringLiteral {
                                range,
                                node_index: Default::default(),
                                value: name.clone().into_boxed_str(),
                                flags: py::StringLiteralFlags::empty(),
                            }),
                        })),
                        ctx: py::ExprContext::Load,
                    }),
                })
                .collect();
            return self.str_format(&template, &[], &fields, span);
        }
        // `"...{}".format(args)` with a literal template is built here.
        if let py::Expr::Attribute(a) = &*c.func
            && a.attr.as_str() == "format"
            && let py::Expr::StringLiteral(template) = &*a.value
        {
            let template = template.value.to_str().to_string();
            return self.str_format(&template, args, keywords, span);
        }
        // `sys.stdout.write(s)` and `.flush()`: print's own path, which
        // follows a redirection.
        if let py::Expr::Attribute(a) = &*c.func
            && let py::Expr::Attribute(inner) = &*a.value
            && matches!(&*inner.value, py::Expr::Name(m) if m.id.as_str() == "sys" && !self.is_variable("sys"))
            && inner.attr.as_str() == "stdout"
            && keywords.is_empty()
            && matches!((a.attr.as_str(), args.len()), ("write", 1) | ("flush", 0))
        {
            let node = match args.first() {
                Some(text) => {
                    let text = self.expr_as(text, Ty::Str)?;
                    call("zb_print_text", vec![text], Ty::None, span)
                }
                None => call("zb_flush", vec![], Ty::None, span),
            };
            return Ok(Val { node, ty: Ty::None });
        }
        // A function of an imported module, named through the module or
        // brought in by name.
        if let py::Expr::Attribute(a) = &*c.func
            && let Some(member) = self.module_member_of(&a.value, a.attr.as_str())
        {
            return self.stdlib_call(member, a.attr.as_str(), args, keywords, c, span);
        }
        if let py::Expr::Name(n) = &*c.func {
            let name = n.id.as_str();
            if self.is_variable(name) {
                match self.typer().callee_ty(&c.func) {
                    Ty::Closure(k) => {
                        let callee = self.expr(&c.func)?;
                        return self.call_closure(k, callee, args, keywords, c, span);
                    }
                    Ty::HostFloatCallable(arity) => {
                        let callee = self.expr(&c.func)?;
                        return self.host_float_callable(callee, arity, args, keywords, c, span);
                    }
                    // The function the value names, called by its name
                    // where the arguments fit; the value itself is not
                    // read.
                    Ty::Func(k) => {
                        let item = self.module.items_by_index[k as usize].clone();
                        let sig = self.module.funcs[&item].clone();
                        let fits = self
                            .module
                            .func_value_call(&sig, &c.arguments, |e| self.ty_of(e))
                            .is_some();
                        if fits {
                            return self.call_item(&item, sig, args, keywords, c, span);
                        }
                    }
                    Ty::Funcs(k) => {
                        let members: Vec<String> = types::func_set_members(k)
                            .into_iter()
                            .map(|m| self.module.items_by_index[m as usize].clone())
                            .collect();
                        let fits = members.iter().all(|m| {
                            self.module
                                .func_value_call(&self.module.funcs[m], &c.arguments, |e| {
                                    self.ty_of(e)
                                })
                                .is_some()
                        });
                        if fits {
                            return self.call_func_set(&members, args, keywords, c, ty, span);
                        }
                    }
                    // The method on the receiver as it is: the record
                    // the name holds is not read.
                    // The builtin's own call, under its own name, where
                    // the arguments are ones it takes; anything else goes
                    // through the record and fails as it would.
                    Ty::Builtin(k) if self.builtin_takes(types::BUILTIN_VALUES[k as usize], c) => {
                        let builtin = py::ExprCall {
                            func: Box::new(py::Expr::Name(py::ExprName {
                                node_index: Default::default(),
                                range: n.range,
                                id: py::name::Name::new(types::BUILTIN_VALUES[k as usize]),
                                ctx: py::ExprContext::Load,
                            })),
                            ..c.clone()
                        };
                        return self.call(&builtin, ty, span);
                    }
                    // An instance is called through its class's `__call__`.
                    Ty::Class(k) => {
                        let receiver = self.expr(&c.func)?;
                        return self
                            .method_on(k as usize, receiver, "__call__", args, keywords, c, span);
                    }
                    Ty::HostClass(module, class) => {
                        let signature = self.module.host_class(module, class).constructor.clone();
                        let Some(signature) = signature else {
                            return unsupported("a host class without a constructor", c);
                        };
                        let callee = self.expr(&c.func)?;
                        return self.host_construct(
                            callee,
                            &signature,
                            args,
                            keywords,
                            c,
                            (ty, span),
                        );
                    }
                    Ty::HostFunction(module, function) => {
                        let signature =
                            self.module.hosts[module as usize].functions[function as usize].clone();
                        let callee = self.expr(&c.func)?;
                        return self.host_call(callee, &signature, args, keywords, c, (ty, span));
                    }
                    // The receiver is read where the binding is; a body
                    // it is not visible in calls through the record.
                    Ty::Bound(k)
                        if self.is_visible(self.module.bounds[k as usize].receiver.id.as_str()) =>
                    {
                        let info = self.module.bounds[k as usize].clone();
                        let receiver = self.expr(&py::Expr::Name(info.receiver))?;
                        match receiver.ty {
                            Ty::Class(class) => {
                                return self.method_on(
                                    class as usize,
                                    receiver,
                                    &info.method,
                                    args,
                                    keywords,
                                    c,
                                    span,
                                );
                            }
                            Ty::List(_) if keywords.is_empty() => {
                                let of =
                                    py::Expr::Name(self.module.bounds[k as usize].receiver.clone());
                                self.note_method_write(&of, receiver.ty, &info.method, args);
                                return self.method(receiver, &info.method, args, ty, span);
                            }
                            _ => {}
                        }
                    }
                    _ => {}
                }
                let callee = self.expr(&c.func)?;
                return self.call_value(callee, args, keywords, c, span);
            }
            // `range` given arguments it does not take is called through
            // its value, whose call raises the TypeError when it runs.
            if name == "range"
                && !self.module.funcs.contains_key(name)
                && !self.module.class_index.contains_key(name)
                && !self.builtin_takes(name, c)
            {
                let callee = self.expr(&c.func)?;
                return self.call_value(callee, args, keywords, c, span);
            }
            if !self.module.funcs.contains_key(name)
                && !self.module.class_index.contains_key(name)
                && let Some(member) = self.module.imported_name(name)
            {
                return self.stdlib_call(member, name, args, keywords, c, span);
            }
            if let Some(&k) = self.module.class_index.get(name) {
                return self.construct(k, args, keywords, c, span);
            }
            if let Some(sig) = self.module.funcs.get(name).cloned() {
                return self.call_item(name, sig, args, keywords, c, span);
            }
            if name == "print" {
                return self.print(args, keywords, span);
            }
        }
        if let py::Expr::Attribute(a) = &*c.func {
            if let Some(missing) = self.absent_member(a, ty, span) {
                return Ok(missing);
            }
            if types::is_super_call(&a.value) {
                return self.super_call(a.attr.as_str(), args, keywords, c, span);
            }
            // `Class.method(obj, ...)`: the method called with an explicit
            // receiver, which must be an instance of the class.
            if let Some(k) = self.class_named(&a.value) {
                if args.is_empty() {
                    return unsupported("a method called through its class without a receiver", c);
                }
                let receiver = self.expr(&args[0])?;
                let receiver = match receiver.ty {
                    Ty::Class(_) => receiver,
                    _ => Val {
                        node: self.coerce(receiver, Ty::Class(k as u16)),
                        ty: Ty::Class(k as u16),
                    },
                };
                return self.class_method_on(
                    k,
                    receiver,
                    a.attr.as_str(),
                    &args[1..],
                    keywords,
                    c,
                    span,
                );
            }
            let receiver = self.expr(&a.value)?;
            let receiver = if receiver.ty == Ty::None {
                Val {
                    node: self.coerce(receiver, Ty::Object),
                    ty: Ty::Object,
                }
            } else {
                receiver
            };
            if matches!(receiver.ty, Ty::Str | Ty::Bytes | Ty::Int | Ty::Bool)
                && !keywords.is_empty()
                && let Some(positional) =
                    types::str_keywords_positional(a.attr.as_str(), args, keywords)
            {
                return self.method(receiver, a.attr.as_str(), &positional, ty, span);
            }
            self.note_method_write(&a.value, receiver.ty, a.attr.as_str(), args);
            if let Ty::Class(k) = receiver.ty {
                return self.method_on(
                    k as usize,
                    receiver,
                    a.attr.as_str(),
                    args,
                    keywords,
                    c,
                    span,
                );
            }
            // The method of whichever class the instance is.
            if let Ty::Classes(s) = receiver.ty {
                let members = types::class_set_members(s);
                let method = a.attr.as_str();
                return self.class_set_dispatch(receiver, &members, method, span, |this, r| {
                    let Ty::Class(k) = r.ty else { unreachable!() };
                    let has = this.module.method_sig(k as usize, method).is_some()
                        || this.module.abstract_sig(k as usize, method).is_some()
                        || this
                            .module
                            .field_via(this.module.class_range(k as usize), method)
                            .is_some();
                    if !has {
                        return Ok(None);
                    }
                    this.method_on(k as usize, r, method, args, keywords, c, span)
                        .map(Some)
                });
            }
            if let Ty::HostObject(module, class) = receiver.ty {
                let signature = self
                    .module
                    .host_method(module, class, a.attr.as_str(), false)
                    .cloned();
                if let Some(signature) = signature {
                    return self.host_method(receiver, &signature, args, keywords, c, (ty, span));
                }
            }
            if let Ty::HostClass(module, class) = receiver.ty {
                let signature = self
                    .module
                    .host_method(module, class, a.attr.as_str(), true)
                    .cloned();
                if let Some(signature) = signature {
                    return self.host_method(receiver, &signature, args, keywords, c, (ty, span));
                }
            }
            if let Ty::HostModule(module) = receiver.ty
                && let Ty::HostFunction(_, function) =
                    self.module.host_member(module, a.attr.as_str())
            {
                let signature =
                    self.module.hosts[module as usize].functions[function as usize].clone();
                return self.host_method(receiver, &signature, args, keywords, c, (ty, span));
            }
            if matches!(
                receiver.ty,
                Ty::HostModule(_) | Ty::HostClass(_, _) | Ty::HostObject(_, _)
            ) {
                if !keywords.is_empty() {
                    return Err(Error::unsupported(
                        "keyword arguments in a call of a function the host program supplies",
                        c,
                    )
                    .with_help(crate::diagnostics::KEYWORD_HELP));
                }
                let receiver = Val {
                    node: self.coerce(receiver, Ty::Object),
                    ty: Ty::Object,
                };
                return self.dynamic_method(receiver, a.attr.as_str(), args, span);
            }
            // Which class the receiver is of, and so what its keywords
            // name, is known when the call runs.
            if receiver.ty == Ty::Object
                && !keywords.is_empty()
                && (0..self.module.classes.len()).any(|k| {
                    self.module.method_sig(k, a.attr.as_str()).is_some()
                        || self.module.field(k, a.attr.as_str()).is_some()
                })
            {
                let callee = self.attribute(receiver, a.attr.as_str(), span)?;
                return self.call_bound_late(callee, args, keywords, c, span);
            }
            // Only an int has the method, in a program no class of which does.
            if receiver.ty == Ty::Object
                && a.attr.as_str() == "to_bytes"
                && !keywords.is_empty()
                && let Some(all) = types::str_keywords_positional("to_bytes", args, keywords)
            {
                return self.dynamic_method(receiver, "to_bytes", &all, span);
            }
            if receiver.ty == Ty::Object && !keywords.is_empty() {
                return Err(Error::unsupported(
                    "keyword arguments in a call through a variable that holds a function",
                    c,
                )
                .with_help(crate::diagnostics::KEYWORD_HELP));
            }
            if receiver.ty == Ty::Object {
                return self.dynamic_method(receiver, a.attr.as_str(), args, span);
            }
        }
        // `xs.sort(key=..., reverse=...)` on a list.
        if let py::Expr::Attribute(a) = &*c.func
            && a.attr.as_str() == "sort"
            && !keywords.is_empty()
        {
            let receiver = self.expr(&a.value)?;
            if let Ty::List(e) = receiver.ty {
                let (key, reverse) = self.ordering_keywords(keywords, c)?;
                let mut statements = Vec::new();
                let held = self.hold(receiver, &mut statements, span);
                self.sort_in_place(held.node, e, key, reverse, &mut statements, span)?;
                let none = node(TypedExpression::Literal(TypedLiteral::Null), Ty::None, span);
                return Ok(Val {
                    node: self.value_after_calls(statements, none, Ty::None, span),
                    ty: Ty::None,
                });
            }
            return unsupported("sort() with keyword arguments on a non-list", c);
        }
        self.record_call_uses(c);
        if let py::Expr::Name(n) = &*c.func
            && let Some(v) = self.iteration_builtin(n.id.as_str(), args, keywords, ty, c, span)?
        {
            return Ok(v);
        }
        if !keywords.is_empty() && !matches!(&*c.func, py::Expr::Name(_) | py::Expr::Attribute(_)) {
            let callee = self.expr(&c.func)?;
            return self.call_bound_late(callee, args, keywords, c, span);
        }
        if !keywords.is_empty() {
            return Err(Error::unsupported("keyword arguments", c)
                .with_help(crate::diagnostics::KEYWORD_HELP));
        }
        if let py::Expr::Attribute(a) = &*c.func {
            let receiver = self.expr(&a.value)?;
            self.note_method_write(&a.value, receiver.ty, a.attr.as_str(), args);
            return self.method(receiver, a.attr.as_str(), args, ty, span);
        }
        if !matches!(&*c.func, py::Expr::Name(_)) {
            let callee = self.expr(&c.func)?;
            if let Ty::Closure(k) = self.ty_of(&c.func) {
                return self.call_closure(k, callee, args, keywords, c, span);
            }
            if let Ty::HostFloatCallable(arity) = self.ty_of(&c.func) {
                return self.host_float_callable(callee, arity, args, keywords, c, span);
            }
            if let Ty::Class(k) = callee.ty {
                return self.method_on(k as usize, callee, "__call__", args, keywords, c, span);
            }
            return self.call_value(callee, args, keywords, c, span);
        }
        if let py::Expr::Name(n) = &*c.func {
            let name = n.id.as_str();
            match name {
                // A conversion with nothing to convert is the type's zero.
                "int" | "float" | "str"
                    if args.is_empty() && keywords.is_empty() && !self.is_variable(name) =>
                {
                    return Ok(match name {
                        "int" => Val {
                            node: int_lit(0, span),
                            ty: Ty::Int,
                        },
                        "float" => Val {
                            node: node(
                                TypedExpression::Literal(TypedLiteral::Float(0.0)),
                                Ty::Float,
                                span,
                            ),
                            ty: Ty::Float,
                        },
                        _ => Val {
                            node: str_lit("", span),
                            ty: Ty::Str,
                        },
                    });
                }
                "str" => {
                    let v = self.expr(&args[0])?;
                    let node = self.str_of(v);
                    return Ok(Val { node, ty: Ty::Str });
                }
                // `format(value, spec)` with the spec written out: what
                // an f-string field of that spec is.
                "format" if matches!(args.len(), 1 | 2) => {
                    let v = self.expr(&args[0])?;
                    if self.asks_format(v.ty) {
                        let parts = match args.get(1) {
                            None => Vec::new(),
                            Some(e) => vec![crate::format::SpecPart::Field(e)],
                        };
                        return Ok(Val {
                            node: self.format_asking(v, &parts, span)?,
                            ty: Ty::Str,
                        });
                    }
                    let Some(spec) = args.get(1) else {
                        return Ok(Val {
                            node: self.str_of(v),
                            ty: Ty::Str,
                        });
                    };
                    let parts = [crate::format::SpecPart::Field(spec)];
                    return Ok(Val {
                        node: self.formatted(v, &parts, span)?,
                        ty: Ty::Str,
                    });
                }
                // The module the embedding program has by that name: what
                // an import of a module the program does not have becomes
                // (`modules`). The name is the whole dotted path, and the
                // module itself comes back whatever `fromlist` holds.
                "__missing__" => {
                    return Ok(Val {
                        node: call("zb_missing_arg", vec![], Ty::Object, span),
                        ty: Ty::Object,
                    });
                }
                crate::lazy::RESUMED => return self.expr(&args[0]),
                crate::slices::IS_INSTANCE => {
                    let v = self.expr_as(&args[0], Ty::Object)?;
                    return Ok(Val {
                        node: call("zb_any_is_instance", vec![v], Ty::Bool, span),
                        ty: Ty::Bool,
                    });
                }
                "__absent__" => {
                    let v = self.expr_as(&args[0], Ty::Object)?;
                    let missing = call("zb_missing_arg", vec![], Ty::Object, span);
                    return Ok(Val {
                        node: call("zb_any_same", vec![v, missing], Ty::Bool, span),
                        ty: Ty::Bool,
                    });
                }
                // The library's readings of an exception's arguments.
                "__args_text__" | "__key_text__" | "__args_repr__" | "__args_first__" => {
                    let mut given = vec![self.expr_as(&args[0], Ty::Object)?];
                    let (function, second, ty) = match name {
                        "__args_text__" => ("zb_args_text", Ty::Object, Ty::Str),
                        "__key_text__" => ("zb_key_text", Ty::Str, Ty::Str),
                        "__args_repr__" => ("zb_args_repr", Ty::Object, Ty::Str),
                        _ => ("zb_args_first", Ty::Object, Ty::Object),
                    };
                    if let Some(other) = args.get(1) {
                        given.push(self.expr_as(other, second)?);
                    }
                    let v = Val {
                        node: call(function, given, ty, span),
                        ty,
                    };
                    return Ok(self.guard(v, span));
                }
                crate::protocol::RAW_SET => {
                    self.module.raw_named.set(true);
                    let given = vec![
                        self.expr_as(&args[0], Ty::Object)?,
                        self.expr_as(&args[1], Ty::Str)?,
                        self.expr_as(&args[2], Ty::Object)?,
                    ];
                    let v = Val {
                        node: call(&named_attr_hook("rawset", 3), given, Ty::None, span),
                        ty: Ty::None,
                    };
                    return Ok(self.guard(v, span));
                }
                crate::vars::FIELDS => {
                    self.module.field_names.set(true);
                    let given = vec![self.expr_as(&args[0], Ty::Object)?];
                    let v = Val {
                        node: call(name, given, Ty::Str, span),
                        ty: Ty::Str,
                    };
                    return Ok(self.guard(v, span));
                }
                name @ (crate::builtin_calls::CLONE | crate::builtin_calls::DEEPEN) => {
                    self.module.clones.set(true);
                    let given = args
                        .iter()
                        .map(|a| self.expr_as(a, Ty::Object))
                        .collect::<Result<Vec<_>>>()?;
                    let ty = if given.len() == 1 {
                        Ty::Object
                    } else {
                        Ty::None
                    };
                    let v = Val {
                        node: call(name, given, ty, span),
                        ty,
                    };
                    return Ok(self.guard(v, span));
                }
                crate::builtin_calls::LIKE => {
                    let py::Expr::Call(made) = &args[0] else {
                        unreachable!("made of a call");
                    };
                    let ty = self.typer().copied(made);
                    // An array's items have no kind of their own once boxed,
                    // and none holds anything.
                    if let Ty::List(elem @ Elem::Array(_)) = ty {
                        let v = self.expr_as(&made.arguments.args[0], ty)?;
                        return Ok(Val {
                            node: call(&list_fn("copy", elem), vec![v], ty, span),
                            ty,
                        });
                    }
                    let v = self.expr(&args[0])?;
                    return Ok(Val {
                        node: self.coerce(v, ty),
                        ty,
                    });
                }
                "__variadic__" => {
                    let v = self.expr_as(&args[0], Ty::Object)?;
                    return Ok(Val {
                        node: call("zb_func_variadic", vec![v], Ty::Object, span),
                        ty: Ty::Object,
                    });
                }
                "__call_packed__" => {
                    let f = self.expr_as(&args[0], Ty::Object)?;
                    let packed = self.expr_as(&args[1], Ty::List(Elem::Object))?;
                    let v = Val {
                        node: call("zb_call_packed", vec![f, packed], Ty::Object, span),
                        ty: Ty::Object,
                    };
                    return Ok(self.guard(v, span));
                }
                "__class_of__" => {
                    let v = self.expr_as(&args[0], Ty::Object)?;
                    self.module.class_values.set(true);
                    // An exception of any class may be the one.
                    if let Some(&base) = self.module.class_index.get("BaseException") {
                        for k in self.module.class_range(base) {
                            self.class_value(k, span)?;
                        }
                    }
                    return Ok(Val {
                        node: call(CLASS_OF_HOOK, vec![v], Ty::Object, span),
                        ty: Ty::Object,
                    });
                }
                // `type(x)` compared with a value: an instance's class as
                // the value its name is, anything else's type by name.
                crate::widen::WIDENED => {
                    let v = self.expr(&args[0])?;
                    let wide = crate::widen::widened(v.ty);
                    return Ok(Val {
                        node: self.coerce(v, wide),
                        ty: wide,
                    });
                }
                crate::sugar::ITER_OF => {
                    let v = self.expr(&args[0])?;
                    return Ok(match v.ty {
                        Ty::Object | Ty::Int | Ty::Float | Ty::Bool | Ty::None => {
                            let x = self.coerce(v, Ty::Object);
                            let source = Val {
                                node: call("zb_iter_open", vec![x], Ty::Object, span),
                                ty: Ty::Object,
                            };
                            self.guard(source, span)
                        }
                        _ => v,
                    });
                }
                "__type_of__" => {
                    let v = self.expr(&args[0])?;
                    let mut pre = Vec::new();
                    let boxed = Val {
                        node: self.coerce(v, Ty::Object),
                        ty: Ty::Object,
                    };
                    let x = self.hold(boxed, &mut pre, span).node;
                    self.hoisted.extend(pre);
                    self.module.class_values.set(true);
                    let name = Val {
                        node: call("zb_any_type", vec![x.clone()], Ty::Str, span),
                        ty: Ty::Str,
                    };
                    let picked = node(
                        TypedExpression::If(TypedIfExpr {
                            condition: Box::new(call(
                                "zb_any_is_instance",
                                vec![x.clone()],
                                Ty::Bool,
                                span,
                            )),
                            then_branch: Box::new(call(CLASS_OF_HOOK, vec![x], Ty::Object, span)),
                            else_branch: Box::new(self.coerce(name, Ty::Object)),
                        }),
                        Ty::Object,
                        span,
                    );
                    return Ok(Val {
                        node: picked,
                        ty: Ty::Object,
                    });
                }
                "__class_text__" => {
                    let v = self.expr(&args[0])?;
                    let node = self.class_text(v, span);
                    return Ok(Val { node, ty: Ty::Str });
                }
                "__signature__" => {
                    self.module.signature_reads.set(true);
                    let v = self.expr_as(&args[0], Ty::Object)?;
                    return Ok(Val {
                        node: call(SIGNATURE_HOOK, vec![v], Ty::Object, span),
                        ty: Ty::Object,
                    });
                }
                "__import__" if !args.is_empty() => {
                    let module = self.expr_as(&args[0], Ty::Str)?;
                    let v = Val {
                        node: call("zb_foreign_module", vec![module], Ty::Object, span),
                        ty: Ty::Object,
                    };
                    let guarded = self.guard(v, span);
                    return Ok(Val {
                        node: guarded.node,
                        ty,
                    });
                }
                "repr" => {
                    let v = self.expr(&args[0])?;
                    let node = self.repr_of(v);
                    return Ok(Val { node, ty: Ty::Str });
                }
                // `hex`, `oct`, `bin`: the alternate form of the base.
                "hex" | "oct" | "bin" if args.len() == 1 => {
                    let v = self.expr(&args[0])?;
                    let v = if v.ty == Ty::Object {
                        let node = call("zb_wide_whole", vec![v.node], Ty::Object, span);
                        self.guard(Val { node, ty: v.ty }, span)
                    } else {
                        Val {
                            node: self.coerce(v, Ty::Int),
                            ty: Ty::Int,
                        }
                    };
                    let spec = crate::format::parse_spec(match name {
                        "hex" => "#x",
                        "oct" => "#o",
                        _ => "#b",
                    })
                    .expect("a fixed spec parses");
                    return Ok(Val {
                        node: self.format(v, &spec, span),
                        ty: Ty::Str,
                    });
                }
                "bytes" => return self.bytes_call(args, c, span),
                "open" => return self.open_call(c, span),
                "eval" => return self.eval_call(args, c, span),
                "int" => {
                    let v = self.expr_num(&args[0])?;
                    if ty == Ty::Object && !matches!(v.ty, Ty::Class(_)) {
                        let v = self.coerce(v, Ty::Object);
                        return Ok(Val {
                            node: call("zb_wide_int", vec![v], Ty::Object, span),
                            ty,
                        });
                    }
                    if let Ty::Num(_) = v.ty
                        && let Some(node) = self.num_int(v.clone(), span)
                    {
                        return Ok(Val { node, ty: Ty::Int });
                    }
                    let v = self.boxed_num(v);
                    let node = match v.ty {
                        Ty::Int => v.node,
                        Ty::Bool => cast(v.node, Ty::Int, span),
                        Ty::Float => self.int_of_float(v.node, span),
                        Ty::Str => call("zb_int_of_str", vec![v.node], Ty::Int, span),
                        // An instance answers through `__int__`.
                        Ty::Class(k) => {
                            let method = self.number_method(k as usize, "__int__");
                            match self.dunder(k as usize, method, v.node, vec![], span) {
                                Some(r) if ty == Ty::Object => {
                                    let node = self.coerce(r, ty);
                                    return Ok(Val { node, ty });
                                }
                                Some(r) => self.coerce(r, Ty::Int),
                                None => {
                                    return Err(crate::diagnostics::no_protocol(
                                        &self.module.classes[k as usize].name,
                                        "__int__",
                                        span,
                                    ));
                                }
                            }
                        }
                        _ => {
                            let v = self.coerce(v, Ty::Object);
                            call("zb_any_int", vec![v], Ty::Int, span)
                        }
                    };
                    return Ok(Val { node, ty: Ty::Int });
                }
                "float" => {
                    let v = self.expr_num(&args[0])?;
                    if let Ty::Num(m) = v.ty
                        && m & !(Ty::NUM_BOOL | Ty::NUM_INT | Ty::NUM_FLOAT) == 0
                    {
                        let node = self.coerce(v, Ty::Float);
                        return Ok(Val {
                            node,
                            ty: Ty::Float,
                        });
                    }
                    let v = self.boxed_num(v);
                    let node = match v.ty {
                        Ty::Float => v.node,
                        Ty::Bool | Ty::Int => cast(v.node, Ty::Float, span),
                        Ty::Str => call("zb_float_of_str", vec![v.node], Ty::Float, span),
                        Ty::Class(k) => {
                            let method = self.number_method(k as usize, "__float__");
                            match self.dunder(k as usize, method, v.node, vec![], span) {
                                Some(r) => self.coerce(r, Ty::Float),
                                None => {
                                    return Err(crate::diagnostics::no_protocol(
                                        &self.module.classes[k as usize].name,
                                        "__float__",
                                        span,
                                    ));
                                }
                            }
                        }
                        _ => {
                            let v = self.coerce(v, Ty::Object);
                            call("zb_any_float", vec![v], Ty::Float, span)
                        }
                    };
                    return Ok(Val {
                        node,
                        ty: Ty::Float,
                    });
                }
                "bool" => {
                    let node = if args.is_empty() {
                        node(
                            TypedExpression::Literal(TypedLiteral::Bool(false)),
                            Ty::Bool,
                            span,
                        )
                    } else {
                        let v = self.expr(&args[0])?;
                        self.truthy(v)
                    };
                    return Ok(Val { node, ty: Ty::Bool });
                }
                "input" if args.len() <= 1 => {
                    let node = match args.first() {
                        None => call("zb_read_line", Vec::new(), Ty::Str, span),
                        Some(p) => {
                            let prompt = self.expr(p)?;
                            let prompt = self.str_of(prompt);
                            call("zb_input", vec![prompt], Ty::Str, span)
                        }
                    };
                    return Ok(Val { node, ty: Ty::Str });
                }
                "isinstance" if args.len() == 2 => {
                    let v = self.expr(&args[0])?;
                    // The answer may not read the value, which is still
                    // evaluated.
                    let v = self.hold_unless_plain(v, &args[0], span);
                    return self.isinstance(v, &args[1], span);
                }
                "issubclass" if args.len() == 2 && keywords.is_empty() => {
                    let Some(answer) = self.static_subclass(&args[0], &args[1]) else {
                        let class = self.expr_as(&args[0], Ty::Object)?;
                        let of = self.expr_as(&args[1], Ty::Object)?;
                        self.module.class_tests.set(true);
                        let tested = Val {
                            node: call(SUBCLASS_HOOK, vec![class, of], Ty::Bool, span),
                            ty: Ty::Bool,
                        };
                        return Ok(self.guard(tested, span));
                    };
                    return Ok(Val {
                        node: node(
                            TypedExpression::Literal(TypedLiteral::Bool(answer)),
                            Ty::Bool,
                            span,
                        ),
                        ty: Ty::Bool,
                    });
                }
                "callable" if args.len() == 1 && keywords.is_empty() => {
                    // A function, class or builtin named is callable
                    // without being read.
                    if let py::Expr::Name(n) = &args[0]
                        && !self.is_variable(n.id.as_str())
                        && (self.module.funcs.contains_key(n.id.as_str())
                            || self.module.class_index.contains_key(n.id.as_str())
                            || types::builtin_index(n.id.as_str()).is_some())
                    {
                        return Ok(Val {
                            node: node(
                                TypedExpression::Literal(TypedLiteral::Bool(true)),
                                Ty::Bool,
                                span,
                            ),
                            ty: Ty::Bool,
                        });
                    }
                    let v = self.expr(&args[0])?;
                    return self.callable(v, span);
                }
                "hasattr" | "getattr" | "setattr"
                    if keywords.is_empty()
                        && matches!(args.get(1), Some(py::Expr::StringLiteral(_)))
                        && match name {
                            "hasattr" => args.len() == 2,
                            "getattr" => (2..=3).contains(&args.len()),
                            _ => args.len() == 3,
                        } =>
                {
                    return self.attribute_builtin(name, args, span);
                }
                "hasattr" | "getattr" | "setattr"
                    if keywords.is_empty()
                        && match name {
                            "hasattr" => args.len() == 2,
                            "getattr" => (2..=3).contains(&args.len()),
                            _ => args.len() == 3,
                        } =>
                {
                    self.module.named_attrs.set(true);
                    let mut given = vec![
                        self.expr_as(&args[0], Ty::Object)?,
                        self.expr_as(&args[1], Ty::Str)?,
                    ];
                    if let Some(last) = args.get(2) {
                        given.push(self.expr_as(last, Ty::Object)?);
                    }
                    let ret = match name {
                        "hasattr" => Ty::Bool,
                        "setattr" => Ty::None,
                        _ => Ty::Object,
                    };
                    let v = Val {
                        node: call(&named_attr_hook(name, args.len()), given, ret, span),
                        ty: ret,
                    };
                    return Ok(self.guard(v, span));
                }
                "next" if !args.is_empty() && args.len() <= 2 => {
                    let g = self.expr(&args[0])?;
                    // An iterator class gives its next item, or raises
                    // what its `__next__` does.
                    if args.len() == 1
                        && let Ty::Class(k) = g.ty
                        && self.module.method_sig(k as usize, "__next__").is_some()
                    {
                        let g = self.checked_instance_as(
                            g,
                            "TypeError",
                            "'NoneType' object is not an iterator",
                            span,
                        );
                        let Some(item) =
                            self.dunder(k as usize, "__next__", g.node, Vec::new(), span)
                        else {
                            return unsupported(
                                "next() of an iterator whose __next__ takes arguments",
                                c,
                            );
                        };
                        return Ok(item);
                    }
                    let Ty::Gen(k) = g.ty else {
                        let mut given = vec![self.coerce(g, Ty::Object)];
                        if let Some(default) = args.get(1) {
                            given.push(self.expr_as(default, Ty::Object)?);
                        }
                        let arity = given.len() - 1;
                        self.module
                            .dyn_methods
                            .borrow_mut()
                            .insert(("__next__".to_string(), arity));
                        let item = Val {
                            node: call(&callm_name("__next__", arity), given, Ty::Object, span),
                            ty: Ty::Object,
                        };
                        return Ok(self.guard(item, span));
                    };
                    let default = match args.get(1) {
                        Some(d) => Some(self.expr_as(d, Ty::Object)?),
                        None => None,
                    };
                    return Ok(self.next_of(g.node, k, default, span));
                }
                "len" => {
                    // The size of a set's intersection with or difference
                    // from another, without making it.
                    if let py::Expr::BinOp(b) = &args[0]
                        && matches!(b.op, py::Operator::BitAnd | py::Operator::Sub)
                        && let Ty::Set(_) = self.ty_of(&b.left)
                        && let (l, r) = (
                            self.ty_of(&b.left).settled(),
                            self.ty_of(&b.right).settled(),
                        )
                        && (matches!(r, Ty::Set(_)) && tables::same_store(l, r)
                            || r == Ty::Object && tables::set_stored(l) != Ty::Object)
                    {
                        let left = self.expr(&b.left)?;
                        let right = self.expr(&b.right)?;
                        let op = if b.op == py::Operator::BitAnd {
                            "and"
                        } else {
                            "sub"
                        };
                        return Ok(Val {
                            node: self.set_arith_len(op, left, right, span),
                            ty: Ty::Int,
                        });
                    }
                    let v =
                        self.expr_list_read(&args[0], "object of type 'NoneType' has no len()")?;
                    let node = match v.ty {
                        Ty::Str => call("zb_str_chars_len", vec![v.node], Ty::Int, span),
                        Ty::Bytes => call("zb_str_len", vec![v.node], Ty::Int, span),
                        Ty::List(_) | Ty::TupleOf(_) => {
                            method_call(v.node, "len", vec![], Ty::Int, span)
                        }
                        // A shape's length is its arity.
                        Ty::Tuple(k) => Self::after_none(
                            v.node,
                            int_lit(types::tuple_shape(k).len() as i64, span),
                            Ty::Int,
                        ),
                        Ty::Set(_) | Ty::Dict(_) => self.table_len(v, span),
                        Ty::Class(k) => {
                            match self.dunder(k as usize, "__len__", v.node, vec![], span) {
                                Some(r) => self.coerce(r, Ty::Int),
                                None => {
                                    return Err(crate::diagnostics::no_protocol(
                                        &self.module.classes[k as usize].name,
                                        "__len__",
                                        span,
                                    ));
                                }
                            }
                        }
                        _ => {
                            let o = self.coerce(v, Ty::Object);
                            call("zb_any_len", vec![o], Ty::Int, span)
                        }
                    };
                    return Ok(Val { node, ty: Ty::Int });
                }
                // `ord` of a one-character string, `chr` of a code point.
                "ord" if args.len() == 1 => {
                    let v = self.expr(&args[0])?;
                    let ok = match v.ty {
                        // One byte's value.
                        Ty::Bytes => Val {
                            node: call("zb_bytes_ord", vec![v.node], Ty::Int, span),
                            ty: Ty::Int,
                        },
                        Ty::Object => Val {
                            node: call("zb_any_ord", vec![v.node], Ty::Int, span),
                            ty: Ty::Int,
                        },
                        _ => {
                            let s = self.coerce(v, Ty::Str);
                            Val {
                                node: call("zb_str_ord", vec![s], Ty::Int, span),
                                ty: Ty::Int,
                            }
                        }
                    };
                    return Ok(self.guard(ok, span));
                }
                // `hash(x)`: the hash a table keys by.
                "hash" if args.len() == 1 => {
                    let v = self.expr(&args[0])?;
                    // A set's box does not say it is not a frozenset.
                    if let Some(name) = tables::hashless(v.ty) {
                        let message = format!("unhashable type: '{name}'");
                        let node =
                            self.raised_value(vec![v.node], "TypeError", &message, Ty::Int, span);
                        return Ok(Val { node, ty: Ty::Int });
                    }
                    let o = self.coerce(v, Ty::Object);
                    let ok = Val {
                        node: call("zb_hash_builtin", vec![o], Ty::Int, span),
                        ty: Ty::Int,
                    };
                    return Ok(self.guard(ok, span));
                }
                "id" if args.len() == 1 => {
                    let x = self.expr_as(&args[0], Ty::Object)?;
                    return Ok(Val {
                        node: call("zb_any_id", vec![x], Ty::Int, span),
                        ty: Ty::Int,
                    });
                }
                "chr" if args.len() == 1 => {
                    let v = self.expr(&args[0])?;
                    let code = self.coerce(v, Ty::Int);
                    let ok = Val {
                        node: call("zb_str_chr", vec![code], Ty::Str, span),
                        ty: Ty::Str,
                    };
                    return Ok(self.guard(ok, span));
                }
                // `range` as a value is the list of its numbers.
                "range" if !args.is_empty() && args.len() <= 3 => {
                    let mut bounds = Vec::new();
                    for a in args {
                        bounds.push(self.expr_as(a, Ty::Int)?);
                    }
                    let (start, stop, step) = match bounds.len() {
                        1 => (int_lit(0, span), bounds.remove(0), int_lit(1, span)),
                        2 => {
                            let stop = bounds.remove(1);
                            (bounds.remove(0), stop, int_lit(1, span))
                        }
                        _ => {
                            let step = bounds.remove(2);
                            let stop = bounds.remove(1);
                            (bounds.remove(0), stop, step)
                        }
                    };
                    return Ok(Val {
                        node: call(
                            "zb_list_range",
                            vec![start, stop, step],
                            Ty::List(Elem::Int),
                            span,
                        ),
                        ty: Ty::List(Elem::Int),
                    });
                }
                "sum" if args.len() == 1 || args.len() == 2 => {
                    let v = self.consumed(&args[0], span)?;
                    let v = self.tuple_as_list(v);
                    // Bytes sum as their values.
                    let v = if v.ty == Ty::Bytes {
                        Val {
                            node: self.coerce(v, Ty::List(Elem::Int)),
                            ty: Ty::List(Elem::Int),
                        }
                    } else {
                        v
                    };
                    let (node, sum_ty) = match v.ty {
                        Ty::List(e @ (Elem::Int | Elem::Float)) => {
                            (call(&list_fn("sum", e), vec![v.node], e.ty(), span), e.ty())
                        }
                        // Added in turn to what it starts from.
                        _ => {
                            let xs = self.iterable(v, span);
                            let xs = self.hold_ahead(
                                Val {
                                    node: xs,
                                    ty: Ty::List(Elem::Object),
                                },
                                span,
                            );
                            let start = match args.get(1) {
                                Some(start) => self.expr_as(start, Ty::Object)?,
                                None => self.coerce(
                                    Val {
                                        node: int_lit(0, span),
                                        ty: Ty::Int,
                                    },
                                    Ty::Object,
                                ),
                            };
                            let total = Val {
                                node: call(
                                    "zb_list_sum_any",
                                    vec![xs.node, start],
                                    Ty::Object,
                                    span,
                                ),
                                ty: Ty::Object,
                            };
                            return Ok(Val {
                                node: self.coerce(total, ty),
                                ty,
                            });
                        }
                    };
                    // `sum(xs, start)` is `start + sum(xs)`.
                    let total = match args.get(1) {
                        None => Val { node, ty: sum_ty },
                        Some(start) => {
                            let mut statements = Vec::new();
                            let total = self.hold(Val { node, ty: sum_ty }, &mut statements, span);
                            self.hoisted.extend(statements);
                            let start = self.expr(start)?;
                            self.arithmetic(py::Operator::Add, start, total, &args[0], span)?
                        }
                    };
                    return Ok(Val {
                        node: self.coerce(total, ty),
                        ty,
                    });
                }
                "min" | "max" => {
                    // The least of a set of small ints is the lowest bit
                    // of its mask.
                    if name == "min"
                        && args.len() == 1
                        && let Ty::Set(_) = self.ty_of(&args[0])
                        && tables::set_stored(self.ty_of(&args[0]).settled()) == Ty::Int
                    {
                        let v = self.expr(&args[0])?;
                        let least = Val {
                            node: call(&tables::set_fn("min", v.ty), vec![v.node], Ty::Int, span),
                            ty: Ty::Int,
                        };
                        let least = self.checked(least);
                        return Ok(Val {
                            node: self.coerce(least, ty),
                            ty,
                        });
                    }
                    // Several ints, or several floats, are compared in
                    // turn: the first least (or greatest) is kept, as the
                    // builtin keeps it.
                    if args.len() >= 2
                        && matches!(ty, Ty::Int | Ty::Float)
                        && args.iter().all(|a| self.ty_of(a) == ty)
                    {
                        let op = if name == "min" {
                            BinaryOp::Lt
                        } else {
                            BinaryOp::Gt
                        };
                        let mut best: Option<Node> = None;
                        for a in args.iter() {
                            let v = self.expr_as(a, ty)?;
                            let mut held = Vec::new();
                            let v = self.hold(Val { node: v, ty }, &mut held, span).node;
                            self.hoisted.append(&mut held);
                            best = Some(match best {
                                None => v,
                                Some(b) => {
                                    let pick = node(
                                        TypedExpression::If(TypedIfExpr {
                                            condition: Box::new(binary(
                                                op,
                                                v.clone(),
                                                b.clone(),
                                                Ty::Bool,
                                                span,
                                            )),
                                            then_branch: Box::new(v),
                                            else_branch: Box::new(b),
                                        }),
                                        ty,
                                        span,
                                    );
                                    self.hold(Val { node: pick, ty }, &mut held, span).node
                                }
                            });
                            self.hoisted.append(&mut held);
                        }
                        return Ok(Val {
                            node: best.expect("two or more arguments"),
                            ty,
                        });
                    }
                    // Several arguments are the one-argument form over a
                    // list of them.
                    let list = if args.len() == 1 {
                        let v = self.consumed(&args[0], span)?;
                        self.tuple_as_list(v)
                    } else {
                        let mut items = Vec::with_capacity(args.len());
                        for a in args.iter() {
                            items.push(self.expr(a)?);
                        }
                        let elem = Elem::of(ty);
                        Val {
                            node: self.list_of(items, elem, span),
                            ty: Ty::List(elem),
                        }
                    };
                    let list = match list.ty {
                        Ty::List(_) => list,
                        _ => {
                            let e = Elem::Object;
                            Val {
                                node: self.iterable(list, span),
                                ty: Ty::List(e),
                            }
                        }
                    };
                    let Ty::List(e) = list.ty else { unreachable!() };
                    let node = elem_call(name, e, vec![list.node], span);
                    let v = Val { node, ty: e.ty() };
                    return Ok(Val {
                        node: self.coerce(v, ty),
                        ty,
                    });
                }
                "dict" => {
                    // The shape is what inference gave the call.
                    let dict_ty = match ty {
                        Ty::Dict(_) => ty.settled(),
                        _ => types::dynamic_dict(),
                    };
                    // Pairs a comprehension yields are the comprehension
                    // of the dict itself.
                    if let Some((generators, py::Expr::Tuple(pair))) =
                        args.first().and_then(|a| match a {
                            py::Expr::Generator(g) => Some((&g.generators, &*g.elt)),
                            py::Expr::ListComp(l) => Some((&l.generators, &*l.elt)),
                            _ => None,
                        })
                        && pair.elts.len() == 2
                        && !pair.elts.iter().any(|e| matches!(e, py::Expr::Starred(_)))
                    {
                        let value = self.comprehension(
                            generators,
                            Produce::Dict(dict_ty, &pair.elts[0], &pair.elts[1]),
                            span,
                        )?;
                        return Ok(value);
                    }
                    let node = match args.first() {
                        None => self.new_table(dict_ty, span),
                        Some(a) => {
                            let v = self.consumed(a, span)?;
                            match v.ty {
                                Ty::Dict(_) if tables::same_store(v.ty, dict_ty) => call(
                                    &tables::dict_fn("copy", dict_ty),
                                    vec![v.node],
                                    dict_ty,
                                    span,
                                ),
                                Ty::Dict(_) => self.convert_table(v, dict_ty, span),
                                // A mapping class gives its pairs.
                                Ty::Class(k)
                                    if self.module.method_sig(k as usize, "items").is_some() =>
                                {
                                    let boxed = self.coerce(v, Ty::Object);
                                    let items = self.mapping_items(boxed, span);
                                    let library = types::dynamic_dict();
                                    let pairs = Val {
                                        node: call(
                                            "zb_dict_from_tuples",
                                            vec![items],
                                            library,
                                            span,
                                        ),
                                        ty: library,
                                    };
                                    self.convert_table(pairs, dict_ty, span)
                                }
                                // A dynamic value is a dict, a mapping object
                                // or a sequence of pairs.
                                Ty::Object => {
                                    let library = types::dynamic_dict();
                                    let node = if self.has_method_named("items") {
                                        let mut pre = Vec::new();
                                        let held = self.hold(v, &mut pre, span);
                                        let items = self.mapping_items(held.node.clone(), span);
                                        let mapped =
                                            call("zb_dict_from_tuples", vec![items], library, span);
                                        let plain = call(
                                            "zb_dict_from_any",
                                            vec![held.node.clone()],
                                            library,
                                            span,
                                        );
                                        let picked = node(
                                            TypedExpression::If(TypedIfExpr {
                                                condition: Box::new(call(
                                                    "zb_any_is_instance",
                                                    vec![held.node],
                                                    Ty::Bool,
                                                    span,
                                                )),
                                                then_branch: Box::new(mapped),
                                                else_branch: Box::new(plain),
                                            }),
                                            library,
                                            span,
                                        );
                                        Self::block_value(pre, picked, library, span)
                                    } else {
                                        call("zb_dict_from_any", vec![v.node], library, span)
                                    };
                                    let made = Val { node, ty: library };
                                    self.convert_table(made, dict_ty, span)
                                }
                                // Anything else is a sequence of pairs.
                                _ => {
                                    let items = self.iterable(v, span);
                                    let library = types::dynamic_dict();
                                    let pairs = Val {
                                        node: call(
                                            "zb_dict_from_tuples",
                                            vec![items],
                                            library,
                                            span,
                                        ),
                                        ty: library,
                                    };
                                    self.convert_table(pairs, dict_ty, span)
                                }
                            }
                        }
                    };
                    return Ok(Val { node, ty: dict_ty });
                }
                "set" | "frozenset" => {
                    let set_ty = match ty {
                        Ty::Set(_) => ty.settled(),
                        _ => types::dynamic_set(name == "frozenset"),
                    };
                    let node = match args.first() {
                        None => self.new_table(set_ty, span),
                        // Its elements go straight into the set, as a set
                        // comprehension's do.
                        Some(py::Expr::Generator(g)) => {
                            self.comprehension(&g.generators, Produce::Set(set_ty, &g.elt), span)?
                                .node
                        }
                        Some(a) => {
                            let v = self.consumed(a, span)?;
                            self.set_from(v, set_ty, span)
                        }
                    };
                    return Ok(Val { node, ty: set_ty });
                }
                "tuple" if matches!(ty, Ty::Tuple(_)) => {
                    let v = self.expr(&args[0])?;
                    return Ok(Val {
                        node: self.coerce(v, ty),
                        ty,
                    });
                }
                // The list of the elements, made here: a comprehension's
                // own, else a copy, since the tuple is a snapshot.
                "tuple" if let Ty::TupleOf(e) = ty => {
                    let list = Ty::List(e);
                    let node = match &args[0] {
                        py::Expr::Generator(g) => {
                            self.comprehension(&g.generators, Produce::List(e, &g.elt), span)?
                                .node
                        }
                        py::Expr::ListComp(_) => {
                            let v = self.expr(&args[0])?;
                            self.coerce(v, list)
                        }
                        other => {
                            let v = self.consumed(other, span)?;
                            // A tuple of it is the tuple itself.
                            if self.typer().expr_num(other) == ty {
                                return Ok(Val { node: v.node, ty });
                            }
                            let v = Val {
                                node: self.coerce(v, list),
                                ty: list,
                            };
                            call(&list_fn("copy", e), vec![v.node], list, span)
                        }
                    };
                    return Ok(Val { node, ty });
                }
                "sorted" | "reversed" | "list" | "tuple" => {
                    let target_elem = match ty {
                        Ty::List(e) => e,
                        _ => Elem::Object,
                    };
                    // A comprehension's list is made here and named by
                    // nothing else, so it is the fresh list itself.
                    let fresh = matches!(
                        args.first(),
                        Some(py::Expr::Generator(_) | py::Expr::ListComp(_))
                    );
                    let source = match args.first() {
                        None => {
                            let empty = self.list_of(Vec::new(), target_elem, span);
                            Val {
                                node: empty,
                                ty: Ty::List(target_elem),
                            }
                        }
                        Some(py::Expr::Call(rc)) if types::is_name(&rc.func, "range") => {
                            let (start, stop, step) = match rc.arguments.args.as_ref() {
                                [end] => (
                                    int_lit(0, span),
                                    self.expr_as(end, Ty::Int)?,
                                    int_lit(1, span),
                                ),
                                [a, b] => (
                                    self.expr_as(a, Ty::Int)?,
                                    self.expr_as(b, Ty::Int)?,
                                    int_lit(1, span),
                                ),
                                [a, b, c2] => (
                                    self.expr_as(a, Ty::Int)?,
                                    self.expr_as(b, Ty::Int)?,
                                    self.expr_as(c2, Ty::Int)?,
                                ),
                                _ => {
                                    return unsupported(
                                        "range() with more than three arguments",
                                        rc,
                                    );
                                }
                            };
                            Val {
                                node: call(
                                    "zb_list_range",
                                    vec![start, stop, step],
                                    Ty::List(Elem::Int),
                                    span,
                                ),
                                ty: Ty::List(Elem::Int),
                            }
                        }
                        // A tuple holds dynamic values: the elements are
                        // made as such.
                        Some(py::Expr::Generator(g)) if name == "tuple" => self.comprehension(
                            &g.generators,
                            Produce::List(Elem::Object, &g.elt),
                            span,
                        )?,
                        Some(a) => {
                            let v = self.consumed(a, span)?;
                            match v.ty {
                                // An array's elements as the numbers they
                                // read as; the copy below is then a list.
                                Ty::List(Elem::Array(c)) => {
                                    let wide = Ty::List(Elem::listed(c.item()));
                                    let node = self.coerce(v, wide);
                                    Val { node, ty: wide }
                                }
                                Ty::List(_) => v,
                                // A tuple's elements as the list the
                                // result is typed as.
                                Ty::Tuple(_) => {
                                    let node = self.coerce(v, Ty::List(target_elem));
                                    Val {
                                        node,
                                        ty: Ty::List(target_elem),
                                    }
                                }
                                Ty::Set(_) | Ty::Dict(_) => self.table_items(v, span),
                                Ty::Gen(_) => {
                                    let node = self.coerce(v, Ty::List(Elem::Object));
                                    Val {
                                        node,
                                        ty: Ty::List(Elem::Object),
                                    }
                                }
                                Ty::Str => Val {
                                    node: call(
                                        "zb_str_chars",
                                        vec![v.node],
                                        Ty::List(Elem::Str),
                                        span,
                                    ),
                                    ty: Ty::List(Elem::Str),
                                },
                                Ty::Bytes => Val {
                                    node: call(
                                        "zb_bytes_to_list",
                                        vec![v.node],
                                        Ty::List(Elem::Int),
                                        span,
                                    ),
                                    ty: Ty::List(Elem::Int),
                                },
                                _ => {
                                    let o = self.coerce(v, Ty::Object);
                                    self.checked(Val {
                                        node: call(
                                            "zb_any_iter",
                                            vec![o],
                                            Ty::List(Elem::Object),
                                            span,
                                        ),
                                        ty: Ty::List(Elem::Object),
                                    })
                                }
                            }
                        }
                    };
                    // A tuple holds dynamic values: a typed source is
                    // boxed into a fresh list first.
                    let boxes = name == "tuple"
                        || source.ty == Ty::List(Elem::Int) && Elem::of(Ty::Int) != Elem::Int;
                    let source = if boxes && source.ty != Ty::List(Elem::Object) {
                        let node = self.coerce(source, Ty::List(Elem::Object));
                        Val {
                            node,
                            ty: Ty::List(Elem::Object),
                        }
                    } else {
                        source
                    };
                    let Ty::List(e) = source.ty else {
                        unreachable!()
                    };
                    // Every form returns a fresh list.
                    let mut statements = Vec::new();
                    let copy = if fresh {
                        source.node
                    } else {
                        call(&list_fn("copy", e), vec![source.node], Ty::List(e), span)
                    };
                    let held = self.hold(
                        Val {
                            node: copy,
                            ty: Ty::List(e),
                        },
                        &mut statements,
                        span,
                    );
                    let op = match name {
                        "sorted" => Some("sort"),
                        "reversed" => Some("reverse"),
                        _ => None,
                    };
                    if let Some(op) = op {
                        statements.push(TypedNode::new(
                            TypedStatement::Expression(Box::new(call(
                                &list_fn(op, e),
                                vec![held.node.clone()],
                                Ty::None,
                                span,
                            ))),
                            Type::Unknown,
                            span,
                        ));
                    }
                    // A tuple of a length only the runtime knows is a
                    // boxed tuple.
                    let (value, result_ty) = if name == "tuple" {
                        (
                            call("zb_box_tuple", vec![held.node], Ty::Object, span),
                            Ty::Object,
                        )
                    } else {
                        (held.node, Ty::List(e))
                    };
                    return Ok(Val {
                        node: self.value_after_calls(statements, value, result_ty, span),
                        ty: result_ty,
                    });
                }
                "divmod" if args.len() == 2 => {
                    let a = self.expr(&args[0])?;
                    let b = self.expr(&args[1])?;
                    if a.ty == Ty::Object
                        && b.ty == Ty::Object
                        && ty.tuple_elems().as_deref() == Some(&[Ty::Object, Ty::Object])
                    {
                        return Ok(Val {
                            node: call("zb_any_divmod", vec![a.node, b.node], ty, span),
                            ty,
                        });
                    }
                    // Both operands are held before either operation, and
                    // what the operations hoist follows them.
                    let mut statements = Vec::new();
                    let a = self.hold(a, &mut statements, span);
                    let b = self.hold(b, &mut statements, span);
                    self.hoisted.extend(statements);
                    let q = self.arithmetic(
                        py::Operator::FloorDiv,
                        Val {
                            node: a.node.clone(),
                            ty: a.ty,
                        },
                        Val {
                            node: b.node.clone(),
                            ty: b.ty,
                        },
                        &args[1],
                        span,
                    )?;
                    let r = self.arithmetic(py::Operator::Mod, a, b, &args[1], span)?;
                    // The pair, of the shape inference gave it.
                    let pair = match ty.tuple_elems() {
                        Some(shape) if shape.len() == 2 => Val {
                            node: self.tuple_of_items(vec![q, r], ty, span),
                            ty,
                        },
                        _ => {
                            let list = self.list_of(vec![q, r], Elem::Object, span);
                            Val {
                                node: call("zb_box_tuple", vec![list], Ty::Object, span),
                                ty: Ty::Object,
                            }
                        }
                    };
                    return Ok(pair);
                }
                "pow" if args.len() == 3 && ty == Ty::Object => {
                    let a = self.expr_as(&args[0], Ty::Object)?;
                    let b = self.expr_as(&args[1], Ty::Object)?;
                    let m = self.expr_as(&args[2], Ty::Object)?;
                    return Ok(Val {
                        node: call("zb_wide_powmod", vec![a, b, m], ty, span),
                        ty,
                    });
                }
                "pow" if args.len() == 3 => {
                    let a = self.expr_as(&args[0], Ty::Int)?;
                    let b = self.expr_as(&args[1], Ty::Int)?;
                    let m = self.expr_as(&args[2], Ty::Int)?;
                    let v = Val {
                        node: call("zb_int_pow_mod", vec![a, b, m], Ty::Int, span),
                        ty: Ty::Int,
                    };
                    return Ok(Val {
                        node: self.coerce(v, ty),
                        ty,
                    });
                }
                "pow" if args.len() == 2 => {
                    let a = self.expr(&args[0])?;
                    let b = self.expr(&args[1])?;
                    return self.arithmetic(py::Operator::Pow, a, b, &args[1], span);
                }
                "round"
                    if let Ty::Class(k) = self.ty_of(&args[0])
                        && self.module.method_owner(k as usize, "__round__").is_some() =>
                {
                    // As the method call it is, which fills in defaults.
                    let mut asked = c.clone();
                    let mut given = std::mem::take(&mut asked.arguments.args).into_iter();
                    asked.func = Box::new(py::Expr::Attribute(py::ExprAttribute {
                        node_index: Default::default(),
                        range: c.range(),
                        value: Box::new(given.next().expect("an argument to round")),
                        attr: py::Identifier::new("__round__", c.range()),
                        ctx: py::ExprContext::Load,
                    }));
                    asked.arguments.args = given.collect();
                    return self.expr_unchecked(&py::Expr::Call(asked));
                }
                "round"
                    if self.ty_of(&args[0]) == Ty::Object
                        && self.module.defines_method("__round__") =>
                {
                    let receiver = self.expr(&args[0])?;
                    return self.dynamic_method(receiver, "__round__", &args[1..], span);
                }
                "round" => {
                    let v = self.expr(&args[0])?;
                    let node = match (v.ty, args.len()) {
                        (Ty::Int, 1) => v.node,
                        (Ty::Float | Ty::Bool, 1) if ty != Ty::Object => {
                            let f = self.coerce(v, Ty::Float);
                            call("zb_round_half_even", vec![f], Ty::Int, span)
                        }
                        // With digits, the result keeps the argument's type:
                        // an int rounded to tens is an int.
                        (Ty::Int | Ty::Bool, 2) if ty == Ty::Int => {
                            let v = self.coerce(v, Ty::Int);
                            let n = self.expr_as(&args[1], Ty::Int)?;
                            let node = call("zb_round_int_digits", vec![v, n], ty, span);
                            return Ok(Val { node, ty });
                        }
                        (Ty::Int | Ty::Float | Ty::Bool, 2) if ty != Ty::Object => {
                            let f = self.coerce(v, Ty::Float);
                            let n = self.expr_as(&args[1], Ty::Int)?;
                            let r = call("zb_round_digits", vec![f, n], Ty::Float, span);
                            let r = Val {
                                node: r,
                                ty: Ty::Float,
                            };
                            return Ok(Val {
                                node: self.coerce(r, ty),
                                ty,
                            });
                        }
                        (_, 2) => {
                            let o = self.coerce(v, Ty::Object);
                            let n = self.expr_as(&args[1], Ty::Int)?;
                            call("zb_any_round_digits", vec![o, n], Ty::Object, span)
                        }
                        _ => {
                            let o = self.coerce(v, Ty::Object);
                            call("zb_any_round", vec![o], Ty::Object, span)
                        }
                    };
                    return Ok(Val {
                        node: self.coerce(
                            Val {
                                node,
                                ty: if ty == Ty::Object {
                                    Ty::Object
                                } else {
                                    Ty::Int
                                },
                            },
                            ty,
                        ),
                        ty,
                    });
                }
                "type" if args.len() == 1 => {
                    let v = self.expr(&args[0])?;
                    // The operand runs even where its type is known.
                    let v = if matches!(args[0], py::Expr::Name(_)) || args[0].is_literal_expr() {
                        v
                    } else {
                        let mut pre = Vec::new();
                        let held = self.hold(v, &mut pre, span);
                        self.hoisted.extend(pre);
                        held
                    };
                    let node = self.type_name_of(&v, span);
                    return Ok(Val { node, ty: Ty::Str });
                }
                "abs"
                    if let Ty::Class(k) = self.ty_of(&args[0])
                        && self.module.method_owner(k as usize, "__abs__").is_some() =>
                {
                    let v = self.expr(&args[0])?;
                    let this = self.checked_instance_as(
                        v,
                        "TypeError",
                        "bad operand type for abs(): 'NoneType'",
                        span,
                    );
                    return match self.dunder(k as usize, "__abs__", this.node, Vec::new(), span) {
                        Some(v) => Ok(v),
                        None => unsupported("abs() of an `__abs__` that takes arguments", c),
                    };
                }
                "abs" if args.len() == 1 && ty == Ty::Object => {
                    let o = self.expr_as(&args[0], Ty::Object)?;
                    return Ok(Val {
                        node: call("zb_any_abs", vec![o], Ty::Object, span),
                        ty: Ty::Object,
                    });
                }
                "abs" if ty != Ty::Object => {
                    let v = self.expr(&args[0])?;
                    let v_ty = if v.ty == Ty::Bool { Ty::Int } else { v.ty };
                    let x = self.coerce(v, v_ty);
                    let x = if v_ty == Ty::Int {
                        self.magnitude_fits(x, span)
                    } else {
                        x
                    };
                    let name = self.temp();
                    let zero = if v_ty == Ty::Float {
                        node(
                            TypedExpression::Literal(TypedLiteral::Float(0.0)),
                            Ty::Float,
                            span,
                        )
                    } else {
                        int_lit(0, span)
                    };
                    let pick = node(
                        TypedExpression::If(TypedIfExpr {
                            condition: Box::new(binary(
                                BinaryOp::Lt,
                                var(name, v_ty, span),
                                zero,
                                Ty::Bool,
                                span,
                            )),
                            then_branch: Box::new(node(
                                TypedExpression::Unary(TypedUnary {
                                    op: UnaryOp::Minus,
                                    operand: Box::new(var(name, v_ty, span)),
                                }),
                                v_ty,
                                span,
                            )),
                            else_branch: Box::new(var(name, v_ty, span)),
                        }),
                        v_ty,
                        span,
                    );
                    let block = node(
                        TypedExpression::Block(TypedBlock {
                            statements: vec![
                                TypedNode::new(
                                    TypedStatement::Let(TypedLet {
                                        name,
                                        ty: ir(v_ty),
                                        mutability: Mutability::Immutable,
                                        initializer: Some(Box::new(x)),
                                        span,
                                    }),
                                    Type::Unknown,
                                    span,
                                ),
                                TypedNode::new(
                                    TypedStatement::Expression(Box::new(pick)),
                                    Type::Unknown,
                                    span,
                                ),
                            ],
                            span,
                        }),
                        v_ty,
                        span,
                    );
                    return Ok(Val {
                        node: block,
                        ty: v_ty,
                    });
                }
                _ => {}
            }
        }
        // A call to a name nothing binds raises where the name is read,
        // before the arguments are.
        if let py::Expr::Name(n) = &*c.func
            && self.is_unbound(n.id.as_str())
        {
            let message = format!("name '{}' is not defined", n.id);
            let node = self.raised_value(Vec::new(), "NameError", &message, ty, span);
            return Ok(Val { node, ty });
        }
        unsupported(format!("calling `{}`", types::expr_kind(&c.func)), c)
    }

    /// `print(a, b, ...)`: each argument as `str()`, a space between,
    /// one line written.
    /// `try` / `except` / `else` / `finally`.
    ///
    /// The body runs in a loop of one pass that a pending exception
    /// breaks out of. After it, the handlers match the pending exception
    /// in order; the first match clears it and runs. `else` runs when
    /// nothing was raised, `finally` always, and whatever is still
    /// pending afterwards leaves the way the enclosing context does.
    fn try_stmt(&mut self, t: &py::StmtTry, span: Span, out: &mut Vec<Stmt>) -> Result<()> {
        if t.is_star {
            return unsupported("except*", t);
        }
        // The body's control flag and, when the function returns a
        // value, the slot a `return` inside the body parks it in.
        let flag = self.temp();
        out.push(TypedNode::new(
            TypedStatement::Let(TypedLet {
                name: flag,
                ty: ir(Ty::Int),
                mutability: Mutability::Mutable,
                initializer: Some(Box::new(int_lit(0, span))),
                span,
            }),
            Type::Unknown,
            span,
        ));
        let ret_slot = match self.placeholder(span) {
            Some(zero) => {
                let slot = self.temp();
                out.push(TypedNode::new(
                    TypedStatement::Let(TypedLet {
                        name: slot,
                        ty: ir(self.sig.ret),
                        mutability: Mutability::Mutable,
                        initializer: Some(Box::new(zero)),
                        span,
                    }),
                    Type::Unknown,
                    span,
                ));
                Some(slot)
            }
            None => None,
        };
        let redirected_before = self.redirected;
        self.redirected = false;
        self.try_ctls.push(TryCtl {
            flag,
            ret: ret_slot,
            loop_depth: 0,
        });
        self.escapes.push(Escape::Break);
        let mut body = Vec::new();
        self.in_handler_loop(|this| -> Result<()> {
            for s in &t.body {
                this.stmt(s, &mut body)?;
            }
            Ok(())
        })?;
        self.escapes.pop();
        self.try_ctls.pop();
        let body_redirected = self.redirected;
        self.redirected = redirected_before;
        body.push(TypedNode::new(
            TypedStatement::Break(None),
            Type::Unknown,
            span,
        ));
        out.push(one_pass(body, span));
        // Whether anything was raised, before a handler clears it.
        let raised = self.temp();
        let pending_now = self.pending(span);
        out.push(TypedNode::new(
            TypedStatement::Let(TypedLet {
                name: raised,
                ty: ir(Ty::Bool),
                mutability: Mutability::Immutable,
                initializer: Some(Box::new(pending_now)),
                span,
            }),
            Type::Unknown,
            span,
        ));
        // With a `finally`, the clauses run under the body's control as
        // well, in a pass of their own: a `return`, `break`, `continue`
        // or exception leaving a clause reaches `finally` first.
        let has_finally = !t.finalbody.is_empty();
        if has_finally {
            self.redirected = false;
            self.try_ctls.push(TryCtl {
                flag,
                ret: ret_slot,
                loop_depth: 0,
            });
            self.escapes.push(Escape::Break);
            for ctl in &mut self.handler_ctls {
                ctl.loop_depth += 1;
            }
        }
        // Handlers, first match wins. What matching hoists is computed
        // here, after the body, not before the statement.
        let mut chain: Option<Stmt> = None;
        let mut before_chain = Vec::new();
        for h in t.handlers.iter().rev() {
            let py::ExceptHandler::ExceptHandler(h) = h;
            let hspan = span_of(h);
            let outer_hoisted = std::mem::take(&mut self.hoisted);
            let matches = match h.type_.as_deref() {
                None => node(
                    TypedExpression::Literal(TypedLiteral::Bool(true)),
                    Ty::Bool,
                    hspan,
                ),
                Some(py::Expr::Tuple(classes)) => {
                    let mut any: Option<Node> = None;
                    for c in &classes.elts {
                        let this = self.exception_matches(c, hspan)?;
                        any = Some(match any {
                            None => this,
                            Some(prev) => binary(BinaryOp::Or, prev, this, Ty::Bool, hspan),
                        });
                    }
                    any.unwrap_or_else(|| {
                        node(
                            TypedExpression::Literal(TypedLiteral::Bool(false)),
                            Ty::Bool,
                            hspan,
                        )
                    })
                }
                Some(c) => self.exception_matches(c, hspan)?,
            };
            let mut hoisted_now = std::mem::replace(&mut self.hoisted, outer_hoisted);
            before_chain.append(&mut hoisted_now);
            let mut handler = Vec::new();
            // The exception as the handler names it, then cleared.
            let saved_caught = self.caught;
            let caught_name = self.temp();
            handler.push(TypedNode::new(
                TypedStatement::Let(TypedLet {
                    name: caught_name,
                    ty: ir(Ty::Object),
                    mutability: Mutability::Immutable,
                    initializer: Some(Box::new(var(intern(PENDING), Ty::Object, hspan))),
                    span: hspan,
                }),
                Type::Unknown,
                hspan,
            ));
            self.caught = Some(caught_name);
            if let Some(name) = &h.name {
                let ty = self.var_ty(name.as_str());
                let value = Val {
                    node: var(caught_name, Ty::Object, hspan),
                    ty: Ty::Object,
                };
                let target = py::Expr::Name(py::ExprName {
                    node_index: Default::default(),
                    range: name.range(),
                    id: name.id.clone(),
                    ctx: py::ExprContext::Store,
                });
                // The match settled the class, so the read is trusted.
                let value = Val {
                    node: self.trusted(value, ty),
                    ty,
                };
                self.bind(&target, value, hspan, &mut handler)?;
            }
            let none = Val {
                node: node(
                    TypedExpression::Literal(TypedLiteral::Null),
                    Ty::None,
                    hspan,
                ),
                ty: Ty::None,
            };
            let cleared = self.coerce(none, Ty::Object);
            handler.push(self.set_pending(cleared, hspan));
            // A clause that keeps nothing of the exception releases it:
            // at once when it never reads it, else wherever it leaves.
            let keeps = crate::scope::handler_keeps_exception(
                &h.body,
                h.name.as_ref().map(|n| n.id.as_str()),
            );
            let released_on_leaving = !keeps && h.name.is_some();
            if !keeps && h.name.is_none() {
                handler.push(release_caught(caught_name, hspan));
            }
            if released_on_leaving {
                self.handler_ctls.push(HandlerCtl {
                    caught: caught_name,
                    loop_depth: 0,
                });
            }
            for s in &h.body {
                self.stmt(s, &mut handler)?;
            }
            if released_on_leaving {
                self.handler_ctls.pop();
                if falls_through(&h.body) {
                    handler.push(release_caught(caught_name, hspan));
                }
            }
            self.caught = saved_caught;
            chain = Some(TypedNode::new(
                TypedStatement::If(TypedIf {
                    condition: Box::new(matches),
                    then_block: TypedBlock {
                        statements: handler,
                        span: hspan,
                    },
                    else_block: chain.map(|c| TypedBlock {
                        statements: vec![c],
                        span: hspan,
                    }),
                    span: hspan,
                }),
                Type::Unknown,
                hspan,
            ));
        }
        let mut orelse = Vec::new();
        for s in &t.orelse {
            self.stmt(s, &mut orelse)?;
        }
        // A body left by `return`, `break` or `continue` did not reach its
        // end, which is what `else` follows.
        if body_redirected && !orelse.is_empty() {
            let ended = binary(
                BinaryOp::Eq,
                var(flag, Ty::Int, span),
                int_lit(0, span),
                Ty::Bool,
                span,
            );
            orelse = vec![TypedNode::new(
                TypedStatement::If(TypedIf {
                    condition: Box::new(ended),
                    then_block: TypedBlock {
                        statements: orelse,
                        span,
                    },
                    else_block: None,
                    span,
                }),
                Type::Unknown,
                span,
            )];
        }
        let mut clauses = Vec::new();
        if chain.is_some() || !orelse.is_empty() {
            clauses.extend(before_chain);
            clauses.push(TypedNode::new(
                TypedStatement::If(TypedIf {
                    condition: Box::new(var(raised, Ty::Bool, span)),
                    then_block: TypedBlock {
                        statements: chain.into_iter().collect(),
                        span,
                    },
                    else_block: if orelse.is_empty() {
                        None
                    } else {
                        Some(TypedBlock {
                            statements: orelse,
                            span,
                        })
                    },
                    span,
                }),
                Type::Unknown,
                span,
            ));
        }
        let mut clauses_redirected = false;
        if has_finally {
            for ctl in &mut self.handler_ctls {
                ctl.loop_depth -= 1;
            }
            self.escapes.pop();
            self.try_ctls.pop();
            clauses_redirected = self.redirected;
            self.redirected = redirected_before;
            if !clauses.is_empty() {
                clauses.push(TypedNode::new(
                    TypedStatement::Break(None),
                    Type::Unknown,
                    span,
                ));
                out.push(one_pass(clauses, span));
            }
            self.finally_body(&t.finalbody, span, out)?;
        } else {
            out.extend(clauses);
        }
        // Whatever no handler took leaves with the enclosing context.
        let check = self.pending_check(span);
        out.push(check);
        // What the body or a clause asked for before it left.
        if body_redirected || clauses_redirected {
            for code in 1..=3 {
                let mut action = Vec::new();
                match code {
                    1 => {
                        let value = ret_slot.map(|slot| var(slot, self.sig.ret, span));
                        self.emit_return(value, span, &mut action);
                    }
                    _ => self.emit_loop_exit(code, span, &mut action),
                }
                out.push(TypedNode::new(
                    TypedStatement::If(TypedIf {
                        condition: Box::new(binary(
                            BinaryOp::Eq,
                            var(flag, Ty::Int, span),
                            int_lit(code, span),
                            Ty::Bool,
                            span,
                        )),
                        then_block: TypedBlock {
                            statements: action,
                            span,
                        },
                        else_block: None,
                        span,
                    }),
                    Type::Unknown,
                    span,
                ));
            }
        }
        Ok(())
    }

    /// A `finally` suite, run with no exception pending: the one in
    /// flight is set aside and put back when the suite ends without
    /// raising. One the suite raises replaces it, and a `return`,
    /// `break` or `continue` leaving the suite discards it.
    fn finally_body(&mut self, body: &[py::Stmt], span: Span, out: &mut Vec<Stmt>) -> Result<()> {
        let saved = self.temp();
        out.push(TypedNode::new(
            TypedStatement::Let(TypedLet {
                name: saved,
                ty: ir(Ty::Object),
                mutability: Mutability::Immutable,
                initializer: Some(Box::new(var(intern(PENDING), Ty::Object, span))),
                span,
            }),
            Type::Unknown,
            span,
        ));
        let none = Val {
            node: node(TypedExpression::Literal(TypedLiteral::Null), Ty::None, span),
            ty: Ty::None,
        };
        let cleared = self.coerce(none, Ty::Object);
        out.push(self.set_pending(cleared, span));
        for s in body {
            self.stmt(s, out)?;
        }
        let restore = self.set_pending(var(saved, Ty::Object, span), span);
        let nothing_raised = binary(
            BinaryOp::Eq,
            var(intern(PENDING), Ty::Object, span),
            node(
                TypedExpression::Literal(TypedLiteral::Null),
                Ty::Object,
                span,
            ),
            Ty::Bool,
            span,
        );
        out.push(TypedNode::new(
            TypedStatement::If(TypedIf {
                condition: Box::new(nothing_raised),
                then_block: TypedBlock {
                    statements: vec![restore],
                    span,
                },
                else_block: None,
                span,
            }),
            Type::Unknown,
            span,
        ));
        Ok(())
    }

    /// Whether the pending exception is an instance of the class named.
    fn exception_matches(&mut self, class: &py::Expr, span: Span) -> Result<Node> {
        if let py::Expr::Name(n) = class
            && !self.is_variable(n.id.as_str())
            && !self.module.class_index.contains_key(n.id.as_str())
        {
            return unsupported(format!("except {}, which is not a class", n.id), class);
        }
        let pending = Val {
            node: var(intern(PENDING), Ty::Object, span),
            ty: Ty::Object,
        };
        if let py::Expr::Tuple(t) = class {
            let mut any = node(
                TypedExpression::Literal(TypedLiteral::Bool(false)),
                Ty::Bool,
                span,
            );
            for member in &t.elts {
                let test = self.exception_matches(member, span)?;
                any = binary(BinaryOp::Or, any, test, Ty::Bool, span);
            }
            return Ok(any);
        }
        if !matches!(class, py::Expr::Name(n) if !self.is_variable(n.id.as_str())) {
            let of = self.expr_as(class, Ty::Object)?;
            self.module.class_tests.set(true);
            return Ok(call(CATCHES, vec![of], Ty::Bool, span));
        }
        let v = self.isinstance(pending, class, span)?;
        Ok(v.node)
    }

    /// The test of a value against a class only the run knows.
    fn held_class_test(&mut self, value: Node, of: Node, span: Span) -> Node {
        self.module.class_tests.set(true);
        call(IS_A_HOOK, vec![value, of], Ty::Bool, span)
    }

    /// The entry function's statements: the module body in a loop of one
    /// pass, then, for a program, a report of whatever exception nothing
    /// caught. For a module an embedder imports the exception stays
    /// pending.
    pub(crate) fn entry_body(
        &mut self,
        stmts: &[(&py::Stmt, Option<&str>)],
        uncaught: crate::Uncaught,
    ) -> Result<Vec<Stmt>> {
        let span = stmts
            .first()
            .map(|(s, _)| span_of(*s))
            .unwrap_or(Span::new(0, 0));
        self.escapes.push(Escape::Break);
        // Each statement is reported against the module it came from,
        // and its spans name that module's file.
        let mut body = match stmts.first() {
            Some((first, _)) => self.cell_prologue(span_of(*first)),
            None => Vec::new(),
        };
        body.extend(self.flagged_locals(span));
        for (s, origin) in stmts {
            set_current_file(self.module.file_of(*origin));
            self.stmt(s, &mut body).map_err(|e| match origin {
                Some(m) => e.in_module(m),
                None => e,
            })?;
        }
        set_current_file(0);
        self.escapes.pop();
        body.push(TypedNode::new(
            TypedStatement::Break(None),
            Type::Unknown,
            span,
        ));
        if let crate::Uncaught::Pending = uncaught {
            return Ok(vec![one_pass(body, span)]);
        }
        // An exception left pending ends the program; the report and
        // the exit are the library's, kept out of this function's code.
        // It is no longer in flight then: its `__str__` runs as any
        // code of the program's does.
        let pending = Val {
            node: var(intern(PENDING), Ty::Object, span),
            ty: Ty::Object,
        };
        let mut report = Vec::new();
        let left = self.hold(pending, &mut report, span);
        let nothing = self.zero_of(Ty::Object, span);
        report.push(self.set_pending(nothing, span));
        // SystemExit ends it with the status it holds instead.
        if let Some(&k) = self.module.class_index.get("SystemExit") {
            let class = py::Expr::Name(py::ExprName {
                node_index: Default::default(),
                range: Default::default(),
                id: py::name::Name::new("SystemExit"),
                ctx: py::ExprContext::Load,
            });
            let leaving = self.isinstance(left.clone(), &class, span)?.node;
            report.append(&mut self.hoisted);
            let error = Val {
                node: self.trusted(left.clone(), Ty::Class(k as u16)),
                ty: Ty::Class(k as u16),
            };
            let code = self.attribute(error, "code", span)?;
            let code = self.coerce(code, Ty::Object);
            let mut exit = std::mem::take(&mut self.hoisted);
            exit.push(expression_stmt(
                call("zb_exit_with", vec![code], Ty::None, span),
                span,
            ));
            report.push(TypedNode::new(
                TypedStatement::If(TypedIf {
                    condition: Box::new(leaving),
                    then_block: TypedBlock {
                        statements: exit,
                        span,
                    },
                    else_block: None,
                    span,
                }),
                Type::Unknown,
                span,
            ));
        }
        report.push(expression_stmt(
            call("zb_uncaught", vec![left.node], Ty::None, span),
            span,
        ));
        let pending_now = self.pending(span);
        Ok(vec![
            one_pass(body, span),
            TypedNode::new(
                TypedStatement::If(TypedIf {
                    condition: Box::new(pending_now),
                    then_block: TypedBlock {
                        statements: report,
                        span,
                    },
                    else_block: None,
                    span,
                }),
                Type::Unknown,
                span,
            ),
        ])
    }

    /// `match gen.next() { Some(x) => { ... }, _ => { ... } }` as a
    /// statement, with `x` bound as `item` in the first arm.
    pub(crate) fn next_match(
        &mut self,
        r#gen: Node,
        k: u16,
        item: InternedString,
        some: Vec<Stmt>,
        none: Vec<Stmt>,
        span: Span,
    ) -> Stmt {
        let step = step_ir(k);
        let next = method_call(r#gen, "next", vec![], Ty::Object, span);
        let next = Node {
            ty: Type::Optional(Box::new(step.clone())),
            ..next
        };
        let some_pattern = TypedNode::new(
            TypedPattern::Constructor {
                constructor: Type::Unresolved(intern("Some")),
                pattern: Box::new(TypedNode::new(
                    TypedPattern::Identifier {
                        name: item,
                        mutability: Mutability::Immutable,
                    },
                    step.clone(),
                    span,
                )),
            },
            step,
            span,
        );
        // An iterator of a builtin gives a turn to what its step raised,
        // which ends it for this reader when it is StopIteration.
        let some = if k == 0 && crate::lazy::any_resumed() {
            let mut raised = self.take_exhausted(Vec::new(), span);
            raised.extend(none.iter().cloned());
            vec![TypedNode::new(
                TypedStatement::If(TypedIf {
                    condition: Box::new(self.pending(span)),
                    then_block: TypedBlock {
                        statements: raised,
                        span,
                    },
                    else_block: Some(TypedBlock {
                        statements: some,
                        span,
                    }),
                    span,
                }),
                Type::Unknown,
                span,
            )]
        } else {
            some
        };
        let arm = |pattern: TypedNode<TypedPattern>, statements: Vec<Stmt>| TypedMatchArm {
            pattern: Box::new(pattern),
            guard: None,
            body: Box::new(node(
                TypedExpression::Block(TypedBlock { statements, span }),
                Ty::None,
                span,
            )),
        };
        TypedNode::new(
            TypedStatement::Match(TypedMatch {
                scrutinee: Box::new(next),
                arms: vec![
                    arm(some_pattern, some),
                    arm(
                        TypedNode::new(TypedPattern::Wildcard, Type::Any, span),
                        none,
                    ),
                ],
            }),
            Type::Unknown,
            span,
        )
    }

    /// `for target in <generator>`: pull until exhausted.
    fn for_generator(
        &mut self,
        f: &py::StmtFor,
        r#gen: Val,
        extra: Vec<Stmt>,
        span: Span,
    ) -> Result<TypedStatement> {
        let mut prologue = std::mem::take(&mut self.hoisted);
        let held_from = r#gen.node.clone();
        let Ty::Gen(k) = r#gen.ty else {
            unreachable!("a loop over a generator")
        };
        let held = self.hold(r#gen, &mut prologue, span);
        let item = self.temp();
        let mut body = Vec::new();
        self.bind(&f.target, gen_item(item, k, span), span, &mut body)?;
        self.in_loop(|this| -> Result<()> {
            for s in &f.body {
                this.stmt(s, &mut body)?;
            }
            Ok(())
        })?;
        body.extend(extra);
        let mut stop = Vec::new();
        if self.resuming {
            stop.push(self.source_raised(span));
        }
        stop.push(TypedNode::new(
            TypedStatement::Break(None),
            Type::Unknown,
            span,
        ));
        let fresh = is_generator_start(&held_from);
        let pull = self.next_match(held.node.clone(), k, item, body, stop, span);
        prologue.push(one_pass(vec![pull], span));
        if fresh {
            prologue.push(free_generator(held.node, span));
        }
        prologue.extend(self.drained_check(&held_from, span));
        Ok(TypedStatement::Block(TypedBlock {
            statements: prologue,
            span,
        }))
    }

    /// Every value a generator yields, as a list.
    pub(crate) fn generator_to_list(&mut self, r#gen: Node, k: u16, span: Span) -> Node {
        let mut pre = Vec::new();
        let fresh = is_generator_start(&r#gen);
        let held_from = r#gen.clone();
        let held = self.hold(
            Val {
                node: r#gen,
                ty: Ty::Gen(k),
            },
            &mut pre,
            span,
        );
        let out = self.temp();
        pre.push(TypedNode::new(
            TypedStatement::Let(TypedLet {
                name: out,
                ty: ir(Ty::List(Elem::Object)),
                mutability: Mutability::Immutable,
                initializer: Some(Box::new(self.list_of(Vec::new(), Elem::Object, span))),
                span,
            }),
            Type::Unknown,
            span,
        ));
        let item = self.temp();
        let boxed_item = self.coerce(gen_item(item, k, span), Ty::Object);
        let push = vec![TypedNode::new(
            TypedStatement::Expression(Box::new(method_call(
                var(out, Ty::List(Elem::Object), span),
                "push",
                vec![boxed_item],
                Ty::None,
                span,
            ))),
            Type::Unknown,
            span,
        )];
        let stop = vec![TypedNode::new(
            TypedStatement::Break(None),
            Type::Unknown,
            span,
        )];
        let pull = self.next_match(held.node.clone(), k, item, push, stop, span);
        pre.push(one_pass(vec![pull], span));
        if fresh {
            pre.push(free_generator(held.node, span));
        }
        pre.extend(self.drained_check(&held_from, span));
        self.hoisted.extend(pre);
        var(out, Ty::List(Elem::Object), span)
    }

    /// The check after the last item of `gen`: a body that raised ends as
    /// one that returned does, with the exception pending.
    fn drained_check(&mut self, r#gen: &Node, span: Span) -> Option<Stmt> {
        if !self.guards {
            return None;
        }
        let Some(code) = started_code(r#gen) else {
            return Some(self.pending_check(span));
        };
        if self.module.non_raising.contains(&code) {
            return None;
        }
        self.raise_callees.insert(code);
        let own = self.may_raise_own;
        let check = self.pending_check(span);
        self.may_raise_own = own;
        Some(check)
    }

    /// `next(gen)`: the next value, or the default, or StopIteration.
    pub(crate) fn next_of(
        &mut self,
        r#gen: Node,
        k: u16,
        default: Option<Node>,
        span: Span,
    ) -> Val {
        let mut pre = Vec::new();
        let result = self.temp();
        let initial = match &default {
            Some(d) => d.clone(),
            None => {
                let none = Val {
                    node: node(TypedExpression::Literal(TypedLiteral::Null), Ty::None, span),
                    ty: Ty::None,
                };
                self.coerce(none, Ty::Object)
            }
        };
        pre.push(TypedNode::new(
            TypedStatement::Let(TypedLet {
                name: result,
                ty: ir(Ty::Object),
                mutability: Mutability::Mutable,
                initializer: Some(Box::new(initial)),
                span,
            }),
            Type::Unknown,
            span,
        ));
        let item = self.temp();
        let boxed_item = self.coerce(gen_item(item, k, span), Ty::Object);
        let take = vec![TypedNode::new(
            TypedStatement::Expression(Box::new(binary(
                BinaryOp::Assign,
                var(result, Ty::Object, span),
                boxed_item,
                Ty::None,
                span,
            ))),
            Type::Unknown,
            span,
        )];
        // A body that raised is over too, with that error pending.
        let mut exhausted = vec![self.pending_check(span)];
        if default.is_none() {
            self.raise_named("StopIteration", str_lit("", span), span, &mut exhausted);
        }
        let pull = self.next_match(r#gen, k, item, take, exhausted, span);
        pre.push(pull);
        self.hoisted.extend(pre);
        Val {
            node: var(result, Ty::Object, span),
            ty: Ty::Object,
        }
    }

    /// `if StopIteration is pending { clear it; then }`.
    pub(crate) fn take_exhausted(&mut self, mut then: Vec<Stmt>, span: Span) -> Vec<Stmt> {
        let class = py::Expr::Name(py::ExprName {
            node_index: Default::default(),
            range: Default::default(),
            id: py::name::Name::new("StopIteration"),
            ctx: py::ExprContext::Load,
        });
        let pending = Val {
            node: var(intern(PENDING), Ty::Object, span),
            ty: Ty::Object,
        };
        let outer = std::mem::take(&mut self.hoisted);
        let Ok(stopped) = self.isinstance(pending, &class, span) else {
            return Vec::new();
        };
        let mut inner = std::mem::replace(&mut self.hoisted, outer);
        let none = Val {
            node: node(TypedExpression::Literal(TypedLiteral::Null), Ty::None, span),
            ty: Ty::None,
        };
        let cleared = self.coerce(none, Ty::Object);
        then.insert(0, self.set_pending(cleared, span));
        let when = |condition: Node, statements: Vec<Stmt>| {
            TypedNode::new(
                TypedStatement::If(TypedIf {
                    condition: Box::new(condition),
                    then_block: TypedBlock { statements, span },
                    else_block: None,
                    span,
                }),
                Type::Unknown,
                span,
            )
        };
        inner.push(when(stopped.node, then));
        vec![when(self.pending(span), inner)]
    }

    /// `(e for x in it if c)`: a generator function of its own, made
    /// and started here.
    fn generator_expr(&mut self, g: &py::ExprGenerator, span: Span) -> Result<Val> {
        let scope = Scope::of_generator(g);
        let (captured, seeds) = self.captures_for(&scope);
        let lifted = self.lifted_name("genexpr");
        // The first iterable is evaluated here; the fiber gets its value.
        let mut generators = g.generators.clone();
        let mut given = Vec::new();
        self.take_iterable(&mut generators[0].iter, &mut given);
        let mut args = Vec::new();
        let mut params = Vec::new();
        for (name, e) in given {
            let v = self.expr(&e)?;
            let v = self.hold_ahead(v, span);
            // A generator is held as the value any fiber is.
            let v = if matches!(v.ty, Ty::Gen(_)) {
                Val {
                    node: self.coerce(v, Ty::Object),
                    ty: Ty::Object,
                }
            } else {
                v
            };
            params.push((name, v.ty));
            args.push(v.node);
        }
        let sig = Sig {
            none_params: Vec::new(),
            params,
            ret: Ty::Gen(0),
            defaults: Vec::new(),
        };
        let locals = Locals {
            vars: sig.params.iter().cloned().collect(),
            ..Locals::default()
        };
        let mut child = Lowerer::new(
            self.module,
            &lifted,
            sig.clone(),
            locals,
            &scope,
            captured.clone(),
            seeds,
        );
        let mut body = child.generator_prologue(span);
        for (i, (name, ty)) in sig.params.iter().enumerate() {
            let value = child.fiber_argument(i, *ty, span);
            body.append(&mut child.hoisted);
            body.push(TypedNode::new(
                TypedStatement::Let(TypedLet {
                    name: intern(name),
                    ty: ir(*ty),
                    mutability: Mutability::Mutable,
                    initializer: Some(Box::new(value)),
                    span,
                }),
                Type::Unknown,
                span,
            ));
        }
        body.extend(child.cell_prologue(span));
        // The loop yields each element; the comprehension machinery
        // leaves it in the child's hoisted statements.
        child.comprehension(&generators, Produce::Yield(&g.elt), span)?;
        body.append(&mut child.hoisted);
        let function = TypedFunction {
            name: intern(&lifted),
            annotations: Vec::new(),
            effects: Vec::new(),
            with_handlers: Vec::new(),
            type_params: Vec::new(),
            params: Vec::new(),
            return_type: Type::Any,
            body: Some(TypedBlock {
                statements: body,
                span,
            }),
            visibility: Visibility::Public,
            is_async: false,
            is_fiber: true,
            is_pure: false,
            is_external: false,
            calling_convention: zyntax_typed_ast::type_registry::CallingConvention::Default,
            link_name: None,
            module: None,
        };
        self.module.lifted.borrow_mut().push(function);
        let cells = self.cells_of(&captured, span);
        Ok(self.start_generator(&lifted, &sig, args, cells, span))
    }

    /// Replace what the first loop of a generator expression iterates by
    /// names for values the body around evaluates, each with its
    /// expression. A builtin the loop reads without making its list, and
    /// a dict's view, stay as written, over the values they take.
    fn take_iterable(&self, iter: &mut py::Expr, given: &mut Vec<(String, py::Expr)>) {
        fn take(e: &mut py::Expr, given: &mut Vec<(String, py::Expr)>) {
            if e.is_literal_expr() {
                return;
            }
            let name = format!("iter${}", given.len());
            let held = py::Expr::Name(py::ExprName {
                node_index: Default::default(),
                range: e.range(),
                id: py::name::Name::new(&name),
                ctx: py::ExprContext::Load,
            });
            given.push((name, std::mem::replace(e, held)));
        }
        if let py::Expr::Call(c) = iter {
            let plain = !c
                .arguments
                .args
                .iter()
                .any(|a| matches!(a, py::Expr::Starred(_)))
                && c.arguments.keywords.iter().all(|k| k.arg.is_some());
            match &mut *c.func {
                py::Expr::Name(n)
                    if plain
                        && matches!(n.id.as_str(), "range" | "enumerate" | "zip" | "reversed")
                        && self.names_builtin(n.id.as_str()) =>
                {
                    for a in c.arguments.args.iter_mut() {
                        take(a, given);
                    }
                    for k in c.arguments.keywords.iter_mut() {
                        take(&mut k.value, given);
                    }
                    return;
                }
                py::Expr::Attribute(a)
                    if c.arguments.args.is_empty()
                        && c.arguments.keywords.is_empty()
                        && matches!(a.attr.as_str(), "keys" | "values" | "items")
                        && matches!(self.ty_of(&a.value), Ty::Dict(_)) =>
                {
                    take(&mut a.value, given);
                    return;
                }
                _ => {}
            }
        }
        take(iter, given);
    }

    /// Whether the builtin's name still means the builtin here.
    fn names_builtin(&self, name: &str) -> bool {
        !self.is_variable(name)
            && !self.module.funcs.contains_key(name)
            && !self.module.class_index.contains_key(name)
    }

    /// Argument `i` of a fiber's body, out of its environment, after the
    /// record slots and the captured cells.
    fn fiber_argument(&mut self, i: usize, ty: Ty, span: Span) -> Node {
        let value = call(
            "zb_list_get_any",
            vec![
                var(intern("env"), Ty::List(Elem::Object), span),
                int_lit((RECORD_CELLS_AT + self.captured.len() + i) as i64, span),
            ],
            Ty::Object,
            span,
        );
        self.trusted(
            Val {
                node: value,
                ty: Ty::Object,
            },
            ty,
        )
    }

    /// What this generator body's steps carry.
    fn yield_ir(&self) -> Type {
        match self.sig.ret {
            Ty::Gen(k) => step_ir(k),
            _ => Type::Any,
        }
    }

    /// `let env = <the fiber's environment>` at the start of a body.
    fn generator_prologue(&mut self, span: Span) -> Vec<Stmt> {
        self.bound.push(intern("env"));
        vec![TypedNode::new(
            TypedStatement::Let(TypedLet {
                name: intern("env"),
                ty: ir(Ty::List(Elem::Object)),
                mutability: Mutability::Immutable,
                initializer: Some(Box::new(call(
                    "zb_list_unbox_any",
                    vec![call("zb_fiber_env", vec![], Ty::Object, span)],
                    Ty::List(Elem::Object),
                    span,
                ))),
                span,
            }),
            Type::Unknown,
            span,
        )]
    }

    /// A paused fiber for `code` of a closure: the environment is the
    /// record's list (its cells sit where the environment keeps them)
    /// followed by the arguments (already coerced).
    fn start_generator_from(
        &mut self,
        code: &str,
        sig: &Sig,
        record: Node,
        args: Vec<Node>,
        span: Span,
    ) -> Val {
        let items: Vec<Val> = args
            .into_iter()
            .zip(&sig.params)
            .map(|(a, (_, ty))| Val { node: a, ty: *ty })
            .collect();
        let rest = self.list_of(items, Elem::Object, span);
        let env = call(
            "zb_list_concat_any",
            vec![record, rest],
            Ty::List(Elem::Object),
            span,
        );
        let env = self.coerce(
            Val {
                node: env,
                ty: Ty::List(Elem::Object),
            },
            Ty::Object,
        );
        Val {
            node: call(
                "zb_fiber_start",
                vec![code_of(code, span), env],
                sig.ret,
                span,
            ),
            ty: sig.ret,
        }
    }

    /// A paused fiber for `code`, its environment holding the cells
    /// and the arguments (already coerced to the parameter types).
    pub(crate) fn start_generator(
        &mut self,
        code: &str,
        sig: &Sig,
        args: Vec<Node>,
        cells: Vec<Val>,
        span: Span,
    ) -> Val {
        let none = || Val {
            node: node(TypedExpression::Literal(TypedLiteral::Null), Ty::None, span),
            ty: Ty::None,
        };
        let mut items = vec![none(), none()];
        items.extend(cells);
        for (a, (_, ty)) in args.into_iter().zip(&sig.params) {
            items.push(Val { node: a, ty: *ty });
        }
        // The arguments are held as dynamic values, which the shapes of
        // a tuple among them must hear of.
        let env = self.list_of(items, Elem::Object, span);
        let env = self.coerce(
            Val {
                node: env,
                ty: Ty::List(Elem::Object),
            },
            Ty::Object,
        );
        Val {
            node: call(
                "zb_fiber_start",
                vec![code_of(code, span), env],
                sig.ret,
                span,
            ),
            ty: sig.ret,
        }
    }

    /// `callable(v)`: settled by the type of a function, a builtin value
    /// or a number, string or container; for an instance, by its class
    /// having `__call__`; for a dynamic value, by its box.
    fn callable(&mut self, v: Val, span: Span) -> Result<Val> {
        let lit = |b: bool| Val {
            node: node(
                TypedExpression::Literal(TypedLiteral::Bool(b)),
                Ty::Bool,
                span,
            ),
            ty: Ty::Bool,
        };
        let has_call = |this: &Self, c: usize| this.module.method_sig(c, "__call__").is_some();
        let always = matches!(
            v.ty,
            Ty::Closure(_)
                | Ty::Func(_)
                | Ty::Funcs(_)
                | Ty::Bound(_)
                | Ty::Builtin(_)
                | Ty::HostFunction(..)
                | Ty::HostFloatCallable(_)
                | Ty::HostClass(..)
        );
        let never = matches!(
            v.ty,
            Ty::Int
                | Ty::Float
                | Ty::Bool
                | Ty::Str
                | Ty::Bytes
                | Ty::File(_)
                | Ty::None
                | Ty::List(_)
                | Ty::MaybeList(_)
                | Ty::Tuple(_)
                | Ty::MaybeTuple(_)
                | Ty::Dict(_)
                | Ty::Set(_)
                | Ty::Gen(_)
                | Ty::Num(_)
        );
        if always || never {
            // The value is evaluated for its effects as the call would.
            let mut pre = Vec::new();
            self.hold(v, &mut pre, span);
            self.hoisted.extend(pre);
            return Ok(lit(always));
        }
        // The classes an instance may be, each tested by its tag: only
        // those with `__call__` answer True.
        let candidates: Vec<usize> = match v.ty {
            Ty::Class(k) => self.module.class_range(k as usize).collect(),
            Ty::Classes(s) => types::class_set_members(s)
                .iter()
                .flat_map(|&m| self.module.class_range(m as usize))
                .collect(),
            Ty::Object | Ty::Unknown => (0..self.module.classes.len()).collect(),
            other => {
                return Err(Error::unsupported_span(
                    format!("callable() of a {other:?}"),
                    span,
                ));
            }
        };
        let callers: Vec<usize> = candidates
            .into_iter()
            .filter(|&c| has_call(self, c))
            .collect();
        let dynamic = matches!(v.ty, Ty::Object | Ty::Unknown);
        let boxed = Val {
            node: self.coerce(v, Ty::Object),
            ty: Ty::Object,
        };
        let mut pre = Vec::new();
        let held = self.hold(boxed, &mut pre, span);
        self.hoisted.extend(pre);
        let kind = call("zb_any_kind", vec![held.node], Ty::Int, span);
        let mut pre = Vec::new();
        let kind = self.hold(
            Val {
                node: kind,
                ty: Ty::Int,
            },
            &mut pre,
            span,
        );
        self.hoisted.extend(pre);
        let is_kind = |k: i64| {
            binary(
                BinaryOp::Eq,
                kind.node.clone(),
                int_lit(k, span),
                Ty::Bool,
                span,
            )
        };
        let mut any: Option<Node> = dynamic.then(|| is_kind(zyntax_builtins::FUNC_TAG >> 8));
        for c in callers {
            let test = is_kind(zyntax_builtins::INSTANCE_KIND_BASE + c as i64);
            any = Some(match any {
                Some(prev) => binary(BinaryOp::Or, prev, test, Ty::Bool, span),
                None => test,
            });
        }
        Ok(match any {
            Some(node) => Val { node, ty: Ty::Bool },
            None => lit(false),
        })
    }

    /// `hasattr`, `getattr` and `setattr` with the name a literal: the
    /// attribute read or written as `v.name` does, and the presence test
    /// by the receiver's type or, for a dynamic receiver, by its class.
    fn attribute_builtin(&mut self, name: &str, args: &[py::Expr], span: Span) -> Result<Val> {
        let py::Expr::StringLiteral(lit) = &args[1] else {
            unreachable!("the caller checked the name is a literal");
        };
        let attr = lit.value.to_str().to_string();
        let object = self.expr(&args[0])?;
        if name == "setattr" {
            let value = self.expr(&args[2])?;
            let node = self.set_attribute_via(object, &attr, value, None, span)?;
            return Ok(Val { node, ty: Ty::None });
        }
        if name == "getattr" && args.len() == 2 {
            // A name the class does not have is for the program to
            // find out: the dispatcher raises the AttributeError.
            let object = match object.ty {
                Ty::Class(k)
                    if self
                        .module
                        .field_via(self.module.class_range(k as usize), &attr)
                        .is_none()
                        && self.module.class_attr(k as usize, &attr).is_none()
                        && types::bound_method_arity(self.module, object.ty, &attr).is_none() =>
                {
                    Val {
                        node: self.coerce(object, Ty::Object),
                        ty: Ty::Object,
                    }
                }
                _ => object,
            };
            let value = self.attribute(object, &attr, span)?;
            let node = self.coerce(value, Ty::Object);
            return Ok(Val {
                node,
                ty: Ty::Object,
            });
        }
        let (receiver, present) = self.presence(object, &attr, span)?;
        if name == "hasattr" {
            let node = match present {
                Presence::Known(b) => node(
                    TypedExpression::Literal(TypedLiteral::Bool(b)),
                    Ty::Bool,
                    span,
                ),
                Presence::Test(test) => *test,
            };
            return Ok(Val { node, ty: Ty::Bool });
        }
        // `getattr(v, name, default)`: the default is evaluated first,
        // and is the result where the receiver lacks the attribute.
        let default = self.expr_as(&args[2], Ty::Object)?;
        let default = if matches!(
            default.node,
            TypedExpression::Literal(_) | TypedExpression::Variable(_)
        ) {
            default
        } else {
            let mut pre = Vec::new();
            let held = self.hold(
                Val {
                    node: default,
                    ty: Ty::Object,
                },
                &mut pre,
                span,
            );
            self.hoisted.extend(pre);
            held.node
        };
        let read = |this: &mut Self| {
            let value = this.attribute(receiver, &attr, span)?;
            Ok::<_, Error>(this.coerce(value, Ty::Object))
        };
        let node = match present {
            Presence::Known(false) => default,
            Presence::Known(true) => read(self)?,
            Presence::Test(test) => {
                let outer = std::mem::take(&mut self.hoisted);
                let value = read(self)?;
                let inner = std::mem::replace(&mut self.hoisted, outer);
                let mut out = Vec::new();
                let node = self.conditional_value(
                    *test,
                    (inner, value),
                    (Vec::new(), default),
                    Ty::Object,
                    span,
                    &mut out,
                );
                self.hoisted.extend(out);
                node
            }
        };
        Ok(Val {
            node,
            ty: Ty::Object,
        })
    }

    /// The receiver held for reading, and whether it has `attr`: known
    /// from a builtin type, or tested by the dispatcher over the classes
    /// and builtin kinds for a value of any other type.
    fn presence(&mut self, object: Val, attr: &str, span: Span) -> Result<(Val, Presence)> {
        let mut pre = Vec::new();
        if types::is_builtin_value(object.ty) {
            let known = types::builtin_presence(self.module, object.ty, attr);
            let held = self.hold(object, &mut pre, span);
            self.hoisted.extend(pre);
            return Ok((held, Presence::Known(known)));
        }
        if !matches!(
            object.ty,
            Ty::Class(_)
                | Ty::Classes(_)
                | Ty::Object
                | Ty::Unknown
                | Ty::None
                | Ty::HostObject(..)
                | Ty::HostClass(..)
        ) {
            return Err(Error::unsupported_span(
                format!("hasattr() of a {:?}", object.ty),
                span,
            ));
        }
        let boxed = Val {
            node: self.coerce(object, Ty::Object),
            ty: Ty::Object,
        };
        let held = self.hold(boxed, &mut pre, span);
        self.hoisted.extend(pre);
        self.module
            .attr_probes
            .borrow_mut()
            .insert(attr.to_string());
        let test = call(&hasattr_name(attr), vec![held.node.clone()], Ty::Bool, span);
        let test = self.guard(
            Val {
                node: test,
                ty: Ty::Bool,
            },
            span,
        );
        Ok((held, Presence::Test(Box::new(test.node))))
    }

    /// `isinstance(v, T)` for a type name or a class, or a tuple of
    /// them, which holds when any member does.
    fn isinstance(&mut self, v: Val, ty_expr: &py::Expr, span: Span) -> Result<Val> {
        if let py::Expr::Tuple(t) = ty_expr {
            let mut pre = Vec::new();
            let held = self.hold(v, &mut pre, span);
            self.hoisted.extend(pre);
            let mut any: Option<Node> = None;
            for member in &t.elts {
                let again = Val {
                    node: held.node.clone(),
                    ty: held.ty,
                };
                let test = self.isinstance(again, member, span)?.node;
                any = Some(match any {
                    Some(prev) => binary(BinaryOp::Or, prev, test, Ty::Bool, span),
                    None => test,
                });
            }
            let node = any.unwrap_or_else(|| {
                node(
                    TypedExpression::Literal(TypedLiteral::Bool(false)),
                    Ty::Bool,
                    span,
                )
            });
            return Ok(Val { node, ty: Ty::Bool });
        }
        let named = match ty_expr {
            py::Expr::Name(n) if !self.is_variable(n.id.as_str()) => Some(n),
            _ => None,
        };
        // A class held in a variable is known when the test runs.
        let Some(n) = named else {
            let value = self.coerce(v, Ty::Object);
            let of = self.expr_as(ty_expr, Ty::Object)?;
            let tested = Val {
                node: self.held_class_test(value, of, span),
                ty: Ty::Bool,
            };
            return Ok(self.guard(tested, span));
        };
        let lit = |b: bool| Val {
            node: node(
                TypedExpression::Literal(TypedLiteral::Bool(b)),
                Ty::Bool,
                span,
            ),
            ty: Ty::Bool,
        };
        if let Some(&k) = self.module.class_index.get(n.id.as_str()) {
            if let Some(answer) = types::isinstance_of_class(self.module, v.ty, k) {
                return Ok(lit(answer));
            }
            // An instance's class tag against `k` and every subclass; an
            // instance that is None is of no class.
            if let Ty::Class(_) | Ty::Classes(_) = v.ty {
                let first = match v.ty {
                    Ty::Classes(s) => types::class_set_members(s)[0],
                    Ty::Class(c) => c,
                    _ => unreachable!(),
                };
                let mut pre = Vec::new();
                let held = self.hold(v, &mut pre, span);
                self.hoisted.extend(pre);
                let tag = node(
                    TypedExpression::Field(TypedFieldAccess {
                        object: Box::new(cast(held.node.clone(), Ty::Class(first), span)),
                        field: intern("$class"),
                    }),
                    Ty::Int,
                    span,
                );
                let tag = Val {
                    node: tag,
                    ty: Ty::Int,
                };
                let mut then = Vec::new();
                let tag = self.hold(tag, &mut then, span);
                let test = self.tag_in_classes(&tag.node, k, span);
                let present = binary(
                    BinaryOp::Ne,
                    as_addr(held.node, span),
                    int_lit(0, span),
                    Ty::Bool,
                    span,
                );
                let mut out = Vec::new();
                let node = self.conditional_value(
                    present,
                    (then, test),
                    (Vec::new(), lit(false).node),
                    Ty::Bool,
                    span,
                    &mut out,
                );
                self.hoisted.extend(out);
                return Ok(Val { node, ty: Ty::Bool });
            }
            let tag = binary(
                BinaryOp::Sub,
                call("zb_any_kind", vec![v.node], Ty::Int, span),
                int_lit(zyntax_builtins::INSTANCE_KIND_BASE, span),
                Ty::Int,
                span,
            );
            let mut pre = Vec::new();
            let held = self.hold(
                Val {
                    node: tag,
                    ty: Ty::Int,
                },
                &mut pre,
                span,
            );
            self.hoisted.extend(pre);
            return Ok(Val {
                node: self.tag_in_classes(&held.node, k, span),
                ty: Ty::Bool,
            });
        }
        let name = n.id.as_str();
        if let Some(answer) = types::isinstance_of_builtin(name, v.ty) {
            return Ok(lit(answer));
        }
        let mut pre = Vec::new();
        let value = self.hold(v, &mut pre, span);
        let held = self.hold(
            Val {
                node: call("zb_any_type", vec![value.node.clone()], Ty::Str, span),
                ty: Ty::Str,
            },
            &mut pre,
            span,
        );
        self.hoisted.extend(pre);
        // A boxed array is named a list; its kind is one of the array
        // kinds, which no list has.
        let is_array = binary(
            BinaryOp::Ge,
            call("zb_any_kind", vec![value.node], Ty::Int, span),
            int_lit(zyntax_builtins::ARRAY_KIND_BASE, span),
            Ty::Bool,
            span,
        );
        let same = |t: &str| {
            call(
                "zb_str_eq",
                vec![held.node.clone(), str_lit(t, span)],
                Ty::Bool,
                span,
            )
        };
        let node = match name {
            // A bool is an int too.
            "int" => binary(BinaryOp::Or, same("int"), same("bool"), Ty::Bool, span),
            "list" => binary(
                BinaryOp::And,
                same("list"),
                node(
                    TypedExpression::Unary(TypedUnary {
                        op: UnaryOp::Not,
                        operand: Box::new(is_array.clone()),
                    }),
                    Ty::Bool,
                    span,
                ),
                Ty::Bool,
                span,
            ),
            "array" => binary(BinaryOp::And, same("list"), is_array, Ty::Bool, span),
            other => same(other),
        };
        Ok(Val { node, ty: Ty::Bool })
    }

    /// Whether the class index `tag` is class `k`'s or a subclass's.
    fn tag_in_classes(&self, tag: &Node, k: usize, span: Span) -> Node {
        let first = int_lit(k as i64, span);
        let end = int_lit((k + self.module.classes[k].descendants.max(1)) as i64, span);
        binary(
            BinaryOp::And,
            binary(BinaryOp::Ge, tag.clone(), first, Ty::Bool, span),
            binary(BinaryOp::Lt, tag.clone(), end, Ty::Bool, span),
            Ty::Bool,
            span,
        )
    }

    /// Take `name` to hold an instance from here on, as generated code
    /// that has just unboxed one does.
    pub(crate) fn assume_instance(&mut self, name: InternedString) {
        self.nonnull.insert(name);
    }

    /// Whether the lowering knows `node` is an instance and not None:
    /// a method's own receiver, a constructor's result, or a variable
    /// checked or assigned an instance since the block began.
    fn known_instance(&self, node: &Node) -> bool {
        match &node.node {
            TypedExpression::Variable(name) => {
                let as_passed = !self.reassigned_params.contains(name);
                let is_self = as_passed
                    && self.class.is_some()
                    && self
                        .sig
                        .params
                        .first()
                        .is_some_and(|(p, _)| intern(p) == *name);
                // The trusted variant takes every instance-typed parameter
                // to be one.
                let trusted_param = as_passed
                    && self.trusted
                    && self
                        .sig
                        .params
                        .iter()
                        .any(|(p, t)| matches!(t, Ty::Class(_)) && intern(p) == *name);
                is_self
                    || trusted_param
                    || self.nonnull.contains(name)
                    || self.always_instance.contains(name)
            }
            TypedExpression::Call(c) => match &c.callee.node {
                TypedExpression::Variable(callee) => callee.resolve_global().is_some_and(|n| {
                    n.ends_with("$new")
                        || self.module.returns_instance.contains(&n)
                        || n.strip_suffix("$trusted")
                            .is_some_and(|base| self.module.returns_instance.contains(base))
                }),
                _ => false,
            },
            // An upcast of an instance is the same instance.
            TypedExpression::Cast(c) => {
                matches!(c.expr.ty, Type::Named { .. }) && self.known_instance(&c.expr)
            }
            TypedExpression::Field(f) => match &f.object.node {
                TypedExpression::Variable(v) => self
                    .nonnull_fields
                    .iter()
                    .any(|(var, field)| var == v && intern(field) == f.field),
                _ => false,
            },
            _ => false,
        }
    }

    /// What a test settles about an instance when it holds (`true`) or
    /// fails (`false`): `x is None`, `x is not None`, `x`, `not x`, for
    /// `x` a variable or a field of one. Returns the place and whether
    /// the test holding means the place is an instance.
    fn instance_test(&self, test: &py::Expr) -> Option<(Place, bool)> {
        match test {
            py::Expr::Compare(c) if c.ops.len() == 1 && c.comparators.len() == 1 => {
                let holds_means_instance = match c.ops[0] {
                    py::CmpOp::Is => false,
                    py::CmpOp::IsNot => true,
                    _ => return None,
                };
                let (place, other) = if matches!(c.comparators[0], py::Expr::NoneLiteral(_)) {
                    (&*c.left, &c.comparators[0])
                } else if matches!(&*c.left, py::Expr::NoneLiteral(_)) {
                    (&c.comparators[0], &*c.left)
                } else {
                    return None;
                };
                let _ = other;
                Some((self.place_of(place)?, holds_means_instance))
            }
            py::Expr::UnaryOp(u) if matches!(u.op, py::UnaryOp::Not) => {
                let (place, holds) = self.instance_test(&u.operand)?;
                Some((place, !holds))
            }
            other => {
                // The truth of an instance is its being one, unless the
                // class says otherwise.
                let place = self.place_of(other)?;
                let k = match self.place_ty(&place) {
                    Ty::Class(k) => k as usize,
                    _ => return None,
                };
                if self.module.method_sig(k, "__bool__").is_some()
                    || self.module.method_sig(k, "__len__").is_some()
                {
                    return None;
                }
                Some((place, true))
            }
        }
    }

    /// The places `test` being `truth` shows not to be None: the test's
    /// own, each operand of an `and` that holds, each operand of an `or`
    /// that fails.
    fn settled_places(&self, test: &py::Expr, truth: bool) -> Vec<Place> {
        match test {
            py::Expr::BoolOp(b) if (b.op == py::BoolOp::And) == truth => b
                .values
                .iter()
                .flat_map(|v| self.settled_places(v, truth))
                .collect(),
            _ => match self.instance_test(test) {
                Some((place, holds)) if holds == truth => vec![place],
                _ => Vec::new(),
            },
        }
    }

    /// A variable, or a field of a variable holding an instance.
    fn place_of(&self, e: &py::Expr) -> Option<Place> {
        match e {
            py::Expr::Name(n) if self.is_variable(n.id.as_str()) => {
                Some(Place::Var(intern(n.id.as_str())))
            }
            py::Expr::Attribute(a) => match &*a.value {
                py::Expr::Name(n) if self.is_variable(n.id.as_str()) => {
                    Some(Place::Field(intern(n.id.as_str()), a.attr.to_string()))
                }
                _ => None,
            },
            _ => None,
        }
    }

    fn place_ty(&self, place: &Place) -> Ty {
        match place {
            Place::Var(v) => v
                .resolve_global()
                .map(|n| self.var_ty(&n))
                .unwrap_or(Ty::Object),
            Place::Field(v, f) => {
                let Some(n) = v.resolve_global() else {
                    return Ty::Object;
                };
                match self.var_ty(&n) {
                    Ty::Class(k) => self
                        .module
                        .field(k as usize, f)
                        .map(|(_, t)| t)
                        .unwrap_or(Ty::Object),
                    _ => Ty::Object,
                }
            }
        }
    }

    /// Take `place` to hold an instance from here on. A field counts
    /// only while its object is known to be one.
    fn assume_place(&mut self, place: &Place) {
        match place {
            Place::Var(v) => {
                self.nonnull.insert(*v);
            }
            Place::Field(v, f) => {
                let object = var(*v, Ty::Object, Span::new(0, 0));
                if self.known_instance(&object) {
                    self.nonnull_fields.insert((*v, f.clone()));
                }
            }
        }
    }

    /// The variables of `body` that hold an instance throughout: each is
    /// first mentioned by a top-level `x = C(...)` and every other
    /// assignment to it, anywhere in the body, is another constructor
    /// call at the top level.
    fn always_instances(&self, body: &[py::Stmt]) -> HashSet<InternedString> {
        use ruff_python_ast::visitor::{Visitor, walk_expr, walk_stmt};
        struct Names {
            mentioned: HashSet<String>,
            stored: HashSet<String>,
        }
        impl<'a> Visitor<'a> for Names {
            fn visit_stmt(&mut self, stmt: &'a py::Stmt) {
                match stmt {
                    py::Stmt::FunctionDef(f) => {
                        self.stored.insert(f.name.to_string());
                        // A nested function may write through nonlocal.
                        walk_stmt(self, stmt);
                    }
                    py::Stmt::ClassDef(c) => {
                        self.stored.insert(c.name.to_string());
                        walk_stmt(self, stmt);
                    }
                    py::Stmt::Global(g) => {
                        self.stored.extend(g.names.iter().map(|n| n.to_string()));
                    }
                    py::Stmt::Nonlocal(g) => {
                        self.stored.extend(g.names.iter().map(|n| n.to_string()));
                    }
                    py::Stmt::Import(i) => {
                        self.stored
                            .extend(i.names.iter().map(|a| a.name.to_string()));
                    }
                    py::Stmt::ImportFrom(i) => {
                        self.stored
                            .extend(i.names.iter().map(|a| a.name.to_string()));
                    }
                    py::Stmt::Try(t) => {
                        for h in &t.handlers {
                            let py::ExceptHandler::ExceptHandler(h) = h;
                            if let Some(n) = &h.name {
                                self.stored.insert(n.to_string());
                            }
                        }
                        walk_stmt(self, stmt);
                    }
                    _ => walk_stmt(self, stmt),
                }
            }
            fn visit_expr(&mut self, expr: &'a py::Expr) {
                if let py::Expr::Name(n) = expr {
                    self.mentioned.insert(n.id.to_string());
                    if !matches!(n.ctx, py::ExprContext::Load) {
                        self.stored.insert(n.id.to_string());
                    }
                }
                walk_expr(self, expr);
            }
        }
        let constructor_of = |value: &py::Expr| -> bool {
            match value {
                py::Expr::Call(c) => match &*c.func {
                    py::Expr::Name(n) => {
                        self.module.class_index.contains_key(n.id.as_str())
                            && !self.is_variable(n.id.as_str())
                    }
                    _ => false,
                },
                _ => false,
            }
        };
        let mut seen: HashSet<String> = HashSet::default();
        let mut candidates: HashSet<String> = HashSet::default();
        let mut disqualified: HashSet<String> = HashSet::default();
        for s in body {
            let mut names = Names {
                mentioned: Default::default(),
                stored: Default::default(),
            };
            names.visit_stmt(s);
            let constructed = match s {
                py::Stmt::Assign(a) if a.targets.len() == 1 && constructor_of(&a.value) => {
                    match &a.targets[0] {
                        py::Expr::Name(n) => Some(n.id.to_string()),
                        _ => None,
                    }
                }
                _ => None,
            };
            if let Some(name) = &constructed {
                // The value's own mentions come first; the target is
                // bound after.
                names.mentioned.remove(name);
                names.stored.remove(name);
                if !seen.contains(name) {
                    candidates.insert(name.clone());
                }
                seen.insert(name.clone());
            }
            // Anything else assigned in this statement is not a
            // constructor result; anything mentioned before its
            // constructor assignment was read unbound or from elsewhere.
            disqualified.extend(names.stored.iter().cloned());
            for m in names.mentioned {
                if !seen.contains(&m) {
                    seen.insert(m.clone());
                    disqualified.insert(m);
                }
            }
        }
        candidates
            .difference(&disqualified)
            .filter(|n| matches!(self.var_ty(n), Ty::Class(_)))
            .filter(|n| !self.cells.contains_key(n.as_str()))
            .map(|n| intern(n))
            .collect()
    }

    /// The instance of item `name` a call passing `args` and `keywords`
    /// to the parameters from `first` on goes to, with its signature,
    /// when one was made for the types passed.
    /// A direct call of the module function `name`: the instance made
    /// for the arguments' types where there is one.
    fn call_item(
        &mut self,
        name: &str,
        sig: Sig,
        args: &[py::Expr],
        keywords: &[py::Keyword],
        c: &py::ExprCall,
        span: Span,
    ) -> Result<Val> {
        let (fn_name, sig) = self
            .pick_instance(name, &sig, 0, args, keywords)
            .unwrap_or((name.to_string(), sig));
        Self::check_arguments(self.shown_function(name), 0, &sig, args, keywords, span)?;
        let lowered = self.arguments(name, &sig, args, keywords, c)?;
        if let Ty::Gen(_) = sig.ret {
            return Ok(self.start_generator(name, &sig, lowered, Vec::new(), span));
        }
        let target = self.call_target(&fn_name, &sig.params, &lowered);
        let v = Val {
            node: call(&target, lowered, sig.ret, span),
            ty: sig.ret,
        };
        Ok(self.guard_named(v, &target, span))
    }

    fn pick_instance(
        &self,
        name: &str,
        sig: &Sig,
        first: usize,
        args: &[py::Expr],
        keywords: &[py::Keyword],
    ) -> Option<(String, Sig)> {
        if self.module.specs.is_empty() {
            return None;
        }
        let tys = types::call_types(self.module, sig, first, args, keywords, |e| self.ty_of(e))?;
        let spec = self.module.instance(name, sig, &tys)?;
        Some((spec.name.clone(), spec.sig.clone()))
    }

    /// The function a call to `name` with `args` goes to: the trusted
    /// variant when there is one and every instance-typed argument is
    /// known to be an instance, `name` itself otherwise.
    fn call_target(&self, name: &str, params: &[(String, Ty)], args: &[Node]) -> String {
        if !self.module.trusted.contains(name) {
            return name.to_string();
        }
        let all_known = params
            .iter()
            .zip(args)
            .all(|((_, t), a)| !matches!(t, Ty::Class(_)) || self.known_instance(a));
        if all_known {
            types::trusted_name(name)
        } else {
            name.to_string()
        }
    }

    /// An instance about to be read through: None raises AttributeError
    /// here, so the read can trust the pointer. The check is hoisted
    /// ahead of the expression, and a variable checked once is known
    /// for the rest of the block.
    fn checked_instance(&mut self, object: Val, attr: &str, span: Span) -> Val {
        self.checked_instance_as(
            object,
            "AttributeError",
            &format!("'NoneType' object has no attribute '{attr}'"),
            span,
        )
    }

    /// `object`, with the raise of `exception(message)` ahead of it for
    /// when it is None.
    pub(crate) fn checked_instance_as(
        &mut self,
        object: Val,
        exception: &str,
        message: &str,
        span: Span,
    ) -> Val {
        self.checked_instance_raising(object, exception, str_lit(message, span), span)
    }

    /// [`Self::checked_instance_as`] with the message a string value.
    fn checked_instance_raising(
        &mut self,
        object: Val,
        exception: &str,
        message: Node,
        span: Span,
    ) -> Val {
        if self.known_instance(&object.node) {
            return object;
        }
        let held = match &object.node.node {
            TypedExpression::Variable(name) => {
                self.nonnull.insert(*name);
                object
            }
            _ => {
                let mut pre = Vec::new();
                let held = self.hold(object, &mut pre, span);
                self.hoisted.extend(pre);
                held
            }
        };
        let is_null = binary(
            BinaryOp::Eq,
            as_addr(held.node.clone(), span),
            int_lit(0, span),
            Ty::Bool,
            span,
        );
        let mut raise = Vec::new();
        self.raise_named(exception, message, span, &mut raise);
        self.hoisted.push(TypedNode::new(
            TypedStatement::If(TypedIf {
                condition: Box::new(is_null),
                then_block: TypedBlock {
                    statements: raise,
                    span,
                },
                else_block: None,
                span,
            }),
            Type::Unknown,
            span,
        ));
        held
    }

    /// Raise `exception` with `message` into `out` when the held dynamic
    /// value `v` is None.
    fn raise_if_none(&mut self, v: &Node, exception: &str, message: &str, out: &mut Vec<Stmt>) {
        let span = v.span;
        let is_null = binary(
            BinaryOp::Eq,
            as_addr(v.clone(), span),
            int_lit(0, span),
            Ty::Bool,
            span,
        );
        let mut raise = Vec::new();
        self.raise_named(exception, str_lit(message, span), span, &mut raise);
        out.push(TypedNode::new(
            TypedStatement::If(TypedIf {
                condition: Box::new(is_null),
                then_block: TypedBlock {
                    statements: raise,
                    span,
                },
                else_block: None,
                span,
            }),
            Type::Unknown,
            span,
        ));
    }

    /// `then(v)` when `v` is an instance, `when_null` when it is None.
    fn unless_null(
        &mut self,
        v: Val,
        when_null: Node,
        ty: Ty,
        then: impl FnOnce(&mut Self, Val) -> Node,
    ) -> Node {
        let span = v.node.span;
        if self.known_instance(&v.node) {
            return then(self, v);
        }
        let mut pre = Vec::new();
        let held = self.hold(v, &mut pre, span);
        self.hoisted.extend(pre);
        let is_instance = binary(
            BinaryOp::Ne,
            as_addr(held.node.clone(), span),
            int_lit(0, span),
            Ty::Bool,
            span,
        );
        // What `then` hoists belongs inside the branch.
        let outer = std::mem::take(&mut self.hoisted);
        let value = then(self, held);
        let inner = std::mem::take(&mut self.hoisted);
        self.hoisted = outer;
        let mut out = Vec::new();
        let result = self.conditional_value(
            is_instance,
            (inner, value),
            (Vec::new(), when_null),
            ty,
            span,
            &mut out,
        );
        self.hoisted.extend(out);
        result
    }

    /// The classes the receiver `e`, a value of type `ty`, may be, where
    /// it is an instance.
    fn receiver_set_of(&self, e: &py::Expr, ty: Ty) -> Option<Vec<usize>> {
        match ty {
            Ty::Class(k) => Some(self.module.receiver_set(e, k as usize).into_vec()),
            _ => None,
        }
    }

    /// `obj.attr` read.
    pub(crate) fn attribute(&mut self, object: Val, attr: &str, span: Span) -> Result<Val> {
        self.attribute_via(object, attr, None, span)
    }

    /// `obj.attr` read through a receiver that may be any class of `set`
    /// (every class deriving from its own when `None`). Where those
    /// classes hold kinds of the field that disagree, the read goes by
    /// the instance's class, as a dynamic receiver's does.
    fn attribute_via(
        &mut self,
        object: Val,
        attr: &str,
        set: Option<Vec<usize>>,
        span: Span,
    ) -> Result<Val> {
        // A value known to be None reads as any dynamic value would:
        // the AttributeError is raised at run time.
        let object = if object.ty == Ty::None {
            Val {
                node: self.coerce(object, Ty::Object),
                ty: Ty::Object,
            }
        } else {
            object
        };
        if let Ty::Class(k) = object.ty
            && crate::records::is_record(k as usize)
        {
            crate::records::demote_reached(self.module, object.ty);
        }
        if let Some(arity) = types::bound_method_arity(self.module, object.ty, attr) {
            return self.bound_method(object, attr, arity, span);
        }
        if let Ty::Class(k) = object.ty
            && self.module.packs_arguments(k as usize, attr)
        {
            let packed = crate::callables::packed_method(attr);
            let bound = self.bound_method(object, &packed, 1, span)?;
            return Ok(Val {
                node: call("zb_func_variadic", vec![bound.node], Ty::Object, span),
                ty: Ty::Object,
            });
        }
        // A static or class method read through an instance.
        if let Ty::Class(k) = object.ty
            && let Some(function) = self.static_method_of(k as usize, attr)
        {
            let value = self.function_value(&function, span)?;
            return Ok(Val {
                node: Self::after_none(object.node, value.node, Ty::Object),
                ty: Ty::Object,
            });
        }
        if let Ty::Classes(s) = object.ty {
            let members = types::class_set_members(s);
            if let Some(first) = self.shared_field(&members, attr) {
                let receiver = Val {
                    node: cast(object.node, Ty::Class(first), span),
                    ty: Ty::Class(first),
                };
                return self.attribute_via(receiver, attr, None, span);
            }
            return self.class_set_dispatch(object, &members, attr, span, |this, receiver| {
                let Ty::Class(k) = receiver.ty else {
                    unreachable!()
                };
                let has = this
                    .module
                    .field_via(this.module.class_range(k as usize), attr)
                    .is_some()
                    || this.module.class_attr(k as usize, attr).is_some()
                    || types::bound_method_arity(this.module, receiver.ty, attr).is_some();
                if !has {
                    return Ok(None);
                }
                this.attribute_via(receiver, attr, None, span).map(Some)
            });
        }
        match object.ty {
            Ty::Class(k) => {
                let set = set.unwrap_or_else(|| self.module.class_range(k as usize).collect());
                if self.module.field_mixed(set.iter().copied(), attr) {
                    let object = self.checked_instance(object, attr, span);
                    let boxed = Val {
                        node: self.coerce(object, Ty::Object),
                        ty: Ty::Object,
                    };
                    return self.attribute_via(boxed, attr, None, span);
                }
                let Some((_, ty)) = self.module.field_via(set.iter().copied(), attr) else {
                    // A field only some subclasses have: each of them
                    // reads it, and any other class raises.
                    if self.module.class_attr(k as usize, attr).is_none() {
                        let has = |c: usize| self.module.field(c, attr).is_some();
                        let mut members: Vec<u16> = set
                            .iter()
                            .copied()
                            .filter(|&c| has(c) && !self.module.classes[c].base.is_some_and(has))
                            .map(|c| c as u16)
                            .collect();
                        if !members.is_empty() {
                            members.push(k);
                            let default = k;
                            return self.class_set_dispatch(
                                object,
                                &members,
                                attr,
                                span,
                                |this, receiver| {
                                    if receiver.ty == Ty::Class(default) {
                                        return Ok(None);
                                    }
                                    this.attribute_via(receiver, attr, None, span).map(Some)
                                },
                            );
                        }
                    }
                    // A derived class may have the attribute anew, or keep
                    // a field of the name.
                    let mut members = self.module.attr_overrides(&set, k as usize, attr);
                    if !members.is_empty() {
                        members.push(k);
                        let answers = members.clone();
                        return self.class_set_dispatch(
                            object,
                            &members,
                            attr,
                            span,
                            |this, receiver| {
                                // The classes that read it as this one does.
                                let alike = set
                                    .iter()
                                    .copied()
                                    .filter(|d| {
                                        let of = answers.iter().find(|&&m| {
                                            this.module.class_range(m as usize).contains(d)
                                        });
                                        of.is_some_and(|&m| receiver.ty == Ty::Class(m))
                                    })
                                    .collect();
                                this.attribute_via(receiver, attr, Some(alike), span)
                                    .map(Some)
                            },
                        );
                    }
                    // The class's attribute, once the instance is known
                    // not to be None.
                    let class_attr = self.class_attr_of(k as usize, attr, false, span)?;
                    let object = self.checked_instance(object, attr, span);
                    let value = self.class_attr_read(&class_attr, span);
                    let evaluated = TypedNode::new(
                        TypedStatement::Expression(Box::new(object.node)),
                        Type::Unknown,
                        span,
                    );
                    return Ok(Val {
                        node: Self::block_value(vec![evaluated], value.node, value.ty, span),
                        ty: value.ty,
                    });
                };
                let mut object = self.checked_instance(object, attr, span);
                if self.slot_of(k as usize, attr) {
                    let mut pre = Vec::new();
                    object = self.hold(object, &mut pre, span);
                    self.hoisted.extend(pre);
                    self.check_stored(&object.node, k as usize, attr, span);
                }
                let own = self.falls_back(k as usize, attr).then(|| {
                    let mut pre = Vec::new();
                    let held = Val {
                        node: object.node.clone(),
                        ty: object.ty,
                    };
                    object = self.hold(held, &mut pre, span);
                    self.hoisted.extend(pre);
                    object.node.clone()
                });
                let stored = field_storage(ty);
                let field = node(
                    TypedExpression::Field(TypedFieldAccess {
                        object: Box::new(object.node),
                        field: intern(attr),
                    }),
                    stored,
                    span,
                );
                let value = Val {
                    node: self.field_out(field, ty, span),
                    ty,
                };
                Ok(match own {
                    Some(object) => self.own_or_shared(value, &object, k as usize, attr, span),
                    None => value,
                })
            }
            Ty::Object => {
                self.module.attr_reads.borrow_mut().insert(attr.to_string());
                let v = Val {
                    node: call(&getattr_name(attr), vec![object.node], Ty::Object, span),
                    ty: Ty::Object,
                };
                Ok(self.guard(v, span))
            }
            Ty::HostModule(module) => {
                let ty = self.module.host_member(module, attr);
                self.host_attribute(object, attr, ty, 0, span)
            }
            Ty::HostClass(module, class) => {
                let (ty, key) = self
                    .module
                    .host_class(module, class)
                    .fields
                    .iter()
                    .find(|field| field.is_static && field.name == attr)
                    .map(|field| (self.module.host_type(&field.ty), field.key))
                    .unwrap_or((Ty::Object, 0));
                self.host_attribute(object, attr, ty, key, span)
            }
            Ty::HostObject(module, class) => {
                let field = self
                    .module
                    .host_class(module, class)
                    .fields
                    .iter()
                    .find(|field| !field.is_static && field.name == attr)
                    .cloned();
                // A field at a fixed place in the object is read there.
                if let Some(field) = &field
                    && let Some(native) = &field.native
                    && let Some((place, _)) =
                        self.native_field_place(object.node.clone(), native, span)
                {
                    let ty = self.module.host_type(&field.ty);
                    return Ok(Val {
                        node: self.native_result(place, &native.ty, ty, span),
                        ty,
                    });
                }
                let (ty, key) = field
                    .map(|field| (self.module.host_type(&field.ty), field.key))
                    .unwrap_or((Ty::Object, 0));
                self.host_attribute(object, attr, ty, key, span)
            }
            // An array's typecode and element size are its type's.
            Ty::List(Elem::Array(c)) if matches!(attr, "typecode" | "itemsize") => {
                let (value, ty) = if attr == "typecode" {
                    (str_lit(c.letter(), span), Ty::Str)
                } else {
                    (int_lit(c.itemsize(), span), Ty::Int)
                };
                let evaluated = TypedNode::new(
                    TypedStatement::Expression(Box::new(object.node)),
                    Type::Unknown,
                    span,
                );
                Ok(Val {
                    node: Self::block_value(vec![evaluated], value, ty, span),
                    ty,
                })
            }
            // The parts of a real number as a complex one has them.
            Ty::Int | Ty::Bool if matches!(attr, "real" | "imag" | "numerator" | "denominator") => {
                let v = self.coerce(object, Ty::Int);
                let node = match attr {
                    "real" | "numerator" => v,
                    "imag" => Self::after_none(v, int_lit(0, span), Ty::Int),
                    _ => Self::after_none(v, int_lit(1, span), Ty::Int),
                };
                Ok(Val { node, ty: Ty::Int })
            }
            Ty::Float if matches!(attr, "real" | "imag") => {
                let node = if attr == "real" {
                    object.node
                } else {
                    Self::after_none(
                        object.node,
                        node(
                            TypedExpression::Literal(TypedLiteral::Float(0.0)),
                            Ty::Float,
                            span,
                        ),
                        Ty::Float,
                    )
                };
                Ok(Val {
                    node,
                    ty: Ty::Float,
                })
            }
            // A file's state, as `closed` and `name` read it.
            Ty::File(_) if attr == "closed" => Ok(Val {
                node: call("zb_file_closed", vec![object.node], Ty::Bool, span),
                ty: Ty::Bool,
            }),
            Ty::File(_) if attr == "name" => Ok(Val {
                node: call("zb_file_name", vec![object.node], Ty::Str, span),
                ty: Ty::Str,
            }),
            other => Err(crate::diagnostics::unsupported_attribute(
                &self.type_name(other),
                attr,
                span,
            )),
        }
    }

    fn host_attribute(
        &mut self,
        object: Val,
        attr: &str,
        ty: Ty,
        key: u64,
        span: Span,
    ) -> Result<Val> {
        self.module.attr_reads.borrow_mut().insert(attr.to_string());
        if ty == Ty::Float {
            return Ok(Val {
                node: if key == 0 {
                    call(
                        "zb_foreign_get_float",
                        vec![self.coerce(object, Ty::Object), str_lit(attr, span)],
                        Ty::Float,
                        span,
                    )
                } else {
                    call(
                        "zb_foreign_get_float_key",
                        vec![self.coerce(object, Ty::Object), int_lit(key as i64, span)],
                        Ty::Float,
                        span,
                    )
                },
                ty,
            });
        }
        let dynamic = Val {
            node: call(
                &getattr_name(attr),
                vec![self.coerce(object, Ty::Object)],
                Ty::Object,
                span,
            ),
            ty: Ty::Object,
        };
        let guarded = self.guard(dynamic, span);
        Ok(Val {
            node: self.coerce(guarded, ty),
            ty,
        })
    }

    /// `str.upper`, `dict.get`, `list.append`: the method as a function
    /// of the receiver and the arguments every call must give.
    fn unbound_builtin_method(&mut self, a: &py::ExprAttribute, span: Span) -> Result<Option<Val>> {
        let py::Expr::Name(t) = &*a.value else {
            return Ok(None);
        };
        let name = t.id.as_str();
        if self.is_variable(name)
            || self.module.funcs.contains_key(name)
            || self.module.class_index.contains_key(name)
            || self.module.imported_name(name).is_some()
        {
            return Ok(None);
        }
        let receiver = match name {
            "str" => Ty::Str,
            "dict" => types::dynamic_dict(),
            "set" => types::dynamic_set(false),
            "list" => Ty::List(Elem::Object),
            _ => return Ok(None),
        };
        let method = a.attr.as_str();
        let given = match types::builtin_method_counts(receiver, method) {
            Some((fewest, _)) => fewest,
            None => match types::bound_method_arity(self.module, receiver, method) {
                Some(zyntax_builtins::functions::VARIADIC_ARITY) => 0,
                Some(arity) => arity as usize,
                None => return Ok(None),
            },
        };
        let params: Vec<String> = (0..=given).map(|i| format!("a{i}")).collect();
        let text = format!(
            "lambda {}: a0.{method}({})",
            params.join(", "),
            params[1..].join(", ")
        );
        let parsed = ruff_python_parser::parse_expression(&text).expect("a method call parses");
        let py::Expr::Lambda(lambda) = &*parsed.into_syntax().body else {
            unreachable!("the source is a lambda")
        };
        Ok(Some(self.lambda(lambda, span)?))
    }

    /// The body of a bound method of a str, dict or set: the packed
    /// arguments, then the call for the number given, and the TypeError
    /// when no call takes that many.
    fn builtin_bound_body(
        &mut self,
        child: &mut Lowerer<'_>,
        receiver_ty: Ty,
        held: Val,
        method: &str,
        body: &mut Vec<Stmt>,
        span: Span,
    ) -> Result<()> {
        let (fewest, most) =
            types::builtin_method_counts(receiver_ty, method).expect("a bound method");
        let packed = var(intern("a0"), Ty::Object, span);
        let args = call(
            "zb_list_unbox_any",
            vec![packed],
            Ty::List(Elem::Object),
            span,
        );
        let count = method_call(args.clone(), "len", Vec::new(), Ty::Int, span);
        child.locals.vars.insert("r".to_string(), receiver_ty);
        // What reading the receiver out of the record needed comes first.
        body.append(&mut child.hoisted);
        body.push(TypedNode::new(
            TypedStatement::Let(TypedLet {
                name: intern("r"),
                ty: ir(receiver_ty),
                mutability: Mutability::Immutable,
                initializer: Some(Box::new(held.node)),
                span,
            }),
            Type::Unknown,
            span,
        ));
        for given in fewest..=most {
            let names: Vec<String> = (0..given).map(|i| format!("x{i}")).collect();
            let mut branch = Vec::new();
            for (i, name) in names.iter().enumerate() {
                child.locals.vars.insert(name.clone(), Ty::Object);
                branch.push(TypedNode::new(
                    TypedStatement::Let(TypedLet {
                        name: intern(name),
                        ty: ir(Ty::Object),
                        mutability: Mutability::Immutable,
                        initializer: Some(Box::new(call(
                            "zb_list_get_unchecked_any",
                            vec![args.clone(), int_lit(i as i64, span)],
                            Ty::Object,
                            span,
                        ))),
                        span,
                    }),
                    Type::Unknown,
                    span,
                ));
            }
            let source = format!("r.{method}({})", names.join(", "));
            let parsed =
                ruff_python_parser::parse_expression(&source).expect("a bound method call parses");
            let expr = parsed.into_syntax().body;
            let outer = std::mem::take(&mut child.hoisted);
            let result = child.expr(&expr)?;
            let boxed = child.coerce(result, Ty::Object);
            branch.append(&mut child.hoisted);
            child.hoisted = outer;
            branch.push(TypedNode::new(
                TypedStatement::Return(Some(Box::new(boxed))),
                Type::Unknown,
                span,
            ));
            body.push(TypedNode::new(
                TypedStatement::If(TypedIf {
                    condition: Box::new(binary(
                        BinaryOp::Eq,
                        count.clone(),
                        int_lit(given as i64, span),
                        Ty::Bool,
                        span,
                    )),
                    then_block: TypedBlock {
                        statements: branch,
                        span,
                    },
                    else_block: None,
                    span,
                }),
                Type::Unknown,
                span,
            ));
        }
        // CPython's wording for a count that no call takes.
        let owner = match receiver_ty {
            Ty::Str => "str",
            Ty::Dict(_) => "dict",
            _ => "set",
        };
        let plural = |n: usize| if n == 1 { "" } else { "s" };
        let (low, high) = if fewest == most {
            let rule = match fewest {
                0 => "takes no arguments".to_string(),
                1 => "takes exactly one argument".to_string(),
                n => format!("takes exactly {n} arguments"),
            };
            let head = format!("{owner}.{method}() {rule} (");
            (
                (head.clone(), " given)".to_string()),
                (head, " given)".to_string()),
            )
        } else if matches!(method, "split" | "rsplit") {
            let head = format!("{method}() takes at most {most} arguments (");
            (
                (head.clone(), " given)".to_string()),
                (head, " given)".to_string()),
            )
        } else {
            (
                (
                    format!(
                        "{method} expected at least {fewest} argument{}, got ",
                        plural(fewest)
                    ),
                    String::new(),
                ),
                (
                    format!(
                        "{method} expected at most {most} argument{}, got ",
                        plural(most)
                    ),
                    String::new(),
                ),
            )
        };
        for (test, (head, tail)) in [
            (
                binary(
                    BinaryOp::Lt,
                    count.clone(),
                    int_lit(fewest as i64, span),
                    Ty::Bool,
                    span,
                ),
                low,
            ),
            (
                binary(
                    BinaryOp::Gt,
                    count.clone(),
                    int_lit(most as i64, span),
                    Ty::Bool,
                    span,
                ),
                high,
            ),
        ] {
            let message = call(
                "zb_str_concat3",
                vec![
                    str_lit(&head, span),
                    call("zb_str_of_int", vec![count.clone()], Ty::Str, span),
                    str_lit(&tail, span),
                ],
                Ty::Str,
                span,
            );
            let mut fail = Vec::new();
            child.raise_named("TypeError", message, span, &mut fail);
            body.push(TypedNode::new(
                TypedStatement::If(TypedIf {
                    condition: Box::new(test),
                    then_block: TypedBlock {
                        statements: fail,
                        span,
                    },
                    else_block: None,
                    span,
                }),
                Type::Unknown,
                span,
            ));
        }
        Ok(())
    }

    /// A function record with the receiver held in its first cell.
    fn bound_method(&mut self, receiver: Val, method: &str, arity: i64, span: Span) -> Result<Val> {
        let receiver = if matches!(receiver.ty, Ty::Class(_)) {
            self.checked_instance(receiver, method, span)
        } else {
            receiver
        };
        let code = self.lifted_name(&format!("bound${method}"));
        let receiver_ty = receiver.ty;
        let pop_list = method == "pop" && matches!(receiver_ty, Ty::List(_));
        let variadic = arity == zyntax_builtins::functions::VARIADIC_ARITY;
        let params: Vec<(String, Ty)> = (0..if variadic { 0 } else { arity as usize })
            .map(|i| (format!("a{i}"), Ty::Object))
            .collect();
        let mut defaults = vec![None; params.len()];
        if let Ty::Class(k) = receiver_ty
            && let Some((declared, _)) = self.module.method_sig(k as usize, method)
        {
            let of_method = declared.defaults.get(1..).unwrap_or_default();
            // A call may leave out only a run of arguments at the end.
            let given = of_method.iter().take_while(|d| d.is_none()).count();
            if of_method[given..].iter().all(Option::is_some) && of_method.len() == params.len() {
                defaults = of_method.to_vec();
            }
            let taken: Vec<(String, bool)> = declared
                .params
                .iter()
                .skip(1)
                .zip(&defaults)
                .map(|((name, _), default)| (name.clone(), default.is_none()))
                .collect();
            let taken = (!crate::callables::is_binder(method)).then_some(taken);
            self.note_signature(&code, method, taken, None);
        }
        let sig = Sig {
            none_params: Vec::new(),
            params: params.clone(),
            ret: Ty::Object,
            defaults,
        };
        let default_cells = self.default_values(&sig)?;
        let mut locals = Locals::default();
        locals.vars.extend(params.iter().cloned());
        let mut child = Lowerer::new(
            self.module,
            &code,
            sig,
            locals,
            &Scope::default(),
            Vec::new(),
            HashMap::default(),
        );
        let env = var(intern("env"), Ty::List(Elem::Object), span);
        let held = Val {
            node: call(
                "zb_list_get_any",
                vec![env, int_lit(RECORD_CELLS_AT as i64, span)],
                Ty::Object,
                span,
            ),
            ty: Ty::Object,
        };
        let receiver_node = child.coerce(held, receiver_ty);
        let held = Val {
            node: receiver_node,
            ty: receiver_ty,
        };
        let mut body = Vec::new();
        let result = if variadic && !pop_list {
            self.builtin_bound_body(&mut child, receiver_ty, held, method, &mut body, span)?;
            Val {
                node: node(TypedExpression::Literal(TypedLiteral::Null), Ty::None, span),
                ty: Ty::None,
            }
        } else if pop_list {
            let packed = var(intern("a0"), Ty::Object, span);
            let args = call(
                "zb_list_unbox_any",
                vec![packed],
                Ty::List(Elem::Object),
                span,
            );
            let count = method_call(args.clone(), "len", Vec::new(), Ty::Int, span);
            let too_many = binary(
                BinaryOp::Gt,
                count.clone(),
                int_lit(1, span),
                Ty::Bool,
                span,
            );
            let mut fail = Vec::new();
            child.raise_named(
                "TypeError",
                str_lit("pop() takes at most one argument", span),
                span,
                &mut fail,
            );
            body.push(TypedNode::new(
                TypedStatement::If(TypedIf {
                    condition: Box::new(too_many),
                    then_block: TypedBlock {
                        statements: fail,
                        span,
                    },
                    else_block: None,
                    span,
                }),
                Type::Unknown,
                span,
            ));
            let index = intern("index");
            body.push(TypedNode::new(
                TypedStatement::Let(TypedLet {
                    name: index,
                    ty: ir(Ty::Int),
                    mutability: Mutability::Mutable,
                    initializer: Some(Box::new(int_lit(-1, span))),
                    span,
                }),
                Type::Unknown,
                span,
            ));
            let read = Val {
                node: call(
                    "zb_list_get_any",
                    vec![args, int_lit(0, span)],
                    Ty::Object,
                    span,
                ),
                ty: Ty::Object,
            };
            child.guards = false;
            let read = child.coerce(read, Ty::Int);
            child.guards = true;
            let assign = TypedNode::new(
                TypedStatement::Expression(Box::new(binary(
                    BinaryOp::Assign,
                    var(index, Ty::Int, span),
                    read,
                    Ty::None,
                    span,
                ))),
                Type::Unknown,
                span,
            );
            body.push(TypedNode::new(
                TypedStatement::If(TypedIf {
                    condition: Box::new(binary(
                        BinaryOp::Eq,
                        count,
                        int_lit(1, span),
                        Ty::Bool,
                        span,
                    )),
                    then_block: TypedBlock {
                        statements: vec![assign, child.pending_check(span)],
                        span,
                    },
                    else_block: None,
                    span,
                }),
                Type::Unknown,
                span,
            ));
            let Ty::List(e) = receiver_ty else {
                unreachable!()
            };
            Val {
                node: elem_call("pop", e, vec![held.node, var(index, Ty::Int, span)], span),
                ty: e.ty(),
            }
        } else {
            let source = format!(
                "f({})",
                (0..arity as usize)
                    .map(|i| format!("a{i}"))
                    .collect::<Vec<_>>()
                    .join(", ")
            );
            let parsed = ruff_python_parser::parse_expression(&source)
                .expect("bound method arguments parse");
            let py::Expr::Call(c) = &*parsed.into_syntax().body else {
                unreachable!()
            };
            match receiver_ty {
                Ty::List(e) => {
                    let ty = match method {
                        "index" | "count" => Ty::Int,
                        "copy" | "tolist" => Ty::List(e),
                        _ => Ty::None,
                    };
                    child.method(held, method, &c.arguments.args, ty, span)?
                }
                Ty::Class(k) => {
                    let (sig, _) = child
                        .module
                        .method_sig(k as usize, method)
                        .expect("found at binding");
                    let mut args = Vec::new();
                    for (expr, (_, ty)) in c.arguments.args.iter().zip(sig.params.iter().skip(1)) {
                        args.push(child.expr_as(expr, *ty)?);
                    }
                    child
                        .invoke(k as usize, method, held.node, args, span)
                        .expect("found at binding")
                }
                _ => unreachable!(),
            }
        };
        body.append(&mut child.hoisted);
        let boxed = child.boxed_result(result, &mut body, span);
        body.append(&mut child.hoisted);
        body.push(TypedNode::new(
            TypedStatement::Return(Some(Box::new(boxed))),
            Type::Unknown,
            span,
        ));
        child.defaults_after_cells = 1;
        let mut function = child.lifted_function(&code, &params, body, span);
        if variadic {
            function.params.push(parameter("a0", Ty::Object, span));
        }
        self.module.lifted.borrow_mut().push(function);
        let word = if variadic {
            zyntax_builtins::functions::VARIADIC_WORD
        } else {
            let most = arity as usize;
            zyntax_builtins::functions::arity_word(most - default_cells.len(), most)
        };
        let number = {
            let mut names = self.module.bound_names.borrow_mut();
            let next = names.len() as u16;
            *names.entry(method.to_string()).or_insert(next)
        };
        let word = zyntax_builtins::functions::bound_word(word, number);
        let word = zyntax_builtins::functions::numbered_word(word, code_number(self.module, &code));
        let cell = self.coerce(receiver, Ty::Object);
        let mut cells = vec![Val {
            node: cell,
            ty: Ty::Object,
        }];
        cells.extend(default_cells);
        let cells = self.list_of(cells, Elem::Object, span);
        Ok(Val {
            node: call(
                "zb_func_new",
                vec![code_of(&code, span), int_lit(word, span), cells],
                Ty::Object,
                span,
            ),
            ty: Ty::Object,
        })
    }

    /// `obj.attr = value` as a statement expression, through a receiver
    /// that may be any class of `set`, as [`Self::attribute_via`] reads.
    fn set_attribute_via(
        &mut self,
        object: Val,
        attr: &str,
        value: Val,
        set: Option<Vec<usize>>,
        span: Span,
    ) -> Result<Node> {
        let raw = std::mem::take(&mut self.raw_store);
        // The field may now hold anything, on this object or another
        // that aliases it.
        self.nonnull_fields.retain(|(_, field)| field != attr);
        let object = if object.ty == Ty::None {
            Val {
                node: self.coerce(object, Ty::Object),
                ty: Ty::Object,
            }
        } else {
            object
        };
        if let Ty::Classes(s) = object.ty {
            let members = types::class_set_members(s);
            if let Some(first) = self.shared_field(&members, attr) {
                let receiver = Val {
                    node: cast(object.node, Ty::Class(first), span),
                    ty: Ty::Class(first),
                };
                self.raw_store = raw;
                return self.set_attribute_via(receiver, attr, value, None, span);
            }
            let mut pre = Vec::new();
            let value = self.hold(value, &mut pre, span);
            self.hoisted.extend(pre);
            let done =
                self.class_set_dispatch(object, &members, attr, span, |this, receiver| {
                    this.raw_store = raw;
                    let write =
                        this.set_attribute_via(receiver, attr, value.clone(), None, span)?;
                    Ok(Some(Val {
                        node: Self::block_value(
                            vec![TypedNode::new(
                                TypedStatement::Expression(Box::new(write)),
                                Type::Unknown,
                                span,
                            )],
                            node(TypedExpression::Literal(TypedLiteral::Null), Ty::None, span),
                            Ty::None,
                            span,
                        ),
                        ty: Ty::None,
                    }))
                })?;
            return Ok(done.node);
        }
        match object.ty {
            Ty::Class(k) => {
                if crate::records::is_record(k as usize) {
                    crate::records::demote_reached(self.module, object.ty);
                }
                if !raw && self.module.reaches(k as usize, "__setattr__") {
                    let object = self.checked_instance(object, attr, span);
                    if self
                        .module
                        .method_owner(k as usize, "__setattr__")
                        .is_some()
                    {
                        let name = Val {
                            node: str_lit(attr, span),
                            ty: Ty::Str,
                        };
                        let given = vec![name, value];
                        return match self.dunder(
                            k as usize,
                            "__setattr__",
                            object.node,
                            given,
                            span,
                        ) {
                            Some(done) => Ok(done.node),
                            None => Err(Error::unsupported_span(
                                "a `__setattr__` that takes anything but a name and a value",
                                span,
                            )),
                        };
                    }
                    let boxed = Val {
                        node: self.coerce(object, Ty::Object),
                        ty: Ty::Object,
                    };
                    return self.set_attribute_via(boxed, attr, value, None, span);
                }
                let set = set.unwrap_or_else(|| self.module.class_range(k as usize).collect());
                if self.module.field_mixed(set.iter().copied(), attr) {
                    let object = self.checked_instance(object, attr, span);
                    let boxed = Val {
                        node: self.coerce(object, Ty::Object),
                        ty: Ty::Object,
                    };
                    self.raw_store = raw;
                    return self.set_attribute_via(boxed, attr, value, None, span);
                }
                let object = self.checked_instance(object, attr, span);
                let Some((_, ty)) = self.module.field_via(set.iter().copied(), attr) else {
                    return Err(Error::unsupported_span(
                        format!(
                            "attribute `{attr}` of {}, which has no such field",
                            self.module.classes[k as usize].name
                        ),
                        span,
                    ));
                };
                let stored = field_storage(ty);
                let mut value = self.field_in(value, ty);
                let mut object = object;
                if self.marks_store(k as usize, attr) {
                    // Making the value may ask whether the attribute is there.
                    let mut pre = Vec::new();
                    object = self.hold(object, &mut pre, span);
                    let held = Val {
                        node: value,
                        ty: stored,
                    };
                    value = self.hold(held, &mut pre, span).node;
                    pre.extend(self.mark_stored(&object.node, k as usize, attr, true, span));
                    self.hoisted.extend(pre);
                }
                let field = node(
                    TypedExpression::Field(TypedFieldAccess {
                        object: Box::new(object.node),
                        field: intern(attr),
                    }),
                    stored,
                    span,
                );
                Ok(binary(BinaryOp::Assign, field, value, Ty::None, span))
            }
            Ty::Object => {
                let writes = if raw {
                    &self.module.raw_writes
                } else {
                    &self.module.attr_writes
                };
                writes.borrow_mut().insert(attr.to_string());
                let v = self.coerce(value, Ty::Object);
                Ok(call(
                    &setattr_name(attr, raw),
                    vec![object.node, v],
                    Ty::None,
                    span,
                ))
            }
            Ty::HostObject(module, class) | Ty::HostClass(module, class) => {
                let static_field = matches!(object.ty, Ty::HostClass(_, _));
                // A field at a fixed place in the object is stored there.
                if let Ty::HostObject(_, _) = object.ty
                    && let Some(field) = self
                        .module
                        .host_class(module, class)
                        .fields
                        .iter()
                        .find(|field| !field.is_static && field.name == attr)
                        .cloned()
                    && field.writable
                    && let Some(native) = &field.native
                    && !matches!(
                        native.ty,
                        crate::NativeType::Str | crate::NativeType::Object { .. }
                    )
                    && let Some((place, p)) =
                        self.native_field_place(object.node.clone(), native, span)
                {
                    let ty = self.module.host_type(&field.ty);
                    let value = self.coerce(value, ty);
                    return Ok(TypedNode::new(
                        TypedExpression::Binary(TypedBinary {
                            op: BinaryOp::Assign,
                            left: Box::new(place),
                            right: Box::new(raw_cast(value, prim(p), span)),
                        }),
                        prim(p),
                        span,
                    ));
                }
                let (ty, key) = self
                    .module
                    .host_class(module, class)
                    .fields
                    .iter()
                    .find(|field| field.is_static == static_field && field.name == attr)
                    .map(|field| (self.module.host_type(&field.ty), field.key))
                    .unwrap_or((Ty::Object, 0));
                self.module
                    .attr_writes
                    .borrow_mut()
                    .insert(attr.to_string());
                let value = self.coerce(value, ty);
                if ty == Ty::Float {
                    return Ok(if key == 0 {
                        call(
                            "zb_foreign_set_float",
                            vec![self.coerce(object, Ty::Object), str_lit(attr, span), value],
                            Ty::None,
                            span,
                        )
                    } else {
                        call(
                            "zb_foreign_set_float_key",
                            vec![
                                self.coerce(object, Ty::Object),
                                int_lit(key as i64, span),
                                value,
                            ],
                            Ty::None,
                            span,
                        )
                    });
                }
                let value = self.coerce(Val { node: value, ty }, Ty::Object);
                Ok(call(
                    &setattr_name(attr, false),
                    vec![self.coerce(object, Ty::Object), value],
                    Ty::None,
                    span,
                ))
            }
            other => Err(Error::unsupported_span(
                format!("assignment to attribute `{attr}` of a {other:?}"),
                span,
            )),
        }
    }

    /// The call of `method` on an instance of class `k`, through the
    /// dispatcher when a subclass overrides it. `args` are already
    /// coerced to the parameter types.
    /// The function a call of `method` on class `k` reaches: the method
    /// itself, or its dispatcher when a subclass overrides it.
    fn invoke_target(&self, k: usize, method: &str) -> Option<String> {
        let owner = self.module.method_owner(k, method)?;
        let (_, fn_name) = self.module.method_sig(k, method)?;
        // A constructor is never dispatched: it is called by its class.
        Some(
            if method == "__init__" || self.module.overriders(owner, method).is_empty() {
                fn_name.to_string()
            } else {
                dispatch_name(fn_name)
            },
        )
    }

    pub(crate) fn invoke(
        &mut self,
        k: usize,
        method: &str,
        receiver: Node,
        args: Vec<Node>,
        span: Span,
    ) -> Option<Val> {
        Some(
            self.invoke_targeted(k, method, receiver, args, None, span)?
                .0,
        )
    }

    /// [`Self::invoke`], also naming the function called, which a
    /// check after the call is attributed to. `instance` is the
    /// method's instance for the arguments' types, when one was made:
    /// its dispatcher preserves those argument types across overrides.
    fn invoke_targeted(
        &mut self,
        k: usize,
        method: &str,
        receiver: Node,
        args: Vec<Node>,
        instance: Option<(String, Sig)>,
        span: Span,
    ) -> Option<(Val, String)> {
        let (sig, fn_name) = self.module.method_sig(k, method)?;
        let mut params = without_self(sig).params;
        let owner = self.module.method_owner(k, method)?;
        let mut target = self.invoke_target(k, method)?;
        let direct = target == fn_name;
        // A dispatched call returns what any method it may reach does.
        let mut ret = if direct {
            sig.ret
        } else {
            self.module.dispatched_ret(owner, method).unwrap_or(sig.ret)
        };
        if let Some((spec_name, spec_sig)) = instance {
            params = without_self(&spec_sig).params;
            if direct {
                ret = spec_sig.ret;
                target = spec_name;
            } else {
                let tys: Vec<_> = spec_sig.params.iter().map(|(_, t)| *t).collect();
                ret = self
                    .module
                    .dispatched_instance_ret(owner, method, &tys)
                    .unwrap_or(spec_sig.ret);
                target = dispatch_name(&spec_name);
            }
        }
        // A method nothing overrides may go to its trusted variant.
        let target = if direct {
            self.call_target(&target, &params, &args)
        } else {
            target
        };
        let receiver = self.coerce(
            Val {
                node: receiver,
                ty: Ty::Class(k as u16),
            },
            Ty::Class(owner as u16),
        );
        let mut all = vec![receiver];
        all.extend(args);
        // A generator method starts its fiber, `self` in the environment
        // with the arguments; a dispatcher over overrides does that for
        // whichever it reaches.
        if matches!(sig.ret, Ty::Gen(_)) && direct {
            let sig = sig.clone();
            let started = self.start_generator(fn_name, &sig, all, Vec::new(), span);
            return Some((started, fn_name.to_string()));
        }
        Some((
            Val {
                node: call(&target, all, ret, span),
                ty: ret,
            },
            target,
        ))
    }

    /// The method `int()` or `float()` asks an instance of class `k` for:
    /// its own, or `__index__` in a class without it.
    fn number_method(&self, k: usize, own: &'static str) -> &'static str {
        let has = |m: &str| self.module.method_sig(k, m).is_some();
        if !has(own) && has("__index__") {
            "__index__"
        } else {
            own
        }
    }

    /// A dunder method call on typed operands, when the class chain
    /// defines it; checked for a raise like any other call.
    pub(crate) fn dunder(
        &mut self,
        k: usize,
        method: &str,
        receiver: Node,
        args: Vec<Val>,
        span: Span,
    ) -> Option<Val> {
        if crate::records::is_record(k) {
            crate::records::demote_reached(self.module, Ty::Class(k as u16));
            return None;
        }
        let (sig, fn_name) = self.module.method_sig(k, method)?;
        if sig.params.len() != args.len() + 1 {
            return None;
        }
        // The instance for the operands' types, when one was made.
        let mut tys = vec![Ty::Unknown];
        tys.extend(args.iter().map(|a| a.ty));
        let instance = self
            .module
            .instance(fn_name, sig, &tys)
            .map(|spec| (spec.name.clone(), spec.sig.clone()));
        let param_sig = instance.as_ref().map(|(_, s)| s).unwrap_or(sig);
        let param_tys: Vec<Ty> = param_sig.params.iter().skip(1).map(|(_, t)| *t).collect();
        let args = args
            .into_iter()
            .zip(param_tys)
            .map(|(a, t)| self.coerce(a, t))
            .collect();
        let (v, target) = self.invoke_targeted(k, method, receiver, args, instance, span)?;
        if !self.guards {
            return Some(v);
        }
        Some(self.guard_named(v, &target, span))
    }

    /// `obj.m(args)` on a receiver of known class.
    #[allow(clippy::too_many_arguments)]
    fn method_on(
        &mut self,
        k: usize,
        receiver: Val,
        method: &str,
        args: &[py::Expr],
        keywords: &[py::Keyword],
        c: &py::ExprCall,
        span: Span,
    ) -> Result<Val> {
        crate::records::demote_reached(self.module, Ty::Class(k as u16));
        // An instance called as a function, whose `__call__` binds its
        // arguments when it runs.
        if method == "__call__" && self.module.packs_arguments(k, method) {
            let callee = self.attribute(receiver, method, span)?;
            let v = self.call_value(callee, args, keywords, c, span)?;
            let ty = self
                .module
                .dispatched_ret(k, method)
                .unwrap_or(Ty::Object)
                .settled();
            return Ok(Val {
                node: self.coerce(v, ty),
                ty,
            });
        }
        self.method_call(k, receiver, method, args, keywords, c, span, true)
    }

    /// `Class.m(obj, args)`: the class's own method, whatever `obj`'s
    /// class overrides.
    #[allow(clippy::too_many_arguments)]
    fn class_method_on(
        &mut self,
        k: usize,
        receiver: Val,
        method: &str,
        args: &[py::Expr],
        keywords: &[py::Keyword],
        c: &py::ExprCall,
        span: Span,
    ) -> Result<Val> {
        self.method_call(k, receiver, method, args, keywords, c, span, false)
    }

    #[allow(clippy::too_many_arguments)]
    fn method_call(
        &mut self,
        k: usize,
        receiver: Val,
        method: &str,
        args: &[py::Expr],
        keywords: &[py::Keyword],
        c: &py::ExprCall,
        span: Span,
        dispatched: bool,
    ) -> Result<Val> {
        let Some((sig, fn_name)) = self.module.method_sig(k, method) else {
            // A method only subclasses define goes to whichever the
            // instance's class holds.
            if let Some(sig) = self.module.abstract_sig(k, method) {
                let sig = without_self(&sig);
                let receiver = self.checked_instance(receiver, method, span);
                let lowered = self.arguments(method, &sig, args, keywords, c)?;
                self.module
                    .abstract_calls
                    .borrow_mut()
                    .insert((k, method.to_string()));
                let target = abstract_name(&self.module.classes[k].name, method);
                let mut all = vec![receiver.node];
                all.extend(lowered);
                let v = Val {
                    node: call(&target, all, sig.ret, span),
                    ty: sig.ret,
                };
                return Ok(self.guard_named(v, &target, span));
            }
            // A field holding a callable: the field's value is called.
            // The result is dynamic, as inference types such a call.
            if dispatched
                && self.module.classes[k]
                    .fields
                    .iter()
                    .any(|(f, _)| f == method)
            {
                let callee = self.attribute(receiver, method, span)?;
                let v = match callee.ty {
                    Ty::Class(j) => {
                        self.method_on(j as usize, callee, "__call__", args, keywords, c, span)?
                    }
                    _ => self.call_value(callee, args, keywords, c, span)?,
                };
                return Ok(Val {
                    node: self.coerce(v, Ty::Object),
                    ty: Ty::Object,
                });
            }
            let class_name = &self.module.classes[k].name;
            return Err(
                if matches!(method, "__enter__" | "__exit__" | "__call__" | "__iter__") {
                    // `with` asks for the way out first.
                    let missed = if method == "__enter__"
                        && self.module.method_owner(k, "__exit__").is_none()
                    {
                        "__exit__"
                    } else {
                        method
                    };
                    crate::diagnostics::no_protocol(class_name, missed, span)
                } else {
                    crate::diagnostics::no_attribute(class_name, method, span)
                },
            );
        };
        let instance = self.pick_instance(fn_name, sig, 1, args, keywords);
        let sig = match &instance {
            Some((_, spec_sig)) => without_self(spec_sig),
            None => without_self(sig),
        };
        Self::check_arguments(self.shown_method(k, method), 1, &sig, args, keywords, span)?;
        let receiver = self.checked_instance(receiver, method, span);
        let lowered = self.arguments(method, &sig, args, keywords, c)?;
        if dispatched {
            let (v, target) = self
                .invoke_targeted(k, method, receiver.node, lowered, instance, span)
                .expect("the method was just found");
            return Ok(self.guard_named(v, &target, span));
        }
        let owner = self
            .module
            .method_owner(k, method)
            .expect("the method was just found");
        let fn_name = instance
            .map(|(name, _)| name)
            .unwrap_or_else(|| fn_name.to_string());
        let target = self.call_target(&fn_name, &sig.params, &lowered);
        let receiver = self.coerce(receiver, Ty::Class(owner as u16));
        let mut all = vec![receiver];
        all.extend(lowered);
        let v = Val {
            node: call(&target, all, sig.ret, span),
            ty: sig.ret,
        };
        Ok(self.guard_named(v, &target, span))
    }

    /// `obj.m(args)` on a dynamic receiver: a dispatcher over every class
    /// with such a method, generated once per name and arity.
    fn dynamic_method(
        &mut self,
        receiver: Val,
        method: &str,
        args: &[py::Expr],
        span: Span,
    ) -> Result<Val> {
        let mut lowered = vec![receiver.node];
        for a in args {
            lowered.push(self.expr_as(a, Ty::Object)?);
        }
        self.module
            .dyn_methods
            .borrow_mut()
            .insert((method.to_string(), args.len()));
        let v = Val {
            node: call(&callm_name(method, args.len()), lowered, Ty::Object, span),
            ty: Ty::Object,
        };
        Ok(self.guard(v, span))
    }

    /// `C(args)`: allocate, then `__init__`.
    fn construct(
        &mut self,
        k: usize,
        args: &[py::Expr],
        keywords: &[py::Keyword],
        at: &dyn Ranged,
        span: Span,
    ) -> Result<Val> {
        let name = self.module.classes[k].name;
        let lowered = match self.module.method_sig(k, "__init__") {
            Some((sig, _)) => {
                let sig = without_self(sig);
                let label = self.shown_method(k, "__init__");
                Self::check_arguments(label, 1, &sig, args, keywords, span)?;
                self.arguments(&name, &sig, args, keywords, at)?
            }
            None if args.is_empty() && keywords.is_empty() => Vec::new(),
            None => {
                if let Some(class) = self.program_class(k) {
                    let message = format!("{class}() takes no arguments");
                    return Err(Error::raises_span("TypeError", message, span));
                }
                return unsupported(format!("{name}() takes no arguments"), &at.range());
            }
        };
        let constructor = new_name(&name);
        let v = Val {
            node: call(&constructor, lowered, Ty::Class(k as u16), span),
            ty: Ty::Class(k as u16),
        };
        Ok(self.guard_named(v, &constructor, span))
    }

    /// `super().m(args)`: the base class's method, on `self`.
    fn super_call(
        &mut self,
        method: &str,
        args: &[py::Expr],
        keywords: &[py::Keyword],
        c: &py::ExprCall,
        span: Span,
    ) -> Result<Val> {
        let Some(k) = self.class else {
            return unsupported("super() outside a method", c);
        };
        let Some(base) = self.module.classes[k].base else {
            return unsupported(
                format!(
                    "super() in {}, which has no base class",
                    self.module.classes[k].name
                ),
                c,
            );
        };
        let Some(owner) = self.module.method_owner(base, method) else {
            return unsupported(format!("super().{method}, which no base class defines"), c);
        };
        let (sig, fn_name) = self
            .module
            .method_sig(owner, method)
            .expect("the owner defines it");
        let (fn_name, sig) = self
            .pick_instance(fn_name, sig, 1, args, keywords)
            .unwrap_or_else(|| (fn_name.to_string(), sig.clone()));
        let ret = sig.ret;
        let sig = without_self(&sig);
        let lowered = self.arguments(method, &sig, args, keywords, c)?;
        let self_name = self.sig.params[0].0.clone();
        let receiver = Val {
            node: var(intern(&self_name), Ty::Class(k as u16), span),
            ty: Ty::Class(k as u16),
        };
        let receiver = self.coerce(receiver, Ty::Class(owner as u16));
        let mut all = vec![receiver];
        all.extend(lowered);
        let v = Val {
            node: call(&fn_name, all, ret, span),
            ty: ret,
        };
        Ok(self.guard_named(v, &fn_name, span))
    }

    /// A call through a value whose arguments are bound to its parameters
    /// when it runs: one with keywords or `*` arguments.
    fn call_bound_late(
        &mut self,
        callee: Val,
        args: &[py::Expr],
        keywords: &[py::Keyword],
        c: &py::ExprCall,
        span: Span,
    ) -> Result<Val> {
        if !self.module.funcs.contains_key(crate::callables::CALL_WITH) {
            crate::callables::note_late();
            return unsupported("a call through a value with these arguments", c);
        }
        let mut pre = Vec::new();
        let callee = Val {
            node: self.coerce(callee, Ty::Object),
            ty: Ty::Object,
        };
        let callee = self.hold(callee, &mut pre, span);
        self.hoisted.extend(pre);
        let held = self.name_of(&callee, c.func.range());
        let general =
            crate::callables::general_call(held, args.to_vec(), keywords.to_vec(), c.range());
        self.expr(&general)
    }

    /// A call through a function value: every argument boxed, the result
    /// dynamic.
    fn call_value(
        &mut self,
        callee: Val,
        args: &[py::Expr],
        keywords: &[py::Keyword],
        c: &py::ExprCall,
        span: Span,
    ) -> Result<Val> {
        if !keywords.is_empty()
            || args.len() > zyntax_builtins::functions::MAX_CALL_ARITY
            || args.iter().any(|a| matches!(a, py::Expr::Starred(_)))
        {
            return self.call_bound_late(callee, args, keywords, c, span);
        }
        let mut lowered = vec![self.coerce(callee, Ty::Object)];
        for a in args {
            lowered.push(self.expr_as(a, Ty::Object)?);
        }
        // Where a class defines `__call__`, an instance
        // goes to it and anything else to the function record.
        let callable_class =
            (0..self.module.classes.len()).any(|c| self.module.method_sig(c, "__call__").is_some());
        let node = if callable_class {
            let mut pre = Vec::new();
            let held: Vec<Node> = lowered
                .into_iter()
                .map(|n| {
                    self.hold(
                        Val {
                            node: n,
                            ty: Ty::Object,
                        },
                        &mut pre,
                        span,
                    )
                    .node
                })
                .collect();
            self.module
                .dyn_methods
                .borrow_mut()
                .insert(("__call__".to_string(), args.len()));
            let is_instance = call("zb_any_is_instance", vec![held[0].clone()], Ty::Bool, span);
            let picked = node(
                TypedExpression::If(TypedIfExpr {
                    condition: Box::new(is_instance),
                    then_branch: Box::new(call(
                        &callm_name("__call__", args.len()),
                        held.clone(),
                        Ty::Object,
                        span,
                    )),
                    else_branch: Box::new(call(
                        &format!("zb_call_{}", args.len()),
                        held,
                        Ty::Object,
                        span,
                    )),
                }),
                Ty::Object,
                span,
            );
            Self::block_value(pre, picked, Ty::Object, span)
        } else {
            call(
                &format!("zb_call_{}", args.len()),
                lowered,
                Ty::Object,
                span,
            )
        };
        let v = Val {
            node,
            ty: Ty::Object,
        };
        Ok(self.guard(v, span))
    }

    /// The `p` stored at the address `addr`, an `i64`, as a place to read
    /// or assign: a field of a header-free view struct.
    fn native_at(&self, addr: Node, p: PrimitiveType, span: Span) -> Node {
        let view = Type::Named {
            id: self.module.views[&format!("{p:?}")],
            type_args: Vec::new(),
            const_args: Vec::new(),
            variance: Vec::new(),
            nullability: zyntax_typed_ast::type_registry::NullabilityKind::NonNull,
        };
        TypedNode::new(
            TypedExpression::Field(TypedFieldAccess {
                object: Box::new(raw_cast(addr, view, span)),
                field: intern("v"),
            }),
            prim(p),
            span,
        )
    }

    /// What a native function takes for an object whose word is `word`.
    fn native_pass(&self, word: Node, pass: crate::NativePass, span: Span) -> Node {
        match pass {
            crate::NativePass::Word => word,
            crate::NativePass::Indirect(k) => {
                self.native_at(raw_add(word, k as i64, span), PrimitiveType::I64, span)
            }
        }
    }

    /// `name` declared as the native function `symbol` takes and gives.
    fn declare_native(&self, name: &str, symbol: &str, params: Vec<Type>, ret: Type) {
        self.module
            .native_externs
            .borrow_mut()
            .insert(name.to_string(), (symbol.to_string(), params, ret));
    }

    /// Hoist `value`, of IR type `ty`, into a temporary, returning it.
    fn hold_raw(&mut self, value: Node, ty: Type, span: Span) -> Node {
        let name = self.temp();
        self.hoisted.push(TypedNode::new(
            TypedStatement::Let(TypedLet {
                name,
                ty: ty.clone(),
                mutability: Mutability::Immutable,
                initializer: Some(Box::new(value)),
                span,
            }),
            Type::Unknown,
            span,
        ));
        TypedNode::new(TypedExpression::Variable(name), ty, span)
    }

    /// After a native call that may raise: one load of the host's
    /// pending flag, and when it is set the host's error raised as the
    /// library raises a foreign one.
    fn native_check(&mut self, span: Span) {
        let i64t = prim(PrimitiveType::I64);
        let unit = prim(PrimitiveType::Unit);
        self.declare_native(
            "host$pending_flag",
            "$Host$pending_flag",
            Vec::new(),
            i64t.clone(),
        );
        self.declare_native(
            "host$raise_pending",
            "$Host$raise_pending",
            Vec::new(),
            unit.clone(),
        );
        let flag = self.hold_raw(
            typed_call("host$pending_flag", Vec::new(), i64t, span),
            prim(PrimitiveType::I64),
            span,
        );
        let set = TypedNode::new(
            TypedExpression::Binary(TypedBinary {
                op: BinaryOp::Ne,
                left: Box::new(self.native_at(flag, PrimitiveType::U8, span)),
                right: Box::new(raw_cast(int_lit(0, span), prim(PrimitiveType::U8), span)),
            }),
            prim(PrimitiveType::Bool),
            span,
        );
        let kind = self.temp();
        let raise = vec![
            expression_stmt(
                typed_call("host$raise_pending", Vec::new(), unit, span),
                span,
            ),
            TypedNode::new(
                TypedStatement::Let(TypedLet {
                    name: kind,
                    ty: ir(Ty::Str),
                    mutability: Mutability::Immutable,
                    initializer: Some(Box::new(call(
                        "zb_foreign_error_kind",
                        Vec::new(),
                        Ty::Str,
                        span,
                    ))),
                    span,
                }),
                Type::Unknown,
                span,
            ),
            expression_stmt(
                call(
                    "zb_fatal",
                    vec![
                        var(kind, Ty::Str, span),
                        call("zb_foreign_error_message", Vec::new(), Ty::Str, span),
                    ],
                    Ty::None,
                    span,
                ),
                span,
            ),
            self.pending_check(span),
        ];
        self.hoisted.push(TypedNode::new(
            TypedStatement::If(TypedIf {
                condition: Box::new(set),
                then_block: TypedBlock {
                    statements: raise,
                    span,
                },
                else_block: None,
                span,
            }),
            Type::Unknown,
            span,
        ));
    }

    /// A native result `r` of `ty` as the Python value of type `want`.
    fn native_result(&self, r: Node, ty: &crate::NativeType, want: Ty, span: Span) -> Node {
        match ty {
            crate::NativeType::Str => {
                self.declare_native(
                    "host$text_to_string",
                    "$Host$text_to_string",
                    vec![prim(PrimitiveType::I64)],
                    ir(Ty::Str),
                );
                call("host$text_to_string", vec![r], Ty::Str, span)
            }
            _ => raw_cast(r, ir(want), span),
        }
    }

    /// A call to a host member bound to a native function: one direct
    /// call. `None` when an object operand is not statically of the class
    /// the binding takes, or the call is not one the binding fits; the
    /// protocol serves those.
    fn native_call(
        &mut self,
        receiver: Option<&Val>,
        signature: &crate::HostMethod,
        binding: &crate::NativeBinding,
        args: &[py::Expr],
        keywords: &[py::Keyword],
        span: Span,
    ) -> Result<Option<Val>> {
        if !keywords.is_empty()
            || args.len() != signature.params.len()
            || binding.params.len() != args.len()
        {
            return Ok(None);
        }
        let receiver = match binding.receiver {
            None => None,
            Some(pass) => match receiver {
                Some(v) if matches!(v.ty, Ty::HostObject(_, _)) => Some((v.node.clone(), pass)),
                _ => return Ok(None),
            },
        };
        for ((arg, native), ty) in args.iter().zip(&binding.params).zip(&signature.params) {
            match native {
                crate::NativeType::Void => return Ok(None),
                crate::NativeType::Object { .. } => {
                    let want = self.module.host_type(ty);
                    if !matches!(want, Ty::HostObject(_, _)) || self.ty_of(arg) != want {
                        return Ok(None);
                    }
                }
                _ => {}
            }
        }
        if binding.address != 0 {
            zyntax_compiler::late_symbols::register(&binding.symbol, binding.address as *const u8);
        }
        let i64t = prim(PrimitiveType::I64);
        let mut types = Vec::new();
        let mut operands = Vec::new();
        if let Some((word, pass)) = receiver {
            let word = self.hold_raw(word, i64t.clone(), span);
            operands.push(self.native_pass(word, pass, span));
            types.push(i64t.clone());
        }
        // Every operand is held in order, so the call's own reads of them
        // happen after all of them were evaluated, left to right.
        for ((arg, native), ty) in args.iter().zip(&binding.params).zip(&signature.params) {
            let want = self.module.host_type(ty);
            let value = self.expr_as(arg, want)?;
            let value = self.hold_raw(value, ir(want), span);
            match native {
                crate::NativeType::Str => {
                    let word = raw_cast(value, i64t.clone(), span);
                    operands.push(raw_add(word.clone(), 16, span));
                    let len = self.native_at(word, PrimitiveType::U32, span);
                    operands.push(raw_cast(len, i64t.clone(), span));
                    types.push(i64t.clone());
                    types.push(i64t.clone());
                }
                crate::NativeType::Object { pass, .. } => {
                    operands.push(self.native_pass(value, *pass, span));
                    types.push(i64t.clone());
                }
                other => {
                    let p = native_prim(other).expect("a value operand");
                    operands.push(raw_cast(value, prim(p), span));
                    types.push(prim(p));
                }
            }
        }
        let ret = native_prim(&binding.ret)
            .map(prim)
            .unwrap_or(prim(PrimitiveType::Unit));
        let callee = format!("native${}", binding.symbol);
        self.declare_native(&callee, &binding.symbol, types, ret.clone());
        let called = typed_call(&callee, operands, ret.clone(), span);
        if binding.ret == crate::NativeType::Void {
            self.hoisted.push(expression_stmt(called, span));
            if binding.may_raise {
                self.native_check(span);
            }
            return Ok(Some(Val {
                node: node(TypedExpression::Literal(TypedLiteral::Null), Ty::None, span),
                ty: Ty::None,
            }));
        }
        let result = if binding.may_raise {
            let held = self.hold_raw(called, ret, span);
            self.native_check(span);
            held
        } else {
            called
        };
        let want = self.module.host_type(&signature.ret);
        Ok(Some(Val {
            node: self.native_result(result, &binding.ret, want, span),
            ty: want,
        }))
    }

    /// The place a natively bound field of the object `word` lies at, and
    /// its primitive type.
    fn native_field_place(
        &self,
        word: Node,
        field: &crate::NativeField,
        span: Span,
    ) -> Option<(Node, PrimitiveType)> {
        let p = native_prim(&field.ty)?;
        let payload = self.native_pass(
            raw_cast(word, prim(PrimitiveType::I64), span),
            field.pass,
            span,
        );
        Some((
            self.native_at(raw_add(payload, field.offset as i64, span), p, span),
            p,
        ))
    }

    fn host_arguments(
        &mut self,
        signature: &crate::HostMethod,
        args: &[py::Expr],
        keywords: &[py::Keyword],
        at: &impl Ranged,
    ) -> Result<Vec<Node>> {
        if !keywords.is_empty() {
            return Err(Error::unsupported(
                "keyword arguments in a call of a function the host program supplies",
                at,
            )
            .with_help(crate::diagnostics::KEYWORD_HELP));
        }
        if args.len() != signature.params.len() {
            return unsupported(
                format!(
                    "{}() takes {} argument(s), got {}",
                    signature.name,
                    signature.params.len(),
                    args.len()
                ),
                at,
            );
        }
        args.iter()
            .zip(&signature.params)
            .map(|(arg, ty)| {
                let ty = self.module.host_type(ty);
                let node = self.expr_as(arg, ty)?;
                Ok(self.coerce(Val { node, ty }, Ty::Object))
            })
            .collect()
    }

    fn host_call(
        &mut self,
        callee: Val,
        signature: &crate::HostMethod,
        args: &[py::Expr],
        keywords: &[py::Keyword],
        at: &impl Ranged,
        expected: (Ty, Span),
    ) -> Result<Val> {
        let (ty, span) = expected;
        if let Some(binding) = &signature.native
            && let Some(v) = self.native_call(None, signature, binding, args, keywords, span)?
        {
            return Ok(Val {
                node: self.coerce(v, ty),
                ty,
            });
        }
        if ty == Ty::Float
            && signature.ret == crate::HostType::Float
            && signature
                .params
                .iter()
                .all(|ty| *ty == crate::HostType::Float)
        {
            if !keywords.is_empty() {
                return Err(Error::unsupported(
                    "keyword arguments in a call of a function the host program supplies",
                    at,
                )
                .with_help(crate::diagnostics::KEYWORD_HELP));
            }
            if args.len() != signature.params.len() {
                return unsupported(
                    format!(
                        "{}() takes {} argument(s), got {}",
                        signature.name,
                        signature.params.len(),
                        args.len()
                    ),
                    at,
                );
            }
            let mut lowered = vec![self.coerce(callee, Ty::Object)];
            for arg in args {
                lowered.push(self.expr_as(arg, Ty::Float)?);
            }
            return Ok(Val {
                node: call(
                    &format!("zb_foreign_call_float_{}", args.len()),
                    lowered,
                    Ty::Float,
                    span,
                ),
                ty,
            });
        }
        let mut lowered = vec![self.coerce(callee, Ty::Object)];
        lowered.extend(self.host_arguments(signature, args, keywords, at)?);
        let dynamic = Val {
            node: call(
                &format!("zb_call_{}", args.len()),
                lowered,
                Ty::Object,
                span,
            ),
            ty: Ty::Object,
        };
        let guarded = self.guard(dynamic, span);
        Ok(Val {
            node: self.coerce(guarded, ty),
            ty,
        })
    }

    fn host_construct(
        &mut self,
        callee: Val,
        signature: &crate::HostMethod,
        args: &[py::Expr],
        keywords: &[py::Keyword],
        at: &impl Ranged,
        expected: (Ty, Span),
    ) -> Result<Val> {
        let (ty, span) = expected;
        if let Some(binding) = &signature.native
            && let Some(v) = self.native_call(None, signature, binding, args, keywords, span)?
        {
            return Ok(Val {
                node: self.coerce(v, ty),
                ty,
            });
        }
        let all_float = signature
            .params
            .iter()
            .all(|ty| *ty == crate::HostType::Float);
        let mut lowered = vec![self.coerce(callee, Ty::Object)];
        if all_float {
            if !keywords.is_empty() {
                return Err(Error::unsupported(
                    "keyword arguments in a call of a class the host program supplies",
                    at,
                )
                .with_help(crate::diagnostics::KEYWORD_HELP));
            }
            if args.len() != signature.params.len() {
                return unsupported(
                    format!(
                        "{}() takes {} argument(s), got {}",
                        signature.name,
                        signature.params.len(),
                        args.len()
                    ),
                    at,
                );
            }
            for arg in args {
                lowered.push(self.expr_as(arg, Ty::Float)?);
            }
        } else {
            lowered.extend(self.host_arguments(signature, args, keywords, at)?);
        }
        if matches!(ty, Ty::HostObject(_, _)) {
            let word = Val {
                node: call(
                    &format!(
                        "zb_foreign_construct_{}word_raw_{}",
                        if all_float { "float_" } else { "" },
                        args.len()
                    ),
                    lowered,
                    ty,
                    span,
                ),
                ty,
            };
            return Ok(self.guard_host_word(word, span));
        }
        let dynamic = Val {
            node: call(
                &format!(
                    "zb_foreign_construct_{}{}",
                    if all_float { "float_" } else { "" },
                    args.len()
                ),
                lowered,
                Ty::Object,
                span,
            ),
            ty: Ty::Object,
        };
        let guarded = self.guard(dynamic, span);
        Ok(Val {
            node: self.coerce(guarded, ty),
            ty,
        })
    }

    fn host_float_callable(
        &mut self,
        callee: Val,
        arity: u8,
        args: &[py::Expr],
        keywords: &[py::Keyword],
        at: &impl Ranged,
        span: Span,
    ) -> Result<Val> {
        if !keywords.is_empty() {
            return Err(Error::unsupported(
                "keyword arguments in a call of a function value the host program supplies",
                at,
            )
            .with_help(crate::diagnostics::KEYWORD_HELP));
        }
        if args.len() != arity as usize {
            return unsupported(
                format!(
                    "host closure takes {} argument(s), got {}",
                    arity,
                    args.len()
                ),
                at,
            );
        }
        let mut lowered = vec![self.coerce(callee, Ty::Object)];
        for arg in args {
            lowered.push(self.expr_as(arg, Ty::Float)?);
        }
        Ok(Val {
            node: call(
                &format!("zb_foreign_call_float_{}", arity),
                lowered,
                Ty::Float,
                span,
            ),
            ty: Ty::Float,
        })
    }

    fn host_method(
        &mut self,
        receiver: Val,
        signature: &crate::HostMethod,
        args: &[py::Expr],
        keywords: &[py::Keyword],
        at: &impl Ranged,
        expected: (Ty, Span),
    ) -> Result<Val> {
        let (ty, span) = expected;
        if let Some(binding) = &signature.native
            && let Some(v) =
                self.native_call(Some(&receiver), signature, binding, args, keywords, span)?
        {
            return Ok(Val {
                node: self.coerce(v, ty),
                ty,
            });
        }
        if ty == Ty::Float
            && signature.ret == crate::HostType::Float
            && signature
                .params
                .iter()
                .all(|ty| *ty == crate::HostType::Float)
        {
            if !keywords.is_empty() {
                return Err(Error::unsupported(
                    "keyword arguments in a call of a function the host program supplies",
                    at,
                )
                .with_help(crate::diagnostics::KEYWORD_HELP));
            }
            if args.len() != signature.params.len() {
                return unsupported(
                    format!(
                        "{}() takes {} argument(s), got {}",
                        signature.name,
                        signature.params.len(),
                        args.len()
                    ),
                    at,
                );
            }
            let mut lowered = vec![self.coerce(receiver, Ty::Object)];
            if signature.key == 0 {
                lowered.push(str_lit(&signature.name, span));
            } else {
                lowered.push(int_lit(signature.key as i64, span));
            }
            for arg in args {
                lowered.push(self.expr_as(arg, Ty::Float)?);
            }
            return Ok(Val {
                node: call(
                    &format!(
                        "zb_foreign_invoke_float_{}{}",
                        if signature.key == 0 { "" } else { "key_" },
                        args.len()
                    ),
                    lowered,
                    Ty::Float,
                    span,
                ),
                ty,
            });
        }
        let mut lowered = vec![self.coerce(receiver, Ty::Object)];
        lowered.extend(self.host_arguments(signature, args, keywords, at)?);
        self.module
            .dyn_methods
            .borrow_mut()
            .insert((signature.name.clone(), args.len()));
        let dynamic = Val {
            node: call(
                &callm_name(&signature.name, args.len()),
                lowered,
                Ty::Object,
                span,
            ),
            ty: Ty::Object,
        };
        let guarded = self.guard(dynamic, span);
        Ok(Val {
            node: self.coerce(guarded, ty),
            ty,
        })
    }

    /// A call through a value whose function inference knows: the
    /// record is handed to the function's typed entry along with the
    /// arguments as it declares them, and nothing is boxed. A call that
    /// does not fit the parameters goes through the record, which
    /// reports it as Python does.
    fn call_closure(
        &mut self,
        k: u16,
        callee: Val,
        args: &[py::Expr],
        keywords: &[py::Keyword],
        c: &py::ExprCall,
        span: Span,
    ) -> Result<Val> {
        let info = self.module.closures.borrow()[k as usize].clone();
        if !keywords.is_empty() || args.len() != info.sig.params.len() {
            return self.call_value(callee, args, keywords, c, span);
        }
        // A generator closure: the call starts its fiber, the record
        // being the environment's head.
        if let Ty::Gen(_) = info.sig.ret {
            let record = self.coerce(callee, Ty::Object);
            let record = call(
                "zb_unbox_list_raw_any",
                vec![record],
                Ty::List(Elem::Object),
                span,
            );
            let lowered = self.arguments(&info.name, &info.sig, args, keywords, c)?;
            return Ok(self.start_generator_from(
                &info.typed_name(),
                &info.sig,
                record,
                lowered,
                span,
            ));
        }
        let mut lowered = Vec::new();
        if info.captures {
            let record = self.coerce(callee, Ty::Object);
            lowered.push(call(
                "zb_unbox_list_raw_any",
                vec![record],
                Ty::List(Elem::Object),
                span,
            ));
        }
        lowered.extend(self.arguments(&info.name, &info.sig, args, keywords, c)?);
        let typed = info.typed_name();
        let v = Val {
            node: call(&typed, lowered, info.sig.ret, span),
            ty: info.sig.ret,
        };
        Ok(self.guard_named(v, &typed, span))
    }

    /// A function record: the code address, the arity and the cells.
    /// A function record: the code, the arity word, the cells, then the
    /// values of the parameters with defaults, evaluated here once, as
    /// Python evaluates them where the function is defined.
    fn record(
        &mut self,
        code: &str,
        arity: usize,
        mut cells: Vec<Val>,
        defaults: Vec<Val>,
        span: Span,
    ) -> Val {
        let least = arity - defaults.len();
        cells.extend(defaults);
        let cells = self.list_of(cells, Elem::Object, span);
        let word = zyntax_builtins::functions::numbered_word(
            zyntax_builtins::functions::arity_word(least, arity),
            code_number(self.module, code),
        );
        Val {
            node: call(
                "zb_func_new",
                vec![code_of(code, span), int_lit(word, span), cells],
                Ty::Object,
                span,
            ),
            ty: Ty::Object,
        }
    }

    /// The defaults of a signature, evaluated and boxed, in parameter
    /// order; Python allows them only at the end of the parameters.
    fn default_values(&mut self, sig: &Sig) -> Result<Vec<Val>> {
        let mut out = Vec::new();
        for d in sig.defaults.iter().flatten() {
            out.push(self.expr_as(d, Ty::Object).map(|node| Val {
                node,
                ty: Ty::Object,
            })?);
        }
        Ok(out)
    }

    /// A call through a value holding one of the module functions
    /// `members`: the code number its record holds picks the function,
    /// called by its name as a known function value is. The last is the
    /// one left when none before it matched.
    fn call_func_set(
        &mut self,
        members: &[String],
        args: &[py::Expr],
        keywords: &[py::Keyword],
        c: &py::ExprCall,
        ty: Ty,
        span: Span,
    ) -> Result<Val> {
        let callee = self.expr(&c.func)?;
        let mut pre = Vec::new();
        let record = self.hold(callee, &mut pre, span);
        let code = Val {
            node: call("zb_func_code", vec![record.node], Ty::Int, span),
            ty: Ty::Int,
        };
        let code = self.hold(code, &mut pre, span);
        self.hoisted.extend(pre);
        // One member's call, with what it hoists kept to its branch.
        let branch = |this: &mut Self, name: &str| -> Result<(Vec<Stmt>, Node)> {
            let outer = std::mem::take(&mut this.hoisted);
            let sig = this.module.funcs[name].clone();
            let called = this.call_item(name, sig, args, keywords, c, span);
            let node = called.map(|v| this.coerce(v, ty));
            let inner = std::mem::replace(&mut this.hoisted, outer);
            Ok((inner, node?))
        };
        let (last, rest) = members.split_last().expect("a set of two or more");
        let mut chosen = branch(self, last)?;
        for name in rest.iter().rev() {
            let then = branch(self, name)?;
            self.module.adapters.borrow_mut().insert(name.clone());
            let test = binary(
                BinaryOp::Eq,
                code.node.clone(),
                int_lit(code_number(self.module, &adapter_name(name)).into(), span),
                Ty::Bool,
                span,
            );
            let mut out = Vec::new();
            let picked = self.conditional_value(test, then, chosen, ty, span, &mut out);
            chosen = (out, picked);
        }
        self.hoisted.extend(chosen.0);
        Ok(Val { node: chosen.1, ty })
    }

    /// Whether instances of class `k` may lack their field `attr`.
    fn slot_of(&self, k: usize, attr: &str) -> bool {
        let mut fields = self.module.classes[k].fields.iter();
        fields.any(|(f, _)| crate::presence::of_slot(f) == Some(attr))
    }

    /// Whether a store of `attr` on an instance of class `k` is noted.
    fn marks_store(&self, k: usize, attr: &str) -> bool {
        let own = crate::presence::own_slot(attr);
        self.slot_of(k, attr) || self.module.classes[k].fields.iter().any(|(f, _)| *f == own)
    }

    pub(crate) fn bool_field(&self, object: &Node, field: &str, span: Span) -> Node {
        node(
            TypedExpression::Field(TypedFieldAccess {
                object: Box::new(object.clone()),
                field: intern(field),
            }),
            Ty::Bool,
            span,
        )
    }

    /// Whether the instance `object` of class `k` has the attribute `attr`,
    /// when it may lack it.
    pub(crate) fn is_stored(
        &self,
        object: &Node,
        k: usize,
        attr: &str,
        span: Span,
    ) -> Option<Node> {
        self.slot_of(k, attr)
            .then(|| self.bool_field(object, &crate::presence::slot(attr), span))
    }

    /// The statement that says `object` has the attribute `attr`, or has it
    /// no more, when it may lack it.
    pub(crate) fn mark_stored(
        &self,
        object: &Node,
        k: usize,
        attr: &str,
        there: bool,
        span: Span,
    ) -> Option<Stmt> {
        // Of a class attribute, whether the instance stored its own.
        let own = crate::presence::own_slot(attr);
        let mut fields = self.module.classes[k].fields.iter();
        let slot = match self.is_stored(object, k, attr, span) {
            Some(slot) => slot,
            None if fields.any(|(f, _)| *f == own) => self.bool_field(object, &own, span),
            None => return None,
        };
        let there = node(
            TypedExpression::Literal(TypedLiteral::Bool(there)),
            Ty::Bool,
            span,
        );
        let store = binary(BinaryOp::Assign, slot, there, Ty::None, span);
        Some(TypedNode::new(
            TypedStatement::Expression(Box::new(store)),
            Type::Unknown,
            span,
        ))
    }

    /// Hoists the raise of AttributeError for an `object` that lacks its
    /// attribute `attr`. `object` is a variable.
    pub(crate) fn check_stored(&mut self, object: &Node, k: usize, attr: &str, span: Span) {
        let Some(there) = self.is_stored(object, k, attr, span) else {
            return;
        };
        let lacks = binary(
            BinaryOp::Eq,
            there,
            node(
                TypedExpression::Literal(TypedLiteral::Bool(false)),
                Ty::Bool,
                span,
            ),
            Ty::Bool,
            span,
        );
        let boxed = self.coerce(
            Val {
                node: object.clone(),
                ty: Ty::Class(k as u16),
            },
            Ty::Object,
        );
        let concat = |a: Node, b: Node| binary(BinaryOp::Add, a, b, Ty::Str, span);
        let of = call("zb_any_type", vec![boxed], Ty::Str, span);
        let message = concat(
            concat(str_lit("'", span), of),
            str_lit(&format!("' object has no attribute '{attr}'"), span),
        );
        let mut raise = Vec::new();
        self.raise_named("AttributeError", message, span, &mut raise);
        self.hoisted.push(TypedNode::new(
            TypedStatement::If(TypedIf {
                condition: Box::new(lacks),
                then_block: TypedBlock {
                    statements: raise,
                    span,
                },
                else_block: None,
                span,
            }),
            Type::Unknown,
            span,
        ));
    }

    /// Whether an instance of class `k` reads `attr` from its class until it
    /// stores its own: the program stores it both ways.
    pub(crate) fn falls_back(&self, k: usize, attr: &str) -> bool {
        let own = crate::presence::own_slot(attr);
        let shared = self.module.shared_attr(k, attr);
        shared.is_some_and(|a| a.rewritten)
            && self.module.classes[k].fields.iter().any(|(f, _)| *f == own)
    }

    /// `value`, the field `attr` of `object`, when the instance stored one,
    /// and what class `k` has under the name when it did not.
    pub(crate) fn own_or_shared(
        &mut self,
        value: Val,
        object: &Node,
        k: usize,
        attr: &str,
        span: Span,
    ) -> Val {
        let Some(shared) = self.module.shared_attr(k, attr).cloned() else {
            return value;
        };
        let ty = value.ty;
        let shared = self.class_attr_read(&shared, span);
        let shared = self.coerce(shared, ty);
        let own = self.bool_field(object, &crate::presence::own_slot(attr), span);
        let mut out = Vec::new();
        let node = self.conditional_value(
            own,
            (Vec::new(), value.node),
            (Vec::new(), shared),
            ty,
            span,
            &mut out,
        );
        self.hoisted.extend(out);
        Val { node, ty }
    }

    /// The class whose layout every class of `members` shares up to and
    /// including field `attr`, so the field sits at one offset in each
    /// and holds one kind: a read or write through it is that class's.
    fn shared_field(&self, members: &[u16], attr: &str) -> Option<u16> {
        let layout = |k: u16| -> Option<Vec<Ty>> {
            let fields = &self.module.classes[k as usize].fields;
            let i = fields.iter().position(|(f, _)| f == attr)?;
            Some(
                fields[..=i]
                    .iter()
                    .map(|(_, t)| field_storage(*t))
                    .collect(),
            )
        };
        let first = *members.first()?;
        // The slots that say an attribute is there sit anywhere.
        if members.len() > 1 && members.iter().any(|&k| self.slot_of(k as usize, attr)) {
            return None;
        }
        let shape = layout(first)?;
        for &k in &members[1..] {
            let fields = &self.module.classes[k as usize].fields;
            let names = |c: u16| -> Vec<String> {
                self.module.classes[c as usize]
                    .fields
                    .iter()
                    .take(shape.len())
                    .map(|(f, _)| f.to_string())
                    .collect()
            };
            if fields.len() < shape.len() || layout(k)? != shape || names(k) != names(first) {
                return None;
            }
        }
        Some(first)
    }

    /// `each` on an instance of one of the classes `members`, chosen by
    /// the class index the instance holds: one branch per class with the
    /// receiver as that class, the results joined, the last class the
    /// one left. A None receiver, or one of a class `each` finds without
    /// `attr` (it gives `None`), raises the AttributeError of `attr`.
    fn class_set_dispatch(
        &mut self,
        object: Val,
        members: &[u16],
        attr: &str,
        span: Span,
        each: impl FnMut(&mut Self, Val) -> Result<Option<Val>>,
    ) -> Result<Val> {
        let none = str_lit(
            &format!("'NoneType' object has no attribute '{attr}'"),
            span,
        );
        let missing = |this: &mut Self, k: u16| {
            let class = &this.module.classes[k as usize].name;
            str_lit(&format!("'{class}' object has no attribute '{attr}'"), span)
        };
        self.class_set_dispatch_raising(
            object,
            members,
            "AttributeError",
            none,
            missing,
            span,
            each,
        )
    }

    /// [`Self::class_set_dispatch`] raising `exception` with `none` for a
    /// None receiver and with `missing(k)` for a class `each` finds
    /// nothing on.
    #[allow(clippy::too_many_arguments)]
    fn class_set_dispatch_raising(
        &mut self,
        object: Val,
        members: &[u16],
        exception: &str,
        none: Node,
        mut missing: impl FnMut(&mut Self, u16) -> Node,
        span: Span,
        mut each: impl FnMut(&mut Self, Val) -> Result<Option<Val>>,
    ) -> Result<Val> {
        let first = members[0];
        let as_first = Val {
            node: cast(object.node, Ty::Class(first), span),
            ty: Ty::Class(first),
        };
        let checked = self.checked_instance_raising(as_first, exception, none, span);
        let mut pre = Vec::new();
        let held = self.hold(checked, &mut pre, span);
        let tag = Val {
            node: node(
                TypedExpression::Field(TypedFieldAccess {
                    object: Box::new(held.node.clone()),
                    field: intern("$class"),
                }),
                Ty::Int,
                span,
            ),
            ty: Ty::Int,
        };
        let tag = self.hold(tag, &mut pre, span);
        self.hoisted.extend(pre);
        let mut branches = Vec::with_capacity(members.len());
        for &k in members {
            let outer = std::mem::take(&mut self.hoisted);
            let receiver = Val {
                node: cast(held.node.clone(), Ty::Class(k), span),
                ty: Ty::Class(k),
            };
            let result = each(self, receiver);
            let inner = std::mem::replace(&mut self.hoisted, outer);
            branches.push((k, inner, result?));
        }
        let mut ty = Ty::Unknown;
        for (_, _, v) in &branches {
            if let Some(v) = v {
                ty = match (ty.mask(), v.ty.mask()) {
                    (Some(_), Some(_)) => ty.join_num(v.ty),
                    _ => self.module.join_classes(ty, v.ty),
                };
            }
        }
        let ty = ty.settled();
        let mut coerced = Vec::with_capacity(branches.len());
        for (k, mut statements, v) in branches {
            let outer = std::mem::take(&mut self.hoisted);
            let node = match v {
                Some(v) => self.coerce(v, ty),
                // A class without the attribute raises as Python does.
                None => {
                    let message = missing(self, k);
                    let mut pre = Vec::new();
                    self.raise_named(exception, message, span, &mut pre);
                    self.hoisted.extend(pre);
                    self.zero_of(ty, span)
                }
            };
            statements.append(&mut self.hoisted);
            self.hoisted = outer;
            coerced.push((k, statements, node));
        }
        let (_, last_statements, last_node) = coerced.pop().expect("two or more classes");
        let mut chosen = (last_statements, last_node);
        while let Some((k, statements, node)) = coerced.pop() {
            // The class and its subclasses are one range of class indices.
            let first = int_lit(k as i64, span);
            let end = int_lit(
                k as i64 + self.module.classes[k as usize].descendants as i64,
                span,
            );
            let test = binary(
                BinaryOp::And,
                binary(BinaryOp::Ge, tag.node.clone(), first, Ty::Bool, span),
                binary(BinaryOp::Lt, tag.node.clone(), end, Ty::Bool, span),
                Ty::Bool,
                span,
            );
            let mut out = Vec::new();
            let picked =
                self.conditional_value(test, (statements, node), chosen, ty, span, &mut out);
            chosen = (out, picked);
        }
        self.hoisted.extend(chosen.0);
        Ok(Val { node: chosen.1, ty })
    }

    /// The name of `v`'s type as `type(v).__name__` gives it: known for a
    /// static type, else read from its box.
    fn type_name_of(&mut self, v: &Val, span: Span) -> Node {
        let known = match v.ty {
            Ty::Int => "int",
            Ty::Float => "float",
            Ty::Bool => "bool",
            Ty::Str => "str",
            Ty::Bytes => "bytes",
            Ty::None => "NoneType",
            Ty::List(Elem::Array(_)) => "array",
            Ty::List(_) => "list",
            Ty::Tuple(_) => "tuple",
            Ty::Dict(_) => "dict",
            Ty::Set(_) if tables::frozen(v.ty) => "frozenset",
            Ty::Set(_) => "set",
            // A class with subclasses holds an instance of any of them.
            Ty::Class(k) if self.module.classes[k as usize].descendants <= 1 => {
                return str_lit(&self.module.class_label(k as usize), span);
            }
            _ => {
                let boxed = self.coerce(v.clone(), Ty::Object);
                return call("zb_any_type", vec![boxed], Ty::Str, span);
            }
        };
        str_lit(known, span)
    }

    /// `str(type(v))`: a class of the program shows the module it is in.
    fn class_text(&mut self, v: Val, span: Span) -> Node {
        let mut pre = Vec::new();
        let v = self.hold(v, &mut pre, span);
        self.hoisted.extend(pre);
        let bare = |name: Node| {
            [str_lit("<class '", span), name, str_lit("'>", span)]
                .into_iter()
                .reduce(|a, b| binary(BinaryOp::Add, a, b, Ty::Str, span))
                .expect("three parts")
        };
        match v.ty {
            Ty::List(Elem::Array(_)) => str_lit("<class 'array.array'>", span),
            Ty::Class(k) if self.module.classes[k as usize].descendants <= 1 => str_lit(
                &crate::classes::class_shown(&self.module.classes[k as usize].name),
                span,
            ),
            Ty::Class(_) | Ty::Classes(_) | Ty::Object if !self.module.classes.is_empty() => {
                self.module.class_texts.set(true);
                let x = self.coerce(v, Ty::Object);
                let class = call(CLASS_TEXT_HOOK, vec![x.clone()], Ty::Str, span);
                let name = call("zb_any_type", vec![x.clone()], Ty::Str, span);
                node(
                    TypedExpression::If(TypedIfExpr {
                        condition: Box::new(call("zb_any_is_instance", vec![x], Ty::Bool, span)),
                        then_branch: Box::new(class),
                        else_branch: Box::new(bare(name)),
                    }),
                    Ty::Str,
                    span,
                )
            }
            _ => {
                let name = self.type_name_of(&v, span);
                bare(name)
            }
        }
    }

    /// `instance op other`, or `other op instance` when `reflected`, the
    /// instance one of class set `s`: each class's method for `op`, and
    /// the TypeError Python raises for a class with none.
    fn class_set_operation(
        &mut self,
        op: py::Operator,
        instance: Val,
        other: Val,
        s: u16,
        reflected: bool,
        span: Span,
    ) -> Result<Val> {
        let members = types::class_set_members(s);
        let name = if reflected {
            types::reflected_dunder_name(op)
        } else {
            types::dunder_name(op)
        };
        let mut pre = Vec::new();
        let other = self.hold(other, &mut pre, span);
        self.hoisted.extend(pre);
        let other_name = self.type_name_of(&other, span);
        let unsupported = move |class: Node| {
            let (left, right) = if reflected {
                (other_name.clone(), class)
            } else {
                (class, other_name.clone())
            };
            let head = format!("unsupported operand type(s) for {}: '", op_text(op));
            let parts = [
                str_lit(&head, span),
                left,
                str_lit("' and '", span),
                right,
                str_lit("'", span),
            ];
            parts
                .into_iter()
                .reduce(|a, b| binary(BinaryOp::Add, a, b, Ty::Str, span))
                .expect("five parts")
        };
        let none = unsupported(str_lit("NoneType", span));
        let missing = |this: &mut Self, k: u16| {
            unsupported(str_lit(&this.module.class_label(k as usize), span))
        };
        self.class_set_dispatch_raising(
            instance,
            &members,
            "TypeError",
            none,
            missing,
            span,
            |this, receiver| {
                let Ty::Class(k) = receiver.ty else {
                    unreachable!("a member is a class");
                };
                let arg = Val {
                    node: other.node.clone(),
                    ty: other.ty,
                };
                Ok(this.dunder(k as usize, name, receiver.node, vec![arg], span))
            },
        )
    }

    /// A module function as a value, through an adapter that unboxes
    /// the arguments and boxes the result.
    fn function_value(&mut self, name: &str, span: Span) -> Result<Val> {
        let sig = self.module.funcs[name].clone();
        self.module.adapters.borrow_mut().insert(name.to_string());
        self.note_function(
            &adapter_name(name),
            name,
            &sig,
            self.module.docs.get(name).cloned(),
        );
        Ok(self.held_value(&adapter_name(name), sig, span))
    }

    /// A module class as a value: a record whose call constructs.
    pub(crate) fn class_value(&mut self, k: usize, span: Span) -> Result<Val> {
        let class = self.module.classes[k].name;
        let name = class_adapter_name(&class);
        let binder = crate::callables::binder_name(&class);
        let doc = self.module.docs.get(class.as_str()).cloned();
        self.module.class_adapters.borrow_mut().insert(k);
        // A constructor taking `*args` or keyword-only parameters is
        // reached through its binder.
        if let Some(sig) = self.module.funcs.get(&binder).cloned() {
            self.note_signature(&name, &class, None, doc);
            return Ok(self.held_value(&name, sig, span));
        }
        let sig = constructor_sig(self.module, k);
        self.note_function(&name, &class, &sig, doc);
        Ok(self.held_value(&name, sig, span))
    }

    /// The value of a module function or class: the one record made of
    /// `code`, so that every reading of the name is the same object.
    fn held_value(&mut self, code: &str, sig: Sig, span: Span) -> Val {
        self.module
            .held_values
            .borrow_mut()
            .insert(code.to_string(), sig);
        Val {
            node: call(&held_name(code), Vec::new(), Ty::Object, span),
            ty: Ty::Object,
        }
    }

    /// The signature the record of a builtin is held with.
    fn builtin_sig() -> Sig {
        Sig {
            none_params: Vec::new(),
            params: Vec::new(),
            ret: Ty::Object,
            defaults: Vec::new(),
        }
    }

    /// Whether `x`, a method's answer, is `NotImplemented`.
    pub(crate) fn not_implemented(&mut self, x: Node, span: Span) -> Node {
        let held = self.held_builtin("NotImplemented", span).node;
        call("zb_any_same", vec![x, held], Ty::Bool, span)
    }

    /// A builtin function as a value: the one record of its name.
    fn held_builtin(&mut self, name: &str, span: Span) -> Val {
        self.held_value(&format!("{BUILTIN_CODE}{name}"), Self::builtin_sig(), span)
    }

    /// The record of the builtin `name`, which takes the list of its
    /// arguments.
    fn builtin_record(&mut self, name: &str, span: Span) -> Node {
        let (code, cells) = match name {
            "range" => ("zb_range_call", Vec::new()),
            "frozenset" => ("zb_frozenset_call", Vec::new()),
            _ => (
                "zb_builtin_value_call",
                vec![Val {
                    node: str_lit(name, span),
                    ty: Ty::Str,
                }],
            ),
        };
        let cells = self.list_of(cells, Elem::Object, span);
        call(
            "zb_func_new",
            vec![
                code_of(code, span),
                int_lit(zyntax_builtins::functions::VARIADIC_ARITY, span),
                cells,
            ],
            Ty::Object,
            span,
        )
    }

    /// `struct.unpack(fmt, data)`: the buffer checked for the format's
    /// size, then each field read at its offset into the tuple.
    fn struct_unpack(
        &mut self,
        data: &py::Expr,
        big: bool,
        fields: &[(i64, stdlib::Field)],
        size: i64,
        span: Span,
    ) -> Result<Val> {
        let data = self.expr_as(data, Ty::Bytes)?;
        let mut pre = Vec::new();
        let held = self.hold(
            Val {
                node: data,
                ty: Ty::Bytes,
            },
            &mut pre,
            span,
        );
        pre.push(TypedNode::new(
            TypedStatement::Expression(Box::new(call(
                "zb_struct_expect",
                vec![held.node.clone(), int_lit(size, span)],
                Ty::None,
                span,
            ))),
            Type::Unknown,
            span,
        ));
        pre.push(self.pending_check(span));
        let big = int_lit(big as i64, span);
        let items: Vec<Val> = fields
            .iter()
            .map(|(offset, field)| {
                let node = match *field {
                    stdlib::Field::Int { size, signed } => call(
                        "zb_struct_int",
                        vec![
                            held.node.clone(),
                            int_lit(*offset, span),
                            int_lit(size, span),
                            int_lit(signed as i64, span),
                            big.clone(),
                        ],
                        Ty::Int,
                        span,
                    ),
                    stdlib::Field::Bool => binary(
                        BinaryOp::Ne,
                        call(
                            "zb_struct_int",
                            vec![
                                held.node.clone(),
                                int_lit(*offset, span),
                                int_lit(1, span),
                                int_lit(0, span),
                                big.clone(),
                            ],
                            Ty::Int,
                            span,
                        ),
                        int_lit(0, span),
                        Ty::Bool,
                        span,
                    ),
                    stdlib::Field::Float { size } => call(
                        "zb_struct_float",
                        vec![
                            held.node.clone(),
                            int_lit(*offset, span),
                            int_lit(size, span),
                            big.clone(),
                        ],
                        Ty::Float,
                        span,
                    ),
                    stdlib::Field::Bytes { size } => call(
                        "zb_bytes_slice_raw",
                        vec![
                            held.node.clone(),
                            int_lit(*offset, span),
                            int_lit(*offset + size, span),
                        ],
                        Ty::Bytes,
                        span,
                    ),
                };
                Val {
                    node,
                    ty: field.ty(),
                }
            })
            .collect();
        let ty = types::tuple_of(items.iter().map(|v| v.ty).collect());
        let tuple = self.tuple_of_items(items, ty, span);
        // The buffer's hold and check run ahead of the statement.
        self.hoisted.extend(pre);
        Ok(Val { node: tuple, ty })
    }

    /// `globals()[s]`: the module variable of this file the string
    /// names, boxed; a KeyError for any other string.
    fn globals_lookup(&mut self, key: &py::Expr, span: Span) -> Result<Val> {
        let text = self.expr_as(key, Ty::Str)?;
        let mut pre = Vec::new();
        let held = self.hold(
            Val {
                node: text,
                ty: Ty::Str,
            },
            &mut pre,
            span,
        );
        let file = current_file();
        let prefix = self
            .module
            .files
            .iter()
            .find(|(_, index)| **index == file)
            .map(|(m, _)| format!("{m}$"))
            .unwrap_or_default();
        let mut names: Vec<(String, String)> = self
            .module
            .globals
            .keys()
            .filter_map(|full| {
                full.strip_prefix(prefix.as_str())
                    .filter(|rest| !rest.contains('$'))
                    .map(|short| (short.to_string(), full.clone()))
            })
            .collect();
        names.sort();
        let mut raise = Vec::new();
        self.raise_named("KeyError", held.node.clone(), span, &mut raise);
        raise.push(TypedNode::new(
            TypedStatement::Expression(Box::new(node(
                TypedExpression::Literal(TypedLiteral::Null),
                Ty::Object,
                span,
            ))),
            Type::Unknown,
            span,
        ));
        let mut chosen = Self::block_value(
            raise,
            node(
                TypedExpression::Literal(TypedLiteral::Null),
                Ty::Object,
                span,
            ),
            Ty::Object,
            span,
        );
        for (short, full) in names.into_iter().rev() {
            let value = self.global_read(&full, span);
            let boxed = self.coerce(value, Ty::Object);
            let test = call(
                "zb_str_eq",
                vec![held.node.clone(), str_lit(&short, span)],
                Ty::Bool,
                span,
            );
            chosen = node(
                TypedExpression::If(TypedIfExpr {
                    condition: Box::new(test),
                    then_branch: Box::new(boxed),
                    else_branch: Box::new(chosen),
                }),
                Ty::Object,
                span,
            );
        }
        Ok(Val {
            node: Self::block_value(pre, chosen, Ty::Object, span),
            ty: Ty::Object,
        })
    }

    /// `eval(s)`: the module's function or class the string names, as
    /// a value, or the number it spells. Nothing else is evaluated.
    fn eval_call(&mut self, args: &[py::Expr], c: &py::ExprCall, span: Span) -> Result<Val> {
        let [arg] = args else {
            return unsupported("eval() with these arguments", c);
        };
        let text = self.expr_as(arg, Ty::Str)?;
        let mut pre = Vec::new();
        let held = self.hold(
            Val {
                node: text,
                ty: Ty::Str,
            },
            &mut pre,
            span,
        );
        // The names of the module this function is in.
        let file = current_file();
        let prefix = self
            .module
            .files
            .iter()
            .find(|(_, index)| **index == file)
            .map(|(m, _)| format!("{m}$"))
            .unwrap_or_default();
        let module_level = |name: &str| {
            name.strip_prefix(prefix.as_str())
                .filter(|rest| !rest.contains('$'))
                .map(str::to_string)
        };
        let mut functions: Vec<(String, String)> = self
            .module
            .funcs
            .keys()
            .filter_map(|full| module_level(full).map(|short| (short, full.clone())))
            .collect();
        functions.sort();
        let mut classes: Vec<(String, usize)> = self
            .module
            .class_index
            .iter()
            .filter_map(|(full, &k)| module_level(full).map(|short| (short, k)))
            .collect();
        classes.sort();
        let mut chosen = call("zb_eval_literal", vec![held.node.clone()], Ty::Object, span);
        let mut arms: Vec<(String, Node)> = Vec::new();
        for (short, full) in functions {
            let value = self.function_value(&full, span)?.node;
            arms.push((short, value));
        }
        for (short, k) in classes {
            let value = self.class_value(k, span)?.node;
            arms.push((short, value));
        }
        for (short, value) in arms.into_iter().rev() {
            let test = call(
                "zb_str_eq",
                vec![held.node.clone(), str_lit(&short, span)],
                Ty::Bool,
                span,
            );
            chosen = node(
                TypedExpression::If(TypedIfExpr {
                    condition: Box::new(test),
                    then_branch: Box::new(value),
                    else_branch: Box::new(chosen),
                }),
                Ty::Object,
                span,
            );
        }
        Ok(Val {
            node: Self::block_value(pre, chosen, Ty::Object, span),
            ty: Ty::Object,
        })
    }

    /// A `def` inside this function: lifted to a function of its own
    /// that takes the record, and bound here as a value.
    fn nested_def(&mut self, f: &py::StmtFunctionDef, span: Span) -> Result<Val> {
        if f.parameters.vararg.is_some() || f.parameters.kwarg.is_some() {
            return unsupported("*args / **kwargs", &*f.parameters);
        }
        let scope = Scope::of_function(f);
        let known = self.closure_info(f.range.start().to_u32());
        let sig = match &known {
            Some(info) => info.sig.clone(),
            // The one function a record names gives a dynamic value.
            None => {
                let mut sig = types::declared_sig(f);
                if !matches!(sig.ret, Ty::Gen(_)) {
                    sig.ret = Ty::Object;
                }
                sig
            }
        };
        let (captured, seeds) = self.captures_for(&scope);
        let locals = types::infer_locals_seeded(self.module, &sig, &f.body, &seeds);
        let lifted = match &known {
            Some(info) => info.name.clone(),
            None => self.lifted_name(f.name.as_str()),
        };
        let mut child = Lowerer::new(
            self.module,
            &lifted,
            sig,
            locals,
            &scope,
            captured.clone(),
            seeds,
        );
        let params: Vec<(String, Ty)> = child.sig.params.clone();
        // A nested def that yields is a generator function as a module
        // one is, its arguments and cells arriving in the fiber's
        // environment; the record names a starter that builds that
        // environment from a call's arguments and starts the fiber.
        if child.is_generator {
            // Known: the fiber under the typed name, which a direct call
            // starts; the record names the starter. Unknown: the record
            // is all there is.
            let (fiber, starter) = match &known {
                Some(info) => (info.typed_name(), info.name.clone()),
                None => (lifted.clone(), format!("{lifted}$start")),
            };
            let function = child.function_named(f, &fiber)?;
            self.module.lifted.borrow_mut().push(function);
            if child.sig.defaults.iter().any(Option::is_some) {
                return unsupported("a default on a nested generator", &*f.parameters);
            }
            let adapter = self.generator_starter(&starter, &fiber, &child.sig.clone(), span);
            self.module.lifted.borrow_mut().push(adapter);
            let cells = self.cells_of(&captured, span);
            let sig = child.sig.clone();
            self.note_function(&starter, f.name.as_str(), &sig, docstring(&f.body));
            return Ok(self.record(&starter, params.len(), cells, Vec::new(), span));
        }
        let mut body = child.flagged_locals(span);
        for s in &f.body {
            child.stmt(s, &mut body)?;
        }
        child.body_end(&f.body, span, &mut body);
        child.defaults_after_cells = captured.len();
        self.lift(&mut child, known.as_ref(), &lifted, &params, body, f)?;
        let cells = self.cells_of(&captured, span);
        let sig = child.sig.clone();
        self.note_function(&lifted, f.name.as_str(), &sig, docstring(&f.body));
        let defaults = self.default_values(&sig)?;
        Ok(self.record(&lifted, params.len(), cells, defaults, span))
    }

    /// Keep how the function whose record holds `code` is named and what
    /// it takes, for the calls that bind their arguments when they run.
    fn note_signature(
        &self,
        code: &str,
        name: &str,
        params: Option<Vec<(String, bool)>>,
        doc: Option<String>,
    ) {
        self.module.signatures.borrow_mut().insert(
            code.to_string(),
            types::Signature {
                name: crate::callables::shown(name).to_string(),
                params,
                doc,
            },
        );
    }

    fn note_function(&self, code: &str, name: &str, sig: &Sig, doc: Option<String>) {
        let params = (!crate::callables::is_binder(name)).then(|| {
            sig.params
                .iter()
                .enumerate()
                .map(|(i, (p, _))| (p.clone(), sig.defaults.get(i).is_none_or(Option::is_none)))
                .collect()
        });
        self.note_signature(code, name, params, doc);
    }

    /// The function a generator's record names: the shape every
    /// function value has, starting the fiber for `code` with the
    /// record's cells and the call's arguments in its environment.
    fn generator_starter(
        &mut self,
        name: &str,
        code: &str,
        sig: &Sig,
        span: Span,
    ) -> TypedFunction {
        // A check that fails leaves with a placeholder of this shape.
        let ret = std::mem::replace(&mut self.sig.ret, Ty::Object);
        let mut typed_params = vec![parameter("env", Ty::List(Elem::Object), span)];
        let mut statements = Vec::new();
        let mut args = Vec::new();
        for (i, (_, declared)) in sig.params.iter().enumerate() {
            let arg = format!("a{i}");
            typed_params.push(parameter(&arg, Ty::Object, span));
            let value = self.coerce(
                Val {
                    node: var(intern(&arg), Ty::Object, span),
                    ty: Ty::Object,
                },
                *declared,
            );
            statements.append(&mut self.hoisted);
            args.push(value);
        }
        let record = var(intern("env"), Ty::List(Elem::Object), span);
        let started = self.start_generator_from(code, sig, record, args, span);
        let boxed = self.coerce(started, Ty::Object);
        statements.append(&mut self.hoisted);
        statements.push(TypedNode::new(
            TypedStatement::Return(Some(Box::new(boxed))),
            Type::Unknown,
            span,
        ));
        self.sig.ret = ret;
        TypedFunction {
            name: intern(name),
            annotations: Vec::new(),
            effects: Vec::new(),
            with_handlers: Vec::new(),
            type_params: Vec::new(),
            params: typed_params,
            return_type: ir(Ty::Object),
            body: Some(TypedBlock { statements, span }),
            visibility: Visibility::Public,
            is_async: false,
            is_fiber: false,
            is_pure: false,
            is_external: false,
            calling_convention: zyntax_typed_ast::type_registry::CallingConvention::Default,
            link_name: None,
            module: None,
        }
    }

    /// A lambda: a lifted function returning its one expression.
    fn lambda(&mut self, l: &py::ExprLambda, span: Span) -> Result<Val> {
        let scope = Scope::of_lambda(l);
        let known = self.closure_info(l.range.start().to_u32());
        let mut params: Vec<(String, Ty)> = Vec::new();
        if let Some(ps) = &l.parameters {
            if ps.vararg.is_some() || ps.kwarg.is_some() {
                return unsupported("*args / **kwargs", &**ps);
            }
            for p in ps.iter_non_variadic_params() {
                params.push((p.parameter.name.to_string(), Ty::Object));
            }
        }
        let sig = match &known {
            Some(info) => info.sig.clone(),
            None => Sig {
                none_params: Vec::new(),
                params: params.clone(),
                ret: Ty::Object,
                defaults: l
                    .parameters
                    .as_ref()
                    .map(|ps| {
                        ps.iter_non_variadic_params()
                            .map(|p| p.default.as_deref().cloned())
                            .collect()
                    })
                    .unwrap_or_default(),
            },
        };
        let params = sig.params.clone();
        let (captured, seeds) = self.captures_for(&scope);
        let mut locals = Locals::default();
        for (name, ty) in &params {
            locals.vars.insert(name.clone(), *ty);
        }
        let lifted = match &known {
            Some(info) => info.name.clone(),
            None => self.lifted_name("lambda"),
        };
        let ret = sig.ret;
        let mut child = Lowerer::new(
            self.module,
            &lifted,
            sig,
            locals,
            &scope,
            captured.clone(),
            seeds,
        );
        let value = child.expr_as(&l.body, ret)?;
        let mut body = std::mem::take(&mut child.hoisted);
        body.push(TypedNode::new(
            TypedStatement::Return(Some(Box::new(value))),
            Type::Unknown,
            span,
        ));
        child.defaults_after_cells = captured.len();
        self.lift(&mut child, known.as_ref(), &lifted, &params, body, l)?;
        let cells = self.cells_of(&captured, span);
        let sig = child.sig.clone();
        let defaults = self.default_values(&sig)?;
        if matches!(sig.params.as_slice(), [(p, _)] if p == crate::callables::PACKED) {
            self.note_signature(&lifted, "<lambda>", None, None);
        } else {
            self.note_function(&lifted, "<lambda>", &sig, None);
        }
        Ok(self.record(&lifted, params.len(), cells, defaults, span))
    }

    /// What inference knows of the closure defined at `start` of the
    /// current file, if it is one.
    fn closure_info(&self, start: u32) -> Option<types::ClosureInfo> {
        let k = self.module.closure_at(current_file(), start)?;
        self.module.closures.borrow().get(k as usize).cloned()
    }

    /// Declare a nested body's functions: for a closure inference knows,
    /// its typed entry and the adapter in front of it that the record
    /// names; otherwise the one function every function value has.
    fn lift(
        &mut self,
        child: &mut Lowerer<'_>,
        known: Option<&types::ClosureInfo>,
        lifted: &str,
        params: &[(String, Ty)],
        body: Vec<Stmt>,
        at: &dyn Ranged,
    ) -> Result<()> {
        let span = span_of(&at.range());
        match known {
            Some(info) => {
                if !info.captures && !child.captured.is_empty() {
                    return unsupported(
                        format!(
                            "internal: `{lifted}` captures {} where inference saw no capture",
                            child.captured.join(", ")
                        ),
                        &at.range(),
                    );
                }
                // The body's raising is the typed entry's; the adapter
                // built next adds its own checked reads.
                self.module
                    .raise_facts
                    .borrow_mut()
                    .insert(info.typed_name(), child.raise_fact());
                let typed =
                    child.typed_function(&info.typed_name(), params, body, info.captures, span);
                let adapter =
                    child.adapter_function(lifted, &info.typed_name(), params, info.captures, span);
                let mut lifted = self.module.lifted.borrow_mut();
                lifted.push(typed);
                lifted.push(adapter);
            }
            None => {
                let function = child.lifted_function(lifted, params, body, span);
                self.module.lifted.borrow_mut().push(function);
            }
        }
        Ok(())
    }

    /// Which of this function's cells a nested body uses, in record
    /// order, with their types.
    fn captures_for(&self, scope: &Scope) -> (Vec<String>, HashMap<String, Ty>) {
        let captured: Vec<String> = self
            .cells
            .keys()
            .filter(|n| scope.free.contains(*n))
            .cloned()
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        let seeds = captured
            .iter()
            .map(|n| (n.clone(), self.var_ty(n)))
            .collect();
        (captured, seeds)
    }

    /// The cells named, boxed, for a record.
    fn cells_of(&mut self, captured: &[String], span: Span) -> Vec<Val> {
        captured
            .iter()
            .map(|n| Val {
                node: var(self.cells[n], Ty::List(Elem::Object), span),
                ty: Ty::List(Elem::Object),
            })
            .collect()
    }

    fn lifted_name(&self, inner: &str) -> String {
        let n = self.module.counter.get();
        self.module.counter.set(n + 1);
        format!("{}${inner}${n}", self.name)
    }

    /// A closure's typed entry: the record when the body reads the
    /// cells in it, then each parameter as inference typed it, to the
    /// result as inference typed it.
    fn typed_function(
        &mut self,
        name: &str,
        params: &[(String, Ty)],
        body: Vec<Stmt>,
        with_env: bool,
        span: Span,
    ) -> TypedFunction {
        let mut typed_params = Vec::new();
        if with_env {
            typed_params.push(parameter("env", Ty::List(Elem::Object), span));
        }
        let mut statements = Vec::new();
        for (pname, declared) in params {
            typed_params.push(parameter(pname, *declared, span));
            // A parameter the body also assigns another type to lives as
            // an object from the start.
            let local = self.var_ty(pname);
            if local != *declared {
                let value = self.coerce(
                    Val {
                        node: var(intern(pname), *declared, span),
                        ty: *declared,
                    },
                    local,
                );
                // What the conversion holds runs ahead of the binding.
                statements.append(&mut self.hoisted);
                statements.push(TypedNode::new(
                    TypedStatement::Let(TypedLet {
                        name: intern(pname),
                        ty: ir(local),
                        mutability: Mutability::Mutable,
                        initializer: Some(Box::new(value)),
                        span,
                    }),
                    Type::Unknown,
                    span,
                ));
            }
        }
        statements.extend(self.cell_prologue(span));
        statements.extend(body);
        // Falling off the end returns None.
        let none = Val {
            node: node(TypedExpression::Literal(TypedLiteral::Null), Ty::None, span),
            ty: Ty::None,
        };
        let none = self.coerce(none, self.sig.ret);
        statements.append(&mut self.hoisted);
        statements.push(TypedNode::new(
            TypedStatement::Return(Some(Box::new(none))),
            Type::Unknown,
            span,
        ));
        TypedFunction {
            name: intern(name),
            annotations: Vec::new(),
            effects: Vec::new(),
            with_handlers: Vec::new(),
            type_params: Vec::new(),
            params: typed_params,
            return_type: ir(self.sig.ret),
            body: Some(TypedBlock { statements, span }),
            visibility: Visibility::Public,
            is_async: false,
            is_fiber: false,
            is_pure: false,
            is_external: false,
            calling_convention: zyntax_typed_ast::type_registry::CallingConvention::Default,
            link_name: None,
            module: None,
        }
    }

    /// What an adapter returns of the call `result`. The fields of a tuple
    /// are not there to box when the call raised.
    fn boxed_result(&mut self, result: Val, out: &mut Vec<Stmt>, span: Span) -> Node {
        let result = if matches!(result.ty, Ty::Tuple(_) | Ty::MaybeTuple(_)) {
            let held = self.hold(result, out, span);
            out.push(self.pending_check(span));
            held
        } else {
            result
        };
        self.coerce(result, Ty::Object)
    }

    /// The adapter a record names for a closure with a typed entry: the
    /// shape every function value has, each argument read out of its
    /// box as the entry's parameter type, the result boxed.
    fn adapter_function(
        &mut self,
        name: &str,
        typed: &str,
        params: &[(String, Ty)],
        with_env: bool,
        span: Span,
    ) -> TypedFunction {
        // A check that fails leaves with a placeholder of this shape.
        let ret = std::mem::replace(&mut self.sig.ret, Ty::Object);
        let mut typed_params = vec![parameter("env", Ty::List(Elem::Object), span)];
        let mut statements = Vec::new();
        let mut args = Vec::new();
        if with_env {
            args.push(var(intern("env"), Ty::List(Elem::Object), span));
        }
        for (i, (_, declared)) in params.iter().enumerate() {
            let arg = format!("a{i}");
            typed_params.push(parameter(&arg, Ty::Object, span));
            let value = self.coerce(
                Val {
                    node: var(intern(&arg), Ty::Object, span),
                    ty: Ty::Object,
                },
                *declared,
            );
            statements.append(&mut self.hoisted);
            args.push(value);
        }
        let result = if let Ty::Gen(_) = ret {
            let sig = Sig {
                ret,
                ..self.sig.clone()
            };
            let env = var(intern("env"), Ty::List(Elem::Object), span);
            if with_env {
                args.remove(0);
            }
            self.start_generator_from(typed, &sig, env, args, span)
        } else {
            Val {
                node: call(typed, args, ret, span),
                ty: ret,
            }
        };
        let boxed = self.boxed_result(result, &mut statements, span);
        statements.append(&mut self.hoisted);
        statements.push(TypedNode::new(
            TypedStatement::Return(Some(Box::new(boxed))),
            Type::Unknown,
            span,
        ));
        self.sig.ret = ret;
        TypedFunction {
            name: intern(name),
            annotations: Vec::new(),
            effects: Vec::new(),
            with_handlers: Vec::new(),
            type_params: Vec::new(),
            params: typed_params,
            return_type: ir(Ty::Object),
            body: Some(TypedBlock { statements, span }),
            visibility: Visibility::Public,
            is_async: false,
            is_fiber: false,
            is_pure: false,
            is_external: false,
            calling_convention: zyntax_typed_ast::type_registry::CallingConvention::Default,
            link_name: None,
            module: None,
        }
    }

    /// This function in the shape every function value has: the record
    /// first, each argument a dynamic value unboxed to its declared type
    /// in a prologue, the result boxed.
    /// `given` unless it is the missing-argument marker, then the record's
    /// element at `slot`.
    fn or_default(&mut self, given: Node, slot: usize, span: Span) -> Node {
        let missing = call(
            "zb_any_same",
            vec![
                given.clone(),
                call("zb_missing_arg", vec![], Ty::Object, span),
            ],
            Ty::Bool,
            span,
        );
        let kept = call(
            "zb_list_get_any",
            vec![
                var(intern("env"), Ty::List(Elem::Object), span),
                int_lit(slot as i64, span),
            ],
            Ty::Object,
            span,
        );
        node(
            TypedExpression::If(TypedIfExpr {
                condition: Box::new(missing),
                then_branch: Box::new(kept),
                else_branch: Box::new(given),
            }),
            Ty::Object,
            span,
        )
    }

    fn lifted_function(
        &mut self,
        name: &str,
        params: &[(String, Ty)],
        body: Vec<Stmt>,
        span: Span,
    ) -> TypedFunction {
        let mut typed_params = vec![parameter("env", Ty::List(Elem::Object), span)];
        let mut statements = Vec::new();
        let first_default = params.len() - self.sig.defaults.iter().flatten().count();
        for (i, (pname, declared)) in params.iter().enumerate() {
            let arg = format!("a{i}");
            typed_params.push(parameter(&arg, Ty::Object, span));
            let local = self.var_ty(pname);
            let given = var(intern(&arg), Ty::Object, span);
            // An argument left out arrives as the marker and takes the
            // default the record keeps after the cells.
            let given = if i >= first_default {
                self.or_default(
                    given,
                    RECORD_CELLS_AT + self.defaults_after_cells + (i - first_default),
                    span,
                )
            } else {
                given
            };
            let value = self.coerce(
                Val {
                    node: given,
                    ty: Ty::Object,
                },
                *declared,
            );
            let value = self.coerce(
                Val {
                    node: value,
                    ty: *declared,
                },
                local,
            );
            // The checked read's pending check, ahead of the binding.
            statements.append(&mut self.hoisted);
            statements.push(TypedNode::new(
                TypedStatement::Let(TypedLet {
                    name: intern(pname),
                    ty: ir(local),
                    mutability: Mutability::Mutable,
                    initializer: Some(Box::new(value)),
                    span,
                }),
                Type::Unknown,
                span,
            ));
        }
        statements.extend(self.cell_prologue(span));
        statements.extend(body);
        // Falling off the end returns None.
        let none = Val {
            node: node(TypedExpression::Literal(TypedLiteral::Null), Ty::None, span),
            ty: Ty::None,
        };
        let none = self.coerce(none, Ty::Object);
        statements.push(TypedNode::new(
            TypedStatement::Return(Some(Box::new(none))),
            Type::Unknown,
            span,
        ));
        TypedFunction {
            name: intern(name),
            annotations: Vec::new(),
            effects: Vec::new(),
            with_handlers: Vec::new(),
            type_params: Vec::new(),
            params: typed_params,
            return_type: ir(Ty::Object),
            body: Some(TypedBlock { statements, span }),
            visibility: Visibility::Public,
            is_async: false,
            // A nested def that yields is a generator like any other.
            is_fiber: self.is_generator,
            is_pure: false,
            is_external: false,
            calling_convention: zyntax_typed_ast::type_registry::CallingConvention::Default,
            link_name: None,
            module: None,
        }
    }

    /// What calls of the module function `name` are refused as: the name
    /// Python shows it by. `None` for a library's function, which may take
    /// less than Python's does.
    fn shown_function(&self, name: &str) -> Option<String> {
        let mut parts = name.split('$').rev();
        let own = parts.next()?;
        let mut shown = own.to_string();
        if let Some((holder, _)) = name.rsplit_once('$')
            && self.module.class_index.contains_key(holder)
        {
            shown = format!("{}.{own}", crate::nested_classes::qualified(parts.next()?));
        }
        let library = |m: &str| m == crate::PRELUDE || crate::modules::bundled(m).is_some();
        (!parts.any(library)).then_some(shown)
    }

    /// The same of the method `method` of class `k`.
    fn shown_method(&self, k: usize, method: &str) -> Option<String> {
        let owner = &self.module.classes[self.module.method_owner(k, method)?];
        let library = |m: &str| m == crate::PRELUDE || crate::modules::bundled(m).is_some();
        if owner.module.as_deref().is_some_and(library) {
            return None;
        }
        let own = crate::nested_classes::qualified(&owner.name);
        Some(format!("{own}.{method}"))
    }

    /// Refuses a call of the function shown as `label` that raises for
    /// the arguments it is given. `bound` is how many it is given besides:
    /// one for a method's instance.
    fn check_arguments(
        label: Option<String>,
        bound: usize,
        sig: &Sig,
        args: &[py::Expr],
        keywords: &[py::Keyword],
        span: Span,
    ) -> Result<()> {
        match label.and_then(|l| Self::refused_arguments(&l, bound, sig, args, keywords)) {
            Some(message) => Err(Error::raises_span("TypeError", message, span)),
            None => Ok(()),
        }
    }

    /// The message of the `TypeError` such a call raises.
    fn refused_arguments(
        label: &str,
        bound: usize,
        sig: &Sig,
        args: &[py::Expr],
        keywords: &[py::Keyword],
    ) -> Option<String> {
        let written = |n: &str| {
            let plain = |c: char| c.is_alphanumeric() || c == '_';
            n.chars().all(plain) && !n.starts_with("__")
        };
        if !sig.params.iter().all(|(p, _)| written(p)) {
            return None;
        }
        let text = |ps: &[&str]| {
            let quoted: Vec<String> = ps.iter().map(|p| format!("'{p}'")).collect();
            match quoted.split_last() {
                Some((last, [])) => last.clone(),
                Some((last, [one])) => format!("{one} and {last}"),
                Some((last, rest)) => format!("{}, and {last}", rest.join(", ")),
                None => String::new(),
            }
        };
        let most = sig.params.len();
        let needed = (0..most)
            .filter(|&i| sig.defaults.get(i).is_none_or(|d| d.is_none()))
            .count();
        if args.len() > most {
            let (needed, most, given) = (needed + bound, most + bound, args.len() + bound);
            let takes = if needed == most {
                format!(
                    "{most} positional argument{}",
                    if most == 1 { "" } else { "s" }
                )
            } else {
                format!("from {needed} to {most} positional arguments")
            };
            let were = if given == 1 { "was" } else { "were" };
            return Some(format!("{label}() takes {takes} but {given} {were} given"));
        }
        let mut given: HashSet<&str> = sig.params[..args.len()]
            .iter()
            .map(|(p, _)| p.as_str())
            .collect();
        for k in keywords {
            let k = k.arg.as_ref()?.as_str();
            if !sig.params.iter().any(|(p, _)| p == k) {
                return Some(format!(
                    "{label}() got an unexpected keyword argument '{k}'"
                ));
            }
            if !given.insert(k) {
                return Some(format!("{label}() got multiple values for argument '{k}'"));
            }
        }
        let missing: Vec<&str> = (0..most)
            .filter(|&i| sig.defaults.get(i).is_none_or(|d| d.is_none()))
            .map(|i| sig.params[i].0.as_str())
            .filter(|p| !given.contains(p))
            .collect();
        (!missing.is_empty()).then(|| {
            format!(
                "{label}() missing {} required positional argument{}: {}",
                missing.len(),
                if missing.len() == 1 { "" } else { "s" },
                text(&missing)
            )
        })
    }

    /// The arguments of a call to a module function, in parameter order:
    /// positionals first, then keywords by name, then defaults.
    fn arguments(
        &mut self,
        name: &str,
        sig: &Sig,
        args: &[py::Expr],
        keywords: &[py::Keyword],
        at: &dyn Ranged,
    ) -> Result<Vec<Node>> {
        let mut slots: Vec<Option<&py::Expr>> = vec![None; sig.params.len()];
        if args.len() > sig.params.len() {
            return unsupported(
                format!(
                    "calling `{name}` with {} positional argument(s); it takes {}",
                    args.len(),
                    sig.params.len()
                ),
                &at.range(),
            );
        }
        for (slot, a) in slots.iter_mut().zip(args) {
            *slot = Some(a);
        }
        for k in keywords {
            let Some(arg) = &k.arg else {
                return unsupported("`**` argument unpacking", k);
            };
            let Some(i) = sig.params.iter().position(|(p, _)| p == arg.as_str()) else {
                return unsupported(
                    format!("calling `{name}` with an unexpected keyword `{arg}`"),
                    k,
                );
            };
            if slots[i].is_some() {
                return unsupported(format!("calling `{name}` with `{arg}` given twice"), k);
            }
            slots[i] = Some(&k.value);
        }
        // What the call is given is evaluated as it is written, then what
        // it leaves to the defaults.
        let call = at.range();
        let mut order: Vec<usize> = (0..sig.params.len()).collect();
        if !keywords.is_empty() {
            order.sort_by_key(|&i| slots[i].map_or(u32::MAX, |e| written_at(e, call)));
        }
        // What one parameter gathers may be written between the arguments
        // of others: each of it is then held where it is written, and the
        // parameter gathers the held values.
        let gathered: Vec<(usize, Vec<&py::Expr>)> = order
            .iter()
            .filter_map(|&i| Some((i, gathers(slots[i]?, call)?)))
            .collect();
        if !gathered.is_empty() {
            // Python runs every positional argument first, and a `*xs` may
            // be written after a keyword. Where `*rest` gathers any, the
            // parameters ahead of it are all given by position.
            let rest = gathered
                .iter()
                .map(|(i, _)| *i)
                .find(|&i| slots[i].is_some_and(|e| !gathers_named(e)));
            let place = |slot: usize, e: &py::Expr| {
                let named = rest.is_some_and(|rest| slot > rest);
                (named, e.range().start().to_u32())
            };
            let mut parts: Vec<((bool, u32), &py::Expr)> = Vec::new();
            for &i in &order {
                match gathered.iter().find(|(at, _)| *at == i) {
                    Some((_, held)) => parts.extend(held.iter().map(|e| (place(i, e), *e))),
                    None => parts.extend(
                        slots[i]
                            .filter(|e| e.range() != call)
                            .map(|e| (place(i, e), e)),
                    ),
                }
            }
            if !parts
                .iter()
                .filter(|(_, e)| !runs_nothing(e))
                .is_sorted_by_key(|(at, _)| *at)
            {
                parts.sort_by_key(|(at, _)| *at);
                let parts = parts.into_iter().map(|(_, e)| e).collect();
                return self.arguments_held(name, sig, slots, parts, call);
            }
        }
        let moved = !order.is_sorted();
        let mut lowered: Vec<Option<Node>> = vec![None; sig.params.len()];
        for i in order {
            let (pname, pty) = &sig.params[i];
            let e = match (slots[i], sig.defaults.get(i).and_then(|d| d.as_ref())) {
                (Some(e), _) => e,
                (None, Some(default)) => default,
                (None, None) => {
                    return unsupported(
                        format!("calling `{name}` without its argument `{pname}`"),
                        &at.range(),
                    );
                }
            };
            let mark = self.hoisted.len();
            let mut value = if *pty == Ty::Object && slots[i].is_some() && types::fresh_list(e) {
                let v = self.expr(e)?;
                let v = self.dynamic_list(v);
                self.coerce(v, Ty::Object)
            } else {
                self.expr_as(e, *pty)?
            };
            self.settle_before(mark, lowered.iter_mut().flatten());
            // The call itself evaluates its operands in parameter order.
            if moved && reads_state(&value) {
                let mut pre = Vec::new();
                self.hold_node(&mut value, &mut pre);
                self.hoisted.extend(pre);
            }
            lowered[i] = Some(value);
        }
        Ok(lowered.into_iter().flatten().collect())
    }

    /// [`Self::arguments`] where one parameter gathers what is written
    /// between the others': `parts` are all the arguments, as they run.
    fn arguments_held(
        &mut self,
        name: &str,
        sig: &Sig,
        slots: Vec<Option<&py::Expr>>,
        parts: Vec<&py::Expr>,
        call: ruff_text_size::TextRange,
    ) -> Result<Vec<Node>> {
        let mut held: HashMap<ruff_text_size::TextRange, py::Expr> = HashMap::default();
        for e in parts {
            if !runs_nothing(e) {
                held.insert(e.range(), self.held_name(e, call)?);
            }
        }
        let args: Vec<py::Keyword> = slots
            .iter()
            .zip(&sig.params)
            .filter_map(|(e, (p, _))| {
                let mut value = (*e)?.clone();
                Held(&held).visit_expr(&mut value);
                Some(py::Keyword {
                    node_index: Default::default(),
                    range: call,
                    arg: Some(py::Identifier::new(p.as_str(), call)),
                    value,
                })
            })
            .collect();
        self.arguments(name, sig, &[], &args, &call)
    }

    /// `e` evaluated into a temporary ahead of the statement, as the name
    /// that reads it, written at `at`.
    fn held_name(&mut self, e: &py::Expr, at: ruff_text_size::TextRange) -> Result<py::Expr> {
        let span = span_of(e);
        let v = self.expr(e)?;
        let mut pre = Vec::new();
        let v = self.hold(v, &mut pre, span);
        self.hoisted.extend(pre);
        Ok(self.name_of(&v, at))
    }

    /// The name that reads the held value `v`.
    fn name_of(&mut self, v: &Val, range: ruff_text_size::TextRange) -> py::Expr {
        let TypedExpression::Variable(name) = v.node.node else {
            unreachable!("a held value is a variable");
        };
        let id = name.resolve_global().expect("a temporary's name");
        self.locals.vars.insert(id.clone(), v.ty);
        py::Expr::Name(py::ExprName {
            node_index: Default::default(),
            range,
            id: py::name::Name::new(id),
            ctx: py::ExprContext::Load,
        })
    }

    /// `print(*values, sep=" ", end="\n")`.
    fn print(&mut self, args: &[py::Expr], keywords: &[py::Keyword], span: Span) -> Result<Val> {
        let mut sep = str_lit(" ", span);
        let mut end: Option<Node> = None;
        let mut file: Option<Val> = None;
        let mut flush = false;
        for k in keywords {
            match k.arg.as_ref().map(|a| a.as_str()) {
                Some("sep") => sep = self.expr_as(&k.value, Ty::Str)?,
                Some("end") => end = Some(self.expr_as(&k.value, Ty::Str)?),
                // `file=f` writes the line to an open text file.
                Some("file") => {
                    // `sys.stdout` is where print writes already.
                    if let py::Expr::Attribute(a) = &k.value
                        && a.attr.as_str() == "stdout"
                        && types::is_name(&a.value, "sys")
                        && !self.is_variable("sys")
                    {
                        continue;
                    }
                    let f = self.expr(&k.value)?;
                    let mut pre = Vec::new();
                    file = Some(self.hold(f, &mut pre, span));
                    self.hoisted.extend(pre);
                }
                Some("flush") => {
                    let v = self.expr(&k.value)?;
                    flush = matches!(&k.value, py::Expr::BooleanLiteral(b) if b.value);
                    if !matches!(k.value, py::Expr::BooleanLiteral(_)) {
                        let mut pre = Vec::new();
                        self.hold(v, &mut pre, span);
                        self.hoisted.extend(pre);
                    }
                }
                Some(other) => {
                    return unsupported(format!("print(..., {other}=...)"), k);
                }
                None => return unsupported("`**` argument unpacking", k),
            }
        }
        // Every argument is evaluated before any is converted, so a call
        // among them sees the others' side effects the way Python's
        // print does.
        let mut values = Vec::with_capacity(args.len());
        for a in args {
            let v = self.expr(a)?;
            let v = if args.len() > 1 {
                let mut pre = Vec::new();
                let held = self.hold(v, &mut pre, span);
                self.hoisted.extend(pre);
                held
            } else {
                v
            };
            values.push(v);
        }
        let mut pieces: Vec<Node> = Vec::with_capacity(values.len() * 2 + 1);
        for (i, v) in values.into_iter().enumerate() {
            if i > 0 {
                pieces.push(sep.clone());
            }
            // A repr that raised ends the statement with nothing printed.
            let node = self.str_of(v);
            pieces.push(self.checked(Val { node, ty: Ty::Str }).node);
        }
        if let Some(file) = file {
            pieces.push(end.unwrap_or_else(|| str_lit("\n", span)));
            let (writer, texts) = match file.ty {
                Ty::File(_) => {
                    let text = crate::format::concat_pieces(pieces, Ty::Str, span)
                        .unwrap_or_else(|| str_lit("", span));
                    ("zb_file_write", vec![text])
                }
                // An object is given each piece by itself, as Python does.
                _ => (crate::prelude::PRINT_TO, pieces),
            };
            let file = match file.ty {
                Ty::File(_) => file.node,
                _ => {
                    let mut pre = Vec::new();
                    let boxed = Val {
                        node: self.coerce(file, Ty::Object),
                        ty: Ty::Object,
                    };
                    let held = self.hold(boxed, &mut pre, span);
                    self.hoisted.extend(pre);
                    held.node
                }
            };
            for text in texts {
                let written = Val {
                    node: call(writer, vec![file.clone(), text], Ty::None, span),
                    ty: Ty::None,
                };
                let mut pre = vec![expression_stmt(written.node, span)];
                pre.push(self.pending_check(span));
                self.hoisted.extend(pre);
            }
            return Ok(Val {
                node: node(TypedExpression::Literal(TypedLiteral::Null), Ty::None, span),
                ty: Ty::None,
            });
        }
        let node = match end {
            None => {
                let line = crate::format::concat_pieces(pieces, Ty::Str, span)
                    .unwrap_or_else(|| str_lit("", span));
                call("zb_print_line", vec![line], Ty::None, span)
            }
            Some(end) => {
                pieces.push(end);
                let text = crate::format::concat_pieces(pieces, Ty::Str, span)
                    .unwrap_or_else(|| str_lit("", span));
                call("zb_print_text", vec![text], Ty::None, span)
            }
        };
        let node = if flush {
            let written = vec![expression_stmt(node, span)];
            Self::block_value(
                written,
                call("zb_flush", vec![], Ty::None, span),
                Ty::None,
                span,
            )
        } else {
            node
        };
        Ok(Val { node, ty: Ty::None })
    }
}

/// Puts the held values where the expressions they are of stand.
struct Held<'h>(&'h HashMap<ruff_text_size::TextRange, py::Expr>);

impl Transformer for Held<'_> {
    fn visit_expr(&self, e: &mut py::Expr) {
        match self.0.get(&e.range()) {
            Some(held) => *e = held.clone(),
            None => walk_expr(self, e),
        }
    }
}

/// Whether evaluating `e` does nothing another evaluation can tell.
fn runs_nothing(e: &py::Expr) -> bool {
    e.is_literal_expr() || matches!(e, py::Expr::Lambda(_))
}

/// The arguments a `*rest` or `**rest` parameter gathers into `e`, which
/// then has the range of its call.
fn gathers(e: &py::Expr, call: ruff_text_size::TextRange) -> Option<Vec<&py::Expr>> {
    fn into<'e>(e: &'e py::Expr, call: ruff_text_size::TextRange, out: &mut Vec<&'e py::Expr>) {
        match e {
            _ if e.range() != call => out.push(e),
            py::Expr::Dict(d) => d.items.iter().for_each(|i| into(&i.value, call, out)),
            py::Expr::List(l) => l.elts.iter().for_each(|e| into(e, call, out)),
            py::Expr::Tuple(t) => t.elts.iter().for_each(|e| into(e, call, out)),
            py::Expr::BinOp(b) => {
                into(&b.left, call, out);
                into(&b.right, call, out);
            }
            py::Expr::Call(c) => c.arguments.args.iter().for_each(|e| into(e, call, out)),
            _ => {}
        }
    }
    if e.range() != call {
        return None;
    }
    let mut out = Vec::new();
    into(e, call, &mut out);
    (!out.is_empty()).then_some(out)
}

/// Whether the gathered `e` is what `**rest` takes, a dict or a merge of
/// some.
fn gathers_named(e: &py::Expr) -> bool {
    match e {
        py::Expr::Dict(_) => true,
        py::Expr::Call(c) => {
            types::is_name(&c.func, "dict") || types::is_name(&c.func, crate::spreads::MERGE)
        }
        _ => false,
    }
}

/// Where the argument `e` of the call at `call` is written. What a `*rest`
/// or `**rest` parameter gathers has the call's own range, and is where the
/// first of it is.
fn written_at(e: &py::Expr, call: ruff_text_size::TextRange) -> u32 {
    let first = if e.range() == call {
        match e {
            py::Expr::Dict(d) => d.items.first().map(|i| i.value.range()),
            py::Expr::List(l) => l.elts.first().map(Ranged::range),
            py::Expr::Tuple(t) => t.elts.first().map(Ranged::range),
            _ => None,
        }
    } else {
        None
    };
    first.unwrap_or(e.range()).start().to_u32()
}

/// Whether no value of `ty` is None: a primitive, a container, a
/// function value. An instance may be the null one, and a dynamic
/// value anything.
fn never_none(ty: Ty) -> bool {
    !matches!(ty, Ty::None | Ty::Object | Ty::Unknown | Ty::Class(_))
}

/// `value` as IR type `ty`; itself when it already is.
fn raw_cast(value: Node, ty: Type, span: Span) -> Node {
    if value.ty == ty {
        return value;
    }
    TypedNode::new(
        TypedExpression::Cast(TypedCast {
            expr: Box::new(value),
            target_type: ty.clone(),
        }),
        ty,
        span,
    )
}

/// The `i64` `value` plus `k`.
fn raw_add(value: Node, k: i64, span: Span) -> Node {
    let ty = value.ty.clone();
    TypedNode::new(
        TypedExpression::Binary(TypedBinary {
            op: BinaryOp::Add,
            left: Box::new(value),
            right: Box::new(int_lit(k, span)),
        }),
        ty,
        span,
    )
}

/// The methods an ordering asks, of its left operand and of its right.
fn order_methods(op: py::CmpOp) -> Option<(&'static str, &'static str)> {
    Some(match op {
        py::CmpOp::Lt => ("__lt__", "__gt__"),
        py::CmpOp::LtE => ("__le__", "__ge__"),
        py::CmpOp::Gt => ("__gt__", "__lt__"),
        py::CmpOp::GtE => ("__ge__", "__le__"),
        _ => return None,
    })
}

/// Note the store `receiver[key] = value` when it is not of the kind the
/// container, of type `ty`, holds.
fn note_store(receiver: &py::Expr, ty: Ty, key: Ty, value: Ty) {
    match ty {
        Ty::List(e) if e.code().is_none() => {
            crate::widen::note_write(receiver, e.ty(), value);
        }
        Ty::Dict(k) => {
            let (slot, held) = types::dict_shape(k);
            crate::widen::note_key(receiver, slot, key);
            crate::widen::note_write(receiver, held, value);
        }
        Ty::Object => crate::widen::note_dynamic(receiver),
        _ => {}
    }
}

/// Whether what `n` evaluates to may change while other code runs, or its
/// evaluation does something: a read of a module variable or of memory, or a
/// call. A literal, a local and arithmetic on them do neither.
fn reads_state(n: &Node) -> bool {
    match &n.node {
        TypedExpression::Literal(_) => false,
        TypedExpression::Variable(name) => name
            .as_str()
            .is_some_and(|name| name.starts_with(GLOBAL_PREFIX)),
        TypedExpression::Cast(c) => reads_state(&c.expr),
        TypedExpression::Unary(u) => reads_state(&u.operand),
        TypedExpression::Binary(b) => reads_state(&b.left) || reads_state(&b.right),
        TypedExpression::Struct(s) => s.fields.iter().any(|f| reads_state(&f.value)),
        TypedExpression::Tuple(items) => items.iter().any(reads_state),
        _ => true,
    }
}

/// Whether `s` runs a call on a path that goes on past it.
fn runs_calls(s: &Stmt) -> bool {
    let calls = |e: &Node| {
        let mut named = std::collections::BTreeSet::new();
        let mut opaque = false;
        zyntax_builtins::build::named_calls_of_expr(e, &mut named, &mut opaque);
        opaque || !named.is_empty()
    };
    match &s.node {
        TypedStatement::Let(l) => l.initializer.as_ref().is_some_and(|e| calls(e)),
        TypedStatement::Expression(e) => calls(e),
        TypedStatement::If(i) => {
            let goes_on = |b: &TypedBlock| {
                !matches!(
                    b.statements.last().map(|s| &s.node),
                    Some(
                        TypedStatement::Return(_)
                            | TypedStatement::Break(_)
                            | TypedStatement::Continue
                    )
                ) && b.statements.iter().any(runs_calls)
            };
            calls(&i.condition)
                || goes_on(&i.then_block)
                || i.else_block.as_ref().is_some_and(goes_on)
        }
        _ => true,
    }
}

/// One comparison of a chain.
struct ComparisonStep {
    /// What runs before it, where it is reached.
    hoisted: Vec<Stmt>,
    /// The operands it binds for the comparison after it.
    bound: Vec<Stmt>,
    test: Node,
}

fn truth_lit(b: bool, span: Span) -> Node {
    node(
        TypedExpression::Literal(TypedLiteral::Bool(b)),
        Ty::Bool,
        span,
    )
}

fn expression_stmt(value: Node, span: Span) -> Stmt {
    TypedNode::new(
        TypedStatement::Expression(Box::new(value)),
        Type::Unknown,
        span,
    )
}

/// The primitive a native operand of `ty` is passed as.
fn native_prim(ty: &crate::NativeType) -> Option<PrimitiveType> {
    use crate::NativeType as N;
    Some(match ty {
        N::Bool | N::I8 => PrimitiveType::I8,
        N::I16 => PrimitiveType::I16,
        N::I32 => PrimitiveType::I32,
        N::I64 | N::Word | N::Str | N::Object { .. } => PrimitiveType::I64,
        N::U8 => PrimitiveType::U8,
        N::U16 => PrimitiveType::U16,
        N::U32 => PrimitiveType::U32,
        N::U64 => PrimitiveType::U64,
        N::F32 => PrimitiveType::F32,
        N::F64 => PrimitiveType::F64,
        N::Void => return None,
    })
}
