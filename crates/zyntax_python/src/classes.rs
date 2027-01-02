//! Classes as structs. An instance is a heap struct whose first field is
//! the class's index; a method is a function taking the instance first;
//! a method some subclass overrides is called through a dispatcher that
//! switches on that index. Attribute access and method calls on a
//! dynamic receiver go through dispatchers generated per name over every
//! class that has it.

use crate::lower::{
    self, Lowerer, Node, Val, binary, call, callm_name, cast, dispatch_name, field_storage,
    getattr_name, hasattr_name, int_lit, ir, method_call, new_name, node, setattr_name, str_lit,
    var, without_self,
};
use crate::scope::Scope;
use crate::types::{ClassInfo, Elem, Locals, Module, Sig, Ty, method_fn};
use crate::{Error, Name, Result, intern};
use ruff_python_ast as py;
use ruff_text_size::Ranged;
use rustc_hash::FxHashMap as HashMap;
use zyntax_typed_ast::TypeId;
use zyntax_typed_ast::source::Span;
use zyntax_typed_ast::type_registry::{FieldDef, TypeDefinition, TypeKind, TypeMetadata};
use zyntax_typed_ast::typed_ast::{
    TypedAnnotation, TypedBlock, TypedCall, TypedCast, TypedClass, TypedDeclaration, TypedField,
    TypedFieldAccess, TypedFieldInit, TypedFunction, TypedIf, TypedLet, TypedLiteral,
    TypedParameter, TypedStatement, TypedStructLiteral,
};
use zyntax_typed_ast::{
    Mutability, ParamOwnership, ParameterKind, Type, TypeRegistry, TypedNode, Visibility,
};

/// A class as written: its name, base, methods and the attributes its
/// body declares.
pub(crate) struct ClassDef<'a> {
    pub(crate) name: String,
    pub(crate) base: Option<String>,
    pub(crate) methods: Vec<&'a py::StmtFunctionDef>,
    pub(crate) attrs: Vec<crate::class_attrs::Declared<'a>>,
    /// Where the class is written, for what is reported about it, and
    /// in which of the program's modules (`None` for the main file).
    pub(crate) range: ruff_text_size::TextRange,
    pub(crate) module: Option<String>,
}

/// The classes of a module body, in order. `origins` names the module
/// each statement of `body` came from.
pub(crate) fn collect<'a>(
    body: &'a [py::Stmt],
    origins: &[Option<String>],
) -> Result<Vec<ClassDef<'a>>> {
    let mut out = Vec::new();
    for (i, stmt) in body.iter().enumerate() {
        let py::Stmt::ClassDef(c) = stmt else {
            continue;
        };
        let module = origins.get(i).cloned().flatten();
        let located = |e: Error| match &module {
            Some(m) => e.in_module(m),
            None => e,
        };
        if !c.decorator_list.is_empty() {
            return Err(located(Error::unsupported("class decorators", c)));
        }
        let mut base = None;
        if let Some(args) = &c.arguments {
            if !args.keywords.is_empty() || args.args.len() > 1 {
                return Err(located(Error::unsupported(
                    "more than one base class or class keywords",
                    c,
                )));
            }
            if let Some(b) = args.args.first() {
                let py::Expr::Name(n) = b else {
                    return Err(located(Error::unsupported(
                        "a base class that is not a name",
                        b,
                    )));
                };
                if n.id.as_str() != "object" {
                    base = Some(n.id.to_string());
                }
            }
        }
        let methods = c
            .body
            .iter()
            .filter_map(|s| match s {
                py::Stmt::FunctionDef(f) => Some(f),
                _ => None,
            })
            .collect();
        let attrs = crate::class_attrs::declared_in(c).map_err(located)?;
        out.push(ClassDef {
            range: c.range(),
            module: module.clone(),
            name: c.name.to_string(),
            base,
            methods,
            attrs,
        });
    }
    Ok(out)
}

/// The classes as the module first knows them: names, bases, methods,
/// and the class tag as the only field.
pub(crate) fn skeletons(defs: &[ClassDef<'_>]) -> Result<(Vec<ClassInfo>, HashMap<String, usize>)> {
    // A base is declared before what derives from it.
    let mut declared: HashMap<&str, usize> = HashMap::default();
    let mut base_of: Vec<Option<usize>> = Vec::with_capacity(defs.len());
    for (i, def) in defs.iter().enumerate() {
        let base = match &def.base {
            Some(b) => Some(*declared.get(b.as_str()).ok_or_else(|| {
                let e = Error::unsupported(
                    format!(
                        "class {} deriving from `{b}`, which is not a class defined before it",
                        def.name
                    ),
                    &def.range,
                );
                match &def.module {
                    Some(m) => e.in_module(m),
                    None => e,
                }
            })?),
            None => None,
        };
        declared.insert(def.name.as_str(), i);
        base_of.push(base);
    }
    // Classes are numbered in preorder of the hierarchy, each right
    // after its base and before the next of its base's children, so a
    // class's descendants are a contiguous range after it: one compare
    // pair tells whether an instance is one.
    let mut children: Vec<Vec<usize>> = vec![Vec::new(); defs.len()];
    let mut roots = Vec::new();
    for (i, base) in base_of.iter().enumerate() {
        match base {
            Some(b) => children[*b].push(i),
            None => roots.push(i),
        }
    }
    let mut order: Vec<usize> = Vec::with_capacity(defs.len());
    let mut descendants: Vec<usize> = vec![1; defs.len()];
    fn visit(
        i: usize,
        children: &[Vec<usize>],
        order: &mut Vec<usize>,
        descendants: &mut [usize],
    ) -> usize {
        order.push(i);
        let mut size = 1;
        for &c in &children[i] {
            size += visit(c, children, order, descendants);
        }
        descendants[i] = size;
        size
    }
    for r in roots {
        visit(r, &children, &mut order, &mut descendants);
    }
    let mut position: Vec<usize> = vec![0; defs.len()];
    for (k, &i) in order.iter().enumerate() {
        position[i] = k;
    }
    let mut classes = Vec::with_capacity(defs.len());
    let mut index = HashMap::default();
    for &i in &order {
        let def = &defs[i];
        index.insert(def.name.clone(), classes.len());
        classes.push(ClassInfo {
            name: Name::new(&def.name),
            base: base_of[i].map(|b| position[b]),
            descendants: descendants[i],
            fields: vec![(Name::new("$class"), Ty::Int)],
            methods: def.methods.iter().map(|m| Name::new(&m.name)).collect(),
            type_id: None,
            module: def.module.as_deref().map(Name::new),
        });
    }
    Ok((classes, index))
}

/// Register each class's struct with the layout inference settled on.
pub(crate) fn register(
    module: &mut Module,
    registry: &mut TypeRegistry,
) -> Vec<TypedNode<TypedDeclaration>> {
    let span = Span::new(0, 0);
    let mut decls = Vec::new();
    register_views(module, registry);
    // Every class has its id before any is laid out, so a field holding
    // an instance of a class declared later, or of its own, has a type.
    let ids: Vec<TypeId> = module.classes.iter().map(|_| TypeId::next()).collect();
    lower::set_class_types(ids.clone());
    // The declaration names the class's file, so a reader tells the
    // program's classes from the prelude's and the imported modules'.
    let declared_in: Vec<Span> = module
        .classes
        .iter()
        .map(|class| Span::in_file(0, 0, module.file_of(class.module.as_deref())))
        .collect();
    for (k, class) in module.classes.iter_mut().enumerate() {
        let declared = declared_in[k];
        let fields: Vec<FieldDef> = class
            .fields
            .iter()
            .map(|(name, ty)| FieldDef {
                name: name.interned(),
                ty: ir(field_storage(*ty)),
                visibility: Visibility::Public,
                mutability: Mutability::Mutable,
                is_static: false,
                span,
                getter: None,
                setter: None,
                is_synthetic: false,
            })
            .collect();
        let id = ids[k];
        registry.register_type(TypeDefinition {
            id,
            module: None,
            name: intern(&class.name),
            kind: TypeKind::Struct {
                fields: fields.clone(),
                is_tuple: false,
            },
            type_params: Vec::new(),
            constraints: Vec::new(),
            fields,
            methods: Vec::new(),
            constructors: Vec::new(),
            metadata: TypeMetadata {
                is_reference: true,
                ..Default::default()
            },
            span,
        });
        class.type_id = Some(id);
        decls.push(TypedNode::new(
            TypedDeclaration::Class(TypedClass {
                name: intern(&class.name),
                type_params: Vec::new(),
                extends: None,
                implements: Vec::new(),
                fields: class
                    .fields
                    .iter()
                    .map(|(name, ty)| TypedField {
                        name: name.interned(),
                        ty: ir(field_storage(*ty)),
                        initializer: None,
                        visibility: Visibility::Public,
                        mutability: Mutability::Mutable,
                        is_static: false,
                        span,
                    })
                    .collect(),
                methods: Vec::new(),
                constructors: Vec::new(),
                visibility: Visibility::Public,
                is_abstract: false,
                is_final: false,
                // An instance is a heap object every holder shares.
                annotations: vec![TypedAnnotation {
                    name: intern("reference"),
                    args: Vec::new(),
                    span,
                }],
                span: declared,
            }),
            Type::Unknown,
            declared,
        ));
    }
    decls
}

fn ret_void(span: Span) -> TypedNode<TypedStatement> {
    TypedNode::new(TypedStatement::Return(None), Type::Unknown, span)
}
fn stmt(e: Node, span: Span) -> TypedNode<TypedStatement> {
    TypedNode::new(TypedStatement::Expression(Box::new(e)), Type::Unknown, span)
}
fn ret(e: Node, span: Span) -> TypedNode<TypedStatement> {
    TypedNode::new(
        TypedStatement::Return(Some(Box::new(e))),
        Type::Unknown,
        span,
    )
}
fn let_(name: &str, ty: Ty, value: Node, span: Span) -> TypedNode<TypedStatement> {
    TypedNode::new(
        TypedStatement::Let(TypedLet {
            name: intern(name),
            ty: ir(ty),
            mutability: Mutability::Mutable,
            initializer: Some(Box::new(value)),
            span,
        }),
        Type::Unknown,
        span,
    )
}
fn when(cond: Node, then: Vec<TypedNode<TypedStatement>>, span: Span) -> TypedNode<TypedStatement> {
    TypedNode::new(
        TypedStatement::If(TypedIf {
            condition: Box::new(cond),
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
fn param(name: &str, ty: Ty, span: Span) -> TypedParameter {
    TypedParameter {
        name: intern(name),
        ty: ir(ty),
        mutability: Mutability::Mutable,
        kind: ParameterKind::Regular,
        default_value: None,
        attributes: lower::dynamic_attribute(ty, span),
        ownership: match ty {
            Ty::Int | Ty::Float | Ty::Bool | Ty::None => ParamOwnership::Copied,
            _ => ParamOwnership::Shared,
        },
        span,
    }
}
fn function(
    name: &str,
    params: Vec<TypedParameter>,
    ret_ty: Ty,
    statements: Vec<TypedNode<TypedStatement>>,
    span: Span,
) -> TypedFunction {
    TypedFunction {
        name: intern(name),
        annotations: Vec::new(),
        effects: Vec::new(),
        with_handlers: Vec::new(),
        type_params: Vec::new(),
        params,
        return_type: ir(ret_ty),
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
fn field(object: Node, name: &str, ty: Ty, span: Span) -> Node {
    node(
        TypedExpression::Field(TypedFieldAccess {
            object: Box::new(object),
            field: intern(name),
        }),
        field_storage(ty),
        span,
    )
}
fn none(span: Span) -> Val {
    Val {
        node: node(TypedExpression::Literal(TypedLiteral::Null), Ty::None, span),
        ty: Ty::None,
    }
}
fn scratch(module: &Module) -> Lowerer<'_> {
    let sig = Sig {
        none_params: Vec::new(),
        params: Vec::new(),
        ret: Ty::None,
        defaults: Vec::new(),
    };
    let mut lowerer = Lowerer::new(
        module,
        "$class",
        sig,
        Locals::default(),
        &Scope::default(),
        Vec::new(),
        HashMap::default(),
    );
    lowerer.guards = false;
    lowerer.probing = true;
    lowerer
}

use zyntax_typed_ast::typed_ast::TypedExpression;

/// How the generated functions raise: a constructor through the
/// `__init__` it calls, a dispatcher through the methods it reaches.
/// Neither raises on its own.
pub(crate) fn raise_facts(
    module: &Module,
    facts: &mut std::collections::BTreeMap<String, crate::types::RaiseFact>,
) {
    for (k, class) in module.classes.iter().enumerate() {
        let mut constructor = crate::types::RaiseFact::default();
        if let Some((_, init)) = module.method_sig(k, "__init__") {
            constructor.callees.insert(init.to_string());
        }
        facts.insert(lower::new_name(&class.name), constructor);
        for method in &class.methods {
            let fn_name = method_fn(&class.name, method);
            let overriders = module.overriders(k, method);
            if overriders.is_empty() || method == "__init__" {
                continue;
            }
            let mut dispatcher = crate::types::RaiseFact::default();
            dispatcher.callees.insert(fn_name.clone());
            for sub in overriders {
                if let Some((sig, _)) = module.method_sig(sub, method) {
                    dispatcher.own |= sig.params.len() != module.funcs[&fn_name].params.len()
                        || sig
                            .params
                            .iter()
                            .skip(1)
                            .zip(module.funcs[&fn_name].params.iter().skip(1))
                            .any(|((_, target), (_, source))| {
                                target != source && *target != Ty::Object
                            });
                }
                dispatcher
                    .callees
                    .insert(method_fn(&module.classes[sub].name, method));
            }
            facts.insert(lower::dispatch_name(&fn_name), dispatcher);
            for spec in module.specs.iter().filter(|s| s.item == fn_name) {
                let tys: Vec<_> = spec.sig.params.iter().map(|(_, t)| *t).collect();
                let mut fact = crate::types::RaiseFact::default();
                fact.callees.insert(spec.name.clone());
                for sub in module.overriders(k, method) {
                    if let Some((sig, name)) = module.method_sig(sub, method) {
                        let instance = module.instance(name, sig, &tys);
                        let target = instance.map_or(name, |s| s.name.as_str());
                        let sig = instance.map_or(sig, |s| &s.sig);
                        fact.own |= sig.params.len() != tys.len()
                            || sig.params.iter().skip(1).zip(tys.iter().skip(1)).any(
                                |((_, target), source)| target != source && *target != Ty::Object,
                            );
                        fact.callees.insert(target.to_string());
                    }
                }
                facts.insert(lower::dispatch_name(&spec.name), fact);
            }
        }
    }
}

/// The classes whose instance struct is exact: a pointer typed as one
/// points at an instance of that class and never at one of another
/// class viewed through it. That holds for a leaf class (no class
/// derives from it) because every value typed as its instance comes
/// from one of:
/// - `C$new`, which builds one;
/// - `C$unbox` and the checked unboxing in `Lowerer::coerce`, which
///   test the box's kind against the class's range first;
/// - the arms of `per_class` and of the dispatchers, each taken on
///   the class's own kind or tag;
/// - `Lowerer::trusted`, reading back a box the lowering stored as that
///   class;
/// - a list of `Elem::Class`, whose element stores are coerced to the
///   class first;
/// - a cast along one chain in `Lowerer::coerce`: an upcast never
///   targets a leaf, and a downcast records its target in
///   `Module::downcasts`, which is left out.
///
/// Class 0 is left out too: the instance hook reads every instance's
/// `$class` through it.
pub(crate) fn exact_classes(module: &Module) -> Vec<usize> {
    let downcasts = module.downcasts.borrow();
    (1..module.classes.len())
        .filter(|&k| module.classes[k].descendants == 1 && !downcasts.contains(&k))
        .collect()
}

/// The functions every class needs: construction, unboxing, dispatch.
/// Marked generated, so their bodies are not type checked.
/// The structs a native host binding reads a value in place through: one
/// field `v` of each primitive, at offset 0, with no header word.
fn register_views(module: &mut Module, registry: &mut TypeRegistry) {
    use zyntax_typed_ast::type_registry::{Mutability, PrimitiveType as P, Visibility};
    for prim in [
        P::I8,
        P::I16,
        P::I32,
        P::I64,
        P::U8,
        P::U16,
        P::U32,
        P::U64,
        P::F32,
        P::F64,
    ] {
        let id = TypeId::next();
        let field = FieldDef {
            name: intern("v"),
            ty: zyntax_typed_ast::Type::Primitive(prim),
            visibility: Visibility::Public,
            mutability: Mutability::Mutable,
            is_static: false,
            span: Span::new(0, 0),
            getter: None,
            setter: None,
            is_synthetic: false,
        };
        let mut metadata = TypeMetadata {
            is_reference: true,
            ..Default::default()
        };
        metadata.custom.insert(
            intern(zyntax_compiler::object_header::HEADER_FREE_KEY),
            String::new(),
        );
        registry.register_type(TypeDefinition {
            id,
            module: None,
            name: intern(&format!("py$at${prim:?}")),
            kind: TypeKind::Struct {
                fields: vec![field.clone()],
                is_tuple: false,
            },
            type_params: vec![],
            constraints: vec![],
            fields: vec![field],
            methods: vec![],
            constructors: vec![],
            metadata,
            span: Span::new(0, 0),
        });
        module.views.insert(format!("{prim:?}"), id);
    }
}

pub(crate) fn generated(module: &Module) -> Vec<TypedFunction> {
    let span = Span::new(0, 0);
    // The frozenset of dynamic values an operation on a frozenset
    // yields, a store before the hooks and method arms read the stores.
    if !crate::types::set_stores().is_empty()
        && let Ty::Set(k) = crate::types::dynamic_set(true)
    {
        crate::types::set_store(k);
    }
    let mut out = Vec::new();
    for (k, class) in module.classes.iter().enumerate() {
        out.push(constructor(module, k, span));
        out.push(unboxer(module, k, span));
        // A constructor is called by its class's name, never through
        // an instance of a base, so it has no dispatcher.
        for method in &class.methods {
            let fn_name = method_fn(&class.name, method);
            if method != "__init__" && !module.overriders(k, method).is_empty() {
                out.push(dispatcher(module, k, method, &fn_name, None, span));
                for spec in module.specs.iter().filter(|s| s.item == fn_name) {
                    out.push(dispatcher(module, k, method, &fn_name, Some(spec), span));
                }
            }
        }
    }
    if module.named_attrs.get() {
        // Any attribute the program's classes have may be the one named.
        for (c, class) in module.classes.iter().enumerate() {
            for (attr, _) in &class.fields {
                if attr.contains('$') {
                    continue;
                }
                module.attr_reads.borrow_mut().insert(attr.to_string());
                module.attr_probes.borrow_mut().insert(attr.to_string());
                module.attr_writes.borrow_mut().insert(attr.to_string());
            }
            for method in &class.methods {
                if crate::types::bound_method_arity(module, Ty::Class(c as u16), method).is_some()
                    || module.packs_arguments(c, method)
                {
                    module.attr_reads.borrow_mut().insert(method.to_string());
                    module.attr_probes.borrow_mut().insert(method.to_string());
                }
            }
        }
        let read = module.attr_reads.borrow().clone();
        module.attr_probes.borrow_mut().extend(read);
        for own in ["__name__", "__doc__"] {
            module.attr_reads.borrow_mut().insert(own.to_string());
            module.attr_probes.borrow_mut().insert(own.to_string());
        }
    }
    for attr in module.attr_reads.borrow().iter() {
        out.push(getattr(module, attr, span));
    }
    if module.raw_named.get() {
        for class in &module.classes {
            for (attr, _) in &class.fields {
                if attr.contains('$') {
                    continue;
                }
                module.raw_writes.borrow_mut().insert(attr.to_string());
            }
        }
        out.push(named_attribute(module, "rawset", 3, span));
    }
    for attr in module.attr_writes.borrow().iter() {
        out.push(setattr(module, attr, false, span));
    }
    for attr in module.raw_writes.borrow().iter() {
        out.push(setattr(module, attr, true, span));
    }
    for attr in module.attr_probes.borrow().iter() {
        out.push(hasattr(module, attr, span));
    }
    for (method, arity) in module.dyn_methods.borrow().iter() {
        out.push(if method == "__next__" {
            dynamic_next(module, *arity == 1, span)
        } else {
            dynamic_call(module, method, *arity, span)
        });
    }
    if module.named_attrs.get() {
        for (builtin, count) in [
            ("getattr", 2),
            ("getattr", 3),
            ("hasattr", 2),
            ("setattr", 3),
        ] {
            out.push(named_attribute(module, builtin, count, span));
        }
    }
    if module.class_tests.get() {
        out.push(is_a_hook(module, span));
        out.push(catches_hook(span));
        out.push(subclass_hook(module, span));
    }
    if module.class_values.get() {
        out.push(class_of_hook(module, span));
    }
    if module.class_texts.get() {
        out.push(class_text_hook(module, span));
    }
    if module.field_names.get() {
        out.push(fields_hook(module, span));
    }
    if module.clones.get() {
        out.push(clone_hook(module, span));
        out.push(deepen_hook(module, span));
    }
    if module.signature_reads.get() {
        out.push(signature_hook(module, span));
    }
    for (name, (symbol, params, ret)) in module.native_externs.borrow().iter() {
        out.push(TypedFunction {
            name: intern(name),
            params: params
                .iter()
                .enumerate()
                .map(|(i, ty)| zyntax_typed_ast::typed_ast::TypedParameter {
                    name: intern(&format!("a{i}")),
                    ty: ty.clone(),
                    ..Default::default()
                })
                .collect(),
            return_type: ret.clone(),
            body: None,
            visibility: zyntax_typed_ast::type_registry::Visibility::Public,
            is_external: true,
            link_name: Some(intern(symbol)),
            ..Default::default()
        });
    }
    for (k, method) in module.abstract_calls.borrow().iter() {
        out.push(abstract_dispatcher(module, *k, method, span));
    }
    for class in module.raisers.borrow().iter() {
        out.push(raiser(module, class, span));
    }
    if module.generators_raise.get() {
        out.push(generator_leaver(module, span));
    }
    out.extend(hooks(module, span));
    for func in &mut out {
        func.mark_generated();
    }
    out
}

/// The tuple an exception holds as `args`.
fn exception_args(lowerer: &mut Lowerer<'_>, items: Vec<Val>, span: Span) -> Node {
    let list = lowerer.list_of(items, Elem::Object, span);
    call("zb_box_tuple", vec![list], Ty::Object, span)
}

/// The function [`plain_raiser`] makes.
const RAISE_PLAIN: &str = "py$throw";
/// The same of no arguments, which [`bare_raiser`] makes.
const RAISE_BARE: &str = "py$throw$bare";
/// The same of a text, which [`text_raiser`] makes.
const RAISE_TEXT: &str = "py$throw$text";

/// Whether an instance of `k` is one of `BaseException` but for its tag:
/// the same fields, made by the same `__init__`.
pub(crate) fn is_plain_exception(module: &Module, k: usize) -> bool {
    let Some(&base) = module.class_index.get("BaseException") else {
        return false;
    };
    module.class_range(base).contains(&k)
        && module.classes[k].fields == module.classes[base].fields
        && module.method_owner(k, "__init__") == Some(base)
}

/// Whether the raiser of `class` takes an empty text for no argument.
pub(crate) fn raises_silently(class: &str) -> bool {
    matches!(class, "AssertionError" | "StopIteration")
}

/// Raise the plain exception `k` of no arguments.
pub(crate) fn raise_bare(k: usize, span: Span) -> TypedNode<TypedStatement> {
    let class = int_lit(k as i64, span);
    stmt(call(RAISE_BARE, vec![class], Ty::None, span), span)
}

/// Raise the plain exception `k` of the text `message`.
fn raise_text(k: usize, message: Node, span: Span) -> TypedNode<TypedStatement> {
    let class = int_lit(k as i64, span);
    stmt(call(RAISE_TEXT, vec![class, message], Ty::None, span), span)
}

pub(crate) fn raise_plain(k: usize, args: Node, span: Span) -> TypedNode<TypedStatement> {
    stmt(
        call(
            RAISE_PLAIN,
            vec![int_lit(k as i64, span), args],
            Ty::None,
            span,
        ),
        span,
    )
}

/// `py$throw(class, args)`: an exception of the plain class numbered
/// `class`, pending. One body serves every such class.
pub(crate) fn plain_raiser(module: &Module) -> TypedFunction {
    let span = Span::new(0, 0);
    let mut lowerer = scratch(module);
    let base = module.class_index["BaseException"];
    let ty = Ty::Class(base as u16);
    let tag = var(intern("class"), Ty::Int, span);
    let made = blank_instance(&mut lowerer, module, base, tag, span);
    let instance = || var(intern("self$new"), ty, span);
    let init = method_fn("BaseException", "__init__");
    let args = var(intern("args"), Ty::Object, span);
    let statements = vec![
        let_("self$new", ty, made, span),
        stmt(call(&init, vec![instance(), args], Ty::None, span), span),
        stmt(
            binary(
                BinaryOp::Assign,
                var(intern(lower::PENDING), Ty::Object, span),
                lowerer.coerce(
                    Val {
                        node: instance(),
                        ty,
                    },
                    Ty::Object,
                ),
                Ty::None,
                span,
            ),
            span,
        ),
        TypedNode::new(TypedStatement::Return(None), Type::Unknown, span),
    ];
    let class = param("class", Ty::Int, span);
    let args = param("args", Ty::Object, span);
    raising(function(
        RAISE_PLAIN,
        vec![class, args],
        Ty::None,
        statements,
        span,
    ))
}

/// `py$throw$bare(class)`: [`plain_raiser`] of no arguments.
pub(crate) fn bare_raiser(module: &Module) -> TypedFunction {
    raiser_of(module, RAISE_BARE, None)
}

/// `py$throw$text(class, message)`: [`plain_raiser`] of one text.
pub(crate) fn text_raiser(module: &Module) -> TypedFunction {
    raiser_of(module, RAISE_TEXT, Some("message"))
}

fn raiser_of(module: &Module, name: &str, text: Option<&str>) -> TypedFunction {
    let span = Span::new(0, 0);
    let mut lowerer = scratch(module);
    let given = text.map(|text| Val {
        node: var(intern(text), Ty::Str, span),
        ty: Ty::Str,
    });
    let args = exception_args(&mut lowerer, given.into_iter().collect(), span);
    let class = var(intern("class"), Ty::Int, span);
    let mut statements = std::mem::take(&mut lowerer.hoisted);
    statements.push(stmt(
        call(RAISE_PLAIN, vec![class, args], Ty::None, span),
        span,
    ));
    statements.push(TypedNode::new(
        TypedStatement::Return(None),
        Type::Unknown,
        span,
    ));
    let mut params = vec![param("class", Ty::Int, span)];
    params.extend(text.map(|text| param(text, Ty::Str, span)));
    raising(function(name, params, Ty::None, statements, span))
}

/// `f` marked as a path taken only to raise, which always does.
fn raising(mut f: TypedFunction) -> TypedFunction {
    for mark in ["cold", "sets_error_flag"] {
        f.annotations.push(TypedAnnotation {
            name: intern(mark),
            args: Vec::new(),
            span: f.body.as_ref().map_or(Span::new(0, 0), |b| b.span),
        });
    }
    f.mark_generated();
    f
}

/// The function [`generator_leaver`] makes.
pub(crate) const LEAVE_GENERATOR: &str = "py$leave$generator";

/// `py$leave$generator()`: what an exception leaving a generator becomes.
/// A StopIteration would read as its end, so it is the cause of a
/// RuntimeError.
fn generator_leaver(module: &Module, span: Span) -> TypedFunction {
    let mut lowerer = scratch(module);
    let pending = || var(intern(lower::PENDING), Ty::Object, span);
    let ty = Ty::Class(module.class_index["BaseException"] as u16);
    let text = Val {
        node: str_lit("generator raised StopIteration", span),
        ty: Ty::Str,
    };
    let args = exception_args(&mut lowerer, vec![text], span);
    let k = module.class_index["RuntimeError"];
    let error = lowerer.new_exception(k, args, str_lit("", span), span);
    let mut then = std::mem::take(&mut lowerer.hoisted);
    then.push(let_("error", Ty::Object, error, span));
    let error = || var(intern("error"), Ty::Object, span);
    let instance = cast(
        lower::addr_call("zb_unbox_instance", vec![error()], span),
        ty,
        span,
    );
    for (place, value) in [
        (
            field(instance, "__cause__", Ty::Object, span),
            var(intern("left"), Ty::Object, span),
        ),
        (pending(), error()),
    ] {
        then.push(stmt(
            binary(BinaryOp::Assign, place, value, Ty::None, span),
            span,
        ));
    }
    let mut statements = vec![let_("left", Ty::Object, pending(), span)];
    statements.extend(lowerer.take_exhausted(then, span));
    statements.push(TypedNode::new(
        TypedStatement::Return(None),
        Type::Unknown,
        span,
    ));
    let mut f = raising(function(
        LEAVE_GENERATOR,
        Vec::new(),
        Ty::None,
        statements,
        span,
    ));
    // Entered with an exception pending.
    f.annotations.push(TypedAnnotation {
        name: intern("queries_error_flag"),
        args: Vec::new(),
        span,
    });
    f
}

/// `py$raise$Class(message)`: the instance built and left pending.
/// Cold, so a raise is a call the caller neither inlines nor compiles
/// ahead of its first use.
fn raiser(module: &Module, class: &str, span: Span) -> TypedFunction {
    let mut lowerer = scratch(module);
    let k = module.class_index[class];
    let plain = is_plain_exception(module, k);
    let message = Val {
        node: var(intern("message"), Ty::Str, span),
        ty: Ty::Str,
    };
    let mut store = |item: Option<Val>| {
        if plain {
            return match item {
                Some(text) => raise_text(k, text.node, span),
                None => raise_bare(k, span),
            };
        }
        let args = exception_args(&mut lowerer, item.into_iter().collect(), span);
        let boxed = lowerer.new_exception(k, args, str_lit("", span), span);
        stmt(
            binary(
                BinaryOp::Assign,
                var(intern(lower::PENDING), Ty::Object, span),
                boxed,
                Ty::None,
                span,
            ),
            span,
        )
    };
    let leave = || TypedNode::new(TypedStatement::Return(None), Type::Unknown, span);
    let mut statements = Vec::new();
    // These are raised with nothing to say as well, which is no argument
    // rather than an empty one.
    if raises_silently(class) {
        let silent = binary(
            BinaryOp::Eq,
            call("zb_str_len", vec![message.node.clone()], Ty::Int, span),
            int_lit(0, span),
            Ty::Bool,
            span,
        );
        statements.push(when(silent, vec![store(None), leave()], span));
    }
    statements.push(store(Some(message)));
    statements.push(leave());
    let mut f = function(
        &crate::types::raiser_name(class),
        vec![param("message", Ty::Str, span)],
        Ty::None,
        statements,
        span,
    );
    f.annotations.push(TypedAnnotation {
        name: intern("cold"),
        args: Vec::new(),
        span,
    });
    f.annotations.push(TypedAnnotation {
        name: intern("sets_error_flag"),
        args: Vec::new(),
        span,
    });
    f
}

/// An instance of class `k`'s layout whose tag is `tag`, its fields zeroed.
fn blank_instance(
    lowerer: &mut Lowerer<'_>,
    module: &Module,
    k: usize,
    tag: Node,
    span: Span,
) -> Node {
    let class = &module.classes[k];
    let mut fields = Vec::new();
    for (name, ty) in &class.fields {
        let value = if name == "$class" {
            tag.clone()
        } else if crate::presence::is_own_slot(name) {
            node(
                TypedExpression::Literal(TypedLiteral::Bool(false)),
                Ty::Bool,
                span,
            )
        } else if let Some(attr) = crate::presence::of_slot(name) {
            // What the class has under the name is there from the start.
            node(
                TypedExpression::Literal(TypedLiteral::Bool(module.shared_attr(k, attr).is_some())),
                Ty::Bool,
                span,
            )
        } else if let Some(attr) = module.shared_attr(k, name) {
            let shared = lowerer.class_attr_read(attr, span);
            lowerer.field_in(shared, *ty)
        } else {
            match field_storage(*ty) {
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
                Ty::Class(c) => lowerer.coerce(none(span), Ty::Class(c)),
                t @ Ty::Num(_) => lowerer.coerce(none(span), t),
                _ => lowerer.coerce(none(span), Ty::Object),
            }
        };
        fields.push(TypedFieldInit {
            name: name.interned(),
            value: Box::new(value),
        });
    }
    node(
        TypedExpression::Struct(TypedStructLiteral {
            name: intern(&class.name),
            fields,
        }),
        Ty::Class(k as u16),
        span,
    )
}

/// `C$new(args)`: the struct with its tag and zeroed fields, then
/// `__init__` when the class has one.
fn constructor(module: &Module, k: usize, span: Span) -> TypedFunction {
    let class = &module.classes[k];
    let mut lowerer = scratch(module);
    let literal = blank_instance(&mut lowerer, module, k, int_lit(k as i64, span), span);
    let mut statements = vec![let_("self$new", Ty::Class(k as u16), literal, span)];
    let mut params = Vec::new();
    if let Some((sig, fn_name)) = module.method_sig(k, "__init__") {
        let owner = module.method_owner(k, "__init__").expect("found");
        let init = without_self(sig);
        let mut args = vec![lowerer.coerce(
            Val {
                node: var(intern("self$new"), Ty::Class(k as u16), span),
                ty: Ty::Class(k as u16),
            },
            Ty::Class(owner as u16),
        )];
        for (name, ty) in &init.params {
            params.push(param(name, *ty, span));
            args.push(var(intern(name), *ty, span));
        }
        statements.push(stmt(call(fn_name, args, sig.ret, span), span));
    }
    statements.push(ret(
        var(intern("self$new"), Ty::Class(k as u16), span),
        span,
    ));
    function(
        &new_name(&class.name),
        params,
        Ty::Class(k as u16),
        statements,
        span,
    )
}

/// `C$unbox(x)`: the address in a box tagged as `C` or a subclass.
fn unboxer(module: &Module, k: usize, span: Span) -> TypedFunction {
    let class = &module.classes[k];
    // The class and everything deriving from it are one range of kinds.
    let first = zyntax_builtins::INSTANCE_KIND_BASE + k as i64;
    range_unboxer(
        &format!("{}$unbox", class.name),
        &[(first, first + class.descendants as i64)],
        &class.name,
        span,
    )
}

/// The checked unboxing of an instance of class set `s`: a box of any
/// of its classes, or of a class deriving from one.
pub(crate) fn class_set_unboxer(module: &Module, s: u16, span: Span) -> TypedFunction {
    let members = crate::types::class_set_members(s);
    let ranges: Vec<(i64, i64)> = members
        .iter()
        .map(|&k| {
            let first = zyntax_builtins::INSTANCE_KIND_BASE + k as i64;
            (first, first + module.classes[k as usize].descendants as i64)
        })
        .collect();
    let names: Vec<&str> = members
        .iter()
        .map(|&k| module.classes[k as usize].name.as_str())
        .collect();
    range_unboxer(
        &lower::class_set_unbox_name(s),
        &ranges,
        &names.join(" or "),
        span,
    )
}

/// `name(x)`: the address in a box whose kind lies in one of `ranges`,
/// null for None, else the TypeError naming what was `expected`.
fn range_unboxer(name: &str, ranges: &[(i64, i64)], expected: &str, span: Span) -> TypedFunction {
    let x = var(intern("x"), Ty::Object, span);
    // None is the null instance of any class.
    let is_none = binary(
        BinaryOp::Eq,
        x.clone(),
        node(
            TypedExpression::Literal(TypedLiteral::Null),
            Ty::Object,
            span,
        ),
        Ty::Bool,
        span,
    );
    let kind = call("zb_any_kind", vec![x.clone()], Ty::Int, span);
    let mut accepted: Option<Node> = None;
    for &(first, end) in ranges {
        let within = binary(
            BinaryOp::And,
            binary(
                BinaryOp::Ge,
                kind.clone(),
                int_lit(first, span),
                Ty::Bool,
                span,
            ),
            binary(
                BinaryOp::Lt,
                kind.clone(),
                int_lit(end, span),
                Ty::Bool,
                span,
            ),
            Ty::Bool,
            span,
        );
        accepted = Some(match accepted {
            None => within,
            Some(a) => binary(BinaryOp::Or, a, within, Ty::Bool, span),
        });
    }
    let not_accepted = node(
        TypedExpression::Unary(zyntax_typed_ast::typed_ast::TypedUnary {
            op: zyntax_typed_ast::UnaryOp::Not,
            operand: Box::new(accepted.expect("a class to accept")),
        }),
        Ty::Bool,
        span,
    );
    let message = binary(
        BinaryOp::Add,
        str_lit(&format!("expected {expected}, got "), span),
        call("zb_any_type", vec![x.clone()], Ty::Str, span),
        Ty::Str,
        span,
    );
    // The raw read takes a box; a rejected value may be None, so the
    // error path leaves with a null address instead.
    let statements = vec![
        when(
            is_none,
            vec![ret(lower::as_addr(lower::int_lit(0, span), span), span)],
            span,
        ),
        when(
            not_accepted,
            vec![
                stmt(
                    call(
                        "zb_fatal",
                        vec![str_lit("TypeError", span), message],
                        Ty::None,
                        span,
                    ),
                    span,
                ),
                ret(lower::as_addr(lower::int_lit(0, span), span), span),
            ],
            span,
        ),
        ret(
            lower::addr_call("zb_unbox_instance_raw", vec![x], span),
            span,
        ),
    ];
    let mut f = function(
        name,
        vec![param("x", Ty::Object, span)],
        Ty::Int,
        statements,
        span,
    );
    f.return_type = lower::addr_type();
    f
}

/// `Owner$m$dispatch(self, args)`: the override for the instance's
/// class, or the owner's own method.
fn dispatcher(
    module: &Module,
    owner: usize,
    method: &str,
    fn_name: &str,
    instance: Option<&crate::types::SpecInfo>,
    span: Span,
) -> TypedFunction {
    let base = instance.map_or(&module.funcs[fn_name], |s| &s.sig);
    let target = instance.map_or(fn_name, |s| s.name.as_str());
    let tys: Vec<_> = base.params.iter().map(|(_, t)| *t).collect();
    // The dispatcher returns what any of the methods it reaches may.
    let sig = Sig {
        none_params: base.none_params.clone(),
        params: base.params.clone(),
        ret: if instance.is_some() {
            module
                .dispatched_instance_ret(owner, method, &tys)
                .unwrap_or(base.ret)
        } else {
            module.dispatched_ret(owner, method).unwrap_or(base.ret)
        },
        defaults: base.defaults.clone(),
    };
    let sig = &sig;
    let mut lowerer = scratch(module);
    let self_ty = Ty::Class(owner as u16);
    let mut params = vec![param("self", self_ty, span)];
    for (name, ty) in sig.params.iter().skip(1) {
        params.push(param(name, *ty, span));
    }
    let tag = field(var(intern("self"), self_ty, span), "$class", Ty::Int, span);
    let mut statements = vec![let_("tag", Ty::Int, tag, span)];
    for sub in module.class_range(owner).skip(1) {
        let sub_owner = module.method_owner(sub, method).expect("inherited method");
        if sub_owner == owner {
            continue;
        }
        let (sub_sig, sub_fn) = module.method_sig(sub, method).expect("inherited method");
        let sub_instance = instance.and_then(|_| module.instance(sub_fn, sub_sig, &tys));
        let sub_target = sub_instance.map_or(sub_fn, |s| s.name.as_str());
        let sub_sig = sub_instance.map_or(sub_sig, |s| &s.sig);
        // An override taking another number of arguments cannot be
        // called with these, the call fails as it would in Python, unless
        // it has defaults for the rest.
        let rest: Option<Vec<Node>> = sub_sig
            .params
            .iter()
            .enumerate()
            .skip(sig.params.len())
            .map(|(i, (_, ty))| {
                let default = sub_sig.defaults.get(i)?.as_ref()?;
                lowerer.expr_as(default, *ty).ok()
            })
            .collect();
        let rest = rest.filter(|_| sub_sig.params.len() >= sig.params.len());
        let Some(rest) = rest else {
            let message = str_lit(
                &format!(
                    "{}() takes {} positional arguments but {} were given",
                    method,
                    sub_sig.params.len(),
                    sig.params.len()
                ),
                span,
            );
            let fail = stmt(
                call(
                    "zb_fatal",
                    vec![str_lit("TypeError", span), message],
                    Ty::None,
                    span,
                ),
                span,
            );
            let returned = if sig.ret == Ty::None {
                TypedNode::new(TypedStatement::Return(None), Type::Unknown, span)
            } else {
                ret(lowerer.zero_of(sig.ret, span), span)
            };
            statements.push(when(
                binary(
                    BinaryOp::Eq,
                    var(intern("tag"), Ty::Int, span),
                    int_lit(sub as i64, span),
                    Ty::Bool,
                    span,
                ),
                vec![fail, returned],
                span,
            ));
            continue;
        };
        // The arm is taken on the tag of `sub` or of a class deriving
        // from it, so `self` is an instance of `sub`.
        let mut args = vec![cast(
            var(intern("self"), self_ty, span),
            Ty::Class(sub_owner as u16),
            span,
        )];
        for ((name, ty), (_, sub_ty)) in
            sig.params.iter().skip(1).zip(sub_sig.params.iter().skip(1))
        {
            args.push(lowerer.coerce(
                Val {
                    node: var(intern(name), *ty, span),
                    ty: *ty,
                },
                *sub_ty,
            ));
        }
        args.extend(rest);
        let result = lowerer.coerce(
            Val {
                node: call(sub_target, args, sub_sig.ret, span),
                ty: sub_sig.ret,
            },
            sig.ret,
        );
        statements.push(when(
            binary(
                BinaryOp::Eq,
                var(intern("tag"), Ty::Int, span),
                int_lit(sub as i64, span),
                Ty::Bool,
                span,
            ),
            returning(&mut lowerer, result, span),
            span,
        ));
    }
    let mut args = vec![var(intern("self"), self_ty, span)];
    for (name, ty) in sig.params.iter().skip(1) {
        args.push(var(intern(name), *ty, span));
    }
    let own = lowerer.coerce(
        Val {
            node: call(target, args, base.ret, span),
            ty: base.ret,
        },
        sig.ret,
    );
    statements.extend(returning(&mut lowerer, own, span));
    function(&dispatch_name(target), params, sig.ret, statements, span)
}

/// `C$m$abstract(self, args)`: `m` on an instance of `C`, which only
/// subclasses of `C` define: the one the instance's class holds, or an
/// AttributeError.
pub(crate) fn abstract_dispatcher(
    module: &Module,
    k: usize,
    method: &str,
    span: Span,
) -> TypedFunction {
    let sig = module
        .abstract_sig(k, method)
        .expect("an abstract call names a method of the subclasses");
    let mut lowerer = scratch(module);
    let self_ty = Ty::Class(k as u16);
    let mut params = vec![param("self", self_ty, span)];
    for (name, ty) in sig.params.iter().skip(1) {
        params.push(param(name, *ty, span));
    }
    let tag = field(var(intern("self"), self_ty, span), "$class", Ty::Int, span);
    let mut statements = vec![let_("tag", Ty::Int, tag, span)];
    for sub in module.overriders(k, method) {
        let sub_fn = method_fn(&module.classes[sub].name, method);
        let sub_sig = &module.funcs[&sub_fn];
        if sub_sig.params.len() != sig.params.len() {
            continue;
        }
        // The arm is taken on the tag of `sub` or of a class deriving
        // from it, so `self` is an instance of `sub`.
        let mut args = vec![cast(
            var(intern("self"), self_ty, span),
            Ty::Class(sub as u16),
            span,
        )];
        for ((name, ty), (_, sub_ty)) in
            sig.params.iter().skip(1).zip(sub_sig.params.iter().skip(1))
        {
            args.push(lowerer.coerce(
                Val {
                    node: var(intern(name), *ty, span),
                    ty: *ty,
                },
                *sub_ty,
            ));
        }
        let result = lowerer.coerce(
            Val {
                node: call(&sub_fn, args, sub_sig.ret, span),
                ty: sub_sig.ret,
            },
            sig.ret,
        );
        // Every class between `sub` and its own overriding descendants
        // holds `sub`'s method.
        let mut arms = Vec::new();
        for c in 0..module.classes.len() {
            if module.is_subclass(c, sub) && module.method_owner(c, method) == Some(sub) {
                arms.push(binary(
                    BinaryOp::Eq,
                    var(intern("tag"), Ty::Int, span),
                    int_lit(c as i64, span),
                    Ty::Bool,
                    span,
                ));
            }
        }
        let Some(test) = arms
            .into_iter()
            .reduce(|a, b| binary(BinaryOp::Or, a, b, Ty::Bool, span))
        else {
            continue;
        };
        statements.push(when(test, returning(&mut lowerer, result, span), span));
    }
    let object = lowerer.coerce(
        Val {
            node: var(intern("self"), self_ty, span),
            ty: self_ty,
        },
        Ty::Object,
    );
    statements.append(&mut lowerer.hoisted);
    statements.push(attribute_error(object, method, span));
    let none = lowerer.coerce(
        Val {
            node: node(TypedExpression::Literal(TypedLiteral::Null), Ty::None, span),
            ty: Ty::None,
        },
        sig.ret,
    );
    statements.extend(returning(&mut lowerer, none, span));
    function(
        &lower::abstract_name(&module.classes[k].name, method),
        params,
        sig.ret,
        statements,
        span,
    )
}

/// The `if kind == c { ... }` chain over the classes `pick` selects,
/// with the instance unboxed as `obj` of that class.
fn per_class(
    module: &Module,
    x: Node,
    pick: impl Fn(usize) -> bool,
    body: impl Fn(&mut Lowerer<'_>, usize, Node) -> Vec<TypedNode<TypedStatement>>,
    span: Span,
) -> Vec<TypedNode<TypedStatement>> {
    let mut lowerer = scratch(module);
    let mut statements = vec![let_(
        "kind",
        Ty::Int,
        call("zb_any_kind", vec![x.clone()], Ty::Int, span),
        span,
    )];
    for c in 0..module.classes.len() {
        if !pick(c) {
            continue;
        }
        let address = lower::addr_call("zb_unbox_instance_raw", vec![x.clone()], span);
        let obj = cast(address, Ty::Class(c as u16), span);
        let mut then = vec![let_("obj", Ty::Class(c as u16), obj, span)];
        // The box held an instance of this class, so `obj` is one.
        lowerer.assume_instance(intern("obj"));
        let arm = body(
            &mut lowerer,
            c,
            var(intern("obj"), Ty::Class(c as u16), span),
        );
        then.append(&mut lowerer.hoisted);
        then.extend(arm);
        statements.push(when(
            binary(
                BinaryOp::Eq,
                var(intern("kind"), Ty::Int, span),
                int_lit(zyntax_builtins::INSTANCE_KIND_BASE + c as i64, span),
                Ty::Bool,
                span,
            ),
            then,
            span,
        ));
    }
    statements
}

/// [`per_class`] for a text: neighbouring classes that share the first of
/// `methods` any of them has are one test of the range of their kinds and
/// one call of that method; `text` is what any other class shows.
fn class_texts(
    module: &Module,
    x: Node,
    methods: &[&str],
    text: impl Fn(&mut Lowerer<'_>, Val) -> Node,
    span: Span,
) -> Vec<TypedNode<TypedStatement>> {
    let shared = |c: usize| {
        let method = methods.iter().find(|m| module.method_sig(c, m).is_some())?;
        let (sig, name) = module.method_sig(c, method)?;
        (sig.params.len() == 1).then(|| (module.method_owner(c, method), name, sig.ret))
    };
    let mut runs: Vec<std::ops::Range<usize>> = Vec::new();
    for c in 0..module.classes.len() {
        match runs.last_mut() {
            Some(run) if shared(c).is_some() && shared(c) == shared(run.start) => run.end = c + 1,
            _ => runs.push(c..c + 1),
        }
    }
    let alone = |c: usize| runs.iter().any(|run| run.start == c && run.len() == 1);
    let mut statements = per_class(
        module,
        x.clone(),
        alone,
        |lowerer, c, node| {
            let ty = Ty::Class(c as u16);
            vec![ret(text(lowerer, Val { node, ty }), span)]
        },
        span,
    );
    let mut lowerer = scratch(module);
    let kind = |op: BinaryOp, c: usize| {
        binary(
            op,
            var(intern("kind"), Ty::Int, span),
            int_lit(zyntax_builtins::INSTANCE_KIND_BASE + c as i64, span),
            Ty::Bool,
            span,
        )
    };
    for run in runs.iter().filter(|run| run.len() > 1) {
        let (Some(owner), name, result) = shared(run.start).expect("shared") else {
            unreachable!("a method has an owner");
        };
        let address = lower::addr_call("zb_unbox_instance_raw", vec![x.clone()], span);
        let obj = cast(address, Ty::Class(owner as u16), span);
        let made = Val {
            node: call(name, vec![obj], result, span),
            ty: result,
        };
        let shown = lowerer.coerce(made, Ty::Str);
        let mut then = std::mem::take(&mut lowerer.hoisted);
        then.push(ret(shown, span));
        statements.push(when(
            binary(
                BinaryOp::And,
                kind(BinaryOp::Ge, run.start),
                kind(BinaryOp::Lt, run.end),
                Ty::Bool,
                span,
            ),
            then,
            span,
        ));
    }
    statements
}

/// [`attribute_error`] of a name known when it runs.
fn attribute_error_named(x: Node, name: Node, span: Span) -> TypedNode<TypedStatement> {
    let mut message = str_lit("'", span);
    for part in [
        call("zb_any_type", vec![x], Ty::Str, span),
        str_lit("' object has no attribute '", span),
        name,
        str_lit("'", span),
    ] {
        message = binary(BinaryOp::Add, message, part, Ty::Str, span);
    }
    stmt(
        call(
            "zb_fatal",
            vec![str_lit("AttributeError", span), message],
            Ty::None,
            span,
        ),
        span,
    )
}

/// Whether the box `x` is a function value.
fn is_function(x: Node, span: Span) -> Node {
    binary(
        BinaryOp::Eq,
        call("zb_any_kind", vec![x], Ty::Int, span),
        int_lit(zyntax_builtins::FUNC_TAG >> 8, span),
        Ty::Bool,
        span,
    )
}

/// `held is not the missing-argument marker`.
fn is_given(held: Node, span: Span) -> Node {
    binary(
        BinaryOp::Eq,
        call(
            "zb_any_same",
            vec![held, call("zb_missing_arg", vec![], Ty::Object, span)],
            Ty::Bool,
            span,
        ),
        node(
            TypedExpression::Literal(TypedLiteral::Bool(false)),
            Ty::Bool,
            span,
        ),
        Ty::Bool,
        span,
    )
}

/// What a function has by the name `attr`: what the program set, else
/// what Python gives every function.
fn function_attribute(
    module: &Module,
    attr: &str,
    x: Node,
    span: Span,
) -> Option<TypedNode<TypedStatement>> {
    let held = var(intern("held"), Ty::Object, span);
    let set = module.sets_on_functions(attr).then(|| {
        [
            let_(
                "held",
                Ty::Object,
                call(
                    "zb_func_attr",
                    vec![x.clone(), str_lit(attr, span)],
                    Ty::Object,
                    span,
                ),
                span,
            ),
            when(is_given(held.clone(), span), vec![ret(held, span)], span),
        ]
    });
    let mut then: Vec<_> = set.into_iter().flatten().collect();
    let own = match attr {
        "__name__" | "__qualname__" => Some(0),
        "__doc__" => Some(3),
        _ => None,
    };
    if let Some(at) = own {
        module.signature_reads.set(true);
        let sig = call(
            "zb_list_unbox_any",
            vec![call(
                crate::lower::SIGNATURE_HOOK,
                vec![x.clone()],
                Ty::Object,
                span,
            )],
            Ty::List(crate::types::Elem::Object),
            span,
        );
        then.push(ret(
            call(
                "zb_list_get_any",
                vec![sig, int_lit(at, span)],
                Ty::Object,
                span,
            ),
            span,
        ));
    }
    (!then.is_empty()).then(|| when(is_function(x, span), then, span))
}

/// The statements that hand a store of `v` as `name` to the
/// `__setattr__` of the class of the instance `x`, when it has one.
fn set_by_method(
    module: &Module,
    x: &Node,
    name: Node,
    span: Span,
) -> Vec<TypedNode<TypedStatement>> {
    per_class(
        module,
        x.clone(),
        |c| module.method_sig(c, "__setattr__").is_some(),
        |lowerer, c, obj| {
            let name = Val {
                node: name.clone(),
                ty: Ty::Str,
            };
            let value = Val {
                node: var(intern("v"), Ty::Object, span),
                ty: Ty::Object,
            };
            let Some(done) = lowerer.dunder(c, "__setattr__", obj, vec![name, value], span) else {
                return Vec::new();
            };
            let mut out = std::mem::take(&mut lowerer.hoisted);
            out.push(stmt(done.node, span));
            out.push(TypedNode::new(
                TypedStatement::Return(None),
                Type::Unknown,
                span,
            ));
            out
        },
        span,
    )
}

/// `getattr`, `hasattr` or `setattr` by a name known when it runs: the
/// dispatcher of each attribute there is, picked by the name.
fn named_attribute(module: &Module, builtin: &str, count: usize, span: Span) -> TypedFunction {
    let x = var(intern("x"), Ty::Object, span);
    let name = var(intern("name"), Ty::Str, span);
    let last = var(intern("v"), Ty::Object, span);
    let truth = |b: bool| {
        node(
            TypedExpression::Literal(TypedLiteral::Bool(b)),
            Ty::Bool,
            span,
        )
    };
    let attrs = match builtin {
        "getattr" if count == 2 => module.attr_reads.borrow().clone(),
        "setattr" => module.attr_writes.borrow().clone(),
        "rawset" => module.raw_writes.borrow().clone(),
        _ => module.attr_probes.borrow().clone(),
    };
    let reads = module.attr_reads.borrow().clone();
    let mut statements = Vec::new();
    for attr in &attrs {
        let read = || call(&getattr_name(attr), vec![x.clone()], Ty::Object, span);
        let has = || call(&hasattr_name(attr), vec![x.clone()], Ty::Bool, span);
        let then = match (builtin, count) {
            ("getattr", 2) => vec![ret(read(), span)],
            ("getattr", _) if !reads.contains(attr) => continue,
            ("getattr", _) => vec![
                when(has(), vec![ret(read(), span)], span),
                ret(last.clone(), span),
            ],
            ("hasattr", _) => vec![ret(has(), span)],
            _ => vec![
                stmt(
                    call(
                        &setattr_name(attr, builtin == "rawset"),
                        vec![x.clone(), last.clone()],
                        Ty::None,
                        span,
                    ),
                    span,
                ),
                TypedNode::new(TypedStatement::Return(None), Type::Unknown, span),
            ],
        };
        statements.push(when(
            call(
                "zb_str_eq",
                vec![name.clone(), str_lit(attr, span)],
                Ty::Bool,
                span,
            ),
            then,
            span,
        ));
    }
    let of_function =
        |then: Vec<TypedNode<TypedStatement>>| when(is_function(x.clone(), span), then, span);
    let held = var(intern("held"), Ty::Object, span);
    let own = let_(
        "held",
        Ty::Object,
        call(
            "zb_func_attr",
            vec![x.clone(), name.clone()],
            Ty::Object,
            span,
        ),
        span,
    );
    match (builtin, count) {
        ("hasattr", _) => {
            statements.push(of_function(vec![own, ret(is_given(held, span), span)]));
            statements.push(ret(truth(false), span));
        }
        ("setattr" | "rawset", _) => {
            // Any other name is for the class's own method to take.
            if builtin == "setattr" && module.any_has("__setattr__") {
                statements.extend(set_by_method(
                    module,
                    &x,
                    var(intern("name"), Ty::Str, span),
                    span,
                ));
            }
            statements.push(of_function(vec![
                stmt(
                    call(
                        "zb_func_set_attr",
                        vec![x.clone(), name.clone(), last.clone()],
                        Ty::None,
                        span,
                    ),
                    span,
                ),
                TypedNode::new(TypedStatement::Return(None), Type::Unknown, span),
            ]));
            statements.push(attribute_error_named(x.clone(), name.clone(), span));
        }
        _ => {
            statements.push(of_function(vec![
                own,
                when(is_given(held.clone(), span), vec![ret(held, span)], span),
            ]));
            if count == 3 {
                statements.push(ret(last, span));
            } else {
                statements.push(attribute_error_named(x.clone(), name, span));
                statements.push(ret(x, span));
            }
        }
    }
    let mut params = vec![param("x", Ty::Object, span), param("name", Ty::Str, span)];
    if count == 3 {
        params.push(param("v", Ty::Object, span));
    }
    function(
        &lower::named_attr_hook(builtin, count),
        params,
        match builtin {
            "hasattr" => Ty::Bool,
            "setattr" | "rawset" => Ty::None,
            _ => Ty::Object,
        },
        statements,
        span,
    )
}

/// The statements returning `found(k)` when the function value `t` is the
/// class `k`.
fn per_class_value(
    module: &Module,
    t: Node,
    found: impl Fn(usize) -> Vec<TypedNode<TypedStatement>>,
    span: Span,
) -> Vec<TypedNode<TypedStatement>> {
    let mut out = vec![let_(
        "code",
        Ty::Int,
        call("zb_func_code", vec![t], Ty::Int, span),
        span,
    )];
    for &k in module.class_adapters.borrow().iter() {
        let code = lower::class_adapter_name(&module.classes[k].name);
        out.push(when(
            binary(
                BinaryOp::Eq,
                var(intern("code"), Ty::Int, span),
                int_lit(lower::code_number(module, &code).into(), span),
                Ty::Bool,
                span,
            ),
            found(k),
            span,
        ));
    }
    out
}

/// Whether the class numbered `tag` is `k` or derives from it.
fn derives(module: &Module, tag: Node, k: usize, span: Span) -> Node {
    let range = module.class_range(k);
    binary(
        BinaryOp::And,
        binary(
            BinaryOp::Ge,
            tag.clone(),
            int_lit(range.start as i64, span),
            Ty::Bool,
            span,
        ),
        binary(
            BinaryOp::Lt,
            tag,
            int_lit(range.end as i64, span),
            Ty::Bool,
            span,
        ),
        Ty::Bool,
        span,
    )
}

/// What a class test answers for each member of the tuple `t`.
fn any_member(hook: &str, x: Node, t: Node, span: Span) -> Vec<TypedNode<TypedStatement>> {
    use zyntax_typed_ast::typed_ast::TypedWhile;
    let objects = Ty::List(crate::types::Elem::Object);
    let members = var(intern("members"), objects, span);
    let i = var(intern("i"), Ty::Int, span);
    let test = call(
        hook,
        vec![
            x,
            call(
                "zb_list_get_any",
                vec![members.clone(), i.clone()],
                Ty::Object,
                span,
            ),
        ],
        Ty::Bool,
        span,
    );
    let truth = |b: bool| {
        node(
            TypedExpression::Literal(TypedLiteral::Bool(b)),
            Ty::Bool,
            span,
        )
    };
    vec![
        let_(
            "members",
            objects,
            call("zb_any_iter", vec![t], objects, span),
            span,
        ),
        let_("i", Ty::Int, int_lit(0, span), span),
        TypedNode::new(
            TypedStatement::While(TypedWhile {
                condition: Box::new(binary(
                    BinaryOp::Lt,
                    i.clone(),
                    crate::lower::method_call(members, "len", vec![], Ty::Int, span),
                    Ty::Bool,
                    span,
                )),
                body: TypedBlock {
                    statements: vec![
                        when(test, vec![ret(truth(true), span)], span),
                        stmt(
                            binary(
                                BinaryOp::Assign,
                                i.clone(),
                                binary(BinaryOp::Add, i, int_lit(1, span), Ty::Int, span),
                                Ty::None,
                                span,
                            ),
                            span,
                        ),
                    ],
                    span,
                },
                span,
            }),
            Type::Unknown,
            span,
        ),
        ret(truth(false), span),
    ]
}

/// Whether the box `x` holds a string, which a builtin type is as a value.
fn is_text(x: Node, span: Span) -> Node {
    binary(
        BinaryOp::Eq,
        call("zb_any_category", vec![x], Ty::Int, span),
        int_lit(5, span),
        Ty::Bool,
        span,
    )
}

/// Whether a value whose type is named `ty` is one of the builtin type
/// the box `t` names.
fn named_type_test(ty: Node, t: Node, span: Span) -> Vec<TypedNode<TypedStatement>> {
    let wanted = var(intern("wanted"), Ty::Str, span);
    let same = |a: &Node, b: Node| call("zb_str_eq", vec![a.clone(), b], Ty::Bool, span);
    let both = |a, b| binary(BinaryOp::And, a, b, Ty::Bool, span);
    let either = |a, b| binary(BinaryOp::Or, a, b, Ty::Bool, span);
    vec![
        let_(
            "wanted",
            Ty::Str,
            call("zb_any_as_str", vec![t], Ty::Str, span),
            span,
        ),
        ret(
            either(
                either(
                    same(&wanted, ty.clone()),
                    same(&wanted, str_lit("object", span)),
                ),
                both(
                    same(&wanted, str_lit("int", span)),
                    same(&ty, str_lit("bool", span)),
                ),
            ),
            span,
        ),
    ]
}

/// `py$isinstance(x, t)` of a class held in a variable.
fn is_a_hook(module: &Module, span: Span) -> TypedFunction {
    let x = var(intern("x"), Ty::Object, span);
    let t = var(intern("t"), Ty::Object, span);
    let tag = binary(
        BinaryOp::Sub,
        call("zb_any_kind", vec![x.clone()], Ty::Int, span),
        int_lit(zyntax_builtins::INSTANCE_KIND_BASE, span),
        Ty::Int,
        span,
    );
    let ty = let_(
        "ty",
        Ty::Str,
        call("zb_any_type", vec![x.clone()], Ty::Str, span),
        span,
    );
    let mut by_name = vec![ty];
    by_name.extend(named_type_test(
        var(intern("ty"), Ty::Str, span),
        t.clone(),
        span,
    ));
    let mut of_class = vec![let_("tag", Ty::Int, tag, span)];
    of_class.extend(per_class_value(
        module,
        t.clone(),
        |k| {
            vec![ret(
                derives(module, var(intern("tag"), Ty::Int, span), k, span),
                span,
            )]
        },
        span,
    ));
    of_class.push(type_error_stmt(t.clone(), " object is not a class", span));
    let mut statements = vec![
        when(is_text(t.clone(), span), by_name, span),
        when(is_function(t.clone(), span), of_class, span),
    ];
    statements.extend(any_member(lower::IS_A_HOOK, x, t, span));
    class_test(lower::IS_A_HOOK, statements, span)
}

/// `py$catches(t)`: [`is_a_hook`] of the pending exception, which is set
/// aside while the test runs. An error the test raises takes its place.
fn catches_hook(span: Span) -> TypedFunction {
    let pending = || var(intern(lower::PENDING), Ty::Object, span);
    let set = |value: Node| {
        stmt(
            binary(BinaryOp::Assign, pending(), value, Ty::None, span),
            span,
        )
    };
    let nothing = node(
        TypedExpression::Literal(TypedLiteral::Null),
        Ty::Object,
        span,
    );
    let caught = var(intern("caught"), Ty::Object, span);
    let test = call(
        lower::IS_A_HOOK,
        vec![caught.clone(), var(intern("t"), Ty::Object, span)],
        Ty::Bool,
        span,
    );
    let mut hook = function(
        lower::CATCHES,
        vec![param("t", Ty::Object, span)],
        Ty::Bool,
        vec![
            let_("caught", Ty::Object, pending(), span),
            set(nothing),
            let_("is_one", Ty::Bool, test, span),
            set(caught),
            ret(var(intern("is_one"), Ty::Bool, span), span),
        ],
        span,
    );
    // Entered with the exception pending.
    hook.annotations.push(TypedAnnotation {
        name: intern("queries_error_flag"),
        args: Vec::new(),
        span,
    });
    hook
}

/// `py$issubclass(x, t)` of classes held in variables.
fn subclass_hook(module: &Module, span: Span) -> TypedFunction {
    let x = var(intern("x"), Ty::Object, span);
    let t = var(intern("t"), Ty::Object, span);
    let tag = var(intern("tag"), Ty::Int, span);
    let truth = |b: bool| {
        node(
            TypedExpression::Literal(TypedLiteral::Bool(b)),
            Ty::Bool,
            span,
        )
    };
    let assign = |k: i64| {
        stmt(
            binary(
                BinaryOp::Assign,
                tag.clone(),
                int_lit(k, span),
                Ty::None,
                span,
            ),
            span,
        )
    };
    let mut names = vec![let_("tag", Ty::Int, int_lit(-1, span), span)];
    names.push(when(
        is_function(x.clone(), span),
        per_class_value(module, x.clone(), |k| vec![assign(k as i64)], span),
        span,
    ));
    let mut by_name = vec![when(
        is_text(x.clone(), span),
        {
            let mut test = vec![let_(
                "ty",
                Ty::Str,
                call("zb_any_as_str", vec![x.clone()], Ty::Str, span),
                span,
            )];
            test.extend(named_type_test(
                var(intern("ty"), Ty::Str, span),
                t.clone(),
                span,
            ));
            test
        },
        span,
    )];
    by_name.push(ret(
        call(
            "zb_str_eq",
            vec![
                call("zb_any_as_str", vec![t.clone()], Ty::Str, span),
                str_lit("object", span),
            ],
            Ty::Bool,
            span,
        ),
        span,
    ));
    let mut of_class = per_class_value(
        module,
        t.clone(),
        |k| vec![ret(derives(module, tag.clone(), k, span), span)],
        span,
    );
    of_class.push(ret(truth(false), span));
    let mut statements = names;
    statements.push(when(is_text(t.clone(), span), by_name, span));
    statements.push(when(is_function(t.clone(), span), of_class, span));
    statements.extend(any_member(lower::SUBCLASS_HOOK, x, t, span));
    class_test(lower::SUBCLASS_HOOK, statements, span)
}

fn class_test(name: &str, statements: Vec<TypedNode<TypedStatement>>, span: Span) -> TypedFunction {
    function(
        name,
        vec![param("x", Ty::Object, span), param("t", Ty::Object, span)],
        Ty::Bool,
        statements,
        span,
    )
}

/// `py$class_text(x)`: what `str(type(x))` is of an instance.
fn class_text_hook(module: &Module, span: Span) -> TypedFunction {
    let x = var(intern("x"), Ty::Object, span);
    let mut statements = per_class(
        module,
        x,
        |_| true,
        |_, c, _| {
            vec![ret(
                str_lit(&class_shown(&module.classes[c].name), span),
                span,
            )]
        },
        span,
    );
    statements.push(ret(str_lit("<class 'object'>", span), span));
    function(
        lower::CLASS_TEXT_HOOK,
        vec![param("x", Ty::Object, span)],
        Ty::Str,
        statements,
        span,
    )
}

/// Whether class `k` is an enumeration, whose members are the only
/// instances.
fn is_enum(module: &Module, k: usize) -> bool {
    let name = &module.classes[k].name;
    let (file, own) = match name.rfind('$') {
        Some(at) => name.split_at(at + 1),
        None => ("", name.as_str()),
    };
    module
        .globals
        .contains_key(format!("{file}__enum_members_{own}").as_str())
}

/// `__fields__(x)`; see [`crate::vars::FIELDS`].
fn fields_hook(module: &Module, span: Span) -> TypedFunction {
    let x = var(intern("x"), Ty::Object, span);
    let names = || var(intern("names"), Ty::Str, span);
    let of_program = |k: usize| {
        let module = module.classes[k].module.as_deref();
        !module.is_some_and(|m| m == crate::PRELUDE || crate::modules::bundled(m).is_some())
    };
    let mut statements = per_class(
        module,
        x.clone(),
        |c| of_program(c) && !is_enum(module, c),
        |lowerer, c, obj| {
            let fields = &module.classes[c].fields;
            let has = |f: &str| fields.iter().any(|(n, _)| *n == f);
            let of_library = |attr: &str| {
                let mut at = module.classes[c].base;
                while let Some(b) = at {
                    if !of_program(b) && module.field_exact(b, attr).is_some() {
                        return true;
                    }
                    at = module.classes[b].base;
                }
                false
            };
            let mut out = vec![let_("names", Ty::Str, str_lit("", span), span)];
            for (attr, _) in fields {
                let hidden = attr.contains('$') || attr.ends_with(crate::callables::CACHED);
                if hidden || of_library(attr) {
                    continue;
                }
                let more = binary(
                    BinaryOp::Add,
                    names(),
                    str_lit(&format!("{attr},"), span),
                    Ty::Str,
                    span,
                );
                let add = stmt(
                    binary(BinaryOp::Assign, names(), more, Ty::None, span),
                    span,
                );
                let slots = [crate::presence::own_slot(attr), crate::presence::slot(attr)];
                out.push(match slots.iter().find(|s| has(s)) {
                    Some(slot) => when(lowerer.bool_field(&obj, slot, span), vec![add], span),
                    None => add,
                });
            }
            out.push(ret(names(), span));
            out
        },
        span,
    );
    statements.push(stmt(
        call(
            "zb_fatal",
            vec![
                str_lit("TypeError", span),
                str_lit("vars() argument must have __dict__ attribute", span),
            ],
            Ty::None,
            span,
        ),
        span,
    ));
    statements.push(ret(str_lit("", span), span));
    function(
        crate::vars::FIELDS,
        vec![param("x", Ty::Object, span)],
        Ty::Str,
        statements,
        span,
    )
}

/// `__clone__(x)`; see [`crate::builtin_calls::CLONE`].
fn clone_hook(module: &Module, span: Span) -> TypedFunction {
    let x = var(intern("x"), Ty::Object, span);
    let mut statements = per_class(
        module,
        x.clone(),
        |_| true,
        |lowerer, c, obj| {
            if is_enum(module, c) {
                return vec![ret(var(intern("x"), Ty::Object, span), span)];
            }
            let class = &module.classes[c];
            let mut out = Vec::new();
            let mut fields = Vec::new();
            for (i, (name, ty)) in class.fields.iter().enumerate() {
                let stored = field_storage(*ty);
                let held = format!("f{i}");
                out.push(let_(
                    &held,
                    stored,
                    field(obj.clone(), name, *ty, span),
                    span,
                ));
                fields.push(TypedFieldInit {
                    name: name.interned(),
                    value: Box::new(var(intern(&held), stored, span)),
                });
            }
            let made = Val {
                node: node(
                    TypedExpression::Struct(TypedStructLiteral {
                        name: intern(&class.name),
                        fields,
                    }),
                    Ty::Class(c as u16),
                    span,
                ),
                ty: Ty::Class(c as u16),
            };
            let made = lowerer.hold(made, &mut out, span);
            out.push(ret(lowerer.coerce(made, Ty::Object), span));
            out
        },
        span,
    );
    statements.push(ret(call("zb_missing_arg", vec![], Ty::Object, span), span));
    function(
        crate::builtin_calls::CLONE,
        vec![param("x", Ty::Object, span)],
        Ty::Object,
        statements,
        span,
    )
}

/// `__deepen__(x, memo)`; see [`crate::builtin_calls::CLONE`].
fn deepen_hook(module: &Module, span: Span) -> TypedFunction {
    let x = var(intern("x"), Ty::Object, span);
    let memo = var(intern("memo"), Ty::Object, span);
    let holds = |ty: Ty| !matches!(ty, Ty::Int | Ty::Float | Ty::Bool | Ty::Str | Ty::Num(_));
    let mut statements = per_class(
        module,
        x,
        |c| !is_enum(module, c) && module.classes[c].fields.iter().any(|(_, t)| holds(*t)),
        |lowerer, c, obj| {
            let mut out = Vec::new();
            for (name, ty) in module.classes[c].fields.iter().filter(|(_, t)| holds(*t)) {
                let read = Val {
                    node: lowerer.field_out(field(obj.clone(), name, *ty, span), *ty, span),
                    ty: *ty,
                };
                let boxed = Val {
                    node: lowerer.coerce(read, Ty::Object),
                    ty: Ty::Object,
                };
                let held = lowerer.hold(boxed, &mut out, span);
                let copied = Val {
                    node: call(
                        crate::builtin_calls::DEEP,
                        vec![held.node.clone(), memo.clone()],
                        Ty::Object,
                        span,
                    ),
                    ty: Ty::Object,
                };
                let copied = lowerer.guard(copied, span);
                let typed = lowerer.field_in(copied, *ty);
                let mut then = std::mem::take(&mut lowerer.hoisted);
                then.push(stmt(
                    binary(
                        BinaryOp::Assign,
                        field(obj.clone(), name, *ty, span),
                        typed,
                        Ty::None,
                        span,
                    ),
                    span,
                ));
                // A field nothing was given yet is left so.
                out.push(when(
                    binary(
                        BinaryOp::Ne,
                        held.node,
                        node(
                            TypedExpression::Literal(TypedLiteral::Null),
                            Ty::Object,
                            span,
                        ),
                        Ty::Bool,
                        span,
                    ),
                    then,
                    span,
                ));
            }
            out
        },
        span,
    );
    statements.push(TypedNode::new(
        TypedStatement::Return(None),
        Type::Unknown,
        span,
    ));
    function(
        crate::builtin_calls::DEEPEN,
        vec![
            param("x", Ty::Object, span),
            param("memo", Ty::Object, span),
        ],
        Ty::None,
        statements,
        span,
    )
}

/// `py$class(e)`: the class of an exception, as the value its name is.
fn class_of_hook(module: &Module, span: Span) -> TypedFunction {
    let x = var(intern("x"), Ty::Object, span);
    let mut statements = per_class(
        module,
        x.clone(),
        |c| module.class_adapters.borrow().contains(&c),
        |lowerer, c, _| {
            let value = lowerer
                .class_value(c, span)
                .expect("its arguments were lowered before");
            vec![ret(value.node, span)]
        },
        span,
    );
    statements.push(ret(x, span));
    function(
        lower::CLASS_OF_HOOK,
        vec![param("x", Ty::Object, span)],
        Ty::Object,
        statements,
        span,
    )
}

/// `py$signature(f)`: the list of a function value's name, its
/// parameters' names, which of them a call must give, and its docstring;
/// for one that takes the list of its arguments the names are None. An
/// instance answers for its `__call__`. None for anything else.
fn signature_hook(module: &Module, span: Span) -> TypedFunction {
    let x = var(intern("x"), Ty::Object, span);
    let mut lowerer = scratch(module);
    let none = |lowerer: &mut Lowerer<'_>| {
        lowerer.coerce(
            Val {
                node: node(TypedExpression::Literal(TypedLiteral::Null), Ty::None, span),
                ty: Ty::None,
            },
            Ty::Object,
        )
    };
    let text = |s: &str| Val {
        node: str_lit(s, span),
        ty: Ty::Str,
    };
    let boxed_list = |lowerer: &mut Lowerer<'_>, items: Vec<Val>| Val {
        node: call(
            "zb_list_box_any",
            vec![lowerer.list_of(items, crate::types::Elem::Object, span)],
            Ty::Object,
            span,
        ),
        ty: Ty::Object,
    };
    let mut arms = vec![let_(
        "code",
        Ty::Int,
        call("zb_func_code", vec![x.clone()], Ty::Int, span),
        span,
    )];
    for (code, sig) in module.signatures.borrow().iter() {
        let absent = Val {
            node: none(&mut lowerer),
            ty: Ty::Object,
        };
        let (names, required) = match &sig.params {
            None => (
                absent,
                Val {
                    node: none(&mut lowerer),
                    ty: Ty::Object,
                },
            ),
            Some(params) => {
                let names = params.iter().map(|(n, _)| text(n)).collect();
                let required = params
                    .iter()
                    .map(|(_, r)| Val {
                        node: node(
                            TypedExpression::Literal(TypedLiteral::Bool(*r)),
                            Ty::Bool,
                            span,
                        ),
                        ty: Ty::Bool,
                    })
                    .collect();
                (
                    boxed_list(&mut lowerer, names),
                    boxed_list(&mut lowerer, required),
                )
            }
        };
        let doc = match &sig.doc {
            Some(doc) => text(doc),
            None => Val {
                node: none(&mut lowerer),
                ty: Ty::Object,
            },
        };
        let made = boxed_list(&mut lowerer, vec![text(&sig.name), names, required, doc]);
        let mut then = std::mem::take(&mut lowerer.hoisted);
        then.push(ret(made.node, span));
        arms.push(when(
            binary(
                BinaryOp::Eq,
                var(intern("code"), Ty::Int, span),
                int_lit(lower::code_number(module, code).into(), span),
                Ty::Bool,
                span,
            ),
            then,
            span,
        ));
    }
    // A function nothing is known of still has a name. `False` for what
    // a call must give tells it from one that takes a list.
    let mut unknown = |name: &str| {
        let absent = |lowerer: &mut Lowerer<'_>| Val {
            node: none(lowerer),
            ty: Ty::Object,
        };
        let unknown = Val {
            node: node(
                TypedExpression::Literal(TypedLiteral::Bool(false)),
                Ty::Bool,
                span,
            ),
            ty: Ty::Bool,
        };
        let items = vec![
            text(name),
            absent(&mut lowerer),
            unknown,
            absent(&mut lowerer),
        ];
        let made = boxed_list(&mut lowerer, items);
        let mut then = std::mem::take(&mut lowerer.hoisted);
        then.push(ret(made.node, span));
        then
    };
    arms.extend(per_builtin(module, &x, |name| unknown(name), span));
    arms.append(&mut unknown("function"));
    let mut statements = vec![when(is_function(x, span), arms, span)];
    let nothing = none(&mut lowerer);
    statements.push(ret(nothing, span));
    function(
        crate::lower::SIGNATURE_HOOK,
        vec![param("x", Ty::Object, span)],
        Ty::Object,
        statements,
        span,
    )
}

/// What lowering `value` held ahead of it, then its return.
fn returning(lowerer: &mut Lowerer<'_>, value: Node, span: Span) -> Vec<TypedNode<TypedStatement>> {
    let mut statements = std::mem::take(&mut lowerer.hoisted);
    statements.push(ret(value, span));
    statements
}

fn attribute_error(x: Node, attr: &str, span: Span) -> TypedNode<TypedStatement> {
    let message = binary(
        BinaryOp::Add,
        binary(
            BinaryOp::Add,
            str_lit("'", span),
            call("zb_any_type", vec![x], Ty::Str, span),
            Ty::Str,
            span,
        ),
        str_lit(&format!("' object has no attribute '{attr}'"), span),
        Ty::Str,
        span,
    );
    stmt(
        call(
            "zb_fatal",
            vec![str_lit("AttributeError", span), message],
            Ty::None,
            span,
        ),
        span,
    )
}

/// Whether `x` is a foreign object: a value of the embedding program's.
fn is_foreign(x: Node, span: Span) -> Node {
    call("zb_is_foreign", vec![x], Ty::Bool, span)
}

/// `raise TypeError("'<type>'" + what)`.
fn type_error_stmt(x: Node, what: &str, span: Span) -> TypedNode<TypedStatement> {
    raise_type_error(x, "'", &format!("'{what}"), span)
}

/// The TypeError that says `before`, the name of the type of `x`, `after`.
fn raise_type_error(x: Node, before: &str, after: &str, span: Span) -> TypedNode<TypedStatement> {
    let message = binary(
        BinaryOp::Add,
        binary(
            BinaryOp::Add,
            str_lit(before, span),
            call("zb_any_type", vec![x], Ty::Str, span),
            Ty::Str,
            span,
        ),
        str_lit(after, span),
        Ty::Str,
        span,
    );
    stmt(
        call(
            "zb_fatal",
            vec![str_lit("TypeError", span), message],
            Ty::None,
            span,
        ),
        span,
    )
}

fn getattr(module: &Module, attr: &str, span: Span) -> TypedFunction {
    let x = var(intern("x"), Ty::Object, span);
    let mut statements = per_class(
        module,
        x.clone(),
        |c| {
            module.field(c, attr).is_some()
                || module.class_attr(c, attr).is_some()
                || crate::types::bound_method_arity(module, Ty::Class(c as u16), attr).is_some()
                || module.packs_arguments(c, attr)
        },
        |lowerer, c, obj| {
            // An instance field, else what the class has by the name: a
            // method bound to the instance, or the class's attribute.
            let value = match module.field_exact(c, attr) {
                Some((_, ty)) => {
                    lowerer.check_stored(&obj, c, attr, span);
                    let value = Val {
                        node: lowerer.field_out(field(obj.clone(), attr, ty, span), ty, span),
                        ty,
                    };
                    if lowerer.falls_back(c, attr) {
                        let value = lowerer.own_or_shared(value, &obj, c, attr, span);
                        let mut out = std::mem::take(&mut lowerer.hoisted);
                        out.push(ret(lowerer.coerce(value, Ty::Object), span));
                        return out;
                    }
                    value
                }
                None => match lowerer.attribute(
                    Val {
                        node: obj,
                        ty: Ty::Class(c as u16),
                    },
                    attr,
                    span,
                ) {
                    Ok(value) => value,
                    Err(_) => return Vec::new(),
                },
            };
            let boxed = lowerer.coerce(value, Ty::Object);
            vec![ret(boxed, span)]
        },
        span,
    );
    statements.extend(builtin_attribute_arms(module, attr, x.clone(), span));
    statements.extend(function_attribute(module, attr, x.clone(), span));
    statements.push(when(
        is_foreign(x.clone(), span),
        vec![ret(
            call(
                "zb_foreign_get",
                vec![x.clone(), str_lit(attr, span)],
                Ty::Object,
                span,
            ),
            span,
        )],
        span,
    ));
    statements.push(attribute_error(x.clone(), attr, span));
    statements.push(ret(x, span));
    function(
        &getattr_name(attr),
        vec![param("x", Ty::Object, span)],
        Ty::Object,
        statements,
        span,
    )
}

/// `py$hasattr$attr`: whether the instance or builtin value in the box
/// has `attr`, by the class it is of or the type it holds.
fn hasattr(module: &Module, attr: &str, span: Span) -> TypedFunction {
    let x = var(intern("x"), Ty::Object, span);
    let truth = |b: bool| {
        node(
            TypedExpression::Literal(TypedLiteral::Bool(b)),
            Ty::Bool,
            span,
        )
    };
    let mut statements = per_class(
        module,
        x.clone(),
        |c| {
            module.field(c, attr).is_some()
                || module.class_attr(c, attr).is_some()
                || crate::types::bound_method_arity(module, Ty::Class(c as u16), attr).is_some()
                || module.packs_arguments(c, attr)
        },
        |lowerer, c, obj| {
            let there = lowerer.is_stored(&obj, c, attr, span);
            vec![ret(there.unwrap_or_else(|| truth(true)), span)]
        },
        span,
    );
    statements.extend(arms_over_builtins(
        module,
        attr,
        &[],
        true,
        true,
        x.clone(),
        span,
    ));
    let on_function = if matches!(attr, "__name__" | "__qualname__" | "__doc__" | "__call__") {
        truth(true)
    } else if !module.sets_on_functions(attr) {
        truth(false)
    } else {
        is_given(
            call(
                "zb_func_attr",
                vec![x.clone(), str_lit(attr, span)],
                Ty::Object,
                span,
            ),
            span,
        )
    };
    statements.push(when(
        is_function(x.clone(), span),
        vec![ret(on_function, span)],
        span,
    ));
    if matches!(attr, "__next__" | "__iter__") {
        let is_generator = binary(
            BinaryOp::Eq,
            call("zb_any_kind", vec![x.clone()], Ty::Int, span),
            int_lit(zyntax_builtins::GEN_TAG >> 8, span),
            Ty::Bool,
            span,
        );
        statements.push(when(is_generator, vec![ret(truth(true), span)], span));
    }
    // A host object keeps its members in the host.
    statements.push(when(
        is_foreign(x.clone(), span),
        vec![stmt(
            call(
                "zb_fatal",
                vec![
                    str_lit("TypeError", span),
                    str_lit("hasattr() of a host object is not supported", span),
                ],
                Ty::None,
                span,
            ),
            span,
        )],
        span,
    ));
    statements.push(ret(truth(false), span));
    function(
        &hasattr_name(attr),
        vec![param("x", Ty::Object, span)],
        Ty::Bool,
        statements,
        span,
    )
}

fn setattr(module: &Module, attr: &str, raw: bool, span: Span) -> TypedFunction {
    let x = var(intern("x"), Ty::Object, span);
    let mut statements = Vec::new();
    if !raw && module.any_has("__setattr__") {
        statements.extend(set_by_method(module, &x, str_lit(attr, span), span));
    }
    statements.extend(per_class(
        module,
        x.clone(),
        |c| module.field(c, attr).is_some(),
        |lowerer, c, obj| {
            let (_, ty) = module.field_exact(c, attr).expect("picked");
            // A field only ever given None holds nothing else; a value
            // arriving through a dynamic receiver is refused rather than
            // stored as None.
            let mut out = Vec::new();
            if ty == Ty::None {
                let not_none = binary(
                    BinaryOp::Ne,
                    call(
                        "zb_any_category",
                        vec![var(intern("v"), Ty::Object, span)],
                        Ty::Int,
                        span,
                    ),
                    int_lit(zyntax_builtins::NONE_CATEGORY, span),
                    Ty::Bool,
                    span,
                );
                let message = str_lit(
                    &format!(
                        "attribute '{attr}' of '{}' holds None only",
                        module.classes[c].name
                    ),
                    span,
                );
                out.push(when(
                    not_none,
                    vec![stmt(
                        call(
                            "zb_fatal",
                            vec![str_lit("TypeError", span), message],
                            Ty::None,
                            span,
                        ),
                        span,
                    )],
                    span,
                ));
            }
            let value = lowerer.coerce(
                Val {
                    node: var(intern("v"), Ty::Object, span),
                    ty: Ty::Object,
                },
                ty,
            );
            let stored = lowerer.field_in(Val { node: value, ty }, ty);
            out.extend(lowerer.mark_stored(&obj, c, attr, true, span));
            out.extend([
                stmt(
                    binary(
                        BinaryOp::Assign,
                        field(obj, attr, ty, span),
                        stored,
                        Ty::None,
                        span,
                    ),
                    span,
                ),
                TypedNode::new(TypedStatement::Return(None), Type::Unknown, span),
            ]);
            out
        },
        span,
    ));
    statements.push(when(
        is_function(x.clone(), span),
        vec![
            stmt(
                call(
                    "zb_func_set_attr",
                    vec![
                        x.clone(),
                        str_lit(attr, span),
                        var(intern("v"), Ty::Object, span),
                    ],
                    Ty::None,
                    span,
                ),
                span,
            ),
            TypedNode::new(TypedStatement::Return(None), Type::Unknown, span),
        ],
        span,
    ));
    statements.push(when(
        is_foreign(x.clone(), span),
        vec![
            stmt(
                call(
                    "zb_foreign_set",
                    vec![
                        x.clone(),
                        str_lit(attr, span),
                        var(intern("v"), Ty::Object, span),
                    ],
                    Ty::None,
                    span,
                ),
                span,
            ),
            TypedNode::new(TypedStatement::Return(None), Type::Unknown, span),
        ],
        span,
    ));
    statements.push(attribute_error(x, attr, span));
    function(
        &setattr_name(attr, raw),
        vec![param("x", Ty::Object, span), param("v", Ty::Object, span)],
        Ty::None,
        statements,
        span,
    )
}

fn dynamic_call(module: &Module, method: &str, arity: usize, span: Span) -> TypedFunction {
    let x = var(intern("x"), Ty::Object, span);
    let mut params = vec![param("x", Ty::Object, span)];
    for i in 0..arity {
        params.push(param(&format!("a{i}"), Ty::Object, span));
    }
    // A method takes the call when its parameters past the given ones
    // all have defaults, which the arm then evaluates.
    let takes = |sig: &Sig| {
        sig.params.len() > arity
            && (arity + 1..sig.params.len())
                .all(|i| sig.defaults.get(i).is_some_and(|d| d.is_some()))
    };
    let packed = crate::callables::packed_method(method);
    let mut statements = per_class(
        module,
        x.clone(),
        |c| {
            module.packs_arguments(c, method)
                || module
                    .method_sig(c, method)
                    .is_some_and(|(sig, _)| takes(sig))
        },
        |lowerer, c, obj| {
            if module.packs_arguments(c, method) {
                let given = (0..arity)
                    .map(|i| Val {
                        node: var(intern(&format!("a{i}")), Ty::Object, span),
                        ty: Ty::Object,
                    })
                    .collect();
                let list = Val {
                    node: lowerer.list_of(given, Elem::Object, span),
                    ty: Ty::List(Elem::Object),
                };
                let to = module.method_sig(c, &packed).expect("packed").0.params[1].1;
                let args = vec![lowerer.coerce(list, to)];
                let result = lowerer.invoke(c, &packed, obj, args, span).expect("packed");
                return vec![ret(lowerer.coerce(result, Ty::Object), span)];
            }
            let (sig, _) = module.method_sig(c, method).expect("picked");
            let sig = sig.clone();
            let mut args = Vec::new();
            for (i, (_, ty)) in sig.params.iter().skip(1).enumerate() {
                if i < arity {
                    args.push(lowerer.coerce(
                        Val {
                            node: var(intern(&format!("a{i}")), Ty::Object, span),
                            ty: Ty::Object,
                        },
                        *ty,
                    ));
                } else {
                    let default = sig.defaults[i + 1].as_ref().expect("picked");
                    let Ok(value) = lowerer.expr_as(default, *ty) else {
                        return Vec::new();
                    };
                    args.push(value);
                }
            }
            let result = lowerer.invoke(c, method, obj, args, span).expect("picked");
            let boxed = lowerer.coerce(result, Ty::Object);
            vec![ret(boxed, span)]
        },
        span,
    );
    statements.extend(builtin_arms(module, method, arity, x.clone(), span));
    let args: Vec<Node> = (0..arity)
        .map(|i| var(intern(&format!("a{i}")), Ty::Object, span))
        .collect();
    if arity <= zyntax_builtins::functions::MAX_CALL_ARITY && module.sets_on_functions(method) {
        // A function the program set on a function.
        let held = var(intern("held"), Ty::Object, span);
        let mut passed = vec![held.clone()];
        passed.extend(args.iter().cloned());
        statements.push(when(
            is_function(x.clone(), span),
            vec![
                let_(
                    "held",
                    Ty::Object,
                    call(
                        "zb_func_attr",
                        vec![x.clone(), str_lit(method, span)],
                        Ty::Object,
                        span,
                    ),
                    span,
                ),
                when(
                    is_given(held, span),
                    vec![ret(
                        call(&format!("zb_call_{arity}"), passed, Ty::Object, span),
                        span,
                    )],
                    span,
                ),
            ],
            span,
        ));
    }
    statements.push(when(
        is_foreign(x.clone(), span),
        vec![ret(
            call(
                &format!("zb_foreign_invoke_{arity}"),
                {
                    let mut passed = vec![x.clone(), str_lit(method, span)];
                    passed.extend(args);
                    passed
                },
                Ty::Object,
                span,
            ),
            span,
        )],
        span,
    ));
    if method == "__round__" {
        // `round()` of a number, or the error of anything else.
        let value = if arity == 0 {
            call("zb_any_round", vec![x], Ty::Object, span)
        } else {
            let digits = Val {
                node: var(intern("a0"), Ty::Object, span),
                ty: Ty::Object,
            };
            let mut lowerer = scratch_with(module, &[]);
            let digits = lowerer.coerce(digits, Ty::Int);
            statements.append(&mut lowerer.hoisted);
            call("zb_any_round_digits", vec![x, digits], Ty::Object, span)
        };
        statements.push(ret(value, span));
    } else {
        statements.push(attribute_error(x.clone(), method, span));
        statements.push(ret(x, span));
    }
    function(
        &callm_name(method, arity),
        params,
        Ty::Object,
        statements,
        span,
    )
}

/// The same method on a boxed string, list, tuple, dict or set: one
/// arm per kind the typed lowering has the method for, found by lowering
/// `s.method(a0, ...)` with `s` of that type. A kind without it gets no
/// arm and falls through to the attribute error.
fn builtin_arms(
    module: &Module,
    method: &str,
    arity: usize,
    x: Node,
    span: Span,
) -> Vec<TypedNode<TypedStatement>> {
    let args: Vec<String> = (0..arity).map(|i| format!("a{i}")).collect();
    let source = format!("s.{method}({})", args.join(", "));
    arms_over_builtins(
        module,
        &source,
        &args,
        matches!(method, "count" | "index"),
        false,
        x,
        span,
    )
}

/// The attribute of a boxed string, list, dict or set read as a value:
/// the bound method, where the typed lowering has one.
fn builtin_attribute_arms(
    module: &Module,
    attr: &str,
    x: Node,
    span: Span,
) -> Vec<TypedNode<TypedStatement>> {
    arms_over_builtins(module, &format!("s.{attr}"), &[], false, false, x, span)
}

/// One arm per kind of builtin a box may hold: the test on the box, and
/// `source` lowered with `s` the unboxed value and `args` the dynamic
/// arguments. A kind the lowering refuses gets no arm.
///
/// With `presence`, `source` is an attribute name and each kind that has
/// it answers `True`; the others have no arm.
fn arms_over_builtins(
    module: &Module,
    source: &str,
    args: &[String],
    tuple_methods: bool,
    presence: bool,
    x: Node,
    span: Span,
) -> Vec<TypedNode<TypedStatement>> {
    use crate::types::Elem;
    let expr = if presence {
        None
    } else {
        let Ok(parsed) = ruff_python_parser::parse_expression(source) else {
            return Vec::new();
        };
        Some(parsed.into_syntax().body)
    };
    // A kind that refuses the source gets no arm; its error is dropped.
    let _probing = crate::diagnostics::Probing::new();
    let category = |c: i64| {
        binary(
            BinaryOp::Eq,
            call("zb_any_category", vec![x.clone()], Ty::Int, span),
            int_lit(c, span),
            Ty::Bool,
            span,
        )
    };
    let kind = |k: i64| {
        binary(
            BinaryOp::Eq,
            var(intern("kind"), Ty::Int, span),
            int_lit(k, span),
            Ty::Bool,
            span,
        )
    };
    let list_kind = |k: zyntax_builtins::Kind| kind(k.list_tag() >> 8);
    // Each receiver: the test on the box, its type, and the raw read of
    // the payload where the trusted read of the type is not it.
    let mut receivers: Vec<(Node, Ty, Option<String>)> = vec![
        (category(5), Ty::Str, None),
        (category(6), Ty::Bytes, None),
        (
            list_kind(zyntax_builtins::Kind::Int),
            Ty::List(Elem::Int),
            None,
        ),
        (
            list_kind(zyntax_builtins::Kind::Float),
            Ty::List(Elem::Float),
            None,
        ),
        (
            list_kind(zyntax_builtins::Kind::Str),
            Ty::List(Elem::Str),
            None,
        ),
        (
            list_kind(zyntax_builtins::Kind::Any),
            Ty::List(Elem::Object),
            None,
        ),
        (
            kind(zyntax_builtins::DICT_TAG >> 8),
            crate::types::dynamic_dict(),
            None,
        ),
        (
            kind(zyntax_builtins::SET_TAG >> 8),
            crate::types::dynamic_set(false),
            None,
        ),
    ];
    receivers.extend([
        (category(1), Ty::Bool, None),
        (category(2), Ty::Int, None),
        (category(3), Ty::Int, None),
        (category(4), Ty::Float, None),
    ]);
    // A boxed file reads text or bytes by the mode it was opened in.
    let is_file = kind(zyntax_builtins::FILE_TAG >> 8);
    let is_text = call("zb_file_is_text", vec![x.clone()], Ty::Bool, span);
    receivers.push((
        binary(
            BinaryOp::And,
            is_file.clone(),
            is_text.clone(),
            Ty::Bool,
            span,
        ),
        Ty::File(crate::types::Mode::Text),
        Some("zb_unbox_list_raw_any".to_string()),
    ));
    receivers.push((
        binary(
            BinaryOp::And,
            is_file,
            binary(
                BinaryOp::Eq,
                is_text,
                node(
                    TypedExpression::Literal(TypedLiteral::Bool(false)),
                    Ty::Bool,
                    span,
                ),
                Ty::Bool,
                span,
            ),
            Ty::Bool,
            span,
        ),
        Ty::File(crate::types::Mode::Binary),
        Some("zb_unbox_list_raw_any".to_string()),
    ));
    // A boxed tuple is a list of dynamic values under its own tag, and
    // answers the two methods a tuple has as that list.
    if tuple_methods {
        receivers.push((
            kind(zyntax_builtins::TUPLE_TAG >> 8),
            Ty::List(Elem::Object),
            Some("zb_unbox_tuple_raw".to_string()),
        ));
    }
    // An array of each storage kind the program uses, under the tag of
    // each typecode stored that way.
    for storage in crate::types::array_kinds() {
        for code in crate::types::Code::ALL {
            if code.storage() != storage {
                continue;
            }
            let e = Elem::Array(code);
            receivers.push((
                kind(code.tag() >> 8),
                Ty::List(e),
                Some(format!("zb_unbox_list_raw_{}", e.suffix())),
            ));
        }
    }
    // A list of tuples of each shape the program has, and of lists of
    // each kind.
    for e in crate::types::elem_lists() {
        receivers.push((
            kind(e.list_tag() >> 8),
            Ty::List(e),
            Some(format!("zb_unbox_list_raw_{}", e.suffix())),
        ));
    }
    // A dict or set of each store the program has, and a frozenset.
    for store in keyed_stores() {
        receivers.push((
            kind(store.kind),
            store.ty,
            Some(crate::lower::tables::table_fn("raw", store.ty)),
        ));
    }
    let mut arms = Vec::new();
    for (test, ty, raw) in receivers {
        let Some(expr) = &expr else {
            // A boxed tuple stands as a list here, but has two methods.
            let has = if raw.as_deref() == Some("zb_unbox_tuple_raw") {
                matches!(
                    source,
                    "count" | "index" | "__len__" | "__iter__" | "__contains__" | "__getitem__"
                )
            } else {
                crate::types::builtin_presence(module, ty, source)
            };
            if has {
                let yes = node(
                    TypedExpression::Literal(TypedLiteral::Bool(true)),
                    Ty::Bool,
                    span,
                );
                arms.push(when(test, vec![ret(yes, span)], span));
            }
            continue;
        };
        let mut vars: Vec<(&str, Ty)> = vec![("s", ty)];
        for a in args {
            vars.push((a.as_str(), Ty::Object));
        }
        let mut lowerer = scratch_with(module, &vars);
        // The receiver is what the arm's test says it is; the method
        // then runs on it, and may leave statements to run ahead of it.
        let receiver = match raw {
            Some(read) => call(&read, vec![x.clone()], ty, span),
            None => lowerer.trusted(
                Val {
                    node: x.clone(),
                    ty: Ty::Object,
                },
                ty,
            ),
        };
        let mut then = std::mem::take(&mut lowerer.hoisted);
        then.push(let_("s", ty, receiver, span));
        let Ok(value) = lowerer.expr(expr) else {
            continue;
        };
        let boxed = lowerer.coerce(value, Ty::Object);
        then.extend(std::mem::take(&mut lowerer.hoisted));
        then.push(ret(boxed, span));
        arms.push(when(test, then, span));
    }
    let big = category(zyntax_builtins::BIG_INT_CATEGORY);
    if presence {
        if crate::types::builtin_presence(module, Ty::Int, source) {
            let yes = node(
                TypedExpression::Literal(TypedLiteral::Bool(true)),
                Ty::Bool,
                span,
            );
            arms.push(when(big, vec![ret(yes, span)], span));
        }
    } else if let Some(then) = on_big_int(module, source, args, x, span) {
        arms.push(when(big, then, span));
    }
    arms
}

/// What `source`, a method of or an attribute of `s`, does for `x` an int
/// past 64 bits; none where an int has nothing of the name.
fn on_big_int(
    module: &Module,
    source: &str,
    args: &[String],
    x: Node,
    span: Span,
) -> Option<Vec<TypedNode<TypedStatement>>> {
    let (name, called) = match source.strip_prefix("s.")?.split_once('(') {
        Some((name, _)) => (name, true),
        None => (source.strip_prefix("s.")?, false),
    };
    let mut vars = vec![("s", Ty::Object)];
    vars.extend(args.iter().map(|a| (a.as_str(), Ty::Object)));
    let mut lowerer = scratch_with(module, &vars);
    let mut then = vec![let_("s", Ty::Object, x.clone(), span)];
    let bits = |set: i64| Val {
        node: call(
            "zb_wide_bits",
            vec![x.clone(), int_lit(set, span)],
            Ty::Int,
            span,
        ),
        ty: Ty::Int,
    };
    let value = match (name, called, args.len()) {
        ("real" | "numerator", false, _) | ("conjugate", true, 0) => Val {
            node: x,
            ty: Ty::Object,
        },
        ("imag", false, _) => int_val(0, span),
        ("denominator", false, _) => int_val(1, span),
        ("bit_length", true, 0) => bits(0),
        ("bit_count", true, 0) => bits(1),
        ("is_integer", true, 0) => Val {
            node: node(
                TypedExpression::Literal(TypedLiteral::Bool(true)),
                Ty::Bool,
                span,
            ),
            ty: Ty::Bool,
        },
        ("as_integer_ratio", true, 0) => {
            let pair = ruff_python_parser::parse_expression("(s, 1)").expect("it parses");
            lowerer.expr(&pair.into_syntax().body).ok()?
        }
        ("to_bytes", true, 0..=3) => {
            let mut passed = vec![x];
            let given = [("1", Ty::Int), ("'big'", Ty::Str), ("False", Ty::Int)];
            for (i, (default, ty)) in given.into_iter().enumerate() {
                let text = args.get(i).map_or(default, String::as_str);
                let arg = ruff_python_parser::parse_expression(text).expect("it parses");
                passed.push(lowerer.expr_as(&arg.into_syntax().body, ty).ok()?);
            }
            Val {
                node: call("zb_wide_to_bytes", passed, Ty::Bytes, span),
                ty: Ty::Bytes,
            }
        }
        _ => return None,
    };
    let boxed = lowerer.coerce(value, Ty::Object);
    then.extend(std::mem::take(&mut lowerer.hoisted));
    then.push(ret(boxed, span));
    Some(then)
}

fn int_val(v: i64, span: Span) -> Val {
    Val {
        node: int_lit(v, span),
        ty: Ty::Int,
    }
}

fn scratch_with<'m>(module: &'m Module, vars: &[(&str, Ty)]) -> Lowerer<'m> {
    let sig = Sig {
        none_params: Vec::new(),
        params: Vec::new(),
        ret: Ty::Object,
        defaults: Vec::new(),
    };
    let mut locals = Locals::default();
    for (name, ty) in vars {
        locals.vars.insert(name.to_string(), *ty);
    }
    let mut lowerer = Lowerer::new(
        module,
        "$class",
        sig,
        locals,
        &Scope::default(),
        Vec::new(),
        HashMap::default(),
    );
    lowerer.probing = true;
    lowerer
}

/// `str()` of a class named `name`: a class of the program shows the
/// module it is in.
pub(crate) fn class_shown(name: &str) -> String {
    if crate::prelude::EXCEPTION_KINDS.contains(&name)
        || crate::lazy::is_view_class(name)
        || name == crate::slices::CLASS
    {
        return format!("<class '{name}'>");
    }
    if name == crate::ranges::CLASS {
        return "<class 'range'>".to_string();
    }
    let name = match name.rfind('$') {
        Some(at) => &format!("{}{}", &name[..=at], crate::nested_classes::qualified(name)),
        None => &crate::nested_classes::qualified(name),
    };
    match name.rsplit_once('$') {
        Some((module, own)) => format!("<class '{}.{own}'>", module.replace('$', ".")),
        None => format!("<class '__main__.{name}'>"),
    }
}

/// `str()` of an instance whose class says nothing of it.
pub(crate) fn default_text(class: &str, obj: Node, span: Span) -> Node {
    let class = class_shown(class);
    let class = class.trim_start_matches("<class '").trim_end_matches("'>");
    let digits = call(
        "zb_str_of_int_radix",
        vec![lower::as_addr(obj, span), lower::int32_lit(16, span)],
        Ty::Str,
        span,
    );
    [
        str_lit(&format!("<{class} object at 0x"), span),
        digits,
        str_lit(">", span),
    ]
    .into_iter()
    .reduce(|a, b| binary(BinaryOp::Add, a, b, Ty::Str, span))
    .expect("three parts")
}

/// `body` of the name of the builtin `x` is the record of, for each one
/// the program holds as a value; their records have no number.
fn per_builtin(
    module: &Module,
    x: &Node,
    mut body: impl FnMut(&str) -> Vec<TypedNode<TypedStatement>>,
    span: Span,
) -> Option<TypedNode<TypedStatement>> {
    let arms: Vec<TypedNode<TypedStatement>> = module
        .held_values
        .borrow()
        .keys()
        .filter_map(|held| Some((held, held.strip_prefix(lower::BUILTIN_CODE)?)))
        .map(|(held, name)| {
            let record = call(&lower::held_name(held), Vec::new(), Ty::Object, span);
            let same = call("zb_any_same", vec![x.clone(), record], Ty::Bool, span);
            when(same, body(name), span)
        })
        .collect();
    if arms.is_empty() {
        return None;
    }
    let unnumbered = binary(
        BinaryOp::Eq,
        var(intern("code"), Ty::Int, span),
        int_lit(0, span),
        Ty::Bool,
        span,
    );
    Some(when(unnumbered, arms, span))
}

/// What a function value shows: a class or a builtin as itself, a
/// function by its name and address.
fn function_texts(module: &Module, x: &Node, span: Span) -> Vec<TypedNode<TypedStatement>> {
    if crate::protocol::any_declines() {
        lower::hold_not_implemented(module);
    }
    let code = || var(intern("code"), Ty::Int, span);
    let mut arms = vec![let_(
        "code",
        Ty::Int,
        call("zb_func_code", vec![x.clone()], Ty::Int, span),
        span,
    )];
    let at_address = |start: &str| {
        let address = lower::addr_call("zb_unbox_instance_raw", vec![x.clone()], span);
        let digits = call(
            "zb_str_of_int_radix",
            vec![cast(address, Ty::Int, span), lower::int32_lit(16, span)],
            Ty::Str,
            span,
        );
        [
            str_lit(&format!("<{start} at 0x"), span),
            digits,
            str_lit(">", span),
        ]
        .into_iter()
        .reduce(|a, b| binary(BinaryOp::Add, a, b, Ty::Str, span))
        .expect("three parts")
    };
    for (name, sig) in module.signatures.borrow().iter() {
        let class = module
            .classes
            .iter()
            .find(|c| lower::class_adapter_name(&c.name) == *name);
        let text = match class {
            Some(c) => str_lit(&class_shown(&c.name), span),
            None => at_address(&format!("function {}", sig.name)),
        };
        arms.push(when(
            binary(
                BinaryOp::Eq,
                code(),
                int_lit(lower::code_number(module, name).into(), span),
                Ty::Bool,
                span,
            ),
            vec![ret(text, span)],
            span,
        ));
    }
    let shown = |name: &str| {
        let text = match name {
            "NotImplemented" => name.to_string(),
            "range" | "zip" | "enumerate" | "reversed" | "map" | "filter" | "object" | "type"
            | "slice" | "super" | "property" | "staticmethod" | "classmethod" | "memoryview"
            | "bytearray" | "complex" | "int" | "float" | "str" | "bool" | "bytes" | "list"
            | "tuple" | "dict" | "set" | "frozenset" => format!("<class '{name}'>"),
            _ => format!("<built-in function {name}>"),
        };
        vec![ret(str_lit(&text, span), span)]
    };
    arms.extend(per_builtin(module, x, shown, span));
    arms.push(ret(at_address("function"), span));
    arms
}

/// What the library asks of instances it only sees boxed.
fn hooks(module: &Module, span: Span) -> Vec<TypedFunction> {
    let x = var(intern("x"), Ty::Object, span);
    // str(): `__str__`, `__repr__`, or `<C object>`.
    let mut statements = class_texts(
        module,
        x.clone(),
        &["__str__", "__repr__"],
        |lowerer, v| lowerer.str_of(v),
        span,
    );
    statements.push(when(
        is_function(x.clone(), span),
        function_texts(module, &x, span),
        span,
    ));
    statements.push(ret(str_lit("<object>", span), span));
    let str_hook = function(
        "zb_hook_instance_str",
        vec![param("x", Ty::Object, span)],
        Ty::Str,
        statements,
        span,
    );
    // repr(): `__repr__`, or `<C object>`.
    let mut statements = class_texts(
        module,
        x.clone(),
        &["__repr__"],
        |lowerer, v| lowerer.repr_of(v),
        span,
    );
    statements.push(ret(str_lit("<object>", span), span));
    let repr_hook = function(
        "zb_hook_instance_repr",
        vec![param("x", Ty::Object, span)],
        Ty::Str,
        statements,
        span,
    );
    // type(): the class name.
    let mut statements = per_class(
        module,
        x.clone(),
        |_| true,
        |_, c, _| vec![ret(str_lit(&module.class_label(c), span), span)],
        span,
    );
    statements.push(ret(str_lit("object", span), span));
    let type_hook = function(
        "zb_hook_instance_type",
        vec![param("x", Ty::Object, span)],
        Ty::Str,
        statements,
        span,
    );
    // obj[key] and obj[key] = v: `__getitem__` and `__setitem__`.
    let key_arg = |lowerer: &mut Lowerer<'_>, sig: &Sig, i: usize, name: &str| {
        let ty = sig.params.get(i).map(|(_, t)| *t).unwrap_or(Ty::Object);
        lowerer.coerce(
            Val {
                node: var(intern(name), Ty::Object, span),
                ty: Ty::Object,
            },
            ty,
        )
    };
    let mut statements = per_class(
        module,
        x.clone(),
        |c| {
            module
                .method_sig(c, "__getitem__")
                .is_some_and(|(sig, _)| sig.params.len() == 2)
        },
        |lowerer, c, obj| {
            let (sig, _) = module.method_sig(c, "__getitem__").expect("picked");
            let key = key_arg(lowerer, sig, 1, "key");
            let result = lowerer
                .invoke(c, "__getitem__", obj, vec![key], span)
                .expect("picked");
            let boxed = lowerer.coerce(result, Ty::Object);
            vec![ret(boxed, span)]
        },
        span,
    );
    statements.push(type_error_stmt(
        x.clone(),
        " object is not subscriptable",
        span,
    ));
    statements.push(ret(
        node(
            TypedExpression::Literal(TypedLiteral::Null),
            Ty::Object,
            span,
        ),
        span,
    ));
    let getitem_hook = function(
        "zb_hook_instance_getitem",
        vec![param("x", Ty::Object, span), param("key", Ty::Object, span)],
        Ty::Object,
        statements,
        span,
    );
    let mut statements = per_class(
        module,
        x.clone(),
        |c| {
            module
                .method_sig(c, "__setitem__")
                .is_some_and(|(sig, _)| sig.params.len() == 3)
        },
        |lowerer, c, obj| {
            let (sig, _) = module.method_sig(c, "__setitem__").expect("picked");
            let key = key_arg(lowerer, sig, 1, "key");
            let value = key_arg(lowerer, sig, 2, "v");
            let result = lowerer
                .invoke(c, "__setitem__", obj, vec![key, value], span)
                .expect("picked");
            vec![
                stmt(result.node, span),
                TypedNode::new(TypedStatement::Return(None), Type::Unknown, span),
            ]
        },
        span,
    );
    statements.push(type_error_stmt(
        x.clone(),
        " object does not support item assignment",
        span,
    ));
    let setitem_hook = function(
        "zb_hook_instance_setitem",
        vec![
            param("x", Ty::Object, span),
            param("key", Ty::Object, span),
            param("v", Ty::Object, span),
        ],
        Ty::None,
        statements,
        span,
    );
    // bool(x): `__bool__` on the instance's class, else `__len__` not
    // zero, else true.
    let mut statements = per_class(
        module,
        x.clone(),
        |c| module.method_sig(c, "__bool__").is_some() || module.method_sig(c, "__len__").is_some(),
        |lowerer, c, obj| {
            let truth = if module.method_sig(c, "__bool__").is_some() {
                let result = lowerer
                    .invoke(c, "__bool__", obj, vec![], span)
                    .expect("picked");
                lowerer.truthy(result)
            } else {
                let result = lowerer
                    .invoke(c, "__len__", obj, vec![], span)
                    .expect("picked");
                let n = lowerer.coerce(result, Ty::Int);
                binary(BinaryOp::Ne, n, int_lit(0, span), Ty::Bool, span)
            };
            vec![ret(truth, span)]
        },
        span,
    );
    statements.push(ret(
        node(
            TypedExpression::Literal(TypedLiteral::Bool(true)),
            Ty::Bool,
            span,
        ),
        span,
    ));
    let truthy_hook = function(
        "zb_hook_instance_truthy",
        vec![param("x", Ty::Object, span)],
        Ty::Bool,
        statements,
        span,
    );
    let a = var(intern("a"), Ty::Object, span);
    let b = var(intern("b"), Ty::Object, span);
    // ==: `__eq__` on the left operand's class, then on the right one's,
    // else identity.
    let mut statements = asked(module, &a, "__eq__", &b, truth_of, span);
    statements.extend(asked(module, &b, "__eq__", &a, truth_of, span));
    statements.push(ret(
        call("zb_any_same", vec![a.clone(), b.clone()], Ty::Bool, span),
        span,
    ));
    let pair = || vec![param("a", Ty::Object, span), param("b", Ty::Object, span)];
    let eq_hook = function("zb_hook_instance_eq", pair(), Ty::Bool, statements, span);
    // !=: `__ne__` likewise, else the opposite of ==.
    let ne_hook = module.any_has("__ne__").then(|| {
        let mut statements = asked(module, &a, "__ne__", &b, truth_of, span);
        statements.extend(asked(module, &b, "__ne__", &a, truth_of, span));
        let equal = call("zb_any_eq", vec![a.clone(), b.clone()], Ty::Bool, span);
        statements.push(ret(opposite(equal, span), span));
        function(lower::NE_HOOK, pair(), Ty::Bool, statements, span)
    });
    // Two instances by address, as elements of a container.
    let addr_eq_hook = addr_eq_hook(module, span);
    // An ordering: the left operand's method, then the right one's
    // reflected, else a TypeError.
    let order_hook = |code: i64, name: &str, own: &str, reflected: &str| {
        let mut statements = asked(module, &a, own, &b, truth_of, span);
        statements.extend(asked(module, &b, reflected, &a, truth_of, span));
        statements.push(stmt(
            call(
                "zb_order_error",
                vec![int_lit(code, span), a.clone(), b.clone()],
                Ty::None,
                span,
            ),
            span,
        ));
        statements.push(ret(
            node(
                TypedExpression::Literal(TypedLiteral::Bool(false)),
                Ty::Bool,
                span,
            ),
            span,
        ));
        function(name, pair(), Ty::Bool, statements, span)
    };
    let lt_hook = order_hook(0, "zb_hook_instance_lt", "__lt__", "__gt__");
    let le_hook = order_hook(1, "zb_hook_instance_le", "__le__", "__ge__");
    let gt_hook = order_hook(2, "zb_hook_instance_gt", "__gt__", "__lt__");
    let ge_hook = order_hook(3, "zb_hook_instance_ge", "__ge__", "__le__");
    // `item in obj`: `__contains__`, else membership by iterating.
    let mut statements = per_class(
        module,
        x.clone(),
        |c| {
            module
                .method_sig(c, "__contains__")
                .is_some_and(|(sig, _)| sig.params.len() == 2)
        },
        |lowerer, c, obj| {
            let (sig, _) = module.method_sig(c, "__contains__").expect("picked");
            let item = key_arg(lowerer, sig, 1, "item");
            let result = lowerer
                .invoke(c, "__contains__", obj, vec![item], span)
                .expect("picked");
            let truth = lowerer.truthy(result);
            vec![ret(truth, span)]
        },
        span,
    );
    statements.push(ret(
        call(
            "zb_any_contains_iter",
            vec![x.clone(), var(intern("item"), Ty::Object, span)],
            Ty::Bool,
            span,
        ),
        span,
    ));
    let contains_hook = function(
        "zb_hook_instance_contains",
        vec![
            param("x", Ty::Object, span),
            param("item", Ty::Object, span),
        ],
        Ty::Bool,
        statements,
        span,
    );
    // Unary `-`, `+` and `~`, the conversions and `len`: the class's dunder, by
    // code, or the TypeError of a class without it, whose name goes
    // between the two texts.
    let code = var(intern("code"), Ty::Int, span);
    let mut statements = Vec::new();
    let unary: [(&[&str], &str, &str); 9] = [
        (&["__neg__"], "bad operand type for unary -: '", "'"),
        (&["__pos__"], "bad operand type for unary +: '", "'"),
        (&["__invert__"], "bad operand type for unary ~: '", "'"),
        (
            &["__int__", "__index__"],
            "int() argument must be a string, a bytes-like object or a real number, not '",
            "'",
        ),
        (
            &["__float__", "__index__"],
            "float() argument must be a string or a real number, not '",
            "'",
        ),
        (&["__abs__"], "bad operand type for abs(): '", "'"),
        (&["__round__"], "type ", " doesn't define __round__ method"),
        (
            &["__index__"],
            "indices must be integers or slices, not ",
            "",
        ),
        (&["__len__"], "object of type '", "' has no len()"),
    ];
    for (value, (methods, before, after)) in unary.into_iter().enumerate() {
        // The first of the methods the class has that needs no argument.
        let answering = |c: usize| {
            methods.iter().copied().find(|m| {
                module
                    .method_sig(c, m)
                    .is_some_and(|(sig, _)| sig.params.len() == 1)
            })
        };
        let mut arms = per_class(
            module,
            x.clone(),
            |c| answering(c).is_some(),
            |lowerer, c, obj| {
                let method = answering(c).expect("picked");
                let result = lowerer
                    .invoke(c, method, obj, vec![], span)
                    .expect("picked");
                let boxed = lowerer.coerce(result, Ty::Object);
                vec![ret(boxed, span)]
            },
            span,
        );
        arms.push(raise_type_error(x.clone(), before, after, span));
        arms.push(ret(
            node(
                TypedExpression::Literal(TypedLiteral::Null),
                Ty::Object,
                span,
            ),
            span,
        ));
        statements.push(when(
            binary(
                BinaryOp::Eq,
                code.clone(),
                int_lit(value as i64, span),
                Ty::Bool,
                span,
            ),
            arms,
            span,
        ));
    }
    statements.push(ret(
        node(
            TypedExpression::Literal(TypedLiteral::Null),
            Ty::Object,
            span,
        ),
        span,
    ));
    let unary_hook = function(
        "zb_hook_instance_unary",
        vec![param("code", Ty::Int, span), param("x", Ty::Object, span)],
        Ty::Object,
        statements,
        span,
    );
    let mut out = vec![
        str_hook,
        repr_hook,
        getitem_hook,
        setitem_hook,
        type_hook,
        eq_hook,
        truthy_hook,
        lt_hook,
        le_hook,
        gt_hook,
        ge_hook,
        addr_eq_hook,
        contains_hook,
        unary_hook,
        hash_hook(module, span),
        arith_hook(module, span),
        box_hook(module, span),
        unbox_hook(module, span),
    ];
    out.extend(ne_hook);
    out.extend(delitem_hook(module, span));
    out.extend(format_hooks(module, span));
    out.extend(in_place_hook(module, span));
    out.push(gen_items_hook(module, span));
    out.push(instance_items_hook(module, span));
    out.push(instance_iter_hook(module, span));
    out.push(iter_step_hook(module, span));
    out.extend(shaped_hooks(module, span));
    out.extend(keyed_hooks(module, span));
    out
}

/// A dict or set store the program used, as the hooks see it: the tag
/// (kind) its boxes carry, a shape of the store to lower against, and
/// whether its sets are frozen.
struct Keyed {
    kind: i64,
    ty: Ty,
}

/// Every dict and set store the lowering used, each set store once as a
/// set (when its elements are typed) and once as a frozenset.
fn keyed_stores() -> Vec<Keyed> {
    use crate::lower::tables;
    let mut out = Vec::new();
    for i in 0..crate::types::dict_stores().len() as u16 {
        let ty = crate::types::dict_store_shape(i);
        out.push(Keyed {
            kind: tables::table_tag(ty) >> 8,
            ty,
        });
    }
    for (i, stored) in crate::types::set_stores().into_iter().enumerate() {
        for frozen in [false, true] {
            if !frozen && stored == Ty::Object {
                continue;
            }
            let Some(ty) = crate::types::set_store_shape(i as u16, frozen) else {
                continue;
            };
            out.push(Keyed {
                kind: tables::table_tag(ty) >> 8,
                ty,
            });
        }
    }
    out
}

/// What the library asks of a boxed dict or set of a store the program
/// has: each hook dispatches on the box's kind to the store's functions;
/// a kind no store here has is a type error. A set's arithmetic and
/// inclusion with another set go through the library's own set.
fn keyed_hooks(module: &Module, span: Span) -> Vec<TypedFunction> {
    use crate::lower::tables::{self, table_fn};
    let stores = keyed_stores();
    let x = var(intern("x"), Ty::Object, span);
    let k = var(intern("k"), Ty::Object, span);
    let v = var(intern("v"), Ty::Object, span);
    let a = var(intern("a"), Ty::Object, span);
    let b = var(intern("b"), Ty::Object, span);
    let is = |x: &Node, kind: i64| {
        binary(
            BinaryOp::Eq,
            call("zb_any_kind", vec![x.clone()], Ty::Int, span),
            int_lit(kind, span),
            Ty::Bool,
            span,
        )
    };
    let raw = |lowerer: &mut Lowerer<'_>, x: &Node, ty: Ty| lowerer.raw_table(x.clone(), ty, span);
    let unknown = |ret_ty: Ty| {
        let mut out = vec![stmt(
            call(
                "zb_fatal",
                vec![
                    str_lit("TypeError", span),
                    str_lit("a dict or set of an unknown kind", span),
                ],
                Ty::None,
                span,
            ),
            span,
        )];
        out.push(match ret_ty {
            Ty::None => ret_void(span),
            Ty::Object => ret(
                node(
                    TypedExpression::Literal(TypedLiteral::Null),
                    Ty::Object,
                    span,
                ),
                span,
            ),
            Ty::Bool => ret(
                node(
                    TypedExpression::Literal(TypedLiteral::Bool(false)),
                    Ty::Bool,
                    span,
                ),
                span,
            ),
            _ => ret(int_lit(0, span), span),
        });
        out
    };
    let mut lowerer = scratch(module);
    let (mut getitem, mut setitem, mut delitem, mut contains) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let (mut len, mut eq, mut hash, mut json) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for store in &stores {
        let ty = store.ty;
        let d = raw(&mut lowerer, &x, ty);
        let key = |lowerer: &mut Lowerer<'_>, k: &Node| {
            lowerer.table_in(
                Val {
                    node: k.clone(),
                    ty: Ty::Object,
                },
                tables::key_stored(ty),
            )
        };
        if tables::key_stored(ty) == Ty::Object {
            contains.push(when(
                is(&x, store.kind),
                vec![ret(
                    call(
                        &table_fn("contains", ty),
                        vec![d.clone(), k.clone()],
                        Ty::Bool,
                        span,
                    ),
                    span,
                )],
                span,
            ));
        } else {
            contains.push(when(
                is(&x, store.kind),
                vec![ret(
                    call(
                        &table_fn("contains_any", ty),
                        vec![d.clone(), k.clone()],
                        Ty::Bool,
                        span,
                    ),
                    span,
                )],
                span,
            ));
        }
        len.push(when(
            is(&x, store.kind),
            vec![ret(
                call(&table_fn("len", ty), vec![d.clone()], Ty::Int, span),
                span,
            )],
            span,
        ));
        // Equal to another dict or set of any store: through the store's
        // own comparison with a dynamic value, the library's own set
        // through a copy of the other as one.
        for (this, other) in [(&a, &b), (&b, &a)] {
            let own = raw(&mut lowerer, this, ty);
            let test = if key_is_dynamic(ty) {
                let setlike = binary(
                    BinaryOp::Or,
                    binary(
                        BinaryOp::Eq,
                        call("zb_any_kind", vec![other.clone()], Ty::Int, span),
                        int_lit(zyntax_builtins::SET_TAG >> 8, span),
                        Ty::Bool,
                        span,
                    ),
                    call("zb_any_is_keyed_set", vec![other.clone()], Ty::Bool, span),
                    Ty::Bool,
                    span,
                );
                let custom = binary(
                    BinaryOp::Eq,
                    call("zb_any_category", vec![other.clone()], Ty::Int, span),
                    int_lit(255, span),
                    Ty::Bool,
                    span,
                );
                vec![
                    when(
                        binary(BinaryOp::And, custom, setlike, Ty::Bool, span),
                        vec![ret(
                            call(
                                "zb_set_eq",
                                vec![
                                    own.clone(),
                                    call(
                                        "zb_set_from_dyn",
                                        vec![other.clone()],
                                        crate::types::dynamic_set(false),
                                        span,
                                    ),
                                ],
                                Ty::Bool,
                                span,
                            ),
                            span,
                        )],
                        span,
                    ),
                    ret(
                        node(
                            TypedExpression::Literal(TypedLiteral::Bool(false)),
                            Ty::Bool,
                            span,
                        ),
                        span,
                    ),
                ]
            } else {
                vec![ret(
                    call(
                        &table_fn("eq_any", ty),
                        vec![own, other.clone()],
                        Ty::Bool,
                        span,
                    ),
                    span,
                )]
            };
            eq.push(when(is(this, store.kind), test, span));
        }
        match ty {
            Ty::Dict(_) => {
                let (_, sv) = tables::dict_stored(ty);
                let slot = tables::slot_ty(sv);
                let got = call(
                    &table_fn("get_any", ty),
                    vec![d.clone(), k.clone()],
                    slot,
                    span,
                );
                let boxed = lowerer.coerce(
                    Val {
                        node: got,
                        ty: slot,
                    },
                    Ty::Object,
                );
                getitem.push(when(
                    is(&x, store.kind),
                    returning(&mut lowerer, boxed, span),
                    span,
                ));
                let kk = key(&mut lowerer, &k);
                let vv = lowerer.table_in(
                    Val {
                        node: v.clone(),
                        ty: Ty::Object,
                    },
                    sv,
                );
                let mut store_it = std::mem::take(&mut lowerer.hoisted);
                store_it.push(stmt(
                    call(
                        &table_fn("set", ty),
                        vec![d.clone(), kk, vv],
                        Ty::None,
                        span,
                    ),
                    span,
                ));
                store_it.push(ret_void(span));
                setitem.push(when(is(&x, store.kind), store_it, span));
                delitem.push(when(
                    is(&x, store.kind),
                    vec![
                        stmt(
                            call(
                                &table_fn("del_any", ty),
                                vec![d.clone(), k.clone()],
                                Ty::None,
                                span,
                            ),
                            span,
                        ),
                        ret_void(span),
                    ],
                    span,
                ));
                hash.push(when(
                    is(&x, store.kind),
                    vec![ret(
                        call(&table_fn("hash", ty), vec![d.clone()], Ty::Int, span),
                        span,
                    )],
                    span,
                ));
                json.push(when(
                    is(&x, store.kind),
                    vec![
                        stmt(
                            call(
                                &table_fn("json_into", ty),
                                vec![var(intern("pieces"), Ty::List(Elem::Str), span), d.clone()],
                                Ty::None,
                                span,
                            ),
                            span,
                        ),
                        ret_void(span),
                    ],
                    span,
                ));
            }
            _ => {
                // A frozenset hashes by its values; a set is unhashable.
                let hashed = if tables::frozen(ty) {
                    vec![ret(
                        call(&table_fn("hash", ty), vec![d.clone()], Ty::Int, span),
                        span,
                    )]
                } else {
                    vec![
                        stmt(
                            call("zb_unhashable", vec![str_lit("set", span)], Ty::None, span),
                            span,
                        ),
                        ret(int_lit(0, span), span),
                    ]
                };
                hash.push(when(is(&x, store.kind), hashed, span));
            }
        }
    }
    let mut out = Vec::new();
    let with_unknown = |mut arms: Vec<TypedNode<TypedStatement>>, ret_ty: Ty| {
        arms.extend(unknown(ret_ty));
        arms
    };
    out.push(function(
        "zb_hook_shaped_getitem",
        vec![param("x", Ty::Object, span), param("k", Ty::Object, span)],
        Ty::Object,
        with_unknown(getitem, Ty::Object),
        span,
    ));
    out.push(function(
        "zb_hook_shaped_setitem",
        vec![
            param("x", Ty::Object, span),
            param("k", Ty::Object, span),
            param("v", Ty::Object, span),
        ],
        Ty::None,
        with_unknown(setitem, Ty::None),
        span,
    ));
    out.push(function(
        "zb_hook_shaped_delitem",
        vec![param("x", Ty::Object, span), param("k", Ty::Object, span)],
        Ty::None,
        with_unknown(delitem, Ty::None),
        span,
    ));
    out.push(function(
        "zb_hook_shaped_contains",
        vec![param("x", Ty::Object, span), param("k", Ty::Object, span)],
        Ty::Bool,
        with_unknown(contains, Ty::Bool),
        span,
    ));
    out.push(function(
        "zb_hook_shaped_len",
        vec![param("x", Ty::Object, span)],
        Ty::Int,
        with_unknown(len, Ty::Int),
        span,
    ));
    out.push(function(
        "zb_hook_shaped_eq",
        vec![param("a", Ty::Object, span), param("b", Ty::Object, span)],
        Ty::Bool,
        with_unknown(eq, Ty::Bool),
        span,
    ));
    out.push(function(
        "zb_hook_shaped_hash",
        vec![param("x", Ty::Object, span)],
        Ty::Int,
        with_unknown(hash, Ty::Int),
        span,
    ));
    out.push(function(
        "zb_hook_shaped_json",
        vec![
            param("pieces", Ty::List(Elem::Str), span),
            param("x", Ty::Object, span),
        ],
        Ty::None,
        with_unknown(json, Ty::None),
        span,
    ));
    // Without a set store no box reaches them; the library's set stays
    // out of a program that makes none.
    if crate::types::set_stores().is_empty() {
        out.extend(set_operation_stubs(span));
    } else {
        out.extend(set_operation_hooks(module, span));
    }
    out
}

/// The set operation hooks of a program with no set store: no box of
/// one exists, so each reports the kind unknown.
fn set_operation_stubs(span: Span) -> Vec<TypedFunction> {
    let unknown = |ret_ty: Ty| {
        vec![
            stmt(
                call(
                    "zb_fatal",
                    vec![
                        str_lit("TypeError", span),
                        str_lit("a dict or set of an unknown kind", span),
                    ],
                    Ty::None,
                    span,
                ),
                span,
            ),
            ret(
                match ret_ty {
                    Ty::Bool => node(
                        TypedExpression::Literal(TypedLiteral::Bool(false)),
                        Ty::Bool,
                        span,
                    ),
                    _ => node(
                        TypedExpression::Literal(TypedLiteral::Null),
                        Ty::Object,
                        span,
                    ),
                },
                span,
            ),
        ]
    };
    vec![
        function(
            "zb_hook_shaped_set_arith",
            vec![
                param("code", Ty::Int, span),
                param("a", Ty::Object, span),
                param("b", Ty::Object, span),
            ],
            Ty::Object,
            unknown(Ty::Object),
            span,
        ),
        function(
            "zb_hook_shaped_set_le",
            vec![
                param("a", Ty::Object, span),
                param("b", Ty::Object, span),
                param("strict", Ty::Bool, span),
            ],
            Ty::Bool,
            unknown(Ty::Bool),
            span,
        ),
    ]
}

/// Whether a set type's store holds dynamic values: the library's own
/// set, whose functions take no dynamic probe of their own.
fn key_is_dynamic(ty: Ty) -> bool {
    matches!(ty, Ty::Set(_)) && crate::lower::tables::set_stored(ty) == Ty::Object
}

/// A set's arithmetic (by the operator's code: 1 `-`, 7 `&`, 8 `|`, 9
/// `^`) and inclusion with another set, where one of them is of a store
/// the program has: both as copies in the library's own set, the result
/// a frozenset when the left one is.
fn set_operation_hooks(module: &Module, span: Span) -> Vec<TypedFunction> {
    use crate::lower::tables::{self, set_fn};
    let a = var(intern("a"), Ty::Object, span);
    let b = var(intern("b"), Ty::Object, span);
    let code = var(intern("code"), Ty::Int, span);
    let strict = var(intern("strict"), Ty::Bool, span);
    let library = crate::types::dynamic_set(false);
    let copy = |x: &Node| call("zb_set_from_dyn", vec![x.clone()], library, span);
    let kind_of = |x: &Node| call("zb_any_kind", vec![x.clone()], Ty::Int, span);
    let either = |x: &Node, kinds: (i64, i64)| {
        binary(
            BinaryOp::Or,
            binary(
                BinaryOp::Eq,
                kind_of(x),
                int_lit(kinds.0, span),
                Ty::Bool,
                span,
            ),
            binary(
                BinaryOp::Eq,
                kind_of(x),
                int_lit(kinds.1, span),
                Ty::Bool,
                span,
            ),
            Ty::Bool,
            span,
        )
    };
    // Two sets of one store, frozen or not, through the store's own
    // functions: the result a frozenset when the left one is.
    let mut lowerer = scratch(module);
    let mut same_arith = Vec::new();
    let mut same_le = Vec::new();
    for i in 0..crate::types::set_stores().len() as u16 {
        let (Some(set), Some(frozen)) = (
            crate::types::set_store_shape(i, false).or(crate::types::set_store_shape(i, true)),
            crate::types::set_store_shape(i, true).or(crate::types::set_store_shape(i, false)),
        ) else {
            continue;
        };
        // A store seen only one way has boxes only of that kind.
        let kinds = (
            tables::table_tag_as(set, false) >> 8,
            tables::table_tag_as(frozen, true) >> 8,
        );
        let both = binary(
            BinaryOp::And,
            either(&a, kinds),
            either(&b, kinds),
            Ty::Bool,
            span,
        );
        let ra = lowerer.raw_table(a.clone(), set, span);
        let rb = lowerer.raw_table(b.clone(), set, span);
        let len = |x: &Node| call(&set_fn("len", set), vec![x.clone()], Ty::Int, span);
        same_le.push(when(
            both.clone(),
            vec![
                when(
                    binary(
                        BinaryOp::And,
                        strict.clone(),
                        binary(BinaryOp::Ge, len(&ra), len(&rb), Ty::Bool, span),
                        Ty::Bool,
                        span,
                    ),
                    vec![ret(
                        node(
                            TypedExpression::Literal(TypedLiteral::Bool(false)),
                            Ty::Bool,
                            span,
                        ),
                        span,
                    )],
                    span,
                ),
                ret(
                    call(
                        &set_fn("issubset", set),
                        vec![ra.clone(), rb.clone()],
                        Ty::Bool,
                        span,
                    ),
                    span,
                ),
            ],
            span,
        ));
        let mut arms = Vec::new();
        for (c, op) in [(1, "sub"), (7, "and"), (8, "or"), (9, "xor")] {
            let result = Val {
                node: call(&set_fn(op, set), vec![ra.clone(), rb.clone()], set, span),
                ty: set,
            };
            let boxed = call(
                &set_fn("box", set),
                vec![result.node.clone()],
                Ty::Object,
                span,
            );
            let boxed_frozen = call(
                &set_fn("box_raw", set),
                vec![
                    result.node,
                    lower::int32_lit(kinds.1 as i32 * 256 + 255, span),
                ],
                Ty::Object,
                span,
            );
            arms.push(when(
                binary(BinaryOp::Eq, code.clone(), int_lit(c, span), Ty::Bool, span),
                vec![
                    when(
                        binary(
                            BinaryOp::Eq,
                            kind_of(&a),
                            int_lit(kinds.1, span),
                            Ty::Bool,
                            span,
                        ),
                        vec![ret(boxed_frozen, span)],
                        span,
                    ),
                    ret(boxed, span),
                ],
                span,
            ));
        }
        same_arith.push(when(both, arms, span));
    }
    let mut arith = same_arith;
    arith.extend([
        let_("la", library, copy(&a), span),
        let_("lb", library, copy(&b), span),
    ]);
    let la = var(intern("la"), library, span);
    let lb = var(intern("lb"), library, span);
    let frozen_tag = crate::lower::tables::table_tag(crate::types::dynamic_set(true));
    let left_frozen = call(
        "zb_any_is_keyed_frozen_set",
        vec![a.clone()],
        Ty::Bool,
        span,
    );
    for (c, op) in [(1, "sub"), (7, "and"), (8, "or"), (9, "xor")] {
        let result = call(
            &format!("zb_set_{op}"),
            vec![la.clone(), lb.clone()],
            library,
            span,
        );
        arith.push(when(
            binary(BinaryOp::Eq, code.clone(), int_lit(c, span), Ty::Bool, span),
            vec![
                let_("r", library, result, span),
                when(
                    left_frozen.clone(),
                    vec![ret(
                        call(
                            "zb_set_box_raw",
                            vec![
                                var(intern("r"), library, span),
                                crate::lower::int32_lit(frozen_tag as i32, span),
                            ],
                            Ty::Object,
                            span,
                        ),
                        span,
                    )],
                    span,
                ),
                ret(
                    call(
                        "zb_set_box",
                        vec![var(intern("r"), library, span)],
                        Ty::Object,
                        span,
                    ),
                    span,
                ),
            ],
            span,
        ));
    }
    arith.push(ret(
        call(
            "zb_any_arith_refused",
            vec![code.clone(), a.clone(), b.clone()],
            Ty::Object,
            span,
        ),
        span,
    ));
    let len = |x: &Node| call("zb_set_len", vec![x.clone()], Ty::Int, span);
    let mut le = same_le;
    le.extend(vec![
        let_("la", library, copy(&a), span),
        let_("lb", library, copy(&b), span),
        when(
            binary(
                BinaryOp::And,
                strict,
                binary(BinaryOp::Ge, len(&la), len(&lb), Ty::Bool, span),
                Ty::Bool,
                span,
            ),
            vec![ret(
                node(
                    TypedExpression::Literal(TypedLiteral::Bool(false)),
                    Ty::Bool,
                    span,
                ),
                span,
            )],
            span,
        ),
        ret(
            call(
                "zb_set_issubset",
                vec![la.clone(), lb.clone()],
                Ty::Bool,
                span,
            ),
            span,
        ),
    ]);
    vec![
        function(
            "zb_hook_shaped_set_arith",
            vec![
                param("code", Ty::Int, span),
                param("a", Ty::Object, span),
                param("b", Ty::Object, span),
            ],
            Ty::Object,
            arith,
            span,
        ),
        function(
            "zb_hook_shaped_set_le",
            vec![
                param("a", Ty::Object, span),
                param("b", Ty::Object, span),
                param("strict", Ty::Bool, span),
            ],
            Ty::Bool,
            le,
            span,
        ),
    ]
}

/// The test that a value is a generator of one type, the generator, and
/// the type.
type GeneratorCase = (Node, Node, u16);

/// The boxed generator `x` opened: the statements binding what it is,
/// and for each generator type the test that it is one, with the
/// generator and the type.
fn opened_generator(
    lowerer: &mut Lowerer<'_>,
    span: Span,
) -> (Vec<TypedNode<TypedStatement>>, Vec<GeneratorCase>) {
    let objects = Ty::List(Elem::Object);
    let record = call(
        "zb_gen_unbox",
        vec![var(intern("x"), Ty::Object, span)],
        objects,
        span,
    );
    let mut statements = vec![let_("rec", objects, record, span)];
    let rec = var(intern("rec"), objects, span);
    let at = |i: i64| {
        call(
            "zb_list_get_unchecked_any",
            vec![rec.clone(), int_lit(i, span)],
            Ty::Object,
            span,
        )
    };
    let kind = lowerer.coerce(
        Val {
            node: at(1),
            ty: Ty::Object,
        },
        Ty::Int,
    );
    statements.append(&mut lowerer.hoisted);
    statements.push(let_("k", Ty::Int, kind, span));
    let types = (0..=crate::types::gen_type_count())
        .map(|k| {
            let test = binary(
                BinaryOp::Eq,
                var(intern("k"), Ty::Int, span),
                int_lit(i64::from(k), span),
                Ty::Bool,
                span,
            );
            (test, cast(at(0), Ty::Gen(k), span), k)
        })
        .collect();
    (statements, types)
}

/// `zb_hook_gen_items(x)`: the values of a boxed generator, run to
/// exhaustion, by the generator type its record names.
fn gen_items_hook(module: &Module, span: Span) -> TypedFunction {
    let mut lowerer = scratch(module);
    let objects = Ty::List(Elem::Object);
    let (mut statements, types) = opened_generator(&mut lowerer, span);
    for (test, held, k) in types {
        let items = lowerer.generator_to_list(held, k, span);
        let mut then = std::mem::take(&mut lowerer.hoisted);
        then.push(ret(items, span));
        statements.push(when(test, then, span));
    }
    let none = lowerer.list_of(Vec::new(), Elem::Object, span);
    statements.push(ret(none, span));
    function(
        "zb_hook_gen_items",
        vec![param("x", Ty::Object, span)],
        objects,
        statements,
        span,
    )
}

/// What `__next__` of `obj`, an instance of class `c`, gives: the
/// statements that ask for it, and the item boxed. They run `ended` once
/// there are no more, and leave with `placeholder` when it raised, the
/// end included where `ended` is empty.
fn next_item(
    lowerer: &mut Lowerer<'_>,
    c: usize,
    obj: Node,
    ended: Vec<TypedNode<TypedStatement>>,
    placeholder: Node,
    span: Span,
) -> (Vec<TypedNode<TypedStatement>>, Node) {
    let item = lowerer
        .invoke(c, "__next__", obj, Vec::new(), span)
        .expect("picked");
    let mut then = std::mem::take(&mut lowerer.hoisted);
    let item = if item.ty == Ty::None {
        then.push(stmt(item.node, span));
        none(span)
    } else {
        lowerer.hold(item, &mut then, span)
    };
    let mut raised = if ended.is_empty() {
        Vec::new()
    } else {
        lowerer.take_exhausted(ended, span)
    };
    raised.push(ret(placeholder, span));
    then.push(when(
        call("zb_hook_pending", Vec::new(), Ty::Bool, span),
        raised,
        span,
    ));
    let boxed = lowerer.coerce(item, Ty::Object);
    then.append(&mut lowerer.hoisted);
    (then, boxed)
}

/// `next(x)` of a dynamic value: a generator's next value, the next line
/// of a file, or what the `__next__` of an instance's class gives. With a
/// `default`, that is the value once there are no more.
fn dynamic_next(module: &Module, default: bool, span: Span) -> TypedFunction {
    let x = var(intern("x"), Ty::Object, span);
    let or = default.then(|| var(intern("a0"), Ty::Object, span));
    let kind = |tag: i64| {
        binary(
            BinaryOp::Eq,
            call("zb_any_kind", vec![x.clone()], Ty::Int, span),
            int_lit(tag >> 8, span),
            Ty::Bool,
            span,
        )
    };
    let mut lowerer = scratch(module);
    lowerer.sig.ret = Ty::Object;
    let (mut pulls, types) = opened_generator(&mut lowerer, span);
    for (test, held, k) in types {
        let item = lowerer.next_of(held, k, or.clone(), span);
        let mut then = std::mem::take(&mut lowerer.hoisted);
        then.push(ret(item.node, span));
        pulls.push(when(test, then, span));
    }
    let mut statements = vec![when(kind(zyntax_builtins::GEN_TAG), pulls, span)];
    let line = Val {
        node: call(
            "zb_file_readline",
            vec![call(
                "zb_file_unbox",
                vec![x.clone()],
                Ty::File(crate::types::Mode::Text),
                span,
            )],
            Ty::Str,
            span,
        ),
        ty: Ty::Str,
    };
    let mut read = vec![let_("line", Ty::Str, line.node, span)];
    let line = Val {
        node: var(intern("line"), Ty::Str, span),
        ty: Ty::Str,
    };
    let ended = binary(
        BinaryOp::Eq,
        call("zb_str_len", vec![line.node.clone()], Ty::Int, span),
        int_lit(0, span),
        Ty::Bool,
        span,
    );
    let end = match &or {
        Some(or) => vec![ret(or.clone(), span)],
        None => {
            let mut raise = Vec::new();
            lowerer.raise_named("StopIteration", str_lit("", span), span, &mut raise);
            raise
        }
    };
    read.push(when(ended, end, span));
    let boxed = lowerer.coerce(line, Ty::Object);
    read.push(ret(boxed, span));
    statements.push(when(kind(zyntax_builtins::FILE_TAG), read, span));
    statements.extend(per_class(
        module,
        x.clone(),
        |c| {
            module
                .method_sig(c, "__next__")
                .is_some_and(|(sig, _)| sig.params.len() == 1)
        },
        |lowerer, c, obj| {
            let ended = or.iter().map(|or| ret(or.clone(), span)).collect();
            let (mut then, item) = next_item(lowerer, c, obj, ended, none(span).node, span);
            then.push(ret(item, span));
            then
        },
        span,
    ));
    statements.push(type_error_stmt(
        x.clone(),
        " object is not an iterator",
        span,
    ));
    statements.push(ret(x, span));
    let mut params = vec![param("x", Ty::Object, span)];
    if default {
        params.push(param("a0", Ty::Object, span));
    }
    function(
        &callm_name("__next__", usize::from(default)),
        params,
        Ty::Object,
        statements,
        span,
    )
}

/// The arms of the classes that iterate by position, having items and
/// neither `__iter__` nor `__next__`: `read` is given the generator
/// [`crate::sugar::BY_POSITION`] makes of the instance, and its type.
fn by_position(
    module: &Module,
    x: &Node,
    span: Span,
    read: impl Fn(&mut Lowerer<'_>, Node, u16) -> Node,
) -> Vec<TypedNode<TypedStatement>> {
    let Some(sig) = module.funcs.get(crate::sugar::BY_POSITION) else {
        return Vec::new();
    };
    let Ty::Gen(k) = sig.ret else {
        return Vec::new();
    };
    let bundled = |c: usize| {
        let of = module.classes[c].module.as_ref();
        of.is_some_and(|m| crate::modules::bundled(m.as_str()).is_some())
    };
    per_class(
        module,
        x.clone(),
        |c| {
            module
                .method_sig(c, "__getitem__")
                .is_some_and(|(sig, _)| sig.params.len() == 2)
                && !bundled(c)
                && ["__iter__", "__next__"]
                    .iter()
                    .all(|m| module.method_sig(c, m).is_none())
        },
        |lowerer, _, _| {
            let of = vec![x.clone()];
            let items =
                lowerer.start_generator(crate::sugar::BY_POSITION, sig, of, Vec::new(), span);
            let read = read(lowerer, items.node, k);
            let mut then = std::mem::take(&mut lowerer.hoisted);
            then.push(ret(read, span));
            then
        },
        span,
    )
}

/// `zb_hook_instance_items(x)`: the values an instance iterates as, from
/// the `__iter_all__` its class has when it defines `__iter__` or
/// `__next__`, or by position; any other instance is not iterable.
fn instance_items_hook(module: &Module, span: Span) -> TypedFunction {
    let x = var(intern("x"), Ty::Object, span);
    let objects = Ty::List(Elem::Object);
    let mut statements = per_class(
        module,
        x.clone(),
        |c| module.method_sig(c, "__iter_all__").is_some(),
        |lowerer, c, obj| {
            let Some(items) = lowerer.invoke(c, "__iter_all__", obj, Vec::new(), span) else {
                return Vec::new();
            };
            let items = lowerer.coerce(items, objects);
            vec![ret(items, span)]
        },
        span,
    );
    statements.extend(by_position(module, &x, span, |lowerer, items, k| {
        lowerer.generator_to_list(items, k, span)
    }));
    statements.push(type_error_stmt(x.clone(), " object is not iterable", span));
    let mut lowerer = scratch(module);
    let none = lowerer.list_of(Vec::new(), Elem::Object, span);
    statements.append(&mut lowerer.hoisted);
    statements.push(ret(none, span));
    function(
        "zb_hook_instance_items",
        vec![param("x", Ty::Object, span)],
        objects,
        statements,
        span,
    )
}

/// `zb_hook_instance_iter(x)`: what iterating an instance reads from: what
/// its `__iter__` returns, itself when the class has only `__next__`, or a
/// generator of its items by position.
fn instance_iter_hook(module: &Module, span: Span) -> TypedFunction {
    let x = var(intern("x"), Ty::Object, span);
    let plain = |c: usize, method: &str| {
        module
            .method_sig(c, method)
            .is_some_and(|(sig, _)| sig.params.len() == 1)
    };
    let mut statements = per_class(
        module,
        x.clone(),
        |c| plain(c, "__iter__") || plain(c, "__next__"),
        |lowerer, c, obj| {
            if !plain(c, "__iter__") {
                return vec![ret(x.clone(), span)];
            }
            let Some(iterator) = lowerer.invoke(c, "__iter__", obj, Vec::new(), span) else {
                return Vec::new();
            };
            let iterator = lowerer.coerce(iterator, Ty::Object);
            let mut out = std::mem::take(&mut lowerer.hoisted);
            // An iterator gives itself; anything else is asked in turn.
            out.push(ret(
                if plain(c, "__next__") {
                    iterator
                } else {
                    call("zb_iter_source", vec![iterator], Ty::Object, span)
                },
                span,
            ));
            out
        },
        span,
    );
    statements.extend(by_position(module, &x, span, |lowerer, node, k| {
        let ty = Ty::Gen(k);
        lowerer.coerce(Val { node, ty }, Ty::Object)
    }));
    statements.push(type_error_stmt(x.clone(), " object is not iterable", span));
    statements.push(ret(x, span));
    function(
        "zb_hook_instance_iter",
        vec![param("x", Ty::Object, span)],
        Ty::Object,
        statements,
        span,
    )
}

/// `zb_hook_iter_step(x, into)`: the next item of a boxed generator or an
/// iterator instance put in `into`, or false when there are no more or
/// reading it raised.
fn iter_step_hook(module: &Module, span: Span) -> TypedFunction {
    let objects = Ty::List(Elem::Object);
    let x = var(intern("x"), Ty::Object, span);
    let into = var(intern("into"), objects, span);
    let truth = |b: bool| {
        ret(
            node(
                TypedExpression::Literal(TypedLiteral::Bool(b)),
                Ty::Bool,
                span,
            ),
            span,
        )
    };
    let put = |item: Node| {
        stmt(
            call("zb_iter_put", vec![into.clone(), item], Ty::None, span),
            span,
        )
    };
    let mut lowerer = scratch(module);
    let (mut pulls, types) = opened_generator(&mut lowerer, span);
    for (test, held, k) in types {
        let item = intern("item");
        let boxed = lowerer.coerce(lower::gen_item(item, k, span), Ty::Object);
        let mut some = std::mem::take(&mut lowerer.hoisted);
        some.push(put(boxed));
        some.push(truth(true));
        let pull = lowerer.next_match(held, k, item, some, vec![truth(false)], span);
        pulls.push(when(test, vec![pull], span));
    }
    let is_gen = binary(
        BinaryOp::Eq,
        call("zb_any_kind", vec![x.clone()], Ty::Int, span),
        int_lit(zyntax_builtins::GEN_TAG >> 8, span),
        Ty::Bool,
        span,
    );
    let mut statements = vec![when(is_gen, pulls, span)];
    statements.extend(per_class(
        module,
        x.clone(),
        |c| {
            module
                .method_sig(c, "__next__")
                .is_some_and(|(sig, _)| sig.params.len() == 1)
        },
        |lowerer, c, obj| {
            let no = node(
                TypedExpression::Literal(TypedLiteral::Bool(false)),
                Ty::Bool,
                span,
            );
            let (mut then, item) = next_item(lowerer, c, obj, vec![truth(false)], no, span);
            then.push(put(item));
            then.push(truth(true));
            then
        },
        span,
    ));
    statements.push(type_error_stmt(x, " object is not an iterator", span));
    statements.push(truth(false));
    function(
        "zb_hook_iter_step",
        vec![param("x", Ty::Object, span), param("into", objects, span)],
        Ty::Bool,
        statements,
        span,
    )
}

/// What the library asks of a boxed list whose elements are a tuple
/// shape: its elements as dynamic values, one element, a store and an
/// append. Each dispatches on the box's kind to the list functions
/// generated for the shape; a kind no list here has is a type error.
fn shaped_hooks(module: &Module, span: Span) -> Vec<TypedFunction> {
    use crate::types::Elem;
    let x = var(intern("x"), Ty::Object, span);
    let i = var(intern("i"), Ty::Int, span);
    let v = var(intern("v"), Ty::Object, span);
    let shapes: Vec<Elem> = crate::types::elem_lists();
    let kind = call("zb_any_kind", vec![x.clone()], Ty::Int, span);
    let is_shape = |e: Elem| {
        binary(
            BinaryOp::Eq,
            kind.clone(),
            int_lit(e.list_tag() >> 8, span),
            Ty::Bool,
            span,
        )
    };
    let raw = |e: Elem| {
        call(
            &format!("zb_unbox_list_raw_{}", e.suffix()),
            vec![x.clone()],
            Ty::List(e),
            span,
        )
    };
    let unknown = || {
        stmt(
            call(
                "zb_fatal",
                vec![
                    str_lit("TypeError", span),
                    str_lit("a list of an unknown kind", span),
                ],
                Ty::None,
                span,
            ),
            span,
        )
    };
    let mut items = Vec::new();
    let mut get = Vec::new();
    let mut set = Vec::new();
    let mut append = Vec::new();
    let mut repr = Vec::new();
    let mut assign_slice = Vec::new();
    let mut getslice = Vec::new();
    // `x[a:b:c] = ys` on a list of kind `e`: the values read as `e`.
    let ys = var(intern("ys"), Ty::List(Elem::Object), span);
    let bounds: Vec<Node> = ["start", "stop", "step", "mask"]
        .iter()
        .map(|n| var(intern(n), Ty::Int, span))
        .collect();
    // The box's whole tag: its kind above the custom category.
    let tag = binary(
        BinaryOp::BitOr,
        binary(BinaryOp::Shl, kind.clone(), int_lit(8, span), Ty::Int, span),
        int_lit(255, span),
        Ty::Int,
        span,
    );
    let assign_arm = |test: Node, e: Elem, raw: Node| {
        let typed = call(
            &lower::list_fn("from_any", e),
            vec![ys.clone()],
            Ty::List(e),
            span,
        );
        let mut args = vec![typed, raw];
        args.extend(bounds.iter().cloned());
        when(
            test,
            vec![
                stmt(
                    call(&lower::list_fn("assign_slice", e), args, Ty::None, span),
                    span,
                ),
                ret_void(span),
            ],
            span,
        )
    };
    // An array's kind holds its storage kind in the low byte, above
    // `ARRAY_KIND_BASE`; every typecode stored that way shares the arms,
    // and the repr reads the typecode letter out of the kind.
    let base = zyntax_builtins::ARRAY_KIND_BASE;
    let is_array_of = |storage: zyntax_builtins::Kind| {
        binary(
            BinaryOp::And,
            binary(
                BinaryOp::Ge,
                kind.clone(),
                int_lit(base, span),
                Ty::Bool,
                span,
            ),
            binary(
                BinaryOp::Eq,
                binary(
                    BinaryOp::BitAnd,
                    kind.clone(),
                    int_lit(255, span),
                    Ty::Bool,
                    span,
                ),
                int_lit(storage.list_tag() >> 8, span),
                Ty::Bool,
                span,
            ),
            Ty::Bool,
            span,
        )
    };
    let letter = || {
        call(
            "zb_str_chr",
            vec![binary(
                BinaryOp::Shr,
                binary(
                    BinaryOp::Sub,
                    kind.clone(),
                    int_lit(base, span),
                    Ty::Int,
                    span,
                ),
                int_lit(8, span),
                Ty::Int,
                span,
            )],
            Ty::Str,
            span,
        )
    };
    for storage in crate::types::array_kinds() {
        let suffix = storage.suffix();
        let stored = storage.ty();
        let wide = storage.wide().ty();
        let list_ty = zyntax_builtins::list_of(lower::list_type_id(), stored.clone());
        let raw = || {
            TypedNode::new(
                TypedExpression::Call(TypedCall {
                    callee: Box::new(var(
                        intern(&format!("zb_unbox_list_raw_{suffix}")),
                        Ty::Unknown,
                        span,
                    )),
                    positional_args: vec![x.clone()],
                    named_args: Vec::new(),
                    type_args: Vec::new(),
                }),
                list_ty.clone(),
                span,
            )
        };
        let typed_call = |name: &str, args: Vec<Node>, ty: Type| {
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
        };
        // A storage as wide as it reads needs no cast; a cast of a
        // float to itself is not a no-op to every backend.
        let widen = |e: Node| {
            if storage.wide() == storage {
                return e;
            }
            TypedNode::new(
                TypedExpression::Cast(TypedCast {
                    expr: Box::new(e),
                    target_type: wide.clone(),
                }),
                wide.clone(),
                span,
            )
        };
        // The number a dynamic value holds, at the stored width: checked
        // by the storage's narrowing where it has one.
        let as_stored = |v: Node| {
            let read = match storage.wide() {
                zyntax_builtins::Kind::Float => call("zb_any_as_f64", vec![v], Ty::Float, span),
                _ => call("zb_any_as_i64", vec![v], Ty::Int, span),
            };
            if storage.wide() == storage {
                return read;
            }
            typed_call(
                &format!("zb_list_narrow_{suffix}"),
                vec![read],
                stored.clone(),
            )
        };
        let boxed = |e: Node| match storage.wide() {
            zyntax_builtins::Kind::Float => call("zb_box_f64", vec![widen(e)], Ty::Object, span),
            _ => call("zb_box_i64", vec![widen(e)], Ty::Object, span),
        };
        items.push(when(
            is_array_of(storage),
            vec![ret(
                call(
                    &format!("zb_list_to_any_{suffix}"),
                    vec![raw()],
                    Ty::List(Elem::Object),
                    span,
                ),
                span,
            )],
            span,
        ));
        get.push(when(
            is_array_of(storage),
            vec![ret(
                boxed(typed_call(
                    &format!("zb_list_get_{suffix}"),
                    vec![raw(), i.clone()],
                    stored.clone(),
                )),
                span,
            )],
            span,
        ));
        // A slice is an array of the same typecode: the storage's slice,
        // boxed under the tag the source carries.
        let mut slice_args = vec![raw()];
        slice_args.extend(bounds.iter().cloned());
        getslice.push(when(
            is_array_of(storage),
            vec![ret(
                call(
                    &format!("zb_list_box_tagged_{suffix}"),
                    vec![
                        typed_call(
                            &format!("zb_list_slice_{suffix}"),
                            slice_args,
                            list_ty.clone(),
                        ),
                        tag.clone(),
                    ],
                    Ty::Object,
                    span,
                ),
                span,
            )],
            span,
        ));
        set.push(when(
            is_array_of(storage),
            vec![
                stmt(
                    call(
                        &format!("zb_list_set_{suffix}"),
                        vec![raw(), i.clone(), as_stored(v.clone())],
                        Ty::None,
                        span,
                    ),
                    span,
                ),
                ret_void(span),
            ],
            span,
        ));
        if let Some(code) = crate::types::Code::ALL
            .iter()
            .copied()
            .find(|c| c.storage() == storage)
        {
            assign_slice.push(assign_arm(is_array_of(storage), Elem::Array(code), raw()));
        }
        append.push(when(
            is_array_of(storage),
            vec![
                stmt(
                    method_call(raw(), "push", vec![as_stored(v.clone())], Ty::None, span),
                    span,
                ),
                ret_void(span),
            ],
            span,
        ));
        let empty = binary(
            BinaryOp::Eq,
            method_call(raw(), "len", vec![], Ty::Int, span),
            int_lit(0, span),
            Ty::Bool,
            span,
        );
        let prefix = |open: &str| {
            binary(
                BinaryOp::Add,
                binary(
                    BinaryOp::Add,
                    str_lit("array('", span),
                    letter(),
                    Ty::Str,
                    span,
                ),
                str_lit(open, span),
                Ty::Str,
                span,
            )
        };
        repr.push(when(
            is_array_of(storage),
            vec![
                when(empty, vec![ret(prefix("')"), span)], span),
                ret(
                    call(
                        &format!("zb_list_items_{suffix}"),
                        vec![raw(), prefix("', ["), str_lit("])", span)],
                        Ty::Str,
                        span,
                    ),
                    span,
                ),
            ],
            span,
        ));
    }
    for &e in &shapes {
        repr.push(when(
            is_shape(e),
            vec![ret(
                call(
                    &format!("zb_list_repr_{}", e.suffix()),
                    vec![raw(e)],
                    Ty::Str,
                    span,
                ),
                span,
            )],
            span,
        ));
        items.push(when(
            is_shape(e),
            vec![ret(
                call(
                    &format!("zb_list_to_any_{}", e.suffix()),
                    vec![raw(e)],
                    Ty::List(Elem::Object),
                    span,
                ),
                span,
            )],
            span,
        ));
        let element = lower::element_get(e, raw(e), i.clone(), span);
        get.push(when(
            is_shape(e),
            vec![ret(lower::box_element(e, element, span), span)],
            span,
        ));
        let read = lower::read_element(e, v.clone(), span);
        set.push(when(
            is_shape(e),
            vec![
                stmt(
                    call(
                        &format!("zb_list_set_{}", e.suffix()),
                        vec![raw(e), i.clone(), read.clone()],
                        Ty::None,
                        span,
                    ),
                    span,
                ),
                ret_void(span),
            ],
            span,
        ));
        assign_slice.push(assign_arm(is_shape(e), e, raw(e)));
        let mut slice_args = vec![raw(e)];
        slice_args.extend(bounds.iter().cloned());
        // A shaped list's slice is a List<Any>, like the list it came
        // from as the dynamic code sees it: a later write may be any kind.
        getslice.push(when(
            is_shape(e),
            vec![ret(
                call(
                    &lower::list_fn("box", Elem::Object),
                    vec![call(
                        &format!("zb_list_to_any_{}", e.suffix()),
                        vec![call(
                            &lower::list_fn("slice", e),
                            slice_args,
                            Ty::List(e),
                            span,
                        )],
                        Ty::List(Elem::Object),
                        span,
                    )],
                    Ty::Object,
                    span,
                ),
                span,
            )],
            span,
        ));
        append.push(when(
            is_shape(e),
            vec![
                stmt(
                    method_call(raw(e), "push", vec![read], Ty::None, span),
                    span,
                ),
                ret_void(span),
            ],
            span,
        ));
    }
    // A dict or set of a store the program has prints as the store
    // prints it, and iterates as its keys or values.
    let mut lowerer = scratch(module);
    for store in keyed_stores() {
        let is_store = binary(
            BinaryOp::Eq,
            kind.clone(),
            int_lit(store.kind, span),
            Ty::Bool,
            span,
        );
        let d = Val {
            node: lowerer.raw_table(x.clone(), store.ty, span),
            ty: store.ty,
        };
        let text = lowerer.table_repr(d.clone(), span);
        repr.push(when(is_store.clone(), vec![ret(text, span)], span));
        // The keys or values boxed in one pass; the library's own set
        // lists its boxes.
        let listed = if crate::lower::tables::key_stored(store.ty) == Ty::Object {
            let listed = lowerer.table_items(d, span);
            lowerer.coerce(listed, Ty::List(Elem::Object))
        } else {
            let op = match store.ty {
                Ty::Dict(_) => "keys_any",
                _ => "items_any",
            };
            call(
                &crate::lower::tables::table_fn(op, store.ty),
                vec![d.node],
                Ty::List(Elem::Object),
                span,
            )
        };
        items.push(when(is_store, vec![ret(listed, span)], span));
    }
    items.push(unknown());
    items.push(ret(
        node(
            TypedExpression::Array(Vec::new()),
            Ty::List(Elem::Object),
            span,
        ),
        span,
    ));
    get.push(unknown());
    get.push(ret(
        node(
            TypedExpression::Literal(TypedLiteral::Null),
            Ty::Object,
            span,
        ),
        span,
    ));
    set.push(unknown());
    set.push(ret_void(span));
    append.push(unknown());
    append.push(ret_void(span));
    repr.push(unknown());
    repr.push(ret(str_lit("", span), span));
    assign_slice.push(unknown());
    assign_slice.push(ret_void(span));
    getslice.push(unknown());
    getslice.push(ret(
        node(
            TypedExpression::Literal(TypedLiteral::Null),
            Ty::Object,
            span,
        ),
        span,
    ));
    let mut getslice_params = vec![param("x", Ty::Object, span)];
    getslice_params.extend(
        ["start", "stop", "step", "mask"]
            .iter()
            .map(|n| param(n, Ty::Int, span)),
    );
    vec![
        function(
            "zb_hook_shaped_getslice",
            getslice_params,
            Ty::Object,
            getslice,
            span,
        ),
        function(
            "zb_hook_shaped_assign_slice",
            vec![
                param("x", Ty::Object, span),
                param("ys", Ty::List(Elem::Object), span),
                param("start", Ty::Int, span),
                param("stop", Ty::Int, span),
                param("step", Ty::Int, span),
                param("mask", Ty::Int, span),
            ],
            Ty::None,
            assign_slice,
            span,
        ),
        function(
            "zb_hook_shaped_repr",
            vec![param("x", Ty::Object, span)],
            Ty::Str,
            repr,
            span,
        ),
        function(
            "zb_hook_shaped_items",
            vec![param("x", Ty::Object, span)],
            Ty::List(Elem::Object),
            items,
            span,
        ),
        function(
            "zb_hook_shaped_get",
            vec![param("x", Ty::Object, span), param("i", Ty::Int, span)],
            Ty::Object,
            get,
            span,
        ),
        function(
            "zb_hook_shaped_set",
            vec![
                param("x", Ty::Object, span),
                param("i", Ty::Int, span),
                param("v", Ty::Object, span),
            ],
            Ty::None,
            set,
            span,
        ),
        function(
            "zb_hook_shaped_append",
            vec![param("x", Ty::Object, span), param("v", Ty::Object, span)],
            Ty::None,
            append,
            span,
        ),
    ]
}

/// `zb_hook_instance_hash(x)`: what a dict keys an instance by. A class
/// with `__hash__` answers through it; one with `__eq__` and no
/// `__hash__` of its own, or with `__hash__ = None`, is unhashable, as in
/// Python, since equal instances would land in different places; any other
/// class hashes by identity.
fn hash_hook(module: &Module, span: Span) -> TypedFunction {
    let x = var(intern("x"), Ty::Object, span);
    let mut statements = per_class(
        module,
        x.clone(),
        |c| module.hashes(c).is_some(),
        |lowerer, c, obj| {
            if module.hashes(c) == Some(false) {
                let name = str_lit(&module.class_label(c), span);
                return vec![
                    stmt(call("zb_unhashable", vec![name], Ty::None, span), span),
                    ret(int_lit(0, span), span),
                ];
            }
            let result = lowerer
                .invoke(c, "__hash__", obj, vec![], span)
                .expect("picked");
            let value = lowerer.coerce(result, Ty::Int);
            vec![ret(value, span)]
        },
        span,
    );
    statements.push(ret(
        lower::addr_call("zb_unbox_instance_raw", vec![x], span),
        span,
    ));
    function(
        "zb_hook_instance_hash",
        vec![param("x", Ty::Object, span)],
        Ty::Int,
        statements,
        span,
    )
}

/// `zb_hook_instance_arith(code, a, b)`: `a op b` where `a` is an
/// instance, through the operator method its class defines for the
/// operation `code` names; anything else is a TypeError. The library
/// calls it from dynamic arithmetic when either side is an instance.
fn arith_hook(module: &Module, span: Span) -> TypedFunction {
    let code = var(intern("code"), Ty::Int, span);
    let a = var(intern("a"), Ty::Object, span);
    let b = var(intern("b"), Ty::Object, span);
    let mut statements = asked_by_code(module, &a, crate::types::dunder_name, &b, span);
    // Else the reflected method on the right operand's class.
    statements.extend(asked_by_code(
        module,
        &b,
        crate::types::reflected_dunder_name,
        &a,
        span,
    ));
    statements.push(ret(
        call("zb_any_arith_refused", vec![code, a, b], Ty::Object, span),
        span,
    ));
    coded(
        "zb_hook_instance_arith",
        ["a", "b"],
        Ty::Object,
        statements,
        span,
    )
}

/// `name(code, a, b)` of two dynamic values.
fn coded(
    name: &str,
    params: [&str; 2],
    ret: Ty,
    statements: Vec<TypedNode<TypedStatement>>,
    span: Span,
) -> TypedFunction {
    function(
        name,
        vec![
            param("code", Ty::Int, span),
            param(params[0], Ty::Object, span),
            param(params[1], Ty::Object, span),
        ],
        ret,
        statements,
        span,
    )
}

/// `a op= b` where `a` may be an instance with a method in place, for a
/// program that has one: that method, else `a op b`.
fn in_place_hook(module: &Module, span: Span) -> Option<TypedFunction> {
    if !crate::types::OPERATORS
        .iter()
        .any(|op| module.any_has(crate::types::in_place_dunder_name(*op)))
    {
        return None;
    }
    let code = var(intern("code"), Ty::Int, span);
    let a = var(intern("a"), Ty::Object, span);
    let b = var(intern("b"), Ty::Object, span);
    let mut statements = asked_by_code(module, &a, crate::types::in_place_dunder_name, &b, span);
    statements.push(ret(
        call("zb_any_arith_inplace", vec![code, a, b], Ty::Object, span),
        span,
    ));
    Some(coded(
        lower::IN_PLACE_HOOK,
        ["a", "b"],
        Ty::Object,
        statements,
        span,
    ))
}

/// `del x[key]` where `x` may be an instance that defines it, for a
/// program that has one.
fn delitem_hook(module: &Module, span: Span) -> Option<TypedFunction> {
    if !module.any_has("__delitem__") {
        return None;
    }
    let x = var(intern("x"), Ty::Object, span);
    let key = var(intern("key"), Ty::Object, span);
    let mut statements = per_class(
        module,
        x.clone(),
        |c| module.method_sig(c, "__delitem__").is_some(),
        |lowerer, c, obj| {
            let given = Val {
                node: var(intern("key"), Ty::Object, span),
                ty: Ty::Object,
            };
            let Some(done) = lowerer.dunder(c, "__delitem__", obj, vec![given], span) else {
                return Vec::new();
            };
            let mut out = std::mem::take(&mut lowerer.hoisted);
            out.push(stmt(done.node, span));
            out.push(TypedNode::new(
                TypedStatement::Return(None),
                Type::Unknown,
                span,
            ));
            out
        },
        span,
    );
    statements.push(stmt(
        call("zb_any_delitem", vec![x, key], Ty::None, span),
        span,
    ));
    Some(function(
        lower::DELITEM_HOOK,
        vec![param("x", Ty::Object, span), param("key", Ty::Object, span)],
        Ty::None,
        statements,
        span,
    ))
}

/// Whether the class of `x` defines `__format__`, and what it makes of
/// `x` with a spec, for a program with such a class.
fn format_hooks(module: &Module, span: Span) -> Vec<TypedFunction> {
    if !module.any_has("__format__") {
        return Vec::new();
    }
    let x = var(intern("x"), Ty::Object, span);
    let truth = |b: bool| {
        node(
            TypedExpression::Literal(TypedLiteral::Bool(b)),
            Ty::Bool,
            span,
        )
    };
    let has = |c: usize| module.method_sig(c, "__format__").is_some();
    let mut asks = per_class(
        module,
        x.clone(),
        has,
        |_, _, _| vec![ret(truth(true), span)],
        span,
    );
    asks.push(ret(truth(false), span));
    let mut formats = per_class(
        module,
        x.clone(),
        has,
        |lowerer, c, obj| {
            let spec = Val {
                node: var(intern("spec"), Ty::Str, span),
                ty: Ty::Str,
            };
            let Some(text) = lowerer.dunder(c, "__format__", obj, vec![spec], span) else {
                return Vec::new();
            };
            let text = lowerer.coerce(text, Ty::Str);
            let mut out = std::mem::take(&mut lowerer.hoisted);
            out.push(ret(text, span));
            out
        },
        span,
    );
    formats.push(ret(str_lit("", span), span));
    vec![
        function(
            lower::HAS_FORMAT_HOOK,
            vec![param("x", Ty::Object, span)],
            Ty::Bool,
            asks,
            span,
        ),
        function(
            lower::FORMAT_HOOK,
            vec![param("x", Ty::Object, span), param("spec", Ty::Str, span)],
            Ty::Str,
            formats,
            span,
        ),
    ]
}

/// `zb_hook_instance_addr_eq(p, q)`: whether two instances known by their
/// addresses are equal, for a container that holds them so. Without an
/// `__eq__` in the program no two are.
fn addr_eq_hook(module: &Module, span: Span) -> TypedFunction {
    let address = |name: &str| TypedParameter {
        name: intern(name),
        ty: lower::addr_type(),
        mutability: Mutability::Immutable,
        kind: ParameterKind::Regular,
        default_value: None,
        attributes: Vec::new(),
        ownership: ParamOwnership::Copied,
        span,
    };
    let (p, q) = (lower::code_of("p", span), lower::code_of("q", span));
    let answer = if module.any_has("__eq__") {
        let boxed = |x: Node| call("zb_hook_box_instance", vec![x], Ty::Object, span);
        call("zb_any_eq", vec![boxed(p), boxed(q)], Ty::Bool, span)
    } else {
        binary(BinaryOp::Eq, p, q, Ty::Bool, span)
    };
    function(
        "zb_hook_instance_addr_eq",
        vec![address("p"), address("q")],
        Ty::Bool,
        vec![ret(answer, span)],
        span,
    )
}

/// The truth of what a comparison method answered.
fn truth_of(lowerer: &mut Lowerer<'_>, answer: Val) -> Node {
    lowerer.truthy(answer)
}

fn opposite(n: Node, span: Span) -> Node {
    use zyntax_typed_ast::UnaryOp;
    use zyntax_typed_ast::typed_ast::TypedUnary;
    node(
        TypedExpression::Unary(TypedUnary {
            op: UnaryOp::Not,
            operand: Box::new(n),
        }),
        Ty::Bool,
        span,
    )
}

/// The statements that return `x.method(other)`, as `answer` makes it,
/// for an instance `x` whose class has the method and does not answer
/// `NotImplemented`; any other goes on past them.
fn asked(
    module: &Module,
    x: &Node,
    method: &str,
    other: &Node,
    answer: impl Fn(&mut Lowerer<'_>, Val) -> Node,
    span: Span,
) -> Vec<TypedNode<TypedStatement>> {
    per_class(
        module,
        x.clone(),
        |c| {
            module
                .method_sig(c, method)
                .is_some_and(|(sig, _)| sig.params.len() == 2)
        },
        |lowerer, c, obj| answered(lowerer, c, method, obj, other, &answer, span),
        span,
    )
}

/// [`asked`] of an instance `obj` of class `c`, which has the method.
fn answered(
    lowerer: &mut Lowerer<'_>,
    c: usize,
    method: &str,
    obj: Node,
    other: &Node,
    answer: impl Fn(&mut Lowerer<'_>, Val) -> Node,
    span: Span,
) -> Vec<TypedNode<TypedStatement>> {
    let other = Val {
        node: other.clone(),
        ty: Ty::Object,
    };
    let result = lowerer
        .dunder(c, method, obj, vec![other], span)
        .expect("the class has the method");
    let mut out = std::mem::take(&mut lowerer.hoisted);
    if result.ty != Ty::Object || !crate::protocol::declines(method) {
        let value = answer(lowerer, result);
        out.append(&mut lowerer.hoisted);
        out.push(ret(value, span));
        return out;
    }
    let given = Val {
        node: var(intern("given"), Ty::Object, span),
        ty: Ty::Object,
    };
    let declined = lowerer.not_implemented(given.node.clone(), span);
    out.push(let_("given", Ty::Object, result.node, span));
    let value = answer(lowerer, given);
    let mut then = std::mem::take(&mut lowerer.hoisted);
    then.push(ret(value, span));
    out.push(when(opposite(declined, span), then, span));
    out
}

/// [`asked`] of the method `name` gives for the operator `code` names.
fn asked_by_code(
    module: &Module,
    x: &Node,
    name: fn(ruff_python_ast::Operator) -> &'static str,
    other: &Node,
    span: Span,
) -> Vec<TypedNode<TypedStatement>> {
    const OPS: [ruff_python_ast::Operator; 13] = crate::types::OPERATORS;
    let has = |c: usize, op| {
        module
            .method_sig(c, name(op))
            .is_some_and(|(sig, _)| sig.params.len() == 2)
    };
    per_class(
        module,
        x.clone(),
        |c| OPS.iter().any(|op| has(c, *op)),
        |lowerer, c, obj| {
            let mut arms = Vec::new();
            for op in OPS.into_iter().filter(|op| has(c, *op)) {
                let boxed = |lowerer: &mut Lowerer<'_>, v: Val| lowerer.coerce(v, Ty::Object);
                let then = answered(lowerer, c, name(op), obj.clone(), other, boxed, span);
                arms.push(when(
                    binary(
                        BinaryOp::Eq,
                        var(intern("code"), Ty::Int, span),
                        int_lit(crate::types::arith_code(op), span),
                        Ty::Bool,
                        span,
                    ),
                    then,
                    span,
                ));
            }
            arms
        },
        span,
    )
}

/// `zb_hook_unbox_instance(x, tag)`: the address in a box holding an
/// instance of the class `tag` names, or of a subclass; anything else
/// is a TypeError. The library calls it for each element of a list
/// becoming a list of one class.
fn unbox_hook(module: &Module, span: Span) -> TypedFunction {
    let x = var(intern("x"), Ty::Object, span);
    let tag = var(intern("tag"), Ty::Int, span);
    let tag_param = TypedParameter {
        name: intern("tag"),
        ty: Type::Primitive(zyntax_typed_ast::PrimitiveType::I32),
        mutability: Mutability::Immutable,
        kind: ParameterKind::Regular,
        default_value: None,
        attributes: Vec::new(),
        ownership: ParamOwnership::Copied,
        span,
    };
    let mut statements = Vec::new();
    for (k, class) in module.classes.iter().enumerate() {
        let matches = binary(
            BinaryOp::Eq,
            cast(tag.clone(), Ty::Int, span),
            int_lit(zyntax_builtins::instance_tag(k) as i64, span),
            Ty::Bool,
            span,
        );
        let address = lower::addr_call(&format!("{}$unbox", class.name), vec![x.clone()], span);
        statements.push(when(matches, vec![ret(address, span)], span));
    }
    // A tag of no class: nothing to read out of the value.
    statements.push(stmt(
        call(
            "zb_fatal",
            vec![
                str_lit("TypeError", span),
                str_lit("not an address of that kind", span),
            ],
            Ty::None,
            span,
        ),
        span,
    ));
    statements.push(ret(lower::as_addr(lower::int_lit(0, span), span), span));
    let mut f = function(
        "zb_hook_unbox_instance",
        vec![param("x", Ty::Object, span), tag_param],
        Ty::Int,
        statements,
        span,
    );
    f.return_type = lower::addr_type();
    f
}

/// `zb_hook_box_instance(p)`: an instance from its address, boxed under
/// its class's tag. Every instance keeps its class index in its first
/// field, so any class's layout reads it.
fn box_hook(module: &Module, span: Span) -> TypedFunction {
    let p = lower::code_of("p", span);
    let param = TypedParameter {
        name: intern("p"),
        ty: lower::addr_type(),
        mutability: Mutability::Immutable,
        kind: ParameterKind::Regular,
        default_value: None,
        attributes: Vec::new(),
        ownership: ParamOwnership::Copied,
        span,
    };
    let tag = if module.classes.is_empty() {
        // No class exists to be an instance of.
        int_lit(255, span)
    } else {
        let index = field(cast(p.clone(), Ty::Class(0), span), "$class", Ty::Int, span);
        let shifted = binary(
            BinaryOp::Shl,
            binary(
                BinaryOp::Add,
                int_lit(zyntax_builtins::INSTANCE_KIND_BASE, span),
                index,
                Ty::Int,
                span,
            ),
            int_lit(8, span),
            Ty::Int,
            span,
        );
        binary(BinaryOp::BitOr, shifted, int_lit(255, span), Ty::Int, span)
    };
    let boxed = call(
        "zb_box_instance_raw",
        vec![p.clone(), cast_i32(tag, span)],
        Ty::Object,
        span,
    );
    // A null address is None.
    let is_null = binary(BinaryOp::Eq, p, lower::int_lit(0, span), Ty::Bool, span);
    let none = node(
        TypedExpression::Literal(TypedLiteral::Null),
        Ty::Object,
        span,
    );
    function(
        "zb_hook_box_instance",
        vec![param],
        Ty::Object,
        vec![when(is_null, vec![ret(none, span)], span), ret(boxed, span)],
        span,
    )
}

/// An int narrowed to the i32 a box tag is.
fn cast_i32(value: Node, span: Span) -> Node {
    let i32_ty = Type::Primitive(zyntax_typed_ast::PrimitiveType::I32);
    TypedNode::new(
        TypedExpression::Cast(zyntax_typed_ast::typed_ast::TypedCast {
            expr: Box::new(value),
            target_type: i32_ty.clone(),
        }),
        i32_ty,
        span,
    )
}

use zyntax_typed_ast::BinaryOp;

/// `zb_hook_raise(kind, message)`: the library's error as the exception
/// class of that name, pending.
pub(crate) fn raise_hook(module: &Module) -> TypedFunction {
    let span = Span::new(0, 0);
    let mut hook = raise_hook_body(module, span);
    // An error path: a caller keeps the call rather than copying the
    // hook's switch over every exception class into its own body.
    hook.annotations.push(TypedAnnotation {
        name: intern("cold"),
        args: Vec::new(),
        span,
    });
    // Every path stores an exception, the unknown kinds included.
    if module.class_index.contains_key("RuntimeError") {
        hook.annotations.push(TypedAnnotation {
            name: intern("sets_error_flag"),
            args: Vec::new(),
            span,
        });
    }
    hook.mark_generated();
    hook
}

fn raise_hook_body(module: &Module, span: Span) -> TypedFunction {
    let mut lowerer = scratch(module);
    let kind = var(intern("kind"), Ty::Str, span);
    let message = var(intern("message"), Ty::Str, span);
    let mut statements = Vec::new();
    let mut store = |class: &str, message: Node| -> Option<TypedNode<TypedStatement>> {
        let &k = module.class_index.get(class)?;
        if is_plain_exception(module, k) {
            return Some(raise_text(k, message, span));
        }
        let message = Val {
            node: message,
            ty: Ty::Str,
        };
        // A library KeyError left the key itself aside, and a file error's
        // message is the path; both classes take the text besides.
        let (args, text) = match class {
            "KeyError" => (
                call(
                    "zb_key_error_args",
                    vec![message.node.clone()],
                    Ty::Object,
                    span,
                ),
                call("zb_key_error_text", vec![message.node], Ty::Str, span),
            ),
            "FileNotFoundError" => (exception_args(&mut lowerer, Vec::new(), span), message.node),
            _ => (
                exception_args(&mut lowerer, vec![message], span),
                str_lit("", span),
            ),
        };
        let boxed = lowerer.new_exception(k, args, text, span);
        Some(stmt(
            binary(
                BinaryOp::Assign,
                var(intern(lower::PENDING), Ty::Object, span),
                boxed,
                Ty::None,
                span,
            ),
            span,
        ))
    };
    for name in crate::prelude::EXCEPTION_KINDS {
        let Some(set) = store(name, message.clone()) else {
            continue;
        };
        let matches = call(
            "zb_str_eq",
            vec![kind.clone(), str_lit(name, span)],
            Ty::Bool,
            span,
        );
        statements.push(when(
            matches,
            vec![
                set,
                TypedNode::new(TypedStatement::Return(None), Type::Unknown, span),
            ],
            span,
        ));
    }
    // A kind no class is named for is still an exception: a
    // RuntimeError naming it.
    let named = binary(
        BinaryOp::Add,
        binary(
            BinaryOp::Add,
            kind.clone(),
            str_lit(": ", span),
            Ty::Str,
            span,
        ),
        message.clone(),
        Ty::Str,
        span,
    );
    statements.extend(store("RuntimeError", named));
    function(
        "zb_hook_raise",
        vec![
            param("kind", Ty::Str, span),
            param("message", Ty::Str, span),
        ],
        Ty::None,
        statements,
        span,
    )
}
