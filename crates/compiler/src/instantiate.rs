//! One copy of a generic function or type per set of type arguments.
//!
//! A program that writes `id(5)` says neither that `id` is generic nor
//! what its parameter is. This pass works the arguments out from the
//! values passed, the fields of a literal and the type a result goes
//! into, and rewrites the program so nothing generic is left where the
//! rest of the compiler looks: each use names a copy with concrete types,
//! which is then checked, laid out and called like any other declaration.
//!
//! Copies are made from what the program reaches. A body is read once,
//! under the types its parameters have, and each use found in it asks for
//! a copy whose body is read in turn. A method is copied when it is
//! called, so a method that makes sense for some arguments only does not
//! stop the type being used with others.
//!
//! A parameter whose type is a trait is a type parameter too, one the
//! declaration does not name.
//!
//! A frontend that resolves types itself states a call's arguments, and
//! gives its declarations a type; both are left to
//! [`crate::monomorphize`].

mod check;
mod declared;
mod traits;
mod types;
mod walk;

pub use declared::check_declarations;

use crate::builtin_class::BuiltinRegistry;
use crate::{CompilerError, CompilerResult};
use rustc_hash::{FxHashMap, FxHashSet};
use std::collections::VecDeque;
use types::{Arg, Args, Bound, Param, Subst, named, params_of};
use zyntax_typed_ast::source::SourceFile;
use zyntax_typed_ast::typed_ast::{
    TypedDeclaration, TypedExpression, TypedImportItem, TypedNode, TypedStatement, TypedTraitImpl,
    TypedVariantFields,
};
use zyntax_typed_ast::{
    InternedString, PrimitiveType, Span, Type, TypeDefinition, TypeId, TypeKind, TypeRegistry,
    TypedProgram, VariantFields,
};

type Decl = TypedNode<TypedDeclaration>;
type Expr = TypedNode<TypedExpression>;
type Stmt = TypedNode<TypedStatement>;

/// How long the name of a copy may be. Something generic that uses itself
/// with an ever larger argument has no end, and its name grows with it.
const LONGEST_NAME: usize = 4096;

/// How many types the argument of a copy may have inside one another, which
/// stops a row whose names grow slowly.
const DEEPEST_ARGUMENT: usize = 64;

/// A function a call can name.
#[derive(Clone)]
struct Function {
    decl: usize,
    params: Vec<(InternedString, Type)>,
    result: Type,
    /// Empty for a function that is built as it is written.
    type_params: Vec<Param>,
    /// Whether the types above are free of generic types.
    settled: bool,
    /// Whether only parameters declared without a type make it generic.
    /// It is built as written too when it is used other than by a call,
    /// as a host does by its name.
    untyped: bool,
}

/// A generic type.
#[derive(Clone)]
struct Class {
    decl: usize,
    params: Vec<Param>,
}

/// A copy of a generic type.
struct Instance {
    class: TypeId,
    args: Args,
}

/// An impl block that applies to a type.
struct Use {
    block: usize,
    /// What the block's parameters and associated types are for the type.
    subst: Subst,
    /// The block holding the copied methods.
    made: Option<usize>,
    /// The one holding copies of methods with parameters of their own.
    made_generic: Option<usize>,
}

/// A body to read.
enum Work {
    Function {
        decl: usize,
        subst: Subst,
    },
    Method {
        block: usize,
        method: usize,
        subst: Subst,
        this: Type,
    },
    /// Every method a copied type has from a trait, which an operator or
    /// the library may call without naming it.
    TraitMethods {
        owner: TypeId,
        used: usize,
    },
    Handler(usize),
    Global(usize),
    Initializer(usize),
}

struct Instantiate {
    decls: Vec<Decl>,
    registry: TypeRegistry,
    file: Option<SourceFile>,
    functions: FxHashMap<InternedString, Function>,
    /// What a module's function is called here when the program has one of
    /// its name. Bodies of a module mean their own.
    set_apart: FxHashMap<InternedString, InternedString>,
    copies: FxHashMap<(InternedString, Args), InternedString>,
    classes: FxHashMap<TypeId, Class>,
    instances: FxHashMap<TypeId, Instance>,
    by_args: FxHashMap<(TypeId, Args), TypeId>,
    /// Impl blocks by the name of the type they are for.
    blocks: FxHashMap<InternedString, Vec<usize>>,
    /// Impl blocks for every type their bounds hold for.
    blankets: Vec<usize>,
    /// The function each method that is not one of a type's own became.
    extensions: FxHashMap<(usize, usize, Args), InternedString>,
    built_ins: BuiltinRegistry,
    /// The questions of which trait a type has that are being answered.
    asking: Vec<(Type, InternedString)>,
    /// The blocks of each type a method was looked up on.
    owners: FxHashMap<TypeId, Vec<Use>>,
    made_methods: FxHashSet<(TypeId, usize, InternedString)>,
    read_methods: FxHashSet<(usize, usize)>,
    traits: FxHashSet<InternedString>,
    aliases: FxHashMap<InternedString, Type>,
    /// Names of declarations that are neither functions nor globals.
    others: FxHashSet<InternedString>,
    globals: FxHashMap<InternedString, Type>,
    queue: VecDeque<Work>,
}

/// Whether a grammar's parser made this declaration, which leaves every
/// type in it to be worked out.
fn is_parsed(decl: &Decl) -> bool {
    decl.ty == Type::Never
}

/// Rewrite the uses of generic declarations in `program` to concrete
/// copies of them, and refuse what the program itself puts where it cannot
/// go.
pub fn instantiate_generics(program: &mut TypedProgram) -> CompilerResult<()> {
    if !program.declarations.iter().any(is_parsed) {
        return Ok(());
    }
    let mut pass = Instantiate::new(program);
    let done = pass.run();
    program.declarations = pass.decls;
    program.type_registry = pass.registry;
    done
}

/// Whether the compiler lays this type out itself, and makes values of it
/// that no literal in the program does.
fn is_built_in(name: InternedString) -> bool {
    matches!(name.as_str(), Some("List" | "Array" | "FiberError"))
}

/// What `Self` is in the methods of a type.
fn this(id: TypeId) -> (InternedString, Arg) {
    (InternedString::new_global("Self"), Arg::Type(named(id)))
}

/// An error, with where it is when that is known.
fn at(file: Option<&SourceFile>, span: Span, message: String) -> CompilerError {
    CompilerError::Analysis(match file {
        Some(file) if span.end > 0 => {
            let at = file.get_location(span.start);
            format!("{}:{}:{}: {message}", file.name, at.line, at.column)
        }
        _ => message,
    })
}

impl Instantiate {
    fn new(program: &mut TypedProgram) -> Self {
        let decls = std::mem::take(&mut program.declarations);
        let registry = std::mem::take(&mut program.type_registry);
        let mut pass = Self {
            decls,
            registry,
            file: program.source_files.first().cloned(),
            functions: FxHashMap::default(),
            set_apart: FxHashMap::default(),
            copies: FxHashMap::default(),
            classes: FxHashMap::default(),
            instances: FxHashMap::default(),
            by_args: FxHashMap::default(),
            blocks: FxHashMap::default(),
            blankets: Vec::new(),
            extensions: FxHashMap::default(),
            built_ins: BuiltinRegistry::with_defaults(),
            asking: Vec::new(),
            owners: FxHashMap::default(),
            made_methods: FxHashSet::default(),
            read_methods: FxHashSet::default(),
            traits: FxHashSet::default(),
            aliases: FxHashMap::default(),
            others: FxHashSet::default(),
            globals: FxHashMap::default(),
            queue: VecDeque::new(),
        };
        pass.set_modules_apart();
        pass.collect();
        pass
    }

    /// Rename each function a module brings a body for where the program has
    /// one of its name, so that each keeps its own.
    fn set_modules_apart(&mut self) {
        let written = |decl: &Decl| match &decl.node {
            TypedDeclaration::Function(f)
                if is_parsed(decl) && f.body.is_some() && !f.is_external =>
            {
                Some((f.name, f.module))
            }
            _ => None,
        };
        let own: FxHashSet<InternedString> = self
            .decls
            .iter()
            .filter_map(written)
            .filter(|(_, module)| module.is_none())
            .map(|(name, _)| name)
            .collect();
        for decl in &mut self.decls {
            let Some((name, Some(module))) = written(decl) else {
                continue;
            };
            if !own.contains(&name) {
                continue;
            }
            if let TypedDeclaration::Function(f) = &mut decl.node {
                f.name = InternedString::new_global(&format!(
                    "{}@{}",
                    name.as_str().unwrap_or_default(),
                    module.as_str().unwrap_or_default()
                ));
                self.set_apart.insert(name, f.name);
            }
        }
    }

    fn collect(&mut self) {
        for decl in &self.decls {
            let others = &mut self.others;
            match &decl.node {
                TypedDeclaration::Enum(e) => {
                    others.extend(e.variants.iter().map(|variant| variant.name));
                }
                TypedDeclaration::Effect(e) => {
                    others.insert(e.name);
                    others.extend(e.operations.iter().map(|op| op.name));
                }
                TypedDeclaration::EffectHandler(h) => {
                    others.insert(h.name);
                }
                TypedDeclaration::Interface(i) => {
                    others.insert(i.name);
                }
                TypedDeclaration::TypeAlias(a) => {
                    others.insert(a.name);
                    if a.type_params.is_empty() && is_parsed(decl) {
                        self.aliases.insert(a.name, a.target.clone());
                    }
                }
                TypedDeclaration::Module(m) => {
                    others.insert(m.name);
                }
                TypedDeclaration::Import(i) => {
                    others.extend(i.module_path.iter().copied());
                    others.extend(i.items.iter().filter_map(|item| match item {
                        TypedImportItem::Named { name, alias } => Some(alias.unwrap_or(*name)),
                        TypedImportItem::Default(name) => Some(*name),
                        TypedImportItem::Glob => None,
                    }));
                }
                TypedDeclaration::Function(_)
                | TypedDeclaration::Variable(_)
                | TypedDeclaration::Class(_)
                | TypedDeclaration::Impl(_)
                | TypedDeclaration::Extern(_)
                | TypedDeclaration::Initializer(_) => {}
            }
        }
        for decl in &self.decls {
            if let TypedDeclaration::Interface(t) = &decl.node
                && is_parsed(decl)
            {
                self.traits.insert(t.name);
            }
        }
        for index in 0..self.decls.len() {
            let decl = &self.decls[index];
            let parsed = is_parsed(decl);
            match &decl.node {
                TypedDeclaration::Function(f) => {
                    let has_body = f.body.is_some() && !f.is_external;
                    // A body keeps its name over an extern declaration of it,
                    // as it does when the names are given to functions.
                    // So does one of the program's own over a module's.
                    let keeps = self.functions.get(&f.name).is_some_and(|known| {
                        matches!(&self.decls[known.decl].node,
                            TypedDeclaration::Function(k) if k.body.is_some()
                                && (!has_body || (k.module.is_none() && f.module.is_some())))
                    });
                    if keeps {
                        continue;
                    }
                    let mut type_params = Vec::new();
                    let mut untyped = false;
                    let mut params: Vec<_> =
                        f.params.iter().map(|p| (p.name, p.ty.clone())).collect();
                    if parsed && has_body {
                        type_params = params_of(&f.type_params);
                        let open = f.module.is_none() && !f.is_fiber && f.annotations.is_empty();
                        untyped = open && type_params.is_empty();
                        for (at, (name, ty)) in params.iter_mut().enumerate() {
                            let of = self.trait_named(ty);
                            untyped &= of.is_none();
                            let named = of.or((open && *ty == Type::Any).then_some(*name));
                            if let Some(name) = named {
                                let own = InternedString::new_global(&format!(
                                    "{}#{at}",
                                    name.as_str().unwrap_or_default()
                                ));
                                *ty = Type::Unresolved(own);
                                let bound = of.map(|of| Bound::Trait {
                                    of,
                                    items: Vec::new(),
                                });
                                type_params.push(Param {
                                    bounds: bound.into_iter().collect(),
                                    ..Param::open(own)
                                });
                            }
                        }
                    }
                    // A return type the body does not settle is one a use
                    // cannot read here either.
                    params.iter_mut().for_each(|(_, ty)| self.unaliased(ty));
                    let result = match crate::return_infer::effective_return_type(f) {
                        Type::Dynamic if crate::return_infer::is_unstated(&f.return_type) => {
                            Type::Unknown
                        }
                        ty => ty,
                    };
                    let known = Function {
                        decl: index,
                        params,
                        result,
                        type_params,
                        settled: !parsed,
                        untyped,
                    };
                    self.functions.insert(f.name, known);
                }
                TypedDeclaration::Class(c)
                    if parsed && !c.type_params.is_empty() && !is_built_in(c.name) =>
                {
                    if let Some(def) = self.registry.get_type_by_name(c.name) {
                        let params = params_of(&c.type_params);
                        self.classes.insert(
                            def.id,
                            Class {
                                decl: index,
                                params,
                            },
                        );
                    }
                }
                TypedDeclaration::Impl(block) => {
                    let target = self.bare_name(&block.for_type);
                    if block.type_params.iter().any(|p| Some(p.name) == target) {
                        self.blankets.push(index);
                    } else if let Some(name) = self.target_name(&block.for_type) {
                        self.blocks.entry(name).or_default().push(index);
                    }
                }
                TypedDeclaration::Variable(v) => {
                    self.globals.insert(v.name, v.ty.clone());
                }
                _ => {}
            }
        }
    }

    /// Whether `name` is something other than a variable or a function. The
    /// absent value is one in any program.
    fn is_declared(&self, name: InternedString) -> bool {
        self.others.contains(&name)
            || name.as_str() == Some("None")
            || self.registry.get_type_by_name(name).is_some()
    }

    /// The trait `ty` names, when no type is declared under that name.
    fn trait_named(&self, ty: &Type) -> Option<InternedString> {
        let name = self.bare_name(ty)?;
        let declared = self
            .registry
            .get_type_by_name(name)
            .is_some_and(|def| !matches!(def.kind, TypeKind::Atomic));
        (self.traits.contains(&name) && !declared).then_some(name)
    }

    /// The name of a type spelled without arguments, a type parameter's
    /// among them.
    fn bare_name(&self, ty: &Type) -> Option<InternedString> {
        match ty {
            Type::Unresolved(name) => Some(*name),
            Type::SelfType => Some(InternedString::new_global("Self")),
            Type::Named {
                id,
                type_args,
                const_args,
                ..
            } if type_args.is_empty() && const_args.is_empty() => {
                self.registry.get_type_by_id(*id).map(|def| def.name)
            }
            _ => None,
        }
    }

    /// The name impl blocks for `ty` are filed under.
    fn target_name(&self, ty: &Type) -> Option<InternedString> {
        match ty {
            Type::Unresolved(name) => Some(*name),
            Type::Named { id, .. } => self.registry.get_type_by_id(*id).map(|def| def.name),
            Type::Extern { name, .. } => {
                let text = name.as_str()?;
                Some(InternedString::new_global(
                    text.strip_prefix('$').unwrap_or(text),
                ))
            }
            Type::Optional(_) => Some(InternedString::new_global("Option")),
            Type::Primitive(PrimitiveType::String) => Some(InternedString::new_global("String")),
            Type::Primitive(_) => Some(InternedString::new_global(&self.spell(ty))),
            _ => None,
        }
    }

    /// The error of a use the program itself wrote, with where it is. A
    /// module's spans are offsets into a source that is not here.
    fn refuse(&self, own: bool, span: Span, message: String) -> CompilerError {
        at(self.file.as_ref().filter(|_| own), span, message)
    }

    fn run(&mut self) -> CompilerResult<()> {
        let written = self.decls.len();
        for index in 0..written {
            if is_parsed(&self.decls[index]) {
                self.settle_declaration(index)?;
            }
        }
        // In order, so that a global's value can read the ones before it.
        for index in 0..written {
            if is_parsed(&self.decls[index])
                && matches!(self.decls[index].node, TypedDeclaration::Variable(_))
            {
                self.read(Work::Global(index))?;
            }
        }
        for index in 0..written {
            if !is_parsed(&self.decls[index]) {
                continue;
            }
            match &self.decls[index].node {
                TypedDeclaration::Function(f) if f.module.is_none() && f.body.is_some() => {
                    let name = f.name;
                    let known = &self.functions[&name];
                    if known.decl == index {
                        if known.type_params.is_empty() {
                            self.reach(name)?;
                        }
                    } else if f.type_params.is_empty() {
                        self.queue.push_back(Work::Function {
                            decl: index,
                            subst: Vec::new(),
                        });
                    }
                }
                TypedDeclaration::Impl(block) if block.module.is_none() => {
                    let this = block.for_type.clone();
                    let plain = match &this {
                        Type::Named { id, .. } => {
                            !self.classes.contains_key(id)
                                && self
                                    .registry
                                    .get_type_by_id(*id)
                                    .is_none_or(|def| def.type_params.is_empty())
                        }
                        _ => true,
                    };
                    if plain && block.type_params.is_empty() && !self.is_replaced(index) {
                        for method in 0..block.methods.len() {
                            self.read_method(index, method, this.clone());
                        }
                    }
                }
                TypedDeclaration::EffectHandler(_) => self.queue.push_back(Work::Handler(index)),
                TypedDeclaration::Initializer(_) => {
                    self.queue.push_back(Work::Initializer(index));
                }
                _ => {}
            }
        }
        self.replace_own()?;
        while let Some(work) = self.queue.pop_front() {
            self.read(work)?;
        }
        for index in 0..written {
            let TypedDeclaration::Function(f) = &self.decls[index].node else {
                continue;
            };
            let name = f.name;
            let uncalled = self.functions.get(&name).is_some_and(|known| {
                known.untyped
                    && known.decl == index
                    && !self.copies.keys().any(|(of, _)| *of == name)
            });
            if uncalled {
                self.build_as_written(name)?;
            }
        }
        while let Some(work) = self.queue.pop_front() {
            self.read(work)?;
        }
        self.remove_templates();
        Ok(())
    }

    /// Build a function with untyped parameters without working out what
    /// they are.
    fn build_as_written(&mut self, name: InternedString) -> CompilerResult<()> {
        if let Some(known) = self.functions.get_mut(&name)
            && known.untyped
            && let TypedDeclaration::Function(f) = &self.decls[known.decl].node
        {
            known.params = f.params.iter().map(|p| (p.name, p.ty.clone())).collect();
            known.type_params.clear();
            known.untyped = false;
        }
        self.reach(name)
    }

    /// Queue a method of a type that is not generic, once.
    fn read_method(&mut self, block: usize, method: usize, this: Type) {
        let TypedDeclaration::Impl(i) = &self.decls[block].node else {
            return;
        };
        if i.methods[method].type_params.is_empty() && self.read_methods.insert((block, method)) {
            self.queue.push_back(Work::Method {
                block,
                method,
                subst: Vec::new(),
                this,
            });
        }
    }

    /// Make the types a declaration states concrete, where it has no
    /// parameters of its own to wait for.
    fn settle_declaration(&mut self, index: usize) -> CompilerResult<()> {
        let none = Subst::new();
        let span = self.decls[index].span;
        let mut types: Vec<Type> = Vec::new();
        let (own, name) = match &self.decls[index].node {
            TypedDeclaration::Class(c) if c.type_params.is_empty() => {
                types.extend(c.fields.iter().map(|f| f.ty.clone()));
                (true, Some(c.name))
            }
            TypedDeclaration::Enum(e) if e.type_params.is_empty() => {
                for variant in &e.variants {
                    match &variant.fields {
                        TypedVariantFields::Unit => {}
                        TypedVariantFields::Tuple(fields) => types.extend(fields.iter().cloned()),
                        TypedVariantFields::Named(fields) => {
                            types.extend(fields.iter().map(|f| f.ty.clone()));
                        }
                    }
                }
                (true, Some(e.name))
            }
            TypedDeclaration::Effect(e) => {
                for op in &e.operations {
                    types.extend(op.params.iter().map(|p| p.ty.clone()));
                    types.push(op.return_type.clone());
                }
                (true, None)
            }
            TypedDeclaration::EffectHandler(h) => {
                types.extend(h.fields.iter().map(|f| f.ty.clone()));
                for op in &h.handlers {
                    types.extend(op.params.iter().map(|p| p.ty.clone()));
                    types.push(op.return_type.clone());
                }
                (true, None)
            }
            _ => return Ok(()),
        };
        let mut changed = false;
        for ty in &mut types {
            let before = ty.clone();
            self.make_stated(ty, &none, own)
                .map_err(|e| self.refuse(own, span, e))?;
            changed |= *ty != before;
        }
        if !changed {
            return Ok(());
        }
        let mut next = types.into_iter();
        let mut take = |ty: &mut Type| {
            if let Some(new) = next.next() {
                *ty = new;
            }
        };
        match &mut self.decls[index].node {
            TypedDeclaration::Class(c) => c.fields.iter_mut().for_each(|f| take(&mut f.ty)),
            TypedDeclaration::Enum(e) => {
                for variant in &mut e.variants {
                    match &mut variant.fields {
                        TypedVariantFields::Unit => {}
                        TypedVariantFields::Tuple(fields) => fields.iter_mut().for_each(&mut take),
                        TypedVariantFields::Named(fields) => {
                            fields.iter_mut().for_each(|f| take(&mut f.ty));
                        }
                    }
                }
            }
            TypedDeclaration::Effect(e) => {
                for op in &mut e.operations {
                    op.params.iter_mut().for_each(|p| take(&mut p.ty));
                    take(&mut op.return_type);
                }
            }
            TypedDeclaration::EffectHandler(h) => {
                h.fields.iter_mut().for_each(|f| take(&mut f.ty));
                for op in &mut h.handlers {
                    op.params.iter_mut().for_each(|p| take(&mut p.ty));
                    take(&mut op.return_type);
                }
            }
            _ => {}
        }
        if let Some(def) = name.and_then(|name| self.registry.get_type_by_name(name).cloned()) {
            self.register_settled(def, &none)
                .map_err(|e| self.refuse(own, span, e))?;
        }
        Ok(())
    }

    /// Register `def` with the types in it made concrete.
    fn register_settled(&mut self, mut def: TypeDefinition, subst: &Subst) -> Result<(), String> {
        for field in &mut def.fields {
            self.make_concrete(&mut field.ty, subst)?;
        }
        match &mut def.kind {
            TypeKind::Struct { fields, .. } => *fields = def.fields.clone(),
            TypeKind::Enum { variants } => {
                for variant in variants {
                    match &mut variant.fields {
                        VariantFields::Unit => {}
                        VariantFields::Tuple(types) => {
                            for ty in types {
                                self.make_concrete(ty, subst)?;
                            }
                        }
                        VariantFields::Named(fields) => {
                            for field in fields {
                                self.make_concrete(&mut field.ty, subst)?;
                            }
                        }
                    }
                }
            }
            _ => {}
        }
        self.registry.register_type_in_module(def.module, def);
        Ok(())
    }

    /// Make a named function's types concrete and queue its body, once.
    fn reach(&mut self, name: InternedString) -> CompilerResult<()> {
        let Some(known) = self.functions.get_mut(&name) else {
            return Ok(());
        };
        if known.settled || !known.type_params.is_empty() {
            return Ok(());
        }
        known.settled = true;
        let index = known.decl;
        let mut params = known.params.clone();
        let mut result = known.result.clone();
        let span = self.decls[index].span;
        let (own, writes_types) = match &self.decls[index].node {
            TypedDeclaration::Function(f) => {
                let own = f.module.is_none();
                // The names of an extern's parameters stand in its types.
                (own, own && f.type_params.is_empty())
            }
            _ => (false, false),
        };
        let none = Subst::new();
        for (_, ty) in &mut params {
            self.make_stated(ty, &none, writes_types)
                .map_err(|e| self.refuse(own, span, e))?;
        }
        self.make_stated(&mut result, &none, writes_types)
            .map_err(|e| self.refuse(own, span, e))?;
        if let TypedDeclaration::Function(f) = &mut self.decls[index].node {
            for (param, (_, ty)) in f.params.iter_mut().zip(&params) {
                param.ty = ty.clone();
            }
            if !crate::return_infer::is_unstated(&f.return_type) {
                f.return_type = result.clone();
            }
            if f.body.is_some() {
                self.queue.push_back(Work::Function {
                    decl: index,
                    subst: Vec::new(),
                });
            }
        }
        if let Some(known) = self.functions.get_mut(&name) {
            known.params = params;
            known.result = result;
        }
        Ok(())
    }

    /// The copy of a generic function for `subst`, made and queued on its
    /// first use.
    fn copy_function(
        &mut self,
        name: InternedString,
        subst: &Subst,
    ) -> Result<InternedString, String> {
        let template = self.functions[&name].clone();
        let args = types::args_for(&template.type_params, subst);
        let key = (name, args);
        if let Some(made) = self.copies.get(&key) {
            return Ok(*made);
        }
        let mut spelled = format!(
            "{}{}",
            name.as_str().unwrap_or_default(),
            self.spell_args(&key.1)
        );
        self.within_reason(name, &spelled, &key.1)?;
        while self
            .functions
            .contains_key(&InternedString::new_global(&spelled))
        {
            spelled.push('\'');
        }
        let made = InternedString::new_global(&spelled);
        self.copies.insert(key, made);

        let mut params = template.params;
        let mut result = template.result;
        let own = matches!(&self.decls[template.decl].node,
            TypedDeclaration::Function(f) if f.module.is_none());
        for (_, ty) in &mut params {
            self.make_stated(ty, subst, own)?;
        }
        self.make_stated(&mut result, subst, own)?;

        let span = self.decls[template.decl].span;
        let TypedDeclaration::Function(f) = &self.decls[template.decl].node else {
            return Err(format!("'{spelled}' is not a function"));
        };
        let mut f = f.clone();
        f.name = made;
        f.type_params.clear();
        for (param, (_, ty)) in f.params.iter_mut().zip(&params) {
            param.ty = ty.clone();
        }
        if !crate::return_infer::is_unstated(&f.return_type) {
            f.return_type = result.clone();
        }
        let decl = self.decls.len();
        self.decls.push(TypedNode::new(
            TypedDeclaration::Function(f),
            Type::Never,
            span,
        ));
        self.functions.insert(
            made,
            Function {
                decl,
                params,
                result,
                type_params: Vec::new(),
                settled: true,
                untyped: false,
            },
        );
        self.queue.push_back(Work::Function {
            decl,
            subst: subst.clone(),
        });
        Ok(made)
    }

    /// Refuse a copy of `name` that only an endless row of others leads to.
    fn within_reason(
        &self,
        name: InternedString,
        spelled: &str,
        args: &Args,
    ) -> Result<(), String> {
        if spelled.len() <= LONGEST_NAME && self.args_depth(args) <= DEEPEST_ARGUMENT {
            return Ok(());
        }
        Err(format!(
            "'{}' uses itself with an ever larger type argument, which has no end",
            name.as_str().unwrap_or("?")
        ))
    }

    /// The copy of a generic type for `args`.
    fn copy_type(&mut self, class: TypeId, args: Args) -> Result<TypeId, String> {
        let key = (class, args);
        if let Some(made) = self.by_args.get(&key) {
            return Ok(*made);
        }
        let Class { decl, params } = self.classes[&class].clone();
        let TypedDeclaration::Class(template) = &self.decls[decl].node else {
            return Err("a generic type has no declaration".to_string());
        };
        let mut copy = template.clone();
        let template_name = copy.name;
        let mut spelled = format!(
            "{}{}",
            template_name.as_str().unwrap_or_default(),
            self.spell_args(&key.1)
        );
        self.within_reason(template_name, &spelled, &key.1)?;
        while self
            .registry
            .get_type_by_name(InternedString::new_global(&spelled))
            .is_some()
        {
            spelled.push('\'');
        }
        let Some(mut def) = self.registry.get_type_by_id(class).cloned() else {
            return Err(format!("'{spelled}' has no definition"));
        };
        let id = TypeId::next();
        let args = key.1.clone();
        let subst: Subst = params.iter().map(|p| p.name).zip(args.clone()).collect();
        self.by_args.insert(key, id);
        self.instances.insert(
            id,
            Instance {
                class,
                args: args.clone(),
            },
        );
        copy.name = InternedString::new_global(&spelled);
        copy.type_params.clear();
        def.id = id;
        def.name = copy.name;
        def.type_params.clear();
        def.methods.clear();
        self.hold(&params, &subst, template_name)?;
        // Registered first, so that a field naming the type finds it.
        self.registry
            .register_type_in_module(def.module, def.clone());
        for field in &mut copy.fields {
            self.make_concrete(&mut field.ty, &subst)?;
        }
        let span = copy.span;
        self.decls.push(TypedNode::new(
            TypedDeclaration::Class(copy),
            Type::Never,
            span,
        ));
        self.register_settled(def, &subst)?;

        let mut uses = Vec::new();
        for block in self.blocks.get(&template_name).cloned().unwrap_or_default() {
            if let Some(subst) = self.block_subst(block, id, class, &args)? {
                uses.push(Use {
                    block,
                    subst,
                    made: None,
                    made_generic: None,
                });
            }
        }
        for (used, applied) in uses.iter().enumerate() {
            if !self.block(applied.block).is_some_and(is_inherent) {
                self.queue.push_back(Work::TraitMethods { owner: id, used });
            }
        }
        self.owners.insert(id, uses);
        Ok(id)
    }

    fn block(&self, index: usize) -> Option<&TypedTraitImpl> {
        match &self.decls[index].node {
            TypedDeclaration::Impl(block) => Some(block),
            _ => None,
        }
    }

    /// What a block's parameters are for the copy of `class` with `args`,
    /// or `None` when the block is for other arguments.
    fn block_subst(
        &mut self,
        index: usize,
        on: TypeId,
        class: TypeId,
        args: &Args,
    ) -> Result<Option<Subst>, String> {
        let Some(block) = self.block(index) else {
            return Ok(None);
        };
        let associated: Vec<_> = block
            .associated_types
            .iter()
            .map(|a| (a.name, a.ty.clone()))
            .collect();
        let params = params_of(&block.type_params);
        let asked = params.clone();
        let (types, consts) = (block.for_type_args.clone(), block.for_const_args.clone());
        let mut subst: Subst = if types.is_empty() && consts.is_empty() {
            let names = self.classes[&class].params.iter().map(|p| p.name);
            names.zip(args.iter().cloned()).collect()
        } else {
            let given = self.given(class, &types, &consts)?;
            let mut infer = types::Infer::new(params);
            for (pattern, arg) in given.iter().zip(args) {
                if self.unify_given(pattern, arg, &mut infer).is_err() {
                    return Ok(None);
                }
            }
            if self.settle(&mut infer, None).is_err() {
                return Ok(None);
            }
            let Ok(subst) = infer.finish("impl") else {
                return Ok(None);
            };
            for (pattern, arg) in given.into_iter().zip(args) {
                if self.given_arg(pattern, arg, &subst)? != *arg {
                    return Ok(None);
                }
            }
            let what = InternedString::new_global("impl");
            if self.hold(&asked, &subst, what).is_err() {
                return Ok(None);
            }
            subst
        };
        subst.push(this(on));
        for (name, mut ty) in associated {
            self.make_concrete(&mut ty, &subst)?;
            subst.push((name, Arg::Type(ty)));
        }
        Ok(Some(subst))
    }

    /// The blocks of a type methods can be copied for: a copied type or a
    /// struct with no parameters.
    fn owner(&mut self, id: TypeId) -> Result<bool, String> {
        if self.owners.contains_key(&id) {
            return Ok(true);
        }
        let Some(def) = self.registry.get_type_by_id(id) else {
            return Ok(false);
        };
        if !matches!(def.kind, TypeKind::Struct { .. }) || !def.type_params.is_empty() {
            return Ok(false);
        }
        let mut uses = Vec::new();
        for index in self.blocks.get(&def.name).cloned().unwrap_or_default() {
            let associated: Vec<_> = self.block(index).map_or_else(Vec::new, |b| {
                b.associated_types
                    .iter()
                    .map(|a| (a.name, a.ty.clone()))
                    .collect()
            });
            let mut subst = vec![this(id)];
            for (name, mut ty) in associated {
                self.make_concrete(&mut ty, &subst)?;
                subst.push((name, Arg::Type(ty)));
            }
            uses.push(Use {
                block: index,
                subst,
                made: None,
                made_generic: None,
            });
        }
        self.owners.insert(id, uses);
        Ok(true)
    }

    /// The block and method `name` means on a type: its own first, then
    /// its traits'.
    fn find_method(&self, owner: TypeId, name: InternedString) -> Option<(usize, usize)> {
        let uses = self.owners.get(&owner)?;
        let find = |inherent: bool| {
            uses.iter().enumerate().find_map(|(used, applied)| {
                let block = self.block(applied.block)?;
                if is_inherent(block) != inherent {
                    return None;
                }
                let method = block.methods.iter().position(|m| m.name == name)?;
                Some((used, method))
            })
        };
        find(true).or_else(|| find(false))
    }

    /// Have a method built for a type, and return the name to call it by.
    /// `subst` holds the method's own parameters besides the block's.
    fn want_method(
        &mut self,
        owner: TypeId,
        used: usize,
        method: usize,
        subst: &Subst,
    ) -> Result<InternedString, String> {
        let block = self.owners[&owner][used].block;
        let Some(source) = self.block(block) else {
            return Err("a method has no block".to_string());
        };
        let own = params_of(&source.methods[method].type_params);
        let name = source.methods[method].name;
        if own.is_empty() && !self.instances.contains_key(&owner) {
            self.read_method(block, method, named(owner));
            return Ok(name);
        }
        let made = if own.is_empty() {
            name
        } else {
            let args = types::args_for(&own, subst);
            let spelled = format!(
                "{}{}",
                name.as_str().unwrap_or_default(),
                self.spell_args(&args)
            );
            self.within_reason(name, &spelled, &args)?;
            InternedString::new_global(&spelled)
        };
        if !self.made_methods.insert((owner, block, made)) {
            return Ok(made);
        }

        let Some(source) = self.block(block) else {
            return Err("a method has no block".to_string());
        };
        let mut copy = source.methods[method].clone();
        copy.name = made;
        copy.type_params.clear();
        for param in &mut copy.params {
            if !param.is_self {
                self.make_concrete(&mut param.ty, subst)?;
            }
        }
        self.make_concrete(&mut copy.return_type, subst)?;
        let target = self.block_for_copies(owner, used, !own.is_empty())?;
        let TypedDeclaration::Impl(into) = &mut self.decls[target].node else {
            return Err("a method has no block".to_string());
        };
        into.methods.push(copy);
        let method = into.methods.len() - 1;
        self.queue.push_back(Work::Method {
            block: target,
            method,
            subst: subst.clone(),
            this: named(owner),
        });
        Ok(made)
    }

    /// The block a type's copied methods go in. Copies of a method with
    /// parameters of its own answer to a name no trait has, so they are
    /// the type's own.
    fn block_for_copies(
        &mut self,
        owner: TypeId,
        used: usize,
        generic: bool,
    ) -> Result<usize, String> {
        let applied = &self.owners[&owner][used];
        let made = if generic {
            applied.made_generic
        } else {
            applied.made
        };
        if let Some(made) = made {
            return Ok(made);
        }
        let subst = applied.subst.clone();
        let source = applied.block;
        let span = self.decls[source].span;
        let Some(block) = self.block(source) else {
            return Err("a method has no block".to_string());
        };
        let mut copy = TypedTraitImpl {
            trait_name: block.trait_name,
            trait_type_args: block.trait_type_args.clone(),
            type_params: Vec::new(),
            for_type: named(owner),
            for_type_args: Vec::new(),
            for_const_args: Vec::new(),
            methods: Vec::new(),
            associated_types: block.associated_types.clone(),
            module: block.module,
            span: block.span,
        };
        if generic {
            copy.trait_name = InternedString::new_global("");
            copy.trait_type_args.clear();
            copy.associated_types.clear();
        }
        for ty in &mut copy.trait_type_args {
            self.make_concrete(ty, &subst)?;
        }
        for associated in &mut copy.associated_types {
            self.make_concrete(&mut associated.ty, &subst)?;
        }
        let index = self.decls.len();
        self.decls.push(TypedNode::new(
            TypedDeclaration::Impl(copy),
            Type::Never,
            span,
        ));
        if let Some(applied) = self.owners.get_mut(&owner).and_then(|u| u.get_mut(used)) {
            if generic {
                applied.made_generic = Some(index);
            } else {
                applied.made = Some(index);
            }
        }
        Ok(index)
    }

    /// The name a method of `owner` is compiled under.
    fn method_symbol(
        &self,
        owner: TypeId,
        used: usize,
        method: InternedString,
    ) -> Option<InternedString> {
        let applied = &self.owners.get(&owner)?[used];
        let block = self.block(applied.block)?;
        let copied_alone = applied.made_generic.is_some_and(|made| {
            self.block(made)
                .is_some_and(|b| b.methods.iter().any(|m| m.name == method))
        });
        let ty = self.registry.get_type_by_id(owner)?.name.as_str()?;
        let method = method.as_str()?;
        Some(InternedString::new_global(
            &match block.trait_name.as_str() {
                Some(of) if !of.is_empty() && !copied_alone => format!("{ty}${of}${method}"),
                _ => format!("{ty}${method}"),
            },
        ))
    }

    /// Take the program's own templates out, and every block whose methods
    /// were made functions of their own: nothing calls them, and their
    /// bodies have no types to be lowered with.
    fn remove_templates(&mut self) {
        let mut replaced = self.blankets.clone();
        replaced.extend((0..self.decls.len()).filter(|index| self.is_replaced(*index)));
        let functions = &self.functions;
        let classes = &self.classes;
        let mut index = 0;
        self.decls.retain_mut(|decl| {
            let at = index;
            index += 1;
            if replaced.contains(&at) {
                return false;
            }
            if !is_parsed(decl) {
                return true;
            }
            match &mut decl.node {
                TypedDeclaration::Function(f) if f.module.is_none() && f.body.is_some() => {
                    f.type_params.is_empty()
                        && functions
                            .get(&f.name)
                            .is_none_or(|known| known.type_params.is_empty())
                }
                TypedDeclaration::Impl(block) if block.module.is_none() => {
                    block.methods.retain(|m| m.type_params.is_empty());
                    !matches!(&block.for_type,
                        Type::Named { id, .. } if classes.contains_key(id))
                }
                _ => true,
            }
        });
    }
}

fn is_inherent(block: &TypedTraitImpl) -> bool {
    block.trait_name.as_str().is_none_or(str::is_empty)
}

/// Whether nothing is known of a value's type.
fn is_unknown(ty: &Type) -> bool {
    matches!(ty, Type::Unknown)
}

/// A type an expression carries, where the parser's stand-ins for "not
/// worked out" say nothing.
fn stated(ty: &Type) -> Type {
    match ty {
        Type::Any | Type::Never | Type::Unresolved(_) => Type::Unknown,
        other => other.clone(),
    }
}
