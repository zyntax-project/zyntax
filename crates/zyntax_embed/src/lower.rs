//! From a typed program to a HIR module, the way every runtime does it.
//!
//! The tiered runtime lowers programs it is handed, and a build script
//! lowers a standard library module for a snapshot. Both go through
//! here, so a module lowered ahead of time is the module the runtime
//! would have produced.

use std::collections::HashMap;
use std::sync::Arc;

use zyntax_compiler::builtin_class::BuiltinRegistry;
use zyntax_compiler::hir::HirModule;
use zyntax_compiler::lowering::{AstLowering, LoweringConfig, LoweringContext};
use zyntax_typed_ast::{AstArena, InternedString, TypedProgram};

use crate::grammar::LanguageGrammar;
use crate::import_chain::SnapshotModules;
use crate::runtime::{
    CompiledImportResolverCallback, ImportResolverCallback, RuntimeError, RuntimeResult,
};

/// What lowering reads from the runtime around it.
pub(crate) struct Inputs<'a> {
    pub grammars: &'a HashMap<String, Arc<LanguageGrammar>>,
    pub plugin_signatures: &'a HashMap<String, zyntax_compiler::zrtl::ZrtlSymbolSig>,
    pub import_resolvers: &'a [ImportResolverCallback],
    pub compiled_import_resolvers: &'a [CompiledImportResolverCallback],
    /// Host modules an import may name; see `TieredRuntime::add_host_modules`.
    pub host_modules: &'a [crate::host_import::HostModuleResolver],
    pub snapshot_modules: &'a SnapshotModules,
    /// Extern aliases, name to runtime symbol.
    pub builtins: indexmap::IndexMap<String, String>,
    pub builtin_registry: Arc<BuiltinRegistry>,
    /// Names a program can be entered through; empty builds everything.
    pub entry_names: Vec<String>,
    /// Whether `entry_names` are the only way in, so a function of the
    /// program's own is built only when something built reaches it.
    pub closed: bool,
    /// Modules already lowered, beyond what the program's imports bring.
    pub prelowered: Vec<Arc<zyntax_compiler::bytecode::LazyModule>>,
    /// Keep reached snapshot bodies encoded for TieredRuntime's lazy
    /// interpreter and compiler path.
    pub defer_prelowered_bodies: bool,
    pub generics: Generics,
    /// Functions and globals of lowered imports already installed where
    /// the program is going, which it links rather than brings.
    pub linked: Arc<std::collections::HashSet<zyntax_compiler::hir::HirId>>,
    /// An import naming its items brings those functions alone (see
    /// `import_chain::process_imports_inner`).
    pub selective: bool,
    /// Whether the pattern rewrites run on a program that declares no
    /// effects; see `TieredRuntime::set_pattern_rewrites`.
    pub pattern_rewrites: bool,
    /// Whether a function value may carry an environment; see
    /// `TieredRuntime::set_function_environments`.
    pub function_environments: bool,
    /// The language's pending-error global; see
    /// `TieredRuntime::set_error_flag_global`.
    pub error_flag_global: Option<InternedString>,
    /// Whether misuse of an owned value is an error; see
    /// `TieredRuntime::set_ownership_check`.
    pub check_ownership: bool,
}

/// What becomes of the generic functions of a module.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Generics {
    /// Each instance the program calls is built, and the templates go.
    Instantiate,
    /// The instances are built, and the templates stay for the programs
    /// that import the module.
    InstantiateAndKeep,
    /// Only the templates are built. Such a module is for reading.
    Templates,
}

/// A lowered program.
pub(crate) struct Lowered {
    pub module: HirModule,
    /// The functions the program can be entered through, when it named
    /// an entry point; `None` when a host may call anything.
    pub entered: Option<Vec<String>>,
    pub deferred_prelowered: zyntax_compiler::hir::IdHashMap<
        zyntax_compiler::hir::HirId,
        Arc<zyntax_compiler::bytecode::LazyModule>,
    >,
    /// The reference types whose objects carry a header word, and the
    /// global each one's descriptor goes in.
    pub type_descriptors: Vec<zyntax_compiler::object_header::TypeDescriptor>,
}

/// Lower a typed program: resolve its imports, register what it
/// declares, and build HIR for what it reaches.
pub(crate) fn lower_typed_program(
    mut program: TypedProgram,
    inputs: Inputs<'_>,
) -> RuntimeResult<Lowered> {
    let lowered = lower_typed_program_in_place(&mut program, inputs);
    release_off_thread(program);
    lowered
}

/// Drop a lowered program on a thread of its own: its tree is large and
/// nothing reads it again, so the caller does not wait for it to be freed.
fn release_off_thread(program: TypedProgram) {
    let spawned = std::thread::Builder::new()
        .name("zyntax-release".into())
        .spawn(move || drop(program));
    // Without a thread the program was dropped with the closure.
    let _ = spawned;
}

/// Retain the resolved declarations when packaging their executable HIR.
pub(crate) fn lower_typed_program_in_place(
    program: &mut TypedProgram,
    inputs: Inputs<'_>,
) -> RuntimeResult<Lowered> {
    use zyntax_typed_ast::TypedDeclaration;
    use zyntax_typed_ast::type_registry::*;

    let trace = std::env::var_os("ZYNTAX_TRACE_LOWER_PHASES").is_some();
    let mut at = web_time::Instant::now();
    let mut lap = |name: &str, at: &mut web_time::Instant| {
        if trace {
            eprintln!(
                "[LOWER] {name:<20} {:8.2} ms{}",
                at.elapsed().as_secs_f64() * 1000.0,
                zyntax_compiler::profiling::instructions_text()
            );
            *at = web_time::Instant::now();
        }
    };
    // Stateful handlers need their state struct, ctor and implicit
    // `self` synthesized before the registry snapshot.
    crate::runtime::synthesize_handler_state(program);

    // A frontend that types its own declarations has registered its
    // classes; they are registered again under what the program says.
    for decl_node in &program.declarations {
        if let TypedDeclaration::Class(class) = &decl_node.node
            && decl_node.ty != zyntax_typed_ast::Type::Never
        {
            // A use that comes before the declaration left an entry with no
            // fields; the declaration keeps its id.
            let type_id = if let zyntax_typed_ast::Type::Named { id, .. } = &decl_node.ty {
                *id
            } else {
                program
                    .type_registry
                    .get_type_by_name(class.name)
                    .filter(|existing| existing.fields.is_empty())
                    .map_or_else(TypeId::next, |existing| existing.id)
            };

            let field_defs: Vec<FieldDef> = class
                .fields
                .iter()
                .map(|f| FieldDef {
                    name: f.name,
                    ty: f.ty.clone(),
                    visibility: f.visibility,
                    mutability: f.mutability,
                    is_static: f.is_static,
                    span: f.span,
                    getter: None,
                    setter: None,
                    is_synthetic: false,
                })
                .collect();

            let is_reference = class
                .annotations
                .iter()
                .any(|ann| ann.name.as_str().map(|n| n == "reference").unwrap_or(false));
            let mut metadata: TypeMetadata = Default::default();
            metadata.is_reference = is_reference;
            // A frontend that registered the type itself and marked its
            // objects header-free keeps that: their layout is read in
            // place by the frontend's own runtime.
            let header_free =
                InternedString::new_global(zyntax_compiler::object_header::HEADER_FREE_KEY);
            if let Some(mark) = program
                .type_registry
                .get_type_by_id(type_id)
                .or_else(|| program.type_registry.get_type_by_name(class.name))
                .and_then(|existing| existing.metadata.custom.get(&header_free))
            {
                metadata.custom.insert(header_free, mark.clone());
            }

            let type_def = TypeDefinition {
                id: type_id,
                module: None,
                name: class.name,
                kind: TypeKind::Struct {
                    fields: field_defs.clone(),
                    is_tuple: false,
                },
                type_params: vec![],
                constraints: vec![],
                fields: field_defs,
                methods: vec![],
                constructors: vec![],
                metadata,
                span: class.span,
            };
            program.type_registry.register_type(type_def);
        }
    }

    // A grammar's parser types no declaration: it refers to a type by a
    // placeholder, which the declaration fills in here.
    let mut type_registry = program.type_registry.clone();
    crate::import_chain::register_decl_types(program, &mut type_registry)?;
    lap("registry", &mut at);

    if inputs.generics == Generics::Instantiate {
        zyntax_compiler::instantiate::check_declarations(program)
            .map_err(|e| RuntimeError::Execution(e.to_string()))?;
    }

    // Imports first, so what they declare is in the program before
    // anything resolves against it. Modules that arrive already lowered
    // are collected for the lowering to link against.
    let mut prelowered = inputs.prelowered;
    crate::host_import::expand_host_imports(program, &mut type_registry, inputs.host_modules)?;
    crate::import_chain::process_imports_for_traits(
        inputs.grammars,
        inputs.plugin_signatures,
        inputs.import_resolvers,
        inputs.compiled_import_resolvers,
        inputs.snapshot_modules,
        program,
        &mut type_registry,
        &mut prelowered,
        inputs.selective,
    )?;

    lap("imports", &mut at);

    crate::import_chain::process_extern_declarations_mut(&program, &mut type_registry)?;
    crate::import_chain::resolve_unresolved_types(program, &type_registry);
    program.type_registry = type_registry;
    if inputs.generics == Generics::Instantiate {
        zyntax_compiler::instantiate::instantiate_generics(program)
            .map_err(|e| RuntimeError::Execution(e.to_string()))?;
    }
    lap("externs+resolve", &mut at);
    let exact_struct_types = marked_struct_types(&program.type_registry, EXACT_STRUCT_KEY);
    let object_struct_types = marked_struct_types(&program.type_registry, OBJECT_STRUCT_KEY);

    zyntax_compiler::register_impl_blocks(program)
        .map_err(|e| RuntimeError::Execution(format!("Failed to register impl blocks: {:?}", e)))?;
    zyntax_compiler::generate_abstract_trait_impls(program).map_err(|e| {
        RuntimeError::Execution(format!("Failed to generate abstract trait impls: {:?}", e))
    })?;
    zyntax_compiler::register_impl_blocks(program).map_err(|e| {
        RuntimeError::Execution(format!("Failed to register generated impl blocks: {:?}", e))
    })?;
    lap("impl blocks", &mut at);

    let arena = AstArena::new();
    // The module a program lowers under is the file it came from.
    let module_name = program
        .source_files
        .first()
        .map(|file| crate::grammar::module_name_of(&file.name))
        .or_else(|| program.type_registry.current_module())
        .unwrap_or_else(|| InternedString::new_global("module"));
    let type_registry = Arc::new(program.type_registry.clone());

    // `Fiber.abort(err)` inside a fiber body reaches the runtime's abort.
    let mut builtins = inputs.builtins;
    builtins
        .entry("Fiber$abort".to_string())
        .or_insert_with(|| "krio_fiber_abort_with".to_string());

    let lowering_config = LoweringConfig {
        builtins,
        use_krio_async: cfg!(feature = "krio-async-backend"),
        function_environments: inputs.function_environments,
        entry_names: inputs.entry_names,
        closed: inputs.closed,
        prelowered,
        defer_prelowered_bodies: inputs.defer_prelowered_bodies,
        linked: inputs.linked,
        error_flag_global: inputs.error_flag_global,
        exact_struct_types,
        object_struct_types,
        ..LoweringConfig::default()
    };

    zyntax_compiler::module_init::prepare(program);

    if inputs.pattern_rewrites || declares_effects(&program) {
        rewrite_patterns(program, &type_registry)?;
    }
    lap("pattern engine", &mut at);

    let mut lowering_ctx = LoweringContext::new(
        module_name,
        type_registry,
        Arc::new(std::sync::Mutex::new(arena)),
        lowering_config,
    );
    lowering_ctx.set_builtin_registry(inputs.builtin_registry);

    let mut module = lowering_ctx
        .lower_program(program)
        .map_err(|e| RuntimeError::Execution(format!("Lowering error: {:?}", e)))?;

    lowering_ctx.display_diagnostics(&program);
    lap("lower_program", &mut at);

    let specialized = match inputs.generics {
        Generics::Instantiate => zyntax_compiler::monomorphize_module(&mut module),
        Generics::InstantiateAndKeep => zyntax_compiler::monomorphize_library(&mut module),
        Generics::Templates => Ok(()),
    };
    specialized.map_err(|e| RuntimeError::Execution(format!("Monomorphization error: {:?}", e)))?;
    lap("monomorphize", &mut at);

    if inputs.check_ownership && inputs.generics == Generics::Instantiate {
        zyntax_compiler::borrow_check::check_ownership(&module)
            .and_then(|result| zyntax_compiler::borrow_check::validate_borrow_check(&result))
            .map_err(|e| RuntimeError::Execution(format!("{e:?}")))?;
        lap("ownership", &mut at);
    }

    Ok(Lowered {
        module,
        entered: lowering_ctx.entered_functions(),
        deferred_prelowered: lowering_ctx.deferred_prelowered(),
        type_descriptors: lowering_ctx.type_descriptors().to_vec(),
    })
}

/// The metadata key a frontend sets on a struct type it guarantees
/// exact: every pointer typed as one points at an object of that type.
pub const EXACT_STRUCT_KEY: &str = "exact";

/// The metadata key a frontend sets on a struct type whose every pointer
/// points at an object allocated on its own, never into a list's
/// element storage.
pub const OBJECT_STRUCT_KEY: &str = "object";

/// The struct types `registry` marks under `key`.
fn marked_struct_types(
    registry: &zyntax_typed_ast::TypeRegistry,
    key: &str,
) -> std::collections::HashSet<zyntax_typed_ast::TypeId> {
    let key = InternedString::new_global(key);
    registry
        .get_all_types()
        .filter(|def| def.metadata.custom.contains_key(&key))
        .map(|def| def.id)
        .collect()
}

/// The structural cleanup and the effect rewrites, in the order their
/// passes depend on.
fn rewrite_patterns(
    program: &mut TypedProgram,
    type_registry: &Arc<zyntax_typed_ast::TypeRegistry>,
) -> RuntimeResult<()> {
    let mut engine = pattern_engine::PatternEngine::new(pattern_engine::EngineConfig {
        target: pattern_engine::LoweringTarget::Cpu,
        max_iterations: 64,
        trace: cfg!(debug_assertions),
        verify_after: false,
    });
    engine.register_pass(normalization_pass::Pass);
    engine.register_pass(algebraic_effects_pass::Pass);
    engine
        .finalize()
        .map_err(|e| RuntimeError::Execution(format!("Pattern engine finalize error: {}", e)))?;
    let _result = engine.run(program, type_registry);
    Ok(())
}

/// Whether `program` declares an effect or a handler, or a function
/// that performs effects or installs handlers, which only the effect
/// rewrites lower.
fn declares_effects(program: &TypedProgram) -> bool {
    use zyntax_typed_ast::{TypedAnnotation, TypedDeclaration};
    let marked = |annotations: &[TypedAnnotation]| {
        annotations
            .iter()
            .any(|a| matches!(a.name.as_str(), Some("effect") | Some("with")))
    };
    program.declarations.iter().any(|decl| match &decl.node {
        TypedDeclaration::Effect(_) | TypedDeclaration::EffectHandler(_) => true,
        TypedDeclaration::Function(function) => {
            !function.effects.is_empty()
                || !function.with_handlers.is_empty()
                || marked(&function.annotations)
        }
        TypedDeclaration::Impl(imp) => imp.methods.iter().any(|m| marked(&m.annotations)),
        _ => false,
    })
}
