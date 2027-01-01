//! Shared import-resolver chain logic used by both `ZyntaxRuntime` and
//! `TieredRuntime`. Originally lived as private methods on `ZyntaxRuntime`;
//! extracted so the tiered runtime can run the same trait/extern/impl
//! resolution pass when it lowers a TypedProgram.
//!
//! Each function takes only the state it actually needs — `&grammars`,
//! `&plugin_signatures`, `&import_resolvers` — so callers don't need to
//! own a particular runtime type.

use std::collections::HashMap;
use std::sync::Arc;

use crate::grammar::LanguageGrammar;
use crate::runtime::{
    CompiledImportResolverCallback, ImportResolverCallback, RuntimeError, RuntimeResult,
};

/// Modules a snapshot installed, keyed by the language that brought
/// them.
///
/// Resolvers answer on a bare module name, across every language at
/// once, so two languages that both ship a `prelude` resolve to
/// whichever registered first. This table is read before them and
/// keyed by language, so a name means what it means inside the
/// language asking.
pub(crate) type SnapshotModules = HashMap<(String, String), Arc<crate::Snapshot>>;

/// Find a module, preferring the language that asked for it.
///
/// An import that named a language resolves in that language or not at
/// all. An unqualified one resolves in the importing language, and
/// falls back to the flat resolvers below, which is what a host with
/// one language has always done.
pub(crate) fn resolve_snapshot_module(
    modules: &SnapshotModules,
    importing_language: Option<&str>,
    named_language: Option<&str>,
    module: &str,
) -> Result<Option<crate::CompiledImport>, String> {
    resolve_snapshot_module_selecting(modules, importing_language, named_language, module, None)
}

/// [`resolve_snapshot_module`], keeping of the module's functions only
/// those `named` names when that is given.
fn resolve_snapshot_module_selecting(
    modules: &SnapshotModules,
    importing_language: Option<&str>,
    named_language: Option<&str>,
    module: &str,
    named: Option<&std::collections::HashSet<zyntax_typed_ast::InternedString>>,
) -> Result<Option<crate::CompiledImport>, String> {
    let language = named_language.or(importing_language);
    let Some(language) = language else {
        return Ok(None);
    };
    let Some(snapshot) = modules.get(&(language.to_string(), module.to_string())) else {
        return Ok(None);
    };
    snapshot
        .module_selecting(module, named)
        .map_err(|e| e.to_string())
}

/// Resolve `module_path` against an ordered list of resolver callbacks.
/// Returns `Ok(Some(source))` from the first resolver that knows about
/// the module; `Ok(None)` if nobody recognised it.
pub(crate) fn resolve_import_with(
    import_resolvers: &[ImportResolverCallback],
    module_path: &str,
) -> Result<Option<String>, String> {
    for resolver in import_resolvers {
        match resolver(module_path) {
            Ok(Some(source)) => return Ok(Some(source)),
            Ok(None) => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(None)
}

fn resolve_compiled_import_with(
    import_resolvers: &[CompiledImportResolverCallback],
    module_path: &str,
) -> Result<Option<crate::CompiledImport>, String> {
    for resolver in import_resolvers {
        match resolver(module_path) {
            Ok(Some(import)) => return Ok(Some(import)),
            Ok(None) => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(None)
}

/// One grammar's parsed source imports, keyed by module, source and native
/// ABI.
///
/// The key carries the source's length and hash rather than the text so
/// a hit costs no comparison of the whole module, and so a module whose
/// text changes between compiles misses rather than returning a stale tree.
/// The plugin-signature fingerprint prevents reuse across builtin ABIs that
/// would produce a different tree.
pub(crate) type ParsedImports = std::sync::Mutex<
    std::collections::HashMap<(String, usize, u64, u64), zyntax_typed_ast::TypedProgram>,
>;

/// FNV-1a over the source, to tell one revision of a module from another.
fn fnv1a(bytes: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in bytes.as_bytes() {
        h ^= *b as u64;
        h = h.wrapping_mul(0x100_0000_01b3);
    }
    h
}

fn plugin_signatures_fingerprint(
    signatures: &std::collections::HashMap<String, zyntax_compiler::zrtl::ZrtlSymbolSig>,
) -> u64 {
    let mut symbols: Vec<_> = signatures.iter().collect();
    symbols.sort_by_key(|(name, _)| name.as_str());
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut update = |bytes: &[u8]| {
        for byte in bytes {
            h ^= *byte as u64;
            h = h.wrapping_mul(0x100_0000_01b3);
        }
    };
    for (name, sig) in symbols {
        update(name.as_bytes());
        update(&[0, sig.param_count, sig.flags.0]);
        update(&sig.return_type.0.to_le_bytes());
        for param in &sig.params {
            update(&param.0.to_le_bytes());
        }
    }
    h
}

pub(crate) fn process_imports_for_traits(
    grammars: &std::collections::HashMap<String, std::sync::Arc<crate::grammar::LanguageGrammar>>,
    plugin_signatures: &std::collections::HashMap<String, zyntax_compiler::zrtl::ZrtlSymbolSig>,
    import_resolvers: &[crate::runtime::ImportResolverCallback],
    compiled_import_resolvers: &[crate::runtime::CompiledImportResolverCallback],
    snapshot_modules: &SnapshotModules,
    program: &mut zyntax_typed_ast::TypedProgram,
    type_registry: &mut zyntax_typed_ast::TypeRegistry,
    prelowered: &mut Vec<std::sync::Arc<zyntax_compiler::bytecode::LazyModule>>,
    selective: bool,
) -> RuntimeResult<()> {
    // Track imports processed during *this* lowering. Previously
    // lived in a thread-local — that caused a silent bug where the
    // second lowering on the same thread (e.g. successive bench
    // iterations) would find "prelude" already cached, skip the
    // merge entirely, and leave the new program with no prelude
    // declarations. A fresh set per top-level call still gives
    // circular-import detection (recursive calls below thread the
    // same set) without leaking state across lowerings.
    let mut processed: std::collections::HashSet<String> = std::collections::HashSet::new();
    process_imports_inner(
        grammars,
        plugin_signatures,
        import_resolvers,
        compiled_import_resolvers,
        snapshot_modules,
        program,
        type_registry,
        prelowered,
        selective,
        &mut processed,
    )
}

/// `selective`: an import that names its items, of a module that arrived
/// lowered, brings the functions it names and none of the others; the
/// module's types, classes and implementations come whole. Its bodies
/// are linked from the lowered module, so what they call needs no
/// declaration in the program.
#[allow(clippy::too_many_arguments)]
fn process_imports_inner(
    grammars: &std::collections::HashMap<String, std::sync::Arc<crate::grammar::LanguageGrammar>>,
    plugin_signatures: &std::collections::HashMap<String, zyntax_compiler::zrtl::ZrtlSymbolSig>,
    import_resolvers: &[crate::runtime::ImportResolverCallback],
    compiled_import_resolvers: &[crate::runtime::CompiledImportResolverCallback],
    snapshot_modules: &SnapshotModules,
    program: &mut zyntax_typed_ast::TypedProgram,
    type_registry: &mut zyntax_typed_ast::TypeRegistry,
    prelowered: &mut Vec<std::sync::Arc<zyntax_compiler::bytecode::LazyModule>>,
    selective: bool,
    processed: &mut std::collections::HashSet<String>,
) -> RuntimeResult<()> {
    use zyntax_typed_ast::typed_ast::{TypedDeclaration, TypedImportItem};

    // Dependencies initialize before the importing module's own top-level code.
    let own_initializers: Vec<_> = program
        .declarations
        .extract_if(.., |d| matches!(d.node, TypedDeclaration::Initializer(_))
            || matches!(&d.node, TypedDeclaration::Function(f) if zyntax_compiler::module_init::is_initializer(f)))
        .collect();

    // Collect imports to process (can't mutate while iterating)
    let importing_language = program.language.and_then(|l| l.resolve_global());
    let mut imports_to_process = Vec::new();
    for decl in &program.declarations {
        if let TypedDeclaration::Import(import) = &decl.node {
            let module_name = import
                .module_path
                .first()
                .and_then(|s| s.resolve_global())
                .unwrap_or_else(|| "unknown".to_string());
            let named_language = import.language.and_then(|l| l.resolve_global());
            let named: Option<std::collections::HashSet<zyntax_typed_ast::InternedString>> =
                (selective && !import.items.is_empty())
                    .then(|| {
                        import
                            .items
                            .iter()
                            .map(|item| match item {
                                TypedImportItem::Named { name, .. } => Some(*name),
                                _ => None,
                            })
                            .collect()
                    })
                    .flatten();
            imports_to_process.push((module_name, named_language, named));
        }
    }

    // Process each import
    for (module_name, named_language, named) in imports_to_process {
        // Skip if already processed (circular import detection)
        if processed.contains(&module_name) {
            log::debug!("Skipping already processed import: {}", module_name);
            continue;
        }

        // Mark as processed BEFORE recursive processing
        processed.insert(module_name.clone());

        let compiled_import = match resolve_snapshot_module_selecting(
            snapshot_modules,
            importing_language.as_deref(),
            named_language.as_deref(),
            &module_name,
            named.as_ref(),
        )
        .map_err(|e| {
            RuntimeError::Execution(format!(
                "Failed to resolve compiled import '{module_name}': {e}"
            ))
        })? {
            Some(found) => Some(found),
            // Nothing a snapshot installed. The flat resolvers are how
            // a host answers for a module it could not know at build
            // time, and they see a bare name as they always have.
            None => resolve_compiled_import_with(compiled_import_resolvers, &module_name).map_err(
                |e| {
                    RuntimeError::Execution(format!(
                        "Failed to resolve compiled import '{module_name}': {e}"
                    ))
                },
            )?,
        };

        let mut parsed_program = if let Some(compiled_import) = compiled_import {
            if compiled_import.module_name() != module_name {
                return Err(RuntimeError::Execution(format!(
                    "Compiled import resolver returned module '{}' for request '{}'",
                    compiled_import.module_name(),
                    module_name
                )));
            }
            // A module that arrived lowered is linked rather than
            // lowered again; its declarations still type the caller.
            let lowered = compiled_import.hir().is_some();
            let mut initializer_references = Vec::new();
            if let Some(hir) = compiled_import.hir() {
                for id in &hir.outline().initializers {
                    let signature = hir.signature(*id).ok_or_else(|| {
                        RuntimeError::Execution("imported module initializer is missing".into())
                    })?;
                    initializer_references.push(zyntax_typed_ast::TypedNode::new(
                        TypedDeclaration::Function(zyntax_compiler::module_init::reference(
                            signature.name,
                        )),
                        zyntax_typed_ast::Type::Primitive(zyntax_typed_ast::PrimitiveType::Unit),
                        Default::default(),
                    ));
                }
                if std::env::var_os("ZYNTAX_TRACE_LOWER_PHASES").is_some() {
                    let started = web_time::Instant::now();
                    let outline = hir.outline();
                    eprintln!(
                        "[IMPORT-LINK] {module_name} arrives lowered ({} functions and {} globals; {} types decoded in {:.2} ms)",
                        hir.function_count(),
                        hir.global_count(),
                        outline.types.len(),
                        started.elapsed().as_secs_f64() * 1000.0
                    );
                }
                prelowered.push(std::sync::Arc::clone(hir));
            }
            // A language that parses on its own registers no grammar,
            // and then has no builtin aliases to inject either.
            let grammar = grammars.get(compiled_import.language());
            let mut imported_program = compiled_import.into_program();
            imported_program.declarations.extend(initializer_references);
            if lowered && let Some(named) = &named {
                imported_program
                    .declarations
                    .retain(|decl| match &decl.node {
                        TypedDeclaration::Function(function) => {
                            named.contains(&function.name)
                                || zyntax_compiler::module_init::is_initializer(function)
                        }
                        _ => true,
                    });
            }
            if let Some(grammar) = grammar {
                grammar
                    .inject_builtin_externs(&mut imported_program, Some(plugin_signatures))
                    .map_err(|e| RuntimeError::Execution(e.to_string()))?;
            }

            if std::env::var_os("ZYNTAX_TRACE_LOWER_PHASES").is_some() {
                eprintln!(
                    "[IMPORT-PARSE] {module_name} loaded from build artifact ({} declarations)",
                    imported_program.declarations.len()
                );
            }
            Some(imported_program)
        } else if let Some(source) =
            resolve_import_with(import_resolvers, &module_name).map_err(|e| {
                RuntimeError::Execution(format!("Failed to resolve import '{module_name}': {e}"))
            })?
        {
            // Source imports remain available for development. Their warm
            // cache includes the grammar and plugin-signature identities
            // because both affect the injected TypedProgram.
            let source_hash = fnv1a(&source);
            let signatures_hash = plugin_signatures_fingerprint(plugin_signatures);
            let mut parsed_program = None;
            // The language that imports it is the one whose complaint
            // is reported when no grammar accepts the source.
            let mut refusal: Option<String> = None;
            for (lang_name, grammar) in grammars.iter() {
                let cache_key = (
                    module_name.clone(),
                    source.len(),
                    source_hash,
                    signatures_hash,
                );
                parsed_program = grammar
                    .parsed_imports()
                    .lock()
                    .ok()
                    .and_then(|cache| cache.get(&cache_key).cloned());
                if parsed_program.is_some() {
                    if std::env::var_os("ZYNTAX_TRACE_LOWER_PHASES").is_some() {
                        eprintln!(
                            "[IMPORT-PARSE] {module_name} reused ({} bytes)",
                            source.len()
                        );
                    }
                    break;
                }

                let started = web_time::Instant::now();
                match grammar.parse_with_signatures(&source, &module_name, plugin_signatures) {
                    Err(error) => {
                        if refusal.is_none() || importing_language.as_ref() == Some(lang_name) {
                            refusal = Some(error.to_string());
                        }
                    }
                    Ok(imported_program) => {
                        if std::env::var_os("ZYNTAX_TRACE_LOWER_PHASES").is_some() {
                            eprintln!(
                                "[IMPORT-PARSE] {module_name} {} bytes in {:.2} ms",
                                source.len(),
                                started.elapsed().as_secs_f64() * 1000.0
                            );
                        }
                        if let Ok(mut cache) = grammar.parsed_imports().lock() {
                            cache.insert(cache_key, imported_program.clone());
                        }
                        parsed_program = Some(imported_program);
                        break;
                    }
                }
            }
            if let (None, Some(refusal)) = (&parsed_program, refusal) {
                return Err(RuntimeError::Execution(format!(
                    "the imported module '{module_name}' does not parse: {refusal}"
                )));
            }
            parsed_program
        } else if !import_resolvers.is_empty() {
            // The host said where modules are found, and it is not there.
            return Err(RuntimeError::Execution(format!(
                "there is no module named '{module_name}' to import"
            )));
        } else {
            None
        };

        if let Some(mut imported_program) = parsed_program.take() {
            // Load transitive imports before merging this module. The
            // module carries the language it was written in, so its
            // own unqualified imports resolve there rather than in
            // whatever language imported it.
            process_imports_inner(
                grammars,
                plugin_signatures,
                import_resolvers,
                compiled_import_resolvers,
                snapshot_modules,
                &mut imported_program,
                type_registry,
                prelowered,
                selective,
                processed,
            )?;

            type_registry.merge_from(&imported_program.type_registry);

            let imported_module = imported_program.type_registry.current_module();
            type_registry.with_module(imported_module, |type_registry| {
                if let Err(e) = register_decl_types(&imported_program, type_registry) {
                    log::warn!(
                        "Failed to register declaration types from '{}': {}",
                        module_name,
                        e
                    );
                }
                if let Err(e) = process_extern_declarations_mut(&imported_program, type_registry) {
                    log::warn!(
                        "Failed to process extern declarations from '{}': {}",
                        module_name,
                        e
                    );
                }
            });

            // Merging loses where a declaration came from unless it is
            // written down, and where it came from is what decides
            // which of two functions sharing a name a call meant.
            let origin = zyntax_typed_ast::InternedString::new_global(&module_name);
            for mut imported_decl in imported_program.declarations.drain(..) {
                if matches!(imported_decl.node, TypedDeclaration::Import(_)) {
                    continue;
                }
                match &mut imported_decl.node {
                    TypedDeclaration::Function(function) => {
                        function.module.get_or_insert(origin);
                    }
                    TypedDeclaration::Initializer(initializer) => {
                        initializer.module.get_or_insert(origin);
                    }
                    // An implementation's methods become functions of
                    // the program that imported it, so it has to carry
                    // where it came from too.
                    TypedDeclaration::Impl(impl_block) => {
                        impl_block.module.get_or_insert(origin);
                    }
                    _ => {}
                }
                program.declarations.push(imported_decl);
            }
            log::debug!("Merged declarations from '{}'", module_name);
        } else {
            log::warn!(
                "Failed to load imported module '{}' with any registered grammar",
                module_name
            );
        }
    }

    program.declarations.extend(own_initializers);
    Ok(())
}

/// Resolve all Type::Unresolved in the TypedProgram
///
/// This walks the TypedAST and replaces Type::Unresolved(name) with the actual
/// type from TypeRegistry (e.g., Type::Extern for opaque types from imports).
/// This must be called AFTER process_imports_for_traits and process_extern_declarations_mut.
pub(crate) fn resolve_unresolved_types(
    program: &mut zyntax_typed_ast::TypedProgram,
    type_registry: &zyntax_typed_ast::TypeRegistry,
) {
    use zyntax_typed_ast::InternedString;
    use zyntax_typed_ast::type_registry::Type;
    use zyntax_typed_ast::typed_ast::{TypedDeclaration, TypedNode};

    log::debug!(
        "Resolving unresolved types in program with {} declarations",
        program.declarations.len()
    );

    // A function of the program hides a module's of the same name, except in
    // that module, whose bodies mean their own.
    let written_here: std::collections::HashSet<InternedString> = program
        .declarations
        .iter()
        .filter_map(|decl| match &decl.node {
            TypedDeclaration::Function(f) if f.module.is_none() && f.body.is_some() => Some(f.name),
            _ => None,
        })
        .collect();
    let mut hidden: std::collections::HashMap<InternedString, Vec<(InternedString, Type)>> =
        std::collections::HashMap::new();

    // Build a map of function names to return types from declarations
    let mut function_returns: std::collections::HashMap<InternedString, Type> =
        std::collections::HashMap::new();
    for decl in program.declarations.iter() {
        match &decl.node {
            TypedDeclaration::Function(func) => {
                let own = func.module.is_none() && func.body.is_some();
                if own || !written_here.contains(&func.name) {
                    function_returns.insert(func.name, func.return_type.clone());
                } else if let Some(module) = func.module
                    && func.body.is_some()
                {
                    hidden
                        .entry(module)
                        .or_default()
                        .push((func.name, func.return_type.clone()));
                }
            }
            TypedDeclaration::Impl(impl_block) => {
                // Add methods from impl blocks with mangled names (TypeName$method)
                // Extract type name from for_type
                let type_name_opt = match &impl_block.for_type {
                    Type::Named { id, .. } => type_registry
                        .get_type_by_id(*id)
                        .and_then(|td| td.name.resolve_global()),
                    Type::Unresolved(name) => name.resolve_global(),
                    Type::Extern { name, .. } => {
                        // Strip $ prefix if present
                        name.resolve_global()
                            .map(|s| s.strip_prefix('$').unwrap_or(&s).to_string())
                    }
                    _ => None,
                };

                if let Some(type_name) = type_name_opt {
                    for method in &impl_block.methods {
                        let method_name = method.name.resolve_global().unwrap_or_default();
                        let mangled_name = format!("{}${}", type_name, method_name);
                        let mangled_interned = InternedString::new_global(&mangled_name);
                        function_returns.insert(mangled_interned, method.return_type.clone());
                        log::debug!(
                            "[RESOLVE_TYPES] Added impl method '{}' with return type {:?}",
                            mangled_name,
                            method.return_type
                        );
                    }
                }
            }
            _ => {}
        }
    }
    log::debug!(
        "Built function_returns map with {} entries",
        function_returns.len()
    );

    // Walk all declarations and resolve types
    let returns_in: std::collections::HashMap<InternedString, _> = hidden
        .into_iter()
        .map(|(module, own)| {
            let mut returns = function_returns.clone();
            returns.extend(own);
            (module, returns)
        })
        .collect();
    for decl in &mut program.declarations {
        let module = match &decl.node {
            TypedDeclaration::Function(f) => f.module,
            TypedDeclaration::Impl(block) => block.module,
            _ => None,
        };
        let returns = module
            .and_then(|module| returns_in.get(&module))
            .unwrap_or(&function_returns);
        resolve_in_declaration(&mut decl.node, type_registry, returns);
        resolve_in_type(&mut decl.ty, type_registry);
    }
}

pub(crate) fn resolve_in_declaration(
    decl: &mut zyntax_typed_ast::typed_ast::TypedDeclaration,
    type_registry: &zyntax_typed_ast::TypeRegistry,
    function_returns: &std::collections::HashMap<
        zyntax_typed_ast::InternedString,
        zyntax_typed_ast::type_registry::Type,
    >,
) {
    use zyntax_typed_ast::typed_ast::TypedDeclaration;

    match decl {
        TypedDeclaration::Function(func) => {
            // Resolve parameter types
            for param in &mut func.params {
                resolve_in_type(&mut param.ty, type_registry);
            }
            // Resolve return type
            resolve_in_type(&mut func.return_type, type_registry);
            // Resolve body expression types
            if let Some(body) = &mut func.body {
                resolve_in_block(body, type_registry, function_returns);
            }
        }
        TypedDeclaration::Impl(impl_block) => {
            // Resolve trait type arguments
            for trait_ty in &mut impl_block.trait_type_args {
                resolve_in_type(trait_ty, type_registry);
            }
            // Resolve target type
            resolve_in_type(&mut impl_block.for_type, type_registry);
            for arg in &mut impl_block.for_type_args {
                resolve_in_type(arg, type_registry);
            }
            // Resolve method types
            for method in &mut impl_block.methods {
                for param in &mut method.params {
                    resolve_in_type(&mut param.ty, type_registry);
                }
                resolve_in_type(&mut method.return_type, type_registry);
                if let Some(body) = &mut method.body {
                    resolve_in_block(body, type_registry, function_returns);
                }
            }
        }
        _ => {
            // Other declarations don't have types to resolve
        }
    }
}

pub(crate) fn resolve_in_block(
    block: &mut zyntax_typed_ast::typed_ast::TypedBlock,
    type_registry: &zyntax_typed_ast::TypeRegistry,
    function_returns: &std::collections::HashMap<
        zyntax_typed_ast::InternedString,
        zyntax_typed_ast::type_registry::Type,
    >,
) {
    use zyntax_typed_ast::typed_ast::TypedStatement;

    for stmt in &mut block.statements {
        resolve_in_stmt(stmt, type_registry, function_returns);
    }
}

pub(crate) fn resolve_in_stmt(
    stmt: &mut zyntax_typed_ast::typed_ast::TypedNode<zyntax_typed_ast::typed_ast::TypedStatement>,
    type_registry: &zyntax_typed_ast::TypeRegistry,
    function_returns: &std::collections::HashMap<
        zyntax_typed_ast::InternedString,
        zyntax_typed_ast::type_registry::Type,
    >,
) {
    use zyntax_typed_ast::typed_ast::TypedStatement;

    // Resolve the statement's type annotation
    resolve_in_type(&mut stmt.ty, type_registry);

    // Resolve types in the statement node
    match &mut stmt.node {
        TypedStatement::Expression(expr) => {
            resolve_in_expr(expr, type_registry, function_returns);
        }
        TypedStatement::Let(let_stmt) => {
            resolve_in_type(&mut let_stmt.ty, type_registry);
            if let Some(init) = &mut let_stmt.initializer {
                resolve_in_expr(init, type_registry, function_returns);
                // If let_stmt.ty is Any/Unknown, use the initializer's type
                if matches!(
                    let_stmt.ty,
                    zyntax_typed_ast::type_registry::Type::Any
                        | zyntax_typed_ast::type_registry::Type::Unknown
                ) {
                    if !matches!(
                        init.ty,
                        zyntax_typed_ast::type_registry::Type::Any
                            | zyntax_typed_ast::type_registry::Type::Unknown
                    ) {
                        let_stmt.ty = init.ty.clone();
                        log::debug!(
                            "[RESOLVE_TYPES] Propagated initializer type to let binding: {:?}",
                            let_stmt.ty
                        );
                    }
                }
            }
        }
        TypedStatement::LetPattern(l) => {
            resolve_in_expr(&mut l.initializer, type_registry, function_returns);
        }
        TypedStatement::Match(match_stmt) => {
            resolve_in_expr(&mut match_stmt.scrutinee, type_registry, function_returns);
            for arm in &mut match_stmt.arms {
                if let Some(guard) = &mut arm.guard {
                    resolve_in_expr(guard, type_registry, function_returns);
                }
                resolve_in_expr(&mut arm.body, type_registry, function_returns);
            }
        }
        _ => {
            // Other statement types
        }
    }
}

/// The type of `path` when it names a variant of an enum in the
/// registry. One with type parameters gets no arguments here: they come
/// from the values and the context, which lowering sees.
fn variant_path_type(
    path: &zyntax_typed_ast::TypedPath,
    type_registry: &zyntax_typed_ast::TypeRegistry,
) -> Option<zyntax_typed_ast::type_registry::Type> {
    use zyntax_typed_ast::type_registry::{NullabilityKind, Type, TypeKind};
    let [owner, variant] = path.segments.as_slice() else {
        return None;
    };
    let def = type_registry.get_type_by_name(*owner)?;
    let TypeKind::Enum { variants } = &def.kind else {
        return None;
    };
    if !variants.iter().any(|v| v.name == *variant) {
        return None;
    }
    if !def.type_params.is_empty() {
        return Some(Type::Any);
    }
    Some(Type::Named {
        id: def.id,
        type_args: vec![],
        const_args: vec![],
        variance: vec![],
        nullability: NullabilityKind::NonNull,
    })
}

pub(crate) fn resolve_in_expr(
    expr: &mut zyntax_typed_ast::typed_ast::TypedNode<zyntax_typed_ast::typed_ast::TypedExpression>,
    type_registry: &zyntax_typed_ast::TypeRegistry,
    function_returns: &std::collections::HashMap<
        zyntax_typed_ast::InternedString,
        zyntax_typed_ast::type_registry::Type,
    >,
) {
    use zyntax_typed_ast::type_registry::Type;
    use zyntax_typed_ast::typed_ast::TypedExpression;

    // Resolve the expression's type annotation
    resolve_in_type(&mut expr.ty, type_registry);

    // Set when the MethodCall arm detects a static-method call
    // shape (`TypeName.method(...)`). Applied after the match
    // closes the borrow on `expr.node`.
    let mut rewrite_static_method_call: Option<(
        zyntax_typed_ast::InternedString,
        zyntax_typed_ast::InternedString,
        Type,
    )> = None;

    // Recursively resolve types in sub-expressions
    match &mut expr.node {
        TypedExpression::Binary(bin) => {
            resolve_in_expr(&mut bin.left, type_registry, function_returns);
            resolve_in_expr(&mut bin.right, type_registry, function_returns);
        }
        TypedExpression::Unary(un) => {
            resolve_in_expr(&mut un.operand, type_registry, function_returns);
        }
        TypedExpression::Call(call) => {
            // A generic call carries its instantiated result, not the template's return type.
            let instantiated = !call.type_args.is_empty()
                && !matches!(
                    expr.ty,
                    Type::Any
                        | Type::Unknown
                        | Type::Primitive(zyntax_typed_ast::PrimitiveType::Unit)
                );
            resolve_in_expr(&mut call.callee, type_registry, function_returns);
            for arg in &mut call.positional_args {
                resolve_in_expr(arg, type_registry, function_returns);
            }
            for named_arg in &mut call.named_args {
                resolve_in_expr(&mut named_arg.value, type_registry, function_returns);
            }

            // A call of an enum variant builds a value; lowering reads the
            // path to tell which.
            let variant = match &call.callee.node {
                TypedExpression::Path(path) => variant_path_type(path, type_registry),
                _ => None,
            };
            if let Some(ty) = variant {
                expr.ty = ty;
            }
            // If the callee is a Path expression (e.g., Tensor::arange), convert to Variable with mangled name
            else if let TypedExpression::Path(path) = &call.callee.node {
                // Convert path segments to mangled function name
                let segments: Vec<String> = path
                    .segments
                    .iter()
                    .filter_map(|s| s.resolve_global())
                    .collect();
                let mangled_name = segments.join("$"); // "Tensor$arange"
                let mangled_interned = zyntax_typed_ast::InternedString::new_global(&mangled_name);

                log::debug!(
                    "[RESOLVE_TYPES] Converting Path {:?} to Variable '{}'",
                    segments,
                    mangled_name
                );

                // Look up return type from function_returns using mangled name
                if let Some(return_type) = function_returns.get(&mangled_interned) {
                    let mut resolved_return_type = return_type.clone();
                    resolve_in_type(&mut resolved_return_type, type_registry);
                    if !instantiated && !matches!(resolved_return_type, Type::Any | Type::Unknown) {
                        expr.ty = resolved_return_type;
                        log::debug!(
                            "[RESOLVE_TYPES] Path call '{}' resolved to return type {:?}",
                            mangled_name,
                            expr.ty
                        );
                    }
                }

                // Convert Path to Variable so SSA can handle it
                call.callee.node = TypedExpression::Variable(mangled_interned);
            }
            // If the callee is a variable (function name), look up its return type
            else if let TypedExpression::Variable(func_name) = &call.callee.node {
                if let Some(return_type) = function_returns.get(func_name) {
                    let mut resolved_return_type = return_type.clone();
                    resolve_in_type(&mut resolved_return_type, type_registry);
                    if !instantiated && !matches!(resolved_return_type, Type::Any | Type::Unknown) {
                        expr.ty = resolved_return_type;
                    }
                }
            }
        }
        TypedExpression::Block(block) => {
            resolve_in_block(block, type_registry, function_returns);
        }
        TypedExpression::MethodCall(method_call) => {
            // Resolve receiver type
            resolve_in_expr(&mut method_call.receiver, type_registry, function_returns);

            // Resolve positional arguments
            for arg in &mut method_call.positional_args {
                resolve_in_expr(arg, type_registry, function_returns);
            }

            // Resolve named arguments
            for named_arg in &mut method_call.named_args {
                resolve_in_expr(&mut named_arg.value, type_registry, function_returns);
            }

            // Resolve type arguments
            for type_arg in &mut method_call.type_args {
                resolve_in_type(type_arg, type_registry);
            }

            // Try to resolve the return type of the method call.
            // For static calls (`Tensor.arange(...)` where the
            // receiver name is a registered type), rewrite the AST
            // shape from `MethodCall(Variable(TypeName), method)`
            // to `Call(Path([TypeName, method]))`. The downstream
            // Path → mangled-symbol resolution path then fires and
            // emits `$TypeName$method(...)`. ZynML's grammar uses
            // `.` for both instance method calls and static type-
            // qualified calls; this is where the disambiguation
            // happens.
            if let TypedExpression::Variable(type_name) = &method_call.receiver.node {
                // Heuristic: ZynML follows the convention that type
                // names are PascalCase and variables are
                // camelCase / snake_case. When the receiver
                // identifier starts with an uppercase letter, treat
                // it as a static method call (`TypeName.method`)
                // and rewrite into the Path form. The type may not
                // be registered yet at this pass — downstream
                // Path-based resolution uses the name string to
                // mangle `$TypeName$method`, so registry presence
                // isn't a precondition. A receiver of some other type
                // is a variable with a capital in its name.
                let holds_a_value = match &method_call.receiver.ty {
                    Type::Unknown
                    | Type::Any
                    | Type::Error
                    | Type::Unresolved(_)
                    | Type::TypeVar(_) => false,
                    Type::Extern { name, .. } => name != type_name,
                    Type::Named { id, .. } => type_registry
                        .get_type_by_id(*id)
                        .is_some_and(|def| def.name != *type_name),
                    _ => true,
                };
                let looks_like_type = type_name
                    .resolve_global()
                    .and_then(|s| s.chars().next())
                    .map(|c| c.is_ascii_uppercase())
                    .unwrap_or(false);
                if looks_like_type && !holds_a_value {
                    // Compute the return type up front so the
                    // rewrite below has it. Avoid borrowing
                    // `method_call` across the rewrite (which
                    // mutates `expr.node`).
                    let type_name = *type_name;
                    let method_name = method_call.method;
                    let mut return_type = Type::Any;
                    if let Some(type_def) = type_registry.get_type_by_name(type_name) {
                        for method in &type_def.methods {
                            if method.name == method_name {
                                return_type = method.return_type.clone();
                                resolve_in_type(&mut return_type, type_registry);
                                break;
                            }
                        }
                    }
                    rewrite_static_method_call = Some((type_name, method_name, return_type));
                }
            }
            // For instance method calls, we can try to resolve based on receiver type
            else if !matches!(method_call.receiver.ty, Type::Unknown) {
                // Get the receiver's type and look up the method
                let receiver_type = &method_call.receiver.ty;
                if let Type::Named { id, .. } = receiver_type {
                    if let Some(type_def) = type_registry.get_type_by_id(*id) {
                        let method_name = method_call.method;
                        for method in &type_def.methods {
                            if method.name == method_name {
                                let mut return_type = method.return_type.clone();
                                resolve_in_type(&mut return_type, type_registry);
                                expr.ty = return_type;
                                break;
                            }
                        }
                    }
                } else if let Type::Extern { name, .. } = receiver_type {
                    // For extern types, check if there's a type definition registered
                    if let Some(type_def) = type_registry.get_type_by_name(*name) {
                        let method_name = method_call.method;
                        for method in &type_def.methods {
                            if method.name == method_name {
                                let mut return_type = method.return_type.clone();
                                resolve_in_type(&mut return_type, type_registry);
                                expr.ty = return_type;
                                break;
                            }
                        }
                    }
                }
            }
        }
        TypedExpression::If(if_expr) => {
            resolve_in_expr(&mut if_expr.condition, type_registry, function_returns);
            resolve_in_expr(&mut if_expr.then_branch, type_registry, function_returns);
            resolve_in_expr(&mut if_expr.else_branch, type_registry, function_returns);
        }
        TypedExpression::Index(index) => {
            resolve_in_expr(&mut index.object, type_registry, function_returns);
            resolve_in_expr(&mut index.index, type_registry, function_returns);
        }
        TypedExpression::Field(field) => {
            resolve_in_expr(&mut field.object, type_registry, function_returns);
        }
        TypedExpression::Lambda(lambda) => {
            // Resolve parameter types if present
            for param in &mut lambda.params {
                if let Some(ty) = &mut param.ty {
                    resolve_in_type(ty, type_registry);
                }
            }
            // Resolve body
            match &mut lambda.body {
                zyntax_typed_ast::typed_ast::TypedLambdaBody::Expression(expr) => {
                    resolve_in_expr(expr, type_registry, function_returns);
                }
                zyntax_typed_ast::typed_ast::TypedLambdaBody::Block(block) => {
                    resolve_in_block(block, type_registry, function_returns);
                }
            }
        }
        TypedExpression::Match(match_expr) => {
            resolve_in_expr(&mut match_expr.scrutinee, type_registry, function_returns);
            for arm in &mut match_expr.arms {
                if let Some(guard) = &mut arm.guard {
                    resolve_in_expr(guard, type_registry, function_returns);
                }
                resolve_in_expr(&mut arm.body, type_registry, function_returns);
            }
        }
        TypedExpression::Array(elements) => {
            for elem in elements {
                resolve_in_expr(elem, type_registry, function_returns);
            }
        }
        TypedExpression::Tuple(elements) => {
            for elem in elements {
                resolve_in_expr(elem, type_registry, function_returns);
            }
        }
        TypedExpression::Struct(struct_lit) => {
            for field in &mut struct_lit.fields {
                resolve_in_expr(&mut field.value, type_registry, function_returns);
            }
        }
        TypedExpression::Path(path) => {
            if let Some(ty) = variant_path_type(path, type_registry) {
                expr.ty = ty;
            }
        }
        _ => {
            // Other expression types (Variable, Literal, etc.) don't need nested resolution
        }
    }

    // Apply the `TypeName.method(...)` → `Path([TypeName, method])`
    // rewrite collected by the MethodCall arm above. Has to happen
    // after the match closes the `&mut expr.node` borrow.
    if let Some((type_name, method_name, return_type)) = rewrite_static_method_call {
        if let TypedExpression::MethodCall(method_call) =
            std::mem::replace(&mut expr.node, TypedExpression::Variable(type_name))
        {
            // Special case: `Fiber.abort(x)` — the runtime stub
            // `krio_fiber_abort_with` takes `(variant, payload)`,
            // so we inject the variant tag based on the user
            // argument's typed-AST type. String → Message (1),
            // anything else → Custom (2). This rewrite runs before
            // the Path-to-mangled-name resolver, so by the time
            // SSA sees the Call it has the right arg count.
            let type_name_str = type_name.resolve_global().unwrap_or_default();
            let method_name_str = method_name.resolve_global().unwrap_or_default();
            let mut positional_args = method_call.positional_args;
            if type_name_str == "Fiber" && method_name_str == "abort" && positional_args.len() == 1
            {
                use zyntax_typed_ast::PrimitiveType;
                use zyntax_typed_ast::typed_ast::TypedLiteral;
                let user_arg = &positional_args[0];
                let is_string = matches!(user_arg.ty, Type::Primitive(PrimitiveType::String));
                let variant_tag: i128 = if is_string { 1 } else { 2 };
                let variant_node = zyntax_typed_ast::TypedNode {
                    node: TypedExpression::Literal(TypedLiteral::Integer(variant_tag)),
                    ty: Type::Primitive(PrimitiveType::I64),
                    span: user_arg.span,
                };
                positional_args.insert(0, variant_node);
            }

            let path_node = zyntax_typed_ast::TypedNode {
                node: TypedExpression::Path(zyntax_typed_ast::TypedPath {
                    segments: vec![type_name, method_name],
                }),
                ty: Type::Any,
                span: method_call.receiver.span,
            };
            expr.node = TypedExpression::Call(zyntax_typed_ast::TypedCall {
                callee: Box::new(path_node),
                positional_args,
                named_args: method_call.named_args,
                type_args: method_call.type_args,
            });
            expr.ty = return_type;

            log::debug!(
                "[RESOLVE_TYPES] Rewrote `{}.{}` as static path call",
                type_name.resolve_global().unwrap_or_default(),
                method_name.resolve_global().unwrap_or_default(),
            );
        }
    }
}

pub(crate) fn resolve_in_type(
    ty: &mut zyntax_typed_ast::type_registry::Type,
    type_registry: &zyntax_typed_ast::TypeRegistry,
) {
    use zyntax_typed_ast::type_registry::Type;

    match ty {
        Type::Unresolved(name) => {
            // First try type aliases
            if let Some(resolved) = type_registry.resolve_alias(*name) {
                log::debug!(
                    "Resolved type '{}' from alias to {:?}",
                    name.resolve_global().unwrap_or_default(),
                    resolved
                );
                *ty = resolved.clone();
            }
            // Then try looking up by name in the type definitions (for structs, enums, etc.)
            else if let Some(type_def) = type_registry.get_type_by_name(*name) {
                let resolved = Type::Named {
                    id: type_def.id,
                    type_args: vec![],
                    const_args: vec![],
                    variance: vec![],
                    nullability: zyntax_typed_ast::type_registry::NullabilityKind::NonNull,
                };
                log::debug!(
                    "Resolved type '{}' from Unresolved to Named({:?})",
                    name.resolve_global().unwrap_or_default(),
                    type_def.id
                );
                *ty = resolved;
            }
            // Finally, the primitives. The parser resolves no type names,
            // so `impl f64 { ... }` names its `self` type as a string and
            // it arrives here unresolved like any other.
            else if let Some(prim) = name
                .resolve_global()
                .and_then(|n| zyntax_typed_ast::PrimitiveType::from_type_name(&n))
            {
                *ty = Type::Primitive(prim);
            } else {
                log::warn!(
                    "Could not resolve type '{}'",
                    name.resolve_global().unwrap_or_default()
                );
            }
        }
        Type::Named { id, type_args, .. } => {
            for type_arg in type_args {
                resolve_in_type(type_arg, type_registry);
            }

            // Canonicalize Named IDs by name in case this ID came from a placeholder
            // registry entry created before imports/externs were merged.
            //
            // An id that already names a module keeps to that module, so a
            // type is never redirected to a same-named type from elsewhere;
            // an unqualified one is resolved against the scope.
            if let Some(type_def) = type_registry.get_type_by_id(*id) {
                let canonical = match type_def.module {
                    Some(module) => type_registry.get_type_in_module(Some(module), type_def.name),
                    None => type_registry.get_type_by_name(type_def.name),
                };
                if let Some(canonical) = canonical {
                    if canonical.id != *id {
                        *id = canonical.id;
                    }
                }
            }
        }
        // Recursively resolve nested types
        Type::Reference { ty: inner, .. } => {
            resolve_in_type(inner, type_registry);
        }
        Type::Array { element_type, .. } => {
            resolve_in_type(element_type, type_registry);
        }
        Type::Optional(inner) => {
            resolve_in_type(inner, type_registry);
        }
        Type::Result { ok_type, err_type } => {
            resolve_in_type(ok_type, type_registry);
            resolve_in_type(err_type, type_registry);
        }
        Type::Function {
            params,
            return_type,
            ..
        } => {
            for param in params {
                resolve_in_type(&mut param.ty, type_registry);
            }
            resolve_in_type(return_type, type_registry);
        }
        Type::Tuple(types) => {
            for t in types {
                resolve_in_type(t, type_registry);
            }
        }
        _ => {
            // Other types don't need resolution
        }
    }
}

/// Process extern declarations to register opaque types in the TypeRegistry
///
/// This scans the TypedProgram for Extern::Struct declarations (created by @opaque)
/// and registers them in the TypeRegistry so they can be resolved during type checking.
pub(crate) fn process_extern_declarations_mut(
    program: &zyntax_typed_ast::TypedProgram,
    type_registry: &mut zyntax_typed_ast::TypeRegistry,
) -> RuntimeResult<()> {
    use zyntax_typed_ast::TypeId;
    use zyntax_typed_ast::type_registry::{Type, TypeDefinition, TypeKind, TypeMetadata};
    use zyntax_typed_ast::typed_ast::{TypedDeclaration, TypedExtern};

    // Collect all extern struct declarations
    for decl in &program.declarations {
        if let TypedDeclaration::Extern(extern_decl) = &decl.node {
            if let TypedExtern::Struct(extern_struct) = extern_decl {
                // Create TypeDefinition for the extern/opaque type
                let type_id = TypeId::next();
                let type_def = TypeDefinition {
                    id: type_id,
                    module: None,
                    name: extern_struct.name,
                    kind: TypeKind::Atomic, // Extern types are atomic/opaque
                    type_params: vec![],
                    constraints: vec![],
                    fields: vec![],
                    methods: vec![],
                    constructors: vec![],
                    metadata: TypeMetadata::default(),
                    span: decl.span,
                };

                // Register the type definition
                type_registry.register_type(type_def);

                // ALSO register an alias mapping the name to Type::Extern
                // This allows the resolution pass to find the runtime name
                let extern_type = Type::Extern {
                    name: extern_struct.runtime_prefix,
                    layout: None,
                };
                type_registry.register_alias(extern_struct.name, extern_type);
            }
        }
    }

    Ok(())
}

/// Register struct types from TypedDeclaration::Class declarations
///
/// This processes struct definitions parsed by the grammar and registers them
/// in the TypeRegistry so they can be found during impl block processing.
pub(crate) fn register_struct_declarations(
    program: &zyntax_typed_ast::TypedProgram,
    type_registry: &mut zyntax_typed_ast::TypeRegistry,
) -> RuntimeResult<()> {
    use zyntax_typed_ast::TypeId;
    use zyntax_typed_ast::type_registry::{
        FieldDef, TypeDefinition, TypeKind, TypeMetadata, TypeParam, Variance,
    };
    use zyntax_typed_ast::typed_ast::TypedDeclaration;

    // Process all Class declarations (structs are represented as Class)
    for decl in &program.declarations {
        if let TypedDeclaration::Class(class_decl) = &decl.node {
            // Check if type is already registered
            // If it exists but has 0 fields and the new one has fields, update it
            // (generic types like List<T> may be pre-registered as placeholders without fields)
            let existing_id =
                if let Some(existing) = type_registry.get_type_by_name(class_decl.name) {
                    if existing.fields.is_empty() && !class_decl.fields.is_empty() {
                        Some(existing.id)
                    } else {
                        continue;
                    }
                } else {
                    None
                };

            // Convert TypedTypeParam to TypeParam
            let type_params: Vec<TypeParam> = class_decl
                .type_params
                .iter()
                .map(|tp| {
                    TypeParam {
                        name: tp.name,
                        bounds: vec![], // Simplified - could convert bounds if needed
                        variance: Variance::Invariant,
                        default: tp.default.clone(),
                        span: tp.span,
                        is_const: tp.is_const,
                        const_ty: tp.const_ty.clone(),
                    }
                })
                .collect();

            // Convert TypedField to FieldDef
            let fields: Vec<FieldDef> = class_decl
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

            // Create TypeDefinition for the struct
            // Use existing ID if updating a placeholder, otherwise generate new
            let type_id = existing_id.unwrap_or_else(TypeId::next);

            // Strict V1 reference-class lowering: a `@reference` annotation on
            // the struct declaration switches the type's runtime layout to
            // heap-allocated. The SSA builder consults
            // `TypeMetadata::is_reference` when lowering struct literals
            // and field accesses; the scalar_replace_alloc pass can later
            // collapse non-escaping allocations back to SSA registers.
            let is_reference = class_decl.annotations.iter().any(|ann| {
                ann.name
                    .resolve_global()
                    .as_deref()
                    .map(|n| n == "reference")
                    .unwrap_or(false)
            });

            let mut metadata = TypeMetadata::default();
            metadata.is_reference = is_reference;

            let type_def = TypeDefinition {
                id: type_id,
                module: None,
                name: class_decl.name,
                kind: TypeKind::Struct {
                    fields: fields.clone(),
                    is_tuple: false,
                },
                type_params,
                constraints: vec![],
                fields,
                methods: vec![],
                constructors: vec![],
                metadata,
                span: decl.span,
            };

            // Register the type
            type_registry.register_type(type_def);
        }
    }

    Ok(())
}

/// Register enum types from `TypedDeclaration::Enum` declarations.
/// Symmetric to [`register_struct_declarations`].
///
/// A use that comes before the declaration leaves a placeholder under
/// the name. The declaration fills that entry in and keeps its id, so
/// every earlier use names the enum. Any other type of the name stays.
pub(crate) fn register_enum_declarations(
    program: &zyntax_typed_ast::TypedProgram,
    type_registry: &mut zyntax_typed_ast::TypeRegistry,
) -> RuntimeResult<()> {
    use zyntax_typed_ast::TypeId;
    use zyntax_typed_ast::type_registry::{
        FieldDef, TypeDefinition, TypeKind, TypeMetadata, TypeParam, Variance, VariantDef,
        VariantFields, Visibility,
    };
    use zyntax_typed_ast::typed_ast::{TypedDeclaration, TypedVariantFields};

    for decl in &program.declarations {
        if let TypedDeclaration::Enum(enum_decl) = &decl.node {
            let placeholder = match type_registry.get_type_by_name(enum_decl.name) {
                Some(existing) if matches!(existing.kind, TypeKind::Atomic) => Some(existing.id),
                Some(_) => continue,
                None => None,
            };
            let type_id = match (&decl.ty, placeholder) {
                (_, Some(id)) => id,
                (zyntax_typed_ast::Type::Named { id, .. }, None) => *id,
                _ => TypeId::next(),
            };

            let variants: Vec<VariantDef> = enum_decl
                .variants
                .iter()
                .enumerate()
                .map(|(i, v)| {
                    let fields = match &v.fields {
                        TypedVariantFields::Unit => VariantFields::Unit,
                        TypedVariantFields::Tuple(types) => VariantFields::Tuple(types.clone()),
                        TypedVariantFields::Named(fields) => VariantFields::Named(
                            fields
                                .iter()
                                .map(|f| FieldDef {
                                    name: f.name,
                                    ty: f.ty.clone(),
                                    visibility: Visibility::Public,
                                    mutability: f.mutability.clone(),
                                    is_static: false,
                                    span: f.span,
                                    getter: None,
                                    setter: None,
                                    is_synthetic: false,
                                })
                                .collect(),
                        ),
                    };
                    VariantDef {
                        name: v.name,
                        fields,
                        discriminant: Some(i as i64),
                        span: v.span,
                    }
                })
                .collect();

            let type_params: Vec<TypeParam> = enum_decl
                .type_params
                .iter()
                .map(|param| TypeParam {
                    name: param.name,
                    bounds: vec![],
                    variance: Variance::Invariant,
                    default: param.default.clone(),
                    span: param.span,
                    is_const: param.is_const,
                    const_ty: param.const_ty.clone(),
                })
                .collect();

            let type_def = TypeDefinition {
                id: type_id,
                module: None,
                name: enum_decl.name,
                kind: TypeKind::Enum { variants },
                type_params,
                constraints: vec![],
                fields: vec![],
                methods: vec![],
                constructors: vec![],
                metadata: TypeMetadata::default(),
                span: decl.span,
            };
            type_registry.register_type(type_def);
        }
    }
    for decl in &program.declarations {
        if let TypedDeclaration::Enum(enum_decl) = &decl.node
            && let Some(def) = type_registry.get_type_by_name(enum_decl.name)
            && holds_itself(def.id, def, type_registry, &mut Vec::new())
        {
            return Err(RuntimeError::Execution(format!(
                "enum `{0}` holds a `{0}` by value, which has no finite size; hold it \
                 through a reference type or a list",
                enum_decl.name.as_str().unwrap_or("?")
            )));
        }
    }
    Ok(())
}

/// Whether a value of the type `def` contains one of the type `target`
/// inside its own storage.
fn holds_itself(
    target: zyntax_typed_ast::TypeId,
    def: &zyntax_typed_ast::TypeDefinition,
    type_registry: &zyntax_typed_ast::TypeRegistry,
    visited: &mut Vec<zyntax_typed_ast::TypeId>,
) -> bool {
    use zyntax_typed_ast::type_registry::{Type, TypeKind, VariantFields};

    // An object of a reference type is held by its address.
    if def.metadata.is_reference || visited.contains(&def.id) {
        return false;
    }
    visited.push(def.id);
    let mut held: Vec<&Type> = def.fields.iter().map(|f| &f.ty).collect();
    if let TypeKind::Enum { variants } = &def.kind {
        for variant in variants {
            match &variant.fields {
                VariantFields::Unit => {}
                VariantFields::Tuple(types) => held.extend(types),
                VariantFields::Named(fields) => held.extend(fields.iter().map(|f| &f.ty)),
            }
        }
    }
    while let Some(ty) = held.pop() {
        let inner = match ty {
            Type::Optional(inner) => {
                held.push(inner);
                continue;
            }
            Type::Result { ok_type, err_type } => {
                held.extend([&**ok_type, &**err_type]);
                continue;
            }
            Type::Tuple(types) => {
                held.extend(types);
                continue;
            }
            Type::Named { id, .. } => type_registry.get_type_by_id(*id),
            Type::Unresolved(name) => type_registry.get_type_by_name(*name),
            _ => None,
        };
        // A use before the declaration may name a placeholder entry.
        let inner = inner.and_then(|d| type_registry.get_type_by_name(d.name).or(Some(d)));
        if let Some(inner) = inner
            && (inner.id == target || holds_itself(target, inner, type_registry, visited))
        {
            return true;
        }
    }
    false
}

/// Run the full struct + enum decl-type registration pass.
/// Run on the program itself and on every module it imports.
pub(crate) fn register_decl_types(
    program: &zyntax_typed_ast::TypedProgram,
    type_registry: &mut zyntax_typed_ast::TypeRegistry,
) -> RuntimeResult<()> {
    register_struct_declarations(program, type_registry)?;
    register_enum_declarations(program, type_registry)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Snapshot, SnapshotBuilder};

    /// Two languages, each shipping a module called `prelude`.
    fn two_languages() -> SnapshotModules {
        let mut modules = SnapshotModules::new();
        for language in ["alpha", "beta"] {
            let bytes = SnapshotBuilder::new(language)
                .grammar(vec![0])
                .module("prelude", zyntax_typed_ast::TypedProgram::default())
                .expect("module")
                .encode()
                .expect("encode");
            let snapshot = Arc::new(Snapshot::load_owned(bytes).expect("load"));
            modules.insert((language.to_string(), "prelude".to_string()), snapshot);
        }
        modules
    }

    #[test]
    fn an_enum_declaration_fills_in_the_entry_an_earlier_use_made() {
        use zyntax_typed_ast::type_registry::{TypeKind, TypeMetadata, VariantFields};
        use zyntax_typed_ast::typed_ast::{
            TypedDeclaration, TypedEnum, TypedVariant, TypedVariantFields,
        };
        use zyntax_typed_ast::{
            InternedString, PrimitiveType, Span, Type, TypeRegistry, TypedNode, TypedProgram,
            Visibility,
        };

        let span = Span::new(0, 0);
        let name = InternedString::new_global("Shape");
        let payload = Type::Primitive(PrimitiveType::I64);
        let mut registry = TypeRegistry::new();
        let used_as = registry.register_atomic_type(name, TypeMetadata::default(), span);
        let mut program = TypedProgram::default();
        program.declarations.push(TypedNode::new(
            TypedDeclaration::Enum(TypedEnum {
                name,
                type_params: vec![],
                variants: vec![TypedVariant {
                    name: InternedString::new_global("Square"),
                    fields: TypedVariantFields::Tuple(vec![payload.clone()]),
                    discriminant: None,
                    span,
                }],
                visibility: Visibility::Public,
                span,
            }),
            Type::Never,
            span,
        ));

        register_enum_declarations(&program, &mut registry).expect("register");

        let declared = registry.get_type_by_name(name).expect("declared");
        assert_eq!(declared.id, used_as, "earlier uses keep naming the enum");
        let TypeKind::Enum { variants } = &declared.kind else {
            panic!("the declaration should replace the placeholder");
        };
        assert_eq!(variants[0].fields, VariantFields::Tuple(vec![payload]));
    }

    #[test]
    fn an_unqualified_import_resolves_in_its_own_language() {
        let modules = two_languages();
        // The same name, asked for from two languages, is two modules.
        let from_alpha = resolve_snapshot_module(&modules, Some("alpha"), None, "prelude")
            .expect("resolve")
            .expect("found");
        let from_beta = resolve_snapshot_module(&modules, Some("beta"), None, "prelude")
            .expect("resolve")
            .expect("found");
        assert_eq!(from_alpha.language(), "alpha");
        assert_eq!(from_beta.language(), "beta");
    }

    #[test]
    fn an_import_that_names_a_language_gets_that_one() {
        let modules = two_languages();
        let named = resolve_snapshot_module(&modules, Some("alpha"), Some("beta"), "prelude")
            .expect("resolve")
            .expect("found");
        assert_eq!(
            named.language(),
            "beta",
            "the language the import named wins over the one asking"
        );
    }

    #[test]
    fn a_language_that_installed_nothing_finds_nothing() {
        let modules = two_languages();
        assert!(
            resolve_snapshot_module(&modules, Some("gamma"), None, "prelude")
                .expect("resolve")
                .is_none(),
            "a module belongs to the language that installed it"
        );
        assert!(
            resolve_snapshot_module(&modules, Some("alpha"), None, "missing")
                .expect("resolve")
                .is_none()
        );
    }

    #[test]
    fn a_program_with_no_language_falls_through() {
        // A host that registered one language and never said which is
        // every host today, and its imports go to the flat resolvers
        // exactly as they did before.
        let modules = two_languages();
        assert!(
            resolve_snapshot_module(&modules, None, None, "prelude")
                .expect("resolve")
                .is_none()
        );
    }
}
