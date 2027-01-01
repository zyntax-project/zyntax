//! Loaded for Lua lowering.

use super::*;

/// A chunk `load` compiles while the program runs, as a program of its
/// own: the chunk's function, and `lua$l<k>$init(env) -> Any`, which
/// registers the chunk's name for positions, takes the globals table
/// the chunk reads (the program's when `env` is nil) and returns the
/// chunk as a function value.
pub(crate) fn loaded_program(
    ast: &ast::Ast,
    source: &str,
    chunk_name: &str,
    index: i64,
    stripped: bool,
    library: &Library,
) -> Result<TypedProgram> {
    let (scopes, inferred) = loaded_types(ast, true);
    let references = NamedReferences::start();
    let lowered = loaded_declarations(
        &scopes, &inferred, ast, source, chunk_name, index, stripped, library,
    );
    let mut named = references.finish();
    // The running program has the entries for these, or gets them.
    for meta in SHARED_METAS {
        named.remove(&intern(meta.make));
    }
    let (mut declarations, registry) = lowered?;
    // The library's functions the chunk names, and no others: the rest
    // are already where the chunk will run.
    let mut import = library_import();
    if let TypedDeclaration::Import(i) = &mut import.node {
        i.items = named
            .into_iter()
            .map(|name| zyntax_typed_ast::typed_ast::TypedImportItem::Named { name, alias: None })
            .collect();
    }
    declarations.push(import);
    let span = Span::new(0, source.len());
    Ok(TypedProgram {
        checker_interface: None,
        declarations,
        language: Some(intern("lua")),
        span,
        source_files: vec![zyntax_typed_ast::source::SourceFile::new(
            chunk_name.to_string(),
            source.to_string(),
        )],
        type_registry: registry,
    })
}

/// The scopes and types of a chunk `load` compiles. `unseen` when it is
/// to run, where code it does not see shares its tables; without, they
/// say what the chunk itself puts in them.
pub(crate) fn loaded_types(ast: &ast::Ast, unseen: bool) -> (Scopes, Inferred) {
    let program = DebugMode::program();
    let mut scopes = crate::scope::resolve_loaded(ast, program.rebinds);
    scopes.dynamic_globals = true;
    scopes.len_meta = true;
    // What the program replaced before loading it holds here, and what
    // it replaces for the chunks after it.
    join_replaced(&mut scopes.replaced);
    if !program.on && !scopes.debug {
        scopes.prune_unused_functions();
    }
    // The chunk is a function value, called by whoever `load` gave it to.
    scopes.funcs[CHUNK.0 as usize].escapes = true;
    scopes.dynamic_code |= unseen;
    let inferred = types::infer(&scopes, ast, &types::Blind::default());
    (scopes, inferred)
}

/// The declarations of a loaded chunk: its functions and its `init`.
#[allow(clippy::too_many_arguments)]
pub(super) fn loaded_declarations(
    scopes: &Scopes,
    inferred: &Inferred,
    ast: &ast::Ast,
    source: &str,
    chunk_name: &str,
    index: i64,
    stripped: bool,
    library: &Library,
) -> Result<(
    Vec<TypedNode<TypedDeclaration>>,
    zyntax_typed_ast::TypeRegistry,
)> {
    let tag = format!("l{index}$");
    let env_var = intern_fmt(format_args!("lua$l{index}$env"));
    let mut declarations = Vec::new();
    // Its tables are plain: the program's hooks know nothing of a
    // chunk's shapes, and it defines none of its own.
    let mut registry = library.type_registry.clone();
    let mut hooks = Vec::new();
    // A chunk of a program that keeps its call stack keeps it too, and
    // a chunk that reaches the debug library has the chunks loaded
    // after it keep what it may ask of their functions.
    let debug = DebugMode::of(scopes).join(DebugMode::program());
    debug.remember();
    let (code_name, register) = chunk_module(
        scopes,
        inferred,
        ast,
        source,
        chunk_name,
        &tag,
        index,
        Some(env_var),
        false,
        library,
        false,
        &mut declarations,
        &mut hooks,
        &mut registry,
        debug,
        (chunk_name, chunk_name),
        stripped,
    )?;
    let span = Span::new(0, source.len());
    let env = intern("env");
    let mut statements = vec![expr_stmt(call(
        "zl_chunk_add",
        vec![
            string_literal(crate::source_bytes(chunk_name).into_owned(), span),
            int_lit(index, span),
        ],
        prim(PrimitiveType::Unit),
        span,
    ))];
    statements.extend(register);
    statements.push(assign(
        var(env_var, Type::Any, span),
        var(env, Type::Any, span),
        span,
    ));
    statements.extend(chunk_value(
        &code_name,
        index,
        debug.on,
        library.types.anys(),
        span,
    ));
    let init = typed_function(
        &format!("lua${tag}init"),
        vec![parameter(env, Type::Any, span)],
        Type::Any,
        statements,
        span,
    );
    declarations.push(TypedNode::new(
        TypedDeclaration::Function(init),
        Type::Unknown,
        span,
    ));
    Ok((declarations, registry))
}

/// The program's entries for the metatables its values share: one for
/// each that `named`, the library names the program refers to, says it
/// may look a method up through. What they call is added to `named`.
pub(super) fn shared_meta_entries(
    named: &mut HashSet<InternedString>,
) -> Vec<TypedNode<TypedDeclaration>> {
    let has = |name: &str| named.contains(&intern(name));
    let globals = has("zl_globals_table") || has("zl_globals_value");
    let wanted: Vec<&SharedMeta> = SHARED_METAS
        .iter()
        .filter(|m| globals || has(m.make) || has(&crate::library::stdlib::lib_table_fn(m.library)))
        .collect();
    wanted
        .into_iter()
        .map(|meta| {
            named.insert(intern(meta.make));
            shared_meta_entry(meta)
        })
        .collect()
}

/// `meta.entry() -> Any`: the metatable made.
fn shared_meta_entry(meta: &SharedMeta) -> TypedNode<TypedDeclaration> {
    let span = Span::new(0, 0);
    let entry = typed_function(
        meta.entry,
        Vec::new(),
        Type::Any,
        vec![ret(Some(call(meta.make, vec![], Type::Any, span)), span)],
        span,
    );
    TypedNode::new(TypedDeclaration::Function(entry), Type::Unknown, span)
}

/// A program of the one function that makes `meta`, which the host
/// joins to a program without it.
pub(crate) fn shared_meta_program(meta: &SharedMeta, library: &Library) -> TypedProgram {
    let mut import = library_import();
    if let TypedDeclaration::Import(i) = &mut import.node {
        i.items = vec![zyntax_typed_ast::typed_ast::TypedImportItem::Named {
            name: intern(meta.make),
            alias: None,
        }];
    }
    TypedProgram {
        checker_interface: None,
        declarations: vec![shared_meta_entry(meta), import],
        language: Some(intern("lua")),
        span: Span::new(0, 0),
        source_files: Vec::new(),
        type_registry: library.type_registry.clone(),
    }
}

/// A program of one function, `lua$error_text(err) -> Any`, entering
/// the library's text for an uncaught table error. Compiled by the host
/// only when such an error is reported, so no chunk reaches it.
pub(crate) fn error_text_program(library: &Library) -> TypedProgram {
    let span = Span::new(0, 0);
    let err = intern("err");
    let entry = typed_function(
        ERROR_TEXT_ENTRY,
        vec![parameter(err, Type::Any, span)],
        Type::Any,
        vec![ret(
            Some(call(
                library::ERROR_TEXT,
                vec![var(err, Type::Any, span)],
                Type::Any,
                span,
            )),
            span,
        )],
        span,
    );
    TypedProgram {
        checker_interface: None,
        declarations: vec![
            TypedNode::new(TypedDeclaration::Function(entry), Type::Unknown, span),
            library_import(),
        ],
        language: Some(intern("lua")),
        span,
        source_files: Vec::new(),
        type_registry: library.type_registry.clone(),
    }
}
