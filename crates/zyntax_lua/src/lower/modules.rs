//! Modules for Lua lowering.

use super::*;
use crate::scope::Replaced;
use std::sync::Mutex;

/// The library functions the running program may have replaced, for the
/// chunks it loads.
static REPLACED: Mutex<Option<Replaced>> = Mutex::new(None);

pub(super) fn remember_replaced(replaced: &Replaced) {
    *REPLACED.lock().unwrap_or_else(|e| e.into_inner()) = Some(replaced.clone());
}

/// What [`remember_replaced`] holds, for [`restore_replaced`] in another
/// process.
pub(crate) fn stored_replaced() -> Vec<u8> {
    REPLACED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .map_or_else(Vec::new, Replaced::stored)
}

pub(crate) fn restore_replaced(stored: &[u8]) -> std::result::Result<(), String> {
    if !stored.is_empty() {
        remember_replaced(&Replaced::restored(stored)?);
    }
    Ok(())
}

/// Join what the program may have replaced with what a loaded chunk may,
/// for it and for the chunks loaded after it.
pub(super) fn join_replaced(chunk: &mut Replaced) {
    let mut program = REPLACED.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(program) = program.as_ref() {
        chunk.join(program);
    }
    *program = Some(chunk.clone());
}

/// The files `require`d by name, transitively, each parsed once. A
/// name that is a standard library or has no file is left to
/// `require` at run time.
/// The files `require` names, loaded in turn, and whether every name
/// was found: one that was not is loaded while the program runs.
pub(super) fn load_required(first: &[String], main_file: &str) -> Result<(Vec<Loaded>, bool)> {
    let dir = std::path::Path::new(main_file)
        .parent()
        .map(|p| p.to_path_buf())
        .unwrap_or_default();
    let mut loaded: Vec<Loaded> = Vec::new();
    let mut queue: Vec<String> = first.to_vec();
    let mut seen: HashSet<String> = HashSet::default();
    let mut all_found = true;
    while let Some(name) = queue.pop() {
        if !seen.insert(name.clone())
            || crate::library::stdlib::LIBS.contains(&name.as_str())
            || name == "_G"
        {
            continue;
        }
        let relative = format!("{}.lua", name.replace('.', "/"));
        let path = dir.join(&relative);
        // A binary chunk is left to `require` at run time, which
        // reads it back.
        let read = std::fs::read(&path).ok();
        let Some(bytes) = read
            .as_deref()
            .map(crate::chunk_bytes)
            .filter(|b| !crate::is_binary(b))
        else {
            all_found = false;
            continue;
        };
        let text = crate::source_text(bytes);
        let file = path.display().to_string();
        // Positioned in the file it is in, not the program's.
        let (ast, source) = crate::parse_chunk(&text, crate::LOAD_LEVEL).map_err(|e| {
            Error::Rejected(crate::parse::SyntaxError {
                line: None,
                message: e.one_line(&file, &text),
                offset: 0,
            })
        })?;
        let source = source.into_owned();
        let scopes = crate::scope::resolve(&ast);
        queue.extend(scopes.requires.iter().cloned());
        loaded.push(Loaded {
            name,
            file,
            source,
            ast,
            scopes,
        });
    }
    Ok((loaded, all_found))
}

/// Whether `#` on a table may be a `__len` metamethod's value, of
/// any type: a source of the program names the metamethod, or code
/// the program loads while it runs might.
pub(super) fn len_meta_possible(
    source: &str,
    scopes: &Scopes,
    loaded: &[Loaded],
    all_found: bool,
) -> bool {
    let names_it = |s: &str| s.contains("__len");
    !all_found
        || scopes.dynamic_code
        || names_it(source)
        || loaded
            .iter()
            .any(|m| m.scopes.dynamic_code || names_it(&m.source))
}

/// The types of the main file and of those it requires, each typed with
/// what all of them do to tables they do not know.
pub(super) fn infer_files(
    scopes: &Scopes,
    ast: &ast::Ast,
    loaded: &[Loaded],
) -> (Inferred, Vec<Inferred>) {
    let mut blind = types::Blind::default();
    let mut main = types::infer(scopes, ast, &blind);
    let mut others: Vec<Inferred> = loaded
        .iter()
        .map(|m| types::infer(&m.scopes, &m.ast, &blind))
        .collect();
    while !loaded.is_empty() {
        let mut all = blind.clone();
        all.join(&main);
        for inferred in &others {
            all.join(inferred);
        }
        if all == blind {
            break;
        }
        blind = all;
        // A file no table of which leaves it is typed as it was.
        let stale = |inferred: &Inferred| {
            inferred.shapes.iter().any(|s| s.escapes) && !blind.known_to(inferred)
        };
        if stale(&main) {
            main = types::infer(scopes, ast, &blind);
        }
        for (m, inferred) in loaded.iter().zip(&mut others) {
            if stale(inferred) {
                *inferred = types::infer(&m.scopes, &m.ast, &blind);
            }
        }
    }
    (main, others)
}

pub(super) fn line_starts_of(source: &str) -> Vec<usize> {
    std::iter::once(0)
        .chain(source.match_indices('\n').map(|(i, _)| i + 1))
        .collect()
}

/// A module's variables and functions as declarations.
pub(super) fn declare(module: &Module<'_>, declarations: &mut Vec<TypedNode<TypedDeclaration>>) {
    for (name, ty) in module.module_vars.borrow().iter() {
        declarations.push(TypedNode::new(
            TypedDeclaration::Variable(TypedVariable {
                name: *name,
                ty: module.ir(*ty),
                mutability: Mutability::Mutable,
                initializer: None,
                visibility: Visibility::Public,
            }),
            Type::Unknown,
            Span::new(0, 0),
        ));
    }
    for f in module.functions.take() {
        let span = f.body.as_ref().map(|b| b.span).unwrap_or(Span::new(0, 0));
        declarations.push(TypedNode::new(
            TypedDeclaration::Function(f),
            Type::Unknown,
            span,
        ));
    }
}

/// A chunk besides the main one (a required file, a loaded string) as
/// a function `lua$<tag>chunk($varargs) -> Any` returning its values,
/// with a variadic record code `lua$<tag>chunk$fn` a program calls it
/// through. Its declarations are appended; the record code's name is
/// returned.
/// `env_var` names the chunk's environment when it has one of its
/// own; `own_env` says the chunk starts it as the globals table,
/// rather than being handed one.
#[allow(clippy::too_many_arguments)]
pub(super) fn chunk_module(
    scopes: &Scopes,
    inferred: &Inferred,
    ast: &ast::Ast,
    source: &str,
    file: &str,
    tag: &str,
    chunk_index: i64,
    env_var: Option<InternedString>,
    own_env: bool,
    library: &Library,
    slots: bool,
    declarations: &mut Vec<TypedNode<TypedDeclaration>>,
    hooks: &mut Vec<ShapeLayout>,
    registry: &mut zyntax_typed_ast::TypeRegistry,
    debug: DebugMode,
    debug_names: (&str, &str),
    stripped: bool,
) -> Result<(String, Option<St>)> {
    let mut module = Module {
        scopes,
        inferred,
        types: library.types.clone(),
        chunk: file,
        tag: tag.to_string(),
        chunk_index,
        env_var,
        line_starts: line_starts_of(source),
        stripped,
        fallible: Names(crate::fallible::FALLIBLE),
        reentrant: Names(crate::fallible::REENTRANT),
        raising: None,
        bounded: None,
        putting_off: None,
        functions: RefCell::new(Vec::new()),
        module_vars: RefCell::new(Vec::new()),
        assigned_vars: RefCell::new(HashSet::default()),
        facts: RefCell::new(HashMap::default()),
        fresh_classes: RefCell::new(HashMap::default()),
        fresh_fields: RefCell::new(HashMap::default()),
        argument_fields: RefCell::new(HashMap::default()),
        fresh_locals: RefCell::new(HashSet::default()),
        returns_first: RefCell::new(HashSet::default()),
        finders: RefCell::new(HashMap::default()),
        reentrant_helpers: RefCell::new(HashSet::default()),
        sorts: RefCell::new(HashMap::default()),
        debug: debug.info(),
        layouts: shape_layouts(inferred, chunk_index, slots),
        runs_once: false,
    };
    let span = Span::new(0, source.len());
    let lower = |module: &Module<'_>| -> Result<Vec<St>> {
        let mut main = Lowerer::new(module, CHUNK);
        main.returns = Returns::Dynamic;
        main.varargs = Some(intern("$varargs"));
        main.frames = module.debug.is_some();
        let mut statements = main.block(ast.nodes())?;
        if main.frames {
            statements.insert(0, main.debug_enter(CHUNK, span));
        }
        if main.entry_line {
            statements.insert(0, entry_line_save(span));
        }
        if let (Some(env), true) = (module.env_var, own_env) {
            statements.insert(
                0,
                assign(
                    var(env, Type::Any, span),
                    call("zl_globals_value", vec![], Type::Any, span),
                    span,
                ),
            );
        }
        if types::falls_through(ast.nodes()) {
            main.return_stmt(&[], span, &mut statements)?;
        }
        if main.frames {
            main.debug_function_records(CHUNK, 0, 0);
        }
        module.strip_line_restores(&mut statements);
        module.facts.borrow_mut().insert(
            CHUNK,
            RaiseFact {
                own: main.raised,
                checks_depth: false,
                dynamic: true,
                callees: main.raise_callees.clone(),
                tail_callees: main.tail_callees.clone(),
                tail_value: main.tail_value,
            },
        );
        Ok(statements)
    };
    lower(&module)?;
    let bounded = bounded_functions(&module.facts.borrow(), |f| {
        module.inferred.escaping.contains(&f) || module.scopes.func(f).escapes
    });
    let raising = raising_functions(&module.facts.borrow(), &bounded);
    module.putting_off = Some(functions_putting_off(&module.facts.borrow(), &bounded));
    module.bounded = Some(bounded);
    module.raising = Some(raising);
    module.functions.borrow_mut().clear();
    module.module_vars.borrow_mut().clear();
    module.facts.borrow_mut().clear();
    module.fresh_classes.borrow_mut().clear();
    module.fresh_fields.borrow_mut().clear();
    module.fresh_locals.borrow_mut().clear();
    module.returns_first.borrow_mut().clear();
    module.finders.borrow_mut().clear();
    module.reentrant_helpers.borrow_mut().clear();
    module.sorts.borrow_mut().clear();
    if let Some(debug) = &module.debug {
        debug.records.borrow_mut().clear();
        debug.sites.set(0);
    }
    let statements = lower(&module)?;
    let chunk_name = format!("lua${tag}chunk");
    let code_name = format!("{chunk_name}$fn");
    module.functions.borrow_mut().push(typed_function(
        &chunk_name,
        vec![parameter(intern("$varargs"), module.anys(), span)],
        Type::Any,
        statements,
        span,
    ));
    // Its record code: a variadic taking the packed arguments.
    module.functions.borrow_mut().push(typed_function(
        &code_name,
        vec![
            parameter(intern("env"), module.anys(), span),
            parameter(intern("packed"), Type::Any, span),
        ],
        Type::Any,
        vec![ret(
            Some(call(
                &chunk_name,
                vec![call(
                    "zl_values",
                    vec![var(intern("packed"), Type::Any, span)],
                    module.anys(),
                    span,
                )],
                Type::Any,
                span,
            )),
            span,
        )],
        span,
    ));
    let register = module
        .debug
        .is_some()
        .then(|| debug_register(&module, debug_names, span));
    if let Some(env) = env_var {
        module.declare_module_var(env, Ty::Any);
    }
    declare(&module, declarations);
    module.declare_shapes(declarations, registry, hooks);
    Ok((code_name, register))
}
