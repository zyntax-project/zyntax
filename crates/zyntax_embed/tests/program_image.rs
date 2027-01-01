//! A program compiled by one runtime runs in another set up like it,
//! without being lowered there.

use std::sync::{Arc, Mutex};
use zyntax_compiler::zrtl::*;
use zyntax_embed::{
    ImageCode, ProgramImage, Snapshot, SnapshotBuilder, TieredConfig, TieredRuntime,
};
use zyntax_typed_ast::typed_ast::{BinaryOp, TypedInitializer};
use zyntax_typed_ast::*;

static TEST: Mutex<()> = Mutex::new(());
static EVENTS: Mutex<Vec<i64>> = Mutex::new(Vec::new());
const SPAN: Span = Span::new(0, 0);
const RECORD: &str = "record_event";

extern "C" fn record(value: i64) {
    EVENTS.lock().unwrap().push(value);
}

/// What was recorded since the last call.
fn events() -> Vec<i64> {
    std::mem::take(&mut *EVENTS.lock().unwrap())
}

fn unit() -> Type {
    Type::Primitive(PrimitiveType::Unit)
}

fn name(text: &str) -> InternedString {
    InternedString::new_global(text)
}

fn declaration(node: TypedDeclaration) -> TypedNode<TypedDeclaration> {
    typed_node(node, unit(), SPAN)
}

fn integer(value: i64) -> TypedNode<TypedExpression> {
    typed_node(
        TypedExpression::Literal(TypedLiteral::Integer(value.into())),
        Type::Primitive(PrimitiveType::I64),
        SPAN,
    )
}

fn call(function: &str, args: Vec<TypedNode<TypedExpression>>) -> TypedNode<TypedStatement> {
    let call = TypedExpression::Call(TypedCall {
        callee: Box::new(typed_node(
            TypedExpression::Variable(name(function)),
            unit(),
            SPAN,
        )),
        positional_args: args,
        named_args: vec![],
        type_args: vec![],
    });
    typed_node(
        TypedStatement::Expression(Box::new(typed_node(call, unit(), SPAN))),
        unit(),
        SPAN,
    )
}

/// Records `left + right`.
fn record_sum(left: i64, right: i64) -> TypedNode<TypedStatement> {
    let sum = TypedExpression::Binary(TypedBinary {
        op: BinaryOp::Add,
        left: Box::new(integer(left)),
        right: Box::new(integer(right)),
    });
    call(
        RECORD,
        vec![typed_node(sum, Type::Primitive(PrimitiveType::I64), SPAN)],
    )
}

fn function(
    called: &str,
    statements: Vec<TypedNode<TypedStatement>>,
) -> TypedNode<TypedDeclaration> {
    declaration(TypedDeclaration::Function(TypedFunction {
        name: name(called),
        body: Some(TypedBlock {
            statements,
            span: SPAN,
        }),
        return_type: unit(),
        visibility: zyntax_typed_ast::Visibility::Public,
        ..Default::default()
    }))
}

/// A program of the extern the tests record through and `declarations`,
/// recording `at_start` as it loads.
fn program(at_start: i64, declarations: Vec<TypedNode<TypedDeclaration>>) -> TypedProgram {
    let mut p = TypedProgram {
        language: Some(name("script")),
        ..Default::default()
    };
    p.declarations
        .push(declaration(TypedDeclaration::Function(TypedFunction {
            name: name(RECORD),
            is_external: true,
            params: vec![TypedParameter::regular(
                name("n"),
                Type::Primitive(PrimitiveType::I64),
                Mutability::Immutable,
                SPAN,
            )],
            return_type: unit(),
            ..Default::default()
        })));
    p.declarations
        .push(declaration(TypedDeclaration::Initializer(
            TypedInitializer {
                body: TypedBlock {
                    statements: vec![call(RECORD, vec![integer(at_start)])],
                    span: SPAN,
                },
                annotations: vec![],
                module: None,
            },
        )));
    p.declarations.extend(declarations);
    p
}

fn importing(mut program: TypedProgram) -> TypedProgram {
    let import = TypedDeclaration::Import(TypedImport {
        module_path: vec![name("library")],
        language: None,
        items: vec![],
        span: SPAN,
    });
    program.declarations.insert(0, declaration(import));
    program
}

/// A library that records 1 as it loads, and 10 through `greet`.
fn library() -> Vec<u8> {
    let library = program(1, vec![function("greet", vec![record_sum(4, 6)])]);
    let hir =
        zyntax_embed::lower_for_snapshot("library", library.clone(), Default::default(), vec![])
            .unwrap();
    SnapshotBuilder::new("script")
        .module_lowered("library", library, &hir)
        .unwrap()
        .encode()
        .unwrap()
}

fn runtime(library: Option<&[u8]>) -> TieredRuntime {
    let mut r = TieredRuntime::new(TieredConfig::production()).unwrap();
    let mut params = [TypeTag::VOID; MAX_PARAMS];
    params[0] = TypeTag::new(
        TypeCategory::Int,
        PrimitiveSize::Bits64 as u16,
        TypeFlags::NONE,
    );
    r.register_function_typed(
        RECORD,
        record as *const u8,
        ZrtlSymbolSig {
            param_count: 1,
            flags: ZrtlSigFlags::EFFECTFUL,
            return_type: TypeTag::VOID,
            params,
        },
    );
    r.finalize_runtime_symbols().unwrap();
    // Decoded anew for each, as each process decodes its own.
    if let Some(library) = library {
        r.install_snapshot(Arc::new(Snapshot::load_owned(library.to_vec()).unwrap()))
            .unwrap();
    }
    r.declare_entry_points(["main"]);
    r.enter_only_through_entry_points();
    r
}

/// Records 2 as it loads; `main` records 10 through the library, then 7.
fn main_program() -> TypedProgram {
    importing(program(
        2,
        vec![function(
            "main",
            vec![call("greet", vec![]), record_sum(3, 4)],
        )],
    ))
}

#[test]
fn a_program_runs_where_it_was_not_lowered() {
    let _test = TEST.lock().unwrap_or_else(|e| e.into_inner());
    events();
    let library = library();
    let mut builder = runtime(Some(&library));
    let image = builder
        .program_image(
            main_program(),
            "main",
            &[("note", &b"kept"[..])],
            ImageCode::Whole,
        )
        .unwrap();
    builder.stop();
    assert!(events().is_empty(), "building a program does not run it");

    let image = ProgramImage::read(image.leak()).unwrap();
    assert_eq!(image.entry(), "main");
    assert_eq!(image.resource("note").unwrap(), Some(&b"kept"[..]));
    let mut r = runtime(Some(&library));
    r.load_program_image(&image).unwrap();
    assert_eq!(events(), [1, 2]);
    r.call_raw(image.entry(), &[]).unwrap();
    assert_eq!(events(), [10, 7]);

    // What the running program compiles links the library it holds.
    let joined = importing(program(
        3,
        vec![function("piece", vec![call("greet", vec![])])],
    ));
    r.join_typed_program(joined, &["piece"]).unwrap();
    assert_eq!(events(), [3], "the library starts once");
    r.call_raw("piece", &[]).unwrap();
    assert_eq!(events(), [10]);
    r.stop();
}

#[test]
fn a_program_without_its_entry_is_not_built() {
    let _test = TEST.lock().unwrap_or_else(|e| e.into_inner());
    let mut r = runtime(None);
    let error = r
        .program_image(
            program(1, vec![function("other", vec![])]),
            "main",
            &[],
            ImageCode::Whole,
        )
        .expect_err("nothing to enter it through");
    assert!(error.to_string().contains("main"), "{error}");
    r.stop();
}

#[test]
fn a_program_loads_only_into_a_runtime_like_its_own() {
    let _test = TEST.lock().unwrap_or_else(|e| e.into_inner());
    let library = library();
    let mut builder = runtime(Some(&library));
    let image = builder
        .program_image(main_program(), "main", &[], ImageCode::Whole)
        .unwrap();
    builder.stop();
    let image = ProgramImage::read(image.leak()).unwrap();

    let mut without_library = runtime(None);
    let error = without_library
        .load_program_image(&image)
        .expect_err("the library is missing");
    assert!(error.to_string().contains("library"), "{error}");
    without_library.stop();

    let mut busy = runtime(Some(&library));
    busy.load_program_image(&image).unwrap();
    assert!(busy.load_program_image(&image).is_err());
    busy.stop();
    events();
}
