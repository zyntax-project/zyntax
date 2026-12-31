#![cfg(feature = "cranelift-backend")]

//! Integer arithmetic happens at its own type on every tier: a result
//! wraps at the type's width, and an unsigned division, remainder or
//! right shift reads its operands unsigned. The operands are parameters,
//! so no fold decides a result before a backend sees it.

use std::sync::Arc;

use zyntax_compiler::hir::{HirFunction, HirId, HirModule};
use zyntax_compiler::{CompilationConfig, compile_to_hir};
use zyntax_typed_ast::type_registry::Mutability;
use zyntax_typed_ast::typed_ast::{TypedBinary, TypedBlock, TypedCast, TypedParameter};
use zyntax_typed_ast::{
    BinaryOp, CallingConvention, InternedString, PrimitiveType, Span, Type, TypeRegistry,
    TypedDeclaration, TypedExpression, TypedFunction, TypedNode, TypedProgram, TypedStatement,
    Visibility,
};

type Expr = TypedNode<TypedExpression>;

fn span() -> Span {
    Span::new(0, 10)
}

fn node<T>(inner: T, ty: Type) -> TypedNode<T> {
    TypedNode {
        node: inner,
        ty,
        span: span(),
    }
}

fn prim(p: PrimitiveType) -> Type {
    Type::Primitive(p)
}

fn bin(op: BinaryOp, l: Expr, r: Expr, ty: Type) -> Expr {
    node(
        TypedExpression::Binary(TypedBinary {
            op,
            left: Box::new(l),
            right: Box::new(r),
        }),
        ty,
    )
}

/// `name(x: ty, y: ty): i64` returns `x op y`, taken at `ty` and then
/// widened; called with `x` and `y` it returns `expected`.
struct Case {
    name: &'static str,
    ty: PrimitiveType,
    op: BinaryOp,
    x: i64,
    y: i64,
    expected: i64,
}

const fn case(
    name: &'static str,
    ty: PrimitiveType,
    op: BinaryOp,
    x: i64,
    y: i64,
    expected: i64,
) -> Case {
    Case {
        name,
        ty,
        op,
        x,
        y,
        expected,
    }
}

const CASES: [Case; 9] = [
    case("add_u8", PrimitiveType::U8, BinaryOp::Add, 250, 10, 4),
    case("sub_u8", PrimitiveType::U8, BinaryOp::Sub, 1, 2, 255),
    case("add_i8", PrimitiveType::I8, BinaryOp::Add, 120, 10, -126),
    case(
        "mul_u16",
        PrimitiveType::U16,
        BinaryOp::Mul,
        300,
        300,
        24464,
    ),
    case(
        "add_i32",
        PrimitiveType::I32,
        BinaryOp::Add,
        2147483647,
        1,
        -2147483648,
    ),
    case(
        "div_u32",
        PrimitiveType::U32,
        BinaryOp::Div,
        4000000000,
        2,
        2000000000,
    ),
    case(
        "rem_u32",
        PrimitiveType::U32,
        BinaryOp::Rem,
        4000000000,
        7,
        3,
    ),
    case(
        "shr_u32",
        PrimitiveType::U32,
        BinaryOp::Shr,
        4000000000,
        4,
        250000000,
    ),
    case(
        "div_u64",
        PrimitiveType::U64,
        BinaryOp::Div,
        -2,
        2,
        i64::MAX,
    ),
];

fn function(case: &Case) -> TypedNode<TypedDeclaration> {
    let param = |name: &str| {
        node(
            TypedExpression::Variable(InternedString::new_global(name)),
            prim(case.ty),
        )
    };
    let result = node(
        TypedExpression::Cast(TypedCast {
            expr: Box::new(bin(case.op, param("x"), param("y"), prim(case.ty))),
            target_type: prim(PrimitiveType::I64),
        }),
        prim(PrimitiveType::I64),
    );
    node(
        TypedDeclaration::Function(TypedFunction {
            name: InternedString::new_global(case.name),
            params: ["x", "y"]
                .iter()
                .map(|p| TypedParameter {
                    name: InternedString::new_global(p),
                    ty: prim(case.ty),
                    mutability: Mutability::Immutable,
                    ..Default::default()
                })
                .collect(),
            return_type: prim(PrimitiveType::I64),
            body: Some(TypedBlock {
                statements: vec![TypedNode::new(
                    TypedStatement::Return(Some(Box::new(result))),
                    Type::Never,
                    span(),
                )],
                span: span(),
            }),
            visibility: Visibility::Public,
            calling_convention: CallingConvention::Rust,
            ..Default::default()
        }),
        prim(PrimitiveType::Unit),
    )
}

fn module() -> HirModule {
    let mut program = TypedProgram {
        checker_interface: None,
        language: None,
        declarations: CASES.iter().map(function).collect(),
        span: span(),
        source_files: vec![],
        type_registry: TypeRegistry::new(),
    };
    compile_to_hir(
        &mut program,
        Arc::new(TypeRegistry::new()),
        CompilationConfig {
            opt_level: 0,
            debug_info: false,
            enable_monomorphization: true,
            memory_strategy: None,
            ..Default::default()
        },
    )
    .expect("the program lowers")
}

fn find(module: &HirModule, name: &str) -> HirId {
    module
        .functions
        .values()
        .find(|f: &&HirFunction| f.name.resolve_global().as_deref() == Some(name))
        .expect("the case is in the module")
        .id
}

/// Call the native entry `ptr` with the parameters `case` declares.
///
/// # Safety
/// `ptr` is the compiled entry of `case`.
unsafe fn call_native(case: &Case, ptr: *const u8) -> i64 {
    macro_rules! call {
        ($t:ty) => {{
            let f: extern "C" fn($t, $t) -> i64 = unsafe { std::mem::transmute(ptr) };
            f(case.x as $t, case.y as $t)
        }};
    }
    match case.ty {
        PrimitiveType::U8 => call!(u8),
        PrimitiveType::I8 => call!(i8),
        PrimitiveType::U16 => call!(u16),
        PrimitiveType::I32 => call!(i32),
        PrimitiveType::U32 => call!(u32),
        PrimitiveType::U64 => call!(u64),
        other => panic!("no entry type for {other:?}"),
    }
}

#[test]
fn arithmetic_keeps_its_type_on_cranelift() {
    use zyntax_compiler::cranelift_backend::CraneliftBackend;
    let module = module();
    let mut backend = CraneliftBackend::new().expect("backend");
    backend.compile_module(&module).expect("compile");
    backend.finalize_definitions().expect("finalize");
    for case in &CASES {
        let ptr = backend
            .get_function_ptr(find(&module, case.name))
            .expect("compiled");
        let got = unsafe { call_native(case, ptr) };
        assert_eq!(got, case.expected, "{}", case.name);
    }
}

#[test]
fn arithmetic_keeps_its_type_on_the_interpreter() {
    use zyntax_compiler::hir_interp::{HirInterpreter, value_from_i64_as, value_to_i64};
    let module = module();
    let mut interp = HirInterpreter::new();
    for case in &CASES {
        let ty = module.functions[&find(&module, case.name)].signature.params[0]
            .ty
            .clone();
        let v = interp
            .call(
                &module,
                case.name,
                vec![
                    value_from_i64_as(&ty, case.x),
                    value_from_i64_as(&ty, case.y),
                ],
            )
            .unwrap_or_else(|e| panic!("{}: {e:?}", case.name));
        assert_eq!(value_to_i64(&v), Some(case.expected), "{}", case.name);
    }
}

#[cfg(feature = "llvm-backend")]
#[test]
fn arithmetic_keeps_its_type_on_llvm() {
    use inkwell::context::Context;
    use zyntax_compiler::llvm_jit_backend::LLVMJitBackend;
    if zyntax_compiler::llvm_link::find_linker().is_err() {
        eprintln!("no system linker; skipping the LLVM leg");
        return;
    }
    let module = module();
    let context: &'static Context = Box::leak(Box::new(Context::create()));
    let mut backend = LLVMJitBackend::new(context).expect("backend");
    backend.compile_module(&module).expect("compile");
    for case in &CASES {
        let ptr = backend
            .get_function_pointer(find(&module, case.name))
            .expect("compiled");
        let got = unsafe { call_native(case, ptr) };
        assert_eq!(got, case.expected, "{}", case.name);
    }
}
