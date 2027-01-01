//! Addresses an interpreter with no native tier gives out: functions by
//! pointer, and the storage of globals.

mod wasm_support;

use wasm_support::*;
use zyntax_compiler::hir::*;
use zyntax_compiler::hir_interp::{HirInterpreter, InterpError};
use zyntax_compiler::value::ZyntaxValue;
use zyntax_typed_ast::InternedString;

/// `main(x)`, which calls `leaf` through its address for `2 * x`.
fn calls_through_a_pointer() -> HirModule {
    let mut leaf = Fun::new("leaf", &[HirType::I64], HirType::I64);
    let x = leaf.param(0);
    let two = leaf.i64(2);
    let twice = leaf.bin(BinaryOp::Mul, HirType::I64, x, two);
    leaf.ret(twice);
    let mut main = Fun::new("main", &[HirType::I64], HirType::I64);
    let x = main.param(0);
    let address = main.call(ptr(HirType::Void), HirCallable::FuncRef(leaf.id()), &[]);
    let result = main.call(HirType::I64, HirCallable::Indirect(address), &[x]);
    main.ret(result);
    module(vec![leaf.finish(), main.finish()])
}

/// Without a native tier the address of a function is its id, and a call
/// through it needs nothing from the host.
#[test]
fn a_call_through_a_pointer_reaches_the_function() {
    let module = calls_through_a_pointer();
    let result = HirInterpreter::new().call(&module, "main", vec![ZyntaxValue::Int(21)]);
    assert_eq!(result.expect("run"), ZyntaxValue::Int(42));
}

/// Beside native code an id is not an address, so the interpreter leaves
/// the call to that code.
#[test]
fn an_id_is_no_address_beside_native_code() {
    let module = calls_through_a_pointer();
    let mut interp = HirInterpreter::new();
    interp.set_native_fallback();
    let result = interp.call(&module, "main", vec![ZyntaxValue::Int(21)]);
    assert!(
        matches!(result, Err(InterpError::UnsupportedInstruction(_))),
        "{result:?}"
    );
}

/// A global starts with its initializer, and functions share its storage.
#[test]
fn a_global_starts_with_its_initializer() {
    let cell = HirGlobal {
        id: HirId::new(),
        name: InternedString::new_global("cell"),
        ty: HirType::I64,
        initializer: Some(HirConstant::I64(40)),
        is_const: false,
        is_thread_local: false,
        linkage: Linkage::Private,
        visibility: Visibility::Default,
        error_flag: false,
    };
    let mut bump = Fun::new("bump", &[], HirType::I64);
    let at = bump
        .f
        .create_value(ptr(HirType::I64), HirValueKind::Global(cell.id));
    let held = bump.load(HirType::I64, at);
    let one = bump.i64(1);
    let next = bump.bin(BinaryOp::Add, HirType::I64, held, one);
    bump.store(at, next);
    bump.ret(next);
    let mut main = Fun::new("main", &[], HirType::I64);
    main.call(HirType::I64, HirCallable::Function(bump.id()), &[]);
    let at = main
        .f
        .create_value(ptr(HirType::I64), HirValueKind::Global(cell.id));
    main.call(HirType::I64, HirCallable::Function(bump.id()), &[]);
    let held = main.load(HirType::I64, at);
    main.ret(held);
    let mut module = module(vec![bump.finish(), main.finish()]);
    module.globals.insert(cell.id, cell);
    let result = HirInterpreter::new().call(&module, "main", vec![]);
    assert_eq!(result.expect("run"), ZyntaxValue::Int(42));
}
