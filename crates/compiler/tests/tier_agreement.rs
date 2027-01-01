//! Operations whose result every tier has to agree on.

mod wasm_support;

use wasm_support::*;
use zyntax_compiler::hir::*;
use zyntax_compiler::hir_interp::{HirInterpreter, value_to_i64};

/// Run the last of `functions`, which takes nothing and returns an `i64`, on
/// every tier.
fn check(functions: Vec<HirFunction>, expected: i64) {
    let entry = functions.last().expect("an entry").id;
    check_module(module(functions), entry, expected);
}

fn check_module(module: HirModule, entry: HirId, expected: i64) {
    interpreted(&module, expected);
    #[cfg(feature = "cranelift-backend")]
    {
        use zyntax_compiler::cranelift_backend::CraneliftBackend;
        let mut backend = CraneliftBackend::new().expect("a backend");
        backend.compile_module(&module).expect("compile");
        backend.finalize_definitions().expect("finalize");
        let code = backend.get_function_ptr(entry).expect("compiled");
        // SAFETY: the entry takes nothing and returns an `i64`.
        let code: extern "C" fn() -> i64 = unsafe { std::mem::transmute(code) };
        assert_eq!(code(), expected, "Cranelift");
    }
    #[cfg(feature = "llvm-backend")]
    assert_eq!(llvm(&module, entry), expected, "LLVM");
    #[cfg(feature = "wasm-jit")]
    {
        use zyntax_compiler::wasm_backend::WasmProgram;
        let program = WasmProgram::standalone(&module, &[entry]).expect("compile");
        program.module.validate_full().expect("a valid module");
        if let Some(got) = run(&program.module.bytes, "{}", &[call("main", &[])]) {
            assert_eq!(got, [Outcome::Big(expected)], "WebAssembly");
        }
    }
    let _ = (entry, module);
}

#[cfg(feature = "llvm-backend")]
fn llvm(module: &HirModule, entry: HirId) -> i64 {
    let context = inkwell::context::Context::create();
    let mut backend =
        zyntax_compiler::llvm_jit_backend::LLVMJitBackend::new(&context).expect("a backend");
    backend.set_use_mcjit(true);
    backend.compile_module(module).expect("compile");
    let code = backend.get_function_pointer(entry).expect("compiled");
    // SAFETY: the entry takes nothing and returns an `i64`.
    let code: extern "C" fn() -> i64 = unsafe { std::mem::transmute(code) };
    code()
}

fn interpreted(module: &HirModule, expected: i64) {
    let got = HirInterpreter::new()
        .call(module, "main", vec![])
        .expect("interpret");
    assert_eq!(value_to_i64(&got), Some(expected), "interpreter");
}

fn main_function() -> Fun {
    Fun::new("main", &[], HirType::I64)
}

/// Check one operation on a constant of type `from`, whose result of type
/// `to` is brought to an `i64` by `widen`.
fn cast(op: CastOp, from: HirType, value: HirConstant, to: HirType, widen: CastOp, expected: i64) {
    let mut b = main_function();
    let value = b.constant(from, value);
    let mut value = b.cast(op, to.clone(), value);
    if to != HirType::I64 {
        value = b.cast(widen, HirType::I64, value);
    }
    b.ret(value);
    check(vec![b.finish()], expected);
}

#[test]
fn a_cast_and_not_the_type_says_how_an_integer_is_read() {
    use CastOp::*;
    use HirConstant as C;
    use HirType::*;
    cast(ZExt, I8, C::I8(-1), I64, ZExt, 255);
    cast(ZExt, I32, C::I32(-2), I64, ZExt, 0xffff_fffe);
    cast(SExt, U8, C::U8(200), I64, SExt, -56);
    cast(SExt, U8, C::U8(200), U16, ZExt, 0xffc8);
    cast(
        UiToFp,
        U64,
        C::U64(u64::MAX),
        F64,
        Bitcast,
        1.8446744073709552e19f64.to_bits() as i64,
    );
    cast(UiToFp, I8, C::I8(-1), F64, Bitcast, 255f64.to_bits() as i64);
    cast(
        SiToFp,
        U8,
        C::U8(255),
        F64,
        Bitcast,
        (-1f64).to_bits() as i64,
    );
}

#[test]
fn a_bitcast_keeps_the_bits_of_a_narrowed_float() {
    let mut b = main_function();
    let wide = b.constant(HirType::F64, HirConstant::F64(0.1));
    let narrow = b.cast(CastOp::FpTrunc, HirType::F32, wide);
    let bits = b.cast(CastOp::Bitcast, HirType::U32, narrow);
    let back = b.cast(CastOp::Bitcast, HirType::F32, bits);
    let bits = b.cast(CastOp::Bitcast, HirType::I32, back);
    let bits = b.cast(CastOp::SExt, HirType::I64, bits);
    b.ret(bits);
    check(vec![b.finish()], 0.1f32.to_bits() as i64);
}

#[test]
fn a_shift_counts_modulo_the_width_of_its_type() {
    use HirConstant as C;
    for (op, ty, value, amount, expected) in [
        (BinaryOp::Shl, HirType::I32, C::I32(3), C::I32(33), 6),
        (BinaryOp::Shr, HirType::I32, C::I32(-8), C::I32(34), -2),
        (BinaryOp::Shr, HirType::U16, C::U16(64), C::U16(17), 32),
        (BinaryOp::Shl, HirType::I8, C::I8(1), C::I8(15), -128),
    ] {
        on_arguments(op, ty, value, amount, expected);
    }
}

/// Check `op` on two arguments of a call, which no tier can fold, and on
/// two constants, folded and not.
fn on_arguments(op: BinaryOp, ty: HirType, left: HirConstant, right: HirConstant, expected: i64) {
    let signed = matches!(ty, HirType::I8 | HirType::I16 | HirType::I32 | HirType::I64);
    let widen = if signed { CastOp::SExt } else { CastOp::ZExt };
    let apply = |b: &mut Fun, left: HirId, right: HirId| {
        let result = b.bin(op, ty.clone(), left, right);
        let result = match ty {
            HirType::I64 => result,
            _ => b.cast(widen, HirType::I64, result),
        };
        b.ret(result);
    };
    let mut callee = Fun::new("callee", &[ty.clone(), ty.clone()], HirType::I64);
    let (l, r) = (callee.param(0), callee.param(1));
    apply(&mut callee, l, r);
    let mut caller = main_function();
    let l = caller.constant(ty.clone(), left.clone());
    let r = caller.constant(ty.clone(), right.clone());
    let result = caller.call(HirType::I64, HirCallable::Function(callee.id()), &[l, r]);
    caller.ret(result);
    check(vec![callee.finish(), caller.finish()], expected);

    let mut b = main_function();
    let (l, r) = (b.constant(ty.clone(), left), b.constant(ty.clone(), right));
    apply(&mut b, l, r);
    let plain = b.finish();
    let mut folded = plain.clone();
    zyntax_compiler::const_fold::fold_function(&mut folded);
    check(vec![plain], expected);
    check(vec![folded], expected);
}

/// The type says whether a division and a shift to the right read the sign.
#[test]
fn an_unsigned_type_divides_and_shifts_unsigned() {
    use HirConstant as C;
    use HirType::{I32, U8, U16, U32, U64};
    for (op, ty, left, right, expected) in [
        (
            BinaryOp::Shr,
            U32,
            C::U32(0x8000_0000),
            C::U32(4),
            0x0800_0000,
        ),
        (
            BinaryOp::Shr,
            I32,
            C::I32(i32::MIN),
            C::I32(4),
            -0x0800_0000,
        ),
        (BinaryOp::Shr, U64, C::U64(u64::MAX), C::U64(63), 1),
        (
            BinaryOp::Div,
            U32,
            C::U32(0xffff_fffe),
            C::U32(2),
            0x7fff_ffff,
        ),
        (BinaryOp::Div, I32, C::I32(-2), C::I32(2), -1),
        (BinaryOp::Div, U8, C::U8(200), C::U8(7), 28),
        (BinaryOp::Rem, U16, C::U16(65_535), C::U16(10), 5),
        (BinaryOp::Rem, U64, C::U64(u64::MAX), C::U64(10), 5),
    ] {
        on_arguments(op, ty, left, right, expected);
    }
}

/// An index into an array inside a struct steps over whole elements.
#[test]
fn an_index_steps_over_elements_at_any_depth() {
    let array = HirType::Array(std::sync::Arc::new(HirType::I32), 4);
    let ty = structure(&[HirType::I16, array]);
    let mut b = main_function();
    let slot = b.inst(ptr(ty.clone()), |result| HirInstruction::Alloca {
        result,
        ty: ty.clone(),
        count: None,
        align: 8,
    });
    let element = |b: &mut Fun, i: i32| {
        let indices = vec![b.i32(1), b.i32(i)];
        b.inst(ptr(HirType::I32), |result| HirInstruction::GetElementPtr {
            result,
            ty: ty.clone(),
            ptr: slot,
            indices,
        })
    };
    for i in 0..4 {
        let at = element(&mut b, i);
        let value = b.i32(100_000 * (i + 1));
        b.store(at, value);
    }
    let at = element(&mut b, 1);
    let second = b.load(HirType::I32, at);
    let second = b.cast(CastOp::SExt, HirType::I64, second);
    b.ret(second);
    check(vec![b.finish()], 200_000);
}

/// A function called by its address can hand back the storage of an
/// argument, which a change to the result leaves alone.
#[test]
fn a_change_to_a_result_leaves_the_argument() {
    let pair = structure(&[HirType::I64, HirType::I64]);
    let mut same = Fun::new("same", &[pair.clone()], pair.clone());
    let given = same.param(0);
    same.ret(given);

    let mut b = main_function();
    let (one, two, nine) = (b.i64(1), b.i64(2), b.i64(9));
    let base = b.undef(pair.clone());
    let base = b.insert(base, one, &[0]);
    let base = b.insert(base, two, &[1]);
    let to = HirType::Function(Box::new(HirFunctionType {
        params: vec![pair.clone()],
        returns: vec![pair.clone()],
        lifetime_params: vec![],
        is_variadic: false,
    }));
    let target = b.call(to, HirCallable::FuncRef(same.id()), &[]);
    let result = b.call(pair, HirCallable::Indirect(target), &[base]);
    let changed = b.insert(result, nine, &[0]);
    let first = b.extract(HirType::I64, base, &[0]);
    let other = b.extract(HirType::I64, changed, &[0]);
    let ten = b.i64(10);
    let first = b.bin(BinaryOp::Mul, HirType::I64, first, ten);
    let both = b.bin(BinaryOp::Add, HirType::I64, first, other);
    b.ret(both);
    check(vec![same.finish(), b.finish()], 19);
}

/// The value of a switch on `value` with two edges to one block of phis.
/// Cranelift has no form for such an edge.
fn switched(value: i8) -> i64 {
    let mut b = main_function();
    let scrutinee = b.constant(HirType::I8, HirConstant::I8(value));
    let (entry, join, other) = (b.entry(), b.block(), b.block());
    let (six, seven) = (b.i64(6), b.i64(7));
    b.end(HirTerminator::Switch {
        value: scrutinee,
        default: join,
        cases: vec![(HirConstant::I8(-1), other), (HirConstant::I8(2), join)],
    });
    let result = b.phi(join, HirType::I64);
    b.at(other);
    b.goto(join);
    b.incoming(result, six, entry);
    b.incoming(result, seven, other);
    b.at(join);
    b.ret(result);
    let main = b.id();
    let module = module(vec![b.finish()]);
    let got = HirInterpreter::new()
        .call(&module, "main", vec![])
        .expect("interpret");
    let got = value_to_i64(&got).expect("an integer");
    #[cfg(feature = "llvm-backend")]
    assert_eq!(llvm(&module, main), got, "LLVM");
    let _ = main;
    got
}

#[test]
fn a_switch_carries_values_to_the_phis_it_leads_to() {
    assert_eq!([2, 5, -1].map(switched), [6, 6, 7]);
}

/// A constant struct of one scalar is that scalar.
#[test]
fn a_constant_of_a_single_field_struct_is_its_field() {
    let wrapper = structure(&[HirType::I64]);
    let mut b = main_function();
    let constant = HirConstant::Struct(vec![HirConstant::I64(41)]);
    let whole = b.constant(wrapper, constant);
    let field = b.extract(HirType::I64, whole, &[0]);
    let one = b.i64(1);
    let sum = b.bin(BinaryOp::Add, HirType::I64, field, one);
    b.ret(sum);
    interpreted(&module(vec![b.finish()]), 42);
}

fn global(ty: HirType, initializer: HirConstant) -> HirGlobal {
    HirGlobal {
        id: HirId::new(),
        name: zyntax_typed_ast::InternedString::new_global("cell"),
        ty,
        initializer: Some(initializer),
        is_const: false,
        is_thread_local: false,
        linkage: Linkage::Private,
        visibility: Visibility::Default,
        error_flag: false,
    }
}

/// A global starts with the bytes of its initializer.
#[test]
fn a_global_starts_with_its_initializer() {
    use HirConstant as C;
    let inner = HirType::Array(std::sync::Arc::new(HirType::I16), 3);
    let record = structure(&[HirType::I8, inner, HirType::F64]);
    let initial = C::Struct(vec![
        C::I8(3),
        C::Array(vec![C::I16(1), C::I16(-500), C::I16(2)]),
        C::F64(0.5),
    ]);
    let (number, record_cell) = (
        global(HirType::I64, C::I64(40_000)),
        global(record.clone(), initial),
    );
    let mut b = main_function();
    let at = |b: &mut Fun, global: &HirGlobal| {
        let ty = ptr(global.ty.clone());
        b.f.create_value(ty, HirValueKind::Global(global.id))
    };
    let number_at = at(&mut b, &number);
    let held = b.load(HirType::I64, number_at);
    let record_at = at(&mut b, &record_cell);
    let indices = vec![b.i32(1), b.i32(1)];
    let second = b.inst(ptr(HirType::I16), |result| HirInstruction::GetElementPtr {
        result,
        ty: record.clone(),
        ptr: record_at,
        indices,
    });
    let second = b.load(HirType::I16, second);
    let second = b.cast(CastOp::SExt, HirType::I64, second);
    let indices = vec![b.i32(2)];
    let half = b.inst(ptr(HirType::F64), |result| HirInstruction::GetElementPtr {
        result,
        ty: record,
        ptr: record_at,
        indices,
    });
    let half = b.load(HirType::F64, half);
    let eight = b.constant(HirType::F64, C::F64(8.0));
    let four = b.bin(BinaryOp::FMul, HirType::F64, half, eight);
    let four = b.cast(CastOp::FpToSi, HirType::I64, four);
    let sum = b.bin(BinaryOp::Add, HirType::I64, held, second);
    let sum = b.bin(BinaryOp::Add, HirType::I64, sum, four);
    b.ret(sum);
    let entry = b.id();
    let mut module = module(vec![b.finish()]);
    module.globals.insert(number.id, number);
    module.globals.insert(record_cell.id, record_cell);
    check_module(module, entry, 39_504);
}

/// An initializer that holds an address is refused where nothing places it.
#[test]
fn an_initializer_holding_an_address_is_no_zero() {
    let name = zyntax_typed_ast::InternedString::new_global("text");
    let cell = global(
        structure(&[ptr(HirType::I8), HirType::I64]),
        HirConstant::Struct(vec![HirConstant::String(name), HirConstant::I64(1)]),
    );
    let mut b = main_function();
    let at =
        b.f.create_value(ptr(ptr(HirType::I8)), HirValueKind::Global(cell.id));
    let text = b.load(HirType::I64, at);
    b.ret(text);
    let mut module = module(vec![b.finish()]);
    module.globals.insert(cell.id, cell.clone());
    let result = HirInterpreter::new().call(&module, "main", vec![]);
    assert!(result.is_err(), "interpreter: {result:?}");
    #[cfg(feature = "cranelift-backend")]
    {
        use zyntax_compiler::cranelift_backend::CraneliftBackend;
        let mut backend = CraneliftBackend::new().expect("a backend");
        let result = backend.compile_global(cell.id, &cell);
        assert!(result.is_err(), "Cranelift");
    }
}
