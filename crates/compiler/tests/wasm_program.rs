//! Whole call graphs as WebAssembly: each program is compiled into one
//! module, run in an engine, and held to what the interpreter or the
//! arithmetic itself gives.

#![cfg(feature = "wasm-jit")]

mod wasm_support;

use std::collections::HashMap;
use wasm_support::*;
use zyntax_compiler::hir::*;
use zyntax_compiler::hir_interp::HirInterpreter;
use zyntax_compiler::value::ZyntaxValue;
use zyntax_compiler::wasm_backend::{WasmEmitError, WasmHost, WasmProgram};
use zyntax_typed_ast::{InternedString, TypeId};

const NO_IMPORTS: &str = "{}";

fn id_of(module: &HirModule, name: &str) -> HirId {
    module
        .functions
        .values()
        .find(|f| f.name.resolve_global().as_deref() == Some(name))
        .expect("a function of that name")
        .id
}

fn compile(module: &HirModule, entries: &[&str]) -> WasmProgram {
    let entries: Vec<HirId> = entries.iter().map(|name| id_of(module, name)).collect();
    let program = WasmProgram::standalone(module, &entries).expect("compile");
    program.module.validate_full().expect("valid module");
    program
}

fn refusal(module: &HirModule, entry: &str) -> String {
    match WasmProgram::standalone(module, &[id_of(module, entry)]) {
        Ok(_) => panic!("`{entry}` was compiled"),
        Err(WasmEmitError::Unsupported(why)) => why,
        Err(other) => panic!("not a refusal: {other}"),
    }
}

/// Run `calls` against `module`, whose exports are the names called.
fn outcomes(module: &HirModule, imports: &str, calls: &[Call]) -> Option<Vec<Outcome>> {
    let mut entries: Vec<&str> = calls.iter().map(|c| c.export.as_str()).collect();
    entries.sort_unstable();
    entries.dedup();
    let program = compile(module, &entries);
    run(&program.module.bytes, imports, calls)
}

/// Hold the module to the interpreter on every row of arguments.
fn agree(module: &HirModule, name: &str, rows: &[Vec<Arg>]) {
    let calls: Vec<Call> = rows.iter().map(|row| call(name, row)).collect();
    let Some(got) = outcomes(module, NO_IMPORTS, &calls) else {
        return;
    };
    let returns = module.functions[&id_of(module, name)]
        .signature
        .returns
        .first()
        .cloned()
        .unwrap_or(HirType::Void);
    for (row, got) in rows.iter().zip(got) {
        let args = row
            .iter()
            .map(|arg| match arg {
                Arg::I32(v) => ZyntaxValue::Int(*v as i64),
                Arg::I64(v) => ZyntaxValue::Int(*v),
                Arg::F64(v) => ZyntaxValue::Float(*v),
            })
            .collect();
        let expected = HirInterpreter::new()
            .call(module, name, args)
            .expect("interpret");
        assert!(
            got.agrees(&expected, &returns),
            "{name}({row:?}): module {got:?}, interpreter {expected:?}"
        );
    }
}

fn longs(values: &[i64]) -> Vec<Arg> {
    values.iter().map(|v| Arg::I64(*v)).collect()
}

fn global(ty: HirType, initializer: Option<HirConstant>) -> HirGlobal {
    HirGlobal {
        id: HirId::new(),
        name: InternedString::new_global("g"),
        ty,
        initializer,
        is_const: false,
        is_thread_local: false,
        linkage: Linkage::Private,
        visibility: Visibility::Default,
        error_flag: false,
    }
}

/// The address of a global.
fn global_value(b: &mut Fun, global: &HirGlobal) -> HirId {
    b.f.create_value(ptr(global.ty.clone()), HirValueKind::Global(global.id))
}

/// Runs of `name` whose parameters and result are plain numbers.
fn numbers(module: &HirModule, calls: &[Call], expected: &[Outcome]) {
    let Some(got) = outcomes(module, NO_IMPORTS, calls) else {
        return;
    };
    for ((call, got), expected) in calls.iter().zip(got).zip(expected) {
        assert_eq!(got, *expected, "{}({:?})", call.export, call.args);
    }
}

fn number(value: f64) -> Outcome {
    Outcome::Number(value.to_bits())
}

// ----- calls -----

/// Naive Fibonacci numbers, two calls of itself.
fn fib() -> HirFunction {
    let mut b = Fun::new("fib", &[HirType::I64], HirType::I64);
    let (n, me) = (b.param(0), b.id());
    let (one, two) = (b.i64(1), b.i64(2));
    let small = b.block();
    let large = b.block();
    let less = b.bin(BinaryOp::Lt, HirType::Bool, n, two);
    b.branch(less, small, large);
    b.at(small);
    b.ret(n);
    b.at(large);
    let a = b.bin(BinaryOp::Sub, HirType::I64, n, one);
    let a = b.call(HirType::I64, HirCallable::Function(me), &[a]);
    let c = b.bin(BinaryOp::Sub, HirType::I64, n, two);
    let c = b.call(HirType::I64, HirCallable::Function(me), &[c]);
    let sum = b.bin(BinaryOp::Add, HirType::I64, a, c);
    b.ret(sum);
    b.finish()
}

#[test]
fn a_function_calls_itself_directly() {
    let module = module(vec![fib()]);
    agree(&module, "fib", &[longs(&[0]), longs(&[1]), longs(&[17])]);
    let program = compile(&module, &["fib"]);
    let text = wasmprinter::print_bytes(&program.module.bytes).expect("print");
    assert!(program.imports.is_empty(), "{:?}", program.imports);
    assert!(!text.contains("call_indirect"), "{text}");
    assert!(!text.contains("br_table"), "{text}");
}

/// `add(x, 1)` in `ty`, reached through a second function.
fn through_a_call(name: &str, ty: HirType, one: HirConstant) -> [HirFunction; 2] {
    let mut inner = Fun::new(&format!("{name}_inner"), &[ty.clone()], ty.clone());
    let one = inner.constant(ty.clone(), one);
    let x = inner.param(0);
    let sum = inner.bin(BinaryOp::Add, ty.clone(), x, one);
    inner.ret(sum);
    let mut outer = Fun::new(name, &[ty.clone()], ty.clone());
    let x = outer.param(0);
    let result = outer.call(ty, HirCallable::Function(inner.id()), &[x]);
    outer.ret(result);
    [inner.finish(), outer.finish()]
}

#[test]
fn every_scalar_crosses_a_call_and_wraps_in_its_own_width() {
    use HirConstant as C;
    let mut functions = Vec::new();
    for (name, ty, one) in [
        ("i8", HirType::I8, C::I8(1)),
        ("u8", HirType::U8, C::U8(1)),
        ("i16", HirType::I16, C::I16(1)),
        ("u16", HirType::U16, C::U16(1)),
        ("i32", HirType::I32, C::I32(1)),
        ("u32", HirType::U32, C::U32(1)),
        ("i64", HirType::I64, C::I64(1)),
        ("u64", HirType::U64, C::U64(1)),
        ("f32", HirType::F32, C::F32(1.0)),
        ("f64", HirType::F64, C::F64(1.0)),
    ] {
        functions.extend(through_a_call(name, ty, one));
    }
    let module = module(functions);
    numbers(
        &module,
        &[
            call("i8", &[Arg::I32(127)]),
            call("u8", &[Arg::I32(255)]),
            call("i16", &[Arg::I32(32767)]),
            call("u16", &[Arg::I32(65535)]),
            call("i32", &[Arg::I32(i32::MAX)]),
            call("u32", &[Arg::I32(-1)]),
            call("i64", &[Arg::I64(i64::MAX)]),
            call("u64", &[Arg::I64(-1)]),
            call("f32", &[Arg::F64(0.5)]),
            call("f64", &[Arg::F64(-0.25)]),
        ],
        &[
            number(-128.0),
            number(0.0),
            number(-32768.0),
            number(0.0),
            number(i32::MIN as f64),
            number(0.0),
            Outcome::Big(i64::MIN),
            Outcome::Big(0),
            number(1.5),
            number(0.75),
        ],
    );
}

#[test]
fn a_call_through_a_pointer_converts_to_what_the_callee_takes() {
    let mut half = Fun::new("half", &[HirType::I32, HirType::F64], HirType::F64);
    let (n, x) = (half.param(0), half.param(1));
    let n = half.cast(CastOp::SiToFp, HirType::F64, n);
    let sum = half.bin(BinaryOp::FAdd, HirType::F64, n, x);
    half.ret(sum);

    let mut b = Fun::new("pick", &[HirType::I64, HirType::F64], HirType::F64);
    let (n, x) = (b.param(0), b.param(1));
    let address = b.call(ptr(HirType::Void), HirCallable::FuncRef(half.id()), &[]);
    // The argument is wider here than the parameter it reaches.
    let result = b.inst(HirType::F64, |result| HirInstruction::IndirectCall {
        result: Some(result),
        func_ptr: address,
        args: vec![n, x],
        return_ty: HirType::F64,
    });
    b.ret(result);
    let module = module(vec![half.finish(), b.finish()]);
    numbers(
        &module,
        &[
            call("pick", &[Arg::I64(-3), Arg::F64(0.5)]),
            call("pick", &[Arg::I64(8), Arg::F64(0.25)]),
        ],
        &[number(-2.5), number(8.25)],
    );
}

/// A program that takes the address of no function can still be handed one.
#[test]
fn a_call_through_a_pointer_that_is_no_function_traps() {
    let mut b = Fun::new("through", &[ptr(HirType::Void)], HirType::I64);
    let target = b.param(0);
    let result = b.call(HirType::I64, HirCallable::Indirect(target), &[]);
    b.ret(result);
    let module = module(vec![b.finish()]);
    let calls = [call("through", &[Arg::I32(0)])];
    if let Some(got) = outcomes(&module, NO_IMPORTS, &calls) {
        assert!(matches!(got[0], Outcome::Trap(_)), "{:?}", got[0]);
    }
}

#[test]
fn a_trait_method_is_found_through_the_vtable() {
    let method = |name: &str, factor: i64| {
        let mut m = Fun::new(name, &[ptr(HirType::I64), HirType::I64], HirType::I64);
        let (me, by) = (m.param(0), m.param(1));
        let held = m.load(HirType::I64, me);
        let factor = m.i64(factor);
        let scaled = m.bin(BinaryOp::Mul, HirType::I64, held, factor);
        let sum = m.bin(BinaryOp::Add, HirType::I64, scaled, by);
        m.ret(sum);
        m.finish()
    };
    let methods = [method("first", 10), method("second", 100)];
    let sig = HirMethodSignature {
        name: InternedString::new_global("m"),
        params: vec![HirType::I64],
        return_type: HirType::I64,
        is_static: false,
        is_async: false,
    };
    let table = HirVTable {
        id: HirId::new(),
        trait_id: TypeId::next(),
        for_type: HirType::I64,
        methods: methods
            .iter()
            .map(|m| HirVTableEntry {
                method_name: m.name,
                function_id: m.id,
                signature: sig.clone(),
            })
            .collect(),
    };
    let trait_id = table.trait_id;
    let vtable = global(
        ptr(HirType::Void),
        Some(HirConstant::VTable(Box::new(table))),
    );

    let mut b = Fun::new("dynamic", &[HirType::I64, HirType::I64], HirType::I64);
    let (held, by) = (b.param(0), b.param(1));
    let slot = b.inst(ptr(HirType::I64), |result| HirInstruction::Alloca {
        result,
        ty: HirType::I64,
        count: None,
        align: 8,
    });
    b.store(slot, held);
    let object_ty = HirType::TraitObject {
        trait_id,
        vtable: None,
    };
    let object = b.inst(object_ty, |result| HirInstruction::CreateTraitObject {
        result,
        trait_id,
        data_ptr: slot,
        vtable_id: vtable.id,
    });
    let result = b.inst(HirType::I64, |result| HirInstruction::TraitMethodCall {
        result: Some(result),
        trait_object: object,
        method_index: 1,
        method_sig: sig,
        args: vec![by],
        return_ty: HirType::I64,
    });
    b.ret(result);
    let [first, second] = methods;
    let mut module = module(vec![first, second, b.finish()]);
    module.globals.insert(vtable.id, vtable);
    numbers(
        &module,
        &[call("dynamic", &longs(&[7, 5]))],
        &[Outcome::Big(705)],
    );
}

#[test]
fn a_runtime_symbol_is_an_import_with_its_own_types() {
    let mut b = Fun::new("ask", &[HirType::I32, HirType::F64], HirType::F64);
    let (n, x) = (b.param(0), b.param(1));
    let answer = b.call(HirType::F64, HirCallable::Symbol("blend".into()), &[n, x]);
    b.ret(answer);
    let module = module(vec![b.finish()]);
    let program = compile(&module, &["ask"]);
    let names: Vec<&str> = program.imports.iter().map(|i| i.name.as_str()).collect();
    assert_eq!(names, ["blend"]);
    assert_eq!(program.imports[0].module, "env");
    let calls = [call("ask", &[Arg::I32(-4), Arg::F64(0.5)])];
    let imports = "{ env: { blend: (n, x) => n * x } }";
    if let Some(got) = run(&program.module.bytes, imports, &calls) {
        assert_eq!(got, [number(-2.0)]);
    }
}

// ----- arithmetic -----

/// `op` on two values of type `ty`.
fn operation(name: &str, op: BinaryOp, ty: HirType, returns: HirType) -> HirFunction {
    let mut b = Fun::new(name, &[ty.clone(), ty], returns.clone());
    let (l, r) = (b.param(0), b.param(1));
    let result = b.bin(op, returns, l, r);
    b.ret(result);
    b.finish()
}

#[test]
fn unsigned_operations_read_the_top_bit_as_a_digit() {
    let (u32t, u64t) = (HirType::U32, HirType::U64);
    let bool_t = HirType::Bool;
    let module = module(vec![
        operation("div32", BinaryOp::Div, u32t.clone(), u32t.clone()),
        operation("rem32", BinaryOp::Rem, u32t.clone(), u32t.clone()),
        operation("shr32", BinaryOp::Shr, u32t.clone(), u32t.clone()),
        operation("lt32", BinaryOp::Lt, u32t, bool_t.clone()),
        operation("div64", BinaryOp::Div, u64t.clone(), u64t.clone()),
        operation("shr64", BinaryOp::Shr, u64t.clone(), u64t.clone()),
        operation("ge64", BinaryOp::Ge, u64t, bool_t),
    ]);
    let top = u32::MAX - 9;
    let row32 = |name, r: i32| call(name, &[Arg::I32(top as i32), Arg::I32(r)]);
    let row64 = |name, r| call(name, &longs(&[-10, r]));
    numbers(
        &module,
        &[
            row32("div32", 10),
            row32("rem32", 1000),
            row32("shr32", 4),
            row32("lt32", 5),
            row64("div64", 10),
            row64("shr64", 4),
            row64("ge64", 5),
        ],
        &[
            number((top / 10) as f64),
            number((top % 1000) as f64),
            number((top >> 4) as f64),
            number(0.0),
            Outcome::Big(((-10i64 as u64) / 10) as i64),
            Outcome::Big(((-10i64 as u64) >> 4) as i64),
            number(1.0),
        ],
    );
}

#[test]
fn a_narrow_shift_takes_its_amount_modulo_its_width() {
    let module = module(vec![
        operation("shl8", BinaryOp::Shl, HirType::U8, HirType::U8),
        operation("sar8", BinaryOp::Shr, HirType::I8, HirType::I8),
    ]);
    numbers(
        &module,
        &[
            call("shl8", &[Arg::I32(3), Arg::I32(9)]),
            call("shl8", &[Arg::I32(0x81), Arg::I32(1)]),
            call("sar8", &[Arg::I32(-128), Arg::I32(3)]),
        ],
        &[number(6.0), number(2.0), number(-16.0)],
    );
}

#[test]
fn casts_change_the_form_and_keep_the_value() {
    let convert = |name: &str, op: CastOp, from: HirType, to: HirType| {
        let mut b = Fun::new(name, &[from], to.clone());
        let x = b.param(0);
        let result = b.cast(op, to, x);
        b.ret(result);
        b.finish()
    };
    let module = module(vec![
        convert("trunc", CastOp::Trunc, HirType::I64, HirType::I8),
        convert("zext", CastOp::ZExt, HirType::I8, HirType::I64),
        convert("sext", CastOp::SExt, HirType::I8, HirType::I64),
        convert("to_i64", CastOp::FpToSi, HirType::F64, HirType::I64),
        convert("to_u8", CastOp::FpToUi, HirType::F64, HirType::U8),
        convert("from_u64", CastOp::UiToFp, HirType::U64, HirType::F64),
        convert("bits", CastOp::Bitcast, HirType::F64, HirType::I64),
        convert("narrow", CastOp::FpTrunc, HirType::F64, HirType::F32),
    ]);
    numbers(
        &module,
        &[
            call("trunc", &[Arg::I64(0x1_80)]),
            call("zext", &[Arg::I32(-1)]),
            call("sext", &[Arg::I32(-1)]),
            call("to_i64", &[Arg::F64(-2.9)]),
            call("to_i64", &[Arg::F64(1e300)]),
            call("to_i64", &[Arg::F64(f64::NAN)]),
            call("to_u8", &[Arg::F64(300.0)]),
            call("to_u8", &[Arg::F64(-3.0)]),
            call("from_u64", &[Arg::I64(-1)]),
            call("bits", &[Arg::F64(1.0)]),
            call("narrow", &[Arg::F64(0.1)]),
        ],
        &[
            number(-128.0),
            Outcome::Big(255),
            Outcome::Big(-1),
            Outcome::Big(-2),
            Outcome::Big(i64::MAX),
            Outcome::Big(0),
            number(255.0),
            number(0.0),
            number(u64::MAX as f64),
            Outcome::Big(1.0f64.to_bits() as i64),
            number(0.1f32 as f64),
        ],
    );
}

#[test]
fn bit_counts_stop_at_the_width_of_the_type() {
    let count = |name: &str, intrinsic: Intrinsic, ty: HirType| {
        let mut b = Fun::new(name, &[ty.clone()], ty.clone());
        let x = b.param(0);
        let result = b.call(ty, HirCallable::Intrinsic(intrinsic), &[x]);
        b.ret(result);
        b.finish()
    };
    let module = module(vec![
        count("clz8", Intrinsic::Ctlz, HirType::U8),
        count("ctz16", Intrinsic::Cttz, HirType::U16),
        count("pop32", Intrinsic::Ctpop, HirType::U32),
        count("swap16", Intrinsic::Bswap, HirType::U16),
        count("swap32", Intrinsic::Bswap, HirType::U32),
        count("swap64", Intrinsic::Bswap, HirType::U64),
    ]);
    numbers(
        &module,
        &[
            call("clz8", &[Arg::I32(1)]),
            call("ctz16", &[Arg::I32(0)]),
            call("pop32", &[Arg::I32(-1)]),
            call("swap16", &[Arg::I32(0x1234)]),
            call("swap32", &[Arg::I32(0x0102_0304)]),
            call("swap64", &[Arg::I64(0x0102_0304_0506_0708)]),
        ],
        &[
            number(7.0),
            number(16.0),
            number(32.0),
            number(0x3412 as f64),
            number(0x0403_0201 as f64),
            Outcome::Big(0x0807_0605_0403_0201),
        ],
    );
}

// ----- memory -----

fn alloca(b: &mut Fun, ty: HirType) -> HirId {
    b.inst(ptr(ty.clone()), |result| HirInstruction::Alloca {
        result,
        ty,
        count: None,
        align: 8,
    })
}

fn element(b: &mut Fun, ty: HirType, base: HirId, index: HirId) -> HirId {
    b.inst(ptr(ty.clone()), |result| HirInstruction::GetElementPtr {
        result,
        ty,
        ptr: base,
        indices: vec![index],
    })
}

/// Fill an array on the stack with squares of narrow integers and add them
/// up again.
#[test]
fn an_array_on_the_stack_is_written_and_read_by_index() {
    let mut b = Fun::new("squares", &[HirType::I64], HirType::I64);
    let n = b.param(0);
    let (zero, one) = (b.i64(0), b.i64(1));
    let array = alloca(&mut b, HirType::Array(HirType::I32.into(), 64));
    let entry = b.entry();
    let (fill, filling) = (b.block(), b.block());
    let (add, adding, done) = (b.block(), b.block(), b.block());
    b.goto(fill);
    let i = b.phi(fill, HirType::I64);
    b.at(fill);
    let more = b.bin(BinaryOp::Lt, HirType::Bool, i, n);
    b.branch(more, filling, add);
    b.at(filling);
    let square = b.bin(BinaryOp::Mul, HirType::I64, i, i);
    let square = b.cast(CastOp::Trunc, HirType::I32, square);
    let at = element(&mut b, HirType::I32, array, i);
    b.store(at, square);
    let next = b.bin(BinaryOp::Add, HirType::I64, i, one);
    b.goto(fill);
    b.incoming(i, zero, entry);
    b.incoming(i, next, filling);

    let j = b.phi(add, HirType::I64);
    let sum = b.phi(add, HirType::I64);
    b.at(add);
    let more = b.bin(BinaryOp::Lt, HirType::Bool, j, n);
    b.branch(more, adding, done);
    b.at(adding);
    let at = element(&mut b, HirType::I32, array, j);
    let value = b.load(HirType::I32, at);
    let value = b.cast(CastOp::SExt, HirType::I64, value);
    let grown = b.bin(BinaryOp::Add, HirType::I64, sum, value);
    let step = b.bin(BinaryOp::Add, HirType::I64, j, one);
    b.goto(add);
    for (phi, first, again) in [(j, zero, step), (sum, zero, grown)] {
        b.incoming(phi, first, fill);
        b.incoming(phi, again, adding);
    }
    b.at(done);
    b.ret(sum);
    let module = module(vec![b.finish()]);
    agree(&module, "squares", &[longs(&[0]), longs(&[64])]);
}

fn pair() -> HirType {
    structure(&[HirType::I64, HirType::F64, HirType::I32])
}

/// Insertion makes a new value; the old one is still read after it.
#[test]
fn an_insertion_leaves_the_value_it_starts_from() {
    let mut b = Fun::new("versions", &[HirType::I64], HirType::I64);
    let n = b.param(0);
    let ten = b.i64(10);
    let empty = b.undef(pair());
    let first = b.insert(empty, n, &[0]);
    let second = b.insert(first, ten, &[0]);
    let a = b.extract(HirType::I64, first, &[0]);
    let c = b.extract(HirType::I64, second, &[0]);
    let scaled = b.bin(BinaryOp::Mul, HirType::I64, a, ten);
    let sum = b.bin(BinaryOp::Add, HirType::I64, scaled, c);
    b.ret(sum);
    let module = module(vec![b.finish()]);
    agree(&module, "versions", &[longs(&[3]), longs(&[-8])]);
}

/// A callee makes a struct, the caller changes a copy, and a loop swaps
/// two of them each time round.
#[test]
fn structs_are_returned_and_trade_places_in_a_loop() {
    let mut make = Fun::new("make", &[HirType::I64], pair());
    let n = make.param(0);
    let empty = make.undef(pair());
    let made = make.insert(empty, n, &[0]);
    let small = make.cast(CastOp::Trunc, HirType::I32, n);
    let made = make.insert(made, small, &[2]);
    make.ret(made);

    let mut b = Fun::new("swap", &[HirType::I64], HirType::I64);
    let n = b.param(0);
    let (zero, one, hundred) = (b.i64(0), b.i64(1), b.i64(100));
    let left = b.call(pair(), HirCallable::Function(make.id()), &[one]);
    let right = b.call(pair(), HirCallable::Function(make.id()), &[hundred]);
    let entry = b.entry();
    let (head, body, done) = (b.block(), b.block(), b.block());
    b.goto(head);
    let i = b.phi(head, HirType::I64);
    let l = b.phi(head, pair());
    let r = b.phi(head, pair());
    b.at(head);
    let more = b.bin(BinaryOp::Lt, HirType::Bool, i, n);
    b.branch(more, body, done);
    b.at(body);
    let step = b.bin(BinaryOp::Add, HirType::I64, i, one);
    b.goto(head);
    for (phi, first, again) in [(i, zero, step), (l, left, r), (r, right, l)] {
        b.incoming(phi, first, entry);
        b.incoming(phi, again, body);
    }
    b.at(done);
    let a = b.extract(HirType::I64, l, &[0]);
    let c = b.extract(HirType::I32, r, &[2]);
    let c = b.cast(CastOp::SExt, HirType::I64, c);
    let scaled = b.bin(BinaryOp::Mul, HirType::I64, a, hundred);
    let sum = b.bin(BinaryOp::Add, HirType::I64, scaled, c);
    b.ret(sum);
    let module = module(vec![make.finish(), b.finish()]);
    numbers(
        &module,
        &[
            call("swap", &longs(&[0])),
            call("swap", &longs(&[1])),
            call("swap", &longs(&[6])),
        ],
        &[Outcome::Big(200), Outcome::Big(10_001), Outcome::Big(200)],
    );
}

/// A struct inside a struct, loaded and changed: memory keeps what it had.
#[test]
fn a_loaded_struct_is_a_copy() {
    let outer = structure(&[HirType::I64, pair()]);
    let mut b = Fun::new("copy", &[HirType::I64], HirType::I64);
    let n = b.param(0);
    let nine = b.i64(9);
    let slot = alloca(&mut b, outer.clone());
    let empty = b.undef(outer.clone());
    let whole = b.insert(empty, n, &[1, 0]);
    let whole = b.insert(whole, nine, &[0]);
    b.store(slot, whole);
    let loaded = b.load(outer.clone(), slot);
    let changed = b.insert(loaded, nine, &[1, 0]);
    let again = b.load(outer, slot);
    let inner = b.extract(pair(), again, &[1]);
    let kept = b.extract(HirType::I64, inner, &[0]);
    let new = b.extract(HirType::I64, changed, &[1, 0]);
    let sum = b.bin(BinaryOp::Mul, HirType::I64, kept, new);
    b.ret(sum);
    let module = module(vec![b.finish()]);
    numbers(&module, &[call("copy", &longs(&[5]))], &[Outcome::Big(45)]);
}

#[test]
fn a_union_carries_its_tag_and_its_payload() {
    let variant = |name: &str, ty: HirType, discriminant: u64| HirUnionVariant {
        name: InternedString::new_global(name),
        ty,
        discriminant,
    };
    let union_ty = HirType::Union(Box::new(HirUnionType {
        name: None,
        variants: vec![
            variant("none", HirType::Void, 0),
            variant("number", HirType::F64, 1),
            variant("byte", HirType::U8, 2),
        ],
        discriminant_type: Box::new(HirType::U32),
        is_c_union: false,
    }));
    let mut b = Fun::new("tagged", &[HirType::F64], HirType::F64);
    let x = b.param(0);
    let made = b.inst(union_ty.clone(), |result| HirInstruction::CreateUnion {
        result,
        union_ty,
        variant_index: 1,
        value: x,
    });
    let tag = b.inst(HirType::U32, |result| {
        HirInstruction::GetUnionDiscriminant {
            result,
            union_val: made,
        }
    });
    let tag = b.cast(CastOp::UiToFp, HirType::F64, tag);
    let held = b.inst(HirType::F64, |result| HirInstruction::ExtractUnionValue {
        result,
        ty: HirType::F64,
        union_val: made,
        variant_index: 1,
    });
    let sum = b.bin(BinaryOp::FAdd, HirType::F64, tag, held);
    b.ret(sum);
    let module = module(vec![b.finish()]);
    numbers(&module, &[call("tagged", &[Arg::F64(0.5)])], &[number(1.5)]);
}

/// Blocks given back are used again, and come out cleared.
#[test]
fn the_heap_reuses_and_clears_what_is_freed() {
    let address = ptr(HirType::I64);
    let mut b = Fun::new("churn", &[HirType::I64], HirType::I64);
    let size = b.param(0);
    let intrinsic = HirCallable::Intrinsic;
    let first = b.call(address.clone(), intrinsic(Intrinsic::Malloc), &[size]);
    let mark = b.i64(77);
    b.store(first, mark);
    b.call(HirType::Void, intrinsic(Intrinsic::Free), &[first]);
    let second = b.call(address.clone(), intrinsic(Intrinsic::Malloc), &[size]);
    let cleared = b.load(HirType::I64, second);
    b.store(second, mark);
    let large = b.i64(1 << 20);
    let moved = b.call(address, intrinsic(Intrinsic::Realloc), &[second, large]);
    let kept = b.load(HirType::I64, moved);
    let one = b.i64(1);
    let same = b.bin(BinaryOp::Eq, HirType::Bool, first, second);
    let same = b.cast(CastOp::ZExt, HirType::I64, same);
    let scaled = b.bin(BinaryOp::Mul, HirType::I64, cleared, size);
    let sum = b.bin(BinaryOp::Add, HirType::I64, scaled, kept);
    let sum = b.bin(BinaryOp::Add, HirType::I64, sum, same);
    let sum = b.bin(BinaryOp::Sub, HirType::I64, sum, one);
    b.ret(sum);
    let module = module(vec![b.finish()]);
    numbers(
        &module,
        &[
            call("churn", &longs(&[8])),
            call("churn", &longs(&[5000])),
            call("churn", &longs(&[100_000])),
        ],
        &[Outcome::Big(77), Outcome::Big(77), Outcome::Big(77)],
    );
}

/// A size of more than 32 bits is not taken for its low half.
#[test]
fn a_size_past_the_address_space_traps() {
    let intrinsic = HirCallable::Intrinsic;
    let mut take = Fun::new("take", &[HirType::I64], HirType::I64);
    let size = take.param(0);
    let at = take.call(ptr(HirType::I64), intrinsic(Intrinsic::Malloc), &[size]);
    let held = take.load(HirType::I64, at);
    take.ret(held);
    let mut fill = Fun::new("fill", &[HirType::I64], HirType::I64);
    let size = fill.param(0);
    let eight = fill.i64(8);
    let one = fill.i32(1);
    let at = fill.call(ptr(HirType::I64), intrinsic(Intrinsic::Malloc), &[eight]);
    fill.call(
        HirType::Void,
        intrinsic(Intrinsic::Memset),
        &[at, one, size],
    );
    let held = fill.load(HirType::I64, at);
    fill.ret(held);
    let module = module(vec![take.finish(), fill.finish()]);
    let past = (1i64 << 32) + 8;
    let calls = [
        call("take", &longs(&[8])),
        call("take", &longs(&[past])),
        call("fill", &longs(&[8])),
        call("fill", &longs(&[past])),
    ];
    if let Some(got) = outcomes(&module, NO_IMPORTS, &calls) {
        assert_eq!(got[0], Outcome::Big(0));
        assert!(matches!(got[1], Outcome::Trap(_)), "{:?}", got[1]);
        assert_eq!(got[2], Outcome::Big(0x0101_0101_0101_0101));
        assert!(matches!(got[3], Outcome::Trap(_)), "{:?}", got[3]);
    }
}

/// An initializer runs before the first call, and a string is where the
/// host can read it.
#[test]
fn globals_and_strings_are_in_memory_from_the_start() {
    let counter = global(HirType::I64, Some(HirConstant::I64(40)));
    let mut init = Fun::new("init", &[], HirType::Void);
    let cell = global_value(&mut init, &counter);
    let held = init.load(HirType::I64, cell);
    let two = init.i64(2);
    let sum = init.bin(BinaryOp::Add, HirType::I64, held, two);
    init.store(cell, sum);
    init.end(HirTerminator::Return { values: vec![] });

    let mut b = Fun::new("read", &[], HirType::I64);
    let cell = global_value(&mut b, &counter);
    let held = b.load(HirType::I64, cell);
    let text = InternedString::new_global("grüße");
    let text = b.constant(ptr(HirType::I8), HirConstant::String(text));
    let ends = b.call(HirType::I64, HirCallable::Symbol("find".into()), &[text]);
    let sum = b.bin(BinaryOp::Add, HirType::I64, held, ends);
    b.ret(sum);

    let mut module = module(vec![init.finish(), b.finish()]);
    module.initializers.push(id_of(&module, "init"));
    module.globals.insert(counter.id, counter);
    // The bytes of the text follow the header the string library gives it.
    let imports = r#"{ env: { find: (at) => {
        const bytes = new Uint8Array(api.memory.buffer, at, 64);
        return Buffer.from(bytes).includes('grüße') ? 1000n : 0n;
    } } }"#;
    if let Some(got) = outcomes(&module, imports, &[call("read", &[])]) {
        assert_eq!(got, [Outcome::Big(1042)]);
    }
}

/// A string of up to 24 bytes as the runtime lays one out.
fn text(bytes: &[u8]) -> HirGlobal {
    let mut data = [0u8; 24];
    data[..bytes.len()].copy_from_slice(bytes);
    let word = |i: usize| i64::from_le_bytes(data[8 * i..8 * i + 8].try_into().unwrap());
    let (i32_, i64_) = (HirType::I32, HirType::I64);
    let fields = [
        i32_.clone(),
        i32_,
        i64_.clone(),
        i64_.clone(),
        i64_.clone(),
        i64_,
    ];
    let length = HirConstant::I32(bytes.len() as i32);
    global(
        structure(&fields),
        Some(HirConstant::Struct(vec![
            length,
            HirConstant::I32(0),
            HirConstant::I64(0),
            HirConstant::I64(word(0)),
            HirConstant::I64(word(1)),
            HirConstant::I64(word(2)),
        ])),
    )
}

/// The module brings the comparisons itself: bytes decide, wherever the
/// strings are, and null comes first.
#[test]
fn strings_compare_by_content() {
    let pairs: [(Option<&[u8]>, Option<&[u8]>); 14] = [
        (None, None),
        (None, Some(b"")),
        (Some(b"a"), None),
        (Some(b""), Some(b"")),
        (Some(b""), Some(b"a")),
        (Some(b"ab"), Some(b"ab")),
        (Some(b"ab"), Some(b"b")),
        (Some(b"b"), Some(b"ab")),
        (Some(b"a"), Some(b"\xc3\xa9")),
        (Some(b"eight by"), Some(b"eight by")),
        (Some(b"eight bytes and"), Some(b"eight bytes ant")),
        (Some(b"eight bytes and more"), Some(b"eight bytes and more")),
        (Some(b"eight bytes and"), Some(b"eight bytes and more")),
        (Some(b"differs at once, b"), Some(b"Differs at once, a")),
    ];
    let string = ptr(HirType::I8);
    let mut functions = Vec::new();
    let mut globals = Vec::new();
    let (mut calls, mut expected) = (Vec::new(), Vec::new());
    for (i, (left, right)) in pairs.iter().enumerate() {
        let name = format!("pair{i}");
        let mut b = Fun::new(&name, &[], HirType::I64);
        let sides = [left, right].map(|side| match side {
            None => b.constant(string.clone(), HirConstant::Null(string.clone())),
            Some(bytes) => {
                let held = text(bytes);
                let at = global_value(&mut b, &held);
                globals.push(held);
                at
            }
        });
        let equals = HirCallable::Symbol("zrtl_string_equals".into());
        let compare = HirCallable::Symbol("zrtl_string_compare".into());
        let equal = b.call(HirType::I32, equals, &sides);
        let order = b.call(HirType::I32, compare, &sides);
        let zero = b.i32(0);
        let mut sum = b.cast(CastOp::SExt, HirType::I64, equal);
        for op in [BinaryOp::Lt, BinaryOp::Gt] {
            let ten = b.i64(10);
            let holds = b.bin(op, HirType::Bool, order, zero);
            let digit = b.cast(CastOp::ZExt, HirType::I64, holds);
            sum = b.bin(BinaryOp::Mul, HirType::I64, sum, ten);
            sum = b.bin(BinaryOp::Add, HirType::I64, sum, digit);
        }
        b.ret(sum);
        functions.push(b.finish());
        calls.push(call(&name, &[]));
        expected.push(Outcome::Big(match left.cmp(right) {
            std::cmp::Ordering::Equal => 100,
            std::cmp::Ordering::Less => 10,
            std::cmp::Ordering::Greater => 1,
        }));
    }
    let mut module = module(functions);
    module
        .globals
        .extend(globals.into_iter().map(|g| (g.id, g)));
    // `numbers` gives the module no imports.
    numbers(&module, &calls, &expected);
}

/// An operator on two addresses compares the addresses, of text too.
#[test]
fn an_operator_on_string_addresses_compares_the_addresses() {
    let (one, other) = (text(b"same"), text(b"same"));
    let string = ptr(HirType::I8);
    let mut functions = Vec::new();
    for (name, right) in [("itself", &one), ("another", &other)] {
        let mut b = Fun::new(name, &[], HirType::I64);
        let (l, r) = (global_value(&mut b, &one), global_value(&mut b, right));
        let l = b.cast(CastOp::Bitcast, string.clone(), l);
        let r = b.cast(CastOp::Bitcast, string.clone(), r);
        let same = b.bin(BinaryOp::Eq, HirType::Bool, l, r);
        let same = b.cast(CastOp::ZExt, HirType::I64, same);
        b.ret(same);
        functions.push(b.finish());
    }
    let mut module = module(functions);
    for g in [one, other] {
        module.globals.insert(g.id, g);
    }
    numbers(
        &module,
        &[call("itself", &[]), call("another", &[])],
        &[Outcome::Big(1), Outcome::Big(0)],
    );
}

/// A null list is the null address, and a null struct built on is zeros.
#[test]
fn a_null_aggregate_is_the_null_address() {
    let header = HirType::Struct(HirStructType {
        name: Some(InternedString::new_global("List")),
        fields: vec![ptr(HirType::I64), HirType::I64, HirType::I64].into(),
        packed: false,
    });
    let mut list = Fun::new("list", &[], header.clone());
    let null = list.constant(header.clone(), HirConstant::Null(header));
    list.ret(null);

    let mut built = Fun::new("built", &[HirType::I64], HirType::I64);
    let n = built.param(0);
    let null = built.constant(pair(), HirConstant::Null(pair()));
    let made = built.insert(null, n, &[0]);
    let first = built.extract(HirType::I64, made, &[0]);
    let last = built.extract(HirType::I32, made, &[2]);
    let last = built.cast(CastOp::SExt, HirType::I64, last);
    let sum = built.bin(BinaryOp::Add, HirType::I64, first, last);
    built.ret(sum);

    let module = module(vec![list.finish(), built.finish()]);
    numbers(
        &module,
        &[call("list", &[]), call("built", &longs(&[7]))],
        &[number(0.0), Outcome::Big(7)],
    );
}

/// Recursion that needs more stack than there is stops there.
#[test]
fn a_frame_past_the_end_of_the_stack_traps() {
    let mut b = Fun::new("deep", &[HirType::I64], HirType::I64);
    let (n, me) = (b.param(0), b.id());
    let one = b.i64(1);
    let slot = alloca(&mut b, HirType::Array(HirType::I64.into(), 1024));
    b.store(slot, n);
    let (stop, on) = (b.block(), b.block());
    let less = b.bin(BinaryOp::Lt, HirType::Bool, n, one);
    b.branch(less, stop, on);
    b.at(stop);
    b.ret(n);
    b.at(on);
    let next = b.bin(BinaryOp::Sub, HirType::I64, n, one);
    let below = b.call(HirType::I64, HirCallable::Function(me), &[next]);
    let held = b.load(HirType::I64, slot);
    let sum = b.bin(BinaryOp::Add, HirType::I64, below, held);
    b.ret(sum);
    let module = module(vec![b.finish()]);
    let calls = [call("deep", &longs(&[10])), call("deep", &longs(&[1000]))];
    if let Some(got) = outcomes(&module, NO_IMPORTS, &calls) {
        assert_eq!(got[0], Outcome::Big(55));
        assert!(matches!(got[1], Outcome::Trap(_)), "{:?}", got[1]);
    }
}

// ----- vectors -----

/// Four sums of products of signed and unsigned bytes, at the extremes.
#[test]
fn a_dot_product_of_bytes_is_exact() {
    let bytes = |ty: HirType| HirType::Vector(Box::new(ty), 16);
    let sums = HirType::Vector(Box::new(HirType::I32), 4);
    let mut b = Fun::new("dot", &[HirType::I8, HirType::U8], HirType::I32);
    let (x, y) = (b.param(0), b.param(1));
    let splat = |b: &mut Fun, ty: HirType, scalar: HirId| {
        b.inst(ty.clone(), |result| HirInstruction::VectorSplat {
            result,
            ty,
            scalar,
        })
    };
    let a = splat(&mut b, bytes(HirType::I8), x);
    let c = splat(&mut b, bytes(HirType::U8), y);
    let one = b.i32(1);
    let acc = splat(&mut b, sums.clone(), one);
    let dot = b.inst(sums, |result| HirInstruction::VectorDot {
        result,
        acc,
        a,
        b: c,
        rhs_i7: false,
        rhs_unsigned: true,
    });
    let total = b.inst(HirType::I32, |result| {
        HirInstruction::VectorHorizontalReduce {
            result,
            ty: HirType::I32,
            vector: dot,
            op: BinaryOp::Add,
        }
    });
    b.ret(total);
    let module = module(vec![b.finish()]);
    numbers(
        &module,
        &[
            call("dot", &[Arg::I32(-128), Arg::I32(255)]),
            call("dot", &[Arg::I32(127), Arg::I32(3)]),
        ],
        &[
            number((16 * -128 * 255 + 4) as f64),
            number((16 * 127 * 3 + 4) as f64),
        ],
    );
}

// ----- refusals -----

#[test]
fn what_has_no_form_is_named_with_its_function() {
    let mut b = Fun::new("yields", &[HirType::I64], HirType::Void);
    let value = b.param(0);
    b.push(HirInstruction::FiberYield { value });
    b.end(HirTerminator::Return { values: vec![] });
    let mut caller = Fun::new("caller", &[HirType::I64], HirType::Void);
    let n = caller.param(0);
    caller.push(HirInstruction::Call {
        result: None,
        callee: HirCallable::Function(b.id()),
        args: vec![n],
        type_args: vec![],
        const_args: vec![],
        is_tail: false,
    });
    caller.end(HirTerminator::Return { values: vec![] });
    let module = module(vec![b.finish(), caller.finish()]);
    let why = refusal(&module, "caller");
    assert!(why.contains("FiberYield"), "{why}");
    assert!(why.contains("`yields`"), "{why}");
}

#[test]
fn a_number_used_as_another_kind_without_a_cast_is_refused() {
    let mut b = Fun::new("mixed", &[HirType::F64], HirType::I64);
    let x = b.param(0);
    b.ret(x);
    let why = refusal(&module(vec![b.finish()]), "mixed");
    assert!(why.contains("no cast"), "{why}");
}

/// The header of a growable list is returned as the address it lives at, so
/// one in the frame is refused however it gets to the return.
#[test]
fn a_list_header_in_the_frame_is_not_returned() {
    let header = HirType::Struct(HirStructType {
        name: Some(InternedString::new_global("List")),
        fields: vec![ptr(HirType::I64), HirType::I64, HirType::I64].into(),
        packed: false,
    });
    let params = [HirType::Bool, ptr(header.clone()), ptr(header.clone())];

    let mut chosen = Fun::new("chosen", &params, header.clone());
    let (which, a, c) = (chosen.param(0), chosen.param(1), chosen.param(2));
    let a = chosen.load(header.clone(), a);
    let c = chosen.load(header.clone(), c);
    let one = chosen.inst(header.clone(), |result| HirInstruction::Select {
        result,
        ty: header.clone(),
        condition: which,
        true_val: a,
        false_val: c,
    });
    chosen.ret(one);

    let mut merged = Fun::new("merged", &params, header.clone());
    let (which, a, c) = (merged.param(0), merged.param(1), merged.param(2));
    let (left, right, join) = (merged.block(), merged.block(), merged.block());
    merged.branch(which, left, right);
    merged.at(left);
    let a = merged.load(header.clone(), a);
    merged.goto(join);
    merged.at(right);
    let c = merged.load(header.clone(), c);
    merged.goto(join);
    let one = merged.phi(join, header.clone());
    merged.incoming(one, a, left);
    merged.incoming(one, c, right);
    merged.at(join);
    merged.ret(one);

    let outer = structure(&[HirType::I64, header.clone()]);
    let mut inner = Fun::new("inner", &[ptr(outer.clone())], header.clone());
    let at = inner.param(0);
    let held = inner.load(outer, at);
    let list = inner.extract(header, held, &[1]);
    inner.ret(list);

    let module = module(vec![chosen.finish(), merged.finish(), inner.finish()]);
    for name in ["chosen", "merged", "inner"] {
        let why = refusal(&module, name);
        assert!(why.contains("stack slot"), "{name}: {why}");
    }
}

// ----- beside an interpreter -----

/// Constants placed where the test's host has them.
#[derive(Default)]
struct Placed {
    globals: HashMap<HirId, u32>,
}

impl WasmHost for Placed {
    fn global(&mut self, id: HirId) -> Option<u32> {
        self.globals.get(&id).copied()
    }

    fn string(&mut self, _bytes: &[u8]) -> Option<u32> {
        None
    }

    fn symbol(&mut self, name: &str) -> bool {
        name == "twice"
    }
}

/// The host side of a hosted module, in JavaScript: one page of memory with
/// 5 in the global at 128, and `call`, which knows two functions.
fn host_script(slow: HirId, by_address: HirId) -> String {
    format!(
        r#"(() => {{
  const memory = new WebAssembly.Memory({{ initial: 1 }});
  const view = new DataView(memory.buffer);
  view.setBigInt64(128, 5n, true);
  const stack_pointer = new WebAssembly.Global({{ value: 'i32', mutable: true }}, 4096);
  const stack_limit = new WebAssembly.Global({{ value: 'i32', mutable: false }}, 1024);
  const call = (id, words, count) => {{
    const n = view.getBigInt64(words, true);
    if (id === {slow} && count === 2) {{
      if (n < 0n) return 1;
      view.setBigInt64(words, n * BigInt(view.getFloat64(words + 8, true) * 200), true);
      return 0;
    }}
    if (id === {by_address} && count === 1) {{
      view.setBigInt64(words, n + 1000n, true);
      return 0;
    }}
    return 2;
  }};
  const twice = (n) => 2n * n;
  const poke = (n) => {{ view.setBigInt64(256, n, true); stack_pointer.value = 4096; }};
  const peek = () => view.getBigInt64(256, true);
  globalThis.host = {{ poke, peek, stack_pointer }};
  return {{ host: {{ memory, stack_pointer, stack_limit, call }}, extern: {{ twice }} }};
}})()"#,
        slow = slow.as_u32(),
        by_address = by_address.as_u32(),
    )
}

/// `hot(n)` reaches a global and its own stack, a function with no
/// WebAssembly form, one by address and a runtime symbol.
#[test]
fn a_hosted_module_leaves_what_it_cannot_run_to_its_host() {
    let cell = global(HirType::I64, None);
    let mut slow = Fun::new("slow", &[HirType::I64, HirType::F64], HirType::I64);
    let value = slow.param(0);
    slow.push(HirInstruction::FiberYield { value });
    slow.ret(value);
    let mut other = Fun::new("other", &[HirType::I64], HirType::I64);
    let value = other.param(0);
    other.ret(value);

    let mut b = Fun::new("hot", &[HirType::I64], HirType::I64);
    let n = b.param(0);
    let at = global_value(&mut b, &cell);
    let held = b.load(HirType::I64, at);
    let slot = alloca(&mut b, HirType::I64);
    b.store(slot, held);
    let x = b.constant(HirType::F64, HirConstant::F64(0.5));
    let answer = b.call(HirType::I64, HirCallable::Function(slow.id()), &[n, x]);
    let address = b.call(ptr(HirType::Void), HirCallable::FuncRef(other.id()), &[]);
    let far = b.call(HirType::I64, HirCallable::Indirect(address), &[n]);
    let narrow = b.cast(CastOp::Trunc, HirType::I32, n);
    let twice = b.call(HirType::I32, HirCallable::Symbol("twice".into()), &[narrow]);
    let twice = b.cast(CastOp::SExt, HirType::I64, twice);
    let held = b.load(HirType::I64, slot);
    let mut sum = held;
    for part in [answer, far, twice] {
        sum = b.bin(BinaryOp::Add, HirType::I64, sum, part);
    }
    b.store(at, sum);
    b.ret(sum);

    let (slow_id, other_id) = (slow.id(), other.id());
    let mut host = Placed::default();
    host.globals.insert(cell.id, 128);
    let module = module(vec![slow.finish(), other.finish(), b.finish()]);
    let program = WasmProgram::hosted(&module, id_of(&module, "hot"), &mut host).expect("compile");
    program.module.validate_full().expect("valid module");
    let refused: Vec<HirId> = program.interpreted.iter().map(|(id, _)| *id).collect();
    assert_eq!(refused, [slow_id]);
    let names: Vec<(&str, &str)> = program
        .imports
        .iter()
        .map(|i| (i.module, i.name.as_str()))
        .collect();
    assert!(names.contains(&("host", "call")), "{names:?}");
    assert!(names.contains(&("extern", "twice")), "{names:?}");

    // The words of the call are at 256; `poke` and `peek` reach them.
    let imports = host_script(slow_id, other_id);
    let entry = |n: i64| {
        format!(
            "(() => {{ host.poke({n}n); api.entry(256); \
             if (host.stack_pointer.value !== 4096) throw new Error('stack'); \
             return host.peek(); }})()"
        )
    };
    let Some(got) = evaluate(
        &program.module.bytes,
        &imports,
        &[entry(3), entry(4), entry(-1)],
    ) else {
        return;
    };
    // 5 + 300 + 1003 + 6, then that total stands in the global.
    assert_eq!(got[0], Outcome::Big(1314));
    assert_eq!(got[1], Outcome::Big(1314 + 400 + 1004 + 8));
    assert!(matches!(got[2], Outcome::Trap(_)), "{:?}", got[2]);
}

#[test]
fn a_symbol_the_host_does_not_pass_words_to_is_refused() {
    let mut b = Fun::new("hot", &[HirType::I64], HirType::I64);
    let n = b.param(0);
    let answer = b.call(HirType::I64, HirCallable::Symbol("other".into()), &[n]);
    b.ret(answer);
    let module = module(vec![b.finish()]);
    let error = WasmProgram::hosted(&module, id_of(&module, "hot"), &mut Placed::default())
        .expect_err("refused");
    assert!(error.to_string().contains("other"), "{error}");
}

/// The interpreter cannot fill an aggregate for a caller outside it, so
/// the caller goes to it too, and an entry that is one is refused.
#[test]
fn a_hosted_caller_of_an_uncallable_function_is_refused() {
    let mut slow = Fun::new("slow", &[HirType::I64], pair());
    let value = slow.param(0);
    slow.push(HirInstruction::FiberYield { value });
    let empty = slow.undef(pair());
    slow.ret(empty);
    let mut b = Fun::new("hot", &[HirType::I64], HirType::I64);
    let n = b.param(0);
    let made = b.call(pair(), HirCallable::Function(slow.id()), &[n]);
    let first = b.extract(HirType::I64, made, &[0]);
    b.ret(first);
    let module = module(vec![slow.finish(), b.finish()]);
    let error = WasmProgram::hosted(&module, id_of(&module, "hot"), &mut Placed::default())
        .expect_err("refused");
    let text = error.to_string();
    assert!(
        text.contains("`slow`") && text.contains("FiberYield"),
        "{text}"
    );
}
