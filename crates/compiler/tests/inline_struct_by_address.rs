//! A struct named by its address on one side of an inlined call and by
//! its type on the other.
//!
//! A list header crosses calls this way: a caller holds a pointer where
//! the callee's parameter is the struct, and a callee returns the pointer
//! it allocated where its signature returns the struct. Once inlined, the
//! field reads must still read through that pointer, in the interpreter
//! as in compiled code.

use zyntax_compiler::hir::*;
use zyntax_compiler::hir_interp::{HirInterpreter, value_to_i64};
use zyntax_typed_ast::InternedString;

fn signature(params: Vec<HirParam>, returns: Vec<HirType>) -> HirFunctionSignature {
    HirFunctionSignature {
        params,
        returns,
        type_params: vec![],
        const_params: vec![],
        lifetime_params: vec![],
        is_variadic: false,
        is_async: false,
        is_fiber: false,
        effects: vec![],
        is_pure: false,
    }
}

fn constant(f: &mut HirFunction, n: i64) -> HirId {
    f.create_value(HirType::I64, HirValueKind::Constant(HirConstant::I64(n)))
}

fn pair() -> HirType {
    HirType::Struct(HirStructType {
        name: None,
        fields: vec![HirType::I64, HirType::I64].into(),
        packed: false,
    })
}

/// Allocates `{7, 42}` in the entry block of `f` and returns its address.
fn allocate(f: &mut HirFunction) -> HirId {
    let size = constant(f, 16);
    let eight = constant(f, 8);
    let seven = constant(f, 7);
    let answer = constant(f, 42);
    let byte_ptr = HirType::Ptr(std::sync::Arc::new(HirType::U8));
    let object = f.create_value(byte_ptr.clone(), HirValueKind::Instruction);
    let second_field = f.create_value(byte_ptr, HirValueKind::Instruction);
    let entry = f.entry_block;
    f.blocks.get_mut(&entry).unwrap().instructions = vec![
        HirInstruction::Call {
            result: Some(object),
            callee: HirCallable::Intrinsic(Intrinsic::Malloc),
            args: vec![size],
            type_args: vec![],
            const_args: vec![],
            is_tail: false,
        },
        HirInstruction::Store {
            value: seven,
            ptr: object,
            align: 8,
            volatile: false,
        },
        HirInstruction::GetElementPtr {
            result: second_field,
            ty: HirType::U8,
            ptr: object,
            indices: vec![eight],
        },
        HirInstruction::Store {
            value: answer,
            ptr: second_field,
            align: 8,
            volatile: false,
        },
    ];
    object
}

fn call(callee: HirId, args: Vec<HirId>, result: HirId) -> HirInstruction {
    HirInstruction::Call {
        result: Some(result),
        callee: HirCallable::Function(callee),
        args,
        type_args: vec![],
        const_args: vec![],
        is_tail: false,
    }
}

fn module_of(functions: [HirFunction; 2]) -> HirModule {
    let mut m = HirModule::new(InternedString::new_global("by_address"));
    for f in functions {
        m.functions.insert(f.id, f);
    }
    m
}

/// `second(s) = s.1`, called by `run` with the address of `{7, 42}`.
fn module() -> HirModule {
    let pair = pair();
    let s = HirId::new();
    let mut callee = HirFunction::new(
        InternedString::new_global("second"),
        signature(
            vec![HirParam {
                id: s,
                name: InternedString::new_global("s"),
                ty: pair.clone(),
                attributes: Default::default(),
                ownership: Default::default(),
            }],
            vec![HirType::I64],
        ),
    );
    callee.values.insert(
        s,
        HirValue {
            id: s,
            ty: pair.clone(),
            kind: HirValueKind::Parameter(0),
            span: None,
        },
    );
    let field = callee.create_value(HirType::I64, HirValueKind::Instruction);
    let entry = callee.entry_block;
    let b = callee.blocks.get_mut(&entry).unwrap();
    b.instructions = vec![HirInstruction::ExtractValue {
        result: field,
        ty: HirType::I64,
        aggregate: s,
        indices: vec![1],
    }];
    b.terminator = HirTerminator::Return {
        values: vec![field],
    };

    let mut caller = HirFunction::new(
        InternedString::new_global("run"),
        signature(vec![], vec![HirType::I64]),
    );
    let object = allocate(&mut caller);
    let result = caller.create_value(HirType::I64, HirValueKind::Instruction);
    let entry = caller.entry_block;
    let b = caller.blocks.get_mut(&entry).unwrap();
    b.instructions.push(call(callee.id, vec![object], result));
    b.terminator = HirTerminator::Return {
        values: vec![result],
    };
    module_of([callee, caller])
}

/// `make() = {7, 42}`, returned by its address from the entry block or
/// from a second one, and `run() = make().1`.
fn returning_module(second_block: bool) -> HirModule {
    let mut callee = HirFunction::new(
        InternedString::new_global("make"),
        signature(vec![], vec![pair()]),
    );
    let object = allocate(&mut callee);
    let mut last = callee.entry_block;
    if second_block {
        let entry = last;
        last = callee.create_block();
        callee.blocks.get_mut(&entry).unwrap().terminator = HirTerminator::Branch { target: last };
        callee.blocks.get_mut(&last).unwrap().predecessors = vec![entry];
    }
    callee.blocks.get_mut(&last).unwrap().terminator = HirTerminator::Return {
        values: vec![object],
    };

    let mut caller = HirFunction::new(
        InternedString::new_global("run"),
        signature(vec![], vec![HirType::I64]),
    );
    let made = caller.create_value(pair(), HirValueKind::Instruction);
    let result = caller.create_value(HirType::I64, HirValueKind::Instruction);
    let entry = caller.entry_block;
    let b = caller.blocks.get_mut(&entry).unwrap();
    b.instructions = vec![
        call(callee.id, vec![], made),
        HirInstruction::ExtractValue {
            result,
            ty: HirType::I64,
            aggregate: made,
            indices: vec![1],
        },
    ];
    b.terminator = HirTerminator::Return {
        values: vec![result],
    };
    module_of([callee, caller])
}

/// What `run` answers on each tier once its call is inlined.
fn assert_inlined_answer(mut m: HirModule) {
    assert_eq!(zyntax_compiler::inline::run_module(&mut m).inlined, 1);
    let mut interp = HirInterpreter::new();
    let v = interp
        .call(&m, "run", vec![])
        .unwrap_or_else(|e| panic!("run: {e:?}"));
    assert_eq!(value_to_i64(&v), Some(42), "interpreter: {v:?}");

    #[cfg(feature = "cranelift-backend")]
    {
        let mut native = zyntax_compiler::cranelift_backend::CraneliftBackend::new().unwrap();
        native.compile_module(&m).unwrap();
        native.finalize_definitions().unwrap();
        let run = m
            .functions
            .values()
            .find(|f| f.name.resolve_global().as_deref() == Some("run"))
            .unwrap();
        let code = native.get_function_ptr(run.id).unwrap();
        let code: extern "C" fn() -> i64 = unsafe { std::mem::transmute(code) };
        assert_eq!(code(), 42, "cranelift");
    }
}

#[test]
fn an_inlined_struct_parameter_reads_through_the_callers_address() {
    assert_inlined_answer(module());
}

#[test]
fn an_inlined_struct_result_reads_through_the_callees_address() {
    assert_inlined_answer(returning_module(false));
}

#[test]
fn a_struct_result_inlined_over_blocks_reads_through_its_address() {
    assert_inlined_answer(returning_module(true));
}
