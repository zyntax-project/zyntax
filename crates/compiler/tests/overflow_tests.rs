//! The overflow tests answer the same on the interpreter, Cranelift and
//! LLVM: whether the exact result of two 64-bit ints leaves 64 bits.
#![cfg(feature = "cranelift-backend")]

use zyntax_compiler::hir::*;
use zyntax_compiler::hir_interp::HirInterpreter;
use zyntax_compiler::value::ZyntaxValue;
use zyntax_typed_ast::InternedString;

const INTS: [i64; 13] = [
    i64::MIN,
    i64::MIN + 1,
    -3037000500,
    -2,
    -1,
    0,
    1,
    2,
    3037000499,
    3037000500,
    1 << 62,
    i64::MAX - 1,
    i64::MAX,
];

type Case = (Intrinsic, fn(i64, i64) -> bool);
const CASES: [Case; 3] = [
    (Intrinsic::AddOverflows, |a, b| a.checked_add(b).is_none()),
    (Intrinsic::SubOverflows, |a, b| a.checked_sub(b).is_none()),
    (Intrinsic::MulOverflows, |a, b| a.checked_mul(b).is_none()),
];

/// `fn overflows(a, b) -> i64` that returns 1 where the test holds.
fn module(test: Intrinsic) -> (HirModule, HirId) {
    let mut f = HirFunction::new(
        InternedString::new_global("overflows"),
        HirFunctionSignature {
            params: vec![],
            returns: vec![HirType::I64],
            type_params: vec![],
            const_params: vec![],
            lifetime_params: vec![],
            is_variadic: false,
            is_async: false,
            is_fiber: false,
            effects: vec![],
            is_pure: false,
        },
    );
    let args: Vec<_> = ["a", "b"]
        .into_iter()
        .enumerate()
        .map(|(i, name)| {
            let id = f.create_value(HirType::I64, HirValueKind::Parameter(i as u32));
            f.signature.params.push(HirParam {
                id,
                name: InternedString::new_global(name),
                ty: HirType::I64,
                attributes: Default::default(),
                ownership: Default::default(),
            });
            id
        })
        .collect();
    let overflows = f.create_value(HirType::Bool, HirValueKind::Instruction);
    let (yes, no) = (f.create_block(), f.create_block());
    f.blocks[&f.entry_block]
        .instructions
        .push(HirInstruction::Call {
            result: Some(overflows),
            callee: HirCallable::Intrinsic(test),
            args,
            type_args: vec![],
            const_args: vec![],
            is_tail: false,
        });
    f.blocks[&f.entry_block].terminator = HirTerminator::CondBranch {
        condition: overflows,
        true_target: yes,
        false_target: no,
    };
    for (block, answer) in [(yes, 1), (no, 0)] {
        let answer = f.create_value(
            HirType::I64,
            HirValueKind::Constant(HirConstant::I64(answer)),
        );
        f.blocks[&block].predecessors.push(f.entry_block);
        f.blocks[&f.entry_block].successors.push(block);
        f.blocks[&block].terminator = HirTerminator::Return {
            values: vec![answer],
        };
    }
    let id = f.id;
    let mut module = HirModule::new(InternedString::new_global("overflow"));
    module.add_function(f);
    (module, id)
}

fn check(test: Intrinsic, expected: fn(i64, i64) -> bool, run: impl Fn(i64, i64) -> i64) {
    for a in INTS {
        for b in INTS {
            assert_eq!(run(a, b) != 0, expected(a, b), "{test:?} of {a} and {b}");
        }
    }
}

#[test]
fn the_interpreter_answers_exactly() {
    for (test, expected) in CASES {
        let (module, _) = module(test);
        let interpreter = std::cell::RefCell::new(HirInterpreter::new());
        check(test, expected, |a, b| {
            let args = vec![ZyntaxValue::Int(a), ZyntaxValue::Int(b)];
            match interpreter.borrow_mut().call(&module, "overflows", args) {
                Ok(ZyntaxValue::Int(n)) => n,
                other => panic!("{other:?}"),
            }
        });
    }
}

#[test]
fn cranelift_answers_exactly() {
    use zyntax_compiler::cranelift_backend::CraneliftBackend;
    for (test, expected) in CASES {
        let (module, id) = module(test);
        let mut backend = CraneliftBackend::new().unwrap();
        backend.compile_module(&module).unwrap();
        backend.finalize_definitions().unwrap();
        // SAFETY: the function has exactly the fn(i64, i64) -> i64 ABI.
        let call: extern "C" fn(i64, i64) -> i64 =
            unsafe { std::mem::transmute(backend.get_function_ptr(id).unwrap()) };
        check(test, expected, |a, b| call(a, b));
    }
}

#[cfg(feature = "llvm-backend")]
#[test]
fn llvm_answers_exactly() {
    use inkwell::{OptimizationLevel, context::Context};
    use zyntax_compiler::llvm_backend::LLVMBackend;
    for (test, expected) in CASES {
        let (module, id) = module(test);
        let context = Context::create();
        let mut backend = LLVMBackend::new(&context, "overflow");
        backend.compile_module(&module).unwrap();
        backend.module().verify().unwrap();
        let engine = backend
            .module()
            .create_jit_execution_engine(OptimizationLevel::Aggressive)
            .unwrap();
        // SAFETY: the function has exactly the fn(i64, i64) -> i64 ABI.
        let call = unsafe {
            engine
                .get_function::<unsafe extern "C" fn(i64, i64) -> i64>(&format!("func_{id:?}"))
                .unwrap()
        };
        check(test, expected, |a, b| unsafe { call.call(a, b) });
    }
}
