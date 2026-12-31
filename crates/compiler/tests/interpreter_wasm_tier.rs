//! The interpreter's side of a WebAssembly tier: what it compiles and when,
//! and the words a call crosses as.

mod wasm_support;

use std::sync::{Arc, Mutex};
use wasm_support::*;
use zyntax_compiler::hir::*;
use zyntax_compiler::hir_interp::{HirInterpreter, InterpError, Memory, WasmTier};
use zyntax_compiler::value::ZyntaxValue;

type Body = fn(&mut [u64]) -> Result<(), InterpError>;

/// A tier that knows a few functions by name.
struct Known {
    bodies: Vec<(&'static str, Body)>,
    asked: Mutex<Vec<String>>,
}

impl Known {
    fn new(bodies: &[(&'static str, Body)]) -> Arc<Self> {
        Arc::new(Self {
            bodies: bodies.to_vec(),
            asked: Mutex::default(),
        })
    }

    fn asked(&self) -> Vec<String> {
        self.asked.lock().unwrap().clone()
    }
}

impl WasmTier for Known {
    fn compile(&self, module: &HirModule, function: HirId, _: &mut Memory) -> Option<u32> {
        let name = module.functions[&function].name.resolve_global()?;
        self.asked.lock().unwrap().push(name.clone());
        let at = self.bodies.iter().position(|(known, _)| *known == name)?;
        Some(at as u32)
    }

    fn call(&self, handle: u32, words: &mut [u64]) -> Result<(), InterpError> {
        self.bodies[handle as usize].1(words)
    }
}

/// `main()` calls `leaf(i)` for `i` of 1, 2 and 3 and adds the results.
fn three_calls() -> HirModule {
    let mut leaf = Fun::new("leaf", &[HirType::I64], HirType::I64);
    let x = leaf.param(0);
    leaf.ret(x);
    let mut main = Fun::new("main", &[], HirType::I64);
    let mut sum = main.i64(0);
    for i in 1..=3 {
        let i = main.i64(i);
        let part = main.call(HirType::I64, HirCallable::Function(leaf.id()), &[i]);
        sum = main.bin(BinaryOp::Add, HirType::I64, sum, part);
    }
    main.ret(sum);
    module(vec![leaf.finish(), main.finish()])
}

fn times_ten(words: &mut [u64]) -> Result<(), InterpError> {
    words[0] *= 10;
    Ok(())
}

#[test]
fn a_function_runs_compiled_from_its_first_call_and_is_compiled_once() {
    let tier = Known::new(&[("leaf", times_ten)]);
    let mut interp = HirInterpreter::new();
    interp.set_wasm_tier(tier.clone());
    let result = interp.call(&three_calls(), "main", vec![]).expect("run");
    assert_eq!(result, ZyntaxValue::Int(60));
    // `main` was refused, and interpreted.
    assert_eq!(tier.asked(), ["main", "leaf"]);
}

#[test]
fn a_refused_function_is_interpreted_and_not_offered_again() {
    let module = three_calls();
    let tier = Known::new(&[]);
    let mut interp = HirInterpreter::new();
    interp.set_wasm_tier(tier.clone());
    for _ in 0..2 {
        let result = interp.call(&module, "main", vec![]).expect("run");
        assert_eq!(result, ZyntaxValue::Int(6));
    }
    assert_eq!(tier.asked(), ["main", "leaf"]);
}

#[test]
fn a_threshold_leaves_the_calls_before_it_to_the_interpreter() {
    let tier = Known::new(&[("leaf", times_ten)]);
    let mut interp = HirInterpreter::new();
    interp.set_wasm_tier(tier);
    interp.set_wasm_jit_threshold(3);
    let result = interp.call(&three_calls(), "main", vec![]).expect("run");
    assert_eq!(result, ZyntaxValue::Int(1 + 2 + 30));
}

/// `f(a: i32, b: f64, c: f32) -> f32`, whose compiled form checks its words.
#[test]
fn numbers_cross_as_words_in_their_own_form() {
    fn body(words: &mut [u64]) -> Result<(), InterpError> {
        assert_eq!(words[0], -7i64 as u64);
        assert_eq!(words[1], 0.1f64.to_bits());
        assert_eq!(words[2], 1.5f32.to_bits() as u64);
        words[0] = (-2.25f32).to_bits() as u64;
        Ok(())
    }
    let mut f = Fun::new(
        "f",
        &[HirType::I32, HirType::F64, HirType::F32],
        HirType::F32,
    );
    let c = f.param(2);
    f.ret(c);
    let mut interp = HirInterpreter::new();
    interp.set_wasm_tier(Known::new(&[("f", body)]));
    let args = vec![
        ZyntaxValue::I32(-7),
        ZyntaxValue::Float(0.1),
        ZyntaxValue::F32(1.5),
    ];
    let result = interp.call(&module(vec![f.finish()]), "f", args);
    assert_eq!(result.expect("run"), ZyntaxValue::F32(-2.25));
}

#[test]
fn an_error_in_compiled_code_reaches_the_host() {
    fn body(_: &mut [u64]) -> Result<(), InterpError> {
        Err(InterpError::DivisionByZero)
    }
    let mut interp = HirInterpreter::new();
    interp.set_wasm_tier(Known::new(&[("leaf", body)]));
    let result = interp.call(&three_calls(), "main", vec![]);
    assert!(
        matches!(result, Err(InterpError::DivisionByZero)),
        "{result:?}"
    );
}
