//! A program runs under the interpreter's lock. A thread that waits for
//! that lock does not hold up a collection that the program stops for.

#[path = "../../compiler/tests/stopping_host/mod.rs"]
mod stopping_host;

use std::hint::black_box;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use stopping_host::{chain, collect, intact, program, turn, until};
use zyntax_compiler::host_heap;
use zyntax_compiler::tiered_backend::TieredConfig;
use zyntax_compiler::zrtl::{MAX_PARAMS, TypeTag, ZrtlSigFlags, ZrtlSymbolSig};
use zyntax_embed::{TieredRuntime, ZyntaxRuntime, ZyntaxValue};
use zyntax_typed_ast::{PrimitiveType, Span, Type, TypedASTBuilder, TypedProgram, Visibility};

const STOP: &str = "$Test$stop_often";

static RUNS: AtomicBool = AtomicBool::new(false);
static GO: AtomicBool = AtomicBool::new(false);

/// A long stretch of the program, which stops for collections.
extern "C" fn stop_often() -> i64 {
    RUNS.store(true, Ordering::SeqCst);
    while !GO.load(Ordering::SeqCst) {
        host_heap::safepoint();
    }
    7
}

fn signature() -> ZrtlSymbolSig {
    ZrtlSymbolSig {
        param_count: 0,
        flags: ZrtlSigFlags::EFFECTFUL,
        return_type: TypeTag::I64,
        params: [TypeTag::VOID; MAX_PARAMS],
    }
}

/// `run()`, which calls [`stop_often`].
fn calls_out() -> TypedProgram {
    let mut b = TypedASTBuilder::new();
    let span = Span::new(0, 0);
    let ty = Type::Primitive(PrimitiveType::I64);
    let stop = b.extern_function(STOP, vec![], ty.clone(), Visibility::Public, span);
    let callee = b.variable(STOP, Type::Any, span);
    let call = b.call_positional(callee, vec![], ty.clone(), span);
    let ret = b.return_stmt(call, span);
    let body = b.block(vec![ret], span);
    let run = b.function("run", vec![], ty, body, Visibility::Public, false, span);
    b.program(vec![stop, run], span)
}

/// A runtime that several threads call, as its locks allow.
struct Shared<R>(R);
// SAFETY: the calls below go through the runtime's own locks.
unsafe impl<R> Send for Shared<R> {}
unsafe impl<R> Sync for Shared<R> {}

fn two_threads_call<R: 'static>(runtime: R, call: fn(&R) -> ZyntaxValue) {
    RUNS.store(false, Ordering::SeqCst);
    GO.store(false, Ordering::SeqCst);
    let runtime = Arc::new(Shared(runtime));
    let calls = |runtime: Arc<Shared<R>>, tag: usize, wants: &Arc<AtomicBool>| {
        let wants = wants.clone();
        program(move || {
            let held = chain(50, tag);
            black_box(&held);
            wants.store(true, Ordering::SeqCst);
            let value = call(&runtime.0);
            assert!(matches!(value, ZyntaxValue::Int(7)), "{value:?}");
            intact(held, 50, tag)
        })
    };
    let (first, second) = (Arc::default(), Arc::<AtomicBool>::default());
    let runs = calls(runtime.clone(), 1, &first);
    until("the program", || RUNS.load(Ordering::SeqCst));
    let waits = calls(runtime.clone(), 2, &second);
    until("the second call", || second.load(Ordering::SeqCst));
    std::thread::sleep(Duration::from_millis(50));
    let collections = (0..3).try_for_each(|_| collect());
    GO.store(true, Ordering::SeqCst);
    assert!(runs.join().unwrap(), "the running thread's list");
    assert!(waits.join().unwrap(), "the waiting thread's list");
    collections.expect("a thread that waits for the interpreter stops");
}

#[test]
fn a_thread_waits_for_the_tiered_runtimes_interpreter() {
    let _turn = turn();
    let mut runtime = TieredRuntime::new(TieredConfig {
        baseline_threshold: u32::MAX,
        enable_osr: false,
        ..Default::default()
    })
    .expect("a runtime");
    runtime.register_function_typed(STOP, stop_often as *const u8, signature());
    runtime.finalize_runtime_symbols().expect("links");
    runtime
        .compile_typed_program(calls_out())
        .expect("compiles");
    two_threads_call(runtime, |r| r.call_raw("run", &[]).expect("runs"));
}

#[test]
fn a_thread_waits_for_the_runtimes_interpreter() {
    let _turn = turn();
    let mut runtime = ZyntaxRuntime::new().expect("a runtime");
    runtime.register_function_typed(STOP, stop_often as *const u8, signature());
    runtime.finalize_runtime_symbols().expect("links");
    runtime
        .compile_typed_program(calls_out())
        .expect("compiles");
    two_threads_call(runtime, |r| {
        r.call_function_raw("run", Vec::new()).expect("runs")
    });
}
