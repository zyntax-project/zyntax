#![cfg(feature = "cranelift-backend")]

//! Which loops carry a baseline back-edge probe: every loop by default, and only those that
//! make no call once the backend is told to skip the calling ones.

mod common;

use common::counted_loop;
use zyntax_compiler::cranelift_backend::CraneliftBackend;
use zyntax_compiler::hir::{HirCallable, HirFunction, HirId, HirInstruction, Intrinsic};
use zyntax_compiler::osr::{Dominators, find_loop_headers, headers_without_calls};

fn probe_sites(function: &HirFunction, calling_loops: bool) -> usize {
    let mut backend = CraneliftBackend::new().expect("backend");
    backend.set_probe_calling_loops(calling_loops);
    backend.set_compile_tier(0);
    backend.set_compile_bead_id(0xBEAD);
    backend
        .compile_function(function.id, function)
        .expect("tier-0 compile");
    backend.take_probe_sites().len()
}

fn with_call_in_header(callee: HirCallable) -> HirFunction {
    let (mut function, header): (HirFunction, HirId) = counted_loop();
    function
        .blocks
        .get_mut(&header)
        .expect("the header")
        .instructions
        .push(HirInstruction::Call {
            result: None,
            callee,
            args: Vec::new(),
            type_args: Vec::new(),
            const_args: Vec::new(),
            is_tail: false,
        });
    function
}

#[test]
fn a_loop_of_plain_arithmetic_is_probed() {
    let (function, _) = counted_loop();
    assert!(probe_sites(&function, false) > 0);
}

#[test]
fn a_loop_that_calls_a_function_is_not_probed_when_calling_loops_are_skipped() {
    let function = with_call_in_header(HirCallable::Symbol("callee_in_the_loop".into()));
    assert_eq!(probe_sites(&function, false), 0);
}

#[test]
fn a_loop_that_calls_a_function_is_probed_by_default() {
    let function = with_call_in_header(HirCallable::Symbol("callee_in_the_loop".into()));
    assert!(probe_sites(&function, true) > 0);
}

#[test]
fn an_intrinsic_is_not_a_call() {
    let function = with_call_in_header(HirCallable::Intrinsic(Intrinsic::Memset));
    let headers = find_loop_headers(&function);
    let dominators = Dominators::compute(&function);
    assert_eq!(
        headers_without_calls(&function, &headers, &dominators).len(),
        headers.len()
    );
}
