//! Loops, early exits, joins, switches and graphs with no structured form,
//! run as WebAssembly and in the interpreter.

#![cfg(feature = "wasm-jit")]

mod wasm_support;

use wasm_support::*;
use zyntax_compiler::hir::*;
use zyntax_compiler::hir_interp::{HirInterpreter, value_to_i64};
use zyntax_compiler::value::ZyntaxValue;
use zyntax_compiler::wasm_backend::WasmBackend;

fn text(f: &HirFunction) -> String {
    let compiled = WasmBackend::new().compile_function(f).expect("compile");
    compiled.validate_full().expect("valid module");
    wasmprinter::print_bytes(&compiled.bytes).expect("print")
}

/// Run `f`, whose parameters and result are `i64`, on each row of `args`.
fn agree(f: HirFunction, args: &[&[i64]]) {
    let compiled = WasmBackend::new().compile_function(&f).expect("compile");
    compiled.validate_full().expect("valid module");
    let calls: Vec<Call> = args
        .iter()
        .map(|row| {
            let row: Vec<Arg> = row.iter().map(|v| Arg::I64(*v)).collect();
            call("entry", &row)
        })
        .collect();
    let Some(outcomes) = run(&compiled.bytes, "{}", &calls) else {
        return;
    };
    let name = f.name.resolve_global().unwrap_or_default();
    let module = module(vec![f]);
    for (row, outcome) in args.iter().zip(outcomes) {
        let values = row.iter().map(|v| ZyntaxValue::Int(*v)).collect();
        let expected = HirInterpreter::new()
            .call(&module, &name, values)
            .expect("interpret");
        assert_eq!(
            Some(outcome.int()),
            value_to_i64(&expected),
            "{name}({row:?})"
        );
    }
}

/// The sum over `i < n` and `j < i` of `i * j`, leaving when it passes
/// `limit`.
fn nested_loops() -> HirFunction {
    let i64t = HirType::I64;
    let mut b = Fun::new("nested", &[HirType::I64, HirType::I64], HirType::I64);
    let (n, limit) = (b.param(0), b.param(1));
    let (zero, one) = (b.i64(0), b.i64(1));
    let entry = b.entry();
    let outer = b.block();
    let inner = b.block();
    let body = b.block();
    let step = b.block();
    let latch = b.block();
    let early = b.block();
    let done = b.block();
    b.goto(outer);

    let i = b.phi(outer, i64t.clone());
    let sum = b.phi(outer, i64t.clone());
    b.at(outer);
    let more = b.bin(BinaryOp::Lt, HirType::Bool, i, n);
    b.branch(more, inner, done);

    let j = b.phi(inner, i64t.clone());
    let acc = b.phi(inner, i64t.clone());
    b.at(inner);
    let inside = b.bin(BinaryOp::Lt, HirType::Bool, j, i);
    b.branch(inside, body, latch);

    b.at(body);
    let product = b.bin(BinaryOp::Mul, i64t.clone(), i, j);
    let grown = b.bin(BinaryOp::Add, i64t.clone(), acc, product);
    let over = b.bin(BinaryOp::Gt, HirType::Bool, grown, limit);
    b.branch(over, early, step);

    b.at(step);
    let next_j = b.bin(BinaryOp::Add, i64t.clone(), j, one);
    b.goto(inner);

    b.at(latch);
    let next_i = b.bin(BinaryOp::Add, i64t.clone(), i, one);
    b.goto(outer);

    b.at(early);
    let negative = b.bin(BinaryOp::Sub, i64t, zero, grown);
    b.ret(negative);
    b.at(done);
    b.ret(sum);

    b.incoming(i, zero, entry);
    b.incoming(i, next_i, latch);
    b.incoming(sum, zero, entry);
    b.incoming(sum, acc, latch);
    b.incoming(j, zero, outer);
    b.incoming(j, next_j, step);
    b.incoming(acc, sum, outer);
    b.incoming(acc, grown, step);
    b.finish()
}

/// Fibonacci by two phis that trade values.
fn trading_phis() -> HirFunction {
    let mut b = Fun::new("trade", &[HirType::I64], HirType::I64);
    let n = b.param(0);
    let (zero, one) = (b.i64(0), b.i64(1));
    let entry = b.entry();
    let header = b.block();
    let body = b.block();
    let done = b.block();
    b.goto(header);
    let left = b.phi(header, HirType::I64);
    let x = b.phi(header, HirType::I64);
    let y = b.phi(header, HirType::I64);
    b.at(header);
    let more = b.bin(BinaryOp::Gt, HirType::Bool, left, zero);
    b.branch(more, body, done);
    b.at(body);
    let next = b.bin(BinaryOp::Add, HirType::I64, x, y);
    let fewer = b.bin(BinaryOp::Sub, HirType::I64, left, one);
    b.goto(header);
    b.at(done);
    b.ret(x);
    for (phi, first, again) in [(left, n, fewer), (x, zero, y), (y, one, next)] {
        b.incoming(phi, first, entry);
        b.incoming(phi, again, body);
    }
    b.finish()
}

/// Two blocks that go to each other, entered at either one.
fn two_entry_loop() -> HirFunction {
    let mut b = Fun::new("two_entries", &[HirType::I64, HirType::I64], HirType::I64);
    let (n, which) = (b.param(0), b.param(1));
    let (zero, one, three) = (b.i64(0), b.i64(1), b.i64(3));
    let entry = b.entry();
    let left = b.block();
    let right = b.block();
    let done = b.block();
    let first = b.bin(BinaryOp::Eq, HirType::Bool, which, zero);
    b.branch(first, left, right);

    let at_left = b.phi(left, HirType::I64);
    b.at(left);
    let plus = b.bin(BinaryOp::Add, HirType::I64, at_left, one);
    let stop = b.bin(BinaryOp::Gt, HirType::Bool, plus, n);
    b.branch(stop, done, right);

    let at_right = b.phi(right, HirType::I64);
    b.at(right);
    let times = b.bin(BinaryOp::Mul, HirType::I64, at_right, three);
    let end = b.bin(BinaryOp::Gt, HirType::Bool, times, n);
    b.branch(end, done, left);

    let result = b.phi(done, HirType::I64);
    b.at(done);
    b.ret(result);
    b.incoming(at_left, one, entry);
    b.incoming(at_left, times, right);
    b.incoming(at_right, one, entry);
    b.incoming(at_right, plus, left);
    b.incoming(result, plus, left);
    b.incoming(result, times, right);
    b.finish()
}

/// A switch on `cases`, each giving a phi its position, inside a loop that
/// adds the results for `x`, `x + 1` and `x + 2`. The case `shared` goes
/// where the default goes.
fn switch_in_loop(name: &str, cases: &[i64], shared: i64) -> HirFunction {
    let mut b = Fun::new(name, &[HirType::I64], HirType::I64);
    let x = b.param(0);
    let (zero, one, three, other) = (b.i64(0), b.i64(1), b.i64(3), b.i64(-7));
    let entry = b.entry();
    let header = b.block();
    let body = b.block();
    let join = b.block();
    let done = b.block();
    b.goto(header);
    let k = b.phi(header, HirType::I64);
    let sum = b.phi(header, HirType::I64);
    b.at(header);
    let more = b.bin(BinaryOp::Lt, HirType::Bool, k, three);
    b.branch(more, body, done);
    b.at(body);
    let value = b.bin(BinaryOp::Add, HirType::I64, x, k);
    let picked = b.phi(join, HirType::I64);
    let mut arms = Vec::new();
    for (i, case) in cases.iter().enumerate() {
        let arm = b.block();
        let position = b.i64(10 + i as i64);
        b.at(arm);
        b.goto(join);
        b.incoming(picked, position, arm);
        arms.push((HirConstant::I64(*case), arm));
    }
    arms.push((HirConstant::I64(shared), join));
    b.at(body);
    b.end(HirTerminator::Switch {
        value,
        default: join,
        cases: arms,
    });
    b.incoming(picked, other, body);
    b.at(join);
    let grown = b.bin(BinaryOp::Add, HirType::I64, sum, picked);
    let next = b.bin(BinaryOp::Add, HirType::I64, k, one);
    b.goto(header);
    b.at(done);
    b.ret(sum);
    b.incoming(k, zero, entry);
    b.incoming(k, next, join);
    b.incoming(sum, zero, entry);
    b.incoming(sum, grown, join);
    b.finish()
}

#[test]
fn nested_loops_with_an_early_exit() {
    let f = nested_loops();
    assert!(!text(&f).contains("br_table"), "a loop needs no dispatch");
    agree(f, &[&[0, 100], &[7, 1_000_000], &[40, 5_000], &[1, 0]]);
}

#[test]
fn phis_that_trade_values() {
    let f = trading_phis();
    assert!(!text(&f).contains("br_table"));
    agree(f, &[&[0], &[1], &[2], &[30], &[90]]);
}

#[test]
fn a_loop_entered_at_two_places_dispatches() {
    let f = two_entry_loop();
    assert!(text(&f).contains("br_table"));
    agree(f, &[&[100, 0], &[100, 1], &[0, 0], &[5_000_000, 1]]);
}

#[test]
fn switches_close_together_and_far_apart() {
    let dense = switch_in_loop("dense", &[3, 4, 5, 7, 8], 6);
    assert!(text(&dense).contains("br_table"));
    let sparse = switch_in_loop("sparse", &[-5, 90, i64::MIN, i64::MAX], 1000);
    assert!(!text(&sparse).contains("br_table"));
    let rows: Vec<[i64; 1]> = [
        2,
        3,
        7,
        8,
        9,
        -6,
        998,
        89,
        0,
        i64::MIN,
        i64::MAX - 2,
        (1 << 32) + 3,
    ]
    .iter()
    .map(|v| [*v])
    .collect();
    let rows: Vec<&[i64]> = rows.iter().map(|r| r.as_slice()).collect();
    agree(dense, &rows);
    agree(sparse, &rows);
}
