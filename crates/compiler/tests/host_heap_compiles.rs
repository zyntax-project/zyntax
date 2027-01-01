//! Collections run while the program's threads make, call and stop
//! runtimes, with first calls that compile on other threads and threads
//! that wait for each other's compiles.

#![cfg(feature = "cranelift-backend")]

mod common;
mod stopping_host;

use std::hint::black_box;

use common::Adders;
use stopping_host::{STACK, calls, chain, collect_beside, intact, program_on, turn, until};
use zyntax_compiler::host_heap;

/// Too small for a compile, which then runs on a thread of its own while
/// the caller waits.
const SMALL: usize = 8 << 20;

fn first_calls_with_a_list(rounds: i32) -> bool {
    (0..rounds).all(|round| {
        let held = chain(20, round as usize);
        black_box(&held);
        let adders = Adders::loaded(round * 10, 6);
        adders.check_all();
        adders.check_all();
        drop(adders);
        intact(held, 20, round as usize)
    })
}

fn no_thread_stays() {
    until("every thread's end", || stopping_host::entered().is_empty());
}

#[test]
fn first_calls_compile_on_another_thread() {
    let _turn = turn();
    let before = calls().block;
    let thread = program_on(SMALL, || first_calls_with_a_list(40));
    assert!(collect_beside(thread), "the waiting thread's list");
    assert!(calls().block > before, "no call waited for its compile");
    no_thread_stays();
}

#[test]
fn first_calls_compile_where_they_are_made() {
    let _turn = turn();
    let thread = program_on(STACK, || first_calls_with_a_list(40));
    assert!(collect_beside(thread), "the compiling thread's list");
    no_thread_stays();
}

/// Each function is called first by two threads at once, so one of them
/// waits for the other's compile.
#[test]
fn two_threads_wait_for_one_compile() {
    let _turn = turn();
    let thread = program_on(SMALL, || {
        (0..30).all(|round| {
            let adders = Adders::loaded(round * 10, 6);
            let entries = adders.entries.clone();
            let other = program_on(SMALL, move || {
                let held = chain(20, 1);
                black_box(&held);
                for (call, n) in entries {
                    assert_eq!(call(1), n + 1);
                }
                intact(held, 20, 1)
            });
            let held = chain(20, 2);
            black_box(&held);
            adders.check_all();
            let theirs = host_heap::blocking(|| other.join()).unwrap();
            theirs && intact(held, 20, 2)
        })
    });
    assert!(collect_beside(thread), "a waiting thread's list");
    no_thread_stays();
}
