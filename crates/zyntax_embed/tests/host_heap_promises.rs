//! A host's collection does not wait for a thread that waits for a
//! promise, nor for one that waits for another thread's poll of it.

#[path = "../../compiler/tests/stopping_host/mod.rs"]
mod stopping_host;

use std::hint::black_box;
use std::sync::atomic::{AtomicBool, Ordering};

use stopping_host::{calls, chain, collect, intact, program, turn, until};
use zyntax_compiler::host_heap;
use zyntax_embed::{ZyntaxPromise, ZyntaxValue};

extern "C" fn machine(_room: *mut u8) {}

fn promise(poll: extern "C" fn(*mut u8) -> i64) -> ZyntaxPromise {
    ZyntaxPromise::with_poll_fn(machine as *const u8, poll as *const u8, Vec::new())
}

#[test]
fn a_wait_for_a_pending_promise() {
    static SETTLED: AtomicBool = AtomicBool::new(false);
    static POLLED: AtomicBool = AtomicBool::new(false);
    extern "C" fn poll(_machine: *mut u8) -> i64 {
        POLLED.store(true, Ordering::Release);
        7 * i64::from(SETTLED.load(Ordering::Acquire))
    }
    let _turn = turn();
    let thread = program(|| {
        let held = chain(50, 1);
        black_box(&held);
        let value = promise(poll).await_raw();
        assert!(matches!(value, Ok(ZyntaxValue::Int(7))), "{value:?}");
        intact(held, 50, 1)
    });
    until("the first poll", || POLLED.load(Ordering::Acquire));
    for _ in 0..50 {
        collect().expect("a thread that waits for a promise stops");
    }
    SETTLED.store(true, Ordering::Release);
    assert!(thread.join().unwrap(), "the waiting thread's list");
}

#[test]
fn a_wait_for_another_threads_poll() {
    static IN_POLL: AtomicBool = AtomicBool::new(false);
    static GO: AtomicBool = AtomicBool::new(false);
    /// Program code that runs long, and stops for a collection.
    extern "C" fn poll(_machine: *mut u8) -> i64 {
        IN_POLL.store(true, Ordering::Release);
        while !GO.load(Ordering::Acquire) {
            host_heap::safepoint();
        }
        7
    }
    let _turn = turn();
    let polled = promise(poll);
    let poller = program({
        let polled = polled.clone();
        move || polled.await_raw().is_ok()
    });
    until("the poll", || IN_POLL.load(Ordering::Acquire));
    let before = calls().block;
    let other = program(move || polled.is_complete());
    until("the other thread's wait", || calls().block > before);
    for _ in 0..3 {
        collect().expect("both threads stop");
    }
    GO.store(true, Ordering::Release);
    assert!(poller.join().unwrap());
    other.join().unwrap();
}
