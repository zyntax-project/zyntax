//! A host's collection reads the stack of the fiber a thread waits on, and
//! of those below it, whichever thread collects.

#[path = "../../../compiler/tests/stopping_host/mod.rs"]
mod stopping_host;

use std::hint::black_box;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use stopping_host::{chain, collect, garbage, intact, program, reclaimed, turn, until};
use zyntax_compiler::fiber_backend::{FIBER_STEP_DONE, FIBER_STEP_YIELDED, unpack_fiber_step};
use zyntax_compiler::{host_heap, zrtl};

static WAITS: AtomicBool = AtomicBool::new(false);
static GO: AtomicBool = AtomicBool::new(false);

fn fiber(body: extern "C" fn()) -> usize {
    krio_adapter::fiber::install();
    unsafe { zrtl::krio_fiber_new(body as *mut u8, 256 << 10) as usize }
}

fn resume(fiber: usize) -> i64 {
    let step = unsafe { zrtl::krio_fiber_resume(fiber as *mut _) };
    unpack_fiber_step(step).0
}

fn wait_here() {
    host_heap::blocking(|| {
        WAITS.store(true, Ordering::Release);
        while !GO.load(Ordering::Acquire) {
            std::thread::sleep(Duration::from_millis(1));
        }
    });
}

/// Waits with a list that only this fiber's frame refers to.
extern "C" fn waits() {
    let held = chain(50, 2);
    black_box(&held);
    wait_here();
    assert!(intact(held, 50, 2), "the list of the fiber that waits");
}

/// Runs the fiber above, with a list of its own.
extern "C" fn runs_another() {
    let held = chain(50, 1);
    black_box(&held);
    let inner = fiber(waits);
    assert_eq!(resume(inner), FIBER_STEP_DONE);
    unsafe { zrtl::krio_fiber_free(inner as *mut _) };
    assert!(intact(held, 50, 1), "the list of the fiber below");
}

/// Yields with a list that only its frame refers to.
extern "C" fn yields() {
    let held = chain(50, 3);
    black_box(&held);
    unsafe { zrtl::krio_fiber_yield(1) };
    assert!(intact(held, 50, 3), "the suspended fiber's list");
}

#[test]
fn a_thread_waits_on_a_fiber() {
    let _turn = turn();
    WAITS.store(false, Ordering::Release);
    GO.store(false, Ordering::Release);
    let thread = program(|| {
        let held = chain(50, 0);
        black_box(&held);
        let suspended = fiber(yields);
        assert_eq!(resume(suspended), FIBER_STEP_YIELDED);
        let outer = fiber(runs_another);
        assert_eq!(resume(outer), FIBER_STEP_DONE);
        assert_eq!(resume(suspended), FIBER_STEP_DONE);
        unsafe {
            zrtl::krio_fiber_free(outer as *mut _);
            zrtl::krio_fiber_free(suspended as *mut _);
        }
        intact(held, 50, 0)
    });
    until("the wait", || WAITS.load(Ordering::Acquire));
    for _ in 0..3 {
        let garbage = garbage();
        collect().expect("a thread that waits on a fiber counts as stopped");
        assert!(reclaimed(&garbage), "the collection reclaimed nothing");
    }
    GO.store(true, Ordering::Release);
    assert!(thread.join().unwrap(), "the thread's own list");
}

/// The collection starts on the fiber itself.
#[test]
fn a_fiber_collects() {
    extern "C" fn collects() {
        let held = chain(50, 4);
        black_box(&held);
        collect().expect("the one thread");
        assert!(intact(held, 50, 4), "the list of the fiber that collects");
    }
    let _turn = turn();
    let thread = program(|| {
        let held = chain(50, 5);
        black_box(&held);
        let f = fiber(collects);
        assert_eq!(resume(f), FIBER_STEP_DONE);
        unsafe { zrtl::krio_fiber_free(f as *mut _) };
        intact(held, 50, 5)
    });
    assert!(thread.join().unwrap(), "the thread's own list");
}
