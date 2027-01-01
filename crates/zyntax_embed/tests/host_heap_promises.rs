//! A host's collection does not wait for a thread that waits for a
//! promise, nor for one that waits for another thread's poll of it. A wait
//! that goes on sleeps, and one whose machine advances does not.

#[path = "../../compiler/tests/stopping_host/mod.rs"]
mod stopping_host;

use std::hint::black_box;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use stopping_host::{
    blocked, calls, chain, collect, entered, entering, intact, program, turn, until,
};
use zyntax_compiler::host_heap;
use zyntax_embed::{PromiseAllSettled, PromiseRace, ZyntaxPromise, ZyntaxValue};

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

/// The thread behind `then` or `catch` has no part in the heap until the
/// promise settles, and is read while the callback runs.
#[test]
fn a_callback_of_a_pending_promise() {
    fn callback(number: i64) -> ZyntaxValue {
        let held = chain(50, 3);
        black_box(&held);
        for _ in 0..50 {
            black_box(chain(5, 4));
        }
        assert!(intact(held, 50, 3), "the callback's list");
        ZyntaxValue::Int(number)
    }
    let _turn = turn();
    for fails in [false, true] {
        let pending = promise(never);
        let before = calls().enter;
        let after = if fails {
            pending.catch(|_| callback(2))
        } else {
            pending.then(|_| callback(1))
        };
        // Long enough for the thread to start.
        std::thread::sleep(std::time::Duration::from_millis(50));
        for _ in 0..20 {
            collect().expect("a collection before the promise settles");
        }
        assert_eq!(calls().enter, before, "a thread with nothing to run");
        assert_eq!((entered(), entering()), (Vec::new(), 0));

        if fails {
            pending.cancel();
        } else {
            pending.set_poll_fn(settles as *const u8);
            pending.poll();
            pending.poll();
        }
        while after.is_pending() {
            collect().expect("a collection beside the callback");
            std::thread::sleep(std::time::Duration::from_micros(50));
        }
        let state = after.state();
        let number = 1 + i64::from(fails);
        assert!(
            matches!(state, zyntax_embed::PromiseState::Ready(ZyntaxValue::Int(n)) if n == number),
            "{state:?}"
        );
        assert_eq!(calls().enter, before + 1);
        until("the thread's end", || entered().is_empty());
    }
}

extern "C" fn never(_machine: *mut u8) -> i64 {
    0
}

extern "C" fn settles(_machine: *mut u8) -> i64 {
    9
}

/// The promise of the pair a compiled entry returns.
fn compiled(poll: extern "C" fn(*mut u8) -> i64) -> ZyntaxPromise {
    let words = || unsafe { zyntax_compiler::pool_alloc::zyntax_alloc(16) } as *mut usize;
    let (made, room) = (words(), words());
    unsafe {
        made.write(room as usize);
        made.add(1).write(poll as *const () as usize);
        ZyntaxPromise::adopt(made as *mut u8)
    }
}

/// How a thread waits for a promise, and the number it settles with.
type Wait = fn(ZyntaxPromise) -> i64;

const WAITS: [(&str, Wait); 5] = [
    ("await_raw", |p| number(p.await_raw().unwrap())),
    ("await_result", |p| p.await_result().unwrap()),
    ("await_with_timeout", |p| {
        number(p.await_with_timeout(Duration::from_secs(60)).unwrap())
    }),
    ("a race", |p| {
        let first = PromiseRace::new(vec![p]).await_first_with_timeout(Duration::MAX);
        number(first.unwrap().1)
    }),
    ("all settled", |p| {
        match PromiseAllSettled::new(vec![p]).await_all().remove(0) {
            zyntax_embed::SettledResult::Fulfilled(value) => number(value),
            zyntax_embed::SettledResult::Rejected(why) => panic!("{why}"),
        }
    }),
];

fn number(value: ZyntaxValue) -> i64 {
    match value {
        ZyntaxValue::Int(n) => n,
        other => panic!("{other:?}"),
    }
}

/// A host takes a thread that waits often for an active one, so a wait for
/// something outside is a few long regions.
#[test]
fn a_pending_wait_is_a_few_regions() {
    static SETTLED: AtomicBool = AtomicBool::new(false);
    extern "C" fn poll(_machine: *mut u8) -> i64 {
        7 * i64::from(SETTLED.load(Ordering::Acquire))
    }
    /// A plugin's, which an entry made the machine for.
    extern "C" fn plugin(_machine: *mut u8) -> i64 {
        match SETTLED.load(Ordering::Acquire) {
            true => zrtl::PollResult::Ready(7).to_abi(),
            false => zrtl::PollResult::Pending.to_abi(),
        }
    }
    let _turn = turn();
    // Making a runtime tells the SDK what a wait outside is told to.
    zyntax_embed::TieredRuntime::development().expect("a runtime");
    let made = [(false, "its own"), (true, "a plugin's")];
    for ((name, wait), (by_a_plugin, whose)) in WAITS
        .iter()
        .flat_map(|wait| made.iter().map(move |made| (wait, made)))
    {
        let name = format!("{name}, {whose} machine");
        let wait = *wait;
        SETTLED.store(false, Ordering::Release);
        let pending = match by_a_plugin {
            true => compiled(plugin),
            false => promise(poll),
        };
        let waited = pending.clone();
        let before = calls().block;
        let thread = program(move || wait(waited));
        std::thread::sleep(Duration::from_secs(1));
        let regions = calls().block - before;
        assert!(regions <= 20, "{name}: {regions} regions in a second");
        until("the sleep", || blocked("program"));
        let polls = pending.poll_count();
        std::thread::sleep(Duration::from_secs(1));
        let polls = pending.poll_count() - polls;
        assert!(polls <= 20, "{name}: {polls} polls in the next second");
        collect().expect("a thread that sleeps for a promise counts as stopped");
        SETTLED.store(true, Ordering::Release);
        assert_eq!(thread.join().unwrap(), 7, "{name}");
    }
}

/// A machine that gives the thread up after each of its steps is polled
/// again at once, whether a compiled entry made it or the promise did.
#[test]
fn a_machine_that_advances_is_not_slept_on() {
    const STEPS: i64 = 20_000;
    static LEFT: AtomicUsize = AtomicUsize::new(0);
    /// What changes lies outside the machine, which shows none of it.
    extern "C" fn outside(_machine: *mut u8) -> i64 {
        7 * i64::from(LEFT.fetch_sub(1, Ordering::SeqCst) == 1)
    }
    extern "C" fn inside(machine: *mut u8) -> i64 {
        // SAFETY: a machine the promise allocated, of 64 bytes.
        let step = unsafe { &mut *(machine as *mut i64) };
        *step += 1;
        7 * i64::from(*step == STEPS)
    }
    let _turn = turn();
    for (name, wait) in WAITS {
        for made_by_an_entry in [true, false] {
            LEFT.store(STEPS as usize, Ordering::SeqCst);
            let started = Instant::now();
            let thread = program(move || {
                wait(if made_by_an_entry {
                    compiled(outside)
                } else {
                    promise(inside)
                })
            });
            assert_eq!(thread.join().unwrap(), 7, "{name}");
            // A sleep of a millisecond for each step would take longer.
            let took = started.elapsed();
            assert!(took < Duration::from_secs(10), "{name}: {took:?}");
        }
    }
}

/// A thread that sleeps for a promise wakes as another thread settles it.
#[test]
fn a_cancel_wakes_what_waits() {
    let _turn = turn();
    let pending = promise(never);
    let thread = program({
        let pending = pending.clone();
        move || pending.await_raw().is_err()
    });
    until("the wait", || blocked("program"));
    let caught = pending.catch(|_| ZyntaxValue::Int(3));
    let passed = pending.then(|_| ZyntaxValue::Int(4));
    std::thread::sleep(Duration::from_millis(20));
    assert!(caught.is_pending() && passed.is_pending());
    pending.cancel();
    assert!(thread.join().unwrap());
    until("the callback", || !caught.is_pending());
    until("the passing on", || passed.is_cancelled());
    assert!(
        matches!(
            caught.state(),
            zyntax_embed::PromiseState::Ready(ZyntaxValue::Int(3))
        ),
        "{caught_state:?}",
        caught_state = caught.state()
    );
}

/// The threads behind `then` and `catch` use no processor while the
/// promise is pending.
#[cfg(unix)]
#[test]
fn a_callback_thread_sleeps() {
    unsafe extern "C" {
        /// The process's processor time, in microseconds on a Unix system.
        fn clock() -> std::ffi::c_long;
    }
    let _turn = turn();
    let pending = promise(never);
    let after: Vec<_> = (0..4)
        .map(|n| match n % 2 {
            0 => pending.then(|v| v),
            _ => pending.catch(|_| ZyntaxValue::Int(1)),
        })
        .collect();
    std::thread::sleep(Duration::from_millis(50));
    let before = unsafe { clock() };
    std::thread::sleep(Duration::from_millis(500));
    let used = unsafe { clock() } - before;
    assert!(used < 250_000, "{used} microseconds of processor time");
    pending.cancel();
    until("the callbacks", || after.iter().all(|p| !p.is_pending()));
}
