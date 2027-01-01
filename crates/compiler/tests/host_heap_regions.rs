//! A thread in a blocking region does not hold up a host's collection, and
//! what its frames hold survives one.

mod stopping_host;

use std::hint::black_box;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use stopping_host::{
    calls, chain, collect, entered, garbage, intact, program, reclaimed, turn, until,
};
use zyntax_compiler::host_heap;

/// Two threads' progress past each other.
#[derive(Clone, Default)]
struct Gate(Arc<AtomicBool>);

impl Gate {
    fn open(&self) {
        self.0.store(true, Ordering::Release);
    }

    fn is_open(&self) -> bool {
        self.0.load(Ordering::Acquire)
    }

    fn pass(&self) {
        while !self.is_open() {
            std::thread::sleep(Duration::from_millis(1));
        }
    }
}

#[test]
fn what_a_blocked_thread_holds_survives() {
    let _turn = turn();
    let (waits, go) = (Gate::default(), Gate::default());
    let thread = program({
        let (waits, go) = (waits.clone(), go.clone());
        move || {
            let held = chain(100, 7);
            black_box(&held);
            host_heap::blocking(|| {
                waits.open();
                go.pass();
            });
            intact(held, 100, 7)
        }
    });
    until("the wait", || waits.is_open());
    for _ in 0..3 {
        let garbage = garbage();
        collect().expect("a thread that waits counts as stopped");
        assert!(reclaimed(&garbage), "the collection reclaimed nothing");
    }
    go.open();
    assert!(thread.join().unwrap(), "the blocked thread's list");
}

/// The end of a region waits out a collection, and the list the thread
/// makes at once afterwards is whole.
#[test]
fn regions_and_allocations_beside_collections() {
    let _turn = turn();
    let thread = program(|| {
        for round in 0..2000 {
            let held = chain(5, round);
            black_box(&held);
            host_heap::blocking(std::thread::yield_now);
            black_box(chain(3, usize::MAX));
            if !intact(held, 5, round) {
                return false;
            }
        }
        true
    });
    assert!(stopping_host::collect_beside(thread));
}

#[test]
fn nested_regions_are_one() {
    let _turn = turn();
    let before = calls();
    let thread = program(|| {
        host_heap::blocking(|| {
            host_heap::blocking(|| host_heap::blocking(|| ()));
            host_heap::safepoint();
            host_heap::blocking(|| ());
        });
        host_heap::blocking(|| ());
        // Out of every region: the host refuses an allocation inside one.
        chain(1, 1);
    });
    thread.join().unwrap();
    let after = calls();
    assert_eq!(after.block - before.block, 2);
    assert_eq!(after.unblock - before.unblock, 2);
    assert_eq!(after.safepoint, before.safepoint, "a safepoint in a region");
}

#[test]
fn a_panic_ends_the_region() {
    let _turn = turn();
    let before = calls();
    let thread = program(|| {
        let held = chain(10, 3);
        black_box(&held);
        let caught = std::panic::catch_unwind(|| {
            host_heap::blocking::<()>(|| {
                // An inner region's end leaves the outer one open.
                let inner = std::panic::catch_unwind(|| {
                    host_heap::blocking::<()>(|| std::panic::panic_any(1))
                });
                assert!(inner.is_err());
                assert_eq!(calls().unblock, calls().block - 1);
                std::panic::panic_any(2)
            })
        });
        assert_eq!(caught.unwrap_err().downcast_ref(), Some(&2));
        // The thread runs program code again, and may block again.
        chain(3, 4);
        host_heap::blocking(|| ());
        intact(held, 10, 3)
    });
    assert!(thread.join().unwrap());
    let after = calls();
    assert_eq!(after.block - before.block, 2);
    assert_eq!(after.unblock - before.unblock, 2);
}

/// A thread that polls answers a stop through the table's own slot.
#[test]
fn a_safepoint_stops_for_a_collection() {
    let _turn = turn();
    let before = calls();
    let go = Gate::default();
    let thread = program({
        let go = go.clone();
        move || {
            while !go.is_open() {
                host_heap::safepoint();
            }
        }
    });
    until("a poll", || calls().safepoint > before.safepoint);
    for _ in 0..3 {
        collect().expect("a thread that polls stops");
    }
    go.open();
    thread.join().unwrap();
    assert_eq!(calls().block, before.block, "a poll made a region");
}

/// A thread waiting for a lock counts as stopped, and holds up nobody once
/// it has the lock.
#[test]
fn a_wait_for_a_lock_does_not_hold_up_a_collection() {
    let _turn = turn();
    static LOCK: Mutex<u32> = Mutex::new(0);
    let before = calls().block;
    let guard = LOCK.lock().unwrap();
    let thread = program(|| {
        let held = chain(20, 9);
        black_box(&held);
        *host_heap::lock(&LOCK).unwrap() += 1;
        intact(held, 20, 9)
    });
    until("the wait for the lock", || calls().block > before);
    collect().expect("a thread that waits for a lock counts as stopped");
    drop(guard);
    assert!(thread.join().unwrap());

    let threads: Vec<_> = (0..4)
        .map(|_| {
            program(|| {
                for _ in 0..500 {
                    let mut n = host_heap::lock(&LOCK).unwrap();
                    *n += 1;
                    drop(n);
                    chain(1, 0);
                }
            })
        })
        .collect();
    for thread in threads {
        stopping_host::collect_beside(thread);
    }
    assert_eq!(*LOCK.lock().unwrap(), 2001);
}

/// A thread that attaches itself is read from then on, and leaves as it
/// ends.
#[test]
fn an_attached_thread_is_read_until_it_ends() {
    let _turn = turn();
    let before = calls();
    let (waits, go) = (Gate::default(), Gate::default());
    let thread = std::thread::Builder::new()
        .name("attached".into())
        .spawn({
            let (waits, go) = (waits.clone(), go.clone());
            move || {
                host_heap::attach();
                host_heap::attach();
                let held = chain(50, 5);
                black_box(&held);
                host_heap::blocking(|| {
                    waits.open();
                    go.pass();
                });
                intact(held, 50, 5)
            }
        })
        .unwrap();
    until("the wait", || waits.is_open());
    assert_eq!(entered(), ["attached"]);
    for _ in 0..3 {
        collect().expect("the attached thread waits");
    }
    go.open();
    assert!(thread.join().unwrap(), "the attached thread's list");
    until("the thread's end", || entered().is_empty());
    assert_eq!(calls().enter - before.enter, 1);
    assert_eq!(calls().leave - before.leave, 1);
}

/// A guard's thread attaches as well, and enters once.
#[test]
fn a_guarded_thread_enters_once() {
    let _turn = turn();
    let before = calls();
    std::thread::spawn(|| {
        let _heap = host_heap::ThreadGuard::enter();
        host_heap::attach();
        chain(5, 1);
    })
    .join()
    .unwrap();
    until("the thread's end", || entered().is_empty());
    assert_eq!(calls().enter - before.enter, 1);
    assert_eq!(calls().leave - before.leave, 1);
}
