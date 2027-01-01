//! A band can collect: the thread that dispatched it waits in a region,
//! and so do the pool's idle threads.

mod stopping_host;

use std::collections::HashSet;
use std::hint::black_box;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::thread::ThreadId;

use stopping_host::{blocked, chain, collect, collect_beside, intact, program};
use zyntax_compiler::host_heap;
use zyntax_compiler::zrtl::{BandPool, zyntax_parallel_for};

fn turn() -> std::sync::MutexGuard<'static, ()> {
    let turn = stopping_host::turn();
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        // SAFETY: the other tests wait for their turn, so nothing reads the
        // environment meanwhile.
        unsafe { std::env::set_var("ZYNTAX_PARALLEL_THREADS", "4") };
        assert_eq!(BandPool::shared().workers(), 4);
    });
    turn
}

fn wait_for(done: impl Fn() -> bool) {
    while !done() {
        host_heap::safepoint();
        std::thread::yield_now();
    }
}

struct Dispatch {
    dispatcher: ThreadId,
    /// A pool thread has a band.
    taken: AtomicBool,
    collected: AtomicUsize,
}

unsafe extern "C" fn collects_as_the_dispatcher_waits(_lo: i64, _hi: i64, env: *mut u8) {
    let dispatch = unsafe { &*(env as *const Dispatch) };
    if std::thread::current().id() == dispatch.dispatcher {
        return wait_for(|| dispatch.taken.load(Ordering::Acquire));
    }
    dispatch.taken.store(true, Ordering::Release);
    let held = chain(50, 2);
    black_box(&held);
    wait_for(|| blocked("program"));
    collect().expect("a collection as the dispatcher waits");
    assert!(intact(held, 50, 2), "the band's list");
    dispatch.collected.fetch_add(1, Ordering::Relaxed);
}

#[test]
fn a_band_collects_as_the_dispatcher_waits() {
    let _turn = turn();
    let thread = program(|| {
        let held = chain(50, 1);
        black_box(&held);
        for _ in 0..20 {
            let dispatch = Dispatch {
                dispatcher: std::thread::current().id(),
                taken: AtomicBool::new(false),
                collected: AtomicUsize::new(0),
            };
            let env = &dispatch as *const Dispatch as *mut u8;
            unsafe { zyntax_parallel_for(0, 8, 1, collects_as_the_dispatcher_waits, env) };
            assert!(dispatch.collected.load(Ordering::Relaxed) > 0);
        }
        intact(held, 50, 1)
    });
    assert!(thread.join().unwrap(), "the dispatcher's list");
}

static THREADS: Mutex<Option<HashSet<ThreadId>>> = Mutex::new(None);

unsafe extern "C" fn allocates(lo: i64, hi: i64, env: *mut u8) {
    let broken = unsafe { &*(env as *const AtomicUsize) };
    let id = std::thread::current().id();
    THREADS
        .lock()
        .unwrap()
        .get_or_insert_with(HashSet::new)
        .insert(id);
    for i in lo..hi {
        let held = chain(20, i as usize);
        black_box(&held);
        black_box(chain(20, usize::MAX));
        if !intact(held, 20, i as usize) {
            broken.fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// Bands run on several threads while another thread collects.
#[test]
fn dispatches_beside_collections() {
    let _turn = turn();
    let thread = program(|| {
        let held = chain(50, 1);
        black_box(&held);
        let broken = AtomicUsize::new(0);
        for _ in 0..50 {
            let env = &broken as *const AtomicUsize as *mut u8;
            unsafe { zyntax_parallel_for(0, 200, 1, allocates, env) };
        }
        assert_eq!(broken.load(Ordering::Relaxed), 0, "bands' lists");
        intact(held, 50, 1)
    });
    assert!(collect_beside(thread), "the dispatcher's list");
    let threads = THREADS.lock().unwrap().take().unwrap();
    assert!(threads.len() > 1, "one thread ran every band");
}
