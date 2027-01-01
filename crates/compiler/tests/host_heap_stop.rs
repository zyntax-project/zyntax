//! A host's collector can stop the world while the runtime's threads idle
//! or compile, and no thread of the program is left waiting for one that the
//! collection holds at the heap's door.
//!
//! The host here stops the world as a real one does: every entered thread
//! has to reach a safepoint or leave, one that enters meanwhile waits for
//! the stop to end, and a stop that is not answered in time fails.
//!
//! The table is process-wide, so this is a test binary of its own, and its
//! tests take turns.

#![cfg(feature = "cranelift-backend")]

mod common;

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicI64, Ordering};
use std::sync::{Condvar, Mutex, MutexGuard};
use std::thread::ThreadId;
use std::time::{Duration, Instant};

use common::Adders;
use zyntax_compiler::host_heap::{self, HeapKind, HostHeap, reference};
use zyntax_compiler::zrtl::{BandPool, zyntax_parallel_for};

/// How long a stop, or a program that must not hang, is given.
const LIMIT: Duration = Duration::from_secs(10);

#[derive(Default)]
struct World {
    /// The entered threads, with their names.
    entered: HashMap<ThreadId, String>,
    /// Those of them at a safepoint.
    parked: usize,
    /// Entries so far, by thread name.
    entries: HashMap<String, usize>,
    stopping: bool,
}

static WORLD: Mutex<Option<World>> = Mutex::new(None);
static CHANGED: Condvar = Condvar::new();

fn world() -> MutexGuard<'static, Option<World>> {
    let mut world = WORLD.lock().unwrap_or_else(|e| e.into_inner());
    world.get_or_insert_with(World::default);
    world
}

fn wait(world: MutexGuard<'static, Option<World>>) -> MutexGuard<'static, Option<World>> {
    CHANGED.wait(world).unwrap_or_else(|e| e.into_inner())
}

fn me() -> (ThreadId, String) {
    let thread = std::thread::current();
    (thread.id(), thread.name().unwrap_or("unnamed").to_string())
}

// A failed assertion in a slot ends the process, which fails the test.

unsafe extern "C" fn thread_enter(_cx: *mut c_void, top: *const u8) {
    let here = 0u8;
    assert!(
        top as usize > std::hint::black_box(&here) as *const u8 as usize,
        "the stack top lies below a frame"
    );
    let (id, name) = me();
    let mut guard = world();
    while guard.as_ref().unwrap().stopping {
        guard = wait(guard);
    }
    let w = guard.as_mut().unwrap();
    *w.entries.entry(name.clone()).or_default() += 1;
    let again = w.entered.insert(id, name);
    assert!(again.is_none(), "{again:?} entered twice");
    CHANGED.notify_all();
}

unsafe extern "C" fn thread_leave(_cx: *mut c_void) {
    let (id, name) = me();
    let left = world().as_mut().unwrap().entered.remove(&id);
    assert!(left.is_some(), "{name} left without having entered");
    CHANGED.notify_all();
}

/// Stop here, if entered, while the host's collector wants it.
fn safepoint() {
    let (id, _) = me();
    let mut guard = world();
    let w = guard.as_mut().unwrap();
    if !w.stopping || !w.entered.contains_key(&id) {
        return;
    }
    w.parked += 1;
    CHANGED.notify_all();
    while guard.as_ref().unwrap().stopping {
        guard = wait(guard);
    }
    guard.as_mut().unwrap().parked -= 1;
}

unsafe extern "C" fn alloc(cx: *mut c_void, size: usize, kind: HeapKind) -> *mut u8 {
    safepoint();
    unsafe { (reference::table().alloc)(cx, size, kind) }
}

/// Ask every entered thread to stop, and hold those that enter.
fn close_heap() {
    world().as_mut().unwrap().stopping = true;
}

fn open_heap() {
    world().as_mut().unwrap().stopping = false;
    CHANGED.notify_all();
}

/// Stop the world from a thread that has not entered, or name the threads
/// that did not stop.
fn stop_the_world() -> Result<(), String> {
    close_heap();
    let deadline = Instant::now() + LIMIT;
    let mut guard = world();
    let result = loop {
        let w = guard.as_ref().unwrap();
        if w.entered.len() == w.parked {
            break Ok(());
        }
        let now = Instant::now();
        if now >= deadline {
            let mut names: Vec<&String> = w.entered.values().collect();
            names.sort();
            break Err(format!("{} of {names:?} stopped", w.parked));
        }
        guard = CHANGED
            .wait_timeout(guard, deadline - now)
            .unwrap_or_else(|e| e.into_inner())
            .0;
    };
    drop(guard);
    open_heap();
    result
}

/// The runtime's threads that only compile never enter.
#[track_caller]
fn no_compiler_entered() {
    let world = world();
    let compilers = world.as_ref().unwrap().entries.keys();
    let compilers: Vec<_> = compilers
        .filter(|name| name.starts_with("zyntax-"))
        .collect();
    assert!(compilers.is_empty(), "{compilers:?} entered");
}

/// Take a turn, with the host's table installed.
fn turn() -> MutexGuard<'static, ()> {
    static TURN: Mutex<()> = Mutex::new(());
    static ONCE: std::sync::Once = std::sync::Once::new();
    let turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    ONCE.call_once(|| {
        // SAFETY: the other tests wait for their turn and no runtime has
        // started, so nothing reads the environment meanwhile.
        unsafe {
            std::env::set_var("ZYNTAX_COMPILE_WORKERS", "2");
            std::env::set_var("ZYNTAX_PARALLEL_THREADS", "4");
        }
        let table = HostHeap {
            alloc,
            thread_enter,
            thread_leave,
            ..reference::table()
        };
        unsafe { host_heap::install(&table) }.expect("installs");
    });
    open_heap();
    turn
}

/// Run `f` on a thread with the stack a first-call compile needs, so that
/// it compiles there, and fail if it hangs.
#[track_caller]
fn on_a_thread<R: Send + 'static>(what: &str, f: impl FnOnce() -> R + Send + 'static) -> R {
    let (send, done) = std::sync::mpsc::channel();
    let thread = std::thread::Builder::new()
        .stack_size(64 << 20)
        .spawn(move || send.send(f()))
        .unwrap();
    match done.recv_timeout(LIMIT * 3) {
        Ok(result) => {
            let _ = thread.join();
            result
        }
        Err(e) => panic!("{what}: {e}"),
    }
}

/// The calling thread as one of the host's own mutators.
struct Mutator;

impl Mutator {
    #[inline(always)]
    fn enter() -> Self {
        let top = 0u8;
        unsafe { thread_enter(std::ptr::null_mut(), std::hint::black_box(&top)) };
        Mutator
    }
}

impl Drop for Mutator {
    fn drop(&mut self) {
        unsafe { thread_leave(std::ptr::null_mut()) };
    }
}

#[test]
fn a_stop_waits_for_no_worker() {
    let _turn = turn();
    on_a_thread("a runtime beside stops", || {
        let mut adders = Adders::loaded(0, 8);
        for _ in 0..20 {
            stop_the_world().expect("idle before any work");
            std::thread::sleep(Duration::from_millis(3));
        }

        // The first calls leave the workers the optimised compiles.
        adders.check_all();
        stop_the_world().expect("with work under way");
        adders.check_all();
        stop_the_world().expect("idle after work");

        // The workers of another module replace these.
        adders.load(100, 4);
        adders.check_all();
        stop_the_world().expect("after a second module");
        drop(adders);
        no_compiler_entered();
    });
}

/// A runtime starts, compiles and stops while the world is stopped.
#[test]
fn the_workers_work_during_a_stop() {
    let _turn = turn();
    for _ in 0..20 {
        close_heap();
        on_a_thread("a runtime during a stop", || {
            let adders = Adders::loaded(0, 2);
            adders.check_all();
            drop(adders);
        });
        open_heap();
        no_compiler_entered();
    }
}

/// Collections run while a thread of the host's makes, calls and stops
/// runtimes.
#[test]
fn stops_side_by_side_with_runtimes_that_come_and_go() {
    static RUNNING: AtomicBool = AtomicBool::new(true);
    let _turn = turn();
    let program = std::thread::Builder::new()
        .stack_size(64 << 20)
        .spawn(|| {
            let _mutator = Mutator::enter();
            for round in 0..40 {
                let adders = Adders::loaded(round * 10, 6);
                safepoint();
                for at in 0..6 {
                    adders.check(at);
                    safepoint();
                }
                adders.check_all();
                drop(adders);
                safepoint();
            }
            RUNNING.store(false, Ordering::Release);
        })
        .unwrap();
    while RUNNING.load(Ordering::Acquire) && !program.is_finished() {
        stop_the_world().expect("a stop beside a running program");
        std::thread::sleep(Duration::from_micros(200));
    }
    program.join().expect("the program");
}

unsafe extern "C" fn add_band(lo: i64, hi: i64, env: *mut u8) {
    let sum = unsafe { &*(env as *const AtomicI64) };
    sum.fetch_add((lo..hi).sum(), Ordering::Relaxed);
}

fn sum_in_bands() {
    let sum = AtomicI64::new(0);
    let env = &sum as *const AtomicI64 as *mut u8;
    unsafe { zyntax_parallel_for(0, 1000, 1, add_band, env) };
    assert_eq!(sum.load(Ordering::Relaxed), 499_500);
}

unsafe extern "C" fn runs_here(_lo: i64, _hi: i64, env: *mut u8) {
    let dispatcher = unsafe { &*(env as *const ThreadId) };
    assert_eq!(std::thread::current().id(), *dispatcher);
}

/// A band can collect, and this table has no slots that tell the host its
/// dispatcher waits, so the dispatcher runs the range and waits for nobody.
#[test]
fn a_dispatch_runs_on_the_thread_that_makes_it() {
    let _turn = turn();
    assert_eq!(BandPool::shared().workers(), 1);
    let dispatcher = std::thread::current().id();
    let env = &dispatcher as *const ThreadId as *mut u8;
    unsafe { zyntax_parallel_for(0, 1000, 1, runs_here, env) };
    sum_in_bands();
    stop_the_world().expect("after a dispatch");
}

/// Collections run while a thread of the host's dispatches.
#[test]
fn stops_side_by_side_with_dispatches() {
    let _turn = turn();
    let program = std::thread::spawn(|| {
        let _mutator = Mutator::enter();
        for _ in 0..3000 {
            sum_in_bands();
            safepoint();
        }
    });
    while !program.is_finished() {
        stop_the_world().expect("a stop beside a dispatch");
        std::thread::sleep(Duration::from_micros(100));
    }
    program.join().expect("the program");
}
