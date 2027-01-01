//! A program's heap that checks what a plugin holds while it allocates
//! there. An allocation can wait for a collection, and the collection for
//! a thread that waits for the plugin's lock.
//!
//! The allocator is process-wide, so a test binary that installs it holds
//! nothing else.

use std::cell::Cell;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Mutex, mpsc};
use std::time::Duration;

/// What another thread does at each allocation.
static OTHER: Mutex<Option<fn()>> = Mutex::new(None);
static ALLOCATIONS: AtomicUsize = AtomicUsize::new(0);
static HELD_UP: AtomicBool = AtomicBool::new(false);

thread_local! {
    static CHECKS: Cell<bool> = const { Cell::new(false) };
}

const ROOM: usize = 16;

fn layout(size: usize) -> std::alloc::Layout {
    std::alloc::Layout::from_size_align(size + ROOM, ROOM).unwrap()
}

unsafe extern "C" fn alloc(size: usize) -> *mut u8 {
    if CHECKS.get() {
        ALLOCATIONS.fetch_add(1, Ordering::SeqCst);
        let other = OTHER.lock().unwrap().expect("what another thread does");
        let (send, done) = mpsc::channel();
        std::thread::spawn(move || {
            other();
            let _ = send.send(());
        });
        if done.recv_timeout(Duration::from_secs(10)).is_err() {
            HELD_UP.store(true, Ordering::SeqCst);
            CHECKS.set(false);
        }
    }
    // The size lies before the block, for its release.
    let base = std::alloc::alloc(layout(size));
    (base as *mut usize).write(size);
    base.add(ROOM)
}

unsafe extern "C" fn free(block: *mut u8) {
    if !block.is_null() {
        let base = block.sub(ROOM);
        std::alloc::dealloc(base, layout((base as *const usize).read()));
    }
}

/// Before the first allocation of the process.
pub fn install(other: fn()) {
    zrtl::heap::set_allocator(alloc, free);
    *OTHER.lock().unwrap() = Some(other);
}

/// Run `f`, which allocates, and check that another thread's use of the
/// plugin goes on at each allocation.
#[track_caller]
pub fn allocates_outside_locks<R>(what: &str, f: impl FnOnce() -> R) -> R {
    let before = ALLOCATIONS.load(Ordering::SeqCst);
    CHECKS.set(true);
    let result = f();
    CHECKS.set(false);
    assert!(!HELD_UP.load(Ordering::SeqCst), "{what} allocates under a lock");
    assert!(ALLOCATIONS.load(Ordering::SeqCst) > before, "{what} allocates nothing");
    result
}
