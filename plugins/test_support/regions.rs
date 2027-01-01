//! Counts the blocking regions of a host that installed them.

use std::ffi::c_void;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Once;

static REGIONS: AtomicUsize = AtomicUsize::new(0);

unsafe extern "C" fn run(call: unsafe extern "C" fn(*mut c_void), data: *mut c_void) {
    REGIONS.fetch_add(1, Ordering::SeqCst);
    unsafe { call(data) };
}

unsafe extern "C" fn poll() {}

/// The regions `f` makes. One test of a binary counts.
pub fn regions<R>(f: impl FnOnce() -> R) -> (R, usize) {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| zrtl::heap::set_blocking(run, poll));
    let before = REGIONS.load(Ordering::SeqCst);
    let result = f();
    (result, REGIONS.load(Ordering::SeqCst) - before)
}
