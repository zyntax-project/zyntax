//! A plugin's wait costs no region and no copy while the host says that a
//! region does nothing. The flag is process-wide, so the binary holds this
//! test alone.

use std::borrow::Cow;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use zrtl::heap::{blocking, outside_heap, set_blocking, set_region_flag};

static REGIONS: AtomicUsize = AtomicUsize::new(0);
static FLAG: AtomicBool = AtomicBool::new(false);

unsafe extern "C" fn run(call: unsafe extern "C" fn(*mut c_void), data: *mut c_void) {
    REGIONS.fetch_add(1, Ordering::SeqCst);
    unsafe { call(data) };
}

unsafe extern "C" fn poll() {}

#[test]
fn a_region_follows_the_hosts_flag() {
    set_blocking(run, poll);
    let regions = || {
        let before = REGIONS.load(Ordering::SeqCst);
        assert_eq!(blocking(|| 7), 7);
        REGIONS.load(Ordering::SeqCst) - before
    };
    assert_eq!(regions(), 1, "a host that gives no flag");
    assert!(matches!(outside_heap("text"), Cow::Owned(_)));

    // SAFETY: a static.
    unsafe { set_region_flag(&FLAG) };
    assert_eq!(regions(), 0, "the flag is down");
    assert!(matches!(outside_heap("text"), Cow::Borrowed(_)));

    FLAG.store(true, Ordering::SeqCst);
    assert_eq!(regions(), 1, "the flag is up");
    assert!(matches!(outside_heap("text"), Cow::Owned(_)));
}
