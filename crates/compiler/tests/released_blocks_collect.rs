//! Where a program sees objects die, storage it releases and takes again
//! brings on a collection like any other.
//!
//! One test to a process: the collector belongs to the thread that
//! enabled it.

#![cfg(not(target_arch = "wasm32"))]

use zyntax_compiler::collector;
use zyntax_compiler::pool_alloc::{zyntax_alloc, zyntax_free};

/// A size no other code in the process asks the pool for.
const SIZE: usize = 1000;

/// Take and release one block over and over; whether that collected.
fn churn_collects() -> bool {
    let before = collector::stats().collections;
    for _ in 0..256 {
        for _ in 0..1024 {
            // SAFETY: the block is released once and never read.
            unsafe { zyntax_free(zyntax_alloc(SIZE)) };
        }
        if collector::stats().collections > before {
            return true;
        }
    }
    false
}

#[test]
fn released_storage_is_spent_where_deaths_are_visible() {
    if std::env::var_os("ZYNTAX_DISABLE_GC").is_some() {
        return;
    }
    collector::enable();
    assert!(!churn_collects(), "released storage costs nothing");

    collector::add_weak_hooks(collector::WeakHooks {
        hold: |_| {},
        trace: |_| {},
        settle: |_| {},
        visible: true,
    });
    assert!(churn_collects(), "a loop that waits for a death ends");

    // A collection that is due and cannot run leaves the block usable.
    // SAFETY: each block is released once and never read.
    unsafe {
        let parked = zyntax_alloc(SIZE);
        collector::note_external(1 << 30);
        zyntax_free(parked);
        collector::set_automatic(false);
        let taken: Vec<*mut u8> = (0..4096).map(|_| zyntax_alloc(SIZE)).collect();
        let served = taken.iter().filter(|b| **b == parked).count();
        assert_eq!(served, 1, "the block set aside is handed out again, once");
        for block in taken {
            zyntax_free(block);
        }
    }
    collector::set_automatic(true);
    collector::disable();
}
