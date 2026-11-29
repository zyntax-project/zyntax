//! What a dropped runtime leaves on the heap, counted by this binary's
//! allocator so the reading does not depend on how the OS counts memory.
//!
//! The count covers the whole process, so this file holds one test.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicIsize, Ordering};
use zynml::ZynML;

/// Bytes allocated and not yet freed.
static LIVE: AtomicIsize = AtomicIsize::new(0);

struct Counting;

// SAFETY: every request goes to `System` unchanged, and the count is kept
// beside it.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let block = unsafe { System.alloc(layout) };
        if !block.is_null() {
            LIVE.fetch_add(layout.size() as isize, Ordering::Relaxed);
        }
        block
    }

    unsafe fn dealloc(&self, block: *mut u8, layout: Layout) {
        unsafe { System.dealloc(block, layout) };
        LIVE.fetch_sub(layout.size() as isize, Ordering::Relaxed);
    }

    unsafe fn realloc(&self, block: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        let moved = unsafe { System.realloc(block, layout, size) };
        if !moved.is_null() {
            LIVE.fetch_add(size as isize - layout.size() as isize, Ordering::Relaxed);
        }
        moved
    }
}

#[global_allocator]
static HEAP: Counting = Counting;

/// Runtimes measured, and the heap each may leave behind. A runtime that
/// keeps what it parsed for an import leaves several times the bound.
const RUNTIMES: isize = 20;
const BOUND_KB: isize = 100;

#[test]
fn a_dropped_runtime_releases_what_it_imported() {
    const SRC: &str = "import prelude\nimport simd\ndef main(): i64 { return 1 }";
    let run = || {
        let mut rt = ZynML::new().unwrap();
        rt.load_source(SRC).unwrap();
        let ran: i64 = rt.call_with_result("main").unwrap();
        assert_eq!(ran, 1);
    };
    // Pay the one-time costs first.
    for _ in 0..3 {
        run();
    }
    let before = LIVE.load(Ordering::Relaxed);
    for _ in 0..RUNTIMES {
        run();
    }
    let kept = (LIVE.load(Ordering::Relaxed) - before) / RUNTIMES / 1024;
    println!("\n  each dropped runtime kept {kept} KB");
    assert!(
        kept < BOUND_KB,
        "each dropped runtime kept {kept} KB of heap"
    );
}
