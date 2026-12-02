//! Marking on helper threads reaches what one thread would, and no more.
//!
//! The graph shares blocks between parents, so threads reach the same
//! block from two sides, and one part is held only by the last word of a
//! large block, which is read in pieces.
//!
//! One test to a process: the collector belongs to the thread that
//! enabled it, and the settings are read once.

#![cfg(not(target_arch = "wasm32"))]

use zyntax_compiler::collector;
use zyntax_compiler::pool_alloc::zyntax_alloc;

const REACHED: usize = 200_000;
const DEAD: usize = 100_000;
const HELD_BY_LARGE: usize = 2_000;
const LARGE: usize = 1 << 20;
const BLOCK: usize = 32;
const TAG: usize = 0x5157_4E54_4158_0000;

static mut ROOT: usize = 0;
static mut LARGE_ROOT: usize = 0;

fn next(seed: &mut u64) -> u64 {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 7;
    *seed ^= *seed << 17;
    *seed
}

/// Allocates `count` blocks as a heap-shaped tree with a third link to
/// an earlier block, and returns them. Word 0 holds a tag, words 1 and 2
/// the tree links, word 3 the shared link.
///
/// # Safety
/// Pool blocks, written within their bounds.
unsafe fn group(count: usize, seed: &mut u64) -> Vec<usize> {
    let blocks: Vec<usize> = (0..count)
        // SAFETY: a pool block of `BLOCK` bytes.
        .map(|_| unsafe { zyntax_alloc(BLOCK) as usize })
        .collect();
    for (i, &b) in blocks.iter().enumerate() {
        let w = b as *mut usize;
        // SAFETY: the block holds four words.
        unsafe {
            *w = TAG ^ i;
            *w.add(1) = blocks.get(2 * i + 1).copied().unwrap_or(0);
            *w.add(2) = blocks.get(2 * i + 2).copied().unwrap_or(0);
            *w.add(3) = if i == 0 {
                0
            } else {
                blocks[next(seed) as usize % i]
            };
        }
    }
    blocks
}

#[inline(never)]
fn build() -> (Vec<usize>, Vec<usize>) {
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    // SAFETY: pool blocks, and a large block written within its bounds.
    unsafe {
        let reached = group(REACHED, &mut seed);
        group(DEAD, &mut seed);
        let under_large = group(HELD_BY_LARGE, &mut seed);
        let large = zyntax_alloc(LARGE);
        assert!(!large.is_null());
        std::ptr::write_bytes(large, 0, LARGE);
        // Held only by the last word, which lies in the last piece.
        *(large.add(LARGE - 8) as *mut usize) = under_large[0];
        ROOT = reached[0];
        LARGE_ROOT = large as usize;
        (reached, under_large)
    }
}

#[inline(never)]
fn scrub_stack() {
    let mut scratch = [0u8; 64 << 10];
    std::hint::black_box(&mut scratch);
}

#[test]
fn threads_reach_what_one_would() {
    if std::env::var_os("ZYNTAX_DISABLE_GC").is_some() {
        return;
    }
    // SAFETY: set before the collector or any other thread reads them.
    unsafe {
        std::env::set_var("ZYNTAX_GC_THREADS", "3");
        std::env::set_var("ZYNTAX_GC_WIDE_KB", "0");
    }
    collector::enable();
    collector::set_automatic(false);
    let (reached, under_large) = build();
    collector::add_root_range(std::ptr::addr_of!(ROOT) as *const u8, 8);
    collector::add_root_range(std::ptr::addr_of!(LARGE_ROOT) as *const u8, 8);
    scrub_stack();

    // The second collection sees the set the first reached.
    collector::collect();
    collector::collect();
    let stats = collector::stats();
    assert_eq!(stats.collections, 2);
    assert!(
        stats.mark_threads > 1,
        "the collection marked on {} thread",
        stats.mark_threads
    );

    // A freed block carries a free-list link in its first word, so a
    // reached block that was freed shows as a changed tag.
    for (i, &b) in reached.iter().enumerate() {
        // SAFETY: reads a block that must still be live.
        assert_eq!(
            unsafe { *(b as *const usize) },
            TAG ^ i,
            "reached block {i}"
        );
    }
    for (i, &b) in under_large.iter().enumerate() {
        // SAFETY: as above.
        assert_eq!(
            unsafe { *(b as *const usize) },
            TAG ^ i,
            "block {i} held by the large block"
        );
    }
    let wanted = (REACHED + HELD_BY_LARGE) * BLOCK + LARGE;
    assert!(
        stats.live >= wanted,
        "{} bytes live, {wanted} reached",
        stats.live
    );
    assert!(
        stats.live < wanted + wanted / 20,
        "{} bytes live: the dead group was kept",
        stats.live
    );
    collector::disable();
}
