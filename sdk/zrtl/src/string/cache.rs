//! Short strings that share one object.
//!
//! A host whose collector reclaims strings turns this on for the thread
//! that runs the program. A TEXT string of up to [`MAX_BYTES`] made
//! through [`shared`] or [`shared_boxed`] is looked up by its bytes in a
//! direct-mapped table of [`SLOTS`] words, so a program that makes the
//! same word again and again holds one object for it, not one per
//! sighting.
//!
//! A string the table holds is SHARED and CACHED, carries its hash, and stays alive
//! through the root range the host registers for the table. The first
//! sighting of some bytes stores a plain string; the second replaces it
//! with a BOXED_PREFIX block that is its own box, so a value that is
//! never seen twice does not pay for a box and a value that is stored
//! as a dynamic value is boxed once.
//!
//! The table is word-sized entries read and written by one thread, the
//! one that enabled it; any other thread gets `None` and makes its own
//! string.

use super::*;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Entries in the table.
pub const SLOTS: usize = 4096;

/// Longest string the table holds.
pub const MAX_BYTES: usize = 32;

/// Shortest: anything below is a constant already.
const MIN_BYTES: usize = 3;

static TABLE: [AtomicUsize; SLOTS] = [const { AtomicUsize::new(0) }; SLOTS];

/// The thread that may use the table, as the address of its [`TAG`]; 0
/// while sharing is off.
static OWNER: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    static TAG: u8 = const { 0 };
}

/// A value that tells the calling thread from every other live one: its
/// thread pointer, read from the register where the platform keeps it, or
/// the address of a thread-local where it does not.
#[inline(always)]
fn this_thread() -> usize {
    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    {
        let tp: usize;
        // SAFETY: reads a register; the low bits hold the CPU number.
        unsafe {
            std::arch::asm!("mrs {}, tpidrro_el0", out(reg) tp, options(nomem, nostack, preserves_flags));
        }
        tp & !7
    }
    #[cfg(all(target_arch = "aarch64", target_os = "linux"))]
    {
        let tp: usize;
        // SAFETY: reads a register.
        unsafe {
            std::arch::asm!("mrs {}, tpidr_el0", out(reg) tp, options(nomem, nostack, preserves_flags));
        }
        tp
    }
    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    {
        let tp: usize;
        // SAFETY: the word at fs:0 is the thread pointer.
        unsafe {
            std::arch::asm!("mov {}, fs:0", out(reg) tp, options(nostack, preserves_flags, readonly));
        }
        tp
    }
    #[cfg(not(any(
        all(target_arch = "aarch64", target_os = "macos"),
        all(target_arch = "aarch64", target_os = "linux"),
        all(target_arch = "x86_64", target_os = "linux")
    )))]
    {
        TAG.with(|tag| tag as *const u8 as usize)
    }
}

/// Turn sharing on for the calling thread, once per process.
/// `register_roots` receives the table's address and size, which the
/// host registers as a root range so the strings it holds stay alive.
pub fn enable_sharing(register_roots: impl FnOnce(*const u8, usize)) {
    if OWNER
        .compare_exchange(0, this_thread(), Ordering::SeqCst, Ordering::SeqCst)
        .is_ok()
    {
        register_roots(
            TABLE.as_ptr() as *const u8,
            SLOTS * std::mem::size_of::<usize>(),
        );
    }
}

/// Whether any thread shares strings: a cheap test that lets a caller
/// of a host without the table skip preparing its bytes.
#[inline]
pub fn enabled() -> bool {
    OWNER.load(Ordering::Relaxed) != 0
}

/// Whether the calling thread shares strings.
#[inline]
pub fn sharing() -> bool {
    OWNER.load(Ordering::Relaxed) == this_thread()
}

/// The string `bytes` as the shared object for those bytes, or `None`
/// when this call does not share them: sharing is off here, or the
/// bytes are too short, too long, or not UTF-8.
///
/// # Safety
/// The result is valid for as long as it is reachable; the caller keeps
/// it as it keeps any string.
pub unsafe fn shared(bytes: &[u8]) -> Option<StringPtr> {
    lookup(bytes, false, false)
}

/// As [`shared`], returning the box that holds the string, which is
/// shared too: no allocation when `bytes` were seen before.
///
/// # Safety
/// As [`shared`]; the box is never released explicitly.
pub unsafe fn shared_boxed(bytes: &[u8]) -> Option<*mut crate::dynamic_box::DynamicBox> {
    let string = lookup(bytes, true, false)?;
    Some((string as *mut u8).sub(BOXED_PREFIX_SIZE) as *mut crate::dynamic_box::DynamicBox)
}

/// As [`shared_boxed`] for bytes the caller knows are ASCII.
///
/// # Safety
/// As [`shared_boxed`]; `bytes` must be ASCII.
#[inline]
pub unsafe fn shared_boxed_ascii(bytes: &[u8]) -> Option<*mut crate::dynamic_box::DynamicBox> {
    let string = lookup(bytes, true, true)?;
    Some((string as *mut u8).sub(BOXED_PREFIX_SIZE) as *mut crate::dynamic_box::DynamicBox)
}

/// Whether the `n` bytes at `a` and `b` are equal, for `n` up to
/// [`MAX_BYTES`]: overlapping words, not a call to `memcmp`.
#[inline(always)]
unsafe fn same_short(a: *const u8, b: *const u8, n: usize) -> bool {
    fn word<T: Copy>(p: *const u8, at: usize) -> T {
        // SAFETY: the callers read within their `n` bytes.
        unsafe { p.add(at).cast::<T>().read_unaligned() }
    }
    match n {
        0 => true,
        1..=3 => *a == *b && *a.add(n / 2) == *b.add(n / 2) && *a.add(n - 1) == *b.add(n - 1),
        4..=7 => {
            word::<u32>(a, 0) == word::<u32>(b, 0) && word::<u32>(a, n - 4) == word::<u32>(b, n - 4)
        }
        8..=16 => {
            word::<u64>(a, 0) == word::<u64>(b, 0) && word::<u64>(a, n - 8) == word::<u64>(b, n - 8)
        }
        _ => {
            (word::<u128>(a, 0) ^ word::<u128>(b, 0))
                | (word::<u128>(a, n - 16) ^ word::<u128>(b, n - 16))
                == 0
        }
    }
}

/// The shared string for `bytes`; `ascii` says the caller knows they are.
#[inline]
unsafe fn lookup(bytes: &[u8], boxed: bool, ascii: bool) -> Option<StringPtr> {
    if bytes.len() < MIN_BYTES || bytes.len() > MAX_BYTES || !sharing() {
        return None;
    }
    let chars = if ascii {
        bytes.len()
    } else {
        text_char_len(bytes)?
    };
    let hash = hash32_of(bytes);
    let slot = &TABLE[(hash ^ (hash >> 12)) as usize & (SLOTS - 1)];
    let held = slot.load(Ordering::Relaxed) as StringPtr;
    let seen = !held.is_null()
        && string_header(held).byte_len as usize == bytes.len()
        && same_short(string_data(held), bytes.as_ptr(), bytes.len());
    if seen && string_flags(held) & BOXED_PREFIX != 0 {
        return Some(held);
    }
    let made = if seen || boxed {
        let string = string_build_in(BOXED_PREFIX_SIZE, bytes.len(), chars, true, |at| {
            copy_bytes(bytes, at)
        });
        if string.is_null() {
            return None;
        }
        init_prefix_box(string);
        string
    } else {
        let string = string_build(bytes.len(), chars, true, |at| copy_bytes(bytes, at));
        if string.is_null() {
            return None;
        }
        string
    };
    // Complete before it is published: nothing writes the header again.
    let header = made as *mut StringHeader;
    (*header).aux = hash;
    (*header).flags |= SHARED | CACHED;
    slot.store(made as usize, Ordering::Relaxed);
    Some(made)
}

#[cfg(test)]
mod tests {
    use super::same_short;

    #[test]
    fn short_runs_compare_at_every_length_and_position() {
        for n in 0..=MAX_BYTES_TESTED {
            let a: Vec<u8> = (0..n).map(|i| i as u8 + 1).collect();
            assert!(unsafe { same_short(a.as_ptr(), a.clone().as_ptr(), n) });
            for at in 0..n {
                let mut b = a.clone();
                b[at] ^= 0x40;
                assert!(
                    !unsafe { same_short(a.as_ptr(), b.as_ptr(), n) },
                    "length {n}, byte {at}"
                );
            }
        }
    }

    const MAX_BYTES_TESTED: usize = super::MAX_BYTES;
}
