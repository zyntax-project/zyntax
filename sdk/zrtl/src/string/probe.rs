//! Probing the builtins' dictionary by a string key.
//!
//! A dictionary is a list of entries, each three words: the key's
//! mixed hash, the key's box and the value's box. A list is a header
//! `{ storage, length, capacity }`. One of at most eight entries has no
//! index and is scanned. A larger one keeps in entry 0 the address of
//! its index, which is a list of words: two head words, then a power of
//! two of slots, each the number of an entry or -1, probed linearly from
//! the hash. The layout is defined by the builtins' dictionary code,
//! which stores and removes entries; this probe only reads it.

use super::*;
use crate::dynamic_box::DynamicBox;

/// A list header.
#[repr(C)]
struct List {
    storage: *const i64,
    len: i64,
    capacity: i64,
}

/// Words in an entry.
const ENTRY: usize = 3;
/// Words of an index before its slots.
const INDEX_HEAD: i64 = 2;
/// The hash word of a deleted entry, which no mixed hash is.
const TOMB: i64 = i64::MIN;
/// The category of a string box.
const STRING: u32 = 5;

/// The hash of `key` as an entry holds it: the cached hash of its
/// bytes, with its bits spread since the index takes the low ones.
///
/// # Safety
/// `key` must be null or a string.
#[inline]
pub unsafe fn mixed(key: StringConstPtr) -> i64 {
    let hash = if key.is_null() {
        1
    } else {
        string_hash32(key) as i64
    };
    let h = hash ^ (hash >> 32);
    let h = h.wrapping_mul(-7_046_029_254_386_353_131);
    let h = h ^ (h >> 29);
    if h == TOMB { h ^ 1 } else { h }
}

/// Whether the key box `stored` holds the text `key`.
#[inline]
unsafe fn holds(stored: *const DynamicBox, key: StringConstPtr) -> bool {
    if stored.is_null() || (*stored).tag.0 & 0xff != STRING {
        return false;
    }
    let text = (*stored).data as StringConstPtr;
    text == key || string_equals(text, key)
}

/// The number of the entry of dictionary `d` whose key is the string
/// `key`, or -1.
///
/// # Safety
/// `d` must be a dictionary of the builtins and `key` a string.
pub unsafe fn find(d: *const u8, key: StringConstPtr) -> i64 {
    let d = &*(d as *const List);
    let entries = d.storage;
    let index = *entries;
    if index == 0 {
        for i in 0..d.len {
            let stored = *entries.add(i as usize * ENTRY + 1) as *const DynamicBox;
            if holds(stored, key) {
                return i;
            }
        }
        return -1;
    }
    let index = &*(index as *const List);
    let mask = index.len - INDEX_HEAD - 1;
    let hash = mixed(key);
    let mut slot = hash & mask;
    for _ in 0..=mask {
        let e = *index.storage.add((slot + INDEX_HEAD) as usize);
        if e < 0 {
            return -1;
        }
        let entry = entries.add(e as usize * ENTRY);
        if *entry == hash && holds(*entry.add(1) as *const DynamicBox, key) {
            return e;
        }
        slot = (slot + 1) & mask;
    }
    -1
}
