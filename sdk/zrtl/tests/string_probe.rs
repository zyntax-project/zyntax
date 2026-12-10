//! The string-key probe reads a dictionary laid out as the builtins lay
//! it out: a list of `(hash, key box, value box)` entries, scanned when
//! small and probed through an index of entry numbers when large.

use zrtl::TypeTag;
use zrtl::dynamic_box::DynamicBox;
use zrtl::string::{probe, string_from_bytes};

/// A list header: storage, length, capacity.
#[repr(C)]
struct List {
    storage: *const i64,
    len: i64,
    capacity: i64,
}

const TOMB: i64 = i64::MIN;

fn string_box(text: &str) -> *mut DynamicBox {
    let string = string_from_bytes(text.as_bytes());
    Box::into_raw(Box::new(DynamicBox {
        tag: TypeTag::STRING,
        size: 0,
        data: string as *mut u8,
        dropper: None,
        display_fn: None,
    }))
}

fn int_box() -> *mut DynamicBox {
    let payload = Box::into_raw(Box::new(7i64));
    Box::into_raw(Box::new(DynamicBox {
        tag: TypeTag::I64,
        size: 8,
        data: payload as *mut u8,
        dropper: None,
        display_fn: None,
    }))
}

fn word(p: *const DynamicBox) -> i64 {
    p as i64
}

fn key(text: &str) -> zrtl::StringConstPtr {
    string_from_bytes(text.as_bytes()) as zrtl::StringConstPtr
}

fn mixed(text: &str) -> i64 {
    unsafe { probe::mixed(key(text)) }
}

/// A list of `width` words to an element.
fn list(words: &[i64], width: usize) -> List {
    List {
        storage: words.as_ptr(),
        len: (words.len() / width) as i64,
        capacity: (words.len() / width) as i64,
    }
}

fn find(dict: &List, text: &str) -> i64 {
    unsafe { probe::find(dict as *const List as *const u8, key(text)) }
}

#[test]
fn a_small_dictionary_is_scanned() {
    // Entry 1 holds a key that is not a string and entry 3 none.
    let words = [
        0,
        word(string_box("alpha")),
        0,
        0,
        word(int_box()),
        0,
        0,
        word(string_box("beta")),
        0,
        0,
        0,
        0,
    ];
    let dict = list(&words, 3);
    assert_eq!(find(&dict, "alpha"), 0);
    assert_eq!(find(&dict, "beta"), 2);
    assert_eq!(find(&dict, "gamma"), -1);
    assert_eq!(find(&dict, ""), -1);
}

/// An index of `slots` slots over `keys`, entries after the control
/// entry, each placed by linear probing from its mixed hash; `dead`
/// entries are tombstones that the slots still name.
fn indexed(keys: &[&str], dead: &[usize], slots: usize) -> (Vec<i64>, Vec<i64>) {
    let mut index = vec![-1i64; slots + 2];
    index[0] = dead.len() as i64;
    index[1] = 0;
    let mut entries = vec![0i64; 3];
    for (n, text) in keys.iter().enumerate() {
        let entry = n as i64 + 1;
        let hash = mixed(text);
        let mut slot = (hash as usize) & (slots - 1);
        while index[slot + 2] >= 0 {
            slot = (slot + 1) & (slots - 1);
        }
        index[slot + 2] = entry;
        if dead.contains(&n) {
            entries.extend([TOMB, 0, 0]);
        } else {
            entries.extend([hash, word(string_box(text)), 0]);
        }
    }
    (entries, index)
}

#[test]
fn a_large_dictionary_is_probed_through_its_index() {
    let keys: Vec<String> = (0..40).map(|i| format!("key{i}")).collect();
    let refs: Vec<&str> = keys.iter().map(String::as_str).collect();
    let (mut entries, index) = indexed(&refs, &[], 64);
    let index_header = list(&index, 1);
    entries[0] = &index_header as *const List as i64;
    let dict = list(&entries, 3);
    for (n, text) in refs.iter().enumerate() {
        assert_eq!(find(&dict, text), n as i64 + 1, "{text}");
    }
    assert_eq!(find(&dict, "key40"), -1);
    assert_eq!(find(&dict, "Key1"), -1);
}

#[test]
fn a_probe_passes_deleted_entries_and_stops_at_an_empty_slot() {
    let keys: Vec<String> = (0..40).map(|i| format!("k{i}")).collect();
    let refs: Vec<&str> = keys.iter().map(String::as_str).collect();
    let dead: Vec<usize> = (0..40).filter(|n| n % 3 != 0).collect();
    let (mut entries, index) = indexed(&refs, &dead, 64);
    let index_header = list(&index, 1);
    entries[0] = &index_header as *const List as i64;
    let dict = list(&entries, 3);
    for (n, text) in refs.iter().enumerate() {
        let expected = if dead.contains(&n) { -1 } else { n as i64 + 1 };
        assert_eq!(find(&dict, text), expected, "{text}");
    }
}

#[test]
fn a_full_index_ends_the_probe() {
    // Every slot taken and the key absent: the probe visits each once.
    let keys: Vec<String> = (0..8).map(|i| format!("full{i}")).collect();
    let refs: Vec<&str> = keys.iter().map(String::as_str).collect();
    let (mut entries, index) = indexed(&refs, &[], 8);
    let index_header = list(&index, 1);
    entries[0] = &index_header as *const List as i64;
    let dict = list(&entries, 3);
    assert_eq!(find(&dict, "absent"), -1);
    assert_eq!(find(&dict, "full3"), 4);
}
