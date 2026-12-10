//! The short-string table: equal bytes are one object, the second
//! sighting earns a block that is its own box, and nothing releases a
//! held string. A test file of its own: the table is process-wide and
//! belongs to the thread that enables it.

use zrtl::string::{
    BOXED_PREFIX, BOXED_PREFIX_SIZE, CACHED, SHARED, cache, hash32_of, is_cached_box,
    string_as_bytes, string_concat_boxed, string_free, string_from_bytes, string_hash32,
    string_header,
};
use zrtl::{DynamicBox, TypeTag};

#[test]
fn equal_short_strings_share_one_object() {
    unsafe {
        assert!(cache::shared(b"alpha7").is_none(), "off until enabled");
    }
    let mut registered = None;
    cache::enable_sharing(|table, bytes| registered = Some((table, bytes)));
    let (table, bytes) = registered.expect("the host is asked to root the table");
    assert!(!table.is_null());
    assert_eq!(bytes, cache::SLOTS * std::mem::size_of::<usize>());
    let mut again = false;
    cache::enable_sharing(|_, _| again = true);
    assert!(!again, "once per process");

    unsafe {
        // First sighting: a plain string the table holds.
        let first = cache::shared(b"alpha7").expect("shared");
        assert_eq!(string_as_bytes(first), b"alpha7");
        let h = string_header(first);
        assert_eq!(h.flags & BOXED_PREFIX, 0);
        assert_ne!(h.flags & (SHARED | CACHED), 0);
        assert_eq!(string_hash32(first), hash32_of(b"alpha7"));
        assert_eq!(h.aux, hash32_of(b"alpha7"), "the hash is there at once");

        // Second sighting: the plain string becomes its own box.
        let second = cache::shared(b"alpha7").expect("shared");
        assert_ne!(first, second);
        assert_ne!(string_header(second).flags & BOXED_PREFIX, 0);
        assert_eq!(string_as_bytes(second), b"alpha7");
        let third = cache::shared(b"alpha7").expect("shared");
        assert_eq!(second, third, "from then on, one object");

        // The box is the one in front of the string.
        let boxed = cache::shared_boxed(b"alpha7").expect("boxed");
        assert_eq!(boxed as *mut u8, (second as *mut u8).sub(BOXED_PREFIX_SIZE));
        let b = &*boxed;
        assert_eq!(b.tag, TypeTag::STRING);
        assert_eq!(b.data, second as *mut u8);
        assert!(b.dropper.is_none());
        assert!(is_cached_box(boxed as *const u8, b.data));

        // Releasing the string or the box leaves both readable.
        string_free(second);
        DynamicBox::free_raw(boxed);
        assert_eq!(string_as_bytes(second), b"alpha7");
        assert_eq!(string_header(second).byte_len, 6);

        // A box asked for first is a block at once, and a join finds it.
        let wanted = cache::shared_boxed(b"beta42").expect("boxed");
        let a = string_from_bytes(b"beta");
        let b = string_from_bytes(b"42");
        assert_eq!(string_concat_boxed(a, b), wanted);
        assert_eq!(string_concat_boxed(a, b), wanted);

        // What the table does not take.
        assert!(cache::shared(b"ab").is_none(), "a constant already");
        assert!(cache::shared(&[b'x'; cache::MAX_BYTES + 1]).is_none());
        assert!(cache::shared(&[b'x'; cache::MAX_BYTES]).is_some());
        assert!(cache::shared(&[0xff, 0xfe, 0xfd]).is_none(), "not UTF-8");
        assert!(cache::shared("héllo".as_bytes()).is_some());
        assert_eq!(
            string_header(cache::shared("héllo".as_bytes()).unwrap()).char_len,
            5
        );

        // Many distinct values replace entries; each answer is right.
        for i in 0..3 * cache::SLOTS {
            let text = format!("key{i}");
            let s = cache::shared(text.as_bytes()).expect("shared");
            assert_eq!(string_as_bytes(s), text.as_bytes());
        }
        assert_eq!(
            string_as_bytes(second),
            b"alpha7",
            "a replaced string is not freed"
        );
    }

    // Another thread makes its own strings.
    std::thread::spawn(|| unsafe {
        assert!(!cache::sharing());
        assert!(cache::shared(b"alpha7").is_none());
        assert!(cache::shared_boxed(b"alpha7").is_none());
    })
    .join()
    .unwrap();
    assert!(cache::sharing());
}
