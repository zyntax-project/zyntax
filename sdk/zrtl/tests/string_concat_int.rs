//! A string joined to the digits of an integer is the join of the string
//! and the integer's text, boxed the same way. A test file of its own:
//! the short-string table is process-wide and belongs to one thread.

use zrtl::string::{
    cache, string_as_bytes, string_concat_boxed, string_concat_int_boxed, string_from_bytes,
    string_header, string_new,
};

const INTS: [i64; 16] = [
    0,
    7,
    99,
    100,
    999,
    1000,
    1001,
    123_456,
    -1,
    -9,
    -10,
    -999,
    -1000,
    i64::MAX,
    i64::MIN,
    i64::MIN + 1,
];

fn text_of(boxed: *mut zrtl::DynamicBox) -> Vec<u8> {
    assert!(!boxed.is_null());
    // SAFETY: a box the functions under test returned, holding a string.
    unsafe { string_as_bytes((*boxed).data as zrtl::StringConstPtr).to_vec() }
}

#[test]
fn a_string_joined_to_an_integer_is_the_join_of_their_texts() {
    unsafe {
        let pieces = [
            string_new("alpha"),
            string_new("a longer piece of text, forty bytes or so"),
            string_new("h\u{e9}llo"),
            string_new("\u{4e16}\u{754c}"),
            string_from_bytes(&[0xFF, 0xFE, b'x']),
        ];
        for round in 0..2 {
            if round == 1 {
                cache::enable_sharing(|_, _| {});
            }
            for &a in &pieces {
                for n in INTS {
                    let wanted = n.to_string();
                    let fused = string_concat_int_boxed(a, n);
                    let digits = string_new(&wanted);
                    let plain = string_concat_boxed(a, digits);
                    let mut expected = string_as_bytes(a).to_vec();
                    expected.extend_from_slice(wanted.as_bytes());
                    if fused.is_null() {
                        // The join is not this call's: a byte string
                        // that is not ASCII, which the caller joins.
                        assert!(plain.is_null(), "{n} to {:?}", string_as_bytes(a));
                        continue;
                    }
                    assert_eq!(text_of(fused), expected, "{n} to {:?}", string_as_bytes(a));
                    assert_eq!(text_of(plain), expected);
                    let h = string_header((*fused).data as zrtl::StringConstPtr);
                    let p = string_header((*plain).data as zrtl::StringConstPtr);
                    assert_eq!(h.char_len, p.char_len, "{n}");
                    assert_eq!(h.flags & zrtl::string::TEXT, p.flags & zrtl::string::TEXT);
                    let shared = expected.is_ascii() && expected.len() <= cache::MAX_BYTES;
                    if round == 1 && shared {
                        assert_eq!(fused, plain, "equal joins are one object: {n}");
                    }
                }
            }
        }
        // A join of at most two bytes is the caller's.
        assert!(string_concat_int_boxed(std::ptr::null(), 5).is_null());
        assert!(string_concat_int_boxed(string_new("1"), 2).is_null());
        assert!(!string_concat_int_boxed(string_new("1"), 22).is_null());
    }
}
