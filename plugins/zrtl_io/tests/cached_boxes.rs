//! A string the short-string table holds is its own box: boxing it takes
//! no allocation and releasing the box leaves it alone. A test file of
//! its own: the table is process-wide.

use zrtl::string::{cache, string_from_bytes, BOXED_PREFIX_SIZE};
use zrtl_io::{io_string_concat_boxed, io_string_concat_int_boxed, io_string_to_dynamic};

#[test]
fn boxing_a_cached_string_returns_its_own_box() {
    zrtl::string::set_share_on_box(true);
    cache::enable_sharing(|_, _| {});
    unsafe {
        // Seen twice: the string a program holds is the block with the box.
        let _ = cache::shared(b"theta99").unwrap();
        let s = cache::shared(b"theta99").unwrap();
        let boxed = io_string_to_dynamic(s);
        assert_eq!(boxed as *mut u8, (s as *mut u8).sub(BOXED_PREFIX_SIZE));
        assert_eq!(io_string_to_dynamic(s), boxed, "the same box every time");

        // A join of equal pieces is the same box, however it is made.
        let (a, b) = (string_from_bytes(b"theta"), string_from_bytes(b"99"));
        assert_eq!(io_string_concat_boxed(a, b), boxed);
        assert_eq!(io_string_concat_int_boxed(a, 99), boxed);

        // A join too short to share is boxed from the plain join.
        let short = &*io_string_concat_int_boxed(zrtl::string::string_empty(), 5);
        assert_eq!(zrtl::string::string_as_bytes(short.data as _), b"5");

        // A short string that is not held gets a box of its own, which
        // holds it without a copy.
        let plain = string_from_bytes(b"not in the table");
        let own = &*io_string_to_dynamic(plain);
        assert_eq!(own.data as *const u8, plain as *const u8);
        zrtl::DynamicBox::free_raw(boxed);
        assert_eq!(zrtl::string::string_as_bytes(s), b"theta99");
    }
    zrtl::string::set_share_on_box(false);
}
