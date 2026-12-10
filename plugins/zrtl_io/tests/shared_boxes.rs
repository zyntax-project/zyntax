//! With sharing on, boxing a string holds the string itself; a release
//! of the string and of the box then leaves each other's memory alone.
//! A test file of its own: the switch is process-wide.

use zrtl::string::{set_share_on_box, string_free, string_from_bytes};
use zrtl_io::{io_string_adopt_dynamic, io_string_to_dynamic};

const LONG: &[u8] = b"a string longer than the immortal ones";

#[test]
fn a_shared_box_holds_the_string_itself() {
    set_share_on_box(true);
    unsafe {
        let s = string_from_bytes(LONG);
        let a = &*io_string_to_dynamic(s);
        let b = &*io_string_to_dynamic(s);
        assert_eq!(a.data as *const u8, s as *const u8, "no copy");
        assert_eq!(a.data, b.data, "one string, one address");
        // The owner's release and a box's dropper leave it readable.
        string_free(s);
        if let Some(drop) = a.dropper {
            drop(a.data);
        }
        assert_eq!(zrtl::string::string_as_bytes(s), LONG);
    }
    set_share_on_box(false);
}

#[test]
fn a_box_that_adopts_still_owns_its_string() {
    unsafe {
        let s = string_from_bytes(LONG);
        let boxed = &*io_string_adopt_dynamic(s);
        assert_eq!(boxed.data as *const u8, s as *const u8);
        assert_eq!(
            zrtl::string::string_header(s).flags & zrtl::string::SHARED,
            0,
            "an adopted string is released with its box"
        );
        (boxed.dropper.expect("a dropper"))(boxed.data);
    }
}
