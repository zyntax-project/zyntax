//! Strings are made for the program outside the lock on the handles.

#[path = "../../test_support/lock_free_allocation.rs"]
mod support;

use std::sync::atomic::{AtomicU64, Ordering};

use support::{allocates_outside_locks, install};
use zrtl::{string_as_str, string_new};
use zrtl_json::*;

static HANDLE: AtomicU64 = AtomicU64::new(0);

#[test]
fn a_string_is_made_outside_the_lock() {
    install(|| {
        json_get_type(HANDLE.load(Ordering::SeqCst));
    });
    let text = r#"{"a longer name": "a longer value"}"#;
    let object = json_parse(string_new(text));
    HANDLE.store(object, Ordering::SeqCst);
    let value = json_get(object, string_new("a longer name"));

    let made = allocates_outside_locks("stringify", || json_stringify(object));
    assert_eq!(
        unsafe { string_as_str(made) },
        Some(r#"{"a longer name":"a longer value"}"#)
    );
    allocates_outside_locks("stringify_pretty", || json_stringify_pretty(object));
    let made = allocates_outside_locks("get_string", || json_get_string(value));
    assert_eq!(unsafe { string_as_str(made) }, Some("a longer value"));
    let keys = allocates_outside_locks("keys", || json_keys(object));
    assert_eq!(unsafe { zrtl::array_length(keys) }, 1);
}
