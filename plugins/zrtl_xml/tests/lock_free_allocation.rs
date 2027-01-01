//! Strings are made for the program outside the lock on the documents.

#[path = "../../test_support/lock_free_allocation.rs"]
mod support;

use std::sync::atomic::{AtomicU64, Ordering};

use support::{allocates_outside_locks, install};
use zrtl::{string_as_str, string_new};
use zrtl_xml::*;

static HANDLE: AtomicU64 = AtomicU64::new(0);

#[test]
fn a_string_is_made_outside_the_lock() {
    install(|| {
        xml_root(HANDLE.load(Ordering::SeqCst));
    });
    let doc = xml_parse(string_new(r#"<element name="a value">some text</element>"#));
    HANDLE.store(doc, Ordering::SeqCst);
    let root = xml_root(doc);

    let tag = allocates_outside_locks("tag_name", || xml_tag_name(doc, root));
    assert_eq!(unsafe { string_as_str(tag) }, Some("element"));
    let text = allocates_outside_locks("text", || xml_text(doc, root));
    assert_eq!(unsafe { string_as_str(text) }, Some("some text"));
    let name = string_new("name");
    let value = allocates_outside_locks("attribute", || xml_attribute(doc, root, name));
    assert_eq!(unsafe { string_as_str(value) }, Some("a value"));
    allocates_outside_locks("attributes", || xml_attributes(doc, root));
    let whole = allocates_outside_locks("to_string", || xml_to_string(doc));
    assert!(unsafe { string_as_str(whole) }.unwrap().contains("some text"));
    allocates_outside_locks("to_string_pretty", || xml_to_string_pretty(doc, 2));
}
