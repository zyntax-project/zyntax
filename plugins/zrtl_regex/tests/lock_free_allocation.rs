//! Strings are made for the program outside the lock on the patterns.

#[path = "../../test_support/lock_free_allocation.rs"]
mod support;

use support::{allocates_outside_locks, install};
use zrtl::{string_as_str, string_new};
use zrtl_regex::*;

#[test]
fn a_string_is_made_outside_the_lock() {
    // The handle of no pattern.
    install(|| regex_free(0));
    let words = regex_compile(string_new("([a-z]{4,}) ([a-z]{4,})"));
    let text = string_new("some words: other words");
    let with = string_new("replaced");

    let found = allocates_outside_locks("find_match", || regex_find_match(words, text));
    assert_eq!(unsafe { string_as_str(found) }, Some("some words"));
    allocates_outside_locks("find_all", || regex_find_all(words, text));
    allocates_outside_locks("replace_first", || regex_replace_first(words, text, with));
    let replaced = allocates_outside_locks("replace_all", || {
        regex_replace_all_compiled(words, text, with)
    });
    assert_eq!(unsafe { string_as_str(replaced) }, Some("replaced: replaced"));
    allocates_outside_locks("capture", || regex_capture(words, text, 1));
    allocates_outside_locks("captures", || regex_captures(words, text));
    allocates_outside_locks("split", || {
        regex_split(words, string_new("before some words after"))
    });
    allocates_outside_locks("splitn", || {
        regex_splitn(words, string_new("before some words after"), 2)
    });
}
