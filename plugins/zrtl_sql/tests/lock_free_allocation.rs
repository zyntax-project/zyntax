//! Strings are made for the program outside the lock on the results.

#[path = "../../test_support/lock_free_allocation.rs"]
mod support;

use std::sync::atomic::{AtomicI64, Ordering};

use support::{allocates_outside_locks, install};
use zrtl::{string_as_str, string_new};
use zrtl_sql::*;

static RESULT: AtomicI64 = AtomicI64::new(0);

#[test]
fn a_string_is_made_outside_the_lock() {
    install(|| {
        sql_column_count(RESULT.load(Ordering::SeqCst));
    });
    let db = sql_open(string_new(":memory:"));
    let query = "SELECT 'some text' AS a_column, 123456, x'616263646566'";
    let result = sql_query(db, string_new(query));
    RESULT.store(result, Ordering::SeqCst);
    sql_next(result);

    let name = allocates_outside_locks("column_name", || sql_column_name(result, 0));
    assert_eq!(unsafe { string_as_str(name) }, Some("a_column"));
    for (col, expected) in ["some text", "123456", "abcdef"].into_iter().enumerate() {
        let text = allocates_outside_locks("get_string", || sql_get_string(result, col as i32));
        assert_eq!(unsafe { string_as_str(text) }, Some(expected));
    }
}
