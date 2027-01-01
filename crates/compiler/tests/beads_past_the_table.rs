//! A function whose bead has no slot in the published-entry table: its
//! stub asks the runtime on every call, and takes the code from there.

#![cfg(feature = "cranelift-backend")]

mod common;

use common::Adders;
use zyntax_compiler::osr;

#[test]
fn stubs_past_the_table_reach_their_own_runtime() {
    while osr::published_entry_slot(osr::next_bead_id()).is_some() {}
    let (a, b) = (Adders::loaded(0, 4), Adders::loaded(100, 4));
    for _ in 0..3 {
        a.check_all();
        b.check_all();
    }
    let c = Adders::loaded(200, 4);
    drop(b);
    a.check_all();
    c.check_all();
}
