//! An interpreter clears the stack for compiled code by what the program
//! allocates, not by how often it calls.
//!
//! One test to a process: the collector belongs to the thread that
//! enabled it.

#![cfg(not(target_arch = "wasm32"))]

use zyntax_compiler::collector;

#[test]
fn the_stack_is_cleared_by_what_was_allocated() {
    if std::env::var_os("ZYNTAX_DISABLE_GC").is_some() {
        return;
    }
    assert!(!collector::stack_clear_due(), "nothing collects");
    collector::enable();
    let due = |calls: usize| (0..calls).filter(|_| collector::stack_clear_due()).count();
    assert!(due(1000) <= 1, "calls that allocate nothing clear once");

    // A call after much of the budget went always finds a cleared stack.
    collector::note_external(8 << 20);
    assert_eq!(due(1000), 1);

    // So does the first after a collection.
    collector::collect();
    assert_eq!(due(1000), 1);

    // Hooks the program sees nothing of change nothing.
    collector::add_weak_hooks(collector::WeakHooks {
        hold: |_| {},
        trace: |_| {},
        settle: |_| {},
        visible: false,
    });
    assert_eq!(due(1000), 0);

    // A program that sees what a stale word keeps clears at each call.
    collector::add_weak_hooks(collector::WeakHooks {
        hold: |_| std::hint::black_box(()),
        trace: |_| {},
        settle: |_| {},
        visible: true,
    });
    assert_eq!(due(10), 10);
    collector::disable();
}
