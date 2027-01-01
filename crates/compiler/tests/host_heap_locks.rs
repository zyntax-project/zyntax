//! A thread that waits for a lock held where a root is registered does not
//! hold up the collection that the registration waits for.

#![cfg(feature = "cranelift-backend")]

mod stopping_host;
mod wasm_support;

use std::hint::black_box;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use stopping_host::{chain, collect, intact, outside, program, rooted, stopping, turn, until};
use wasm_support::{Fun, module};
use zyntax_compiler::beadie_adapter::ZyntaxCraneliftBackend;
use zyntax_compiler::cranelift_backend::CraneliftBackend;
use zyntax_compiler::hir::*;
use zyntax_compiler::host_heap;
use zyntax_typed_ast::InternedString;

/// A function and a global the program writes, whose storage is a root.
fn with_a_global() -> HirModule {
    let mut main = Fun::new("main", &[], HirType::I64);
    let zero = main.i64(0);
    main.ret(zero);
    let mut module = module(vec![main.finish()]);
    let id = HirId::new();
    module.globals.insert(
        id,
        HirGlobal {
            id,
            name: InternedString::new_global("cell"),
            ty: HirType::I64,
            initializer: None,
            is_const: false,
            is_thread_local: false,
            linkage: Linkage::Private,
            visibility: Visibility::Default,
            error_flag: false,
        },
    );
    module
}

/// One thread compiles a module with a global under the backend's lock
/// while the world stops, and another needs the same lock. The first has a
/// part in the heap if `counted`.
fn roots_registered_during_a_stop(counted: bool) {
    static LOCKED: AtomicBool = AtomicBool::new(false);
    static WANTED: AtomicBool = AtomicBool::new(false);
    LOCKED.store(false, Ordering::SeqCst);
    WANTED.store(false, Ordering::SeqCst);

    let backend = Arc::new(ZyntaxCraneliftBackend::new(
        CraneliftBackend::new().expect("a backend"),
    ));
    let before = rooted();
    let registers = {
        let backend = backend.clone();
        move || {
            let module = with_a_global();
            backend.with_lock(|backend| {
                LOCKED.store(true, Ordering::SeqCst);
                // Not in a region, so the collection waits for a counted
                // thread to reach the root call.
                until("the stop", stopping);
                backend.compile_module(&module).expect("compiles");
            })
        }
    };
    let registers = if counted {
        program(registers)
    } else {
        std::thread::spawn(registers)
    };
    until("the lock", || LOCKED.load(Ordering::SeqCst));
    let needs = program({
        let backend = backend.clone();
        move || {
            let held = chain(50, 6);
            black_box(&held);
            WANTED.store(true, Ordering::SeqCst);
            backend.with_lock(|_| ());
            intact(held, 50, 6)
        }
    });
    // Nothing holds an uncounted thread's collection up, so this thread
    // does until the root call waits for it.
    let keeps = (!counted).then(|| {
        program(|| {
            until("the root call", || outside() > 0);
            host_heap::safepoint();
        })
    });
    until("the wait", || WANTED.load(Ordering::SeqCst));
    std::thread::sleep(Duration::from_millis(50));
    collect().expect("a thread that waits for the lock counts as stopped");
    registers.join().unwrap();
    if let Some(keeps) = keeps {
        keeps.join().unwrap();
    }
    assert!(needs.join().unwrap(), "the waiting thread's list");
    assert_eq!(rooted(), before + 1, "the global is a root");
    collect().expect("a collection after the compile");
}

#[test]
fn a_thread_of_the_program_registers_a_root_during_a_stop() {
    let _turn = turn();
    roots_registered_during_a_stop(true);
}

#[test]
fn a_thread_outside_the_heap_registers_a_root_during_a_stop() {
    let _turn = turn();
    roots_registered_during_a_stop(false);
}
