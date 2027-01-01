//! The storage behind a root stays until the root is forgotten: a
//! collection may run up to the end of the call that forgets it.

mod wasm_support;

use std::alloc::{GlobalAlloc, Layout, System};
use std::ffi::c_void;
use std::sync::atomic::{AtomicUsize, Ordering};

use wasm_support::{Fun, module, ptr};
use zyntax_compiler::hir::*;
use zyntax_compiler::hir_interp::HirInterpreter;
use zyntax_compiler::host_heap::{self, HostHeap, reference};
use zyntax_compiler::value::ZyntaxValue;

/// The start of each registered root, 0 in a free place.
static ROOTS: [AtomicUsize; 64] = [const { AtomicUsize::new(0) }; 64];
static REGISTERED: AtomicUsize = AtomicUsize::new(0);
/// How often storage was freed or moved with a root still on it.
static FREED_ROOTED: AtomicUsize = AtomicUsize::new(0);

struct Watching;

impl Watching {
    fn check(&self, block: *mut u8) {
        let rooted = |r: &AtomicUsize| r.load(Ordering::SeqCst) == block as usize;
        if ROOTS.iter().any(rooted) {
            FREED_ROOTED.fetch_add(1, Ordering::SeqCst);
        }
    }
}

// SAFETY: the system allocator, after a look at the roots.
unsafe impl GlobalAlloc for Watching {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, block: *mut u8, layout: Layout) {
        self.check(block);
        unsafe { System.dealloc(block, layout) }
    }

    unsafe fn realloc(&self, block: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        self.check(block);
        unsafe { System.realloc(block, layout, size) }
    }
}

#[global_allocator]
static WATCHING: Watching = Watching;

unsafe extern "C" fn add_root_range(_cx: *mut c_void, start: *const u8, _len: usize) {
    REGISTERED.fetch_add(1, Ordering::SeqCst);
    let start = start as usize;
    if ROOTS.iter().any(|r| r.load(Ordering::SeqCst) == start) {
        return;
    }
    let free = ROOTS
        .iter()
        .find(|r| r.load(Ordering::SeqCst) == 0)
        .expect("a place for the root");
    free.store(start, Ordering::SeqCst);
}

unsafe extern "C" fn remove_root_range(_cx: *mut c_void, start: *const u8) {
    for root in &ROOTS {
        let _ = root.compare_exchange(start as usize, 0, Ordering::SeqCst, Ordering::SeqCst);
    }
}

/// An interpreted frame with more blocks than its list first has room for.
#[test]
fn a_frames_list_of_blocks_outlives_its_root() {
    let table = HostHeap {
        add_root_range,
        remove_root_range,
        ..reference::table()
    };
    unsafe { host_heap::install(&table) }.expect("installs");

    let mut main = Fun::new("main", &[], HirType::I64);
    let mut sum = main.i64(0);
    for n in 0..100 {
        let cell = main.inst(ptr(HirType::I64), |result| HirInstruction::Alloca {
            result,
            ty: HirType::I64,
            count: None,
            align: 8,
        });
        let n = main.i64(n);
        main.store(cell, n);
        let read = main.load(HirType::I64, cell);
        sum = main.bin(BinaryOp::Add, HirType::I64, sum, read);
    }
    main.ret(sum);
    let module = module(vec![main.finish()]);
    let result = HirInterpreter::new().call(&module, "main", vec![]);
    assert_eq!(result.expect("runs"), ZyntaxValue::Int(4950));
    assert!(
        REGISTERED.load(Ordering::SeqCst) >= 100,
        "no list of blocks"
    );
    assert_eq!(FREED_ROOTED.load(Ordering::SeqCst), 0);
    let left = ROOTS.iter().filter(|r| r.load(Ordering::SeqCst) != 0);
    assert_eq!(left.count(), 0, "roots of a frame that is gone");
}
