//! Tables of each version: what installs, what is refused and why, and what
//! a wait does under each.
//!
//! One table installs per process, so each that does gets a process of its
//! own: this binary again, with one test named and the table in
//! [`TABLE`].

use std::ffi::c_void;
use std::mem::{offset_of, size_of};
use std::sync::atomic::{AtomicUsize, Ordering};

use zyntax_compiler::host_heap::{self, HostHeap, InstallError, reference};

const TABLE: &str = "ZYNTAX_TEST_HOST_TABLE";

static BLOCKS: AtomicUsize = AtomicUsize::new(0);
static UNBLOCKS: AtomicUsize = AtomicUsize::new(0);
static SAFEPOINTS: AtomicUsize = AtomicUsize::new(0);

unsafe extern "C" fn thread_block(_cx: *mut c_void, low: *const u8) {
    let here = 0u8;
    assert!(low > std::hint::black_box(&here) as *const u8);
    BLOCKS.fetch_add(1, Ordering::SeqCst);
}

unsafe extern "C" fn thread_unblock(_cx: *mut c_void) {
    UNBLOCKS.fetch_add(1, Ordering::SeqCst);
}

unsafe extern "C" fn thread_safepoint(_cx: *mut c_void) {
    SAFEPOINTS.fetch_add(1, Ordering::SeqCst);
}

fn full() -> HostHeap {
    HostHeap {
        thread_block: Some(thread_block),
        thread_unblock: Some(thread_unblock),
        thread_safepoint: Some(thread_safepoint),
        ..reference::table()
    }
}

/// The size of a table as the host of each version builds it.
fn size_of_version(version: u32) -> usize {
    match version {
        1 => offset_of!(HostHeap, type_header),
        2 => offset_of!(HostHeap, thread_block),
        _ => size_of::<HostHeap>(),
    }
}

/// Install `table` cut to `size` bytes, with no slot in the bytes after it.
fn install(table: HostHeap, version: u32, size: usize) -> Result<(), InstallError> {
    let mut room = std::mem::MaybeUninit::<HostHeap>::uninit();
    unsafe {
        let bytes = room.as_mut_ptr() as *mut u8;
        bytes.write_bytes(0xff, size_of::<HostHeap>());
        let keep = size.min(size_of::<HostHeap>());
        bytes.copy_from_nonoverlapping(&table as *const HostHeap as *const u8, keep);
        let table = room.as_mut_ptr();
        (&raw mut (*table).version).write(version);
        (&raw mut (*table).size).write(size as u32);
        host_heap::install(table)
    }
}

#[test]
fn a_short_table_is_refused_by_its_own_version() {
    for version in 1..=3 {
        let needs = size_of_version(version);
        let refused = install(full(), version, needs - 8).unwrap_err();
        assert_eq!(
            refused,
            InstallError::TooShort {
                version,
                found: needs as u32 - 8,
                expected: needs as u32,
            }
        );
        let text = refused.to_string();
        assert!(text.contains(&format!("version {version} ")), "{text}");
    }
    assert!(!host_heap::is_installed());
}

#[test]
fn other_tables_that_are_refused() {
    for version in [0, 4] {
        assert!(matches!(
            install(full(), version, size_of::<HostHeap>()),
            Err(InstallError::Version { found, expected: 3 }) if found == version
        ));
    }
    let halves = [
        HostHeap {
            thread_unblock: None,
            ..full()
        },
        HostHeap {
            thread_block: None,
            ..full()
        },
    ];
    for half in halves {
        assert_eq!(
            install(half, 3, size_of::<HostHeap>()),
            Err(InstallError::Unpaired)
        );
    }
    assert!(!host_heap::is_installed());
}

/// What the other tests start, with the table to install in [`TABLE`].
#[test]
#[ignore = "run by the tests beside it"]
fn with_a_table() {
    let which = std::env::var(TABLE).expect("a table");
    let (version, table) = match which.as_str() {
        "1" => (1, full()),
        "2" => (2, full()),
        "3" => (3, full()),
        "pair" => (
            3,
            HostHeap {
                thread_safepoint: None,
                ..full()
            },
        ),
        "poll" => (
            3,
            HostHeap {
                thread_block: None,
                thread_unblock: None,
                ..full()
            },
        ),
        _ => (3, reference::table()),
    };
    install(table, version, size_of_version(version)).expect("installs");
    assert_eq!(
        install(full(), 3, size_of::<HostHeap>()),
        Err(InstallError::AlreadyInstalled)
    );

    let calls = || {
        (
            BLOCKS.load(Ordering::SeqCst),
            UNBLOCKS.load(Ordering::SeqCst),
            SAFEPOINTS.load(Ordering::SeqCst),
        )
    };
    let inside = host_heap::blocking(calls);
    let wait = calls();
    host_heap::safepoint();
    let poll = calls();
    let expected = match which.as_str() {
        "3" => ((1, 0, 0), (1, 1, 0), (1, 1, 1)),
        // Without a slot to poll, an empty region.
        "pair" => ((1, 0, 0), (1, 1, 0), (2, 2, 0)),
        "poll" => ((0, 0, 0), (0, 0, 0), (0, 0, 1)),
        _ => ((0, 0, 0), (0, 0, 0), (0, 0, 0)),
    };
    assert_eq!((inside, wait, poll), expected, "table {which}");
}

#[test]
fn a_wait_under_each_table() {
    for table in ["1", "2", "3", "pair", "poll", "none"] {
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "with_a_table", "--ignored", "--nocapture"])
            .env(TABLE, table)
            .output()
            .unwrap();
        let text = String::from_utf8_lossy(&out.stdout);
        assert!(
            out.status.success() && text.contains("1 passed"),
            "table {table}: {text}{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
}
