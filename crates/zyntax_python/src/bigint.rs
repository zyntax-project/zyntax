//! Ints of any size everywhere, for a program that asks for them with the
//! comment `# zypy: bigint` before its first statement, or with the
//! environment variable `ZYPY_BIGINT`. An int whose operation may leave 64
//! bits is then a dynamic value, which holds the exact result. In any
//! other program such an operation on two machine ints raises
//! OverflowError.

use crate::types::Ty;
use std::sync::atomic::{AtomicBool, Ordering};

/// Whether the program being compiled asked.
static ON: AtomicBool = AtomicBool::new(false);

pub(crate) fn set(on: bool) {
    ON.store(on, Ordering::Relaxed);
}

pub(crate) fn on() -> bool {
    ON.load(Ordering::Relaxed)
}

/// The type of an int that an operation may take past 64 bits.
pub(crate) fn int() -> Ty {
    if on() { Ty::Object } else { Ty::Int }
}

/// Whether `source` asks for big ints.
pub(crate) fn requested(source: &str) -> bool {
    if std::env::var_os("ZYPY_BIGINT").is_some_and(|v| v != "0") {
        return true;
    }
    for line in source.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let Some(comment) = line.strip_prefix('#') else {
            return false;
        };
        let comment = comment.trim().to_ascii_lowercase();
        if let Some(options) = comment.strip_prefix("zypy:")
            && options.split([',', ' ']).any(|o| o == "bigint")
        {
            return true;
        }
    }
    false
}
