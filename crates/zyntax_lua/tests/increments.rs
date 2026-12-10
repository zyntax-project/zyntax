//! `t[k] = (t[k] or 0) + c` on a string key is one lookup when the key
//! is there holding an integer, and the statement as written in every
//! other case. The output is what the reference implementation prints.

use std::path::Path;
use std::process::Command;

#[test]
fn counting_one_lookup_leaves_the_other_cases_alone() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let output = Command::new(env!("CARGO_BIN_EXE_zylua"))
        .arg("run")
        .arg(dir.join("increments.lua"))
        // A small floor makes the collector run between the stores.
        .env("ZYNTAX_GC_FLOOR_KB", "256")
        .output()
        .expect("zylua starts");
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let expected = std::fs::read_to_string(dir.join("increments.expected")).unwrap();
    assert_eq!(String::from_utf8_lossy(&output.stdout), expected);
}
