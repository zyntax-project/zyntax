//! Equal short strings are one object: a program that makes the same
//! words over and over, and more distinct ones than the table holds,
//! keeps right answers through eviction and collection. The output is
//! what the reference implementation prints.

use std::path::Path;
use std::process::Command;

#[test]
fn equal_short_strings_answer_as_separate_ones_do() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let output = Command::new(env!("CARGO_BIN_EXE_zylua"))
        .arg("run")
        .arg(dir.join("short_strings.lua"))
        // A small floor makes the collector run while the table holds
        // strings, not only at the end.
        .env("ZYNTAX_GC_FLOOR_KB", "256")
        .output()
        .expect("zylua starts");
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let expected = std::fs::read_to_string(dir.join("short_strings.expected")).unwrap();
    assert_eq!(String::from_utf8_lossy(&output.stdout), expected);
}
