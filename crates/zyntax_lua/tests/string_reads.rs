//! The length of a string and the byte of one are read in place, and a
//! byte read as a single value is an integer or nil that comparisons use
//! without boxing. The output is what the reference implementation
//! prints, the cases with no byte included: zero values, not nil, where
//! a call is the last of several.

use std::path::Path;
use std::process::Command;

#[test]
fn string_lengths_and_bytes_answer_as_the_reference_does() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let output = Command::new(env!("CARGO_BIN_EXE_zylua"))
        .arg("run")
        .arg(dir.join("string_reads.lua"))
        .output()
        .expect("zylua starts");
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let expected = std::fs::read_to_string(dir.join("string_reads.expected")).unwrap();
    assert_eq!(String::from_utf8_lossy(&output.stdout), expected);
}
