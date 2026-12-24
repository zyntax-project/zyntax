//! A loop that allocates a vector each iteration holds the vector in
//! scalars once the first iteration has made it, and keeps a flag for
//! that first iteration. The loop has a second exit, the error return
//! of its index checks, and still gets a version without the flag. The
//! output is what the reference implementation prints.

use std::path::Path;
use std::process::Command;

#[test]
fn a_loop_with_an_error_exit_gets_a_version_without_its_first_iteration_flag() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let output = Command::new(env!("CARGO_BIN_EXE_zylua"))
        .arg("run")
        .arg(dir.join("vec_add.lua"))
        .env("ZYNTAX_TRACE_LOOP_SPECIALIZE", "1")
        .env("ZYNTAX_DISABLE_WARM_UP", "1")
        .output()
        .expect("zylua starts");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{stderr}");
    let expected = std::fs::read_to_string(dir.join("vec_add.expected")).unwrap();
    assert_eq!(String::from_utf8_lossy(&output.stdout), expected);
    assert!(
        stderr
            .lines()
            .any(|l| l.starts_with("[loop_specialize] lua$total$")),
        "the loop was not versioned:\n{stderr}"
    );
}
