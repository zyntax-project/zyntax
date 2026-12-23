//! A counted loop that calls a closure with a captured value is a sum of
//! the counter once the call is inlined and the captured value read
//! outside the loop, so the vectorizer takes it. The output is what the
//! reference implementation prints, for trip counts with different tails.

use std::path::Path;
use std::process::Command;

#[test]
fn a_loop_calling_a_capturing_closure_is_vectorized() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let output = Command::new(env!("CARGO_BIN_EXE_zylua"))
        .arg("run")
        .arg(dir.join("closure_sum.lua"))
        .env("ZYNTAX_AUTO_VEC_DUMP", "1")
        .env("ZYNTAX_DISABLE_WARM_UP", "1")
        .output()
        .expect("zylua starts");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{stderr}");
    let expected = std::fs::read_to_string(dir.join("closure_sum.expected")).unwrap();
    assert_eq!(String::from_utf8_lossy(&output.stdout), expected);
    for function in ["lua$sum_1003$", "lua$sum_100000$"] {
        assert!(
            stderr
                .lines()
                .any(|l| l.starts_with(&format!("auto_vectorize: {function}"))
                    && l.contains("shape=Reduction")),
            "{function} was not vectorized:\n{stderr}"
        );
    }
}
