//! Strings compare by content, in every tier a running loop passes
//! through.

use std::path::Path;
use std::process::Command;

fn compares_by_content(profile: &str) {
    let script =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/string_comparison.zynml");
    let output = Command::new(env!("CARGO_BIN_EXE_zynml"))
        .args(["run", "--profile", profile])
        .arg(script)
        .output()
        .expect("zynml starts");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{stderr}");
    assert_eq!(
        stdout.split_whitespace().collect::<Vec<_>>(),
        [
            "200000", "200000", "0", "200000", "0", "false", "true", "true"
        ],
        "{profile}\n{stderr}"
    );
}

#[test]
fn on_one_tier() {
    compares_by_content("classic");
}

#[test]
fn from_the_interpreter_up() {
    compares_by_content("tiered-dev");
    compares_by_content("tiered-prod");
}

#[cfg(feature = "llvm-backend")]
#[test]
fn up_to_the_optimizing_tier() {
    compares_by_content("tiered-llvm");
}
