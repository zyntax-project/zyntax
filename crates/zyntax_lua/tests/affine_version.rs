//! A loop that adds overloaded vectors leaves one add of each component
//! per iteration once the vectors are in scalars. Where the sums are
//! exact integers the loop is replaced by its closed form; where they
//! are not, it runs. The output is what the reference implementation
//! prints.

use std::path::Path;
use std::process::Command;

fn run(warm_up: bool) -> (String, String) {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_zylua"));
    cmd.arg("run")
        .arg(dir.join("reduction_loops.lua"))
        .env("ZYNTAX_TRACE_AFFINE_VERSION", "1");
    if !warm_up {
        cmd.env("ZYNTAX_DISABLE_WARM_UP", "1");
    }
    let output = cmd.output().expect("zylua starts");
    let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
    assert!(output.status.success(), "{stderr}");
    (String::from_utf8_lossy(&output.stdout).into_owned(), stderr)
}

#[test]
fn exact_sums_fold_and_the_rest_run() {
    let expected = std::fs::read_to_string(
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/reduction_loops.expected"),
    )
    .unwrap();
    for warm_up in [false, true] {
        let (stdout, stderr) = run(warm_up);
        assert_eq!(stdout, expected, "warm-up {warm_up}");
        if !warm_up {
            assert!(
                stderr
                    .lines()
                    .any(|l| l.starts_with("[affine_version] lua$whole$") && l.ends_with("closed")),
                "the loop of exact sums was not closed:\n{stderr}"
            );
        }
    }
}
