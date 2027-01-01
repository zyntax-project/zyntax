//! What `println` shows is the value, in every tier that can show it.

use std::path::Path;
use std::process::Command;

#[test]
fn each_value_as_itself() {
    let script = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/what_is_shown.zynml");
    for profile in ["classic", "tiered-dev", "tiered-prod"] {
        let output = Command::new(env!("CARGO_BIN_EXE_zynml"))
            .args(["run", "--profile", profile])
            .arg(&script)
            .output()
            .expect("zynml starts");
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(output.status.success(), "{profile}\n{stderr}");
        assert_eq!(
            stdout.lines().collect::<Vec<_>>(),
            [
                "true",
                "3",
                "1.5",
                "v 7 Green",
                "250 18446744073709551615",
                "<4>",
                "4",
                "text",
                "7"
            ],
            "{profile}\n{stderr}"
        );
    }
}
