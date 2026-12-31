//! `check` builds the program it is given, so it refuses what `run` would.

use std::path::Path;
use std::process::{Command, Output};

fn check(name: &str, source: &str) -> Output {
    let file =
        std::env::temp_dir().join(format!("zynml-check-{}-{name}.zynml", std::process::id()));
    std::fs::write(&file, source).expect("write the program");
    let output = Command::new(env!("CARGO_BIN_EXE_zynml"))
        .arg("check")
        .arg(&file)
        .arg("--plugins")
        .arg(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../plugins/target/zrtl"))
        .output()
        .expect("run the checker");
    let _ = std::fs::remove_file(&file);
    output
}

#[test]
fn an_undefined_name_fails_with_where_it_is() {
    let output = check(
        "undefined",
        "import prelude\ndef main() {\n    println(nope + 1)\n}\n",
    );
    let err = String::from_utf8_lossy(&output.stderr);
    assert!(!output.status.success(), "{err}");
    assert!(err.contains(":3:") && err.contains("'nope'"), "{err}");
}

#[test]
fn a_complete_program_passes_without_running_or_warning() {
    let output = check(
        "complete",
        "import prelude\ndef main() { println(\"ran\") }\n",
    );
    let out = String::from_utf8_lossy(&output.stdout);
    let err = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{err}");
    assert!(!out.contains("ran"), "{out}");
    assert!(!err.contains("is declared in"), "{err}");
}
