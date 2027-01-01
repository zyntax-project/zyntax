//! An import of the standard library loads the module the build
//! compiled, and so do the modules it imports: no run parses them again.

use std::io::Write;
use std::process::Command;

const PROGRAM: &str = "import prelude
struct Point { x: i64, y: i64 }
def main() {
    let p = Point { x: 40, y: 2 }
    println(p.x + p.y)
    println(sqrt(81.0) as i64)
}
";

fn loads_what_the_build_compiled(profile: &str) {
    let mut script = tempfile::Builder::new()
        .suffix(".zynml")
        .tempfile()
        .expect("a script file");
    script.write_all(PROGRAM.as_bytes()).expect("the script");
    let output = Command::new(env!("CARGO_BIN_EXE_zynml"))
        .args(["run", "--profile", profile])
        .arg(script.path())
        .env("ZYNTAX_TRACE_LOWER_PHASES", "1")
        .output()
        .expect("zynml starts");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{profile}\n{stderr}");
    assert_eq!(
        stdout.split_whitespace().collect::<Vec<_>>(),
        ["42", "9"],
        "{profile}\n{stderr}"
    );
    let imports: Vec<&str> = stderr
        .lines()
        .filter(|line| line.starts_with("[IMPORT-PARSE]"))
        .collect();
    assert_eq!(imports.len(), 2, "{profile}\n{stderr}");
    for (module, line) in ["prelude", "simd"].iter().zip(imports) {
        assert!(
            line.starts_with(&format!(
                "[IMPORT-PARSE] {module} loaded from build artifact"
            )),
            "{profile}: {line}"
        );
    }
}

#[test]
fn on_one_tier() {
    loads_what_the_build_compiled("classic");
}

#[test]
fn on_the_tier_ladder() {
    loads_what_the_build_compiled("tiered-dev");
    loads_what_the_build_compiled("tiered-prod");
}
