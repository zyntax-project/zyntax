//! `zyntax compile --backend wasm` builds a program into a module that runs
//! under any engine given its imports.
//!
//! Each case compiles a program through the CLI and runs `main` under node.
//! A machine without node checks the build alone, unless
//! `ZYNTAX_REQUIRE_WASM_ENGINE` is set.
#![cfg(feature = "wasm-backend")]

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

/// A scratch directory for one case, removed when dropped.
struct Scratch(PathBuf);

impl Scratch {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("zyntax_wasm_{}_{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("scratch directory");
        Self(dir)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Runs a module whose program prints through `putchar`, then shows what
/// `main` returned.
const RUNNER: &str = r#"
const fs = require('fs');
let text = '';
const env = { putchar: (c) => { text += String.fromCharCode(c); return c; } };
const compiled = new WebAssembly.Module(fs.readFileSync(process.argv[2]));
const { main } = new WebAssembly.Instance(compiled, { env }).exports;
const result = main();
fs.writeSync(1, text + 'main: ' + result + '\n');
"#;

fn build(scratch: &Scratch, source: &str, more: &[&str]) -> (PathBuf, Output) {
    let src = scratch.0.join("program.zynml");
    let wasm = scratch.0.join("program.wasm");
    std::fs::write(&src, source).expect("write source");
    let grammar = Path::new(env!("CARGO_MANIFEST_DIR")).join("../zynml/ml.zyn");
    let output = Command::new(env!("CARGO_BIN_EXE_zyntax"))
        .args(["compile", "--backend", "wasm", "-g"])
        .arg(grammar)
        .arg("-s")
        .arg(&src)
        .arg("-o")
        .arg(&wasm)
        .args(more)
        .output()
        .expect("run zyntax compile");
    (wasm, output)
}

/// What the program printed and returned, or `None` with no engine here.
fn build_and_run(name: &str, source: &str) -> Option<String> {
    let scratch = Scratch::new(name);
    let (wasm, output) = build(&scratch, source, &[]);
    assert!(
        output.status.success() && wasm.exists(),
        "zyntax compile failed for {name}:\n{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let runner = scratch.0.join("run.cjs");
    std::fs::write(&runner, RUNNER).expect("write runner");
    let run = match Command::new("node").arg(&runner).arg(&wasm).output() {
        Ok(run) => run,
        Err(e) => {
            assert!(
                std::env::var_os("ZYNTAX_REQUIRE_WASM_ENGINE").is_none(),
                "node is required here: {e}"
            );
            eprintln!("no node; skipping the run");
            return None;
        }
    };
    assert!(
        run.status.success(),
        "{name} did not run:\n{}",
        String::from_utf8_lossy(&run.stderr)
    );
    Some(String::from_utf8_lossy(&run.stdout).into_owned())
}

#[test]
fn a_program_prints_through_its_imports_and_returns_from_main() {
    let source = "
extern def putchar(c: i32): i32

def print_digits(n: i64) {
    if n >= 10 {
        print_digits(n / 10)
    }
    putchar((48 + n % 10) as i32)
}

def fib(n: i64): i64 {
    if n < 2 {
        return n
    }
    return fib(n - 1) + fib(n - 2)
}

def main(): i64 {
    print_digits(fib(20))
    putchar(10)
    let mut x: f64 = 0.0
    let mut i: i64 = 0
    while i < 100 {
        x = x + (i as f64) * 0.5
        i = i + 1
    }
    return x as i64
}
";
    if let Some(text) = build_and_run("prints", source) {
        assert_eq!(text, "6765\nmain: 2475\n");
    }
}

#[test]
fn strings_compare_by_content() {
    let source = "
def compare(a: String, b: String): i64 {
    let mut bits: i64 = 0
    if a == b { bits = bits + 1 }
    if a != b { bits = bits + 2 }
    if a < b { bits = bits + 4 }
    if a <= b { bits = bits + 8 }
    if a > b { bits = bits + 16 }
    if a >= b { bits = bits + 32 }
    return bits
}

def main(): i64 {
    let equal = compare(\"ab\", \"ab\")
    let before = compare(\"ab\", \"b\")
    let after = compare(\"b\", \"ab\")
    let shorter = compare(\"a\", \"ab\")
    let longer = compare(\"ab\", \"a\")
    return (((equal * 100 + before) * 100 + after) * 100 + shorter) * 100 + longer
}
";
    if let Some(text) = build_and_run("strings", source) {
        assert_eq!(text, "main: 4114501450\n");
    }
}

#[test]
fn a_native_library_is_refused() {
    let scratch = Scratch::new("library");
    let source = "def main(): i64 {\n    return 0\n}\n";
    let (wasm, output) = build(&scratch, source, &["--lib", "m"]);
    let text = String::from_utf8_lossy(&output.stderr).into_owned();
    assert!(!output.status.success() && !wasm.exists(), "{text}");
    assert!(text.contains("native librar"), "{text}");
}
