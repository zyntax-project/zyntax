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
const env = {
    putchar: (c) => { text += String.fromCharCode(c); return c; },
    zrtl_string_index_error: (index, length) => { text += `index ${index} of ${length}\n`; },
    zrtl_list_index_error: (index, signed, length) => { text += `list index ${index} of ${length}\n`; return 0; },
    zrtl_slice_error: (start, end, flags, length) => { text += `slice ${start} ${end} ${flags} of ${length}\n`; return 0; },
    zrtl_slice_step_error: (step) => { text += `step ${step}\n`; return 0; },
    zrtl_char_number_error: (number) => { text += `number ${number}\n`; },
};
const compiled = new WebAssembly.Module(fs.readFileSync(process.argv[2]));
const { main } = new WebAssembly.Instance(compiled, { env }).exports;
let result;
try {
    result = 'main: ' + main();
} catch (e) {
    if (!(e instanceof WebAssembly.RuntimeError) || text === '') throw e;
    result = 'stopped';
}
fs.writeSync(1, text + result + '\n');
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

/// Positions in text count characters, in a string with the index of them
/// and in one without.
#[test]
fn strings_give_their_characters() {
    let source = r#"
def has(text: String, c: char): bool {
    let mut i = 0
    while i < text.len() {
        if text[i] == c { return true }
        i = i + 1
    }
    return false
}

def hash(text: String): i64 {
    let mut i = 0
    let mut h: i64 = 7
    while i < text.len() {
        h = (h * 31 + (text[i] as i64)) % 1000003
        i = i + 1
    }
    return h
}

def main(): i64 {
    let mut bits: i64 = 0
    if has("héllo", 'é') { bits = bits + 10 }
    if has("hello", 'é') { bits = bits + 1 }
    if 233 as char == 'é' { bits = bits + 20 }
    return (hash("aé€😀aé€😀aé€😀aé€😀aé€😀aé€😀aé€😀aé€😀aé€😀aé€😀aé€😀aé€😀aé€😀aé€😀aé€😀aé€😀aé€😀aé€😀aé€😀aé€😀") * 1000003 + hash("plain text")) * 100 + bits
}
"#;
    if let Some(text) = build_and_run("characters", source) {
        assert_eq!(text, "main: 34745725805430\n");
    }
}

/// The reason goes to the import for it, and then the module stops.
#[test]
fn a_position_past_the_end_is_reported() {
    let source = r#"
def at(text: String, i: i64): char {
    return text[i]
}

def main(): i64 {
    return at("héllo", 5) as i64
}
"#;
    if let Some(text) = build_and_run("past_the_end", source) {
        assert_eq!(text, "index 5 of 5\nstopped\n");
    }
    let source = r#"
def turn(n: i64): char {
    return n as char
}

def main(): i64 {
    return turn(0 - 7) as i64
}
"#;
    if let Some(text) = build_and_run("no_character", source) {
        assert_eq!(text, "number -7\nstopped\n");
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

const PRINT_I64: &str = "
extern def putchar(c: i32): i32

def digits(n: i64) {
    if n >= 10 { digits(n / 10) }
    putchar((48 + n % 10) as i32)
}

def print_i64(n: i64) {
    digits(n)
    putchar(10)
}
";

#[test]
fn loops_and_slices_run() {
    let program = r#"
def letters(text: String): i64 {
    let mut h: i64 = 7
    for c in text { h = (h * 31 + (c as i64)) % 1000003 }
    return h
}

def total(xs: List<i64>): i64 {
    let mut n: i64 = 0
    for x in xs {
        if x == 2 { continue }
        if x == 90 { break }
        n = n * 10 + x
    }
    return n
}

def main(): i64 {
    let text = "aé€😀z"
    print_i64(letters(text))
    print_i64(letters(text[1..4]))
    print_i64(letters(text[2:]))
    print_i64(letters(text[0:5:2]))
    print_i64(text[1..=3].len())
    if text[1..2] == "é" { print_i64(1) }
    let xs: List<i64> = [1, 2, 3, 4, 90, 5]
    print_i64(total(xs))
    print_i64(total(xs[0..3]))
    print_i64(total(xs[1:4:2]))
    xs[1] = 7
    print_i64(total(xs[1..=2]))
    print_i64(xs[xs.len() - 1])
    return 0
}
"#;
    if let Some(text) = build_and_run("sequences", &format!("{PRINT_I64}{program}")) {
        assert_eq!(
            text,
            "947771\n820246\n230299\n561160\n3\n1\n134\n13\n4\n73\n5\nmain: 0\n"
        );
    }
}

#[test]
fn a_list_position_or_slice_out_of_range_is_reported() {
    for (name, body, why) in [
        (
            "list_past_the_end",
            "print_i64(xs[i + 3])",
            "list index 3 of 3",
        ),
        (
            "list_written_below_zero",
            "xs[i - 1] = 5",
            "list index -1 of 3",
        ),
        (
            "list_slice",
            "print_i64(xs[i + 2..9].len())",
            "slice 2 9 3 of 3",
        ),
        (
            "text_slice",
            "print_i64(\"é€\"[i - 1..=5].len())",
            "slice -1 5 15 of 2",
        ),
        ("slice_step", "print_i64(xs[0:3:i].len())", "step 0"),
    ] {
        let program = format!(
            "{PRINT_I64}
def act(xs: List<i64>, i: i64) {{
    {body}
}}

def main(): i64 {{
    print_i64(1)
    act([1, 2, 3], 0)
    print_i64(2)
    return 0
}}
"
        );
        if let Some(text) = build_and_run(name, &program) {
            assert_eq!(text, format!("1\n{why}\nstopped\n"), "{name}");
        }
    }
}

/// A position that does not change in a loop is read ahead of the loop, and
/// only when it is in the list.
#[test]
fn a_position_that_stays_the_same_in_a_loop_is_tested() {
    let program = r#"
def at(xs: List<i64>, k: i64, n: i64): i64 {
    let mut t: i64 = 0
    for i in range(0, n) { t = t + xs[k] }
    return t
}

def main(): i64 {
    let xs: List<i64> = [1, 2, 3]
    print_i64(at(xs, 2, 5))
    print_i64(at(xs, 1000000000000, 0))
    print_i64(at(xs, 1000000000000, 1))
    return 0
}
"#;
    if let Some(text) = build_and_run("position_in_a_loop", &format!("{PRINT_I64}{program}")) {
        assert_eq!(text, "15\n0\nlist index 1000000000000 of 3\nstopped\n");
    }
}
