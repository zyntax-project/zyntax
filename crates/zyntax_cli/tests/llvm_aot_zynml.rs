//! `zyntax compile --backend llvm` builds a ZynML program into an
//! executable that runs on its own.
//!
//! Each case compiles a program through the CLI, links it with the
//! system C compiler, runs the result and checks what it printed and
//! the status it exited with. The programs print through libc's
//! `putchar` where they can, so a case needs no runtime plugin.
#![cfg(feature = "llvm-backend")]

use std::path::{Path, PathBuf};
use std::process::Command;

/// Prints an integer and a newline through libc, for programs that
/// cannot use the prelude's `println`.
const PRINT_I64: &str = r#"
extern def putchar(c: i32): i32

def print_digits(n: i64) {
    if n >= 10 {
        print_digits(n / 10)
    }
    putchar((48 + n % 10) as i32)
}

def print_i64(n: i64) {
    if n < 0 {
        putchar(45)
        print_digits(0 - n)
    } else {
        print_digits(n)
    }
    putchar(10)
}
"#;

/// A scratch directory for one case, removed when dropped.
struct Scratch(PathBuf);

impl Scratch {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("zyntax_aot_{}_{name}", std::process::id()));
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

fn grammar() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../zynml/ml.zyn")
}

/// Build `source` ahead of time and run it: its stdout and exit status.
fn build_and_run(name: &str, source: &str) -> (String, i32) {
    let (stdout, _, status) = build_and_run_all(name, source);
    (stdout, status)
}

/// Build `source` ahead of time and run it: its stdout, stderr and exit
/// status.
fn build_and_run_all(name: &str, source: &str) -> (String, String, i32) {
    let scratch = Scratch::new(name);
    let src = scratch.0.join(format!("{name}.zynml"));
    let exe = scratch.0.join(name);
    std::fs::write(&src, source).expect("write source");

    let build = Command::new(env!("CARGO_BIN_EXE_zyntax"))
        .arg("compile")
        .args(["--backend", "llvm"])
        .arg("-g")
        .arg(grammar())
        .arg("-s")
        .arg(&src)
        .arg("-o")
        .arg(&exe)
        .output()
        .expect("run zyntax compile");
    assert!(
        build.status.success() && exe.exists(),
        "zyntax compile failed for {name}:\n{}{}",
        String::from_utf8_lossy(&build.stdout),
        String::from_utf8_lossy(&build.stderr)
    );

    let run = Command::new(&exe).output().expect("run the executable");
    let status = run.status.code().expect("the executable exited normally");
    let text = |bytes: &[u8]| String::from_utf8_lossy(bytes).into_owned();
    (text(&run.stdout), text(&run.stderr), status)
}

/// Integer arithmetic, recursion, `if`, `while` and a counted `for`,
/// printed through libc, with the exit status taken from `main`.
#[test]
fn arithmetic_and_control_flow_run_and_exit_with_mains_value() {
    let source = format!(
        "{PRINT_I64}
def fib(n: i64): i64 {{
    if n < 2 {{
        return n
    }}
    return fib(n - 1) + fib(n - 2)
}}

def main(): i64 {{
    print_i64(fib(20))
    let mut s: i64 = 0
    let mut i: i64 = 0
    while i < 10 {{
        if i % 2 == 0 {{
            s = s + i
        }} else {{
            s = s - 1
        }}
        i = i + 1
    }}
    print_i64(s)
    for k in range(0, 3) {{
        print_i64(k * -7)
    }}
    return 3
}}
"
    );
    let (stdout, status) = build_and_run("control_flow", &source);
    assert_eq!(stdout, "6765\n15\n0\n-7\n-14\n");
    assert_eq!(status, 3);
}

/// Floating-point arithmetic and conversions between `f64` and `i64`.
#[test]
fn float_arithmetic_and_casts() {
    let source = format!(
        "{PRINT_I64}
def main(): i64 {{
    let mut x: f64 = 0.0
    let mut i: i64 = 0
    while i < 100 {{
        x = x + (i as f64) * 0.5
        i = i + 1
    }}
    print_i64(x as i64)
    return 0
}}
"
    );
    let (stdout, status) = build_and_run("floats", &source);
    assert_eq!(stdout, "2475\n");
    assert_eq!(status, 0);
}

/// Strings compare by content in an executable that links no runtime.
#[test]
fn strings_compare_by_content() {
    let source = format!(
        "{PRINT_I64}
def compare(a: String, b: String): i64 {{
    let mut bits: i64 = 0
    if a == b {{ bits = bits + 1 }}
    if a != b {{ bits = bits + 2 }}
    if a < b {{ bits = bits + 4 }}
    if a <= b {{ bits = bits + 8 }}
    if a > b {{ bits = bits + 16 }}
    if a >= b {{ bits = bits + 32 }}
    return bits
}}

def main(): i64 {{
    print_i64(compare(\"ab\", \"ab\"))
    print_i64(compare(\"ab\", \"b\"))
    print_i64(compare(\"b\", \"ab\"))
    print_i64(compare(\"a\", \"ab\"))
    print_i64(compare(\"ab\", \"a\"))
    print_i64(compare(\"\", \"a\"))
    return 0
}}
"
    );
    let (stdout, status) = build_and_run("strings", &source);
    assert_eq!(stdout, "41\n14\n50\n14\n50\n14\n");
    assert_eq!(status, 0);
}

/// A `main` that returns nothing exits with status 0.
#[test]
#[ignore = "a void main leaves the exit status undefined; git-bug 5558584fa8dd059b27d5c043d5d9f49e92bb8b1f039b93c863c90cc4d8398fef"]
fn a_main_returning_nothing_exits_zero() {
    let source = format!(
        "{PRINT_I64}
def main() {{
    print_i64(42)
}}
"
    );
    let (stdout, status) = build_and_run("void_main", &source);
    assert_eq!(stdout, "42\n");
    assert_eq!(status, 0);
}

/// A method call on a struct.
#[test]
#[ignore = "zyntax compile does not register ZynML structs or impl blocks; git-bug e0f4d4af72eda1f6336af3b865b6715114db6cd1ca4ee466a8a66edc1e829fd9"]
fn struct_methods_run() {
    let source = format!(
        "{PRINT_I64}
struct Point {{
    x: i64,
    y: i64
}}

impl Point {{
    def sum(self): i64 {{
        return self.x + self.y
    }}
}}

def main(): i64 {{
    let p = Point {{ x: 3, y: 4 }}
    print_i64(p.sum())
    return 0
}}
"
    );
    let (stdout, status) = build_and_run("struct_methods", &source);
    assert_eq!(stdout, "7\n");
    assert_eq!(status, 0);
}

/// A lambda held in a local and called.
#[test]
fn a_lambda_is_called() {
    let source = format!(
        "{PRINT_I64}
def main(): i64 {{
    let double: (i64) => i64 = def(x): x * 2
    print_i64(double(21))
    return 0
}}
"
    );
    let (stdout, status) = build_and_run("lambda", &source);
    assert_eq!(stdout, "42\n");
    assert_eq!(status, 0);
}

/// The program every ZynML example starts from: the prelude and its
/// `println`, which reaches the IO plugin.
#[test]
#[ignore = "zyntax compile resolves no imports or builtins, and cannot link plugin symbols; git-bug e0f4d4af72eda1f6336af3b865b6715114db6cd1ca4ee466a8a66edc1e829fd9, 36aa93b6dee9ff5ff902aa1cd3f979b6ad02fe040d4cdfda45d2b290f9aedc1c"]
fn a_program_using_the_prelude_prints() {
    let source = "import prelude

def main(): i64 {
    println(42)
    println(\"hello\")
    return 0
}
";
    let (stdout, status) = build_and_run("prelude", source);
    assert_eq!(stdout, "42\nhello\n");
    assert_eq!(status, 0);
}

/// Positions in text count characters, in a string with the index of them
/// and in one without.
#[test]
fn strings_give_their_characters() {
    let text = r#"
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
"#
        .replace("return (hash", "print_i64((hash")
        .replace("+ bits\n", "+ bits)\n    return 0\n");
    let (printed, status) = build_and_run("characters", &format!("{PRINT_I64}{text}"));
    assert_eq!((printed.as_str(), status), ("34745725805430\n", 0));
}

#[test]
fn a_position_past_the_end_ends_the_program() {
    let program = |main: &str| {
        format!(
            "{PRINT_I64}
def at(text: String, i: i64): char {{
    return text[i]
}}

def turn(n: i64): char {{
    return n as char
}}

def main(): i64 {{
    print_i64(1)
    print_i64({main} as i64)
    return 0
}}
"
        )
    };
    for (name, main, why) in [
        (
            "past_the_end",
            "at(\"héllo\", 5)",
            "runtime error: string index 5 is out of range: the string has 5 characters\n",
        ),
        (
            "below_zero",
            "at(\"h\", 0 - 1)",
            "runtime error: string index -1 is out of range: the string has 1 character\n",
        ),
        (
            "no_character",
            "turn(55296)",
            "runtime error: 55296 is not the number of a character\n",
        ),
    ] {
        let (printed, error, status) = build_and_run_all(name, &program(main));
        assert_eq!(
            (printed.as_str(), error.as_str(), status),
            ("1\n", why, 1),
            "{name}"
        );
    }
}

/// Loops over text and a list, and slices of text. A list on the heap does
/// not link; git-bug 72dcb7af9eb9643752086caf052284d19d7e740e587b74b09395b79c30657d3a
#[test]
fn loops_and_slices_run() {
    let program = r#"
def letters(text: String): i64 {
    let mut h: i64 = 7
    for c in text { h = (h * 31 + (c as i64)) % 1000003 }
    return h
}

def main(): i64 {
    let text = "aé€😀z"
    print_i64(letters(text))
    print_i64(letters(text[1..4]))
    print_i64(letters(text[2:]))
    print_i64(letters(text[0:5:2]))
    print_i64(text[1..=3].len())
    if text[1..2] == "é" { print_i64(1) }
    let xs = [1, 2, 3, 4, 90, 5]
    let mut n: i64 = 0
    for x in xs {
        if x == 2 { continue }
        if x == 90 { break }
        n = n * 10 + x
    }
    print_i64(n)
    xs[1] = 7
    print_i64(xs[1])
    print_i64(xs[xs.len() - 1])
    return 0
}
"#;
    let (printed, status) = build_and_run("sequences", &format!("{PRINT_I64}{program}"));
    assert_eq!(
        (printed.as_str(), status),
        ("947771\n820246\n230299\n561160\n3\n1\n134\n7\n5\n", 0)
    );
}

#[test]
fn a_list_position_or_slice_out_of_range_ends_the_program() {
    for (name, body, why) in [
        (
            "list_past_the_end",
            "print_i64(xs[i + 3])",
            "list index 3 is out of range: the list has 3 elements",
        ),
        (
            "list_written_below_zero",
            "xs[i - 1] = 5",
            "list index -1 is out of range: the list has 3 elements",
        ),
        (
            "text_slice",
            "print_i64(\"é€\"[i - 1..=5].len())",
            "string slice -1..=5 is out of range: the string has 2 characters",
        ),
        (
            "backward_slice",
            "print_i64(\"abc\"[i + 3..2].len())",
            "string slice 3..2 ends before it starts: the string has 3 characters",
        ),
        (
            "slice_step",
            "print_i64(\"abc\"[0:3:i].len())",
            "slice step 0 is not a positive number",
        ),
    ] {
        let program = format!(
            "{PRINT_I64}
def act(i: i64) {{
    let xs = [1, 2, 3]
    {body}
}}

def main(): i64 {{
    print_i64(1)
    act(0)
    print_i64(2)
    return 0
}}
"
        );
        let (printed, error, status) = build_and_run_all(name, &program);
        assert_eq!(
            (printed.as_str(), error.as_str(), status),
            ("1\n", format!("runtime error: {why}\n").as_str(), 1),
            "{name}"
        );
    }
}

/// A position that does not change in a loop is read ahead of the loop, and
/// only when it is in the list.
#[test]
fn a_position_that_stays_the_same_in_a_loop_is_tested() {
    let program = r#"
def at(k: i64, n: i64): i64 {
    let xs = [1, 2, 3]
    let mut t: i64 = 0
    for i in range(0, n) { t = t + xs[k] }
    return t
}

def main(): i64 {
    print_i64(at(2, 5))
    print_i64(at(1000000000000, 0))
    print_i64(at(1000000000000, 1))
    return 0
}
"#;
    let (printed, error, status) =
        build_and_run_all("position_in_a_loop", &format!("{PRINT_I64}{program}"));
    assert_eq!(
        (printed.as_str(), error.as_str(), status),
        (
            "15\n0\n",
            "runtime error: list index 1000000000000 is out of range: the list has 3 elements\n",
            1
        )
    );
}
