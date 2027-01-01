//! The program is parsed on a thread of its own while the runtime is
//! made: what zypy answers does not depend on which ends first.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

/// A directory of program files, removed when it goes.
struct Files(PathBuf);

impl Files {
    fn new(what: &str, files: &[(&str, &str)]) -> Self {
        let dir = std::env::temp_dir().join(format!("zypy-beside-{what}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("a directory for the program");
        for (name, text) in files {
            std::fs::write(dir.join(name), text).expect("the file is written");
        }
        Files(dir)
    }
}

impl Drop for Files {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn run(program: &Path, trace: bool) -> Output {
    let mut command = Command::new(env!("CARGO_BIN_EXE_zypy"));
    command.arg("run").arg(program).env("NO_COLOR", "1");
    if trace {
        command.env("ZYNTAX_TRACE_LOWER_PHASES", "1");
    }
    command.output().expect("zypy starts")
}

#[test]
fn an_empty_program_ends_well() {
    let files = Files::new("empty", &[("empty.py", "")]);
    let output = run(&files.0.join("empty.py"), false);
    assert_eq!(output.status.code(), Some(0));
    assert!(output.stdout.is_empty() && output.stderr.is_empty());
}

#[test]
fn a_program_that_does_not_parse_keeps_its_status_and_message() {
    let files = Files::new("syntax", &[("bad.py", "x = 1\ny = = 2\n")]);
    for _ in 0..10 {
        let output = run(&files.0.join("bad.py"), false);
        let shown = String::from_utf8_lossy(&output.stderr);
        assert_eq!(output.status.code(), Some(3), "got: {shown}");
        assert!(shown.contains("syntax error"), "got: {shown}");
        assert!(shown.contains("bad.py"), "got: {shown}");
        assert!(output.stdout.is_empty());
    }
}

#[test]
fn an_error_in_an_imported_file_is_shown_against_it() {
    let files = Files::new(
        "module",
        &[
            ("main.py", "import helper\nprint(helper.x)\n"),
            ("helper.py", "x = 1\ndef (:\n"),
        ],
    );
    let output = run(&files.0.join("main.py"), false);
    let shown = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(3), "got: {shown}");
    assert!(shown.contains("def (:"), "got: {shown}");
}

#[test]
fn the_runtime_is_made_before_the_program_is_done_parsing() {
    let files = Files::new("order", &[("main.py", "print(1)\n")]);
    let output = run(&files.0.join("main.py"), true);
    let shown = String::from_utf8_lossy(&output.stderr);
    let at = |step: &str| {
        shown
            .find(&format!("[ZYPY] {step}"))
            .unwrap_or_else(|| panic!("no `{step}` step in: {shown}"))
    };
    assert!(at("register") < at("parse"), "got: {shown}");
    assert!(at("parse") < at("compile"), "got: {shown}");
}

/// The limit has room for the stack the program runs on and not for a
/// second one.
#[cfg(target_os = "linux")]
#[test]
fn a_program_runs_where_the_parser_gets_no_thread() {
    let files = Files::new("limit", &[("main.py", "print(1)\n")]);
    let output = Command::new("sh")
        .args(["-c", "ulimit -v 1900000 && exec \"$0\" run \"$1\""])
        .arg(env!("CARGO_BIN_EXE_zypy"))
        .arg(files.0.join("main.py"))
        .output()
        .expect("sh starts");
    let shown = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(0), "got: {shown}");
    assert_eq!(String::from_utf8_lossy(&output.stdout), "1\n");
}

/// Classes, containers, strings and exceptions: enough names that a walk
/// of a map in another order would show in what the program prints or in
/// the functions it is compiled to.
const WIDE: &str = "\
class Shape:
    def __init__(self, name):
        self.name = name
    def area(self):
        return 0.0
class Square(Shape):
    def __init__(self, side):
        super().__init__('square')
        self.side = side
    def area(self):
        return self.side * self.side
class Circle(Shape):
    def __init__(self, r):
        super().__init__('circle')
        self.r = r
    def area(self):
        return 3 * self.r * self.r
shapes = [Square(2), Circle(1), Square(3)]
totals = {}
for s in shapes:
    totals[s.name] = totals.get(s.name, 0) + s.area()
print(sorted(totals.items()))
try:
    print(totals['none'])
except KeyError as e:
    print('missing', e)
print([(a, b) for a in range(3) for b in 'xy'])
";

#[test]
fn a_program_answers_the_same_every_time() {
    let files = Files::new("wide", &[("wide.py", WIDE)]);
    let first = run(&files.0.join("wide.py"), false);
    assert_eq!(
        first.status.code(),
        Some(0),
        "got: {}",
        String::from_utf8_lossy(&first.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&first.stdout),
        "[('circle', 3), ('square', 13)]\n\
         missing 'none'\n\
         [(0, 'x'), (0, 'y'), (1, 'x'), (1, 'y'), (2, 'x'), (2, 'y')]\n"
    );
    for _ in 0..20 {
        let again = run(&files.0.join("wide.py"), false);
        assert_eq!(again.stdout, first.stdout);
        assert_eq!(again.status.code(), Some(0));
    }
}
