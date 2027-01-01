//! Executables `zypy build` writes do what `zypy run` does with the same
//! file, from wherever they are started.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

const HELPER: &str = r#"
print("helper loads")


def greet(name):
    return f"hello {name}"
"#;

const SHAPES: &str = r#"
class Square:
    def __init__(self, side):
        self.side = side

    def area(self):
        return self.side * self.side


def total(shapes):
    return sum(s.area() for s in shapes)
"#;

/// Imports the files beside it, reads its arguments and its input, and
/// ends with a status of its own.
const PROGRAM: &str = r#"
import sys
import helper
from tools.shapes import Square, total

print(helper.greet("there"), sys.argv[1:], len(sys.argv))
print("read", input())
print(total([Square(2), Square(3.5)]))
counts = {}
for i in range(2000):
    counts[i % 7] = counts.get(i % 7, 0) + 1
print(sorted(counts.items())[:3], sum(counts.values()))
try:
    int("x")
except ValueError as e:
    print("caught", e)
sys.exit(3)
"#;

const PROGRAM_PRINTS: &str = "helper loads
hello there ['one', 'two words'] 3
read a line
16.25
[(0, 286), (1, 286), (2, 286)] 2000
caught invalid literal for int() with base 10: 'x'
";

/// A directory of sources and the executables built from them.
struct Project {
    root: PathBuf,
}

impl Project {
    fn new(name: &str, files: &[(&str, &str)]) -> Self {
        let root = std::env::temp_dir().join(format!("zypy-built-{name}-{}", std::process::id()));
        for directory in ["elsewhere", "tools"] {
            std::fs::create_dir_all(root.join(directory)).expect("a directory for the program");
        }
        for (file, text) in files {
            std::fs::write(root.join(file), text).expect("a source is written");
        }
        Self { root }
    }

    /// `program` from `directory`, without the environment's overrides.
    fn start(
        &self,
        program: &Path,
        directory: &str,
        args: &[&str],
        envs: &[(&str, &str)],
        input: &str,
    ) -> Output {
        let mut command = Command::new(program);
        for (key, _) in std::env::vars_os() {
            let name = key.to_string_lossy();
            if name.starts_with("ZYNTAX_") || name.starts_with("ZYPY_") {
                command.env_remove(&key);
            }
        }
        let mut child = command
            .current_dir(self.root.join(directory))
            .args(args)
            .envs(envs.iter().copied())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("the program starts");
        // A program that reads nothing may be gone before this.
        let _ = child.stdin.take().unwrap().write_all(input.as_bytes());
        child.wait_with_output().expect("the program ends")
    }

    fn zypy(&self, args: &[&str], input: &str) -> Output {
        let zypy = Path::new(env!("CARGO_BIN_EXE_zypy"));
        self.start(zypy, "", args, &[], input)
    }

    /// The executable built from `source`.
    fn build(&self, source: &str) -> PathBuf {
        let output = format!("elsewhere/{source}.out");
        let built = self.zypy(&["build", source, "-o", &output], "");
        assert!(built.status.success(), "{}", shown(&built));
        assert!(built.stdout.is_empty(), "{}", shown(&built));
        self.root.join(output)
    }
}

impl Drop for Project {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.root);
    }
}

fn shown(output: &Output) -> String {
    format!(
        "{:?}\nstdout: {}\nstderr: {}",
        output.status,
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    )
}

#[test]
fn a_built_program_does_what_its_run_does() {
    let sources = [
        ("program.py", PROGRAM),
        ("helper.py", HELPER),
        ("tools/shapes.py", SHAPES),
    ];
    let project = Project::new("same", &sources);
    let (args, input) = (["one", "two words"], "a line\n");
    let run = project.zypy(&["run", "program.py", args[0], args[1]], input);
    assert_eq!(
        String::from_utf8_lossy(&run.stdout),
        PROGRAM_PRINTS,
        "{}",
        shown(&run)
    );
    let program = project.build("program.py");
    // What it was built from is not needed.
    for (source, _) in sources {
        std::fs::remove_file(project.root.join(source)).unwrap();
    }
    let built = project.start(&program, "elsewhere", &args, &[], input);
    assert_eq!(
        String::from_utf8_lossy(&built.stdout),
        PROGRAM_PRINTS,
        "{}",
        shown(&built)
    );
    assert_eq!(built.status.code(), Some(3), "{}", shown(&built));
    assert_eq!(built.stderr, run.stderr, "{}", shown(&built));
}

#[test]
fn an_uncaught_exception_reads_as_in_a_run() {
    let source = "def check(value):\n    if not value:\n        \
                  raise ValueError('nothing to check')\n\n\nprint('before')\ncheck([])\n";
    let project = Project::new("uncaught", &[("fails.py", source)]);
    let run = project.zypy(&["run", "fails.py"], "");
    let program = project.build("fails.py");
    let built = project.start(&program, "elsewhere", &[], &[], "");
    for output in [&run, &built] {
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            stderr.contains("ValueError: nothing to check"),
            "{}",
            shown(output)
        );
        assert_eq!(output.stdout, b"before\n", "{}", shown(output));
        assert_eq!(output.status.code(), Some(1), "{}", shown(output));
    }
    assert_eq!(built.stderr, run.stderr);
}

/// A program of loops, classes, containers and strings, with no input.
const WORK: &str = r#"
class Counter:
    def __init__(self):
        self.n = 0

    def add(self, by):
        self.n += by
        return self.n


count = Counter()
words = {}
for i in range(3000):
    count.add(i % 5)
    words[i % 10] = "w" + str(i)
squares = [x * x for x in range(6) if x % 2]
print(count.n, " ".join(words[k] for k in sorted(words)), squares, 7 // 2, 7 / 2)
"#;

const WORK_PRINTS: &str =
    "6000 w2990 w2991 w2992 w2993 w2994 w2995 w2996 w2997 w2998 w2999 [1, 9, 25] 3 3.5\n";

#[test]
fn a_built_program_runs_the_code_it_carries() {
    let project = Project::new("code", &[("work.py", WORK)]);
    let program = project.build("work.py");
    let traced = [
        ("ZYNTAX_TRACE_PORTABLE", "1"),
        ("ZYNTAX_TRACE_LOWER_PHASES", "1"),
    ];
    let mut ladders = vec![traced.to_vec()];
    if cfg!(feature = "llvm-backend") {
        ladders.push([&traced[..], &[("ZYPY_LLVM", "1")]].concat());
    }
    for envs in ladders {
        let output = project.start(&program, "elsewhere", &[], &envs, "");
        assert_eq!(
            String::from_utf8_lossy(&output.stdout),
            WORK_PRINTS,
            "{}",
            shown(&output)
        );
        assert!(output.status.success(), "{}", shown(&output));
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(stderr.contains("[portable] placed"), "{stderr}");
        assert!(stderr.contains("[ZYPY] load"), "{stderr}");
        for absent in ["[ZYPY] parse", "[COMPILE] lower", "no machine code"] {
            assert!(!stderr.contains(absent), "{absent}: {stderr}");
        }
    }
    // Without its machine code it is compiled from the HIR it carries.
    let output = project.start(
        &program,
        "elsewhere",
        &[],
        &[("ZYNTAX_DISABLE_PORTABLE_CODE", "1")],
        "",
    );
    assert_eq!(
        String::from_utf8_lossy(&output.stdout),
        WORK_PRINTS,
        "{}",
        shown(&output)
    );
}

#[test]
fn a_damaged_program_says_so() {
    let project = Project::new("damaged", &[("work.py", WORK)]);
    let program = project.build("work.py");
    let mut bytes = std::fs::read(&program).unwrap();
    let at = bytes.len() - 64;
    bytes[at] ^= 0xff;
    let damaged = program.with_extension("damaged");
    std::fs::copy(&program, &damaged).unwrap();
    std::fs::write(&damaged, bytes).unwrap();
    let output = project.start(&damaged, "elsewhere", &[], &[], "");
    assert_eq!(output.status.code(), Some(4), "{}", shown(&output));
    assert!(output.stdout.is_empty(), "{}", shown(&output));
    assert!(
        String::from_utf8_lossy(&output.stderr).contains("damaged"),
        "{}",
        shown(&output)
    );
}

#[test]
fn what_does_not_compile_is_not_built() {
    let project = Project::new("refused", &[("bad.py", "def f(:\n")]);
    let run = project.zypy(&["run", "bad.py"], "");
    let built = project.zypy(&["build", "bad.py", "-o", "bad"], "");
    assert_eq!(built.stderr, run.stderr, "{}", shown(&built));
    assert_eq!(built.status.code(), Some(3), "{}", shown(&built));
    assert!(!project.root.join("bad").exists());
}
