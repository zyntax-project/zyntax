//! Executables `zynml build` writes do what `zynml run` does with the
//! same file, from wherever they are started.
#![cfg(feature = "static-plugins")]

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

/// `program` from `directory`, without the environment's overrides and
/// with the log off.
fn start(program: &Path, directory: &Path, envs: &[(&str, &str)], args: &[&str]) -> Output {
    let mut command = Command::new(program);
    for (key, _) in std::env::vars_os() {
        if key.to_string_lossy().starts_with("ZYNTAX_") {
            command.env_remove(&key);
        }
    }
    command
        .current_dir(directory)
        .env("RUST_LOG", "off")
        .envs(envs.iter().copied())
        .args(args)
        .output()
        .expect("the program starts")
}

fn zynml(directory: &Path, args: &[&str]) -> Output {
    start(Path::new(env!("CARGO_BIN_EXE_zynml")), directory, &[], args)
}

fn shown(output: &Output) -> String {
    format!(
        "{:?}\nstdout: {}\nstderr: {}",
        output.status,
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    )
}

/// The executable built from `source` into `directory`.
fn build(source: &Path, directory: &Path) -> PathBuf {
    let output = directory.join("program.out");
    let built = zynml(
        directory,
        &[
            "build",
            source.to_str().unwrap(),
            "-o",
            output.to_str().unwrap(),
        ],
    );
    assert!(built.status.success(), "{}", shown(&built));
    output
}

/// Build a program of this crate and compare it with its run, giving what
/// it prints.
fn built_as_run(source: &str) -> String {
    let source = Path::new(env!("CARGO_MANIFEST_DIR")).join(source);
    let directory = tempfile::tempdir().unwrap();
    let run = zynml(directory.path(), &["run", source.to_str().unwrap()]);
    assert!(run.status.success(), "{}", shown(&run));
    let program = build(&source, directory.path());
    // Its arguments are its own, whatever they are to the runtime.
    let built = start(&program, Path::new("/"), &[], &["run", "--help"]);
    assert_eq!(
        String::from_utf8_lossy(&built.stdout),
        String::from_utf8_lossy(&run.stdout),
        "{}",
        shown(&built)
    );
    assert_eq!(built.status.code(), run.status.code(), "{}", shown(&built));
    String::from_utf8_lossy(&built.stdout).into_owned()
}

#[test]
fn a_program_of_tensors() {
    let printed = built_as_run("examples/hello.zynml");
    assert!(printed.contains("Hello from ZynML!"), "{printed}");
    assert!(printed.contains("Mean of a: 2.5"), "{printed}");
}

#[test]
fn a_program_with_handlers() {
    let printed = built_as_run("examples/test_effect_resume.zynml");
    assert!(printed.contains("result = 1042"), "{printed}");
}

#[test]
fn a_program_of_loops_over_structs() {
    built_as_run("benchmarks/bench_nbody.zynml");
}

const WORK: &str = r#"import prelude

def add(a: i64, b: i64): i64 {
    return a + b
}

def main() {
    let total = 0
    let i = 0
    while i < 2000 {
        total = add(total, i % 7)
        i = i + 1
    }
    println(f"total {total}")
}
"#;

#[test]
fn a_built_program_runs_the_code_it_carries() {
    let directory = tempfile::tempdir().unwrap();
    let source = directory.path().join("work.zynml");
    std::fs::write(&source, WORK).unwrap();
    let program = build(&source, directory.path());
    std::fs::remove_file(&source).unwrap();
    for (envs, placed) in [
        (
            &[
                ("ZYNTAX_TRACE_PORTABLE", "1"),
                ("ZYNTAX_TRACE_LOWER_PHASES", "1"),
            ][..],
            true,
        ),
        (
            &[
                ("ZYNTAX_TRACE_PORTABLE", "1"),
                ("ZYNTAX_DISABLE_PORTABLE_CODE", "1"),
            ][..],
            false,
        ),
    ] {
        let output = start(&program, Path::new("/"), envs, &[]);
        assert_eq!(output.stdout, b"total 5995\n", "{}", shown(&output));
        assert!(output.status.success(), "{}", shown(&output));
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_eq!(stderr.contains("[portable] placed"), placed, "{stderr}");
        assert_eq!(stderr.contains("no machine code"), !placed, "{stderr}");
        assert!(!stderr.contains("[COMPILE] lower"), "{stderr}");
    }
}

#[test]
fn a_program_with_a_module_beside_it() {
    let sources = tempfile::tempdir().unwrap();
    let write = |name: &str, text: &str| {
        let path = sources.path().join(name);
        std::fs::write(&path, text).unwrap();
        path
    };
    write(
        "shapes.zynml",
        "def area(w: i64, h: i64): i64 {\n    return w * h\n}\n",
    );
    let source = write(
        "program.zynml",
        "import prelude\nimport shapes\n\ndef main() {\n    println(f\"area {area(3, 4)}\")\n}\n",
    );
    // Neither the directory it is built in nor the one it runs in holds
    // the module.
    let directory = tempfile::tempdir().unwrap();
    let program = build(&source, directory.path());
    drop(sources);
    let output = start(&program, directory.path(), &[], &[]);
    assert_eq!(output.stdout, b"area 12\n", "{}", shown(&output));
    assert!(output.status.success(), "{}", shown(&output));
}

/// What the program said before the error, the error and the exit status
/// are those of its run.
#[test]
fn a_program_ended_by_an_error() {
    let directory = tempfile::tempdir().unwrap();
    let source = directory.path().join("ended.zynml");
    std::fs::write(
        &source,
        "import prelude\n\ndef at(text: String, i: i64): char {\n    return text[i]\n}\n\ndef main() {\n    println(f\"{at(\"h\u{e9}llo\", 1)}\")\n    println(f\"{at(\"h\u{e9}llo\", 5)}\")\n    println(\"not reached\")\n}\n",
    )
    .unwrap();
    let run = zynml(directory.path(), &["run", source.to_str().unwrap()]);
    let program = build(&source, directory.path());
    let built = start(&program, Path::new("/"), &[], &[]);
    assert_eq!(built.stdout, "\u{e9}\n".as_bytes(), "{}", shown(&built));
    assert_eq!(built.status.code(), Some(1), "{}", shown(&built));
    assert!(
        String::from_utf8_lossy(&built.stderr).contains("string index 5 is out of range"),
        "{}",
        shown(&built)
    );
    assert_eq!(shown(&built), shown(&run));
}

#[test]
fn a_file_without_main_is_not_built() {
    let directory = tempfile::tempdir().unwrap();
    std::fs::write(
        directory.path().join("library.zynml"),
        WORK.replace("def main", "def other"),
    )
    .unwrap();
    let built = zynml(directory.path(), &["build", "library.zynml", "-o", "out"]);
    assert_eq!(built.status.code(), Some(1), "{}", shown(&built));
    assert!(
        String::from_utf8_lossy(&built.stderr).contains("main"),
        "{}",
        shown(&built)
    );
    assert!(!directory.path().join("out").exists());
}

/// Every library a built program loads is one macOS has, so it starts on
/// a machine with no package installed.
#[cfg(target_os = "macos")]
#[test]
fn a_built_program_loads_only_system_libraries() {
    let directory = tempfile::tempdir().unwrap();
    let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/hello.zynml");
    let program = build(&source, directory.path());
    let listed = Command::new("otool")
        .arg("-L")
        .arg(&program)
        .output()
        .expect("otool starts");
    assert!(listed.status.success(), "{}", shown(&listed));
    let listed = String::from_utf8_lossy(&listed.stdout);
    let loaded: Vec<&str> = listed.lines().skip(1).map(str::trim).collect();
    assert!(!loaded.is_empty(), "{listed}");
    for library in loaded {
        assert!(
            library.starts_with("/usr/lib/") || library.starts_with("/System/"),
            "{library}"
        );
    }
}
