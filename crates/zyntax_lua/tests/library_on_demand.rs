//! A library only a metatable reaches is carried by the programs that
//! may look a method up through it, and joins any other program when it
//! first does.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn zylua(program: &Path) -> Output {
    Command::new(env!("CARGO_BIN_EXE_zylua"))
        .arg(program)
        .env("ZYNTAX_TRACE_LOWER_PHASES", "1")
        .output()
        .expect("zylua starts")
}

/// Run a fixture and compare what it prints. Gives the trace.
fn answers(name: &str) -> String {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let output = zylua(&dir.join(format!("{name}.lua")));
    let trace = String::from_utf8_lossy(&output.stderr).into_owned();
    assert!(output.status.success(), "{name}: {trace}");
    let printed = String::from_utf8_lossy(&output.stdout).into_owned();
    let expected = std::fs::read_to_string(dir.join(format!("{name}.expected"))).unwrap();
    // A message names the file by the path it was run with.
    let printed: Vec<&str> = printed
        .lines()
        .map(|l| l.rsplit_once(&format!("{name}.lua:")).map_or(l, |(_, m)| m))
        .collect();
    let expected: Vec<&str> = expected
        .lines()
        .map(|l| l.rsplit_once(&format!("{name}.lua:")).map_or(l, |(_, m)| m))
        .collect();
    assert_eq!(printed, expected, "{name}");
    trace
}

/// How many functions the program of `source` is compiled with.
fn carried(name: &str, source: &str) -> usize {
    let path: PathBuf =
        std::env::temp_dir().join(format!("zylua-carried-{name}-{}.lua", std::process::id()));
    std::fs::write(&path, source).unwrap();
    let output = zylua(&path);
    let _ = std::fs::remove_file(&path);
    let trace = String::from_utf8_lossy(&output.stderr).into_owned();
    assert!(output.status.success(), "{name}: {trace}");
    let (before, _) = trace
        .split_once(" functions kept")
        .unwrap_or_else(|| panic!("no count in: {trace}"));
    before
        .rsplit_once('(')
        .and_then(|(_, n)| n.parse().ok())
        .unwrap_or_else(|| panic!("no count in: {trace}"))
}

/// Whether the run compiled the metatable of `methods` into the program.
fn joined(trace: &str, methods: &str) -> bool {
    trace
        .lines()
        .any(|l| l.starts_with(&format!("[ZYLUA] {methods} ")))
}

#[test]
fn a_string_of_unknown_type_has_its_methods() {
    let trace = answers("string_methods_dynamic");
    assert!(!joined(&trace, "string"), "{trace}");
}

#[test]
fn the_string_metatable_joins_a_program_that_did_not_bring_it() {
    for name in ["string_meta_only", "string_meta_in_coroutine"] {
        let trace = answers(name);
        assert!(joined(&trace, "string"), "{name}: {trace}");
    }
}

#[test]
fn a_file_of_unknown_type_has_its_methods() {
    let trace = answers("file_methods_dynamic");
    assert!(!joined(&trace, "file"), "{trace}");
}

#[test]
fn the_file_metatable_joins_a_program_that_did_not_bring_it() {
    let trace = answers("file_meta_only");
    assert!(joined(&trace, "file"), "{trace}");
}

#[test]
fn one_library_call_does_not_carry_the_libraries_behind_metatables() {
    let plain = carried("plain", "local x = 1\n");
    let one = carried("concat", "local t = table.concat({1, 2})\n");
    assert!(one < plain + 100, "{one} functions against {plain}");
}
