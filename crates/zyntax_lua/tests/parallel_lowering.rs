//! Bodies of one round are built on several threads and give the same
//! program as one thread does.

use std::path::Path;
use std::process::Command;

/// The program's output and what the lowering trace said, with
/// `threads` threads building bodies.
fn run(threads: &str) -> (String, String) {
    let script = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/several_functions.lua");
    let output = Command::new(env!("CARGO_BIN_EXE_zylua"))
        .arg("run")
        .arg(script)
        .env("ZYNTAX_LOWER_THREADS", threads)
        .env("ZYNTAX_TRACE_LOWER_PHASES", "1")
        .output()
        .expect("zylua starts");
    let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
    assert!(output.status.success(), "{stderr}");
    (String::from_utf8_lossy(&output.stdout).into_owned(), stderr)
}

#[test]
fn a_round_of_bodies_built_on_several_threads_runs_as_one_thread_does() {
    let (serial_out, serial_trace) = run("1");
    let (parallel_out, parallel_trace) = run("4");
    // lua5.4 prints the same.
    assert_eq!(serial_out.trim(), "3003000", "{serial_trace}");
    assert_eq!(parallel_out, serial_out, "{parallel_trace}");
    assert!(
        !serial_trace.contains("bodies ahead"),
        "one thread builds each body in its turn:\n{serial_trace}"
    );
    assert!(
        parallel_trace.contains("bodies ahead"),
        "no round was built on several threads:\n{parallel_trace}"
    );
}
