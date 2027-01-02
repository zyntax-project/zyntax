//! Conformance against CPython, by category.
//!
//! A conformance case is a Python program under `conformance/<category>/`.
//! It conforms when this frontend's compiled output matches what CPython
//! prints for the same program, byte for byte. Nothing here states an
//! expectation by hand: `python3` produces it, and it is pinned beside
//! the program as `.expected` so the suite runs without Python and so
//! every expectation is a reviewed file rather than a belief.
//!
//! The categories follow CPython's own `Lib/test` modules, and the
//! cases in each are taken from the assertions those modules make,
//! rewritten as programs that print what they assert. CPython is the
//! standard; this measures distance from it.
//!
//! ## Known failures
//!
//! `conformance/KNOWN_FAILURES` lists cases that are expected to fail,
//! each with the git-bug issue tracking it. A listed case that fails is
//! reported and does not fail the suite. A listed case that PASSES fails
//! the suite, so the list cannot go stale. An unlisted case that fails
//! is a regression and fails the suite.
//!
//! An entry may end with a platform family, `unix` or `windows`: the
//! case's pinned output holds only there, because the reference's own
//! answer differs elsewhere. On that family the case runs as any other
//! and must pass; on any other it is not run and is reported as skipped.

use std::collections::HashMap;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Duration;

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("conformance")
}

/// One KNOWN_FAILURES entry: the issue, and the platform family the
/// case's pinned output is limited to when the entry names one.
struct Listed {
    issue: String,
    only_on: Option<String>,
}

/// `category/file.py` -> its entry, from KNOWN_FAILURES.
fn known_failures() -> HashMap<String, Listed> {
    let mut out = HashMap::new();
    let Ok(text) = fs::read_to_string(root().join("KNOWN_FAILURES")) else {
        return out;
    };
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut parts = line.split_whitespace();
        if let (Some(case), Some(issue)) = (parts.next(), parts.next()) {
            let only_on = parts.next().map(str::to_string);
            if let Some(family) = &only_on {
                assert!(
                    matches!(family.as_str(), "unix" | "windows"),
                    "KNOWN_FAILURES: `{case}` names platform `{family}`; the families are `unix` and `windows`"
                );
            }
            out.insert(
                case.to_string(),
                Listed {
                    issue: issue.to_string(),
                    only_on,
                },
            );
        }
    }
    out
}

/// Whether this build targets the platform family `family`.
fn on_family(family: &str) -> bool {
    match family {
        "unix" => cfg!(unix),
        "windows" => cfg!(windows),
        _ => false,
    }
}

/// What one run produced.
#[derive(Debug, PartialEq, Eq)]
struct Outcome {
    stdout: String,
    status: i32,
    /// The last lines the program wrote to stderr, shown when a case
    /// fails; never compared.
    stderr_tail: String,
}

/// How many lines of a failing case's stderr are shown.
const STDERR_LINES: usize = 20;

/// CPU seconds a child may use per second of its wall-clock deadline.
/// Helper threads run beside the main thread, so CPU time passes faster
/// than the wall clock.
const CPU_SECONDS_PER_DEADLINE_SECOND: u64 = 8;

/// Have the kernel end `cmd`'s child once it has used `seconds` of CPU
/// time. The deadline of [`run_bounded`] is kept by the test process, so
/// only this limit ends a child whose parent has died. A child that
/// ignores the signal sent at the limit is killed five seconds later.
#[cfg(unix)]
fn cap_cpu_time(cmd: &mut Command, seconds: u64) {
    use std::os::unix::process::CommandExt;
    // SAFETY: setrlimit is async-signal-safe.
    unsafe {
        cmd.pre_exec(move || {
            let limit = libc::rlimit {
                rlim_cur: seconds as libc::rlim_t,
                rlim_max: seconds.saturating_add(5) as libc::rlim_t,
            };
            // A limit the process may not set leaves the child uncapped.
            libc::setrlimit(libc::RLIMIT_CPU, &limit);
            Ok(())
        });
    }
}

#[cfg(not(unix))]
fn cap_cpu_time(_: &mut Command, _: u64) {}

/// Run a command with a deadline. A conformance case that hangs is a
/// failure that must be reported, not a suite that never finishes.
fn run_bounded(mut cmd: Command, limit: Duration) -> Outcome {
    cap_cpu_time(
        &mut cmd,
        limit
            .as_secs()
            .saturating_mul(CPU_SECONDS_PER_DEADLINE_SECOND),
    );
    // Only stdout is compared; stderr is kept for the report.
    cmd.stdout(Stdio::piped()).stderr(Stdio::piped());
    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => {
            return Outcome {
                stdout: format!("<could not start: {e}>"),
                status: -1,
                stderr_tail: String::new(),
            };
        }
    };
    // Drained as it is written, so a program that prints more than a
    // pipe holds does not wait on a reader that waits on its exit.
    let reader = child.stdout.take().map(|mut s| {
        std::thread::spawn(move || {
            let mut out = String::new();
            let _ = s.read_to_string(&mut out);
            out
        })
    });
    let err_reader = child.stderr.take().map(|mut s| {
        std::thread::spawn(move || {
            let mut out = Vec::new();
            let _ = s.read_to_end(&mut out);
            let text = String::from_utf8_lossy(&out);
            let lines: Vec<&str> = text.lines().collect();
            lines[lines.len().saturating_sub(STDERR_LINES)..].join("\n")
        })
    });
    let collect = |reader: Option<std::thread::JoinHandle<String>>| {
        reader.and_then(|r| r.join().ok()).unwrap_or_default()
    };
    let start = std::time::Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                return Outcome {
                    stdout: collect(reader),
                    status: status.code().unwrap_or(-2),
                    stderr_tail: collect(err_reader),
                };
            }
            Ok(None) if start.elapsed() > limit => {
                let _ = child.kill();
                let _ = child.wait();
                let _ = collect(reader);
                return Outcome {
                    stdout: format!("<timed out after {:?}>", limit),
                    status: -3,
                    stderr_tail: collect(err_reader),
                };
            }
            Ok(None) => std::thread::sleep(Duration::from_millis(20)),
            Err(e) => {
                return Outcome {
                    stdout: format!("<wait failed: {e}>"),
                    status: -1,
                    stderr_tail: String::new(),
                };
            }
        }
    }
}

/// CPython's answer, from the pinned file or from `python3` when the
/// file does not exist yet (and then written, so the next run needs
/// neither Python nor a decision).
fn expected_for(case: &Path) -> Option<Outcome> {
    let pin = case.with_extension("expected");
    // A program that exits with a status pins it beside its output; one
    // that exits 0 pins nothing extra.
    let status_pin = case.with_extension("status");
    if let Ok(text) = fs::read_to_string(&pin) {
        let status = fs::read_to_string(&status_pin)
            .ok()
            .and_then(|s| s.trim().parse().ok())
            .unwrap_or(0);
        return Some(Outcome {
            stdout: text,
            status,
            stderr_tail: String::new(),
        });
    }
    let mut cmd = Command::new("python3");
    cmd.arg(case);
    let got = run_bounded(cmd, Duration::from_secs(30));
    if got.status < 0 || got.status > 100 {
        eprintln!(
            "  cannot pin {}: python3 exited {} (is python3 installed?)",
            case.display(),
            got.status
        );
        return None;
    }
    let _ = fs::write(&pin, &got.stdout);
    if got.status != 0 {
        let _ = fs::write(&status_pin, got.status.to_string());
    }
    Some(got)
}

/// Whether the compile worker runs beside the program: off, every
/// compile is made on the thread that asks for it; on, the worker takes
/// requests and replaces the quick first compiles of loop-free
/// functions with optimised ones.
#[derive(Clone, Copy)]
enum WarmUp {
    Off,
    On,
}

fn ours_for(case: &Path, warm_up: WarmUp) -> Outcome {
    ours_with(case, warm_up, &[])
}

fn ours_with(case: &Path, warm_up: WarmUp, env: &[(&str, &str)]) -> Outcome {
    // A binary run the moment it was linked can die before its first
    // instruction (the loader refusing it, a spawn failing under load);
    // that says nothing about the program, so it is tried again.
    for attempt in 0..3 {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_zypy"));
        match warm_up {
            WarmUp::Off => cmd.env("ZYNTAX_DISABLE_WARM_UP", "1"),
            WarmUp::On => cmd.env_remove("ZYNTAX_DISABLE_WARM_UP"),
        };
        cmd.envs(env.iter().copied());
        cmd.arg("run").arg(case);
        let got = run_bounded(cmd, Duration::from_secs(60));
        let died_before_running =
            got.status < 0 && got.status != -3 && got.stdout.is_empty() || got.status == -1;
        if !died_before_running || attempt == 2 {
            return got;
        }
        std::thread::sleep(Duration::from_millis(250));
    }
    unreachable!("the last attempt returns")
}

/// Run every case in one category and report.
fn category(name: &str, warm_up: WarmUp) {
    let dir = root().join(name);
    let known = known_failures();
    let mut cases: Vec<PathBuf> = fs::read_dir(&dir)
        .unwrap_or_else(|e| panic!("no conformance category `{name}` at {}: {e}", dir.display()))
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "py"))
        .collect();
    cases.sort();
    assert!(!cases.is_empty(), "category `{name}` has no cases");

    let mut passed = 0;
    let mut known_failed: Vec<(String, String)> = Vec::new();
    let mut regressions: Vec<String> = Vec::new();
    let mut fixed: Vec<(String, String)> = Vec::new();
    let mut skipped: Vec<(String, String, String)> = Vec::new();
    let mut unpinned = 0;

    for case in &cases {
        let key = format!("{name}/{}", case.file_name().unwrap().to_string_lossy());
        // A case pinned for one platform family is not run on another;
        // on its own family the entry is not a known failure.
        let listed = match known.get(&key) {
            Some(Listed {
                issue,
                only_on: Some(family),
            }) => {
                if !on_family(family) {
                    skipped.push((key, family.clone(), issue.clone()));
                    continue;
                }
                None
            }
            Some(Listed {
                issue,
                only_on: None,
            }) => Some(issue),
            None => None,
        };
        let Some(expected) = expected_for(case) else {
            unpinned += 1;
            continue;
        };
        let got = ours_for(case, warm_up);
        let ok = got.status == expected.status && got.stdout == expected.stdout;
        match (ok, listed) {
            (true, None) => passed += 1,
            (true, Some(issue)) => fixed.push((key, issue.clone())),
            (false, Some(issue)) => known_failed.push((key, issue.clone())),
            (false, None) => {
                let mut report = format!(
                    "{key}\n    expected (CPython, exit {}):\n{}\n    got (zypy, exit {}):\n{}",
                    expected.status,
                    indent(&expected.stdout),
                    got.status,
                    indent(&got.stdout)
                );
                if !got.stderr_tail.is_empty() {
                    report.push_str(&format!(
                        "\n    zypy's stderr (last {STDERR_LINES} lines):\n{}",
                        indent(&got.stderr_tail)
                    ));
                }
                regressions.push(report);
            }
        }
    }

    let mode = match warm_up {
        WarmUp::Off => "",
        WarmUp::On => " (warm-up on)",
    };
    println!(
        "conformance/{name}{mode}: {passed} pass, {} known failing, {} regression(s), {} newly passing, {} skipped on this platform, {unpinned} unpinned",
        known_failed.len(),
        regressions.len(),
        fixed.len(),
        skipped.len()
    );
    for (k, issue) in &known_failed {
        println!("  known failing: {k}  ({issue})");
    }
    for (k, family, issue) in &skipped {
        println!("  skipped: {k}, pinned for {family} only  ({issue})");
    }

    let mut problems = Vec::new();
    if !regressions.is_empty() {
        problems.push(format!(
            "{} case(s) fail and are not in KNOWN_FAILURES:\n\n{}",
            regressions.len(),
            regressions.join("\n\n")
        ));
    }
    if !fixed.is_empty() {
        let list: Vec<String> = fixed.iter().map(|(k, i)| format!("  {k}  ({i})")).collect();
        problems.push(format!(
            "{} case(s) now pass but are still listed in KNOWN_FAILURES; remove them and \
             close their issues:\n{}",
            fixed.len(),
            list.join("\n")
        ));
    }
    assert!(problems.is_empty(), "\n{}", problems.join("\n\n"));
}

fn indent(s: &str) -> String {
    s.lines()
        .map(|l| format!("        {l}"))
        .collect::<Vec<_>>()
        .join("\n")
}

macro_rules! categories {
    ($($name:ident),* $(,)?) => {
        $(
            #[test]
            fn $name() {
                category(stringify!($name), WarmUp::Off);
            }
        )*
        /// Every category again with the compile worker on.
        mod warm_up {
            $(
                #[test]
                fn $name() {
                    super::category(stringify!($name), super::WarmUp::On);
                }
            )*
        }
    };
}

/// The int programs again under settings that move the work between tiers,
/// collect often, or make every int a dynamic value.
mod int_modes {
    use super::*;

    fn run(env: &[(&str, &str)]) {
        let mut cases: Vec<PathBuf> = fs::read_dir(root().join("int_unbounded"))
            .expect("the int programs")
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|x| x == "py"))
            .collect();
        cases.sort();
        assert!(!cases.is_empty());
        let mut wrong = Vec::new();
        for case in &cases {
            let want = expected_for(case).expect("a pinned output");
            let got = ours_with(case, WarmUp::On, env);
            if got.stdout != want.stdout || got.status != want.status {
                wrong.push(format!(
                    "{} exited {} under {env:?}\n{}",
                    case.display(),
                    got.status,
                    indent(&got.stderr_tail)
                ));
            }
        }
        assert!(wrong.is_empty(), "\n{}", wrong.join("\n\n"));
    }

    #[test]
    fn interpreted() {
        run(&[
            ("ZYNTAX_BASELINE_THRESHOLD", "100000000"),
            ("ZYNTAX_DISABLE_OSR", "1"),
            ("ZYNTAX_DISABLE_STATIC_HOT", "1"),
            ("ZYNTAX_DISABLE_WARM_UP", "1"),
        ]);
    }

    #[test]
    fn compiled_at_the_first_call() {
        run(&[("ZYNTAX_BASELINE_THRESHOLD", "1")]);
    }

    #[cfg(feature = "llvm-backend")]
    #[test]
    fn llvm() {
        run(&[("ZYPY_LLVM", "1")]);
    }

    #[test]
    fn small_collector_floor() {
        run(&[("ZYNTAX_GC_FLOOR_KB", "64")]);
    }

    #[test]
    fn every_int_dynamic() {
        run(&[("ZYPY_BIGINT", "1")]);
    }

    #[test]
    fn every_int_dynamic_with_a_small_collector_floor() {
        run(&[("ZYPY_BIGINT", "1"), ("ZYNTAX_GC_FLOOR_KB", "64")]);
    }
}

#[cfg(unix)]
#[test]
fn a_spinning_child_ends_at_its_cpu_cap() {
    use std::os::unix::process::ExitStatusExt;
    let mut cmd = Command::new("sh");
    cmd.args(["-c", "while :; do :; done"])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    cap_cpu_time(&mut cmd, 1);
    let mut child = cmd.spawn().unwrap();
    // Nothing here ends the child but the cap, so a bound keeps a cap
    // that failed from hanging the test.
    let started = std::time::Instant::now();
    let status = loop {
        if let Some(status) = child.try_wait().unwrap() {
            break status;
        }
        if started.elapsed() > Duration::from_secs(60) {
            let _ = child.kill();
            let _ = child.wait();
            panic!("the child outlived its CPU cap");
        }
        std::thread::sleep(Duration::from_millis(20));
    };
    assert_eq!(status.signal(), Some(libc::SIGXCPU));
}

#[cfg(unix)]
#[test]
fn a_bounded_run_caps_cpu_time_at_a_multiple_of_its_deadline() {
    let mut cmd = Command::new("sh");
    cmd.args(["-c", "ulimit -t"]);
    let outcome = run_bounded(cmd, Duration::from_secs(5));
    assert_eq!(outcome.status, 0);
    assert_eq!(outcome.stdout.trim(), "40");
}

categories! {
    grammar,
    int,
    float,
    bool,
    compare,
    unary,
    binop,
    augassign,
    scope,
    functions,
    class,
    list,
    tuple,
    dict,
    set,
    string,
    bytes,
    generators,
    exceptions,
    builtin,
    iteration,
    modules,
    inference,
    array,
    json,
    matching,
    bigint,
    int_unbounded,
}
