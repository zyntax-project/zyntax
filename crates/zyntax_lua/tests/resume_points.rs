use std::path::Path;
use std::process::Command;

/// Static trip counts must not make first entry wait for compilation.
/// The lowered frame starts, asks at its loop, and runs it in Cranelift.
#[test]
fn a_static_hot_chunk_starts_interpreted_and_transfers_its_running_frame() {
    let script = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/static_hot_entry.lua");
    let output = Command::new(env!("CARGO_BIN_EXE_zylua"))
        .arg("run")
        .arg(script)
        .env_remove("ZYLUA_LLVM")
        .env("ZYNTAX_DISABLE_WARM_UP", "1")
        .env("ZYNTAX_TRACE_INTERP", "1")
        .output()
        .expect("zylua starts");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{stderr}");
    assert_eq!(stdout.trim(), "45", "{stderr}");
    let entered = stderr
        .find("[interp] call lua$chunk(")
        .expect("chunk is interpreted");
    let asked = stderr
        .find("[interp] asks at site=")
        .expect("running loop asks for code");
    let transferred = stderr
        .find("[interp] loop site=")
        .or_else(|| stderr.find("[interp] transfer site="))
        .expect("frame transfers to native code");
    assert!(entered < asked && asked < transferred, "{stderr}");
}

/// A first call waits for the compile under way, within the limit, and
/// so runs compiled code rather than interpreting the loop. A call that
/// arrives before a worker took the compile does not wait, so one of
/// several runs has to show it.
#[test]
fn a_first_call_runs_the_code_that_lands_within_the_wait() {
    let script = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/static_hot_entry.lua");
    let waited = (0..10).any(|_| {
        let output = Command::new(env!("CARGO_BIN_EXE_zylua"))
            .arg("run")
            .arg(&script)
            .env_remove("ZYLUA_LLVM")
            .env("ZYNTAX_FIRST_CALL_WAIT_US", "60000000")
            .env("ZYNTAX_TRACE_INTERP", "1")
            .output()
            .expect("zylua starts");
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(output.status.success(), "{stderr}");
        assert_eq!(stdout.trim(), "45", "{stderr}");
        !stderr.contains("[interp] asks at site=")
    });
    assert!(waited, "every run interpreted the loop");
}

/// Many functions with a loop hot before their first call, each called
/// once as soon as the program starts: a call whose compile no worker
/// has taken makes it itself and runs the code.
#[test]
fn a_first_call_makes_its_own_queued_compile() {
    use std::fmt::Write;
    const FUNCTIONS: usize = 40;
    let mut source = String::new();
    let mut calls = String::from("local t = 0\n");
    for k in 0..FUNCTIONS {
        writeln!(
            source,
            "local function f{k}(a) local s = a \
             for i = 1, 20000 do s = (s * 3 + i + {k}) % 65521 end return s end"
        )
        .unwrap();
        writeln!(calls, "t = t + f{k}({k})").unwrap();
    }
    source += &calls;
    source += "print(t)\n";
    let script =
        std::env::temp_dir().join(format!("zylua-queued-compiles-{}.lua", std::process::id()));
    std::fs::write(&script, source).unwrap();
    for workers in ["1", "3"] {
        let output = Command::new(env!("CARGO_BIN_EXE_zylua"))
            .arg("run")
            .arg(&script)
            .env_remove("ZYLUA_LLVM")
            .env_remove("ZYNTAX_FIRST_CALL_WAIT_US")
            .env("ZYNTAX_COMPILE_WORKERS", workers)
            .env("ZYNTAX_TRACE_INSTALLS", "1")
            .output()
            .expect("zylua starts");
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(output.status.success(), "{stderr}");
        assert_eq!(stdout.trim(), "1298297", "{workers} workers: {stderr}");
        let claimed: Vec<&str> = stderr
            .lines()
            .filter(|l| l.contains("first call ") && l.contains("claimed=true"))
            .collect();
        if workers == "1" {
            assert!(!claimed.is_empty(), "no call claimed a compile:\n{stderr}");
        }
        assert!(
            claimed.iter().all(|l| l.contains("code=true")),
            "a claimed compile left no code:\n{stderr}"
        );
    }
    let _ = std::fs::remove_file(&script);
}

/// The function returns the table its loop fills. The frame runs the
/// loop natively, which hands the table back, and the call after runs
/// the compiled body.
#[test]
fn a_frame_in_a_function_returning_a_table_leaves_through_a_resume_point() {
    let script = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/table_return.lua");
    let output = Command::new(env!("CARGO_BIN_EXE_zylua"))
        .arg("run")
        .arg(script)
        .env("ZYNTAX_OSR_TRACE", "1")
        .env("ZYNTAX_TRACE_INTERP", "1")
        .output()
        .expect("zylua starts");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{stderr}");
    assert_eq!(
        stdout.trim(),
        "30\t0\t1483337328\n30\t1483337328",
        "{stderr}"
    );
    assert!(
        stderr.contains("lua$main$1 site=")
            && (stderr.contains("[interp] loop site=")
                || stderr.contains("[interp] transfer site=")),
        "the frame never left through a resume point:\n{stderr}"
    );
}

/// A frame reaches a second long loop after its function was promoted,
/// through a region outlined only then: the region's late resume point
/// is made at the optimizing tier and the frame moves into it.
#[cfg(feature = "llvm-backend")]
#[test]
fn a_region_outlined_after_the_promotion_gets_a_late_resume_point() {
    let script = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/late_region.lua");
    let output = Command::new(env!("CARGO_BIN_EXE_zylua"))
        .arg("run")
        .arg(script)
        .env("ZYLUA_LLVM", "1")
        .env("ZYNTAX_OSR_TRACE", "1")
        .output()
        .expect("zylua starts");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{stderr}");
    assert_eq!(stdout.trim(), "1804062937", "{stderr}");
    let site = stderr
        .lines()
        .find(|l| l.contains("late resume point (llvm)"))
        .and_then(|l| l.split("site=").nth(1))
        .and_then(|s| s.split(':').next())
        .unwrap_or_else(|| panic!("no late resume point was made:\n{stderr}"));
    assert!(
        stderr.lines().any(|l| l.contains("FIRST TRANSFER")
            && l.contains(&format!("site {site} "))
            && l.ends_with("(llvm)")),
        "the frame never moved into the late resume point:\n{stderr}"
    );
}

/// A frame asks at a loop header while the promotion its function's
/// call count raised is compiling, or after it landed: it gets the
/// optimizing tier's resume point, never the baseline's, every time.
#[cfg(feature = "llvm-backend")]
#[test]
fn a_site_asked_during_an_entry_count_promotion_gets_the_optimizing_tier() {
    let script =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/entry_count_in_flight.lua");
    let mut transfers = 0;
    for _ in 0..20 {
        let output = Command::new(env!("CARGO_BIN_EXE_zylua"))
            .arg("run")
            .arg(&script)
            .env("ZYLUA_LLVM", "1")
            .env("ZYNTAX_OSR_TRACE", "1")
            .output()
            .expect("zylua starts");
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(output.status.success(), "{stderr}");
        assert_eq!(stdout.trim(), "600272934\t12", "{stderr}");
        for line in stderr.lines().filter(|l| l.contains("FIRST TRANSFER")) {
            assert!(line.ends_with("(llvm)"), "{line}\n{stderr}");
            transfers += 1;
        }
    }
    assert!(transfers > 0, "no frame moved to a resume point in 20 runs");
}

/// A loop whose number is an integer on one path and a float on the
/// other runs in an outlined region taking a Number aggregate: the frame
/// stays in it long enough to leave through its header. LLVM compiles
/// that region with the aggregate by address, and the frame transfers
/// into it.
#[cfg(feature = "llvm-backend")]
#[test]
fn a_region_taking_a_number_aggregate_runs_on_llvm() {
    let script = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/number_region.lua");
    let output = Command::new(env!("CARGO_BIN_EXE_zylua"))
        .arg("run")
        .arg(script)
        .env("ZYLUA_LLVM", "1")
        .env("ZYNTAX_OSR_TRACE", "1")
        .output()
        .expect("zylua starts");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{stderr}");
    // lua5.4 prints the same.
    assert_eq!(stdout.trim(), "60000010.0", "{stderr}");
    assert!(
        stderr.contains("(lua$main$1$resume0) at tier 1"),
        "the region was not recompiled at tier 1:\n{stderr}"
    );
    assert!(stderr.contains("[osr] llvm install tier=1"), "{stderr}");
    assert!(
        stderr.contains("(llvm)") && stderr.contains("FIRST TRANSFER"),
        "no transfer into LLVM code:\n{stderr}"
    );
    assert!(!stderr.contains("unsupported LLVM entry ABI"), "{stderr}");
    assert!(!stderr.contains("LLVM compile failed"), "{stderr}");
}

/// `zylua` with LLVM on `fixture`, the first call interpreted, and the
/// trace of what was compiled.
#[cfg(feature = "llvm-backend")]
fn llvm_trace(fixture: &str, expected: &str) -> String {
    let script = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(fixture);
    let output = Command::new(env!("CARGO_BIN_EXE_zylua"))
        .arg("run")
        .arg(script)
        .env("ZYLUA_LLVM", "1")
        .env("ZYNTAX_DISABLE_WARM_UP", "1")
        .env("ZYNTAX_OSR_TRACE", "1")
        .output()
        .expect("zylua starts");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
    assert!(output.status.success(), "{stderr}");
    // lua5.4 prints the same.
    assert_eq!(stdout.trim(), expected, "{stderr}");
    stderr
}

/// A function called once whose frame left into a region has no call for
/// its body to serve, so only the region is compiled for the optimizing
/// tier.
#[cfg(feature = "llvm-backend")]
#[test]
fn a_function_called_once_compiles_its_region_and_not_its_body() {
    let stderr = llvm_trace("once_called_loops.lua", "1199999990");
    assert!(stderr.contains("lua$main$1: body not compiled"), "{stderr}");
    assert!(
        stderr.contains("(lua$main$1$resume0) at tier 1")
            || stderr.contains("(lua$main$1$loop0) at tier 1"),
        "{stderr}"
    );
    assert!(!stderr.contains("(lua$main$1) at tier 1"), "{stderr}");
    assert!(
        stderr
            .lines()
            .any(|l| l.contains("FIRST TRANSFER") && l.ends_with("(llvm)")),
        "no transfer into LLVM code:\n{stderr}"
    );
}

/// A later call of such a function runs its body, whose loop asks for
/// the body to be compiled after all.
#[cfg(feature = "llvm-backend")]
#[test]
fn a_skipped_body_is_compiled_once_a_later_call_loops_in_it() {
    let stderr = llvm_trace("called_again_loop.lua", "599999994");
    let skipped = stderr
        .find("lua$work$1: body not compiled")
        .unwrap_or_else(|| panic!("the body was not skipped:\n{stderr}"));
    let compiled = stderr
        .find("(lua$work$1) at tier 1")
        .unwrap_or_else(|| panic!("the body was never compiled:\n{stderr}"));
    assert!(skipped < compiled, "{stderr}");
}

/// Calls that make such a function hot compile its body after all.
#[cfg(feature = "llvm-backend")]
#[test]
fn a_skipped_body_is_compiled_once_its_calls_make_it_hot() {
    let stderr = llvm_trace("called_often_after_loop.lua", "389399997");
    assert!(stderr.contains("lua$work$1: body not compiled"), "{stderr}");
    assert!(stderr.contains("(lua$work$1) at tier 1"), "{stderr}");
}
