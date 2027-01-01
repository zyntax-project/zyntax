//! `zypy`: compile a Python file and run it.
//!
//! The conformance suite spawns this and compares its stdout with
//! CPython's for the same file, so what this prints is the program's
//! output and nothing else; diagnostics go to stderr.

use std::path::PathBuf;
use std::process::ExitCode;
use zyntax_embed::{TieredConfig, TieredRuntime};

#[cfg(feature = "allocation-audit")]
use zyntax_compiler::allocation_audit::{self, Phase};
#[cfg(feature = "allocation-audit")]
#[global_allocator]
static ALLOCATOR: allocation_audit::CountingAllocator = allocation_audit::CountingAllocator;

/// The stack the program runs on, the same on every platform: the main
/// thread's is 8 MB on Linux and macOS and 1 MB on Windows.
const STACK_BYTES: usize = 1 << 30;

/// The stack the program is parsed on, deep enough for any nesting the
/// program's own stack would take.
const PARSE_STACK_BYTES: usize = STACK_BYTES;

/// Interpreted calls of a function before its baseline compiles.
const PYTHON_BASELINE_THRESHOLD: u32 = 80;

/// Bytes of freed memory the allocator keeps for the next blocks.
#[cfg(all(target_os = "linux", target_env = "gnu"))]
const KEPT_FREE: libc::c_int = 64 << 20;
/// Blocks up to this long come from memory it keeps, the longest it takes.
#[cfg(all(target_os = "linux", target_env = "gnu"))]
const KEPT_BLOCK: libc::c_int = 32 << 20;
/// Room taken beyond a block the heap grows for. A segment of the heap
/// that empties is unmapped unless the one before it lacks this much.
#[cfg(all(target_os = "linux", target_env = "gnu"))]
const ROOM_AHEAD: libc::c_int = 16 << 20;

/// Keep freed memory mapped. By default glibc hands the end of its heap
/// back to the system whenever more than 128 KB of it are free, and a
/// program that makes and drops long values then faults every page of
/// them in again each time.
fn keep_freed_memory() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    // SAFETY: called before the process has a second thread.
    unsafe {
        libc::mallopt(libc::M_TRIM_THRESHOLD, KEPT_FREE);
        libc::mallopt(libc::M_MMAP_THRESHOLD, KEPT_BLOCK);
        libc::mallopt(libc::M_TOP_PAD, ROOM_AHEAD);
    }
}

fn main() -> ExitCode {
    keep_freed_memory();
    std::thread::Builder::new()
        .stack_size(STACK_BYTES)
        .spawn(run)
        .expect("the program's thread")
        .join()
        .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
}

fn run() -> ExitCode {
    let mut args = std::env::args().skip(1);
    let command = args.next();
    // ZYPY_LLVM=1 selects LLVM tier-up; use it for checked benchmark runs.
    let llvm = cfg!(feature = "llvm-backend") && std::env::var_os("ZYPY_LLVM").is_some();
    if command.as_deref() == Some("backend") {
        println!("{}", if llvm { "llvm" } else { "cranelift" });
        return ExitCode::SUCCESS;
    }
    let path = match (command.as_deref(), args.next()) {
        (Some("run"), Some(p)) => PathBuf::from(p),
        _ => {
            eprintln!("usage: zypy run <file.py> [args...]");
            return ExitCode::from(2);
        }
    };
    // What the program sees as `sys.argv`: its own path, then the rest.
    let mut argv = vec![path.display().to_string()];
    argv.extend(args);
    zyntax_python::set_args(argv);
    let source = match std::fs::read_to_string(&path) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("zypy: cannot read {}: {e}", path.display());
            return ExitCode::from(2);
        }
    };
    // A module the program imports is a file beside it, `a.b` at
    // `a/b.py`.
    let root = path
        .parent()
        .map(std::path::Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."));
    let resolve = |module: &str| {
        let mut file = root.clone();
        for part in module.split('.') {
            file.push(part);
        }
        file.set_extension("py");
        std::fs::read_to_string(&file).ok()
    };
    // `ZYNTAX_TRACE_LOWER_PHASES=1` times each step of a run on stderr.
    let trace = std::env::var_os("ZYNTAX_TRACE_LOWER_PHASES").is_some();
    let mut phase = std::time::Instant::now();
    let mut lap = |what: &str| {
        #[cfg(feature = "allocation-audit")]
        allocation_audit::set_phase(match what {
            "runtime" => Phase::Register,
            "parse" => Phase::Lower,
            "compile" => Phase::Execute,
            _ => Phase::Other,
        });
        if trace {
            eprintln!(
                "[ZYPY] {what:<10} {:8.2} ms",
                phase.elapsed().as_secs_f64() * 1000.0
            );
        }
        phase = std::time::Instant::now();
    };
    let file = path.display().to_string();
    // `ZYPY_PROFILE_STARTUP=N` parses and compiles the program N more
    // times before the run, so a sampling profiler sees the start-up
    // path rather than the program; a measurement switch only.
    if let Some(n) = std::env::var("ZYPY_PROFILE_STARTUP")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
    {
        for _ in 0..n {
            let Ok(program) = zyntax_python::parse_program_with(&source, &file, &resolve) else {
                break;
            };
            let Ok(mut rt) = TieredRuntime::new(TieredConfig::default()) else {
                break;
            };
            if zyntax_python::register_runtime(&mut rt).is_err() {
                break;
            }
            rt.enter_only_through_entry_points();
            if rt.compile_typed_program(program).is_err() {
                break;
            }
        }
    }
    // Only the LLVM build changes the default backend.
    #[allow(unused_mut)]
    let mut config = TieredConfig::default();
    // A program's functions are many and most run briefly: the interpreter
    // takes their first calls, and the baseline compiles once a function
    // has shown it will keep being called. `ZYNTAX_BASELINE_THRESHOLD`
    // still overrides it.
    if std::env::var_os("ZYNTAX_BASELINE_THRESHOLD").is_none() {
        config.baseline_threshold = PYTHON_BASELINE_THRESHOLD;
    }
    #[cfg(feature = "llvm-backend")]
    if llvm {
        config.tier2_backend = zyntax_compiler::tiered_backend::Tier2Backend::LLVM;
        config.llvm_install_hold_ms = zyntax_compiler::tiered_backend::SCRIPT_LLVM_INSTALL_HOLD_MS;
    }
    // The runtime does not depend on the program, so it is made while the
    // program is parsed. It stays on this thread, which runs the program,
    // and which parses too where a second such stack may not be reserved.
    let parse = || {
        #[cfg(feature = "allocation-audit")]
        allocation_audit::set_phase(Phase::Parse);
        zyntax_python::parse_program_with(&source, &file, &resolve)
    };
    let (parsed, runtime) = std::thread::scope(|scope| {
        let parser = std::thread::Builder::new()
            .stack_size(PARSE_STACK_BYTES)
            .spawn_scoped(scope, parse);
        #[cfg(feature = "allocation-audit")]
        allocation_audit::set_phase(Phase::Runtime);
        let runtime = start_runtime(config, &mut lap);
        let parsed = match parser {
            Ok(parser) => parser
                .join()
                .unwrap_or_else(|payload| std::panic::resume_unwind(payload)),
            Err(_) => parse(),
        };
        (parsed, runtime)
    });
    let mut rt = match runtime {
        Ok(rt) => rt,
        Err(code) => return code,
    };
    let program = match parsed {
        Ok(p) => p,
        Err(e) => {
            // Shown against the file it happened in.
            let (name, text) = match e.module().and_then(|m| resolve(m).map(|t| (m, t))) {
                Some((module, text)) => (module.to_string(), text),
                None => (file.clone(), source.clone()),
            };
            // Colour follows the terminal, NO_COLOR and CLICOLOR_FORCE.
            let colors = zyntax_typed_ast::diagnostics::colors_enabled();
            eprint!("{}", e.render(&name, &text, colors));
            return exit_now(rt, 3);
        }
    };
    lap("parse");
    if let Err(e) = rt.compile_typed_program(program) {
        eprintln!("zypy: compile: {e}");
        return ExitCode::from(3);
    }
    lap("compile");
    let outcome = rt.call_raw(zyntax_python::ENTRY, &[]);
    lap("run");
    let code = match outcome {
        Ok(_) => 0,
        Err(e) => {
            eprintln!("zypy: {e}");
            1
        }
    };
    // The runtime's own threads are told to stop, not waited for: what
    // it holds is the process's and goes with it.
    rt.stop();
    lap("shutdown");
    #[cfg(feature = "allocation-audit")]
    allocation_audit::report();
    exit_now(rt, code)
}

/// The runtime a program runs on: made, given the library and plugins,
/// and entered through the module body only. The error is the exit status.
fn start_runtime(
    config: TieredConfig,
    lap: &mut impl FnMut(&str),
) -> Result<TieredRuntime, ExitCode> {
    let mut rt = match TieredRuntime::new(config) {
        Ok(rt) => rt,
        Err(e) => {
            eprintln!("zypy: runtime: {e}");
            return Err(ExitCode::from(4));
        }
    };
    lap("runtime");
    if let Err(e) = zyntax_python::register_runtime(&mut rt) {
        eprintln!("zypy: runtime: {e}");
        return Err(ExitCode::from(4));
    }
    // The program is entered through its module body and nothing else.
    rt.enter_only_through_entry_points();
    lap("register");
    Ok(rt)
}

/// End the process at once, the runtime left where it stands: no
/// destructor runs, so a compile thread still in LLVM is killed rather
/// than racing the statics an orderly exit would tear down under it.
#[cfg(unix)]
fn exit_now(rt: TieredRuntime, code: i32) -> ExitCode {
    use std::io::Write;
    let _ = std::io::stdout().flush();
    let _ = std::io::stderr().flush();
    std::mem::forget(rt);
    // SAFETY: `_exit` ends the process without returning; nothing after
    // it runs, and the streams were flushed above.
    unsafe { libc::_exit(code) }
}

#[cfg(not(unix))]
fn exit_now(rt: TieredRuntime, code: i32) -> ExitCode {
    drop(rt);
    ExitCode::from(code as u8)
}
