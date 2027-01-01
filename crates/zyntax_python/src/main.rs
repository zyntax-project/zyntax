//! `zypy`: compile a Python file and run it, or write an executable that
//! runs it.
//!
//! The conformance suite spawns this and compares its stdout with
//! CPython's for the same file, so what this prints is the program's
//! output and nothing else; diagnostics go to stderr.

use std::path::{Path, PathBuf};
use std::process::ExitCode;
use zyntax_embed::{ImageCode, TieredConfig, TieredRuntime};

#[cfg(feature = "allocation-audit")]
use zyntax_compiler::allocation_audit::{self, Phase};
#[cfg(feature = "allocation-audit")]
#[global_allocator]
static ALLOCATOR: allocation_audit::CountingAllocator = allocation_audit::CountingAllocator;

/// The stack the program runs on, the same on every platform: the main
/// thread's is 8 MB on Linux and macOS and 1 MB on Windows.
const STACK_BYTES: usize = 1 << 30;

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

const USAGE: &str = "usage: zypy run <file.py> [args...]
       zypy build [-o output] <file.py>";

/// Whether the program tiers up to LLVM: `ZYPY_LLVM=1` selects it in a
/// build that has it; use it for checked benchmark runs.
fn llvm() -> bool {
    cfg!(feature = "llvm-backend") && std::env::var_os("ZYPY_LLVM").is_some()
}

fn run() -> ExitCode {
    // An executable `zypy build` wrote is its program, whatever its
    // arguments.
    match zyntax_embed::attached_program() {
        Ok(None) => {}
        Ok(Some(image)) => return run_built(image),
        Err(e) => {
            eprintln!("zypy: {e}");
            return ExitCode::from(4);
        }
    }
    let mut args = std::env::args().skip(1);
    let command = args.next();
    if command.as_deref() == Some("backend") {
        println!("{}", if llvm() { "llvm" } else { "cranelift" });
        return ExitCode::SUCCESS;
    }
    if command.as_deref() == Some("build") {
        return build(args);
    }
    let path = match (command.as_deref(), args.next()) {
        (Some("run"), Some(p)) => PathBuf::from(p),
        _ => {
            eprintln!("{USAGE}");
            return ExitCode::from(2);
        }
    };
    // What the program sees as `sys.argv`: its own path, then the rest.
    let mut argv = vec![path.display().to_string()];
    argv.extend(args);
    zyntax_python::set_args(argv);
    let source = match read_source(&path) {
        Ok(source) => source,
        Err(code) => return code,
    };
    let resolve = |module: &str| module_beside(&path, module);
    let mut lap = laps();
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
    #[cfg(feature = "allocation-audit")]
    allocation_audit::set_phase(Phase::Parse);
    let program = match zyntax_python::parse_program_with(&source, &file, &resolve) {
        Ok(p) => p,
        Err(e) => {
            report(&e, &file, &source, &resolve);
            return ExitCode::from(3);
        }
    };
    lap("parse");
    let mut rt = match start_runtime(&mut lap) {
        Ok(rt) => rt,
        Err(code) => return code,
    };
    if let Err(e) = rt.compile_typed_program(program) {
        eprintln!("zypy: compile: {e}");
        return ExitCode::from(3);
    }
    lap("compile");
    execute(rt, lap)
}

/// Run the program `rt` holds to its end, and the process with it.
fn execute(mut rt: TieredRuntime, mut lap: impl FnMut(&str)) -> ExitCode {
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

/// Write an executable that runs a Python file: this one, with the file
/// and the modules it imports compiled after it.
fn build(mut args: impl Iterator<Item = String>) -> ExitCode {
    let usage = || {
        eprintln!("{USAGE}");
        ExitCode::from(2)
    };
    let (mut source_path, mut output) = (None, None);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "-o" => match args.next() {
                Some(path) => output = Some(PathBuf::from(path)),
                None => return usage(),
            },
            flag if flag.starts_with('-') => return usage(),
            _ if source_path.is_none() => source_path = Some(PathBuf::from(arg)),
            _ => return usage(),
        }
    }
    let Some(path) = source_path else {
        return usage();
    };
    let Some(output) = output.or_else(|| zyntax_embed::default_output(&path)) else {
        eprintln!("zypy: name the executable to write with -o");
        return ExitCode::from(2);
    };
    let source = match read_source(&path) {
        Ok(source) => source,
        Err(code) => return code,
    };
    let resolve = |module: &str| module_beside(&path, module);
    let file = path.display().to_string();
    let mut lap = laps();
    let program = match zyntax_python::parse_program_with(&source, &file, &resolve) {
        Ok(program) => program,
        Err(e) => {
            report(&e, &file, &source, &resolve);
            return ExitCode::from(3);
        }
    };
    lap("parse");
    let rt = match start_runtime(&mut lap) {
        Ok(rt) => rt,
        Err(code) => return code,
    };
    let image = match rt.program_image(program, zyntax_python::ENTRY, &[], ImageCode::Whole) {
        Ok(image) => image,
        Err(e) => {
            eprintln!("zypy: compile: {e}");
            return exit_now(rt, 3);
        }
    };
    lap("compile");
    let code = match zyntax_embed::write_executable(&image, &output) {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("zypy: {e}");
            2
        }
    };
    lap("write");
    exit_now(rt, code)
}

/// Run the program [`build`] put in this executable, whose path
/// `sys.argv` starts with.
fn run_built(image: &'static [u8]) -> ExitCode {
    let mut lap = laps();
    // Before the runtime exists: reading the image claims its ids.
    let image = match zyntax_embed::ProgramImage::read(image) {
        Ok(image) => image,
        Err(e) => {
            eprintln!("zypy: {e}");
            return ExitCode::from(4);
        }
    };
    lap("read");
    zyntax_python::set_args(std::env::args().collect());
    let mut rt = match start_runtime(&mut lap) {
        Ok(rt) => rt,
        Err(code) => return code,
    };
    if let Err(e) = rt.load_program_image(&image) {
        eprintln!("zypy: {e}");
        return ExitCode::from(4);
    }
    lap("load");
    execute(rt, lap)
}

/// The text of the program's file. The error is the exit status.
fn read_source(path: &Path) -> Result<String, ExitCode> {
    std::fs::read_to_string(path).map_err(|e| {
        eprintln!("zypy: cannot read {}: {e}", path.display());
        ExitCode::from(2)
    })
}

/// The source of a module the program at `main` imports: a file beside
/// it, `a.b` at `a/b.py`.
fn module_beside(main: &Path, module: &str) -> Option<String> {
    let mut file = main.parent().unwrap_or(Path::new(".")).to_path_buf();
    for part in module.split('.') {
        file.push(part);
    }
    file.set_extension("py");
    std::fs::read_to_string(&file).ok()
}

/// Say why a program does not compile, against the file it happened in.
fn report(
    e: &zyntax_python::Error,
    file: &str,
    source: &str,
    resolve: &dyn Fn(&str) -> Option<String>,
) {
    let (name, text) = match e.module().and_then(|m| resolve(m).map(|t| (m, t))) {
        Some((module, text)) => (module.to_string(), text),
        None => (file.to_string(), source.to_string()),
    };
    // Colour follows the terminal, NO_COLOR and CLICOLOR_FORCE.
    let colors = zyntax_typed_ast::diagnostics::colors_enabled();
    eprint!("{}", e.render(&name, &text, colors));
}

/// Times each step of a run on stderr under `ZYNTAX_TRACE_LOWER_PHASES=1`;
/// safe to run with.
fn laps() -> impl FnMut(&str) {
    let trace = std::env::var_os("ZYNTAX_TRACE_LOWER_PHASES").is_some();
    let mut phase = std::time::Instant::now();
    move |what: &str| {
        #[cfg(feature = "allocation-audit")]
        allocation_audit::set_phase(match what {
            "parse" => Phase::Runtime,
            "runtime" => Phase::Register,
            "register" => Phase::Lower,
            "compile" | "load" => Phase::Execute,
            _ => Phase::Other,
        });
        if trace {
            eprintln!(
                "[ZYPY] {what:<10} {:8.2} ms",
                phase.elapsed().as_secs_f64() * 1000.0
            );
        }
        phase = std::time::Instant::now();
    }
}

/// The runtime a program runs on: made, given the library and plugins,
/// and entered through the module body only. The error is the exit status.
fn start_runtime(lap: &mut impl FnMut(&str)) -> Result<TieredRuntime, ExitCode> {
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
    if llvm() {
        config.tier2_backend = zyntax_compiler::tiered_backend::Tier2Backend::LLVM;
        config.llvm_install_hold_ms = zyntax_compiler::tiered_backend::SCRIPT_LLVM_INSTALL_HOLD_MS;
    }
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
