//! `zylua`: compile a Lua file and run it, or write an executable that
//! runs it.
//!
//! The conformance suite spawns this and compares its stdout with
//! Lua's for the same file, so what this prints is the program's
//! output and nothing else; diagnostics go to stderr.

use std::path::{Path, PathBuf};
use std::process::ExitCode;
use zyntax_embed::{ImageCode, TieredConfig, TieredRuntime};

#[cfg(feature = "allocation-audit")]
use zyntax_compiler::allocation_audit::{self, Phase};
#[cfg(feature = "allocation-audit")]
#[global_allocator]
static ALLOCATOR: allocation_audit::CountingAllocator = allocation_audit::CountingAllocator;

/// The stack the program runs on: Lua recursion is bounded by its own
/// limit, not the main thread's.
const STACK_BYTES: usize = 1 << 30;

/// The stack the chunk is parsed on, deep enough for the nesting Lua
/// accepts.
const PARSE_STACK_BYTES: usize = 256 << 20;

fn main() -> ExitCode {
    note_clock("main");
    let run = std::thread::Builder::new()
        .stack_size(STACK_BYTES)
        .spawn(run)
        .expect("the program's thread");
    match run.join() {
        Ok(code) => code,
        Err(_) => ExitCode::from(134),
    }
}

const USAGE: &str = "usage: zylua [run] [--pretty-errors] [-E] [-e stat] [file.lua [args...]]
       zylua build [--pretty-errors] [-o output] file.lua";

/// What a built program's image keeps the frontend's state under.
const STATE: &str = "lua state";

/// Whether the program tiers up to LLVM: `ZYLUA_LLVM=1` selects it in a
/// build that has it; use it for checked benchmark runs.
fn llvm() -> bool {
    cfg!(feature = "llvm-backend") && std::env::var_os("ZYLUA_LLVM").is_some()
}

fn run() -> ExitCode {
    // An executable `zylua build` wrote is its program, whatever its
    // arguments.
    match zyntax_embed::attached_program() {
        Ok(None) => {}
        Ok(Some(image)) => return run_built(image),
        Err(e) => {
            eprintln!("zylua: {e}");
            return ExitCode::from(4);
        }
    }
    let mut args = std::env::args().skip(1).peekable();
    if args.peek().map(String::as_str) == Some("backend") {
        println!("{}", if llvm() { "llvm" } else { "cranelift" });
        return ExitCode::SUCCESS;
    }
    if args.peek().map(String::as_str) == Some("build") {
        return build(args.skip(1));
    }
    if args.peek().map(String::as_str) == Some("run") {
        args.next();
    }
    // `-e stat` runs `stat` ahead of the chunk, as `lua -e` does; the
    // statement joins the chunk's first line so nothing below moves.
    // Without a file, the statements are the whole program.
    let mut prelude = String::new();
    // `--pretty-errors` shows a chunk that does not compile against its
    // source; without it the error is one line, as `lua` reports it.
    let mut pretty = false;
    let mut next = args.next();
    loop {
        match next.as_deref() {
            Some("--pretty-errors") => pretty = true,
            // `-E` ignores the environment's `LUA_*` variables, as
            // `lua -E` does.
            Some("-E") => zyntax_lua::set_ignore_env(true),
            Some("-e") => match args.next() {
                Some(stat) => {
                    prelude.push_str(&stat);
                    prelude.push_str("; ");
                }
                None => {
                    eprintln!("{USAGE}");
                    return ExitCode::from(2);
                }
            },
            _ => break,
        }
        next = args.next();
    }
    if next.as_deref() == Some("--") {
        next = args.next();
    }
    let path = match next {
        Some(p) => Some(PathBuf::from(p)),
        None if !prelude.is_empty() => None,
        None => {
            eprintln!("{USAGE}");
            return ExitCode::from(2);
        }
    };
    // What the program sees as `arg`: the interpreter at -1, its own
    // path at 0, then the rest.
    let interpreter = std::env::args()
        .next()
        .unwrap_or_else(|| "zylua".to_string());
    let mut argv = vec![interpreter];
    if let Some(path) = &path {
        argv.push(path.display().to_string());
    }
    argv.extend(args);
    zyntax_lua::set_args(argv);
    let (source, file) = match &path {
        Some(path) => match read_source(path) {
            Ok(text) => (prelude + &text, path.display().to_string()),
            Err(code) => return code,
        },
        None => (prelude, "=(command line)".to_string()),
    };
    let mut lap = laps();
    // `ZYLUA_PROFILE_STARTUP=N` parses and compiles the program N more
    // times before the run, so a sampling profiler sees the start-up
    // path rather than the program; a measurement switch only.
    if let Some(n) = std::env::var("ZYLUA_PROFILE_STARTUP")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
    {
        for _ in 0..n {
            let Ok(program) = zyntax_lua::parse_program(&source, &file) else {
                break;
            };
            let Ok(mut rt) = TieredRuntime::new(TieredConfig::default()) else {
                break;
            };
            if zyntax_lua::register_runtime(&mut rt).is_err() {
                break;
            }
            rt.enter_only_through_entry_points();
            if rt.compile_typed_program(program).is_err() {
                break;
            }
        }
    }
    // The runtime does not depend on the program, so it is made while the
    // chunk is parsed.
    let (parsed, runtime) = std::thread::scope(|scope| {
        let parser = std::thread::Builder::new()
            .stack_size(PARSE_STACK_BYTES)
            .spawn_scoped(scope, || {
                #[cfg(feature = "allocation-audit")]
                allocation_audit::set_phase(Phase::Parse);
                zyntax_lua::parse_program(&source, &file)
            })
            .expect("the parser's thread");
        let runtime = start_runtime(&mut lap);
        (parser.join(), runtime)
    });
    let parsed = parsed.unwrap_or_else(|payload| std::panic::resume_unwind(payload));
    let mut rt = match runtime {
        Ok(rt) => rt,
        Err(code) => return code,
    };
    let program = match parsed {
        Ok(p) => p,
        Err(e) => {
            let code = report(&e, pretty, &file, &source);
            return exit_now(rt, code);
        }
    };
    zyntax_lua::set_runtime(&mut rt);
    lap("parse");
    if let Err(e) = rt.compile_typed_program(program) {
        eprintln!("zylua: compile: {e}");
        return ExitCode::from(3);
    }
    lap("compile");
    let code = execute(&mut rt, lap);
    exit_now(rt, code)
}

/// Run the program `rt` holds to its end, and give the exit status. `rt`
/// stays where [`zyntax_lua::set_runtime`] was told it is.
fn execute(rt: &mut TieredRuntime, mut lap: impl FnMut(&str)) -> i32 {
    let outcome = rt.call_raw(zyntax_lua::ENTRY, &[]);
    lap("run");
    let code = match outcome {
        Ok(_) => 0,
        Err(e) => {
            eprintln!("zylua: {e}");
            1
        }
    };
    // The runtime's own threads are told to stop, not waited for: what
    // it holds is the process's and goes with it.
    rt.stop();
    lap("shutdown");
    #[cfg(feature = "allocation-audit")]
    allocation_audit::report();
    code
}

/// Write an executable that runs a Lua file: this one, with the file and
/// those it requires compiled after it.
fn build(mut args: impl Iterator<Item = String>) -> ExitCode {
    let usage = || {
        eprintln!("{USAGE}");
        ExitCode::from(2)
    };
    let (mut source_path, mut output, mut pretty) = (None, None, false);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--pretty-errors" => pretty = true,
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
        eprintln!("zylua: name the executable to write with -o");
        return ExitCode::from(2);
    };
    let source = match read_source(&path) {
        Ok(text) => text,
        Err(code) => return code,
    };
    let mut lap = laps();
    let rt = match start_runtime(&mut lap) {
        Ok(rt) => rt,
        Err(code) => return code,
    };
    let file = path.display().to_string();
    let program = match zyntax_lua::parse_program(&source, &file) {
        Ok(program) => program,
        Err(e) => {
            let code = report(&e, pretty, &file, &source);
            return exit_now(rt, code);
        }
    };
    lap("parse");
    let state = zyntax_lua::program_state();
    let code = if zyntax_lua::program_sees_deaths() {
        ImageCode::Libraries
    } else {
        ImageCode::Whole
    };
    let resources = [(STATE, state.as_slice())];
    let image = match rt.program_image(program, zyntax_lua::ENTRY, &resources, code) {
        Ok(image) => image,
        Err(e) => {
            eprintln!("zylua: compile: {e}");
            return exit_now(rt, 3);
        }
    };
    lap("compile");
    let code = match zyntax_embed::write_executable(&image, &output) {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("zylua: {e}");
            2
        }
    };
    lap("write");
    exit_now(rt, code)
}

/// Run the program [`build`] put in this executable. `arg` holds the
/// executable's path as the interpreter and as the script.
fn run_built(image: &'static [u8]) -> ExitCode {
    let mut lap = laps();
    let refuse = |why: String| {
        eprintln!("zylua: {why}");
        ExitCode::from(4)
    };
    // Before the runtime exists: reading the image claims its ids.
    let image = match zyntax_embed::ProgramImage::read(image) {
        Ok(image) => image,
        Err(e) => return refuse(e.to_string()),
    };
    let state = match image.resource(STATE) {
        Ok(state) => state.unwrap_or_default(),
        Err(e) => return refuse(e.to_string()),
    };
    if let Err(e) = zyntax_lua::restore_program_state(state) {
        return refuse(format!("the compiled program is damaged: {e}"));
    }
    lap("read");
    let mut args = std::env::args();
    let program = args.next().unwrap_or_else(|| "zylua".to_string());
    let mut argv = vec![program.clone(), program];
    argv.extend(args);
    zyntax_lua::set_args(argv);
    let mut rt = match start_runtime(&mut lap) {
        Ok(rt) => rt,
        Err(code) => return code,
    };
    zyntax_lua::set_runtime(&mut rt);
    if let Err(e) = rt.load_program_image(&image) {
        return refuse(e.to_string());
    }
    lap("load");
    let code = execute(&mut rt, lap);
    exit_now(rt, code)
}

/// A file's text as the parser takes it. The error is the exit status.
fn read_source(path: &Path) -> Result<String, ExitCode> {
    let file = std::fs::read(path).map_err(|e| {
        eprintln!("zylua: cannot read {}: {e}", path.display());
        ExitCode::from(2)
    })?;
    let bytes = zyntax_lua::chunk_bytes(&file);
    if !zyntax_lua::is_binary(bytes) {
        return Ok(zyntax_lua::source_text(bytes).into_owned());
    }
    zyntax_lua::binary_source(bytes, &path.display().to_string()).map_err(|message| {
        eprintln!("zylua: {message}");
        ExitCode::from(1)
    })
}

/// Say why a chunk does not compile, and the exit status for it.
fn report(e: &zyntax_lua::Error, pretty: bool, file: &str, source: &str) -> i32 {
    if pretty {
        // Colour follows the terminal, NO_COLOR and CLICOLOR_FORCE.
        let colors = zyntax_typed_ast::diagnostics::colors_enabled();
        eprint!("{}", e.render(file, source, colors));
    } else {
        let chunk = file.strip_prefix('=').unwrap_or(file);
        eprintln!("zylua: {}", e.one_line(chunk, source));
    }
    // A chunk Lua refuses fails as `lua` fails it; a form this frontend
    // does not compile yet is its own status.
    match e {
        zyntax_lua::Error::Rejected(_) | zyntax_lua::Error::Syntax { .. } => 1,
        _ => 3,
    }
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
                "[ZYLUA] {what:<10} {:8.2} ms{}",
                phase.elapsed().as_secs_f64() * 1000.0,
                zyntax_compiler::profiling::instructions_text()
            );
        }
        phase = std::time::Instant::now();
    }
}

/// The runtime a program runs on: made, given the library and plugins,
/// and entered through the main chunk only. The error is the exit status.
fn start_runtime(lap: &mut impl FnMut(&str)) -> Result<TieredRuntime, ExitCode> {
    // Only the LLVM build changes the default.
    #[allow(unused_mut)]
    let mut config = TieredConfig::default();
    #[cfg(feature = "llvm-backend")]
    if llvm() {
        config.tier2_backend = zyntax_compiler::tiered_backend::Tier2Backend::LLVM;
        config.llvm_install_hold_ms = zyntax_compiler::tiered_backend::SCRIPT_LLVM_INSTALL_HOLD_MS;
    }
    let mut rt = match TieredRuntime::new(config) {
        Ok(rt) => rt,
        Err(e) => {
            eprintln!("zylua: runtime: {e}");
            return Err(ExitCode::from(4));
        }
    };
    lap("runtime");
    if let Err(e) = zyntax_lua::register_runtime(&mut rt) {
        eprintln!("zylua: runtime: {e}");
        return Err(ExitCode::from(4));
    }
    // The program is entered through its main chunk, and a loaded chunk
    // through its own, and nothing else.
    rt.enter_only_through_entry_points();
    lap("register");
    Ok(rt)
}

/// End the process at once, the runtime left where it stands: no
/// destructor runs, so a compile thread still in LLVM is killed rather
/// than waited for, or left racing the statics an orderly exit would
/// tear down under it.
#[cfg(unix)]
fn exit_now(rt: TieredRuntime, code: i32) -> ExitCode {
    use std::io::Write;
    let _ = std::io::stdout().flush();
    let _ = std::io::stderr().flush();
    std::mem::forget(rt);
    note_clock("exit");
    // SAFETY: `_exit` ends the process without returning; nothing after
    // it runs, and the streams were flushed above.
    unsafe { libc::_exit(code) }
}

/// Under `ZYNTAX_TRACE_LOWER_PHASES`, the system's monotonic clock when
/// the process reaches `what`: a launcher reading the same clock tells
/// the time before `main` and after the exit from it. The calling
/// thread's CPU time follows, to tell a thread that waits from one that
/// runs slower.
fn note_clock(what: &str) {
    if std::env::var_os("ZYNTAX_TRACE_LOWER_PHASES").is_none() {
        return;
    }
    #[cfg(unix)]
    {
        let mut ts = libc::timespec {
            tv_sec: 0,
            tv_nsec: 0,
        };
        // SAFETY: `ts` is a live local the call fills.
        unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts) };
        let ms = ts.tv_sec as f64 * 1e3 + ts.tv_nsec as f64 / 1e6;
        let mut cpu = libc::timespec {
            tv_sec: 0,
            tv_nsec: 0,
        };
        // SAFETY: `cpu` is a live local the call fills.
        unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut cpu) };
        let cpu_ms = cpu.tv_sec as f64 * 1e3 + cpu.tv_nsec as f64 / 1e6;
        eprintln!(
            "[ZYLUA] clock at {what:<6} {ms:.3} ms, thread cpu {cpu_ms:.3} ms{}",
            zyntax_compiler::profiling::instructions_text()
        );
    }
    #[cfg(not(unix))]
    let _ = what;
}

#[cfg(not(unix))]
fn exit_now(rt: TieredRuntime, code: i32) -> ExitCode {
    drop(rt);
    ExitCode::from(code as u8)
}
