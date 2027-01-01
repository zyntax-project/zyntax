//! A program that waits for a stream's other end does not hold up a host's
//! collection.

#[path = "../../compiler/tests/stopping_host/mod.rs"]
mod stopping_host;

use std::path::PathBuf;
use std::time::{Duration, Instant};

use stopping_host::{collect, program, turn};
use zyntax_embed::{TieredConfig, TieredRuntime};

/// How long a program is given to start.
const START: Duration = Duration::from_secs(120);

fn file(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!("zylua_streams_{}_{name}", std::process::id()))
}

/// `path` as a string of the program.
fn quoted(path: &std::path::Path) -> String {
    format!("[[{}]]", path.display())
}

fn run(source: &str) -> Result<(), String> {
    let text = |e: &dyn std::fmt::Display| e.to_string();
    let mut rt = TieredRuntime::new(TieredConfig::default()).map_err(|e| text(&e))?;
    zyntax_lua::register_runtime(&mut rt).map_err(|e| text(&e))?;
    let parsed = zyntax_lua::parse_program(source, "=streams").map_err(|e| text(&e))?;
    zyntax_lua::set_runtime(&mut rt);
    rt.compile_typed_program(parsed).map_err(|e| text(&e))?;
    let outcome = rt.call_raw(zyntax_lua::ENTRY, &[]);
    rt.stop();
    outcome.map(|_| ()).map_err(|e| text(&e))
}

/// Run `statement`, which waits until `release`, and collect meanwhile.
fn collects_while(name: &str, statement: &str, release: impl FnOnce()) {
    let ready = file(name);
    let source = format!(
        "do local f = assert(io.open({}, 'w')) f:close() end\n{statement}\n",
        quoted(&ready)
    );
    let thread = program(move || run(&source));
    let started = Instant::now();
    while !ready.exists() {
        assert!(!thread.is_finished(), "{name}: {:?}", thread.join());
        assert!(started.elapsed() < START, "{name}: the program starts");
        std::thread::sleep(Duration::from_millis(5));
    }
    let _ = std::fs::remove_file(&ready);
    std::thread::sleep(Duration::from_millis(200));
    let waits = !thread.is_finished();
    let collected = collect();
    release();
    let outcome = thread.join().unwrap();
    assert!(waits, "{name}: the program did not wait");
    collected.expect(name);
    outcome.expect(name);
}

#[test]
fn a_write_to_a_standard_stream() {
    let _turn = turn();
    let held = std::io::stdout().lock();
    collects_while("stdout", "io.write('out\\n') io.stdout:flush()", || {
        drop(held)
    });
    let held = std::io::stderr().lock();
    collects_while("stderr", "io.stderr:write('err\\n')", || drop(held));
    let held = std::io::stderr().lock();
    collects_while("warning", "warn('@on') warn('a', 'b')", || drop(held));
}

#[cfg(unix)]
#[test]
fn a_read_of_a_named_pipe() {
    use std::io::Write;

    let _turn = turn();
    let pipe = file("pipe");
    let name = std::ffi::CString::new(pipe.to_str().unwrap()).unwrap();
    // SAFETY: `name` is a C string.
    assert_eq!(unsafe { libc::mkfifo(name.as_ptr(), 0o600) }, 0);
    let open = format!("local f = assert(io.open({}, 'r'))", quoted(&pipe));
    let read = "assert(f:read('a') == 'through the pipe')";

    // No writer yet: the open waits.
    collects_while("open", &format!("{open} {read}"), || {
        let mut writer = std::fs::File::create(&pipe).unwrap();
        writer.write_all(b"through the pipe").unwrap();
    });

    // A writer with nothing written: the read waits.
    let other = pipe.clone();
    let writer = std::thread::spawn(move || std::fs::File::create(other).unwrap());
    collects_while("read", &format!("{open} {read}"), move || {
        let mut writer = writer.join().unwrap();
        writer.write_all(b"through the pipe").unwrap();
    });
    let _ = std::fs::remove_file(&pipe);
}
