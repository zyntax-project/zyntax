use std::env;
use std::error::Error;
use std::fs;
use std::path::PathBuf;

use zyntax_embed::{LanguageGrammar, SnapshotBuilder};

/// Link flags for the binary: on macOS the executable exports no
/// symbol but `main` and loads no dylib nothing binds to. The JIT
/// resolves the runtime's symbols from the tables it is handed, never
/// through the executable's exports, and every symbol dyld need not
/// coalesce or bind is time before `main`. Linux exports nothing from
/// an executable by default and drops unused dylibs on its own. With the
/// LLVM backend linked in, LLVM's static initialisers run before its
/// first use, not at launch.
///
/// On Windows the main thread gets the stack other systems give it and
/// more, set here because a program that opens a window has to run on it.
fn emit_link_flags(out: &std::path::Path) -> Result<(), BuildError> {
    let os = env::var("CARGO_CFG_TARGET_OS")?;
    if cfg!(feature = "llvm-backend") {
        zrtl_native::build::emit_startup_layout(out)?;
        zrtl_native::build::emit_deferred_initializers(out)?;
    }
    if os == "windows" {
        let flag = match env::var("CARGO_CFG_TARGET_ENV")?.as_str() {
            "msvc" => "/STACK:",
            _ => "-Wl,--stack,",
        };
        println!("cargo:rustc-link-arg-bins={flag}{MAIN_STACK_BYTES}");
    }
    if os != "macos" {
        return Ok(());
    }
    let exports = out.join("exported_symbols.txt");
    fs::write(&exports, "_main\n")?;
    println!(
        "cargo:rustc-link-arg-bins=-Wl,-exported_symbols_list,{}",
        exports.display()
    );
    println!("cargo:rustc-link-arg-bins=-Wl,-dead_strip_dylibs");
    Ok(())
}

/// The stack of the main thread on Windows, deep enough to compile on.
const MAIN_STACK_BYTES: usize = 64 << 20;

/// The stack the build runs on. Parsing the grammar and the library
/// recurses as deep as they nest, and a Windows main thread has 1 MB.
const STACK_BYTES: usize = 256 << 20;

type BuildError = Box<dyn Error + Send + Sync>;

fn main() -> Result<(), BuildError> {
    std::thread::Builder::new()
        .stack_size(STACK_BYTES)
        .spawn(build)?
        .join()
        .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
}

fn build() -> Result<(), BuildError> {
    zyntax_embed::track_snapshot_build_inputs();
    let manifest = PathBuf::from(env::var("CARGO_MANIFEST_DIR")?);
    let out = PathBuf::from(env::var("OUT_DIR")?);
    emit_link_flags(&out)?;
    let grammar_path = manifest.join("ml.zyn");

    println!("cargo:rerun-if-changed={}", grammar_path.display());
    let modules = ["prelude", "tensor", "simd"];
    for module in modules {
        println!(
            "cargo:rerun-if-changed={}",
            manifest.join(format!("stdlib/{module}.zynml")).display()
        );
    }

    let grammar_source = fs::read_to_string(&grammar_path)?;
    let grammar = LanguageGrammar::compile_zyn(&grammar_source)?;
    let parser = grammar
        .direct_parser()
        .ok_or("compiled ZynML grammar did not contain GrammarIR")?;

    // The order these are added is the order their type ids are
    // reserved when the snapshot installs.
    let mut snapshot = SnapshotBuilder::new("zynml").grammar(grammar.to_compiled_bytes()?);
    for module in modules {
        let source = fs::read_to_string(manifest.join(format!("stdlib/{module}.zynml")))?;
        let program = parser.parse_with_filename(&source, module)?;
        snapshot = snapshot.module_with_source(module, program, source)?;
    }
    snapshot.build_in(&out)?;
    Ok(())
}
