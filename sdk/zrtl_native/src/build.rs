//! For build scripts: native executable exports, startup text placement,
//! the C++ runtime and system libraries linked in, packed relocations and
//! deferred static initialisers.
//!
//! An executable exports nothing a library opened later can bind to
//! unless it is told to. These write the list in the form each linker
//! reads and return the arguments naming it, for a build script to
//! pass with `cargo:rustc-link-arg-bins`.

use std::io;
use std::path::Path;

/// The system libraries LLVM's archives name, each with one function its
/// archive defines. Linked in, the loader neither maps nor binds them.
const STATIC_SYSTEM_LIBRARIES: &[(&str, &str)] = &[
    ("ffi", "ffi_prep_cif"),
    ("z", "zlibVersion"),
    ("zstd", "ZSTD_versionNumber"),
];

/// Lay out a Cargo binary build for a short launch. Setting
/// `ZYNTAX_KEEP_LINKER_LAYOUT` retains a custom linker's original layout.
pub fn emit_startup_layout(dir: &Path) -> io::Result<()> {
    println!("cargo:rerun-if-env-changed=ZYNTAX_KEEP_LINKER_LAYOUT");
    if std::env::var_os("ZYNTAX_KEEP_LINKER_LAYOUT").is_some() {
        return Ok(());
    }
    let os = std::env::var("CARGO_CFG_TARGET_OS")
        .map_err(|error| io::Error::new(io::ErrorKind::InvalidInput, error))?;
    for arg in startup_link_args(&os, dir)? {
        println!("cargo:rustc-link-arg-bins={arg}");
    }
    let var = |name| std::env::var(name).unwrap_or_default();
    // The compiler asked for the archives is the host's.
    if os == "linux" && var("CARGO_CFG_TARGET_ENV") == "gnu" && var("TARGET") == var("HOST") {
        println!("cargo:rerun-if-env-changed=CC");
        println!("cargo:rerun-if-env-changed=LIBRARY_PATH");
        let cc = std::env::var_os("CC").unwrap_or_else(|| "cc".into());
        if let Some(search) = static_cxx_runtime(&cc, dir)? {
            println!("cargo:rustc-link-search=native={}", search.display());
        }
        if let Some(search) = static_system_libraries(&cc, dir, STATIC_SYSTEM_LIBRARIES)? {
            println!("cargo:rustc-link-search=native={}", search.display());
        }
        if packs_relative_relocations(&cc, dir)? {
            println!("cargo:rustc-link-arg-bins=-Wl,-z,pack-relative-relocs");
        }
    }
    Ok(())
}

/// The absolute path of the file `name` that the C compiler `cc` finds in
/// its library directories, if it finds one.
fn compiler_file(cc: &std::ffi::OsStr, name: &str) -> Option<std::path::PathBuf> {
    let found = std::process::Command::new(cc)
        .arg(format!("-print-file-name={name}"))
        .output()
        .ok()?;
    // A compiler without the file answers with its bare name.
    let path = std::path::PathBuf::from(String::from_utf8_lossy(&found.stdout).trim());
    (found.status.success() && path.is_absolute() && path.is_file()).then_some(path)
}

/// Write a linker script standing where the shared library `lib<name>.so`
/// is looked for, which names the static archive instead.
fn write_archive_shim(search: &Path, name: &str, archive: &Path) -> io::Result<()> {
    std::fs::create_dir_all(search)?;
    std::fs::write(
        search.join(format!("lib{name}.so")),
        format!("INPUT(\"{}\")\n", archive.display()),
    )
}

/// A library search directory under `dir` in which `-lstdc++` finds the
/// static C++ runtime of the C compiler `cc`, so that a binary naming the
/// library links it in and the loader neither maps it nor relocates it at
/// launch. `None` where the compiler has no static archive.
pub fn static_cxx_runtime(
    cc: &std::ffi::OsStr,
    dir: &Path,
) -> io::Result<Option<std::path::PathBuf>> {
    let Some(archive) = compiler_file(cc, "libstdc++.a") else {
        return Ok(None);
    };
    let search = dir.join("static-cxx");
    write_archive_shim(&search, "stdc++", &archive)?;
    Ok(Some(search))
}

/// A library search directory under `dir` in which `-l<name>` finds the
/// static archive of each of `libraries` that the C compiler `cc` has, so
/// that a binary naming the library links it in. Each entry pairs a name
/// with a function its archive defines. An archive is passed over unless a
/// position-independent executable that calls that function links against
/// it. `None` where no archive qualifies.
pub fn static_system_libraries(
    cc: &std::ffi::OsStr,
    dir: &Path,
    libraries: &[(&str, &str)],
) -> io::Result<Option<std::path::PathBuf>> {
    let search = dir.join("static-libs");
    let mut found = false;
    for (name, function) in libraries {
        let Some(archive) = compiler_file(cc, &format!("lib{name}.a")) else {
            continue;
        };
        let source = dir.join(format!("probe_{name}.c"));
        std::fs::write(
            &source,
            format!(
                "extern void {function}(void);\nint main(void) {{ void (*volatile used)(void) = {function}; return used == 0; }}\n"
            ),
        )?;
        let linked = std::process::Command::new(cc)
            .args(["-fPIE", "-pie"])
            .arg(&source)
            .arg(&archive)
            .arg("-o")
            .arg(dir.join(format!("probe_{name}")))
            .output();
        if linked.is_ok_and(|output| output.status.success()) {
            write_archive_shim(&search, name, &archive)?;
            found = true;
        }
    }
    Ok(found.then_some(search))
}

/// Whether the linker of the C compiler `cc` writes packed relative
/// relocations and the loader of this host applies them. A binary linked
/// so is refused by a loader older than glibc 2.36.
pub fn packs_relative_relocations(cc: &std::ffi::OsStr, dir: &Path) -> io::Result<bool> {
    let source = dir.join("probe_relr.c");
    std::fs::write(
        &source,
        "int value = 5;\nint *pointer = &value;\nint main(void) { return *pointer != 5; }\n",
    )?;
    let binary = dir.join("probe_relr");
    let linked = std::process::Command::new(cc)
        .args(["-fPIE", "-pie", "-Wl,-z,pack-relative-relocs"])
        .arg(&source)
        .arg("-o")
        .arg(&binary)
        .output();
    if !linked.is_ok_and(|output| output.status.success()) {
        return Ok(false);
    }
    Ok(std::process::Command::new(&binary)
        .status()
        .is_ok_and(|status| status.success()))
}

/// Link the package's executables so that the loader runs none of LLVM's
/// static initialisers: the runtime runs them before its first use of
/// LLVM (`zyntax_compiler`'s LLVM tier), and a process that never gets
/// there skips them. On Linux a linker script moves the initialiser
/// pointers of LLVM's archives out of `.init_array` into a section of
/// their own. On macOS, where every static initialiser of such an
/// executable must be LLVM's, the link goes through a small linker built
/// here with the build's `rustc`, which runs `ld` and retypes the
/// output's initialiser offsets as regular data. Setting
/// `ZYNTAX_KEEP_LINKER_LAYOUT` links as usual.
pub fn emit_deferred_initializers(dir: &Path) -> io::Result<()> {
    println!("cargo:rerun-if-env-changed=ZYNTAX_KEEP_LINKER_LAYOUT");
    let os = std::env::var("CARGO_CFG_TARGET_OS")
        .map_err(|error| io::Error::new(io::ErrorKind::InvalidInput, error))?;
    if std::env::var_os("ZYNTAX_KEEP_LINKER_LAYOUT").is_some() {
        return Ok(());
    }
    if os == "linux" {
        // The runtime reads the section back from a 64-bit little-endian
        // image; any other runs LLVM's initialisers at launch as before.
        let little = std::env::var("CARGO_CFG_TARGET_ENDIAN").as_deref() == Ok("little");
        let wide = std::env::var("CARGO_CFG_TARGET_POINTER_WIDTH").as_deref() == Ok("64");
        if little && wide {
            for arg in deferred_initializer_link_args(&os, dir)? {
                println!("cargo:rustc-link-arg-bins={arg}");
            }
        }
        return Ok(());
    }
    if os != "macos" || !cfg!(target_os = "macos") {
        return Ok(());
    }
    let source = dir.join("zyntax_ld.rs");
    std::fs::write(&source, include_str!("defer_initializers_ld.rs"))?;
    let linker = dir.join("zyntax-ld");
    let rustc = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
    let built = std::process::Command::new(rustc)
        .args(["--edition", "2024", "-O", "--crate-name", "zyntax_ld", "-o"])
        .arg(&linker)
        .arg(&source)
        .status()?;
    if !built.success() {
        return Err(io::Error::other("building the deferring linker failed"));
    }
    println!("cargo:rustc-link-arg-bins=--ld-path={}", linker.display());
    Ok(())
}

/// The section a Linux link moves LLVM's initialiser pointers to. The
/// runtime finds them by the symbols at its two ends.
pub const DEFERRED_INITIALIZERS_SECTION: &str = ".zyntax_llvm_init";

/// The linker arguments that move LLVM's initialiser pointers out of
/// `.init_array`, for an ELF target; empty for others. LLVM's objects
/// arrive bundled in llvm-sys's rlib, or in LLVM's own archives when
/// linked unbundled. Placed ahead of `.init_array` in the script, the
/// section claims those pointers first.
pub fn deferred_initializer_link_args(target_os: &str, dir: &Path) -> io::Result<Vec<String>> {
    if target_os != "linux" {
        return Ok(Vec::new());
    }
    let path = dir.join("deferred_initializers.ld");
    let sections = ".init_array .init_array.* .ctors .ctors.*";
    std::fs::write(
        &path,
        format!(
            "SECTIONS {{\n  {DEFERRED_INITIALIZERS_SECTION} : {{\n    __zyntax_llvm_init_start = .;\n    KEEP(*libllvm_sys-*.rlib:*({sections}))\n    KEEP(*libLLVM*.a:*({sections}))\n    __zyntax_llvm_init_end = .;\n  }}\n}}\nINSERT BEFORE .init_array;\n"
        ),
    )?;
    Ok(vec![
        "-Xlinker".into(),
        format!("--script={}", path.display()),
    ])
}

/// Group ELF startup text without changing constructor-array order or the
/// loader ABI. On macOS, link with chained fixups, which dyld applies to
/// a data page when it is first touched rather than to every page at
/// launch. Other targets retain their native linker's layout.
pub fn startup_link_args(target_os: &str, dir: &Path) -> io::Result<Vec<String>> {
    if target_os == "macos" {
        return Ok(vec!["-Wl,-fixup_chains".into()]);
    }
    if target_os != "linux" {
        return Ok(Vec::new());
    }
    let path = dir.join("native_startup.ld");
    std::fs::write(
        &path,
        "SECTIONS {\n  .text.startup : { *(.text.startup .text.startup.*) }\n}\nINSERT BEFORE .text;\n",
    )?;
    Ok(vec![
        "-Xlinker".into(),
        format!("--script={}", path.display()),
    ])
}

/// Write `names` as an export list under `dir` for a target of
/// `target_os` and `target_env` (`CARGO_CFG_TARGET_OS` and
/// `CARGO_CFG_TARGET_ENV`), and return the linker arguments that apply
/// it: an exported-symbols list on Apple targets, which keeps `main`
/// exported beside the names; a dynamic list on ELF targets; a module
/// definition on Windows. Empty for a target with no such form.
pub fn export_link_args(
    target_os: &str,
    target_env: &str,
    names: &[String],
    dir: &Path,
) -> io::Result<Vec<String>> {
    match target_os {
        "macos" | "ios" | "tvos" | "watchos" | "visionos" => {
            let path = dir.join("exported_symbols.txt");
            let mut text = String::from("_main\n");
            for name in names {
                text.push('_');
                text.push_str(name);
                text.push('\n');
            }
            std::fs::write(&path, text)?;
            Ok(vec![format!(
                "-Wl,-exported_symbols_list,{}",
                path.display()
            )])
        }
        "windows" => {
            let path = dir.join("exports.def");
            let mut text = String::from("EXPORTS\n");
            for name in names {
                text.push_str("    ");
                text.push_str(name);
                text.push('\n');
            }
            std::fs::write(&path, text)?;
            if target_env == "msvc" {
                Ok(vec![format!("/DEF:{}", path.display())])
            } else {
                Ok(vec![path.display().to_string()])
            }
        }
        "linux" | "android" | "freebsd" | "netbsd" | "openbsd" | "dragonfly" | "illumos"
        | "solaris" => {
            let path = dir.join("exports.dynlist");
            let mut text = String::from("{\n");
            for name in names {
                text.push_str("  ");
                text.push_str(name);
                text.push_str(";\n");
            }
            text.push_str("};\n");
            std::fs::write(&path, text)?;
            Ok(vec![format!("-Wl,--dynamic-list={}", path.display())])
        }
        _ => Ok(Vec::new()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(name: &str) -> std::path::PathBuf {
        let dir =
            std::env::temp_dir().join(format!("zrtl_native_exports_{name}_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn startup_layout_leaves_other_targets_untouched() {
        let dir = scratch("startup_other_targets");
        for os in ["windows", "unknown", "freebsd", "android"] {
            assert!(startup_link_args(os, &dir).unwrap().is_empty());
        }
        assert!(!dir.join("native_startup.ld").exists());
    }

    #[test]
    fn linux_moves_llvm_initializers_into_their_own_section() {
        let dir = scratch("deferred_linux");
        let args = deferred_initializer_link_args("linux", &dir).unwrap();
        assert_eq!(args.len(), 2);
        let script = std::fs::read_to_string(dir.join("deferred_initializers.ld")).unwrap();
        assert!(script.contains(DEFERRED_INITIALIZERS_SECTION));
        assert!(script.contains("INSERT BEFORE .init_array"));
        for os in ["macos", "windows", "freebsd"] {
            assert!(deferred_initializer_link_args(os, &dir).unwrap().is_empty());
        }
    }

    /// Run `command`, which must succeed, and return what it printed.
    #[cfg(target_os = "linux")]
    fn succeed(command: &mut std::process::Command) -> String {
        let output = command.output().unwrap();
        assert!(
            output.status.success(),
            "{command:?}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        String::from_utf8(output.stdout).unwrap()
    }

    /// Link `main`, C text, with `llvm`, C text in an archive named as
    /// LLVM's is, under `args`, and return what the program prints.
    #[cfg(target_os = "linux")]
    fn run_beside_llvm(dir: &Path, args: &[String], llvm: &str, main: &str) -> String {
        use std::process::Command;
        for (name, text) in [("llvm", llvm), ("main", main)] {
            let source = dir.join(format!("{name}.c"));
            std::fs::write(&source, text).unwrap();
            succeed(
                Command::new("cc")
                    .args(["-c", "-fPIE"])
                    .arg(&source)
                    .arg("-o")
                    .arg(dir.join(format!("{name}.o"))),
            );
        }
        let archive = dir.join("libllvm_sys-test.rlib");
        let _ = std::fs::remove_file(&archive);
        succeed(
            Command::new("ar")
                .arg("rcs")
                .arg(&archive)
                .arg(dir.join("llvm.o")),
        );
        let binary = dir.join("program");
        succeed(
            Command::new("cc")
                .arg("-pie")
                .args(args)
                .arg(dir.join("main.o"))
                .arg(&archive)
                .arg("-o")
                .arg(&binary),
        );
        succeed(&mut Command::new(&binary))
    }

    /// The initialiser of an archive named as LLVM's waits between the
    /// two symbols; without the script, the symbols are null and it ran.
    #[cfg(target_os = "linux")]
    #[test]
    fn linux_names_the_initializers_it_leaves() {
        let dir = scratch("named_initializers");
        let args = deferred_initializer_link_args("linux", &dir).unwrap();
        let llvm = "int ran;\n\
                    __attribute__((constructor)) static void start(void) { ran++; }\n";
        let main = "#include <stdio.h>\n\
                    typedef void (*init)(void);\n\
                    __attribute__((weak, visibility(\"hidden\")))\n\
                    extern init __zyntax_llvm_init_start[], __zyntax_llvm_init_end[];\n\
                    extern int ran;\n\
                    int main(void) {\n\
                      int before = ran;\n\
                      init *volatile at = __zyntax_llvm_init_start;\n\
                      init *volatile end = __zyntax_llvm_init_end;\n\
                      while (at != end) (*at++)();\n\
                      printf(\"%d %d\", before, ran);\n\
                      return 0;\n\
                    }\n";
        assert_eq!(run_beside_llvm(&dir, &args, llvm, main), "0 1");
        assert_eq!(run_beside_llvm(&dir, &[], llvm, main), "1 1");
    }

    #[test]
    fn macos_links_with_chained_fixups() {
        let dir = scratch("startup_macos");
        assert_eq!(
            startup_link_args("macos", &dir).unwrap(),
            vec!["-Wl,-fixup_chains".to_string()]
        );
        assert!(!dir.join("native_startup.ld").exists());
    }

    #[test]
    fn apple_lists_main_and_each_name_with_an_underscore() {
        let dir = scratch("apple");
        let args =
            export_link_args("macos", "", &["f".to_string(), "g".to_string()], &dir).unwrap();
        assert_eq!(args.len(), 1);
        assert!(args[0].starts_with("-Wl,-exported_symbols_list,"));
        let text = std::fs::read_to_string(dir.join("exported_symbols.txt")).unwrap();
        assert_eq!(text, "_main\n_f\n_g\n");
    }

    #[test]
    fn elf_writes_a_dynamic_list() {
        let dir = scratch("elf");
        let args = export_link_args("linux", "gnu", &["f".to_string()], &dir).unwrap();
        assert!(args[0].starts_with("-Wl,--dynamic-list="));
        let text = std::fs::read_to_string(dir.join("exports.dynlist")).unwrap();
        assert_eq!(text, "{\n  f;\n};\n");
    }

    #[test]
    fn windows_writes_a_module_definition() {
        let dir = scratch("windows");
        let args = export_link_args("windows", "msvc", &["f".to_string()], &dir).unwrap();
        assert!(args[0].starts_with("/DEF:"));
        let text = std::fs::read_to_string(dir.join("exports.def")).unwrap();
        assert_eq!(text, "EXPORTS\n    f\n");
    }
}
