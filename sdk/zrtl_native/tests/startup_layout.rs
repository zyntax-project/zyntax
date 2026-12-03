//! Startup placement must preserve initialization priority and normal calls.
#![cfg(target_os = "linux")]

use std::process::Command;

#[test]
fn grouped_startup_preserves_constructor_order() {
    let directory = tempfile::Builder::new()
        .prefix("native startup , ")
        .tempdir()
        .unwrap();
    let first = directory.path().join("first.c");
    let second = directory.path().join("second.c");
    std::fs::write(
        &first,
        r#"
int value;
__attribute__((constructor(101), section(".text.startup.first")))
static void first(void) { value = 1; }
int read_value(void) { return value; }
"#,
    )
    .unwrap();
    std::fs::write(
        &second,
        r#"
#include <stdio.h>
extern int value;
extern int read_value(void);
__attribute__((constructor(102), section(".text.startup.second")))
static void second(void) { value = value * 10 + 2; }
int main(void) { printf("%d\n", read_value()); return value != 12; }
"#,
    )
    .unwrap();
    let layout = zrtl_native::build::startup_link_args("linux", directory.path()).unwrap();
    for (name, args) in [("ordinary", vec![]), ("grouped", layout)] {
        let binary = directory.path().join(name);
        let output = Command::new("cc")
            .args([
                "-O2",
                "-ffunction-sections",
                "-fdata-sections",
                "-fPIE",
                "-pie",
                "-Wl,-z,relro,-z,now,--gc-sections",
            ])
            .args(args)
            .args([&first, &second])
            .arg("-o")
            .arg(&binary)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{name}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let output = Command::new(binary).output().unwrap();
        assert!(output.status.success(), "{name}");
        assert_eq!(output.stdout, b"12\n", "{name}");
    }
}

#[test]
fn a_binary_naming_the_cxx_runtime_links_the_archive() {
    let directory = tempfile::Builder::new()
        .prefix("static cxx ")
        .tempdir()
        .unwrap();
    let Some(search) =
        zrtl_native::build::static_cxx_runtime("cc".as_ref(), directory.path()).unwrap()
    else {
        eprintln!("skipped: no static C++ runtime");
        return;
    };
    let source = directory.path().join("uses.cc");
    std::fs::write(
        &source,
        "#include <string>\nint main() { return std::to_string(7) != \"7\"; }\n",
    )
    .unwrap();
    let object = directory.path().join("uses.o");
    let compiled = Command::new("c++")
        .arg("-c")
        .arg(&source)
        .arg("-o")
        .arg(&object)
        .status()
        .unwrap();
    assert!(compiled.success());
    let binary = directory.path().join("uses");
    // Linked by the C driver, which adds no C++ runtime of its own.
    let linked = Command::new("cc")
        .arg(&object)
        .arg("-L")
        .arg(&search)
        .args(["-lstdc++", "-lm", "-o"])
        .arg(&binary)
        .output()
        .unwrap();
    assert!(
        linked.status.success(),
        "{}",
        String::from_utf8_lossy(&linked.stderr)
    );
    assert!(Command::new(&binary).status().unwrap().success());
    let needed = Command::new("ldd").arg(&binary).output().unwrap();
    assert!(!String::from_utf8_lossy(&needed.stdout).contains("libstdc++"));
}

#[test]
fn a_binary_naming_a_system_library_links_the_archive() {
    let directory = tempfile::Builder::new()
        .prefix("static libs ")
        .tempdir()
        .unwrap();
    let Some(search) = zrtl_native::build::static_system_libraries(
        "cc".as_ref(),
        directory.path(),
        &[("z", "zlibVersion")],
    )
    .unwrap() else {
        eprintln!("skipped: no static zlib");
        return;
    };
    let source = directory.path().join("uses.c");
    std::fs::write(
        &source,
        "const char *zlibVersion(void);\nint main(void) { return zlibVersion()[0] == 0; }\n",
    )
    .unwrap();
    let binary = directory.path().join("uses");
    let linked = Command::new("cc")
        .arg(&source)
        .arg("-L")
        .arg(&search)
        .args(["-lz", "-o"])
        .arg(&binary)
        .output()
        .unwrap();
    assert!(
        linked.status.success(),
        "{}",
        String::from_utf8_lossy(&linked.stderr)
    );
    assert!(Command::new(&binary).status().unwrap().success());
    let needed = Command::new("ldd").arg(&binary).output().unwrap();
    assert!(!String::from_utf8_lossy(&needed.stdout).contains("libz."));
}

#[test]
fn a_library_without_an_archive_is_left_to_the_loader() {
    let directory = tempfile::Builder::new()
        .prefix("static none ")
        .tempdir()
        .unwrap();
    let found = zrtl_native::build::static_system_libraries(
        "cc".as_ref(),
        directory.path(),
        &[("no_such_library_zyntax", "no_such_function")],
    )
    .unwrap();
    assert!(found.is_none());
    assert!(!directory.path().join("static-libs").exists());
}

#[test]
fn packed_relative_relocations_apply_when_offered() {
    let directory = tempfile::Builder::new()
        .prefix("packed relocations ")
        .tempdir()
        .unwrap();
    if !zrtl_native::build::packs_relative_relocations("cc".as_ref(), directory.path()).unwrap() {
        eprintln!("skipped: the linker or the loader has no packed relocations");
        return;
    }
    // A pointer in data is the case that needs a relative relocation.
    let source = directory.path().join("pointer.c");
    std::fs::write(
        &source,
        "int values[3] = {1, 2, 3};\nint *pointers[2] = {&values[1], &values[2]};\nint main(void) { return *pointers[0] + *pointers[1] != 5; }\n",
    )
    .unwrap();
    let binary = directory.path().join("pointer");
    let linked = Command::new("cc")
        .args(["-fPIE", "-pie", "-Wl,-z,pack-relative-relocs"])
        .arg(&source)
        .arg("-o")
        .arg(&binary)
        .output()
        .unwrap();
    assert!(linked.status.success());
    assert!(Command::new(&binary).status().unwrap().success());
}
