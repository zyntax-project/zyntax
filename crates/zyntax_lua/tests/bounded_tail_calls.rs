//! A tail call nothing recursive lies behind is left as it is: its
//! function keeps no count of its depth and has no code to put the call
//! off. One that may run any number of times has both.

use std::path::Path;
use std::process::Command;

#[test]
fn a_tail_call_with_a_bound_on_its_depth_costs_nothing() {
    let dumps = std::env::temp_dir().join(format!("zylua_bounded_tails_{}", std::process::id()));
    std::fs::create_dir_all(&dumps).expect("a directory for the dumps");
    let source =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/bounded_tail_calls.lua");
    let output = Command::new(env!("CARGO_BIN_EXE_zylua"))
        .arg(source)
        .env("ZYNTAX_DUMP_HIR", "all")
        .env("ZYNTAX_DUMP_HIR_DIR", &dumps)
        .output()
        .expect("zylua starts");
    let module = std::fs::read_dir(&dumps)
        .expect("the dumps")
        .filter_map(Result::ok)
        .find(|e| e.file_name().to_string_lossy().starts_with("000-pre-opt"))
        .map(|e| std::fs::read_to_string(e.path()).expect("a dump reads"))
        .expect("a dump of the module");
    let lowered = |name: &str| {
        module
            .split("\nfunction ")
            .find(|f| f.starts_with(&format!("@lua${name}$")))
            .unwrap_or_else(|| panic!("no {name} in {module}"))
            .to_string()
    };
    let (bounded, looping) = (lowered("bounded"), lowered("looping"));
    let _ = std::fs::remove_dir_all(&dumps);

    assert_eq!(String::from_utf8_lossy(&output.stdout), "2\tend\n");
    for name in ["zl_stack_overflow", "zl_tail_later"] {
        assert!(!bounded.contains(name), "{bounded}");
        assert!(looping.contains(name), "{looping}");
    }
}
