//! A module a program imports is the file of that name beside it.

use std::path::Path;
use zynml::{ZynML, ZynMLConfig, ZynMLRuntimeProfile};

fn load(files: &[(&str, &str)], profile: ZynMLRuntimeProfile) -> Result<ZynML, String> {
    let dir = tempfile::tempdir().expect("a directory");
    for (name, source) in files {
        std::fs::write(dir.path().join(name), source).expect("write a module");
    }
    let plugins = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../plugins/target/zrtl");
    let cfg = ZynMLConfig {
        plugins_dir: plugins.to_string_lossy().to_string(),
        runtime_profile: profile,
        ..ZynMLConfig::default()
    };
    let mut z = ZynML::with_config(cfg).map_err(|e| format!("{e:?}"))?;
    z.load_file(&dir.path().join("program.zynml"))
        .map_err(|e| format!("{e:?}"))?;
    Ok(z)
}

fn run(files: &[(&str, &str)]) -> i64 {
    let answers = [
        ZynMLRuntimeProfile::Classic,
        ZynMLRuntimeProfile::TieredDevelopment,
    ]
    .map(|profile| {
        load(files, profile)
            .expect("should compile")
            .call_with_result::<i64>("main")
            .expect("should run")
    });
    assert_eq!(answers[0], answers[1], "the runtimes agree");
    answers[0]
}

const PROGRAM: &str = r#"
import prelude
import shapes

def main(): i64 { return triple(4) }
"#;

#[test]
fn a_function_of_a_module_beside_the_file_is_called() {
    assert_eq!(
        run(&[
            ("program.zynml", PROGRAM),
            ("shapes.zynml", "def triple(x: i64): i64 { return x * 3 }\n"),
        ]),
        12
    );
}

#[test]
fn a_module_imports_another_beside_it() {
    assert_eq!(
        run(&[
            ("program.zynml", PROGRAM),
            (
                "shapes.zynml",
                "import sums\n\ndef triple(x: i64): i64 { return add(x, add(x, x)) }\n"
            ),
            (
                "sums.zynml",
                "def add(a: i64, b: i64): i64 { return a + b }\n"
            ),
        ]),
        12
    );
}

#[test]
fn a_module_that_is_not_there_is_an_error() {
    let err = load(&[("program.zynml", PROGRAM)], ZynMLRuntimeProfile::Classic)
        .err()
        .expect("the module does not exist");
    assert!(err.contains("shapes"), "the error names the module: {err}");
}

#[test]
fn a_module_that_does_not_parse_is_an_error() {
    let err = load(
        &[
            ("program.zynml", PROGRAM),
            ("shapes.zynml", "def triple(x: i64: i64 { return\n"),
        ],
        ZynMLRuntimeProfile::Classic,
    )
    .err()
    .expect("the module does not parse");
    assert!(err.contains("shapes"), "the error names the module: {err}");
}
