//! A function that cannot be built fails the build of a program that gets
//! to it, with the reason it could not be built.

use std::path::Path;
use zynml::{ZynML, ZynMLConfig, ZynMLRuntimeProfile};

fn load(src: &str, profile: ZynMLRuntimeProfile) -> Result<Vec<String>, String> {
    let plugins = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../plugins/target/zrtl");
    let mut z = ZynML::with_config(ZynMLConfig {
        plugins_dir: plugins.to_string_lossy().to_string(),
        runtime_profile: profile,
        ..ZynMLConfig::default()
    })
    .map_err(|e| format!("{e:?}"))?;
    z.load_source(&format!("import prelude\n{src}"))
        .map_err(|e| format!("{e:?}"))
}

fn refused(src: &str) -> String {
    let classic = load(src, ZynMLRuntimeProfile::Classic).expect_err("the classic runtime");
    load(src, ZynMLRuntimeProfile::TieredDevelopment).expect_err("the tiered runtime");
    classic
}

#[test]
fn an_entry_point_that_cannot_be_built_is_an_error() {
    let err = refused("def main(): i64 {\n    yield 1\n    return 0\n}\n");
    assert!(err.contains("'main' cannot be built"), "{err}");
}

#[test]
fn the_error_is_the_one_of_the_function_that_is_missing() {
    for order in [["broken", "main"], ["main", "broken"]] {
        let mut src = String::new();
        for name in order {
            src.push_str(match name {
                "main" => "def main(): i64 { return middle() }\n",
                _ => "def broken(): i64 {\n    yield 1\n    return 0\n}\n",
            });
        }
        src.push_str("def middle(): i64 { return broken() }\n");
        let err = refused(&src);
        assert!(err.contains("'broken' cannot be built"), "{err}");
    }
}

#[test]
fn a_function_nothing_gets_to_does_not_stop_the_program() {
    let functions = load(
        "def broken(): i64 {\n    yield 1\n    return 0\n}\ndef main(): i64 { return 0 }\n",
        ZynMLRuntimeProfile::Classic,
    )
    .expect("main is complete");
    assert!(functions.iter().any(|f| f == "main"), "{functions:?}");
}
