//! A program means the same in the classic and the tiered runtime.

use std::path::Path;
use zynml::{ZynML, ZynMLConfig, ZynMLRuntimeProfile};

fn run_under(profile: ZynMLRuntimeProfile, src: &str) -> Result<i64, String> {
    let plugins = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../plugins/target/zrtl");
    let mut z = ZynML::with_config(ZynMLConfig {
        plugins_dir: plugins.to_string_lossy().to_string(),
        runtime_profile: profile,
        ..ZynMLConfig::default()
    })
    .map_err(|e| format!("{e:?}"))?;
    z.load_source(&format!("import prelude\n{src}"))
        .map_err(|e| format!("{e:?}"))?;
    z.call_with_result::<i64>("main")
        .map_err(|e| format!("{e:?}"))
}

fn both(src: &str) -> i64 {
    let classic = run_under(ZynMLRuntimeProfile::Classic, src).expect("classic");
    let tiered = run_under(ZynMLRuntimeProfile::TieredDevelopment, src).expect("tiered");
    assert_eq!(classic, tiered, "the runtimes disagree on {src}");
    classic
}

#[test]
fn a_struct_named_before_its_declaration() {
    assert_eq!(
        both(
            r#"
def total(p: Point): i64 { return p.x * 10 + p.y }

struct Point:
    x: i64
    y: i64

def main(): i64 {
    let p = Point { x: 4, y: 2 }
    return total(p)
}
"#
        ),
        42
    );
}

#[test]
fn the_variants_of_a_declared_enum() {
    assert_eq!(
        both(
            r#"
enum Color { Red, Green, Blue }

def main(): i64 {
    let c = Color::Blue
    match c {
        case Red() { return 1 }
        case Green() { return 2 }
        case Blue() { return 3 }
    }
    return 0
}
"#
        ),
        3
    );
}

#[test]
fn a_method_of_a_declared_struct() {
    assert_eq!(
        both(
            r#"
struct Counter:
    n: i64

impl Counter {
    def after(self, by: i64): i64 { return self.n + by }
}

def main(): i64 {
    let c = Counter { n: 40 }
    return c.after(2)
}
"#
        ),
        42
    );
}
