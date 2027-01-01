//! A value that cannot go where the program puts it, and a name that means
//! nothing, fail the build with where they are, in a program that imports
//! modules as in one that does not.

use std::path::Path;
use zynml::{ZynML, ZynMLConfig, ZynMLRuntimeProfile};

fn load_in(src: &str, profile: ZynMLRuntimeProfile) -> Result<Vec<String>, String> {
    let plugins = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../plugins/target/zrtl");
    let mut z = ZynML::with_config(ZynMLConfig {
        plugins_dir: plugins.to_string_lossy().to_string(),
        runtime_profile: profile,
        ..ZynMLConfig::default()
    })
    .map_err(|e| format!("{e:?}"))?;
    z.load_source(src).map_err(|e| format!("{e:?}"))
}

/// The error of a program that every runtime refuses.
fn refused(src: &str) -> String {
    let src = format!("import prelude\n{src}\n");
    load_in(&src, ZynMLRuntimeProfile::TieredDevelopment).expect_err("the tiered runtime");
    load_in(&src, ZynMLRuntimeProfile::Classic).expect_err("the classic runtime")
}

fn says(src: &str, parts: &[&str]) {
    let err = refused(src);
    for part in parts {
        assert!(err.contains(part), "expected {part:?} in {err}");
    }
}

#[test]
fn a_binding_of_another_type() {
    says(
        "def main() {\n    let name: String = 5\n    println(name)\n}",
        &[":3:", "'name' is String", "i64"],
    );
}

#[test]
fn an_argument_of_another_type() {
    says(
        "def twice(x: i64): i64 { return x * 2 }\ndef main() { println(twice(\"a\")) }",
        &["'x' of 'twice'", "i64", "String"],
    );
    says(
        "struct P { x: i64 }\ndef f(p: P): i64 { return p.x }\ndef main() { println(f(3)) }",
        &["'p' of 'f' is P"],
    );
}

#[test]
fn a_result_of_another_type() {
    says(
        "def f(): i64 { return \"abc\" }\ndef main() { println(f()) }",
        &["the function returns", "String"],
    );
}

#[test]
fn one_struct_for_another() {
    says(
        "struct P { x: i64 }\nstruct Q { x: i64 }\ndef f(p: P): i64 { return p.x }\ndef main() { println(f(Q { x: 1 })) }",
        &["'p' of 'f' is P", "type Q"],
    );
}

#[test]
fn a_method_argument_of_another_type() {
    says(
        r#"struct P { x: i64 }
impl P { def plus(self, n: i64): i64 { return self.x + n } }
def main() {
    let p = P { x: 1 }
    println(p.plus("n"))
}"#,
        &["'n' of 'plus'", "String"],
    );
}

#[test]
fn a_name_that_means_nothing() {
    says(
        "def main() {\n    for i in 0..3 {\n        println(i + nope)\n    }\n}",
        &[":4:", "'nope' is not defined"],
    );
}

#[test]
fn a_literal_with_the_wrong_fields() {
    says(
        "struct P { x: i64, y: i64 }\ndef main() { let p = P { x: 1 } }",
        &["'P'", "'y'"],
    );
    says(
        "struct P { x: i64 }\ndef main() { let p = P { x: 1, z: 2 } }",
        &["'P' has no field 'z'"],
    );
}

#[test]
fn an_operator_a_struct_does_not_have() {
    says(
        "struct P { x: i64 }\ndef main() {\n    let a = P { x: 1 }\n    let b = a + a\n}",
        &["'+' is not defined for P"],
    );
}

#[test]
fn what_the_language_converts_is_accepted() {
    let src = r#"
import prelude
struct P { x: f64, y: i32 }
impl Add<P> for P {
    type Output = P
    def add(self, other: P): P { return P { x: self.x + other.x, y: self.y + other.y } }
}
def half(x: f64): f64 { return x * 0.5 }
def main(): i64 {
    let whole: i64 = 7
    let none: ?i64 = null
    let p = P { x: 1, y: 2 } + P { x: 2.5, y: whole }
    let mut names: List<String> = ["a", "b"]
    println(names[1])
    println(half(whole) + p.x)
    return whole
}
"#;
    load_in(src, ZynMLRuntimeProfile::Classic).expect("the classic runtime");
    load_in(src, ZynMLRuntimeProfile::TieredDevelopment).expect("the tiered runtime");
}

#[test]
fn a_condition_that_is_no_truth_value() {
    says(
        "def main() {\n    let n: i64 = 3\n    if n { println(n) }\n}",
        &[":4:", "i64"],
    );
}

#[test]
fn a_path_that_returns_nothing() {
    says(
        "def f(a: i64): i64 {\n    if a > 0 { return 1 }\n}\ndef main() { println(f(1)) }",
        &["'f'"],
    );
}

#[test]
fn a_list_of_two_kinds() {
    says(
        "def main() {\n    let xs = [1, \"a\"]\n    println(xs[0])\n}",
        &["String"],
    );
}

#[test]
fn structs_without_eq_are_not_compared() {
    says(
        "struct P { x: i64 }\ndef main() {\n    let p = P { x: 1 }\n    println(p == p)\n}",
        &["'==' is not defined for P"],
    );
}
