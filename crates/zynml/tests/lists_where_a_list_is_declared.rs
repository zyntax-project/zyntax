//! A list literal is laid out as the place that declares it says, and the
//! list in it stays whole: a field, a result, an optional.

use zynml::{ZynML, ZynMLConfig, ZynMLRuntimeProfile};

fn returns(src: &str, expected: i64) {
    for profile in [
        ZynMLRuntimeProfile::Classic,
        ZynMLRuntimeProfile::TieredDevelopment,
    ] {
        let mut z = ZynML::with_config(ZynMLConfig {
            runtime_profile: profile,
            ..ZynMLConfig::default()
        })
        .expect("runtime");
        z.load_source(src).expect("should compile");
        let got: i64 = z.call_with_result("main").expect("should run");
        assert_eq!(got, expected, "{src}");
    }
}

#[test]
fn a_field_holds_its_list() {
    let source = r#"
struct Row { items: List<i64> }
def first(xs: List<i64>): i64 { return xs[0] }
def main(): i64 {
    let row = Row { items: [1, 2, 3] }
    return first(row.items) * 100 + row.items[1] * 10 + row.items[2]
}
"#;
    returns(source, 123);
}

#[test]
fn a_function_returns_its_list() {
    let source = r#"
def make(): List<i64> { return [7, 8, 9] }
def main(): i64 {
    let xs = make()
    return xs[0] * 100 + xs[1] * 10 + xs[2]
}
"#;
    returns(source, 789);
}

#[test]
fn an_optional_holds_a_named_list() {
    let source = r#"
def main(): i64 {
    let ys: List<i64> = [10, 20, 30]
    let xs: Null<List<i64>> = Some(ys)
    match xs {
        case Some(v) { return v[0] + v[2] }
        case None() { return -1 }
    }
}
"#;
    returns(source, 40);
}

#[test]
fn a_new_list_outlives_the_function_that_made_it() {
    let source = r#"
import prelude
struct P { x: i64, y: i64 }
def main(): i64 {
    mut a: List<i64> = List::new()
    a.push(5)
    a.push(6)
    mut b: List<P> = List::new()
    b.push(P { x: 1, y: 2 })
    b.push(P { x: 3, y: 4 })
    return a[0] * 100 + a[1] * 10 + b[1].y
}
"#;
    returns(source, 564);
}
