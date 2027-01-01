//! A variant goes where its type is declared: into a method, out of a
//! lambda, and through a generic function by way of its payload.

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
fn a_method_takes_an_optional() {
    returns(
        r#"
struct Bag { n: i64 }
impl Bag { def plus(self, more: ?i64): i64 { return self.n + (more ?? 1) } }
def main(): i64 {
    let b = Bag { n: 40 }
    return b.plus(Some(2)) * 100 + b.plus(None)
}
"#,
        4241,
    );
}

#[test]
fn a_lambda_returns_an_optional() {
    returns(
        r#"
def main(): i64 {
    let half: (i64) => ?i64 = def(n): Some(n / 2)
    return half(8) ?? 100
}
"#,
        4,
    );
}

#[test]
fn a_payload_settles_the_copy_of_a_generic_function() {
    returns(
        r#"
enum Shape { Circle(f64), Side(i64), Empty }
def id<T>(x: T): T { return x }
def size(s: Shape): i64 {
    match s {
        case Circle(r) { return (id(r) * 2.0) as i64 }
        case Side(n) { return id(n) + 1 }
        case Empty { return 0 }
    }
}
def main(): i64 {
    return size(Shape::Circle(2.5)) * 100 + size(Shape::Side(6)) * 10 + size(Shape::Empty)
}
"#,
        570,
    );
}
