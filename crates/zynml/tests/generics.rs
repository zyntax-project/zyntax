//! Generic functions, types and methods, run with the arguments the
//! program leaves to be worked out.
//!
//! Every program is run by both runtimes: a copy that one of them did not
//! build, or built for other types, shows as a different answer.

use std::path::Path;
use zynml::{ZynML, ZynMLConfig, ZynMLRuntimeProfile};

fn run_in<T: zynml::FromZyntax + 'static>(
    src: &str,
    profile: ZynMLRuntimeProfile,
) -> Result<T, String> {
    let plugins = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../plugins/target/zrtl");
    let cfg = ZynMLConfig {
        plugins_dir: plugins.to_string_lossy().to_string(),
        runtime_profile: profile,
        ..ZynMLConfig::default()
    };
    let mut z = ZynML::with_config(cfg).map_err(|e| format!("{e:?}"))?;
    z.load_source(&format!("import prelude\n{src}"))
        .map_err(|e| format!("{e:?}"))?;
    z.call_with_result::<T>("main")
        .map_err(|e| format!("{e:?}"))
}

fn run<T: zynml::FromZyntax + 'static + PartialEq + std::fmt::Debug>(src: &str) -> T {
    let classic = run_in::<T>(src, ZynMLRuntimeProfile::Classic).expect("the classic runtime");
    let tiered =
        run_in::<T>(src, ZynMLRuntimeProfile::TieredDevelopment).expect("the tiered runtime");
    assert_eq!(classic, tiered, "the runtimes disagree");
    classic
}

fn refusal(src: &str) -> String {
    run_in::<i64>(src, ZynMLRuntimeProfile::Classic).expect_err("should be refused")
}

#[test]
fn a_function_is_built_for_each_type_it_is_given() {
    let got: f64 = run(r#"
def id<T>(x: T): T { x }
def larger<T>(a: T, b: T): T {
    if a > b { return a }
    return b
}
def main(): f64 {
    let whole = id(7)
    return larger(-2.5, -1.5) + larger(whole, 3) as f64
}
"#);
    assert_eq!(got, 5.5);
}

#[test]
fn a_literal_takes_the_type_the_other_argument_has() {
    let got: f64 = run(r#"
def larger<T>(a: T, b: T): T {
    if a > b { return a }
    return b
}
def main(): f64 {
    let x: f64 = 1.5
    return larger(x, 2) + larger(3, 0.5)
}
"#);
    assert_eq!(got, 5.0);
}

#[test]
fn a_variable_of_an_integer_fits_the_width_that_is_declared() {
    let got: i64 = run(r#"
struct Bx<T> { v: T }
def main(): i64 {
    let x: i32 = 5
    let y = 6
    let narrow: Bx<i32> = Bx { v: x }
    let wide: Bx<i64> = Bx { v: y + 1 }
    return narrow.v as i64 * 10 + wide.v
}
"#);
    assert_eq!(got, 57);
}

#[test]
fn arithmetic_of_a_whole_number_and_a_fraction_is_a_fraction() {
    let id = "def id<T>(x: T): T { x }\n";
    let stated = "def main(): f64 {\n    let k: i64 = 3\n    return id(k * 0.5)\n}\n";
    assert_eq!(run::<f64>(&format!("{id}{stated}")), 1.5);
    let open = "def main(): f64 {\n    let k = 3\n    return id(k * 0.25)\n}\n";
    assert_eq!(run::<f64>(&format!("{id}{open}")), 0.75);
}

#[test]
fn a_struct_goes_through_a_generic_function_whole() {
    let got: i64 = run(r#"
struct P { x: i64, y: i64, z: i64 }
def id<T>(x: T): T { x }
def main(): i64 {
    let p = id(P { x: 1, y: 2, z: 3 })
    return p.x * 100 + p.y * 10 + p.z
}
"#);
    assert_eq!(got, 123);
}

#[test]
fn a_generic_struct_has_the_layout_of_its_arguments() {
    let got: f64 = run(r#"
struct P { x: i64, y: i64, z: i64 }
struct Bx<T> { v: T, n: i64 }
impl<T> Bx<T> {
    def get(self): T { return self.v }
}
def main(): f64 {
    let big: Bx<P> = Bx { v: P { x: 1, y: 2, z: 3 }, n: 4 }
    let small = Bx { v: 2.5, n: 6 }
    return (big.v.z * 10 + big.n) as f64 + small.get() + small.n as f64
}
"#);
    assert_eq!(got, 42.5);
}

#[test]
fn a_function_returns_a_type_made_of_its_parameters() {
    let got: f64 = run(r#"
struct Pr<A, B> { a: A, b: B }
def mk<A, B>(a: A, b: B): Pr<A, B> { return Pr { a: a, b: b } }
def flip<A, B>(p: Pr<A, B>): Pr<B, A> { return mk(p.b, p.a) }
def main(): f64 {
    let p = flip(mk(3, 2.5))
    return p.a * 10.0 + p.b as f64
}
"#);
    assert_eq!(got, 28.0);
}

#[test]
fn a_types_own_function_makes_a_copy_of_the_type() {
    let got: i64 = run(r#"
struct Bx<T> { v: T }
impl<T> Bx<T> {
    def make(v: T): Bx<T> { return Bx { v: v } }
    def with<U>(self, u: U): Bx<U> { return Bx { v: u } }
    def get(self): T { return self.v }
}
def main(): i64 {
    let a = Bx::make(4)
    let b = a.with(true)
    if b.get() { return a.get() }
    return 0
}
"#);
    assert_eq!(got, 4);
}

#[test]
fn a_block_for_one_argument_applies_to_that_one_alone() {
    let src = r#"
trait Scale { def twice(self): i64 }
struct Bx<T> { v: T }
impl Scale for Bx<i64> { def twice(self): i64 { return self.v * 2 } }
def main(): i64 {
    let a = Bx { v: 20 }
    let b = Bx { v: 2.5 }
    return a.twice() + (b.v * 1.0) as i64
}
"#;
    assert_eq!(run::<i64>(src), 42);
}

#[test]
fn a_constant_parameter_is_a_value_in_the_methods() {
    let got: i64 = run(r#"
struct Bf<const N: i64> { a: i64 }
impl<const N: i64> Bf<N> { def n(self): i64 { return N + self.a } }
def main(): i64 {
    let b: Bf<4> = Bf { a: 1 }
    let c: Bf<8> = Bf { a: 2 }
    return b.n() * 100 + c.n()
}
"#);
    assert_eq!(got, 510);
}

#[test]
fn a_function_argument_says_what_the_result_is() {
    let got: f64 = run(r#"
def apply<T, U>(x: T, f: (T) => U): U { return f(x) }
def half(x: i64): f64 { return x as f64 * 0.5 }
def main(): f64 { return apply(5, half) + apply(1.5, def(x): x * 2.0) }
"#);
    assert_eq!(got, 5.5);
}

const SHAPES: &str = r#"
trait Shape { def area(self): f64 }
struct Sq { s: f64 }
struct Ci { r: f64 }
impl Shape for Sq { def area(self): f64 { return self.s * self.s } }
impl Shape for Ci { def area(self): f64 { return 3.0 * self.r * self.r } }
"#;

#[test]
fn a_bounded_parameter_calls_the_method_of_its_type() {
    let got: f64 = run(&format!(
        "{SHAPES}
def area_of<T: Shape>(x: T): f64 {{ return x.area() }}
def main(): f64 {{ return area_of(Sq {{ s: 2.0 }}) * 10.0 + area_of(Ci {{ r: 1.0 }}) }}
"
    ));
    assert_eq!(got, 43.0);
}

#[test]
fn a_parameter_typed_by_a_trait_calls_the_method_of_its_type() {
    let got: f64 = run(&format!(
        "{SHAPES}
def sum(x: Shape, y: Shape): f64 {{ return x.area() * 10.0 + y.area() }}
def main(): f64 {{ return sum(Sq {{ s: 2.0 }}, Ci {{ r: 1.0 }}) }}
"
    ));
    assert_eq!(got, 43.0);
}

#[test]
fn a_parameter_nothing_says_is_refused_by_name() {
    let err = refusal(
        r#"
def none<T>(n: i64): i64 { return n }
def main(): i64 { return none(3) }
"#,
    );
    assert!(err.contains("'T'") && err.contains("'none'"), "{err}");
}

#[test]
fn arguments_that_disagree_are_refused_with_both_types() {
    let err = refusal(
        r#"
def pick<T>(a: T, b: T): T { return a }
def main(): i64 { return pick(1, "one") }
"#,
    );
    assert!(err.contains("i64") && err.contains("String"), "{err}");
}

#[test]
fn a_type_that_never_stops_growing_is_refused() {
    let err = refusal(
        r#"
struct Bx<T> { v: T }
def deeper<T>(x: T, n: i64): i64 {
    if n == 0 { return 0 }
    return deeper(Bx { v: x }, n - 1)
}
def main(): i64 { return deeper(1, 3) }
"#,
    );
    assert!(err.contains("no end"), "{err}");
}
