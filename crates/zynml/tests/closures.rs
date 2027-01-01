//! Function values: what a lambda captures, and calling one that came
//! from somewhere else.
//!
//! A function value does not say in its type whether it has an
//! environment, so every way of getting one is called both with a
//! lambda that captures and with one that does not.

use std::path::Path;
use zynml::{ZynML, ZynMLConfig};

fn try_run<T: zynml::FromZyntax + 'static>(src: &str) -> Result<T, String> {
    let plugins = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../plugins/target/zrtl");
    let cfg = ZynMLConfig {
        plugins_dir: plugins.to_string_lossy().to_string(),
        ..ZynMLConfig::default()
    };
    let mut z = ZynML::with_config(cfg).map_err(|e| format!("{e:?}"))?;
    z.load_source(&format!("import prelude\n{src}"))
        .map_err(|e| format!("{e:?}"))?;
    z.call_with_result::<T>("main")
        .map_err(|e| format!("{e:?}"))
}

fn run(src: &str) -> i64 {
    try_run(src).expect("should compile and run")
}

#[test]
fn a_passed_lambda_keeps_what_it_captured() {
    assert_eq!(
        run(r#"
def apply(f: (i64) => i64, x: i64): i64 { return f(x) }

def main(): i64 {
    let k: i64 = 7
    return apply(def(x): x * k, 4) + apply(def(x): x * 3, 4)
}
"#),
        40
    );
}

#[test]
fn a_returned_lambda_outlives_the_function_that_made_it() {
    assert_eq!(
        run(r#"
def adder(k: i64): (i64) => i64 { return def(x): x + k }

def main(): i64 {
    let five = adder(5)
    let nine = adder(9)
    return five(1) * 100 + nine(1)
}
"#),
        610
    );
}

#[test]
fn a_lambda_captures_values_of_several_widths() {
    let got: f64 = try_run(
        r#"
def apply(f: (f64) => f64, x: f64): f64 { return f(x) }

def shifted(flag: bool, small: i32, offset: f64): f64 {
    return apply(def(x): x * 2.0 + offset if flag else x + (small as f64), 1.5)
}

def main(): f64 { return shifted(true, 3, 0.25) * 10.0 + shifted(false, 3, 0.25) }
"#,
    )
    .expect("should compile and run");
    assert_eq!(got, 37.0);
}

#[test]
fn a_lambda_takes_floats_from_the_type_it_is_bound_to() {
    let got: f64 = try_run(
        r#"
def main(): f64 {
    let double: (f64) => f64 = def(x): x * 2.0
    return double(1.5)
}
"#,
    )
    .expect("should compile and run");
    assert_eq!(got, 3.0);
}

#[test]
fn a_lambda_in_a_lambda_reads_both_functions_around_it() {
    assert_eq!(
        run(r#"
def apply(f: (i64) => i64, x: i64): i64 { return f(x) }

def main(): i64 {
    let a: i64 = 10
    let outer: (i64) => i64 = def(x): apply(def(y): y + x + a, 1)
    return outer(100)
}
"#),
        111
    );
}

#[test]
fn a_lambda_captures_a_function_value() {
    assert_eq!(
        run(r#"
def twice(f: (i64) => i64): (i64) => i64 { return def(x): f(f(x)) }

def triple(x: i64): i64 { return x * 3 }

def main(): i64 {
    let k: i64 = 2
    let nine = twice(triple)
    let four = twice(def(x): x + k)
    return nine(2) * 100 + four(0)
}
"#),
        1804
    );
}

#[test]
fn a_loop_calls_whichever_function_the_variable_holds() {
    assert_eq!(
        run(r#"
def main(): i64 {
    let k: i64 = 3
    let mut f: (i64) => i64 = def(x): x + k
    let mut sum: i64 = 0
    let mut i: i64 = 0
    while i < 4 {
        sum = f(sum)
        f = def(x): x * 2
        i = i + 1
    }
    return sum
}
"#),
        24
    );
}

#[test]
fn a_lambda_holds_the_value_from_where_it_was_made() {
    assert_eq!(
        run(r#"
def main(): i64 {
    let mut k: i64 = 1
    let f: () => i64 = def(): k
    k = 50
    return f() + k
}
"#),
        51
    );
}

#[test]
fn a_local_function_value_shadows_a_declared_function() {
    assert_eq!(
        run(r#"
def step(x: i64): i64 { return x + 1 }

def apply(step: (i64) => i64): i64 { return step(10) }

def main(): i64 { return apply(def(x): x * 5) }
"#),
        50
    );
}

#[test]
fn a_function_of_another_type_is_refused() {
    let err = try_run::<i64>(
        r#"
def apply(f: (i64) => i64): i64 { return f(2) }

def half(x: f64): f64 { return x * 0.5 }

def main(): i64 { return apply(half) }
"#,
    )
    .expect_err("a float function where an integer one is declared");
    assert!(!err.is_empty());
}

#[test]
fn a_float_argument_of_an_integer_lambda_is_refused() {
    try_run::<i64>(
        r#"
def main(): i64 {
    let f = def(x): x * 2
    return f(1.5)
}
"#,
    )
    .expect_err("the lambda's parameter is an integer");
}

#[test]
fn an_undefined_function_in_a_loop_is_refused() {
    try_run::<i64>(
        r#"
def main(): i64 {
    let mut sum: i64 = 0
    for i in 0..3 {
        sum = sum + nowhere(i)
    }
    return sum
}
"#,
    )
    .expect_err("nothing named nowhere is declared");
}

#[test]
fn a_lambda_at_the_end_of_a_body_is_its_result() {
    let src = r#"
        def adder(k: i64): (i64) => i64 {
            let more = k * 10
            def(x): x + more
        }
        def main(): i64 {
            let add = adder(5)
            return add(1)
        }
    "#;
    assert_eq!(run(src), 51);
}
