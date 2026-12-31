//! A `let` takes a tuple or a struct apart, and a match looks inside one.

use zynml::{Grammar2, ZYNML_GRAMMAR};
use zyntax_embed::{TieredConfig, TieredRuntime, ZyntaxRuntime, ZyntaxValue};

fn parse(src: &str) -> zyntax_typed_ast::TypedProgram {
    Grammar2::from_source(ZYNML_GRAMMAR)
        .expect("grammar")
        .parse_with_filename(src, "<tuple_destructuring>")
        .expect("parse")
}

fn classic(src: &str) -> Result<ZyntaxValue, String> {
    let mut rt = ZyntaxRuntime::new().expect("runtime");
    let builtins = rt
        .config()
        .builtins
        .iter()
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    let module = rt
        .lower_typed_program(parse(src), builtins)
        .map_err(|e| e.to_string())?;
    rt.compile_module(&module).map_err(|e| e.to_string())?;
    rt.call_function_raw("main", vec![])
        .map_err(|e| e.to_string())
}

fn tiered(src: &str) -> Result<ZyntaxValue, String> {
    let mut rt = TieredRuntime::new(TieredConfig::development()).expect("runtime");
    rt.compile_typed_program(parse(src))
        .map_err(|e| e.to_string())?;
    rt.call_raw("main", &[]).map_err(|e| e.to_string())
}

fn returns(src: &str, expected: i64) {
    assert_eq!(classic(src), Ok(ZyntaxValue::Int(expected)), "classic");
    assert_eq!(tiered(src), Ok(ZyntaxValue::Int(expected)), "tiered");
}

fn refused(src: &str, reason: &str) {
    for (runtime, result) in [("classic", classic(src)), ("tiered", tiered(src))] {
        let error = result.expect_err(runtime);
        assert!(error.contains(reason), "{runtime}: {error}");
    }
}

#[test]
fn a_let_binds_the_elements_of_a_tuple() {
    returns(
        "def main(): i64 {
            let (a, (b, _), c) = (1, (20, 5), 300)
            return a + b + c
        }",
        321,
    );
}

#[test]
fn a_returned_tuple_has_the_types_its_function_declares() {
    returns(
        "def split(n: i64): (i64, i64) { return (n / 10, 7) }
        def main(): i64 {
            let (tens, seven) = split(50000000000)
            return tens + seven
        }",
        5000000007,
    );
}

#[test]
fn a_tuple_held_first_meets_the_declared_types_when_returned() {
    returns(
        "def pair(): (i64, i64) {
            let p = (3, 4)
            return p
        }
        def main(): i64 {
            let (a, b) = pair()
            return a * 10 + b
        }",
        34,
    );
}

#[test]
fn names_bound_by_a_pattern_change_across_a_loop() {
    returns(
        "def step(a: i64, b: i64): (i64, i64) { return (b, a + b) }
        def main(): i64 {
            let (a, b) = step(1, 0)
            mut i: i64 = 0
            while i < 10 {
                let (x, y) = step(a, b)
                a = x
                b = y
                i = i + 1
            }
            return a
        }",
        55,
    );
}

#[test]
fn a_let_takes_a_struct_apart() {
    returns(
        "struct Point { x: i64, y: i64 }
        def main(): i64 {
            let Point { x, y: down } = Point { x: 4, y: 2 }
            return x * 10 + down
        }",
        42,
    );
}

#[test]
fn a_match_on_a_tuple_tests_each_element() {
    returns(
        "def kind(a: i64, b: i64): i64 {
            match (a, b) {
                case (0, 0) { return 1 }
                case (0, y) { return y }
                case (x, 1..=9) { return x * 100 }
                case _ { return -1 }
            }
        }
        def main(): i64 { return kind(0, 0) + kind(0, 20) + kind(3, 9) + kind(3, 10) }",
        320,
    );
}

#[test]
fn a_let_whose_pattern_may_not_match_is_refused() {
    refused(
        "enum Maybe { Nothing, Just(i64) }
        def main(): i64 {
            let Just(n) = Maybe::Just(1)
            return n
        }",
        "does not take every value, such as `Nothing`",
    );
}

#[test]
fn a_tuple_pattern_of_another_length_is_refused() {
    refused(
        "def main(): i64 {
            let (a, b, c) = (1, 2)
            return 0
        }",
        "a tuple pattern of 3 elements cannot match a tuple of 2",
    );
}
