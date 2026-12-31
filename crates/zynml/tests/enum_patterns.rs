//! Enums keep the payloads they are declared with, and a match takes the
//! first arm whose whole pattern holds, in both runtimes.

use zynml::{Grammar2, ZYNML_GRAMMAR};
use zyntax_embed::{TieredConfig, TieredRuntime, ZyntaxRuntime, ZyntaxValue};

fn parse(src: &str) -> zyntax_typed_ast::TypedProgram {
    Grammar2::from_source(ZYNML_GRAMMAR)
        .expect("grammar")
        .parse_with_filename(src, "<enum_patterns>")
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

const SHAPE: &str = "enum Shape { Circle(i64), Rect(i64, i64), Empty }\n";

#[test]
fn each_variant_gives_back_its_own_payload() {
    returns(
        &format!(
            "{SHAPE}def area(s: Shape): i64 {{
                match s {{
                    case Circle(r) {{ return r * r }}
                    case Shape::Rect(w, h) {{ return w * h }}
                    case Empty {{ return 7 }}
                }}
            }}
            def main(): i64 {{
                return area(Shape::Circle(3)) * 10000 + area(Shape::Rect(4, 5)) * 100 + area(Shape::Empty)
            }}"
        ),
        92007,
    );
}

#[test]
fn a_nested_literal_and_a_guard_let_the_next_arm_try() {
    returns(
        &format!(
            "{SHAPE}def kind(s: Shape): i64 {{
                match s {{
                    case Rect(0, h) {{ return h }}
                    case Rect(w, h) if w == h {{ return 1000 }}
                    case Rect(w, _) {{ return w * 10 }}
                    case _ {{ return -1 }}
                }}
            }}
            def main(): i64 {{
                return kind(Shape::Rect(0, 6)) + kind(Shape::Rect(2, 2)) + kind(Shape::Rect(3, 4)) + kind(Shape::Empty)
            }}"
        ),
        1035,
    );
}

#[test]
fn alternatives_ranges_and_negative_numbers_match() {
    returns(
        "def kind(n: i64): i64 {
            match n {
                case 1 | 2 | 3 { return 1 }
                case 4..10 { return 2 }
                case 10..=20 { return 3 }
                case -5 { return 4 }
                case _ { return 0 }
            }
        }
        def main(): i64 {
            return kind(2) * 100000 + kind(9) * 10000 + kind(10) * 1000 + kind(20) * 100 + kind(-5) * 10 + kind(21)
        }",
        123340,
    );
}

#[test]
fn a_generic_enum_holds_its_argument() {
    returns(
        "enum Maybe<T> { Nothing, Just(T) }
        def get(m: Maybe<i64>): i64 {
            match m {
                case Just(v) { return v }
                case Nothing { return -1 }
            }
        }
        def main(): i64 { return get(Maybe::Just(5000000000)) + get(Maybe::Nothing) }",
        4999999999,
    );
}

#[test]
fn a_result_gives_back_its_value_or_its_error() {
    returns(
        "def half(n: i64): Result<i64, i64> {
            if n % 2 == 1 { return Err(n) }
            return Ok(n / 2)
        }
        def show(n: i64): i64 {
            match half(n) {
                case Ok(v) { return v }
                case Err(e) { return e * 100 }
            }
        }
        def main(): i64 { return show(8) + show(3) }",
        304,
    );
}

#[test]
fn an_unbraced_variant_may_stand_before_a_one_name_body() {
    returns(
        "enum Light { Red, Green }
        def main(): i64 {
            let l = Light::Green
            mut seen: i64 = 1
            match l {
                case Red { seen }
                case Green { seen = 2 }
            }
            return seen
        }",
        2,
    );
}

#[test]
fn an_arm_may_assign_a_variable_another_arm_hides() {
    returns(
        &format!(
            "{SHAPE}def main(): i64 {{
                mut best: i64 = 1
                mut n: i64 = 0
                while n < 2 {{
                    match Shape::Empty {{
                        case Circle(best) {{ n = best }}
                        case Rect(_, _) {{ n = 5 }}
                        case Empty {{ best = best + 3 }}
                    }}
                    n = n + 1
                }}
                return best
            }}"
        ),
        7,
    );
}

#[test]
fn an_unknown_variant_is_refused() {
    refused(
        &format!(
            "{SHAPE}def main(): i64 {{
                match Shape::Empty {{
                    case Circl(r) {{ return r }}
                    case _ {{ return 0 }}
                }}
            }}"
        ),
        "`Circl` is not a variant of",
    );
}

#[test]
fn a_match_that_misses_a_value_is_refused() {
    refused(
        &format!(
            "{SHAPE}def main(): i64 {{
                match Shape::Empty {{
                    case Circle(r) {{ return r }}
                    case Rect(0, h) {{ return h }}
                    case Empty {{ return 0 }}
                }}
                return 1
            }}"
        ),
        "no arm of this match takes",
    );
}

#[test]
fn a_pattern_with_too_few_fields_is_refused() {
    refused(
        &format!(
            "{SHAPE}def main(): i64 {{
                match Shape::Empty {{
                    case Rect(w) {{ return w }}
                    case _ {{ return 0 }}
                }}
            }}"
        ),
        "has 2 fields but the pattern gives 1",
    );
}
