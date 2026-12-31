//! `?`, `??` and the tests and defaults of an optional or a result read
//! the variant the value holds.

use zynml::{Grammar2, ZYNML_GRAMMAR};
use zyntax_embed::{TieredConfig, TieredRuntime, ZyntaxRuntime, ZyntaxValue};

fn parse(src: &str) -> zyntax_typed_ast::TypedProgram {
    Grammar2::from_source(ZYNML_GRAMMAR)
        .expect("grammar")
        .parse_with_filename(src, "<optional_and_result_operators>")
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

const HALF: &str = "def half(n: i64): ?i64 {
    if n % 2 == 1 { return None }
    return Some(n / 2)
}
def checked(n: i64): Result<i64, i64> {
    if n < 0 { return Err(n) }
    return Ok(n * 2)
}
";

#[test]
fn a_present_value_goes_on_and_an_absent_one_returns() {
    returns(
        &format!(
            "{HALF}def quarter(n: i64): ?i64 {{
                let h = half(n)?
                let q = half(h)?
                return Some(q)
            }}
            def show(n: i64): i64 {{
                match quarter(n) {{
                    case Some(v) {{ return v }}
                    case None {{ return 100 }}
                }}
            }}
            def main(): i64 {{ return show(12) + show(6) + show(7) }}"
        ),
        203,
    );
}

#[test]
fn an_error_returns_with_its_payload() {
    returns(
        &format!(
            "{HALF}def following(n: i64): Result<i64, i64> {{ return Ok(checked(n)? + 1) }}
            def show(n: i64): i64 {{
                match following(n) {{
                    case Ok(v) {{ return v }}
                    case Err(e) {{ return e * 1000 }}
                }}
            }}
            def main(): i64 {{ return show(4) + show(-3) }}"
        ),
        -2991,
    );
}

#[test]
fn an_absent_value_leaves_a_loop() {
    returns(
        &format!(
            "{HALF}def halvings(start: i64): ?i64 {{
                mut n: i64 = start
                mut count: i64 = 0
                while n > 1 {{
                    n = half(n)?
                    count = count + 1
                }}
                return Some(count)
            }}
            def main(): i64 {{
                let a = halvings(64) ?? 50
                let b = halvings(12) ?? 50
                return a * 100 + b
            }}"
        ),
        650,
    );
}

#[test]
fn defaults_chain_through_optionals() {
    returns(
        "def main(): i64 {
            a: ?i64 = None
            b: ?i64 = Some(3)
            return (a ?? 9) * 100 + (b ?? 9) * 10 + (a ?? b ?? 1)
        }",
        933,
    );
}

#[test]
fn a_default_is_evaluated_only_when_it_is_needed() {
    returns(
        &format!(
            "{HALF}def other(z: i64): i64 {{ return 1 / z }}
            def main(): i64 {{ return half(8) ?? other(0) }}"
        ),
        4,
    );
}

#[test]
fn an_optional_and_a_result_say_what_they_hold() {
    returns(
        &format!(
            "{HALF}def main(): i64 {{
                mut n: i64 = 0
                if half(4).is_some() {{ n = n + 1 }}
                if half(3).is_none() {{ n = n + 10 }}
                if checked(1).is_ok() {{ n = n + 100 }}
                if checked(-1).is_err() {{ n = n + 1000 }}
                if half(3).is_some() {{ n = -1 }}
                return n + half(3).unwrap_or(10000) + checked(-7).err().unwrap_or(0) + checked(2).ok().unwrap_or(0)
            }}"
        ),
        11108,
    );
}

#[test]
fn an_optional_becomes_a_result_with_an_error() {
    returns(
        &format!(
            "{HALF}def get(n: i64): Result<i64, i64> {{ return half(n).ok_or(77) }}
            def main(): i64 {{ return get(10).unwrap_or(0) + get(5).err().unwrap_or(0) }}"
        ),
        82,
    );
}

#[test]
fn propagation_needs_a_function_that_returns_the_same_kind() {
    refused(
        &format!("{HALF}def main(): i64 {{ return half(2)? }}"),
        "needs a function declared to return one",
    );
}

#[test]
fn a_value_that_is_never_absent_takes_no_default() {
    refused(
        "def main(): i64 { a: i64 = 1\n return a ?? 2 }",
        "which is always present",
    );
}
