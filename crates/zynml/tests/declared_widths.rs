//! An integer declared at a width is held, computed and read at that
//! width and sign, in both runtimes.

use zynml::{Grammar2, ZYNML_GRAMMAR};
use zyntax_embed::{TieredConfig, TieredRuntime, ZyntaxRuntime, ZyntaxValue};

fn parse(src: &str) -> zyntax_typed_ast::TypedProgram {
    Grammar2::from_source(ZYNML_GRAMMAR)
        .expect("grammar")
        .parse_with_filename(src, "<declared_widths>")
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

/// `body` in a main that returns an `i64`.
fn main_returns(body: &str, expected: i64) {
    returns(&format!("def main(): i64 {{\n{body}\n}}"), expected);
}

fn main_refused(body: &str, reason: &str) {
    refused(&format!("def main(): i64 {{\n{body}\n}}"), reason);
}

#[test]
fn arithmetic_wraps_at_the_declared_width() {
    main_returns("a: u8 = 250\n b: u8 = 10\n return (a + b) as i64", 4);
    main_returns("a: i8 = 120\n b: i8 = 10\n return (a + b) as i64", -126);
    main_returns("a: u16 = 300\n return (a * a) as i64", 24464);
    main_returns("a: u32 = 4000000000\n return (a + a) as i64", 3705032704);
}

#[test]
fn a_literal_operand_takes_the_type_beside_it() {
    main_returns("a: u8 = 250\n return (a + 10) as i64", 4);
    main_returns("a: u8 = 5\n return (10 - a) as i64", 5);
    main_returns("a: u8 = 250\n let c = a + 10\n return c as i64", 4);
}

#[test]
fn an_unsigned_value_divides_and_shifts_unsigned() {
    main_returns(
        "a: u32 = 4000000000\n b: u32 = 2\n return (a / b) as i64",
        2000000000,
    );
    main_returns("a: u32 = 4000000000\n return (a / 2) as i64", 2000000000);
    main_returns("a: u32 = 4000000000\n return (a % 7) as i64", 3);
    main_returns("a: u32 = 4000000000\n return (a >> 4) as i64", 250000000);
}

#[test]
fn an_unsigned_value_is_ordered_unsigned() {
    main_returns("a: u32 = 4000000000\n if a > 2 { return 1 }\n return 0", 1);
    main_returns("a: u32 = 4000000000\n if 2 < a { return 1 }\n return 0", 1);
}

#[test]
fn values_of_two_signs_compare_by_value() {
    main_returns(
        "a: u32 = 4000000000\n b: i32 = -1\n if a > b { return 1 }\n return 0",
        1,
    );
    main_returns("a: u32 = 5\n if a > -1 { return 1 }\n return 0", 1);
    main_returns(
        "a: u8 = 200\n b: i32 = -1\n if a > b { return 1 }\n return 0",
        1,
    );
}

#[test]
fn a_wider_value_wraps_into_a_declared_binding() {
    main_returns("x: i64 = 300\n a: u8 = x\n return a as i64", 44);
    main_returns("mut a: u8 = 0\n x: i64 = 513\n a = x\n return a as i64", 1);
}

#[test]
fn an_unsigned_value_widens_without_its_sign() {
    main_returns("a: u32 = 4000000000\n b: i64 = a\n return b", 4000000000);
    main_returns("a: u8 = 255\n b: i64 = a\n return b", 255);
}

#[test]
fn a_width_holds_through_a_loop() {
    main_returns(
        "mut a: u8 = 0\n mut i: i64 = 0\n while i < 300 {\n a = a + 1\n i = i + 1\n }\n return a as i64",
        44,
    );
}

#[test]
fn parameters_returns_and_fields_hold_their_width() {
    returns(
        "def twice(x: u8): u8 { return x * 2 }\ndef main(): i64 { return twice(200) as i64 }",
        144,
    );
    returns(
        "struct P { small: u8, big: u32 }\ndef main(): i64 {\n let p = P { small: 200, big: 4000000000 }\n return (p.small as i64) + (p.big as i64)\n}",
        4000000200,
    );
}

#[test]
fn a_literal_its_declaration_cannot_hold_is_refused() {
    main_refused(
        "a: u8 = 300\n return a as i64",
        "300 does not fit an unsigned 8-bit",
    );
    main_refused(
        "a: u8 = -1\n return a as i64",
        "-1 does not fit an unsigned 8-bit",
    );
    main_refused(
        "a: i32 = 3000000000\n return a as i64",
        "does not fit a signed 32-bit",
    );
    main_refused(
        "mut a: i8 = 0\n a = 200\n return a as i64",
        "200 does not fit a signed 8-bit",
    );
    refused(
        "def f(x: u8): i64 { return x as i64 }\ndef main(): i64 { return f(256) }",
        "256 does not fit an unsigned 8-bit",
    );
    refused(
        "def f(): u8 { return 999 }\ndef main(): i64 { return f() as i64 }",
        "999 does not fit an unsigned 8-bit",
    );
}

#[test]
fn an_explicit_cast_still_wraps() {
    main_returns("return (300 as u8) as i64", 44);
}

/// Every tier prints an integer by its value, the unsigned ones above
/// the signed range included.
#[test]
fn an_integer_prints_by_its_value() {
    let dir = tempfile::tempdir().expect("directory");
    let file = dir.path().join("widths.zynml");
    std::fs::write(
        &file,
        "import prelude\ndef main() {\n a: u8 = 250\n b: i8 = -5\n c: u32 = 4000000000\n d: i64 = -1\n e: u64 = d\n println(a)\n println(b)\n println(c)\n println(a + 10)\n println(c / 2)\n println(e)\n}\n",
    )
    .expect("source");
    for profile in ["classic", "tiered-dev", "tiered-prod"] {
        let output = std::process::Command::new(env!("CARGO_BIN_EXE_zynml"))
            .args(["run", "--profile", profile])
            .arg(&file)
            .output()
            .expect("zynml starts");
        assert!(
            output.status.success(),
            "{profile}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert_eq!(
            String::from_utf8_lossy(&output.stdout),
            "250\n-5\n4000000000\n4\n2000000000\n18446744073709551615\n",
            "{profile}"
        );
    }
}
