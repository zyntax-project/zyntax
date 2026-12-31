//! An integer literal keeps every bit it is written with, whatever the
//! type its context gives it.

use zynml::{Grammar2, ZYNML_GRAMMAR};
use zyntax_embed::ZyntaxRuntime;

fn run(src: &str) -> String {
    let grammar = Grammar2::from_source(ZYNML_GRAMMAR).expect("grammar");
    let program = grammar
        .parse_with_filename(src, "<wide_integer_literals>")
        .expect("parse");
    let mut rt = ZyntaxRuntime::new().expect("rt");
    let builtins = rt
        .config()
        .builtins
        .iter()
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    let module = rt.lower_typed_program(program, builtins).expect("lower");
    rt.compile_module(&module).expect("compile");
    format!(
        "{:?}",
        rt.call_function_raw("main", vec![]).expect("call main")
    )
}

#[test]
fn an_annotated_literal_above_32_bits_keeps_its_value() {
    let r = run("def main(): i64 { let big: i64 = 1000000000000\n return big }");
    assert_eq!(r, "Int(1000000000000)");
}

#[test]
fn an_unannotated_literal_above_32_bits_keeps_its_value() {
    let r = run("def main(): i64 { let big = 5000000000\n return big }");
    assert_eq!(r, "Int(5000000000)");
}

#[test]
fn a_returned_negative_literal_keeps_its_value() {
    let r = run("def main(): i64 { return -5000000000 }");
    assert_eq!(r, "Int(-5000000000)");
}

#[test]
fn a_wide_literal_works_as_an_argument_and_an_operand() {
    let r = run(
        "def id(x: i64): i64 { return x }\ndef main(): i64 { let one: i64 = 1\n return one + id(1000000000000) + 2147483648 }",
    );
    assert_eq!(r, "Int(1002147483649)");
}

#[test]
fn a_wide_literal_compares_by_its_whole_value() {
    let r = run("def main(): i64 { let x: i64 = 7\n if x > 4294967296 { return 1 }\n return 0 }");
    assert_eq!(r, "Int(0)");
}

#[test]
fn a_literal_may_be_written_in_another_base() {
    let r = run("def main(): i64 { return 0xFF + 0b1010_0101 + 0o17 + 0XfF }");
    assert_eq!(r, "Int(690)");
    let r = run("def main(): i64 { return -0x10 }");
    assert_eq!(r, "Int(-16)");
}

#[test]
fn a_literal_may_separate_its_digits() {
    let r = run("def main(): i64 { return 1_000_000 + 0xFFFF_FFFF }");
    assert_eq!(r, "Int(4295967295)");
}

#[test]
fn an_unsigned_literal_above_the_signed_range_keeps_its_value() {
    let r = run(
        "def main(): i64 { a: u64 = 18446744073709551615\n b: u64 = 0xFFFF_FFFF_FFFF_FFFF\n if a == b { return (a / 2) as i64 }\n return 0 }",
    );
    assert_eq!(r, "Int(9223372036854775807)");
}

#[test]
fn a_literal_pattern_may_be_written_in_another_base() {
    let r = run(
        "def main(): i64 { let x = 255\n match x { case 0xFF { return 1 } case _ { return 0 } }\n return 2 }",
    );
    assert_eq!(r, "Int(1)");
}
