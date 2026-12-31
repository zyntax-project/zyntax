//! A type named before its declaration is the declared type, in the
//! tiered runtime as in the classic one.

use zynml::{Grammar2, ZYNML_GRAMMAR};
use zyntax_embed::{TieredConfig, TieredRuntime, ZyntaxValue};

#[test]
fn a_struct_used_before_its_declaration_has_its_fields() {
    let grammar = Grammar2::from_source(ZYNML_GRAMMAR).expect("grammar");
    let program = grammar
        .parse_with_filename(
            "def second(p: Pair): i64 { return p.y }\n\
             struct Pair { x: i64, y: i64 }\n\
             def main(): i64 { return second(Pair { x: 1, y: 2 }) }",
            "<tiered_declared_types>",
        )
        .expect("parse");
    let mut rt = TieredRuntime::new(TieredConfig::development()).expect("runtime");
    rt.compile_typed_program(program).expect("compile");
    assert_eq!(rt.call_raw("main", &[]).expect("run"), ZyntaxValue::Int(2));
}
