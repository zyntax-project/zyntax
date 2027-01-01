//! An integer has the width its declaration gives it, under every
//! profile, and a binding with no declaration holds an `i64`.

use zynml::{ZynML, ZynMLConfig, ZynMLRuntimeProfile};

fn profiles() -> Vec<ZynMLRuntimeProfile> {
    vec![
        ZynMLRuntimeProfile::Classic,
        ZynMLRuntimeProfile::TieredDevelopment,
        ZynMLRuntimeProfile::TieredProduction,
        #[cfg(feature = "llvm-backend")]
        ZynMLRuntimeProfile::TieredProductionLlvm,
    ]
}

/// `body`, the body of an `i64` function, returns `expected` under every
/// profile.
fn returns(body: &str, expected: i64) {
    let src = format!("def main(): i64 {{\n{body}\n}}");
    for profile in profiles() {
        let mut runtime = ZynML::with_config(ZynMLConfig {
            plugins_dir: "/nonexistent".to_string(),
            load_optional: false,
            verbose: false,
            runtime_profile: profile,
            tier_overrides: Default::default(),
        })
        .expect("runtime");
        runtime.load_source(&src).expect("compile");
        let got: i64 = runtime.call_with_result("main").expect("run");
        assert_eq!(got, expected, "{profile:?}:\n{src}");
    }
}

#[test]
fn arithmetic_wraps_at_each_width() {
    for (ty, max, wrapped) in [
        ("i8", "127", -128),
        ("i16", "32767", -32768),
        ("i32", "2147483647", -2147483648),
        ("u8", "255", 0),
        ("u16", "65535", 0),
        ("u32", "4294967295", 0),
    ] {
        returns(
            &format!("let a: {ty} = {max}\nlet b: {ty} = 1\nlet c = a + b\nreturn c"),
            wrapped,
        );
        returns(&format!("let a: {ty} = {max}\nreturn a + 1"), wrapped);
        returns(&format!("let a: {ty} = {max}\nreturn 1 + a"), wrapped);
        returns(
            &format!("mut a: {ty} = {max}\na = a + 1\nreturn a"),
            wrapped,
        );
    }
}

#[test]
fn a_binding_narrows_its_initializer() {
    returns("let x: i64 = 511\nlet a: u8 = x\nreturn a", 255);
    returns("let x: i64 = 511\nlet a: i8 = x\nreturn a", -1);
    returns("let x: i64 = -1\nlet a: u32 = x\nreturn a", 4294967295);
}

#[test]
fn a_literal_too_wide_for_the_operand_widens_the_operation() {
    returns("let a: u8 = 200\nreturn a + 300", 500);
    returns("let a: i32 = 1\nreturn a + 5000000000", 5000000001);
}

#[test]
fn unsigned_values_divide_shift_and_compare_as_unsigned() {
    returns("let a: u32 = 4000000000\nreturn a / 2", 2000000000);
    returns("let a: u32 = 4000000000\nreturn a >> 4", 250000000);
    returns(
        "let a: u32 = 4000000000\nif a > 2 { return 1 }\nreturn 0",
        1,
    );
    returns("let a: u8 = 200\nif a > 100 { return 1 }\nreturn 0", 1);
}

#[test]
fn an_undeclared_binding_is_an_i64() {
    returns("let a = 2000000000\nlet b = a + a\nreturn b", 4000000000);
    returns(
        "mut a = 1\nfor i in 0..40 { a = a * 2 }\nreturn a",
        1099511627776,
    );
}

#[test]
fn literals_in_other_radixes_and_with_separators() {
    returns("return 0xFF", 255);
    returns("return -0x10", -16);
    returns("return 0b1010_0001", 161);
    returns("return 0o17", 15);
    returns("return 1_000_000", 1000000);
    returns("let a: i64 = 0xFFFF_FFFF_FFFF\nreturn a", 281474976710655);
}
