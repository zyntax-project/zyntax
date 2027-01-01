//! A type is written as a name something declares.

use zynml::{ZynML, ZynMLConfig, ZynMLRuntimeProfile};

fn load(src: &str) -> Result<ZynML, String> {
    let mut z = ZynML::with_config(ZynMLConfig {
        runtime_profile: ZynMLRuntimeProfile::TieredDevelopment,
        ..ZynMLConfig::default()
    })
    .expect("runtime");
    z.load_source(src).map_err(|e| format!("{e:#}"))?;
    Ok(z)
}

#[test]
fn a_name_nothing_declares_is_refused_wherever_it_stands() {
    for src in [
        "def main() { let a: Bar = 3 }",
        "def f(a: Bar) { }\ndef main() { f(3) }",
        "def f(a: i64): Bar { a }\ndef main() { f(3) }",
        "def main() { let a: List<Bar> = [3] }",
        "def main() { let a: ?Bar = None }",
        "struct S { a: Bar }\ndef main() { }",
        "enum E { A(Bar) }\ndef main() { }",
        "struct S { x: i64 }\nimpl S { def m(self, a: Bar): i64 { 3 } }\n\
         def main() { let s = S { x: 1 }\n s.m(3) }",
    ] {
        let err = load(src).err().unwrap_or_else(|| panic!("accepted: {src}"));
        assert!(err.contains("there is no type named 'Bar'"), "{err}\n{src}");
    }
}

#[test]
fn int_float_and_str_are_the_types_of_their_literals() {
    let mut z = load(
        "def add(a: int, b: int): int { a + b }\n\
         def half(a: float): float { a / 2.0 }\n\
         def same(a: str): String { a }\n\
         def main(): i64 {\n\
             let wide: int = 9000000000\n\
             if half(5.0) == 2.5 { if same(\"x\") == \"x\" { return add(wide, 1) } }\n\
             return 0\n\
         }",
    )
    .expect("loads");
    let got: i64 = z.call_with_result("main").expect("runs");
    assert_eq!(got, 9_000_000_001);
}

#[test]
fn a_name_may_start_like_a_built_in_one() {
    let mut z = load(
        "struct integer { x: i64 }\n\
         struct strand { n: i64 }\n\
         def f(a: integer, b: strand): i64 { a.x * 10 + b.n }\n\
         def main(): i64 { f(integer { x: 4 }, strand { n: 2 }) }",
    )
    .expect("loads");
    let got: i64 = z.call_with_result("main").expect("runs");
    assert_eq!(got, 42);
}
