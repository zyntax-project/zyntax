//! Two tuples, optionals or results are equal when they hold the same
//! variant and equal parts.

use zynml::{ZynML, ZynMLConfig, ZynMLRuntimeProfile};

fn load(src: &str, profile: ZynMLRuntimeProfile) -> Result<ZynML, String> {
    let mut z = ZynML::with_config(ZynMLConfig {
        runtime_profile: profile,
        ..ZynMLConfig::default()
    })
    .expect("runtime");
    z.load_source(src).map_err(|e| format!("{e:#}"))?;
    Ok(z)
}

const PROFILES: [ZynMLRuntimeProfile; 2] = [
    ZynMLRuntimeProfile::Classic,
    ZynMLRuntimeProfile::TieredDevelopment,
];

fn returns(src: &str, expected: i64) {
    for profile in PROFILES {
        let mut z = load(src, profile).unwrap_or_else(|e| panic!("{e}\n{src}"));
        let got: i64 = z.call_with_result("main").expect("should run");
        assert_eq!(got, expected, "{src}");
    }
}

fn refused(src: &str, says: &str) {
    for profile in PROFILES {
        let err = load(src, profile).err().expect("should be refused");
        assert!(err.contains(says), "expected {says:?} in {err}");
    }
}

#[test]
fn tuples() {
    returns(
        r#"
def main(): i64 {
    let a = (1, "x", 2.5)
    mut n: i64 = 0
    if a == (1, "x", 2.5) { n = n + 1 }
    if a == (1, "y", 2.5) { n = n + 10 }
    if a != (1, "x", 3.5) { n = n + 100 }
    if (1, (2, 3)) == (1, (2, 3)) { n = n + 1000 }
    if (1, (2, 3)) == (1, (2, 4)) { n = n + 10000 }
    return n
}
"#,
        1101,
    );
}

#[test]
fn optionals() {
    returns(
        r#"
def main(): i64 {
    let a: ?i32 = Some(3)
    let b: ?i32 = None
    let s: ?String = Some("ab")
    mut n: i64 = 0
    if a == Some(3) { n = n + 1 }
    if a == Some(4) { n = n + 10 }
    if a != b { n = n + 100 }
    if b == b { n = n + 1000 }
    if s == Some("ab") { n = n + 10000 }
    return n
}
"#,
        11101,
    );
}

#[test]
fn results() {
    returns(
        r#"
def f(a: i64): Result<i64, String> {
    if a == 0 { return Err("zero") }
    return Ok(a)
}
def main(): i64 {
    mut n: i64 = 0
    if f(1) == f(1) { n = n + 1 }
    if f(1) == f(2) { n = n + 10 }
    if f(0) == f(0) { n = n + 100 }
    if f(0) == f(1) { n = n + 1000 }
    return n
}
"#,
        101,
    );
}

#[test]
fn what_holds_a_list_is_refused() {
    refused(
        r#"
def main(): i64 {
    let xs: List<i64> = [1]
    if (1, xs) == (1, xs) { return 1 }
    return 0
}
"#,
        "cannot be compared",
    );
}
