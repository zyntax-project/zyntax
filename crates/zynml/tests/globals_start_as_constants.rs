//! A global holds the constant it is declared with, from the first read.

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
fn numbers() {
    returns(
        r#"
K: i64 = 5
N: i32 = -3
M: i64 = 3 * 4
B: u8 = 250
def main(): i64 {
    return K * 1000000 + (N as i64) * 10000 + M * 100 + (B as i64)
}
"#,
        4971450,
    );
}

#[test]
fn text_and_floats() {
    returns(
        r#"
F: f64 = 2.5
T: String = "hey"
Y: bool = true
def main(): i64 {
    mut n: i64 = 0
    if F == 2.5 { n = n + 1 }
    if T == "hey" { n = n + 10 }
    if Y { n = n + 100 }
    return n
}
"#,
        111,
    );
}

#[test]
fn a_call_is_no_constant() {
    refused(
        r#"
def f(): i64 { return 3 }
K: i64 = f()
def main(): i64 { return K }
"#,
        "global 'K' starts as something other than a constant",
    );
}

#[test]
fn a_division_by_zero_is_no_constant() {
    refused(
        r#"
K: i64 = 1 / 0
def main(): i64 { return K }
"#,
        "division by zero",
    );
}
