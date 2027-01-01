//! `a if k else b` has the type its branches agree on, wherever it is
//! used.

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

fn returns(src: &str, expected: f64) {
    for profile in PROFILES {
        let mut z = load(src, profile).expect("should compile");
        let got: f64 = z.call_with_result("main").expect("should run");
        assert_eq!(got, expected, "{src}");
    }
}

#[test]
fn two_floats_stay_floats() {
    returns(
        r#"
def pick(a: f64, b: f64, k: bool): f64 { return a if k else b }
def twice(a: f64, b: f64, k: bool): f64 {
    let y = a if k else b
    return y * 2.0
}
def main(): f64 { return pick(1.5, 2.5, true) + twice(1.5, 2.5, false) }
"#,
        6.5,
    );
}

#[test]
fn a_whole_literal_meets_a_float() {
    returns(
        r#"
def g(x: f64, k: bool): f64 {
    let y = 1 if k else x
    return y + 0.5
}
def main(): f64 { return g(4.0, true) * 10.0 + g(4.0, false) }
"#,
        19.5,
    );
}

#[test]
fn branches_of_two_types_are_refused() {
    let src = "def main() {\n    let k = true\n    let y = 1 if k else \"a\"\n    println(y)\n}\n";
    for profile in PROFILES {
        let error = load(src, profile).err().expect("should be refused");
        assert!(error.contains("one branch gives"), "{error}");
    }
}
