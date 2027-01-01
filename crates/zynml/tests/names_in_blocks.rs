//! A name declared in a block is that block's own, and one declared as
//! `name: T = value` keeps its value.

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
fn an_inner_name_leaves_the_outer_one() {
    returns(
        r#"
def main(): i64 {
    let a: i64 = 1
    if a == 1 {
        let a: i64 = 50
        if a != 50 { return 0 }
    }
    for i in 0..2 {
        let a = i + 7
        if a < 7 { return 0 }
    }
    return a
}
"#,
        1,
    );
}

#[test]
fn a_pattern_leaves_the_outer_name() {
    returns(
        r#"
def main(): i64 {
    let a: i64 = 1
    let held: ?i64 = Some(9)
    mut seen: i64 = 0
    match held {
        case Some(a) { seen = a }
        case None { seen = 0 }
    }
    return seen * 10 + a
}
"#,
        91,
    );
}

#[test]
fn a_lambda_reads_the_name_it_was_written_under() {
    returns(
        r#"
def main(): i64 {
    let a: i64 = 5
    let add = def(x): x + a
    mut sum: i64 = 0
    if a == 5 {
        let a: i64 = 50
        sum = add(a)
    }
    return sum * 100 + add(a)
}
"#,
        5510,
    );
}

#[test]
fn a_fixed_name_is_not_assigned() {
    refused(
        r#"
def main(): i64 {
    a: i64 = 1
    a = 2
    return a
}
"#,
        "'a' is assigned to, but not declared as mutable",
    );
}
