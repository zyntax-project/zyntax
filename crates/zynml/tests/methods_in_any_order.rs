//! A method is called with the type it states, wherever it is declared
//! and whatever else has its name.

use zynml::{ZynML, ZynMLConfig, ZynMLRuntimeProfile};

#[test]
fn a_method_declared_after_its_caller() {
    let src = r#"
struct P { x: i64, y: i64 }
impl P {
    def new(a: i64): P { return P { x: a, y: a } }
    def two(self): i64 {
        let q = P::new(self.x)
        return q.sum() + self.sum()
    }
    def sum(self): i64 { return self.x + self.y }
}
def main(): i64 { return P::new(4).two() }
"#;
    for profile in [
        ZynMLRuntimeProfile::Classic,
        ZynMLRuntimeProfile::TieredDevelopment,
    ] {
        let mut z = ZynML::with_config(ZynMLConfig {
            runtime_profile: profile,
            ..ZynMLConfig::default()
        })
        .expect("runtime");
        z.load_source(src).expect("should compile");
        let got: i64 = z.call_with_result("main").expect("should run");
        assert_eq!(got, 16);
    }
}
