//! Releasing host-installed handler state, as seen in the process's size.
//!
//! The reading covers the whole process, so this file holds one test:
//! another running beside it would be measured too.

mod resident;

use zynml::{Grammar2, ZYNML_GRAMMAR};
use zyntax_embed::{NativeSignature, NativeType, TieredConfig, TieredRuntime};

/// A 64-byte state.
const BIG: &str = r#"
effect E { def bump(): i64 }
handler Big for E {
    var a: i64 = 0
    var b: i64 = 0
    var c: i64 = 0
    var d: i64 = 0
    var e: i64 = 0
    var f: i64 = 0
    var g: i64 = 0
    var h: i64 = 0
    def bump(): i64 { self.a = self.a + 1  return self.a }
}
@effect(E)
def tick(): i64 { return bump() }
"#;

/// The release is real, not merely crash-free: 200k push/pop cycles must
/// not grow the process. One region kept per install would take several
/// times the bound.
#[test]
fn repeated_installs_do_not_grow_the_process() {
    let mut config = TieredConfig::development();
    config.profile_config.warm_threshold = u32::MAX as u64;
    let mut rt = TieredRuntime::new(config).expect("rt");
    let g = Grammar2::from_source(ZYNML_GRAMMAR).expect("g");
    rt.compile_typed_program(g.parse_with_filename(BIG, "big.zyn").expect("parse"))
        .expect("compile");
    let big = rt.get_effect_handler("Big").expect("handler");
    let sig = NativeSignature::new(&[], NativeType::I64);

    // Warm up so the measurement excludes first-call JIT and allocator
    // growth that has nothing to do with handler state.
    for _ in 0..2_000 {
        let frame = rt.push_effect_handler(big).expect("push");
        rt.call_function("tick", &[], &sig).ok();
        rt.pop_effect_handler(frame);
    }
    let base = resident::kb();
    for _ in 0..200_000 {
        let frame = rt.push_effect_handler(big).expect("push");
        rt.call_function("tick", &[], &sig).ok();
        rt.pop_effect_handler(frame);
    }
    let grew = resident::kb() - base;
    assert!(
        grew < 2_000,
        "200k installs grew RSS by {grew}kB; the state is not being released"
    );
}
