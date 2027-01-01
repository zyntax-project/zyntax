//! A body that ends in an expression returns it, at any nesting, under
//! every profile.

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

/// `main` of `src` returns `expected` under every profile.
fn returns(src: &str, expected: i64) {
    for profile in profiles() {
        let mut runtime = ZynML::with_config(ZynMLConfig {
            plugins_dir: "/nonexistent".to_string(),
            load_optional: false,
            verbose: false,
            runtime_profile: profile,
            tier_overrides: Default::default(),
        })
        .expect("runtime");
        runtime.load_source(src).expect("compile");
        let got: i64 = runtime.call_with_result("main").expect("run");
        assert_eq!(got, expected, "{profile:?}:\n{src}");
    }
}

#[test]
fn after_other_statements() {
    returns(
        "def f(q: i64): i64 { let a = q + 1\n a }\n\
         def main(): i64 { let r = f(4)\n r }",
        5,
    );
}

#[test]
fn from_both_branches_of_an_if() {
    returns(
        "def f(x: i64): i64 { if x > 0 { 1 } else { 2 } }\n\
         def main(): i64 { f(1) * 10 + f(-1) }",
        12,
    );
}

#[test]
fn from_nested_branches() {
    returns(
        "def f(x: i64): i64 { let y = x\n\
           if y > 0 { let z = y + 1\n if z > 10 { z } else { 1 } } else { 2 } }\n\
         def main(): i64 { f(20) * 100 + f(3) * 10 + f(-1) }",
        2112,
    );
}

#[test]
fn from_every_arm_of_an_else_if_chain() {
    returns(
        "def f(x: i64): i64 { if x == 1 { 4 } else if x == 2 { 5 } else if x == 3 { 6 } else { 7 } }\n\
         def main(): i64 { f(1) * 1000 + f(2) * 100 + f(3) * 10 + f(4) }",
        4567,
    );
}

#[test]
fn from_every_arm_of_a_match() {
    returns(
        "def f(x: i64): i64 { match x { case 1 { 10 } case 2 { let y = x * 2\n y } \
           case _ { if x > 5 { 30 } else { 40 } } } }\n\
         def main(): i64 { f(1) * 10000 + f(2) * 1000 + f(9) * 10 + f(3) }",
        104340,
    );
}

#[test]
fn from_a_method() {
    returns(
        "struct P { x: i64, y: i64 }\n\
         impl P { def big(self): i64 { let a = self.x\n if a > self.y { a } else { self.y } } }\n\
         def main(): i64 { let p = P { x: 1, y: 9 }\n p.big() }",
        9,
    );
}

#[test]
fn from_a_handler_operation_and_a_with_block() {
    returns(
        "effect Ask { def ask(x: i64): i64 }\n\
         handler H for Ask { def ask(x: i64): i64 { let y = x * 2\n if y > 10 { y } else { 0 } } }\n\
         @effect(Ask)\n\
         def run(a: i64): i64 { let x = ask(a)\n x + 1 }\n\
         def main(): i64 { with H { let r = run(21)\n r } }",
        43,
    );
}

#[test]
fn beside_an_early_return() {
    returns(
        "def f(x: i64): i64 { if x > 0 { return 5 }\n let c = x - 1\n c }\n\
         def main(): i64 { f(1) * 10 + f(0) }",
        49,
    );
}

#[test]
fn as_a_struct() {
    returns(
        "struct P { x: i64, y: i64 }\n\
         def f(a: i64): P { let b = a + 1\n if b > 3 { P { x: b, y: 7 } } else { P { x: 0, y: 8 } } }\n\
         def main(): i64 { let p = f(5)\n let q = f(0)\n p.x * 100 + p.y * 10 + q.y }",
        678,
    );
}

/// A body that declares no result ends in a statement, whatever that is.
#[test]
fn not_from_a_function_without_a_result() {
    returns(
        "def g(x: i64): i64 { x }\n\
         def f(x: i64): Unit { let y = x\n g(y) }\n\
         def h(x: i64) { let y = x\n if y > 0 { g(y) } else { g(0) } }\n\
         def main(): i64 { f(1)\n h(2)\n 3 }",
        3,
    );
}
