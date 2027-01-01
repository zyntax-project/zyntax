//! An `else if` belongs to the `if` before it: one branch of the chain runs.

use zynml::ZynML;

fn count(src: &str) -> i64 {
    let mut runtime = ZynML::new().expect("runtime");
    runtime.load_source(src).expect("compile");
    runtime.call_with_result("main").expect("run")
}

#[test]
fn only_the_first_branch_that_holds_runs() {
    let got = count(
        "def f(a: i64): i64 {\n mut n: i64 = 0\n\
           if a == 1 { n = n + 1 } else if a == 2 { n = n + 10 } else { n = n + 100 }\n\
           return n\n}\n\
         def main(): i64 { return f(1) + f(2) * 1000 + f(3) * 1000000 }",
    );
    assert_eq!(got, 100_010_001);
}

#[test]
fn a_chain_may_end_without_an_else() {
    let got = count(
        "def f(a: i64): i64 {\n mut n: i64 = 0\n\
           if a == 1 { n = n + 1 } else if a == 2 { n = n + 10 }\n\
           return n\n}\n\
         def main(): i64 { return f(1) + f(2) * 1000 + f(3) * 1000000 }",
    );
    assert_eq!(got, 10_001);
}
