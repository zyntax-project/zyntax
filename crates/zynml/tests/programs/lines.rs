//! Where a statement ends.

use crate::{prints, run};

#[test]
fn a_line_that_begins_with_minus() {
    prints(
        r#"
def main() {
    let a = 5
    -3
    println(a)
}
"#,
        &["5"],
    );
}

#[test]
fn a_line_that_begins_with_a_parenthesis() {
    prints(
        r#"
def f(): i64 {
    return 9
}

def main() {
    let a = 5
    (f())
    println(a)
}
"#,
        &["5"],
    );
}

#[test]
fn a_line_that_begins_with_a_bracket() {
    prints(
        r#"
def main() {
    let a = 5
    [1, 2]
    println(a)
}
"#,
        &["5"],
    );
}

#[test]
fn an_expression_over_several_lines() {
    prints(
        r#"
def main() {
    let a = 5
    + 3
    let b = (5
    - 3)
    let c = 9 -
    3
    println(a + b + c)
}
"#,
        &["16"],
    );
}

#[test]
fn a_negated_last_line() {
    prints(
        r#"
def f(a: i64): i64 {
    let x = a
    -x
}

def main() {
    println(f(4))
}
"#,
        &["-4"],
    );
}

#[test]
fn a_parenthesised_last_line() {
    prints(
        r#"
def f(a: i64): i64 {
    println(a)
    (a + 1) * 2
}

def main() {
    println(f(4))
}
"#,
        &["4", "10"],
    );
}

#[test]
fn a_return_of_nothing() {
    prints(
        r#"
def f() {
    println("a")
    return
    println("b")
}

def main() {
    f()
}
"#,
        &["a"],
    );
}

#[test]
fn a_negation_nothing_uses_is_warned_of() {
    let source = "def main() {\n    let a = 10\n        - 3\n    println(a)\n}\n";
    for (profile, output) in run(source) {
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_eq!(output.stdout, b"10\n", "{profile}");
        assert!(
            stderr.contains(":4:9: nothing uses the value of this line"),
            "{profile}\n{stderr}"
        );
    }
}
