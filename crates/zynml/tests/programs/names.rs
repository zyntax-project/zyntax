//! A program's own function hides a module's of the same name, and the module
//! keeps its own.

use crate::prints;

#[test]
fn a_function_named_as_a_generic_one() {
    prints(
        r#"
def fold(a: i64, b: i64): i64 {
    return a * b
}

def main() {
    println(fold(2, 3))
}
"#,
        &["6"],
    );
}

#[test]
fn a_function_that_takes_a_function() {
    prints(
        r#"
def fold(xs: List<i64>, f: (i64, i64) => i64): i64 {
    return f(xs[0], xs[1])
}

def main() {
    println(fold([2, 3], def(a, b): a * 10 + b))
}
"#,
        &["23"],
    );
}

#[test]
fn a_function_of_other_types() {
    prints(
        r#"
def min(a: i64, b: i64): i64 {
    if a < b {
        return a
    }
    return b
}

def main() {
    println(min(2, 3))
}
"#,
        &["2"],
    );
}

#[test]
fn several_used_by_one_another() {
    prints(
        r#"
def zip(a: i64, b: i64): i64 {
    return a + b
}

def map(x: i64): i64 {
    return x * 3
}

def to_string(x: i64): i64 {
    return x + 1
}

def helper(x: i64): i64 {
    return map(x) + zip(x, 1)
}

def main() {
    println(zip(1, 2))
    println(map(5))
    println(to_string(8))
    println(helper(2))
}
"#,
        &["3", "15", "9", "9"],
    );
}

#[test]
fn the_modules_own_calls_are_unchanged() {
    prints(
        r#"
def min(a: i64, b: i64): i64 {
    return 100
}

def main() {
    println(min(2, 3))
    println(max(2, 3))
}
"#,
        &["100", "3"],
    );
}
