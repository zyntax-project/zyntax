//! A match is refused only when it leaves a value out.

use crate::{prints, refuses};

#[test]
fn lists_by_length() {
    prints(
        r#"
def f(xs: List<i64>): i64 {
    match xs {
        case [] {
            return 0
        }
        case [x] {
            return x
        }
        case [x, y] {
            return x + y
        }
        case [x, .., y] {
            return x * y
        }
    }
}

def main() {
    println(f([2, 3, 4]))
    println(f([5]))
}
"#,
        &["8", "5"],
    );
}

#[test]
fn ranges_that_meet() {
    prints(
        r#"
def f(x: u8): i64 {
    match x {
        case 0..=127 {
            return 1
        }
        case 128..=255 {
            return 2
        }
    }
}

def main() {
    println(f(200))
}
"#,
        &["2"],
    );
}

#[test]
fn ranges_and_values() {
    prints(
        r#"
def f(x: u8): i64 {
    match x {
        case 0 {
            return 1
        }
        case 1..255 {
            return 2
        }
        case 255 {
            return 3
        }
    }
}

def main() {
    println(f(0) * 100 + f(7) * 10 + f(255))
}
"#,
        &["123"],
    );
}

#[test]
fn lists_beside_a_bool() {
    prints(
        r#"
def f(xs: List<i64>, b: bool): i64 {
    match (xs, b) {
        case ([], _) {
            return 0
        }
        case ([x, ..], true) {
            return x
        }
        case ([.., y], false) {
            return y
        }
    }
}

def main() {
    println(f([2, 3, 4], true) * 10 + f([2, 3, 4], false))
}
"#,
        &["24"],
    );
}

#[test]
fn negative_values_left_out() {
    refuses(
        r#"
def f(x: i32): i64 {
    match x {
        case 0 {
            return 1
        }
        case 1..=5 {
            return 2
        }
    }
}

def main() {
    println(f(2))
}
"#,
        &["no arm of this match takes `-2147483648..=-1`"],
    );
}

#[test]
fn a_length_left_out() {
    refuses(
        r#"
def f(xs: List<i64>): i64 {
    match xs {
        case [] {
            return 0
        }
        case [x, y, ..] {
            return x + y
        }
    }
}

def main() {
    println(f([2, 3, 4]))
}
"#,
        &["no arm of this match takes `[_]`"],
    );
}

#[test]
fn an_element_left_out() {
    refuses(
        r#"
def f(xs: List<bool>): i64 {
    match xs {
        case [] {
            return 0
        }
        case [true, ..] {
            return 1
        }
    }
}

def main() {
    println(f([true]))
}
"#,
        &["no arm of this match takes `[false, ..]`"],
    );
}
