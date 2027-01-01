//! A type argument is the type its value has.

use crate::{prints, refuses};

#[test]
fn of_arithmetic_on_two_signs() {
    prints(
        r#"
def id<T>(x: T): T {
    x
}

def main() {
    let a: u32 = 1
    let b: i32 = -5
    println(a + b)
    println(id(a + b))
}
"#,
        &["-4", "-4"],
    );
}

#[test]
fn of_a_field_given_arithmetic_on_two_signs() {
    prints(
        r#"
struct Bx<T> { v: T }

def main() {
    let a: u32 = 1
    let b: i32 = -5
    let c = Bx { v: a + b }
    println(c.v)
}
"#,
        &["-4"],
    );
}

#[test]
fn of_parameters_without_a_type() {
    prints(
        r#"
def show(x) {
    println(x)
}

def main() {
    let a: u32 = 1
    let b: i32 = -5
    show(a + b)
    let c: u8 = 50
    let d: i8 = -100
    show(c + d)
    show(a + 1)
    show(b - 7)
    show(1 - a)
    show(c + 300)
}
"#,
        &["-4", "-50", "2", "-12", "0", "350"],
    );
}

#[test]
fn of_unsigned_and_narrow_arithmetic() {
    prints(
        r#"
def id<T>(x: T): T {
    x
}

def main() {
    let a: u64 = 1
    let b: i64 = -5
    let c: u64 = 7
    println(c + a)
    println(id(c + a))
    let d: i8 = -5
    let e: u8 = 250
    println(id(e - d))
    println(id(d * e))
    println(id(e << 1))
    println(id((1 + 2) * e))
    println(id(300 - e))
}
"#,
        &["8", "8", "255", "-1250", "244", "750", "50"],
    );
}

#[test]
fn of_two_returns_that_meet_at_a_fraction() {
    prints(
        r#"
def pick(x, c: i64) {
    if c > 0 {
        return x
    }
    return 2.5
}

def main() {
    let a: i32 = 3
    println(pick(a, 1))
    println(pick(a, 0))
}
"#,
        &["3", "2.5"],
    );
}

#[test]
fn of_two_returns_that_meet_at_a_wider_integer() {
    prints(
        r#"
def pick(x, y, c: i64) {
    if c > 0 {
        return x
    }
    return y
}

def main() {
    let a: i32 = -3
    let b: u32 = 4000000000
    println(pick(a, b, 1))
    println(pick(a, b, 0))
}
"#,
        &["-3", "4000000000"],
    );
}

#[test]
fn a_generic_literal_without_a_field() {
    refuses(
        r#"
struct Bx<T> { v: T, n: i64 }

def main() {
    let b = Bx { v: 1 }
    println(b.n)
}
"#,
        &["3:", "'Bx' is made without its field 'n'"],
    );
}

#[test]
fn a_generic_literal_with_an_unknown_field() {
    refuses(
        r#"
struct Bx<T> { v: T, n: i64 }

def main() {
    let b = Bx { v: 1, n: 2, zz: 3 }
    println(b.n)
}
"#,
        &["'Bx' has no field 'zz'"],
    );
}

#[test]
fn a_generic_literal_in_another_order() {
    prints(
        r#"
struct Bx<T> { v: T, n: i64 }

def main() {
    let b = Bx { n: 2, v: 1 }
    println(b.n * 10 + b.v)
}
"#,
        &["21"],
    );
}

#[test]
fn growth_through_an_optional_is_refused() {
    refuses(
        r#"
def f<T>(x: T, n: i64): i64 {
    if n == 0 {
        return 0
    }
    let y: ?T = Some(x)
    return f(y, n - 1)
}

def main() {
    println(f(1, 3))
}
"#,
        &["'f' uses itself with an ever larger type argument"],
    );
}

#[test]
fn growth_in_a_method_is_refused() {
    refuses(
        r#"
struct S { a: i64 }

impl S {
    def f<U>(self, x: U, n: i64): i64 {
        if n == 0 {
            return 0
        }
        let y: ?U = Some(x)
        return self.f(y, n - 1)
    }
}

def main() {
    let s = S { a: 1 }
    println(s.f(1, 3))
}
"#,
        &["'f' uses itself with an ever larger type argument"],
    );
}

#[test]
fn a_nested_type_is_not_growth() {
    prints(
        r#"
struct W<T> { v: T }

def id<T>(x: T): T {
    x
}

def main() {
    let w = id(W { v: W { v: W { v: id([1, 2]) } } })
    println(w.v.v.v[1])
}
"#,
        &["2"],
    );
}

#[test]
fn out_of_some_given_directly() {
    prints(
        r#"
def has<T>(o: ?T): i64 {
    match o {
        case Some(v) {
            return 1
        }
        case None {
            return 0
        }
    }
}

def main() {
    println(has(Some(3)))
}
"#,
        &["1"],
    );
}

#[test]
fn out_of_an_optional_variable() {
    prints(
        r#"
def has<T>(o: ?T): i64 {
    match o {
        case Some(v) {
            return 1
        }
        case None {
            return 0
        }
    }
}

def main() {
    let a: ?i64 = Some(3)
    println(has(a))
}
"#,
        &["1"],
    );
}

#[test]
fn out_of_some_given_to_a_field() {
    prints(
        r#"
struct W<T> { v: ?T }

def main() {
    let w = W { v: Some(4) }
    println(w.v ?? 9)
}
"#,
        &["4"],
    );
}

#[test]
fn out_of_some_beside_a_fallback() {
    prints(
        r#"
def first<T>(o: ?T, d: T): T {
    return o ?? d
}

def main() {
    println(first(Some(4), 7))
    println(first(Some("a"), "b"))
}
"#,
        &["4", "a"],
    );
}

#[test]
fn out_of_some_and_another_width() {
    prints(
        r#"
def first<T>(o: ?T, d: T): T {
    return o ?? d
}

def main() {
    let a: u32 = 9
    println(first(Some(4), a))
    println(first(None, a))
    let b: ?i64 = Some(4)
    println(first(b, 3))
}
"#,
        &["4", "9", "4"],
    );
}

#[test]
fn out_of_a_result() {
    prints(
        r#"
def okay<T, E>(o: Result<T, E>): i64 {
    match o {
        case Ok(v) {
            return 1
        }
        case Err(e) {
            return 0
        }
    }
}

def f(a: i64): Result<i64, String> {
    if a > 0 {
        return Ok(a)
    }
    return Err("x")
}

def main() {
    println(okay(f(1)))
    println(okay(f(0)))
}
"#,
        &["1", "0"],
    );
}

#[test]
fn of_a_conditional_of_two_widths() {
    prints(
        r#"
def id<T>(x: T): T {
    x
}

def main() {
    let a: u32 = 7
    let b: i32 = -3
    println(id(b if a > 0 else a))
    println(id(b if a > 9 else a))
}
"#,
        &["-3", "7"],
    );
}

#[test]
fn of_a_conditional_with_a_wide_literal() {
    prints(
        r#"
def id<T>(x: T): T {
    x
}

def main() {
    let a: i32 = 7
    println(id(a if a > 5 else 4000000000))
    println(id(a if a > 8 else 4000000000))
}
"#,
        &["7", "4000000000"],
    );
}
