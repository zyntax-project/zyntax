//! Elements and branches of unlike types meet at one that holds them all,
//! or are refused.

use crate::{prints, refuses};

#[test]
fn a_wider_integer_second() {
    prints(
        r#"
def main() {
    let a: u8 = 1
    let b: i32 = 300
    println([a, b][1])
}
"#,
        &["300"],
    );
}

#[test]
fn a_negative_integer_second() {
    prints(
        r#"
def main() {
    let a: u32 = 1
    let b: i32 = -5
    println([a, b][1])
}
"#,
        &["-5"],
    );
}

#[test]
fn a_fraction_second() {
    prints(
        r#"
def main() {
    let xs = [1, 2.5]
    println(xs.len())
    println(xs[1])
    println(xs[0])
}
"#,
        &["2", "2.5", "1"],
    );
}

#[test]
fn a_literal_too_wide_for_the_first() {
    prints(
        r#"
def main() {
    let a: i32 = 3
    let xs = [1, a, 5000000000]
    println(xs[2])
}
"#,
        &["5000000000"],
    );
}

#[test]
fn mixes_of_variables_and_literals() {
    prints(
        r#"
def main() {
    let a: f32 = 1.5
    let b = 3
    let xs = [b, a]
    println(xs[0])
    println(xs[1])
    let ys = [[1], [2.5]]
    println(ys[1][0])
    let c: u8 = 1
    let zs = [c, 300, 2]
    println(zs[1] + zs[2])
}
"#,
        &["3", "1.5", "2.5", "302"],
    );
}

#[test]
fn a_bool_among_integers() {
    refuses(
        r#"
def main() {
    let xs = [1, true]
    println(xs[1])
}
"#,
        &["this element is of type bool after one of type i64"],
    );
}

#[test]
fn the_widest_unsigned_beside_a_signed() {
    refuses(
        r#"
def main() {
    let a: u64 = 1
    let b: i64 = -1
    let xs = [a, b]
    println(xs[1])
}
"#,
        &["this element is of type i64 after one of type u64"],
    );
}

#[test]
fn branches_of_two_kinds() {
    prints(
        r#"
def main() {
    let a: f32 = 1.5
    let c = 1
    let x = a if c > 0 else 2.25
    println(x)
    let y = 2 if c > 1 else a
    println(y)
    let z = 1 if c > 0 else 2.5
    println(z)
}
"#,
        &["1.5", "1.5", "1"],
    );
}

#[test]
fn an_unsigned_integer_as_a_fraction() {
    prints(
        r#"
def main() {
    let b: u64 = 18446744073709551615
    println(b as f64)
    let c: u32 = 4294967295
    println(c as f64)
    let d: f64 = 18446744073709549568.0
    println(d as u64)
}
"#,
        &["18446744073709552000", "4294967295", "18446744073709549568"],
    );
}

#[test]
fn narrow_fields_before_wider_ones() {
    prints(
        r#"
struct A { a: u32, b: i64 }
struct B { a: u8, b: u32, c: bool, d: i16, e: f64 }

def main() {
    let mut xs: List<A> = []
    for i in range(0, 20) { xs.push(A { a: 7, b: i * 5000000000 }) }
    println(f"{xs[3].a} {xs[3].b} {xs[19].b}")
    let ys = [B { a: 1, b: 2, c: true, d: -3, e: 4.5 }, B { a: 5, b: 6, c: false, d: 7, e: -8.25 }]
    println(f"{ys[0].a} {ys[0].b} {ys[0].c} {ys[0].d} {ys[0].e}")
    println(f"{ys[1].a} {ys[1].b} {ys[1].c} {ys[1].d} {ys[1].e}")
}
"#,
        &[
            "7 15000000000 95000000000",
            "1 2 true -3 4.5",
            "5 6 false 7 -8.25",
        ],
    );
}
