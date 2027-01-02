//! Fields and integers of every width keep their places and their values.

use crate::prints;

#[test]
fn structs_of_narrow_structs_in_a_list() {
    prints(
        r#"
struct I { a: u8, b: i16 }
struct O { i: I, c: i8, d: I }
def main() {
    let mut o = O { i: I { a: 1, b: -2 }, c: -3, d: I { a: 250, b: 32767 } }
    o.i.b = -300
    println(o.i.a)
    println(o.i.b)
    println(o.c)
    println(o.d.a)
    println(o.d.b)
    let os: List<O> = [o, o]
    println(os[1].d.b)
    println(os[1].i.b)
}
"#,
        &["1", "-300", "-3", "250", "32767", "32767", "-300"],
    );
}

#[test]
fn narrow_fields_of_the_elements_of_a_list() {
    prints(
        r#"
struct T { a: i8, b: i32, c: u16, d: f32, e: bool, f: i64 }
def main() {
    let ts: List<T> = []
    for i in 0..3 { ts.push(T { a: -1, b: (i * -7) as i32, c: 65535, d: 0.5, e: i == 1, f: i }) }
    println(ts[2].a)
    println(ts[2].b)
    println(ts[2].c)
    println(ts[2].d as f64)
    println(ts[1].e)
    println(ts[2].e)
    println(ts[2].f)
}
"#,
        &["-1", "-14", "65535", "0.5", "true", "false", "2"],
    );
}

#[test]
fn a_struct_of_two_widths_in_a_list() {
    prints(
        r#"
struct R { a: u8, c: i16 }
def main() {
    let xs: List<R> = []
    for i in 0..3 { xs.push(R { a: (i * 60) as u8, c: (0 - i) as i16 }) }
    println(xs[2].a)
    println(xs[2].c)
    println(xs[1].c)
    println(xs.len())
}
"#,
        &["120", "-2", "-1", "3"],
    );
}

#[test]
fn a_mixed_struct_in_a_list() {
    prints(
        r#"
struct R { a: u8, b: f64, c: i16 }
def main() {
    let xs: List<R> = []
    for i in 0..5 { xs.push(R { a: (i * 60) as u8, b: i as f64 * 0.5, c: (0 - i) as i16 }) }
    let r = xs[4]
    println(r.a)
    println(r.b)
    println(r.c)
    println(xs[1].b + xs[3].b)
}
"#,
        &["240", "2", "-4", "2"],
    );
}

#[test]
fn integers_of_128_bits() {
    prints(
        r#"
def main() {
    let a: i128 = 9223372036854775807
    let b = a * a
    println(b > a)
    println((b / a) as i64)
    println(((b + a) / a) as u64)
}
"#,
        &["true", "9223372036854775807", "9223372036854775808"],
    );
}

#[test]
fn integers_of_128_bits_through_a_function() {
    prints(
        r#"
def f(a: i128, b: i128): i128 { return a * b + 1 }
def main() {
    println(f(4000000000, -4000000000) as i64)
    println((f(4000000000000, 4000000000000) / 1000000000000) as i64)
}
"#,
        &["2446744073709551617", "16000000000000"],
    );
}

#[test]
fn more_integers_of_128_bits() {
    prints(
        r#"
def main() {
    let a: i128 = 5
    let b = a * a
    println(b as i64)
    println(b > a)
    let c: i128 = 9223372036854775807
    let d = c + c
    println((d / c) as i64)
    println((d >> 1) as i64)
    println((c * c) > c)
}
"#,
        &["25", "true", "2", "9223372036854775807", "true"],
    );
}

#[test]
fn an_unsigned_integer_of_128_bits() {
    prints(
        r#"
def f(a: u128, b: u128): u128 { return a / b }
def g(a: u128, b: u128): u128 { return a % b }
def main() {
    let mut x: u128 = 1
    for i in 0..127 { x = x * 2 }
    println(x > 0)
    println((f(x, 1000000000000000000) >> 60) as i64)
    println(g(x, 1000000007) as i64)
}
"#,
        &["true", "147", "639816142"],
    );
}

#[test]
fn arguments_of_128_bits() {
    prints(
        r#"
def g(a: i128, n: i64, b: u128, c: i128): i128 {
    if n == 0 { return a + c + b as i128 }
    return g(a * 3, n - 1, b + 1, c - 1)
}
def main() {
    println((g(1000000000000, 30, 5, 7) % 1000000007) as i64)
    println((g(1, 60, 5, 7) / 1000000000000) as i64)
}
"#,
        &["426122417", "42391158275216203"],
    );
}

#[test]
fn constants_of_128_bits() {
    prints(
        r#"
def main() {
    let mut a: i128 = 1
    for i in 0..100 { a = a * 2 }
    let b: i128 = 1000000007
    println((a % b) as i64)
    println((a >> 98) as i64)
    println(a > 5)
    println((0 - a) < -5)
    let u: u128 = 7
    let w = (0 as u128) - u
    println((w / 3 >> 100) as i64)
    println((w % 10) as i64)
}
"#,
        &["976371285", "4", "true", "true", "89478485", "9"],
    );
}

#[test]
fn many_divisions_of_128_bits() {
    prints(
        r#"
def step(x: i128, i: i64): i128 { return x * 6364136223846793005 + 1442695040888963407 + i as i128 }
def main() {
    let mut x: i128 = 1
    let mut t: i64 = 0
    for i in 0..300000 {
        x = step(x, i)
        t = t + (x % 1000003) as i64
    }
    println(t)
    println((x / 1000000000000000000) as i64)
}
"#,
        &["-374946794", "-138427925286286668"],
    );
}
