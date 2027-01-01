//! A fiber is made from its arguments and yields values of its type.

use crate::{prints, refuses};

#[test]
fn a_parameter() {
    prints(
        r#"
fiber def gen(n: i64): i64 {
    let i = 0
    while i < n {
        yield i * 10
        i = i + 1
    }
}

def main() {
    let g = gen(3)
    while let Some(v) = g.next() { println(v) }
}
"#,
        &["0", "10", "20"],
    );
}

#[test]
fn parameters_of_several_kinds() {
    prints(
        r#"
fiber def gen(a: i64, s: String, f: f64): i64 {
    println(s)
    println(f)
    yield a
    yield a + 1
}

def main() {
    let g = gen(7, "yo", 1.5)
    while let Some(v) = g.next() { println(v) }
}
"#,
        &["yo", "1.5", "7", "8"],
    );
}

#[test]
fn fractions() {
    prints(
        r#"
fiber def gen(): f64 {
    yield 1.5
    yield 2.25
}

def main() {
    let g = gen()
    while let Some(v) = g.next() { println(v) }
}
"#,
        &["1.5", "2.25"],
    );
}

#[test]
fn made_by_another_function() {
    prints(
        r#"
fiber def gen(xs: List<i64>, k: i64): i64 {
    let i = 0
    while i < xs.len() {
        yield xs[i] * k
        i = i + 1
    }
}

def mk(k: i64): Fiber<i64> {
    return gen([1, 2, 3], k)
}

def clob(a: i64): i64 {
    let q = [9, 9, 9, a]
    return q[3]
}

def main() {
    let g = mk(10)
    clob(4)
    while let Some(v) = g.next() { println(v) }
}
"#,
        &["10", "20", "30"],
    );
}

#[test]
fn strings() {
    prints(
        r#"
fiber def gen(n: i64): String {
    let i = 0
    while i < n {
        yield f"s{i}"
        i = i + 1
    }
}

def main() {
    let g = gen(2)
    while let Some(v) = g.next() { println(v) }
}
"#,
        &["s0", "s1"],
    );
}

#[test]
fn the_widest_integers() {
    prints(
        r#"
fiber def gen(): i64 {
    yield 9223372036854775807
    yield -9223372036854775807
}

def main() {
    let g = gen()
    while let Some(v) = g.next() { println(v) }
}
"#,
        &["9223372036854775807", "-9223372036854775807"],
    );
}

#[test]
fn the_widest_unsigned_integer() {
    prints(
        r#"
fiber def gen(): u64 {
    yield 18446744073709551615
}

def main() {
    let g = gen()
    while let Some(v) = g.next() { println(v) }
}
"#,
        &["18446744073709551615"],
    );
}

#[test]
fn bools() {
    prints(
        r#"
fiber def gen(): bool {
    yield true
    yield false
}

def main() {
    let g = gen()
    while let Some(v) = g.next() { println(v) }
}
"#,
        &["true", "false"],
    );
}

#[test]
fn narrow_fractions() {
    prints(
        r#"
fiber def gen(a: f32): f32 {
    yield a
    yield 2.5
}

def main() {
    let g = gen(1.25)
    while let Some(v) = g.next() { println(v) }
}
"#,
        &["1.25", "2.5"],
    );
}

#[test]
fn bytes() {
    prints(
        r#"
fiber def gen(a: u8): u8 {
    yield a
    yield 7
}

def main() {
    let g = gen(200)
    while let Some(v) = g.next() { println(v) }
}
"#,
        &["200", "7"],
    );
}

#[test]
fn structs() {
    prints(
        r#"
struct P { x: i64, y: f64, z: i64 }

fiber def gen(p: P): P {
    let i = 0
    while i < 3 {
        yield P { x: p.x + i, y: p.y, z: i }
        i = i + 1
    }
}

def main() {
    let g = gen(P { x: 5, y: 1.5, z: 0 })
    while let Some(v) = g.next() { println(v.x * 10 + v.z)  println(v.y) }
}
"#,
        &["50", "1.5", "61", "1.5", "72", "1.5"],
    );
}

#[test]
fn tuples() {
    prints(
        r#"
fiber def gen(): (i64, f64) {
    yield (1, 2.5)
    yield (3, 4.5)
}

def main() {
    let g = gen()
    while let Some(v) = g.next() { let (a, b) = v  println(a)  println(b) }
}
"#,
        &["1", "2.5", "3", "4.5"],
    );
}

#[test]
fn lists() {
    prints(
        r#"
fiber def gen(): List<i64> {
    yield [1, 2]
    yield [3]
}

def main() {
    let g = gen()
    while let Some(v) = g.next() { println(v.len() * 10 + v[0]) }
}
"#,
        &["21", "13"],
    );
}

#[test]
fn optionals() {
    prints(
        r#"
fiber def gen(): ?i64 {
    yield Some(1)
    yield None
}

def main() {
    let g = gen()
    while let Some(v) = g.next() { println(v ?? 9) }
}
"#,
        &["1", "9"],
    );
}

#[test]
fn of_no_declared_type() {
    prints(
        r#"
fiber def gen(n: i64) {
    yield 4
    yield n
}

def main() {
    let g = gen(6)
    while let Some(v) = g.next() { println(v) }
}
"#,
        &["4", "6"],
    );
}

#[test]
fn made_with_too_few_arguments() {
    refuses(
        r#"
fiber def gen(n: i64): i64 {
    yield n
}

def main() {
    let g = gen()
    while let Some(v) = g.next() { println(v) }
}
"#,
        &["the fiber 'gen' takes 1 argument(s) and is made with 0"],
    );
}

#[test]
fn two_at_once() {
    prints(
        r#"
fiber def gen(n: i64): i64 {
    yield n
    yield n + 1
}

def main() {
    let g = gen(1)
    let h = gen(10)
    println((g.next() ?? 0) + (h.next() ?? 0))
    println((h.next() ?? 0) * (g.next() ?? 0))
    println(g.next() ?? 77)
}
"#,
        &["11", "22", "77"],
    );
}

#[test]
fn a_value_of_another_type() {
    refuses(
        r#"
fiber def gen(): i64 {
    yield "x"
}

def main() {
    let g = gen()
    while let Some(v) = g.next() { println(v) }
}
"#,
        &["what the fiber yields is i64, but is given a value of type String"],
    );
}

#[test]
fn many_in_a_loop() {
    prints(
        r#"
fiber def gen(n: i64): i64 {
    yield n
}

def main() {
    let i = 0
    let s = 0
    while i < 2000 {
        let g = gen(i)
        s = s + (g.next() ?? 0)
        i = i + 1
    }
    println(s)
}
"#,
        &["1999000"],
    );
}
