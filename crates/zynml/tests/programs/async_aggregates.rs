//! Structs, tuples, enums and lists go into an async function, over an
//! await and out again whole.

use crate::prints;

#[test]
fn a_struct_comes_out() {
    prints(
        r#"
struct P { x: i64, y: f64, z: u8 }
async def mk(a: i64): P { return P { x: a, y: 0.5, z: 255 } }
async def main() {
    let p = await mk(-9)
    println(p.x)
    println(p.y)
    println(p.z)
}
"#,
        &["-9", "0.5", "255"],
    );
}

#[test]
fn a_struct_goes_in() {
    prints(
        r#"
struct P { x: i64, y: f64 }
async def f(p: P, k: i64): f64 { return p.y * (p.x + k) as f64 }
async def main() {
    let p = P { x: 3, y: 0.5 }
    println(await f(p, 1))
    println(await f(P { x: 4, y: 2.0 }, 0))
}
"#,
        &["2", "8"],
    );
}

#[test]
fn a_struct_of_one_field() {
    prints(
        r#"
struct W { v: i64 }
async def mk(n: i64): W { return W { v: n } }
async def main() {
    let a = await mk(7)
    let b = await mk(-2)
    println(a.v * 10 + b.v)
}
"#,
        &["68"],
    );
}

#[test]
fn a_tuple_comes_out() {
    prints(
        r#"
async def f(n: i64): (i64, f64) { return (n, n as f64 / 2.0) }
async def main() {
    let (a, b) = await f(5)
    println(a)
    println(b)
}
"#,
        &["5", "2.5"],
    );
}

#[test]
fn a_tuple_goes_in() {
    prints(
        r#"
async def f(t: (i64, f64, bool)): f64 {
    let (a, b, c) = t
    if c { return a as f64 + b }
    return b
}
async def main() {
    println(await f((2, 0.25, true)))
    println(await f((2, 0.25, false)))
}
"#,
        &["2.25", "0.25"],
    );
}

#[test]
fn an_enum_goes_round_a_loop() {
    prints(
        r#"
enum S { Go(i64, f64), Stop }
async def next(s: S): S {
    match s {
        case S::Go(n, f) {
            if n > 2 { return S::Stop }
            return S::Go(n + 1, f + 0.5)
        }
        case S::Stop { return S::Stop }
    }
}
async def main() {
    let mut s = S::Go(0, 0.0)
    let mut total: f64 = 0.0
    for i in 0..6 {
        s = await next(s)
        match s {
            case S::Go(n, f) { total = total + f * n as f64 }
            case S::Stop { total = total + 100.0 }
        }
    }
    println(total)
}
"#,
        &["307"],
    );
}

#[test]
fn an_optional_comes_out() {
    prints(
        r#"
async def find(n: i64): ?i64 {
    if n > 3 { return Some(n * 2) }
    return None
}
async def main() {
    let a = await find(5)
    let b = await find(1)
    println(a ?? -1)
    println(b ?? -1)
}
"#,
        &["10", "-1"],
    );
}

#[test]
fn a_result_comes_out() {
    prints(
        r#"
async def f(n: i64): Result<i64, String> {
    if n < 0 { return Err("neg") }
    return Ok(n + 1)
}
async def main() {
    for i in 0..2 {
        match await f(i - 1) {
            case Ok(v) { println(v) }
            case Err(e) { println(e) }
        }
    }
}
"#,
        &["neg", "1"],
    );
}

#[test]
fn a_list_grows_over_an_await() {
    prints(
        r#"
async def one(): i64 { return 1 }
async def main() {
    let xs: List<i64> = [5, 6]
    let ys = xs
    let k = await one()
    xs.push(k)
    let j = await one()
    ys.push(j + 1)
    println(xs.len())
    println(xs[2] * 10 + xs[3])
    println(ys[0])
}
"#,
        &["4", "12", "5"],
    );
}

#[test]
fn each_pass_of_a_loop_has_a_list_of_its_own() {
    prints(
        r#"
async def last(xs: List<i64>): i64 {
    xs.push(9)
    return xs[xs.len() - 1] * 100 + xs.len()
}
async def main() {
    let mut s: i64 = 0
    for i in 0..3 {
        let xs: List<i64> = [i]
        let r = await last(xs)
        s = s + r + xs.len() * 10000 + xs[0]
    }
    println(s)
}
"#,
        &["62709"],
    );
}

#[test]
fn a_list_of_structs_comes_out() {
    prints(
        r#"
struct P { a: u8, b: i64 }
async def mk(n: i64): List<P> {
    let ps: List<P> = []
    for i in 0..n { ps.push(P { a: (i * 100) as u8, b: -i }) }
    return ps
}
async def main() {
    let ps = await mk(4)
    let qs = await mk(1)
    println(ps.len() * 10 + qs.len())
    println(ps[3].a)
    println(ps[3].b)
}
"#,
        &["41", "44", "-3"],
    );
}

#[test]
fn a_struct_holds_its_list() {
    prints(
        r#"
struct P { x: i64, xs: List<i64> }
async def fill(p: P, n: i64): i64 {
    for i in 0..n { p.xs.push(i * p.x) }
    return p.xs.len()
}
async def main() {
    let p = P { x: 3, xs: [] }
    let a = await fill(p, 2)
    let b = await fill(p, 3)
    println(a * 10 + b)
    println(p.xs[4])
    println(p.xs[1])
}
"#,
        &["25", "6", "3"],
    );
}

#[test]
fn a_struct_is_chosen_by_a_branch() {
    prints(
        r#"
struct P { x: i64, y: f64 }
async def go(n: i64): i64 { return n + 1 }
async def pick(b: bool): P {
    let mut p = P { x: 1, y: 1.5 }
    if b { p = P { x: 2, y: 2.5 } }
    let k = await go(10)
    return P { x: p.x + k, y: p.y }
}
async def main() {
    let a = await pick(true)
    let b = await pick(false)
    println(a.x)
    println(a.y)
    println(b.x)
    println(b.y)
}
"#,
        &["13", "2.5", "12", "1.5"],
    );
}

#[test]
fn two_structs_change_places() {
    prints(
        r#"
struct P { x: i64, y: i64 }
async def n(): i64 { return 1 }
async def main() {
    let mut a = P { x: 1, y: 2 }
    let mut b = P { x: 30, y: 40 }
    for i in 0..3 {
        let t = a
        a = b
        b = t
        let k = await n()
        a = P { x: a.x + k, y: a.y }
    }
    println(a.x * 1000 + a.y)
    println(b.x * 1000 + b.y)
}
"#,
        &["32040", "2002"],
    );
}

#[test]
fn a_field_is_assigned_over_an_await() {
    prints(
        r#"
struct P { x: i64, y: u8 }
async def n(i: i64): i64 { return i }
async def main() {
    let mut p = P { x: 0, y: 250 }
    for i in 0..4 {
        p.x = p.x + await n(i)
        p.y = p.y + 2
    }
    println(p.x)
    println(p.y)
}
"#,
        &["6", "2"],
    );
}

#[test]
fn an_async_function_awaits_another() {
    prints(
        r#"
struct P { x: i64, y: f64 }
async def a(p: P): P { return P { x: p.x + 1, y: p.y * 2.0 } }
async def b(p: P): P {
    let q = await a(p)
    let r = await a(q)
    return P { x: r.x * 10 + p.x, y: r.y + q.y }
}
async def main() {
    let r = await b(P { x: 3, y: 0.25 })
    println(r.x)
    println(r.y)
}
"#,
        &["53", "1.5"],
    );
}

#[test]
fn a_wide_integer() {
    prints(
        r#"
async def sq(x: i128): i128 { return x * x }
async def main() {
    let a: i128 = 4000000000000
    let b = await sq(a)
    println((b / 1000000000000) as i64)
    let c = await sq(3)
    println((b / a + c) as i64)
}
"#,
        &["16000000000000", "4000000000009"],
    );
}

#[test]
fn a_narrow_float() {
    prints(
        r#"
async def half(x: f32): f32 { return x / 2.0 }
async def main() {
    let a: f32 = 5.0
    let b = await half(a)
    println(b as f64)
    let c = await half(b)
    println((b + c + a) as f64)
}
"#,
        &["2.5", "8.75"],
    );
}

#[test]
fn floats_live_over_an_await() {
    prints(
        r#"
async def n(): i64 { return 1 }
async def main() {
    let a = 2.5
    let mut t: f64 = 0.25
    for i in 0..3 {
        let k = await n()
        t = t + a * k as f64
    }
    println(t)
    println(a)
}
"#,
        &["7.75", "2.5"],
    );
}

#[test]
fn narrow_values_live_over_an_await() {
    prints(
        r#"
async def n(): i64 { return 1 }
async def main() {
    let a: i8 = -3
    let b: u8 = 250
    let c: f32 = 0.75
    let d: bool = true
    let e: i32 = -70000
    let k = await n()
    println(a)
    println(b)
    println(c as f64)
    println(d)
    println(e)
    println(k)
}
"#,
        &["-3", "250", "0.75", "true", "-70000", "1"],
    );
}

#[test]
fn a_narrow_float_over_an_effect() {
    prints(
        r#"
effect Ask { def ask(n: f32): f32 }
handler H for Ask { def ask(n: f32): f32 { return n * 2.0 } }
@effect(Ask)
def f(x: f32): f32 {
    let a = ask(x)
    let b = ask(a)
    return b + x
}
def main() { println(f(1.5) as f64) }
"#,
        &["7.5"],
    );
}

#[test]
fn strings_in_a_struct() {
    prints(
        r#"
struct S { name: String, n: i64 }
async def greet(s: S): String { return f"{s.name}-{s.n}" }
async def main() {
    let s = S { name: "ab", n: 3 }
    let t = await greet(s)
    println(t)
    println(s.name)
    let u = await greet(S { name: t, n: -1 })
    println(u)
}
"#,
        &["ab-3", "ab", "ab-3--1"],
    );
}

#[test]
fn a_return_before_the_end() {
    prints(
        r#"
struct P { x: i64, y: i64 }
async def one(): i64 { return 1 }
async def f(n: i64): P {
    if n < 0 { return P { x: -1, y: n } }
    let p = P { x: n, y: n * n }
    for i in 0..10 {
        let k = await one()
        if i * k == n { return P { x: i, y: p.y + 1 } }
    }
    return p
}
async def main() {
    let a = await f(-4)
    let b = await f(3)
    let c = await f(20)
    println(a.x * 100 + a.y)
    println(b.x * 100 + b.y)
    println(c.x * 100 + c.y)
}
"#,
        &["-104", "310", "2400"],
    );
}

#[test]
fn a_struct_lives_over_an_effect() {
    prints(
        r#"
struct P { x: i64, y: f64 }
effect Ask { def ask(n: i64): i64 }
handler H for Ask { def ask(n: i64): i64 { return n + 1 } }
@effect(Ask)
def f(p: P): P {
    let a = ask(p.x)
    let q = P { x: a, y: p.y + 1.0 }
    let b = ask(a)
    return P { x: q.x * 10 + b, y: q.y }
}
def main() {
    let r = f(P { x: 4, y: 0.5 })
    println(r.x)
    println(r.y)
}
"#,
        &["56", "1.5"],
    );
}
