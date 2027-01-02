//! What an async function gives is what awaiting it gives.

use crate::prints;

#[test]
fn main_runs_to_its_end() {
    prints(
        r#"
async def main() {
    println("hi")
}
"#,
        &["hi"],
    );
}

#[test]
fn main_awaits() {
    prints(
        r#"
async def add(a: i64, b: i64): i64 {
    return a + b
}

async def main() {
    let x = await add(2, 3)
    println(x)
}
"#,
        &["5"],
    );
}

#[test]
fn main_gives_zero() {
    prints(
        r#"
async def main(): i64 {
    println("z")
    return 0
}
"#,
        &["z"],
    );
}

#[test]
fn main_gives_a_negative_number() {
    prints(
        r#"
async def main(): i64 {
    println("z")
    return -5
}
"#,
        &["z"],
    );
}

#[test]
fn fractions_and_zeros() {
    prints(
        r#"
async def half(a: f64): f64 {
    return a / 2.0
}

async def zero(): i64 {
    return 0
}

async def main() {
    let x = await half(3.0)
    println(x)
    let y = await zero()
    println(y)
    let i = 0
    while i < 3 {
        println(await half(1.0 * i as f64))
        i = i + 1
    }
}
"#,
        &["1.5", "0", "0", "0.5", "1"],
    );
}

#[test]
fn every_kind_of_value() {
    prints(
        r#"
async def b(x: i64): bool {
    return x > 5
}

async def i(x: i32): i32 {
    return x - 10
}

async def s(x: String): String {
    return x
}

async def u(x: u64): u64 {
    return x
}

async def n() {
    println("n")
}

async def main() {
    println(await b(1))
    println(await b(9))
    println(await i(3))
    println(await s("hi"))
    println(await u(18446744073709551615))
    await n()
    let m: i64 = await u(0) as i64
    println(m)
}
"#,
        &[
            "false",
            "true",
            "-7",
            "hi",
            "18446744073709551615",
            "n",
            "0",
        ],
    );
}

#[test]
fn the_widest_unsigned_value() {
    prints(
        r#"
async def u(x: u64): u64 {
    return x
}

async def main() {
    println(await u(7))
    println(await u(18446744073709551615))
}
"#,
        &["7", "18446744073709551615"],
    );
}

#[test]
fn nothing() {
    prints(
        r#"
async def n() {
    println("n")
}

async def main() {
    println("a")
    await n()
    println("b")
}
"#,
        &["a", "n", "b"],
    );
}

#[test]
fn awaits_in_loops_and_branches() {
    prints(
        r#"
async def d(x: i64): i64 {
    return x * 2
}

async def main() {
    let t = await d(0)
    let n = 5
    let i = 0
    while i < 3 {
        let a = await d(i)
        let b = await d(a)
        if b > 3 {
            t = t + await d(b)
        } else {
            t = t - 1
        }
        n = a
        i = i + 1
    }
    for j in 0..3 {
        t = t + await d(j)
    }
    println(t)
    println(n)
}
"#,
        &["29", "4"],
    );
}

#[test]
fn an_await_in_a_loop() {
    prints(
        r#"
async def d(x: i64): i64 {
    return x * 2
}

async def main() {
    let t = 0
    let i = 0
    while i < 3 {
        t = t + await d(i)
        i = i + 1
    }
    println(t)
}
"#,
        &["6"],
    );
}

#[test]
fn an_await_in_a_branch() {
    prints(
        r#"
async def d(x: i64): i64 {
    return x * 2
}

async def main() {
    let t = 0
    let b = 5
    if b > 3 {
        t = t + await d(b)
    }
    println(t)
}
"#,
        &["10"],
    );
}

#[test]
fn an_await_in_a_branch_of_a_loop() {
    prints(
        r#"
async def d(x: i64): i64 {
    return x * 2
}

async def main() {
    let t = 0
    let i = 0
    while i < 3 {
        if i > 1 {
            t = t + await d(i)
        } else {
            t = t - 1
        }
        i = i + 1
    }
    println(t)
}
"#,
        &["2"],
    );
}

#[test]
fn two_awaits_in_a_loop() {
    prints(
        r#"
async def d(x: i64): i64 {
    return x * 2
}

async def main() {
    let t = 0
    let i = 0
    while i < 3 {
        let a = await d(i)
        let b = await d(a)
        t = t + a + b
        i = i + 1
    }
    println(t)
}
"#,
        &["18"],
    );
}

#[test]
fn an_await_in_a_counted_loop() {
    prints(
        r#"
async def d(x: i64): i64 {
    return x * 2
}

async def main() {
    let t = 0
    for j in 0..3 {
        t = t + await d(j)
    }
    println(t)
}
"#,
        &["6"],
    );
}

#[test]
fn an_awaited_value_kept_past_the_loop() {
    prints(
        r#"
async def d(x: i64): i64 {
    return x * 2
}

async def main() {
    let t = 0
    let n = 5
    let i = 0
    while i < 3 {
        let a = await d(i)
        n = a
        i = i + 1
    }
    println(n)
}
"#,
        &["4"],
    );
}

#[test]
fn awaits_in_two_loops() {
    prints(
        r#"
async def d(x: i64): i64 {
    return x * 2
}

async def main() {
    let t = 0
    let i = 0
    while i < 3 {
        t = t + await d(i)
        i = i + 1
    }
    let k = 0
    while k < 3 {
        t = t + await d(k)
        k = k + 1
    }
    println(t)
}
"#,
        &["12"],
    );
}

#[test]
fn an_await_in_the_other_branch_of_a_loop() {
    prints(
        r#"
async def d(x: i64): i64 {
    return x * 2
}

async def main() {
    let t = 0
    let i = 0
    while i < 3 {
        let a = await d(i)
        if a > 1 {
            t = t + 1
        } else {
            t = t + await d(a)
        }
        i = i + 1
    }
    println(t)
}
"#,
        &["2"],
    );
}

const WALK: &str = r#"
async def next(x: i64): i64 {
    return x + 1
}

async def walk(n: i64): i64 {
    let a = await next(n)
    let b = await next(a)
    return b
}
"#;

#[test]
fn a_function_with_two_waits_in_a_loop() {
    prints(
        &format!(
            "{WALK}{}",
            r#"
async def main() {
    println(await walk(7))
    let mut k: i64 = 1
    while k < 4 {
        println(await walk(k))
        k = k + 1
    }
}
"#
        ),
        &["9", "3", "4", "5"],
    );
}

#[test]
fn what_leads_to_a_wait_runs_once() {
    prints(
        &format!(
            "{WALK}{}",
            r#"
async def go(flag: bool): i64 {
    println("start")
    if flag {
        println("in")
        println(await walk(1))
    }
    println("end")
    return 0
}

async def main() {
    let a = await go(true)
    let b = await go(false)
}
"#
        ),
        &["start", "in", "3", "end", "start", "end"],
    );
}

#[test]
fn a_list_written_before_each_wait() {
    prints(
        &format!(
            "{WALK}{}",
            r#"
async def main() {
    let xs: List<i64> = []
    for k in [1, 2, 3] {
        xs.push(k)
        if k == 2 { continue }
        let got = await walk(k)
        xs.push(got * 10)
    }
    for x in xs { println(x) }
}
"#
        ),
        &["1", "30", "2", "3", "50"],
    );
}
