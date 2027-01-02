//! A slice of a list is a new list, and a slice of text is new text.

use crate::{prints, refuses, stops};

#[test]
fn of_a_list() {
    prints(
        r#"
def show(xs: List<i64>) {
    let mut line = ""
    for x in xs { line = f"{line}{x} " }
    println(f"{xs.len()}: {line}")
}

def main() {
    let xs: List<i64> = [10, 20, 30, 40]
    show(xs[0..2])
    show(xs[1..4])
    show(xs[0..4])
    show(xs[2..2])
    show(xs[4..4])
    show(xs[1..=2])
    show(xs[0..=3])
    let a = 1
    let b = 3
    show(xs[a..b])
    show(xs[a..xs.len()])
    show(xs[a + 1..b + 1])
    let none: List<i64> = []
    show(none[0..0])
    show([5][0..1])
}
"#,
        &[
            "2: 10 20 ",
            "3: 20 30 40 ",
            "4: 10 20 30 40 ",
            "0: ",
            "0: ",
            "2: 20 30 ",
            "4: 10 20 30 40 ",
            "2: 20 30 ",
            "3: 20 30 40 ",
            "2: 30 40 ",
            "0: ",
            "1: 5 ",
        ],
    );
}

#[test]
fn with_colons() {
    prints(
        r#"
def show(xs: List<i64>) {
    let mut line = ""
    for x in xs { line = f"{line}{x} " }
    println(f"{xs.len()}: {line}")
}

def main() {
    let xs: List<i64> = [0, 1, 2, 3, 4, 5, 6]
    show(xs[1:3])
    show(xs[5:])
    show(xs[:2])
    show(xs[1:6:2])
    show(xs[1::3])
    show(xs[:4:2])
    show(xs[::3])
    show(xs[::100])
    let s = "aé€😀b"
    println(s[1:3])
    println(s[3:])
    println(s[:2])
    println(s[0:5:2])
    println(s[1::2])
    println(s[:3:2])
    println(s[::4])
}
"#,
        &[
            "2: 1 2 ",
            "2: 5 6 ",
            "2: 0 1 ",
            "3: 1 3 5 ",
            "2: 1 4 ",
            "2: 0 2 ",
            "3: 0 3 6 ",
            "1: 0 ",
            "é€",
            "😀b",
            "aé",
            "a€b",
            "é😀",
            "a€",
            "ab",
        ],
    );
}

#[test]
fn is_a_list_of_its_own() {
    prints(
        r#"
def main() {
    let xs: List<i64> = [1, 2, 3]
    let ys = xs[0..2]
    ys[0] = 9
    ys.push(8)
    println(f"{xs[0]} {xs.len()} {ys[0]} {ys[2]} {ys.len()}")
    xs.clear()
    println(f"{ys[1]} {ys.len()}")
}
"#,
        &["1 3 9 8 3", "2 3"],
    );
}

#[test]
fn of_elements_of_every_kind() {
    prints(
        r#"
struct P { x: i64, name: String }

def main() {
    let ps = [P { x: 1, name: "a" }, P { x: 2, name: "b" }, P { x: 3, name: "c" }]
    for p in ps[1..3] { println(f"{p.x} {p.name}") }
    for s in ["é", "two", "€€"][1..3] { println(s) }
    let small: List<u8> = [1, 2, 255]
    for b in small[1..3] { println(b) }
    let fs: List<f32> = [0.5, 1.5, 2.5]
    for f in fs[0..2] { println(f) }
    let grid: List<List<i64>> = [[1], [2, 3]]
    println(grid[1..2][0][1])
}
"#,
        &["2 b", "3 c", "two", "€€", "2", "255", "0.5", "1.5", "3"],
    );
}

#[test]
fn of_text() {
    prints(
        r#"
def main() {
    let s = "aé€😀z"
    println(s[0..1])
    println(s[1..2])
    println(s[2..4])
    println(s[0..5])
    println(s[4..=4])
    println(f"[{s[2..2]}] [{s[5..5]}]")
    println(s[1..4].len())
    println(s[1..4][1..2])
    println(""[0..0].len())
    println(s[0..2] + s[3..5])
    println(s[0..1] == "a")
}
"#,
        &[
            "a",
            "é",
            "€😀",
            "aé€😀z",
            "z",
            "[] []",
            "3",
            "€",
            "0",
            "aé😀z",
            "true",
        ],
    );
}

#[test]
fn of_long_text() {
    prints(
        r#"
def main() {
    let mut s = "aé€😀"
    for i in range(0, 12) { s = s + s }
    let n = s.len()
    println(n)
    println(s[n - 3..n])
    println(s[8001..8004])
    let plain = "0123456789"
    let mut p = plain
    for i in range(0, 10) { p = p + p }
    println(p[5003..5008])
    let mut same = 0
    for i in range(0, 1000) { if s[i * 4..i * 4 + 4] == "aé€😀" { same = same + 1 } }
    println(same)
}
"#,
        &["16384", "é€😀", "é€😀", "34567", "1000"],
    );
}

#[test]
fn in_an_async_function_a_lambda_and_a_generic_function() {
    prints(
        r#"
async def rest(s: String): String {
    return s[1..s.len()]
}

def tail<T>(xs: List<T>): List<T> {
    return xs[1..xs.len()]
}

async def main() {
    println(await rest("aéb"))
    println(tail(["x", "y"])[0])
    println(tail([1, 2, 3]).len())
    let s = "hello"
    let first = def(n): s[0..n]
    println(first(2))
}
"#,
        &["éb", "y", "2", "he"],
    );
}

#[test]
fn past_the_end_of_a_list() {
    stops(
        r#"
def main() {
    let xs = [1, 2, 3]
    println(xs[0..3].len())
    println(xs[2..4].len())
}
"#,
        &["3"],
        &["list slice 2..4 is out of range: the list has 3 elements"],
    );
}

#[test]
fn past_the_end_of_a_list_with_its_last() {
    stops(
        r#"
def main() {
    let xs = [1, 2, 3]
    println(xs[0..=3].len())
}
"#,
        &[],
        &["list slice 0..=3 is out of range: the list has 3 elements"],
    );
}

#[test]
fn from_below_zero_of_a_list() {
    stops(
        r#"
def main() {
    let xs = [1, 2, 3]
    println(xs[-1..2].len())
}
"#,
        &[],
        &["list slice -1..2 is out of range: the list has 3 elements"],
    );
}

#[test]
fn a_list_slice_that_ends_before_it_starts() {
    stops(
        r#"
def main() {
    let xs = [1, 2, 3]
    println(xs[3..2].len())
}
"#,
        &[],
        &["list slice 3..2 ends before it starts: the list has 3 elements"],
    );
}

#[test]
fn past_the_end_of_text() {
    stops(
        r#"
def main() {
    let s = "é€"
    println(s[0..2])
    println(s[0..3])
}
"#,
        &["é€"],
        &["string slice 0..3 is out of range: the string has 2 characters"],
    );
}

#[test]
fn from_below_zero_of_text() {
    stops(
        r#"
def main() {
    println("é€"[-2..1])
}
"#,
        &[],
        &["string slice -2..1 is out of range: the string has 2 characters"],
    );
}

#[test]
fn a_text_slice_that_ends_before_it_starts() {
    stops(
        r#"
def main() {
    println("é€"[2..1])
}
"#,
        &[],
        &["string slice 2..1 ends before it starts: the string has 2 characters"],
    );
}

#[test]
fn from_past_the_end_of_empty_text() {
    stops(
        r#"
def main() {
    println(""[1..1])
}
"#,
        &[],
        &["string slice 1..1 is out of range: the string has 0 characters"],
    );
}

#[test]
fn past_a_signed_word() {
    stops(
        r#"
def main() {
    let n: u64 = 18446744073709551615
    println("ab"[0..n])
}
"#,
        &[],
        &["string slice 0..18446744073709551615 is out of range: the string has 2 characters"],
    );
}

#[test]
fn a_step_of_nothing() {
    stops(
        r#"
def main() {
    let xs = [1, 2, 3]
    let step = 0
    println(xs[0:3:step].len())
}
"#,
        &[],
        &["slice step 0 is not a positive number"],
    );
}

#[test]
fn of_a_number() {
    refuses(
        r#"
def main() {
    let n: i64 = 5
    println(n[0..1])
}
"#,
        &["a value of type i64 has no elements"],
    );
}

#[test]
fn is_not_written_to() {
    refuses(
        r#"
def main() {
    let xs = [1, 2, 3]
    xs[0..2] = [7, 8]
    println(xs[0])
}
"#,
        &["a slice cannot be assigned to"],
    );
}
