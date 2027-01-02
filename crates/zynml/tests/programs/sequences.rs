//! Positions, loops and slices together: lists that change, lists that are
//! let go, and tests of positions the optimizer moves.

use crate::{prints, refuses, stops};

#[test]
fn a_position_that_stays_the_same_in_a_loop() {
    stops(
        r#"
def sum(xs: List<i64>, k: i64, n: i64): i64 {
    let mut t: i64 = 0
    for i in range(0, n) { t = t + xs[k] }
    return t
}

def main() {
    let xs: List<i64> = [1, 2, 3]
    println(sum(xs, 2, 1000))
    println(sum(xs, 1000000000000, 0))
    println(sum(xs, 0 - 1000000000000, 0))
    println(sum(xs, 1000000000000, 1))
}
"#,
        &["3000", "0", "0"],
        &["list index 1000000000000 is out of range: the list has 3 elements"],
    );
}

#[test]
fn a_position_in_an_empty_list_in_a_loop() {
    stops(
        r#"
def sum(xs: List<i64>, k: i64, n: i64): i64 {
    let mut t: i64 = 0
    for i in range(0, n) { t = t + xs[k] }
    return t
}

def main() {
    let none: List<i64> = []
    println(sum(none, 0, 0))
    println(sum(none, 0, 5))
}
"#,
        &["0"],
        &["list index 0 is out of range: the list has 0 elements"],
    );
}

#[test]
fn a_column_that_stays_the_same_in_two_loops() {
    stops(
        r#"
def at(grid: List<List<i64>>, r: i64, c: i64, n: i64): i64 {
    let mut t: i64 = 0
    for i in range(0, n) {
        for j in range(0, n) { t = t + grid[r][c] }
    }
    return t
}

def main() {
    let grid: List<List<i64>> = [[1, 2], [3]]
    println(at(grid, 0, 1, 10))
    println(at(grid, 500000000000, 0, 0))
    println(at(grid, 1, 500000000000, 0))
    println(at(grid, 1, 1, 2))
}
"#,
        &["200", "0", "0"],
        &["list index 1 is out of range: the list has 1 element"],
    );
}

#[test]
fn a_row_that_stays_the_same_in_two_loops() {
    stops(
        r#"
def at(grid: List<List<i64>>, r: i64, c: i64, n: i64): i64 {
    let mut t: i64 = 0
    for i in range(0, n) {
        for j in range(0, n) { t = t + grid[r][c] }
    }
    return t
}

def main() {
    let grid: List<List<i64>> = [[1, 2], [3]]
    println(at(grid, 1, 0, 3))
    println(at(grid, 700000000000, 3, 2))
}
"#,
        &["27"],
        &["list index 700000000000 is out of range: the list has 2 elements"],
    );
}

#[test]
fn a_row_read_in_an_inner_loop() {
    stops(
        r#"
def dot(a: List<List<f64>>, r: i64, x: List<f64>, n: i64): f64 {
    let mut s = 0.0
    for j in range(0, n) { s = s + a[r][j] * x[j] }
    return s
}

def main() {
    let a: List<List<f64>> = [[1.0, 2.0], [3.0, 4.0]]
    let x: List<f64> = [10.0, 100.0]
    println(dot(a, 1, x, 2))
    println(dot(a, 9000000000, x, 0))
    println(dot(a, 1, x, 3))
}
"#,
        &["430", "0"],
        &["list index 2 is out of range: the list has 2 elements"],
    );
}

#[test]
fn a_field_of_an_element_that_stays_the_same() {
    stops(
        r#"
struct P { x: i64, name: String }
@reference
struct Q { x: i64, next: i64 }

def value(ps: List<P>, k: i64, n: i64): i64 {
    let mut t: i64 = 0
    for i in range(0, n) { t = t + ps[k].x }
    return t
}

def object(qs: List<Q>, k: i64, n: i64): i64 {
    let mut t: i64 = 0
    for i in range(0, n) { t = t + qs[k].x * qs[k].next }
    return t
}

def main() {
    let ps = [P { x: 4, name: "a" }, P { x: 5, name: "b" }]
    let qs = [Q { x: 6, next: 2 }, Q { x: 7, next: 3 }]
    println(value(ps, 1, 100))
    println(object(qs, 1, 100))
    println(value(ps, 800000000000, 0) + object(qs, 800000000000, 0))
    println(object(qs, 800000000000, 4))
}
"#,
        &["500", "2100", "0"],
        &["list index 800000000000 is out of range: the list has 2 elements"],
    );
}

#[test]
fn a_write_that_stays_the_same_in_a_loop() {
    stops(
        r#"
def put(xs: List<i64>, k: i64, n: i64) {
    for i in range(0, n) { xs[k] = xs[k] + i }
}

def main() {
    let xs: List<i64> = [1, 2, 3]
    put(xs, 1, 5)
    put(xs, 1000000000000, 0)
    println(f"{xs[0]} {xs[1]} {xs[2]}")
    put(xs, 0 - 1, 3)
    println("after")
}
"#,
        &["1 12 3"],
        &["list index -1 is out of range: the list has 3 elements"],
    );
}

#[test]
fn a_position_the_program_tests_in_a_loop() {
    prints(
        r#"
def signed(xs: List<i64>, k: i64, n: i64): i64 {
    let mut t: i64 = 0
    for i in range(0, n) {
        if k < xs.len() { t = t + xs[k] } else { t = t + 1 }
    }
    return t
}

def unsigned(xs: List<i64>, k: i64, n: i64): i64 {
    let mut t: i64 = 0
    for i in range(0, n) {
        if (k as u64) < (xs.len() as u64) { t = t + xs[k] }
    }
    return t
}

def drain(xs: List<i64>, k: i64): i64 {
    let mut t: i64 = 0
    while (k as u64) < (xs.len() as u64) {
        t = t + xs[k]
        xs.truncate(xs.len() - 1)
    }
    return t
}

def main() {
    println(signed([5, 6], 1, 3))
    println(signed([5, 6], 1000000000000, 4))
    println(unsigned([5, 6], 1, 3))
    println(unsigned([5, 6], 0 - 1000000000000, 4))
    println(drain([1, 2, 3, 4], 1))
    println(drain([1], 1000000000000))
}
"#,
        &["18", "4", "18", "0", "6", "0"],
    );
}

#[test]
fn a_narrow_position_that_stays_the_same() {
    stops(
        r#"
def sum(xs: List<u8>, a: i8, b: u64, n: i64): i64 {
    let mut t: i64 = 0
    for i in range(0, n) { t = t + (xs[a] as i64) + (xs[b] as i64) }
    return t
}

def main() {
    let xs: List<u8> = [250, 7]
    let far: u64 = 18446744073709551615
    println(sum(xs, 1, 0, 10))
    println(sum(xs, -7, far, 0))
    println(sum(xs, 1, far, 2))
}
"#,
        &["2570", "0"],
        &["list index 18446744073709551615 is out of range: the list has 2 elements"],
    );
}

#[test]
fn a_list_cut_while_it_is_counted_through() {
    stops(
        r#"
def main() {
    let xs: List<i64> = [1, 2, 3]
    for i in range(0, xs.len()) {
        println(xs[i])
        if i == 1 { xs.truncate(2) }
    }
}
"#,
        &["1", "2"],
        &["list index 2 is out of range: the list has 2 elements"],
    );
}

#[test]
fn the_shorter_of_two_lists() {
    stops(
        r#"
def dot(a: List<f64>, b: List<f64>, into: List<f64>): f64 {
    let mut t = 0.0
    for i in range(0, a.len()) {
        into[i] = a[i] * b[i]
        t = t + into[i]
    }
    return t
}

def main() {
    let a: List<f64> = []
    let b: List<f64> = []
    let c: List<f64> = []
    for i in range(0, 1000) {
        a.push(2.0)
        b.push(3.0)
        c.push(0.0)
    }
    println(dot(a, b, c))
    a.push(1.0)
    c.push(0.0)
    println(dot(a, b, c))
}
"#,
        &["6000"],
        &["list index 1000 is out of range: the list has 1000 elements"],
    );
}

#[test]
fn a_position_after_the_counter() {
    stops(
        r#"
def near(xs: List<i64>, lo: i64, hi: i64): i64 {
    let mut t: i64 = 0
    for i in range(lo, hi) { t = t + xs[i - 1] + xs[i + 1] }
    return t
}

def main() {
    println(near([1, 2, 3, 4, 5], 1, 4))
    println(near([1, 2, 3, 4, 5], 1, 5))
}
"#,
        &["18"],
        &["list index 5 is out of range: the list has 5 elements"],
    );
}

#[test]
fn a_position_before_the_counter() {
    stops(
        r#"
def near(xs: List<i64>, lo: i64, hi: i64): i64 {
    let mut t: i64 = 0
    for i in range(lo, hi) { t = t + xs[i - 1] + xs[i + 1] }
    return t
}

def main() {
    println(near([1, 2, 3, 4, 5], 1, 1))
    println(near([1, 2, 3, 4, 5], 0, 3))
}
"#,
        &["0"],
        &["list index -1 is out of range: the list has 5 elements"],
    );
}

#[test]
fn a_position_that_wraps() {
    stops(
        r#"
def main() {
    let xs: List<i64> = [1, 2]
    let k: i64 = 9223372036854775807
    println(xs[k + 2 - k])
}
"#,
        &[],
        &["list index 2 is out of range: the list has 2 elements"],
    );
}

#[test]
fn a_read_nothing_uses() {
    stops(
        r#"
def main() {
    let xs: List<i64> = [1, 2]
    println("before")
    let y = xs[7]
    println("after")
}
"#,
        &["before"],
        &["list index 7 is out of range: the list has 2 elements"],
    );
}

#[test]
fn a_literal_read_past_its_end() {
    stops(
        r#"
struct P { x: i64, y: f64 }

def main() {
    let ps = [P { x: 1, y: 1.5 }, P { x: 2, y: 2.5 }]
    println(ps[1].y)
    println(ps[2].x)
}
"#,
        &["2.5"],
        &["list index 2 is out of range: the list has 2 elements"],
    );
}

#[test]
fn a_struct_written_past_the_end() {
    stops(
        r#"
struct P { x: i64, name: String }

def main() {
    let ps = [P { x: 1, name: "a" }, P { x: 2, name: "b" }]
    ps[1] = P { x: 9, name: "c" }
    println(f"{ps[1].x} {ps[1].name} {ps[0].x}")
    ps[3] = ps[0]
    println("after")
}
"#,
        &["9 c 1"],
        &["list index 3 is out of range: the list has 2 elements"],
    );
}

#[test]
fn a_value_that_changes_the_list_it_goes_into() {
    stops(
        r#"
def grow(xs: List<i64>): i64 {
    xs.push(0)
    return 7
}

def cut(xs: List<i64>): i64 {
    xs.truncate(1)
    return 5
}

def main() {
    let xs: List<i64> = [1, 2, 3]
    xs[3] = grow(xs)
    println(f"{xs[3]} {xs.len()}")
    xs[2] = cut(xs)
    println("after")
}
"#,
        &["7 4"],
        &["list index 2 is out of range: the list has 1 element"],
    );
}

#[test]
fn a_position_that_changes_the_list() {
    stops(
        r#"
def cut(xs: List<i64>): i64 {
    xs.truncate(2)
    return 2
}

def main() {
    let xs: List<i64> = [1, 2, 3]
    println(xs[cut(xs)])
}
"#,
        &[],
        &["list index 2 is out of range: the list has 2 elements"],
    );
}

#[test]
fn a_bad_position_late_in_a_hot_loop() {
    stops(
        r#"
def main() {
    let xs: List<i64> = [0, 1, 2, 3, 4, 5, 6]
    let mut t: i64 = 0
    for i in range(0, 210000) { t = t + xs[i % 7] }
    println(t)
    let mut i: i64 = 0
    while i <= 210000 {
        let j = 7 if i == 210000 else i % 7
        t = t + xs[j]
        i = i + 1
    }
    println(t)
}
"#,
        &["630000"],
        &["list index 7 is out of range: the list has 7 elements"],
    );
}

#[test]
fn a_position_that_stays_the_same_in_a_hot_loop() {
    stops(
        r#"
def main() {
    let xs: List<i64> = [3, 4]
    let mut t: i64 = 0
    let mut k: i64 = 0
    while k < 3 {
        for i in range(0, 100000) { t = t + xs[k] }
        println(t)
        k = k + 1
    }
}
"#,
        &["300000", "700000"],
        &["list index 2 is out of range: the list has 2 elements"],
    );
}

#[test]
fn loops_over_numbers_of_every_width() {
    prints(
        r#"
def main() {
    let a: List<i16> = [-300, 300]
    for x in a { println(x) }
    let b: List<u16> = [65535]
    for x in b { println(x) }
    let c: List<u32> = [4294967295]
    for x in c { println(x) }
    let d: List<u64> = [18446744073709551615, 1]
    for x in d { println(x) }
    let e: List<i32> = [-2147483648]
    for x in e { println(x) }
    let f: List<f64> = [0.25, -4.0]
    for x in f { println(x * 2.0) }
}
"#,
        &[
            "-300",
            "300",
            "65535",
            "4294967295",
            "18446744073709551615",
            "1",
            "-2147483648",
            "0.5",
            "-8",
        ],
    );
}

#[test]
fn loops_over_tuples_and_options() {
    prints(
        r#"
def main() {
    let pairs = [(1, "a"), (2, "é")]
    for p in pairs {
        let (n, s) = p
        println(f"{n}{s}")
    }
    let some: List<?i64> = [Some(4), None, Some(6)]
    for o in some {
        match o {
            case Some(v) { println(v) }
            case None { println("none") }
        }
    }
}
"#,
        &["1a", "2é", "4", "none", "6"],
    );
}

#[test]
fn a_list_of_text_that_grows_in_its_loop() {
    prints(
        r#"
def main() {
    let names: List<String> = ["a"]
    for s in names {
        if names.len() < 6 { names.push(f"{s}{s}") }
        println(s.len())
    }
}
"#,
        &["1", "2", "4", "8", "16", "32"],
    );
}

#[test]
fn elements_outlive_their_list() {
    prints(
        r#"
struct P { x: i64, name: String }
@reference
struct Q { x: i64 }

def last(): String {
    let n = 3
    let xs = [f"é{n}", f"b{n + 1}"]
    let mut kept = ""
    for s in xs { kept = s }
    return kept
}

def main() {
    println(last())
    let n = 5
    let ps: List<P> = [P { x: 1, name: f"n{n}" }, P { x: 2, name: f"m{n}" }]
    for p in ps {
        ps.clear()
        ps.push(P { x: 9, name: "z" })
        println(f"{p.x}{p.name}")
    }
    let qs: List<Q> = [Q { x: 4 }]
    let mut held = Q { x: 0 }
    for q in qs {
        held = q
        qs.clear()
    }
    held.x = held.x + 1
    println(f"{held.x} {qs.len()}")
}
"#,
        &["b4", "1n5", "5 0"],
    );
}

#[test]
fn one_name_for_two_loops() {
    prints(
        r#"
def main() {
    for x in [1, 2] {
        for x in [7, 8] { println(x) }
        println(x)
    }
    let x = 5
    for x in [3] { println(x) }
    println(x)
    let xs = [4, 6]
    for xs in xs { println(xs) }
    println(xs.len())
}
"#,
        &["7", "8", "1", "7", "8", "2", "3", "5", "4", "6", "2"],
    );
}

#[test]
fn three_loops_with_ways_out() {
    prints(
        r#"
def main() {
    let mut line = ""
    for row in [[1, 2, 3], [4, 5], [6]] {
        for n in row {
            if n == 2 { continue }
            if n == 5 { break }
            for c in "abc" {
                if c == 'b' && n == 3 { break }
                if c == 'a' { continue }
                line = f"{line}{n}{c} "
            }
        }
        line = f"{line}| "
    }
    println(line)
}
"#,
        &["1b 1c | 4b 4c | 6b 6c | "],
    );
}

#[test]
fn leaving_a_function_from_two_loops() {
    prints(
        r#"
struct Hit { row: i64, text: String }

def find(grid: List<List<String>>, wanted: char): Hit {
    let mut r: i64 = 0
    for row in grid {
        for word in row {
            for c in word { if c == wanted { return Hit { row: r, text: word } } }
        }
        r = r + 1
    }
    return Hit { row: -1, text: "" }
}

def main() {
    let grid: List<List<String>> = [["ab", "cé"], [], ["x€", "y"]]
    for c in "é€q" {
        let hit = find(grid, c)
        println(f"{hit.row}[{hit.text}]")
    }
}
"#,
        &["0[cé]", "2[x€]", "-1[]"],
    );
}

#[test]
fn a_loop_in_a_method_and_a_match() {
    prints(
        r#"
enum Op { Add(List<i64>), Nothing }
struct Bag { items: List<i64> }

impl Bag {
    def total(self): i64 {
        let mut t: i64 = 0
        for x in self.items { t = t + x }
        return t
    }
}

def run(op: Op): i64 {
    let mut t: i64 = 0
    match op {
        case Add(xs) { for x in xs { t = t + x } }
        case Nothing { for c in "ab" { t = t - 1 } }
    }
    return t
}

def main() {
    println(Bag { items: [1, 2, 3] }.total())
    println(run(Op::Add([10, 20])))
    println(run(Op::Nothing))
}
"#,
        &["6", "30", "-2"],
    );
}

#[test]
fn loops_over_expressions() {
    prints(
        r#"
def main() {
    let xs: List<i64> = [1, 2, 3]
    let ys: List<i64> = [8]
    let flag = xs.len() > 5
    for x in (xs if flag else ys) { println(x) }
    for x in xs[1:] { println(x) }
    for c in "héy!"[1..3] { println(c) }
    for x in xs[0..xs.len()] { xs.push(x * 10) }
    println(f"{xs.len()} {xs[5]}")
}
"#,
        &["8", "2", "3", "é", "y", "6 30"],
    );
}

#[test]
fn a_loop_in_a_generic_function_over_every_element() {
    prints(
        r#"
struct P { x: i64 }

def count<T>(xs: List<T>): i64 {
    let mut n: i64 = 0
    for x in xs { n = n + 1 }
    return n
}

def middle<T>(xs: List<T>): List<T> {
    return xs[1..xs.len() - 1]
}

def second<T>(xs: List<T>): T {
    for x in middle(xs) { return x }
    return xs[0]
}

def main() {
    println(count([P { x: 1 }, P { x: 2 }]))
    println(second([P { x: 1 }, P { x: 2 }, P { x: 3 }]).x)
    println(second(["a", "é", "c"]))
    println(second([1.5, 2.5]))
    println(middle(middle([1, 2, 3, 4, 5]))[0])
    println(count(middle(['a', 'b'])))
}
"#,
        &["2", "2", "é", "1.5", "3", "0"],
    );
}

#[test]
fn lambdas_and_loops() {
    prints(
        r#"
def apply(f: (i64) => i64, n: i64): i64 {
    let mut t: i64 = 0
    for i in range(0, n) { t = t + f(i) }
    return t
}

def size(s: String): i64 {
    let mut n: i64 = 0
    for c in s { if c != ' ' { n = n + 1 } }
    return n
}

def main() {
    let xs: List<i64> = [5, 6, 7, 8]
    println(apply(def(i): xs[i], 4))
    println(apply(def(i): xs[i..i + 2][1], 3))
    let s = "a é b"
    println(apply(def(i): size(s[0..i]), 6))
    for x in xs[2..4] { println(apply(def(i): x * i, 3)) }
}
"#,
        &["26", "21", "9", "21", "24"],
    );
}

#[test]
fn loops_over_waits() {
    prints(
        r#"
async def next(x: i64): i64 {
    return x + 1
}

async def walk(name: String, xs: List<i64>): i64 {
    let mut t: i64 = 0
    for c in name {
        for x in xs[1:] {
            if x == 3 { continue }
            t = t * 10 + await next(x)
        }
        if c == 'é' { break }
        t = t + await next(c as i64)
    }
    return t
}

async def main() {
    println(await walk("aéz", [1, 2, 3, 4]))
    println(await walk("x", [0]))
    println(await walk("yy", [0]))
}
"#,
        &["13335", "121", "244"],
    );
}

#[test]
fn text_around_the_size_that_has_an_index() {
    prints(
        r#"
def repeated(part: String, n: i64): String {
    let mut s = ""
    for i in range(0, n) { s = s + part }
    return s
}

def main() {
    for n in [1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 129] {
        let s = repeated("é", n) + "z"
        let mut count: i64 = 0
        let mut sum: i64 = 0
        for c in s {
            count = count + 1
            sum = sum + (c as i64)
        }
        if count != n + 1 || sum != n * 233 + 122 { println(f"{n}: {count} {sum}") }
        for a in range(0, n + 2) {
            let part = s[a..n + 1]
            let mut left: i64 = 0
            for c in part { left = left + 1 }
            if left != n + 1 - a || part.len() != left { println(f"{n} {a}: {left}") }
            if left > 0 && part[left - 1] != 'z' { println(f"{n} {a} ends wrong") }
        }
    }
    println("done")
}
"#,
        &["done"],
    );
}

#[test]
fn text_with_marks_that_join() {
    prints(
        r#"
def main() {
    let s = "é👩‍💻"
    let mut n = 0
    for c in s { n = n + 1 }
    println(n)
    println(s.len())
}
"#,
        &["5", "5"],
    );
}

#[test]
fn text_given_up_in_its_loop() {
    prints(
        r#"
def main() {
    let n = 7
    let mut s = f"é{n}é{n}é{n}"
    let mut line = ""
    for c in s {
        s = f"{line}{c}"
        line = s
    }
    println(line)
}
"#,
        &["é7é7é7"],
    );
}

#[test]
fn slices_of_slices() {
    prints(
        r#"
def main() {
    let xs: List<i64> = [0, 1, 2, 3, 4, 5, 6, 7]
    println(xs[1..7][1..5][1..2][0])
    println(xs[1..7][1..5][2..2].len())
    println(xs[::2][1:][::2].len())
    let s = "aé€😀zñ"
    println(s[1..6][1..4][1..3])
    println(s[1..6][1..4][1..3][0])
    println(s[::2][1:])
}
"#,
        &["3", "0", "2", "😀z", "😀", "€z"],
    );
}

#[test]
fn slices_by_steps_of_every_kind() {
    prints(
        r#"
struct P { x: i64, name: String }
@reference
struct Q { x: i64 }
enum Shape { Dot, Line(i64) }

def size(s: Shape): i64 {
    match s {
        case Dot { return 0 }
        case Line(n) { return n }
    }
}

def main() {
    let ps = [P { x: 1, name: "a" }, P { x: 2, name: "b" }, P { x: 3, name: "é" }]
    for p in ps[::2] { println(f"{p.x}{p.name}") }
    for s in ["a", "b", "c", "d"][1::2] { println(s) }
    let small: List<i8> = [-1, 2, -3]
    for b in small[0:3:2] { println(b) }
    for b in [true, false, false][1:] { println(b) }
    for s in [Shape::Dot, Shape::Line(4), Shape::Line(5)][::2] { println(size(s)) }
    let qs = [Q { x: 1 }, Q { x: 2 }]
    let part = qs[1..2]
    let inner = part[0]
    inner.x = 8
    println(qs[1].x)
}
"#,
        &[
            "1a", "3é", "b", "d", "-1", "-3", "false", "false", "0", "5", "8",
        ],
    );
}

#[test]
fn a_slice_shares_only_what_is_inside() {
    prints(
        r#"
def main() {
    let grid: List<List<i64>> = [[1], [2, 3]]
    let part = grid[0..1]
    part[0].push(9)
    part.push([7])
    println(f"{grid[0].len()} {grid.len()} {part.len()}")
    grid.clear()
    println(f"{part[0][1]} {part[1][0]}")
}
"#,
        &["2 2 2", "9 7"],
    );
}

#[test]
fn bounds_are_worked_out_once_and_in_order() {
    prints(
        r#"
def said(n: i64): i64 {
    println(n)
    return n
}

def main() {
    println([1, 2, 3, 4][said(1)..said(3)].len())
    println("abcd"[said(0)..=said(2)])
}
"#,
        &["1", "3", "2", "0", "2", "abc"],
    );
}

#[test]
fn slices_in_a_hot_loop() {
    prints(
        r#"
def main() {
    let xs: List<i64> = [1, 2, 3, 4]
    let s = "aé€😀"
    let mut t: i64 = 0
    let mut same: i64 = 0
    for i in range(0, 20001) {
        let a = i % 3
        t = t + xs[a..a + 2][1]
        if s[a..a + 2][1] == s[a + 1] { same = same + 1 }
    }
    println(f"{t} {same}")
}
"#,
        &["60003 20001"],
    );
}

#[test]
fn steps_past_the_end() {
    prints(
        r#"
def main() {
    let far: i64 = 9223372036854775807
    println([4, 5, 6][1:3:far][0])
    println([4, 5, 6][1:3:far].len())
    println("aé€"[1:3:far])
    println([4, 5, 6][3:3:far].len())
}
"#,
        &["5", "1", "é", "0"],
    );
}

#[test]
fn a_slice_from_below_the_start() {
    stops(
        r#"
def cut(xs: List<i64>, a: i64, b: i64): i64 { return xs[a..b].len() }
def main() {
    println(cut([1, 2, 3], 3, 3))
    println(cut([1, 2, 3], -1, 0))
}
"#,
        &["0"],
        &["list slice -1..0 is out of range: the list has 3 elements"],
    );
}

#[test]
fn a_slice_one_past_the_end() {
    stops(
        r#"
def cut(xs: List<i64>, a: i64, b: i64): i64 { return xs[a..b].len() }
def main() {
    println(cut([1, 2, 3], 3, 3))
    println(cut([1, 2, 3], 0, 4))
}
"#,
        &["0"],
        &["list slice 0..4 is out of range: the list has 3 elements"],
    );
}

#[test]
fn an_empty_slice_past_the_end() {
    stops(
        r#"
def cut(xs: List<i64>, a: i64, b: i64): i64 { return xs[a..b].len() }
def main() {
    println(cut([1, 2, 3], 3, 3))
    println(cut([1, 2, 3], 4, 4))
}
"#,
        &["0"],
        &["list slice 4..4 is out of range: the list has 3 elements"],
    );
}

#[test]
fn a_slice_turned_round() {
    stops(
        r#"
def cut(xs: List<i64>, a: i64, b: i64): i64 { return xs[a..b].len() }
def main() {
    println(cut([1, 2, 3], 3, 3))
    println(cut([1, 2, 3], 2, 1))
}
"#,
        &["0"],
        &["list slice 2..1 ends before it starts: the list has 3 elements"],
    );
}

#[test]
fn a_slice_far_past_the_end() {
    stops(
        r#"
def cut(xs: List<i64>, a: i64, b: i64): i64 { return xs[a..b].len() }
def main() {
    println(cut([1, 2, 3], 3, 3))
    println(cut([1, 2, 3], 1000000000000, 1000000000001))
}
"#,
        &["0"],
        &["list slice 1000000000000..1000000000001 is out of range: the list has 3 elements"],
    );
}

#[test]
fn a_slice_up_to_below_the_start() {
    stops(
        r#"
def cut(xs: List<i64>, a: i64, b: i64): i64 { return xs[a..b].len() }
def main() {
    println(cut([1, 2, 3], 3, 3))
    println(cut([1, 2, 3], 0, -1))
}
"#,
        &["0"],
        &["list slice 0..-1 is out of range: the list has 3 elements"],
    );
}

#[test]
fn a_step_below_zero() {
    stops(
        r#"
def main() {
    let back: i64 = -1
    println("abc"[0:3:back])
}
"#,
        &[],
        &["slice step -1 is not a positive number"],
    );
}

#[test]
fn a_slice_of_a_list_that_shrank() {
    stops(
        r#"
def main() {
    let xs: List<String> = ["a", "b", "c"]
    for i in range(0, 3) {
        println(xs[i..3].len())
        if i == 1 { xs.truncate(2) }
    }
}
"#,
        &["3", "2"],
        &["list slice 2..3 is out of range: the list has 2 elements"],
    );
}

#[test]
fn a_narrow_bound_below_zero() {
    stops(
        r#"
def main() {
    let a: i8 = -1
    let s = "aé"
    println(s[0..2])
    println(s[a..2])
}
"#,
        &["aé"],
        &["string slice -1..2 is out of range: the string has 2 characters"],
    );
}

#[test]
fn a_type_with_into_iter() {
    prints(
        r#"
@reference
struct Down { left: i64 }

impl Iterator for Down {
    type Item = i64
    def next(self): Option<i64> {
        if self.left == 0 { return None }
        self.left = self.left - 1
        return Some(self.left)
    }
}

struct Bag { size: i64 }

impl Bag {
    def into_iter(self): Down {
        println("made")
        return Down { left: self.size }
    }
}

fiber def squares(n: i64): i64 {
    for i in range(0, n) { yield i * i }
}

struct Squares { n: i64 }

impl Squares {
    def into_iter(self): Fiber<i64> { return squares(self.n) }
    def total(self): i64 {
        let mut t: i64 = 0
        for v in squares(self.n) { t = t + v }
        for v in self { t = t + v }
        return t
    }
}

def main() {
    let b = Bag { size: 3 }
    for v in b { println(v) }
    for v in b { if v == 1 { break } }
    for v in Squares { n: 4 } { if v != 1 { println(v) } }
    println(Squares { n: 4 }.total())
}
"#,
        &["made", "2", "1", "0", "made", "0", "4", "9", "28"],
    );
}

#[test]
fn two_loops_over_one_giver() {
    prints(
        r#"
@reference
struct Down { left: i64 }

impl Iterator for Down {
    type Item = i64
    def next(self): Option<i64> {
        if self.left == 0 { return None }
        self.left = self.left - 1
        return Some(self.left)
    }
}

async def twice(n: i64): i64 {
    return n * 2
}

async def main() {
    let d = Down { left: 5 }
    for a in d {
        for b in d {
            if b == 2 { break }
            println(f"{a} {b}")
        }
        println(await twice(a))
    }
}
"#,
        &["4 3", "8", "1 0", "2"],
    );
}

#[test]
fn a_trait_that_gives_text_its_len() {
    refuses(
        r#"
trait Sized2 { def len(self): i64 }
impl Sized2 for String { def len(self): i64 { return 7 } }

def main() { println("abc".len()) }
"#,
        &["String already has a method 'len'"],
    );
}

#[test]
fn a_number_given_a_method_it_has() {
    refuses(
        r#"
impl i64 { def abs(self): i64 { return 7 } }

def main() { println((0 - 3).abs()) }
"#,
        &["i64 already has a method 'abs'"],
    );
}

#[test]
fn a_loop_over_a_f64() {
    refuses(
        r#"
def main() {
    let n: f64 = 1.5
    for x in n { println("never") }
}
"#,
        &["cannot loop over a value of type f64"],
    );
}

#[test]
fn a_loop_over_a_bool() {
    refuses(
        r#"
def main() {
    let n = true
    for x in n { println("never") }
}
"#,
        &["cannot loop over a value of type bool"],
    );
}

#[test]
fn a_loop_over_a_char() {
    refuses(
        r#"
def main() {
    let n = 'a'
    for x in n { println("never") }
}
"#,
        &["cannot loop over a value of type char"],
    );
}
