//! A position in a list is checked when it is read and when it is written.

use crate::{prints, refuses, stops};

#[test]
fn the_first_and_the_last() {
    prints(
        r#"
def main() {
    let xs: List<i64> = [10, 20, 30]
    println(f"{xs[0]} {xs[1]} {xs[2]} {xs[xs.len() - 1]}")
    xs[0] = 11
    xs[2] = 33
    println(f"{xs[0]} {xs[1]} {xs[2]}")
    let one = [5]
    one[0] = one[0] + 1
    println(one[0])
}
"#,
        &["10 20 30 30", "11 20 33", "6"],
    );
}

#[test]
fn every_kind_of_position() {
    prints(
        r#"
def main() {
    let xs: List<i64> = []
    for i in range(0, 300) { xs.push(i) }
    let a: u8 = 200
    let b: i8 = 100
    let c: u32 = 299
    let d: u64 = 298
    let e: i16 = 7
    println(f"{xs[a]} {xs[b]} {xs[c]} {xs[d]} {xs[e]}")
    xs[a] = 1
    xs[d] = 2
    println(f"{xs[a]} {xs[d]}")
}
"#,
        &["200 100 299 298 7", "1 2"],
    );
}

#[test]
fn every_kind_of_element() {
    prints(
        r#"
struct P { x: i64, name: String }
enum Shape { Dot, Line(i64) }

def size(s: Shape): i64 {
    match s {
        case Dot { return 0 }
        case Line(n) { return n }
    }
}

def main() {
    let ps = [P { x: 1, name: "a" }, P { x: 2, name: "b" }]
    println(f"{ps[1].x} {ps[1].name}")
    let shapes = [Shape::Dot, Shape::Line(4)]
    println(size(shapes[1]))
    let names = ["é", "ñandú"]
    names[0] = "x"
    println(f"{names[0]} {names[1]}")
    let fs: List<f64> = [1.5, 2.5]
    println(fs[1])
    let small: List<u8> = [1, 255]
    println(small[1])
    let cs: List<char> = ['a', '€']
    println(cs[1])
    let grid = [[1, 2], [3, 4]]
    println(grid[1][0])
}
"#,
        &["2 b", "4", "x ñandú", "2.5", "255", "€", "3"],
    );
}

#[test]
fn one_past_the_end_is_not_read() {
    stops(
        r#"
def at(xs: List<i64>, i: i64): i64 {
    return xs[i]
}

def main() {
    println("before")
    println(at([1, 2, 3], 3))
    println("after")
}
"#,
        &["before"],
        &["list index 3 is out of range: the list has 3 elements"],
    );
}

#[test]
fn a_position_below_zero_is_not_read() {
    stops(
        r#"
def main() {
    let xs = [1, 2, 3]
    println(xs[0])
    println(xs[-1])
}
"#,
        &["1"],
        &["list index -1 is out of range: the list has 3 elements"],
    );
}

#[test]
fn a_narrow_position_below_zero_is_not_read() {
    stops(
        r#"
def main() {
    let xs: List<i64> = []
    for n in range(0, 300) { xs.push(n) }
    let i: i8 = -56
    println(xs[i])
}
"#,
        &[],
        &["list index -56 is out of range: the list has 300 elements"],
    );
}

#[test]
fn a_position_past_a_signed_word_is_not_read() {
    stops(
        r#"
def main() {
    let i: u64 = 18446744073709551615
    println([1, 2][i])
}
"#,
        &[],
        &["list index 18446744073709551615 is out of range: the list has 2 elements"],
    );
}

#[test]
fn an_empty_list_has_nothing_to_read() {
    stops(
        r#"
def main() {
    let xs: List<f64> = []
    println(xs.len())
    println(xs[0])
}
"#,
        &["0"],
        &["list index 0 is out of range: the list has 0 elements"],
    );
}

#[test]
fn a_list_of_one_element() {
    stops(
        r#"
def main() {
    let xs = ["only"]
    println(xs[0])
    println(xs[1])
}
"#,
        &["only"],
        &["list index 1 is out of range: the list has 1 element"],
    );
}

#[test]
fn one_past_the_end_is_not_written() {
    stops(
        r#"
def main() {
    let xs: List<i64> = []
    xs.reserve(64)
    xs.push(1)
    xs[0] = 2
    println(xs[0])
    xs[1] = 3
    println("after")
}
"#,
        &["2"],
        &["list index 1 is out of range: the list has 1 element"],
    );
}

#[test]
fn a_position_below_zero_is_not_written() {
    stops(
        r#"
def put(xs: List<i32>, i: i64) {
    xs[i] = 9
}

def main() {
    let xs: List<i32> = [1, 2]
    put(xs, 1)
    println(xs[1])
    put(xs, 0 - 1)
    println("after")
}
"#,
        &["9"],
        &["list index -1 is out of range: the list has 2 elements"],
    );
}

#[test]
fn a_write_from_a_read_is_checked() {
    stops(
        r#"
def main() {
    let xs: List<i64> = [1, 2]
    xs[1] = xs[1] + 5
    println(xs[1])
    xs[2] = xs[1] + 5
    println("after")
}
"#,
        &["7"],
        &["list index 2 is out of range: the list has 2 elements"],
    );
}

#[test]
fn a_list_that_shrank() {
    stops(
        r#"
def main() {
    let xs: List<i64> = [1, 2, 3]
    println(xs[2])
    xs.truncate(2)
    println(xs[2])
}
"#,
        &["3"],
        &["list index 2 is out of range: the list has 2 elements"],
    );
}

#[test]
fn a_position_in_a_loop_that_runs_long() {
    stops(
        r#"
def sum(xs: List<i64>, n: i64): i64 {
    let mut total = 0
    for i in range(0, n) { total = total + xs[i] }
    return total
}

def main() {
    let xs: List<i64> = []
    for i in range(0, 100000) { xs.push(i) }
    let mut total = 0
    for round in range(0, 20) { total = total + sum(xs, xs.len()) }
    println(total)
    println(sum(xs, 100001))
}
"#,
        &["99999000000"],
        &["list index 100000 is out of range: the list has 100000 elements"],
    );
}

#[test]
fn a_write_in_a_loop_that_runs_long() {
    stops(
        r#"
def main() {
    let xs: List<f64> = []
    for i in range(0, 1000) { xs.push(0.0) }
    for round in range(0, 200) {
        for i in range(0, 1000) { xs[i] = xs[i] + 1.0 }
    }
    println(f"{xs[0]} {xs[999]}")
    for i in range(0, 1001) { xs[i] = 2.0 }
    println("after")
}
"#,
        &["200 200"],
        &["list index 1000 is out of range: the list has 1000 elements"],
    );
}

#[test]
fn a_loop_that_counts_down_past_the_first() {
    stops(
        r#"
def main() {
    let xs: List<i64> = [1, 2, 3]
    let mut i = 2
    while true {
        println(xs[i])
        i = i - 1
    }
}
"#,
        &["3", "2", "1"],
        &["list index -1 is out of range: the list has 3 elements"],
    );
}

#[test]
fn a_position_in_an_argument_and_an_operand() {
    stops(
        r#"
def both(a: i64, b: i64): bool {
    return a == b
}

def main() {
    let xs = [1, 2]
    println(both(xs[0], xs[1]))
    println(xs[0] == xs[1] || both(xs[1], xs[2]))
}
"#,
        &["false"],
        &["list index 2 is out of range: the list has 2 elements"],
    );
}

#[test]
fn an_operand_that_is_not_reached_is_not_checked() {
    prints(
        r#"
def main() {
    let xs: List<i64> = [1, 2]
    let i = 5
    println(i < xs.len() && xs[i] == 1)
    println(i >= xs.len() || xs[i] == 1)
    let mut got = 0
    if i < xs.len() { got = xs[i] }
    println(got)
}
"#,
        &["false", "true", "0"],
    );
}

#[test]
fn a_position_in_a_list_of_lists() {
    stops(
        r#"
def main() {
    let grid: List<List<i64>> = [[1, 2], [3]]
    println(grid[0][1])
    println(grid[1][1])
}
"#,
        &["2"],
        &["list index 1 is out of range: the list has 1 element"],
    );
}

#[test]
fn a_position_in_a_lambda() {
    stops(
        r#"
def main() {
    let xs = [1, 2]
    let pick = def(i): xs[i]
    println(pick(1))
    println(pick(2))
}
"#,
        &["2"],
        &["list index 2 is out of range: the list has 2 elements"],
    );
}

#[test]
fn a_position_in_an_async_function() {
    stops(
        r#"
async def pick(xs: List<i64>, i: i64): i64 {
    return xs[i]
}

async def main() {
    println(await pick([4, 5], 1))
    println(await pick([4, 5], 2))
    println("after")
}
"#,
        &["5"],
        &["list index 2 is out of range: the list has 2 elements"],
    );
}

#[test]
fn a_position_in_a_generic_function() {
    stops(
        r#"
def last<T>(xs: List<T>): T {
    return xs[xs.len() - 1]
}

def main() {
    println(last(["a", "b"]))
    println(last([1.5, 2.5]))
    let none: List<i64> = []
    println(last(none))
}
"#,
        &["b", "2.5"],
        &["list index -1 is out of range: the list has 0 elements"],
    );
}

#[test]
fn a_fraction_is_no_position() {
    refuses(
        r#"
def main() {
    let xs = [1, 2]
    println(xs[1.0])
}
"#,
        &["a position in a list"],
    );
}

#[test]
fn a_number_has_no_elements() {
    refuses(
        r#"
def main() {
    let n: i64 = 5
    println(n[0])
}
"#,
        &["a value of type i64 has no elements"],
    );
}
