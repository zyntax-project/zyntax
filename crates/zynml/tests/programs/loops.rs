//! `for` goes over a list, text, and what gives one value after another.

use crate::{prints, refuses, stops};

#[test]
fn a_list() {
    prints(
        r#"
def main() {
    for x in [10, 20, 30] { println(x) }
    let none: List<i64> = []
    for x in none { println("never") }
    for x in [7] { println(x) }
    println("end")
}
"#,
        &["10", "20", "30", "7", "end"],
    );
}

#[test]
fn a_long_list() {
    prints(
        r#"
def main() {
    let xs: List<i64> = []
    for i in range(0, 100000) { xs.push(i) }
    let mut total = 0
    for round in range(0, 10) {
        for x in xs { total = total + x }
    }
    println(total)
}
"#,
        &["49999500000"],
    );
}

#[test]
fn elements_of_every_kind() {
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
    for p in [P { x: 1, name: "a" }, P { x: 2, name: "b" }] { println(f"{p.x} {p.name}") }
    for s in [Shape::Line(3), Shape::Dot] { println(size(s)) }
    for s in ["é", "two"] { println(s.len()) }
    for f in [1.5, 2.5] { println(f * 2.0) }
    let small: List<u8> = [1, 255]
    for b in small { println(b as i64 + 1) }
    let low: List<i8> = [-128, 127]
    for b in low { println(b) }
    let half: List<f32> = [0.5]
    for f in half { println(f) }
    for b in [true, false] { println(b) }
    let cs: List<char> = ['a', '€']
    for c in cs { println(c) }
}
"#,
        &[
            "1 a", "2 b", "3", "0", "1", "3", "3", "5", "2", "256", "-128", "127", "0.5", "true",
            "false", "a", "€",
        ],
    );
}

#[test]
fn a_list_of_lists() {
    prints(
        r#"
def main() {
    let grid: List<List<i64>> = [[1, 2], [], [3]]
    for row in grid {
        let mut line = ""
        for x in row { line = f"{line}{x} " }
        println(f"{row.len()}: {line}")
    }
}
"#,
        &["2: 1 2 ", "0: ", "1: 3 "],
    );
}

#[test]
fn leaving_a_loop() {
    prints(
        r#"
def find(xs: List<i64>, wanted: i64): i64 {
    let mut at = 0
    for x in xs {
        if x == wanted { return at }
        at = at + 1
    }
    return -1
}

def main() {
    println(find([4, 5, 6], 5))
    println(find([4, 5, 6], 9))
    for x in [1, 2, 3, 4, 5, 6] {
        if x == 2 { continue }
        if x == 5 { break }
        println(x)
    }
    for a in [1, 2, 3] {
        for c in "xyz" {
            if c == 'y' { continue }
            if a == 2 { break }
            println(f"{a}{c}")
        }
    }
}
"#,
        &["1", "-1", "1", "3", "4", "1x", "1z", "3x", "3z"],
    );
}

#[test]
fn what_is_looped_over_is_made_once() {
    prints(
        r#"
def made(): List<i64> {
    println("made")
    return [1, 2]
}

def text(): String {
    println("text")
    return "ab"
}

def main() {
    for x in made() { println(x) }
    for c in text() { println(c) }
}
"#,
        &["made", "1", "2", "text", "a", "b"],
    );
}

#[test]
fn a_list_that_grows_in_its_loop() {
    prints(
        r#"
def main() {
    let xs: List<i64> = [1, 2, 3]
    for x in xs {
        if xs.len() < 200 { xs.push(x + 1) }
    }
    println(xs.len())
    let mut seen = 0
    let ys: List<i64> = [5]
    for y in ys {
        seen = seen + 1
        if y > 0 { ys.push(y - 1) }
    }
    println(f"{seen} {ys.len()}")
}
"#,
        &["200", "6 6"],
    );
}

#[test]
fn a_list_that_shrinks_in_its_loop() {
    prints(
        r#"
def main() {
    let xs: List<i64> = [1, 2, 3, 4, 5]
    for x in xs {
        println(x)
        if x == 2 { xs.truncate(3) }
    }
    for x in xs {
        println(x)
        xs.clear()
    }
    println(xs.len())
}
"#,
        &["1", "2", "3", "1", "0"],
    );
}

#[test]
fn a_name_given_another_list_in_its_loop() {
    prints(
        r#"
def main() {
    let mut xs: List<i64> = [1, 2, 3]
    for x in xs {
        xs = [9]
        println(x)
    }
    println(xs[0])
    let mut s = "añb"
    for c in s {
        s = "z"
        println(c)
    }
    println(s)
}
"#,
        &["1", "2", "3", "9", "a", "ñ", "b", "z"],
    );
}

#[test]
fn an_element_given_another_value_leaves_the_list() {
    prints(
        r#"
def main() {
    let xs: List<i64> = [1, 2]
    for x in xs {
        x = x * 10
        println(x)
    }
    println(f"{xs[0]} {xs[1]}")
}
"#,
        &["10", "20", "1 2"],
    );
}

#[test]
fn characters() {
    prints(
        r#"
def main() {
    for c in "aé€😀z" { println(c) }
    for c in "" { println("never") }
    for c in "😀" { println(c == '😀') }
    let mut n = 0
    let mut sum = 0
    for c in "héllo" {
        n = n + 1
        sum = sum + (c as i64)
    }
    println(f"{n} {sum}")
}
"#,
        &["a", "é", "€", "😀", "z", "true", "5 664"],
    );
}

#[test]
fn long_text() {
    prints(
        r#"
def main() {
    let mut s = "aé€😀"
    for i in range(0, 15) { s = s + s }
    let mut n = 0
    let mut wide = 0
    for c in s {
        n = n + 1
        if c == '😀' { wide = wide + 1 }
    }
    println(f"{n} {wide} {s.len()}")
}
"#,
        &["131072 32768 131072"],
    );
}

#[test]
fn text_made_for_its_loop() {
    prints(
        r#"
def main() {
    let n = 42
    for round in range(0, 3) {
        let mut line = ""
        for c in f"{n}é{round}" { line = f"{line}{c}." }
        println(line)
    }
}
"#,
        &["4.2.é.0.", "4.2.é.1.", "4.2.é.2."],
    );
}

#[test]
fn text_held_by_a_struct_and_a_list() {
    prints(
        r#"
struct Word { text: String }

def main() {
    let w = Word { text: "né" }
    for c in w.text { println(c) }
    let words = ["ab", "€"]
    for word in words { for c in word { println(c) } }
    for c in words[1] { println(c) }
}
"#,
        &["n", "é", "a", "b", "€", "€"],
    );
}

#[test]
fn in_an_async_function() {
    prints(
        r#"
async def twice(x: i64): i64 {
    return x * 2
}

async def main() {
    for x in [1, 2, 3] {
        if x == 2 { continue }
        println(await twice(x))
    }
    for c in "a€" {
        let n = await twice(c as i64)
        println(f"{c} {n}")
    }
}
"#,
        &["2", "6", "a 194", "€ 16728"],
    );
}

#[test]
fn in_a_fiber() {
    prints(
        r#"
fiber def each(xs: List<i64>): i64 {
    for x in xs {
        if x == 2 { continue }
        yield x * 10
    }
}

fiber def letters(s: String): char {
    for c in s { yield c }
}

def main() {
    let g = each([1, 2, 3])
    while let Some(v) = g.next() { println(v) }
    let l = letters("a😀")
    while let Some(c) = l.next() { println(c) }
}
"#,
        &["10", "30", "a", "😀"],
    );
}

#[test]
fn in_a_generic_function() {
    prints(
        r#"
def show<T>(xs: List<T>): i64 {
    let mut n = 0
    for x in xs {
        println(x)
        n = n + 1
    }
    return n
}

def main() {
    println(show([1, 2]))
    println(show(["a"]))
    println(show([1.5]))
    println(show(['é']))
}
"#,
        &["1", "2", "2", "a", "1", "1.5", "1", "é", "1"],
    );
}

#[test]
fn what_a_lambda_keeps_of_each_element() {
    prints(
        r#"
def app(f: (i64) => i64): i64 {
    return f(1)
}

def main() {
    let xs = [10, 20]
    for x in xs { println(app(def(i): x + i)) }
}
"#,
        &["11", "21"],
    );
}

#[test]
fn a_fiber() {
    prints(
        r#"
fiber def count(n: i64): i64 {
    let i = 0
    while i < n {
        yield i
        i = i + 1
    }
}

fiber def words(): String {
    yield "é"
    yield "two"
}

def main() {
    for v in count(3) { println(v) }
    for w in words() { println(w) }
    let g = count(100)
    for v in g {
        if v == 1 { continue }
        if v == 3 { break }
        println(v)
    }
}
"#,
        &["0", "1", "2", "é", "two", "0", "2"],
    );
}

#[test]
fn a_type_of_the_program_that_gives_values() {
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

def main() {
    for v in Down { left: 3 } { println(v) }
    let d = Down { left: 6 }
    for v in d {
        if v == 4 { continue }
        if v == 2 { break }
        println(v)
    }
    println(d.left)
}
"#,
        &["2", "1", "0", "5", "3", "2"],
    );
}

#[test]
fn a_fixed_size_array() {
    prints(
        r#"
def sum(xs: [i64; 4]): i64 {
    let mut total = 0
    for x in xs { total = total + x }
    return total
}

def main() {
    println(sum([1, 2, 3, 4]))
}
"#,
        &["10"],
    );
}

#[test]
fn ranges_still_count() {
    prints(
        r#"
def main() {
    for i in 0..3 { println(i) }
    for i in 2..=3 { println(i) }
    for i in range(5, 7) { println(i) }
    for i in range(2) { println(i) }
}
"#,
        &["0", "1", "2", "2", "3", "5", "6", "0", "1"],
    );
}

#[test]
fn a_position_past_the_end_in_a_loop_over_the_list() {
    stops(
        r#"
def main() {
    let xs: List<i64> = [1, 2]
    for x in xs { println(xs[x]) }
}
"#,
        &["2"],
        &["list index 2 is out of range: the list has 2 elements"],
    );
}

#[test]
fn a_number() {
    refuses(
        r#"
def main() {
    let n: i64 = 5
    for x in n { println(x) }
}
"#,
        &["cannot loop over a value of type i64"],
    );
}

#[test]
fn a_struct_that_gives_nothing() {
    refuses(
        r#"
struct P { x: i64 }

def main() {
    for x in P { x: 1 } { println(x) }
}
"#,
        &["cannot loop over a value of type P"],
    );
}

#[test]
fn a_next_that_gives_no_option() {
    refuses(
        r#"
struct P { x: i64 }

impl P {
    def next(self): i64 { return self.x }
}

def main() {
    let p = P { x: 1 }
    for x in p { println(x) }
}
"#,
        &["cannot loop over a value of type P", "Option", "i64"],
    );
}
