//! What implements `Iterator` and `IntoIterator`, and the methods that gives.

use crate::{prints, refuses};

#[test]
fn of_a_list() {
    prints(
        r#"
def main() {
    let xs: List<i64> = [10, 20]
    let it = xs.into_iter()
    println(it.next() ?? -1)
    println(it.next() ?? -1)
    println(it.next() ?? -1)
    println(it.next() ?? -1)
    for x in xs.into_iter() { println(x) }
    for x in [7, 8].into_iter() { println(x) }
    let fixed: [i64; 3] = [1, 2, 3]
    println(fixed.into_iter().sum())
    let none: List<i64> = []
    println(none.into_iter().next() ?? -5)
}
"#,
        &["10", "20", "-1", "-1", "10", "20", "7", "8", "6", "-5"],
    );
}

#[test]
fn of_text() {
    prints(
        r#"
def main() {
    let s = "hé€𝄞"
    let it = s.into_iter()
    println(it.next() ?? '?')
    println(it.next() ?? '?')
    println(it.next() ?? '?')
    println(it.next() ?? '?')
    println(it.next() ?? '?')
    println(it.next() ?? '?')
    for c in s.into_iter() { println(c) }
    for c in "ab".into_iter() { println(c) }
    println("".into_iter().count())
}
"#,
        &[
            "h", "é", "€", "𝄞", "?", "?", "h", "é", "€", "𝄞", "a", "b", "0",
        ],
    );
}

#[test]
fn two_over_one_source() {
    prints(
        r#"
def main() {
    let s = "ab"
    for a in s {
        for b in s.into_iter() { println(f"{a}{b}") }
    }
    let xs = [1, 2]
    for a in xs.into_iter() {
        for b in xs.into_iter() { println(a * 10 + b) }
    }
    let one = s.into_iter()
    let other = s.into_iter()
    one.next()
    println(other.next() ?? '?')
    println(one.next() ?? '?')
}
"#,
        &["aa", "ab", "ba", "bb", "11", "12", "21", "22", "a", "b"],
    );
}

#[test]
fn a_loop_and_an_iterator_see_the_same_list() {
    prints(
        r#"
def main() {
    let a: List<i64> = [1, 2, 3]
    for x in a {
        println(x)
        if x == 2 { a.push(4) }
        if x == 3 { a.pop_last() }
    }
    println("-")
    let b: List<i64> = [1, 2, 3]
    for x in b.into_iter() {
        println(x)
        if x == 2 { b.push(4) }
        if x == 3 { b.pop_last() }
    }
    println("-")
    let c: List<i64> = [1, 2, 3]
    for x in c { println(x)  c.pop_last() }
    println("-")
    let d: List<i64> = [1, 2, 3]
    for x in d.into_iter() { println(x)  d.pop_last() }
}
"#,
        &[
            "1", "2", "3", "-", "1", "2", "3", "-", "1", "2", "-", "1", "2",
        ],
    );
}

#[test]
fn one_past_its_end_stays_there() {
    prints(
        r#"
def main() {
    let xs: List<i64> = [1]
    let it = xs.into_iter()
    println(it.next() ?? -1)
    println(it.next() ?? -1)
    xs.push(2)
    println(it.next() ?? -1)
    let odd = [1, 2, 3].into_iter().filter(def(x): x % 2 == 1).map(def(x): x * 10)
    println(odd.count())
    println(odd.next() ?? -1)
    let both = [1].into_iter().chain([2]).zip("abc")
    println(both.count())
    println(both.count())
    let flat = [1, 2].into_iter().flat_map(def(x): [x, x])
    println(flat.count())
    println(flat.next() ?? -1)
    let few = [1, 2, 3].into_iter().skip(1).take(1)
    println(few.count())
    println(few.next() ?? -1)
}
"#,
        &["1", "-1", "-1", "2", "-1", "2", "0", "4", "-1", "1", "-1"],
    );
}

#[test]
fn every_adapter() {
    prints(
        r#"
def show(xs: List<i64>) {
    let mut line = ""
    for x in xs { line = f"{line}{x} " }
    println(line)
}

def main() {
    let xs: List<i64> = [1, 2, 3, 4, 5]
    show(xs.into_iter().map(def(x): x * x).collect())
    show(xs.into_iter().filter(def(x): x % 2 == 0).collect())
    show(xs.into_iter().take(2).collect())
    show(xs.into_iter().take(9).collect())
    show(xs.into_iter().take(-1).collect())
    show(xs.into_iter().skip(3).collect())
    show(xs.into_iter().skip(9).collect())
    show(xs.into_iter().chain([6, 7]).collect())
    show(xs.into_iter().flat_map(def(x): [x, x * 10]).collect())
    show(xs.into_iter().flat_map(def(x): xs.into_iter().take(x)).collect())
    for p in xs.into_iter().enumerate().take(2) { let (a, b) = p  println(f"{a} {b}") }
    for p in xs.into_iter().zip("héllo").take(2) { let (a, b) = p  println(f"{a} {b}") }
    for p in xs.into_iter().zip(["a", "b"]) { let (a, b) = p  println(f"{a} {b}") }
}
"#,
        &[
            "1 4 9 16 25 ",
            "2 4 ",
            "1 2 ",
            "1 2 3 4 5 ",
            "",
            "4 5 ",
            "",
            "1 2 3 4 5 6 7 ",
            "1 10 2 20 3 30 4 40 5 50 ",
            "1 1 2 1 2 3 1 2 3 4 1 2 3 4 5 ",
            "0 1",
            "1 2",
            "1 h",
            "2 é",
            "1 a",
            "2 b",
        ],
    );
}

#[test]
fn every_consumer() {
    prints(
        r#"
def main() {
    let xs: List<i64> = [3, 1, 2]
    println(xs.into_iter().fold(100, def(a, x): a - x))
    println(xs.into_iter().fold("", def(a, x): f"{a}{x}"))
    println(xs.into_iter().find(def(x): x < 3) ?? -1)
    println(xs.into_iter().find(def(x): x > 3) ?? -1)
    println(xs.into_iter().position(def(x): x == 2) ?? -1)
    println(xs.into_iter().position(def(x): x == 9) ?? -1)
    println(xs.into_iter().any(def(x): x == 1))
    println(xs.into_iter().any(def(x): x == 9))
    println(xs.into_iter().all(def(x): x > 0))
    println(xs.into_iter().all(def(x): x > 1))
    println(xs.into_iter().count())
    println(xs.into_iter().first() ?? -1)
    println(xs.into_iter().last() ?? -1)
    println(xs.into_iter().sum())
    println(xs.into_iter().min() ?? -1)
    println(xs.into_iter().max() ?? -1)
    xs.into_iter().for_each(def(x): println(x))
    let none: List<i64> = []
    println(none.into_iter().sum())
    println(none.into_iter().min() ?? -1)
    println(none.into_iter().last() ?? -1)
    println(none.into_iter().all(def(x): x > 1))
    println([1.5, 2.5].into_iter().sum())
    println(["b", "a"].into_iter().min() ?? "none")
    println("héllo".into_iter().max() ?? '?')
}
"#,
        &[
            "94", "312", "1", "-1", "2", "-1", "true", "false", "true", "false", "3", "3", "2",
            "6", "1", "3", "3", "1", "2", "0", "-1", "-1", "true", "4", "a", "é",
        ],
    );
}

#[test]
fn text_from_characters() {
    prints(
        r#"
def main() {
    println("héllo".into_iter().filter(def(c): c != 'l').collect_string())
    println("".into_iter().collect_string().len())
    let mut s = ""
    for i in range(0, 1000) { s = s + "aé" }
    let t = s.into_iter().collect_string()
    println(t.len())
    println(t == s)
    println(s.into_iter().skip(1).step_sum())
    let cs = "abc".into_iter().collect()
    println(cs.len())
    println(cs[2])
}

trait Steps { def step_sum(self): i64 }
impl<I> Steps for I where I: Iterator<Item=char> {
    def step_sum(self): i64 {
        let mut n: i64 = 0
        for c in self { n = n + (c as i64) }
        return n
    }
}
"#,
        &["héo", "0", "2000", "true", "329903", "3", "c"],
    );
}

#[test]
fn lambdas_that_capture() {
    prints(
        r#"
def over(xs: List<i64>, k: i64): i64 {
    let more = k * 10
    return xs.into_iter().map(def(x): x * k + more).filter(def(x): x > more + k).sum()
}

def main() {
    println(over([1, 2, 3], 2))
    let wanted = 'l'
    println("hello".into_iter().filter(def(c): c == wanted).count())
    let prefix = "<"
    for s in ["a", "b"].into_iter().map(def(s): prefix + s) { println(s) }
    for i in range(0, 2) { println([1, 2].into_iter().map(def(x): x + i).sum()) }
    for i in 5..6 { println([1, 2].into_iter().map(def(x): x + i).sum()) }
    let low: i32 = 7
    let high: i32 = 8
    for j in range(low, high) { println([low].into_iter().map(def(x): x + j).sum()) }
}
"#,
        &["50", "2", "<a", "<b", "3", "5", "13", "14"],
    );
}

#[test]
fn one_that_outlives_the_function_that_made_it() {
    prints(
        r#"
def evens(n: i64): MapIterator<ListIterator<i64>, (i64) => i64> {
    let xs: List<i64> = []
    for i in range(0, n) { xs.push(i) }
    let two = n - n + 2
    return xs.into_iter().map(def(x): x * two)
}

def letters(n: i64): StringIterator {
    let mut s = "é"
    for i in range(0, n) { s = s + f"{i}" }
    return s.into_iter()
}

def fill(n: i64): i64 {
    let ys: List<i64> = []
    for i in range(0, n) { ys.push(-i) }
    return ys.len()
}

def main() {
    let it = evens(4)
    let cs = letters(3)
    println(fill(1000))
    for x in it { println(x) }
    println(cs.collect_string())
}
"#,
        &["1000", "0", "2", "4", "6", "é012"],
    );
}

#[test]
fn nothing_is_read_before_it_is_asked_for() {
    prints(
        r#"
fiber def numbers(): i64 {
    println("one")
    yield 1
    println("two")
    yield 2
    println("three")
    yield 3
}

def main() {
    let it = numbers().map(def(x): x * 10).filter(def(x): x > 10)
    println("made")
    println(it.next() ?? -1)
    println("end")
}
"#,
        &["made", "one", "two", "20", "end"],
    );
}

#[test]
fn elements_of_every_kind() {
    prints(
        r#"
struct P { x: i64, name: String }
@reference
struct R { x: i64 }
enum Shape { Dot, Line(i64) }

def size(s: Shape): i64 {
    match s {
        case Dot { return 0 }
        case Line(n) { return n }
    }
}

def main() {
    let ps = [P { x: 1, name: "a" }, P { x: 2, name: "b" }]
    for p in ps.into_iter().skip(1) { println(f"{p.x} {p.name}") }
    println(ps.into_iter().map(def(p): p.x).sum())
    let names = ps.into_iter().map(def(p): p.name).collect()
    println(names[0] + names[1])
    for p in [1, 2].into_iter().map(def(x): P { x: x, name: "n" }) { println(p.x) }
    let rs = [R { x: 5 }, R { x: 6 }]
    for r in rs.into_iter() { r.x = r.x + 1 }
    println(rs.into_iter().map(def(r): r.x).sum())
    for s in [Shape::Line(3), Shape::Dot].into_iter() { println(size(s)) }
    let small: List<u8> = [1, 255]
    println(small.into_iter().map(def(b): b as i64).sum())
    let low: List<i8> = [-128, 127]
    for b in low.into_iter() { println(b) }
    let half: List<f32> = [0.5, 1.5]
    println(half.into_iter().sum())
    for b in [true, false].into_iter().map(def(b): !b) { println(b) }
    let grid: List<List<i64>> = [[1, 2], [], [3]]
    println(grid.into_iter().map(def(row): row.into_iter().sum()).sum())
    println(grid.into_iter().flat_map(def(row): row).sum())
    let big: List<i128> = [170141183460469231731687303715884105727]
    println((big.into_iter().next() ?? 0) == 170141183460469231731687303715884105727)
    let ts = [(1, "x"), (2, "y")]
    for t in ts.into_iter() { let (n, s) = t  println(f"{n}{s}") }
    let os: List<Option<i64>> = [Some(4), None]
    for o in os.into_iter() { println(o ?? -4) }
}
"#,
        &[
            "2 b", "3", "ab", "1", "2", "13", "3", "0", "256", "-128", "127", "2", "false", "true",
            "6", "6", "true", "1x", "2y", "4", "-4",
        ],
    );
}

const COUNTER: &str = r#"
@reference
struct Counter { at: i64, end: i64 }
impl Iterator for Counter {
    type Item = i64
    def next(self): Option<i64> {
        if self.at >= self.end { return None }
        self.at = self.at + 1
        return Some(self.at)
    }
}

struct Box3 { a: i64, b: i64, c: i64 }
impl IntoIterator for Box3 {
    type Item = i64
    type IntoIter = ListIterator<i64>
    def into_iter(self): ListIterator<i64> { return [self.a, self.b, self.c].into_iter() }
}

fiber def three(): i64 {
    yield 1
    yield 2
    yield 3
}
"#;

#[test]
fn a_type_of_the_program() {
    prints(
        &format!(
            "{COUNTER}{}",
            r#"
def main() {
    println(Counter { at: 0, end: 4 }.map(def(x): x * 2).sum())
    for x in Counter { at: 0, end: 2 } { println(x) }
    for x in Counter { at: 2, end: 4 }.into_iter() { println(x) }
    for x in Box3 { a: 4, b: 5, c: 6 } { println(x) }
    println(Box3 { a: 4, b: 5, c: 6 }.into_iter().count())
    println(three().zip(Counter { at: 0, end: 9 }).map(def(p): p[0] * p[1]).sum())
}
"#
        ),
        &["20", "1", "2", "3", "4", "4", "5", "6", "3", "14"],
    );
}

#[test]
fn a_bound_takes_each_of_them() {
    prints(
        &format!(
            "{COUNTER}{}",
            r#"
def how_many<I: IntoIterator>(xs: I): i64 {
    let mut n: i64 = 0
    for x in xs { n = n + 1 }
    return n
}

def head<I: IntoIterator<Item=T>, T>(xs: I, other: T): T {
    return xs.into_iter().next() ?? other
}

def tail<I: IntoIterator>(xs: I): List<I::Item> {
    let kept: List<I::Item> = xs.into_iter().skip(1).collect()
    return kept
}

def total<I: IntoIterator<Item=i64>>(xs: I): i64 { return xs.into_iter().sum() }

def drain<I: Iterator>(it: I): i64 { return it.count() }

def main() {
    println(how_many("héy"))
    println(how_many([1, 2]))
    println(how_many(three()))
    println(how_many(Counter { at: 0, end: 7 }))
    println(how_many(Box3 { a: 4, b: 5, c: 6 }))
    println(how_many("héy".into_iter().skip(1)))
    println(head("héy", '?'))
    println(head(["x"], "y"))
    println(head(three(), 9))
    println(tail("héy")[0])
    println(tail([1, 2, 3])[1])
    println(tail(Counter { at: 0, end: 7 }).len())
    println(total([1, 2]) + total(three()) + total(Box3 { a: 4, b: 5, c: 6 }))
    println(drain([1, 2].into_iter()) + drain(three()))
    println(count("abc") + count([1]) + count(three()))
    println(fold("abc", 0, def(n, c): n + 1))
    println(any([1, 2], def(x): x == 2))
    println(all(three(), def(x): x > 1))
    println(first("xyz") ?? '?')
    println(last("xyz") ?? '?')
    println(find([1, 2, 3], def(x): x > 1) ?? -1)
    for_each("ab", def(c): println(c))
}
"#
        ),
        &[
            "3", "2", "3", "7", "3", "2", "h", "x", "1", "é", "3", "6", "24", "5", "7", "3",
            "true", "false", "x", "z", "2", "a", "b",
        ],
    );
}

#[test]
fn the_parts_of_a_pair() {
    prints(
        r#"
def main() {
    let word = "hello"
    let at = word.into_iter().enumerate().filter(def(p): p[1] == 'l').map(def(p): p[0])
    for i in at { println(i) }
    let p = (1, "x", 'c')
    println(p[1] + "y")
    println(f"{p[0]}{p[2]}")
    println(["a", "b"].into_iter().zip([1, 2]).map(def(p): f"{p[0]}{p[1]}").last() ?? "")
}
"#,
        &["2", "3", "xy", "1c", "b2"],
    );
    refuses(
        "def main() { let p = (1, 2)  println(p[2]) }",
        &["a tuple of 2 values has none at 2"],
    );
}

#[test]
fn a_list_literal_an_iterator_keeps() {
    prints(
        r#"
struct Held { xs: List<i64> }
def hold(xs: List<i64>): Held { return Held { xs: xs } }
def in_a_call(): Held { return hold([1, 2]) }
def in_a_local(): Held { let a = [3, 4]  return hold(a) }
def in_a_field(): Held { let a = [5, 6]  return Held { xs: a } }
def in_an_iterator(): ListIterator<i64> { let a = [7, 8]  return a.into_iter() }
def in_an_option(): Option<List<i64>> { let a = [9, 10]  return Some(a) }

def fill(n: i64): i64 {
    let a = [n, n, n, n, n, n, n, n]
    if n > 0 { return a[3] + fill(n - 1) }
    return 0
}

def main() {
    let held = [in_a_call(), in_a_local(), in_a_field()]
    let it = in_an_iterator()
    let some = in_an_option()
    println(fill(20))
    for h in held { println(h.xs[0] * 10 + h.xs[1]) }
    println(it.sum())
    println((some ?? [0]).len())
    for x in [[1, 2], [3]].into_iter().flat_map(def(r): r) { println(x) }
    for l in [1, 2].into_iter().map(def(x): ([x, x + 1], x)) { println(l[0][1]) }
}
"#,
        &["210", "12", "34", "56", "15", "2", "1", "2", "3", "2", "3"],
    );
}

#[test]
fn a_type_without_the_trait_is_refused() {
    let taker = "def f<I: IntoIterator>(xs: I): i64 { return 0 }\n";
    refuses(
        &format!("{taker}def main() {{ println(f(5)) }}"),
        &[
            "type i64 does not implement 'IntoIterator'",
            "'f'",
            "'I'",
            "3:",
        ],
    );
    refuses(
        &format!("struct P {{ x: i64 }}\n{taker}def main() {{ println(f(P {{ x: 1 }})) }}"),
        &["type P does not implement 'IntoIterator'"],
    );
    refuses(
        "def f<I: Iterator>(xs: I): i64 { return 0 }\ndef main() { println(f(\"ab\")) }",
        &["type String does not implement 'Iterator'"],
    );
    refuses(
        "def f<I: Iterator>(xs: I): i64 { return 0 }\ndef main() { println(f([1])) }",
        &["does not implement 'Iterator'"],
    );
}

#[test]
fn an_item_of_another_type_is_refused() {
    refuses(
        r#"
def total<I: IntoIterator<Item=i64>>(xs: I): i64 { return xs.into_iter().sum() }
def main() { println(total("ab")) }
"#,
        &["'Item'", "String", "char", "i64", "'total'"],
    );
}

#[test]
fn a_method_its_values_do_not_allow_is_refused() {
    refuses(
        "def main() { println([\"a\"].into_iter().sum()) }",
        &["type String does not implement 'Sub'"],
    );
    refuses(
        "def main() { println([1].into_iter().collect_string()) }",
        &["'Item'", "i64", "char"],
    );
    refuses(
        "def main() { println(\"ab\".map(def(c): c)) }",
        &["type String does not implement 'Iterator'"],
    );
}

#[test]
fn a_bound_on_a_trait_of_the_program() {
    prints(
        r#"
trait Area { def area(self): i64 }
struct Sq { s: i64 }
impl Area for Sq { def area(self): i64 { return self.s * self.s } }
impl Area for i64 { def area(self): i64 { return self } }
trait Twice { def twice(self): i64 }
impl<T: Area> Twice for T { def twice(self): i64 { return self.area() * 2 } }

def both<A: Area, B: Area + Twice>(a: A, b: B): i64 { return a.area() + b.twice() }

def main() {
    println(both(Sq { s: 3 }, 4))
    println(Sq { s: 3 }.twice())
}
"#,
        &["17", "18"],
    );
    refuses(
        r#"
trait Area { def area(self): i64 }
struct Sq { s: i64 }
def f(x: Area): i64 { return x.area() }
def main() { println(f(Sq { s: 3 })) }
"#,
        &["type Sq does not implement 'Area'"],
    );
}

#[test]
fn a_method_of_the_program_for_every_list() {
    prints(
        r#"
trait Ends { type E  def ends(self): E }
impl<T> Ends for List<T> {
    type E = (T, T)
    def ends(self): (T, T) { return (self[0], self[self.len() - 1]) }
}

def main() {
    let (a, b) = [1, 2, 3].ends()
    println(a + b)
    let (x, y) = ["x", "y"].ends()
    println(x + y)
}
"#,
        &["4", "xy"],
    );
}

#[test]
fn a_long_text_and_a_long_list() {
    prints(
        r#"
def main() {
    let mut s = "é"
    for i in range(0, 16) { s = s + s }
    println(s.into_iter().count())
    println(s.into_iter().map(def(c): c as i64).sum())
    let xs: List<i64> = []
    for i in range(0, 100000) { xs.push(i) }
    let mut total: i64 = 0
    for round in range(0, 10) {
        total = total + xs.into_iter().filter(def(x): x % 2 == 0).map(def(x): x + 1).sum()
    }
    println(total)
}
"#,
        &["65536", "15269888", "25000000000"],
    );
}

#[test]
fn text_a_function_puts_in_a_struct_stays() {
    prints(
        r#"
struct Name { text: String }
@reference
struct Held { text: String }

def name(s: String): Name { return Name { text: s } }
def held(s: String): Held { return Held { text: s } }
def through(s: String): Held { return held(s) }
def same(s: String): String { return s }

def made(i: i64): Held {
    let s = f"held {i}"
    return through(same(s))
}

def main() {
    let a = made(1)
    let n = name(f"name {2}")
    let more: List<String> = []
    for i in range(0, 100) { more.push(f"other {i}") }
    println(a.text)
    println(n.text)
}
"#,
        &["held 1", "name 2"],
    );
}

#[test]
fn a_fiber_in_an_iterator_a_function_made_stays() {
    prints(
        r#"
fiber def up(n: i64): i64 {
    for i in range(0, n) { yield i }
}

def doubled(n: i64): MapIterator<Fiber<i64>, (i64) => i64> {
    return up(n).map(def(x): x * 2)
}

def main() {
    let it = doubled(3)
    println(up(4).sum())
    for x in it { println(x) }
}
"#,
        &["6", "0", "2", "4"],
    );
}

#[test]
fn over_text_made_in_a_loop() {
    prints(
        r#"
def words(n: i64): List<String> {
    let out: List<String> = []
    for i in range(0, n) { out.push(f"word {i} é") }
    return out
}

def main() {
    let mut total: i64 = 0
    let kept: List<String> = []
    for i in range(0, 2000) {
        let s = f"x{i}é"
        total = total + s.into_iter().filter(def(c): c != 'x').count()
        kept.push(s.into_iter().collect_string())
    }
    println(total)
    println(kept[0] + kept[1999])
    let marked = words(200).into_iter().map(def(w): w + "!").collect()
    println(words(2000).len())
    println(marked[0] + marked[199])
    println(words(200).into_iter().max() ?? "")
    println(words(200).into_iter().find(def(w): w.len() == 10) ?? "")
}
"#,
        &[
            "8890",
            "x0éx1999é",
            "2000",
            "word 0 é!word 199 é!",
            "word 99 é",
            "word 100 é",
        ],
    );
}

#[test]
fn one_held_across_an_await_and_a_handler() {
    prints(
        r#"
async def wait(n: i64): i64 { return n }

def both(s: String): (ListIterator<i64>, StringIterator) {
    let xs = [1, 2, 3]
    return (xs.into_iter(), s.into_iter())
}

async def each(s: String): i64 {
    let it = s.into_iter().enumerate().filter(def(p): p[1] != 'b')
    let mut t: i64 = 0
    while true {
        match it.next() {
            case Some(p) { let k = await wait(p[0])  t = t + k }
            case None() { return t }
        }
    }
    return t
}

effect Ask { def ask(x: i64): i64 }
handler Ten for Ask { def ask(x: i64): i64 { return x * 10 } }
@effect(Ask)
def asked(xs: List<i64>): i64 {
    let mut t: i64 = 0
    for x in xs.into_iter().skip(1) { t = t + ask(x) }
    return t
}

async def main() {
    let (a, b) = both(f"q{1}")
    println(a.sum() + b.count())
    let r = await each("abcb" + "d")
    println(r)
    with Ten { println(asked([1, 2, 3])) }
}
"#,
        &["8", "6", "50"],
    );
}
