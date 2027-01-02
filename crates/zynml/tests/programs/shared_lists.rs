//! A list in a field, a tuple or an enum is the list that was put there.

use crate::prints;

#[test]
fn in_a_field() {
    prints(
        r#"
struct St { items: List<i64>, n: i64 }
def main() {
    let xs: List<i64> = [1]
    let s = St { items: xs, n: 0 }
    xs.push(2)
    println(s.items.len())
    s.items.push(3)
    println(xs.len())
}
"#,
        &["2", "3"],
    );
}

#[test]
fn in_an_optional() {
    prints(
        r#"
def main() {
    let xs: List<i64> = [1]
    let o: ?List<i64> = Some(xs)
    match o {
        case Some(v) { v.push(5) }
        case None { println("none") }
    }
    println(xs.len())
}
"#,
        &["2"],
    );
}

#[test]
fn in_a_tuple() {
    prints(
        r#"
def main() {
    let xs: List<i64> = [1]
    let t = (xs, 5)
    xs.push(2)
    let (ys, k) = t
    ys.push(k)
    println(xs.len())
    println(xs[2])
}
"#,
        &["3", "5"],
    );
}

#[test]
fn in_an_enum() {
    prints(
        r#"
enum E { A(List<i64>), B }
def grow(e: E): i64 {
    match e {
        case E::A(xs) { xs.push(8)
            return xs.len() }
        case E::B { return 0 }
    }
}
def main() {
    let xs: List<i64> = [1]
    let e = E::A(xs)
    println(grow(e))
    println(grow(e))
    println(xs.len())
    println(grow(E::B))
}
"#,
        &["2", "3", "3", "0"],
    );
}

#[test]
fn pushed_through_a_field() {
    prints(
        r#"
struct St { items: List<f64>, n: i64 }
impl St {
    def add(self, x: f64): i64 {
        self.items.push(x)
        return self.items.len()
    }
}
def main() {
    let s = St { items: [], n: 0 }
    println(s.add(1.5))
    println(s.add(2.5))
    println(s.items.len())
    println(s.items[1])
}
"#,
        &["1", "2", "2", "2.5"],
    );
}

#[test]
fn out_of_a_generic_method() {
    prints(
        r#"
struct St<T> { items: List<T>, n: i64 }
impl<T> St<T> {
    def add(self, x: T): i64 {
        self.items.push(x)
        return self.items.len()
    }
    def at(self, i: i64): T { return self.items[i] }
}
def main() {
    let s: St<f64> = St { items: [], n: 0 }
    println(s.add(1.5))
    println(s.add(2.5))
    println(s.at(1) + s.at(0))
}
"#,
        &["1", "2", "4"],
    );
}
