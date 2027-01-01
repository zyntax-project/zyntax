//! Lists a call made, and lists of lists, are the same list wherever
//! they are held.

use crate::prints;

#[test]
fn a_closure_reads_a_list_a_call_made() {
    prints(
        r#"
def app(f: (i64) => i64): i64 {
    return f(0)
}

def made(): List<i64> {
    let q: List<i64> = [7, 8]
    return q
}

def main() {
    let ys = made()
    println(app(def(i): ys[i]))
}
"#,
        &["7"],
    );
}

#[test]
fn a_closure_reads_a_list_made_empty() {
    prints(
        r#"
def app(f: (i64) => i64): i64 {
    return f(0)
}

def main() {
    let ys: List<i64> = List::new()
    ys.push(7)
    println(app(def(i): ys[i]))
    println(app(def(i): ys.len() + i))
    println(ys[0])
}
"#,
        &["7", "1", "7"],
    );
}

#[test]
fn a_returned_closure_keeps_a_list_a_call_made() {
    prints(
        r#"
def made(): List<i64> {
    let q: List<i64> = [7, 8]
    return q
}

def mk(): (i64) => i64 {
    let ys = made()
    return def(i): ys[i]
}

def main() {
    let f = mk()
    println(f(1))
}
"#,
        &["8"],
    );
}

#[test]
fn a_closure_reads_a_struct_a_call_made() {
    prints(
        r#"
struct P { x: i64, y: i64 }

def app(f: (i64) => i64): i64 {
    return f(5)
}

def mk(): P {
    return P { x: 3, y: 4 }
}

def main() {
    let p = mk()
    println(app(def(i): p.x * 10 + p.y + i))
}
"#,
        &["39"],
    );
}

#[test]
fn a_closure_reads_the_parts_of_a_tuple_a_call_made() {
    prints(
        r#"
def app(f: (i64) => i64): i64 {
    return f(5)
}

def mk(): (i64, i64) {
    return (3, 4)
}

def main() {
    let p = mk()
    let (a, b) = p
    println(app(def(i): a * 10 + b + i))
}
"#,
        &["39"],
    );
}

#[test]
fn a_closure_reads_an_optional_a_call_made() {
    prints(
        r#"
def app(f: (i64) => i64): i64 {
    return f(5)
}

def mk(): ?i64 {
    return Some(3)
}

def main() {
    let p = mk()
    println(app(def(i): (p ?? 1) + i))
}
"#,
        &["8"],
    );
}

#[test]
fn a_closure_sees_a_list_grow() {
    prints(
        r#"
def made(a: i64): List<i64> {
    let q: List<i64> = [a, 8]
    return q
}

def app(f: (i64) => i64): i64 {
    return f(0)
}

def main() {
    let w = made(3)
    let f = def(i): w.len()
    w.push(1)
    let g: List<i64> = [1]
    let h = def(i): g.len()
    g.push(1)
    println(app(f))
    println(app(h))
}
"#,
        &["3", "2"],
    );
}

#[test]
fn a_closure_reads_a_list_of_strings_a_call_made() {
    prints(
        r#"
def made(): List<String> {
    return ["a", "b"]
}

def app(f: (i64) => String): String {
    return f(1)
}

def main() {
    let w = made()
    println(app(def(i): w[i]))
}
"#,
        &["b"],
    );
}

#[test]
fn a_closure_reads_a_list_made_in_a_branch() {
    prints(
        r#"
def made(a: i64): List<i64> {
    if a > 1 {
        return [a]
    }
    return [a, a]
}

def app(f: (i64) => i64): i64 {
    return f(0)
}

def main() {
    let w = made(3)
    println(app(def(i): w[i] * 10 + w.len()))
}
"#,
        &["31"],
    );
}

#[test]
fn a_literal_holds_lists_calls_made() {
    prints(
        r#"
def made(a: i64): List<i64> {
    let q: List<i64> = [a, 8]
    return q
}

def main() {
    let m = [made(1), made(2)]
    println(m[1][0] + m[0][1])
    println(m.len())
}
"#,
        &["10", "2"],
    );
}

#[test]
fn a_list_takes_lists_calls_made() {
    prints(
        r#"
def made(k: i64): List<i64> {
    let r: List<i64> = []
    r.push(k)
    r.push(k+1)
    return r
}

def main() {
    let m: List<List<i64>> = []
    m.push(made(1))
    m.push(made(2))
    println(m[1][0] * 10 + m[0][1])
    m[0] = made(7)
    println(m[0][1])
}
"#,
        &["22", "8"],
    );
}

#[test]
fn a_list_in_a_list_is_the_list_itself() {
    prints(
        r#"
def made(k: i64): List<i64> {
    let r: List<i64> = []
    r.push(k)
    r.push(k+1)
    return r
}

def main() {
    let a = made(1)
    let m: List<List<i64>> = []
    m.push(a)
    a.push(9)
    println(m[0].len())
    let n = [a, a]
    a.push(9)
    println(n[1].len())
    let b = a
    b.push(4)
    println(a.len())
    println(n[0][4])
}
"#,
        &["3", "4", "5", "4"],
    );
}

#[test]
fn lists_calls_made_are_inserted_and_popped() {
    prints(
        r#"
def made(k: i64): List<i64> {
    let r: List<i64> = []
    r.push(k)
    r.push(k+1)
    return r
}

def main() {
    let m: List<List<i64>> = [made(1)]
    m.insert_at(0, made(5))
    for i in 0..2 {
        println(m[i][0] + m[i][1] * 10)
    }
    let p = m.pop_last()
    println(p[1])
}
"#,
        &["65", "21", "2"],
    );
}

#[test]
fn a_field_holds_a_list_a_call_made() {
    prints(
        r#"
struct W { a: i64, items: List<i64>, z: i64 }

def made(a: i64): List<i64> {
    let q: List<i64> = [a, 8]
    return q
}

def main() {
    let w = W { a: 5, items: made(3), z: 6 }
    println(w.items[0] + w.a * 10 + w.z * 100 + w.items.len() * 1000)
}
"#,
        &["2653"],
    );
}

#[test]
fn a_field_is_given_a_list_a_call_made() {
    prints(
        r#"
struct W { a: i64, items: List<i64>, z: i64 }

def made(a: i64): List<i64> {
    let q: List<i64> = [a, 8]
    return q
}

def main() {
    let w = W { a: 5, items: [], z: 6 }
    w.items = made(3)
    println(w.items[0] + w.a * 10 + w.z * 100 + w.items.len() * 1000)
}
"#,
        &["2653"],
    );
}

#[test]
fn an_optional_holds_a_list_a_call_made() {
    prints(
        r#"
def made(a: i64): List<i64> {
    let q: List<i64> = [a, 8]
    return q
}

def main() {
    let w: ?List<i64> = Some(made(3))
    match w {
        case Some(v) {
            println(v[0] + v[1])
        }
        case None {
            println(0)
        }
    }
}
"#,
        &["11"],
    );
}

#[test]
fn a_tuple_holds_a_list_a_call_made() {
    prints(
        r#"
def made(a: i64): List<i64> {
    let q: List<i64> = [a, 8]
    return q
}

def main() {
    let w = (4, made(3))
    let (a, v) = w
    println(v[0] + v[1] + a)
}
"#,
        &["15"],
    );
}

#[test]
fn a_literal_knows_its_length() {
    prints(
        r#"
def main() {
    let m = [[1, 2], [3]]
    println(m.len())
    let k: List<List<i64>> = [[1, 2], [3]]
    println(k.len())
}
"#,
        &["2", "2"],
    );
}

#[test]
fn a_literal_of_variables_knows_its_length() {
    prints(
        r#"
def main() {
    let a: List<i64> = [1, 2]
    let m = [a, a]
    println(m.len())
}
"#,
        &["2"],
    );
}

#[test]
fn a_list_out_of_a_returned_optional() {
    prints(
        r#"
def mk(): ?List<i64> {
    return Some([1,2])
}

def main() {
    match mk() {
        case Some(v) {
            println(v.len())
        }
        case None {
            println(0)
        }
    }
}
"#,
        &["2"],
    );
}

#[test]
fn a_list_out_of_a_matched_struct() {
    prints(
        r#"
struct W { v: List<i64> }

def main() {
    let w = W { v: [1,2] }
    match w {
        case W {
            v
        }
        { println(v.len()) }
    }
}
"#,
        &["2"],
    );
}
