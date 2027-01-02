//! Fields and integers of every width keep their places and their values.

use crate::prints;

#[test]
fn narrow_fields_of_the_elements_of_a_list() {
    prints(
        r#"
struct T { a: i8, b: i32, c: u16, d: f32, e: bool, f: i64 }
def main() {
    let ts: List<T> = []
    for i in 0..3 { ts.push(T { a: -1, b: (i * -7) as i32, c: 65535, d: 0.5, e: i == 1, f: i }) }
    println(ts[2].a)
    println(ts[2].b)
    println(ts[2].c)
    println(ts[2].d as f64)
    println(ts[1].e)
    println(ts[2].e)
    println(ts[2].f)
}
"#,
        &["-1", "-14", "65535", "0.5", "true", "false", "2"],
    );
}

#[test]
fn a_struct_of_two_widths_in_a_list() {
    prints(
        r#"
struct R { a: u8, c: i16 }
def main() {
    let xs: List<R> = []
    for i in 0..3 { xs.push(R { a: (i * 60) as u8, c: (0 - i) as i16 }) }
    println(xs[2].a)
    println(xs[2].c)
    println(xs[1].c)
    println(xs.len())
}
"#,
        &["120", "-2", "-1", "3"],
    );
}

#[test]
fn a_mixed_struct_in_a_list() {
    prints(
        r#"
struct R { a: u8, b: f64, c: i16 }
def main() {
    let xs: List<R> = []
    for i in 0..5 { xs.push(R { a: (i * 60) as u8, b: i as f64 * 0.5, c: (0 - i) as i16 }) }
    let r = xs[4]
    println(r.a)
    println(r.b)
    println(r.c)
    println(xs[1].b + xs[3].b)
}
"#,
        &["240", "2", "-4", "2"],
    );
}
