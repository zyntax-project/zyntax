//! String literals, and values shown in them by a format.

use crate::{prints, refuses};

#[test]
fn escapes() {
    prints(
        r#"
def main() {
    println("a\nb\tc\"d\\e")
}
"#,
        &["a", "b	c\"d\\e"],
    );
}

#[test]
fn triple_quotes() {
    prints(
        r#"
def main() { println("""x "q"
y""") }
"#,
        &["x \"q\"", "y"],
    );
}

#[test]
fn escapes_around_a_field() {
    prints(
        r#"
def main() {
    let a = 5
    println(f"a\n{a}\"")
}
"#,
        &["a", "5\""],
    );
}

#[test]
fn triple_quotes_around_a_field() {
    prints(
        r#"
def main() { let a = 5
 println(f"""n: {a}
"q" z""") }
"#,
        &["n: 5", "\"q\" z"],
    );
}

#[test]
fn doubled_braces() {
    prints(
        r#"
def main() {
    let a = 5
    println(f"{{{a}}}")
}
"#,
        &["{5}"],
    );
}

#[test]
fn fractions_by_a_format() {
    prints(
        r#"
def main() {
    let x = 3.14159
    println(f"{x:.2f};{x:8.3f};{x:.0f}")
}
"#,
        &["3.14;   3.142;3"],
    );
}

#[test]
fn integers_by_a_format() {
    prints(
        r#"
def main() {
    let x = 42
    println(f"{x:5};{x:05d};{x:x};{x:<5};{x:>5};{x:^6}")
}
"#,
        &["   42;00042;2a;42   ;   42;  42  "],
    );
}

#[test]
fn signs_widths_and_bases() {
    prints(
        r#"
def main() {
    let x: f64 = -1234.5
    let n = -42
    let u: u8 = 200
    let s = "h\u{e9}y"
    println(f"[{x:+.1f}][{x:012.2f}][{x:e}][{0.256:.1%}][{x:10}][{n:#>6}][{n:=+6d}][{u:b}][{u:X}][{n:x}][{n:.1f}]")
    println(f"[{s:5}][{s:>5}][{s:.2}][{true:^6}][{u:+}]")
}
"#,
        &[
            "[-1234.5][-00001234.50][-1.234500e+03][25.6%][   -1234.5][###-42][-   42][11001000][C8][-2a][-42.0]",
            "[héy  ][  héy][hé][ true ][+200]",
        ],
    );
}

#[test]
fn text_is_not_indexed() {
    refuses(
        r#"
def main() {
    let s = "héllo"
    println(s[0])
}
"#,
        &["text is not indexed"],
    );
}
