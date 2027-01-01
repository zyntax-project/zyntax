//! Reading a field of a value struct that is itself a field of another
//! value struct.
//!
//! Each level is read at the offset and width its own declaration gives,
//! so a neighbouring field never shows in the result.

use zynml::ZynML;

const SRC: &str = r#"
struct Point { x: i64, y: i64 }
struct Line { from: Point, to: Point }

def from_x(): i64 {
    let l = Line { from: Point { x: 1, y: 2 }, to: Point { x: 3, y: 4 } }
    return l.from.x
}
def from_y(): i64 {
    let l = Line { from: Point { x: 1, y: 2 }, to: Point { x: 3, y: 4 } }
    return l.from.y
}
def to_x(): i64 {
    let l = Line { from: Point { x: 1, y: 2 }, to: Point { x: 3, y: 4 } }
    return l.to.x
}
def to_y(): i64 {
    let l = Line { from: Point { x: 1, y: 2 }, to: Point { x: 3, y: 4 } }
    return l.to.y
}
"#;

#[test]
fn a_nested_value_struct_read_is_correct() {
    let mut rt = ZynML::new().expect("rt");
    rt.load_source(SRC).expect("load");
    for (f, want) in [("from_x", 1i64), ("from_y", 2), ("to_x", 3), ("to_y", 4)] {
        let got: i64 = rt.call_with_result(f).expect("call");
        assert_eq!(got, want, "{f} read the wrong value");
    }
}

/// The half that does work today, kept un-ignored so a fix to the
/// above cannot silently break it.
#[test]
fn the_second_nested_field_reads_correctly() {
    let mut rt = ZynML::new().expect("rt");
    rt.load_source(SRC).expect("load");
    let x: i64 = rt.call_with_result("to_x").expect("call");
    let y: i64 = rt.call_with_result("to_y").expect("call");
    assert_eq!((x, y), (3, 4));
}

#[test]
fn a_field_keeps_its_type_when_a_loop_replaces_the_struct() {
    const LOOPS: &str = r#"
struct Pair { re: f64, im: f64 }
def main(): f64 {
    let mut i: i64 = 0
    let mut sum: f64 = 0.0
    while i < 2 {
        let mut z = Pair { re: 0.5, im: 0.25 }
        let mut k: i64 = 0
        while k < 3 {
            z = Pair { re: z.re + 1.0, im: z.im }
            k = k + 1
        }
        sum = sum + z.re + z.im
        i = i + 1
    }
    return sum
}
"#;
    let mut rt = ZynML::new().expect("rt");
    rt.load_source(LOOPS).expect("load");
    let got: f64 = rt.call_with_result("main").expect("call");
    assert_eq!(got, 7.5);
}
