//! What a handler gives is what the performer gets, zero and negative
//! numbers included.

use crate::prints;

#[test]
fn a_handler_that_returns() {
    prints(
        r#"
effect Ask {
    def ask(x: i64): i64
}

handler Same for Ask {
    def ask(x: i64): i64 {
        return x
    }
}

@effect(Ask)
def f(a: i64): i64 {
    let v = ask(a)
    println("once")
    return v
}

def main() {
    println(f(4))
    println(f(0))
    println(f(-3))
}
"#,
        &["once", "4", "once", "0", "once", "-3"],
    );
}

#[test]
fn a_handler_that_resumes() {
    prints(
        r#"
effect Ask {
    def ask(x: i64): i64
}

handler Same for Ask {
    def ask(x: i64, k: Resume<i64>): i64 {
        return k(x)
    }
}

@effect(Ask)
def f(a: i64): i64 {
    let v = ask(a)
    println("once")
    return v
}

def main() {
    println(f(4))
    println(f(0))
    println(f(-3))
}
"#,
        &["once", "4", "once", "0", "once", "-3"],
    );
}

#[test]
fn a_handler_that_gives_up() {
    prints(
        r#"
effect Ask {
    def ask(x: i64): i64
}

handler Same for Ask {
    def ask(x: i64, k: Resume<i64>): i64 {
        if x > 0 {
            return k(x)
        }
        println("no")
        return x
    }
}

@effect(Ask)
def f(a: i64): i64 {
    let v = ask(a)
    println("once")
    return v
}

def main() {
    println(f(4))
    println(f(-3))
    println(f(0))
}
"#,
        &["once", "4", "no", "-3", "no", "0"],
    );
}
