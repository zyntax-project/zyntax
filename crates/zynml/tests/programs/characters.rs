//! A position in a string counts characters, and the character there is a
//! value of its own.

use crate::{prints, refuses, stops};

#[test]
fn each_character_of_a_string() {
    prints(
        r##"
def show(s: String) {
    let mut i = 0
    while i < s.len() {
        println(s[i])
        i = i + 1
    }
    println(s.len())
}

def main() {
    show("")
    show("abc")
    show("héß")
    show("a€")
    show("😀z")
    println("héllo"[1])
}
"##,
        &[
            "0", "a", "b", "c", "3", "h", "é", "ß", "3", "a", "€", "2", "😀", "z", "2", "é",
        ],
    );
}

#[test]
fn the_first_and_the_last() {
    prints(
        r##"
def main() {
    let s = "naïve 😀"
    println(f"{s[0]}{s[s.len() - 1]}")
    let n: u8 = 2
    println(s[n])
    let m: u64 = 2
    println(s[m])
}
"##,
        &["n😀", "ï", "ï"],
    );
}

#[test]
fn a_long_string() {
    prints(
        r##"
def hash(s: String): i64 {
    let mut i = 0
    let mut h: i64 = 7
    while i < s.len() {
        h = (h * 31 + (s[i] as i64)) % 1000003
        i = i + 1
    }
    return h
}

def main() {
    let mut plain = "abcdefgh"
    let mut mixed = "aé€😀"
    let mut i = 0
    while i < 6 {
        plain = plain + plain
        mixed = mixed + mixed
        i = i + 1
    }
    println(plain.len())
    println(mixed.len())
    println(f"{plain[511]}{mixed[255]}{mixed[64]}{mixed[69]}{mixed[138]}")
    println(hash(plain))
    println(hash(mixed))
}
"##,
        &["512", "256", "h😀aé€", "138733", "687037"],
    );
}

#[test]
fn a_string_made_at_run_time() {
    prints(
        r##"
def name(n: i64): String {
    return f"é{n}€"
}

def main() {
    let s = name(42)
    println(s.len())
    println(f"{s[0]}|{s[1]}|{s[2]}|{s[3]}")
    println((s + "😀")[4])
}
"##,
        &["4", "é|4|2|€", "😀"],
    );
}

#[test]
fn one_past_the_end_has_no_character() {
    stops(
        r##"
def at(s: String, i: i64): char {
    return s[i]
}

def main() {
    println("before")
    let s = "héllo"
    println(at(s, s.len()))
    println("after")
}
"##,
        &["before"],
        &["string index 5 is out of range: the string has 5 characters"],
    );
}

#[test]
fn a_position_below_zero_has_no_character() {
    stops(
        r##"
def at(s: String, i: i64): char {
    return s[i]
}

def main() {
    println("before")
    let s = "héllo"
    println(at(s, 0 - 1))
    println("after")
}
"##,
        &["before"],
        &["string index -1 is out of range: the string has 5 characters"],
    );
}

#[test]
fn a_literal_below_zero_has_no_character() {
    stops(
        r##"
def at(s: String, i: i64): char {
    return s[i]
}

def main() {
    println("before")
    let s = "h"
    println(at(s, -1))
    println("after")
}
"##,
        &["before"],
        &["string index -1 is out of range: the string has 1 character"],
    );
}

#[test]
fn the_empty_string_has_no_character() {
    stops(
        r##"
def at(s: String, i: i64): char {
    return s[i]
}

def main() {
    println("before")
    let s = ""
    println(at(s, 0))
    println("after")
}
"##,
        &["before"],
        &["string index 0 is out of range: the string has 0 characters"],
    );
}

#[test]
fn a_position_past_a_signed_word() {
    stops(
        r##"
def main() {
    let i: u64 = 18446744073709551615
    println("abc"[i])
}
"##,
        &[],
        &["string index 18446744073709551615 is out of range"],
    );
}

#[test]
fn a_position_in_a_loop_that_runs_long() {
    stops(
        r##"
def main() {
    let s = "aé€"
    let mut i = 0
    let mut seen = 0
    while i < 100000 {
        if s[i % 3] == 'é' { seen = seen + 1 }
        i = i + 1
    }
    println(seen)
    while true {
        if s[i] == 'x' { seen = 0 }
        i = i + 1
    }
}
"##,
        &["33333"],
        &["string index 100000 is out of range: the string has 3 characters"],
    );
}

#[test]
fn literals() {
    prints(
        r##"
def main() {
    println('a')
    println('é')
    println('😀')
    println('"')
    println("'")
    println(f"[{'\''}][{'\\'}][{'\t'}]")
    println('\u{20ac}')
    println('\x41')
    println('\n' as i64)
    println('\0' as i64)
}
"##,
        &["a", "é", "😀", "\"", "'", "['][\\][	]", "€", "A", "10", "0"],
    );
}

#[test]
fn a_literal_holds_one_character() {
    refuses(
        r##"
def main() {
    println('ab')
}
"##,
        &["more than one character"],
    );
}

#[test]
fn comparisons() {
    prints(
        r##"
def main() {
    let s = "aé"
    let a = s[0]
    println(f"{a == 'a'} {a != 'a'} {a < 'b'} {a <= 'a'} {a > 'é'} {a >= 'é'}")
    println(f"{s[1] == 'é'} {s[1] > 'z'} {s[0] == s[1]} {'😀' > '€'}")
}
"##,
        &["true false true true false false", "true true false true"],
    );
}

#[test]
fn patterns() {
    prints(
        r##"
def kind(c: char): String {
    match c {
        case '0'..='9' { return "digit" }
        case 'a'..='z' | 'A'..='Z' { return "letter" }
        case ' ' | '\t' | '\n' { return "space" }
        case 'é' { return "accent" }
        case _ { return "other" }
    }
}

def main() {
    let s = "a7 Zé€"
    let mut i = 0
    while i < s.len() {
        println(kind(s[i]))
        i = i + 1
    }
}
"##,
        &["letter", "digit", "space", "letter", "accent", "other"],
    );
}

#[test]
fn patterns_that_take_every_character() {
    prints(
        r##"
def half(c: char): i64 {
    match c {
        case '\0'..='\u{d7ff}' { return 1 }
        case '\u{e000}'..='\u{10ffff}' { return 2 }
    }
}

def main() {
    println(half('a') * 10 + half('😀'))
}
"##,
        &["12"],
    );
}

#[test]
fn patterns_that_leave_characters_out() {
    refuses(
        r##"
def f(c: char): i64 {
    match c {
        case '\0'..='z' { return 1 }
    }
}

def main() {
    println(f('a'))
}
"##,
        &["'{'"],
    );
}

#[test]
fn a_number_is_no_pattern_for_a_character() {
    refuses(
        r##"
def f(c: char): i64 {
    match c {
        case 97 { return 1 }
        case _ { return 2 }
    }
}

def main() {
    println(f('a'))
}
"##,
        &["of type char"],
    );
}

#[test]
fn shown_in_text() {
    prints(
        r##"
def main() {
    let c = "é"[0]
    println(f"[{c}][{c:>3}][{c:_<3}][{c as i64}]")
    print(c)
    print('!')
    println("")
}
"##,
        &["[é][  é][é__][233]", "é!"],
    );
}

#[test]
fn conversions() {
    prints(
        r##"
def main() {
    let c = 'é'
    println(c as i64)
    println(c as u32)
    println(233 as char)
    let n: i64 = 128512
    println(n as char)
    let u: u8 = 65
    println(u as char)
    let w: u64 = 8364
    println(w as char)
    println((((('a' as i64) + 1)) as char))
    let s = c as String
    println(s.len())
    println(s + "!")
}
"##,
        &["233", "233", "é", "😀", "A", "€", "b", "1", "é!"],
    );
}

#[test]
fn a_half_of_a_pair_is_no_character() {
    stops(
        r##"
def turn(n: i64): char {
    return n as char
}

def main() {
    println("before")
    println(turn(55296))
}
"##,
        &["before"],
        &["55296 is not the number of a character"],
    );
}

#[test]
fn a_number_below_zero_is_no_character() {
    stops(
        r##"
def turn(n: i64): char {
    return n as char
}

def main() {
    println("before")
    println(turn(0 - 1))
}
"##,
        &["before"],
        &["-1 is not the number of a character"],
    );
}

#[test]
fn a_number_past_the_last_is_no_character() {
    stops(
        r##"
def turn(n: u64): char {
    return n as char
}

def main() {
    println("before")
    println(turn(1114112))
}
"##,
        &["before"],
        &["1114112 is not the number of a character"],
    );
}

#[test]
fn a_literal_that_is_no_character() {
    refuses(
        r##"
def main() {
    println(1114112 as char)
}
"##,
        &["1114112 is not the number of a character"],
    );
}

#[test]
fn a_fraction_is_no_character() {
    refuses(
        r##"
def main() {
    println(65.0 as char)
}
"##,
        &["cannot be converted to char"],
    );
}

#[test]
fn joined_to_text() {
    prints(
        r##"
def reversed(s: String): String {
    let mut out = ""
    let mut i = s.len()
    while i > 0 {
        i = i - 1
        out = out + s[i]
    }
    return out
}

def main() {
    println(reversed("héllo 😀"))
    println('a' + "b")
    let t = 'é' + "t" + 'é'
    println(t.len())
    println(t)
}
"##,
        &["😀 olléh", "ab", "3", "été"],
    );
}

#[test]
fn held_in_other_values() {
    prints(
        r##"
struct Token { kind: char, at: i64, after: char }

struct Bx<T> { v: T }

enum Lexeme { Sign(char), Number(i64), End }

def id<T>(x: T): T {
    x
}

def spell(l: Lexeme): String {
    match l {
        case Sign(c) { return f"sign {c}" }
        case Number(n) { return f"number {n}" }
        case End { return "end" }
    }
}

def main() {
    let s = "+é7"
    let cs = [s[0], s[1], 'z']
    println(f"{cs[0]}{cs[1]}{cs[2]} {cs.len()}")
    let mut more: List<char> = []
    more.push('x')
    more.push(s[1])
    more[0] = '€'
    println(f"{more[0]}{more[1]}")
    let t = Token { kind: s[0], at: 5000000000, after: 'é' }
    println(f"{t.kind} {t.at} {t.after}")
    let b = Bx { v: s[1] }
    println(b.v)
    println(id(s[1]))
    println(id('q'))
    println(spell(Lexeme::Sign(s[0])))
    println(spell(Lexeme::Number(7)))
    println(spell(Lexeme::End))
    let (left, right) = ('a', 1)
    println(left)
}
"##,
        &[
            "+éz 3",
            "€é",
            "+ 5000000000 é",
            "é",
            "é",
            "q",
            "sign +",
            "number 7",
            "end",
            "a",
        ],
    );
}

#[test]
fn in_a_closure() {
    prints(
        r##"
def count(s: String, f: (char) => bool): i64 {
    let mut i = 0
    let mut n: i64 = 0
    while i < s.len() {
        if f(s[i]) { n = n + 1 }
        i = i + 1
    }
    return n
}

def main() {
    let wanted = 'é'
    println(count("été à l'été", def(c): c == wanted))
    println(count("a1b22", def(c): c >= '0' && c <= '9'))
}
"##,
        &["4", "3"],
    );
}

#[test]
fn from_a_function_without_a_stated_type() {
    prints(
        r##"
def first(s: String) {
    return s[0]
}

def main() {
    let c = first("éa")
    println(c)
    let d = 'y' if c == 'é' else 'n'
    println(d)
}
"##,
        &["é", "y"],
    );
}

#[test]
fn as_any_value() {
    prints(
        r##"
struct Holder { v: Any }

def show(x: Any) {
    println(x)
}

def main() {
    show('é')
    show("a€"[1])
    let h = Holder { v: '😀' }
    println(h.v)
}
"##,
        &["é", "€", "😀"],
    );
}

#[test]
fn a_character_is_not_assigned_to() {
    refuses(
        r##"
def main() {
    let mut s = "abc"
    s[0] = 'x'
}
"##,
        &["a string does not change"],
    );
}

#[test]
fn a_character_is_no_number() {
    refuses(
        r##"
def main() {
    let n: i64 = "abc"[0]
    println(n)
}
"##,
        &["char"],
    );
}

#[test]
fn a_number_is_not_a_character() {
    refuses(
        r##"
def main() {
    let c: char = 97
    println(c)
}
"##,
        &["char"],
    );
}

#[test]
fn a_character_and_a_number_do_not_add() {
    refuses(
        r##"
def main() {
    println('a' + 1)
}
"##,
        &["'+' is not defined between char"],
    );
}

#[test]
fn two_characters_do_not_add() {
    refuses(
        r##"
def main() {
    println('a' + 'b')
}
"##,
        &["'+' is not defined between char and char"],
    );
}

#[test]
fn a_character_and_a_number_are_not_compared() {
    refuses(
        r##"
def main() {
    println("abc"[0] == 97)
}
"##,
        &["'==' is not defined between char"],
    );
}

#[test]
fn a_character_has_no_sign() {
    refuses(
        r##"
def main() {
    let c = 'a'
    println(-c)
}
"##,
        &["no sign"],
    );
}

#[test]
fn a_fraction_is_no_position() {
    refuses(
        r##"
def main() {
    println("abc"[1.5])
}
"##,
        &["a position in a string"],
    );
}

#[test]
fn a_truth_is_no_position() {
    refuses(
        r##"
def main() {
    println("abc"[true])
}
"##,
        &["a position in a string"],
    );
}

#[test]
fn a_global() {
    prints(
        r#"
STAR: char = '★'

def main() {
    println(STAR)
    println(STAR == '★')
    println(f"{STAR}{STAR as i64}")
}
"#,
        &["★", "true", "★9733"],
    );
}

#[test]
fn absent_or_present() {
    prints(
        r#"
def find(s: String, i: i64): ?char {
    if i < s.len() { return Some(s[i]) }
    return None
}

def main() {
    println(find("aé", 1) ?? '-')
    println(find("aé", 2) ?? '-')
    match find("aé", 0) {
        case Some('a') { println("an a") }
        case Some(c) { println(c) }
        case None { println("none") }
    }
}
"#,
        &["é", "-", "an a"],
    );
}

#[test]
fn in_tuples() {
    prints(
        r#"
def main() {
    let s = "é1"
    println((s[0], 1) == ('é', 1))
    println((s[0], 1) == ('e', 1))
    match (s[0], s[1]) {
        case ('a', _) { println("a") }
        case (c, '0'..='9') { println(f"{c} and a digit") }
        case _ { println("other") }
    }
}
"#,
        &["true", "false", "é and a digit"],
    );
}

#[test]
fn over_a_range() {
    prints(
        r#"
def main() {
    let s = "añ😀"
    for i in range(0, s.len()) {
        print(s[i])
        print(' ')
    }
    println("")
}
"#,
        &["a ñ 😀 "],
    );
}

#[test]
fn through_an_async_function_and_a_fiber() {
    prints(
        r#"
async def pick(s: String, c: char): char {
    if s[0] == c { return s[1] }
    return c
}

fiber def each(s: String): char {
    let i = 0
    while i < s.len() {
        yield s[i]
        i = i + 1
    }
}

async def main() {
    println(await pick("é€", 'é'))
    println(await pick("é€", 'x'))
    let g = each("a😀")
    while let Some(c) = g.next() { println(c) }
}
"#,
        &["€", "x", "a", "😀"],
    );
}

#[test]
fn a_position_past_the_end_in_an_argument_and_an_operand() {
    stops(
        r#"
def both(a: char, b: char): bool {
    return a == b
}

def main() {
    let s = "ab"
    println(both(s[0], s[1]))
    println(s[0] == s[1] || both(s[1], s[2]))
}
"#,
        &["false"],
        &["string index 2 is out of range: the string has 2 characters"],
    );
}

#[test]
fn in_a_struct_before_a_wider_field() {
    prints(
        r#"
struct Run { c: char, n: i64 }

def runs(s: String): List<Run> {
    let mut out: List<Run> = []
    let mut i = 0
    while i < s.len() {
        let c = s[i]
        let mut n: i64 = 0
        while i < s.len() && s[i] == c {
            n = n + 1
            i = i + 1
        }
        out.push(Run { c: c, n: n })
    }
    return out
}

def main() {
    let found = runs("aaabccéé€")
    for i in range(0, found.len()) { print(f"{found[i].c}{found[i].n}") }
    println("")
}
"#,
        &["a3b1c2é2€1"],
    );
}

#[test]
fn a_position_past_the_end_in_an_async_function() {
    stops(
        r#"
async def pick(s: String, i: i64): char {
    return s[i]
}

async def main() {
    println(await pick("é", 0))
    println(await pick("é", 1))
    println("after")
}
"#,
        &["é"],
        &["string index 1 is out of range: the string has 1 character"],
    );
}

#[test]
fn a_global_string() {
    prints(
        r#"
NAME: String = "hé€"

def main() {
    println(NAME[2])
    let name = NAME
    println(name.len())
    println(name[1])
}
"#,
        &["€", "3", "é"],
    );
}
