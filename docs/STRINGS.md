# Strings and characters in ZynML

A `String` is text. It does not change after it is made. A `char` is one
character of it: one Unicode scalar value, held in 32 bits.

```zynml
def main() {
    let s = "héllo"
    println(s[1])       // é
    println(s.len())    // 5
}
```

## Positions count characters

`s[i]` is the character at position `i`, and the first position is 0. A
position counts characters, not bytes, so `"héllo"[2]` is `l` although `é`
takes two bytes. `s.len()` counts the same way, so the last character is
`s[s.len() - 1]`.

One character that a reader sees can be more than one `char`. The letter `é`
can be one scalar value, or the letter `e` and a combining accent after it. A
flag and many emoji are several scalar values too. `len()` counts each of
them, and `s[i]` gives one of them.

An index is an integer of at most 64 bits. An index below zero, or at the
length or past it, ends the program with an error:

```
string index 5 is out of range: the string has 5 characters
```

`s[i] = c` is refused, because a string does not change. Build a new string
instead.

A `for` loop gives each character in turn:

```zynml
def count(s: String, wanted: char): i64 {
    let mut n: i64 = 0
    for c in s {
        if c == wanted { n = n + 1 }
    }
    return n
}
```

`s.into_iter()` gives the same characters through an iterator, which has
`map`, `filter`, `zip` and the rest. `collect()` makes a `List<char>` of what
it gives and `collect_string()` a string:

```zynml
let vowels = s.into_iter().filter(def(c): is_vowel(c)).collect_string()
```

`s[a..b]` is a new string with the characters from `a` up to `b`. [Lists,
loops, iterators and slices](SEQUENCES.md) has the forms a slice can take and the rules of
a loop.

`s[i]` makes no new string, and its cost does not grow with the string. ASCII
text is read at the position. A string of 64 bytes or more with other
characters in it has an index of its characters. A shorter one is counted
through from its start. A `for` loop reads each character by its position, so
the cost of a step does not grow with the string either, and a step makes
nothing. An iterator does the same, and is one allocation.

`String` has the methods `len` and `length`. An `impl String` that declares a
method by either name is refused.

## Character literals

A character goes in single quotes and has the escapes of a string literal:
`'a'`, `'é'`, `'\n'`, `'\''`, `'\x41'`, `'\u{20ac}'`. Two characters between
the quotes are an error.

## What a character does

| Use | Example |
| --- | --- |
| Compare by number | `c == 'a'`, `c < 'z'` |
| Match | `case 'x'`, `case '0'..='9'`, `case 'a'..'f'` |
| Show | `println(c)`, `f"{c}"`, `f"{c:>3}"` |
| Number of a character | `c as i64`, `c as u32` |
| Character with a number | `n as char` |
| Text of a character | `c as String` |
| Join to text | `s + c`, `c + s` |

`n as char` ends the program when `n` is not the number of a character: a
number below zero, one from `0xD800` to `0xDFFF`, or one past `0x10FFFF`.

A character is not a number. `c + 1`, `c == 97` and `let n: i64 = c` are
errors; convert with `as` first. Two characters do not add to text; write
`(a as String) + b`.

## In a module with no runtime

A program built ahead of time to a `.wasm` file tells its host why it stops,
through imports of the module `env`, and then traps. The module has each
import only when the program needs it.

| Import | Called with |
| --- | --- |
| `zrtl_string_index_error` | the index and the length, as `i64` |
| `zrtl_char_number_error` | the number, as `i64` |
| `zrtl_list_index_error` | the index, 1 when its type has a sign and 0 when not, and the length |
| `zrtl_slice_error` | the start, the end, flags, and the length |
| `zrtl_slice_step_error` | the step, and 1 when its type has a sign and 0 when not |

In the last three, a position is an `i64`, a sign or the flags are an `i32`,
and the import gives back an `i32` that is not read. The flags of a slice add
up: 1 when the type of the start has a sign, 2 when that of the end has one, 4
for `a..=b`, and 8 for a slice of text.

Text made at run time, such as `c as String`, needs the runtime and is not
available in such a module or in a native executable built ahead of time.
