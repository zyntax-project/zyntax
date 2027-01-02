//! Runtime intrinsics for string operations called by generated code.
//!
//! Strings in the Zyntax ABI use the ZRTL SDK layout (see
//! `zrtl::string`). A string compares by its bytes, and its address says
//! nothing about them, so lowering turns a comparison of two strings into
//! a call to one of these. Every tier then runs the same comparison.
//!
//! The characters of a string are reached the same way. A character is one
//! Unicode scalar value, held as its number in 32 bits, and a position
//! counts characters. The same numbers count the elements of a list, whose
//! code is written in line: only what is said of a position that is not
//! there is here.
//!
//! A call that cannot give an answer ends the program with a message. An
//! interpreter takes the message as its error instead, through
//! [`interpreted_string_symbols`] and [`take_failure`].
//!
//! Each backend that runs code registers them itself, through
//! [`string_runtime_symbols`].

/// Compares two strings for equality.
pub const STRING_EQUALS: &str = "zrtl_string_equals";
/// Orders two strings.
pub const STRING_COMPARE: &str = "zrtl_string_compare";

/// The character of a string at a position.
pub const STRING_CHAR: &str = "zrtl_string_char";
/// How many characters a string has.
pub const STRING_CHAR_COUNT: &str = "zrtl_string_char_count";
/// The string of one character.
pub const CHAR_TEXT: &str = "zrtl_char_text";
/// The character with a number.
pub const CHAR_FROM_INT: &str = "zrtl_char_from_int";

/// The characters of a string from one position up to another, every so
/// many: both are positions in it or its length, in order.
pub const STRING_SLICE: &str = "zrtl_string_slice";
/// Says that a list has nothing at an index.
pub const LIST_INDEX_ERROR: &str = "zrtl_list_index_error";
/// Says that a list or a string does not have the part asked for.
pub const SLICE_ERROR: &str = "zrtl_slice_error";
/// Says that a slice cannot go on by what it was told to.
pub const SLICE_STEP_ERROR: &str = "zrtl_slice_step_error";

/// What a call gives in place of a character when there is none, and what
/// one that only says what was wrong gives always. The caller stops there.
const NO_CHAR: i32 = -1;

const START_SIGNED: i32 = 1;
const END_SIGNED: i32 = 2;
const INCLUSIVE: i32 = 4;
const TEXT: i32 = 8;

/// What [`SLICE_ERROR`] is told of the bounds it is given.
pub fn slice_flags(start_signed: bool, end_signed: bool, inclusive: bool, text: bool) -> i32 {
    [
        (start_signed, START_SIGNED),
        (end_signed, END_SIGNED),
        (inclusive, INCLUSIVE),
        (text, TEXT),
    ]
    .into_iter()
    .filter_map(|(set, flag)| set.then_some(flag))
    .sum()
}

/// Compare two ZRTL strings for equality. Returns `1` for equal, `0`
/// otherwise.
///
/// # Safety
///
/// Both pointers must be either null or point at a valid ZRTL string.
/// Passing a non-string pointer triggers undefined behaviour.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zrtl_string_equals(a: *const i32, b: *const i32) -> i32 {
    unsafe { ::zrtl::string::string_equals(a, b) as i32 }
}

/// Order two ZRTL strings by their bytes: negative, zero or positive as
/// `a` sorts before, with or after `b`. Null sorts first.
///
/// # Safety
///
/// As for [`zrtl_string_equals`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zrtl_string_compare(a: *const i32, b: *const i32) -> i32 {
    let bytes =
        |s: *const i32| (!s.is_null()).then(|| unsafe { ::zrtl::string::string_as_bytes(s) });
    bytes(a).cmp(&bytes(b)) as i32
}

/// The character of `s` at `index`, or why there is none. The cost does
/// not grow with the string: one that is all ASCII is read at the
/// position, a long one has an index of its characters, and any other is
/// short enough to count through.
///
/// # Safety
///
/// `s` must be null or point at a valid ZRTL string.
unsafe fn char_at(s: *const i32, index: i64, signed: bool) -> Result<char, String> {
    use ::zrtl::string::{string_as_bytes, string_char_count, string_char_range};
    let count = unsafe { string_char_count(s) };
    let at = if signed {
        usize::try_from(index).ok()
    } else {
        usize::try_from(index as u64).ok()
    };
    let Some(at) = at.filter(|at| *at < count) else {
        return Err(format!(
            "string index {} is out of range: the string has {}",
            spelled(index, signed),
            counted(count as i64, "character")
        ));
    };
    let bytes = unsafe { string_as_bytes(s) };
    let first = if bytes.len() == count {
        &bytes[at..at + 1]
    } else {
        unsafe { string_char_range(s, at) }
            .and_then(|range| bytes.get(range))
            .unwrap_or_default()
    };
    // A byte of a string that is not text stands for no character.
    Ok(std::str::from_utf8(first)
        .ok()
        .and_then(|text| text.chars().next())
        .unwrap_or(char::REPLACEMENT_CHARACTER))
}

fn char_from_int(value: i64, signed: bool) -> Result<char, String> {
    let number = if signed {
        u32::try_from(value).ok()
    } else {
        u32::try_from(value as u64).ok()
    };
    number.and_then(char::from_u32).ok_or_else(|| {
        format!(
            "{} is not the number of a character",
            spelled(value, signed)
        )
    })
}

fn counted(count: i64, one: &str) -> String {
    let s = if count == 1 { "" } else { "s" };
    format!("{count} {one}{s}")
}

fn list_index_error(index: i64, signed: bool, len: i64) -> String {
    format!(
        "list index {} is out of range: the list has {}",
        spelled(index, signed),
        counted(len, "element")
    )
}

fn slice_error(start: i64, end: i64, flags: i32, len: i64) -> String {
    let (what, one) = if flags & TEXT != 0 {
        ("string", "character")
    } else {
        ("list", "element")
    };
    let (start_signed, end_signed) = (flags & START_SIGNED != 0, flags & END_SIGNED != 0);
    let dots = if flags & INCLUSIVE != 0 { "..=" } else { ".." };
    // Two bounds that are both there are in the wrong order.
    let there = |bound: i64| (0..=len).contains(&bound);
    let why = if there(start) && there(end) && start > end {
        "ends before it starts"
    } else {
        "is out of range"
    };
    format!(
        "{what} slice {}{dots}{} {why}: the {what} has {}",
        spelled(start, start_signed),
        spelled(end, end_signed),
        counted(len, one)
    )
}

fn slice_step_error(step: i64, signed: bool) -> String {
    format!(
        "slice step {} is not a positive number",
        spelled(step, signed)
    )
}

/// The characters of `s` from `start` up to `end`, every `step` of them.
///
/// # Safety
///
/// `s` must be null or point at a valid ZRTL string, and the numbers be as
/// [`STRING_SLICE`] says, with a positive `step`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zrtl_string_slice(
    s: *const i32,
    start: i64,
    end: i64,
    step: i64,
) -> *mut i32 {
    use ::zrtl::string::{
        string_as_bytes, string_char_offset, string_char_range, string_flags, string_slice,
    };
    if s.is_null() || start >= end {
        return ::zrtl::string::string_new("");
    }
    if step == 1 {
        let at = |index: i64| unsafe { string_char_offset(s, index as usize) };
        return match (at(start), at(end)) {
            (Some(start), Some(end)) => unsafe { string_slice(s, start, end) },
            _ => ::zrtl::string::string_new(""),
        };
    }
    let (bytes, flags) = unsafe { (string_as_bytes(s), string_flags(s)) };
    let mut taken = Vec::new();
    let mut at = Some(start);
    while let Some(index) = at.filter(|at| *at < end) {
        if let Some(range) = unsafe { string_char_range(s, index as usize) } {
            taken.extend_from_slice(&bytes[range]);
        }
        at = index.checked_add(step);
    }
    if flags & ::zrtl::string::TEXT == 0 {
        return ::zrtl::string::bytes_new(&taken);
    }
    ::zrtl::string::string_from_bytes(&taken)
}

/// Stop: a list of `len` elements has none at `index`. `signed` is as
/// [`zrtl_string_char`] has it.
#[cfg(not(target_arch = "wasm32"))]
#[unsafe(no_mangle)]
pub extern "C" fn zrtl_list_index_error(index: i64, signed: i32, len: i64) -> i32 {
    stop(&list_index_error(index, signed != 0, len))
}

/// Stop: what has `len` elements has no part from `start` to `end`.
/// `flags` are those of [`slice_flags`].
#[cfg(not(target_arch = "wasm32"))]
#[unsafe(no_mangle)]
pub extern "C" fn zrtl_slice_error(start: i64, end: i64, flags: i32, len: i64) -> i32 {
    stop(&slice_error(start, end, flags, len))
}

/// Stop: a slice takes every `step` elements.
#[cfg(not(target_arch = "wasm32"))]
#[unsafe(no_mangle)]
pub extern "C" fn zrtl_slice_step_error(step: i64, signed: i32) -> i32 {
    stop(&slice_step_error(step, signed != 0))
}

fn spelled(value: i64, signed: bool) -> String {
    if signed {
        value.to_string()
    } else {
        (value as u64).to_string()
    }
}

/// End the program: compiled code has no way to hand an error up.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn stop(message: &str) -> ! {
    use std::io::Write;
    let _ = std::io::stdout().flush();
    eprintln!("runtime error: {message}");
    // Threads that are still compiling keep what an orderly exit destroys.
    #[cfg(unix)]
    unsafe {
        libc::_exit(1)
    }
    #[cfg(not(unix))]
    std::process::exit(1)
}

/// The character of a string at a position, counted from zero. `signed` is
/// zero when `index` is the bits of an unsigned number.
///
/// # Safety
///
/// `s` must be null or point at a valid ZRTL string.
#[cfg(not(target_arch = "wasm32"))]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zrtl_string_char(s: *const i32, index: i64, signed: i32) -> i32 {
    match unsafe { char_at(s, index, signed != 0) } {
        Ok(c) => c as i32,
        Err(message) => stop(&message),
    }
}

/// The character with the number `value`, as [`zrtl_string_char`] reads it.
#[cfg(not(target_arch = "wasm32"))]
#[unsafe(no_mangle)]
pub extern "C" fn zrtl_char_from_int(value: i64, signed: i32) -> i32 {
    match char_from_int(value, signed != 0) {
        Ok(c) => c as i32,
        Err(message) => stop(&message),
    }
}

/// How many characters a string has; none when it is null.
///
/// # Safety
///
/// `s` must be null or point at a valid ZRTL string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zrtl_string_char_count(s: *const i32) -> i64 {
    unsafe { ::zrtl::string::string_char_count(s) as i64 }
}

/// The string of the character `c`.
#[unsafe(no_mangle)]
pub extern "C" fn zrtl_char_text(c: i32) -> *mut i32 {
    match u8::try_from(c) {
        Ok(c) => ::zrtl::string::char_text(c),
        Err(_) => {
            let c = char::from_u32(c as u32).unwrap_or(char::REPLACEMENT_CHARACTER);
            ::zrtl::string::string_new(c.encode_utf8(&mut [0; 4]))
        }
    }
}

thread_local! {
    static FAILURE: std::cell::Cell<Option<String>> = const { std::cell::Cell::new(None) };
}

/// Why the last call made for an interpreter on this thread gave nothing.
pub fn take_failure() -> Option<String> {
    FAILURE.with(|f| f.take())
}

/// The character as an interpreter is given it, with a failure set aside
/// for [`take_failure`].
fn held(found: Result<char, String>) -> i32 {
    match found {
        Ok(c) => c as i32,
        Err(message) => {
            FAILURE.with(|f| f.set(Some(message)));
            NO_CHAR
        }
    }
}

/// `(name, function pointer)` of each intrinsic, for compiled code.
#[cfg(not(target_arch = "wasm32"))]
pub fn string_runtime_symbols() -> [(&'static str, *const u8); 10] {
    [
        (STRING_EQUALS, zrtl_string_equals as *const u8),
        (STRING_COMPARE, zrtl_string_compare as *const u8),
        (STRING_CHAR, zrtl_string_char as *const u8),
        (STRING_CHAR_COUNT, zrtl_string_char_count as *const u8),
        (CHAR_TEXT, zrtl_char_text as *const u8),
        (CHAR_FROM_INT, zrtl_char_from_int as *const u8),
        (STRING_SLICE, zrtl_string_slice as *const u8),
        (LIST_INDEX_ERROR, zrtl_list_index_error as *const u8),
        (SLICE_ERROR, zrtl_slice_error as *const u8),
        (SLICE_STEP_ERROR, zrtl_slice_step_error as *const u8),
    ]
}

/// `(name, function pointer, parameters)` of each intrinsic, for an
/// interpreter.
#[cfg(not(target_arch = "wasm32"))]
pub fn interpreted_string_symbols() -> [(&'static str, *const u8, u8); 10] {
    unsafe extern "C" fn char(s: *const i32, index: i64, signed: i32) -> i32 {
        held(unsafe { char_at(s, index, signed != 0) })
    }
    extern "C" fn from_int(value: i64, signed: i32) -> i32 {
        held(char_from_int(value, signed != 0))
    }
    extern "C" fn index_error(index: i64, signed: i32, len: i64) -> i32 {
        held(Err(list_index_error(index, signed != 0, len)))
    }
    extern "C" fn part_error(start: i64, end: i64, flags: i32, len: i64) -> i32 {
        held(Err(slice_error(start, end, flags, len)))
    }
    extern "C" fn step_error(step: i64, signed: i32) -> i32 {
        held(Err(slice_step_error(step, signed != 0)))
    }
    [
        (STRING_EQUALS, zrtl_string_equals as *const u8, 2),
        (STRING_COMPARE, zrtl_string_compare as *const u8, 2),
        (STRING_CHAR, char as *const u8, 3),
        (STRING_CHAR_COUNT, zrtl_string_char_count as *const u8, 1),
        (CHAR_TEXT, zrtl_char_text as *const u8, 1),
        (CHAR_FROM_INT, from_int as *const u8, 2),
        (STRING_SLICE, zrtl_string_slice as *const u8, 4),
        (LIST_INDEX_ERROR, index_error as *const u8, 3),
        (SLICE_ERROR, part_error as *const u8, 4),
        (SLICE_STEP_ERROR, step_error as *const u8, 2),
    ]
}

/// `(name, function pointer, parameters)` of each intrinsic. An indirect
/// call checks its callee's type here, and the callers of these pass and
/// take `i64`.
#[cfg(target_arch = "wasm32")]
pub fn interpreted_string_symbols() -> [(&'static str, *const u8, u8); 10] {
    fn at(s: i64) -> *const i32 {
        s as usize as *const i32
    }
    extern "C" fn equals(a: i64, b: i64) -> i64 {
        unsafe { zrtl_string_equals(at(a), at(b)) as i64 }
    }
    extern "C" fn compare(a: i64, b: i64) -> i64 {
        unsafe { zrtl_string_compare(at(a), at(b)) as i64 }
    }
    extern "C" fn char(s: i64, index: i64, signed: i64) -> i64 {
        held(unsafe { char_at(at(s), index, signed != 0) }) as i64
    }
    extern "C" fn count(s: i64) -> i64 {
        unsafe { zrtl_string_char_count(at(s)) }
    }
    extern "C" fn text(c: i64) -> i64 {
        zrtl_char_text(c as i32) as usize as i64
    }
    extern "C" fn from_int(value: i64, signed: i64) -> i64 {
        held(char_from_int(value, signed != 0)) as i64
    }
    extern "C" fn slice(s: i64, start: i64, end: i64, step: i64) -> i64 {
        unsafe { zrtl_string_slice(at(s), start, end, step) as usize as i64 }
    }
    extern "C" fn index_error(index: i64, signed: i64, len: i64) -> i64 {
        held(Err(list_index_error(index, signed != 0, len))) as i64
    }
    extern "C" fn part_error(start: i64, end: i64, flags: i64, len: i64) -> i64 {
        held(Err(slice_error(start, end, flags as i32, len))) as i64
    }
    extern "C" fn step_error(step: i64, signed: i64) -> i64 {
        held(Err(slice_step_error(step, signed != 0))) as i64
    }
    [
        (STRING_EQUALS, equals as *const u8, 2),
        (STRING_COMPARE, compare as *const u8, 2),
        (STRING_CHAR, char as *const u8, 3),
        (STRING_CHAR_COUNT, count as *const u8, 1),
        (CHAR_TEXT, text as *const u8, 1),
        (CHAR_FROM_INT, from_int as *const u8, 2),
        (STRING_SLICE, slice as *const u8, 4),
        (LIST_INDEX_ERROR, index_error as *const u8, 3),
        (SLICE_ERROR, part_error as *const u8, 4),
        (SLICE_STEP_ERROR, step_error as *const u8, 2),
    ]
}

/// Whether `symbol` compares two strings.
pub fn is_string_comparison(symbol: &str) -> bool {
    matches!(symbol, STRING_EQUALS | STRING_COMPARE)
}

/// Whether `symbol` can end without an answer. An interpreter asks
/// [`take_failure`] after a call of one.
pub fn can_fail(symbol: &str) -> bool {
    matches!(symbol, STRING_CHAR | CHAR_FROM_INT) || only_fails(symbol)
}

/// Whether `symbol` does nothing but say why the program stops.
fn only_fails(symbol: &str) -> bool {
    matches!(symbol, LIST_INDEX_ERROR | SLICE_ERROR | SLICE_STEP_ERROR)
}

/// Whether `block` says why the program stops and does not go on.
pub(crate) fn only_says_why(block: &crate::hir::HirBlock) -> bool {
    use crate::hir::{HirCallable, HirInstruction, HirTerminator};
    matches!(block.terminator, HirTerminator::Unreachable)
        && block.instructions.iter().any(|inst| {
            matches!(inst, HirInstruction::Call { callee: HirCallable::Symbol(name), .. }
                if only_fails(name))
        })
}

/// Whether `symbol` is one of these: it reads its arguments, keeps none and
/// writes nothing its caller can read.
pub fn is_string_intrinsic(symbol: &str) -> bool {
    is_string_comparison(symbol)
        || can_fail(symbol)
        || matches!(symbol, STRING_CHAR_COUNT | CHAR_TEXT | STRING_SLICE)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ::zrtl::string::{encode_constant, string_free, string_new};

    fn chars_of(text: &str) {
        let s = string_new(text);
        let chars: Vec<char> = text.chars().collect();
        unsafe {
            assert_eq!(zrtl_string_char_count(s), chars.len() as i64);
            for (at, c) in chars.iter().enumerate() {
                assert_eq!(char_at(s, at as i64, true), Ok(*c), "{at} of {text}");
            }
            for past in [chars.len() as i64, -1, i64::MIN, i64::MAX] {
                assert!(char_at(s, past, true).is_err(), "{past} of {text}");
            }
            string_free(s);
        }
    }

    #[test]
    fn a_position_counts_characters() {
        for text in [
            "",
            "a",
            "hello",
            "h\u{e9}llo",
            "\u{20ac}",
            "\u{1f600}a\u{df}",
        ] {
            chars_of(text);
            // Long enough for the index of characters.
            chars_of(&text.repeat(80));
        }
    }

    #[test]
    fn a_failure_names_the_index_and_the_length() {
        let s = string_new("h\u{e9}");
        let why = |index, signed| unsafe { char_at(s, index, signed) }.unwrap_err();
        assert_eq!(
            why(2, true),
            "string index 2 is out of range: the string has 2 characters"
        );
        assert!(why(-1, true).contains("index -1 "));
        assert!(why(-1, false).contains("index 18446744073709551615 "));
        let one = string_new("x");
        let why = unsafe { char_at(one, 1, true) }.unwrap_err();
        assert!(why.ends_with("has 1 character"), "{why}");
        let none = unsafe { char_at(std::ptr::null(), 0, true) }.unwrap_err();
        assert!(none.ends_with("has 0 characters"), "{none}");
        unsafe {
            string_free(s);
            string_free(one);
        }
    }

    #[test]
    fn a_byte_that_is_not_text_is_no_character() {
        let image = encode_constant(b"a\xff");
        // The image is moved to where a header may lie.
        let words: Vec<u128> = image
            .chunks_exact(16)
            .map(|c| u128::from_ne_bytes(c.try_into().unwrap()))
            .collect();
        let s = words.as_ptr() as *const i32;
        unsafe {
            assert_eq!(char_at(s, 0, true), Ok('a'));
            assert_eq!(char_at(s, 1, true), Ok(char::REPLACEMENT_CHARACTER));
            assert!(char_at(s, 2, true).is_err());
        }
    }

    #[test]
    fn a_slice_takes_characters() {
        for text in ["", "a", "hello", "h\u{e9}l\u{20ac}\u{1f600}o"] {
            for text in [text.to_string(), text.repeat(40)] {
                let s = string_new(&text);
                let chars: Vec<char> = text.chars().collect();
                let len = chars.len();
                for start in (0..=len).filter(|at| *at < 7 || at + 3 > len) {
                    for end in (start..=len).filter(|at| *at < 9 || at + 3 > len) {
                        for step in [1, 2, 7, i64::MAX] {
                            let want: String = chars[start..end]
                                .iter()
                                .step_by(usize::try_from(step).unwrap_or(usize::MAX))
                                .collect();
                            unsafe {
                                let part = zrtl_string_slice(s, start as i64, end as i64, step);
                                assert_eq!(
                                    ::zrtl::string::string_as_str(part),
                                    Some(want.as_str()),
                                    "{start}..{end} by {step} of {text}"
                                );
                                assert_eq!(
                                    zrtl_string_char_count(part),
                                    want.chars().count() as i64
                                );
                                string_free(part);
                            }
                        }
                    }
                }
                unsafe { string_free(s) };
            }
        }
    }

    #[test]
    fn what_is_said_of_a_position_in_a_list() {
        assert_eq!(
            list_index_error(5, true, 5),
            "list index 5 is out of range: the list has 5 elements"
        );
        assert!(
            list_index_error(-1, true, 1).ends_with("-1 is out of range: the list has 1 element")
        );
        let error = |start, end, inclusive, text, len| {
            slice_error(start, end, slice_flags(true, true, inclusive, text), len)
        };
        assert_eq!(
            error(2, 9, false, false, 5),
            "list slice 2..9 is out of range: the list has 5 elements"
        );
        assert_eq!(
            error(-1, 5, true, true, 5),
            "string slice -1..=5 is out of range: the string has 5 characters"
        );
        assert_eq!(
            error(3, 2, false, false, 5),
            "list slice 3..2 ends before it starts: the list has 5 elements"
        );
        assert!(
            slice_error(-1, 0, slice_flags(false, true, false, false), 1)
                .contains("18446744073709551615..0 is out of range")
        );
        assert_eq!(
            slice_step_error(0, true),
            "slice step 0 is not a positive number"
        );
    }

    #[test]
    fn a_number_is_a_character_or_not() {
        assert_eq!(char_from_int(0x1f600, true), Ok('\u{1f600}'));
        assert_eq!(char_from_int(0, false), Ok('\0'));
        for value in [-1, 0xd800, 0xdfff, 0x11_0000, i64::MAX] {
            assert!(char_from_int(value, true).is_err(), "{value}");
        }
        assert!(char_from_int(i64::MIN, false).is_err());
    }

    #[test]
    fn the_text_of_a_character() {
        for c in ['a', '\0', '\u{e9}', '\u{20ac}', '\u{1f600}'] {
            let s = zrtl_char_text(c as i32);
            unsafe {
                assert_eq!(
                    ::zrtl::string::string_as_str(s),
                    Some(c.to_string().as_str())
                );
                string_free(s);
            }
        }
    }

    #[test]
    fn an_interpreter_takes_the_failure() {
        assert_eq!(held(Err("why".to_string())), NO_CHAR);
        assert_eq!(take_failure().as_deref(), Some("why"));
        assert_eq!(take_failure(), None);
        assert_eq!(held(Ok('a')), 'a' as i32);
        assert_eq!(take_failure(), None);
    }
}
