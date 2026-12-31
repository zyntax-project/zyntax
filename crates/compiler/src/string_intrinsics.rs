//! Runtime intrinsics for string operations called by generated code.
//!
//! Strings in the Zyntax ABI use the ZRTL SDK layout (see
//! `zrtl::string`). A string compares by its bytes, and its address says
//! nothing about them, so lowering turns a comparison of two strings into
//! a call to one of these. Every tier then runs the same comparison.
//!
//! Each backend that runs code registers them itself, through
//! [`string_runtime_symbols`].

/// Compares two strings for equality.
pub const STRING_EQUALS: &str = "zrtl_string_equals";
/// Orders two strings.
pub const STRING_COMPARE: &str = "zrtl_string_compare";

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

/// `(name, function pointer)` of each intrinsic.
#[cfg(not(target_arch = "wasm32"))]
pub fn string_runtime_symbols() -> [(&'static str, *const u8); 2] {
    [
        (STRING_EQUALS, zrtl_string_equals as *const u8),
        (STRING_COMPARE, zrtl_string_compare as *const u8),
    ]
}

/// `(name, function pointer)` of each intrinsic. An indirect call checks
/// its callee's type here, and the callers of these pass and take `i64`.
#[cfg(target_arch = "wasm32")]
pub fn string_runtime_symbols() -> [(&'static str, *const u8); 2] {
    extern "C" fn equals(a: i64, b: i64) -> i64 {
        unsafe { zrtl_string_equals(a as usize as *const i32, b as usize as *const i32) as i64 }
    }
    extern "C" fn compare(a: i64, b: i64) -> i64 {
        unsafe { zrtl_string_compare(a as usize as *const i32, b as usize as *const i32) as i64 }
    }
    [
        (STRING_EQUALS, equals as *const u8),
        (STRING_COMPARE, compare as *const u8),
    ]
}

/// Whether `symbol` is one of these: it reads its arguments, keeps
/// neither and writes nothing.
pub fn is_string_comparison(symbol: &str) -> bool {
    matches!(symbol, STRING_EQUALS | STRING_COMPARE)
}
