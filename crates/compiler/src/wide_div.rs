//! Division of 128-bit integers, which has no instruction. Compiled code
//! calls the function here: the operands go in by halves and the answer
//! comes back through a pointer, so every platform passes them alike.

pub(crate) const WIDE_DIVIDE: &str = "__zyntax_divide_128";

pub(crate) const SIGNED: i64 = 1;
pub(crate) const REMAINDER: i64 = 2;

extern "C" fn divide(
    out: *mut u128,
    left_low: u64,
    left_high: u64,
    right_low: u64,
    right_high: u64,
    how: i64,
) {
    let left = (left_high as u128) << 64 | left_low as u128;
    let right = (right_high as u128) << 64 | right_low as u128;
    let answer = answer(left, right, how);
    // SAFETY: the caller gives a slot of 16 bytes aligned for it.
    unsafe { out.write(answer) };
}

/// `right` is not zero: the code tests it before the call.
fn answer(left: u128, right: u128, how: i64) -> u128 {
    match (how & SIGNED != 0, how & REMAINDER != 0) {
        (true, false) => (left as i128).wrapping_div(right as i128) as u128,
        (true, true) => (left as i128).wrapping_rem(right as i128) as u128,
        (false, false) => left / right,
        (false, true) => left % right,
    }
}

/// `(name, function pointer)` of the function.
pub(crate) fn wide_div_runtime_symbols() -> [(&'static str, *const u8); 1] {
    [(WIDE_DIVIDE, divide as *const u8)]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn through_halves(left: i128, right: i128, how: i64) -> i128 {
        let (left, right) = (left as u128, right as u128);
        let mut out = 0u128;
        divide(
            &mut out,
            left as u64,
            (left >> 64) as u64,
            right as u64,
            (right >> 64) as u64,
            how,
        );
        out as i128
    }

    #[test]
    fn divides_as_the_type_says() {
        let big = 1i128 << 100;
        assert_eq!(through_halves(-big, 3, SIGNED), -big / 3);
        assert_eq!(through_halves(-big, 3, SIGNED | REMAINDER), -big % 3);
        assert_eq!(through_halves(i128::MIN, -1, SIGNED), i128::MIN);
        assert_eq!(through_halves(i128::MIN, -1, SIGNED | REMAINDER), 0);
        assert_eq!(through_halves(-1, 2, 0), i128::MAX);
        assert_eq!(through_halves(-1, 2, REMAINDER), 1);
    }
}
