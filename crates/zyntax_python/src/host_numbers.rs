//! The host side of the methods of `int` and `float` that no other
//! primitive gives: the bits of an int, an int as bytes and back, and
//! whether a float is whole.

use zrtl::{StringPtr, bytes_new};

/// `int.bit_length`: the bits of the magnitude.
pub fn bit_length(v: i64) -> i64 {
    64 - i64::from(v.unsigned_abs().leading_zeros())
}

/// `int.bit_count`: the set bits of the magnitude.
pub fn bit_count(v: i64) -> i64 {
    i64::from(v.unsigned_abs().count_ones())
}

/// The `length` bytes of `v`, two's complement when `signed`, the first
/// of them the most significant when `big`. `None` where `v` does not
/// fit, which `to_bytes` raises OverflowError for.
pub fn to_bytes(v: i64, length: i64, big: bool, signed: bool) -> Option<Vec<u8>> {
    let len = usize::try_from(length).ok()?;
    if v < 0 && !signed {
        return None;
    }
    let bits = i128::from(length) * 8;
    let value = i128::from(v);
    let fits = if signed {
        bits > 0
            && value >= -(1i128 << (bits - 1).min(126))
            && (bits > 126 || value < 1i128 << (bits - 1))
    } else {
        value == 0 || (bits > 0 && (bits > 126 || value < 1i128 << bits))
    };
    if !fits {
        return None;
    }
    let mut out: Vec<u8> = (0..len)
        .map(|i| match i {
            0..8 => ((v >> (8 * i)) & 0xff) as u8,
            _ if v < 0 => 0xff,
            _ => 0,
        })
        .collect();
    if big {
        out.reverse();
    }
    Some(out)
}

pub(crate) extern "C" fn host_int_bit_length(v: i64) -> i64 {
    bit_length(v)
}

pub(crate) extern "C" fn host_int_bit_count(v: i64) -> i64 {
    bit_count(v)
}

/// The bytes of `int.to_bytes`, or null where the int does not fit.
pub(crate) extern "C" fn host_int_to_bytes(
    v: i64,
    length: i64,
    big: i64,
    signed: i64,
) -> StringPtr {
    match to_bytes(v, length, big != 0, signed != 0) {
        Some(bytes) => bytes_new(&bytes),
        None => std::ptr::null_mut(),
    }
}

/// Whether the float is finite and whole.
pub(crate) extern "C" fn host_float_is_integer(v: f64) -> i64 {
    i64::from(v.is_finite() && v == v.trunc())
}

/// The hash of a float: its value modulo 2 ** 61 - 1, where the int equal
/// to it hashes the same.
fn float_hash(v: f64) -> i64 {
    const BITS: i32 = 61;
    const P: u64 = (1 << BITS) - 1;
    if v.is_nan() {
        return 0;
    }
    if v.is_infinite() {
        return if v > 0.0 { 314_159 } else { -314_159 };
    }
    let turned = |x: u64, by: i32| (x << by) & P | x >> (BITS - by);
    // The magnitude is m * 2 ** e, m whole.
    let bits = v.abs().to_bits();
    let exponent = (bits >> 52) as i32;
    let fraction = bits & ((1 << 52) - 1);
    let (m, e) = if exponent == 0 {
        (fraction, -1074)
    } else {
        (fraction | 1 << 52, exponent - 1075)
    };
    // 2 ** 61 is 1 modulo the modulus.
    let h = turned(m, e.rem_euclid(BITS)) as i64;
    match if v < 0.0 { -h } else { h } {
        -1 => -2,
        h => h,
    }
}

pub(crate) extern "C" fn host_float_hash(v: f64) -> i64 {
    float_hash(v)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bits_of_the_magnitude() {
        assert_eq!(bit_length(0), 0);
        assert_eq!(bit_length(255), 8);
        assert_eq!(bit_length(256), 9);
        assert_eq!(bit_length(-5), 3);
        assert_eq!(bit_length(i64::MIN), 64);
        assert_eq!(bit_count(255), 8);
        assert_eq!(bit_count(-7), 3);
    }

    #[test]
    fn floats_hash_as_ints_do() {
        assert_eq!(float_hash(0.0), 0);
        assert_eq!(float_hash(-1.0), -2);
        assert_eq!(float_hash(0.5), 1_152_921_504_606_846_976);
        assert_eq!(float_hash(1.5), 1_152_921_504_606_846_977);
        assert_eq!(float_hash(0.1), 230_584_300_921_369_408);
        assert_eq!(float_hash(2f64.powi(100)), 549_755_813_888);
        assert_eq!(float_hash(-2.5), -1_152_921_504_606_846_978);
        assert_eq!(float_hash(f64::INFINITY), 314_159);
    }

    #[test]
    fn ints_become_bytes() {
        assert_eq!(to_bytes(258, 2, true, false), Some(vec![1, 2]));
        assert_eq!(to_bytes(258, 2, false, false), Some(vec![2, 1]));
        assert_eq!(to_bytes(256, 1, true, false), None);
        assert_eq!(to_bytes(-1, 2, true, false), None);
        assert_eq!(to_bytes(-1, 2, true, true), Some(vec![0xff, 0xff]));
        assert_eq!(to_bytes(-129, 1, true, true), None);
        assert_eq!(to_bytes(127, 1, true, true), Some(vec![127]));
        assert_eq!(to_bytes(128, 1, true, true), None);
        assert_eq!(to_bytes(0, 0, true, false), Some(vec![]));
        assert_eq!(to_bytes(1, 0, true, false), None);
        assert_eq!(
            to_bytes(-2, 10, false, true),
            Some(vec![
                0xfe, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff
            ])
        );
    }
}
