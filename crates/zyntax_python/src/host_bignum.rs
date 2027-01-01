//! The magnitude arithmetic of the arbitrary-precision int library: add,
//! subtract, multiply, divide, compare and shift over little-endian
//! 60-bit limbs, each held in a slot of a list of ints. Operands are
//! trimmed (no zero limb on top). A result is written into a slice the
//! caller made, every slot of it, and the caller trims it.
//!
//! The row loops leave each slot as its own low limb plus the carry of
//! the slot below only, so no slot waits for a chain of them. A slot that
//! such a carry takes out of range shows in the slots' OR, and [`settle`]
//! then ripples the row.

const BITS: u32 = 60;
const BASE: i64 = 1 << BITS;
const MASK: i64 = BASE - 1;
const WIDE_MASK: u128 = MASK as u128;
/// Operands this long, both, multiply by Karatsuba.
const KARATSUBA: usize = 32;

/// `-1`, `0` or `1` as `a` is less than, equal to or more than `b`.
pub fn cmp(a: &[i64], b: &[i64]) -> i64 {
    if a.len() != b.len() {
        return if a.len() > b.len() { 1 } else { -1 };
    }
    for i in (0..a.len()).rev() {
        if a[i] != b[i] {
            return if a[i] > b[i] { 1 } else { -1 };
        }
    }
    0
}

/// Ripples the carries, or borrows, still held above each slot's limb;
/// the carry out of the top.
#[cold]
#[inline(never)]
fn settle(row: &mut [i64]) -> i64 {
    carry_into(row, 0)
}

/// Adds `carry`, which may be negative, to a row; the carry out.
fn carry_into(row: &mut [i64], mut carry: i64) -> i64 {
    for slot in row {
        let t = *slot + carry;
        *slot = t & MASK;
        carry = t >> BITS;
    }
    carry
}

/// Writes `a` plus `carry`, which may be negative; the carry out.
fn copy_with_carry(a: &[i64], mut carry: i64, out: &mut [i64]) -> i64 {
    for (slot, &x) in out.iter_mut().zip(a) {
        let t = x + carry;
        *slot = t & MASK;
        carry = t >> BITS;
    }
    carry
}

/// `a + b` into `out`, which holds one limb more than the longer.
pub fn add(a: &[i64], b: &[i64], out: &mut [i64]) {
    let (a, b) = if a.len() < b.len() { (b, a) } else { (a, b) };
    let (low, high) = a.split_at(b.len());
    let (out_low, out_high) = out.split_at_mut(b.len());
    let (mut below, mut all) = (0, 0);
    for ((slot, &x), &y) in out_low.iter_mut().zip(low).zip(b) {
        let wide = x + y;
        let v = (wide & MASK) + (below >> BITS);
        *slot = v;
        all |= v;
        below = wide;
    }
    let mut carry = below >> BITS;
    if all >> BITS != 0 {
        carry += settle(out_low);
    }
    out_high[high.len()] = copy_with_carry(high, carry, out_high);
}

/// `a - b` into `out`, for `a >= b`.
pub fn sub(a: &[i64], b: &[i64], out: &mut [i64]) {
    let (low, high) = a.split_at(b.len());
    let (out_low, out_high) = out.split_at_mut(b.len());
    let (mut below, mut all) = (0, 0);
    for ((slot, &x), &y) in out_low.iter_mut().zip(low).zip(b) {
        let wide = x - y;
        let v = (wide & MASK) + (below >> BITS);
        *slot = v;
        all |= v;
        below = wide;
    }
    let mut borrow = below >> BITS;
    if all >> BITS != 0 {
        borrow += settle(out_low);
    }
    copy_with_carry(high, borrow, out_high);
}

fn trimmed(mut v: Vec<i64>) -> Vec<i64> {
    while v.last() == Some(&0) {
        v.pop();
    }
    v
}

fn trim_slice(a: &[i64]) -> &[i64] {
    let mut n = a.len();
    while n > 0 && a[n - 1] == 0 {
        n -= 1;
    }
    &a[..n]
}

fn add_vec(a: &[i64], b: &[i64]) -> Vec<i64> {
    let mut out = vec![0; a.len().max(b.len()) + 1];
    add(a, b, &mut out);
    trimmed(out)
}

fn sub_vec(a: &[i64], b: &[i64]) -> Vec<i64> {
    let mut out = vec![0; a.len()];
    sub(a, b, &mut out);
    trimmed(out)
}

fn shifted(a: &[i64], k: usize) -> Vec<i64> {
    if a.is_empty() {
        return Vec::new();
    }
    let mut out = vec![0; k];
    out.extend_from_slice(a);
    out
}

/// The low and the high limb of a product of two limbs.
#[inline(always)]
fn wide_mul(x: i64, y: i64) -> (i64, i64) {
    let t = x as u64 as u128 * ((y as u64) << (64 - BITS)) as u128;
    ((t as u64 >> (64 - BITS)) as i64, (t >> 64) as i64)
}

/// `a * y`, for `y` one limb, into `out`, one limb longer than `a`.
fn mul_limb(a: &[i64], y: i64, out: &mut [i64]) {
    let (row, top) = out.split_at_mut(a.len());
    let (mut high, mut below, mut all) = (0, 0, 0);
    for (slot, &x) in row.iter_mut().zip(a) {
        let (lo, hi) = wide_mul(x, y);
        let wide = lo + high;
        let v = (wide & MASK) + (below >> BITS);
        *slot = v;
        all |= v;
        high = hi;
        below = wide;
    }
    let mut carry = high + (below >> BITS);
    if all >> BITS != 0 {
        carry += settle(row);
    }
    top[0] = carry;
}

/// Adds `a * y`, for `y` one limb, to `row`, as long as `a`; the carry
/// out.
fn add_mul_limb(row: &mut [i64], a: &[i64], y: i64) -> i64 {
    let (mut high, mut below, mut all) = (0, 0, 0);
    for (slot, &x) in row.iter_mut().zip(a) {
        let (lo, hi) = wide_mul(x, y);
        let wide = *slot + lo + high;
        let v = (wide & MASK) + (below >> BITS);
        *slot = v;
        all |= v;
        high = hi;
        below = wide;
    }
    let mut carry = high + (below >> BITS);
    if all >> BITS != 0 {
        carry += settle(row);
    }
    carry
}

/// Subtracts `a * y`, for `y` one limb, from `row`, as long as `a`; the
/// borrow out, not positive.
fn sub_mul_limb(row: &mut [i64], a: &[i64], y: i64) -> i64 {
    let (mut high, mut below, mut all) = (0, 0, 0);
    for (slot, &x) in row.iter_mut().zip(a) {
        let (lo, hi) = wide_mul(x, y);
        let wide = *slot - lo - high;
        let v = (wide & MASK) + (below >> BITS);
        *slot = v;
        all |= v;
        high = hi;
        below = wide;
    }
    let mut borrow = (below >> BITS) - high;
    if all >> BITS != 0 {
        borrow += settle(row);
    }
    borrow
}

/// The product by rows into `out`, which holds both operands' limbs:
/// one row of the longer operand for each limb of the shorter, so a
/// small multiplier makes few rows. The first row writes where the
/// others add, so `out` need not be zero.
fn mul_school(a: &[i64], b: &[i64], out: &mut [i64]) {
    let (long, short) = if a.len() >= b.len() { (a, b) } else { (b, a) };
    let m = long.len();
    mul_limb(long, short[0], &mut out[..m + 1]);
    for (i, &y) in short.iter().enumerate().skip(1) {
        out[i + m] = add_mul_limb(&mut out[i..i + m], long, y);
    }
}

fn mul_vec(a: &[i64], b: &[i64]) -> Vec<i64> {
    if a.is_empty() || b.is_empty() {
        return Vec::new();
    }
    let mut out = vec![0; a.len() + b.len()];
    mul(a, b, &mut out);
    trimmed(out)
}

/// `a * b` into `out`, which holds `a.len() + b.len()` limbs.
pub fn mul(a: &[i64], b: &[i64], out: &mut [i64]) {
    if a.is_empty() || b.is_empty() {
        out.fill(0);
        return;
    }
    if a.len() < KARATSUBA || b.len() < KARATSUBA {
        mul_school(a, b, out);
        return;
    }
    let k = a.len().min(b.len()) / 2;
    let (a0, a1) = (trim_slice(&a[..k]), &a[k..]);
    let (b0, b1) = (trim_slice(&b[..k]), &b[k..]);
    let z0 = mul_vec(a0, b0);
    let z2 = mul_vec(a1, b1);
    let z1 = sub_vec(
        &sub_vec(&mul_vec(&add_vec(a0, a1), &add_vec(b0, b1)), &z0),
        &z2,
    );
    let r = add_vec(&z0, &shifted(&z1, k));
    let r = add_vec(&r, &shifted(&z2, 2 * k));
    out.fill(0);
    out[..r.len()].copy_from_slice(&r);
}

/// `a / d` into `q`, which holds `a.len()` limbs, for `d` one limb;
/// the remainder.
pub fn divmod_small(a: &[i64], d: i64, q: &mut [i64]) -> i64 {
    let d = d as u128;
    let mut r = 0u128;
    for i in (0..a.len()).rev() {
        let cur = (r << BITS) | a[i] as u128;
        let qi = cur / d;
        q[i] = qi as i64;
        r = cur - qi * d;
    }
    r as i64
}

/// `a << n` into `out`, which holds `a.len() + n / 60 + 1` limbs.
pub fn shl(a: &[i64], n: usize, out: &mut [i64]) {
    let limbs = n / BITS as usize;
    let bits = (n % BITS as usize) as u32;
    out[..limbs].fill(0);
    let mut below = 0;
    for (slot, &x) in out[limbs..].iter_mut().zip(a) {
        *slot = shifted_limb(x, below, bits);
        below = x;
    }
    out[limbs + a.len()] = shifted_limb(0, below, bits);
}

/// The limb `x` over `below` holds once both shift up by `bits`, fewer
/// than a limb has.
#[inline(always)]
fn shifted_limb(x: i64, below: i64, bits: u32) -> i64 {
    ((x << bits) & MASK) | (below >> (BITS - bits))
}

/// `a >> n` into `out`, which holds `a.len()` limbs.
pub fn shr(a: &[i64], n: usize, out: &mut [i64]) {
    let limbs = n / BITS as usize;
    let bits = (n % BITS as usize) as u32;
    let kept = a.len().saturating_sub(limbs);
    let (low, gone) = out.split_at_mut(kept);
    gone.fill(0);
    let Some(top) = low.last_mut() else {
        return;
    };
    let a = &a[limbs..];
    *top = a[kept - 1] >> bits;
    for (slot, pair) in low.iter_mut().zip(a.windows(2)) {
        *slot = (pair[0] >> bits) | ((pair[1] << (BITS - bits)) & MASK);
    }
}

fn bit_length(x: i64) -> u32 {
    64 - x.leading_zeros()
}

/// `a / b` into `q` and `a % b` into `r`; `b` is not empty and its top
/// limb is not zero. `q` holds `a.len()` limbs, at least one, and `r`
/// holds `b.len()`.
pub fn divmod(a: &[i64], b: &[i64], q: &mut [i64], r: &mut [i64]) {
    q.fill(0);
    if cmp(a, b) < 0 {
        r[..a.len()].copy_from_slice(a);
        r[a.len()..].fill(0);
        return;
    }
    let n = b.len();
    if n == 1 {
        r[0] = divmod_small(a, b[0], q);
        return;
    }
    // Knuth's algorithm D. A digit is estimated from the top limbs the
    // operands would have once shifted to fill the divisor's top limb;
    // the operands themselves stay as they are.
    let s = BITS - bit_length(b[n - 1]);
    let top = |v: &[i64], i: usize| {
        let below = if i == 0 { 0 } else { v[i - 1] };
        shifted_limb(v[i], below, s) as u128
    };
    let (vtop, vsec) = (top(b, n - 1), top(b, n - 2));
    let base = BASE as u128;
    let mut u = Vec::with_capacity(a.len() + 1);
    u.extend_from_slice(a);
    u.push(0);
    for j in (0..=a.len() - n).rev() {
        let num = (top(&u, j + n) << BITS) | top(&u, j + n - 1);
        let third = top(&u, j + n - 2);
        let mut qhat = num / vtop;
        let mut rhat = num - qhat * vtop;
        while qhat >= base || qhat * vsec > ((rhat << BITS) | third) {
            qhat -= 1;
            rhat += vtop;
            if rhat >= base {
                break;
            }
        }
        if qhat == 0 {
            continue;
        }
        let mut digit = qhat as i64;
        let (row, above) = u[j..=j + n].split_at_mut(n);
        let mut left = above[0] + sub_mul_limb(row, b, digit);
        if left < 0 {
            // The estimate was one too many.
            digit -= 1;
            left += add_mul_limb(row, b, 1);
        }
        above[0] = left;
        q[j] = digit;
    }
    r.copy_from_slice(&u[..n]);
}

/// `m = m * k + add` in place; the carry out of the top limb.
pub fn mul_small_add(m: &mut [i64], k: i64, add: i64) -> i64 {
    let (k, mut carry) = (k as u128, add as u128);
    for x in m.iter_mut() {
        let t = *x as u128 * k + carry;
        *x = (t & WIDE_MASK) as i64;
        carry = t >> BITS;
    }
    carry as i64
}

/// A list as the library lays it out: storage, length, capacity.
#[repr(C)]
pub(crate) struct ListHeader {
    data: *mut i64,
    len: i64,
    capacity: i64,
}

/// A list's slots as a slice.
///
/// # Safety
/// `data` must point at `len` readable ints, or `len` must be zero.
unsafe fn slots<'a>(data: *const i64, len: i64) -> &'a [i64] {
    if len <= 0 || data.is_null() {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(data, len as usize) }
    }
}

/// A list's slots as a mutable slice.
///
/// # Safety
/// `data` must point at `len` writable ints, or `len` must be zero.
unsafe fn slots_mut<'a>(data: *mut i64, len: i64) -> &'a mut [i64] {
    if len <= 0 || data.is_null() {
        &mut []
    } else {
        unsafe { std::slice::from_raw_parts_mut(data, len as usize) }
    }
}

pub(crate) extern "C" fn host_big_cmp(a: *const i64, an: i64, b: *const i64, bn: i64) -> i64 {
    unsafe { cmp(slots(a, an), slots(b, bn)) }
}

pub(crate) extern "C" fn host_big_add(
    a: *const i64,
    an: i64,
    b: *const i64,
    bn: i64,
    out: *mut i64,
    on: i64,
) {
    unsafe { add(slots(a, an), slots(b, bn), slots_mut(out, on)) }
}

pub(crate) extern "C" fn host_big_sub(
    a: *const i64,
    an: i64,
    b: *const i64,
    bn: i64,
    out: *mut i64,
    on: i64,
) {
    unsafe { sub(slots(a, an), slots(b, bn), slots_mut(out, on)) }
}

pub(crate) extern "C" fn host_big_mul(
    a: *const i64,
    an: i64,
    b: *const i64,
    bn: i64,
    out: *mut i64,
    on: i64,
) {
    unsafe { mul(slots(a, an), slots(b, bn), slots_mut(out, on)) }
}

pub(crate) extern "C" fn host_big_divmod_small(
    a: *const i64,
    an: i64,
    d: i64,
    q: *mut i64,
    qn: i64,
) -> i64 {
    unsafe { divmod_small(slots(a, an), d, slots_mut(q, qn)) }
}

pub(crate) extern "C" fn host_big_shl(a: *const i64, an: i64, n: i64, out: *mut i64, on: i64) {
    unsafe { shl(slots(a, an), n as usize, slots_mut(out, on)) }
}

pub(crate) extern "C" fn host_big_shr(a: *const i64, an: i64, n: i64, out: *mut i64, on: i64) {
    unsafe { shr(slots(a, an), n as usize, slots_mut(out, on)) }
}

pub(crate) extern "C" fn host_big_divmod(
    a: *const i64,
    an: i64,
    b: *const i64,
    bn: i64,
    q: *mut i64,
    qn: i64,
    r: *mut i64,
    rn: i64,
) {
    unsafe {
        divmod(
            slots(a, an),
            slots(b, bn),
            slots_mut(q, qn),
            slots_mut(r, rn),
        )
    }
}

pub(crate) extern "C" fn host_big_mul_small_add(m: *mut i64, n: i64, k: i64, add: i64) -> i64 {
    unsafe { mul_small_add(slots_mut(m, n), k, add) }
}

/// Make a list that has room for `n` limbs, and none yet, hold `n`:
/// the slots keep what the room held, which the caller writes whole.
pub(crate) extern "C" fn host_big_set_len(list: *mut ListHeader, n: i64) {
    // SAFETY: a list the program holds, with room for `n` ints.
    let header = unsafe { &mut *list };
    if n >= 0 && n <= header.capacity && !header.data.is_null() {
        header.len = n;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A limb vector as a big integer, for the checks below.
    fn value(m: &[i64]) -> u128 {
        m.iter().rev().fold(0u128, |v, &x| (v << BITS) | x as u128)
    }

    fn limbs(mut x: u128) -> Vec<i64> {
        let mut m = Vec::new();
        while x > 0 {
            m.push((x & WIDE_MASK) as i64);
            x >>= BITS;
        }
        m
    }

    #[test]
    fn small_values_add_subtract_and_compare() {
        let (a, b) = (
            limbs(123_456_789_012_345_678_901_234),
            limbs(987_654_321_098_765),
        );
        let mut s = vec![0; a.len().max(b.len()) + 1];
        add(&a, &b, &mut s);
        assert_eq!(
            value(&s),
            123_456_789_012_345_678_901_234 + 987_654_321_098_765
        );
        let mut d = vec![0; a.len()];
        sub(&a, &b, &mut d);
        assert_eq!(
            value(&d),
            123_456_789_012_345_678_901_234 - 987_654_321_098_765
        );
        assert_eq!(cmp(&a, &b), 1);
        assert_eq!(cmp(&b, &a), -1);
        assert_eq!(cmp(&a, &a), 0);
    }

    #[test]
    fn products_match_wide_arithmetic() {
        let (x, y) = (0x1234_5678_9abc_def0u128, 0xfedc_ba98_7654_3210u128);
        let (a, b) = (limbs(x), limbs(y));
        let mut p = vec![-1; a.len() + b.len()];
        mul(&a, &b, &mut p);
        assert_eq!(value(&p), x * y);
    }

    #[test]
    fn a_product_overwrites_what_the_output_held() {
        let a: Vec<i64> = (0..7).map(|i| (i * 7919 + 13) % BASE + 1).collect();
        let b: Vec<i64> = vec![123_456_789];
        let mut dirty = vec![i64::MAX; a.len() + b.len()];
        let mut clean = vec![0; a.len() + b.len()];
        mul(&a, &b, &mut dirty);
        mul(&a, &b, &mut clean);
        assert_eq!(dirty, clean);
    }

    #[test]
    fn karatsuba_agrees_with_the_schoolbook_product() {
        let a: Vec<i64> = (0..120).map(|i| (i * 7919 + 13) % BASE + 1).collect();
        let b: Vec<i64> = (0..90).map(|i| (i * 104729 + 7) % BASE + 1).collect();
        let mut fast = vec![0; a.len() + b.len()];
        mul(&a, &b, &mut fast);
        let mut slow = vec![0; a.len() + b.len()];
        mul_school(&a, &b, &mut slow);
        assert_eq!(fast, slow);
    }

    #[test]
    fn division_inverts_multiplication() {
        let a: Vec<i64> = (0..40).map(|i| (i * 31337 + 5) % BASE + 1).collect();
        let b: Vec<i64> = (0..13).map(|i| (i * 65537 + 3) % BASE + 1).collect();
        let mut q = vec![0; a.len()];
        let mut r = vec![0; b.len()];
        divmod(&a, &b, &mut q, &mut r);
        let q = trimmed(q);
        let r = trimmed(r);
        assert_eq!(cmp(&r, &b), -1);
        let back = add_vec(&mul_vec(&q, &b), &r);
        assert_eq!(back, a);
    }

    #[test]
    fn division_by_a_limb_and_by_a_larger_value() {
        let a = limbs(10u128.pow(36) + 7);
        let mut q = vec![0; a.len()];
        let r = divmod_small(&a, 1_000_000_000_000_000_000, &mut q);
        assert_eq!(value(&q), (10u128.pow(36) + 7) / 1_000_000_000_000_000_000);
        assert_eq!(r as u128, (10u128.pow(36) + 7) % 1_000_000_000_000_000_000);
        let small = limbs(5);
        let big = limbs(10u128.pow(30));
        let mut q = vec![0; 1];
        let mut r = vec![0; big.len()];
        divmod(&small, &big, &mut q, &mut r);
        assert_eq!(value(&q), 0);
        assert_eq!(value(&r), 5);
    }

    #[test]
    fn shifts_move_bits_across_limbs() {
        let x = 0xdead_beef_u128;
        let a = limbs(x);
        let mut l = vec![-1; a.len() + 70 / 60 + 1];
        shl(&a, 70, &mut l);
        assert_eq!(value(&l), x << 70);
        let wide = 0xdead_beef_cafe_f00d_u128;
        let a = limbs(wide);
        let mut r = vec![-1; a.len()];
        shr(&a, 17, &mut r);
        assert_eq!(value(&r), wide >> 17);
        let mut gone = vec![-1; a.len()];
        shr(&a, 600, &mut gone);
        assert_eq!(value(&gone), 0);
        let mut whole = vec![-1; a.len()];
        shr(&a, 60, &mut whole);
        assert_eq!(value(&whole), wide >> 60);
    }

    #[test]
    fn a_small_multiplier_with_a_carry() {
        let mut m = limbs(999_999_999_999_999_999_999);
        let carry = mul_small_add(&mut m, 36, 35);
        let mut v = value(&m);
        v += (carry as u128) << (BITS as usize * m.len());
        assert_eq!(v, 999_999_999_999_999_999_999 * 36 + 35);
    }

    /// The kernels one limb at a time in 128-bit arithmetic, to check
    /// the row loops against.
    mod plain {
        use super::super::{BITS, WIDE_MASK};

        fn store(out: &mut [i64], values: impl Iterator<Item = i128>) {
            let mut carry = 0i128;
            for (slot, v) in out.iter_mut().zip(values.chain(std::iter::repeat(0))) {
                let t = v + carry;
                *slot = (t & WIDE_MASK as i128) as i64;
                carry = t >> BITS;
            }
            assert_eq!(carry, 0);
        }

        fn at(v: &[i64], i: usize) -> i128 {
            v.get(i).copied().unwrap_or(0) as i128
        }

        pub fn add(a: &[i64], b: &[i64], out: &mut [i64]) {
            store(out, (0..a.len().max(b.len())).map(|i| at(a, i) + at(b, i)));
        }

        pub fn sub(a: &[i64], b: &[i64], out: &mut [i64]) {
            store(out, (0..a.len()).map(|i| at(a, i) - at(b, i)));
        }

        pub fn mul(a: &[i64], b: &[i64], out: &mut [i64]) {
            out.fill(0);
            for (i, &y) in b.iter().enumerate() {
                let mut carry = 0u128;
                for k in 0..=a.len() {
                    let x = at(a, k) as u128;
                    let t = out[i + k] as u128 + x * y as u128 + carry;
                    out[i + k] = (t & WIDE_MASK) as i64;
                    carry = t >> BITS;
                }
            }
        }

        pub fn shl(a: &[i64], n: usize, out: &mut [i64]) {
            let (limbs, bits) = (n / BITS as usize, n % BITS as usize);
            store(
                out,
                (0..out.len()).map(|i| {
                    if i < limbs {
                        0
                    } else {
                        at(a, i - limbs) << bits
                    }
                }),
            );
        }

        pub fn shr(a: &[i64], n: usize, out: &mut [i64]) {
            let (limbs, bits) = (n / BITS as usize, n % BITS as usize);
            for (i, slot) in out.iter_mut().enumerate() {
                let wide = at(a, i + limbs) | (at(a, i + limbs + 1) << BITS);
                *slot = ((wide >> bits) as u128 & WIDE_MASK) as i64;
            }
        }
    }

    /// A trimmed operand of `n` limbs, most of them at the values that
    /// carry, borrow and overflow the quotient estimate.
    fn operand(next: &mut impl FnMut() -> u64, n: usize) -> Vec<i64> {
        let mut v: Vec<i64> = (0..n)
            .map(|_| match next() % 7 {
                0 => 0,
                1 => MASK,
                2 => 1,
                3 => MASK - 1,
                4 => 1 << (BITS - 1),
                _ => next() as i64 & MASK,
            })
            .collect();
        if v[n - 1] == 0 {
            v[n - 1] = 1 + (next() % 5) as i64;
        }
        v
    }

    /// Every kernel writes each slot of a dirty output as the plain
    /// arithmetic does, over random and edge-value operands.
    #[test]
    fn the_row_loops_agree_with_plain_arithmetic() {
        let mut state = 88_172_645_463_325_252u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let dirty = |n: usize| (vec![i64::MIN; n], vec![i64::MAX; n]);
        for case in 0..120_000usize {
            let (an, bn) = (1 + case % 9, 1 + case / 9 % 7);
            let mut a = operand(&mut next, an);
            let b = operand(&mut next, bn);
            if case % 11 == 0 && an >= bn {
                // The same top limbs: a quotient near one.
                a[an - bn..].copy_from_slice(&b);
            }

            let (mut x, mut y) = dirty(an.max(bn) + 1);
            add(&a, &b, &mut x);
            plain::add(&a, &b, &mut y);
            assert_eq!(x, y, "{a:?} + {b:?}");

            let (large, small) = if cmp(&a, &b) < 0 { (&b, &a) } else { (&a, &b) };
            let (mut x, mut y) = dirty(large.len());
            sub(large, small, &mut x);
            plain::sub(large, small, &mut y);
            assert_eq!(x, y, "{large:?} - {small:?}");

            let (mut x, mut y) = dirty(an + bn);
            mul(&a, &b, &mut x);
            plain::mul(&a, &b, &mut y);
            assert_eq!(x, y, "{a:?} * {b:?}");

            let n = next() as usize % 250;
            let (mut x, mut y) = dirty(an + n / BITS as usize + 1);
            shl(&a, n, &mut x);
            plain::shl(&a, n, &mut y);
            assert_eq!(x, y, "{a:?} << {n}");

            let (mut x, mut y) = dirty(an);
            shr(&a, n, &mut x);
            plain::shr(&a, n, &mut y);
            assert_eq!(x, y, "{a:?} >> {n}");

            // `a == q * b + r` with `0 <= r < b` has one answer.
            let (mut q, mut r) = (vec![i64::MIN; an], vec![i64::MAX; bn]);
            divmod(&a, &b, &mut q, &mut r);
            assert!(q.iter().chain(&r).all(|x| (0..BASE).contains(x)));
            assert_eq!(cmp(trim_slice(&r), &b), -1, "{a:?} % {b:?}");
            let mut back = vec![0; an + bn];
            plain::mul(&q, &b, &mut back);
            let mut sum = vec![0; an + bn + 1];
            plain::add(&back, &r, &mut sum);
            assert_eq!(trim_slice(&sum), &a[..], "{a:?} divmod {b:?}");
        }
    }
}
