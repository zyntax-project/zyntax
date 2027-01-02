//! Ints past 64 bits as dynamic values. Such an int is a box of the
//! [`BIG_TAG`] category over a block of 60-bit limbs. A result that fits 64
//! bits is always boxed as a machine int, so each value has one form and a
//! box of this category is never equal to a machine int.
//!
//! An operand is an int box of either form or a bool box; the library has
//! tested for it before it calls here.

use crate::host_bignum as mag;
use std::cmp::Ordering;
use zrtl::{DynamicBox, StringConstPtr, StringPtr, TypeTag};

/// The box category of an int past 64 bits, the tag's low byte.
const BIG_TAG: u32 = 7;
const BITS: u32 = 60;
const MASK: i64 = (1 << BITS) - 1;
/// No int longer than this is made: its digits would not fit in memory
/// that a program is given.
const MOST_BITS: u64 = 1 << 36;

/// What precedes the limbs of a boxed int: the limbs there is room for,
/// then the limbs it has, negated for a negative int.
#[repr(C, align(16))]
struct Header {
    room: i64,
    size: i64,
}

const HEADER: usize = std::mem::size_of::<Header>();

fn block_size(room: usize) -> usize {
    HEADER + room * 8
}

extern "C" fn drop_block(p: *mut u8) {
    if !p.is_null() {
        // SAFETY: the box's payload is a block `boxed` made.
        unsafe {
            let room = (*(p as *const Header)).room as usize;
            zrtl::heap::free(p, block_size(room), 16);
        }
    }
}

/// The limbs of a result, in the heap block its box will have, so that a
/// long result is written once.
struct Limbs {
    block: *mut u8,
    room: usize,
    len: usize,
}

impl Limbs {
    /// Limbs holding what the allocator left there, for a caller that
    /// writes every one of them before it reads any.
    fn unwritten(n: usize) -> Limbs {
        // SAFETY: the size is never zero.
        let block = unsafe { zrtl::heap::alloc(block_size(n), 16) };
        Limbs {
            block,
            room: n,
            len: n,
        }
    }

    fn zeroed(n: usize) -> Limbs {
        let mut out = Limbs::unwritten(n);
        out.fill(0);
        out
    }

    fn trim(&mut self) {
        while self.last() == Some(&0) {
            self.len -= 1;
        }
    }

    /// The block, its header filled in, for a box that frees it.
    fn into_block(self, negative: bool) -> *mut u8 {
        let this = std::mem::ManuallyDrop::new(self);
        let size = this.len as i64;
        // SAFETY: every block starts with room for a header.
        unsafe {
            (this.block as *mut Header).write(Header {
                room: this.room as i64,
                size: if negative { -size } else { size },
            });
        }
        this.block
    }
}

impl Drop for Limbs {
    fn drop(&mut self) {
        // SAFETY: `unwritten` made the block for `room` limbs.
        unsafe { zrtl::heap::free(self.block, block_size(self.room), 16) }
    }
}

impl From<&[i64]> for Limbs {
    fn from(limbs: &[i64]) -> Limbs {
        let mut out = Limbs::unwritten(limbs.len());
        out.copy_from_slice(limbs);
        out
    }
}

impl std::ops::Deref for Limbs {
    type Target = [i64];
    fn deref(&self) -> &[i64] {
        // SAFETY: the block holds `len` initialised limbs after its header.
        unsafe { std::slice::from_raw_parts(self.block.add(HEADER) as *const i64, self.len) }
    }
}

impl std::ops::DerefMut for Limbs {
    fn deref_mut(&mut self) -> &mut [i64] {
        // SAFETY: as for reading, and the block is this value's alone.
        unsafe { std::slice::from_raw_parts_mut(self.block.add(HEADER) as *mut i64, self.len) }
    }
}

impl std::fmt::Debug for Limbs {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self[..].fmt(f)
    }
}

impl PartialEq for Limbs {
    fn eq(&self, other: &Limbs) -> bool {
        self[..] == other[..]
    }
}

/// An int by sign and magnitude: limbs from the least significant, none of
/// them on top zero, and no limb for zero.
#[derive(Debug, PartialEq)]
pub struct Int {
    negative: bool,
    limbs: Limbs,
}

/// An operand: an int of a word in place, a wide one where its box has it.
struct Operand<'a> {
    negative: bool,
    word: [i64; 2],
    len: usize,
    wide: Option<&'a [i64]>,
}

impl Operand<'_> {
    fn of_word(v: i64) -> Self {
        let m = v.unsigned_abs();
        let word = [(m & MASK as u64) as i64, (m >> BITS) as i64];
        let len = if word[1] != 0 { 2 } else { usize::from(m != 0) };
        Operand {
            negative: v < 0,
            word,
            len,
            wide: None,
        }
    }

    /// The int a box holds.
    ///
    /// # Safety
    /// `x` is a live box of an int or a bool, or null.
    unsafe fn of<'a>(x: *const DynamicBox) -> Operand<'a> {
        // SAFETY: as the caller says.
        unsafe {
            if x.is_null() || (*x).data.is_null() {
                return Operand::of_word(0);
            }
            let data = (*x).data;
            if (*x).tag.0 & 0xff == BIG_TAG {
                let size = (*(data as *const Header)).size;
                let limbs = data.add(HEADER) as *const i64;
                return Operand {
                    negative: size < 0,
                    word: [0; 2],
                    len: 0,
                    wide: Some(std::slice::from_raw_parts(
                        limbs,
                        size.unsigned_abs() as usize,
                    )),
                };
            }
            Operand::of_word(match (*x).size {
                1 => i64::from(*(data as *const i8)),
                2 => i64::from(*(data as *const i16)),
                4 => i64::from(*(data as *const i32)),
                _ => *(data as *const i64),
            })
        }
    }

    fn limbs(&self) -> &[i64] {
        match self.wide {
            Some(limbs) => limbs,
            None => &self.word[..self.len],
        }
    }

    fn is_zero(&self) -> bool {
        self.limbs().is_empty()
    }

    /// The value, where a word holds it.
    fn word(&self) -> Option<i64> {
        word_of(self.negative, self.limbs())
    }

    fn owned(&self) -> Int {
        Int {
            negative: self.negative,
            limbs: self.limbs().into(),
        }
    }
}

fn word_of(negative: bool, limbs: &[i64]) -> Option<i64> {
    let m = match limbs {
        [] => 0,
        [a] => *a as u64,
        [a, b] if *b < 16 => *a as u64 | (*b as u64) << BITS,
        _ => return None,
    };
    if negative {
        0i64.checked_sub_unsigned(m)
    } else {
        i64::try_from(m).ok()
    }
}

fn trim(limbs: &mut Vec<i64>) {
    while limbs.last() == Some(&0) {
        limbs.pop();
    }
}

fn bits_of(limbs: &[i64]) -> u64 {
    limbs.last().map_or(0, |top| {
        (limbs.len() as u64 - 1) * u64::from(BITS) + u64::from(64 - top.leading_zeros())
    })
}

fn compare(a: &Operand, b: &Operand) -> Ordering {
    match (a.negative, b.negative) {
        (false, true) => Ordering::Greater,
        (true, false) => Ordering::Less,
        (false, false) => mag::cmp(a.limbs(), b.limbs()).cmp(&0),
        (true, true) => mag::cmp(b.limbs(), a.limbs()).cmp(&0),
    }
}

fn sum(a: &Operand, b: &Operand, b_negative: bool) -> Int {
    let (x, y) = (a.limbs(), b.limbs());
    if a.negative == b_negative {
        let mut out = Limbs::unwritten(x.len().max(y.len()) + 1);
        mag::add(x, y, &mut out);
        return Int::new(a.negative, out);
    }
    let (negative, more, less) = match mag::cmp(x, y) {
        0 => return Int::of(0),
        1 => (a.negative, x, y),
        _ => (b_negative, y, x),
    };
    let mut out = Limbs::unwritten(more.len());
    mag::sub(more, less, &mut out);
    Int::new(negative, out)
}

/// The floored quotient and the remainder with the sign of `b`, which is
/// not zero.
fn divided(a: &Operand, b: &Operand) -> (Int, Int) {
    let (x, y) = (a.limbs(), b.limbs());
    let mut q = Limbs::unwritten(x.len().saturating_sub(y.len()) + 1);
    let mut r = Limbs::unwritten(y.len());
    mag::divmod(x, y, &mut q, &mut r);
    let (mut q, mut r) = (
        Int::new(a.negative != b.negative, q),
        Int::new(a.negative, r),
    );
    if !r.limbs.is_empty() && a.negative != b.negative {
        q = sum(&q.operand(), &Operand::of_word(1), true);
        r = sum(&r.operand(), b, b.negative);
    }
    (q, r)
}

/// `a & b`, `a | b` or `a ^ b`, by the operator's code, in two's
/// complement with a limb of sign above the longer operand.
fn bitwise(code: i64, a: &Operand, b: &Operand) -> Int {
    let n = a.limbs().len().max(b.limbs().len()) + 1;
    let complement = |x: &Operand| {
        let mut out = Limbs::zeroed(n);
        out[..x.limbs().len()].copy_from_slice(x.limbs());
        if x.negative {
            negate(&mut out);
        }
        out
    };
    let (mut out, y) = (complement(a), complement(b));
    for (x, y) in out.iter_mut().zip(y.iter()) {
        *x = match code {
            7 => *x & y,
            8 => *x | y,
            _ => *x ^ y,
        };
    }
    let negative = out[n - 1] >> (BITS - 1) != 0;
    if negative {
        negate(&mut out);
    }
    Int::new(negative, out)
}

/// The two's complement of a row of limbs.
fn negate(row: &mut [i64]) {
    let mut carry = 1;
    for limb in row {
        let t = (!*limb & MASK) + carry;
        *limb = t & MASK;
        carry = t >> BITS;
    }
}

fn shifted_left(a: &Operand, n: u64) -> Option<Int> {
    if a.is_zero() {
        return Some(Int::of(0));
    }
    if bits_of(a.limbs()).checked_add(n)? > MOST_BITS {
        return None;
    }
    let mut out = Limbs::unwritten(a.limbs().len() + n as usize / BITS as usize + 1);
    mag::shl(a.limbs(), n as usize, &mut out);
    Some(Int::new(a.negative, out))
}

/// `a >> n`, towards minus infinity.
fn shifted_right(a: &Operand, n: u64) -> Int {
    let bits = bits_of(a.limbs());
    if n >= bits {
        return Int::of(if a.negative { -1 } else { 0 });
    }
    let mut out = Limbs::unwritten(a.limbs().len());
    mag::shr(a.limbs(), n as usize, &mut out);
    let out = Int::new(a.negative, out);
    if a.negative && lost(a.limbs(), n) {
        return sum(&out.operand(), &Operand::of_word(1), true);
    }
    out
}

/// Whether any of the `n` low bits is set, `n` fewer than the int has.
fn lost(limbs: &[i64], n: u64) -> bool {
    let (whole, part) = ((n / u64::from(BITS)) as usize, (n % u64::from(BITS)) as u32);
    limbs[..whole].iter().any(|&l| l != 0) || limbs[whole] & ((1i64 << part) - 1) != 0
}

fn product(a: &Operand, b: &Operand) -> Int {
    let (x, y) = (a.limbs(), b.limbs());
    let mut out = Limbs::unwritten(x.len() + y.len());
    mag::mul(x, y, &mut out);
    Int::new(a.negative != b.negative, out)
}

/// `a ** n`; `None` past the longest int.
fn power(a: &Operand, n: &Operand) -> Option<Int> {
    let odd = n.limbs().first().is_some_and(|l| l & 1 != 0);
    if n.is_zero() {
        return Some(Int::of(1));
    }
    if a.is_zero() || a.limbs() == [1] {
        return Some(Int::new(a.negative && odd, a.limbs().into()));
    }
    let mut n = n.word()? as u64;
    if (bits_of(a.limbs()) - 1).checked_mul(n)? > MOST_BITS {
        return None;
    }
    let (mut out, mut base) = (Int::of(1), a.owned());
    loop {
        if n & 1 != 0 {
            out = product(&out.operand(), &base.operand());
        }
        n >>= 1;
        if n == 0 {
            return Some(out);
        }
        base = product(&base.operand(), &base.operand());
    }
}

/// The nearest float to the magnitude, ties to even; infinite past them.
fn magnitude_f64(limbs: &[i64]) -> f64 {
    let bits = bits_of(limbs);
    if bits <= 64 {
        let m = limbs.iter().rev().fold(0u64, |v, &l| v << BITS | l as u64);
        return m as f64;
    }
    if bits > 1024 {
        return f64::INFINITY;
    }
    let low = bits - 64;
    let mut top = vec![0; limbs.len()];
    mag::shr(limbs, low as usize, &mut top);
    let top = top[0] as u64 | (top[1] as u64) << BITS;
    // What lies below decides only a tie.
    (top | u64::from(lost(limbs, low))) as f64 * f64::from_bits((1023 + low) << 52)
}

fn signed(negative: bool, v: f64) -> f64 {
    if negative { -v } else { v }
}

/// `a / b` rounded once; infinite where no float holds it. `b` is not zero.
fn quotient_f64(a: &Operand, b: &Operand) -> f64 {
    let negative = a.negative != b.negative;
    if a.is_zero() {
        return signed(negative, 0.0);
    }
    // A quotient of 65 bits or 66, and whether a remainder is left. Below
    // the normal floats the last place is fixed, two bits under it kept.
    let places = bits_of(b.limbs()) as i64 - bits_of(a.limbs()) as i64 + 65;
    let scale = places.min(1076);
    let (mut x, mut y) = (a.limbs().to_vec(), b.limbs().to_vec());
    let up = |v: &[i64], n: u64| {
        let mut out = vec![0; v.len() + n as usize / BITS as usize + 1];
        mag::shl(v, n as usize, &mut out);
        trim(&mut out);
        out
    };
    if scale >= 0 {
        x = up(&x, scale as u64);
    } else {
        y = up(&y, scale.unsigned_abs());
    }
    let mut q = vec![0; x.len().max(1)];
    let mut r = vec![0; y.len()];
    mag::divmod(&x, &y, &mut q, &mut r);
    trim(&mut q);
    let q = q.iter().rev().fold(0u128, |v, &l| v << BITS | l as u128);
    let sticky = u128::from(r.iter().any(|&l| l != 0));
    if scale == 1076 && q >> 2 < 1 << 53 {
        let kept = (q >> 2) as u64;
        let rest = (q & 3) << 1 | sticky;
        let up = rest > 4 || rest == 4 && kept & 1 != 0;
        return signed(negative, f64::from_bits(kept + u64::from(up)));
    }
    let extra = (128 - q.leading_zeros()).saturating_sub(64);
    let below = u128::from(extra > 0 && q & ((1 << extra) - 1) != 0) | sticky;
    let top = ((q >> extra) | below) as u64 as f64;
    signed(negative, scaled(top, i64::from(extra) - scale))
}

/// `v * 2 ** e` for a `v` of 64 bits, the result not below the normals.
fn scaled(v: f64, e: i64) -> f64 {
    let two = |e: i64| f64::from_bits(((1023 + e) as u64) << 52);
    if e > 960 {
        f64::INFINITY
    } else if e < -1000 {
        v * two(-1000) * two(e + 1000)
    } else {
        v * two(e)
    }
}

/// The digits of a magnitude in `radix`, lower case, without a prefix.
fn digits(limbs: &[i64], radix: u32) -> String {
    if limbs.is_empty() {
        return "0".into();
    }
    // As many digits as a limb holds are taken off at a time.
    let (mut per, mut by) = (0usize, 1i64);
    while let Some(next) = by.checked_mul(i64::from(radix)).filter(|&v| v <= MASK) {
        (per, by) = (per + 1, next);
    }
    let mut rest = limbs.to_vec();
    let mut out: Vec<u8> = Vec::new();
    while !rest.is_empty() {
        let mut q = vec![0; rest.len()];
        let mut part = mag::divmod_small(&rest, by, &mut q);
        trim(&mut q);
        rest = q;
        for _ in 0..per {
            if part == 0 && rest.is_empty() {
                break;
            }
            let d = (part % i64::from(radix)) as u32;
            out.push(char::from_digit(d, radix).expect("a digit") as u8);
            part /= i64::from(radix);
        }
    }
    out.reverse();
    String::from_utf8(out).expect("digits are ASCII")
}

impl Int {
    fn new(negative: bool, mut limbs: Limbs) -> Int {
        limbs.trim();
        Int {
            negative: negative && !limbs.is_empty(),
            limbs,
        }
    }

    fn of(v: i64) -> Int {
        Operand::of_word(v).owned()
    }

    fn of_i128(v: i128) -> Int {
        let m = v.unsigned_abs();
        let limb = |i: u32| (m >> (i * BITS)) as i64 & MASK;
        Int::new(v < 0, [limb(0), limb(1), limb(2)][..].into())
    }

    fn operand(&self) -> Operand<'_> {
        Operand {
            negative: self.negative,
            word: [0; 2],
            len: 0,
            wide: Some(&self.limbs),
        }
    }

    /// The int a text spells in `radix`: a sign, digits, and underscores
    /// between them. `None` for any other text.
    pub fn parse(text: &str, radix: u32) -> Option<Int> {
        let (negative, body) = match text.as_bytes().first()? {
            b'-' => (true, &text[1..]),
            b'+' => (false, &text[1..]),
            _ => (false, text),
        };
        if body.is_empty() || body.starts_with('_') || body.ends_with('_') || body.contains("__") {
            return None;
        }
        let mut limbs: Vec<i64> = Vec::new();
        let (mut part, mut by) = (0i64, 1i64);
        let mut take = |by: i64, part: i64| {
            let carry = mag::mul_small_add(&mut limbs, by, part);
            if carry != 0 {
                limbs.push(carry);
            }
        };
        for c in body.chars().filter(|&c| c != '_') {
            let d = i64::from(c.to_digit(radix)?);
            part = part * i64::from(radix) + d;
            by *= i64::from(radix);
            if by > MASK / i64::from(radix) {
                take(by, part);
                (part, by) = (0, 1);
            }
        }
        take(by, part);
        Some(Int::new(negative, limbs[..].into()))
    }

    /// The whole part of a finite float.
    fn of_f64(v: f64) -> Int {
        let bits = v.to_bits();
        let e = ((bits >> 52) & 0x7ff) as i64 - 1075;
        let m = (bits & ((1 << 52) - 1)) | 1 << 52;
        if e <= 0 {
            return Int::of(v as i64);
        }
        let m = Int::of(m as i64);
        let out = shifted_left(&m.operand(), e as u64).expect("a float has few bits");
        Int::new(v < 0.0, out.limbs)
    }

    /// The box of this int, a machine int's where it is one.
    fn boxed(self) -> *mut DynamicBox {
        if let Some(v) = word_of(self.negative, &self.limbs) {
            return DynamicBox::owned_i64(v).into_raw();
        }
        DynamicBox {
            tag: TypeTag::from_raw(BIG_TAG),
            size: std::mem::size_of::<*const u8>() as u32,
            data: self.limbs.into_block(self.negative),
            dropper: Some(drop_block),
            display_fn: None,
        }
        .into_raw()
    }
}

/// `a op b`, `op` by the code the library's arithmetic uses: 0 +, 1 -,
/// 2 *, 4 //, 5 %, 6 **, 7 &, 8 |, 9 ^, 10 <<, 11 >>. The divisor is not
/// zero, and a count or an exponent not negative. `None` for an int too
/// long to make.
fn computed(code: i64, a: &Operand, b: &Operand) -> Option<Int> {
    Some(match code {
        0 => sum(a, b, b.negative),
        1 => sum(a, b, !b.negative),
        2 => product(a, b),
        4 => divided(a, b).0,
        5 => divided(a, b).1,
        6 => return power(a, b),
        7..=9 => bitwise(code, a, b),
        10 => match b.word() {
            Some(n) => return shifted_left(a, n as u64),
            None if a.is_zero() => Int::of(0),
            None => return None,
        },
        _ => shifted_right(a, b.word().map_or(u64::MAX, |n| n as u64)),
    })
}

fn boxed_or_null(v: Option<Int>) -> *mut DynamicBox {
    v.map_or(std::ptr::null_mut(), |v| v.boxed())
}

pub(crate) extern "C" fn host_int_arith(
    code: i64,
    a: *const DynamicBox,
    b: *const DynamicBox,
) -> *mut DynamicBox {
    // SAFETY: int boxes the program holds.
    let (a, b) = unsafe { (Operand::of(a), Operand::of(b)) };
    boxed_or_null(computed(code, &a, &b))
}

/// The floored quotient of two ints, the remainder written to `rest`. The
/// divisor is not zero.
pub(crate) extern "C" fn host_int_divmod(
    a: *const DynamicBox,
    b: *const DynamicBox,
    rest: *mut *mut DynamicBox,
) -> *mut DynamicBox {
    // SAFETY: int boxes the program holds.
    let (a, b) = unsafe { (Operand::of(a), Operand::of(b)) };
    let (q, r) = divided(&a, &b);
    // SAFETY: a slot of a list the program holds.
    unsafe { rest.write(r.boxed()) };
    q.boxed()
}

/// [`host_int_arith`] on two machine ints, whose result may fit no word.
pub(crate) extern "C" fn host_int_arith_words(code: i64, a: i64, b: i64) -> *mut DynamicBox {
    let (x, y) = (i128::from(a), i128::from(b));
    let wide = match code {
        0 => x + y,
        1 => x - y,
        2 => x * y,
        _ => {
            let (a, b) = (Operand::of_word(a), Operand::of_word(b));
            return boxed_or_null(computed(code, &a, &b));
        }
    };
    Int::of_i128(wide).boxed()
}

/// The int of 128 bits whose halves these are.
pub(crate) extern "C" fn host_int_of_halves(high: i64, low: i64) -> *mut DynamicBox {
    Int::of_i128(i128::from(high) << 64 | i128::from(low as u64)).boxed()
}

/// -1, 0 or 1 as `a` is below, equal to or above `b`.
pub(crate) extern "C" fn host_int_cmp(a: *const DynamicBox, b: *const DynamicBox) -> i64 {
    // SAFETY: int boxes the program holds.
    let (a, b) = unsafe { (Operand::of(a), Operand::of(b)) };
    compare(&a, &b) as i64
}

/// [`host_int_cmp`] of an int and a float, exactly; 2 for a NaN.
pub(crate) extern "C" fn host_int_cmp_f64(a: *const DynamicBox, f: f64) -> i64 {
    // SAFETY: an int box the program holds.
    let a = unsafe { Operand::of(a) };
    if f.is_nan() {
        return 2;
    }
    if f.is_infinite() {
        return if f > 0.0 { -1 } else { 1 };
    }
    let whole = Int::of_f64(f.floor());
    match compare(&a, &whole.operand()) {
        Ordering::Equal if f.floor() != f => -1,
        order => order as i64,
    }
}

/// The nearest float; infinite where none is that large.
pub(crate) extern "C" fn host_int_f64(a: *const DynamicBox) -> f64 {
    // SAFETY: an int box the program holds.
    let a = unsafe { Operand::of(a) };
    signed(a.negative, magnitude_f64(a.limbs()))
}

pub(crate) extern "C" fn host_int_truediv(a: *const DynamicBox, b: *const DynamicBox) -> f64 {
    // SAFETY: int boxes the program holds.
    let (a, b) = unsafe { (Operand::of(a), Operand::of(b)) };
    quotient_f64(&a, &b)
}

/// The whole part of a finite float.
pub(crate) extern "C" fn host_int_of_f64(v: f64) -> *mut DynamicBox {
    Int::of_f64(v).boxed()
}

/// The hash of an int: the value modulo 2 ** 61 - 1 with its sign, and
/// never -1.
pub(crate) extern "C" fn host_int_hash(a: *const DynamicBox) -> i64 {
    const P: i64 = (1 << 61) - 1;
    // SAFETY: an int box the program holds.
    let a = unsafe { Operand::of(a) };
    let m = a
        .limbs()
        .iter()
        .rev()
        .fold(0u128, |r, &l| ((r << BITS) | l as u128) % P as u128) as i64;
    match if a.negative { -m } else { m } {
        -1 => -2,
        h => h,
    }
}

/// The digits of the magnitude in `radix`.
pub(crate) extern "C" fn host_int_digits(a: *const DynamicBox, radix: i64) -> StringPtr {
    // SAFETY: an int box the program holds.
    let a = unsafe { Operand::of(a) };
    zrtl::string_new(&digits(a.limbs(), radix as u32))
}

pub(crate) extern "C" fn host_int_str(a: *const DynamicBox) -> StringPtr {
    // SAFETY: an int box the program holds.
    let a = unsafe { Operand::of(a) };
    let mut text = digits(a.limbs(), 10);
    if a.negative {
        text.insert(0, '-');
    }
    zrtl::string_new(&text)
}

/// The int a text spells in `radix`, spaces around it left out; null for
/// any other text.
pub(crate) extern "C" fn host_int_parse(text: StringConstPtr, radix: i64) -> *mut DynamicBox {
    // SAFETY: a string the program holds.
    let text = unsafe { zrtl::string::string_as_str(text) };
    boxed_or_null(text.and_then(|t| Int::parse(t.trim(), radix as u32)))
}

/// The bits of the magnitude, or the set ones among them.
pub(crate) extern "C" fn host_int_bits(a: *const DynamicBox, set: i64) -> i64 {
    // SAFETY: an int box the program holds.
    let a = unsafe { Operand::of(a) };
    if set != 0 {
        a.limbs().iter().map(|l| i64::from(l.count_ones())).sum()
    } else {
        bits_of(a.limbs()) as i64
    }
}

/// `a ** n % m` for an `n` not negative and an `m` not zero.
pub(crate) extern "C" fn host_int_powmod(
    a: *const DynamicBox,
    n: *const DynamicBox,
    m: *const DynamicBox,
) -> *mut DynamicBox {
    // SAFETY: int boxes the program holds.
    let (a, n, m) = unsafe { (Operand::of(a), Operand::of(n), Operand::of(m)) };
    let reduced = |v: Int| divided(&v.operand(), &m).1;
    let mut base = divided(&a, &m).1;
    let mut out = reduced(Int::of(1));
    let bits = bits_of(n.limbs());
    for i in 0..bits {
        let limb = n.limbs()[(i / u64::from(BITS)) as usize];
        if limb >> (i % u64::from(BITS)) & 1 != 0 {
            out = reduced(product(&out.operand(), &base.operand()));
        }
        if i + 1 < bits {
            base = reduced(product(&base.operand(), &base.operand()));
        }
    }
    out.boxed()
}

/// `(a * b + c) % m`, or `(a * b - c) % m` when `minus`, for an `m` that is
/// not zero. Both products and sums of words fit the wider word.
pub(crate) extern "C" fn host_int_mulmod(a: i64, b: i64, c: i64, minus: i64, m: i64) -> i64 {
    let (c, m) = (i128::from(c), i128::from(m));
    let product = i128::from(a) * i128::from(b);
    let r = (if minus != 0 { product - c } else { product + c }) % m;
    (if r != 0 && (r < 0) != (m < 0) {
        r + m
    } else {
        r
    }) as i64
}

/// The whole square root of an int not negative.
pub(crate) extern "C" fn host_int_isqrt(a: *const DynamicBox) -> *mut DynamicBox {
    // SAFETY: an int box the program holds.
    let a = unsafe { Operand::of(a) };
    if a.is_zero() {
        return Int::of(0).boxed();
    }
    // Newton's method from above goes down until it is there.
    let up = bits_of(a.limbs()).div_ceil(2);
    let mut x = shifted_left(&Operand::of_word(1), up).expect("half as long as an int");
    loop {
        let q = divided(&a, &x.operand()).0;
        let next = shifted_right(&sum(&x.operand(), &q.operand(), false).operand(), 1);
        if compare(&next.operand(), &x.operand()) != Ordering::Less {
            return x.boxed();
        }
        x = next;
    }
}

pub(crate) extern "C" fn host_int_gcd(
    a: *const DynamicBox,
    b: *const DynamicBox,
) -> *mut DynamicBox {
    // SAFETY: int boxes the program holds.
    let (a, b) = unsafe { (Operand::of(a).owned(), Operand::of(b).owned()) };
    let (mut x, mut y) = (Int::new(false, a.limbs), Int::new(false, b.limbs));
    while !y.limbs.is_empty() {
        let r = divided(&x.operand(), &y.operand()).1;
        (x, y) = (y, r);
    }
    x.boxed()
}

/// `round(a, -places)`, half to even, for `places` more than zero.
pub(crate) extern "C" fn host_int_round(a: *const DynamicBox, places: i64) -> *mut DynamicBox {
    // SAFETY: an int box the program holds.
    let a = unsafe { Operand::of(a) };
    // A unit more than twice the int leaves nothing of it.
    if places as u64 > bits_of(a.limbs()) {
        return Int::of(0).boxed();
    }
    let unit = power(&Operand::of_word(10), &Operand::of_word(places)).expect("as long as the int");
    let size = Int::new(false, a.limbs().into());
    let (q, r) = divided(&size.operand(), &unit.operand());
    let twice = sum(&r.operand(), &r.operand(), false);
    let up = match compare(&twice.operand(), &unit.operand()) {
        Ordering::Greater => true,
        Ordering::Equal => q.limbs.first().is_some_and(|l| l & 1 != 0),
        Ordering::Less => false,
    };
    let q = if up {
        sum(&q.operand(), &Operand::of_word(1), false)
    } else {
        q
    };
    let out = product(&q.operand(), &unit.operand());
    Int::new(a.negative, out.limbs).boxed()
}

/// The `length` bytes of `a`, two's complement when `signed`, the first of
/// them the most significant when `big`; null where they do not hold it.
pub(crate) extern "C" fn host_int_bytes(
    a: *const DynamicBox,
    length: i64,
    big: i64,
    signed: i64,
) -> StringPtr {
    // SAFETY: an int box the program holds.
    let a = unsafe { Operand::of(a) };
    let null = std::ptr::null_mut();
    let Ok(len) = usize::try_from(length) else {
        return null;
    };
    if a.negative && signed == 0 {
        return null;
    }
    // A negative int is written as the complement of one less.
    let row = if a.negative {
        sum(&a, &Operand::of_word(1), false).limbs
    } else {
        a.limbs().into()
    };
    if bits_of(&row) + u64::from(signed != 0) > len as u64 * 8 {
        return null;
    }
    let fill = if a.negative { 0xff } else { 0 };
    let mut out: Vec<u8> = (0..len)
        .map(|i| {
            // A byte lies in one limb or across two.
            let (at, by) = (i * 8 / BITS as usize, (i * 8 % BITS as usize) as u32);
            let limb = |i: usize| row.get(i).copied().unwrap_or(0);
            let v = limb(at) >> by | limb(at + 1) << (BITS - by);
            v as u8 ^ fill
        })
        .collect();
    if big != 0 {
        out.reverse();
    }
    zrtl::bytes_new(&out)
}

/// The int a byte string spells.
pub(crate) extern "C" fn host_int_of_bytes(
    bytes: StringConstPtr,
    big: i64,
    signed: i64,
) -> *mut DynamicBox {
    // SAFETY: a byte string the program holds.
    let bytes = unsafe { zrtl::string_as_bytes(bytes) };
    of_bytes(bytes, big != 0, signed != 0).boxed()
}

fn of_bytes(bytes: &[u8], big: bool, signed: bool) -> Int {
    let mut little = bytes.to_vec();
    if big {
        little.reverse();
    }
    let negative = signed && little.last().is_some_and(|b| b & 0x80 != 0);
    let mut limbs = Limbs::zeroed(little.len() * 8 / BITS as usize + 1);
    for (i, &b) in little.iter().enumerate() {
        let b = i64::from(if negative { !b } else { b });
        let (at, by) = (i * 8 / BITS as usize, (i * 8 % BITS as usize) as u32);
        limbs[at] |= b << by & MASK;
        if by > BITS - 8 {
            limbs[at + 1] |= b >> (BITS - by);
        }
    }
    let size = Int::new(false, limbs);
    if negative {
        // The complement is one less than the magnitude.
        let size = sum(&size.operand(), &Operand::of_word(1), false);
        return Int::new(true, size.limbs);
    }
    size
}

#[cfg(test)]
mod tests {
    use super::*;

    const EDGES: &[i128] = &[
        0,
        1,
        -1,
        2,
        7,
        -7,
        (1 << 53) + 1,
        1 << 60,
        (1 << 60) - 1,
        i64::MAX as i128,
        i64::MIN as i128,
        i64::MAX as i128 + 1,
        i64::MIN as i128 - 1,
        1 << 64,
        -(1 << 64) + 5,
        0x1234_5678_9abc_def0_1234_5678,
        -0x1234_5678_9abc_def0_1234_5679,
    ];

    fn int(v: i128) -> Int {
        Int::of_i128(v)
    }

    #[test]
    fn arithmetic_agrees_with_wide_ints() {
        for &a in EDGES {
            for &b in EDGES {
                let (x, y) = (int(a), int(b));
                let of = |code| computed(code, &x.operand(), &y.operand()).unwrap();
                assert_eq!(of(0), int(a + b), "{a} + {b}");
                assert_eq!(of(1), int(a - b), "{a} - {b}");
                if let Some(p) = a.checked_mul(b) {
                    assert_eq!(of(2), int(p), "{a} * {b}");
                }
                assert_eq!(of(7), int(a & b), "{a} & {b}");
                assert_eq!(of(8), int(a | b), "{a} | {b}");
                assert_eq!(of(9), int(a ^ b), "{a} ^ {b}");
                if b != 0 {
                    let r = a.rem_euclid(b.abs());
                    let m = if b < 0 && r != 0 { r + b } else { r };
                    assert_eq!(of(5), int(m), "{a} % {b}");
                    assert_eq!(of(4), int((a - m) / b), "{a} // {b}");
                }
                assert_eq!(compare(&x.operand(), &y.operand()), a.cmp(&b));
            }
        }
    }

    #[test]
    fn shifts_round_down() {
        for &a in EDGES {
            for n in [0u32, 1, 59, 60, 61, 64, 100, 126] {
                let x = int(a);
                assert_eq!(
                    shifted_right(&x.operand(), n.into()),
                    int(a >> n),
                    "{a}>>{n}"
                );
                if n < 27 {
                    let left = shifted_left(&x.operand(), n.into()).unwrap();
                    assert_eq!(left, int(a << n), "{a}<<{n}");
                }
            }
        }
    }

    #[test]
    fn floats_are_rounded_once() {
        for &a in EDGES {
            let x = int(a);
            assert_eq!(signed(x.negative, magnitude_f64(&x.limbs)), a as f64, "{a}");
            if (a as f64) as i128 == a {
                assert_eq!(Int::of_f64(a as f64), x);
            }
            for &b in EDGES.iter().filter(|&&b| b != 0) {
                // Both exact as floats, so the machine rounds once too.
                if (a as f64) as i128 == a && (b as f64) as i128 == b {
                    let q = quotient_f64(&x.operand(), &int(b).operand());
                    assert_eq!(q, a as f64 / b as f64, "{a} / {b}");
                }
            }
        }
        let tiny = power(&Operand::of_word(2), &Operand::of_word(1074)).unwrap();
        let one = Operand::of_word(1);
        assert_eq!(quotient_f64(&one, &tiny.operand()), f64::from_bits(1));
        let half = shifted_left(&tiny.operand(), 1).unwrap();
        assert_eq!(quotient_f64(&one, &half.operand()), 0.0);
        assert_eq!(
            quotient_f64(&Operand::of_word(3), &half.operand()),
            f64::from_bits(2)
        );
    }

    #[test]
    fn text_goes_both_ways() {
        for &a in EDGES {
            let x = int(a);
            for radix in [2, 8, 10, 16, 36] {
                let mut text = digits(&x.limbs, radix);
                if x.negative {
                    text.insert(0, '-');
                }
                assert_eq!(Int::parse(&text, radix).as_ref(), Some(&x), "{text}");
            }
            let mut text = digits(&x.limbs, 10);
            if x.negative {
                text.insert(0, '-');
            }
            assert_eq!(text, a.to_string());
        }
        for bad in ["", "-", "_1", "1_", "1__2", "12a", "+-1"] {
            assert_eq!(Int::parse(bad, 10), None, "{bad}");
        }
    }

    #[test]
    fn bytes_spell_ints() {
        let word = |bytes: &[u8], big, signed| {
            let v = of_bytes(bytes, big, signed);
            word_of(v.negative, &v.limbs)
        };
        assert_eq!(word(&[1, 2], true, false), Some(258));
        assert_eq!(word(&[1, 2], false, false), Some(513));
        assert_eq!(word(&[0xff, 0xff], true, true), Some(-1));
        assert_eq!(word(&[0xff, 0xff], true, false), Some(65535));
        assert_eq!(word(&[], true, false), Some(0));
        assert_eq!(word(&[0x80; 9], true, false), None);
        assert_eq!(word(&[0xff; 9], true, true), Some(-1));
        assert_eq!(word(&[0xff; 8], true, false), None);
    }
}
