//! Callers of native code for the common call shapes, built into the
//! compiler. Each has the signature of the thunk a backend compiles for
//! the interpreter, so a shape covered here costs no compilation while a
//! program runs; the backend compiles a caller for any other shape.

use crate::hir::HirType;
use crate::hir_interp::NativeSig;

/// A native caller, `fn(target, words, out)`: loads each argument word
/// into the register class its parameter travels in, calls `target` with
/// the platform's C convention, and stores the result word at `out`.
pub type Caller = unsafe extern "C" fn(*const u8, *const u64, *mut u8);

/// The most parameters a caller here passes. Every one of that many
/// travels either in a register or in a stack slot of its own on each
/// supported target, whatever its width.
const MAX_PARAMS: usize = 6;

/// The register class a value travels in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Class {
    /// An integer or an address. The whole word is passed; the callee
    /// reads the width its parameter has. A result narrower than the
    /// register leaves the rest of the word unspecified.
    Word,
    Float,
}

/// How a value of `ty` travels, as the backends pass it; `None` for one
/// no caller here handles.
fn class_of(ty: &HirType) -> Option<Class> {
    match ty {
        HirType::Bool
        | HirType::I8
        | HirType::I16
        | HirType::I32
        | HirType::I64
        | HirType::U8
        | HirType::U16
        | HirType::U32
        | HirType::U64
        | HirType::USize
        | HirType::ISize
        | HirType::Ptr(_)
        | HirType::Ref { .. }
        | HirType::Function(_)
        | HirType::Array(_, _)
        | HirType::Union(_)
        | HirType::Opaque(_) => Some(Class::Word),
        HirType::F64 => Some(Class::Float),
        // A struct wrapping one scalar travels as that scalar, any other
        // by address.
        HirType::Struct(st) => match crate::abi::struct_carried_as_its_field(st) {
            Some(field) => class_of(field),
            None => Some(Class::Word),
        },
        _ => None,
    }
}

/// An argument read from its word.
trait Argument: Copy {
    unsafe fn load(word: *const u64) -> Self;
}

impl Argument for u64 {
    unsafe fn load(word: *const u64) -> Self {
        // SAFETY: the caller of a thunk gives one word per parameter.
        unsafe { *word }
    }
}

impl Argument for f64 {
    unsafe fn load(word: *const u64) -> Self {
        // SAFETY: as above.
        f64::from_bits(unsafe { *word })
    }
}

/// A result written to its word.
trait Outcome {
    unsafe fn store(self, out: *mut u8);
}

impl Outcome for () {
    unsafe fn store(self, _: *mut u8) {}
}

impl Outcome for u64 {
    unsafe fn store(self, out: *mut u8) {
        // SAFETY: `out` has room for the result word.
        unsafe { out.cast::<u64>().write_unaligned(self) }
    }
}

impl Outcome for f64 {
    unsafe fn store(self, out: *mut u8) {
        // SAFETY: as above.
        unsafe { self.to_bits().store(out) }
    }
}

macro_rules! callers {
    ($($name:ident($($arg:ident $at:literal),*);)*) => {$(
        unsafe extern "C" fn $name<$($arg: Argument,)* R: Outcome>(
            target: *const u8,
            words: *const u64,
            out: *mut u8,
        ) {
            let _ = words;
            // SAFETY: `target` is a function of the shape this caller was
            // chosen for, and `words` holds a word per parameter.
            unsafe {
                let target: extern "C" fn($($arg),*) -> R = core::mem::transmute(target);
                target($($arg::load(words.add($at))),*).store(out)
            }
        }
    )*};
}

callers! {
    call0();
    call1(A 0);
    call2(A 0, B 1);
    call3(A 0, B 1, C 2);
    call4(A 0, B 1, C 2, D 3);
    call5(A 0, B 1, C 2, D 3, E 4);
    call6(A 0, B 1, C 2, D 3, E 4, F 5);
}

/// The instance of `$call` whose argument types follow `$classes`, one
/// per placeholder left.
macro_rules! instance {
    ($classes:ident, $call:ident, $out:ty, [$($arg:ty),*] []) => {
        $call::<$($arg,)* $out> as Caller
    };
    ($classes:ident, $call:ident, $out:ty, [$($arg:ty),*] [$_next:tt $($rest:tt)*]) => {
        match $classes.next()? {
            Class::Word => instance!($classes, $call, $out, [$($arg,)* u64] [$($rest)*]),
            Class::Float => instance!($classes, $call, $out, [$($arg,)* f64] [$($rest)*]),
        }
    };
}

/// The caller for parameters of `classes` and a result stored as `R`.
fn with_result<R: Outcome>(classes: &[Class]) -> Option<Caller> {
    let count = classes.len();
    let mut classes = classes.iter().copied();
    Some(match count {
        0 => instance!(classes, call0, R, [] []),
        1 => instance!(classes, call1, R, [][_]),
        2 => instance!(classes, call2, R, [] [_ _]),
        3 => instance!(classes, call3, R, [] [_ _ _]),
        4 => instance!(classes, call4, R, [] [_ _ _ _]),
        5 => instance!(classes, call5, R, [] [_ _ _ _ _]),
        6 => instance!(classes, call6, R, [] [_ _ _ _ _ _]),
        _ => return None,
    })
}

/// The built-in caller for calls of shape `sig`, if there is one.
pub fn caller(sig: &NativeSig) -> Option<Caller> {
    if !cfg!(target_pointer_width = "64") || sig.destination || sig.params.len() > MAX_PARAMS {
        return None;
    }
    let mut classes = [Class::Word; MAX_PARAMS];
    for (class, param) in classes.iter_mut().zip(&sig.params) {
        *class = class_of(param)?;
    }
    let classes = &classes[..sig.params.len()];
    if sig.ret == HirType::Void {
        return with_result::<()>(classes);
    }
    match class_of(&sig.ret)? {
        Class::Word => with_result::<u64>(classes),
        Class::Float => with_result::<f64>(classes),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Call `target` through the built-in caller for the shape.
    fn call(target: *const u8, params: &[HirType], ret: HirType, words: &[u64]) -> u64 {
        let sig = NativeSig::of_site(params.to_vec(), ret);
        let caller = caller(&sig).expect("a built-in shape");
        let mut out = 0u64;
        // SAFETY: `target` has the shape `sig` describes.
        unsafe { caller(target, words.as_ptr(), (&mut out as *mut u64).cast::<u8>()) };
        out
    }

    extern "C" fn mixed(a: i64, b: f64, c: i32, d: f64, e: u8, f: f64) -> f64 {
        a as f64 * 100_000.0 + b * 10_000.0 + c as f64 * 1000.0 + d * 100.0 + e as f64 * 10.0 + f
    }

    extern "C" fn narrow(a: i8, b: u16) -> i32 {
        i32::from(a) - i32::from(b)
    }

    extern "C" fn none() -> bool {
        true
    }

    #[test]
    fn each_argument_arrives_in_its_class() {
        let out = call(
            mixed as *const u8,
            &[
                HirType::I64,
                HirType::F64,
                HirType::I32,
                HirType::F64,
                HirType::U8,
                HirType::F64,
            ],
            HirType::F64,
            &[1, 2f64.to_bits(), 3, 4f64.to_bits(), 5, 6f64.to_bits()],
        );
        assert_eq!(f64::from_bits(out), 123_456.0);
    }

    #[test]
    fn narrow_values_keep_their_low_bits() {
        let out = call(
            narrow as *const u8,
            &[HirType::I8, HirType::U16],
            HirType::I32,
            &[-3i64 as u64, 4],
        );
        assert_eq!(out as u32 as i32, -7);
        let out = call(none as *const u8, &[], HirType::Bool, &[]);
        assert_eq!(out as u8, 1);
    }

    #[test]
    fn shapes_outside_the_set_are_left_to_the_backend() {
        let long = NativeSig::of_site(vec![HirType::I64; MAX_PARAMS + 1], HirType::Void);
        assert!(caller(&long).is_none());
        let single = NativeSig::of_site(vec![HirType::F32], HirType::Void);
        assert!(caller(&single).is_none());
        let mut destination = NativeSig::of_site(vec![], HirType::Void);
        destination.destination = true;
        assert!(caller(&destination).is_none());
    }
}
