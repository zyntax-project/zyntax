//! How a HIR value is held in WebAssembly, and how one form becomes
//! another.

use super::control_flow::Code;
use super::{Result, WasmEmitError};
use crate::abi::{Pass, pass_of, struct_carried_as_its_field};
use crate::hir::{HirConstant, HirType};
use wasm_encoder::{Instruction as WasmInst, MemArg, ValType};

/// The form of a scalar in a local or on the operand stack.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Repr {
    /// An integer of 8, 16 or 32 bits in an `i32`, or of 64 in an `i64`.
    /// A narrow one is held extended to 32 bits by its own sign, so equal
    /// values are equal locals.
    Int {
        bits: u8,
        signed: bool,
    },
    F32,
    F64,
    V128,
    /// An offset into linear memory, in an `i32`: a pointer, or an
    /// aggregate held by the address of its bytes. A function pointer is
    /// an index into the function table.
    Address,
}

pub(super) const BOOL: Repr = Repr::Int {
    bits: 8,
    signed: false,
};
pub(super) const I32: Repr = Repr::Int {
    bits: 32,
    signed: true,
};
pub(super) const I64: Repr = Repr::Int {
    bits: 64,
    signed: true,
};

impl Repr {
    /// How a value of `ty` is held. A `Void` one is a byte nothing reads.
    pub fn of(ty: &HirType) -> Result<Self> {
        let int = |bits, signed| Repr::Int { bits, signed };
        let word = crate::target_pointer_size() as u8 * 8;
        Ok(match ty {
            HirType::Void | HirType::Bool | HirType::U8 => int(8, false),
            HirType::I8 => int(8, true),
            HirType::I16 => int(16, true),
            HirType::U16 => int(16, false),
            HirType::I32 => int(32, true),
            HirType::U32 => int(32, false),
            HirType::I64 => int(64, true),
            HirType::U64 => int(64, false),
            HirType::ISize => int(word, true),
            HirType::USize => int(word, false),
            HirType::F32 => Repr::F32,
            HirType::F64 => Repr::F64,
            HirType::Vector(..) if crate::value_layout::size_of_hir_ty(ty) == 16 => Repr::V128,
            HirType::Struct(s) => match struct_carried_as_its_field(s) {
                Some(field) => return Self::of(field),
                None => Repr::Address,
            },
            HirType::Array(..)
            | HirType::Union(_)
            | HirType::Ptr(_)
            | HirType::Ref { .. }
            | HirType::Function(_)
            | HirType::Closure(_)
            | HirType::Opaque(_)
            | HirType::TraitObject { .. }
            | HirType::Promise(_)
            | HirType::Fiber(_)
            | HirType::Continuation { .. } => Repr::Address,
            other => {
                return Err(WasmEmitError::Unsupported(format!(
                    "a value of type {other:?}"
                )));
            }
        })
    }

    pub fn val_type(self) -> ValType {
        match self {
            Repr::Int { bits: 64, .. } => ValType::I64,
            Repr::Int { .. } | Repr::Address => ValType::I32,
            Repr::F32 => ValType::F32,
            Repr::F64 => ValType::F64,
            Repr::V128 => ValType::V128,
        }
    }

    pub(super) fn is_float(self) -> bool {
        matches!(self, Repr::F32 | Repr::F64)
    }

    /// Width in bits, for picking the wider of two integers.
    pub(super) fn bits(self) -> u8 {
        match self {
            Repr::Int { bits, .. } => bits,
            Repr::Address | Repr::F32 => 32,
            Repr::F64 => 64,
            Repr::V128 => 128,
        }
    }

    /// The letter for this form in the name of an import whose host picks a
    /// function by signature. `u` is an `i32` to read as unsigned, and `i`
    /// one to read as signed.
    pub fn code(self) -> char {
        match self {
            Repr::Int { bits: 64, .. } => 'I',
            Repr::Int { signed: true, .. } => 'i',
            Repr::Int { signed: false, .. } | Repr::Address => 'u',
            Repr::F32 => 'f',
            Repr::F64 => 'F',
            Repr::V128 => 'V',
        }
    }
}

/// Whether a value of `ty` is the address of its bytes.
pub(super) fn by_address(ty: &HirType) -> bool {
    pass_of(ty) == Pass::Pointer
}

/// `params>result` in [`Repr::code`] letters.
pub fn signature_code(params: &[Repr], result: Option<Repr>) -> String {
    let mut out: String = params.iter().map(|p| p.code()).collect();
    out.push('>');
    out.extend(result.map(Repr::code));
    out
}

pub(super) const fn at(offset: u32) -> MemArg {
    MemArg {
        offset: offset as u64,
        // An address may have any alignment.
        align: 0,
        memory_index: 0,
    }
}

/// Bring the `i32` on the stack to the extended form of `bits` and
/// `signed`.
fn extend_narrow(out: &mut Code, bits: u8, signed: bool) {
    match (bits, signed) {
        (8, true) => out.push(WasmInst::I32Extend8S),
        (16, true) => out.push(WasmInst::I32Extend16S),
        (8, false) => out.extend([WasmInst::I32Const(0xff), WasmInst::I32And]),
        (16, false) => out.extend([WasmInst::I32Const(0xffff), WasmInst::I32And]),
        _ => {}
    }
}

/// After arithmetic on operands held as `repr`: the result, wrapped to it.
pub(super) fn wrap(out: &mut Code, repr: Repr) {
    if let Repr::Int { bits, signed } = repr {
        extend_narrow(out, bits, signed);
    }
}

/// Turn the value on the stack from `from` into `to`, keeping its value
/// where `to` can hold it and its low bits otherwise. A number and an
/// integer are never the same value by accident: HIR says so with a cast.
pub(super) fn convert(out: &mut Code, from: Repr, to: Repr) -> Result<()> {
    if from == to {
        return Ok(());
    }
    let as_int = |repr: Repr| match repr {
        Repr::Int { bits, signed } => Some((bits, signed)),
        Repr::Address => Some((32, false)),
        _ => None,
    };
    match (as_int(from), as_int(to)) {
        (Some((64, _)), Some((64, _))) => {}
        (Some((64, _)), Some((bits, signed))) => {
            out.push(WasmInst::I32WrapI64);
            extend_narrow(out, bits, signed);
        }
        (Some((_, signed)), Some((64, _))) => out.push(if signed {
            WasmInst::I64ExtendI32S
        } else {
            WasmInst::I64ExtendI32U
        }),
        (Some((had, was)), Some((bits, signed))) => {
            if had > bits || was != signed {
                extend_narrow(out, bits, signed);
            }
        }
        _ => match (from, to) {
            (Repr::F32, Repr::F64) => out.push(WasmInst::F64PromoteF32),
            (Repr::F64, Repr::F32) => out.push(WasmInst::F32DemoteF64),
            _ => {
                return Err(WasmEmitError::Unsupported(format!(
                    "a value held as {from:?} where {to:?} is wanted, with no cast between"
                )));
            }
        },
    }
    Ok(())
}

/// An integer as a float of the width of `to`, by its sign.
pub(super) fn int_to_float(out: &mut Code, from: Repr, signed: bool, to: Repr) -> Result<()> {
    let wide = from.val_type() == ValType::I64;
    out.push(match (to, wide, signed) {
        (Repr::F32, false, true) => WasmInst::F32ConvertI32S,
        (Repr::F32, false, false) => WasmInst::F32ConvertI32U,
        (Repr::F32, true, true) => WasmInst::F32ConvertI64S,
        (Repr::F32, true, false) => WasmInst::F32ConvertI64U,
        (Repr::F64, false, true) => WasmInst::F64ConvertI32S,
        (Repr::F64, false, false) => WasmInst::F64ConvertI32U,
        (Repr::F64, true, true) => WasmInst::F64ConvertI64S,
        (Repr::F64, true, false) => WasmInst::F64ConvertI64U,
        _ => {
            return Err(WasmEmitError::Unsupported(format!(
                "an integer converted to {to:?}"
            )));
        }
    });
    Ok(())
}

/// A float as an integer, toward zero: outside the range of `to` its
/// nearest bound, and NaN zero.
pub(super) fn float_to_int(out: &mut Code, from: Repr, signed: bool, to: Repr) -> Result<()> {
    let double = from == Repr::F64;
    if !from.is_float() {
        return Err(WasmEmitError::Unsupported(format!(
            "a float conversion of a value held as {from:?}"
        )));
    }
    let bits = to.bits();
    if bits < 32 {
        // The narrow bounds are exact in both float types.
        let (low, high) = if signed {
            (-(1i64 << (bits - 1)), (1i64 << (bits - 1)) - 1)
        } else {
            (0, (1i64 << bits) - 1)
        };
        if double {
            out.push(WasmInst::F64Const(low as f64));
            out.push(WasmInst::F64Max);
            out.push(WasmInst::F64Const(high as f64));
            out.push(WasmInst::F64Min);
        } else {
            out.push(WasmInst::F32Const(low as f32));
            out.push(WasmInst::F32Max);
            out.push(WasmInst::F32Const(high as f32));
            out.push(WasmInst::F32Min);
        }
    }
    out.push(match (double, bits, signed) {
        (true, 64, true) => WasmInst::I64TruncSatF64S,
        (true, 64, false) => WasmInst::I64TruncSatF64U,
        (false, 64, true) => WasmInst::I64TruncSatF32S,
        (false, 64, false) => WasmInst::I64TruncSatF32U,
        (true, _, true) => WasmInst::I32TruncSatF64S,
        (true, _, false) => WasmInst::I32TruncSatF64U,
        (false, _, true) => WasmInst::I32TruncSatF32S,
        (false, _, false) => WasmInst::I32TruncSatF32U,
    });
    wrap(out, to);
    Ok(())
}

/// The value on the stack as 64 bits, the form it crosses an indirect call
/// or an eight-byte slot in.
pub(super) fn to_bits(out: &mut Code, from: Repr) -> Result<()> {
    match from {
        Repr::F64 => out.push(WasmInst::I64ReinterpretF64),
        Repr::F32 => out.extend([WasmInst::I32ReinterpretF32, WasmInst::I64ExtendI32U]),
        Repr::V128 => {
            return Err(WasmEmitError::Unsupported(
                "a vector passed through an indirect call or an async slot".into(),
            ));
        }
        int => convert(out, int, I64)?,
    }
    Ok(())
}

/// The value [`to_bits`] made 64 bits of.
pub(super) fn from_bits(out: &mut Code, to: Repr) -> Result<()> {
    match to {
        Repr::F64 => out.push(WasmInst::F64ReinterpretI64),
        Repr::F32 => out.extend([WasmInst::I32WrapI64, WasmInst::F32ReinterpretI32]),
        Repr::V128 => return to_bits(out, to),
        int => convert(out, I64, int)?,
    }
    Ok(())
}

/// Read a value held as `repr` from the address on the stack.
pub(super) fn load(out: &mut Code, repr: Repr, offset: u32) {
    let at = at(offset);
    out.push(match repr {
        Repr::Int {
            bits: 8,
            signed: true,
        } => WasmInst::I32Load8S(at),
        Repr::Int { bits: 8, .. } => WasmInst::I32Load8U(at),
        Repr::Int {
            bits: 16,
            signed: true,
        } => WasmInst::I32Load16S(at),
        Repr::Int { bits: 16, .. } => WasmInst::I32Load16U(at),
        Repr::Int { bits: 64, .. } => WasmInst::I64Load(at),
        // Where a pointer takes eight bytes the address is the low four.
        Repr::Int { .. } | Repr::Address => WasmInst::I32Load(at),
        Repr::F32 => WasmInst::F32Load(at),
        Repr::F64 => WasmInst::F64Load(at),
        Repr::V128 => WasmInst::V128Load(at),
    });
}

/// Write the value on the stack, held as `repr`, to the address below it.
pub(super) fn store(out: &mut Code, repr: Repr, offset: u32) {
    let at = at(offset);
    let wide_pointer = repr == Repr::Address && crate::target_pointer_size() == 8;
    if wide_pointer {
        out.push(WasmInst::I64ExtendI32U);
    }
    out.push(match repr {
        Repr::Address if wide_pointer => WasmInst::I64Store(at),
        Repr::Int { bits: 8, .. } => WasmInst::I32Store8(at),
        Repr::Int { bits: 16, .. } => WasmInst::I32Store16(at),
        Repr::Int { bits: 64, .. } => WasmInst::I64Store(at),
        Repr::Int { .. } | Repr::Address => WasmInst::I32Store(at),
        Repr::F32 => WasmInst::F32Store(at),
        Repr::F64 => WasmInst::F64Store(at),
        Repr::V128 => WasmInst::V128Store(at),
    });
}

/// The bits of an integer constant, extended to 64 by its own sign.
pub(super) fn int_constant(c: &HirConstant) -> Option<i64> {
    Some(match c {
        HirConstant::Bool(v) => *v as i64,
        HirConstant::I8(v) => *v as i64,
        HirConstant::I16(v) => *v as i64,
        HirConstant::I32(v) => *v as i64,
        HirConstant::I64(v) | HirConstant::ISize(v) => *v,
        HirConstant::U8(v) => *v as i64,
        HirConstant::U16(v) => *v as i64,
        HirConstant::U32(v) => *v as i64,
        HirConstant::U64(v) | HirConstant::USize(v) => *v as i64,
        HirConstant::Null(_) => 0,
        _ => return None,
    })
}

/// Push the number `c` held as `repr`, or say it is not a number.
pub(super) fn push_number(out: &mut Code, c: &HirConstant, repr: Repr) -> Result<bool> {
    let float = match c {
        HirConstant::F32(v) => Some(*v as f64),
        HirConstant::F64(v) => Some(*v),
        _ => None,
    };
    let int = int_constant(c);
    out.push(match (repr, float, int) {
        (Repr::F32, None, Some(v)) => WasmInst::F32Const(v as f32),
        (Repr::F64, None, Some(v)) => WasmInst::F64Const(v as f64),
        (Repr::F32, Some(v), _) => WasmInst::F32Const(match c {
            HirConstant::F32(exact) => *exact,
            _ => v as f32,
        }),
        (Repr::F64, Some(v), _) => WasmInst::F64Const(v),
        (Repr::Address, _, Some(v)) => WasmInst::I32Const(v as i32),
        (Repr::Int { bits, signed }, _, Some(v)) => match (bits, signed) {
            (8, true) => WasmInst::I32Const(v as i8 as i32),
            (8, false) => WasmInst::I32Const(v as u8 as i32),
            (16, true) => WasmInst::I32Const(v as i16 as i32),
            (16, false) => WasmInst::I32Const(v as u16 as i32),
            (32, _) => WasmInst::I32Const(v as i32),
            _ => WasmInst::I64Const(v),
        },
        (Repr::V128, _, Some(0)) => WasmInst::V128Const(0),
        (_, None, None) => return Ok(false),
        _ => {
            return Err(WasmEmitError::Unsupported(format!(
                "the constant {c:?} held as {repr:?}"
            )));
        }
    });
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn converted(from: Repr, to: Repr) -> String {
        let mut out = Code::new();
        convert(&mut out, from, to).expect("convert");
        format!("{out:?}")
    }

    fn int(bits: u8, signed: bool) -> Repr {
        Repr::Int { bits, signed }
    }

    #[test]
    fn a_wider_value_keeps_its_own_sign() {
        assert_eq!(converted(int(32, true), I64), "[I64ExtendI32S]");
        assert_eq!(converted(int(32, false), I64), "[I64ExtendI32U]");
        assert_eq!(converted(Repr::Address, I64), "[I64ExtendI32U]");
        assert_eq!(converted(int(8, true), int(32, true)), "[]");
    }

    #[test]
    fn a_narrower_value_is_extended_again() {
        assert_eq!(converted(I64, int(8, true)), "[I32WrapI64, I32Extend8S]");
        assert_eq!(
            converted(int(8, true), int(16, false)),
            "[I32Const(65535), I32And]"
        );
        assert_eq!(converted(int(32, true), int(32, false)), "[]");
    }

    #[test]
    fn a_float_is_not_an_integer_without_a_cast() {
        assert!(convert(&mut Code::new(), Repr::F64, I64).is_err());
        assert!(convert(&mut Code::new(), I64, Repr::F32).is_err());
    }

    #[test]
    fn a_signature_reads_back_as_letters() {
        let params = [Repr::Address, I64, I32, Repr::F32, Repr::F64];
        assert_eq!(signature_code(&params, Some(BOOL)), "uIifF>u");
        assert_eq!(signature_code(&[], None), ">");
    }
}
