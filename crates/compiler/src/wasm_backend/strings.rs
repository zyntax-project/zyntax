//! String comparison for a module that brings its own runtime, with the
//! answers of [`crate::string_intrinsics`].
//!
//! A string is the address of its header, which begins with the length of
//! its bytes; the bytes follow the header. Null sorts first.

use super::allocator::Routine;
use super::repr::at;
use wasm_encoder::{BlockType, Instruction as WasmInst, MemArg, ValType};

const LENGTH: MemArg = at(0);
const BYTES: MemArg = at(::zrtl::string::STRING_HEADER_SIZE as u32);

/// `equals(a, b)`: one when the strings have the same bytes, else zero.
/// `compare` is the function index of [`compare`].
pub(super) fn equals(compare: u32) -> Routine {
    use WasmInst::*;
    let (a, b) = (0, 1);
    Routine {
        params: vec![ValType::I32; 2],
        results: vec![ValType::I32],
        locals: vec![],
        code: vec![
            // Two strings of different lengths need no look at their bytes.
            LocalGet(a),
            I32Eqz,
            LocalGet(b),
            I32Eqz,
            I32Or,
            I32Eqz,
            If(BlockType::Empty),
            LocalGet(a),
            I32Load(LENGTH),
            LocalGet(b),
            I32Load(LENGTH),
            I32Ne,
            If(BlockType::Empty),
            I32Const(0),
            Return,
            End,
            End,
            LocalGet(a),
            LocalGet(b),
            Call(compare),
            I32Eqz,
        ],
    }
}

/// `compare(a, b)`: negative, zero or positive as `a` sorts before, with or
/// after `b`.
pub(super) fn compare() -> Routine {
    use WasmInst::*;
    let (a, b, left, b_length, differ, longer) = (0, 1, 2, 3, 4, 5);
    Routine {
        params: vec![ValType::I32; 2],
        results: vec![ValType::I32],
        locals: vec![ValType::I32; 4],
        code: vec![
            LocalGet(a),
            LocalGet(b),
            I32Eq,
            If(BlockType::Empty),
            I32Const(0),
            Return,
            End,
            LocalGet(a),
            I32Eqz,
            If(BlockType::Empty),
            I32Const(-1),
            Return,
            End,
            LocalGet(b),
            I32Eqz,
            If(BlockType::Empty),
            I32Const(1),
            Return,
            End,
            // longer = the order of the lengths, left = the shorter one
            LocalGet(a),
            I32Load(LENGTH),
            LocalTee(left),
            LocalGet(b),
            I32Load(LENGTH),
            LocalTee(b_length),
            I32GtU,
            LocalGet(left),
            LocalGet(b_length),
            I32LtU,
            LocalTee(differ),
            I32Sub,
            LocalSet(longer),
            LocalGet(left),
            LocalGet(b_length),
            LocalGet(differ),
            Select,
            LocalSet(left),
            // Eight bytes at a time while they are the same.
            Loop(BlockType::Empty),
            LocalGet(left),
            I32Const(8),
            I32GeU,
            If(BlockType::Empty),
            LocalGet(a),
            I64Load(BYTES),
            LocalGet(b),
            I64Load(BYTES),
            I64Eq,
            If(BlockType::Empty),
            LocalGet(a),
            I32Const(8),
            I32Add,
            LocalSet(a),
            LocalGet(b),
            I32Const(8),
            I32Add,
            LocalSet(b),
            LocalGet(left),
            I32Const(8),
            I32Sub,
            LocalSet(left),
            Br(2),
            End,
            End,
            End,
            // Then one at a time to the first that differs.
            Loop(BlockType::Empty),
            LocalGet(left),
            If(BlockType::Empty),
            LocalGet(a),
            I32Load8U(BYTES),
            LocalGet(b),
            I32Load8U(BYTES),
            I32Sub,
            LocalTee(differ),
            If(BlockType::Empty),
            LocalGet(differ),
            Return,
            End,
            LocalGet(a),
            I32Const(1),
            I32Add,
            LocalSet(a),
            LocalGet(b),
            I32Const(1),
            I32Add,
            LocalSet(b),
            LocalGet(left),
            I32Const(1),
            I32Sub,
            LocalSet(left),
            Br(1),
            End,
            End,
            LocalGet(longer),
        ],
    }
}
