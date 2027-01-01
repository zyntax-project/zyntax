//! String comparison and characters for a module that brings its own
//! runtime, with the answers of [`crate::string_intrinsics`].
//!
//! A string is the address of its header, which begins with the length of
//! its bytes and the count of its characters; the bytes follow the header,
//! and the index of the characters follows them in one that has it. Null
//! sorts first and has no characters.

use super::allocator::Routine;
use super::repr::at;
use wasm_encoder::{BlockType, Instruction as WasmInst, MemArg, ValType};

const LENGTH: MemArg = at(0);
const COUNT: MemArg = at(4);
const FLAGS: MemArg = at(12);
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

/// `char_count(s)`: how many characters `s` has.
pub(super) fn char_count() -> Routine {
    use WasmInst::*;
    let (s, count) = (0, 1);
    Routine {
        params: vec![ValType::I32],
        results: vec![ValType::I64],
        locals: vec![ValType::I32],
        code: vec![
            LocalGet(s),
            If(BlockType::Empty),
            LocalGet(s),
            I32Load(COUNT),
            LocalSet(count),
            End,
            LocalGet(count),
            I64ExtendI32U,
        ],
    }
}

/// `char_at(s, index)`: the character at `index`, or -1 when there is none.
pub(super) fn char_at() -> Routine {
    use WasmInst::*;
    let (s, index, length, left, byte, more, value) = (0, 1, 2, 3, 4, 5, 6);
    let code = vec![
        LocalGet(s),
        I32Eqz,
        If(BlockType::Empty),
        I32Const(-1),
        Return,
        End,
        LocalGet(index),
        LocalGet(s),
        I64Load32U(COUNT),
        I64GeU,
        If(BlockType::Empty),
        I32Const(-1),
        Return,
        End,
        LocalGet(index),
        I32WrapI64,
        LocalSet(left),
        LocalGet(s),
        I32Load(LENGTH),
        LocalTee(length),
        LocalGet(s),
        I32Load(COUNT),
        I32Eq,
        If(BlockType::Empty),
        // A byte is a character, or is not text.
        LocalGet(s),
        LocalGet(left),
        I32Add,
        I32Load8U(BYTES),
        LocalTee(byte),
        I32Const(0xfffd),
        LocalGet(byte),
        I32Const(0x80),
        I32LtU,
        Select,
        Return,
        End,
        LocalGet(s),
        I32Load(FLAGS),
        I32Const(::zrtl::string::INDEXED as i32),
        I32And,
        If(BlockType::Empty),
        // more = the record of the block of 64 characters, which has the
        // offset of the block and then one of each eighth character in it
        LocalGet(s),
        LocalGet(length),
        I32Add,
        I32Const(::zrtl::string::STRING_HEADER_SIZE as i32 + 3),
        I32Add,
        I32Const(-4),
        I32And,
        LocalGet(left),
        I32Const(6),
        I32ShrU,
        I32Const(12),
        I32Mul,
        I32Add,
        LocalSet(more),
        LocalGet(s),
        LocalGet(more),
        I32Load(at(0)),
        I32Add,
        LocalSet(s),
        LocalGet(left),
        I32Const(3),
        I32ShrU,
        I32Const(7),
        I32And,
        LocalTee(byte),
        If(BlockType::Empty),
        LocalGet(s),
        LocalGet(more),
        LocalGet(byte),
        I32Add,
        I32Load8U(at(3)),
        I32Add,
        LocalSet(s),
        End,
        LocalGet(left),
        I32Const(7),
        I32And,
        LocalSet(left),
        End,
        // Step over the characters before it.
        Loop(BlockType::Empty),
        LocalGet(s),
        I32Load8U(BYTES),
        LocalTee(byte),
        // more = the bytes after the first of this character
        I32Const(0xc0),
        I32GeU,
        LocalGet(byte),
        I32Const(0xe0),
        I32GeU,
        I32Add,
        LocalGet(byte),
        I32Const(0xf0),
        I32GeU,
        I32Add,
        LocalSet(more),
        LocalGet(left),
        If(BlockType::Empty),
        LocalGet(s),
        LocalGet(more),
        I32Add,
        I32Const(1),
        I32Add,
        LocalSet(s),
        LocalGet(left),
        I32Const(1),
        I32Sub,
        LocalSet(left),
        Br(1),
        End,
        End,
        LocalGet(more),
        I32Eqz,
        If(BlockType::Empty),
        LocalGet(byte),
        Return,
        End,
        // The first byte gives its low bits, each after it six.
        LocalGet(byte),
        I32Const(0x3f),
        LocalGet(more),
        I32ShrU,
        I32And,
        LocalSet(value),
        Loop(BlockType::Empty),
        LocalGet(s),
        I32Const(1),
        I32Add,
        LocalTee(s),
        I32Load8U(BYTES),
        I32Const(0x3f),
        I32And,
        LocalGet(value),
        I32Const(6),
        I32Shl,
        I32Or,
        LocalSet(value),
        LocalGet(more),
        I32Const(1),
        I32Sub,
        LocalTee(more),
        BrIf(0),
        End,
        LocalGet(value),
    ];
    Routine {
        params: vec![ValType::I32, ValType::I64],
        results: vec![ValType::I32],
        locals: vec![ValType::I32; 5],
        code,
    }
}

/// `char_from_int(number)`: the character with that number, or -1 when
/// there is none.
pub(super) fn char_from_int() -> Routine {
    use WasmInst::*;
    let number = 0;
    Routine {
        params: vec![ValType::I64],
        results: vec![ValType::I32],
        locals: vec![],
        code: vec![
            LocalGet(number),
            I32WrapI64,
            I32Const(-1),
            LocalGet(number),
            I64Const(0x10_ffff),
            I64LeU,
            // The numbers from d800 to dfff are halves of others.
            LocalGet(number),
            I64Const(11),
            I64ShrU,
            I64Const(0xd800 >> 11),
            I64Ne,
            I32And,
            Select,
        ],
    }
}
