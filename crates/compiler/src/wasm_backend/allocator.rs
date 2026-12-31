//! The heap of a module that brings its own memory.
//!
//! Blocks are powers of two. The first sixteen bytes of one are its
//! header: the link to the next free block of its size at 0, and the
//! power at 8. A free block goes on the list of its size, and a new one is
//! cut from the end of the heap, which grows with the memory.

use super::control_flow::Code;
use super::repr::at;
use wasm_encoder::{BlockType, Instruction as WasmInst, ValType};

/// Bytes the free lists take, one address per power of two.
pub(super) const FREE_LISTS_SIZE: usize = 32 * 4;

const HEADER: i32 = 16;
const POWER_AT: u32 = 8;
const SMALLEST_POWER: i32 = 5;
const PAGE_BITS: i32 = 16;

/// Where the allocator finds its state.
#[derive(Clone, Copy)]
pub(super) struct Heap {
    /// Address of the free lists.
    pub free_lists: u32,
    /// Global holding the end of the last block cut.
    pub end_global: u32,
}

/// A function of the runtime a module brings: its body, and its locals
/// after the parameters.
pub(super) struct Routine {
    pub params: Vec<ValType>,
    pub results: Vec<ValType>,
    pub locals: Vec<ValType>,
    pub code: Code,
}

impl Heap {
    /// `malloc(size) -> address` of zeroed memory.
    pub(super) fn malloc(self) -> Routine {
        use WasmInst::*;
        let (size, power, block, end) = (0, 1, 2, 3);
        let mut code = vec![
            // power = the bits needed for size + HEADER, at least the smallest
            LocalGet(size),
            I32Const(HEADER - 1),
            I32Add,
            LocalTee(end),
            LocalGet(size),
            I32LtU,
            If(BlockType::Empty),
            Unreachable,
            End,
            I32Const(32),
            LocalGet(end),
            I32Clz,
            I32Sub,
            LocalTee(power),
            I32Const(SMALLEST_POWER),
            I32LtU,
            If(BlockType::Empty),
            I32Const(SMALLEST_POWER),
            LocalSet(power),
            End,
            LocalGet(power),
            I32Const(31),
            I32GtU,
            If(BlockType::Empty),
            Unreachable,
            End,
            // A free block of this size, if there is one, is cleared.
        ];
        self.push_list(&mut code, power);
        code.extend([
            I32Load(at(self.free_lists)),
            LocalTee(block),
            If(BlockType::Empty),
        ]);
        self.push_list(&mut code, power);
        code.extend([
            LocalGet(block),
            I32Load(at(0)),
            I32Store(at(self.free_lists)),
            LocalGet(block),
            I32Const(HEADER),
            I32Add,
            I32Const(0),
            I32Const(1),
            LocalGet(power),
            I32Shl,
            I32Const(HEADER),
            I32Sub,
            MemoryFill(0),
            Else,
            // Else the heap grows by one block; new memory is zero.
            GlobalGet(self.end_global),
            LocalTee(block),
            I32Const(1),
            LocalGet(power),
            I32Shl,
            I32Add,
            LocalTee(end),
            LocalGet(block),
            I32LtU,
            If(BlockType::Empty),
            Unreachable,
            End,
            LocalGet(end),
            I32Const(1),
            I32Sub,
            I32Const(PAGE_BITS),
            I32ShrU,
            I32Const(1),
            I32Add,
            MemorySize(0),
            I32Sub,
            LocalTee(size),
            I32Const(0),
            I32GtS,
            If(BlockType::Empty),
            LocalGet(size),
            MemoryGrow(0),
            I32Const(-1),
            I32Eq,
            If(BlockType::Empty),
            Unreachable,
            End,
            End,
            LocalGet(end),
            GlobalSet(self.end_global),
            LocalGet(block),
            LocalGet(power),
            I32Store(at(POWER_AT)),
            End,
            LocalGet(block),
            I32Const(HEADER),
            I32Add,
        ]);
        Routine {
            params: vec![ValType::I32],
            results: vec![ValType::I32],
            locals: vec![ValType::I32; 3],
            code,
        }
    }

    /// `free(address)`; address zero is ignored.
    pub(super) fn free(self) -> Routine {
        use WasmInst::*;
        let (address, power) = (0, 1);
        let mut code = vec![LocalGet(address), I32Eqz, If(BlockType::Empty), Return, End];
        code.extend([
            LocalGet(address),
            I32Const(HEADER),
            I32Sub,
            LocalTee(address),
            I32Load(at(POWER_AT)),
            LocalSet(power),
            LocalGet(address),
        ]);
        self.push_list(&mut code, power);
        code.extend([I32Load(at(self.free_lists)), I32Store(at(0))]);
        self.push_list(&mut code, power);
        code.extend([LocalGet(address), I32Store(at(self.free_lists))]);
        Routine {
            params: vec![ValType::I32],
            results: vec![],
            locals: vec![ValType::I32],
            code,
        }
    }

    /// `realloc(address, size) -> address`, calling the two above by their
    /// function indices.
    pub(super) fn realloc(self, malloc: u32, free: u32) -> Routine {
        use WasmInst::*;
        let (address, size, room, moved) = (0, 1, 2, 3);
        Routine {
            params: vec![ValType::I32; 2],
            results: vec![ValType::I32],
            locals: vec![ValType::I32; 2],
            code: vec![
                LocalGet(address),
                I32Eqz,
                If(BlockType::Empty),
                LocalGet(size),
                Call(malloc),
                Return,
                End,
                I32Const(1),
                LocalGet(address),
                I32Const(HEADER),
                I32Sub,
                I32Load(at(POWER_AT)),
                I32Shl,
                I32Const(HEADER),
                I32Sub,
                LocalTee(room),
                LocalGet(size),
                I32GeU,
                If(BlockType::Empty),
                LocalGet(address),
                Return,
                End,
                LocalGet(size),
                Call(malloc),
                LocalTee(moved),
                LocalGet(address),
                LocalGet(room),
                MemoryCopy {
                    src_mem: 0,
                    dst_mem: 0,
                },
                LocalGet(address),
                Call(free),
                LocalGet(moved),
            ],
        }
    }

    /// The offset of the list for `power` from the first one.
    fn push_list(self, code: &mut Code, power: u32) {
        code.extend([
            WasmInst::LocalGet(power),
            WasmInst::I32Const(2),
            WasmInst::I32Shl,
        ]);
    }
}
