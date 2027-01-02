//! The code of one function.
//!
//! A scalar lives in a local of its own type, and a constant is written
//! where it is used. An aggregate is the address of its bytes. Those a
//! function makes have storage in its frame, a block per definition taken
//! from the stack in linear memory on the way in and given back on the way
//! out. [`AggregateStorage`] says where a value needs a block rather than
//! the address of another's.

use super::control_flow::{self, BlockCode, Code, Exit, Shape};
use super::emit_vector_binary;
use super::program::{Linker, STACK_POINTER, Signature, carried};
use super::repr::{self, BOOL, I32, I64, Repr, by_address, convert, int_constant, load, store};
use super::{Result, WasmEmitError};
use crate::aggregate_storage::AggregateStorage;
use crate::hir::{
    AtomicOp, BinaryOp, CastOp, HirCallable, HirConstant, HirFunction, HirId, HirInstruction,
    HirTerminator, HirType, HirValueKind, IdHashMap, IdHashSet, Intrinsic, UnaryOp,
    VectorMinMaxKind, VectorUnaryKind,
};
use crate::string_intrinsics::{
    STRING_CHAR, STRING_CHAR_COUNT, STRING_SLICE, can_fail, is_string_intrinsic,
};
use crate::value_layout::{align_of_hir_ty, size_of_hir_ty, struct_layout, union_layout};
use wasm_encoder::{Instruction as WasmInst, ValType};

/// The largest aggregate copied and cleared a word at a time.
const INLINE_BYTES: usize = 64;

/// A function with its calls numbered by [`Linker`] slot.
pub(super) struct Compiled {
    pub signature: Signature,
    /// The locals after the parameters.
    pub locals: Vec<ValType>,
    pub code: Code,
    /// The functions of the program it calls.
    pub calls: Vec<HirId>,
}

pub(super) fn compile<'m>(linker: &mut Linker<'m>, func: &'m HirFunction) -> Result<Compiled> {
    let signature = Signature::of(func)?;
    let shape = Shape::of(func)?;
    let mut body = Body::new(linker, func, signature)?;
    let mut code = Code::new();
    shape.emit(&mut code, &mut body)?;
    if body.returns_frame_block() {
        return Err(WasmEmitError::Unsupported(
            "the address of a stack slot as a result".into(),
        ));
    }
    Ok(body.finish(code))
}

struct Body<'l, 'm> {
    linker: &'l mut Linker<'m>,
    func: &'m HirFunction,
    signature: Signature,
    params: u32,
    locals: Vec<ValType>,
    /// Types of the values that are not in the function's value table.
    unlisted: IdHashMap<HirId, &'m HirType>,
    /// The local of each value held in one.
    held: IdHashMap<HirId, (u32, Repr)>,
    /// Frame offsets of the values that are the address of a frame block.
    blocks: IdHashMap<HirId, u32>,
    /// Values that are another one under a new name.
    aliases: IdHashMap<HirId, HirId>,
    frame: Option<u32>,
    frame_size: u32,
    /// Runs once the frame is taken, before the body.
    entry: Code,
    /// Scratch locals by type and position.
    scratch: Vec<(ValType, u32, u32)>,
    storage: AggregateStorage,
    calls: Vec<HirId>,
}

impl<'l, 'm> Body<'l, 'm> {
    fn new(
        linker: &'l mut Linker<'m>,
        func: &'m HirFunction,
        signature: Signature,
    ) -> Result<Self> {
        let first = signature.destination.is_some() as u32;
        let mut unlisted = IdHashMap::default();
        let mut held = IdHashMap::default();
        for (i, param) in func.signature.params.iter().enumerate() {
            unlisted.insert(param.id, &param.ty);
            held.insert(param.id, (first + i as u32, signature.params[i]));
        }
        for (id, value) in &func.values {
            if let HirValueKind::Parameter(i) = value.kind {
                let repr = *signature
                    .params
                    .get(i as usize)
                    .ok_or(WasmEmitError::UnknownValue(*id))?;
                held.insert(*id, (first + i, repr));
            }
        }
        for phi in func.blocks.values().flat_map(|b| &b.phis) {
            unlisted.insert(phi.result, &phi.ty);
        }
        let params = first + signature.params.len() as u32;
        let mut body = Self {
            linker,
            func,
            signature,
            params,
            locals: Vec::new(),
            unlisted,
            held,
            blocks: IdHashMap::default(),
            aliases: IdHashMap::default(),
            frame: None,
            frame_size: 0,
            entry: Code::new(),
            scratch: Vec::new(),
            storage: AggregateStorage::of(func),
            calls: Vec::new(),
        };
        // A back edge writes the phi of a block already written, so every
        // phi with storage of its own has it from the start.
        for phi in func.blocks.values().flat_map(|b| &b.phis) {
            if body.owns_storage(phi.result, &phi.ty) {
                let block = body.new_block(size_of_hir_ty(&phi.ty), align_of_hir_ty(&phi.ty));
                body.blocks.insert(phi.result, block);
            }
        }
        Ok(body)
    }

    /// Put the frame around `code`, now that its size is known.
    fn finish(mut self, code: Code) -> Compiled {
        let mut out = Code::with_capacity(code.len() + 16);
        let size = self.frame_size.next_multiple_of(16);
        if let Some(frame) = self.frame {
            self.linker.check_stack(&mut out, size);
            out.extend([
                WasmInst::GlobalGet(STACK_POINTER),
                WasmInst::I32Const(size as i32),
                WasmInst::I32Sub,
                WasmInst::LocalTee(frame),
                WasmInst::GlobalSet(STACK_POINTER),
            ]);
        }
        out.append(&mut self.entry);
        for inst in code {
            // `leave` marks where the frame goes back.
            match (inst, self.frame) {
                (WasmInst::Nop, None) => {}
                (WasmInst::Nop, Some(frame)) => out.extend([
                    WasmInst::LocalGet(frame),
                    WasmInst::I32Const(size as i32),
                    WasmInst::I32Add,
                    WasmInst::GlobalSet(STACK_POINTER),
                ]),
                (inst, _) => out.push(inst),
            }
        }
        Compiled {
            signature: self.signature,
            locals: self.locals,
            code: out,
            calls: self.calls,
        }
    }

    // ----- values -----

    fn type_of(&self, id: HirId) -> Result<&'m HirType> {
        let func = self.func;
        match func.values.get(&id) {
            Some(value) => Ok(&value.ty),
            None => self
                .unlisted
                .get(&id)
                .copied()
                .ok_or(WasmEmitError::UnknownValue(id)),
        }
    }

    fn new_local(&mut self, ty: ValType) -> u32 {
        self.locals.push(ty);
        self.params + self.locals.len() as u32 - 1
    }

    /// The `nth` scratch local of type `ty`, good until the next use of it.
    fn scratch(&mut self, ty: ValType, nth: u32) -> u32 {
        if let Some((.., local)) = self.scratch.iter().find(|(t, n, _)| *t == ty && *n == nth) {
            return *local;
        }
        let local = self.new_local(ty);
        self.scratch.push((ty, nth, local));
        local
    }

    fn local_of(&mut self, id: HirId) -> Result<(u32, Repr)> {
        if let Some(held) = self.held.get(&id) {
            return Ok(*held);
        }
        let repr = Repr::of(self.type_of(id)?)?;
        let local = self.new_local(repr.val_type());
        self.held.insert(id, (local, repr));
        Ok((local, repr))
    }

    /// Give `id` the value on the stack, held as `from`.
    fn define(&mut self, out: &mut Code, id: HirId, from: Repr) -> Result<()> {
        let (local, repr) = self.local_of(id)?;
        convert(out, from, repr)?;
        out.push(WasmInst::LocalSet(local));
        Ok(())
    }

    fn push(&mut self, out: &mut Code, id: HirId) -> Result<Repr> {
        let mut id = id;
        while let Some(same) = self.aliases.get(&id) {
            id = *same;
        }
        if let Some(block) = self.blocks.get(&id).copied() {
            self.push_block(out, block);
            return Ok(Repr::Address);
        }
        if let Some((local, repr)) = self.held.get(&id) {
            out.push(WasmInst::LocalGet(*local));
            return Ok(*repr);
        }
        let func = self.func;
        match func.values.get(&id).map(|value| (&value.kind, &value.ty)) {
            Some((HirValueKind::Constant(c), ty)) => self.push_constant(out, id, c, ty),
            Some((HirValueKind::Global(global), _)) => {
                let address = self.linker.global_address(*global)?;
                out.push(WasmInst::I32Const(address as i32));
                Ok(Repr::Address)
            }
            Some((HirValueKind::Undef, ty)) if by_address(ty) => {
                // An undefined aggregate is storage of zeros.
                let size = size_of_hir_ty(ty);
                let block = self.new_block(size, align_of_hir_ty(ty));
                self.blocks.insert(id, block);
                let mut entry = std::mem::take(&mut self.entry);
                self.push_block(&mut entry, block);
                self.clear(&mut entry, size);
                self.entry = entry;
                self.push_block(out, block);
                Ok(Repr::Address)
            }
            Some((HirValueKind::Undef, ty)) => {
                let repr = Repr::of(ty)?;
                push_zero(out, repr);
                Ok(repr)
            }
            _ => {
                let (local, repr) = self.local_of(id)?;
                out.push(WasmInst::LocalGet(local));
                Ok(repr)
            }
        }
    }

    fn push_as(&mut self, out: &mut Code, id: HirId, want: Repr) -> Result<()> {
        let repr = self.push(out, id)?;
        convert(out, repr, want)
    }

    fn push_address(&mut self, out: &mut Code, id: HirId) -> Result<()> {
        self.push_as(out, id, Repr::Address)
    }

    /// Push a count of bytes. One past the address space becomes the
    /// largest there is, which no memory holds, rather than its low half.
    fn push_size(&mut self, out: &mut Code, id: HirId) -> Result<()> {
        const MOST: i64 = u32::MAX as i64;
        let repr = self.push(out, id)?;
        if repr.val_type() != ValType::I64 {
            return convert(out, repr, Repr::Address);
        }
        let size = self.scratch(ValType::I64, 0);
        out.extend([
            WasmInst::LocalTee(size),
            WasmInst::I64Const(MOST),
            WasmInst::LocalGet(size),
            WasmInst::I64Const(MOST),
            WasmInst::I64LtU,
            WasmInst::Select,
            WasmInst::I32WrapI64,
        ]);
        Ok(())
    }

    /// Push an `i32` that is not zero when `id` is true.
    fn push_condition(&mut self, out: &mut Code, id: HirId) -> Result<()> {
        match self.push(out, id)? {
            Repr::Int { bits: 64, .. } => out.extend([WasmInst::I64Const(0), WasmInst::I64Ne]),
            Repr::Int { .. } | Repr::Address => {}
            other => {
                return Err(WasmEmitError::Unsupported(format!(
                    "a condition held as {other:?}"
                )));
            }
        }
        Ok(())
    }

    /// Push a number for arithmetic in `want`, a float when the other side
    /// is one.
    fn push_number(&mut self, out: &mut Code, id: HirId, want: Repr) -> Result<()> {
        let from = self.push(out, id)?;
        match from {
            Repr::Int { signed, .. } if want.is_float() => {
                repr::int_to_float(out, from, signed, want)
            }
            _ => convert(out, from, want),
        }
    }

    fn push_constant(
        &mut self,
        out: &mut Code,
        id: HirId,
        constant: &HirConstant,
        ty: &HirType,
    ) -> Result<Repr> {
        if by_address(ty) {
            if matches!(constant, HirConstant::Null(_)) {
                out.push(WasmInst::I32Const(0));
                return Ok(Repr::Address);
            }
            let mut bytes = vec![0u8; size_of_hir_ty(ty)];
            self.linker.encode(constant, ty, &mut bytes)?;
            let align = align_of_hir_ty(ty);
            if let Some(address) = self.linker.constant_address(&bytes, align) {
                let (local, _) = self.local_of(id)?;
                self.entry.push(WasmInst::I32Const(address as i32));
                self.entry.push(WasmInst::LocalSet(local));
                out.push(WasmInst::LocalGet(local));
                return Ok(Repr::Address);
            }
            // Its bytes are written into the frame.
            let block = self.new_block(bytes.len(), align);
            self.blocks.insert(id, block);
            let mut entry = std::mem::take(&mut self.entry);
            self.push_block(&mut entry, block);
            self.clear(&mut entry, bytes.len());
            for (i, word) in bytes.chunks(8).enumerate() {
                if word.iter().all(|b| *b == 0) {
                    continue;
                }
                for (at, repr) in words(word.len()) {
                    let size = repr.bits() as usize / 8;
                    let mut value = [0u8; 8];
                    value[..size].copy_from_slice(&word[at as usize..at as usize + size]);
                    let value = i64::from_le_bytes(value);
                    self.push_block(&mut entry, block + 8 * i as u32 + at);
                    entry.push(if size == 8 {
                        WasmInst::I64Const(value)
                    } else {
                        WasmInst::I32Const(value as i32)
                    });
                    store(&mut entry, repr, 0);
                }
            }
            self.entry = entry;
            self.push_block(out, block);
            return Ok(Repr::Address);
        }
        let repr = Repr::of(ty)?;
        match (constant, carried(ty)) {
            (HirConstant::Struct(fields), Some(field)) if fields.len() == 1 => {
                return self.push_constant(out, id, &fields[0], field);
            }
            _ => {}
        }
        let address = match constant {
            HirConstant::String(text) => self
                .linker
                .string_address(&text.resolve_global().unwrap_or_default())?,
            HirConstant::VTable(vtable) => self.linker.vtable_address(vtable)?,
            HirConstant::SymbolAddress { name, .. } => {
                return Err(WasmEmitError::Unsupported(format!(
                    "the address of the runtime symbol {}",
                    name.resolve_global().unwrap_or_default()
                )));
            }
            number => {
                if !repr::push_number(out, number, repr)? {
                    return Err(WasmEmitError::Unsupported(format!(
                        "the constant {number:?} of type {ty:?}"
                    )));
                }
                return Ok(repr);
            }
        };
        out.push(WasmInst::I32Const(address as i32));
        convert(out, Repr::Address, repr)?;
        Ok(repr)
    }

    fn kind_of(&self, id: HirId) -> Option<&'m HirValueKind> {
        let func = self.func;
        func.values.get(&id).map(|value| &value.kind)
    }

    fn const_int(&self, id: HirId) -> Option<i64> {
        match self.kind_of(id)? {
            HirValueKind::Constant(c) => int_constant(c),
            _ => None,
        }
    }

    // ----- memory -----

    /// A block of the frame, as its offset.
    fn new_block(&mut self, size: usize, align: usize) -> u32 {
        if self.frame.is_none() {
            self.frame = Some(self.new_local(ValType::I32));
        }
        let align = align.clamp(8, 16) as u32;
        let at = self.frame_size.next_multiple_of(align);
        self.frame_size = at + size.max(1) as u32;
        at
    }

    fn push_block(&self, out: &mut Code, block: u32) {
        // A block exists only once the frame does.
        out.push(WasmInst::LocalGet(self.frame.unwrap_or_default()));
        push_offset(out, block);
    }

    /// Copy `size` bytes; the destination and the source are on the stack.
    fn copy(&mut self, out: &mut Code, size: usize) {
        if size > INLINE_BYTES {
            out.push(WasmInst::I32Const(size as i32));
            out.push(WasmInst::MemoryCopy {
                src_mem: 0,
                dst_mem: 0,
            });
            return;
        }
        let to = self.scratch(ValType::I32, 0);
        let from = self.scratch(ValType::I32, 1);
        out.push(WasmInst::LocalSet(from));
        out.push(WasmInst::LocalSet(to));
        for (at, repr) in words(size) {
            out.push(WasmInst::LocalGet(to));
            out.push(WasmInst::LocalGet(from));
            load(out, repr, at);
            store(out, repr, at);
        }
    }

    /// Copy the `size` bytes of the aggregate `value` to the address on the
    /// stack. A null one has none to read, and clears them.
    fn copy_value(&mut self, out: &mut Code, value: HirId, size: usize) -> Result<()> {
        if let Some(HirValueKind::Constant(HirConstant::Null(_))) = self.kind_of(value) {
            self.clear(out, size);
            return Ok(());
        }
        self.push_address(out, value)?;
        self.copy(out, size);
        Ok(())
    }

    /// Clear `size` bytes at the address on the stack.
    fn clear(&mut self, out: &mut Code, size: usize) {
        if size > INLINE_BYTES {
            out.push(WasmInst::I32Const(0));
            out.push(WasmInst::I32Const(size as i32));
            out.push(WasmInst::MemoryFill(0));
            return;
        }
        let to = self.scratch(ValType::I32, 0);
        out.push(WasmInst::LocalSet(to));
        for (at, repr) in words(size) {
            out.push(WasmInst::LocalGet(to));
            push_zero(out, repr);
            store(out, repr, at);
        }
    }

    /// Write `value` to the address on the stack, as a value of type `ty`.
    fn write(&mut self, out: &mut Code, value: HirId, ty: &HirType) -> Result<()> {
        if *ty == HirType::Void {
            out.push(WasmInst::Drop);
        } else if by_address(ty) {
            self.copy_value(out, value, size_of_hir_ty(ty))?;
        } else {
            let repr = Repr::of(ty)?;
            self.push_as(out, value, repr)?;
            store(out, repr, 0);
        }
        Ok(())
    }

    /// Give `result` a value of type `ty` read from the address on the
    /// stack.
    fn read(&mut self, out: &mut Code, result: HirId, ty: &HirType) -> Result<()> {
        if by_address(ty) {
            // The bytes are copied: the memory may change under the value.
            let size = size_of_hir_ty(ty);
            let source = self.scratch(ValType::I32, 2);
            out.push(WasmInst::LocalSet(source));
            let block = self.new_block(size, align_of_hir_ty(ty));
            self.push_block(out, block);
            out.push(WasmInst::LocalGet(source));
            self.copy(out, size);
            self.blocks.insert(result, block);
            return Ok(());
        }
        let repr = Repr::of(ty)?;
        load(out, repr, 0);
        self.define(out, result, repr)
    }

    /// Whether the phi `id` has a block of its own, which the edges into it
    /// fill, rather than the address of the value it takes.
    fn owns_storage(&self, id: HirId, ty: &HirType) -> bool {
        matches!(ty, HirType::Union(_)) || self.storage.copied_phis.contains(&id)
    }

    /// Where `indices` lead inside a value of type `ty`, and the type
    /// there. The payload of a union has the type the reader gives it.
    fn field(&self, ty: &HirType, indices: &[u32], leaf: &HirType) -> Result<(u32, HirType)> {
        let mut current = match ty {
            HirType::Ptr(inner) => HirType::clone(inner),
            HirType::Ref { pointee, .. } => HirType::clone(pointee),
            other => other.clone(),
        };
        let mut offset = 0usize;
        for (i, index) in indices.iter().enumerate() {
            let last = i + 1 == indices.len();
            let index = *index as usize;
            current = match &current {
                HirType::Struct(s) if index < s.fields.len() => {
                    offset += struct_layout(s).offsets[index];
                    s.fields[index].clone()
                }
                HirType::Array(element, _) => {
                    offset += index * size_of_hir_ty(element);
                    HirType::clone(element)
                }
                HirType::Union(u) if index == 0 => HirType::clone(&u.discriminant_type),
                HirType::Union(u) => {
                    offset += union_layout(u).payload_offset;
                    match u.variants.first() {
                        Some(variant) if !last => variant.ty.clone(),
                        _ => leaf.clone(),
                    }
                }
                other => {
                    return Err(WasmEmitError::Unsupported(format!(
                        "field {index} of a value of type {other:?}"
                    )));
                }
            };
        }
        Ok((offset as u32, current))
    }

    // ----- instructions -----

    fn instruction(&mut self, out: &mut Code, inst: &'m HirInstruction) -> Result<()> {
        match inst {
            HirInstruction::Binary {
                op,
                result,
                ty,
                left,
                right,
            } => self.binary(out, *op, *result, ty, *left, *right),
            HirInstruction::Unary {
                op,
                result,
                ty: _,
                operand,
            } => self.unary(out, *op, *result, *operand),
            HirInstruction::Cast {
                op,
                result,
                ty,
                operand,
            } => self.cast(out, *op, *result, ty, *operand),
            HirInstruction::Select {
                result,
                ty,
                condition,
                true_val,
                false_val,
            } => {
                let repr = Repr::of(ty)?;
                self.push_as(out, *true_val, repr)?;
                self.push_as(out, *false_val, repr)?;
                self.push_condition(out, *condition)?;
                out.push(WasmInst::Select);
                self.define(out, *result, repr)
            }
            HirInstruction::Move { result, source, .. }
            | HirInstruction::Copy { result, source, .. } => {
                let repr = self.push(out, *source)?;
                self.define(out, *result, repr)
            }

            HirInstruction::Alloca {
                result,
                ty,
                count,
                align,
            } => {
                let count = match count {
                    None => 1,
                    Some(count) => self.const_int(*count).ok_or_else(|| {
                        WasmEmitError::Unsupported(
                            "stack space for a count known only later".into(),
                        )
                    })?,
                };
                let size = size_of_hir_ty(ty) as i64 * count.max(1);
                if size > 1 << 16 {
                    return Err(WasmEmitError::Unsupported(format!(
                        "{size} bytes in one stack slot"
                    )));
                }
                let align = align_of_hir_ty(ty).max(*align as usize);
                let block = self.new_block(size as usize, align);
                self.blocks.insert(*result, block);
                Ok(())
            }
            HirInstruction::Load {
                result, ty, ptr, ..
            }
            | HirInstruction::Deref {
                result,
                ty,
                reference: ptr,
            } => {
                self.push_address(out, *ptr)?;
                self.read(out, *result, ty)
            }
            HirInstruction::Store { value, ptr, .. } => {
                let ty = self.type_of(*value)?;
                self.push_address(out, *ptr)?;
                self.write(out, *value, ty)
            }
            HirInstruction::GetElementPtr {
                result,
                ty,
                ptr,
                indices,
            } => self.element_address(out, *result, ty, *ptr, indices),
            HirInstruction::Atomic {
                op,
                result,
                ty,
                ptr,
                value,
                ..
            } => self.atomic(out, *op, *result, ty, *ptr, *value),
            // One thread runs the module.
            HirInstruction::Fence { .. }
            | HirInstruction::BeginLifetime { .. }
            | HirInstruction::EndLifetime { .. }
            | HirInstruction::LifetimeConstraint { .. } => Ok(()),

            HirInstruction::ExtractValue {
                result,
                ty,
                aggregate,
                indices,
            } => {
                let held = self.type_of(*aggregate)?;
                if carried(held).is_some() {
                    let repr = self.push(out, *aggregate)?;
                    return self.define(out, *result, repr);
                }
                let (offset, field) = self.field(held, indices, ty)?;
                self.push_address(out, *aggregate)?;
                if by_address(&field) {
                    push_offset(out, offset);
                    return self.define(out, *result, Repr::Address);
                }
                let repr = Repr::of(&field)?;
                load(out, repr, offset);
                self.define(out, *result, repr)
            }
            HirInstruction::InsertValue {
                result,
                aggregate,
                value,
                indices,
                ..
            } => self.insert(out, *result, *aggregate, *value, indices),

            HirInstruction::CreateUnion {
                result,
                union_ty,
                variant_index,
                value,
            } => {
                let HirType::Union(u) = union_ty else {
                    return Err(WasmEmitError::Unsupported(
                        "a union of no union type".into(),
                    ));
                };
                let variant = u.variants.get(*variant_index as usize).ok_or_else(|| {
                    WasmEmitError::Unsupported(format!("variant {variant_index} of a union"))
                })?;
                let layout = union_layout(u);
                let block = self.new_block(layout.size, layout.align);
                self.push_block(out, block);
                self.clear(out, layout.size);
                if !u.is_c_union {
                    let repr = Repr::of(&u.discriminant_type)?;
                    self.push_block(out, block);
                    let tag = HirConstant::U64(variant.discriminant);
                    repr::push_number(out, &tag, repr)?;
                    store(out, repr, 0);
                }
                if variant.ty != HirType::Void {
                    self.push_block(out, block + layout.payload_offset as u32);
                    self.write(out, *value, &variant.ty)?;
                }
                self.blocks.insert(*result, block);
                Ok(())
            }
            HirInstruction::GetUnionDiscriminant { result, union_val } => {
                let u = self.union_of(*union_val)?;
                if u.is_c_union {
                    return Err(WasmEmitError::Unsupported(
                        "the tag of a union without one".into(),
                    ));
                }
                let repr = Repr::of(&u.discriminant_type)?;
                self.push_address(out, *union_val)?;
                load(out, repr, 0);
                self.define(out, *result, repr)
            }
            HirInstruction::ExtractUnionValue {
                result,
                ty,
                union_val,
                ..
            } => {
                let offset = union_layout(self.union_of(*union_val)?).payload_offset as u32;
                self.push_address(out, *union_val)?;
                if by_address(ty) {
                    push_offset(out, offset);
                    return self.define(out, *result, Repr::Address);
                }
                let repr = Repr::of(ty)?;
                load(out, repr, offset);
                self.define(out, *result, repr)
            }

            HirInstruction::CreateTraitObject {
                result,
                data_ptr,
                vtable_id,
                ..
            } => {
                let mut data = Code::new();
                self.push_address(&mut data, *data_ptr)?;
                self.trait_object(out, *result, data, *vtable_id)
            }
            HirInstruction::UpcastTraitObject {
                result,
                sub_trait_object,
                super_vtable_id,
                ..
            } => {
                let mut data = Code::new();
                self.push_address(&mut data, *sub_trait_object)?;
                load(&mut data, Repr::Address, 0);
                self.trait_object(out, *result, data, *super_vtable_id)
            }
            HirInstruction::TraitMethodCall {
                result,
                trait_object,
                method_index,
                args,
                return_ty,
                ..
            } => {
                let word = crate::target_pointer_size() as u32;
                let mut first = Code::new();
                self.push_address(&mut first, *trait_object)?;
                load(&mut first, Repr::Address, 0);
                let mut target = Code::new();
                self.push_address(&mut target, *trait_object)?;
                load(&mut target, Repr::Address, word);
                load(&mut target, Repr::Address, *method_index as u32 * word);
                self.call_through(out, *result, target, Some(first), args, return_ty)
            }
            HirInstruction::CreateClosure {
                result,
                function,
                captures,
                ..
            } => {
                if !captures.is_empty() {
                    return Err(WasmEmitError::Unsupported("a closure that captures".into()));
                }
                let address = self.linker.function_address(*function)?;
                out.push(WasmInst::I32Const(address as i32));
                self.define(out, *result, Repr::Address)
            }
            HirInstruction::CallClosure {
                result,
                closure,
                args,
            } => {
                let returns = self.result_type(*result)?;
                let mut target = Code::new();
                self.push_address(&mut target, *closure)?;
                self.call_through(out, *result, target, None, args, returns)
            }
            HirInstruction::IndirectCall {
                result,
                func_ptr,
                args,
                return_ty,
            } => {
                let mut target = Code::new();
                self.push_address(&mut target, *func_ptr)?;
                self.call_through(out, *result, target, None, args, return_ty)
            }
            HirInstruction::Call {
                result,
                callee,
                args,
                type_args,
                ..
            } => self.call(out, *result, callee, args, type_args),

            HirInstruction::AsyncSaveSlot { frame, slot, value } => {
                self.push_address(out, *frame)?;
                let repr = self.push(out, *value)?;
                repr::to_bits(out, repr)?;
                store(out, I64, slot * 8);
                Ok(())
            }
            HirInstruction::AsyncLoadSlot {
                result,
                ty,
                frame,
                slot,
            } => {
                let repr = Repr::of(ty)?;
                self.push_address(out, *frame)?;
                load(out, I64, slot * 8);
                repr::from_bits(out, repr)?;
                self.define(out, *result, repr)
            }

            HirInstruction::VectorLoad {
                result, ty, ptr, ..
            } => {
                let repr = vector(ty)?;
                self.push_address(out, *ptr)?;
                load(out, repr, 0);
                self.define(out, *result, repr)
            }
            HirInstruction::VectorStore { value, ptr, .. } => {
                self.push_address(out, *ptr)?;
                self.push_as(out, *value, Repr::V128)?;
                store(out, Repr::V128, 0);
                Ok(())
            }
            HirInstruction::VectorSplat { result, ty, scalar } => {
                let lane = Repr::of(lane_type(ty)?)?;
                vector(ty)?;
                self.push_as(out, *scalar, lane)?;
                out.push(splat(lane));
                self.define(out, *result, Repr::V128)
            }
            HirInstruction::VectorExtractLane {
                result,
                vector,
                lane,
                ..
            } => {
                let repr = Repr::of(lane_type(self.type_of(*vector)?)?)?;
                self.push_as(out, *vector, Repr::V128)?;
                out.push(extract_lane(repr, *lane));
                self.define(out, *result, repr)
            }
            HirInstruction::VectorInsertLane {
                result,
                ty,
                vector,
                scalar,
                lane,
            } => {
                let repr = Repr::of(lane_type(ty)?)?;
                self.push_as(out, *vector, Repr::V128)?;
                self.push_as(out, *scalar, repr)?;
                out.push(replace_lane(repr, *lane));
                self.define(out, *result, Repr::V128)
            }
            HirInstruction::VectorHorizontalReduce {
                result, vector, op, ..
            } => {
                let ty = self.type_of(*vector)?;
                let repr = Repr::of(lane_type(ty)?)?;
                let HirType::Vector(_, lanes) = ty else {
                    unreachable!("lane_type accepts vectors only")
                };
                self.push_as(out, *vector, Repr::V128)?;
                out.push(extract_lane(repr, 0));
                for lane in 1..*lanes as u8 {
                    self.push_as(out, *vector, Repr::V128)?;
                    out.push(extract_lane(repr, lane));
                    self.arithmetic(out, *op, repr)?;
                }
                self.define(out, *result, repr)
            }
            HirInstruction::VectorUnaryOp {
                result,
                ty,
                op,
                operand,
            } => {
                self.push_as(out, *operand, Repr::V128)?;
                out.push(vector_unary(*op, Repr::of(lane_type(ty)?)?)?);
                self.define(out, *result, Repr::V128)
            }
            HirInstruction::VectorMinMax {
                result,
                ty,
                op,
                left,
                right,
            } => {
                self.push_as(out, *left, Repr::V128)?;
                self.push_as(out, *right, Repr::V128)?;
                out.push(match (op, Repr::of(lane_type(ty)?)?) {
                    (VectorMinMaxKind::Min, Repr::F32) => WasmInst::F32x4Min,
                    (VectorMinMaxKind::Max, Repr::F32) => WasmInst::F32x4Max,
                    (VectorMinMaxKind::Min, Repr::F64) => WasmInst::F64x2Min,
                    (VectorMinMaxKind::Max, Repr::F64) => WasmInst::F64x2Max,
                    (_, lane) => {
                        return Err(WasmEmitError::Unsupported(format!(
                            "a lane-wise minimum or maximum of {lane:?}"
                        )));
                    }
                });
                self.define(out, *result, Repr::V128)
            }
            HirInstruction::VectorDot {
                result,
                acc,
                a,
                b,
                rhs_i7,
                rhs_unsigned,
            } => self.dot(out, *result, [*acc, *a, *b], *rhs_i7, *rhs_unsigned),

            other => Err(WasmEmitError::Unsupported(construct(other))),
        }
    }

    fn union_of(&self, id: HirId) -> Result<&'m crate::hir::HirUnionType> {
        match self.type_of(id)? {
            HirType::Union(u) => Ok(u),
            other => Err(WasmEmitError::Unsupported(format!(
                "the variant of a value of type {other:?}"
            ))),
        }
    }

    fn result_type(&self, result: Option<HirId>) -> Result<&'m HirType> {
        match result {
            Some(result) => self.type_of(result),
            None => Ok(&HirType::Void),
        }
    }

    fn trait_object(
        &mut self,
        out: &mut Code,
        result: HirId,
        data: Code,
        vtable: HirId,
    ) -> Result<()> {
        let word = crate::target_pointer_size();
        let block = self.new_block(2 * word, word);
        self.push_block(out, block);
        out.extend(data);
        store(out, Repr::Address, 0);
        self.push_block(out, block);
        // Lowering names the vtable by its value or by its global.
        if self.func.values.contains_key(&vtable) {
            self.push_address(out, vtable)?;
        } else {
            let address = self.linker.global_address(vtable)?;
            out.push(WasmInst::I32Const(address as i32));
        }
        store(out, Repr::Address, word as u32);
        self.blocks.insert(result, block);
        Ok(())
    }

    fn insert(
        &mut self,
        out: &mut Code,
        result: HirId,
        aggregate: HirId,
        value: HirId,
        indices: &[u32],
    ) -> Result<()> {
        let ty = self.type_of(aggregate)?;
        if carried(ty).is_some() {
            let repr = self.push(out, value)?;
            return self.define(out, result, repr);
        }
        let leaf = self.type_of(value)?;
        let (offset, field) = self.field(ty, indices, leaf)?;
        let base = self.kind_of(aggregate);
        // Nothing writes to a constant, and an undefined value has no bytes.
        let unwritable = matches!(base, Some(HirValueKind::Undef | HirValueKind::Constant(_)));
        if by_address(ty) && (unwritable || self.storage.copied_inserts.contains(&result)) {
            let size = size_of_hir_ty(ty);
            let block = self.new_block(size, align_of_hir_ty(ty));
            self.push_block(out, block);
            if let Some(HirValueKind::Undef) = base {
                self.clear(out, size);
            } else {
                self.copy_value(out, aggregate, size)?;
            }
            self.blocks.insert(result, block);
        } else {
            self.aliases.insert(result, aggregate);
        }
        self.push_address(out, result)?;
        push_offset(out, offset);
        self.write(out, value, &field)
    }

    fn element_address(
        &mut self,
        out: &mut Code,
        result: HirId,
        ty: &HirType,
        ptr: HirId,
        indices: &[HirId],
    ) -> Result<()> {
        self.push_address(out, ptr)?;
        let mut current = ty.clone();
        let mut offset = 0i64;
        for index in indices {
            let stride = match current.clone() {
                HirType::Ptr(inner) | HirType::Array(inner, _) => {
                    current = HirType::clone(&inner);
                    size_of_hir_ty(&inner).max(1)
                }
                HirType::Struct(s) => {
                    let field = self
                        .const_int(*index)
                        .filter(|i| (0..s.fields.len() as i64).contains(i))
                        .ok_or_else(|| {
                            WasmEmitError::Unsupported(
                                "the address of a struct field that is not a constant".into(),
                            )
                        })? as usize;
                    offset += struct_layout(&s).offsets[field] as i64;
                    current = s.fields[field].clone();
                    continue;
                }
                scalar => size_of_hir_ty(&scalar).max(1),
            } as i64;
            if let Some(index) = self.const_int(*index) {
                offset = offset.wrapping_add(index.wrapping_mul(stride));
                continue;
            }
            self.push_as(out, *index, I32)?;
            if stride != 1 {
                out.push(WasmInst::I32Const(stride as i32));
                out.push(WasmInst::I32Mul);
            }
            out.push(WasmInst::I32Add);
        }
        push_offset(out, offset as u32);
        self.define(out, result, Repr::Address)
    }

    fn atomic(
        &mut self,
        out: &mut Code,
        op: AtomicOp,
        result: HirId,
        ty: &HirType,
        ptr: HirId,
        value: Option<HirId>,
    ) -> Result<()> {
        let repr = Repr::of(ty)?;
        if op != AtomicOp::Store {
            self.push_address(out, ptr)?;
            load(out, repr, 0);
            self.define(out, result, repr)?;
        }
        let arithmetic = match op {
            AtomicOp::Load => return Ok(()),
            AtomicOp::Store | AtomicOp::Exchange => None,
            AtomicOp::Add => Some(BinaryOp::Add),
            AtomicOp::Sub => Some(BinaryOp::Sub),
            AtomicOp::And => Some(BinaryOp::And),
            AtomicOp::Or => Some(BinaryOp::Or),
            AtomicOp::Xor => Some(BinaryOp::Xor),
            AtomicOp::CompareExchange => {
                return Err(WasmEmitError::Unsupported(
                    "a compare and exchange, which names no expected value".into(),
                ));
            }
        };
        let value = value.ok_or_else(|| {
            WasmEmitError::Unsupported(format!("an atomic {op:?} without a value"))
        })?;
        self.push_address(out, ptr)?;
        if arithmetic.is_some() {
            self.push_as(out, result, repr)?;
        }
        self.push_as(out, value, repr)?;
        if let Some(op) = arithmetic {
            self.arithmetic(out, op, repr)?;
        }
        store(out, repr, 0);
        Ok(())
    }

    // ----- arithmetic -----

    fn binary(
        &mut self,
        out: &mut Code,
        op: BinaryOp,
        result: HirId,
        ty: &HirType,
        left: HirId,
        right: HirId,
    ) -> Result<()> {
        let left_ty = self.type_of(left)?;
        if let HirType::Vector(lane, _) = left_ty {
            self.push_as(out, left, Repr::V128)?;
            self.push_as(out, right, Repr::V128)?;
            match op {
                BinaryOp::And => out.push(WasmInst::V128And),
                BinaryOp::Or => out.push(WasmInst::V128Or),
                BinaryOp::Xor => out.push(WasmInst::V128Xor),
                _ => emit_vector_binary(out, op, lane)?,
            }
            return self.define(out, result, Repr::V128);
        }
        let (l, r) = (Repr::of(left_ty)?, Repr::of(self.type_of(right)?)?);
        let compares = compares(op);

        let wants_float = float_only(op) || (!compares && Repr::of(ty)?.is_float());
        let common = if l.is_float() || r.is_float() || wants_float {
            // The wider float of the two operands; an integer takes the
            // width of the float beside it.
            if l == Repr::F64 || r == Repr::F64 || !(l.is_float() || r.is_float()) {
                Repr::F64
            } else {
                Repr::F32
            }
        } else {
            let sign_of = if compares { l } else { Repr::of(ty)? };
            // A shift is as wide as what it shifts, whatever counts it.
            let shifts = matches!(op, BinaryOp::Shl | BinaryOp::Shr);
            Repr::Int {
                bits: if shifts {
                    l.bits()
                } else {
                    l.bits().max(r.bits())
                },
                signed: matches!(sign_of, Repr::Int { signed: true, .. }),
            }
        };
        self.push_number(out, left, common)?;
        self.push_number(out, right, common)?;
        self.arithmetic(out, op, common)?;
        self.define(out, result, if compares { BOOL } else { common })
    }

    /// `op` on two values held as `repr`. A comparison leaves a bool.
    fn arithmetic(&mut self, out: &mut Code, op: BinaryOp, repr: Repr) -> Result<()> {
        use BinaryOp as B;
        let unsupported =
            || WasmEmitError::Unsupported(format!("the operation {op:?} on {repr:?}"));
        let inst = match repr {
            Repr::F32 => match op {
                B::Add | B::FAdd => WasmInst::F32Add,
                B::Sub | B::FSub => WasmInst::F32Sub,
                B::Mul | B::FMul => WasmInst::F32Mul,
                B::Div | B::FDiv => WasmInst::F32Div,
                B::Eq | B::FEq => WasmInst::F32Eq,
                B::Ne | B::FNe => WasmInst::F32Ne,
                B::Lt | B::FLt => WasmInst::F32Lt,
                B::Le | B::FLe => WasmInst::F32Le,
                B::Gt | B::FGt => WasmInst::F32Gt,
                B::Ge | B::FGe => WasmInst::F32Ge,
                B::Rem | B::FRem => {
                    // The remainder of two `f32`s is itself an `f32`.
                    let right = self.scratch(ValType::F32, 0);
                    out.push(WasmInst::LocalSet(right));
                    out.push(WasmInst::F64PromoteF32);
                    out.push(WasmInst::LocalGet(right));
                    out.push(WasmInst::F64PromoteF32);
                    out.push(WasmInst::Call(self.linker.math("fmod", 2)?));
                    WasmInst::F32DemoteF64
                }
                _ => return Err(unsupported()),
            },
            Repr::F64 => match op {
                B::Add | B::FAdd => WasmInst::F64Add,
                B::Sub | B::FSub => WasmInst::F64Sub,
                B::Mul | B::FMul => WasmInst::F64Mul,
                B::Div | B::FDiv => WasmInst::F64Div,
                B::Eq | B::FEq => WasmInst::F64Eq,
                B::Ne | B::FNe => WasmInst::F64Ne,
                B::Lt | B::FLt => WasmInst::F64Lt,
                B::Le | B::FLe => WasmInst::F64Le,
                B::Gt | B::FGt => WasmInst::F64Gt,
                B::Ge | B::FGe => WasmInst::F64Ge,
                B::Rem | B::FRem => WasmInst::Call(self.linker.math("fmod", 2)?),
                _ => return Err(unsupported()),
            },
            Repr::V128 => return Err(unsupported()),
            Repr::Int { bits: 64, signed } => match (op, signed) {
                (B::Add, _) => WasmInst::I64Add,
                (B::Sub, _) => WasmInst::I64Sub,
                (B::Mul, _) => WasmInst::I64Mul,
                (B::Div, true) => WasmInst::I64DivS,
                (B::Div, false) => WasmInst::I64DivU,
                (B::Rem, true) => WasmInst::I64RemS,
                (B::Rem, false) => WasmInst::I64RemU,
                (B::And, _) => WasmInst::I64And,
                (B::Or, _) => WasmInst::I64Or,
                (B::Xor, _) => WasmInst::I64Xor,
                (B::Shl, _) => WasmInst::I64Shl,
                (B::Shr, true) => WasmInst::I64ShrS,
                (B::Shr, false) => WasmInst::I64ShrU,
                (B::Eq, _) => WasmInst::I64Eq,
                (B::Ne, _) => WasmInst::I64Ne,
                (B::Lt, true) => WasmInst::I64LtS,
                (B::Lt, false) => WasmInst::I64LtU,
                (B::Le, true) => WasmInst::I64LeS,
                (B::Le, false) => WasmInst::I64LeU,
                (B::Gt, true) => WasmInst::I64GtS,
                (B::Gt, false) => WasmInst::I64GtU,
                (B::Ge, true) => WasmInst::I64GeS,
                (B::Ge, false) => WasmInst::I64GeU,
                _ => return Err(unsupported()),
            },
            Repr::Int { .. } | Repr::Address => {
                let (bits, signed) = match repr {
                    Repr::Int { bits, signed } => (bits, signed),
                    _ => (32, false),
                };
                if bits < 32 && matches!(op, B::Shl | B::Shr) {
                    // WebAssembly takes the amount modulo 32.
                    out.push(WasmInst::I32Const(bits as i32 - 1));
                    out.push(WasmInst::I32And);
                }
                out.push(match (op, signed) {
                    (B::Add, _) => WasmInst::I32Add,
                    (B::Sub, _) => WasmInst::I32Sub,
                    (B::Mul, _) => WasmInst::I32Mul,
                    (B::Div, true) => WasmInst::I32DivS,
                    (B::Div, false) => WasmInst::I32DivU,
                    (B::Rem, true) => WasmInst::I32RemS,
                    (B::Rem, false) => WasmInst::I32RemU,
                    (B::And, _) => WasmInst::I32And,
                    (B::Or, _) => WasmInst::I32Or,
                    (B::Xor, _) => WasmInst::I32Xor,
                    (B::Shl, _) => WasmInst::I32Shl,
                    (B::Shr, true) => WasmInst::I32ShrS,
                    (B::Shr, false) => WasmInst::I32ShrU,
                    (B::Eq, _) => WasmInst::I32Eq,
                    (B::Ne, _) => WasmInst::I32Ne,
                    (B::Lt, true) => WasmInst::I32LtS,
                    (B::Lt, false) => WasmInst::I32LtU,
                    (B::Le, true) => WasmInst::I32LeS,
                    (B::Le, false) => WasmInst::I32LeU,
                    (B::Gt, true) => WasmInst::I32GtS,
                    (B::Gt, false) => WasmInst::I32GtU,
                    (B::Ge, true) => WasmInst::I32GeS,
                    (B::Ge, false) => WasmInst::I32GeU,
                    _ => return Err(unsupported()),
                });
                if !compares(op) {
                    repr::wrap(out, repr);
                }
                return Ok(());
            }
        };
        out.push(inst);
        Ok(())
    }

    fn unary(&mut self, out: &mut Code, op: UnaryOp, result: HirId, operand: HirId) -> Result<()> {
        let ty = self.type_of(operand)?;
        let mut value = Code::new();
        let repr = self.push(&mut value, operand)?;
        match (op, repr) {
            (UnaryOp::Neg | UnaryOp::FNeg, Repr::F32) => {
                out.extend(value);
                out.push(WasmInst::F32Neg);
            }
            (UnaryOp::Neg | UnaryOp::FNeg, Repr::F64) => {
                out.extend(value);
                out.push(WasmInst::F64Neg);
            }
            (UnaryOp::Neg, Repr::Int { .. }) => {
                push_zero(out, repr);
                out.extend(value);
                self.arithmetic(out, BinaryOp::Sub, repr)?;
            }
            (UnaryOp::Not, _) if *ty == HirType::Bool => {
                out.extend(value);
                out.push(WasmInst::I32Eqz);
            }
            (UnaryOp::Not, Repr::Int { bits, .. }) => {
                out.extend(value);
                out.push(if bits == 64 {
                    WasmInst::I64Const(-1)
                } else {
                    WasmInst::I32Const(-1)
                });
                self.arithmetic(out, BinaryOp::Xor, repr)?;
            }
            _ => {
                return Err(WasmEmitError::Unsupported(format!(
                    "the operation {op:?} on {ty:?}"
                )));
            }
        }
        self.define(out, result, repr)
    }

    fn cast(
        &mut self,
        out: &mut Code,
        op: CastOp,
        result: HirId,
        ty: &HirType,
        operand: HirId,
    ) -> Result<()> {
        let to = Repr::of(ty)?;
        let from = self.push(out, operand)?;
        // An integer read by the sign the cast names, not its type's.
        let reread = |out: &mut Code, signed: bool| -> Result<Repr> {
            let bits = match from {
                Repr::Int { bits, .. } => bits,
                Repr::Address => 32,
                _ => {
                    return Err(WasmEmitError::Unsupported(format!(
                        "the cast {op:?} of a value held as {from:?}"
                    )));
                }
            };
            let read = Repr::Int { bits, signed };
            convert(out, from, read)?;
            Ok(read)
        };
        match op {
            CastOp::ZExt | CastOp::SExt => {
                let read = reread(out, op == CastOp::SExt)?;
                convert(out, read, to)?;
            }
            CastOp::SiToFp | CastOp::UiToFp => {
                let signed = op == CastOp::SiToFp;
                let read = reread(out, signed)?;
                repr::int_to_float(out, read, signed, to)?;
            }
            CastOp::FpToSi | CastOp::FpToUi => {
                repr::float_to_int(out, from, op == CastOp::FpToSi, to)?;
            }
            CastOp::Trunc
            | CastOp::FpTrunc
            | CastOp::FpExt
            | CastOp::PtrToInt
            | CastOp::IntToPtr => convert(out, from, to)?,
            CastOp::Bitcast => match (from.val_type(), to.val_type()) {
                (ValType::F32, ValType::I32) => {
                    out.push(WasmInst::I32ReinterpretF32);
                    repr::wrap(out, to);
                }
                (ValType::F64, ValType::I64) => out.push(WasmInst::I64ReinterpretF64),
                (ValType::I32, ValType::F32) => out.push(WasmInst::F32ReinterpretI32),
                (ValType::I64, ValType::F64) => out.push(WasmInst::F64ReinterpretI64),
                _ => convert(out, from, to)?,
            },
        }
        self.define(out, result, to)
    }

    /// `acc` plus the products of the bytes of `a` and `b`, four to a lane.
    fn dot(
        &mut self,
        out: &mut Code,
        result: HirId,
        [acc, a, b]: [HirId; 3],
        rhs_i7: bool,
        rhs_unsigned: bool,
    ) -> Result<()> {
        if rhs_i7 {
            // Every engine gives the same answer when `b` has seven bits.
            for operand in [a, b, acc] {
                self.push_as(out, operand, Repr::V128)?;
            }
            out.push(WasmInst::I32x4RelaxedDotI8x16I7x16AddS);
            return self.define(out, result, Repr::V128);
        }
        let halves = [
            self.scratch(ValType::V128, 0),
            self.scratch(ValType::V128, 1),
        ];
        for (half, low) in halves.into_iter().zip([true, false]) {
            self.push_as(out, a, Repr::V128)?;
            out.push(if low {
                WasmInst::I16x8ExtendLowI8x16S
            } else {
                WasmInst::I16x8ExtendHighI8x16S
            });
            self.push_as(out, b, Repr::V128)?;
            out.push(match (low, rhs_unsigned) {
                (true, true) => WasmInst::I16x8ExtendLowI8x16U,
                (false, true) => WasmInst::I16x8ExtendHighI8x16U,
                (true, false) => WasmInst::I16x8ExtendLowI8x16S,
                (false, false) => WasmInst::I16x8ExtendHighI8x16S,
            });
            out.push(WasmInst::I16x8Mul);
            out.push(WasmInst::I32x4ExtAddPairwiseI16x8S);
            out.push(WasmInst::LocalSet(half));
        }
        // Pairs of pairs: the even lanes of both halves and the odd ones.
        for first in [0u8, 4] {
            out.push(WasmInst::LocalGet(halves[0]));
            out.push(WasmInst::LocalGet(halves[1]));
            let mut lanes = [0u8; 16];
            for (i, lane) in lanes.iter_mut().enumerate() {
                *lane = first + (i as u8 / 4) * 8 + i as u8 % 4;
            }
            out.push(WasmInst::I8x16Shuffle(lanes));
        }
        out.push(WasmInst::I32x4Add);
        self.push_as(out, acc, Repr::V128)?;
        out.push(WasmInst::I32x4Add);
        self.define(out, result, Repr::V128)
    }

    // ----- calls -----

    fn call(
        &mut self,
        out: &mut Code,
        result: Option<HirId>,
        callee: &'m HirCallable,
        args: &[HirId],
        type_args: &[HirType],
    ) -> Result<()> {
        match callee {
            HirCallable::Function(id) => {
                let (slot, signature, own) = self.linker.callee(*id)?;
                if own {
                    self.calls.push(*id);
                }
                self.call_direct(out, result, slot, &signature, args)
            }
            HirCallable::FuncRef(id) => {
                let address = self.linker.function_address(*id)?;
                out.push(WasmInst::I32Const(address as i32));
                self.finish_call(out, result, Some(Repr::Address))
            }
            HirCallable::Indirect(pointer) => {
                let returns = self.result_type(result)?;
                let mut target = Code::new();
                self.push_address(&mut target, *pointer)?;
                self.call_through(out, result, target, None, args, returns)
            }
            HirCallable::Symbol(name) => self.call_symbol(out, result, name, args),
            HirCallable::Intrinsic(intrinsic) => {
                self.intrinsic(out, result, *intrinsic, args, type_args)
            }
        }
    }

    fn call_direct(
        &mut self,
        out: &mut Code,
        result: Option<HirId>,
        slot: u32,
        signature: &Signature,
        args: &[HirId],
    ) -> Result<()> {
        if args.len() != signature.params.len() {
            return Err(WasmEmitError::Unsupported(format!(
                "a call with {} arguments of a function with {} parameters",
                args.len(),
                signature.params.len()
            )));
        }
        if let Some(size) = signature.destination {
            let block = self.new_block(size, 16);
            self.push_block(out, block);
            if let Some(result) = result {
                self.blocks.insert(result, block);
            }
        }
        for (arg, param) in args.iter().zip(&signature.params) {
            self.push_as(out, *arg, *param)?;
        }
        out.push(WasmInst::Call(slot));
        if signature.destination.is_some() {
            return Ok(());
        }
        self.finish_call(out, result, signature.result)
    }

    /// Give `result` what a call left, or drop it.
    fn finish_call(
        &mut self,
        out: &mut Code,
        result: Option<HirId>,
        left: Option<Repr>,
    ) -> Result<()> {
        let result = match result {
            Some(result) if *self.type_of(result)? != HirType::Void => Some(result),
            _ => None,
        };
        match (result, left) {
            (Some(result), Some(repr)) => self.define(out, result, repr),
            (None, Some(_)) => {
                out.push(WasmInst::Drop);
                Ok(())
            }
            (Some(_), None) => Err(WasmEmitError::Unsupported(
                "the result of a call that gives none".into(),
            )),
            (None, None) => Ok(()),
        }
    }

    /// Call the function whose address `target` pushes, with `first` ahead
    /// of `args`.
    fn call_through(
        &mut self,
        out: &mut Code,
        result: Option<HirId>,
        target: Code,
        first: Option<Code>,
        args: &[HirId],
        returns: &HirType,
    ) -> Result<()> {
        let (destination, repr) = Signature::returning(returns, false)?;
        let mut count = args.len();
        if let Some(size) = destination {
            if self.linker.hosted() {
                return Err(WasmEmitError::Unsupported(
                    "an aggregate returned from a call through a pointer".into(),
                ));
            }
            let block = self.new_block(size, 16);
            self.push_block(out, block);
            repr::to_bits(out, Repr::Address)?;
            if let Some(result) = result {
                self.blocks.insert(result, block);
            }
            count += 1;
        }
        if let Some(first) = first {
            out.extend(first);
            repr::to_bits(out, Repr::Address)?;
            count += 1;
        }
        for arg in args {
            let held = self.push(out, *arg)?;
            repr::to_bits(out, held)?;
        }
        out.extend(target);
        self.linker.call_through(out, count);
        match (destination, repr) {
            (None, Some(repr)) => {
                repr::from_bits(out, repr)?;
                self.finish_call(out, result, Some(repr))
            }
            _ => {
                out.push(WasmInst::Drop);
                Ok(())
            }
        }
    }

    fn call_symbol(
        &mut self,
        out: &mut Code,
        result: Option<HirId>,
        name: &str,
        args: &[HirId],
    ) -> Result<()> {
        let allocator = match (name, args.len()) {
            ("zyntax_alloc", 1) => Some(Intrinsic::Malloc),
            ("zyntax_free", 1) => Some(Intrinsic::Free),
            ("zyntax_realloc", 2) => Some(Intrinsic::Realloc),
            _ => None,
        };
        if let Some(intrinsic) = allocator {
            return self.intrinsic(out, result, intrinsic, args, &[]);
        }
        // A host has its own; a module on its own brings them.
        if !self.linker.hosted()
            && is_string_intrinsic(name)
            && let Some((slot, gives)) = self.linker.string_intrinsic(name)
        {
            return self.call_string_intrinsic(out, result, name, args, slot, gives);
        }
        // A loop spread over threads runs its band over the whole range.
        if name == "zyntax_parallel_for" && args.len() == 5 {
            let band = self.function_named_by(args[3]).ok_or_else(|| {
                WasmEmitError::Unsupported(
                    "a spread loop whose band is not a known function".into(),
                )
            })?;
            let (slot, signature, own) = self.linker.callee(band)?;
            if own {
                self.calls.push(band);
            }
            return self.call_direct(out, None, slot, &signature, &[args[0], args[1], args[4]]);
        }
        let params = args
            .iter()
            .map(|arg| Repr::of(self.type_of(*arg)?))
            .collect::<Result<Vec<_>>>()?;
        let (_, returned) = Signature::returning(self.result_type(result)?, true)?;
        let returned = returned.or_else(|| self.linker.symbol_result(name));
        let slot = self.linker.symbol(name, params.clone(), returned)?;
        for (arg, param) in args.iter().zip(params) {
            self.push_as(out, *arg, param)?;
        }
        out.push(WasmInst::Call(slot));
        // The host holds the message of the one that failed.
        if can_fail(name) && returned.is_some() {
            self.unless_answered(out, Code::new());
        }
        self.finish_call(out, result, returned)
    }

    /// Trap after `report` when the character just left is none, which a
    /// negative number says. The character stays on the stack.
    fn unless_answered(&mut self, out: &mut Code, report: Code) {
        let answer = self.new_local(ValType::I32);
        out.extend([
            WasmInst::LocalTee(answer),
            WasmInst::I32Const(0),
            WasmInst::I32LtS,
            WasmInst::If(wasm_encoder::BlockType::Empty),
        ]);
        out.extend(report);
        out.extend([
            WasmInst::Unreachable,
            WasmInst::End,
            WasmInst::LocalGet(answer),
        ]);
    }

    /// Call the module's own form of the string intrinsic `name`, which is
    /// in `slot`. Why one that fails has no answer is told to the imports
    /// `zrtl_string_index_error(index, length)` and
    /// `zrtl_char_number_error(number)` before the trap.
    fn call_string_intrinsic(
        &mut self,
        out: &mut Code,
        result: Option<HirId>,
        name: &str,
        args: &[HirId],
        slot: u32,
        gives: Repr,
    ) -> Result<()> {
        if !can_fail(name) {
            // The positions of a slice follow its string.
            let strings = if name == STRING_SLICE { 1 } else { args.len() };
            for (at, arg) in args.iter().enumerate() {
                if at < strings {
                    self.push_address(out, *arg)?;
                } else {
                    self.push_as(out, *arg, I64)?;
                }
            }
            out.push(WasmInst::Call(slot));
            return self.finish_call(out, result, Some(gives));
        }
        let mut report = Code::new();
        if name == STRING_CHAR {
            self.push_address(out, args[0])?;
            self.push_as(out, args[1], I64)?;
            self.push_as(&mut report, args[1], I64)?;
            self.push_address(&mut report, args[0])?;
            let count = self.linker.string_intrinsic(STRING_CHAR_COUNT);
            report.extend(count.map(|(count, _)| WasmInst::Call(count)));
            let tell = self
                .linker
                .symbol("zrtl_string_index_error", vec![I64; 2], None)?;
            report.push(WasmInst::Call(tell));
        } else {
            self.push_as(out, args[0], I64)?;
            self.push_as(&mut report, args[0], I64)?;
            let tell = self
                .linker
                .symbol("zrtl_char_number_error", vec![I64], None)?;
            report.push(WasmInst::Call(tell));
        }
        out.push(WasmInst::Call(slot));
        self.unless_answered(out, report);
        self.finish_call(out, result, Some(gives))
    }

    /// The function whose address `id` is.
    fn function_named_by(&self, id: HirId) -> Option<HirId> {
        let func = self.func;
        func.blocks
            .values()
            .flat_map(|b| &b.instructions)
            .find_map(|inst| match inst {
                HirInstruction::Call {
                    result: Some(result),
                    callee: HirCallable::FuncRef(function),
                    ..
                } if *result == id => Some(*function),
                HirInstruction::CreateClosure {
                    result, function, ..
                } if *result == id => Some(*function),
                _ => None,
            })
    }

    fn intrinsic(
        &mut self,
        out: &mut Code,
        result: Option<HirId>,
        intrinsic: Intrinsic,
        args: &[HirId],
        type_args: &[HirType],
    ) -> Result<()> {
        let wants = match intrinsic {
            Intrinsic::Memcpy | Intrinsic::Memmove | Intrinsic::Memset | Intrinsic::Fma => 3,
            Intrinsic::Realloc | Intrinsic::Pow => 2,
            Intrinsic::SizeOf
            | Intrinsic::AlignOf
            | Intrinsic::Panic
            | Intrinsic::Abort
            | Intrinsic::GCSafepoint => 0,
            _ => 1,
        };
        if args.len() < wants {
            return Err(WasmEmitError::Unsupported(format!(
                "{intrinsic:?} with {} arguments",
                args.len()
            )));
        }
        let left = match intrinsic {
            Intrinsic::Malloc => {
                self.push_size(out, args[0])?;
                out.push(WasmInst::Call(self.linker.malloc()));
                Some(Repr::Address)
            }
            Intrinsic::Realloc => {
                self.push_address(out, args[0])?;
                self.push_size(out, args[1])?;
                out.push(WasmInst::Call(self.linker.realloc()));
                Some(Repr::Address)
            }
            Intrinsic::Free => {
                self.push_address(out, args[0])?;
                out.push(WasmInst::Call(self.linker.free()));
                out.push(WasmInst::I32Const(0));
                Some(I32)
            }
            Intrinsic::Memcpy | Intrinsic::Memmove | Intrinsic::Memset => {
                self.push_address(out, args[0])?;
                self.push_as(out, args[1], Repr::Address)?;
                self.push_size(out, args[2])?;
                out.push(if intrinsic == Intrinsic::Memset {
                    WasmInst::MemoryFill(0)
                } else {
                    WasmInst::MemoryCopy {
                        src_mem: 0,
                        dst_mem: 0,
                    }
                });
                self.push_address(out, args[0])?;
                Some(Repr::Address)
            }
            // A heap the program frees itself counts nothing.
            Intrinsic::IncRef | Intrinsic::DecRef | Intrinsic::Drop => {
                Some(self.push(out, args[0])?)
            }
            Intrinsic::GCSafepoint => None,
            Intrinsic::Panic | Intrinsic::Abort => {
                out.push(WasmInst::Unreachable);
                return Ok(());
            }
            Intrinsic::SizeOf | Intrinsic::AlignOf => {
                let ty = type_args.first().ok_or_else(|| {
                    WasmEmitError::Unsupported(format!("{intrinsic:?} without a type"))
                })?;
                let value = if intrinsic == Intrinsic::SizeOf {
                    size_of_hir_ty(ty)
                } else {
                    align_of_hir_ty(ty)
                };
                out.push(WasmInst::I64Const(value as i64));
                Some(I64)
            }

            Intrinsic::Sqrt | Intrinsic::Rsqrt | Intrinsic::Fabs | Intrinsic::Floor => {
                let repr = Repr::of(self.type_of(args[0])?)?;
                let double = match repr {
                    Repr::F64 => true,
                    Repr::F32 => false,
                    other => {
                        return Err(WasmEmitError::Unsupported(format!(
                            "{intrinsic:?} of a value held as {other:?}"
                        )));
                    }
                };
                if intrinsic == Intrinsic::Rsqrt {
                    repr::push_number(out, &HirConstant::I32(1), repr)?;
                }
                self.push(out, args[0])?;
                out.push(match (intrinsic, double) {
                    (Intrinsic::Fabs, true) => WasmInst::F64Abs,
                    (Intrinsic::Fabs, false) => WasmInst::F32Abs,
                    (Intrinsic::Floor, true) => WasmInst::F64Floor,
                    (Intrinsic::Floor, false) => WasmInst::F32Floor,
                    (_, true) => WasmInst::F64Sqrt,
                    (_, false) => WasmInst::F32Sqrt,
                });
                if intrinsic == Intrinsic::Rsqrt {
                    self.arithmetic(out, BinaryOp::FDiv, repr)?;
                }
                Some(repr)
            }
            Intrinsic::Fma => {
                let ty = self.type_of(args[0])?;
                let (repr, lane) = match ty {
                    HirType::Vector(lane, _) => (Repr::V128, Repr::of(lane)?),
                    scalar => (Repr::of(scalar)?, Repr::of(scalar)?),
                };
                // There is a fused form for vectors only, so a scalar takes
                // a lane of one.
                for arg in &args[..3] {
                    self.push_as(out, *arg, repr)?;
                    if repr != Repr::V128 {
                        out.push(splat(lane));
                    }
                }
                out.push(match lane {
                    Repr::F32 => WasmInst::F32x4RelaxedMadd,
                    Repr::F64 => WasmInst::F64x2RelaxedMadd,
                    other => {
                        return Err(WasmEmitError::Unsupported(format!(
                            "a fused multiply-add of {other:?}"
                        )));
                    }
                });
                if repr != Repr::V128 {
                    out.push(extract_lane(lane, 0));
                }
                Some(repr)
            }
            Intrinsic::Sin | Intrinsic::Cos | Intrinsic::Log | Intrinsic::Exp | Intrinsic::Pow => {
                for arg in &args[..wants] {
                    self.push_number(out, *arg, Repr::F64)?;
                }
                let name = match intrinsic {
                    Intrinsic::Sin => "sin",
                    Intrinsic::Cos => "cos",
                    Intrinsic::Log => "log",
                    Intrinsic::Exp => "exp",
                    _ => "pow",
                };
                out.push(WasmInst::Call(self.linker.math(name, wants)?));
                Some(Repr::F64)
            }
            Intrinsic::Ctpop | Intrinsic::Ctlz | Intrinsic::Cttz | Intrinsic::Bswap => {
                Some(self.bits(out, intrinsic, args[0])?)
            }
            other => {
                return Err(WasmEmitError::Unsupported(format!(
                    "the intrinsic {other:?}"
                )));
            }
        };
        self.finish_call(out, result, left)
    }

    fn bits(&mut self, out: &mut Code, intrinsic: Intrinsic, arg: HirId) -> Result<Repr> {
        let Repr::Int { bits, .. } = Repr::of(self.type_of(arg)?)? else {
            return Err(WasmEmitError::Unsupported(format!(
                "{intrinsic:?} of a value that is not an integer"
            )));
        };
        let repr = Repr::Int {
            bits,
            signed: false,
        };
        self.push_as(out, arg, repr)?;
        if bits == 64 {
            match intrinsic {
                Intrinsic::Ctpop => out.push(WasmInst::I64Popcnt),
                Intrinsic::Ctlz => out.push(WasmInst::I64Clz),
                Intrinsic::Cttz => out.push(WasmInst::I64Ctz),
                _ => {
                    // Swap neighbours of 8, 16 and then 32 bits.
                    let value = self.scratch(ValType::I64, 0);
                    for (by, mask) in [(8, 0x00ff_00ff_00ff_00ff), (16, 0x0000_ffff_0000_ffff)] {
                        out.extend([
                            WasmInst::LocalTee(value),
                            WasmInst::I64Const(mask),
                            WasmInst::I64And,
                            WasmInst::I64Const(by),
                            WasmInst::I64Shl,
                            WasmInst::LocalGet(value),
                            WasmInst::I64Const(by),
                            WasmInst::I64ShrU,
                            WasmInst::I64Const(mask),
                            WasmInst::I64And,
                            WasmInst::I64Or,
                        ]);
                    }
                    out.extend([WasmInst::I64Const(32), WasmInst::I64Rotl]);
                }
            }
            return Ok(repr);
        }
        match intrinsic {
            Intrinsic::Ctpop => out.push(WasmInst::I32Popcnt),
            Intrinsic::Ctlz => {
                out.push(WasmInst::I32Clz);
                if bits < 32 {
                    out.push(WasmInst::I32Const(32 - bits as i32));
                    out.push(WasmInst::I32Sub);
                }
            }
            Intrinsic::Cttz => {
                if bits < 32 {
                    // A bit past the value stops the count at its width.
                    out.push(WasmInst::I32Const(1 << bits));
                    out.push(WasmInst::I32Or);
                }
                out.push(WasmInst::I32Ctz);
            }
            _ => {
                let value = self.scratch(ValType::I32, 0);
                match bits {
                    8 => {}
                    16 => out.extend([
                        WasmInst::LocalTee(value),
                        WasmInst::I32Const(8),
                        WasmInst::I32Shl,
                        WasmInst::LocalGet(value),
                        WasmInst::I32Const(8),
                        WasmInst::I32ShrU,
                        WasmInst::I32Or,
                    ]),
                    _ => out.extend([
                        WasmInst::LocalTee(value),
                        WasmInst::I32Const(8),
                        WasmInst::I32Rotl,
                        WasmInst::I32Const(0x00ff_00ff),
                        WasmInst::I32And,
                        WasmInst::LocalGet(value),
                        WasmInst::I32Const(8),
                        WasmInst::I32Rotr,
                        WasmInst::I32Const(0xff00_ff00_u32 as i32),
                        WasmInst::I32And,
                        WasmInst::I32Or,
                    ]),
                }
                repr::wrap(out, repr);
            }
        }
        Ok(repr)
    }

    // ----- terminators -----

    fn terminator(&mut self, out: &mut Code, terminator: &HirTerminator) -> Result<Exit> {
        match terminator {
            HirTerminator::Return { values } => {
                let value = values.first().copied();
                match (self.signature.destination, self.signature.result, value) {
                    (None, None, _) => {}
                    (Some(size), _, Some(value)) => {
                        out.push(WasmInst::LocalGet(0));
                        self.copy_value(out, value, size)?;
                    }
                    (None, Some(repr), Some(value)) => {
                        self.push_as(out, value, repr)?;
                    }
                    (_, _, None) => {
                        // Lowering leaves such a return where control
                        // cannot come.
                        out.push(WasmInst::Unreachable);
                        return Ok(Exit::Leaves);
                    }
                }
                // Becomes the code that gives the frame back.
                out.push(WasmInst::Nop);
                out.push(WasmInst::Return);
                Ok(Exit::Leaves)
            }
            HirTerminator::Branch { target } => Ok(Exit::Goto(*target)),
            HirTerminator::CondBranch {
                condition,
                true_target,
                false_target,
            } => {
                self.push_condition(out, *condition)?;
                Ok(Exit::If {
                    then: *true_target,
                    otherwise: *false_target,
                })
            }
            HirTerminator::Switch {
                value,
                default,
                cases,
            } => self.switch(*value, *default, cases),
            HirTerminator::Unreachable => {
                out.push(WasmInst::Unreachable);
                Ok(Exit::Leaves)
            }
            HirTerminator::Invoke { .. } => {
                Err(WasmEmitError::Unsupported("a call that can unwind".into()))
            }
            HirTerminator::PatternMatch { .. } => Err(WasmEmitError::Unsupported(
                "a pattern match that was not lowered".into(),
            )),
        }
    }

    /// Whether a returned address may lie in the frame, which is gone once
    /// the function returns. Asked when every block has been written, as a
    /// phi may take one from a later block.
    fn returns_frame_block(&self) -> bool {
        if self.signature.destination.is_some() || self.signature.result.is_none() {
            return false;
        }
        // What each value that passes an address on takes it from.
        let mut sources: IdHashMap<HirId, Vec<HirId>> = IdHashMap::default();
        let mut pending: Vec<HirId> = Vec::new();
        for block in self.func.blocks.values() {
            for phi in &block.phis {
                sources.insert(phi.result, phi.incoming.iter().map(|(v, _)| *v).collect());
            }
            for inst in &block.instructions {
                match inst {
                    HirInstruction::Select {
                        result,
                        true_val,
                        false_val,
                        ..
                    } => {
                        sources.insert(*result, vec![*true_val, *false_val]);
                    }
                    HirInstruction::Move { result, source, .. }
                    | HirInstruction::Copy { result, source, .. }
                    | HirInstruction::Cast {
                        op: CastOp::Bitcast,
                        result,
                        operand: source,
                        ..
                    } => {
                        sources.insert(*result, vec![*source]);
                    }
                    // An aggregate inside another is read in place.
                    HirInstruction::ExtractValue {
                        result,
                        ty,
                        aggregate,
                        ..
                    } if by_address(ty) => {
                        sources.insert(*result, vec![*aggregate]);
                    }
                    _ => {}
                }
            }
            if let HirTerminator::Return { values } = &block.terminator {
                pending.extend(values.first());
            }
        }
        let mut seen: IdHashSet<HirId> = IdHashSet::default();
        while let Some(id) = pending.pop() {
            if self.blocks.contains_key(&id) {
                return true;
            }
            if seen.insert(id) {
                pending.extend(self.aliases.get(&id));
                pending.extend(sources.get(&id).into_iter().flatten());
            }
        }
        false
    }

    fn switch(
        &mut self,
        value: HirId,
        default: HirId,
        cases: &[(HirConstant, HirId)],
    ) -> Result<Exit> {
        let mut pushed = Code::new();
        let repr = self.push(&mut pushed, value)?;
        if !matches!(repr, Repr::Int { .. } | Repr::Address) {
            return Err(WasmEmitError::Unsupported(format!(
                "a switch on a value held as {repr:?}"
            )));
        }
        let wide = repr.bits() == 64;
        let mut values = Vec::with_capacity(cases.len());
        for (case, target) in cases {
            let case = int_constant(case)
                .ok_or_else(|| WasmEmitError::Unsupported(format!("the switch case {case:?}")))?;
            values.push((narrow(case, repr), *target));
        }
        if let Some((low, targets)) = control_flow::dense_cases(&values, default) {
            let mut index = pushed.clone();
            if wide {
                // An index past the table is the default, so one that does
                // not fit an `i32` becomes the largest.
                let from_low = [WasmInst::I64Const(low), WasmInst::I64Sub];
                index.extend(from_low.clone());
                index.extend([WasmInst::I32WrapI64, WasmInst::I32Const(-1)]);
                index.extend(pushed);
                index.extend(from_low);
                index.extend([
                    WasmInst::I64Const(targets.len() as i64),
                    WasmInst::I64LtU,
                    WasmInst::Select,
                ]);
            } else {
                index.extend([WasmInst::I32Const(low as i32), WasmInst::I32Sub]);
            }
            return Ok(Exit::Table {
                index,
                targets,
                default,
            });
        }
        let tests = values
            .into_iter()
            .map(|(case, target)| {
                let mut test = pushed.clone();
                if wide {
                    test.extend([WasmInst::I64Const(case), WasmInst::I64Eq]);
                } else {
                    test.extend([WasmInst::I32Const(case as i32), WasmInst::I32Eq]);
                }
                (test, target)
            })
            .collect();
        Ok(Exit::Tests { tests, default })
    }
}

impl BlockCode for Body<'_, '_> {
    fn block(&mut self, out: &mut Code, block: HirId) -> Result<Exit> {
        let func = self.func;
        let block = &func.blocks[&block];
        for inst in &block.instructions {
            self.instruction(out, inst)?;
        }
        self.terminator(out, &block.terminator)
    }

    fn edge(&mut self, out: &mut Code, from: HirId, to: HirId) -> Result<()> {
        let func = self.func;
        let mut written = Vec::new();
        let mut copies: Vec<(u32, HirId, &HirType)> = Vec::new();
        for phi in &func.blocks[&to].phis {
            let Some((value, _)) = phi.incoming.iter().find(|(_, pred)| *pred == from) else {
                return Err(WasmEmitError::Unsupported(format!(
                    "a phi with no value for the way from {from:?}"
                )));
            };
            if let Some(block) = self.blocks.get(&phi.result).copied() {
                if !self.is_block(*value, block) {
                    copies.push((block, *value, &phi.ty));
                }
                continue;
            }
            if *value == phi.result {
                continue;
            }
            let (local, repr) = self.local_of(phi.result)?;
            // Every source is on the stack before the first phi changes.
            self.push_as(out, *value, repr)?;
            written.push(WasmInst::LocalSet(local));
        }
        if let [(block, value, ty)] = copies[..] {
            self.push_block(out, block);
            self.copy_value(out, value, size_of_hir_ty(ty))?;
        } else {
            // One phi's source may lie in another's storage, so all are
            // read before any is written.
            let mut staged = Vec::with_capacity(copies.len());
            for (block, value, ty) in copies {
                let size = size_of_hir_ty(ty);
                let stage = self.new_block(size, align_of_hir_ty(ty));
                self.push_block(out, stage);
                self.copy_value(out, value, size)?;
                staged.push((block, stage, size));
            }
            for (block, stage, size) in staged {
                self.push_block(out, block);
                self.push_block(out, stage);
                self.copy(out, size);
            }
        }
        out.extend(written.into_iter().rev());
        Ok(())
    }

    fn new_index_local(&mut self) -> u32 {
        self.new_local(ValType::I32)
    }
}

impl Body<'_, '_> {
    /// Whether `id` already is the frame block `block`.
    fn is_block(&self, id: HirId, block: u32) -> bool {
        let mut id = id;
        while let Some(same) = self.aliases.get(&id) {
            id = *same;
        }
        self.blocks.get(&id) == Some(&block)
    }
}

/// The aligned pieces of `size` bytes, largest first.
fn words(size: usize) -> impl Iterator<Item = (u32, Repr)> {
    let mut at = 0;
    std::iter::from_fn(move || {
        let bytes = [8usize, 4, 2, 1].into_iter().find(|b| at + b <= size)?;
        let piece = Repr::Int {
            bits: bytes as u8 * 8,
            signed: false,
        };
        at += bytes;
        Some(((at - bytes) as u32, piece))
    })
}

fn push_offset(out: &mut Code, offset: u32) {
    if offset != 0 {
        out.push(WasmInst::I32Const(offset as i32));
        out.push(WasmInst::I32Add);
    }
}

fn push_zero(out: &mut Code, repr: Repr) {
    out.push(match repr.val_type() {
        ValType::I64 => WasmInst::I64Const(0),
        ValType::F32 => WasmInst::F32Const(0.0),
        ValType::F64 => WasmInst::F64Const(0.0),
        ValType::V128 => WasmInst::V128Const(0),
        _ => WasmInst::I32Const(0),
    });
}

/// `value` as a value held as `repr` reads.
fn narrow(value: i64, repr: Repr) -> i64 {
    match repr {
        Repr::Int {
            bits: 8,
            signed: true,
        } => value as i8 as i64,
        Repr::Int { bits: 8, .. } => value as u8 as i64,
        Repr::Int {
            bits: 16,
            signed: true,
        } => value as i16 as i64,
        Repr::Int { bits: 16, .. } => value as u16 as i64,
        Repr::Int { bits: 64, .. } => value,
        _ => value as i32 as i64,
    }
}

fn compares(op: BinaryOp) -> bool {
    use BinaryOp::*;
    matches!(
        op,
        Eq | Ne | Lt | Le | Gt | Ge | FEq | FNe | FLt | FLe | FGt | FGe
    )
}

fn float_only(op: BinaryOp) -> bool {
    use BinaryOp::*;
    matches!(
        op,
        FAdd | FSub | FMul | FDiv | FRem | FEq | FNe | FLt | FLe | FGt | FGe
    )
}

/// The name of an instruction, for a refusal.
fn construct(inst: &HirInstruction) -> String {
    let text = format!("{inst:?}");
    let name = text.split([' ', '{']).next().unwrap_or_default();
    format!("the instruction {name}")
}

fn vector(ty: &HirType) -> Result<Repr> {
    match Repr::of(ty)? {
        Repr::V128 => Ok(Repr::V128),
        _ => Err(WasmEmitError::Unsupported(format!(
            "a vector of type {ty:?}"
        ))),
    }
}

fn lane_type(ty: &HirType) -> Result<&HirType> {
    match ty {
        HirType::Vector(lane, _) => Ok(lane),
        other => Err(WasmEmitError::Unsupported(format!(
            "the lanes of a value of type {other:?}"
        ))),
    }
}

fn splat(lane: Repr) -> WasmInst<'static> {
    match lane {
        Repr::Int { bits: 8, .. } => WasmInst::I8x16Splat,
        Repr::Int { bits: 16, .. } => WasmInst::I16x8Splat,
        Repr::Int { bits: 64, .. } => WasmInst::I64x2Splat,
        Repr::F32 => WasmInst::F32x4Splat,
        Repr::F64 => WasmInst::F64x2Splat,
        _ => WasmInst::I32x4Splat,
    }
}

fn extract_lane(lane: Repr, at: u8) -> WasmInst<'static> {
    match lane {
        Repr::Int {
            bits: 8,
            signed: true,
        } => WasmInst::I8x16ExtractLaneS(at),
        Repr::Int { bits: 8, .. } => WasmInst::I8x16ExtractLaneU(at),
        Repr::Int {
            bits: 16,
            signed: true,
        } => WasmInst::I16x8ExtractLaneS(at),
        Repr::Int { bits: 16, .. } => WasmInst::I16x8ExtractLaneU(at),
        Repr::Int { bits: 64, .. } => WasmInst::I64x2ExtractLane(at),
        Repr::F32 => WasmInst::F32x4ExtractLane(at),
        Repr::F64 => WasmInst::F64x2ExtractLane(at),
        _ => WasmInst::I32x4ExtractLane(at),
    }
}

fn replace_lane(lane: Repr, at: u8) -> WasmInst<'static> {
    match lane {
        Repr::Int { bits: 8, .. } => WasmInst::I8x16ReplaceLane(at),
        Repr::Int { bits: 16, .. } => WasmInst::I16x8ReplaceLane(at),
        Repr::Int { bits: 64, .. } => WasmInst::I64x2ReplaceLane(at),
        Repr::F32 => WasmInst::F32x4ReplaceLane(at),
        Repr::F64 => WasmInst::F64x2ReplaceLane(at),
        _ => WasmInst::I32x4ReplaceLane(at),
    }
}

fn vector_unary(op: VectorUnaryKind, lane: Repr) -> Result<WasmInst<'static>> {
    Ok(match (op, lane) {
        (VectorUnaryKind::Sqrt, Repr::F32) => WasmInst::F32x4Sqrt,
        (VectorUnaryKind::Abs, Repr::F32) => WasmInst::F32x4Abs,
        (VectorUnaryKind::Neg, Repr::F32) => WasmInst::F32x4Neg,
        (VectorUnaryKind::Ceil, Repr::F32) => WasmInst::F32x4Ceil,
        (VectorUnaryKind::Floor, Repr::F32) => WasmInst::F32x4Floor,
        (VectorUnaryKind::Trunc, Repr::F32) => WasmInst::F32x4Trunc,
        (VectorUnaryKind::Round, Repr::F32) => WasmInst::F32x4Nearest,
        (VectorUnaryKind::Sqrt, Repr::F64) => WasmInst::F64x2Sqrt,
        (VectorUnaryKind::Abs, Repr::F64) => WasmInst::F64x2Abs,
        (VectorUnaryKind::Neg, Repr::F64) => WasmInst::F64x2Neg,
        (VectorUnaryKind::Ceil, Repr::F64) => WasmInst::F64x2Ceil,
        (VectorUnaryKind::Floor, Repr::F64) => WasmInst::F64x2Floor,
        (VectorUnaryKind::Trunc, Repr::F64) => WasmInst::F64x2Trunc,
        (VectorUnaryKind::Round, Repr::F64) => WasmInst::F64x2Nearest,
        (op, lane) => {
            return Err(WasmEmitError::Unsupported(format!(
                "the lane-wise operation {op:?} on {lane:?}"
            )));
        }
    })
}
