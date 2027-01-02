//! Aggregates in a function that suspends.
//!
//! A state machine keeps one word per value, and a poll gives one word
//! back. A struct, tuple, enum, array, vector or 128-bit integer is more,
//! so one that crosses a suspension or the function's boundary is kept in
//! storage of its own and the word is its address:
//!
//! * [`hold_across_suspension`] does this inside the function, before its
//!   suspension points are lowered;
//! * [`adapt_entry`] does it for the entry made from the signature that
//!   leaves, so callers pass and get the values as declared.
//!
//! The storage lives as long as the state machine. A list is its header's
//! address already, and a cast names it.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use indexmap::IndexMap;
use zyntax_compiler::hir::{
    CastOp, HirCallable, HirConstant, HirFunction, HirFunctionSignature, HirId, HirInstruction,
    HirTerminator, HirType, HirValue, HirValueKind, Intrinsic,
};
use zyntax_compiler::value_layout::{align_of_hir_ty, size_of_hir_ty};

/// What stands for a value that is not one word.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Held {
    /// The address of storage it was copied to.
    Stored,
    /// The address it has.
    Named,
}

fn held(ty: &HirType) -> Option<Held> {
    match ty {
        HirType::Struct(s) if zyntax_compiler::abi::is_growable_list_header(s) => Some(Held::Named),
        HirType::Struct(_)
        | HirType::Union(_)
        | HirType::Array(..)
        | HirType::Vector(..)
        | HirType::I128
        | HirType::U128 => Some(Held::Stored),
        _ => None,
    }
}

fn address_of(ty: &HirType) -> HirType {
    HirType::Ptr(Arc::new(ty.clone()))
}

fn value(function: &mut HirFunction, ty: HirType, kind: HirValueKind) -> HirId {
    let id = HirId::new();
    let span = None;
    function.values.insert(id, HirValue { id, ty, kind, span });
    id
}

fn type_of(function: &HirFunction, id: HirId) -> HirType {
    function
        .values
        .get(&id)
        .map_or(HirType::I64, |v| v.ty.clone())
}

fn allocate(function: &mut HirFunction, result: HirId, bytes: usize) -> HirInstruction {
    let bytes = value(
        function,
        HirType::I64,
        HirValueKind::Constant(HirConstant::I64(bytes.max(1) as i64)),
    );
    HirInstruction::Call {
        result: Some(result),
        callee: HirCallable::Intrinsic(Intrinsic::Malloc),
        args: vec![bytes],
        type_args: vec![],
        const_args: vec![],
        is_tail: false,
    }
}

fn store(value: HirId, ptr: HirId, ty: &HirType) -> HirInstruction {
    HirInstruction::Store {
        value,
        ptr,
        align: align_of_hir_ty(ty) as u32,
        volatile: false,
    }
}

/// `result`, a `ty`, from the address that stands for it.
fn read(how: Held, address: HirId, result: HirId, ty: &HirType) -> HirInstruction {
    match how {
        Held::Stored => HirInstruction::Load {
            result,
            ty: ty.clone(),
            ptr: address,
            align: align_of_hir_ty(ty) as u32,
            volatile: false,
        },
        Held::Named => HirInstruction::Cast {
            op: CastOp::Bitcast,
            result,
            ty: ty.clone(),
            operand: address,
        },
    }
}

/// The address that stands for `of` beyond this function, and the
/// instructions that make it.
fn send(
    function: &mut HirFunction,
    how: Held,
    of: HirId,
    ty: &HirType,
) -> (HirId, Vec<HirInstruction>) {
    let address = value(function, address_of(ty), HirValueKind::Instruction);
    let code = match how {
        Held::Stored => vec![
            allocate(function, address, size_of_hir_ty(ty)),
            store(of, address, ty),
        ],
        Held::Named => vec![HirInstruction::Cast {
            op: CastOp::Bitcast,
            result: address,
            ty: address_of(ty),
            operand: of,
        }],
    };
    (address, code)
}

fn suspends(inst: &HirInstruction) -> bool {
    matches!(
        inst,
        HirInstruction::PerformEffect { .. }
            | HirInstruction::Call {
                callee: HirCallable::Intrinsic(Intrinsic::Await),
                ..
            }
    )
}

/// Give `function` a body and a signature in which every value that is
/// live at a suspension, is a parameter or is returned takes one word.
pub fn hold_across_suspension(function: &mut HirFunction) {
    let mut prologue = take_parameters(function);
    give_result(function);
    read_awaited(function);
    if function
        .blocks
        .values()
        .any(|b| b.instructions.iter().any(suspends))
    {
        split_phis(function, &mut prologue);
        keep_crossing_values(function, &mut prologue);
        keep_frame_storage(function, &mut prologue);
    }
    let entry = function.entry_block;
    if let Some(block) = function.blocks.get_mut(&entry) {
        block.instructions.splice(0..0, prologue);
    }
}

/// Take each such parameter by address. Returns the reads of them, for the
/// start of the body.
fn take_parameters(function: &mut HirFunction) -> Vec<HirInstruction> {
    let mut reads = Vec::new();
    for index in 0..function.signature.params.len() {
        let ty = function.signature.params[index].ty.clone();
        let Some(how) = held(&ty) else { continue };
        let readers: Vec<HirId> = function
            .values
            .values()
            .filter(|v| matches!(v.kind, HirValueKind::Parameter(i) if i as usize == index))
            .map(|v| v.id)
            .collect();
        let address = value(
            function,
            address_of(&ty),
            HirValueKind::Parameter(index as u32),
        );
        let param = &mut function.signature.params[index];
        param.id = address;
        param.ty = address_of(&ty);
        for reader in readers {
            function.values[&reader].kind = HirValueKind::Instruction;
            reads.push(read(how, address, reader, &ty));
        }
    }
    reads
}

fn give_result(function: &mut HirFunction) {
    let Some(ty) = function.signature.returns.first().cloned() else {
        return;
    };
    let Some(how) = held(&ty) else { return };
    function.signature.returns[0] = address_of(&ty);
    let blocks: Vec<HirId> = function.blocks.keys().copied().collect();
    for id in blocks {
        let returned = match &function.blocks[&id].terminator {
            HirTerminator::Return { values } => values.first().copied(),
            _ => None,
        };
        let Some(mut returned) = returned else {
            continue;
        };
        let mut code = Vec::new();
        if matches!(type_of(function, returned), HirType::Ptr(_)) {
            if how == Held::Named {
                continue;
            }
            let whole = value(function, ty.clone(), HirValueKind::Instruction);
            code.push(read(how, returned, whole, &ty));
            returned = whole;
        }
        let (address, made) = send(function, how, returned, &ty);
        code.extend(made);
        let block = &mut function.blocks[&id];
        block.instructions.extend(code);
        block.terminator = HirTerminator::Return {
            values: vec![address],
        };
    }
}

/// Read each awaited value of more than a word from the address the
/// promise comes to.
fn read_awaited(function: &mut HirFunction) {
    let blocks: Vec<HirId> = function.blocks.keys().copied().collect();
    for id in blocks {
        let mut at = 0;
        while at < function.blocks[&id].instructions.len() {
            at += 1;
            let HirInstruction::Call {
                callee: HirCallable::Intrinsic(Intrinsic::Await),
                result: Some(result),
                ..
            } = function.blocks[&id].instructions[at - 1]
            else {
                continue;
            };
            let ty = type_of(function, result);
            let Some(how) = held(&ty) else { continue };
            let address = value(function, address_of(&ty), HirValueKind::Instruction);
            let instructions = &mut function.blocks[&id].instructions;
            if let HirInstruction::Call { result, .. } = &mut instructions[at - 1] {
                *result = Some(address);
            }
            instructions.insert(at, read(how, address, result, &ty));
        }
    }
}

/// Have each such phi read what its predecessors leave in storage, or the
/// address they come with, so that no aggregate meets another at a join.
fn split_phis(function: &mut HirFunction, prologue: &mut Vec<HirInstruction>) {
    let blocks: Vec<HirId> = function.blocks.keys().copied().collect();
    for id in blocks {
        let phis = std::mem::take(&mut function.blocks[&id].phis);
        let (mut kept, mut reads) = (Vec::new(), Vec::new());
        for mut phi in phis {
            let Some(how) = held(&phi.ty) else {
                kept.push(phi);
                continue;
            };
            let address = value(function, address_of(&phi.ty), HirValueKind::Instruction);
            reads.push(read(how, address, phi.result, &phi.ty));
            if how == Held::Stored {
                prologue.push(allocate(function, address, size_of_hir_ty(&phi.ty)));
                for (incoming, from) in &phi.incoming {
                    if matches!(
                        function.values.get(incoming),
                        Some(v) if matches!(v.kind, HirValueKind::Undef)
                    ) {
                        continue;
                    }
                    let left = store(*incoming, address, &phi.ty);
                    function.blocks[from].instructions.push(left);
                }
                continue;
            }
            for (incoming, from) in &mut phi.incoming {
                if matches!(type_of(function, *incoming), HirType::Ptr(_)) {
                    continue;
                }
                let (named, code) = send(function, how, *incoming, &phi.ty);
                function.blocks[&*from].instructions.extend(code);
                *incoming = named;
            }
            phi.ty = address_of(&phi.ty);
            phi.result = address;
            kept.push(phi);
        }
        let block = &mut function.blocks[&id];
        block.phis = kept;
        block.instructions.splice(0..0, reads);
    }
}

/// Keep each such value that a suspension may come between and a use of it
/// where the use can read it.
fn keep_crossing_values(function: &mut HirFunction, prologue: &mut Vec<HirInstruction>) {
    let mut made_in: HashMap<HirId, (HirId, usize)> = HashMap::new();
    for made in prologue.iter().filter_map(HirInstruction::get_result) {
        made_in.insert(made, (function.entry_block, 0));
    }
    for block in function.blocks.values() {
        let mut passed = 0;
        for inst in &block.instructions {
            passed += suspends(inst) as usize;
            if let Some(result) = inst.get_result() {
                made_in.insert(result, (block.id, passed));
            }
        }
    }
    let mut crossing: HashSet<HirId> = HashSet::new();
    for block in function.blocks.values() {
        let mut passed = 0;
        let mut used = |operand: HirId, passed: usize| {
            if made_in
                .get(&operand)
                .is_some_and(|at| *at != (block.id, passed))
                && held(&type_of(function, operand)).is_some()
            {
                crossing.insert(operand);
            }
        };
        for inst in &block.instructions {
            inst.for_each_operand(|operand| used(operand, passed));
            passed += suspends(inst) as usize;
        }
        block
            .terminator
            .for_each_operand(|operand| used(operand, passed));
    }
    // A list put together here has its header in the frame, and whoever is
    // given the list may look at it in a later poll.
    let mut built: HashSet<HirId> = HashSet::new();
    for inst in function.blocks.values().flat_map(|b| &b.instructions) {
        if let HirInstruction::InsertValue { result, .. } = inst
            && held(&type_of(function, *result)) == Some(Held::Named)
        {
            built.insert(*result);
        }
    }
    for block in function.blocks.values() {
        let mut given = |operand: HirId| {
            if built.contains(&operand) {
                crossing.insert(operand);
            }
        };
        for inst in &block.instructions {
            if !matches!(inst, HirInstruction::InsertValue { .. }) {
                inst.for_each_operand(&mut given);
            }
        }
        block.terminator.for_each_operand(&mut given);
    }
    if crossing.is_empty() {
        return;
    }

    let mut kept: HashMap<HirId, (Held, HirId, HirType)> = HashMap::new();
    let mut storage = Vec::new();
    for id in crossing {
        let ty = type_of(function, id);
        let Some(how) = held(&ty) else { continue };
        let address = value(function, address_of(&ty), HirValueKind::Instruction);
        if how == Held::Stored {
            storage.push(allocate(function, address, size_of_hir_ty(&ty)));
        }
        kept.insert(id, (how, address, ty));
    }
    let keep = |function: &mut HirFunction, inst: &HirInstruction| {
        let Some(result) = inst.get_result() else {
            return vec![];
        };
        match kept.get(&result) {
            Some((Held::Stored, address, ty)) => vec![store(result, *address, ty)],
            Some((Held::Named, address, ty)) if built.contains(&result) => vec![
                allocate(function, *address, size_of_hir_ty(ty)),
                store(result, *address, ty),
            ],
            Some((Held::Named, address, ty)) => vec![HirInstruction::Cast {
                op: CastOp::Bitcast,
                result: *address,
                ty: address_of(ty),
                operand: result,
            }],
            None => vec![],
        }
    };
    let blocks: Vec<HirId> = function.blocks.keys().copied().collect();
    for id in blocks {
        let old = std::mem::take(&mut function.blocks[&id].instructions);
        let mut terminator = std::mem::replace(
            &mut function.blocks[&id].terminator,
            HirTerminator::Unreachable,
        );
        let mut new = Vec::with_capacity(old.len());
        // What this stretch of the block has made or read already.
        let mut at_hand: IndexMap<HirId, HirId> = IndexMap::new();
        let fetch = |function: &mut HirFunction,
                     at_hand: &mut IndexMap<HirId, HirId>,
                     new: &mut Vec<HirInstruction>,
                     operand: HirId| {
            let Some((how, address, ty)) = kept.get(&operand) else {
                return;
            };
            if at_hand.contains_key(&operand) {
                return;
            }
            let copy = value(function, ty.clone(), HirValueKind::Instruction);
            new.push(read(*how, *address, copy, ty));
            at_hand.insert(operand, copy);
        };
        for mut inst in old {
            let mut operands = Vec::new();
            inst.for_each_operand(|operand| operands.push(operand));
            for operand in operands {
                fetch(function, &mut at_hand, &mut new, operand);
            }
            inst.replace_uses(&at_hand);
            let stored = keep(function, &inst);
            let result = inst.get_result();
            if suspends(&inst) {
                at_hand.clear();
            }
            new.push(inst);
            if let Some(result) = result
                && !stored.is_empty()
                && !built.contains(&result)
            {
                at_hand.insert(result, result);
            }
            new.extend(stored);
        }
        let mut operands = Vec::new();
        terminator.for_each_operand(|operand| operands.push(operand));
        for operand in operands {
            fetch(function, &mut at_hand, &mut new, operand);
        }
        terminator.replace_uses(&at_hand);
        let block = &mut function.blocks[&id];
        block.instructions = new;
        block.terminator = terminator;
    }
    // The reads of the parameters are definitions like any other.
    let reads = std::mem::take(prologue);
    prologue.extend(storage);
    for inst in reads {
        let stored = keep(function, &inst);
        prologue.push(inst);
        prologue.extend(stored);
    }
}

/// A frame ends with the poll that made it, so storage in one is taken from
/// the heap instead.
fn keep_frame_storage(function: &mut HirFunction, prologue: &mut Vec<HirInstruction>) {
    let mut storage = Vec::new();
    let constants: HashMap<HirId, i64> = function
        .values
        .values()
        .filter_map(|v| match v.kind {
            HirValueKind::Constant(HirConstant::I64(n)) => Some((v.id, n)),
            HirValueKind::Constant(HirConstant::I32(n)) => Some((v.id, n as i64)),
            _ => None,
        })
        .collect();
    for block in function.blocks.values_mut() {
        block.instructions.retain(|inst| {
            let HirInstruction::Alloca {
                result, ty, count, ..
            } = inst
            else {
                return true;
            };
            let count = match count {
                None => 1,
                Some(count) => match constants.get(count) {
                    Some(n) if *n >= 0 => *n as usize,
                    _ => return true,
                },
            };
            storage.push((*result, size_of_hir_ty(ty) * count));
            false
        });
    }
    for (result, bytes) in storage {
        let made = allocate(function, result, bytes);
        prologue.push(made);
    }
}

/// Have `entry`, made from the signature [`hold_across_suspension`] left,
/// take and give values as `declared` says.
pub fn adapt_entry(entry: &mut HirFunction, declared: &HirFunctionSignature) {
    let mut prologue = Vec::new();
    for (index, param) in declared.params.iter().enumerate() {
        let Some(how) = held(&param.ty) else { continue };
        let inner = entry.signature.params[index].id;
        let given = value(
            entry,
            param.ty.clone(),
            HirValueKind::Parameter(index as u32),
        );
        entry.signature.params[index].id = given;
        entry.signature.params[index].ty = param.ty.clone();
        let (address, code) = send(entry, how, given, &param.ty);
        prologue.extend(code);
        entry.values[&inner].kind = HirValueKind::Instruction;
        let replaced = IndexMap::from([(inner, address)]);
        for block in entry.blocks.values_mut() {
            for inst in &mut block.instructions {
                inst.replace_uses(&replaced);
            }
        }
    }
    let start = entry.entry_block;
    if let Some(block) = entry.blocks.get_mut(&start) {
        block.instructions.splice(0..0, prologue);
    }
}

/// [`adapt_entry`] for the result of an entry that waits for it.
pub fn adapt_entry_result(entry: &mut HirFunction, declared: &HirFunctionSignature) {
    let Some(ty) = declared.returns.first() else {
        return;
    };
    let Some(how) = held(ty) else { return };
    entry.signature.returns = declared.returns.clone();
    let blocks: Vec<HirId> = entry.blocks.keys().copied().collect();
    for id in blocks {
        let HirTerminator::Return { values } = &entry.blocks[&id].terminator else {
            continue;
        };
        let Some(address) = values.first().copied() else {
            continue;
        };
        let whole = value(entry, ty.clone(), HirValueKind::Instruction);
        let block = &mut entry.blocks[&id];
        block.instructions.push(read(how, address, whole, ty));
        block.terminator = HirTerminator::Return {
            values: vec![whole],
        };
    }
}
