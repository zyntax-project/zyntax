//! Calls through function values.
//!
//! A function value is one word. For a function that reads nothing of
//! the one it is written in, the word is the address of its code. For
//! one that does, it is the address of its environment with
//! [`environment_bit`] set: a heap block whose first word is the code
//! address and whose rest holds the captured values. That code takes the
//! environment's address ahead of its declared arguments.
//!
//! SSA construction writes every call through a function value as an
//! indirect call. [`resolve_calls`] gives each what its value needs. A
//! value made in the calling function is called directly; any other goes
//! through a small function that tests the bit, which the inliner folds
//! into the caller.

use crate::hir::{
    BinaryOp, CallingConvention, CastOp, HirCallable, HirConstant, HirFunction,
    HirFunctionSignature, HirFunctionType, HirId, HirInstruction, HirParam, HirTerminator, HirType,
    HirTypeParam, HirValueKind, IdHashMap, IdHashSet, InlineHint, ParamAttributes, ParamOwnership,
};
use std::sync::Arc;
use zyntax_typed_ast::InternedString;

/// The bit set in a function value that is an environment's address. No
/// code or heap address has it: the top bit of a word is outside the
/// address space a process is given.
pub(crate) fn environment_bit() -> i64 {
    if crate::target_pointer_size() == 8 {
        i64::MIN
    } else {
        1 << 31
    }
}

/// The type of an environment's address.
pub(crate) fn environment_type() -> HirType {
    HirType::Ptr(Arc::new(HirType::USize))
}

/// A function value made in the function being built.
#[derive(Debug, Clone, Copy)]
pub(crate) struct MadeValue {
    pub code: HirId,
    pub environment: Option<MadeEnvironment>,
}

/// The environment of a [`MadeValue`], and the two values between its
/// address and the function value: the address as a word, then the word
/// with the bit set.
#[derive(Debug, Clone, Copy)]
pub(crate) struct MadeEnvironment {
    pub pointer: HirId,
    pub word: HirId,
    pub marked: HirId,
}

/// The calling functions made so far, by the shape of the call.
pub(crate) type Callers = IdHashMap<HirFunctionType, HirId>;

/// Give each indirect call of `func` through a function value the form
/// its value needs; see the module's documentation. `made` are the
/// function values built in `func`, by value. A calling function this
/// needs and `callers` does not have is added to both `callers` and
/// `added`.
pub(crate) fn resolve_calls(
    func: &mut HirFunction,
    made: &IdHashMap<HirId, MadeValue>,
    callers: &mut Callers,
    added: &mut Vec<HirFunction>,
) {
    let mut known = made.clone();
    for block in func.blocks.values() {
        for inst in &block.instructions {
            let (value, code) = match inst {
                HirInstruction::Call {
                    result: Some(result),
                    callee: HirCallable::FuncRef(code),
                    ..
                } => (*result, *code),
                HirInstruction::CreateClosure {
                    result,
                    function,
                    captures,
                    ..
                } if captures.is_empty() => (*result, *function),
                _ => continue,
            };
            known.entry(value).or_insert(MadeValue {
                code,
                environment: None,
            });
        }
    }

    // A template's calling function is a template of the same
    // parameters, specialized with it.
    let type_params: &[HirTypeParam] = &func.signature.type_params;
    let type_arguments: Vec<HirType> = type_params
        .iter()
        .map(|p| HirType::Opaque(p.name))
        .collect();
    let values = &func.values;
    for block in func.blocks.values_mut() {
        for inst in &mut block.instructions {
            let HirInstruction::Call {
                result,
                callee,
                args,
                type_args,
                ..
            } = inst
            else {
                continue;
            };
            let HirCallable::Indirect(target) = &*callee else {
                continue;
            };
            let target = *target;
            if let Some(value) = known.get(&target) {
                *callee = HirCallable::Function(value.code);
                if let Some(environment) = value.environment {
                    args.insert(0, environment.pointer);
                }
                continue;
            }
            let Some(HirType::Function(_)) = values.get(&target).map(|v| &v.ty) else {
                continue;
            };
            let type_of = |v: &HirId| values.get(v).map(|v| v.ty.clone());
            let Some(params) = args.iter().map(type_of).collect::<Option<Vec<_>>>() else {
                continue;
            };
            let shape = HirFunctionType {
                params,
                returns: result.as_ref().and_then(type_of).into_iter().collect(),
                lifetime_params: vec![],
                is_variadic: false,
            };
            let caller = *callers.entry(shape).or_insert_with_key(|shape| {
                let caller = calling_function(shape, type_params);
                let id = caller.id;
                added.push(caller);
                id
            });
            args.insert(0, target);
            *callee = HirCallable::Function(caller);
            *type_args = type_arguments.clone();
        }
    }
    drop_unread_words(func, made);
}

/// Remove the words of function values nothing reads once every call of
/// them is direct: an environment whose address is in no other value
/// does not outlive the function.
fn drop_unread_words(func: &mut HirFunction, made: &IdHashMap<HirId, MadeValue>) {
    if made.values().all(|v| v.environment.is_none()) {
        return;
    }
    let mut read: IdHashSet<HirId> = IdHashSet::default();
    for block in func.blocks.values() {
        for phi in &block.phis {
            read.extend(phi.incoming.iter().map(|(v, _)| *v));
        }
        for inst in &block.instructions {
            inst.for_each_operand(|v| {
                read.insert(v);
            });
        }
        block.terminator.for_each_operand(|v| {
            read.insert(v);
        });
    }
    let mut unread: IdHashSet<HirId> = IdHashSet::default();
    for (value, made) in made {
        if let Some(environment) = made.environment
            && !read.contains(value)
        {
            unread.extend([*value, environment.marked, environment.word]);
        }
    }
    if unread.is_empty() {
        return;
    }
    for block in func.blocks.values_mut() {
        block
            .instructions
            .retain(|inst| inst.result_id().is_none_or(|r| !unread.contains(&r)));
    }
}

/// `call(f, args...)`: the function whose code `f` names, called with
/// `args`, and with its environment ahead of them when it has one.
fn calling_function(shape: &HirFunctionType, type_params: &[HirTypeParam]) -> HirFunction {
    let id = HirId::new();
    let value_type = HirType::Function(Box::new(shape.clone()));
    let param = |index: usize, ty: HirType| HirParam {
        id: HirId::new(),
        name: InternedString::new_global(&format!("a{index}")),
        ty,
        attributes: ParamAttributes::default(),
        ownership: ParamOwnership::default(),
    };
    let params: Vec<HirParam> = std::iter::once(value_type.clone())
        .chain(shape.params.iter().cloned())
        .enumerate()
        .map(|(i, ty)| param(i, ty))
        .collect();
    let signature = HirFunctionSignature {
        params,
        returns: shape.returns.clone(),
        type_params: type_params.to_vec(),
        const_params: vec![],
        lifetime_params: vec![],
        is_variadic: false,
        is_async: false,
        is_fiber: false,
        effects: vec![],
        is_pure: false,
    };
    let name = InternedString::new_global(&format!("__call_value_{}", id.as_u32()));
    let mut func = HirFunction::new(name, signature);
    func.id = id;
    func.calling_convention = CallingConvention::C;
    func.attributes.inline = InlineHint::Hint;

    let given: Vec<HirId> = func
        .signature
        .params
        .clone()
        .into_iter()
        .enumerate()
        .map(|(i, p)| func.create_value(p.ty, HirValueKind::Parameter(i as u32)))
        .collect();
    let (value, args) = (given[0], &given[1..]);
    let entry = func.entry_block;
    let plain = func.create_block();
    let with_environment = func.create_block();

    let word = cast(&mut func, entry, CastOp::PtrToInt, value, HirType::I64);
    let bit = constant(&mut func, environment_bit());
    let marked = binary(&mut func, entry, BinaryOp::And, word, bit, HirType::I64);
    let zero = constant(&mut func, 0);
    let is_plain = binary(&mut func, entry, BinaryOp::Eq, marked, zero, HirType::Bool);
    func.blocks[&entry].set_terminator(HirTerminator::CondBranch {
        condition: is_plain,
        true_target: plain,
        false_target: with_environment,
    });

    call_and_return(&mut func, plain, value, args.to_vec());

    let mask = constant(&mut func, environment_bit().wrapping_sub(1));
    let address = binary(
        &mut func,
        with_environment,
        BinaryOp::And,
        word,
        mask,
        HirType::I64,
    );
    let environment = cast(
        &mut func,
        with_environment,
        CastOp::IntToPtr,
        address,
        environment_type(),
    );
    let code = func.create_value(HirType::USize, HirValueKind::Instruction);
    func.blocks[&with_environment].add_instruction(HirInstruction::Load {
        result: code,
        ty: HirType::USize,
        ptr: environment,
        align: crate::target_pointer_size() as u32,
        volatile: false,
    });
    let mut taking_environment = shape.clone();
    taking_environment.params.insert(0, environment_type());
    let code = cast(
        &mut func,
        with_environment,
        CastOp::IntToPtr,
        code,
        HirType::Function(Box::new(taking_environment)),
    );
    let args = std::iter::once(environment)
        .chain(args.iter().copied())
        .collect();
    call_and_return(&mut func, with_environment, code, args);
    func.rebuild_cfg_edges();
    func
}

fn constant(func: &mut HirFunction, value: i64) -> HirId {
    func.create_value(
        HirType::I64,
        HirValueKind::Constant(HirConstant::I64(value)),
    )
}

fn cast(func: &mut HirFunction, block: HirId, op: CastOp, operand: HirId, ty: HirType) -> HirId {
    let result = func.create_value(ty.clone(), HirValueKind::Instruction);
    func.blocks[&block].add_instruction(HirInstruction::Cast {
        op,
        result,
        ty,
        operand,
    });
    result
}

/// A binary instruction on two words, giving a `result_type`.
fn binary(
    func: &mut HirFunction,
    block: HirId,
    op: BinaryOp,
    left: HirId,
    right: HirId,
    result_type: HirType,
) -> HirId {
    let result = func.create_value(result_type, HirValueKind::Instruction);
    func.blocks[&block].add_instruction(HirInstruction::Binary {
        op,
        result,
        ty: HirType::I64,
        left,
        right,
    });
    result
}

/// Call the code at `target` and return what it gives.
fn call_and_return(func: &mut HirFunction, block: HirId, target: HirId, args: Vec<HirId>) {
    let returns = func.signature.returns.first().cloned();
    let result = returns.map(|ty| func.create_value(ty, HirValueKind::Instruction));
    let block = &mut func.blocks[&block];
    block.add_instruction(HirInstruction::Call {
        result,
        callee: HirCallable::Indirect(target),
        args,
        type_args: vec![],
        const_args: vec![],
        is_tail: false,
    });
    block.set_terminator(HirTerminator::Return {
        values: result.into_iter().collect(),
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn word_function() -> HirType {
        HirType::Function(Box::new(HirFunctionType {
            params: vec![HirType::I64],
            returns: vec![HirType::I64],
            lifetime_params: vec![],
            is_variadic: false,
        }))
    }

    /// A function whose entry calls `target` with one word.
    fn calling(target_type: HirType) -> (HirFunction, HirId) {
        let signature = HirFunctionSignature {
            params: vec![],
            returns: vec![HirType::I64],
            type_params: vec![],
            const_params: vec![],
            lifetime_params: vec![],
            is_variadic: false,
            is_async: false,
            is_fiber: false,
            effects: vec![],
            is_pure: false,
        };
        let mut func = HirFunction::new(InternedString::new_global("f"), signature);
        let target = func.create_value(target_type, HirValueKind::Instruction);
        let arg = constant(&mut func, 1);
        let entry = func.entry_block;
        call_and_return(&mut func, entry, target, vec![arg]);
        (func, target)
    }

    fn only_call(func: &HirFunction) -> (&HirCallable, &Vec<HirId>) {
        let mut calls = func
            .blocks
            .values()
            .flat_map(|b| &b.instructions)
            .filter_map(|inst| match inst {
                HirInstruction::Call { callee, args, .. } => Some((callee, args)),
                _ => None,
            });
        let call = calls.next().expect("a call");
        assert!(calls.next().is_none(), "one call");
        call
    }

    #[test]
    fn a_value_made_here_is_called_directly_with_its_environment() {
        let (mut func, target) = calling(word_function());
        let pointer = func.create_value(environment_type(), HirValueKind::Instruction);
        let code = HirId::new();
        let mut made = IdHashMap::default();
        made.insert(
            target,
            MadeValue {
                code,
                environment: Some(MadeEnvironment {
                    pointer,
                    word: HirId::new(),
                    marked: HirId::new(),
                }),
            },
        );
        let mut added = Vec::new();
        resolve_calls(&mut func, &made, &mut Callers::default(), &mut added);
        let (callee, args) = only_call(&func);
        assert!(matches!(callee, HirCallable::Function(id) if *id == code));
        assert_eq!(args[0], pointer);
        assert_eq!(args.len(), 2);
        assert!(added.is_empty());
    }

    #[test]
    fn a_value_from_elsewhere_is_called_through_one_shared_function() {
        let (mut first, target) = calling(word_function());
        let (mut second, _) = calling(word_function());
        let mut callers = Callers::default();
        let mut added = Vec::new();
        resolve_calls(&mut first, &IdHashMap::default(), &mut callers, &mut added);
        resolve_calls(&mut second, &IdHashMap::default(), &mut callers, &mut added);
        assert_eq!(added.len(), 1, "calls of one shape share the function");
        let (callee, args) = only_call(&first);
        assert!(matches!(callee, HirCallable::Function(id) if *id == added[0].id));
        assert_eq!(args[0], target);
    }

    #[test]
    fn a_call_through_a_plain_address_is_left_alone() {
        let (mut func, target) = calling(HirType::USize);
        let mut added = Vec::new();
        resolve_calls(
            &mut func,
            &IdHashMap::default(),
            &mut Callers::default(),
            &mut added,
        );
        assert!(matches!(only_call(&func).0, HirCallable::Indirect(id) if *id == target));
        assert!(added.is_empty());
    }
}
