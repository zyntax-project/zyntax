//! Which parameters a function keeps.
//!
//! A pointer parameter that says nothing of who owns it is lowered as
//! borrowed: the caller still has what it passed and is the one to release
//! it. That holds only for a body that does not put the pointer anywhere
//! that outlives the call. This pass reads the bodies and turns a borrowed
//! parameter that is kept into a shared one, which a caller never releases.
//!
//! A parameter that is only handed back stays borrowed: the result is
//! another name for the argument, which the release pass follows.
//!
//! What a function keeps depends on what the functions it calls keep, so
//! the answer grows until it stops.
//!
//! A fiber made in a function is released when the function returns, unless
//! it is kept the same way. A list literal of a fixed size lies in the
//! frame of its function, and moves to the heap when it is kept.

use crate::hir::{
    HirCallable, HirFunction, HirId, HirInstruction, HirModule, HirTerminator, HirType,
    HirValueKind, IdHashMap, IdHashSet, Intrinsic, ParamOwnership,
};

/// What becomes of a pointer a function has.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
struct Fate {
    /// It is somewhere that may outlive the call.
    kept: bool,
    /// The function hands it back.
    returned: bool,
}

const KEPT: Fate = Fate {
    kept: true,
    returned: false,
};

/// Parameters by function, for the functions whose bodies are read.
type Fates = IdHashMap<HirId, Vec<Fate>>;

/// Turn the borrowed parameters of `module` that are kept into shared ones,
/// and release the fibers that are not. A function in `stated` says itself
/// what it borrows.
pub fn settle(module: &mut HirModule, stated: &IdHashSet<HirId>) {
    let mut fates = Fates::default();
    let mut fibers: Vec<HirId> = Vec::new();
    let mut literals: Vec<HirId> = Vec::new();
    for (id, func) in &module.functions {
        if func.is_external || func.blocks.is_empty() {
            continue;
        }
        if func
            .blocks
            .get(&func.entry_block)
            .is_some_and(|b| b.instructions.iter().any(is_new_fiber))
        {
            fibers.push(*id);
        }
        if func.attributes.release_facts.is_some() {
            continue;
        }
        if literals_of(func).next().is_some() {
            literals.push(*id);
        }
        if !stated.contains(id) && func.signature.params.iter().any(|p| assumed(p.ownership)) {
            fates.insert(*id, vec![Fate::default(); func.signature.params.len()]);
        }
    }

    let uses: IdHashMap<HirId, Uses> = fates
        .keys()
        .map(|id| (*id, Uses::of(&module.functions[id])))
        .collect();
    let mut callers: IdHashMap<HirId, Vec<HirId>> = IdHashMap::default();
    for (id, uses) in &uses {
        for callee in &uses.callees {
            callers.entry(*callee).or_default().push(*id);
        }
    }
    let mut asked: Vec<HirId> = fates.keys().copied().collect();
    while !asked.is_empty() {
        let mut changed: IdHashSet<HirId> = IdHashSet::default();
        for id in &asked {
            let func = &module.functions[id];
            let uses = &uses[id];
            for (at, param) in func.signature.params.iter().enumerate() {
                let known = fates[id][at];
                if !assumed(param.ownership) || known.kept {
                    continue;
                }
                let found = follow(func, uses, &uses.params[at], module, &fates);
                if found != known {
                    fates.get_mut(id).expect("a function asked about")[at] = found;
                    changed.insert(*id);
                }
            }
        }
        let mut next: Vec<HirId> = changed
            .iter()
            .filter_map(|id| callers.get(id))
            .flatten()
            .copied()
            .collect();
        next.sort();
        next.dedup();
        asked = next;
    }

    for id in literals {
        let func = &module.functions[&id];
        let uses = Uses::of(func);
        let moved: Vec<HirId> = literals_of(func)
            .filter(|parts| {
                parts
                    .iter()
                    .any(|part| follow(func, &uses, &[*part], module, &fates) != Fate::default())
            })
            .flatten()
            .collect();
        move_to_heap(&mut module.functions[&id], &moved);
    }
    for id in fibers {
        let func = &module.functions[&id];
        let released = released_fibers(func, module, &fates);
        let func = &mut module.functions[&id];
        for block in func.blocks.values_mut() {
            if matches!(block.terminator, HirTerminator::Return { .. }) {
                let drops = released
                    .iter()
                    .map(|fiber| HirInstruction::FiberDrop { fiber: *fiber });
                block.instructions.extend(drops);
            }
        }
    }
    for (id, fates) in fates {
        let params = &mut module.functions[&id].signature.params;
        for (param, fate) in params.iter_mut().zip(fates) {
            if fate.kept && assumed(param.ownership) {
                param.ownership = ParamOwnership::Copied;
            }
        }
    }
}

/// The list literals in the frame of `func`: the header of each, which
/// holds the address of its elements, and the elements.
fn literals_of(func: &HirFunction) -> impl Iterator<Item = [HirId; 2]> + '_ {
    func.blocks.values().flat_map(move |block| {
        let in_frame = |id: HirId| {
            block.instructions.iter().find_map(|inst| match inst {
                HirInstruction::Alloca { result, ty, .. } if *result == id => Some(ty),
                _ => None,
            })
        };
        block.instructions.iter().filter_map(move |inst| {
            let HirInstruction::Store { value, ptr, .. } = inst else {
                return None;
            };
            let header = matches!(in_frame(*ptr)?, HirType::Struct(s)
                if s.name.is_none()
                    && s.fields.len() == 3
                    && s.fields.iter().all(|f| *f == HirType::I64));
            let elements = matches!(in_frame(*value)?, HirType::Array(..));
            (header && elements).then_some([*ptr, *value])
        })
    })
}

/// Make what `moved` names storage that outlives the call.
fn move_to_heap(func: &mut HirFunction, moved: &[HirId]) {
    for id in moved {
        let place = func.blocks.iter().find_map(|(block, of)| {
            let at = of.instructions.iter().position(
                |inst| matches!(inst, HirInstruction::Alloca { result, .. } if result == id),
            )?;
            Some((*block, at))
        });
        let Some((block, at)) = place else {
            continue;
        };
        let HirInstruction::Alloca { ty, .. } = &func.blocks[&block].instructions[at] else {
            continue;
        };
        let size = crate::ssa::hir_ty_size(ty).max(8) as i64;
        let size = func.create_value(
            HirType::I64,
            HirValueKind::Constant(crate::hir::HirConstant::I64(size)),
        );
        func.blocks[&block].instructions[at] = HirInstruction::Call {
            result: Some(*id),
            callee: HirCallable::Intrinsic(Intrinsic::Malloc),
            args: vec![size],
            type_args: vec![],
            const_args: vec![],
            is_tail: false,
        };
    }
}

fn assumed(ownership: ParamOwnership) -> bool {
    ownership == ParamOwnership::Borrowed
}

fn is_new_fiber(inst: &HirInstruction) -> bool {
    matches!(inst, HirInstruction::FiberNew { .. })
}

/// The fibers `func` makes that end with it. Only those of the entry block,
/// which exist on every way out, and none that reaches a phi: which fiber
/// the phi names depends on the way taken.
fn released_fibers(func: &HirFunction, module: &HirModule, fates: &Fates) -> Vec<HirId> {
    let uses = Uses::of(func);
    func.blocks[&func.entry_block]
        .instructions
        .iter()
        .filter(|inst| is_new_fiber(inst))
        .filter_map(HirInstruction::result_id)
        .filter(|fiber| {
            !uses.phis.contains_key(fiber)
                && follow(func, &uses, &[*fiber], module, fates) == Fate::default()
        })
        .collect()
}

/// Where the values of a function are read.
struct Uses {
    instructions: IdHashMap<HirId, Vec<(HirId, usize)>>,
    phis: IdHashMap<HirId, Vec<HirId>>,
    terminators: IdHashMap<HirId, Vec<HirId>>,
    /// The values that stand for each parameter.
    params: Vec<Vec<HirId>>,
    callees: Vec<HirId>,
}

impl Uses {
    fn of(func: &HirFunction) -> Self {
        let mut uses = Uses {
            instructions: IdHashMap::default(),
            phis: IdHashMap::default(),
            terminators: IdHashMap::default(),
            params: vec![Vec::new(); func.signature.params.len()],
            callees: Vec::new(),
        };
        for (id, block) in &func.blocks {
            for phi in &block.phis {
                for (value, _) in &phi.incoming {
                    uses.phis.entry(*value).or_default().push(phi.result);
                }
            }
            for (at, inst) in block.instructions.iter().enumerate() {
                inst.for_each_operand(|value| {
                    let of = uses.instructions.entry(value).or_default();
                    if of.last() != Some(&(*id, at)) {
                        of.push((*id, at));
                    }
                });
                if let HirInstruction::Call {
                    callee: HirCallable::Function(callee),
                    ..
                } = inst
                {
                    uses.callees.push(*callee);
                }
            }
            block.terminator.for_each_operand(|value| {
                uses.terminators.entry(value).or_default().push(*id);
            });
        }
        for value in func.values.values() {
            if let HirValueKind::Parameter(at) = value.kind
                && let Some(of) = uses.params.get_mut(at as usize)
            {
                of.push(value.id);
            }
        }
        uses.callees.sort();
        uses.callees.dedup();
        uses
    }
}

/// What a call to `callee` does with its argument at `at`.
fn passed(callee: &HirCallable, at: usize, module: &HirModule, fates: &Fates) -> Fate {
    let id = match callee {
        HirCallable::Function(id) => id,
        HirCallable::Indirect(_) => return KEPT,
        HirCallable::Symbol(name) => {
            return Fate {
                kept: false,
                returned: crate::drop_insert::symbol_result_aliases_arg(name),
            };
        }
        HirCallable::Intrinsic(Intrinsic::Realloc) => {
            return Fate {
                kept: false,
                returned: at == 0,
            };
        }
        HirCallable::Intrinsic(_) | HirCallable::FuncRef(_) => return Fate::default(),
    };
    if let Some(fate) = fates.get(id).and_then(|fates| fates.get(at)) {
        return *fate;
    }
    let Some(func) = module.functions.get(id) else {
        return KEPT;
    };
    let Some(param) = func.signature.params.get(at) else {
        return KEPT;
    };
    if func.is_external {
        // A body elsewhere is taken at its word.
        return Fate {
            kept: param.ownership == ParamOwnership::Owned,
            returned: false,
        };
    }
    let returned = match &func.attributes.release_facts {
        Some(facts) => facts.returns_param.get(at).copied().unwrap_or(false),
        None => may_hold(&func.signature.returns),
    };
    Fate {
        kept: !matches!(
            param.ownership,
            ParamOwnership::Borrowed | ParamOwnership::BorrowedMut
        ),
        returned,
    }
}

fn may_hold(types: &[HirType]) -> bool {
    types.iter().any(crate::drop_insert::may_be_storage)
}

/// Follow `starts`, which name one pointer, through `func`.
fn follow(
    func: &HirFunction,
    uses: &Uses,
    starts: &[HirId],
    module: &HirModule,
    fates: &Fates,
) -> Fate {
    let mut fate = Fate::default();
    // Names for the pointer, and the places of this call's frame it was
    // put into.
    let mut names: IdHashSet<HirId> = starts.iter().copied().collect();
    let mut places: IdHashSet<HirId> = IdHashSet::default();
    let mut work: Vec<HirId> = starts.to_vec();
    let holds = |id: &HirId| {
        func.values
            .get(id)
            .is_none_or(|v| crate::drop_insert::may_be_storage(&v.ty))
    };
    while let Some(value) = work.pop() {
        let place = places.contains(&value);
        // What follows from `value` is the same kind of thing it is.
        let same = |id: HirId,
                    names: &mut IdHashSet<HirId>,
                    places: &mut IdHashSet<HirId>,
                    work: &mut Vec<HirId>| {
            let set = if place { places } else { names };
            if holds(&id) && set.insert(id) {
                work.push(id);
            }
        };
        for phi in uses.phis.get(&value).into_iter().flatten() {
            same(*phi, &mut names, &mut places, &mut work);
        }
        for (block, at) in uses.instructions.get(&value).into_iter().flatten() {
            match &func.blocks[block].instructions[*at] {
                HirInstruction::Load { result, ptr, .. } => {
                    let elements = func
                        .values
                        .get(ptr)
                        .is_some_and(|v| crate::ssa::is_list_header(&v.ty));
                    if (place || elements) && holds(result) && names.insert(*result) {
                        work.push(*result);
                    }
                }
                HirInstruction::Store {
                    value: put, ptr, ..
                } if *put == value => {
                    if names.contains(ptr) || places.contains(ptr) {
                        continue;
                    }
                    match frame_place(func, *ptr) {
                        Some(of) if !place => {
                            if places.insert(of) {
                                work.push(of);
                            }
                        }
                        _ => return KEPT,
                    }
                }
                HirInstruction::Call {
                    callee: HirCallable::Intrinsic(Intrinsic::Memcpy | Intrinsic::Memmove),
                    args,
                    ..
                } if place && args.get(1) == Some(&value) => {
                    match args.first().and_then(|to| frame_place(func, *to)) {
                        Some(of) => {
                            if places.insert(of) {
                                work.push(of);
                            }
                        }
                        None => return KEPT,
                    }
                }
                HirInstruction::Call {
                    result,
                    callee,
                    args,
                    ..
                } => {
                    for (at, arg) in args.iter().enumerate() {
                        if *arg != value {
                            continue;
                        }
                        let passed = passed(callee, at, module, fates);
                        if passed.kept {
                            return KEPT;
                        }
                        if let Some(result) = result
                            && passed.returned
                        {
                            same(*result, &mut names, &mut places, &mut work);
                        }
                    }
                }
                HirInstruction::IndirectCall { args, .. }
                | HirInstruction::CallClosure { args, .. }
                | HirInstruction::TraitMethodCall { args, .. } => {
                    if args.contains(&value) {
                        return KEPT;
                    }
                }
                HirInstruction::Binary { result, .. }
                | HirInstruction::Unary { result, .. }
                | HirInstruction::Cast { result, .. }
                | HirInstruction::Select { result, .. }
                | HirInstruction::GetElementPtr { result, .. }
                | HirInstruction::ExtractValue { result, .. }
                | HirInstruction::InsertValue { result, .. }
                | HirInstruction::CreateUnion { result, .. }
                | HirInstruction::ExtractUnionValue { result, .. }
                | HirInstruction::CreateTraitObject { result, .. }
                | HirInstruction::UpcastTraitObject { result, .. }
                | HirInstruction::CreateClosure { result, .. }
                | HirInstruction::CreateRef { result, .. }
                | HirInstruction::Deref { result, .. }
                | HirInstruction::Move { result, .. }
                | HirInstruction::Copy { result, .. } => {
                    same(*result, &mut names, &mut places, &mut work);
                }
                // These read or write through it, or ask about it.
                HirInstruction::Store { .. }
                | HirInstruction::Alloca { .. }
                | HirInstruction::GetUnionDiscriminant { .. }
                | HirInstruction::VectorLoad { .. }
                | HirInstruction::VectorStore { .. }
                | HirInstruction::FiberResume { .. }
                | HirInstruction::FiberCancel { .. }
                | HirInstruction::FiberDrop { .. } => {}
                HirInstruction::FiberResumeWith { value: given, .. } if *given != value => {}
                HirInstruction::Atomic { value: given, .. } if *given != Some(value) => {}
                _ => return KEPT,
            }
        }
        for block in uses.terminators.get(&value).into_iter().flatten() {
            match &func.blocks[block].terminator {
                // The address of a place ends with the call.
                HirTerminator::Return { .. } if !place => fate.returned = true,
                HirTerminator::Invoke { .. } => return KEPT,
                _ => {}
            }
        }
    }
    fate
}

/// The storage of this call's frame that `ptr` is in.
fn frame_place(func: &HirFunction, ptr: HirId) -> Option<HirId> {
    let mut at = ptr;
    loop {
        let made = func.blocks.values().find_map(|block| {
            block
                .instructions
                .iter()
                .find(|inst| inst.result_id() == Some(at))
        })?;
        match made {
            HirInstruction::Alloca { .. } => return Some(at),
            HirInstruction::GetElementPtr { ptr, .. } => at = *ptr,
            HirInstruction::Cast { operand, .. } => at = *operand,
            _ => return None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hir::{HirFunctionSignature, HirParam, ParamAttributes};
    use zyntax_typed_ast::InternedString;

    fn pointer() -> HirType {
        HirType::Ptr(std::sync::Arc::new(HirType::I8))
    }

    /// `f(p)` with `body` given `p` and its instructions.
    fn function(
        name: &str,
        returns: Vec<HirType>,
        body: impl FnOnce(&mut HirFunction, HirId) -> Option<HirId>,
    ) -> HirFunction {
        let signature = HirFunctionSignature {
            params: vec![HirParam {
                id: HirId::new(),
                name: InternedString::new_global("p"),
                ty: pointer(),
                attributes: ParamAttributes::default(),
                ownership: ParamOwnership::Borrowed,
            }],
            returns,
            type_params: vec![],
            const_params: vec![],
            lifetime_params: vec![],
            is_variadic: false,
            is_async: false,
            is_fiber: false,
            effects: vec![],
            is_pure: false,
        };
        let mut func = HirFunction::new(InternedString::new_global(name), signature);
        let p = func.create_value(pointer(), HirValueKind::Parameter(0));
        let result = body(&mut func, p);
        let entry = func.entry_block;
        func.blocks[&entry].terminator = HirTerminator::Return {
            values: result.into_iter().collect(),
        };
        func
    }

    fn push(func: &mut HirFunction, inst: HirInstruction) {
        let entry = func.entry_block;
        func.blocks[&entry].instructions.push(inst);
    }

    fn value(func: &mut HirFunction) -> HirId {
        func.create_value(pointer(), HirValueKind::Instruction)
    }

    fn store(value: HirId, ptr: HirId) -> HirInstruction {
        HirInstruction::Store {
            value,
            ptr,
            align: 8,
            volatile: false,
        }
    }

    fn ownership(module: &HirModule, id: HirId) -> ParamOwnership {
        module.functions[&id].signature.params[0].ownership
    }

    fn module(functions: Vec<HirFunction>) -> HirModule {
        let mut module = HirModule::new(InternedString::new_global("m"));
        for func in functions {
            module.functions.insert(func.id, func);
        }
        module
    }

    /// Puts its parameter into storage it makes and returns that.
    fn holder() -> HirFunction {
        function("holder", vec![pointer()], |func, p| {
            let made = value(func);
            push(
                func,
                HirInstruction::Call {
                    result: Some(made),
                    callee: HirCallable::Intrinsic(Intrinsic::Malloc),
                    args: vec![],
                    type_args: vec![],
                    const_args: vec![],
                    is_tail: false,
                },
            );
            push(func, store(p, made));
            Some(made)
        })
    }

    fn calls(callee: HirId) -> HirFunction {
        function("calls", vec![], |func, p| {
            let result = value(func);
            push(
                func,
                HirInstruction::Call {
                    result: Some(result),
                    callee: HirCallable::Function(callee),
                    args: vec![p],
                    type_args: vec![],
                    const_args: vec![],
                    is_tail: false,
                },
            );
            None
        })
    }

    #[test]
    fn one_put_into_what_is_returned_is_kept_by_every_caller() {
        let holder = holder();
        let caller = calls(holder.id);
        let (made, called) = (holder.id, caller.id);
        let mut m = module(vec![caller, holder]);
        settle(&mut m, &IdHashSet::default());
        assert_eq!(ownership(&m, made), ParamOwnership::Copied);
        assert_eq!(ownership(&m, called), ParamOwnership::Copied);
    }

    #[test]
    fn one_handed_back_is_borrowed() {
        let same = function("same", vec![pointer()], |_, p| Some(p));
        let caller = calls(same.id);
        let ids = [same.id, caller.id];
        let mut m = module(vec![same, caller]);
        settle(&mut m, &IdHashSet::default());
        assert_eq!(
            ids.map(|id| ownership(&m, id)),
            [ParamOwnership::Borrowed; 2]
        );
    }

    #[test]
    fn a_place_of_the_frame_keeps_nothing() {
        let local = function("local", vec![], |func, p| {
            let place = value(func);
            push(
                func,
                HirInstruction::Alloca {
                    result: place,
                    ty: pointer(),
                    count: None,
                    align: 8,
                },
            );
            push(func, store(p, place));
            None
        });
        let id = local.id;
        let mut m = module(vec![local]);
        settle(&mut m, &IdHashSet::default());
        assert_eq!(ownership(&m, id), ParamOwnership::Borrowed);
    }

    #[test]
    fn what_a_function_states_stands() {
        let holder = holder();
        let id = holder.id;
        let mut m = module(vec![holder]);
        settle(&mut m, &[id].into_iter().collect());
        assert_eq!(ownership(&m, id), ParamOwnership::Borrowed);
    }
}
