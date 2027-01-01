//! Which storage an aggregate value held by address may share.
//!
//! The interpreter and the Cranelift and WebAssembly backends hold a struct
//! or an array as the address of storage belonging to the definition that
//! made it, one block per definition for the whole frame. An SSA value then keeps its
//! contents as long as two rules hold, and this module decides both, so
//! the tiers agree:
//!
//! * An `insertvalue` writes into its base's storage only where nothing
//!   else reads the base. Any other one works on a copy.
//! * A phi merging a value its own block dominates outlives the next run
//!   of that definition, as a loop header's phi does. It keeps a copy.
//!   Every other use of a value comes before its definition runs again.
//!
//! An alloca or an allocation typed as the aggregate is an address, and
//! what is built on one stays in place. So does a growable list's header,
//! which callees edit at the caller's address.

use crate::abi::{Pass, pass_of};
use crate::hir::{
    HirCallable, HirFunction, HirId, HirInstruction, HirType, HirValueKind, IdHashMap, IdHashSet,
    Intrinsic,
};

#[derive(Debug, Default)]
pub struct AggregateStorage {
    /// `insertvalue` results that need storage of their own.
    pub copied_inserts: IdHashSet<HirId>,
    /// Phi results that need storage of their own.
    pub copied_phis: IdHashSet<HirId>,
}

/// Whether `ty` is an aggregate these rules cover. A union is built whole
/// and never inserted into.
fn covered(ty: &HirType) -> bool {
    match ty {
        HirType::Struct(s) => {
            crate::abi::struct_carried_as_its_field(s).is_none()
                && !crate::abi::is_growable_list_header(s)
        }
        HirType::Array(..) => true,
        _ => false,
    }
}

impl AggregateStorage {
    pub fn of(func: &HirFunction) -> Self {
        let mut storage = Self::default();
        let is_covered = |id: &HirId| func.values.get(id).is_some_and(|v| covered(&v.ty));

        // Per `insertvalue` base: how many insertions start from it, and
        // whether anything else reads it.
        let mut inserts: Vec<(HirId, HirId)> = Vec::new();
        let mut insert_bases: IdHashMap<HirId, u32> = IdHashMap::default();
        for block in func.blocks.values() {
            for inst in &block.instructions {
                if let HirInstruction::InsertValue {
                    result, aggregate, ..
                } = inst
                    && is_covered(aggregate)
                {
                    inserts.push((*result, *aggregate));
                    *insert_bases.entry(*aggregate).or_default() += 1;
                }
            }
        }
        let has_phi = func
            .blocks
            .values()
            .any(|b| b.phis.iter().any(|p| covered(&p.ty)));
        if inserts.is_empty() && !has_phi {
            return storage;
        }

        let addresses = addresses(func, &is_covered);
        let mut read_elsewhere: IdHashSet<HirId> = IdHashSet::default();
        let mut note = |id: HirId| {
            if insert_bases.contains_key(&id) {
                read_elsewhere.insert(id);
            }
        };
        for block in func.blocks.values() {
            for phi in &block.phis {
                phi.incoming.iter().for_each(|(v, _)| note(*v));
            }
            for inst in &block.instructions {
                match inst {
                    HirInstruction::InsertValue { value, .. } => note(*value),
                    other => other.for_each_operand(&mut note),
                }
            }
            block.terminator.for_each_operand(&mut note);
        }

        // Values whose storage no other definition writes: what an
        // insertion made, a load's copy, and the result of a call, except
        // of one that can hand back the storage of an argument.
        let mut own: IdHashSet<HirId> = inserts.iter().map(|(result, _)| *result).collect();
        for block in func.blocks.values() {
            for inst in &block.instructions {
                let fresh = match inst {
                    HirInstruction::Load { .. } => true,
                    HirInstruction::Call { args, .. } => !args.iter().any(|arg| {
                        func.values
                            .get(arg)
                            .is_some_and(|v| pass_of(&v.ty) == Pass::Pointer)
                    }),
                    _ => false,
                };
                if fresh && let Some(result) = inst.result_id() {
                    own.insert(result);
                }
            }
        }
        for (result, base) in &inserts {
            // What an undefined value holds is nobody's to read.
            let undef = func
                .values
                .get(base)
                .is_some_and(|v| matches!(v.kind, HirValueKind::Undef));
            let sole = insert_bases[base] == 1
                && (undef || (own.contains(base) && !read_elsewhere.contains(base)));
            if !sole && !addresses.contains(base) {
                storage.copied_inserts.insert(*result);
            }
        }

        if has_phi {
            storage.find_phis(func, &addresses);
        }
        storage
    }

    fn find_phis(&mut self, func: &HirFunction, addresses: &IdHashSet<HirId>) {
        let dominators = crate::analysis::DominatorTree::of(func);
        let mut def_block: IdHashMap<HirId, HirId> = IdHashMap::default();
        // Phis and selects name storage another definition owns.
        let mut names: IdHashMap<HirId, Vec<HirId>> = IdHashMap::default();
        for (id, block) in &func.blocks {
            for phi in &block.phis {
                if covered(&phi.ty) {
                    def_block.insert(phi.result, *id);
                    names.insert(phi.result, phi.incoming.iter().map(|(v, _)| *v).collect());
                }
            }
            for inst in &block.instructions {
                if let Some(result) = inst.result_id()
                    && func.values.get(&result).is_some_and(|v| covered(&v.ty))
                {
                    def_block.insert(result, *id);
                    if let HirInstruction::Select {
                        true_val,
                        false_val,
                        ..
                    } = inst
                    {
                        names.insert(result, vec![*true_val, *false_val]);
                    }
                }
            }
        }
        for (id, block) in &func.blocks {
            for phi in &block.phis {
                if !covered(&phi.ty) || addresses.contains(&phi.result) {
                    continue;
                }
                let mut seen: IdHashSet<HirId> = IdHashSet::from_iter([phi.result]);
                let mut work: Vec<HirId> = phi.incoming.iter().map(|(v, _)| *v).collect();
                while let Some(value) = work.pop() {
                    if !seen.insert(value) {
                        continue;
                    }
                    if def_block
                        .get(&value)
                        .is_some_and(|b| dominators.dominates(*id, *b))
                    {
                        self.copied_phis.insert(phi.result);
                        break;
                    }
                    work.extend(names.get(&value).into_iter().flatten().copied());
                }
            }
        }
    }
}

/// The values that are an alloca or an allocation, or are built on one.
fn addresses(func: &HirFunction, is_covered: &dyn Fn(&HirId) -> bool) -> IdHashSet<HirId> {
    let mut set: IdHashSet<HirId> = IdHashSet::default();
    for block in func.blocks.values() {
        for inst in &block.instructions {
            if matches!(
                inst,
                HirInstruction::Alloca { .. }
                    | HirInstruction::Call {
                        callee: HirCallable::Intrinsic(Intrinsic::Malloc | Intrinsic::Realloc),
                        ..
                    }
            ) && let Some(result) = inst.result_id()
                && is_covered(&result)
            {
                set.insert(result);
            }
        }
    }
    if set.is_empty() {
        return set;
    }
    loop {
        let before = set.len();
        for block in func.blocks.values() {
            for phi in &block.phis {
                if phi.incoming.iter().any(|(v, _)| set.contains(v)) {
                    set.insert(phi.result);
                }
            }
            for inst in &block.instructions {
                match inst {
                    HirInstruction::InsertValue {
                        result, aggregate, ..
                    } if set.contains(aggregate) => {
                        set.insert(*result);
                    }
                    HirInstruction::Select {
                        result,
                        true_val,
                        false_val,
                        ..
                    } if set.contains(true_val) || set.contains(false_val) => {
                        set.insert(*result);
                    }
                    _ => {}
                }
            }
        }
        if set.len() == before {
            return set;
        }
    }
}
