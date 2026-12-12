//! Loop-only regions.
//!
//! A region made by [`super::outline`] runs from a loop header to the end
//! of the function, so an interpreted frame that leaves into it never
//! comes back. A loop-only region is the natural loop of the header alone.
//! It returns the number of the exit it left through, and writes the
//! values that exit hands on into the frame it was called with. The frame
//! then continues in the interpreter at the block the exit leads to, so
//! what follows the loop is neither compiled nor waited for.
//!
//! The region and the description of its exits, [`LoopInfo`], come from
//! one body in one pass, so they cannot disagree about the exits' order.

use super::*;
use crate::hir::{
    HirBlock, HirConstant, HirFunctionSignature, HirInstruction, HirParam, HirValue, HirValueKind,
    ParamAttributes,
};

/// One way out of a loop-only region.
#[derive(Debug, Clone)]
pub struct LoopExitInfo {
    /// The block control continues at.
    pub target: HirId,
    /// The loop block the exit leaves from, which the phis at `target`
    /// name as their predecessor.
    pub from: HirId,
    /// The values the region writes into the frame for this exit, each
    /// with its type and byte offset.
    pub outs: Vec<(HirId, HirType, u32)>,
    /// The phis at `target`, as `(phi result, incoming value)` for the
    /// edge this exit is.
    pub copies: Vec<(HirId, HirId)>,
}

/// What a frame needs to leave the interpreter into a loop-only region
/// and to continue after it.
#[derive(Debug, Clone)]
pub struct LoopInfo {
    /// The function the region is.
    pub region: HirId,
    /// Whether the last frame to run the region has left it: a tier above
    /// has nothing to gain from compiling it then.
    pub exited: Arc<std::sync::atomic::AtomicBool>,
    /// The live-ins the region reads from the frame: value, type, offset.
    pub live_ins: Vec<(HirId, HirType, u32)>,
    /// The frame's size and alignment in bytes.
    pub frame_size: u32,
    pub frame_align: u32,
    /// Offset of the slot that holds the frame's own address, which the
    /// region writes its exit values through.
    pub out_slot: u32,
    /// The exits, indexed by the number the region returns.
    pub exits: Vec<LoopExitInfo>,
}

/// A loop-only region as [`Outlined`] describes a region, and how its
/// frames continue.
pub struct OutlinedLoop {
    pub outlined: Outlined,
    pub info: LoopInfo,
}

/// Value in a loop-only site's helper slot that says the loop has no
/// such region: the frame asks for the whole-function region instead.
pub const NO_LOOP_REGION: usize = 1;

fn loop_infos() -> &'static RwLock<HashMap<(u64, u64), Arc<LoopInfo>>> {
    static INFOS: OnceLock<RwLock<HashMap<(u64, u64), Arc<LoopInfo>>>> = OnceLock::new();
    INFOS.get_or_init(|| RwLock::new(HashMap::new()))
}

/// Record how frames continue after the region published at `site`.
/// Before the helper is published, which makes it reachable.
pub fn publish_loop_info(bead_id: u64, site: u64, info: Arc<LoopInfo>) {
    region_exits()
        .write()
        .unwrap()
        .insert(info.region, Arc::clone(&info.exited));
    loop_infos().write().unwrap().insert((bead_id, site), info);
}

fn region_exits() -> &'static RwLock<HashMap<HirId, Arc<std::sync::atomic::AtomicBool>>> {
    static EXITS: OnceLock<RwLock<HashMap<HirId, Arc<std::sync::atomic::AtomicBool>>>> =
        OnceLock::new();
    EXITS.get_or_init(|| RwLock::new(HashMap::new()))
}

/// Whether `region`, a loop-only region, was run and left: the loop it
/// holds is over, and code for it is of no use to a frame.
pub fn loop_region_exited(region: HirId) -> bool {
    region_exits()
        .read()
        .unwrap()
        .get(&region)
        .is_some_and(|exited| exited.load(std::sync::atomic::Ordering::Acquire))
}

/// How frames continue after the region published at `site`.
pub fn loop_info_for(bead_id: u64, site: u64) -> Option<Arc<LoopInfo>> {
    loop_infos().read().unwrap().get(&(bead_id, site)).cloned()
}

/// Whether loop-only regions are made. `ZYNTAX_DISABLE_LOOP_REGIONS=1`
/// gives every interpreted frame the whole-function region instead; safe
/// to run with.
pub fn loop_regions_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("ZYNTAX_DISABLE_LOOP_REGIONS").is_none())
}

/// Whether a value of `ty` can be written to a frame slot and read back
/// by the interpreter as it stands.
fn plain_scalar(ty: &HirType) -> bool {
    matches!(
        ty,
        HirType::Bool
            | HirType::I8
            | HirType::I16
            | HirType::I32
            | HirType::I64
            | HirType::U8
            | HirType::U16
            | HirType::U32
            | HirType::U64
            | HirType::F32
            | HirType::F64
            | HirType::Ptr(_)
    )
}

/// `term` with each edge to `from` leading to `to` instead.
fn redirect(term: &mut HirTerminator, from: HirId, to: HirId) {
    let swap = |t: &mut HirId| {
        if *t == from {
            *t = to;
        }
    };
    match term {
        HirTerminator::Branch { target } => swap(target),
        HirTerminator::CondBranch {
            true_target,
            false_target,
            ..
        } => {
            swap(true_target);
            swap(false_target);
        }
        HirTerminator::Switch { cases, default, .. } => {
            for (_, t) in cases {
                swap(t);
            }
            swap(default);
        }
        _ => {}
    }
}

/// [`outline_loop_with_facts`] without facts about the module's callees.
pub fn outline_loop(
    function: &HirFunction,
    header: HirId,
    region_id: HirId,
    region_name: zyntax_typed_ast::InternedString,
) -> Option<OutlinedLoop> {
    outline_loop_with_facts(
        function,
        header,
        region_id,
        region_name,
        &Default::default(),
        &Default::default(),
    )
}

/// Outline the natural loop of `header` in `function` as a function of
/// its own (see the module documentation). `region_id` names it; the
/// adapter takes a fresh id. `None` where the loop cannot stand alone:
/// an instruction or terminator the region cannot carry, a value that
/// does not travel in a frame slot, or a function that returns through a
/// destination.
pub(crate) fn outline_loop_with_facts(
    function: &HirFunction,
    header: HirId,
    region_id: HirId,
    region_name: zyntax_typed_ast::InternedString,
    nonnull_callees: &crate::hir::IdHashSet<HirId>,
    allocation_callees: &crate::hir::IdHashSet<HirId>,
) -> Option<OutlinedLoop> {
    #[cfg(feature = "allocation-audit")]
    let _allocations = crate::allocation_audit::Scope::enter(crate::allocation_audit::Phase::Osr);
    fn say(function: &HirFunction, why: &str) {
        if osr_trace_enabled() {
            eprintln!(
                "[osr] loop region {}: {why}",
                function.name.resolve_global().unwrap_or_default()
            );
        }
    }
    macro_rules! refuse {
        ($why:expr) => {{
            say(function, $why);
            return None;
        }};
    }
    if function.signature.returns.len() > 1 {
        refuse!("the function returns several values");
    }
    function.blocks.get(&header)?;
    let dominators = Dominators::compute(function);
    let body = loop_bodies(function, &[header], &dominators).pop()?;
    let ordinal = loop_ordinal_of(function, header)?;
    let in_loop: Vec<HirId> = function
        .blocks
        .keys()
        .copied()
        .filter(|b| body.contains(b))
        .collect();
    for b in &in_loop {
        let block = &function.blocks[b];
        // An alloca lives in the region's own frame, which the region's
        // return ends; what follows the loop may still use it.
        if !block
            .instructions
            .iter()
            .all(|inst| layout_supports(inst) && !matches!(inst, HirInstruction::Alloca { .. }))
        {
            refuse!("an instruction the region cannot carry");
        }
        // A block that returns cannot reach the loop's back edge, so
        // none is in the loop.
        match &block.terminator {
            HirTerminator::Branch { .. }
            | HirTerminator::CondBranch { .. }
            | HirTerminator::Switch { .. } => {}
            _ => refuse!("a terminator the region cannot carry"),
        }
    }

    // Live-ins: the header's phis, then every value the loop reads and
    // does not define, which dominates the header (the loop is entered
    // there alone).
    let local_defs = locally_defined_in(function, &in_loop);
    let header_block = &function.blocks[&header];
    let mut live_ins: Vec<HirId> = header_block.phis.iter().map(|p| p.result).collect();
    let mut live_in_types: Vec<HirType> = header_block.phis.iter().map(|p| p.ty.clone()).collect();
    let phi_count = live_ins.len();
    let mut seen: IdSet = live_ins.iter().copied().collect();
    for b in &in_loop {
        let block = &function.blocks[b];
        for inst in &block.instructions {
            inst.for_each_operand(|used| {
                consider_live_in(
                    function,
                    used,
                    &local_defs,
                    &mut seen,
                    &mut live_ins,
                    &mut live_in_types,
                );
            });
        }
        for used in terminator_uses(&block.terminator) {
            consider_live_in(
                function,
                used,
                &local_defs,
                &mut seen,
                &mut live_ins,
                &mut live_in_types,
            );
        }
        for phi in &block.phis {
            for (value, pred) in &phi.incoming {
                if body.contains(pred) {
                    consider_live_in(
                        function,
                        *value,
                        &local_defs,
                        &mut seen,
                        &mut live_ins,
                        &mut live_in_types,
                    );
                }
            }
        }
    }
    if live_ins.len() >= OSR_MAX_LIVE_INS {
        refuse!("too many live-ins");
    }
    if live_in_types.iter().any(|t| frame_size_of(t) == 0) {
        refuse!("a live-in has no frame layout");
    }

    // What the code after the loop reads of what the loop defines.
    let mut def_block: crate::hir::IdHashMap<HirId, HirId> = Default::default();
    let mut def_type: crate::hir::IdHashMap<HirId, HirType> = Default::default();
    for b in &in_loop {
        let block = &function.blocks[b];
        for phi in &block.phis {
            def_block.insert(phi.result, *b);
            def_type.insert(phi.result, phi.ty.clone());
        }
        for inst in &block.instructions {
            if let Some(result) = inst.result_id() {
                def_block.insert(result, *b);
                if let Some(v) = function.values.get(&result) {
                    def_type.insert(result, v.ty.clone());
                }
            }
        }
    }
    // What the code after the loop needs of what the loop defines: a value
    // an instruction or terminator there reads, or that a phi there that
    // is itself needed takes. A phi nothing needs is not a use.
    let mut escapes: Vec<HirId> = Vec::new();
    {
        let mut needed = IdSet::default();
        let mut note = |used: HirId| {
            needed.insert(used);
        };
        for (id, block) in &function.blocks {
            if body.contains(id) {
                continue;
            }
            for inst in &block.instructions {
                inst.for_each_operand(&mut note);
            }
            for used in terminator_uses(&block.terminator) {
                note(used);
            }
        }
        loop {
            let before = needed.len();
            for (id, block) in &function.blocks {
                if body.contains(id) {
                    continue;
                }
                for phi in &block.phis {
                    if needed.contains(&phi.result) {
                        needed.extend(phi.incoming.iter().map(|(value, _)| *value));
                    }
                }
            }
            if needed.len() == before {
                break;
            }
        }
        for b in &in_loop {
            let block = &function.blocks[b];
            let defs = block.phis.iter().map(|phi| phi.result).chain(
                block
                    .instructions
                    .iter()
                    .filter_map(|inst| inst.result_id()),
            );
            escapes.extend(defs.filter(|v| needed.contains(v)));
        }
    }

    // An object the loop carries from one pass to the next and the code
    // after it uses is one the region must hand over in memory, where the
    // rest of the function would consume it inside the same code, and the
    // optimiser would not have to make it at all.
    let carried_objects = header_block
        .phis
        .iter()
        .any(|phi| matches!(phi.ty, HirType::Ptr(_)) && escapes.contains(&phi.result));
    if carried_objects {
        refuse!("the loop carries an object the code after it uses");
    }

    // The exits, in the order of the function's blocks.
    let mut exits: Vec<LoopExitInfo> = Vec::new();
    for b in &in_loop {
        let block = &function.blocks[b];
        let mut targets: smallvec::SmallVec<[HirId; 2]> = smallvec::SmallVec::new();
        for s in successors_of(&block.terminator) {
            if !body.contains(&s) && function.blocks.contains_key(&s) && !targets.contains(&s) {
                targets.push(s);
            }
        }
        for t in targets {
            let target = &function.blocks[&t];
            if matches!(block.terminator, HirTerminator::Switch { .. }) && !target.phis.is_empty() {
                // A switch hands its target no phi copies.
                refuse!("a switch leaves the loop for a block with phis");
            }
            let live: Vec<HirId> = escapes
                .iter()
                .copied()
                .filter(|v| dominators.dominates(def_block[v], *b))
                .collect();
            let copies = target
                .phis
                .iter()
                .filter_map(|phi| {
                    phi.incoming
                        .iter()
                        .find(|(_, pred)| pred == b)
                        .map(|(value, _)| (phi.result, *value))
                })
                .collect();
            let outs = match outs_of(live, &def_type) {
                Ok(outs) => outs,
                Err(ty) => refuse!(&format!("an exit hands on a value of type {ty:?}")),
            };
            exits.push(LoopExitInfo {
                target: t,
                from: *b,
                outs,
                copies,
            });
        }
    }

    // The frame: the live-ins, the slot for the frame's own address, and
    // one slot for each value any exit hands back.
    let ptr_u8 = HirType::Ptr(Arc::new(HirType::U8));
    let mut frame_types = live_in_types.clone();
    frame_types.push(ptr_u8.clone());
    let mut frame = OsrFrame::for_types(&frame_types);
    let out_slot = *frame.offsets.last()?;
    let mut slot_of: crate::hir::IdHashMap<HirId, u32> = Default::default();
    for exit in &mut exits {
        for (value, ty, offset) in &mut exit.outs {
            *offset = *slot_of.entry(*value).or_insert_with(|| frame.push(ty));
        }
    }
    if frame.size as usize > 1 << 14 {
        refuse!("the frame is large");
    }

    let nonzero = crate::sign_fold::non_zero(function, nonnull_callees);
    let allocated = crate::allocation_provenance::values(function, allocation_callees);
    let out_id = HirId::new();
    let entry = HirId::new();
    let mut params: Vec<HirParam> = Vec::with_capacity(live_ins.len() + 1);
    let mut values: crate::hir::IdMap<HirId, HirValue> = Default::default();
    // A phi at the header takes the frame's value through a parameter of
    // its own; any other live-in keeps its id.
    let mut entry_values: crate::hir::IdHashMap<HirId, HirId> = Default::default();
    for (i, (id, ty)) in live_ins.iter().zip(&live_in_types).enumerate() {
        let param_id = if i < phi_count {
            let fresh = HirId::new();
            entry_values.insert(*id, fresh);
            fresh
        } else {
            *id
        };
        values.insert(
            param_id,
            HirValue {
                id: param_id,
                ty: ty.clone(),
                kind: HirValueKind::Parameter(i as u32),
                span: None,
            },
        );
        let mut attributes = ParamAttributes::default();
        attributes.nonnull = matches!(ty, HirType::Ptr(_)) && nonzero.contains(id);
        attributes.allocation_backed = matches!(ty, HirType::Ptr(_)) && allocated.contains(id);
        // What the loop releases is the region's; what only the code after
        // it releases is the frame's.
        attributes.release_symbol = live_in_release_symbol(function, *id, Some(&body));
        params.push(HirParam {
            id: param_id,
            name: zyntax_typed_ast::InternedString::new_global(&format!("live_in{i}")),
            ty: ty.clone(),
            attributes,
            ownership: live_in_ownership(function, *id, Some(&body)),
        });
    }
    values.insert(
        out_id,
        HirValue {
            id: out_id,
            ty: ptr_u8.clone(),
            kind: HirValueKind::Parameter(live_ins.len() as u32),
            span: None,
        },
    );
    params.push(HirParam {
        id: out_id,
        name: zyntax_typed_ast::InternedString::new_global("exit_values"),
        ty: ptr_u8.clone(),
        attributes: ParamAttributes::default(),
        ownership: crate::hir::ParamOwnership::default(),
    });
    // The other values the loop names: constants and globals, and its
    // own results.
    for b in &in_loop {
        let block = &function.blocks[b];
        let mut take = |id: HirId| {
            if values.contains_key(&id) {
                return;
            }
            if let Some(v) = function.values.get(&id)
                && !matches!(v.kind, HirValueKind::Parameter(_))
            {
                values.insert(id, v.clone());
            }
        };
        for phi in &block.phis {
            take(phi.result);
            for (value, _) in &phi.incoming {
                take(*value);
            }
        }
        for inst in &block.instructions {
            if let Some(result) = inst.result_id() {
                take(result);
            }
            inst.for_each_operand(&mut take);
        }
        for used in terminator_uses(&block.terminator) {
            take(used);
        }
    }

    let mut blocks: crate::hir::IdMap<HirId, HirBlock> = Default::default();
    let mut entry_block = HirBlock::new(entry);
    entry_block.terminator = HirTerminator::Branch { target: header };
    entry_block.successors = vec![header];
    blocks.insert(entry, entry_block);
    for b in &in_loop {
        let mut block = function.blocks[b].clone();
        let is_header = *b == header;
        for phi in &mut block.phis {
            phi.incoming.retain(|(_, pred)| body.contains(pred));
            if is_header {
                let from_entry = entry_values.get(&phi.result).copied()?;
                phi.incoming.push((from_entry, entry));
            }
        }
        if is_header {
            block.predecessors.push(entry);
        }
        blocks.insert(*b, block);
    }

    // Each exit writes what it hands back and returns its number.
    let new_constant = |values: &mut crate::hir::IdMap<HirId, HirValue>, n: i64| {
        let id = HirId::new();
        values.insert(
            id,
            HirValue {
                id,
                ty: HirType::I64,
                kind: HirValueKind::Constant(HirConstant::I64(n)),
                span: None,
            },
        );
        id
    };
    for (number, exit) in exits.iter().enumerate() {
        let mut stores: Vec<HirInstruction> = Vec::new();
        for (value, ty, offset) in &exit.outs {
            let at = if *offset == 0 {
                out_id
            } else {
                let index = new_constant(&mut values, *offset as i64);
                let at = HirId::new();
                values.insert(
                    at,
                    HirValue {
                        id: at,
                        ty: ptr_u8.clone(),
                        kind: HirValueKind::Instruction,
                        span: None,
                    },
                );
                stores.push(HirInstruction::GetElementPtr {
                    result: at,
                    ty: ptr_u8.clone(),
                    ptr: out_id,
                    indices: vec![index],
                });
                at
            };
            stores.push(HirInstruction::Store {
                value: *value,
                ptr: at,
                align: frame_align_of(ty) as u32,
                volatile: false,
            });
        }
        let returned = new_constant(&mut values, number as i64);
        let ret = HirTerminator::Return {
            values: vec![returned],
        };
        let stub = HirId::new();
        let mut block = HirBlock::new(stub);
        block.instructions = stores;
        block.terminator = ret;
        blocks.insert(stub, block);
        redirect(
            &mut blocks.get_mut(&exit.from)?.terminator,
            exit.target,
            stub,
        );
    }

    let mut region = HirFunction::new(
        region_name,
        HirFunctionSignature {
            params,
            returns: vec![HirType::I64],
            type_params: Vec::new(),
            const_params: Vec::new(),
            lifetime_params: Vec::new(),
            is_variadic: false,
            is_async: false,
            is_fiber: false,
            effects: Vec::new(),
            is_pure: false,
        },
    );
    region.id = region_id;
    region.entry_block = entry;
    region.blocks = blocks;
    region.values = values;
    region.calling_convention = function.calling_convention;
    region.attributes = function.attributes.clone();
    region.attributes.optimized = false;
    region.attributes.deferred = false;
    region.attributes.osr_region = true;
    region.attributes.osr_loop_region = true;
    region.rebuild_cfg_edges();

    // Everything the region reads must be a parameter, a constant, a
    // global or its own.
    let mut defined: IdSet = region
        .values
        .iter()
        .filter(|(_, v)| !matches!(v.kind, HirValueKind::Instruction))
        .map(|(id, _)| *id)
        .collect();
    for b in region.blocks.values() {
        defined.extend(b.phis.iter().map(|p| p.result));
        defined.extend(b.instructions.iter().filter_map(|i| i.result_id()));
    }
    let mut missing: Vec<HirId> = Vec::new();
    for b in region.blocks.values() {
        for p in &b.phis {
            missing.extend(
                p.incoming
                    .iter()
                    .map(|(v, _)| *v)
                    .filter(|v| !defined.contains(v)),
            );
        }
        for inst in &b.instructions {
            inst.for_each_operand(|id| {
                if !defined.contains(&id) {
                    missing.push(id);
                }
            });
        }
        b.terminator.for_each_operand(|id| {
            if !defined.contains(&id) {
                missing.push(id);
            }
        });
    }
    if !missing.is_empty() {
        refuse!(&format!(
            "the region reads {missing:?}, which the frame does not carry"
        ));
    }

    // The adapter: the live-ins arrive under their own ids, as a helper's
    // do, and go straight into the call.
    let mut adapter_ids = live_ins.clone();
    adapter_ids.push(out_id);
    let adapter_entry = HirId::new();
    let adapter_header = HirId::new();
    let mut adapter_values: crate::hir::IdMap<HirId, HirValue> = Default::default();
    for (id, ty) in adapter_ids.iter().zip(&frame_types) {
        adapter_values.insert(
            *id,
            HirValue {
                id: *id,
                ty: ty.clone(),
                kind: HirValueKind::Instruction,
                span: None,
            },
        );
    }
    let result = HirId::new();
    adapter_values.insert(
        result,
        HirValue {
            id: result,
            ty: HirType::I64,
            kind: HirValueKind::Instruction,
            span: None,
        },
    );
    let mut adapter_blocks: crate::hir::IdMap<HirId, HirBlock> = Default::default();
    let mut e = HirBlock::new(adapter_entry);
    e.terminator = HirTerminator::Branch {
        target: adapter_header,
    };
    adapter_blocks.insert(adapter_entry, e);
    let mut h = HirBlock::new(adapter_header);
    h.instructions.push(HirInstruction::Call {
        result: Some(result),
        callee: crate::hir::HirCallable::Function(region_id),
        args: adapter_ids.clone(),
        type_args: Vec::new(),
        const_args: Vec::new(),
        is_tail: false,
    });
    h.terminator = HirTerminator::Return {
        values: vec![result],
    };
    adapter_blocks.insert(adapter_header, h);
    let mut adapter = HirFunction::new(
        zyntax_typed_ast::InternedString::new_global(&format!(
            "{}$adapter",
            region_name.resolve_global().unwrap_or_default()
        )),
        HirFunctionSignature {
            params: Vec::new(),
            returns: vec![HirType::I64],
            type_params: Vec::new(),
            const_params: Vec::new(),
            lifetime_params: Vec::new(),
            is_variadic: false,
            is_async: false,
            is_fiber: false,
            effects: Vec::new(),
            is_pure: false,
        },
    );
    adapter.entry_block = adapter_entry;
    adapter.blocks = adapter_blocks;
    adapter.values = adapter_values;
    adapter.calling_convention = function.calling_convention;
    adapter.rebuild_cfg_edges();
    let adapter_layout = OsrLayout {
        header: adapter_header,
        loop_ordinal: ordinal,
        body_tag: body_tag(function),
        live_ins: adapter_ids,
        live_in_types: frame_types,
        phi_count: 0,
        return_type: HirType::I64,
        frame: frame.clone(),
        destination: None,
        repairs: Vec::new(),
        loop_only: true,
    };
    let info = LoopInfo {
        region: region_id,
        exited: Arc::default(),
        live_ins: live_ins
            .iter()
            .zip(&live_in_types)
            .zip(&frame.offsets)
            .map(|((id, ty), offset)| (*id, ty.clone(), *offset))
            .collect(),
        frame_size: frame.size,
        frame_align: frame.align,
        out_slot,
        exits,
    };
    Some(OutlinedLoop {
        outlined: Outlined {
            function: region,
            adapter,
            adapter_layout,
        },
        info,
    })
}

/// `values` as exit values with their types, offsets to be given; the
/// first type that does not travel as a plain scalar when one does not.
fn outs_of(
    values: Vec<HirId>,
    types: &crate::hir::IdHashMap<HirId, HirType>,
) -> Result<Vec<(HirId, HirType, u32)>, Option<HirType>> {
    values
        .into_iter()
        .map(|v| {
            let ty = types.get(&v).ok_or(None)?;
            if plain_scalar(ty) {
                Ok((v, ty.clone(), 0))
            } else {
                Err(Some(ty.clone()))
            }
        })
        .collect()
}
