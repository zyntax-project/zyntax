//! An aggregate value that only ever lives in registers becomes its fields.
//!
//! A tuple or struct built by `insertvalue`, read by `extractvalue` and
//! carried by phis is a value the IR never needs the bytes of. Each backend
//! nevertheless gives it storage: Cranelift a stack slot per definition,
//! and the promotion of an escaping alloca a heap allocation per
//! construction. Replacing every such value by one SSA value per field
//! removes the storage, the copies between slots and the phi of an
//! aggregate, which is what keeps a loop-carried tuple out of an OSR frame
//! and out of the LLVM tier.
//!
//! The pass works on webs: the values connected by `insertvalue` (result
//! to aggregate operand), by aggregate phis and by aggregate selects. A
//! web is scalarized when every use of its members is one the pass can
//! rewrite:
//!
//! * `extractvalue` reads a field: the read becomes the field's value.
//! * `insertvalue`, a phi or a select keeps the value inside the web.
//! * A call argument, a return, a stored value or a value inserted into
//!   another aggregate needs the aggregate whole: it is rebuilt there from
//!   its fields, by `insertvalue` into an undefined value, and consumed at
//!   once, so nothing ever aliases a slot that outlives its use.
//!
//! A use as an address (a load or store through the value, a GEP, a cast)
//! is not a value use, and a web with one is left alone. The roots of a
//! web are what starts an aggregate: an undefined or null value, an alloca
//! or a heap allocation typed as the struct (whose fields start undefined),
//! or a parameter, a call result, a load or a field read of a wider aggregate
//! (whose fields are read once where it is defined).
//!
//! One walk over the function finds every web with all its uses, and the
//! webs that do not nest in one another are rewritten together. A nested
//! one is found again in what the rewrite left.
//!
//! Turned off with `ZYNTAX_DISABLE_AGGREGATE_SCALARIZE=1`;
//! `ZYNTAX_TRACE_SCALARIZE=1` prints each web found.

use std::sync::OnceLock;

use indexmap::IndexMap;

use crate::hir::{
    HirCallable, HirConstant, HirFunction, HirId, HirInstruction, HirModule, HirPhi, HirTerminator,
    HirType, HirValue, HirValueKind, IdHashMap, IdHashSet, IdHasher, Intrinsic,
};

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct AggregateScalarizeStats {
    /// Webs rewritten.
    pub webs: usize,
    /// Aggregate values that became fields.
    pub values: usize,
    /// Aggregates rebuilt at a use that needs them whole.
    pub rematerialized: usize,
}

fn disabled() -> bool {
    static DISABLED: OnceLock<bool> = OnceLock::new();
    *DISABLED.get_or_init(|| std::env::var_os("ZYNTAX_DISABLE_AGGREGATE_SCALARIZE").is_some())
}

fn trace() -> bool {
    static TRACE: OnceLock<bool> = OnceLock::new();
    *TRACE.get_or_init(|| std::env::var_os("ZYNTAX_TRACE_SCALARIZE").is_some())
}

pub fn run_module(module: &mut HirModule) -> AggregateScalarizeStats {
    let mut stats = AggregateScalarizeStats::default();
    if disabled() {
        return stats;
    }
    for func in module.functions_to_optimize() {
        if func.is_external || func.signature.is_async {
            continue;
        }
        let s = run_function(func);
        stats.webs += s.webs;
        stats.values += s.values;
        stats.rematerialized += s.rematerialized;
    }
    stats
}

/// Rounds after which nested aggregates are left as they are.
const MAX_ROUNDS: usize = 64;

pub fn run_function(func: &mut HirFunction) -> AggregateScalarizeStats {
    let mut stats = AggregateScalarizeStats::default();
    // Members of webs with a use the pass cannot rewrite. They stay whole
    // whatever a later round makes of their uses.
    let mut skipped: IdHashSet<HirId> = IdHashSet::default();
    for _ in 0..MAX_ROUNDS {
        let Some(mut graph) = Graph::of(func, &skipped) else {
            break;
        };
        let webs = graph.webs();
        let Chosen { webs, again } = graph.choose(webs, &mut skipped);
        if webs.is_empty() {
            break;
        }
        if trace() {
            for web in &webs {
                eprintln!(
                    "[scalarize] {}: web of {} {:?}",
                    func.name.resolve_global().unwrap_or_default(),
                    web.members.len(),
                    web.members
                        .iter()
                        .map(|m| &graph.nodes[*m as usize])
                        .map(|n| (n.id, n.def.describe()))
                        .collect::<Vec<_>>()
                );
            }
        }
        stats.webs += webs.len();
        stats.values += webs.iter().map(|w| w.members.len()).sum::<usize>();
        stats.rematerialized += webs.iter().map(|w| w.escapes.len()).sum::<usize>();
        apply(func, &graph, &webs);
        if !again {
            break;
        }
    }
    stats
}

/// Index of a [`Node`].
type NodeId = u32;

/// A block and a position in it, both by index. The position one past the
/// last instruction is the terminator's.
type Site = (u32, u32);

/// A value of a struct type the pass takes apart.
struct Node {
    id: HirId,
    /// Its type, by index in [`Graph::types`].
    ty: u32,
    def: Def,
    /// Where the function defines it, counted over phis and instructions;
    /// `u32::MAX` for a parameter, a constant or an undefined value.
    order: u32,
    /// Used or defined in a way the pass does not rewrite.
    bad: bool,
    /// Read by an `extractvalue`.
    read: bool,
}

/// How a node is defined.
#[derive(Clone, Copy)]
enum Def {
    /// `insertvalue aggregate, value, [field]`.
    Insert {
        at: Site,
        aggregate: NodeId,
        value: HirId,
        field: usize,
    },
    /// The phi at this index of this block.
    Phi { block: u32, index: u32 },
    Select {
        at: Site,
        condition: HirId,
        true_val: NodeId,
        false_val: NodeId,
    },
    /// Starts undefined: an `Undef` or null value, or the alloca or heap
    /// allocation typed as the struct at `alloc`.
    Fresh { alloc: Option<Site> },
    /// Defined outside the web's own operations; its fields are read
    /// where it is defined: after the instruction at this site, or at the
    /// entry for a parameter or a constant.
    Opaque { at: Option<Site> },
    /// No definition in sight: a value some earlier rewrite left behind,
    /// which the pass will not build on.
    Dangling,
}

impl Def {
    fn describe(self) -> &'static str {
        match self {
            Def::Insert { .. } => "insert",
            Def::Phi { .. } => "phi",
            Def::Select { .. } => "select",
            Def::Fresh { alloc: Some(_) } => "alloc",
            Def::Fresh { alloc: None } => "undef",
            Def::Opaque { at: Some(_) } => "opaque",
            Def::Opaque { at: None } => "opaque-entry",
            Def::Dangling => "dangling",
        }
    }
}

/// The function's nodes, what joins them into webs, and their uses.
struct Graph {
    types: Vec<HirType>,
    nodes: Vec<Node>,
    node_of: IdHashMap<HirId, NodeId>,
    /// Union-find over nodes: a node's parent, itself at a web's root.
    parent: Vec<NodeId>,
    /// Field reads, by what they read.
    extracts: Vec<(NodeId, Site)>,
    /// Uses that need the value whole.
    escapes: Vec<(NodeId, Site)>,
    /// Releases of a node as an allocation.
    frees: Vec<(NodeId, Site)>,
    /// A node and one it is inserted into or read out of.
    nested: Vec<(NodeId, NodeId)>,
}

/// Nodes connected through insertvalue operands and results, phi
/// incomings and results, and select arms and results.
#[derive(Default)]
struct Web {
    /// In the order the function defines them, then parameters, constants
    /// and undefined values.
    members: Vec<NodeId>,
    extracts: Vec<(NodeId, Site)>,
    escapes: Vec<(NodeId, Site)>,
    frees: Vec<Site>,
    /// The webs, by index, that hold or are held by a member.
    nested: Vec<NodeId>,
    bad: bool,
}

struct Chosen {
    webs: Vec<Web>,
    /// Whether rewriting them leaves webs to look for.
    again: bool,
}

/// Whether the pass takes values of `ty` apart. A growable list's header
/// is not: a callee edits it in place at the caller's address, so it is a
/// value with an identity, not fields.
fn taken_apart(ty: &HirType) -> bool {
    matches!(ty, HirType::Struct(st)
        if !st.fields.is_empty() && !crate::abi::is_growable_list_header(st))
}

fn fields_of(ty: &HirType) -> &[HirType] {
    match ty {
        HirType::Struct(st) => &st.fields,
        _ => &[],
    }
}

impl Graph {
    /// `None` when the function has no value to take apart.
    fn of(func: &HirFunction, skipped: &IdHashSet<HirId>) -> Option<Self> {
        let mut types: Vec<HirType> = Vec::new();
        let mut nodes: Vec<Node> = Vec::new();
        let mut node_of: IdHashMap<HirId, NodeId> = IdHashMap::default();
        for value in func.values.values() {
            if !taken_apart(&value.ty) {
                continue;
            }
            let ty = types
                .iter()
                .position(|t| *t == value.ty)
                .unwrap_or_else(|| {
                    types.push(value.ty.clone());
                    types.len() - 1
                });
            let def = match &value.kind {
                // A null aggregate stands in on a path that never builds
                // the value. It has no bytes, so its fields are as
                // undefined as an undef's.
                HirValueKind::Undef => Def::Fresh { alloc: None },
                HirValueKind::Constant(c) if !matches!(c, HirConstant::Struct(_)) => {
                    Def::Fresh { alloc: None }
                }
                HirValueKind::Parameter(_)
                | HirValueKind::Constant(_)
                | HirValueKind::Global(_) => Def::Opaque { at: None },
                _ => Def::Dangling,
            };
            node_of.insert(value.id, nodes.len() as NodeId);
            nodes.push(Node {
                id: value.id,
                ty: ty as u32,
                def,
                order: u32::MAX,
                bad: skipped.contains(&value.id),
                read: false,
            });
        }
        if nodes.is_empty() {
            return None;
        }
        let mut graph = Graph {
            types,
            parent: (0..nodes.len() as NodeId).collect(),
            nodes,
            node_of,
            extracts: Vec::new(),
            escapes: Vec::new(),
            frees: Vec::new(),
            nested: Vec::new(),
        };
        graph.walk(func);
        Some(graph)
    }

    /// Fill in definitions, webs and uses.
    fn walk(&mut self, func: &HirFunction) {
        let node_of = std::mem::take(&mut self.node_of);
        let node = |id: &HirId| node_of.get(id).copied();
        let mut order = 0u32;
        for (b, block) in func.blocks.values().enumerate() {
            let b = b as u32;
            for (index, phi) in block.phis.iter().enumerate() {
                let result = node(&phi.result);
                let index = index as u32;
                self.define(result, Def::Phi { block: b, index }, &mut order);
                for (v, _) in &phi.incoming {
                    self.join(result, node(v));
                }
            }
            for (i, inst) in block.instructions.iter().enumerate() {
                let at = (b, i as u32);
                let result = inst.result_id().and_then(|r| node(&r));
                let mut def = Def::Opaque { at: Some(at) };
                match inst {
                    HirInstruction::ExtractValue {
                        aggregate, indices, ..
                    } => {
                        if let Some(read) = node(aggregate) {
                            let n = &mut self.nodes[read as usize];
                            n.read = true;
                            let fields = fields_of(&self.types[n.ty as usize]).len();
                            n.bad |= indices.first().is_none_or(|f| *f as usize >= fields);
                            self.extracts.push((read, at));
                            if let Some(result) = result {
                                self.nested.push((result, read));
                            }
                        }
                    }
                    HirInstruction::InsertValue {
                        aggregate,
                        value,
                        indices,
                        ..
                    } => {
                        let base = node(aggregate);
                        self.join(result, base);
                        match (result, base, indices.as_slice()) {
                            (Some(result), Some(base), [field]) => {
                                let n = &mut self.nodes[result as usize];
                                let field = *field as usize;
                                n.bad |= field >= fields_of(&self.types[n.ty as usize]).len();
                                def = Def::Insert {
                                    at,
                                    aggregate: base,
                                    value: *value,
                                    field,
                                };
                            }
                            // An insertion deeper than one field.
                            _ => self.refuse([result, base]),
                        }
                        if let Some(value) = node(value) {
                            self.escapes.push((value, at));
                            if let Some(result) = result {
                                self.nested.push((value, result));
                            }
                        }
                    }
                    HirInstruction::Select {
                        condition,
                        true_val,
                        false_val,
                        ..
                    } => {
                        self.refuse([node(condition)]);
                        let (t, f) = (node(true_val), node(false_val));
                        self.join(result, t);
                        self.join(result, f);
                        if let (Some(true_val), Some(false_val)) = (t, f) {
                            def = Def::Select {
                                at,
                                condition: *condition,
                                true_val,
                                false_val,
                            };
                        }
                    }
                    HirInstruction::Call { callee, args, .. } => {
                        if let HirCallable::Indirect(v) = callee {
                            self.refuse([node(v)]);
                        }
                        match (callee, args.as_slice()) {
                            (HirCallable::Intrinsic(Intrinsic::Free), [released]) => {
                                if let Some(released) = node(released) {
                                    self.frees.push((released, at));
                                }
                            }
                            _ => self.escape(args, at, &node),
                        }
                        if matches!(callee, HirCallable::Intrinsic(Intrinsic::Malloc)) {
                            def = Def::Fresh { alloc: Some(at) };
                        }
                    }
                    HirInstruction::IndirectCall { func_ptr, args, .. } => {
                        self.refuse([node(func_ptr)]);
                        self.escape(args, at, &node);
                    }
                    HirInstruction::Store { value, ptr, .. } => {
                        self.refuse([node(ptr)]);
                        self.escape(&[*value], at, &node);
                    }
                    HirInstruction::AsyncSaveSlot { frame, value, .. } => {
                        self.refuse([node(frame)]);
                        self.escape(&[*value], at, &node);
                    }
                    other => {
                        // Anything else reading a node treats it as an
                        // address, or in a way this pass does not follow.
                        other.for_each_operand(|id| self.refuse([node(&id)]));
                        if matches!(other, HirInstruction::Alloca { count: None, .. }) {
                            def = Def::Fresh { alloc: Some(at) };
                        }
                    }
                }
                self.define(result, def, &mut order);
            }
            let end = (b, block.instructions.len() as u32);
            match &block.terminator {
                HirTerminator::Return { values } => self.escape(values, end, &node),
                HirTerminator::Invoke { args, .. } => self.escape(args, end, &node),
                HirTerminator::CondBranch { condition, .. } => self.refuse([node(condition)]),
                HirTerminator::Switch { value, .. } | HirTerminator::PatternMatch { value, .. } => {
                    self.refuse([node(value)])
                }
                _ => {}
            }
        }
        self.node_of = node_of;
    }

    /// Record the definition of `result`, in the order the function's
    /// definitions are walked.
    fn define(&mut self, result: Option<NodeId>, def: Def, order: &mut u32) {
        let Some(result) = result else { return };
        let n = &mut self.nodes[result as usize];
        if !matches!(n.def, Def::Fresh { alloc: None }) {
            n.def = def;
        }
        n.order = *order;
        *order += 1;
    }

    fn refuse<const N: usize>(&mut self, nodes: [Option<NodeId>; N]) {
        for n in nodes.into_iter().flatten() {
            self.nodes[n as usize].bad = true;
        }
    }

    /// The root of the web `n` is in.
    fn root(&mut self, mut n: NodeId) -> NodeId {
        while self.parent[n as usize] != n {
            let up = self.parent[self.parent[n as usize] as usize];
            self.parent[n as usize] = up;
            n = up;
        }
        n
    }

    /// Put an operation's result and one of its aggregate operands in one
    /// web. They must agree on their type, or a field list means
    /// different things to different members.
    fn join(&mut self, result: Option<NodeId>, operand: Option<NodeId>) {
        match (result, operand) {
            (Some(a), Some(b)) if self.nodes[a as usize].ty == self.nodes[b as usize].ty => {
                let (a, b) = (self.root(a), self.root(b));
                self.parent[a.max(b) as usize] = a.min(b);
            }
            _ => self.refuse([result, operand]),
        }
    }

    /// The nodes among `args`, each needed whole at `at`.
    fn escape(&mut self, args: &[HirId], at: Site, node: &impl Fn(&HirId) -> Option<NodeId>) {
        for (i, a) in args.iter().enumerate() {
            if let Some(n) = node(a)
                && !args[..i].contains(a)
            {
                self.escapes.push((n, at));
            }
        }
    }

    /// The webs holding a phi or an instruction's result, in the order of
    /// their first.
    fn webs(&mut self) -> Vec<Web> {
        let mut members: Vec<NodeId> = (0..self.nodes.len() as NodeId).collect();
        members.sort_by_key(|m| self.nodes[*m as usize].order);
        const NONE: u32 = u32::MAX;
        let mut web_of = vec![NONE; self.nodes.len()];
        let mut webs: Vec<Web> = Vec::new();
        for m in members {
            let root = self.root(m);
            let n = &self.nodes[m as usize];
            if web_of[root as usize] == NONE {
                if n.order == u32::MAX {
                    continue;
                }
                web_of[root as usize] = webs.len() as u32;
                webs.push(Web::default());
            }
            let web = &mut webs[web_of[root as usize] as usize];
            web.members.push(m);
            web.bad |= n.bad || matches!(n.def, Def::Dangling);
        }
        for (n, at) in std::mem::take(&mut self.extracts) {
            let web = web_of[self.root(n) as usize];
            if web != NONE {
                webs[web as usize].extracts.push((n, at));
            }
        }
        for (n, at) in std::mem::take(&mut self.escapes) {
            let web = web_of[self.root(n) as usize];
            if web != NONE {
                webs[web as usize].escapes.push((n, at));
            }
        }
        for (n, at) in std::mem::take(&mut self.frees) {
            let web = web_of[self.root(n) as usize];
            if web != NONE {
                // Freeing an allocation the web starts from goes with the
                // allocation.
                if matches!(self.nodes[n as usize].def, Def::Fresh { alloc: Some(_) }) {
                    webs[web as usize].frees.push(at);
                } else {
                    webs[web as usize].escapes.push((n, at));
                }
            }
        }
        for (a, b) in std::mem::take(&mut self.nested) {
            let (a, b) = (web_of[self.root(a) as usize], web_of[self.root(b) as usize]);
            if a != NONE && b != NONE {
                webs[a as usize].nested.push(b);
                webs[b as usize].nested.push(a);
            }
        }
        webs
    }

    /// The webs to rewrite together: each worth it, and none nested in
    /// another, so that no rewrite touches what another reads.
    fn choose(&self, webs: Vec<Web>, skipped: &mut IdHashSet<HirId>) -> Chosen {
        let mut taken = vec![false; webs.len()];
        let mut again = false;
        let mut chosen = Vec::new();
        for (i, web) in webs.into_iter().enumerate() {
            if !self.worth_it(&web) {
                continue;
            }
            if web.bad || !self.insertions_end(&web) {
                skipped.extend(web.members.iter().map(|m| self.nodes[*m as usize].id));
                continue;
            }
            if web.nested.iter().any(|w| taken[*w as usize]) {
                again = true;
                continue;
            }
            taken[i] = true;
            // A field that is itself an aggregate is read by what read
            // the field, which can make its own web worth it.
            again |= self.fields(&web).iter().any(taken_apart);
            chosen.push(web);
        }
        Chosen {
            webs: chosen,
            again,
        }
    }

    fn fields(&self, web: &Web) -> &[HirType] {
        fields_of(self.type_of(web))
    }

    fn type_of(&self, web: &Web) -> &HirType {
        &self.types[self.nodes[web.members[0] as usize].ty as usize]
    }

    /// Whether scalarizing removes something: a phi of the aggregate, or
    /// a field read of a member built by insertion.
    fn worth_it(&self, web: &Web) -> bool {
        web.members.iter().any(|m| {
            let n = &self.nodes[*m as usize];
            match n.def {
                Def::Phi { .. } => true,
                Def::Insert { .. } | Def::Fresh { .. } => n.read,
                _ => false,
            }
        })
    }

    /// Whether every chain of insertions starts from something else. In
    /// code nothing reaches, one can lead back to itself.
    fn insertions_end(&self, web: &Web) -> bool {
        let mut known: IdHashSet<NodeId> = IdHashSet::default();
        let mut chain: Vec<NodeId> = Vec::new();
        for m in &web.members {
            let mut at = *m;
            while let Def::Insert { aggregate, .. } = self.nodes[at as usize].def
                && !known.contains(&at)
            {
                if chain.len() > web.members.len() {
                    return false;
                }
                chain.push(at);
                at = aggregate;
            }
            known.extend(chain.drain(..));
        }
        true
    }
}

fn new_value(func: &mut HirFunction, ty: HirType, kind: HirValueKind) -> HirId {
    let id = HirId::new();
    func.values.insert(
        id,
        HirValue {
            id,
            ty,
            kind,
            span: None,
        },
    );
    id
}

/// Make every link of the chain of replacements `id` starts name its end.
fn settle(replacements: &mut IndexMap<HirId, HirId, IdHasher>, id: HirId) {
    let mut end = id;
    for _ in 0..replacements.len() {
        match replacements.get(&end) {
            Some(&next) => end = next,
            None => break,
        }
    }
    let mut link = id;
    while link != end {
        let Some(next) = replacements.insert(link, end) else {
            break;
        };
        link = next;
    }
}

/// What a rewrite changes in the instruction lists.
#[derive(Default)]
struct Edits {
    /// New instructions, each placed before the original instruction at
    /// its site; several at one site keep their order.
    added: Vec<(Site, HirInstruction)>,
    removed: Vec<Site>,
}

impl Edits {
    fn apply(mut self, func: &mut HirFunction) {
        self.added.sort_by_key(|(at, _)| *at);
        self.removed.sort_unstable();
        self.removed.dedup();
        let mut added = self.added.into_iter().peekable();
        let mut removed = self.removed.into_iter().peekable();
        for (b, block) in func.blocks.values_mut().enumerate() {
            let b = b as u32;
            let here = |at: &Site| at.0 == b;
            if !added.peek().is_some_and(|(at, _)| here(at)) && !removed.peek().is_some_and(here) {
                continue;
            }
            let old = std::mem::take(&mut block.instructions);
            let mut out = Vec::with_capacity(old.len());
            for (i, inst) in old.into_iter().enumerate() {
                let at = (b, i as u32);
                while let Some((_, new)) = added.next_if(|(a, _)| *a == at) {
                    out.push(new);
                }
                if removed.next_if_eq(&at).is_none() {
                    out.push(inst);
                }
            }
            while let Some((_, new)) = added.next_if(|(at, _)| here(at)) {
                out.push(new);
            }
            block.instructions = out;
        }
    }
}

/// Rewrite the function around `webs`, none of which is nested in another.
fn apply(func: &mut HirFunction, graph: &Graph, webs: &[Web]) {
    let node = |m: NodeId| &graph.nodes[m as usize];
    let mut edits = Edits::default();
    let mut deleted_values: IdHashSet<HirId> = IdHashSet::default();
    // The field values of each member.
    let mut fields: Vec<Vec<HirId>> = vec![Vec::new(); graph.nodes.len()];

    // Roots, phis and selects get their field ids first; insertions
    // follow from their operands. Backwards, so that at the entry, where
    // several webs read a parameter, the first web's reads come last.
    for web in webs.iter().rev() {
        let types = graph.fields(web);
        for m in &web.members {
            let kind = match node(*m).def {
                Def::Insert { .. } => continue,
                Def::Fresh { .. } => HirValueKind::Undef,
                _ => HirValueKind::Instruction,
            };
            let ids: Vec<HirId> = types
                .iter()
                .map(|ty| new_value(func, ty.clone(), kind.clone()))
                .collect();
            if let Def::Opaque { at } = node(*m).def {
                let at = match at {
                    Some((block, i)) => (block, i + 1),
                    None => {
                        let entry = func.blocks.get_index_of(&func.entry_block);
                        (entry.unwrap_or(0) as u32, 0)
                    }
                };
                for (i, (id, ty)) in ids.iter().zip(types).enumerate() {
                    let read = HirInstruction::ExtractValue {
                        result: *id,
                        ty: ty.clone(),
                        aggregate: node(*m).id,
                        indices: vec![i as u32],
                    };
                    edits.added.push((at, read));
                }
            }
            fields[*m as usize] = ids;
        }
    }
    let mut chain: Vec<(NodeId, HirId, usize)> = Vec::new();
    for m in webs.iter().flat_map(|w| &w.members) {
        let mut at = *m;
        while fields[at as usize].is_empty()
            && let Def::Insert {
                aggregate,
                value,
                field,
                ..
            } = node(at).def
        {
            chain.push((at, value, field));
            at = aggregate;
        }
        while let Some((built, value, field)) = chain.pop() {
            let mut ids = fields[at as usize].clone();
            ids[field] = value;
            fields[built as usize] = ids;
            at = built;
        }
    }

    // Field reads become the fields. A field value that is itself a
    // rewritten read follows the chain to what replaces it.
    let mut replacements: IndexMap<HirId, HirId, IdHasher> = IndexMap::default();
    for (read, at) in webs.iter().flat_map(|w| &w.extracts) {
        let inst = &mut func.blocks[at.0 as usize].instructions[at.1 as usize];
        let HirInstruction::ExtractValue {
            result,
            aggregate,
            indices,
            ..
        } = inst
        else {
            continue;
        };
        let field = fields[*read as usize][indices[0] as usize];
        if indices.len() == 1 {
            replacements.insert(*result, field);
            edits.removed.push(*at);
            deleted_values.insert(*result);
        } else {
            *aggregate = field;
            indices.remove(0);
        }
    }
    for i in 0..replacements.len() {
        let read = *replacements.get_index(i).expect("in range").0;
        settle(&mut replacements, read);
    }
    for ids in &mut fields {
        for id in ids {
            *id = replacements.get(id).copied().unwrap_or(*id);
        }
    }

    // Field phis and selects, and the removal of what they replace.
    let mut deleted_phis: IdHashSet<HirId> = IdHashSet::default();
    let mut new_phis: Vec<(u32, HirPhi)> = Vec::new();
    for web in webs {
        let types = graph.fields(web);
        edits.removed.extend(&web.frees);
        for m in &web.members {
            let own = &fields[*m as usize];
            let id = node(*m).id;
            match node(*m).def {
                Def::Phi { block, index } => {
                    let phi = &func.blocks[block as usize].phis[index as usize];
                    let incoming: Vec<(NodeId, HirId)> = phi
                        .incoming
                        .iter()
                        .map(|(v, b)| (graph.node_of[v], *b))
                        .collect();
                    for (i, ty) in types.iter().enumerate() {
                        new_phis.push((
                            block,
                            HirPhi {
                                result: own[i],
                                ty: ty.clone(),
                                incoming: incoming
                                    .iter()
                                    .map(|(v, b)| (fields[*v as usize][i], *b))
                                    .collect(),
                            },
                        ));
                    }
                    deleted_phis.insert(id);
                }
                Def::Select {
                    at,
                    condition,
                    true_val,
                    false_val,
                } => {
                    // Placed after the renames, so it takes the new name
                    // here.
                    let condition = replacements.get(&condition).copied().unwrap_or(condition);
                    for (i, ty) in types.iter().enumerate() {
                        let select = HirInstruction::Select {
                            result: own[i],
                            ty: ty.clone(),
                            condition,
                            true_val: fields[true_val as usize][i],
                            false_val: fields[false_val as usize][i],
                        };
                        edits.added.push((at, select));
                    }
                    edits.removed.push(at);
                }
                Def::Insert { at, .. } | Def::Fresh { alloc: Some(at) } => edits.removed.push(at),
                Def::Fresh { alloc: None } | Def::Opaque { .. } | Def::Dangling => continue,
            }
            deleted_values.insert(id);
        }
    }

    // The renames come before the rebuilt aggregates take their places.
    if !replacements.is_empty() {
        for block in func.blocks.values_mut() {
            for inst in &mut block.instructions {
                inst.replace_uses(&replacements);
            }
            block.terminator.replace_uses(&replacements);
            for (v, _) in block.phis.iter_mut().flat_map(|p| &mut p.incoming) {
                *v = replacements.get(v).copied().unwrap_or(*v);
            }
        }
    }

    // Uses that need the whole value: rebuild it there.
    for web in webs {
        let ty = graph.type_of(web);
        for (m, at) in &web.escapes {
            let mut whole = new_value(func, ty.clone(), HirValueKind::Undef);
            for (i, field) in fields[*m as usize].iter().enumerate() {
                let next = new_value(func, ty.clone(), HirValueKind::Instruction);
                let insert = HirInstruction::InsertValue {
                    result: next,
                    ty: ty.clone(),
                    aggregate: whole,
                    value: *field,
                    indices: vec![i as u32],
                };
                edits.added.push((*at, insert));
                whole = next;
            }
            let mut rebuilt: IndexMap<HirId, HirId, IdHasher> = IndexMap::default();
            rebuilt.insert(node(*m).id, whole);
            let block = &mut func.blocks[at.0 as usize];
            match block.instructions.get_mut(at.1 as usize) {
                Some(inst) => inst.replace_uses(&rebuilt),
                None => block.terminator.replace_uses(&rebuilt),
            }
        }
    }

    if !deleted_phis.is_empty() {
        for block in func.blocks.values_mut() {
            block.phis.retain(|p| !deleted_phis.contains(&p.result));
        }
    }
    for (block, phi) in new_phis {
        func.blocks[block as usize].phis.push(phi);
    }
    edits.apply(func);
    func.values.retain(|id, _| !deleted_values.contains(id));
}
