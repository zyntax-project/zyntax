//! Structured control flow from a HIR control-flow graph.
//!
//! WebAssembly has no jump, only `block`, `loop` and `if` with branches to
//! what encloses them. A reducible graph fits those directly, by one walk
//! of its dominator tree (Norman Ramsey, "Beyond Relooper: Recursive
//! Translation of Unstructured Control Flow to Structured Control Flow",
//! ICFP 2022):
//!
//! * a block some branch goes back to opens a `loop`, and going back is a
//!   branch to that `loop`;
//! * a block several forward branches reach follows a `block` around the
//!   code of its immediate dominator, and reaching it is a branch out of
//!   that `block`;
//! * any other block has one way in, and its code stands where that branch
//!   would.
//!
//! A graph with a loop entered at two places has no such form. It runs as
//! a `loop` around a `br_table` on the number of the next block.

use super::{Result, WasmEmitError};
use crate::analysis::DominatorTree;
use crate::hir::{HirBlock, HirFunction, HirId, IdHashMap, IdHashSet};
use wasm_encoder::{BlockType, Instruction as WasmInst};

pub(super) type Code = Vec<WasmInst<'static>>;

/// How a block hands control on, once the code of its terminator is out.
pub(super) enum Exit {
    /// The code already left the function, or cannot be reached.
    Leaves,
    Goto(HirId),
    /// An `i32` condition is on the stack.
    If {
        then: HirId,
        otherwise: HirId,
    },
    /// Tests run in order, each leaving an `i32`; the first one that holds
    /// takes its target.
    Tests {
        tests: Vec<(Code, HirId)>,
        default: HirId,
    },
    /// `index` leaves an `i32` index into `targets`; one past the end takes
    /// `default`.
    Table {
        index: Code,
        targets: Vec<HirId>,
        default: HirId,
    },
}

/// The parts of a function body control flow is arranged around.
pub(super) trait BlockCode {
    /// The instructions of `block` and the operands its [`Exit`] reads.
    fn block(&mut self, out: &mut Code, block: HirId) -> Result<Exit>;

    /// The values the phis of `to` take when control comes from `from`,
    /// all read before any is written.
    fn edge(&mut self, out: &mut Code, from: HirId, to: HirId) -> Result<()>;

    /// A fresh `i32` local.
    fn new_index_local(&mut self) -> u32;
}

/// The blocks control can reach and how they nest.
pub(super) struct Shape {
    tree: DominatorTree,
    /// Blocks a branch goes back to.
    headers: IdHashSet<HirId>,
    /// Blocks more than one forward branch reaches.
    merges: IdHashSet<HirId>,
    reducible: bool,
}

impl Shape {
    pub(super) fn of(func: &HirFunction) -> Result<Self> {
        // The edges come from the terminators: the lists on the blocks
        // are not kept up by every pass.
        let mut skeleton = HirFunction::new(func.name, func.signature.clone());
        skeleton.entry_block = func.entry_block;
        skeleton.blocks.clear();
        for (id, block) in &func.blocks {
            let mut bare = HirBlock::new(*id);
            bare.terminator = block.terminator.clone();
            skeleton.blocks.insert(*id, bare);
        }
        skeleton.rebuild_cfg_edges();
        if !skeleton.blocks.contains_key(&skeleton.entry_block) {
            return Err(WasmEmitError::Unsupported(
                "a function without a body".into(),
            ));
        }

        let tree = DominatorTree::new(&skeleton);
        let mut headers = IdHashSet::default();
        let mut forward: IdHashMap<HirId, u32> = IdHashMap::default();
        let mut reducible = true;
        for (at, from) in tree.rpo().iter().enumerate() {
            for to in &skeleton.blocks[from].successors {
                let Some(position) = tree.rpo_position(*to) else {
                    return Err(WasmEmitError::Unsupported(format!(
                        "a branch to {to:?}, which is not a block of the function"
                    )));
                };
                if position <= at {
                    headers.insert(*to);
                    reducible &= tree.dominates(*to, *from);
                } else {
                    *forward.entry(*to).or_default() += 1;
                }
            }
        }
        let merges = forward
            .into_iter()
            .filter(|(_, ways_in)| *ways_in > 1)
            .map(|(block, _)| block)
            .collect();
        Ok(Self {
            tree,
            headers,
            merges,
            reducible,
        })
    }

    /// Write the body of the function: `code` supplies the blocks, this
    /// the structure around them.
    pub(super) fn emit(&self, out: &mut Code, code: &mut impl BlockCode) -> Result<()> {
        if self.reducible {
            self.emit_structured(out, code)?;
        } else {
            self.emit_dispatch(out, code)?;
        }
        // Control never comes here; the validator wants the function's
        // results on the stack all the same.
        if !matches!(out.last(), Some(WasmInst::Return)) {
            out.push(WasmInst::Unreachable);
        }
        Ok(())
    }

    fn goes_back(&self, from: HirId, to: HirId) -> bool {
        self.tree.rpo_position(to) <= self.tree.rpo_position(from)
    }

    fn emit_structured(&self, out: &mut Code, code: &mut impl BlockCode) -> Result<()> {
        // A work list in place of recursion: the tree of a straight-line
        // body is as deep as the body is long.
        let mut work = vec![Step::Node(self.tree.entry())];
        let mut labels: Vec<Label> = Vec::new();
        while let Some(step) = work.pop() {
            match step {
                Step::Node(block) => {
                    if self.headers.contains(&block) {
                        out.push(WasmInst::Loop(BlockType::Empty));
                        labels.push(Label::Start(block));
                        work.push(Step::Close);
                    }
                    let mut after: Vec<HirId> = self
                        .tree
                        .children(block)
                        .iter()
                        .copied()
                        .filter(|child| self.merges.contains(child))
                        .collect();
                    // The last one in the order of the graph is outermost,
                    // so each can still branch to those after it.
                    after.sort_by_key(|child| std::cmp::Reverse(self.tree.rpo_position(*child)));
                    for child in after {
                        out.push(WasmInst::Block(BlockType::Empty));
                        labels.push(Label::Before(child));
                        work.push(Step::Node(child));
                        work.push(Step::Close);
                    }
                    work.push(Step::Body(block));
                }
                Step::Body(block) => match code.block(out, block)? {
                    Exit::Leaves => {}
                    Exit::Goto(to) => work.push(Step::Edge(block, to)),
                    Exit::If { then, otherwise } => {
                        out.push(WasmInst::If(BlockType::Empty));
                        labels.push(Label::Plain);
                        work.push(Step::Close);
                        work.push(Step::Edge(block, otherwise));
                        work.push(Step::Code(vec![WasmInst::Else]));
                        work.push(Step::Edge(block, then));
                    }
                    Exit::Tests { tests, default } => {
                        work.push(Step::Edge(block, default));
                        for (test, to) in tests.into_iter().rev() {
                            work.push(Step::Close);
                            work.push(Step::Edge(block, to));
                            work.push(Step::OpenIf);
                            work.push(Step::Code(test));
                        }
                    }
                    Exit::Table {
                        index,
                        targets,
                        default,
                    } => {
                        let (arms, indices, last) = table_arms(&targets, default);
                        for arm in arms.iter().rev() {
                            out.push(WasmInst::Block(BlockType::Empty));
                            labels.push(Label::Plain);
                            work.push(Step::Edge(block, *arm));
                            work.push(Step::Close);
                        }
                        out.extend(index);
                        out.push(WasmInst::BrTable(indices.into(), last));
                    }
                },
                Step::Edge(from, to) => {
                    code.edge(out, from, to)?;
                    let label = if self.goes_back(from, to) {
                        Label::Start(to)
                    } else if self.merges.contains(&to) {
                        Label::Before(to)
                    } else {
                        work.push(Step::Node(to));
                        continue;
                    };
                    let depth = labels
                        .iter()
                        .rev()
                        .position(|open| *open == label)
                        .ok_or_else(|| {
                            WasmEmitError::Validation(format!("no enclosing label for {to:?}"))
                        })?;
                    out.push(WasmInst::Br(depth as u32));
                }
                Step::Code(code) => out.extend(code),
                Step::OpenIf => {
                    out.push(WasmInst::If(BlockType::Empty));
                    labels.push(Label::Plain);
                }
                Step::Close => {
                    out.push(WasmInst::End);
                    labels.pop();
                }
            }
        }
        Ok(())
    }

    fn emit_dispatch(&self, out: &mut Code, code: &mut impl BlockCode) -> Result<()> {
        // The entry is first in the order, and a local starts at zero.
        let next = code.new_index_local();
        let blocks = self.tree.rpo();
        let count = blocks.len() as u32;
        out.push(WasmInst::Loop(BlockType::Empty));
        for _ in blocks {
            out.push(WasmInst::Block(BlockType::Empty));
        }
        out.push(WasmInst::LocalGet(next));
        out.push(WasmInst::BrTable(
            (0..count).collect::<Vec<u32>>().into(),
            0,
        ));
        for (at, block) in blocks.iter().enumerate() {
            out.push(WasmInst::End);
            // What still encloses this block's code inside the loop.
            let depth = count - at as u32 - 1;
            match code.block(out, *block)? {
                Exit::Leaves => {}
                Exit::Goto(to) => self.jump(out, code, *block, to, next, depth)?,
                Exit::If { then, otherwise } => {
                    out.push(WasmInst::If(BlockType::Empty));
                    self.jump(out, code, *block, then, next, depth + 1)?;
                    out.push(WasmInst::Else);
                    self.jump(out, code, *block, otherwise, next, depth + 1)?;
                    out.push(WasmInst::End);
                }
                Exit::Tests { tests, default } => {
                    for (test, to) in tests {
                        out.extend(test);
                        out.push(WasmInst::If(BlockType::Empty));
                        self.jump(out, code, *block, to, next, depth + 1)?;
                        out.push(WasmInst::End);
                    }
                    self.jump(out, code, *block, default, next, depth)?;
                }
                Exit::Table {
                    index,
                    targets,
                    default,
                } => {
                    let (arms, indices, last) = table_arms(&targets, default);
                    for _ in &arms {
                        out.push(WasmInst::Block(BlockType::Empty));
                    }
                    out.extend(index);
                    out.push(WasmInst::BrTable(indices.into(), last));
                    for (i, arm) in arms.iter().enumerate() {
                        out.push(WasmInst::End);
                        let open = (arms.len() - i - 1) as u32;
                        self.jump(out, code, *block, *arm, next, depth + open)?;
                    }
                }
            }
        }
        out.push(WasmInst::End);
        Ok(())
    }

    /// Go round the dispatch loop to `to`, `depth` labels inside it.
    fn jump(
        &self,
        out: &mut Code,
        code: &mut impl BlockCode,
        from: HirId,
        to: HirId,
        next: u32,
        depth: u32,
    ) -> Result<()> {
        code.edge(out, from, to)?;
        let index = self
            .tree
            .rpo_position(to)
            .ok_or(WasmEmitError::UnknownValue(to))?;
        out.push(WasmInst::I32Const(index as i32));
        out.push(WasmInst::LocalSet(next));
        out.push(WasmInst::Br(depth));
        Ok(())
    }
}

/// What is left to write, last first.
enum Step {
    /// A block and every block it dominates.
    Node(HirId),
    /// A block alone, inside the labels its children need.
    Body(HirId),
    /// The way from one block to another.
    Edge(HirId, HirId),
    Code(Code),
    OpenIf,
    Close,
}

/// What a branch out to an enclosing construct reaches.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Label {
    /// The start of a loop, at its header.
    Start(HirId),
    /// The end of a `block`, which this block follows.
    Before(HirId),
    /// Nothing branches here.
    Plain,
}

/// The distinct destinations of a table, the arm each index takes, and the
/// arm of the default.
fn table_arms(targets: &[HirId], default: HirId) -> (Vec<HirId>, Vec<u32>, u32) {
    let mut arms: Vec<HirId> = Vec::new();
    let mut arm = |to: HirId| match arms.iter().position(|known| *known == to) {
        Some(at) => at as u32,
        None => {
            arms.push(to);
            arms.len() as u32 - 1
        }
    };
    let indices = targets.iter().map(|to| arm(*to)).collect();
    let last = arm(default);
    (arms, indices, last)
}

/// A straight run of cases starting at `low`: the target of each value
/// from `low` up, gaps going to `default`. `None` where a chain of tests is
/// the smaller code.
pub(super) fn dense_cases(cases: &[(i64, HirId)], default: HirId) -> Option<(i64, Vec<HirId>)> {
    const FEWEST: usize = 4;
    const WIDEST: i64 = 1024;
    if cases.len() < FEWEST {
        return None;
    }
    let low = cases.iter().map(|(value, _)| *value).min()?;
    let high = cases.iter().map(|(value, _)| *value).max()?;
    let span = high.checked_sub(low)?.checked_add(1)?;
    if span > WIDEST || span > 3 * cases.len() as i64 {
        return None;
    }
    let mut targets = vec![default; span as usize];
    // The first case naming a value is the one that takes it.
    for (value, to) in cases.iter().rev() {
        targets[(value - low) as usize] = *to;
    }
    Some((low, targets))
}
