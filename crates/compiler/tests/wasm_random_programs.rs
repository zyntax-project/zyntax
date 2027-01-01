//! Random call graphs, run as WebAssembly, in the interpreter and as
//! native code of each backend, which have to give the same result.
//!
//! A program is a few functions over integers of every width, floats, nested
//! structs and arrays, and pointers. Its blocks branch forward at random and
//! back to any block while fuel lasts, so loops have several entries and
//! exits, and values cross between blocks by phi and by dominance.
//!
//! The seeds are fixed. `ZYNTAX_RANDOM_PROGRAMS=from..to` runs others.

#![cfg(feature = "wasm-jit")]

mod wasm_support;

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;
use wasm_support::*;
use zyntax_compiler::hir::*;
use zyntax_compiler::hir_interp::{HirInterpreter, value_to_i64};
use zyntax_compiler::value::ZyntaxValue;
use zyntax_compiler::wasm_backend::{WasmHost, WasmProgram};

/// SplitMix64.
struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    fn one_in(&mut self, n: usize) -> bool {
        self.below(n) == 0
    }

    fn pick<T: Clone>(&mut self, of: &[T]) -> T {
        of[self.below(of.len())].clone()
    }
}

const INTS: [HirType; 8] = [
    HirType::I8,
    HirType::U8,
    HirType::I16,
    HirType::U16,
    HirType::I32,
    HirType::U32,
    HirType::I64,
    HirType::U64,
];
const FLOATS: [HirType; 2] = [HirType::F32, HirType::F64];

fn width(ty: &HirType) -> u32 {
    match ty {
        HirType::Bool | HirType::I8 | HirType::U8 => 8,
        HirType::I16 | HirType::U16 => 16,
        HirType::I32 | HirType::U32 | HirType::F32 => 32,
        _ => 64,
    }
}

fn float(ty: &HirType) -> bool {
    matches!(ty, HirType::F32 | HirType::F64)
}

fn signed(ty: &HirType) -> bool {
    matches!(ty, HirType::I8 | HirType::I16 | HirType::I32 | HirType::I64)
}

fn integer(ty: &HirType, v: i64) -> HirConstant {
    match ty {
        HirType::Bool => HirConstant::Bool(v & 1 != 0),
        HirType::I8 => HirConstant::I8(v as i8),
        HirType::U8 => HirConstant::U8(v as u8),
        HirType::I16 => HirConstant::I16(v as i16),
        HirType::U16 => HirConstant::U16(v as u16),
        HirType::I32 => HirConstant::I32(v as i32),
        HirType::U32 => HirConstant::U32(v as u32),
        HirType::I64 => HirConstant::I64(v),
        HirType::U64 => HirConstant::U64(v as u64),
        other => panic!("{other:?} is no integer type"),
    }
}

/// The paths to the scalars of a value of type `ty`, and their types.
fn leaves(ty: &HirType) -> Vec<(Vec<u32>, HirType)> {
    let fields: Vec<HirType> = match ty {
        HirType::Struct(s) => s.fields.to_vec(),
        HirType::Array(element, n) => vec![HirType::clone(element); *n as usize],
        scalar => return vec![(vec![], scalar.clone())],
    };
    let mut out = Vec::new();
    for (i, field) in fields.iter().enumerate() {
        for (path, leaf) in leaves(field) {
            out.push(([vec![i as u32], path].concat(), leaf));
        }
    }
    out
}

/// What callers need to know of a function.
#[derive(Clone)]
struct Made {
    id: HirId,
    params: Vec<HirType>,
    returns: HirType,
}

struct Program {
    random: Random,
    /// The aggregate types of the program. Each function has one of each on
    /// its stack, and addresses of them are passed around.
    aggregates: Vec<HirType>,
    made: Vec<Made>,
    /// Whether the program keeps to what Cranelift code has a form for: no
    /// aggregate constant, no switch straight to a block with phis and no
    /// struct from a call through a pointer.
    portable: bool,
    /// Whether functions are also called through pointers.
    pointers: bool,
}

impl Program {
    fn scalar(&mut self) -> HirType {
        match self.random.below(8) {
            0 => HirType::Bool,
            1 | 2 => self.random.pick(&FLOATS),
            _ => self.random.pick(&INTS),
        }
    }

    fn aggregate(&mut self, depth: usize) -> HirType {
        if depth > 0 && self.random.one_in(4) {
            let element = self.scalar();
            return HirType::Array(Arc::new(element), 4);
        }
        let n = 1 + self.random.below(4);
        let fields: Vec<HirType> = (0..n)
            .map(|_| {
                if depth < 2 && self.random.one_in(4) {
                    self.aggregate(depth + 1)
                } else {
                    self.scalar()
                }
            })
            .collect();
        structure(&fields)
    }

    /// A type a value, a phi or a parameter can have.
    fn any(&mut self) -> HirType {
        match self.random.below(10) {
            0 | 1 => self.random.pick(&self.aggregates),
            2 => ptr(self.random.pick(&self.aggregates)),
            _ => self.scalar(),
        }
    }

    fn function(&mut self, name: &str, params: Vec<HirType>, returns: HirType) -> HirFunction {
        let blocks = self.graph();
        let dominators = dominators(&blocks);
        let mut b = Fun::new(name, &params, returns.clone());
        let ids: Vec<HirId> = (0..blocks.len())
            .map(|i| if i == 0 { b.entry() } else { b.block() })
            .collect();
        let mut body = Body {
            program: self,
            values: vec![Vec::new(); blocks.len()],
            fuel: vec![None; blocks.len()],
            phis: vec![Vec::new(); blocks.len()],
            here: Vec::new(),
            at: 0,
            b,
        };
        for (i, block) in blocks.iter().enumerate().skip(1) {
            if block.is_none() {
                continue;
            }
            body.fuel[i] = Some(body.b.phi(ids[i], HirType::I64));
            for _ in 0..body.program.random.below(5) {
                let ty = body.program.any();
                let phi = body.b.phi(ids[i], ty.clone());
                body.phis[i].push((phi, ty.clone()));
                body.values[i].push((phi, ty));
            }
        }
        for i in reverse_postorder(&blocks) {
            body.b.at(ids[i]);
            body.at = i;
            body.here = (0..blocks.len())
                .filter(|d| *d != i && dominators[i] & (1 << d) != 0)
                .collect();
            if i == 0 {
                body.entry(&params);
            }
            for _ in 0..body.program.random.below(8) {
                body.step();
            }
            let fuel = match body.fuel[i] {
                Some(phi) => phi,
                None => body.b.i64(0),
            };
            let one = body.b.i64(1);
            let left = if i == 0 {
                let most = 4 + body.program.random.below(12) as i64;
                body.b.i64(most)
            } else {
                body.b.bin(BinaryOp::Sub, HirType::I64, fuel, one)
            };
            let block = blocks[i].as_ref().expect("a reachable block");
            let mut targets = block.targets();
            targets.sort_unstable();
            targets.dedup();
            for target in targets {
                let phi = body.fuel[target].expect("a phi for the fuel");
                body.b.incoming(phi, left, ids[i]);
                for (phi, ty) in body.phis[target].clone() {
                    let value = body.get(&ty);
                    body.b.incoming(phi, value, ids[i]);
                }
            }
            body.terminate(block, &returns, left, &ids);
        }
        let used: Vec<HirId> = blocks
            .iter()
            .zip(&ids)
            .filter(|(block, _)| block.is_some())
            .map(|(_, id)| *id)
            .collect();
        let mut b = body.b;
        b.f.blocks.retain(|id, _| used.contains(id));
        if self.portable {
            split_switches(&mut b.f);
        }
        let f = b.finish();
        self.made.push(Made {
            id: f.id,
            params,
            returns,
        });
        f
    }

    /// Blocks and the edges between them; one nothing leads to is `None`.
    fn graph(&mut self) -> Vec<Option<Block>> {
        let n = 2 + self.random.below(8);
        let mut blocks: Vec<Option<Block>> = Vec::new();
        for i in 0..n {
            let last = i + 1 == n;
            let mut ahead = || i + 1 + self.random.below((n - i - 1).clamp(1, 3));
            blocks.push(Some(if last {
                Block::Return
            } else {
                let (near, far) = (ahead(), ahead());
                let anywhere = |random: &mut Random| 1 + random.below(n - 1);
                match self.random.below(if i == 0 { 5 } else { 9 }) {
                    0 | 1 => Block::Goto(near),
                    2 | 3 => Block::If(near, far),
                    4 => Block::Switch {
                        cases: (0..1 + self.random.below(4))
                            .map(|_| anywhere(&mut self.random))
                            .collect(),
                        otherwise: near,
                        sparse: self.random.one_in(3),
                    },
                    5 if self.random.one_in(3) => Block::Return,
                    _ => Block::While(anywhere(&mut self.random), near),
                }
            }));
        }
        let reached = reverse_postorder(&blocks);
        for (i, block) in blocks.iter_mut().enumerate() {
            if !reached.contains(&i) {
                *block = None;
            }
        }
        blocks
    }
}

/// Put a block on each edge out of a switch.
fn split_switches(f: &mut HirFunction) {
    for from in f.blocks.keys().copied().collect::<Vec<_>>() {
        let HirTerminator::Switch {
            value,
            mut default,
            mut cases,
        } = f.blocks[&from].terminator.clone()
        else {
            continue;
        };
        let mut between: Vec<(HirId, HirId)> = Vec::new();
        for to in cases.iter_mut().map(|(_, to)| to).chain([&mut default]) {
            let known = between.iter().find(|(target, _)| target == to);
            let edge = match known {
                Some((_, edge)) => *edge,
                None => {
                    let edge = f.create_block();
                    f.blocks[&edge].terminator = HirTerminator::Branch { target: *to };
                    for phi in &mut f.blocks[&*to].phis {
                        for (_, pred) in &mut phi.incoming {
                            if *pred == from {
                                *pred = edge;
                            }
                        }
                    }
                    between.push((*to, edge));
                    edge
                }
            };
            *to = edge;
        }
        f.blocks[&from].terminator = HirTerminator::Switch {
            value,
            default,
            cases,
        };
    }
}

enum Block {
    Return,
    Goto(usize),
    If(usize, usize),
    /// Go to the first while fuel lasts.
    While(usize, usize),
    /// Go to a case only while fuel lasts.
    Switch {
        cases: Vec<usize>,
        otherwise: usize,
        sparse: bool,
    },
}

impl Block {
    fn targets(&self) -> Vec<usize> {
        match self {
            Block::Return => vec![],
            Block::Goto(a) => vec![*a],
            Block::If(a, b) | Block::While(a, b) => vec![*a, *b],
            Block::Switch {
                cases, otherwise, ..
            } => [cases.clone(), vec![*otherwise]].concat(),
        }
    }
}

fn reverse_postorder(blocks: &[Option<Block>]) -> Vec<usize> {
    fn visit(blocks: &[Option<Block>], i: usize, seen: &mut Vec<bool>, out: &mut Vec<usize>) {
        if std::mem::replace(&mut seen[i], true) {
            return;
        }
        for target in blocks[i].as_ref().map(Block::targets).unwrap_or_default() {
            visit(blocks, target, seen, out);
        }
        out.push(i);
    }
    let mut out = Vec::new();
    visit(blocks, 0, &mut vec![false; blocks.len()], &mut out);
    out.reverse();
    out
}

/// For each block the set of blocks that dominate it, as bits.
fn dominators(blocks: &[Option<Block>]) -> Vec<u32> {
    let order = reverse_postorder(blocks);
    let mut sets = vec![u32::MAX; blocks.len()];
    sets[0] = 1;
    loop {
        let before = sets.clone();
        for i in &order[1..] {
            let preds = blocks.iter().enumerate().filter(|(_, block)| {
                block
                    .as_ref()
                    .is_some_and(|block| block.targets().contains(i))
            });
            sets[*i] = preds.fold(u32::MAX, |all, (p, _)| all & sets[p]) | 1 << i;
        }
        if sets == before {
            return sets;
        }
    }
}

struct Body<'p> {
    program: &'p mut Program,
    b: Fun,
    /// The values each block defines.
    values: Vec<Vec<(HirId, HirType)>>,
    fuel: Vec<Option<HirId>>,
    phis: Vec<Vec<(HirId, HirType)>>,
    /// The blocks that dominate the current one.
    here: Vec<usize>,
    at: usize,
}

impl Body<'_> {
    fn keep(&mut self, value: HirId, ty: HirType) -> HirId {
        self.values[self.at].push((value, ty));
        value
    }

    /// A value of type `ty`, of this block or of one that dominates it.
    fn old(&mut self, ty: &HirType) -> Option<HirId> {
        let random = &mut self.program.random;
        let found: Vec<HirId> = self
            .here
            .iter()
            .chain([&self.at])
            .flat_map(|i| &self.values[*i])
            .filter(|(_, of)| of == ty)
            .map(|(id, _)| *id)
            .collect();
        // The latest ones are the least tried.
        let n = found.len().min(1 + random.below(6));
        (n > 0).then(|| found[found.len() - 1 - random.below(n)])
    }

    fn constant(&mut self, ty: &HirType) -> HirConstant {
        let random = &mut self.program.random;
        match ty {
            HirType::F32 | HirType::F64 => {
                let v = match random.below(8) {
                    0 => 0.0,
                    1 => -0.0,
                    2 => f64::INFINITY,
                    3 => f64::NAN,
                    4 => random.next() as i64 as f64,
                    5 => 1e300 * random.below(3) as f64,
                    _ => random.below(2000) as f64 / 8.0 - 100.0,
                };
                if *ty == HirType::F32 {
                    HirConstant::F32(v as f32)
                } else {
                    HirConstant::F64(v)
                }
            }
            HirType::Struct(s) => {
                HirConstant::Struct(s.fields.iter().map(|f| self.constant(f)).collect())
            }
            HirType::Array(element, n) => {
                HirConstant::Array((0..*n).map(|_| self.constant(element)).collect())
            }
            int => {
                let top = 1i64 << (width(int) - 1);
                let v = match random.below(6) {
                    0 => top,
                    1 => top.wrapping_sub(1),
                    2 => -1,
                    3 => random.next() as i64,
                    _ => random.below(12) as i64 - 3,
                };
                integer(int, v)
            }
        }
    }

    /// A value of type `ty`, made here if there is none or by chance.
    fn get(&mut self, ty: &HirType) -> HirId {
        if !self.program.random.one_in(4)
            && let Some(old) = self.old(ty)
        {
            return old;
        }
        match ty {
            HirType::Struct(_) | HirType::Array(..) => match self.program.random.below(3) {
                0 if !self.program.portable => {
                    let constant = self.constant(ty);
                    self.b.constant(ty.clone(), constant)
                }
                1 if self.program.aggregates.contains(ty) => {
                    let from = self.old(&ptr(ty.clone())).expect("one in each frame");
                    let value = self.b.load(ty.clone(), from);
                    self.keep(value, ty.clone())
                }
                _ => {
                    let mut value = self.b.undef(ty.clone());
                    for (path, leaf) in leaves(ty) {
                        let part = self.get(&leaf);
                        value = self.b.insert(value, part, &path);
                    }
                    self.keep(value, ty.clone())
                }
            },
            HirType::Ptr(_) => self.old(ty).expect("one in each frame"),
            scalar => {
                let constant = self.constant(scalar);
                self.b.constant(scalar.clone(), constant)
            }
        }
    }

    fn entry(&mut self, params: &[HirType]) {
        for (i, ty) in params.iter().enumerate() {
            let param = self.b.param(i);
            self.keep(param, ty.clone());
        }
        for ty in self.program.aggregates.clone() {
            let slot = self
                .b
                .inst(ptr(ty.clone()), |result| HirInstruction::Alloca {
                    result,
                    ty: ty.clone(),
                    count: None,
                    align: 8,
                });
            for (path, leaf) in leaves(&ty) {
                let value = self.get(&leaf);
                let at = self.field(&ty, slot, &path, &leaf);
                self.b.store(at, value);
            }
            self.keep(slot, ptr(ty));
        }
    }

    /// The address of a scalar in the aggregate at `base`.
    fn field(&mut self, ty: &HirType, base: HirId, path: &[u32], leaf: &HirType) -> HirId {
        let indices: Vec<HirId> = path.iter().map(|i| self.b.i32(*i as i32)).collect();
        self.address(ty, base, indices, leaf)
    }

    fn address(&mut self, ty: &HirType, base: HirId, indices: Vec<HirId>, leaf: &HirType) -> HirId {
        self.b
            .inst(ptr(leaf.clone()), |result| HirInstruction::GetElementPtr {
                result,
                ty: ty.clone(),
                ptr: base,
                indices,
            })
    }

    /// The address of some scalar of an aggregate in memory, through an
    /// index known only as the program runs where it leads into an array.
    fn somewhere(&mut self) -> (HirId, HirType) {
        let ty = self.program.random.pick(&self.program.aggregates);
        let base = self.old(&ptr(ty.clone())).expect("one in each frame");
        let (path, leaf) = self.program.random.pick(&leaves(&ty));
        let mut indices = Vec::new();
        let mut inside = ty.clone();
        for i in path {
            let array = matches!(inside, HirType::Array(..));
            inside = match inside {
                HirType::Array(element, _) => HirType::clone(&element),
                HirType::Struct(s) => s.fields[i as usize].clone(),
                other => other,
            };
            indices.push(if array && self.program.random.one_in(2) {
                let index = self.program.random.pick(&[HirType::I32, HirType::I64]);
                let (any, three) = (self.get(&index), integer(&index, 3));
                let three = self.b.constant(index.clone(), three);
                self.b.bin(BinaryOp::And, index, any, three)
            } else {
                self.b.i32(i as i32)
            });
        }
        (self.address(&ty, base, indices, &leaf), leaf)
    }

    fn truth(&mut self) -> HirId {
        if self.program.random.one_in(2)
            && let Some(old) = self.old(&HirType::Bool)
        {
            return old;
        }
        let (ty, ops) = if self.program.random.one_in(3) {
            let ops = [
                BinaryOp::FEq,
                BinaryOp::FNe,
                BinaryOp::FLt,
                BinaryOp::FLe,
                BinaryOp::FGt,
                BinaryOp::FGe,
            ];
            (self.program.random.pick(&FLOATS), ops)
        } else {
            let ops = [
                BinaryOp::Eq,
                BinaryOp::Ne,
                BinaryOp::Lt,
                BinaryOp::Le,
                BinaryOp::Gt,
                BinaryOp::Ge,
            ];
            (self.program.random.pick(&INTS), ops)
        };
        let op = self.program.random.pick(&ops);
        let (left, right) = (self.get(&ty), self.get(&ty));
        // A comparison names the type it compares.
        let value = self.b.inst(HirType::Bool, |result| HirInstruction::Binary {
            op,
            result,
            ty,
            left,
            right,
        });
        self.keep(value, HirType::Bool)
    }

    fn step(&mut self) {
        match self.program.random.below(20) {
            0..=4 => self.integer_operation(),
            5 | 6 => self.float_operation(),
            7 | 8 => self.cast(),
            9 => {
                self.truth();
            }
            10 => {
                let ty = self.program.any();
                let (condition, yes, no) = (self.truth(), self.get(&ty), self.get(&ty));
                let value = self.b.inst(ty.clone(), |result| HirInstruction::Select {
                    result,
                    ty: ty.clone(),
                    condition,
                    true_val: yes,
                    false_val: no,
                });
                self.keep(value, ty);
            }
            11 | 12 => {
                let ty = self.program.random.pick(&self.program.aggregates);
                let (path, leaf) = self.program.random.pick(&leaves(&ty));
                let (whole, part) = (self.get(&ty), self.get(&leaf));
                let value = self.b.insert(whole, part, &path);
                self.keep(value, ty);
            }
            13 | 14 => {
                let ty = self.program.random.pick(&self.program.aggregates);
                let (path, leaf) = self.program.random.pick(&leaves(&ty));
                let whole = self.get(&ty);
                let value = self.b.extract(leaf.clone(), whole, &path);
                self.keep(value, leaf);
            }
            15 => {
                let (at, leaf) = self.somewhere();
                let value = self.b.load(leaf.clone(), at);
                self.keep(value, leaf);
            }
            16 => {
                let (at, leaf) = self.somewhere();
                let value = self.get(&leaf);
                self.b.store(at, value);
            }
            17 => {
                let ty = self.program.random.pick(&self.program.aggregates);
                let value = self.get(&ty);
                let at = self.old(&ptr(ty)).expect("one in each frame");
                self.b.store(at, value);
            }
            _ => self.call(),
        }
    }

    fn call(&mut self) {
        if self.program.made.is_empty() {
            return;
        }
        let callee = self.program.random.pick(&self.program.made);
        let args: Vec<HirId> = callee.params.iter().map(|ty| self.get(ty)).collect();
        let by_address = matches!(callee.returns, HirType::Struct(_)) && self.program.portable;
        let value = if self.program.random.one_in(3) && self.program.pointers && !by_address {
            let to = HirType::Function(Box::new(HirFunctionType {
                params: callee.params,
                returns: vec![callee.returns.clone()],
                lifetime_params: vec![],
                is_variadic: false,
            }));
            let target = self.b.call(to, HirCallable::FuncRef(callee.id), &[]);
            self.b
                .call(callee.returns.clone(), HirCallable::Indirect(target), &args)
        } else {
            let to = HirCallable::Function(callee.id);
            self.b.call(callee.returns.clone(), to, &args)
        };
        self.keep(value, callee.returns);
    }

    fn integer_operation(&mut self) {
        let ty = if self.program.random.one_in(10) {
            HirType::Bool
        } else {
            self.program.random.pick(&INTS)
        };
        let logic = [BinaryOp::And, BinaryOp::Or, BinaryOp::Xor];
        let arithmetic = [
            BinaryOp::Add,
            BinaryOp::Sub,
            BinaryOp::Mul,
            BinaryOp::Shl,
            BinaryOp::Shr,
            BinaryOp::Div,
            BinaryOp::Rem,
        ];
        let op = if ty == HirType::Bool || self.program.random.one_in(4) {
            self.program.random.pick(&logic)
        } else if self.program.random.one_in(8) {
            let operand = self.get(&ty);
            let op = self.program.random.pick(&[UnaryOp::Neg, UnaryOp::Not]);
            let value = self.b.inst(ty.clone(), |result| HirInstruction::Unary {
                op,
                result,
                ty: ty.clone(),
                operand,
            });
            self.keep(value, ty);
            return;
        } else {
            self.program.random.pick(&arithmetic)
        };
        let left = self.get(&ty);
        let mut right = self.get(&ty);
        if matches!(op, BinaryOp::Div | BinaryOp::Rem) {
            // Neither zero nor the -1 that overflows the lowest value.
            for (op, v) in [(BinaryOp::And, 0x3f), (BinaryOp::Or, 1)] {
                let v = self.b.constant(ty.clone(), integer(&ty, v));
                right = self.b.bin(op, ty.clone(), right, v);
            }
        }
        let value = self.b.bin(op, ty.clone(), left, right);
        self.keep(value, ty);
    }

    fn float_operation(&mut self) {
        let ty = self.program.random.pick(&FLOATS);
        let value = match self.program.random.below(8) {
            0 => {
                let operand = self.get(&ty);
                self.b.inst(ty.clone(), |result| HirInstruction::Unary {
                    op: UnaryOp::FNeg,
                    result,
                    ty: ty.clone(),
                    operand,
                })
            }
            1 | 2 => {
                let of = [Intrinsic::Sqrt, Intrinsic::Fabs, Intrinsic::Floor];
                let of = self.program.random.pick(&of);
                let operand = self.get(&ty);
                self.b
                    .call(ty.clone(), HirCallable::Intrinsic(of), &[operand])
            }
            _ => {
                let ops = [
                    BinaryOp::FAdd,
                    BinaryOp::FSub,
                    BinaryOp::FMul,
                    BinaryOp::FDiv,
                ];
                let op = self.program.random.pick(&ops);
                let (left, right) = (self.get(&ty), self.get(&ty));
                self.b.bin(op, ty.clone(), left, right)
            }
        };
        self.keep(value, ty);
    }

    fn cast(&mut self) {
        let (from, to) = (self.program.scalar(), self.program.scalar());
        let random_sign = self.program.random.one_in(2);
        let op = match (float(&from), float(&to)) {
            _ if from == to || to == HirType::Bool => return,
            (true, true) if to == HirType::F64 => CastOp::FpExt,
            (true, true) => CastOp::FpTrunc,
            (true, false) if width(&from) == width(&to) && random_sign => {
                let value = self.get(&from);
                let value = self.bits(value, &from);
                if !signed(&to) {
                    return;
                }
                self.keep(value, to);
                return;
            }
            (true, false) if signed(&to) => CastOp::FpToSi,
            (true, false) => CastOp::FpToUi,
            (false, true) if width(&from) == width(&to) && random_sign => CastOp::Bitcast,
            (false, true) if random_sign && from != HirType::Bool => CastOp::SiToFp,
            (false, true) => CastOp::UiToFp,
            (false, false) => match width(&to).cmp(&width(&from)) {
                std::cmp::Ordering::Less => CastOp::Trunc,
                std::cmp::Ordering::Equal if from != HirType::Bool => CastOp::Bitcast,
                std::cmp::Ordering::Equal => return,
                // The cast, and not the type, says how to extend.
                _ if random_sign && from != HirType::Bool => CastOp::SExt,
                _ => CastOp::ZExt,
            },
        };
        let operand = self.get(&from);
        let value = self.b.cast(op, to.clone(), operand);
        self.keep(value, to);
    }

    /// The bits of a float as a signed integer, every NaN alike.
    fn bits(&mut self, value: HirId, ty: &HirType) -> HirId {
        let zero = if *ty == HirType::F32 {
            HirConstant::F32(0.0)
        } else {
            HirConstant::F64(0.0)
        };
        let zero = self.b.constant(ty.clone(), zero);
        let number = self.b.inst(HirType::Bool, |result| HirInstruction::Binary {
            op: BinaryOp::FEq,
            result,
            ty: ty.clone(),
            left: value,
            right: value,
        });
        let value = self.b.inst(ty.clone(), |result| HirInstruction::Select {
            result,
            ty: ty.clone(),
            condition: number,
            true_val: value,
            false_val: zero,
        });
        let to = if *ty == HirType::F32 {
            HirType::I32
        } else {
            HirType::I64
        };
        self.b.cast(CastOp::Bitcast, to, value)
    }

    /// Everything in sight, mixed into one number.
    fn digest(&mut self) -> HirId {
        let seen: Vec<(HirId, HirType)> = self
            .here
            .iter()
            .chain([&self.at])
            .flat_map(|i| self.values[*i].clone())
            .collect();
        let mut all = self.b.i64(17);
        for (value, ty) in seen {
            let (whole, ty) = match &ty {
                HirType::Ptr(to) => (self.b.load(HirType::clone(to), value), HirType::clone(to)),
                _ => (value, ty),
            };
            for (path, leaf) in leaves(&ty) {
                let part = if path.is_empty() {
                    whole
                } else {
                    self.b.extract(leaf.clone(), whole, &path)
                };
                let (part, leaf) = match leaf {
                    HirType::F32 => (self.bits(part, &leaf), HirType::I32),
                    HirType::F64 => (self.bits(part, &leaf), HirType::I64),
                    _ => (part, leaf),
                };
                let part = match (&leaf, signed(&leaf)) {
                    (HirType::I64, _) => part,
                    (HirType::U64, _) => self.b.cast(CastOp::Bitcast, HirType::I64, part),
                    (_, true) => self.b.cast(CastOp::SExt, HirType::I64, part),
                    (_, false) => self.b.cast(CastOp::ZExt, HirType::I64, part),
                };
                let by = self.b.i64(0x0100_0000_01b3);
                let mixed = self.b.bin(BinaryOp::Xor, HirType::I64, all, part);
                all = self.b.bin(BinaryOp::Mul, HirType::I64, mixed, by);
            }
        }
        all
    }

    fn terminate(&mut self, block: &Block, returns: &HirType, left: HirId, ids: &[HirId]) {
        let zero = self.b.i64(0);
        match block {
            Block::Return => {
                let value = if *returns == HirType::I64 {
                    self.digest()
                } else {
                    self.get(returns)
                };
                self.b.ret(value);
            }
            Block::Goto(to) => self.b.goto(ids[*to]),
            Block::If(a, b) => {
                let condition = self.truth();
                self.b.branch(condition, ids[*a], ids[*b]);
            }
            Block::While(back, on) => {
                let more = self.more(left, zero);
                self.b.branch(more, ids[*back], ids[*on]);
            }
            Block::Switch {
                cases,
                otherwise,
                sparse,
            } => {
                let more = self.more(left, zero);
                let any = self.get(&HirType::I64);
                let seven = self.b.i64(7);
                let any = self.b.bin(BinaryOp::And, HirType::I64, any, seven);
                let by = self.b.i64(if *sparse { 1_000_003 } else { 1 });
                let any = self.b.bin(BinaryOp::Mul, HirType::I64, any, by);
                let none = self.b.i64(-1);
                let value = self.b.inst(HirType::I64, |result| HirInstruction::Select {
                    result,
                    ty: HirType::I64,
                    condition: more,
                    true_val: any,
                    false_val: none,
                });
                let step = if *sparse { 1_000_003 } else { 1 };
                let cases = cases
                    .iter()
                    .enumerate()
                    .map(|(i, to)| (HirConstant::I64(i as i64 * step), ids[*to]))
                    .collect();
                self.b.end(HirTerminator::Switch {
                    value,
                    default: ids[*otherwise],
                    cases,
                });
            }
        }
    }

    fn more(&mut self, left: HirId, zero: HirId) -> HirId {
        self.b.inst(HirType::Bool, |result| HirInstruction::Binary {
            op: BinaryOp::Gt,
            result,
            ty: HirType::I64,
            left,
            right: zero,
        })
    }
}

fn portable(seed: u64) -> bool {
    seed % 4 != 3
}

fn entry_name(seed: u64) -> String {
    format!("main_{seed}")
}

/// The functions of the program `seed`, the last of them its entry, of
/// three `i64`s to one.
fn program(seed: u64, pointers: bool) -> Vec<HirFunction> {
    let mut program = Program {
        random: Random(seed),
        aggregates: Vec::new(),
        made: Vec::new(),
        portable: portable(seed),
        pointers,
    };
    for _ in 0..1 + program.random.below(3) {
        let ty = program.aggregate(0);
        if !program.aggregates.contains(&ty) {
            program.aggregates.push(ty);
        }
    }
    let mut functions = Vec::new();
    for i in 0..program.random.below(4) {
        let params = (0..program.random.below(5))
            .map(|_| program.any())
            .collect();
        let returns = match program.random.below(3) {
            0 => program.random.pick(&program.aggregates),
            1 => HirType::I64,
            _ => program.scalar(),
        };
        functions.push(program.function(&format!("f{i}_{seed}"), params, returns));
    }
    functions.push(program.function(&entry_name(seed), vec![HirType::I64; 3], HirType::I64));
    functions
}

const ROWS: [[i64; 3]; 3] = [[0, 1, -1], [i64::MIN, 255, 7], [-129, 0x1234_5678_9abc, 40]];

fn interpreted(module: &HirModule, seed: u64, row: &[i64; 3]) -> i64 {
    let args = row.iter().map(|v| ZyntaxValue::Int(*v)).collect();
    let value = HirInterpreter::new()
        .call(module, &entry_name(seed), args)
        .unwrap_or_else(|e| panic!("interpret {seed}: {e:?}"));
    value_to_i64(&value).expect("an integer")
}

/// The results of the portable programs of `seeds` as native code. `compile`
/// takes their module and the entry of each.
#[cfg(any(feature = "cranelift-backend", feature = "llvm-backend"))]
fn native(
    seeds: &[u64],
    compile: impl FnOnce(&HirModule, &[Option<HirId>], &mut dyn FnMut(usize, *const u8)),
) -> Vec<Option<[i64; 3]>> {
    let programs: Vec<Option<Vec<HirFunction>>> = seeds
        .iter()
        .map(|seed| portable(*seed).then(|| program(*seed, true)))
        .collect();
    let entries: Vec<Option<HirId>> = programs
        .iter()
        .map(|p| Some(p.as_ref()?.last()?.id))
        .collect();
    let module = module(programs.into_iter().flatten().flatten().collect());
    let mut results = vec![None; seeds.len()];
    compile(&module, &entries, &mut |i, code| {
        // SAFETY: the entry takes three `i64`s and returns one.
        let code: extern "C" fn(i64, i64, i64) -> i64 = unsafe { std::mem::transmute(code) };
        results[i] = Some(ROWS.map(|[a, b, c]| code(a, b, c)));
    });
    results
}

#[cfg(feature = "cranelift-backend")]
fn cranelift(seeds: &[u64]) -> Vec<Option<[i64; 3]>> {
    use zyntax_compiler::cranelift_backend::CraneliftBackend;
    native(seeds, |module, entries, run| {
        let mut backend = CraneliftBackend::new().expect("a backend");
        backend.compile_module(module).expect("compile");
        backend.finalize_definitions().expect("finalize");
        for (i, entry) in entries.iter().enumerate() {
            if let Some(entry) = entry {
                run(i, backend.get_function_ptr(*entry).expect("compiled"));
            }
        }
    })
}

#[cfg(feature = "llvm-backend")]
fn llvm(seeds: &[u64]) -> Vec<Option<[i64; 3]>> {
    use zyntax_compiler::llvm_jit_backend::LLVMJitBackend;
    native(seeds, |module, entries, run| {
        let context = inkwell::context::Context::create();
        let mut backend = LLVMJitBackend::new(&context).expect("a backend");
        backend.set_use_mcjit(true);
        backend.compile_module(module).expect("compile");
        for (i, entry) in entries.iter().enumerate() {
            if let Some(entry) = entry {
                run(i, backend.get_function_pointer(*entry).expect("compiled"));
            }
        }
    })
}

/// What differs between the runs of the programs `seeds`.
fn differences(seeds: &[u64]) -> Vec<String> {
    let programs: Vec<Vec<HirFunction>> = seeds.iter().map(|seed| program(*seed, true)).collect();
    let entries: Vec<HirId> = programs.iter().filter_map(|p| Some(p.last()?.id)).collect();
    let module = module(programs.into_iter().flatten().collect());
    let compiled = WasmProgram::standalone(&module, &entries).expect("compile");
    compiled.module.validate_full().expect("a valid module");
    let calls: Vec<Call> = seeds
        .iter()
        .flat_map(|seed| {
            ROWS.iter()
                .map(|row| call(&entry_name(*seed), &row.map(Arg::I64)))
        })
        .collect();
    let Some(outcomes) = run(&compiled.module.bytes, "{}", &calls) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    let tiers: Vec<(&str, Vec<Option<[i64; 3]>>)> = vec![
        #[cfg(feature = "cranelift-backend")]
        ("Cranelift", cranelift(seeds)),
        #[cfg(feature = "llvm-backend")]
        ("LLVM", llvm(seeds)),
    ];
    for (i, seed) in seeds.iter().enumerate() {
        for (j, row) in ROWS.iter().enumerate() {
            let expected = interpreted(&module, *seed, row);
            let got = &outcomes[i * ROWS.len() + j];
            if *got != Outcome::Big(expected) {
                out.push(format!(
                    "program {seed} on {row:?}: module {got:?}, interpreter {expected}"
                ));
            }
            for (tier, results) in &tiers {
                if let Some(results) = results[i]
                    && results[j] != expected
                {
                    out.push(format!(
                        "program {seed} on {row:?}: {tier} {}, interpreter {expected}",
                        results[j]
                    ));
                }
            }
        }
    }
    out
}

/// The seeds to run, by default the first `count`.
fn seeds(count: u64) -> Vec<u64> {
    let (from, to) = match std::env::var("ZYNTAX_RANDOM_PROGRAMS") {
        Ok(range) => {
            let (from, to) = range.split_once("..").expect("from..to");
            (from.parse().expect("from"), to.parse().expect("to"))
        }
        Err(_) => (0, count),
    };
    (from..to).collect()
}

fn report(wrong: Vec<String>) {
    let (count, all) = (wrong.len(), wrong.join("\n"));
    assert!(wrong.is_empty(), "{count} differences:\n{all}");
}

#[test]
fn random_programs_agree() {
    let mut wrong = Vec::new();
    for batch in seeds(200).chunks(50) {
        // A batch that does not run at all is run again one by one, which
        // says which programs are to blame.
        match catch_unwind(AssertUnwindSafe(|| differences(batch))) {
            Ok(found) => wrong.extend(found),
            Err(_) => {
                for seed in batch {
                    match catch_unwind(AssertUnwindSafe(|| differences(&[*seed]))) {
                        Ok(found) => wrong.extend(found),
                        Err(_) => wrong.push(format!("program {seed} did not run")),
                    }
                }
            }
        }
    }
    report(wrong);
}

/// A host that has placed nothing and knows no symbol.
struct Bare;

impl WasmHost for Bare {
    fn global(&mut self, _id: HirId) -> Option<u32> {
        None
    }

    fn string(&mut self, _bytes: &[u8]) -> Option<u32> {
        None
    }

    fn symbol(&mut self, _name: &str) -> bool {
        false
    }
}

/// One page of memory whose stack is below 60000; words go at 61000.
const HOST: &str = r#"(() => {
  const memory = new WebAssembly.Memory({ initial: 1 });
  const view = new DataView(memory.buffer);
  const stack_pointer = new WebAssembly.Global({ value: 'i32', mutable: true }, 60000);
  const stack_limit = new WebAssembly.Global({ value: 'i32', mutable: false }, 1024);
  globalThis.enter = (entry, args) => {
    args.forEach((v, i) => view.setBigInt64(61000 + 8 * i, v, true));
    entry(61000);
    if (stack_pointer.value !== 60000) throw new Error('stack');
    return view.getBigInt64(61000, true);
  };
  return { host: { memory, stack_pointer, stack_limit } };
})()"#;

#[test]
fn programs_beside_an_interpreter_agree() {
    let mut wrong = Vec::new();
    for seed in seeds(40) {
        let functions = program(seed, false);
        let entry = functions.last().expect("an entry").id;
        let module = module(functions);
        let compiled = WasmProgram::hosted(&module, entry, &mut Bare).expect("compile");
        compiled.module.validate_full().expect("a valid module");
        assert!(
            compiled.interpreted.is_empty(),
            "{:?}",
            compiled.interpreted
        );
        let calls = ROWS.map(|[a, b, c]| format!("enter(api.entry, [{a}n, {b}n, {c}n])"));
        let Some(outcomes) = evaluate(&compiled.module.bytes, HOST, &calls) else {
            return;
        };
        for (row, got) in ROWS.iter().zip(outcomes) {
            let expected = interpreted(&module, seed, row);
            if got != Outcome::Big(expected) {
                wrong.push(format!(
                    "program {seed} on {row:?}: module {got:?}, interpreter {expected}"
                ));
            }
        }
    }
    report(wrong);
}
