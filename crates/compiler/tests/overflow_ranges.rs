//! Overflow tests stay exact where the optimizer decides or drops them.
//!
//! Programs are made at random from sums, differences and products that
//! leave at the first result past 64 bits, compares, counted loops and
//! loops that leave early. Each runs on the interpreter, Cranelift and LLVM
//! after the pipeline, over ints that sit at the ends of their range as
//! well as small ones, and must leave at the same place with the same
//! values as a plain reading of the program.

#![cfg(feature = "cranelift-backend")]

use zyntax_compiler::hir::{
    BinaryOp, HirCallable, HirConstant, HirFunction, HirFunctionSignature, HirId, HirInstruction,
    HirModule, HirParam, HirPhi, HirTerminator, HirType, HirValueKind, Intrinsic,
};
use zyntax_typed_ast::InternedString;

/// The variables of a program; the first [`PARAMS`] are what it is called
/// with, the rest begin at zero.
const VARS: usize = 6;
const PARAMS: usize = 3;
/// The rounds all loops of one run may take together. The count is kept in
/// memory, where no range is known of it.
const FUEL: i64 = 600;

#[derive(Clone, Copy, Debug)]
enum Atom {
    Var(usize),
    Int(i64),
}

#[derive(Clone, Debug)]
enum Stmt {
    /// `var = l op r`, leaving where the result does not fit. Only sums,
    /// differences and products are tested.
    Set(usize, BinaryOp, Atom, Atom),
    If(BinaryOp, Atom, Atom, Vec<Stmt>, Vec<Stmt>),
    /// `while var op limit { body; var = var step_op step }`
    Loop {
        var: usize,
        op: BinaryOp,
        limit: Atom,
        step_op: BinaryOp,
        step: Atom,
        body: Vec<Stmt>,
    },
    /// `for var in range(var, limit, step)` for a step of unknown sign.
    Range {
        var: usize,
        limit: Atom,
        step: usize,
        body: Vec<Stmt>,
    },
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() >> 20) as usize % n
    }

    fn pick<T: Copy>(&mut self, all: &[T]) -> T {
        all[self.below(all.len())]
    }
}

const LITERALS: [i64; 16] = [
    0,
    1,
    1,
    2,
    2,
    3,
    7,
    16,
    -1,
    -2,
    1000,
    1 << 31,
    1 << 40,
    i64::MAX,
    i64::MAX - 1,
    i64::MIN,
];

fn atom(rng: &mut Rng) -> Atom {
    if rng.below(3) == 0 {
        Atom::Int(rng.pick(&LITERALS))
    } else {
        Atom::Var(rng.below(VARS))
    }
}

/// A variable no loop around the statement counts with, if there is one.
fn free_var(rng: &mut Rng, counting: &[usize]) -> usize {
    let free: Vec<usize> = (0..VARS).filter(|v| !counting.contains(v)).collect();
    if free.is_empty() {
        rng.below(VARS)
    } else {
        rng.pick(&free)
    }
}

const COMPARES: [BinaryOp; 6] = [
    BinaryOp::Lt,
    BinaryOp::Le,
    BinaryOp::Gt,
    BinaryOp::Ge,
    BinaryOp::Eq,
    BinaryOp::Ne,
];

fn stmts(rng: &mut Rng, depth: usize, counting: &mut Vec<usize>) -> Vec<Stmt> {
    let n = 1 + rng.below(4);
    (0..n).map(|_| stmt(rng, depth, counting)).collect()
}

fn stmt(rng: &mut Rng, depth: usize, counting: &mut Vec<usize>) -> Stmt {
    match rng.below(if depth == 0 { 6 } else { 11 }) {
        0..=4 => {
            let op = rng.pick(&[
                BinaryOp::Add,
                BinaryOp::Add,
                BinaryOp::Sub,
                BinaryOp::Mul,
                BinaryOp::And,
            ]);
            // Now and then a counter as well, so that not each one counts.
            let to = if rng.below(8) == 0 {
                rng.below(VARS)
            } else {
                free_var(rng, counting)
            };
            Stmt::Set(to, op, atom(rng), atom(rng))
        }
        5 => Stmt::Set(
            free_var(rng, counting),
            BinaryOp::Shr,
            atom(rng),
            Atom::Int(rng.pick(&[1, 3, 31, 32, 63])),
        ),
        6 | 7 => Stmt::If(
            rng.pick(&COMPARES),
            atom(rng),
            atom(rng),
            stmts(rng, depth - 1, counting),
            if rng.below(2) == 0 {
                stmts(rng, depth - 1, counting)
            } else {
                vec![]
            },
        ),
        8 | 9 => {
            let var = free_var(rng, counting);
            let (op, step_op) = if rng.below(4) == 0 {
                (rng.pick(&[BinaryOp::Gt, BinaryOp::Ge]), BinaryOp::Sub)
            } else {
                (
                    rng.pick(&[BinaryOp::Lt, BinaryOp::Lt, BinaryOp::Le]),
                    BinaryOp::Add,
                )
            };
            let limit = atom(rng);
            let step = if rng.below(3) == 0 {
                atom(rng)
            } else {
                Atom::Int(rng.pick(&[1, 1, 1, 2, 3]))
            };
            counting.push(var);
            let body = stmts(rng, depth - 1, counting);
            counting.pop();
            Stmt::Loop {
                var,
                op,
                limit,
                step_op,
                step,
                body,
            }
        }
        _ => {
            let var = free_var(rng, counting);
            counting.push(var);
            let step = free_var(rng, counting);
            counting.push(step);
            let limit = atom(rng);
            let body = stmts(rng, depth - 1, counting);
            counting.truncate(counting.len() - 2);
            Stmt::Range {
                var,
                limit,
                step,
                body,
            }
        }
    }
}

/// What a run that leaves at `site` with `vars` returns. Site 0 is the end.
fn answer(site: i64, vars: &[i64; VARS]) -> i64 {
    vars.iter()
        .fold(site, |h, v| h.wrapping_mul(1_000_003).wrapping_add(*v))
}

/// A plain reading of a program.
struct Reading {
    vars: [i64; VARS],
    fuel: i64,
}

impl Reading {
    fn get(&self, a: Atom) -> i64 {
        match a {
            Atom::Var(v) => self.vars[v],
            Atom::Int(n) => n,
        }
    }

    fn set(&mut self, to: usize, op: BinaryOp, l: i64, r: i64, site: &mut i64) -> Option<()> {
        let v = match op {
            BinaryOp::Add => l.checked_add(r),
            BinaryOp::Sub => l.checked_sub(r),
            BinaryOp::Mul => l.checked_mul(r),
            BinaryOp::And => Some(l & r),
            _ => Some(l >> r),
        };
        self.vars[to] = v?;
        *site += 1;
        Some(())
    }

    /// `Err` is the site it leaves at. Sites are numbered in the order the
    /// statements are written.
    fn run(&mut self, all: &[Stmt], site: &mut i64) -> Result<(), i64> {
        for s in all {
            match s {
                Stmt::Set(to, op, l, r) => {
                    let (l, r) = (self.get(*l), self.get(*r));
                    self.set(*to, *op, l, r, site).ok_or(*site)?;
                }
                Stmt::If(op, l, r, yes, no) => {
                    let held = holds(*op, self.get(*l), self.get(*r));
                    let (mut first, mut second) = (*site, *site + sites(yes));
                    if held {
                        self.run(yes, &mut first)?;
                    } else {
                        self.run(no, &mut second)?;
                    }
                    *site += sites(yes) + sites(no);
                }
                Stmt::Loop {
                    var,
                    op,
                    limit,
                    step_op,
                    step,
                    body,
                } => {
                    while holds(*op, self.vars[*var], self.get(*limit)) {
                        self.round(body, *var, *step_op, *step, *site)?;
                    }
                    *site += sites(body) + 2;
                }
                Stmt::Range {
                    var,
                    limit,
                    step,
                    body,
                } => {
                    loop {
                        let (i, n, by) = (self.vars[*var], self.get(*limit), self.vars[*step]);
                        if !(by > 0 && i < n || by < 0 && i > n) {
                            break;
                        }
                        self.round(body, *var, BinaryOp::Add, Atom::Var(*step), *site)?;
                    }
                    *site += sites(body) + 2;
                }
            }
        }
        Ok(())
    }

    fn round(
        &mut self,
        body: &[Stmt],
        var: usize,
        step_op: BinaryOp,
        step: Atom,
        site: i64,
    ) -> Result<(), i64> {
        self.fuel -= 1;
        if self.fuel < 0 {
            return Err(site);
        }
        let mut at = site + 1;
        self.run(body, &mut at)?;
        let (l, r) = (self.vars[var], self.get(step));
        self.set(var, step_op, l, r, &mut at).ok_or(at)
    }
}

fn holds(op: BinaryOp, l: i64, r: i64) -> bool {
    match op {
        BinaryOp::Lt => l < r,
        BinaryOp::Le => l <= r,
        BinaryOp::Gt => l > r,
        BinaryOp::Ge => l >= r,
        BinaryOp::Eq => l == r,
        _ => l != r,
    }
}

/// How many places `all` can leave at.
fn sites(all: &[Stmt]) -> i64 {
    all.iter()
        .map(|s| match s {
            Stmt::Set(..) => 1,
            Stmt::If(_, _, _, yes, no) => sites(yes) + sites(no),
            Stmt::Loop { body, .. } | Stmt::Range { body, .. } => sites(body) + 2,
        })
        .sum()
}

fn read(all: &[Stmt], args: [i64; PARAMS]) -> i64 {
    let mut vars = [0; VARS];
    vars[..PARAMS].copy_from_slice(&args);
    let mut reading = Reading { vars, fuel: FUEL };
    let left = reading.run(all, &mut 1).err().unwrap_or(0);
    answer(left, &reading.vars)
}

/// Builds the program in SSA form.
struct Builder {
    f: HirFunction,
    at: HirId,
    vars: [HirId; VARS],
    fuel: HirId,
}

impl Builder {
    fn konst(&mut self, n: i64) -> HirId {
        self.f
            .create_value(HirType::I64, HirValueKind::Constant(HirConstant::I64(n)))
    }

    fn get(&mut self, a: Atom) -> HirId {
        match a {
            Atom::Var(v) => self.vars[v],
            Atom::Int(n) => self.konst(n),
        }
    }

    fn push(&mut self, inst: HirInstruction) {
        self.f.blocks[&self.at].instructions.push(inst);
    }

    fn end(&mut self, t: HirTerminator) {
        self.f.blocks[&self.at].terminator = t;
    }

    fn bin(&mut self, op: BinaryOp, left: HirId, right: HirId) -> HirId {
        let compare = COMPARES.contains(&op);
        let ty = if compare { HirType::Bool } else { HirType::I64 };
        let result = self.f.create_value(ty, HirValueKind::Instruction);
        self.push(HirInstruction::Binary {
            op,
            result,
            ty: HirType::I64,
            left,
            right,
        });
        result
    }

    /// Returns what a run that leaves at `site` with the variables as they
    /// are returns.
    fn leave(&mut self, site: i64) {
        let mut h = self.konst(site);
        let by = self.konst(1_000_003);
        for v in self.vars {
            h = self.bin(BinaryOp::Mul, h, by);
            h = self.bin(BinaryOp::Add, h, v);
        }
        self.end(HirTerminator::Return { values: vec![h] });
    }

    /// Goes on in a new block unless `cond`, where the run leaves at `site`.
    fn leave_if(&mut self, condition: HirId, site: i64) {
        let (out, on) = (self.f.create_block(), self.f.create_block());
        self.end(HirTerminator::CondBranch {
            condition,
            true_target: out,
            false_target: on,
        });
        self.at = out;
        self.leave(site);
        self.at = on;
    }

    fn set(&mut self, to: usize, op: BinaryOp, left: HirId, right: HirId, site: &mut i64) {
        let test = match op {
            BinaryOp::Add => Some(Intrinsic::AddOverflows),
            BinaryOp::Sub => Some(Intrinsic::SubOverflows),
            BinaryOp::Mul => Some(Intrinsic::MulOverflows),
            _ => None,
        };
        if let Some(test) = test {
            let past = self
                .f
                .create_value(HirType::Bool, HirValueKind::Instruction);
            self.push(HirInstruction::Call {
                result: Some(past),
                callee: HirCallable::Intrinsic(test),
                args: vec![left, right],
                type_args: vec![],
                const_args: vec![],
                is_tail: false,
            });
            self.leave_if(past, *site);
        }
        self.vars[to] = self.bin(op, left, right);
        *site += 1;
    }

    /// A block that joins the variables of several ways in.
    fn join(&mut self, ways: &[(HirId, [HirId; VARS])]) {
        let block = self.f.create_block();
        for v in 0..VARS {
            let result = self.f.create_value(HirType::I64, HirValueKind::Instruction);
            self.f.blocks[&block].phis.push(HirPhi {
                result,
                ty: HirType::I64,
                incoming: ways.iter().map(|(from, vars)| (vars[v], *from)).collect(),
            });
            self.vars[v] = result;
        }
        self.at = block;
    }

    fn go(&mut self, target: HirId) {
        self.end(HirTerminator::Branch { target });
    }

    fn stmts(&mut self, all: &[Stmt], site: &mut i64) {
        for s in all {
            match s {
                Stmt::Set(to, op, l, r) => {
                    let (l, r) = (self.get(*l), self.get(*r));
                    self.set(*to, *op, l, r, site);
                }
                Stmt::If(op, l, r, yes, no) => {
                    let (l, r) = (self.get(*l), self.get(*r));
                    let condition = self.bin(*op, l, r);
                    let (then, other) = (self.f.create_block(), self.f.create_block());
                    self.end(HirTerminator::CondBranch {
                        condition,
                        true_target: then,
                        false_target: other,
                    });
                    let before = self.vars;
                    self.at = then;
                    self.stmts(yes, site);
                    let first = (self.at, self.vars);
                    self.at = other;
                    self.vars = before;
                    self.stmts(no, site);
                    let second = (self.at, self.vars);
                    self.join(&[first, second]);
                    let to = self.at;
                    for from in [first.0, second.0] {
                        self.at = from;
                        self.go(to);
                    }
                    self.at = to;
                }
                Stmt::Loop {
                    var,
                    op,
                    limit,
                    step_op,
                    step,
                    body,
                } => self.repeat(*var, *step_op, *step, body, site, |b, done, on| {
                    let n = b.get(*limit);
                    let condition = b.bin(*op, b.vars[*var], n);
                    b.end(HirTerminator::CondBranch {
                        condition,
                        true_target: on,
                        false_target: done,
                    });
                }),
                Stmt::Range {
                    var,
                    limit,
                    step,
                    body,
                } => self.repeat(*var, BinaryOp::Add, Atom::Var(*step), body, site, {
                    |b, done, on| {
                        let (i, n, by) = (b.vars[*var], b.get(*limit), b.vars[*step]);
                        let zero = b.konst(0);
                        for (sign, short) in
                            [(BinaryOp::Gt, BinaryOp::Lt), (BinaryOp::Lt, BinaryOp::Gt)]
                        {
                            let condition = b.bin(sign, by, zero);
                            let (way, next) = (b.f.create_block(), b.f.create_block());
                            b.end(HirTerminator::CondBranch {
                                condition,
                                true_target: way,
                                false_target: next,
                            });
                            b.at = way;
                            let condition = b.bin(short, i, n);
                            b.end(HirTerminator::CondBranch {
                                condition,
                                true_target: on,
                                false_target: done,
                            });
                            b.at = next;
                        }
                        b.go(done);
                    }
                }),
            }
        }
    }

    /// A loop whose header `test` ends, going to the block it is given
    /// first when the loop is over and to the second for a round.
    fn repeat(
        &mut self,
        var: usize,
        step_op: BinaryOp,
        step: Atom,
        body: &[Stmt],
        site: &mut i64,
        test: impl FnOnce(&mut Self, HirId, HirId),
    ) {
        let entry = (self.at, self.vars);
        self.join(&[entry]);
        let header = self.at;
        self.at = entry.0;
        self.go(header);
        self.at = header;
        let after = self.vars;
        let (done, on) = (self.f.create_block(), self.f.create_block());
        test(self, done, on);
        self.at = on;
        let left = self.f.create_value(HirType::I64, HirValueKind::Instruction);
        self.push(HirInstruction::Load {
            result: left,
            ty: HirType::I64,
            ptr: self.fuel,
            align: 8,
            volatile: false,
        });
        let (one, zero) = (self.konst(1), self.konst(0));
        let less = self.bin(BinaryOp::Sub, left, one);
        self.push(HirInstruction::Store {
            value: less,
            ptr: self.fuel,
            align: 8,
            volatile: false,
        });
        let spent = self.bin(BinaryOp::Lt, less, zero);
        self.leave_if(spent, *site);
        *site += 1;
        self.stmts(body, site);
        let (l, r) = (self.vars[var], self.get(step));
        self.set(var, step_op, l, r, site);
        self.go(header);
        for v in 0..VARS {
            let back = (self.vars[v], self.at);
            self.f.blocks[&header].phis[v].incoming.push(back);
        }
        self.vars = after;
        self.at = done;
    }
}

fn build(all: &[Stmt]) -> (HirModule, HirId) {
    let mut f = HirFunction::new(
        InternedString::new_global("f"),
        HirFunctionSignature {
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
        },
    );
    let zero = f.create_value(HirType::I64, HirValueKind::Constant(HirConstant::I64(0)));
    let mut vars = [zero; VARS];
    for (i, v) in vars.iter_mut().take(PARAMS).enumerate() {
        *v = f.create_value(HirType::I64, HirValueKind::Parameter(i as u32));
        f.signature.params.push(HirParam {
            id: *v,
            name: InternedString::new_global(&format!("p{i}")),
            ty: HirType::I64,
            attributes: Default::default(),
            ownership: Default::default(),
        });
    }
    let fuel = f.create_value(
        HirType::Ptr(std::sync::Arc::new(HirType::I64)),
        HirValueKind::Instruction,
    );
    let at = f.entry_block;
    let mut b = Builder { f, at, vars, fuel };
    b.push(HirInstruction::Alloca {
        result: fuel,
        ty: HirType::I64,
        count: None,
        align: 8,
    });
    let full = b.konst(FUEL);
    b.push(HirInstruction::Store {
        value: full,
        ptr: fuel,
        align: 8,
        volatile: false,
    });
    b.stmts(all, &mut 1);
    b.leave(0);
    b.f.rebuild_cfg_edges();
    let id = b.f.id;
    let mut module = HirModule::new(InternedString::new_global("overflow_ranges"));
    module.functions.insert(id, b.f);
    (module, id)
}

const ARGS: [i64; 20] = [
    0,
    1,
    2,
    5,
    40,
    -1,
    -3,
    1 << 20,
    (1 << 31) - 1,
    1 << 31,
    -(1 << 31) - 1,
    1 << 32,
    1 << 62,
    -(1 << 62),
    i64::MAX,
    i64::MAX - 1,
    i64::MAX - 40,
    i64::MIN,
    i64::MIN + 1,
    i64::MIN + 40,
];

fn shapes() -> Vec<Vec<Stmt>> {
    use Atom::{Int, Var};
    use BinaryOp::{Add, And, Ge, Lt, Mul, Shr, Sub};
    vec![
        // A test on the way in says nothing of what the loop starts from.
        vec![
            Stmt::Set(1, Mul, Int(7), Int(7)),
            Stmt::Loop {
                var: 2,
                op: Ge,
                limit: Var(4),
                step_op: Sub,
                step: Int(1),
                body: vec![
                    Stmt::Set(4, Add, Int(7), Var(0)),
                    Stmt::Set(0, And, Int(1 << 40), Int(1000)),
                ],
            },
        ],
        // The limit moves as well, and each bounds the other.
        vec![Stmt::Loop {
            var: 3,
            op: Lt,
            limit: Var(1),
            step_op: Add,
            step: Int(i64::MIN),
            body: vec![Stmt::Set(1, Add, Int(i64::MIN), Var(1))],
        }],
        // Loops of unknown step one after another, read by what follows.
        vec![
            Stmt::Loop {
                var: 0,
                op: Lt,
                limit: Int(0),
                step_op: Add,
                step: Int(1),
                body: vec![Stmt::Loop {
                    var: 1,
                    op: Lt,
                    limit: Var(0),
                    step_op: Add,
                    step: Var(4),
                    body: vec![Stmt::Set(4, Shr, Var(1), Int(3))],
                }],
            },
            Stmt::Range {
                var: 1,
                limit: Int(1),
                step: 2,
                body: vec![],
            },
            Stmt::If(
                Ge,
                Var(3),
                Var(1),
                vec![],
                vec![Stmt::Range {
                    var: 2,
                    limit: Var(1),
                    step: 1,
                    body: vec![
                        Stmt::Range {
                            var: 5,
                            limit: Int(i64::MAX),
                            step: 4,
                            body: vec![],
                        },
                        Stmt::Set(5, Mul, Int(1), Var(0)),
                    ],
                }],
            ),
        ],
    ]
}

/// Programs and the arguments each runs with.
fn programs(seed: u64, count: usize) -> Vec<(Vec<Stmt>, Vec<[i64; PARAMS]>)> {
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15 ^ (seed << 17));
    let mut shapes = shapes().into_iter();
    (0..count)
        .map(|_| {
            let program = stmts(&mut rng, 3, &mut Vec::new());
            let program = shapes.next().unwrap_or(program);
            let args = (0..40)
                .map(|n| {
                    // Half of the runs take small ints alone.
                    let from = if n % 2 == 0 { 7 } else { ARGS.len() };
                    std::array::from_fn(|_| ARGS[rng.below(from)])
                })
                .collect();
            (program, args)
        })
        .collect()
}

fn check(program: &[Stmt], args: &[[i64; PARAMS]], mut run: impl FnMut([i64; PARAMS]) -> i64) {
    for a in args {
        assert_eq!(run(*a), read(program, *a), "{a:?} on {program:#?}");
    }
}

/// Runs `one` for the programs of several seeds at the same time.
fn on_threads(seeds: u64, count: usize, one: impl Fn(u64, usize) + Sync) {
    std::thread::scope(|s| {
        for seed in 0..seeds {
            let one = &one;
            std::thread::Builder::new()
                .stack_size(64 << 20)
                .spawn_scoped(s, move || one(seed + 1, count))
                .expect("a thread");
        }
    });
}

#[test]
fn the_interpreter_leaves_where_a_plain_reading_does() {
    use zyntax_compiler::hir_interp::{HirInterpreter, value_to_i64};
    use zyntax_compiler::value::ZyntaxValue;
    on_threads(4, 400, |seed, count| {
        for (program, args) in programs(seed, count) {
            let (mut module, _) = build(&program);
            zyntax_compiler::run_interp_safe_opts(&mut module);
            let mut interp = HirInterpreter::new();
            check(&program, &args, |a| {
                let v = interp
                    .call(&module, "f", a.map(ZyntaxValue::Int).to_vec())
                    .expect("run");
                value_to_i64(&v).expect("an integer")
            });
        }
    });
}

type Compiled = unsafe extern "C" fn(i64, i64, i64) -> i64;

#[test]
fn cranelift_leaves_where_a_plain_reading_does() {
    use zyntax_compiler::cranelift_backend::CraneliftBackend;
    on_threads(4, 100, |seed, count| {
        for (program, args) in programs(seed + 10, count) {
            let (mut module, id) = build(&program);
            zyntax_compiler::run_interp_safe_opts(&mut module);
            let mut backend = CraneliftBackend::new().expect("backend");
            backend.compile_module(&module).expect("compile");
            backend.finalize_definitions().expect("finalize");
            let ptr = backend.get_function_ptr(id).expect("f compiled");
            let f: Compiled = unsafe { std::mem::transmute(ptr) };
            check(&program, &args, |[a, b, c]| unsafe { f(a, b, c) });
        }
    });
}

#[cfg(feature = "llvm-backend")]
#[test]
fn llvm_leaves_where_a_plain_reading_does() {
    use inkwell::context::Context;
    use zyntax_compiler::llvm_jit_backend::LLVMJitBackend;
    if zyntax_compiler::llvm_link::find_linker().is_err() {
        eprintln!("no system linker; skipping the LLVM leg");
        return;
    }
    for (program, args) in programs(21, 60) {
        let (mut module, id) = build(&program);
        zyntax_compiler::run_interp_safe_opts(&mut module);
        let context = Context::create();
        let mut backend = LLVMJitBackend::new(&context).expect("backend");
        backend.compile_module(&module).expect("compile");
        let ptr = backend.get_function_pointer(id).expect("f compiled");
        let f: Compiled = unsafe { std::mem::transmute(ptr) };
        check(&program, &args, |[a, b, c]| unsafe { f(a, b, c) });
    }
}

/// How many overflow tests are left of `program`, and how many loops got a
/// copy.
fn left_of(program: &[Stmt]) -> (usize, usize) {
    let (mut module, id) = build(program);
    let stats = zyntax_compiler::run_interp_safe_opts(&mut module);
    let tests = module.functions[&id]
        .blocks
        .values()
        .flat_map(|b| &b.instructions)
        .filter(|i| {
            matches!(
                i,
                HirInstruction::Call {
                    callee: HirCallable::Intrinsic(
                        Intrinsic::AddOverflows | Intrinsic::SubOverflows | Intrinsic::MulOverflows
                    ),
                    ..
                }
            )
        })
        .count();
    (tests, stats.bounds_version.versioned)
}

fn count_to(limit: Atom, step: Atom, body: Vec<Stmt>) -> Vec<Stmt> {
    vec![Stmt::Loop {
        var: 3,
        op: BinaryOp::Lt,
        limit,
        step_op: BinaryOp::Add,
        step,
        body,
    }]
}

#[test]
fn ranges_decide_the_tests_of_a_counter_with_a_literal_bound() {
    use Atom::{Int, Var};
    let program = count_to(
        Int(1000),
        Int(1),
        vec![
            Stmt::Set(4, BinaryOp::Mul, Var(3), Var(3)),
            Stmt::Set(5, BinaryOp::Add, Var(5), Int(2)),
        ],
    );
    assert_eq!(left_of(&program), (0, 0));
}

#[test]
fn a_test_that_can_hold_stays() {
    use Atom::{Int, Var};
    let program = count_to(
        Int(1000),
        Int(1),
        vec![Stmt::Set(4, BinaryOp::Add, Var(4), Var(0))],
    );
    let (tests, _) = left_of(&program);
    assert!(tests >= 1, "a sum of ints of any size can pass 64 bits");
}

#[test]
fn a_loop_over_ints_from_outside_gets_a_copy_for_small_ones() {
    use Atom::{Int, Var};
    let program = count_to(
        Var(0),
        Int(1),
        vec![
            Stmt::Set(4, BinaryOp::Mul, Var(3), Var(1)),
            Stmt::Set(5, BinaryOp::Add, Var(5), Int(1)),
        ],
    );
    let (tests, copies) = left_of(&program);
    assert_eq!(copies, 1);
    // The count to `Var(0)` and the step to it need none in either loop.
    assert_eq!(tests, 1, "the loop that is not the copy tests its product");
}

#[test]
fn a_step_of_unknown_sign_gets_a_copy_that_counts_up() {
    use Atom::Var;
    let program = vec![Stmt::Range {
        var: 3,
        limit: Var(0),
        step: 1,
        body: vec![Stmt::Set(4, BinaryOp::Mul, Var(3), Var(2))],
    }];
    let (tests, copies) = left_of(&program);
    assert_eq!(copies, 1);
    assert_eq!(tests, 2, "only the loop that is not the copy tests");
}

/// The test ahead of a loop asks of every int the copy rests on, also where
/// that int only bounds another one.
#[test]
fn a_bound_nothing_asked_of_decides_no_test() {
    use Atom::{Int, Var};
    use zyntax_compiler::hir_interp::{HirInterpreter, value_to_i64};
    use zyntax_compiler::value::ZyntaxValue;
    // `x` past 2^31 - 2 is the first that passes 64 bits in the sum, and
    // `x < y` says it is less where `y` is below 2^31.
    let mut then = vec![Stmt::Set(2, BinaryOp::Mul, Var(2), Var(2))];
    then.extend(count_to(
        Int(5),
        Int(1),
        vec![
            Stmt::Set(4, BinaryOp::Sub, Var(0), Var(3)),
            Stmt::Set(4, BinaryOp::Add, Var(4), Int(i64::MAX - (1 << 31) + 2)),
            Stmt::Set(5, BinaryOp::Add, Var(5), Var(1)),
        ],
    ));
    let program = vec![Stmt::If(BinaryOp::Lt, Var(0), Var(1), then, vec![])];
    let top = 1 << 31;
    let args = [[5, 9, 0], [top - 2, top - 1, 0], [top - 1, top, 0]];
    let (mut module, _) = build(&program);
    zyntax_compiler::run_interp_safe_opts(&mut module);
    let mut interp = HirInterpreter::new();
    check(&program, &args, |a| {
        let v = interp
            .call(&module, "f", a.map(ZyntaxValue::Int).to_vec())
            .expect("run");
        value_to_i64(&v).expect("an integer")
    });
}
