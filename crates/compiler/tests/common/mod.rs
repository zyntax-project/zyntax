//! Shared HIR fixtures for the tier / OSR integration tests.
//!
//! Every test binary that includes this module compiles all of it, so a
//! fixture only some of them need still has to be allowed to go unused.
#![allow(dead_code)]

use zyntax_compiler::hir::{
    BinaryOp, HirBlock, HirConstant, HirFunction, HirFunctionSignature, HirId, HirInstruction,
    HirParam, HirPhi, HirTerminator, HirType, HirValue, HirValueKind,
};
use zyntax_typed_ast::InternedString;

/// [`counted_loop`] with an extra loop-carried aggregate, plus the header's
/// `HirId`.
///
/// An aggregate is where the two backends stop agreeing about
/// representation — one holds it as a pointer, the other as a value — so a
/// live-in of this shape is what a helper's frame has to reconcile.
pub fn aggregate_carrying_loop() -> (HirFunction, HirId) {
    let (mut function, header_id) = counted_loop();

    // The phi is declared as the aggregate, but every value feeding it is
    // already a pointer to one, so the emitted phi takes the producers'
    // pointer shape rather than the declared aggregate's.
    let aggregate_ty = HirType::Array(std::sync::Arc::new(HirType::F64), 3);
    let producer_ty = HirType::Ptr(std::sync::Arc::new(HirType::F64));

    // Carried around the loop untouched: the header phi's only other input
    // is itself, which is precisely the self-referential shape that has to
    // agree with whatever the frame hands back.
    let body_param = HirId::new();
    let phi_body = HirId::new();
    function.values.insert(
        body_param,
        HirValue {
            id: body_param,
            ty: producer_ty.clone(),
            kind: HirValueKind::Parameter(1),
            span: None,
        },
    );
    function.values.insert(
        phi_body,
        HirValue {
            id: phi_body,
            ty: producer_ty.clone(),
            kind: HirValueKind::Instruction,
            span: None,
        },
    );

    let entry_id = function.entry_block;
    let body_id = function
        .blocks
        .get(&header_id)
        .and_then(|b| b.successors.first().copied())
        .expect("header should branch into a body");
    function
        .blocks
        .get_mut(&header_id)
        .expect("header exists")
        .phis
        .push(HirPhi {
            result: phi_body,
            ty: aggregate_ty.clone(),
            incoming: vec![(body_param, entry_id), (phi_body, body_id)],
        });

    function.signature.params.push(HirParam {
        id: body_param,
        name: InternedString::new_global("body"),
        ty: producer_ty,
        attributes: Default::default(),
        ownership: Default::default(),
    });

    (function, header_id)
}

/// `fn count_to(n: i32) -> i32 { let mut sum = 0; for i in 0..n { sum += i } sum }`
/// as hand-built HIR, plus the loop header's `HirId`.
pub fn counted_loop() -> (HirFunction, HirId) {
    let i32_ty = HirType::I32;

    let entry_id = HirId::new();
    let header_id = HirId::new();
    let body_id = HirId::new();
    let exit_id = HirId::new();

    let n_id = HirId::new();
    let zero_i_id = HirId::new();
    let zero_sum_id = HirId::new();
    let one_id = HirId::new();
    let phi_i = HirId::new();
    let phi_sum = HirId::new();
    let next_sum_id = HirId::new();
    let next_i_id = HirId::new();
    let cmp_id = HirId::new();

    let mut values: zyntax_compiler::hir::IdMap<HirId, HirValue> = Default::default();
    values.insert(
        n_id,
        HirValue {
            id: n_id,
            ty: i32_ty.clone(),
            kind: HirValueKind::Parameter(0),
            span: None,
        },
    );
    for (id, v) in [(zero_i_id, 0), (zero_sum_id, 0), (one_id, 1)] {
        values.insert(
            id,
            HirValue {
                id,
                ty: i32_ty.clone(),
                kind: HirValueKind::Constant(HirConstant::I32(v)),
                span: None,
            },
        );
    }
    for id in [phi_i, phi_sum, next_sum_id, next_i_id] {
        values.insert(
            id,
            HirValue {
                id,
                ty: i32_ty.clone(),
                kind: HirValueKind::Instruction,
                span: None,
            },
        );
    }
    values.insert(
        cmp_id,
        HirValue {
            id: cmp_id,
            ty: HirType::Bool,
            kind: HirValueKind::Instruction,
            span: None,
        },
    );

    let entry_block = HirBlock {
        id: entry_id,
        label: Some(InternedString::new_global("entry")),
        phis: vec![],
        instructions: vec![],
        terminator: HirTerminator::Branch { target: header_id },
        dominance_frontier: Default::default(),
        predecessors: vec![],
        successors: vec![header_id],
    };

    let header_block = HirBlock {
        id: header_id,
        label: Some(InternedString::new_global("header")),
        phis: vec![
            HirPhi {
                result: phi_i,
                ty: i32_ty.clone(),
                incoming: vec![(zero_i_id, entry_id), (next_i_id, body_id)],
            },
            HirPhi {
                result: phi_sum,
                ty: i32_ty.clone(),
                incoming: vec![(zero_sum_id, entry_id), (next_sum_id, body_id)],
            },
        ],
        instructions: vec![HirInstruction::Binary {
            op: BinaryOp::Lt,
            result: cmp_id,
            ty: HirType::Bool,
            left: phi_i,
            right: n_id,
        }],
        terminator: HirTerminator::CondBranch {
            condition: cmp_id,
            true_target: body_id,
            false_target: exit_id,
        },
        dominance_frontier: Default::default(),
        predecessors: vec![entry_id, body_id],
        successors: vec![body_id, exit_id],
    };

    let body_block = HirBlock {
        id: body_id,
        label: Some(InternedString::new_global("body")),
        phis: vec![],
        instructions: vec![
            HirInstruction::Binary {
                op: BinaryOp::Add,
                result: next_sum_id,
                ty: i32_ty.clone(),
                left: phi_sum,
                right: phi_i,
            },
            HirInstruction::Binary {
                op: BinaryOp::Add,
                result: next_i_id,
                ty: i32_ty.clone(),
                left: phi_i,
                right: one_id,
            },
        ],
        terminator: HirTerminator::Branch { target: header_id },
        dominance_frontier: Default::default(),
        predecessors: vec![header_id],
        successors: vec![header_id],
    };

    let exit_block = HirBlock {
        id: exit_id,
        label: Some(InternedString::new_global("exit")),
        phis: vec![],
        instructions: vec![],
        terminator: HirTerminator::Return {
            values: vec![phi_sum],
        },
        dominance_frontier: Default::default(),
        predecessors: vec![header_id],
        successors: vec![],
    };

    let mut blocks: zyntax_compiler::hir::IdMap<HirId, HirBlock> = Default::default();
    blocks.insert(entry_id, entry_block);
    blocks.insert(header_id, header_block);
    blocks.insert(body_id, body_block);
    blocks.insert(exit_id, exit_block);

    let signature = HirFunctionSignature {
        params: vec![HirParam {
            id: n_id,
            name: InternedString::new_global("n"),
            ty: i32_ty.clone(),
            attributes: Default::default(),
            ownership: Default::default(),
        }],
        returns: vec![i32_ty],
        type_params: vec![],
        const_params: vec![],
        lifetime_params: vec![],
        is_variadic: false,
        is_async: false,
        is_fiber: false,
        effects: vec![],
        is_pure: true,
    };

    let mut function = HirFunction::new(InternedString::new_global("count_to"), signature);
    function.values = values;
    function.blocks = blocks;
    function.entry_block = entry_id;
    function.is_external = false;

    (function, header_id)
}

/// `count_flagged(n)`: ten steps, each adding `3 * n`, or 1000 when
/// `n == 7`. The flag is a `bool` decided before the loop and read inside
/// it, so it is a non-phi live-in of one byte, and it is read before the
/// wider `3 * n` is, so it lies ahead of that in an OSR frame.
///
/// ```text
/// entry:  flag = eq n, 7; k = mul n, 3; br header
/// header: i = phi [0, entry], [i', latch]
///         sum = phi [0, entry], [sum', latch]
///         cmp = lt i, 10; brcond cmp, body, exit
/// body:   brcond flag, big, small
/// big:    s1 = add sum, 1000; br latch
/// small:  s2 = add sum, k; br latch
/// latch:  sum' = phi [s1, big], [s2, small]; i' = add i, 1; br header
/// exit:   return sum
/// ```
pub fn flagged_counted_loop() -> (HirFunction, HirId) {
    let i32_ty = HirType::I32;

    let entry_id = HirId::new();
    let header_id = HirId::new();
    let body_id = HirId::new();
    let big_id = HirId::new();
    let small_id = HirId::new();
    let latch_id = HirId::new();
    let exit_id = HirId::new();

    let n_id = HirId::new();
    let zero_i_id = HirId::new();
    let zero_sum_id = HirId::new();
    let one_id = HirId::new();
    let three_id = HirId::new();
    let seven_id = HirId::new();
    let ten_id = HirId::new();
    let thousand_id = HirId::new();
    let flag_id = HirId::new();
    let k_id = HirId::new();
    let phi_i = HirId::new();
    let phi_sum = HirId::new();
    let big_sum_id = HirId::new();
    let small_sum_id = HirId::new();
    let next_sum_id = HirId::new();
    let next_i_id = HirId::new();
    let cmp_id = HirId::new();

    let mut values: zyntax_compiler::hir::IdMap<HirId, HirValue> = Default::default();
    values.insert(
        n_id,
        HirValue {
            id: n_id,
            ty: i32_ty.clone(),
            kind: HirValueKind::Parameter(0),
            span: None,
        },
    );
    for (id, v) in [
        (zero_i_id, 0),
        (zero_sum_id, 0),
        (one_id, 1),
        (three_id, 3),
        (seven_id, 7),
        (ten_id, 10),
        (thousand_id, 1000),
    ] {
        values.insert(
            id,
            HirValue {
                id,
                ty: i32_ty.clone(),
                kind: HirValueKind::Constant(HirConstant::I32(v)),
                span: None,
            },
        );
    }
    for id in [
        k_id,
        phi_i,
        phi_sum,
        big_sum_id,
        small_sum_id,
        next_sum_id,
        next_i_id,
    ] {
        values.insert(
            id,
            HirValue {
                id,
                ty: i32_ty.clone(),
                kind: HirValueKind::Instruction,
                span: None,
            },
        );
    }
    for id in [cmp_id, flag_id] {
        values.insert(
            id,
            HirValue {
                id,
                ty: HirType::Bool,
                kind: HirValueKind::Instruction,
                span: None,
            },
        );
    }

    let block =
        |id, label: &str, phis, instructions, terminator, predecessors, successors| HirBlock {
            id,
            label: Some(InternedString::new_global(label)),
            phis,
            instructions,
            terminator,
            dominance_frontier: Default::default(),
            predecessors,
            successors,
        };

    let mut blocks: zyntax_compiler::hir::IdMap<HirId, HirBlock> = Default::default();
    blocks.insert(
        entry_id,
        block(
            entry_id,
            "entry",
            vec![],
            vec![
                // A compare runs at its operands' type; its value is the
                // bool registered above.
                HirInstruction::Binary {
                    op: BinaryOp::Eq,
                    result: flag_id,
                    ty: i32_ty.clone(),
                    left: n_id,
                    right: seven_id,
                },
                HirInstruction::Binary {
                    op: BinaryOp::Mul,
                    result: k_id,
                    ty: i32_ty.clone(),
                    left: n_id,
                    right: three_id,
                },
            ],
            HirTerminator::Branch { target: header_id },
            vec![],
            vec![header_id],
        ),
    );
    blocks.insert(
        header_id,
        block(
            header_id,
            "header",
            vec![
                HirPhi {
                    result: phi_i,
                    ty: i32_ty.clone(),
                    incoming: vec![(zero_i_id, entry_id), (next_i_id, latch_id)],
                },
                HirPhi {
                    result: phi_sum,
                    ty: i32_ty.clone(),
                    incoming: vec![(zero_sum_id, entry_id), (next_sum_id, latch_id)],
                },
            ],
            vec![HirInstruction::Binary {
                op: BinaryOp::Lt,
                result: cmp_id,
                ty: i32_ty.clone(),
                left: phi_i,
                right: ten_id,
            }],
            HirTerminator::CondBranch {
                condition: cmp_id,
                true_target: body_id,
                false_target: exit_id,
            },
            vec![entry_id, latch_id],
            vec![body_id, exit_id],
        ),
    );
    blocks.insert(
        body_id,
        block(
            body_id,
            "body",
            vec![],
            vec![],
            HirTerminator::CondBranch {
                condition: flag_id,
                true_target: big_id,
                false_target: small_id,
            },
            vec![header_id],
            vec![big_id, small_id],
        ),
    );
    blocks.insert(
        big_id,
        block(
            big_id,
            "big",
            vec![],
            vec![HirInstruction::Binary {
                op: BinaryOp::Add,
                result: big_sum_id,
                ty: i32_ty.clone(),
                left: phi_sum,
                right: thousand_id,
            }],
            HirTerminator::Branch { target: latch_id },
            vec![body_id],
            vec![latch_id],
        ),
    );
    blocks.insert(
        small_id,
        block(
            small_id,
            "small",
            vec![],
            vec![HirInstruction::Binary {
                op: BinaryOp::Add,
                result: small_sum_id,
                ty: i32_ty.clone(),
                left: phi_sum,
                right: k_id,
            }],
            HirTerminator::Branch { target: latch_id },
            vec![body_id],
            vec![latch_id],
        ),
    );
    blocks.insert(
        latch_id,
        block(
            latch_id,
            "latch",
            vec![HirPhi {
                result: next_sum_id,
                ty: i32_ty.clone(),
                incoming: vec![(big_sum_id, big_id), (small_sum_id, small_id)],
            }],
            vec![HirInstruction::Binary {
                op: BinaryOp::Add,
                result: next_i_id,
                ty: i32_ty.clone(),
                left: phi_i,
                right: one_id,
            }],
            HirTerminator::Branch { target: header_id },
            vec![big_id, small_id],
            vec![header_id],
        ),
    );
    blocks.insert(
        exit_id,
        block(
            exit_id,
            "exit",
            vec![],
            vec![],
            HirTerminator::Return {
                values: vec![phi_sum],
            },
            vec![header_id],
            vec![],
        ),
    );

    let signature = HirFunctionSignature {
        params: vec![HirParam {
            id: n_id,
            name: InternedString::new_global("n"),
            ty: i32_ty.clone(),
            attributes: Default::default(),
            ownership: Default::default(),
        }],
        returns: vec![i32_ty],
        type_params: vec![],
        const_params: vec![],
        lifetime_params: vec![],
        is_variadic: false,
        is_async: false,
        is_fiber: false,
        effects: vec![],
        is_pure: true,
    };

    let mut function = HirFunction::new(InternedString::new_global("count_flagged"), signature);
    function.values = values;
    function.blocks = blocks;
    function.entry_block = entry_id;
    function.is_external = false;

    (function, header_id)
}

/// `fn name(x: i32) -> i32 { x + n }`, left for its first call as a
/// runtime leaves a program's functions.
pub fn lazy_adder(name: &str, n: i32) -> HirFunction {
    let signature = HirFunctionSignature {
        params: vec![],
        returns: vec![HirType::I32],
        type_params: vec![],
        const_params: vec![],
        lifetime_params: vec![],
        is_variadic: false,
        is_async: false,
        is_fiber: false,
        effects: vec![],
        is_pure: true,
    };
    let mut function = HirFunction::new(InternedString::new_global(name), signature);
    let x = function.create_value(HirType::I32, HirValueKind::Parameter(0));
    let n = function.create_value(HirType::I32, HirValueKind::Constant(HirConstant::I32(n)));
    let sum = function.create_value(HirType::I32, HirValueKind::Instruction);
    function.signature.params.push(HirParam {
        id: x,
        name: InternedString::new_global("x"),
        ty: HirType::I32,
        attributes: Default::default(),
        ownership: Default::default(),
    });
    let entry = function.blocks.get_mut(&function.entry_block).unwrap();
    entry.instructions.push(HirInstruction::Binary {
        op: BinaryOp::Add,
        result: sum,
        ty: HirType::I32,
        left: x,
        right: n,
    });
    entry.terminator = HirTerminator::Return { values: vec![sum] };
    function.attributes.optimized = true;
    function.attributes.deferred = true;
    function
}

/// A backend and the code pointers of its functions, taken before any is
/// compiled, each with what it adds.
pub struct Adders {
    pub backend: zyntax_compiler::tiered_backend::TieredBackend,
    pub entries: Vec<(extern "C" fn(i32) -> i32, i32)>,
    pub ids: Vec<HirId>,
}

impl Adders {
    pub fn new() -> Self {
        let config = zyntax_compiler::tiered_backend::TieredConfig::default();
        let backend = zyntax_compiler::tiered_backend::TieredBackend::new(config);
        Adders {
            backend: backend.expect("tiered backend"),
            entries: Vec::new(),
            ids: Vec::new(),
        }
    }

    /// A backend with `count` functions, adding `first` and up.
    pub fn loaded(first: i32, count: i32) -> Self {
        let mut adders = Self::new();
        adders.load(first, count);
        adders
    }

    pub fn load(&mut self, first: i32, count: i32) {
        let mut module = zyntax_compiler::hir::HirModule::new(InternedString::new_global("adders"));
        let mut ids = Vec::new();
        for n in first..first + count {
            let function = lazy_adder(&format!("add_{n}"), n);
            ids.push((function.id, n));
            module.functions.insert(function.id, function);
        }
        let lazy = ids.iter().map(|(id, _)| *id).collect();
        self.backend
            .compile_module_lazily(module, None, lazy, Default::default(), false)
            .expect("module compiles");
        for (id, n) in ids {
            let stub = self.backend.get_function_pointer(id).expect("a stub");
            self.ids.push(id);
            // SAFETY: the stub stands for an adder, `fn(i32) -> i32`.
            self.entries.push((unsafe { std::mem::transmute(stub) }, n));
        }
    }

    /// Call function `at` through the pointer taken before its compile.
    pub fn check(&self, at: usize) {
        let (call, n) = self.entries[at];
        assert_eq!(call(1), n + 1);
    }

    pub fn check_all(&self) {
        (0..self.entries.len()).for_each(|at| self.check(at));
    }
}
