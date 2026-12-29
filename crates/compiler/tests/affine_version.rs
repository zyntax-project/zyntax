//! A reduction loop folds to its closed form only where that is the
//! serial result to the bit; every other input runs the loop. The
//! interpreter and each native tier agree with a reference loop.
#![cfg(feature = "cranelift-backend")]
use zyntax_compiler::affine_version;
use zyntax_compiler::analysis::{DominatorTree, LoopForest};
use zyntax_compiler::hir::*;
use zyntax_typed_ast::InternedString;

fn sig(params: Vec<HirType>, returns: Vec<HirType>) -> HirFunctionSignature {
    HirFunctionSignature {
        params: params
            .into_iter()
            .enumerate()
            .map(|(i, ty)| HirParam {
                id: HirId::new(),
                name: InternedString::new_global(&format!("p{}", i)),
                ty,
                attributes: ParamAttributes::default(),
                ownership: Default::default(),
            })
            .collect(),
        returns,
        type_params: vec![],
        const_params: vec![],
        lifetime_params: vec![],
        is_variadic: false,
        is_async: false,
        is_fiber: false,
        effects: vec![],
        is_pure: false,
    }
}

fn value(func: &mut HirFunction, ty: HirType, kind: HirValueKind) -> HirId {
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

fn int_const(func: &mut HirFunction, n: i64) -> HirId {
    value(
        func,
        HirType::I64,
        HirValueKind::Constant(HirConstant::I64(n)),
    )
}

fn float_const(func: &mut HirFunction, x: f64) -> HirId {
    value(
        func,
        HirType::F64,
        HirValueKind::Constant(HirConstant::F64(x)),
    )
}

fn slot(func: &mut HirFunction, ty: HirType) -> HirId {
    value(func, ty, HirValueKind::Instruction)
}

fn bin(op: BinaryOp, ty: HirType, result: HirId, left: HirId, right: HirId) -> HirInstruction {
    HirInstruction::Binary {
        op,
        result,
        ty,
        left,
        right,
    }
}

/// How the loop is entered and left.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Shape {
    /// The preheader branches to the header.
    Plain,
    /// The preheader chooses between the loop and a way around it that
    /// meets the loop's exit in a phi.
    Bypass,
}

/// `f(i0, n, a0, b0, x, y)`: while `i <= n`, `a` gains `x` then `y`, `b`
/// loses `x` then gains `y`, `k` gains 5 then loses 1, and a line number
/// is stored to a slot. Returns `a + b + k + i + slot` as a float.
fn build(shape: Shape, params: bool, consts: [f64; 4]) -> (HirModule, HirId) {
    let param_tys = if params {
        vec![
            HirType::I64,
            HirType::I64,
            HirType::F64,
            HirType::F64,
            HirType::F64,
            HirType::F64,
        ]
    } else {
        vec![]
    };
    let mut f = HirFunction::new(
        InternedString::new_global("f"),
        sig(param_tys, vec![HirType::F64]),
    );
    let ps: Vec<(HirId, HirValue)> = f
        .signature
        .params
        .iter()
        .enumerate()
        .map(|(i, p)| {
            (
                p.id,
                HirValue {
                    id: p.id,
                    ty: p.ty.clone(),
                    kind: HirValueKind::Parameter(i as u32),
                    span: None,
                },
            )
        })
        .collect();
    for (id, v) in ps {
        f.values.insert(id, v);
    }
    let (i0, n, a0, b0, x, y) = if params {
        let p = &f.signature.params;
        (p[0].id, p[1].id, p[2].id, p[3].id, p[4].id, p[5].id)
    } else {
        let i0 = int_const(&mut f, 3);
        let n = int_const(&mut f, 1_000_000);
        let a0 = float_const(&mut f, consts[0]);
        let b0 = float_const(&mut f, consts[1]);
        let x = float_const(&mut f, consts[2]);
        let y = float_const(&mut f, consts[3]);
        (i0, n, a0, b0, x, y)
    };
    let entry = f.entry_block;
    let header = f.create_block();
    let body = f.create_block();
    let exit = f.create_block();
    let one = int_const(&mut f, 1);
    let five = int_const(&mut f, 5);
    let seven = int_const(&mut f, 7);
    let zero = int_const(&mut f, 0);
    let slot_ptr = slot(&mut f, HirType::Ptr(std::sync::Arc::new(HirType::I64)));
    let i = slot(&mut f, HirType::I64);
    let i2 = slot(&mut f, HirType::I64);
    let a = slot(&mut f, HirType::F64);
    let a1 = slot(&mut f, HirType::F64);
    let a2 = slot(&mut f, HirType::F64);
    let b = slot(&mut f, HirType::F64);
    let b1 = slot(&mut f, HirType::F64);
    let b2 = slot(&mut f, HirType::F64);
    let k = slot(&mut f, HirType::I64);
    let k1 = slot(&mut f, HirType::I64);
    let k2 = slot(&mut f, HirType::I64);
    let more = slot(&mut f, HirType::Bool);
    let unread = slot(&mut f, HirType::Bool);
    {
        let e = f.blocks.get_mut(&entry).unwrap();
        e.instructions.push(HirInstruction::Alloca {
            result: slot_ptr,
            ty: HirType::I64,
            count: None,
            align: 8,
        });
        e.instructions.push(HirInstruction::Store {
            value: zero,
            ptr: slot_ptr,
            align: 8,
            volatile: false,
        });
        e.terminator = HirTerminator::Branch { target: header };
    }
    let guard = if shape == Shape::Bypass {
        let way_round = f.create_block();
        let go = slot(&mut f, HirType::Bool);
        let e = f.blocks.get_mut(&entry).unwrap();
        e.instructions
            .push(bin(BinaryOp::Lt, HirType::I64, go, n, zero));
        e.terminator = HirTerminator::CondBranch {
            condition: go,
            true_target: way_round,
            false_target: header,
        };
        let w = f.blocks.get_mut(&way_round).unwrap();
        w.terminator = HirTerminator::Branch { target: exit };
        Some(way_round)
    } else {
        None
    };
    {
        let h = f.blocks.get_mut(&header).unwrap();
        for (result, ty, init, next) in [
            (i, HirType::I64, i0, i2),
            (a, HirType::F64, a0, a2),
            (b, HirType::F64, b0, b2),
            (k, HirType::I64, zero, k2),
        ] {
            h.phis.push(HirPhi {
                result,
                ty,
                incoming: vec![(init, entry), (next, body)],
            });
        }
        h.instructions
            .push(bin(BinaryOp::Le, HirType::I64, more, i, n));
        h.terminator = HirTerminator::CondBranch {
            condition: more,
            true_target: body,
            false_target: exit,
        };
        let bd = f.blocks.get_mut(&body).unwrap();
        bd.instructions.extend([
            bin(BinaryOp::FAdd, HirType::F64, a1, a, x),
            bin(BinaryOp::FSub, HirType::F64, b1, b, x),
            bin(BinaryOp::Ne, HirType::I64, unread, k, five),
            HirInstruction::Store {
                value: seven,
                ptr: slot_ptr,
                align: 8,
                volatile: false,
            },
            bin(BinaryOp::FAdd, HirType::F64, a2, a1, y),
            bin(BinaryOp::FAdd, HirType::F64, b2, b1, y),
            bin(BinaryOp::Add, HirType::I64, k1, k, five),
            bin(BinaryOp::Sub, HirType::I64, k2, k1, one),
            bin(BinaryOp::Add, HirType::I64, i2, i, one),
        ]);
        bd.terminator = HirTerminator::Branch { target: header };
    }
    // The exit reads the loop's values, through phis when the way round
    // also arrives.
    let (ra, rb, rk, ri) = if let Some(w) = guard {
        let mut phis = Vec::new();
        for (ty, around, through) in [
            (HirType::F64, a0, a),
            (HirType::F64, b0, b),
            (HirType::I64, zero, k),
            (HirType::I64, i0, i),
        ] {
            let r = slot(&mut f, ty.clone());
            phis.push(HirPhi {
                result: r,
                ty,
                incoming: vec![(around, w), (through, header)],
            });
        }
        let ids = (
            phis[0].result,
            phis[1].result,
            phis[2].result,
            phis[3].result,
        );
        f.blocks.get_mut(&exit).unwrap().phis = phis;
        ids
    } else {
        (a, b, k, i)
    };
    let loaded = slot(&mut f, HirType::I64);
    let kf = slot(&mut f, HirType::F64);
    let jf = slot(&mut f, HirType::F64);
    let lf = slot(&mut f, HirType::F64);
    let s1 = slot(&mut f, HirType::F64);
    let s2 = slot(&mut f, HirType::F64);
    let s3 = slot(&mut f, HirType::F64);
    let s4 = slot(&mut f, HirType::F64);
    let cast = |op, result, operand| HirInstruction::Cast {
        op,
        result,
        ty: HirType::F64,
        operand,
    };
    let x_block = f.blocks.get_mut(&exit).unwrap();
    x_block.instructions.extend([
        HirInstruction::Load {
            result: loaded,
            ty: HirType::I64,
            ptr: slot_ptr,
            align: 8,
            volatile: false,
        },
        cast(CastOp::SiToFp, kf, rk),
        cast(CastOp::SiToFp, jf, ri),
        cast(CastOp::SiToFp, lf, loaded),
        bin(BinaryOp::FAdd, HirType::F64, s1, ra, rb),
        bin(BinaryOp::FAdd, HirType::F64, s2, s1, kf),
        bin(BinaryOp::FAdd, HirType::F64, s3, s2, jf),
        bin(BinaryOp::FAdd, HirType::F64, s4, s3, lf),
    ]);
    x_block.terminator = HirTerminator::Return { values: vec![s4] };
    let edges: Vec<(HirId, Vec<HirId>)> = f
        .blocks
        .iter()
        .map(|(id, b)| (*id, b.terminator.targets()))
        .collect();
    for (from, targets) in edges {
        for to in &targets {
            let preds = &mut f.blocks.get_mut(to).unwrap().predecessors;
            if !preds.contains(&from) {
                preds.push(from);
            }
        }
        f.blocks.get_mut(&from).unwrap().successors = targets;
    }
    let id = f.id;
    let mut module = HirModule::new(InternedString::new_global("affine_version"));
    module.functions.insert(id, f);
    (module, id)
}

fn reference(shape: Shape, i0: i64, n: i64, a0: f64, b0: f64, x: f64, y: f64) -> f64 {
    let (mut i, mut a, mut b, mut k, mut slot) = (i0, a0, b0, 0i64, 0i64);
    let around = shape == Shape::Bypass && n < 0;
    while !around && i <= n {
        a += x;
        b -= x;
        slot = 7;
        a += y;
        b += y;
        k = k.wrapping_add(5).wrapping_sub(1);
        i += 1;
    }
    a + b + k as f64 + i as f64 + slot as f64
}

fn loops(module: &HirModule, id: HirId) -> usize {
    let f = &module.functions[&id];
    LoopForest::detect(f, &DominatorTree::of(f)).loops().len()
}

fn same(got: f64, want: f64, what: &str) {
    assert!(
        got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan()),
        "{what}: got {got:?} want {want:?}"
    );
}

/// Inputs that fold, inputs the test refuses, and edges between.
fn cases() -> Vec<(i64, i64, f64, f64, f64, f64)> {
    let mut v = Vec::new();
    for (i0, n) in [(1, 10), (1, 0), (5, 4), (-3, 3), (0, 100_000), (7, 7)] {
        for (a0, b0) in [
            (0.0, 0.0),
            (-0.0, -0.0),
            (3.0, -9.0),
            (1e6, 2.0),
            (0.0, 2.5),
        ] {
            for (x, y) in [
                (1.0, 4.0),
                (-2.0, 2.0),
                (0.0, 0.0),
                (-0.0, -0.0),
                (0.5, 1.0),
                (3.0, 0.25),
                (1e15, 1.0),
                (f64::NAN, 1.0),
                (f64::INFINITY, 1.0),
                (2.0, f64::NEG_INFINITY),
            ] {
                v.push((i0, n, a0, b0, x, y));
            }
        }
    }
    // A counter near the ends of the range the test accepts or rejects.
    v.push((i64::MIN, i64::MIN + 3, 0.0, 0.0, 1.0, 1.0));
    v.push(((1 << 51) - 3, (1 << 51) + 2, 0.0, 0.0, 1.0, 1.0));
    v.push((-(1 << 51) - 3, -(1 << 51) + 2, 0.0, 0.0, 1.0, 1.0));
    // Partial sums near 2^52: one trip count under the limit, one over.
    v.push((0, 4093, 0.0, 0.0, 1099511627776.0, 0.0));
    v.push((0, 4095, 0.0, 0.0, 1099511627776.0, 0.0));
    v.push((0, 1 << 20, 0.0, 0.0, 4096.0, 4096.0));
    v.push((0, 1 << 20, 0.0, 0.0, 8192.0, 4096.0));
    v
}

fn check_all(shape: Shape, module: &HirModule, id: HirId) {
    use zyntax_compiler::hir_interp::{HirInterpreter, value_to_f64};
    use zyntax_compiler::value::ZyntaxValue;
    // The interpreter takes the smaller ranges; a trip count of 2^51 is
    // for the native tiers, which skip a loop the test decides.
    let mut interp = HirInterpreter::new();
    for (i0, n, a0, b0, x, y) in cases().into_iter().filter(|c| c.1 - c.0 < 200_000) {
        let got = value_to_f64(
            &interp
                .call(
                    module,
                    "f",
                    vec![
                        ZyntaxValue::Int(i0),
                        ZyntaxValue::Int(n),
                        ZyntaxValue::Float(a0),
                        ZyntaxValue::Float(b0),
                        ZyntaxValue::Float(x),
                        ZyntaxValue::Float(y),
                    ],
                )
                .unwrap(),
        )
        .unwrap();
        same(
            got,
            reference(shape, i0, n, a0, b0, x, y),
            &format!("interpreter {i0} {n} {a0} {b0} {x} {y}"),
        );
    }
    let mut clif = zyntax_compiler::cranelift_backend::CraneliftBackend::new().unwrap();
    clif.compile_module(module).unwrap();
    clif.finalize_definitions().unwrap();
    let f: unsafe extern "C" fn(i64, i64, f64, f64, f64, f64) -> f64 =
        unsafe { std::mem::transmute(clif.get_function_ptr(id).unwrap()) };
    for (i0, n, a0, b0, x, y) in cases().into_iter().filter(|c| c.1 - c.0 < 5_000_000) {
        same(
            unsafe { f(i0, n, a0, b0, x, y) },
            reference(shape, i0, n, a0, b0, x, y),
            &format!("cranelift {i0} {n} {a0} {b0} {x} {y}"),
        );
    }
    #[cfg(feature = "llvm-backend")]
    {
        let context = inkwell::context::Context::create();
        let mut llvm = zyntax_compiler::llvm_jit_backend::LLVMJitBackend::new(&context).unwrap();
        llvm.compile_module(module).unwrap();
        let f: unsafe extern "C" fn(i64, i64, f64, f64, f64, f64) -> f64 =
            unsafe { std::mem::transmute(llvm.get_function_pointer(id).unwrap()) };
        for (i0, n, a0, b0, x, y) in cases().into_iter().filter(|c| c.1 - c.0 < 5_000_000) {
            same(
                unsafe { f(i0, n, a0, b0, x, y) },
                reference(shape, i0, n, a0, b0, x, y),
                &format!("llvm {i0} {n} {a0} {b0} {x} {y}"),
            );
        }
    }
}

#[test]
fn a_loop_of_run_time_inputs_is_versioned_and_exact_on_every_tier() {
    let (mut module, id) = build(Shape::Plain, true, [0.0; 4]);
    let stats = affine_version::run_module(&mut module);
    assert_eq!((stats.folded, stats.versioned), (0, 1));
    assert_eq!(loops(&module, id), 1, "the original loop stays");
    check_all(Shape::Plain, &module, id);
    let again = affine_version::run_module(&mut module);
    assert_eq!(
        (again.folded, again.versioned),
        (0, 0),
        "a version is not versioned again"
    );
}

#[test]
fn a_way_round_the_loop_and_the_exit_phis_stay_correct() {
    let (mut module, id) = build(Shape::Bypass, true, [0.0; 4]);
    let stats = affine_version::run_module(&mut module);
    assert_eq!((stats.folded, stats.versioned), (0, 1));
    check_all(Shape::Bypass, &module, id);
}

fn check_constants(shape: Shape, consts: [f64; 4], folds: bool) {
    let (mut module, id) = build(shape, false, consts);
    let stats = affine_version::run_module(&mut module);
    assert_eq!(
        (stats.folded, stats.versioned),
        (usize::from(folds), 0),
        "{consts:?}"
    );
    assert_eq!(loops(&module, id), usize::from(!folds), "{consts:?}");
    let want = reference(
        shape, 3, 1_000_000, consts[0], consts[1], consts[2], consts[3],
    );
    use zyntax_compiler::hir_interp::{HirInterpreter, value_to_f64};
    let got = value_to_f64(&HirInterpreter::new().call(&module, "f", vec![]).unwrap()).unwrap();
    same(got, want, "interpreter");
    let mut clif = zyntax_compiler::cranelift_backend::CraneliftBackend::new().unwrap();
    clif.compile_module(&module).unwrap();
    clif.finalize_definitions().unwrap();
    let f: unsafe extern "C" fn() -> f64 =
        unsafe { std::mem::transmute(clif.get_function_ptr(id).unwrap()) };
    same(unsafe { f() }, want, "cranelift");
    #[cfg(feature = "llvm-backend")]
    {
        let context = inkwell::context::Context::create();
        let mut llvm = zyntax_compiler::llvm_jit_backend::LLVMJitBackend::new(&context).unwrap();
        llvm.compile_module(&module).unwrap();
        let f: unsafe extern "C" fn() -> f64 =
            unsafe { std::mem::transmute(llvm.get_function_pointer(id).unwrap()) };
        same(unsafe { f() }, want, "llvm");
    }
}

#[test]
fn a_loop_of_constants_is_removed() {
    check_constants(Shape::Plain, [0.0, 0.0, 1.0, 4.0], true);
    check_constants(Shape::Plain, [-0.0, -0.0, -0.0, -0.0], true);
    check_constants(Shape::Plain, [7.0, -3.0, 2.0, -5.0], true);
}

#[test]
fn a_loop_of_constants_with_a_way_round_is_removed() {
    check_constants(Shape::Bypass, [1.0, 2.0, 3.0, 4.0], true);
}

#[test]
fn a_loop_of_constants_the_test_refuses_is_kept() {
    check_constants(Shape::Plain, [0.0, 0.0, 0.5, 1.0], false);
    check_constants(Shape::Plain, [0.0, 0.0, 1e12, 1e12], false);
    check_constants(Shape::Bypass, [0.0, 0.0, f64::NAN, 1.0], false);
}
