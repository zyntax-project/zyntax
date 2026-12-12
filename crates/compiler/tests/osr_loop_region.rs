#![cfg(feature = "cranelift-backend")]

//! A loop outlined as a region of its own: it returns the number of the
//! exit it left through and writes what that exit hands on into the frame.

mod common;

use common::counted_loop;
use zyntax_compiler::cranelift_backend::CraneliftBackend;
use zyntax_compiler::hir::{HirId, HirType};
use zyntax_compiler::osr;
use zyntax_typed_ast::InternedString;

type Region = extern "C" fn(i32, i32, i32, *mut u8) -> i64;

#[test]
fn a_counted_loop_is_a_region_with_one_exit() {
    let (function, header) = counted_loop();
    let outlined = osr::outline_loop(
        &function,
        header,
        HirId::new(),
        InternedString::new_global("count_to$loop0"),
    )
    .expect("the loop stands alone");
    let info = &outlined.info;

    assert_eq!(info.exits.len(), 1);
    let exit = &info.exits[0];
    assert_ne!(exit.target, header, "the loop leaves for the exit block");
    assert_eq!(exit.outs.len(), 1, "the sum is what the exit block reads");
    assert!(exit.copies.is_empty());

    // The header's two phis, then the parameter the loop reads.
    assert_eq!(info.live_ins.len(), 3);
    let region = &outlined.outlined.function;
    assert_eq!(region.signature.returns, vec![HirType::I64]);
    assert_eq!(region.signature.params.len(), info.live_ins.len() + 1);
    assert!(region.attributes.osr_region);

    // The adapter's site names the loop alone.
    let layout = &outlined.outlined.adapter_layout;
    assert!(layout.loop_only);
    assert!(osr::is_loop_site(layout.site_key()));
    assert_eq!(osr::site_ordinal(layout.site_key()), layout.loop_ordinal);
}

#[test]
fn a_region_is_not_the_rest_of_the_function() {
    let (function, header) = counted_loop();
    let rest = osr::osr_layout(&function, header).expect("a layout");
    let outlined = osr::outline_loop(
        &function,
        header,
        HirId::new(),
        InternedString::new_global("count_to$loop0"),
    )
    .expect("the loop stands alone");
    // The code after the loop is the interpreter's: the region holds the
    // header, the body, the way in and one stub for the way out.
    assert_eq!(outlined.outlined.function.blocks.len(), 4);
    assert_ne!(outlined.outlined.adapter_layout.site_key(), rest.site_key());
}

#[test]
fn the_region_runs_the_loop_and_hands_on_its_result() {
    let (function, header) = counted_loop();
    let region_id = HirId::new();
    let outlined = osr::outline_loop(
        &function,
        header,
        region_id,
        InternedString::new_global("count_to$loop0"),
    )
    .expect("the loop stands alone");
    let info = &outlined.info;

    let osr_syms = osr::osr_runtime_symbols();
    let mut backend = CraneliftBackend::with_runtime_symbols(&osr_syms).expect("backend");
    backend.set_compile_tier(0);
    backend.set_compile_bead_id(0x100F);
    backend
        .compile_function(region_id, &outlined.outlined.function)
        .expect("the region compiles");
    backend.finalize_definitions().expect("finalize");
    let region: Region =
        unsafe { std::mem::transmute(backend.get_function_ptr(region_id).unwrap()) };

    let mut frame = vec![0u64; (info.frame_size as usize).div_ceil(8)];
    let exit = region(0, 0, 10, frame.as_mut_ptr() as *mut u8);
    assert_eq!(exit, 0, "the loop's only exit");

    let (_, _, at) = info.exits[0].outs[0];
    let sum = unsafe {
        std::ptr::read_unaligned((frame.as_ptr() as *const u8).add(at as usize) as *const i32)
    };
    assert_eq!(sum, 45, "the sum of 0..10");
}

#[test]
fn a_region_entered_mid_loop_continues_from_the_frame() {
    let (function, header) = counted_loop();
    let region_id = HirId::new();
    let outlined = osr::outline_loop(
        &function,
        header,
        region_id,
        InternedString::new_global("count_to$loop0"),
    )
    .expect("the loop stands alone");
    let info = &outlined.info;

    let osr_syms = osr::osr_runtime_symbols();
    let mut backend = CraneliftBackend::with_runtime_symbols(&osr_syms).expect("backend");
    backend.set_compile_tier(0);
    backend.set_compile_bead_id(0x1010);
    backend
        .compile_function(region_id, &outlined.outlined.function)
        .expect("the region compiles");
    backend.finalize_definitions().expect("finalize");
    let region: Region =
        unsafe { std::mem::transmute(backend.get_function_ptr(region_id).unwrap()) };

    // Four steps done (sum 0+1+2+3 = 6), six to go.
    let mut frame = vec![0u64; (info.frame_size as usize).div_ceil(8)];
    let exit = region(4, 6, 10, frame.as_mut_ptr() as *mut u8);
    assert_eq!(exit, 0);
    let (_, _, at) = info.exits[0].outs[0];
    let sum = unsafe {
        std::ptr::read_unaligned((frame.as_ptr() as *const u8).add(at as usize) as *const i32)
    };
    assert_eq!(sum, 45);
}

mod interpreted {
    use super::*;
    use std::sync::Arc;
    use zyntax_compiler::beadie_adapter::{ZyntaxCraneliftBackend, ZyntaxFunctionDef};
    use zyntax_compiler::hir::{
        BinaryOp, HirBlock, HirFunction, HirInstruction, HirModule, HirPhi, HirTerminator,
        HirValue, HirValueKind,
    };
    use zyntax_compiler::hir_interp::HirInterpreter;
    use zyntax_compiler::value::ZyntaxValue;

    /// `count_to` with a block between the loop and its return that takes
    /// the sum through a phi and adds one: the exit has a phi copy to
    /// make, and a value to hand on.
    fn counted_loop_with_a_tail() -> (HirFunction, HirId) {
        let (mut function, header) = counted_loop();
        let exit = function.blocks[&header].successors[1];
        let sum = function.blocks[&header].phis[1].result;
        let one = function
            .values
            .iter()
            .find_map(|(id, value)| {
                matches!(
                    value.kind,
                    HirValueKind::Constant(zyntax_compiler::hir::HirConstant::I32(1))
                )
                .then_some(*id)
            })
            .unwrap();
        let (mid, taken, plus) = (HirId::new(), HirId::new(), HirId::new());
        for id in [taken, plus] {
            function.values.insert(
                id,
                HirValue {
                    id,
                    ty: HirType::I32,
                    kind: HirValueKind::Instruction,
                    span: None,
                },
            );
        }
        let mut block = HirBlock::new(mid);
        block.phis.push(HirPhi {
            result: taken,
            ty: HirType::I32,
            incoming: vec![(sum, header)],
        });
        block.instructions.push(HirInstruction::Binary {
            op: BinaryOp::Add,
            result: plus,
            ty: HirType::I32,
            left: taken,
            right: one,
        });
        block.terminator = HirTerminator::Branch { target: exit };
        function.blocks.insert(mid, block);
        match &mut function.blocks.get_mut(&header).unwrap().terminator {
            HirTerminator::CondBranch { false_target, .. } => *false_target = mid,
            other => panic!("the header branches on its bound, got {other:?}"),
        }
        function.blocks.get_mut(&exit).unwrap().terminator =
            HirTerminator::Return { values: vec![plus] };
        function.rebuild_cfg_edges();
        (function, header)
    }

    /// The function run by the interpreter with its loop's region
    /// published, and how many frames left for it.
    fn run(function: HirFunction, header: HirId, n: i32) -> (i64, u64) {
        const BEAD: u64 = 0x1020;
        let func_id = function.id;
        let mut module = HirModule::new(InternedString::new_global("m"));
        module.functions.insert(func_id, function.clone());
        let osr_syms = osr::osr_runtime_symbols();
        let backend = CraneliftBackend::with_runtime_symbols(&osr_syms).expect("backend");
        let shared = Arc::new(ZyntaxCraneliftBackend::new(backend));

        let def = ZyntaxFunctionDef {
            id: func_id,
            function: Arc::new(function),
            module: Arc::new(module.clone()),
            tier: 0,
            bead_id: BEAD,
        };
        let made = shared
            .outlined_loop_at(&def, header, &|f| f)
            .expect("the loop stands alone");
        let info = made.loop_info.clone().expect("how the frame continues");
        for (site, code) in &made.sites {
            assert!(osr::is_loop_site(*site));
            osr::publish_loop_info(BEAD, *site, Arc::clone(&info));
            osr::publish_helper(BEAD, *site, *code);
        }

        let for_thunks = Arc::clone(&shared);
        let mut interp = HirInterpreter::new();
        interp.set_native_bridge(
            Box::new(move |sig| for_thunks.with_lock(|be| be.interp_thunk(sig).ok())),
            Box::new(|_| None),
            Box::new(move |id| (id == func_id).then_some(BEAD)),
        );
        let result = interp
            .call(&module, "count_to", vec![ZyntaxValue::I32(n)])
            .expect("run");
        let value = match result {
            ZyntaxValue::I32(v) => v as i64,
            ZyntaxValue::Int(v) => v,
            other => panic!("an integer comes back, got {other:?}"),
        };
        (value, interp.frame_transfers())
    }

    #[test]
    fn a_frame_runs_its_loop_natively_and_finishes_in_the_interpreter() {
        let (function, header) = counted_loop();
        let (got, transfers) = run(function, header, 2000);
        assert_eq!(got, 1999000);
        assert_eq!(transfers, 1, "the loop ran from the region");
    }

    #[test]
    fn the_phi_copies_of_the_exit_edge_are_made() {
        let (function, header) = counted_loop_with_a_tail();
        let (got, transfers) = run(function, header, 2000);
        assert_eq!(
            got, 1999001,
            "the tail adds one to the sum the loop handed on"
        );
        assert_eq!(transfers, 1);
    }
}
