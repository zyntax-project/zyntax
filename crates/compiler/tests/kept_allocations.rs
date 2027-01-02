//! Where a program sees its objects die, an allocation nothing reads stays
//! in the code: a loop that waits for a death ends by what it allocates.
//!
//! One test to a process: what the program sees holds for all of it.

#![cfg(feature = "cranelift-backend")]

use zyntax_compiler::{collector, hir::*};
use zyntax_typed_ast::InternedString;

/// A function that allocates, writes and reads one object.
fn module() -> HirModule {
    let mut f = HirFunction::new(
        InternedString::new_global("main"),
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
    let size = f.create_value(HirType::I64, HirValueKind::Constant(HirConstant::I64(8)));
    let seven = f.create_value(HirType::I64, HirValueKind::Constant(HirConstant::I64(7)));
    let ptr = HirType::Ptr(std::sync::Arc::new(HirType::I64));
    let object = f.create_value(ptr, HirValueKind::Instruction);
    let read = f.create_value(HirType::I64, HirValueKind::Instruction);
    let entry = f.entry_block;
    let block = f.blocks.get_mut(&entry).unwrap();
    block.instructions.extend([
        HirInstruction::Call {
            result: Some(object),
            callee: HirCallable::Intrinsic(Intrinsic::Malloc),
            args: vec![size],
            type_args: vec![],
            const_args: vec![],
            is_tail: false,
        },
        HirInstruction::Store {
            value: seven,
            ptr: object,
            align: 8,
            volatile: false,
        },
        HirInstruction::Load {
            result: read,
            ptr: object,
            ty: HirType::I64,
            align: 8,
            volatile: false,
        },
    ]);
    block.terminator = HirTerminator::Return { values: vec![read] };
    let mut module = HirModule::new(InternedString::new_global("kept"));
    module.functions.insert(f.id, f);
    module
}

fn allocations(module: &HirModule) -> usize {
    let allocates = |i: &&HirInstruction| {
        matches!(
            i,
            HirInstruction::Call {
                callee: HirCallable::Intrinsic(Intrinsic::Malloc),
                ..
            }
        )
    };
    module
        .functions
        .values()
        .flat_map(|f| f.blocks.values())
        .map(|b| b.instructions.iter().filter(allocates).count())
        .sum()
}

/// What the HIR passes leave, and whether LLVM may remove an allocation
/// it is given.
fn optimized() -> (usize, bool) {
    let mut optimized = module();
    zyntax_compiler::run_interp_safe_opts(&mut optimized);
    #[cfg(feature = "llvm-backend")]
    let removable = zyntax_compiler::compile_module_to_llvm_ir(&module(), "kept")
        .unwrap()
        .contains("alloc-family");
    #[cfg(not(feature = "llvm-backend"))]
    let removable = !collector::allocations_are_seen();
    (allocations(&optimized), removable)
}

#[test]
fn an_allocation_a_program_waits_on_stays() {
    assert_eq!(optimized(), (0, true), "nothing sees the object");
    collector::expect_visible_deaths();
    assert_eq!(optimized(), (1, false));
}
