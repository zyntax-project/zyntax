//! An aggregate value keeps its contents for as long as it is read, on
//! every backend, though most of them hold it by address in storage its
//! definition writes again.

#[cfg(feature = "wasm-jit")]
mod wasm_support;

use zyntax_compiler::hir::*;
use zyntax_typed_ast::InternedString;

fn aggregate(fields: usize) -> HirType {
    HirType::Struct(HirStructType {
        name: None,
        fields: vec![HirType::I64; fields].into(),
        packed: false,
    })
}

fn array(fields: usize) -> HirType {
    HirType::Array(std::sync::Arc::new(HirType::I64), fields as u64)
}

struct Build {
    func: HirFunction,
    at: HirId,
    ty: HirType,
}

impl Build {
    fn new(ty: HirType) -> Self {
        let func = HirFunction::new(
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
        let at = func.entry_block;
        Self { func, at, ty }
    }

    fn value(&mut self, ty: HirType, kind: HirValueKind) -> HirId {
        let id = HirId::new();
        self.func.values.insert(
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

    fn int(&mut self, n: i64) -> HirId {
        self.value(HirType::I64, HirValueKind::Constant(HirConstant::I64(n)))
    }

    fn push(&mut self, inst: HirInstruction) {
        self.func
            .blocks
            .get_mut(&self.at)
            .unwrap()
            .instructions
            .push(inst);
    }

    fn end(&mut self, terminator: HirTerminator) {
        let block = self.func.blocks.get_mut(&self.at).unwrap();
        block.successors = terminator.targets().to_vec();
        block.terminator = terminator;
    }

    fn binary(&mut self, op: BinaryOp, left: HirId, right: HirId) -> HirId {
        let ty = if op == BinaryOp::Lt {
            HirType::Bool
        } else {
            HirType::I64
        };
        let result = self.value(ty.clone(), HirValueKind::Instruction);
        self.push(HirInstruction::Binary {
            op,
            result,
            ty,
            left,
            right,
        });
        result
    }

    fn get(&mut self, aggregate: HirId, field: u32) -> HirId {
        let result = self.value(HirType::I64, HirValueKind::Instruction);
        self.push(HirInstruction::ExtractValue {
            result,
            ty: HirType::I64,
            aggregate,
            indices: vec![field],
        });
        result
    }

    fn with(&mut self, aggregate: HirId, field: u32, value: HirId) -> HirId {
        let ty = self.ty.clone();
        let result = self.value(ty.clone(), HirValueKind::Instruction);
        self.push(HirInstruction::InsertValue {
            result,
            ty,
            aggregate,
            value,
            indices: vec![field],
        });
        result
    }

    fn make(&mut self, fields: &[HirId]) -> HirId {
        let mut built = self.value(self.ty.clone(), HirValueKind::Undef);
        for (i, field) in fields.iter().enumerate() {
            built = self.with(built, i as u32, *field);
        }
        built
    }

    /// The result of `body` after `turns` turns from `start`, the
    /// aggregates carried by header phis.
    fn turns(
        &mut self,
        turns: i64,
        start: &[HirId],
        body: impl Fn(&mut Self, &[HirId]) -> Vec<HirId>,
    ) -> Vec<HirId> {
        let entry = self.at;
        let [header, inside, exit] = std::array::from_fn(|_| self.func.create_block());
        let (zero, one, limit) = (self.int(0), self.int(1), self.int(turns));
        self.end(HirTerminator::Branch { target: header });

        self.at = header;
        let i = self.value(HirType::I64, HirValueKind::Instruction);
        let carried: Vec<HirId> = start
            .iter()
            .map(|_| self.value(self.ty.clone(), HirValueKind::Instruction))
            .collect();
        let more = self.binary(BinaryOp::Lt, i, limit);
        self.end(HirTerminator::CondBranch {
            condition: more,
            true_target: inside,
            false_target: exit,
        });

        self.at = inside;
        let next = body(self, &carried);
        let after = self.binary(BinaryOp::Add, i, one);
        let latch = self.at;
        self.end(HirTerminator::Branch { target: header });

        let phis = &mut self.func.blocks.get_mut(&header).unwrap().phis;
        phis.push(HirPhi {
            result: i,
            ty: HirType::I64,
            incoming: vec![(zero, entry), (after, latch)],
        });
        for ((phi, first), next) in carried.iter().zip(start).zip(next) {
            phis.push(HirPhi {
                result: *phi,
                ty: self.ty.clone(),
                incoming: vec![(*first, entry), (next, latch)],
            });
        }
        for (block, preds) in [
            (header, vec![entry, latch]),
            (inside, vec![header]),
            (exit, vec![header]),
        ] {
            self.func.blocks.get_mut(&block).unwrap().predecessors = preds;
        }
        self.at = exit;
        carried
    }

    fn check(mut self, result: HirId, expected: i64) {
        self.end(HirTerminator::Return {
            values: vec![result],
        });
        let id = self.func.id;
        let mut module = HirModule::new(InternedString::new_global("aggregate_storage"));
        module.functions.insert(id, self.func);

        use zyntax_compiler::hir_interp::{HirInterpreter, value_to_i64};
        let answer = HirInterpreter::new()
            .call(&module, "main", vec![])
            .expect("interpret");
        assert_eq!(value_to_i64(&answer), Some(expected), "interpreter");

        #[cfg(feature = "cranelift-backend")]
        {
            use zyntax_compiler::cranelift_backend::CraneliftBackend;
            let mut backend = CraneliftBackend::new().expect("backend");
            backend.compile_module(&module).expect("compile");
            backend.finalize_definitions().expect("finalize");
            let entry = backend.get_function_ptr(id).expect("compiled");
            // SAFETY: `main` takes nothing and returns an i64.
            let main: extern "C" fn() -> i64 = unsafe { std::mem::transmute(entry) };
            assert_eq!(main(), expected, "Cranelift");
        }
        #[cfg(feature = "llvm-backend")]
        {
            let context = inkwell::context::Context::create();
            let mut backend =
                zyntax_compiler::llvm_jit_backend::LLVMJitBackend::new(&context).expect("backend");
            backend.set_use_mcjit(true);
            backend.compile_module(&module).expect("compile");
            let entry = backend.get_function_pointer(id).expect("compiled");
            // SAFETY: as above.
            let main: extern "C" fn() -> i64 = unsafe { std::mem::transmute(entry) };
            assert_eq!(main(), expected, "LLVM");
        }
        #[cfg(feature = "wasm-jit")]
        {
            use wasm_support::{Outcome, call, run};
            use zyntax_compiler::wasm_backend::WasmProgram;
            let program = WasmProgram::standalone(&module, &[id]).expect("compile");
            program.module.validate_full().expect("valid module");
            if let Some(got) = run(&program.module.bytes, "{}", &[call("main", &[])]) {
                assert_eq!(got, [Outcome::Big(expected)], "WebAssembly");
            }
        }
    }
}

/// `a, b = b, (a.0 + b.0, a.1 + b.1)`: `a` still reads the last `b` once
/// the next one is being built. Enough fields for the wide copy too.
#[test]
fn a_header_phi_outlives_the_next_run_of_its_value() {
    for ty in [aggregate(2), array(2), aggregate(12)] {
        let mut b = Build::new(ty);
        let (one, two, three, five) = (b.int(1), b.int(2), b.int(3), b.int(5));
        let width = match &b.ty {
            HirType::Struct(s) => s.fields.len(),
            _ => 2,
        };
        let first = b.make(&[[one, two].as_slice(), &vec![one; width - 2]].concat());
        let second = b.make(&[[three, five].as_slice(), &vec![one; width - 2]].concat());
        let end = b.turns(5, &[first, second], |b, now| {
            let mut fields = Vec::new();
            for field in 0..width as u32 {
                let (l, r) = (b.get(now[0], field), b.get(now[1], field));
                fields.push(b.binary(BinaryOp::Add, l, r));
            }
            vec![now[1], b.make(&fields)]
        });
        // 1 3 4 7 11 18 29 and 2 5 7 12 19 31 50.
        let k = b.int(1000);
        let (a0, b1) = (b.get(end[0], 0), b.get(end[1], 1));
        let scaled = b.binary(BinaryOp::Mul, a0, k);
        let result = b.binary(BinaryOp::Add, scaled, b1);
        b.check(result, 18_050);
    }
}

/// `p = (p.1, p.0)`: the first field is written before the second is read.
#[test]
fn a_value_is_read_while_its_successor_is_built() {
    let mut b = Build::new(aggregate(2));
    let (one, two) = (b.int(1), b.int(2));
    let start = b.make(&[one, two]);
    let end = b.turns(3, &[start], |b, now| {
        let undef = b.value(b.ty.clone(), HirValueKind::Undef);
        let second = b.get(now[0], 1);
        let half = b.with(undef, 0, second);
        let first = b.get(now[0], 0);
        vec![b.with(half, 1, first)]
    });
    let k = b.int(10);
    let (x, y) = (b.get(end[0], 0), b.get(end[0], 1));
    let x = b.binary(BinaryOp::Mul, x, k);
    let result = b.binary(BinaryOp::Add, x, y);
    b.check(result, 21);
}

/// Two values made from one keep their own fields, and so does the one.
#[test]
fn a_shared_base_is_not_written() {
    let mut b = Build::new(aggregate(2));
    let (one, two, three, four) = (b.int(1), b.int(2), b.int(3), b.int(4));
    let base = b.make(&[one, two]);
    let left = b.with(base, 0, three);
    let right = b.with(base, 1, four);
    let mut result = b.int(0);
    let k = b.int(10);
    for (from, field) in [
        (base, 0),
        (base, 1),
        (left, 0),
        (left, 1),
        (right, 0),
        (right, 1),
    ] {
        let digit = b.get(from, field);
        result = b.binary(BinaryOp::Mul, result, k);
        result = b.binary(BinaryOp::Add, result, digit);
    }
    b.check(result, 123_214);
}

/// A phi carrying one value round names it by address, and one with storage
/// of its own may be held whole. A select takes either as either arm.
#[test]
fn a_select_joins_an_address_and_a_value() {
    let mut b = Build::new(aggregate(2));
    let (one, two, three, five) = (b.int(1), b.int(2), b.int(3), b.int(5));
    let (first, second) = (b.make(&[one, two]), b.make(&[three, five]));
    let end = b.turns(3, &[first, second], |b, now| {
        let x = b.get(now[0], 0);
        let step = b.int(1);
        let x = b.binary(BinaryOp::Add, x, step);
        vec![b.with(now[0], 0, x), now[1]]
    });
    let condition = b.binary(BinaryOp::Lt, one, two);
    let k = b.int(10);
    let mut result = b.int(0);
    for (true_val, false_val) in [(end[0], end[1]), (end[1], end[0])] {
        let ty = b.ty.clone();
        let taken = b.value(ty.clone(), HirValueKind::Instruction);
        b.push(HirInstruction::Select {
            result: taken,
            ty,
            condition,
            true_val,
            false_val,
        });
        let digit = b.get(taken, 0);
        result = b.binary(BinaryOp::Mul, result, k);
        result = b.binary(BinaryOp::Add, result, digit);
    }
    b.check(result, 43);
}
