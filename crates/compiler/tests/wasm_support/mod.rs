//! Building HIR functions by hand, and running WebAssembly modules under
//! node.
//!
//! A machine without node skips the runs, unless `ZYNTAX_REQUIRE_WASM_ENGINE`
//! is set, as CI sets it.
#![allow(dead_code)]

use std::fmt::Write as _;
use std::sync::Arc;
use zyntax_compiler::hir::*;
use zyntax_compiler::hir_interp::{value_to_f64, value_to_i64};
use zyntax_compiler::value::ZyntaxValue;
use zyntax_typed_ast::InternedString;

pub fn ptr(ty: HirType) -> HirType {
    HirType::Ptr(Arc::new(ty))
}

pub fn structure(fields: &[HirType]) -> HirType {
    HirType::Struct(HirStructType {
        name: None,
        fields: fields.into(),
        packed: false,
    })
}

pub fn signature(params: &[HirType], returns: HirType) -> HirFunctionSignature {
    HirFunctionSignature {
        params: params
            .iter()
            .enumerate()
            .map(|(i, ty)| HirParam {
                id: HirId::new(),
                name: InternedString::new_global(&format!("p{i}")),
                ty: ty.clone(),
                attributes: ParamAttributes::default(),
                ownership: ParamOwnership::default(),
            })
            .collect(),
        returns: match returns {
            HirType::Void => vec![],
            ty => vec![ty],
        },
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

/// A function under construction; instructions go to the current block.
pub struct Fun {
    pub f: HirFunction,
    at: HirId,
}

impl Fun {
    pub fn new(name: &str, params: &[HirType], returns: HirType) -> Self {
        let mut f = HirFunction::new(InternedString::new_global(name), signature(params, returns));
        for (i, param) in f.signature.params.iter().enumerate() {
            f.values.insert(
                param.id,
                HirValue {
                    id: param.id,
                    ty: param.ty.clone(),
                    kind: HirValueKind::Parameter(i as u32),
                    span: None,
                },
            );
        }
        let at = f.entry_block;
        Self { f, at }
    }

    pub fn id(&self) -> HirId {
        self.f.id
    }

    pub fn param(&self, i: usize) -> HirId {
        self.f.signature.params[i].id
    }

    pub fn constant(&mut self, ty: HirType, value: HirConstant) -> HirId {
        self.f.create_value(ty, HirValueKind::Constant(value))
    }

    pub fn i64(&mut self, value: i64) -> HirId {
        self.constant(HirType::I64, HirConstant::I64(value))
    }

    pub fn i32(&mut self, value: i32) -> HirId {
        self.constant(HirType::I32, HirConstant::I32(value))
    }

    pub fn undef(&mut self, ty: HirType) -> HirId {
        self.f.create_value(ty, HirValueKind::Undef)
    }

    pub fn block(&mut self) -> HirId {
        self.f.create_block()
    }

    pub fn entry(&self) -> HirId {
        self.f.entry_block
    }

    pub fn at(&mut self, block: HirId) {
        self.at = block;
    }

    /// Add an instruction with a result of type `ty`.
    pub fn inst(&mut self, ty: HirType, make: impl FnOnce(HirId) -> HirInstruction) -> HirId {
        let result = self.f.create_value(ty, HirValueKind::Instruction);
        self.push(make(result));
        result
    }

    pub fn push(&mut self, inst: HirInstruction) {
        self.f.blocks[&self.at].instructions.push(inst);
    }

    pub fn bin(&mut self, op: BinaryOp, ty: HirType, left: HirId, right: HirId) -> HirId {
        self.inst(ty.clone(), |result| HirInstruction::Binary {
            op,
            result,
            ty,
            left,
            right,
        })
    }

    pub fn cast(&mut self, op: CastOp, ty: HirType, operand: HirId) -> HirId {
        self.inst(ty.clone(), |result| HirInstruction::Cast {
            op,
            result,
            ty,
            operand,
        })
    }

    pub fn call(&mut self, ty: HirType, callee: HirCallable, args: &[HirId]) -> HirId {
        self.inst(ty, |result| HirInstruction::Call {
            result: Some(result),
            callee,
            args: args.to_vec(),
            type_args: vec![],
            const_args: vec![],
            is_tail: false,
        })
    }

    pub fn load(&mut self, ty: HirType, ptr: HirId) -> HirId {
        self.inst(ty.clone(), |result| HirInstruction::Load {
            result,
            ty,
            ptr,
            align: 1,
            volatile: false,
        })
    }

    pub fn store(&mut self, ptr: HirId, value: HirId) {
        self.push(HirInstruction::Store {
            value,
            ptr,
            align: 1,
            volatile: false,
        });
    }

    pub fn insert(&mut self, aggregate: HirId, value: HirId, indices: &[u32]) -> HirId {
        let ty = self.f.values[&aggregate].ty.clone();
        self.inst(ty.clone(), |result| HirInstruction::InsertValue {
            result,
            ty,
            aggregate,
            value,
            indices: indices.to_vec(),
        })
    }

    pub fn extract(&mut self, ty: HirType, aggregate: HirId, indices: &[u32]) -> HirId {
        self.inst(ty.clone(), |result| HirInstruction::ExtractValue {
            result,
            ty,
            aggregate,
            indices: indices.to_vec(),
        })
    }

    pub fn phi(&mut self, block: HirId, ty: HirType) -> HirId {
        let result = self.f.create_value(ty.clone(), HirValueKind::Instruction);
        self.f.blocks[&block].phis.push(HirPhi {
            result,
            ty,
            incoming: vec![],
        });
        result
    }

    /// `phi` is `value` when control comes from `from`.
    pub fn incoming(&mut self, phi: HirId, value: HirId, from: HirId) {
        for block in self.f.blocks.values_mut() {
            for p in &mut block.phis {
                if p.result == phi {
                    p.incoming.push((value, from));
                }
            }
        }
    }

    pub fn end(&mut self, terminator: HirTerminator) {
        self.f.blocks[&self.at].terminator = terminator;
    }

    pub fn ret(&mut self, value: HirId) {
        self.end(HirTerminator::Return {
            values: vec![value],
        });
    }

    pub fn goto(&mut self, target: HirId) {
        self.end(HirTerminator::Branch { target });
    }

    pub fn branch(&mut self, condition: HirId, true_target: HirId, false_target: HirId) {
        self.end(HirTerminator::CondBranch {
            condition,
            true_target,
            false_target,
        });
    }

    pub fn finish(mut self) -> HirFunction {
        self.f.rebuild_cfg_edges();
        self.f
    }
}

pub fn module(functions: Vec<HirFunction>) -> HirModule {
    let mut module = HirModule::new(InternedString::new_global("wasm_test"));
    for f in functions {
        module.functions.insert(f.id, f);
    }
    module
}

/// An argument as the engine takes it.
#[derive(Clone, Copy, Debug)]
pub enum Arg {
    I32(i32),
    I64(i64),
    F64(f64),
}

/// What a call gave.
#[derive(Clone, Debug, PartialEq)]
pub enum Outcome {
    /// An `i64` result.
    Big(i64),
    /// The bits of any other number, as an `f64`.
    Number(u64),
    Nothing,
    Trap(String),
}

impl Outcome {
    pub fn int(&self) -> i64 {
        match self {
            Outcome::Big(v) => *v,
            Outcome::Number(bits) => f64::from_bits(*bits) as i64,
            other => panic!("not an integer: {other:?}"),
        }
    }

    pub fn float(&self) -> f64 {
        match self {
            Outcome::Number(bits) => f64::from_bits(*bits),
            other => panic!("not a float: {other:?}"),
        }
    }

    /// Whether the interpreter's result for a function returning `ty` is
    /// this one.
    pub fn agrees(&self, interpreted: &ZyntaxValue, ty: &HirType) -> bool {
        match ty {
            HirType::Void => *self == Outcome::Nothing,
            HirType::F32 | HirType::F64 => {
                let (a, b) = (self.float(), value_to_f64(interpreted));
                b.is_some_and(|b| a == b || (a.is_nan() && b.is_nan()))
            }
            // JavaScript shows every i32 as a signed number.
            HirType::U32 => value_to_i64(interpreted).map(|v| v as u32) == Some(self.int() as u32),
            _ => value_to_i64(interpreted) == Some(self.int()),
        }
    }
}

pub struct Call {
    pub export: String,
    pub args: Vec<Arg>,
}

pub fn call(export: &str, args: &[Arg]) -> Call {
    Call {
        export: export.to_string(),
        args: args.to_vec(),
    }
}

/// Instantiate `bytes` with `imports`, a JavaScript object literal whose
/// functions may use the instance's exports as `api`, and make `calls` in
/// order. `None` when there is no engine here.
pub fn run(bytes: &[u8], imports: &str, calls: &[Call]) -> Option<Vec<Outcome>> {
    let calls: Vec<String> = calls
        .iter()
        .map(|call| {
            let args: Vec<String> = call
                .args
                .iter()
                .map(|arg| match arg {
                    Arg::I32(v) => format!("{v}"),
                    Arg::I64(v) => format!("{v}n"),
                    Arg::F64(v) => format!("bits(0x{:x}n)", v.to_bits()),
                })
                .collect();
            format!("api[{:?}]({})", call.export, args.join(","))
        })
        .collect();
    evaluate(bytes, imports, &calls)
}

/// Instantiate `bytes` as [`run`] does and evaluate each JavaScript
/// expression in turn.
pub fn evaluate(bytes: &[u8], imports: &str, calls: &[String]) -> Option<Vec<Outcome>> {
    let have = std::process::Command::new("node")
        .arg("--version")
        .output()
        .is_ok_and(|o| o.status.success());
    if !have {
        assert!(
            std::env::var_os("ZYNTAX_REQUIRE_WASM_ENGINE").is_none(),
            "node is required here and is not on the path"
        );
        eprintln!("no node; skipping the run");
        return None;
    }
    static NEXT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    let at = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("zyntax_wasm_{}_{at}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    std::fs::write(dir.join("m.wasm"), bytes).expect("write module");
    let mut list = String::new();
    for call in calls {
        let _ = writeln!(list, "() => {call},");
    }
    let script = format!(
        r#"
const fs = require('fs');
const cell = new DataView(new ArrayBuffer(8));
const bits = (b) => {{ cell.setBigUint64(0, b); return cell.getFloat64(0); }};
const show = (v) => {{
  if (v === undefined) return 'nothing';
  if (typeof v === 'bigint') return 'big ' + v;
  cell.setFloat64(0, Number(v));
  return 'number ' + cell.getBigUint64(0);
}};
let api;
const imports = {imports};
const compiled = new WebAssembly.Module(fs.readFileSync(__dirname + '/m.wasm'));
api = new WebAssembly.Instance(compiled, imports).exports;
for (const call of [{list}]) {{
  let line;
  try {{ line = show(call()); }}
  catch (e) {{ line = 'trap ' + String(e.message).split('\n')[0]; }}
  fs.writeSync(1, line + '\n');
}}
"#
    );
    let path = dir.join("run.cjs");
    std::fs::write(&path, script).expect("write script");
    let out = std::process::Command::new("node")
        .arg(&path)
        .output()
        .expect("run node");
    let _ = std::fs::remove_dir_all(&dir);
    let text = String::from_utf8_lossy(&out.stdout).to_string();
    let outcomes: Vec<Outcome> = text
        .lines()
        .map(|line| match line.split_once(' ') {
            Some(("big", v)) => Outcome::Big(v.parse().expect("i64")),
            Some(("number", v)) => Outcome::Number(v.parse().expect("bits")),
            Some(("trap", why)) => Outcome::Trap(why.to_string()),
            _ => Outcome::Nothing,
        })
        .collect();
    assert_eq!(
        outcomes.len(),
        calls.len(),
        "the module did not run: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    Some(outcomes)
}
