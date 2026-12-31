//! A module holding a function and every function it calls.
//!
//! Two kinds of module come out of the same code. A standalone one brings
//! its memory, stack, heap, function table, constants and string
//! comparisons, and imports only the other runtime symbols the program
//! names. A hosted one runs beside the interpreter: it uses the host's
//! memory and stack, reads the constants the interpreter placed, and reaches
//! a function that has no WebAssembly form through an import that interprets
//! it.
//!
//! Functions call each other directly. A call through a pointer goes to a
//! table of entries that all take and return 64-bit values, because the
//! types at an indirect call in HIR are those of the caller, which need
//! not be the callee's; an entry converts and calls the function. An
//! aggregate travels as the address of its bytes, and one returned by value
//! is written where the caller's first argument says.

use super::allocator::{FREE_LISTS_SIZE, Heap, Routine};
use super::body::{self, Compiled};
use super::control_flow::Code;
use super::repr::{self, Repr, by_address, int_constant, signature_code};
use super::strings;
use super::{Result, WasmEmitError, WasmModule, compact_locals, host_bridge_wasm_name};
use crate::abi::{
    is_growable_list_header, returns_through_destination, struct_carried_as_its_field,
};
use crate::hir::{
    HirCallable, HirConstant, HirFunction, HirId, HirInstruction, HirModule, HirType, HirVTable,
    IdHashMap, IdHashSet,
};
use crate::string_intrinsics::STRING_EQUALS;
use crate::value_layout::{size_of_hir_ty, struct_layout};
use indexmap::IndexSet;
use std::collections::HashMap;
use wasm_encoder::{
    CodeSection, ConstExpr, DataSection, ElementSection, Elements, EntityType, ExportKind,
    ExportSection, Function, FunctionSection, GlobalSection, GlobalType, ImportSection,
    Instruction as WasmInst, MemorySection, MemoryType, Module, NameMap, NameSection, RefType,
    StartSection, TableSection, TableType, TypeSection, ValType,
};

/// Bytes of stack a standalone module has. It grows down to
/// [`STACK_LIMIT`], below everything else in memory.
const STACK_SIZE: u32 = 1 << 20;
/// The lowest stack address, which keeps zero from being anyone's address.
const STACK_LIMIT: u32 = 1024;
const PAGE: u32 = 1 << 16;

/// The global every frame is taken from.
pub(super) const STACK_POINTER: u32 = 0;
/// Imported by a hosted module: where the host's stack ends.
const HOST_STACK_LIMIT: u32 = 1;
/// Defined by a standalone module: the end of its heap.
const HEAP_END: u32 = 1;

/// Constants the interpreter has placed in the memory a hosted module
/// shares with it.
pub trait WasmHost {
    /// The address of the global `id`.
    fn global(&mut self, id: HirId) -> Option<u32>;
    /// The address of a string constant holding `bytes`.
    fn string(&mut self, bytes: &[u8]) -> Option<u32>;
}

/// A function of a [`WasmProgram`] its user can call.
#[derive(Clone, Debug)]
pub struct WasmExport {
    pub id: HirId,
    pub name: String,
    /// The leading address of a function that returns an aggregate is one of
    /// these.
    pub params: Vec<Repr>,
    pub result: Option<Repr>,
}

/// A function a [`WasmProgram`] expects its user to supply.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct WasmImport {
    pub module: &'static str,
    pub name: String,
    pub params: Vec<Repr>,
    pub result: Option<Repr>,
}

/// A compiled call graph.
#[derive(Clone, Debug)]
pub struct WasmProgram {
    pub module: WasmModule,
    pub exports: Vec<WasmExport>,
    pub imports: Vec<WasmImport>,
    /// Functions a hosted module leaves to the interpreter, with the reason.
    pub interpreted: Vec<(HirId, String)>,
}

impl WasmProgram {
    /// Compile `entries` and all they reach into a module that needs
    /// nothing but its imports, exporting each entry by its name. The
    /// module's initializers run when it is instantiated. A function that
    /// has no WebAssembly form is an error.
    pub fn standalone(module: &HirModule, entries: &[HirId]) -> Result<Self> {
        let mut data = Data::at(STACK_SIZE);
        let free_lists = data.place(&[0; FREE_LISTS_SIZE], 16);
        let link = Link::Standalone { data, free_lists };
        Linker::new(module, link).link(entries)
    }

    /// Compile `entry` and what it reaches into a module for the runtime
    /// that interprets the rest of `module`, exporting it as `entry`.
    pub fn hosted(module: &HirModule, entry: HirId, host: &mut dyn WasmHost) -> Result<Self> {
        Linker::new(module, Link::Hosted { host }).link(&[entry])
    }
}

/// How a function is called.
#[derive(Clone, Debug)]
pub(super) struct Signature {
    /// Size of the aggregate returned through a leading address.
    pub destination: Option<usize>,
    pub params: Vec<Repr>,
    pub result: Option<Repr>,
}

impl Signature {
    pub(super) fn of(func: &HirFunction) -> Result<Self> {
        let params = func
            .signature
            .params
            .iter()
            .map(|p| Repr::of(&p.ty))
            .collect::<Result<Vec<_>>>()?;
        let returns: Vec<&HirType> = func
            .signature
            .returns
            .iter()
            .filter(|ty| **ty != HirType::Void)
            .collect();
        let (destination, result) = match returns[..] {
            [] => (None, None),
            [ty] => Self::returning(ty, func.is_external)?,
            _ => {
                return Err(WasmEmitError::Unsupported(
                    "a function with several results".into(),
                ));
            }
        };
        if func.signature.is_variadic {
            return Err(WasmEmitError::Unsupported("a variadic function".into()));
        }
        Ok(Self {
            destination,
            params,
            result,
        })
    }

    /// How a value of `ty` comes back: the size of the destination it is
    /// written to, or the form it is returned in.
    pub(super) fn returning(ty: &HirType, foreign: bool) -> Result<(Option<usize>, Option<Repr>)> {
        if *ty == HirType::Void {
            return Ok((None, None));
        }
        if returns_through_destination(ty) {
            if foreign {
                return Err(WasmEmitError::Unsupported(
                    "an aggregate returned by value from outside the program".into(),
                ));
            }
            return Ok((Some(size_of_hir_ty(ty)), None));
        }
        let list = matches!(ty, HirType::Struct(s) if is_growable_list_header(s));
        if by_address(ty) && !list {
            return Err(WasmEmitError::Unsupported(
                "an array returned by value".into(),
            ));
        }
        Ok((None, Some(Repr::of(ty)?)))
    }

    /// The parameters with the destination in front.
    pub(super) fn all_params(&self) -> Vec<Repr> {
        let destination = self.destination.map(|_| Repr::Address);
        destination.into_iter().chain(self.params.clone()).collect()
    }

    /// Whether the interpreter can be called this way: it takes and returns
    /// 64-bit values, and has no storage of its caller's to fill.
    fn crosses_to_host(&self) -> bool {
        self.destination.is_none()
            && !self.params.contains(&Repr::V128)
            && self.result != Some(Repr::V128)
    }
}

/// What a `call` names until the indices of the finished module are known.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum Callee {
    Function(HirId),
    /// The table entry of a function.
    Entry(HirId),
    Import(WasmImport),
    Malloc,
    Free,
    Realloc,
    StringEquals,
    StringCompare,
    /// Runs the module's initializers.
    Start,
}

enum Link<'m> {
    Standalone { data: Data, free_lists: u32 },
    Hosted { host: &'m mut dyn WasmHost },
}

/// Bytes with fixed addresses.
struct Data {
    base: u32,
    image: Vec<u8>,
}

impl Data {
    fn at(base: u32) -> Self {
        Self {
            base,
            image: Vec::new(),
        }
    }

    fn place(&mut self, bytes: &[u8], align: usize) -> u32 {
        let at = self.image.len().next_multiple_of(align.max(1));
        self.image.resize(at, 0);
        self.image.extend_from_slice(bytes);
        self.base + at as u32
    }

    fn end(&self) -> u32 {
        self.base + self.image.len() as u32
    }

    /// The parts that are not zero, which memory already is.
    fn segments(&self) -> Vec<(u32, &[u8])> {
        const GAP: usize = 16;
        let mut segments = Vec::new();
        let mut at = 0;
        while let Some(first) = self.image[at..].iter().position(|b| *b != 0) {
            let start = at + first;
            let mut end = start + 1;
            let mut i = end;
            while i < self.image.len() && i - end < GAP {
                if self.image[i] != 0 {
                    end = i + 1;
                }
                i += 1;
            }
            segments.push((self.base + start as u32, &self.image[start..end]));
            at = end;
        }
        segments
    }
}

/// A function of the module being written.
struct Defined {
    slot: u32,
    type_index: u32,
    name: String,
    locals: Vec<ValType>,
    code: Code,
}

pub(super) struct Linker<'m> {
    pub(super) module: &'m HirModule,
    link: Link<'m>,
    callees: IndexSet<Callee>,
    types: IndexSet<(Vec<ValType>, Vec<ValType>)>,
    /// Functions to compile, in the order they were first called.
    wanted: IndexSet<HirId>,
    /// Functions with an entry in the table. Entry `i` is at index `i + 1`,
    /// so that no function has the address zero.
    table: IndexSet<HirId>,
    globals: IdHashMap<HirId, u32>,
    strings: HashMap<Vec<u8>, u32>,
    symbol_results: Option<HashMap<&'m str, Repr>>,
}

impl<'m> Linker<'m> {
    fn new(module: &'m HirModule, link: Link<'m>) -> Self {
        Self {
            module,
            link,
            callees: IndexSet::new(),
            types: IndexSet::new(),
            wanted: IndexSet::new(),
            table: IndexSet::new(),
            globals: IdHashMap::default(),
            strings: HashMap::new(),
            symbol_results: None,
        }
    }

    pub(super) fn hosted(&self) -> bool {
        matches!(self.link, Link::Hosted { .. })
    }

    fn function(&self, id: HirId) -> Result<&'m HirFunction> {
        self.module.functions.get(&id).ok_or_else(|| {
            WasmEmitError::Unsupported(format!("a call to {id:?}, which the module does not hold"))
        })
    }

    fn slot(&mut self, callee: Callee) -> u32 {
        self.callees.insert_full(callee).0 as u32
    }

    pub(super) fn type_index(&mut self, params: Vec<ValType>, results: Vec<ValType>) -> u32 {
        self.types.insert_full((params, results)).0 as u32
    }

    /// The function `id` as the target of a call, and how to call it. The
    /// flag says it is one of the program's own.
    pub(super) fn callee(&mut self, id: HirId) -> Result<(u32, Signature, bool)> {
        let func = self.function(id)?;
        let signature = Signature::of(func)?;
        if func.is_external {
            let name = func.link_name.clone().unwrap_or_else(|| name_of(func));
            let slot = self.symbol(&name, signature.params.clone(), signature.result);
            return Ok((slot, signature, false));
        }
        self.wanted.insert(id);
        Ok((self.slot(Callee::Function(id)), signature, true))
    }

    /// The runtime symbol `name` as the target of a call.
    pub(super) fn symbol(&mut self, name: &str, params: Vec<Repr>, result: Option<Repr>) -> u32 {
        let (module, name) = match self.link {
            Link::Standalone { .. } => ("env", name.to_string()),
            Link::Hosted { .. } => {
                let code = signature_code(&params, result);
                match host_bridge_wasm_name(name) {
                    Some(bridge) => {
                        let bridge = bridge.strip_prefix("host.").unwrap_or(&bridge);
                        ("host", format!("{bridge}@{code}"))
                    }
                    None => ("extern", format!("{name}@{code}")),
                }
            }
        };
        self.slot(Callee::Import(WasmImport {
            module,
            name,
            params,
            result,
        }))
    }

    /// A service of the host itself, such as `math_sin`.
    fn host(&mut self, name: &str, params: Vec<Repr>, result: Option<Repr>) -> u32 {
        let name = format!("{name}@{}", signature_code(&params, result));
        self.slot(Callee::Import(WasmImport {
            module: "host",
            name,
            params,
            result,
        }))
    }

    /// The C math function `name`, on `f64`.
    pub(super) fn math(&mut self, name: &str, params: usize) -> u32 {
        let params = vec![Repr::F64; params];
        if self.hosted() {
            self.host(&format!("math_{name}"), params, Some(Repr::F64))
        } else {
            self.symbol(name, params, Some(Repr::F64))
        }
    }

    pub(super) fn malloc(&mut self) -> u32 {
        if self.hosted() {
            self.host("malloc", vec![Repr::Address], Some(Repr::Address))
        } else {
            self.slot(Callee::Malloc)
        }
    }

    pub(super) fn free(&mut self) -> u32 {
        if self.hosted() {
            self.host("free", vec![Repr::Address], None)
        } else {
            self.slot(Callee::Free)
        }
    }

    pub(super) fn realloc(&mut self) -> u32 {
        if self.hosted() {
            self.host("realloc", vec![Repr::Address; 2], Some(Repr::Address))
        } else {
            self.slot(Callee::Realloc)
        }
    }

    /// A standalone module's own form of the string comparison `name`.
    pub(super) fn string_comparison(&mut self, name: &str) -> u32 {
        self.slot(if name == STRING_EQUALS {
            Callee::StringEquals
        } else {
            Callee::StringCompare
        })
    }

    /// Call through the function address on top of `params` 64-bit
    /// arguments, leaving a 64-bit result.
    pub(super) fn call_through(&mut self, out: &mut Code, params: usize) {
        if self.hosted() {
            let mut all = vec![repr::I64; params];
            all.push(Repr::Address);
            let slot = self.host("indirect_call", all, Some(repr::I64));
            out.push(WasmInst::Call(slot));
        } else {
            let type_index = self.type_index(vec![ValType::I64; params], vec![ValType::I64]);
            out.push(WasmInst::CallIndirect {
                type_index,
                table_index: 0,
            });
        }
    }

    /// The result a symbol has at the calls that use one: an import has one
    /// type, whether or not a call wants its result.
    pub(super) fn symbol_result(&mut self, name: &str) -> Option<Repr> {
        if self.hosted() {
            return None;
        }
        let module = self.module;
        let results = self.symbol_results.get_or_insert_with(|| {
            let mut results = HashMap::new();
            for func in module.functions.values() {
                for inst in func.blocks.values().flat_map(|b| &b.instructions) {
                    if let HirInstruction::Call {
                        callee: HirCallable::Symbol(name),
                        result: Some(result),
                        ..
                    } = inst
                        && let Some(value) = func.values.get(result)
                        && value.ty != HirType::Void
                        && let Ok(repr) = Repr::of(&value.ty)
                    {
                        results.entry(name.as_str()).or_insert(repr);
                    }
                }
            }
            results
        });
        results.get(name).copied()
    }

    /// What a pointer to the function `id` holds.
    pub(super) fn function_address(&mut self, id: HirId) -> Result<u32> {
        let func = self.function(id)?;
        if self.hosted() {
            // The interpreter's handle for a function is its id.
            return Ok(id.as_u32());
        }
        if !func.is_external {
            self.wanted.insert(id);
        }
        Ok(self.table.insert_full(id).0 as u32 + 1)
    }

    pub(super) fn string_address(&mut self, text: &str) -> Result<u32> {
        match &mut self.link {
            Link::Hosted { host } => host.string(text.as_bytes()).ok_or_else(|| {
                WasmEmitError::Unsupported("a string constant the host has no address for".into())
            }),
            Link::Standalone { data, .. } => {
                let strings = &mut self.strings;
                if let Some(address) = strings.get(text.as_bytes()) {
                    return Ok(*address);
                }
                let address = data.place(&zrtl::string::encode_constant(text.as_bytes()), 16);
                strings.insert(text.as_bytes().to_vec(), address);
                Ok(address)
            }
        }
    }

    /// Bytes nothing writes to, where this module can hold them.
    pub(super) fn constant_address(&mut self, bytes: &[u8], align: usize) -> Option<u32> {
        match &mut self.link {
            Link::Standalone { data, .. } => Some(data.place(bytes, align)),
            Link::Hosted { .. } => None,
        }
    }

    pub(super) fn global_address(&mut self, id: HirId) -> Result<u32> {
        if let Some(address) = self.globals.get(&id) {
            return Ok(*address);
        }
        if let Link::Hosted { host } = &mut self.link {
            let address = host.global(id).ok_or_else(|| {
                WasmEmitError::Unsupported(format!(
                    "the global {id:?}, which the host has not placed"
                ))
            })?;
            self.globals.insert(id, address);
            return Ok(address);
        }
        let global = self.module.globals.get(&id).ok_or_else(|| {
            WasmEmitError::Unsupported(format!("the global {id:?}, which the module does not hold"))
        })?;
        let address = match &global.initializer {
            Some(HirConstant::String(text)) => {
                self.string_address(&text.resolve_global().unwrap_or_default())?
            }
            Some(HirConstant::VTable(vtable)) => self.vtable_address(vtable)?,
            initializer => {
                let align = crate::value_layout::align_of_hir_ty(&global.ty).max(8);
                let mut bytes = vec![0u8; size_of_hir_ty(&global.ty).max(8)];
                if let Some(value) = initializer {
                    self.encode(value, &global.ty, &mut bytes)?;
                }
                self.place(&bytes, align)?
            }
        };
        self.globals.insert(id, address);
        Ok(address)
    }

    fn place(&mut self, bytes: &[u8], align: usize) -> Result<u32> {
        self.constant_address(bytes, align)
            .ok_or_else(|| WasmEmitError::Unsupported("a constant the host has not placed".into()))
    }

    pub(super) fn vtable_address(&mut self, vtable: &HirVTable) -> Result<u32> {
        let word = crate::target_pointer_size();
        let mut bytes = Vec::with_capacity(vtable.methods.len() * word);
        for method in &vtable.methods {
            let address = self.function_address(method.function_id)? as u64;
            bytes.extend_from_slice(&address.to_le_bytes()[..word]);
        }
        self.place(&bytes, 8)
    }

    /// Write `constant`, a value of type `ty`, as it is in memory.
    pub(super) fn encode(
        &mut self,
        constant: &HirConstant,
        ty: &HirType,
        out: &mut [u8],
    ) -> Result<()> {
        let size = size_of_hir_ty(ty);
        let bits = match (constant, ty) {
            (HirConstant::Struct(values), HirType::Struct(s)) if values.len() == s.fields.len() => {
                let layout = struct_layout(s);
                for ((value, field), offset) in
                    values.iter().zip(s.fields.iter()).zip(layout.offsets)
                {
                    self.encode(
                        value,
                        field,
                        &mut out[offset..offset + size_of_hir_ty(field)],
                    )?;
                }
                return Ok(());
            }
            (HirConstant::Array(items), HirType::Array(element, count))
                if items.len() as u64 <= *count =>
            {
                let stride = size_of_hir_ty(element);
                for (item, out) in items.iter().zip(out.chunks_exact_mut(stride.max(1))) {
                    self.encode(item, element, out)?;
                }
                return Ok(());
            }
            (HirConstant::String(text), _) => {
                self.string_address(&text.resolve_global().unwrap_or_default())? as u64
            }
            (HirConstant::VTable(vtable), _) => self.vtable_address(vtable)? as u64,
            (HirConstant::F64(v), HirType::F64) => v.to_bits(),
            (HirConstant::F32(v), HirType::F32) => v.to_bits() as u64,
            _ => match int_constant(constant) {
                Some(v) if size <= 8 && !matches!(ty, HirType::F32 | HirType::F64) => v as u64,
                // All zero is zero in every type.
                Some(0) => 0,
                _ => {
                    return Err(WasmEmitError::Unsupported(format!(
                        "the constant {constant:?} of type {ty:?}"
                    )));
                }
            },
        };
        let bytes = bits.to_le_bytes();
        let size = size.min(bytes.len());
        out[..size].copy_from_slice(&bytes[..size]);
        Ok(())
    }

    /// Trap unless `size` bytes are left below the stack pointer.
    pub(super) fn check_stack(&self, out: &mut Code, size: u32) {
        out.push(WasmInst::GlobalGet(STACK_POINTER));
        out.push(if self.hosted() {
            WasmInst::GlobalGet(HOST_STACK_LIMIT)
        } else {
            WasmInst::I32Const(STACK_LIMIT as i32)
        });
        out.extend([
            WasmInst::I32Sub,
            WasmInst::I32Const(size as i32),
            WasmInst::I32LtU,
            WasmInst::If(wasm_encoder::BlockType::Empty),
            WasmInst::Unreachable,
            WasmInst::End,
        ]);
    }

    fn link(mut self, entries: &[HirId]) -> Result<WasmProgram> {
        let mut roots: Vec<HirId> = Vec::new();
        for id in entries {
            if self.function(*id)?.is_external {
                return Err(WasmEmitError::Unsupported(
                    "an entry the module only declares".into(),
                ));
            }
            self.wanted.insert(*id);
            roots.push(*id);
        }
        let initializers: Vec<HirId> = if self.hosted() {
            Vec::new()
        } else {
            self.module.initializers.clone()
        };
        self.wanted.extend(initializers.iter().copied());

        let mut bodies: IdHashMap<HirId, Compiled> = IdHashMap::default();
        let mut refused: IdHashMap<HirId, String> = IdHashMap::default();
        let mut at = 0;
        while let Some(id) = self.wanted.get_index(at).copied() {
            at += 1;
            let func = self.function(id)?;
            match body::compile(&mut self, func) {
                Ok(body) => {
                    bodies.insert(id, body);
                }
                Err(error) if self.hosted() && !roots.contains(&id) => {
                    refused.insert(id, error.to_string());
                }
                Err(error) => return Err(in_function(func, error)),
            }
        }
        // A caller whose callee is neither here nor callable through the
        // host is interpreted too.
        loop {
            let mut broken = None;
            'callers: for id in &self.wanted {
                for callee in bodies.get(id).into_iter().flat_map(|body| &body.calls) {
                    if let Some(why) = refused.get(callee)
                        && !Signature::of(self.function(*callee)?)?.crosses_to_host()
                    {
                        let callee = name_of(self.function(*callee)?);
                        broken = Some((*id, format!("it calls `{callee}`: {why}")));
                        break 'callers;
                    }
                }
            }
            let Some((id, why)) = broken else { break };
            if roots.contains(&id) {
                return Err(in_function(
                    self.function(id)?,
                    WasmEmitError::Unsupported(why),
                ));
            }
            bodies.remove(&id);
            refused.insert(id, why);
        }

        let mut kept: IndexSet<HirId> = roots.iter().copied().collect();
        kept.extend(initializers.iter().copied());
        kept.extend(self.table.iter().copied());
        let mut at = 0;
        while let Some(id) = kept.get_index(at).copied() {
            at += 1;
            if let Some(body) = bodies.get(&id) {
                kept.extend(body.calls.iter().copied());
            }
        }
        let mut defined: Vec<Defined> = Vec::new();
        for id in &kept {
            let Some(body) = bodies.remove(id) else {
                continue;
            };
            let params = body.signature.all_params();
            let type_index = self.type_index(
                params.iter().map(|p| p.val_type()).collect(),
                body.signature.result.iter().map(|r| r.val_type()).collect(),
            );
            defined.push(Defined {
                slot: self.slot(Callee::Function(*id)),
                type_index,
                name: name_of(self.function(*id)?),
                locals: body.locals,
                code: body.code,
            });
        }
        for id in self.table.clone() {
            let entry = self.table_entry(id)?;
            defined.push(entry);
        }
        let start = !initializers.is_empty();
        if start {
            let entry = self.start(&initializers)?;
            defined.push(entry);
        }
        self.write(&roots, defined, refused, start)
    }

    /// The function a pointer to `id` reaches: it takes the 64-bit
    /// arguments of an indirect call to the forms `id` takes.
    fn table_entry(&mut self, id: HirId) -> Result<Defined> {
        let func = self.function(id)?;
        let (callee, signature, _) = self.callee(id)?;
        let params = signature.all_params();
        let mut code = Code::new();
        for (i, param) in params.iter().enumerate() {
            code.push(WasmInst::LocalGet(i as u32));
            repr::from_bits(&mut code, *param).map_err(|e| in_function(func, e))?;
        }
        code.push(WasmInst::Call(callee));
        match signature.result {
            Some(result) => repr::to_bits(&mut code, result).map_err(|e| in_function(func, e))?,
            None => code.push(WasmInst::I64Const(0)),
        }
        Ok(Defined {
            slot: self.slot(Callee::Entry(id)),
            type_index: self.type_index(vec![ValType::I64; params.len()], vec![ValType::I64]),
            name: format!("{} (by address)", name_of(func)),
            locals: Vec::new(),
            code,
        })
    }

    fn start(&mut self, initializers: &[HirId]) -> Result<Defined> {
        let mut code = Code::new();
        for id in initializers {
            let (callee, signature, _) = self.callee(*id)?;
            if !signature.all_params().is_empty() {
                return Err(in_function(
                    self.function(*id)?,
                    WasmEmitError::Unsupported("an initializer with parameters".into()),
                ));
            }
            code.push(WasmInst::Call(callee));
            if signature.result.is_some() {
                code.push(WasmInst::Drop);
            }
        }
        Ok(Defined {
            slot: self.slot(Callee::Start),
            type_index: self.type_index(vec![], vec![]),
            name: "initializers".into(),
            locals: Vec::new(),
            code,
        })
    }

    /// Give every function its index and write the sections.
    fn write(
        mut self,
        roots: &[HirId],
        mut defined: Vec<Defined>,
        refused: IdHashMap<HirId, String>,
        start: bool,
    ) -> Result<WasmProgram> {
        // The imports the code calls, by slot.
        let mut imports: Vec<(u32, WasmImport)> = Vec::new();
        let mut interpreted: Vec<(HirId, String)> = Vec::new();
        let mut called: IdHashSet<u32> = IdHashSet::default();
        for inst in defined.iter().flat_map(|f| &f.code) {
            let WasmInst::Call(slot) = inst else { continue };
            if !called.insert(*slot) {
                continue;
            }
            match &self.callees[*slot as usize] {
                Callee::Import(import) => imports.push((*slot, import.clone())),
                Callee::Function(id) => {
                    if let Some(why) = refused.get(id) {
                        let signature = Signature::of(self.function(*id)?)?;
                        let code = signature_code(&signature.params, signature.result);
                        let import = WasmImport {
                            module: "internal",
                            name: format!("{}@{code}", id.to_hex()),
                            params: signature.params,
                            result: signature.result,
                        };
                        imports.push((*slot, import));
                        interpreted.push((*id, why.clone()));
                    }
                }
                _ => {}
            }
        }

        // A host that is handed or gives addresses allocates with the same
        // heap.
        let heap = match &self.link {
            Link::Standalone { free_lists, .. } => {
                let runtime = [Callee::Malloc, Callee::Free, Callee::Realloc];
                let used = runtime.iter().any(|routine| {
                    let slot = self.callees.get_index_of(routine);
                    slot.is_some_and(|slot| called.contains(&(slot as u32)))
                });
                (used || !imports.is_empty()).then_some(Heap {
                    free_lists: *free_lists,
                    end_global: HEAP_END,
                })
            }
            Link::Hosted { .. } => None,
        };
        let mut runtime: Vec<(u32, &str, Routine)> = Vec::new();
        if let Some(heap) = heap {
            let malloc = self.slot(Callee::Malloc);
            let free = self.slot(Callee::Free);
            let realloc = self.slot(Callee::Realloc);
            runtime.extend([
                (malloc, "malloc", heap.malloc()),
                (free, "free", heap.free()),
                (realloc, "realloc", heap.realloc(malloc, free)),
            ]);
        }
        let equals = self.slot(Callee::StringEquals);
        let compare = self.slot(Callee::StringCompare);
        if called.contains(&equals) {
            runtime.push((equals, "string equals", strings::equals(compare)));
        }
        if called.contains(&equals) || called.contains(&compare) {
            runtime.push((compare, "string compare", strings::compare()));
        }
        for (slot, name, routine) in runtime {
            let Routine {
                params,
                results,
                locals,
                code,
            } = routine;
            defined.push(Defined {
                slot,
                type_index: self.type_index(params, results),
                name: name.into(),
                locals,
                code,
            });
        }

        let mut index: IdHashMap<u32, u32> = IdHashMap::default();
        for (slot, _) in &imports {
            index.insert(*slot, index.len() as u32);
        }
        for f in &defined {
            index.insert(f.slot, index.len() as u32);
        }
        let index_of = |slot: u32| {
            index.get(&slot).copied().ok_or_else(|| {
                WasmEmitError::Validation(format!("a call to slot {slot}, which nothing defines"))
            })
        };
        for f in &mut defined {
            for inst in &mut f.code {
                if let WasmInst::Call(slot) = inst {
                    *slot = index_of(*slot)?;
                }
            }
        }

        let mut import_section = ImportSection::new();
        for (_, import) in &imports {
            let type_index = self.type_index(
                import.params.iter().map(|p| p.val_type()).collect(),
                import.result.iter().map(|r| r.val_type()).collect(),
            );
            import_section.import(
                import.module,
                &import.name,
                EntityType::Function(type_index),
            );
        }
        let memory = |minimum: u32| MemoryType {
            minimum: minimum as u64,
            maximum: None,
            memory64: false,
            shared: false,
            page_size_log2: None,
        };
        let address = |mutable: bool| GlobalType {
            val_type: ValType::I32,
            mutable,
            shared: false,
        };
        if self.hosted() {
            import_section.import("host", "memory", EntityType::Memory(memory(0)));
            import_section.import("host", "stack_pointer", EntityType::Global(address(true)));
            import_section.import("host", "stack_limit", EntityType::Global(address(false)));
        }

        // The table entries, before the table is borrowed below.
        let mut entries = Vec::with_capacity(self.table.len());
        for id in self.table.clone() {
            entries.push(index_of(self.slot(Callee::Entry(id)))?);
        }

        let mut module = Module::new();
        let mut types = TypeSection::new();
        for (params, results) in &self.types {
            types.function(params.iter().copied(), results.iter().copied());
        }
        module.section(&types);
        if !import_section.is_empty() {
            module.section(&import_section);
        }
        let mut functions = FunctionSection::new();
        for f in &defined {
            functions.function(f.type_index);
        }
        module.section(&functions);

        let mut export_section = ExportSection::new();
        let mut exports: Vec<WasmExport> = Vec::new();
        for id in roots {
            let func = self.function(*id)?;
            let signature = Signature::of(func)?;
            let name = if self.hosted() {
                "entry".to_string()
            } else {
                name_of(func)
            };
            let taken = |name: &str| ["memory", "zyntax_alloc", "zyntax_free"].contains(&name);
            if taken(&name) || exports.iter().any(|e| e.name == name) {
                return Err(WasmEmitError::Unsupported(format!(
                    "two exports named `{name}`"
                )));
            }
            let slot = self.slot(Callee::Function(*id));
            export_section.export(&name, ExportKind::Func, index_of(slot)?);
            exports.push(WasmExport {
                id: *id,
                name,
                params: signature.all_params(),
                result: signature.result,
            });
        }

        if let Link::Standalone { data, .. } = &self.link {
            // Always there: a call through a pointer names the table even
            // when no function of the program has an entry in it.
            let size = entries.len() as u64 + 1;
            let mut table = TableSection::new();
            table.table(TableType {
                element_type: RefType::FUNCREF,
                minimum: size,
                maximum: Some(size),
                table64: false,
                shared: false,
            });
            module.section(&table);
            let heap_start = data.end().next_multiple_of(16);
            let mut memories = MemorySection::new();
            memories.memory(memory(heap_start.div_ceil(PAGE)));
            module.section(&memories);
            let mut globals = GlobalSection::new();
            globals.global(address(true), &ConstExpr::i32_const(STACK_SIZE as i32));
            globals.global(address(true), &ConstExpr::i32_const(heap_start as i32));
            module.section(&globals);
            export_section.export("memory", ExportKind::Memory, 0);
            if heap.is_some() {
                for (name, callee) in [
                    ("zyntax_alloc", Callee::Malloc),
                    ("zyntax_free", Callee::Free),
                ] {
                    let slot = self.callees.get_index_of(&callee).unwrap_or_default();
                    export_section.export(name, ExportKind::Func, index_of(slot as u32)?);
                }
            }
        }
        module.section(&export_section);
        if start {
            let slot = self
                .callees
                .get_index_of(&Callee::Start)
                .unwrap_or_default();
            module.section(&StartSection {
                function_index: index_of(slot as u32)?,
            });
        }
        if !entries.is_empty() {
            let mut elements = ElementSection::new();
            elements.active(
                None,
                &ConstExpr::i32_const(1),
                Elements::Functions(&entries),
            );
            module.section(&elements);
        }

        let mut code = CodeSection::new();
        for f in &defined {
            let mut function = Function::new(compact_locals(&f.locals));
            for inst in &f.code {
                function.instruction(inst);
            }
            function.instruction(&WasmInst::End);
            code.function(&function);
        }
        module.section(&code);
        if let Link::Standalone { data, .. } = &self.link {
            let mut section = DataSection::new();
            for (address, bytes) in data.segments() {
                section.active(
                    0,
                    &ConstExpr::i32_const(address as i32),
                    bytes.iter().copied(),
                );
            }
            if !section.is_empty() {
                module.section(&section);
            }
        }

        let mut names = NameMap::new();
        for (i, (_, import)) in imports.iter().enumerate() {
            names.append(i as u32, &import.name);
        }
        for (i, f) in defined.iter().enumerate() {
            names.append((imports.len() + i) as u32, &f.name);
        }
        let mut name_section = NameSection::new();
        name_section.functions(&names);
        module.section(&name_section);

        let module = WasmModule {
            bytes: module.finish(),
        };
        module.validate()?;
        Ok(WasmProgram {
            module,
            exports,
            imports: imports.into_iter().map(|(_, import)| import).collect(),
            interpreted,
        })
    }
}

fn name_of(func: &HirFunction) -> String {
    func.name
        .resolve_global()
        .unwrap_or_else(|| format!("f{}", func.id.to_hex()))
}

fn in_function(func: &HirFunction, error: WasmEmitError) -> WasmEmitError {
    match error {
        WasmEmitError::Unsupported(what) => {
            WasmEmitError::Unsupported(format!("{what} (in `{}`)", name_of(func)))
        }
        other => other,
    }
}

/// The scalar a struct value travels as, if it travels as one.
pub(super) fn carried(ty: &HirType) -> Option<&HirType> {
    match ty {
        HirType::Struct(s) => struct_carried_as_its_field(s),
        _ => None,
    }
}
