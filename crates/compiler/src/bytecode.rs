//! # Zyntax Bytecode Serialization
//!
//! This module provides serialization and deserialization of HIR to/from bytecode.
//!
//! ## Supported Formats
//!
//! - **Postcard (Binary)**: Compact, efficient binary format for production use
//! - **JSON**: Human-readable format for debugging and language interop
//!
//! ## Usage
//!
//! ```rust,ignore
//! use zyntax_compiler::bytecode::{serialize_module, deserialize_module};
//! use zyntax_compiler::hir::HirModule;
//!
//! // Serialize to binary bytecode
//! let bytecode = serialize_module(&module, Format::Postcard)?;
//!
//! // Deserialize from bytecode
//! let module = deserialize_module(&bytecode, Format::Postcard)?;
//! ```

use crate::hir::{HirFunction, HirGlobal, HirId, HirModule};
use std::borrow::Cow;
use std::io::{Read, Write};
use std::sync::OnceLock;
use thiserror::Error;

/// Bytecode serialization errors
#[derive(Error, Debug)]
pub enum BytecodeError {
    #[error("Serialization failed: {0}")]
    SerializationError(String),

    #[error("Deserialization failed: {0}")]
    DeserializationError(String),

    #[error("IO error: {0}")]
    IoError(#[from] std::io::Error),

    #[error("Invalid bytecode format")]
    InvalidFormat,

    #[error("Version mismatch: expected {expected}, got {actual}")]
    VersionMismatch { expected: String, actual: String },

    #[error(
        "bytecode was produced by compiler {actual}; expected {expected}; recompile the original source"
    )]
    CompilerMismatch { expected: String, actual: String },

    #[error("Checksum mismatch")]
    ChecksumMismatch,
}

pub type Result<T> = std::result::Result<T, BytecodeError>;

/// Bytecode serialization format
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Format {
    /// Postcard binary format (compact, fast)
    Postcard,
    /// JSON format (human-readable, for debugging)
    Json,
    /// Bincode format (alternative binary format)
    Bincode,
    /// Postcard, with each function body encoded on its own so a reader
    /// can decode only the bodies it reaches; see [`LazyModule`].
    Split,
}

/// A module whose functions and globals stay encoded until asked for.
///
/// A program links against a library it reaches a little of; decoding
/// all of it up front was most of what loading the library cost. The
/// image holds tables of fixed-width rows, read in place, giving each
/// function and global its id, its name and where its encodings lie: a
/// function has a shell (id, name, signature and attributes, no blocks)
/// and a body, a global one encoding. Reading the image decodes none of
/// them. [`Self::signature`] and [`Self::by_name`] decode one shell,
/// [`Self::function`] one body, [`Self::global`] one global, and every id
/// read is relocated by the same base.
pub struct LazyModule {
    /// The image the extents address: borrowed from an image embedded
    /// in the executable, owned when it was read from anywhere else.
    bytes: Cow<'static, [u8]>,
    /// Where the bytes the extents address start in `bytes`.
    blob_at: usize,
    /// Where each part lies; all empty for a module built in memory.
    image: SplitPayload,
    /// Each function's shell, decoded when first asked for; boxed, so
    /// an empty slot costs a pointer.
    shells: Box<[OnceLock<Option<Box<HirFunction>>>]>,
    /// Each global, decoded when first asked for.
    globals: Box<[OnceLock<Option<Box<HirGlobal>>>]>,
    /// The module without its functions and globals, decoded when first
    /// asked for.
    outline: OnceLock<HirModule>,
    /// The module with every global and a shell for each function,
    /// assembled when first asked for; set from the start for a module
    /// built in memory.
    whole: OnceLock<HirModule>,
    /// The names of a module built in memory, indexed on first use.
    names: OnceLock<Names>,
    /// Whether the module was built in memory rather than read.
    in_memory: bool,
    /// What every id in the image is shifted by on decode.
    base: u32,
    /// The module's functions as machine code for this target, one
    /// variant per way of compiling them, when the image came with it;
    /// see [`crate::portable_code`].
    portable: OnceLock<Vec<crate::portable_code::PortableImage>>,
}

/// A module's functions and globals by name. Of several sharing a name,
/// the last in the module's order is the one a name finds.
#[derive(Default)]
struct Names {
    /// The function a name finds, and whether any of that name has a body.
    functions: std::collections::HashMap<String, (HirId, bool)>,
    globals: std::collections::HashMap<String, HirId>,
    /// The boxed-constant initializers among the functions.
    box_inits: Vec<HirId>,
}

impl std::fmt::Debug for LazyModule {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LazyModule")
            .field("image_len", &self.bytes.len())
            .field("functions", &self.image.functions.rows)
            .field("globals", &self.image.globals.rows)
            .field("in_memory", &self.in_memory)
            .field("base", &self.base)
            .finish()
    }
}

/// Where something sits among the bytes after a [`SplitPayload`].
#[derive(serde::Serialize, serde::Deserialize, Clone, Copy, Debug, Default)]
struct Extent {
    at: u32,
    len: u32,
}

/// Rows of little-endian words among the bytes after a [`SplitPayload`].
#[derive(serde::Serialize, serde::Deserialize, Clone, Copy, Debug, Default)]
struct Table {
    at: u32,
    rows: u32,
}

/// One function of a [`Format::Split`] image.
#[derive(Clone, Copy)]
struct FunctionRow {
    id: u32,
    /// The function's name, UTF-8.
    name: Extent,
    /// The function without blocks, values or locals; an external
    /// function whole.
    shell: Extent,
    /// The whole function; empty for an external one.
    body: Extent,
    /// The ids of the functions the body names directly, so a linker can
    /// follow reachability without decoding the body.
    callees: Table,
    /// The body's instruction count, so a reader can judge the body by
    /// its size without decoding it; 0 for an external function.
    insts: u32,
}

impl FunctionRow {
    const WORDS: usize = 10;

    fn to_words(self) -> [u32; Self::WORDS] {
        [
            self.id,
            self.name.at,
            self.name.len,
            self.shell.at,
            self.shell.len,
            self.body.at,
            self.body.len,
            self.callees.at,
            self.callees.rows,
            self.insts,
        ]
    }

    fn from_words(w: [u32; Self::WORDS]) -> Self {
        let extent = |at, len| Extent { at, len };
        Self {
            id: w[0],
            name: extent(w[1], w[2]),
            shell: extent(w[3], w[4]),
            body: extent(w[5], w[6]),
            callees: Table {
                at: w[7],
                rows: w[8],
            },
            insts: w[9],
        }
    }
}

/// One global of a [`Format::Split`] image.
#[derive(Clone, Copy)]
struct GlobalRow {
    id: u32,
    /// The global's name, UTF-8.
    name: Extent,
    encoding: Extent,
    /// [`GlobalRow::PRIVATE_LITERAL`] or zero.
    flags: u32,
}

impl GlobalRow {
    const WORDS: usize = 6;
    /// The global is a constant string private to the module.
    const PRIVATE_LITERAL: u32 = 1;

    fn to_words(self) -> [u32; Self::WORDS] {
        [
            self.id,
            self.name.at,
            self.name.len,
            self.encoding.at,
            self.encoding.len,
            self.flags,
        ]
    }

    fn from_words(w: [u32; Self::WORDS]) -> Self {
        let extent = |at, len| Extent { at, len };
        Self {
            id: w[0],
            name: extent(w[1], w[2]),
            encoding: extent(w[3], w[4]),
            flags: w[5],
        }
    }
}

fn is_private_literal(global: &HirGlobal) -> bool {
    global.linkage == crate::hir::Linkage::Private
        && global.is_const
        && matches!(global.initializer, Some(crate::hir::HirConstant::String(_)))
}

/// The wire shape of [`Format::Split`]: this, then `blob_len` bytes
/// that its extents and tables address.
#[derive(serde::Serialize, serde::Deserialize, Default)]
struct SplitPayload {
    /// The module with no functions or globals.
    outline: Extent,
    /// [`FunctionRow`]s in the module's order.
    functions: Table,
    /// Function row numbers ordered by id.
    by_id: Table,
    /// Function row numbers ordered by name, ties in module order.
    by_name: Table,
    /// [`GlobalRow`]s in the module's order.
    globals: Table,
    /// Global row numbers ordered by id.
    globals_by_id: Table,
    /// Global row numbers ordered by name, ties in module order.
    globals_by_name: Table,
    /// The boxed-constant initializers among the functions.
    box_inits: Vec<HirId>,
    blob_len: u32,
    /// The largest id anywhere in the module, before relocation.
    max_id: u32,
}

/// The first of `0..len` for which `before` is false; `before` holds for
/// a prefix of them.
fn partition_rows(len: usize, before: impl Fn(usize) -> bool) -> usize {
    let (mut low, mut high) = (0, len);
    while low < high {
        let mid = low + (high - low) / 2;
        if before(mid) {
            low = mid + 1;
        } else {
            high = mid;
        }
    }
    low
}

impl LazyModule {
    /// A module already in memory: nothing to decode later.
    pub fn eager(module: HirModule) -> Self {
        Self {
            bytes: Cow::Borrowed(&[]),
            blob_at: 0,
            image: SplitPayload::default(),
            shells: Box::new([]),
            globals: Box::new([]),
            outline: OnceLock::new(),
            whole: OnceLock::from(module),
            names: OnceLock::new(),
            in_memory: true,
            base: 0,
            portable: OnceLock::new(),
        }
    }

    /// What every id in the image was shifted by when it was decoded.
    pub fn id_base(&self) -> u32 {
        self.base
    }

    /// Give the module its functions' machine code, compiled from this
    /// image for this target. A module takes it once.
    pub fn set_portable_code(&self, variants: Vec<crate::portable_code::PortableImage>) {
        let _ = self.portable.set(variants);
    }

    /// The machine code [`Self::set_portable_code`] gave the module.
    pub fn portable_code(&self) -> &[crate::portable_code::PortableImage] {
        self.portable.get().map_or(&[], Vec::as_slice)
    }

    fn blob(&self, extent: Extent) -> Option<&[u8]> {
        let at = self.blob_at.checked_add(extent.at as usize)?;
        self.bytes.get(at..at.checked_add(extent.len as usize)?)
    }

    fn decode<T: serde::de::DeserializeOwned>(&self, extent: Extent) -> Option<T> {
        let bytes = self.blob(extent)?;
        HirId::relocated_by(self.base, || postcard::from_bytes(bytes).ok())
    }

    /// Row `row` of a table of `N`-word rows.
    fn words<const N: usize>(&self, table: Table, row: usize) -> Option<[u32; N]> {
        if row >= table.rows as usize {
            return None;
        }
        let at = self.blob_at + table.at as usize + row * N * 4;
        let bytes = self.bytes.get(at..at + N * 4)?;
        Some(std::array::from_fn(|i| {
            let mut word = [0; 4];
            word.copy_from_slice(&bytes[i * 4..i * 4 + 4]);
            u32::from_le_bytes(word)
        }))
    }

    /// The row number at position `at` of an ordering.
    fn ordered(&self, order: Table, at: usize) -> Option<usize> {
        self.words::<1>(order, at).map(|[row]| row as usize)
    }

    fn function_row(&self, row: usize) -> Option<FunctionRow> {
        self.words(self.image.functions, row)
            .map(FunctionRow::from_words)
    }

    fn global_row(&self, row: usize) -> Option<GlobalRow> {
        self.words(self.image.globals, row)
            .map(GlobalRow::from_words)
    }

    /// An id as the image holds it, shifted as a decoded one is.
    fn relocated(&self, raw: u32) -> HirId {
        HirId::shifted(raw, self.base)
    }

    /// The row of `order`, row numbers sorted by id, whose id is `id`.
    fn row_of_id(
        &self,
        order: Table,
        id: HirId,
        id_of: impl Fn(usize) -> Option<u32>,
    ) -> Option<usize> {
        let raw = id.as_u32().checked_sub(self.base)?;
        let id_at = |at| self.ordered(order, at).and_then(&id_of);
        let at = partition_rows(order.rows as usize, |at| {
            id_at(at).is_some_and(|other| other < raw)
        });
        (id_at(at) == Some(raw)).then(|| self.ordered(order, at))?
    }

    /// The positions in `order`, row numbers sorted by name, of the rows
    /// named `name`.
    fn rows_named<'a>(
        &'a self,
        order: Table,
        name: &str,
        name_of: impl Fn(usize) -> &'a [u8],
    ) -> std::ops::Range<usize> {
        let name = name.as_bytes();
        let name_at = |at| self.ordered(order, at).map_or(&[][..], &name_of);
        let rows = order.rows as usize;
        let first = partition_rows(rows, |at| name_at(at) < name);
        // Few functions share a name, so the end is next to the start.
        let shared = (first..rows).take_while(|at| name_at(*at) == name);
        first..first + shared.count()
    }

    /// The row of function `id`.
    fn position(&self, id: HirId) -> Option<usize> {
        self.row_of_id(self.image.by_id, id, |row| {
            self.function_row(row).map(|r| r.id)
        })
    }

    /// The row of global `id`.
    fn global_position(&self, id: HirId) -> Option<usize> {
        self.row_of_id(self.image.globals_by_id, id, |row| {
            self.global_row(row).map(|r| r.id)
        })
    }

    fn function_name(&self, row: usize) -> &[u8] {
        self.function_row(row)
            .and_then(|r| self.blob(r.name))
            .unwrap_or_default()
    }

    fn global_name(&self, row: usize) -> &[u8] {
        self.global_row(row)
            .and_then(|r| self.blob(r.name))
            .unwrap_or_default()
    }

    fn functions_named(&self, name: &str) -> std::ops::Range<usize> {
        self.rows_named(self.image.by_name, name, |row| self.function_name(row))
    }

    fn names(&self) -> &Names {
        self.names.get_or_init(|| {
            let mut names = Names::default();
            let module = self.shell();
            for f in module.functions.values() {
                let name = f.name.resolve_global().unwrap_or_default();
                if crate::const_boxes::is_init_function(&name) {
                    names.box_inits.push(f.id);
                }
                let entry = names.functions.entry(name).or_insert((f.id, false));
                entry.0 = f.id;
                entry.1 |= !f.is_external;
            }
            for g in module.globals.values() {
                let name = g.name.resolve_global().unwrap_or_default();
                names.globals.insert(name, g.id);
            }
            names
        })
    }

    /// The id of the function named `name`; the last in the module's
    /// order when several share it. Decodes nothing.
    pub fn function_id(&self, name: &str) -> Option<HirId> {
        if self.in_memory {
            return self.names().functions.get(name).map(|(id, _)| *id);
        }
        let named = self.functions_named(name);
        if named.is_empty() {
            return None;
        }
        let row = self.ordered(self.image.by_name, named.end - 1)?;
        Some(self.relocated(self.function_row(row)?.id))
    }

    /// Whether a function named `name` has a body here.
    pub fn has_body_named(&self, name: &str) -> bool {
        if self.in_memory {
            return self.names().functions.get(name).is_some_and(|f| f.1);
        }
        self.functions_named(name).any(|at| {
            self.ordered(self.image.by_name, at)
                .and_then(|row| self.function_row(row))
                .is_some_and(|row| row.body.len != 0)
        })
    }

    /// The id of the global named `name`; the last in the module's order
    /// when several share it. Decodes nothing.
    pub fn global_id(&self, name: &str) -> Option<HirId> {
        if self.in_memory {
            return self.names().globals.get(name).copied();
        }
        let order = self.image.globals_by_name;
        let named = self.rows_named(order, name, |row| self.global_name(row));
        if named.is_empty() {
            return None;
        }
        let row = self.ordered(order, named.end - 1)?;
        Some(self.relocated(self.global_row(row)?.id))
    }

    fn global_at(&self, row: usize) -> Option<&HirGlobal> {
        self.globals
            .get(row)?
            .get_or_init(|| self.decode(self.global_row(row)?.encoding).map(Box::new))
            .as_deref()
    }

    /// The global `id`, decoded when first asked for.
    pub fn global(&self, id: HirId) -> Option<&HirGlobal> {
        if self.in_memory {
            return self.shell().globals.get(&id);
        }
        self.global_at(self.global_position(id)?)
    }

    /// Every global, in the module's order, each decoded.
    pub fn globals(&self) -> Box<dyn Iterator<Item = (HirId, &HirGlobal)> + '_> {
        if self.in_memory {
            return Box::new(self.shell().globals.iter().map(|(id, g)| (*id, g)));
        }
        Box::new(
            (0..self.globals.len()).filter_map(move |row| self.global_at(row).map(|g| (g.id, g))),
        )
    }

    /// Call `each` with every global's id, in the module's order, and
    /// whether it is a constant string private to the module. Decodes no
    /// global of a module that was read.
    pub fn for_each_global(&self, mut each: impl FnMut(HirId, bool)) {
        if self.in_memory {
            for (id, global) in &self.shell().globals {
                each(*id, is_private_literal(global));
            }
            return;
        }
        for row in 0..self.globals.len() {
            if let Some(row) = self.global_row(row) {
                let literal = row.flags & GlobalRow::PRIVATE_LITERAL != 0;
                each(self.relocated(row.id), literal);
            }
        }
    }

    /// How many globals the module holds.
    pub fn global_count(&self) -> usize {
        if self.in_memory {
            return self.shell().globals.len();
        }
        self.globals.len()
    }

    /// The functions entered from outside any body: the module's
    /// initializers, then the boxed-constant initializers, which a linker
    /// adopts with the first function a program reaches since their boxes
    /// are what the bodies load.
    pub fn host_entered(&self) -> impl Iterator<Item = HirId> + '_ {
        let box_inits = if self.in_memory {
            &self.names().box_inits
        } else {
            &self.image.box_inits
        };
        self.outline().initializers.iter().chain(box_inits).copied()
    }

    fn shell_at(&self, row: usize) -> Option<&HirFunction> {
        self.shells
            .get(row)?
            .get_or_init(|| self.decode(self.function_row(row)?.shell).map(Box::new))
            .as_deref()
    }

    fn function_at(&self, row: usize) -> Option<HirFunction> {
        #[cfg(feature = "allocation-audit")]
        let _allocations =
            crate::allocation_audit::Scope::enter(crate::allocation_audit::Phase::Decode);
        let body = self.function_row(row)?.body;
        if body.len != 0 {
            self.decode(body)
        } else {
            self.shell_at(row).cloned()
        }
    }

    /// The module's parts other than its functions and globals: types,
    /// effects, initializers and the rest. A module built in memory
    /// answers with itself, so its functions and globals are read through
    /// the other methods.
    pub fn outline(&self) -> &HirModule {
        if let Some(whole) = self.in_memory.then(|| self.whole.get()).flatten() {
            return whole;
        }
        self.outline.get_or_init(|| {
            self.decode(self.image.outline)
                .expect("a split module image decodes: its checksum or its build vouched for it")
        })
    }

    /// The module with a shell for each function: globals, types,
    /// externs, and for each function with a body its id, name,
    /// signature and attributes and no blocks. Decodes every global and
    /// shell; [`Self::global`], [`Self::signature`] and [`Self::by_name`]
    /// decode one.
    pub fn shell(&self) -> &HirModule {
        self.whole.get_or_init(|| {
            let mut module = self.outline().clone();
            for (id, global) in self.globals() {
                module.globals.insert(id, global.clone());
            }
            for row in 0..self.shells.len() {
                let shell = self.shell_at(row).expect(
                    "a split module image decodes: its checksum or its build vouched for it",
                );
                module.functions.insert(shell.id, shell.clone());
            }
            module
        })
    }

    /// Call `each` with every function's name and id, in the module's
    /// order, and whether the function has a body here. Decodes no
    /// function of a module that was read.
    pub fn for_each_function(&self, mut each: impl FnMut(&str, HirId, bool)) {
        if self.in_memory {
            for function in self.shell().functions.values() {
                let name = function.name.resolve_global().unwrap_or_default();
                each(&name, function.id, !function.is_external);
            }
            return;
        }
        for row in 0..self.shells.len() {
            if let Some(function) = self.function_row(row) {
                let name = std::str::from_utf8(self.function_name(row)).unwrap_or_default();
                each(name, self.relocated(function.id), function.body.len != 0);
            }
        }
    }

    /// How many functions the module holds.
    pub fn function_count(&self) -> usize {
        if self.in_memory {
            return self.shell().functions.len();
        }
        self.shells.len()
    }

    /// Whether `id` names a function of this module.
    pub fn has_function(&self, id: HirId) -> bool {
        if self.in_memory {
            return self.shell().functions.contains_key(&id);
        }
        self.position(id).is_some()
    }

    /// Function `id` without its body: signature and attributes. For a
    /// module built in memory, the function itself.
    pub fn signature(&self, id: HirId) -> Option<&HirFunction> {
        if self.in_memory {
            return self.shell().functions.get(&id);
        }
        self.shell_at(self.position(id)?)
    }

    /// The function named `name`, as [`Self::signature`] gives it; the
    /// first in module order when several share it.
    pub fn by_name(&self, name: &str) -> Option<&HirFunction> {
        if self.in_memory {
            return self
                .shell()
                .functions
                .values()
                .find(|f| f.name.as_str() == Some(name));
        }
        let named = self.functions_named(name);
        if named.is_empty() {
            return None;
        }
        self.shell_at(self.ordered(self.image.by_name, named.start)?)
    }

    /// The function `id`, its body decoded.
    pub fn function(&self, id: HirId) -> Option<HirFunction> {
        if self.in_memory {
            return self.shell().functions.get(&id).cloned();
        }
        self.function_at(self.position(id)?)
    }

    /// Read a body in place when it is already in memory, or decode it
    /// for the duration of `read` when it came from a split image.
    pub fn with_function<R>(&self, id: HirId, read: impl FnOnce(&HirFunction) -> R) -> Option<R> {
        if self.in_memory {
            return self.shell().functions.get(&id).map(read);
        }
        self.function_at(self.position(id)?).map(|f| read(&f))
    }

    /// Functions `id` names directly, without decoding its body when
    /// this module came from a split image.
    pub fn direct_callees(&self, id: HirId) -> Option<Vec<HirId>> {
        if self.in_memory {
            return self.shell().functions.get(&id).map(function_callees);
        }
        let callees = self.function_row(self.position(id)?)?.callees;
        Some(
            (0..callees.rows as usize)
                .filter_map(|at| self.words::<1>(callees, at))
                .map(|[raw]| self.relocated(raw))
                .collect(),
        )
    }

    /// How many instructions `id`'s body holds, without decoding it when
    /// this module came from a split image; 0 for an external function.
    pub fn body_insts(&self, id: HirId) -> Option<usize> {
        if self.in_memory {
            return self.shell().functions.get(&id).map(function_insts);
        }
        Some(self.function_row(self.position(id)?)?.insts as usize)
    }

    /// Every function, decoded, in the module's order.
    pub fn functions(&self) -> Box<dyn Iterator<Item = (HirId, HirFunction)> + '_> {
        if self.in_memory {
            return Box::new(
                self.shell()
                    .functions
                    .iter()
                    .map(|(id, f)| (*id, f.clone())),
            );
        }
        Box::new(
            (0..self.shells.len()).filter_map(move |row| self.function_at(row).map(|f| (f.id, f))),
        )
    }

    /// The whole module, every body decoded.
    pub fn into_module(mut self) -> HirModule {
        if self.in_memory {
            return self
                .whole
                .take()
                .expect("a module built in memory is whole from the start");
        }
        let mut module = self.outline().clone();
        for (id, global) in self.globals() {
            module.globals.insert(id, global.clone());
        }
        for row in 0..self.shells.len() {
            if let Some(function) = self.function_at(row) {
                module.functions.insert(function.id, function);
            }
        }
        module
    }
}

/// The instructions in `function`'s blocks, as the inliner counts them.
fn function_insts(function: &HirFunction) -> usize {
    function.blocks.values().map(|b| b.instructions.len()).sum()
}

fn function_callees(function: &HirFunction) -> Vec<HirId> {
    use crate::hir::{HirCallable, HirInstruction, HirTerminator};

    let mut callees = Vec::new();
    for block in function.blocks.values() {
        for instruction in &block.instructions {
            match instruction {
                HirInstruction::Call {
                    callee: HirCallable::Function(id) | HirCallable::FuncRef(id),
                    ..
                } => callees.push(*id),
                HirInstruction::CreateClosure { function, .. } => callees.push(*function),
                _ => {}
            }
        }
        if let HirTerminator::Invoke {
            callee: HirCallable::Function(id) | HirCallable::FuncRef(id),
            ..
        } = &block.terminator
        {
            callees.push(*id);
        }
    }
    callees.sort_unstable_by_key(|id| id.as_u32());
    callees.dedup();
    callees
}

/// The bytes a [`SplitPayload`] addresses, as they are written.
#[derive(Default)]
struct Blob(Vec<u8>);

impl Blob {
    fn offset(&self) -> Result<u32> {
        u32::try_from(self.0.len()).map_err(|e| BytecodeError::SerializationError(e.to_string()))
    }

    fn put(&mut self, bytes: &[u8]) -> Result<Extent> {
        let at = self.offset()?;
        self.0.extend_from_slice(bytes);
        self.offset()?;
        Ok(Extent {
            at,
            len: bytes.len() as u32,
        })
    }

    fn table<const N: usize>(&mut self, rows: impl IntoIterator<Item = [u32; N]>) -> Result<Table> {
        let at = self.offset()?;
        let mut count = 0;
        for row in rows {
            for word in row {
                self.0.extend_from_slice(&word.to_le_bytes());
            }
            count += 1;
        }
        self.offset()?;
        Ok(Table { at, rows: count })
    }

    /// The row numbers `0..keys.len()` ordered by their keys, ties as
    /// they were.
    fn order<K: Ord>(&mut self, keys: &[K]) -> Result<Table> {
        let mut rows: Vec<u32> = (0..keys.len() as u32).collect();
        rows.sort_by(|&a, &b| keys[a as usize].cmp(&keys[b as usize]));
        self.table(rows.into_iter().map(|row| [row]))
    }
}

/// Serialize a module as [`Format::Split`].
pub fn serialize_module_split(module: &HirModule) -> Result<Vec<u8>> {
    let mut blob = Blob::default();
    let mut outline = module.without_functions();
    outline.globals = Default::default();
    let outline = blob.put(&to_postcard(&outline)?)?;

    // Names, then shells, then bodies: a reader that looks names up or
    // reads signatures touches only the front of the image.
    let names: Vec<String> = module
        .functions
        .values()
        .map(|f| f.name.resolve_global().unwrap_or_default())
        .collect();
    let mut name_extents = Vec::with_capacity(names.len());
    for name in &names {
        name_extents.push(blob.put(name.as_bytes())?);
    }
    let global_names: Vec<String> = module
        .globals
        .values()
        .map(|g| g.name.resolve_global().unwrap_or_default())
        .collect();
    let mut global_name_extents = Vec::with_capacity(global_names.len());
    for name in &global_names {
        global_name_extents.push(blob.put(name.as_bytes())?);
    }
    let mut shells = Vec::with_capacity(names.len());
    for function in module.functions.values() {
        shells.push(if function.is_external {
            blob.put(&to_postcard(function)?)?
        } else {
            let mut shell = function.shell();
            shell.attributes.shell_refs = crate::hir::ShellRefs::of(function);
            blob.put(&to_postcard(&shell)?)?
        });
    }
    let mut global_rows = Vec::with_capacity(global_names.len());
    for ((id, global), name) in module.globals.iter().zip(global_name_extents) {
        global_rows.push(GlobalRow {
            id: id.as_u32(),
            name,
            encoding: blob.put(&to_postcard(global)?)?,
            flags: if is_private_literal(global) {
                GlobalRow::PRIVATE_LITERAL
            } else {
                0
            },
        });
    }
    let mut bodies = Vec::with_capacity(names.len());
    for function in module.functions.values() {
        bodies.push(if function.is_external {
            Extent::default()
        } else {
            blob.put(&to_postcard(function)?)?
        });
    }
    // The tables follow the encodings, together, so that a reader walking
    // them touches few pages.
    let mut rows = Vec::with_capacity(names.len());
    for (((id, function), name), (shell, body)) in module
        .functions
        .iter()
        .zip(name_extents)
        .zip(shells.into_iter().zip(bodies))
    {
        let callees = blob.table(
            function_callees(function)
                .into_iter()
                .map(|callee| [callee.as_u32()]),
        )?;
        rows.push(FunctionRow {
            id: id.as_u32(),
            name,
            shell,
            body,
            callees,
            insts: function_insts(function) as u32,
        });
    }

    let ids: Vec<u32> = rows.iter().map(|row| row.id).collect();
    let global_ids: Vec<u32> = global_rows.iter().map(|row| row.id).collect();
    let box_inits = module
        .functions
        .iter()
        .zip(&names)
        .filter(|(_, name)| crate::const_boxes::is_init_function(name))
        .map(|((id, _), _)| *id)
        .collect();
    let functions = blob.table(rows.into_iter().map(FunctionRow::to_words))?;
    let by_id = blob.order(&ids)?;
    let by_name = blob.order(&names)?;
    let globals = blob.table(global_rows.into_iter().map(GlobalRow::to_words))?;
    let globals_by_id = blob.order(&global_ids)?;
    let globals_by_name = blob.order(&global_names)?;

    let payload = SplitPayload {
        outline,
        functions,
        by_id,
        by_name,
        globals,
        globals_by_id,
        globals_by_name,
        box_inits,
        blob_len: blob.offset()?,
        max_id: max_hir_id(module),
    };
    let mut bytes = to_postcard(&payload)?;
    bytes.extend_from_slice(&blob.0);
    Ok(with_header(module, Format::Split, bytes))
}

fn to_postcard<T: serde::Serialize + ?Sized>(value: &T) -> Result<Vec<u8>> {
    postcard::to_allocvec(value).map_err(|e| BytecodeError::SerializationError(e.to_string()))
}

/// Read a [`Format::Split`] image without decoding its functions,
/// checking the image against its checksum first. Any other format is
/// decoded whole and wrapped.
pub fn deserialize_module_lazy(bytes: impl Into<Cow<'static, [u8]>>) -> Result<LazyModule> {
    lazy_module(bytes.into(), true, HirId::next_unminted())
}

/// [`deserialize_module_lazy`] without the checksum, for an image this
/// build embedded in its own executable. An image from anywhere else
/// goes through the checked read.
pub fn deserialize_module_lazy_trusted(bytes: &'static [u8]) -> Result<LazyModule> {
    lazy_module(Cow::Borrowed(bytes), false, HirId::next_unminted())
}

/// A [`Format::Split`] image read with every id shifted by `base` rather
/// than above those minted so far: for an image another module already
/// names the contents of by their shifted ids. The caller vouches that
/// nothing else was given those ids. `checked` is whether the image is
/// checked against its checksum.
pub fn deserialize_module_lazy_at(
    bytes: impl Into<Cow<'static, [u8]>>,
    base: u32,
    checked: bool,
) -> Result<LazyModule> {
    let bytes = bytes.into();
    let (header, _) = header_and_payload(&bytes)?;
    if Format::from_u8(header.format)? != Format::Split {
        return Err(BytecodeError::InvalidFormat);
    }
    lazy_module(bytes, checked, base)
}

/// `module` as a [`Format::Split`] image held in memory, its ids as they
/// are: each body decodes to the function it was, for a module whose
/// code is installed and whose HIR is rarely read again.
pub fn encode_module_in_place(module: &HirModule) -> Result<LazyModule> {
    lazy_module(Cow::Owned(serialize_module_split(module)?), false, 0)
}

/// `base` is what every id is shifted by: the next unminted one for an
/// image from elsewhere, 0 for the ids the image was made with.
fn lazy_module(bytes: Cow<'static, [u8]>, checked: bool, base: u32) -> Result<LazyModule> {
    let (header, payload) = if checked {
        checked_payload(&bytes)?
    } else {
        header_and_payload(&bytes)?
    };
    if Format::from_u8(header.format)? != Format::Split {
        return deserialize_module(&bytes).map(LazyModule::eager);
    }
    let (image, blob): (SplitPayload, &[u8]) = HirId::relocated_by(base, || {
        postcard::take_from_bytes(payload)
            .map_err(|e| BytecodeError::DeserializationError(e.to_string()))
    })?;
    let fits = |table: Table, words: usize| {
        u64::from(table.at) + u64::from(table.rows) * words as u64 * 4 <= blob.len() as u64
    };
    let ordering = |order: Table, of: Table| order.rows == of.rows && fits(order, 1);
    let functions = image.functions;
    let globals = image.globals;
    if blob.len() != image.blob_len as usize
        || !fits(functions, FunctionRow::WORDS)
        || !ordering(image.by_id, functions)
        || !ordering(image.by_name, functions)
        || !fits(globals, GlobalRow::WORDS)
        || !ordering(image.globals_by_id, globals)
        || !ordering(image.globals_by_name, globals)
    {
        return Err(BytecodeError::InvalidFormat);
    }
    let blob_at = bytes.len() - blob.len();
    HirId::ensure_counter_above(base.saturating_add(image.max_id));
    Ok(LazyModule {
        bytes,
        blob_at,
        shells: (0..functions.rows).map(|_| OnceLock::new()).collect(),
        globals: (0..globals.rows).map(|_| OnceLock::new()).collect(),
        image,
        outline: OnceLock::new(),
        whole: OnceLock::new(),
        names: OnceLock::new(),
        in_memory: false,
        base,
        portable: OnceLock::new(),
    })
}

/// Bytecode file header
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct BytecodeHeader {
    /// Magic number 0x5A424300, written little-endian: the file starts
    /// with the bytes 00 43 42 5A ("\0CBZ").
    pub magic: u32,
    /// Major version
    pub major_version: u16,
    /// Minor version
    pub minor_version: u16,
    /// Format used for payload
    pub format: u8,
    /// Flags bitfield
    pub flags: u32,
    /// Module UUID
    pub module_id: uuid::Uuid,
    /// Payload size in bytes
    pub payload_size: u64,
    /// CRC32 checksum of payload
    pub checksum: u32,
    /// Source identity of the compiler and serialized type dependencies.
    pub build_id: [u8; 32],
}

/// Fixed wire-header size, including the compiler fingerprint.
pub const HEADER_SIZE: usize = 76;

impl BytecodeHeader {
    const MAGIC: u32 = 0x5A424300; // on disk, little-endian: 00 43 42 5A ("\0CBZ")
    // Moves with any change to a payload's layout, so a payload in an
    // older layout is refused with VersionMismatch and a cache loader
    // recompiles rather than misreading it.
    const CURRENT_MAJOR: u16 = 13;
    const CURRENT_MINOR: u16 = 0;

    /// Create a new header for the given module and format
    pub fn new(module: &HirModule, format: Format) -> Self {
        // The on-disk header reserves a 16-byte slot historically named
        // `module_id` (UUID). HirId is now u32; we zero-extend it into
        // those 16 bytes so the wire format stays fixed-width.
        let mut id_bytes = [0u8; 16];
        id_bytes[..4].copy_from_slice(&module.id.as_u32().to_le_bytes());
        Self {
            magic: Self::MAGIC,
            major_version: Self::CURRENT_MAJOR,
            minor_version: Self::CURRENT_MINOR,
            format: format.to_u8(),
            flags: 0,
            module_id: uuid::Uuid::from_bytes(id_bytes),
            payload_size: 0, // Will be filled in during serialization
            checksum: 0,     // Will be calculated during serialization
            build_id: crate::BUILD_ID_BYTES,
        }
    }

    /// Validate the header
    pub fn validate(&self) -> Result<()> {
        if self.magic != Self::MAGIC {
            return Err(BytecodeError::InvalidFormat);
        }

        Self::validate_version(self.major_version, self.minor_version)?;
        if self.build_id != crate::BUILD_ID_BYTES {
            return Err(BytecodeError::CompilerMismatch {
                expected: crate::BUILD_ID.to_owned(),
                actual: self
                    .build_id
                    .iter()
                    .map(|byte| format!("{byte:02x}"))
                    .collect(),
            });
        }
        Ok(())
    }

    fn validate_version(major: u16, minor: u16) -> Result<()> {
        if major != Self::CURRENT_MAJOR {
            return Err(BytecodeError::VersionMismatch {
                expected: format!("{}.x", Self::CURRENT_MAJOR),
                actual: format!("{major}.{minor}"),
            });
        }

        Ok(())
    }
}

impl Format {
    fn to_u8(self) -> u8 {
        match self {
            Format::Postcard => 0,
            Format::Json => 1,
            Format::Bincode => 2,
            Format::Split => 3,
        }
    }

    fn from_u8(value: u8) -> Result<Self> {
        match value {
            0 => Ok(Format::Postcard),
            1 => Ok(Format::Json),
            2 => Ok(Format::Bincode),
            3 => Ok(Format::Split),
            _ => Err(BytecodeError::InvalidFormat),
        }
    }
}

// (The old AsUuid helper trait is gone; HirId is now u32 and we encode
// it directly into the fixed-width header slot in `BytecodeHeader::new`.)

/// Serialize the fixed wire header (matches deserialize_raw_header).
fn serialize_raw_header(header: &BytecodeHeader) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(HEADER_SIZE);

    // magic (u32 little-endian)
    bytes.extend_from_slice(&header.magic.to_le_bytes());
    // major_version (u16 little-endian)
    bytes.extend_from_slice(&header.major_version.to_le_bytes());
    // minor_version (u16 little-endian)
    bytes.extend_from_slice(&header.minor_version.to_le_bytes());
    // format (u8)
    bytes.push(header.format);
    // padding (3 bytes)
    bytes.extend_from_slice(&[0u8; 3]);
    // flags (u32 little-endian)
    bytes.extend_from_slice(&header.flags.to_le_bytes());
    // module_id (16 bytes UUID)
    bytes.extend_from_slice(header.module_id.as_bytes());
    // payload_size (u64 little-endian)
    bytes.extend_from_slice(&header.payload_size.to_le_bytes());
    // checksum (u32 little-endian)
    bytes.extend_from_slice(&header.checksum.to_le_bytes());
    bytes.extend_from_slice(&header.build_id);

    debug_assert_eq!(bytes.len(), HEADER_SIZE);
    bytes
}

/// Serialize a HIR module to bytecode
pub fn serialize_module(module: &HirModule, format: Format) -> Result<Vec<u8>> {
    // Serialize the module payload
    let payload = match format {
        Format::Postcard => postcard::to_allocvec(module)
            .map_err(|e| BytecodeError::SerializationError(e.to_string()))?,
        Format::Json => serde_json::to_vec_pretty(module)
            .map_err(|e| BytecodeError::SerializationError(e.to_string()))?,
        Format::Bincode => bincode::serialize(module)
            .map_err(|e| BytecodeError::SerializationError(e.to_string()))?,
        Format::Split => return serialize_module_split(module),
    };
    Ok(with_header(module, format, payload))
}

/// The header for `payload`, then the payload.
fn with_header(module: &HirModule, format: Format, payload: Vec<u8>) -> Vec<u8> {
    let checksum = crc32fast::hash(&payload);
    let mut header = BytecodeHeader::new(module, format);
    header.payload_size = payload.len() as u64;
    header.checksum = checksum;
    let header_bytes = serialize_raw_header(&header);
    let mut result = Vec::with_capacity(header_bytes.len() + payload.len());
    result.extend_from_slice(&header_bytes);
    result.extend_from_slice(&payload);
    result
}

/// The header and the payload it covers, once the header has been
/// validated and the payload's checksum has been verified.
fn checked_payload(bytes: &[u8]) -> Result<(BytecodeHeader, &[u8])> {
    let (header, payload) = header_and_payload(bytes)?;
    if crc32fast::hash(payload) != header.checksum {
        return Err(BytecodeError::ChecksumMismatch);
    }
    Ok((header, payload))
}

/// The header and the payload it covers, once the header has been
/// validated; the payload is not checked against its checksum.
fn header_and_payload(bytes: &[u8]) -> Result<(BytecodeHeader, &[u8])> {
    let (header, header_size) = deserialize_raw_header(bytes)?;
    header.validate()?;
    Ok((header, &bytes[header_size..]))
}

/// Serialize a HIR module to a writer
pub fn serialize_module_to_writer<W: Write>(
    module: &HirModule,
    format: Format,
    writer: &mut W,
) -> Result<()> {
    let bytes = serialize_module(module, format)?;
    writer.write_all(&bytes)?;
    Ok(())
}

/// Serialize a HIR module to a file
pub fn serialize_module_to_file(
    module: &HirModule,
    format: Format,
    path: &std::path::Path,
) -> Result<()> {
    let mut file = std::fs::File::create(path)?;
    serialize_module_to_writer(module, format, &mut file)
}

/// Deserialize the fixed wire header, rejecting old layouts before reading further.
fn deserialize_raw_header(bytes: &[u8]) -> Result<(BytecodeHeader, usize)> {
    if bytes.len() < 8 {
        return Err(BytecodeError::InvalidFormat);
    }

    let mut cursor = std::io::Cursor::new(bytes);
    use std::io::Read;

    // Read magic (u32 little-endian)
    let mut buf4 = [0u8; 4];
    cursor.read_exact(&mut buf4)?;
    let magic = u32::from_le_bytes(buf4);

    // Early validation: if magic doesn't match, this isn't raw format
    if magic != BytecodeHeader::MAGIC {
        return Err(BytecodeError::InvalidFormat);
    }

    // Read major_version (u16 little-endian)
    let mut buf2 = [0u8; 2];
    cursor.read_exact(&mut buf2)?;
    let major_version = u16::from_le_bytes(buf2);

    // Read minor_version (u16 little-endian)
    cursor.read_exact(&mut buf2)?;
    let minor_version = u16::from_le_bytes(buf2);
    BytecodeHeader::validate_version(major_version, minor_version)?;
    if bytes.len() < HEADER_SIZE {
        return Err(BytecodeError::InvalidFormat);
    }

    // Read format (u8)
    let mut buf1 = [0u8; 1];
    cursor.read_exact(&mut buf1)?;
    let format = buf1[0];

    // Skip padding (3 bytes)
    let mut padding = [0u8; 3];
    cursor.read_exact(&mut padding)?;

    // Read flags (u32 little-endian)
    cursor.read_exact(&mut buf4)?;
    let flags = u32::from_le_bytes(buf4);

    // Read module_id (16 bytes UUID)
    let mut uuid_bytes = [0u8; 16];
    cursor.read_exact(&mut uuid_bytes)?;
    let module_id = uuid::Uuid::from_bytes(uuid_bytes);

    // Read payload_size (u64 little-endian)
    let mut buf8 = [0u8; 8];
    cursor.read_exact(&mut buf8)?;
    let payload_size = u64::from_le_bytes(buf8);

    // Read checksum (u32 little-endian)
    cursor.read_exact(&mut buf4)?;
    let checksum = u32::from_le_bytes(buf4);
    let mut build_id = [0; 32];
    cursor.read_exact(&mut build_id)?;

    let header = BytecodeHeader {
        magic,
        major_version,
        minor_version,
        format,
        flags,
        module_id,
        payload_size,
        checksum,
        build_id,
    };

    Ok((header, HEADER_SIZE))
}

/// Deserialize a HIR module from bytecode
pub fn deserialize_module(bytes: &[u8]) -> Result<HirModule> {
    let (header, payload) = checked_payload(bytes)?;
    let format = Format::from_u8(header.format)?;
    if format == Format::Split {
        return lazy_module(Cow::Owned(bytes.to_vec()), false, HirId::next_unminted())
            .map(LazyModule::into_module);
    }

    // Deserialize payload. The module's ids were minted by whichever
    // process wrote it and may already be in use here, so every id read
    // is shifted above the next unminted one; the counter is then moved
    // past the highest id the module holds, so later `HirId::new()`
    // calls cannot land on one of them either.
    let module: HirModule =
        crate::hir::HirId::relocated_by(crate::hir::HirId::next_unminted(), || match format {
            Format::Postcard => postcard::from_bytes(payload)
                .map_err(|e| BytecodeError::DeserializationError(e.to_string())),
            Format::Json => serde_json::from_slice(payload)
                .map_err(|e| BytecodeError::DeserializationError(e.to_string())),
            Format::Bincode => bincode::deserialize(payload)
                .map_err(|e| BytecodeError::DeserializationError(e.to_string())),
            Format::Split => unreachable!("handled above"),
        })?;
    advance_hir_id_counter(&module);

    Ok(module)
}

/// Bump the global `HirId` counter above every id defined in `module`.
/// See [`HirId::ensure_counter_above`].
fn advance_hir_id_counter(module: &HirModule) {
    crate::hir::HirId::ensure_counter_above(max_hir_id(module));
}

/// The largest id anywhere in `module`.
fn max_hir_id(module: &HirModule) -> u32 {
    let mut max_id = module.id.as_u32();
    for func in module.functions.values() {
        max_id = max_id.max(func.id.as_u32());
        for id in func.values.keys() {
            max_id = max_id.max(id.as_u32());
        }
        for id in func.blocks.keys() {
            max_id = max_id.max(id.as_u32());
        }
        for id in func.locals.keys() {
            max_id = max_id.max(id.as_u32());
        }
        for param in &func.signature.params {
            max_id = max_id.max(param.id.as_u32());
        }
    }
    for id in module.globals.keys() {
        max_id = max_id.max(id.as_u32());
    }
    for id in module.effects.keys() {
        max_id = max_id.max(id.as_u32());
    }
    for id in module.handlers.keys() {
        max_id = max_id.max(id.as_u32());
    }
    max_id
}

/// Deserialize a HIR module from a reader
pub fn deserialize_module_from_reader<R: Read>(reader: &mut R) -> Result<HirModule> {
    let mut bytes = Vec::new();
    reader.read_to_end(&mut bytes)?;
    deserialize_module(&bytes)
}

/// Deserialize a HIR module from a file
pub fn deserialize_module_from_file(path: &std::path::Path) -> Result<HirModule> {
    let mut file = std::fs::File::open(path)?;
    deserialize_module_from_reader(&mut file)
}

/// Get bytecode statistics
pub fn bytecode_stats(bytes: &[u8]) -> Result<BytecodeStats> {
    // Use raw header format (matches serialize_raw_header)
    let (header, header_size) = deserialize_raw_header(bytes)?;

    header.validate()?;

    Ok(BytecodeStats {
        total_size: bytes.len(),
        header_size,
        payload_size: header.payload_size as usize,
        format: Format::from_u8(header.format)?,
        version: format!("{}.{}", header.major_version, header.minor_version),
        module_id: header.module_id,
    })
}

/// Bytecode statistics
#[derive(Debug, Clone)]
pub struct BytecodeStats {
    pub total_size: usize,
    pub header_size: usize,
    pub payload_size: usize,
    pub format: Format,
    pub version: String,
    pub module_id: uuid::Uuid,
}

impl std::fmt::Display for BytecodeStats {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "Bytecode Stats:\n  Total Size: {} bytes\n  Header Size: {} bytes\n  Payload Size: {} bytes\n  Format: {:?}\n  Version: {}\n  Module ID: {}",
            self.total_size,
            self.header_size,
            self.payload_size,
            self.format,
            self.version,
            self.module_id
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hir::*;
    use indexmap::IndexMap;
    use zyntax_typed_ast::InternedString;

    fn create_test_module() -> HirModule {
        // Create a temporary arena for string interning
        let mut arena = zyntax_typed_ast::AstArena::new();
        let name = arena.intern_string("test_module");

        HirModule {
            id: HirId::new(),
            name,
            functions: Default::default(),
            globals: Default::default(),
            types: Default::default(),
            imports: Vec::new(),
            exports: Vec::new(),
            initializers: Vec::new(),
            version: 1,
            dependencies: std::collections::HashSet::new(),
            effects: Default::default(),
            handlers: Default::default(),
            automatic_release: false,
            exact_struct_types: Default::default(),
            object_struct_types: Default::default(),
        }
    }

    #[test]
    fn test_serialize_deserialize_postcard() {
        let module = create_test_module();
        let bytecode = serialize_module(&module, Format::Postcard).unwrap();
        let deserialized = deserialize_module(&bytecode).unwrap();

        assert_eq!(module.name, deserialized.name);
        assert_eq!(module.version, deserialized.version);
    }

    #[test]
    fn deserialize_advances_hir_id_counter() {
        // Regression: deserialize rebuilds ids via `from_raw` without
        // touching the global counter. If the counter isn't advanced, a
        // later `HirId::new()` can collide with a loaded id and overwrite
        // it in the values map — the fib bench-cache crash, where a new
        // instruction result reused a parameter's id and dropped the
        // parameter. After loading, the next minted id must be past the
        // module's maximum id.
        let mut module = create_test_module();
        let base = HirId::new().as_u32();
        let big = base + 100_000;

        let mut arena = zyntax_typed_ast::AstArena::new();
        let fname = arena.intern_string("f");
        let sig = HirFunctionSignature {
            params: vec![],
            returns: vec![],
            type_params: vec![],
            const_params: vec![],
            lifetime_params: vec![],
            is_variadic: false,
            is_async: false,
            is_fiber: false,
            effects: vec![],
            is_pure: false,
        };
        let mut func = HirFunction::new(fname, sig);
        func.id = HirId::from_raw(big);
        func.values.insert(
            HirId::from_raw(big),
            HirValue {
                id: HirId::from_raw(big),
                ty: HirType::I64,
                kind: HirValueKind::Parameter(0),
                span: None,
            },
        );
        module.functions.insert(func.id, func);

        let bytes = serialize_module(&module, Format::Postcard).unwrap();
        let _ = deserialize_module(&bytes).unwrap();

        let next = HirId::new().as_u32();
        assert!(
            next > big,
            "deserialize must advance the id counter past the module max ({big}); got {next}"
        );
    }

    #[test]
    fn a_loaded_module_lands_above_every_id_minted_here() {
        // A module carries the ids its own process minted, and this
        // process may have minted the same numbers already. Loading
        // shifts every id in the module together, so a function still
        // finds its own values and the counter keeps clear of them.
        let mut module = create_test_module();
        let mut arena = zyntax_typed_ast::AstArena::new();
        let sig = HirFunctionSignature {
            params: vec![],
            returns: vec![],
            type_params: vec![],
            const_params: vec![],
            lifetime_params: vec![],
            is_variadic: false,
            is_async: false,
            is_fiber: false,
            effects: vec![],
            is_pure: false,
        };
        let mut func = HirFunction::new(arena.intern_string("f"), sig);
        func.id = HirId::from_raw(1);
        func.entry_block = HirId::from_raw(2);
        func.values.insert(
            HirId::from_raw(3),
            HirValue {
                id: HirId::from_raw(3),
                ty: HirType::I64,
                kind: HirValueKind::Parameter(0),
                span: None,
            },
        );
        module.functions.insert(func.id, func);

        let bytes = serialize_module(&module, Format::Postcard).unwrap();
        let floor = HirId::new().as_u32();
        let loaded = deserialize_module(&bytes).unwrap();

        let (id, function) = loaded.functions.iter().next().unwrap();
        assert!(id.as_u32() > floor, "function id {id:?} not above {floor}");
        assert_eq!(*id, function.id, "the key moved with the function");
        assert_eq!(
            function.entry_block.as_u32(),
            id.as_u32() + 1,
            "references shift by the same amount"
        );
        let (value_id, value) = function.values.iter().next().unwrap();
        assert_eq!(*value_id, value.id);
        assert_eq!(value_id.as_u32(), id.as_u32() + 2);
        assert!(HirId::new().as_u32() > value_id.as_u32());
    }

    fn empty_signature() -> HirFunctionSignature {
        HirFunctionSignature {
            params: vec![],
            returns: vec![],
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

    /// A module with two functions that have bodies and an external one.
    fn split_test_module() -> HirModule {
        let mut module = create_test_module();
        let mut arena = zyntax_typed_ast::AstArena::new();
        for name in ["zeta", "alpha"] {
            let mut func = HirFunction::new(arena.intern_string(name), empty_signature());
            let value = HirId::new();
            func.values.insert(
                value,
                HirValue {
                    id: value,
                    ty: HirType::I64,
                    kind: HirValueKind::Parameter(0),
                    span: None,
                },
            );
            module.functions.insert(func.id, func);
        }
        let zeta = module
            .functions
            .iter()
            .find(|(_, function)| name_of(function) == "zeta")
            .map(|(id, _)| *id)
            .unwrap();
        let alpha = module
            .functions
            .iter()
            .find(|(_, function)| name_of(function) == "alpha")
            .map(|(id, _)| *id)
            .unwrap();
        let entry = module.functions[&zeta].entry_block;
        module.functions[&zeta]
            .blocks
            .get_mut(&entry)
            .unwrap()
            .instructions
            .push(HirInstruction::Call {
                result: None,
                callee: HirCallable::Function(alpha),
                args: Vec::new(),
                type_args: Vec::new(),
                const_args: Vec::new(),
                is_tail: false,
            });
        let mut external = HirFunction::new(arena.intern_string("puts"), empty_signature());
        external.is_external = true;
        external.blocks.clear();
        module.functions.insert(external.id, external);
        module
    }

    fn name_of(function: &HirFunction) -> String {
        function.name.resolve_global().unwrap_or_default()
    }

    #[test]
    fn a_split_module_decodes_one_function_at_a_time() {
        let module = split_test_module();
        let bytes = serialize_module(&module, Format::Split).unwrap();
        let lazy = deserialize_module_lazy(bytes).unwrap();
        assert_eq!(lazy.function_count(), 3);

        let mut names = Vec::new();
        lazy.for_each_function(|name, _, has_body| names.push((name.to_string(), has_body)));
        assert_eq!(
            names,
            vec![
                ("zeta".to_string(), true),
                ("alpha".to_string(), true),
                ("puts".to_string(), false)
            ],
            "the directory keeps the module's order"
        );

        let alpha = lazy.by_name("alpha").expect("found by name");
        assert_eq!(name_of(alpha), "alpha");
        assert!(
            alpha.blocks.is_empty() && alpha.values.is_empty(),
            "a shell has no body"
        );
        assert!(lazy.by_name("beta").is_none());

        let zeta = lazy.by_name("zeta").expect("the caller");
        assert_eq!(lazy.direct_callees(zeta.id), Some(vec![alpha.id]));

        let id = alpha.id;
        assert!(lazy.has_function(id));
        assert_eq!(lazy.signature(id).map(|f| f.id), Some(id));
        let body = lazy.function(id).expect("the body decodes");
        assert_eq!(body.id, id, "the body relocates by the shell's base");
        assert_eq!(
            lazy.body_insts(id),
            Some(function_insts(&body)),
            "the directory counts the body's instructions"
        );
        assert_eq!(lazy.body_insts(zeta.id), Some(1));
        let (value_id, value) = body.values.iter().next().expect("a value");
        assert_eq!(*value_id, value.id);
        assert!(value_id.as_u32() > id.as_u32());
        assert!(HirId::new().as_u32() > value_id.as_u32());

        let puts = lazy.by_name("puts").expect("an external function");
        assert!(puts.is_external);
        assert_eq!(lazy.function(puts.id).map(|f| f.id), Some(puts.id));
        assert_eq!(lazy.body_insts(puts.id), Some(0));

        assert_eq!(lazy.shell().functions.len(), 3);
        assert_eq!(lazy.functions().count(), 3);
        let whole = lazy.into_module();
        assert_eq!(whole.functions.len(), 3);
        let names: Vec<String> = whole.functions.values().map(name_of).collect();
        assert_eq!(names, ["zeta", "alpha", "puts"]);
    }

    #[test]
    fn a_split_module_reads_at_the_ids_it_is_told() {
        let module = split_test_module();
        let bytes = serialize_module(&module, Format::Split).unwrap();
        let first = deserialize_module_lazy(bytes.clone()).unwrap();
        // Ids minted since do not move a second read of the same module.
        HirId::new();
        let again = deserialize_module_lazy_at(bytes.clone(), first.id_base(), true).unwrap();
        assert_eq!(again.id_base(), first.id_base());
        let id = first.function_id("zeta").unwrap();
        assert_eq!(again.function_id("zeta"), Some(id));
        assert_eq!(
            first.function(id).unwrap().entry_block,
            again.function(id).unwrap().entry_block
        );

        let in_place = deserialize_module_lazy_at(bytes.clone(), 0, false).unwrap();
        for id in module.functions.keys() {
            assert!(in_place.has_function(*id), "base 0 keeps the ids");
        }

        let mut damaged = bytes;
        *damaged.last_mut().unwrap() ^= 1;
        assert!(matches!(
            deserialize_module_lazy_at(damaged, 0, true),
            Err(BytecodeError::ChecksumMismatch)
        ));
        let whole = serialize_module(&module, Format::Postcard).unwrap();
        assert!(matches!(
            deserialize_module_lazy_at(whole, 0, true),
            Err(BytecodeError::InvalidFormat)
        ));
    }

    #[test]
    fn a_split_module_finds_ids_by_name_without_decoding() {
        let mut module = split_test_module();
        let mut arena = zyntax_typed_ast::AstArena::new();
        // Two of each name: a name finds the last in module order.
        let mut globals = Vec::new();
        for (name, linkage) in [
            ("state", Linkage::External),
            ("literal", Linkage::Private),
            ("state", Linkage::External),
        ] {
            let id = HirId::new();
            module.globals.insert(
                id,
                HirGlobal {
                    id,
                    name: arena.intern_string(name),
                    ty: HirType::I64,
                    initializer: (linkage == Linkage::Private)
                        .then(|| HirConstant::String(arena.intern_string("text"))),
                    is_const: linkage == Linkage::Private,
                    is_thread_local: false,
                    linkage,
                    visibility: Visibility::Default,
                    error_flag: false,
                },
            );
            globals.push(id);
        }
        let mut second = HirFunction::new(arena.intern_string("puts"), empty_signature());
        second.blocks.clear();
        second.is_external = true;
        let second_id = second.id;
        module.functions.insert(second.id, second);
        let init = HirFunction::new(
            arena.intern_string(&format!("{}$lib", crate::const_boxes::INIT_FUNCTION)),
            empty_signature(),
        );
        let init_id = init.id;
        module.functions.insert(init.id, init);
        module.initializers.push(init_id);

        let eager = LazyModule::eager(module.clone());
        let bytes = serialize_module(&module, Format::Split).unwrap();
        let lazy = deserialize_module_lazy(bytes).unwrap();
        // The ids of a read image are the written ones shifted by its base.
        for (source, base) in [(&eager, 0), (&lazy, lazy.id_base())] {
            let at = |id: HirId| HirId::from_raw(id.as_u32() + base);
            assert_eq!(source.function_id("puts"), Some(at(second_id)));
            assert_eq!(source.function_id("beta"), None);
            assert!(source.has_body_named("alpha") && !source.has_body_named("puts"));
            assert_eq!(source.global_id("state"), Some(at(globals[2])));
            assert_eq!(source.global_id("sta"), None);
            let mut seen = Vec::new();
            source.for_each_global(|id, literal| seen.push((id, literal)));
            assert_eq!(
                seen,
                vec![
                    (at(globals[0]), false),
                    (at(globals[1]), true),
                    (at(globals[2]), false)
                ]
            );
            assert_eq!(source.global_count(), 3);
            for &id in &globals {
                assert_eq!(source.global(at(id)).map(|g| g.id), Some(at(id)));
                assert!(source.signature(at(id)).is_none());
            }
            assert!(source.global(at(second_id)).is_none());
            assert_eq!(source.globals().count(), 3);
            assert!(source.host_entered().any(|id| id == at(init_id)));
        }
        assert!(lazy.outline().globals.is_empty() && lazy.outline().functions.is_empty());
        assert_eq!(lazy.into_module().globals.len(), 3);
    }

    #[test]
    fn a_shell_records_the_addresses_and_globals_its_body_reads() {
        let mut module = split_test_module();
        let id_of = |module: &HirModule, name: &str| {
            module
                .functions
                .iter()
                .find(|(_, function)| name_of(function) == name)
                .map(|(id, _)| *id)
                .unwrap()
        };
        let (zeta, alpha) = (id_of(&module, "zeta"), id_of(&module, "alpha"));
        let mut arena = zyntax_typed_ast::AstArena::new();
        let global = HirId::new();
        module.globals.insert(
            global,
            HirGlobal {
                id: global,
                name: arena.intern_string("literal"),
                ty: HirType::I64,
                initializer: None,
                is_const: true,
                is_thread_local: false,
                linkage: Linkage::Private,
                visibility: Visibility::Default,
                error_flag: false,
            },
        );
        let caller = &mut module.functions[&zeta];
        let read = HirId::new();
        caller.values.insert(
            read,
            HirValue {
                id: read,
                ty: HirType::I64,
                kind: HirValueKind::Global(global),
                span: None,
            },
        );
        let entry = caller.entry_block;
        caller
            .blocks
            .get_mut(&entry)
            .unwrap()
            .instructions
            .push(HirInstruction::Call {
                result: None,
                callee: HirCallable::FuncRef(alpha),
                args: Vec::new(),
                type_args: Vec::new(),
                const_args: Vec::new(),
                is_tail: false,
            });

        let bytes = serialize_module(&module, Format::Split).unwrap();
        let lazy = deserialize_module_lazy(bytes).unwrap();
        let alpha = lazy.by_name("alpha").expect("the callee").id;
        let shell = lazy.by_name("zeta").expect("the caller's shell");
        assert!(shell.blocks.is_empty(), "a shell has no body");
        let refs = shell
            .attributes
            .shell_refs
            .as_deref()
            .expect("the shell records what its body refers to");
        assert_eq!(refs.taken, vec![alpha]);
        assert_eq!(refs.globals.len(), 1);
        assert!(
            crate::dce::address_taken_functions(lazy.shell()).contains(&alpha),
            "an address only the kept body takes is still taken"
        );
        let body = lazy.function(shell.id).expect("the body decodes");
        assert!(
            body.attributes.shell_refs.is_none(),
            "a body carries what it refers to itself"
        );
    }

    #[test]
    fn a_split_module_decodes_whole() {
        let module = split_test_module();
        let bytes = serialize_module(&module, Format::Split).unwrap();
        let whole = deserialize_module(&bytes).unwrap();
        assert_eq!(whole.functions.len(), 3);
        assert!(
            whole
                .functions
                .values()
                .filter(|f| !f.is_external)
                .all(|f| f.values.len() == 1),
            "every body arrives"
        );
    }

    #[test]
    fn an_embedded_split_module_reads_without_its_checksum() {
        let bytes = serialize_module(&split_test_module(), Format::Split).unwrap();
        let bytes: &'static [u8] = Box::leak(bytes.into_boxed_slice());
        let lazy = deserialize_module_lazy_trusted(bytes).unwrap();
        let alpha = lazy.by_name("alpha").expect("found by name").id;
        assert!(lazy.function(alpha).is_some());
    }

    #[test]
    fn a_corrupted_split_module_fails_the_checked_read() {
        let mut bytes = serialize_module(&split_test_module(), Format::Split).unwrap();
        let last = bytes.len() - 1;
        bytes[last] = bytes[last].wrapping_add(1);
        assert!(matches!(
            deserialize_module_lazy(bytes),
            Err(BytecodeError::ChecksumMismatch)
        ));
    }

    #[test]
    fn a_payload_in_an_older_layout_is_refused_by_version() {
        let mut bytes = serialize_module(&split_test_module(), Format::Split).unwrap();
        // The major version follows the four magic bytes.
        let older = BytecodeHeader::CURRENT_MAJOR - 1;
        bytes[4..6].copy_from_slice(&older.to_le_bytes());
        assert!(matches!(
            deserialize_module_lazy(bytes.clone()),
            Err(BytecodeError::VersionMismatch { .. })
        ));
        assert!(matches!(
            deserialize_module(&bytes),
            Err(BytecodeError::VersionMismatch { .. })
        ));
    }

    #[test]
    fn compiler_identity_is_checked_before_every_payload_decoder() {
        for format in [
            Format::Postcard,
            Format::Bincode,
            Format::Json,
            Format::Split,
        ] {
            let mut bytes = serialize_module(&split_test_module(), format).unwrap();
            bytes[HEADER_SIZE - 1] ^= 1;
            // A malformed payload must not mask an incompatible compiler identity.
            *bytes.last_mut().unwrap() ^= 1;
            assert!(matches!(
                deserialize_module(&bytes),
                Err(BytecodeError::CompilerMismatch { .. })
            ));
            assert!(matches!(
                deserialize_module_lazy(bytes.clone()),
                Err(BytecodeError::CompilerMismatch { .. })
            ));
            assert!(matches!(
                bytecode_stats(&bytes),
                Err(BytecodeError::CompilerMismatch { .. })
            ));
            let bytes = Box::leak(bytes.into_boxed_slice());
            assert!(matches!(
                deserialize_module_lazy_trusted(bytes),
                Err(BytecodeError::CompilerMismatch { .. })
            ));
        }
    }

    #[test]
    fn older_short_headers_report_the_version_before_reading_new_fields() {
        let mut bytes = vec![0; 44];
        bytes[..4].copy_from_slice(&BytecodeHeader::MAGIC.to_le_bytes());
        bytes[4..6].copy_from_slice(&9u16.to_le_bytes());
        assert!(matches!(
            deserialize_module(&bytes),
            Err(BytecodeError::VersionMismatch { .. })
        ));
        assert!(matches!(
            deserialize_module_lazy(bytes),
            Err(BytecodeError::VersionMismatch { .. })
        ));
    }

    #[test]
    fn test_serialize_deserialize_json() {
        let module = create_test_module();
        let bytecode = serialize_module(&module, Format::Json).unwrap();
        let deserialized = deserialize_module(&bytecode).unwrap();

        assert_eq!(module.name, deserialized.name);
        assert_eq!(module.version, deserialized.version);
    }

    #[test]
    fn test_serialize_deserialize_bincode() {
        let module = create_test_module();
        let bytecode = serialize_module(&module, Format::Bincode).unwrap();
        let deserialized = deserialize_module(&bytecode).unwrap();

        assert_eq!(module.name, deserialized.name);
        assert_eq!(module.version, deserialized.version);
    }

    #[test]
    fn test_checksum_validation() {
        let module = create_test_module();
        let mut bytecode = serialize_module(&module, Format::Postcard).unwrap();

        // Corrupt the payload
        if let Some(byte) = bytecode.last_mut() {
            *byte = byte.wrapping_add(1);
        }

        let result = deserialize_module(&bytecode);
        assert!(matches!(result, Err(BytecodeError::ChecksumMismatch)));
    }

    #[test]
    fn test_bytecode_stats() {
        let module = create_test_module();
        let bytecode = serialize_module(&module, Format::Postcard).unwrap();
        let stats = bytecode_stats(&bytecode).unwrap();

        assert!(stats.total_size > 0);
        assert!(stats.header_size > 0);
        assert!(stats.payload_size > 0);
        assert_eq!(stats.format, Format::Postcard);
    }

    #[test]
    fn test_file_roundtrip() {
        let module = create_test_module();
        let temp_dir = tempfile::tempdir().unwrap();
        let file_path = temp_dir.path().join("test.zbc");

        serialize_module_to_file(&module, Format::Postcard, &file_path).unwrap();
        let deserialized = deserialize_module_from_file(&file_path).unwrap();

        assert_eq!(module.name, deserialized.name);
        assert_eq!(module.version, deserialized.version);
    }
}
