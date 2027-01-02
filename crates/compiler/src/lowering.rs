//! # AST Lowering Pipeline
//!
//! Orchestrates the transformation from TypedAST to HIR in SSA form,
//! ready for both Cranelift and LLVM backends.

use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use zyntax_typed_ast::{
    AstArena, InternedString, Mutability, Type, TypeId, TypedDeclaration, TypedEffect,
    TypedEffectHandler, TypedFunction, TypedNode, TypedProgram, Visibility,
};

/// Helper to compute a hash for generating synthetic TypeIds
fn hash_string(s: &str) -> u64 {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    s.hash(&mut hasher);
    hasher.finish()
}
use crate::CompilerResult;
use crate::cfg::{CfgBuilder, ControlFlowGraph};
use crate::hir::{
    HirConstant, HirEffect, HirEffectHandler, HirEffectHandlerImpl, HirEffectOp, HirFunction,
    HirFunctionSignature, HirHandlerField, HirId, HirLifetime, HirModule, HirParam, HirType,
    HirTypeParam, OwnershipMode, ParamAttributes,
};
use crate::ssa::{SsaBuilder, SsaForm};
use std::collections::HashMap;

static LOWERING_SKIPPED_FUNCTIONS: AtomicUsize = AtomicUsize::new(0);

/// Number of functions skipped by lowering due to recoverable errors.
pub fn lowering_skipped_function_count() -> usize {
    LOWERING_SKIPPED_FUNCTIONS.load(Ordering::Relaxed)
}

/// Reset lowering skip diagnostics counter.
pub fn reset_lowering_skipped_function_count() {
    LOWERING_SKIPPED_FUNCTIONS.store(0, Ordering::Relaxed);
}

/// Target data layout information for precise size and alignment calculations
#[derive(Debug, Clone)]
pub struct TargetData {
    /// Pointer size in bytes (4 for 32-bit, 8 for 64-bit)
    pub pointer_size: usize,
    /// Pointer alignment in bytes
    pub pointer_alignment: usize,
    /// Target architecture (e.g., "x86_64", "aarch64", "wasm32")
    pub architecture: String,
    /// Endianness (true for big-endian, false for little-endian)
    pub is_big_endian: bool,
}

impl TargetData {
    /// Create target data for the host platform
    pub fn host() -> Self {
        Self {
            pointer_size: std::mem::size_of::<*const ()>(),
            pointer_alignment: std::mem::align_of::<*const ()>(),
            architecture: std::env::consts::ARCH.to_string(),
            is_big_endian: cfg!(target_endian = "big"),
        }
    }

    /// Create target data for a specific architecture
    pub fn for_architecture(arch: &str) -> Self {
        match arch {
            "x86_64" | "aarch64" => Self {
                pointer_size: 8,
                pointer_alignment: 8,
                architecture: arch.to_string(),
                is_big_endian: false,
            },
            "x86" | "arm" | "wasm32" => Self {
                pointer_size: 4,
                pointer_alignment: 4,
                architecture: arch.to_string(),
                is_big_endian: false,
            },
            "wasm64" => Self {
                pointer_size: 8,
                pointer_alignment: 8,
                architecture: arch.to_string(),
                is_big_endian: false,
            },
            _ => Self::host(), // Default to host
        }
    }

    /// Calculate the size of a type in bytes
    pub fn size_of(&self, ty: &Type) -> usize {
        match ty {
            Type::Primitive(prim) => self.primitive_size(prim),
            Type::Reference { .. } => self.pointer_size,
            Type::Array {
                element_type,
                size: Some(size_val),
                ..
            } => {
                let count = match size_val {
                    zyntax_typed_ast::ConstValue::UInt(u) => *u as usize,
                    zyntax_typed_ast::ConstValue::Int(i) => (*i).max(0) as usize,
                    _ => 1,
                };
                let elem_size = self.size_of(element_type);
                let elem_align = self.align_of(element_type);
                // Align each element
                Self::align_to(elem_size, elem_align) * count
            }
            Type::Tuple(elems) => self.calculate_struct_size(elems.iter().collect()),
            Type::Struct { fields, .. } => {
                let field_types: Vec<&Type> = fields.iter().map(|f| &f.ty).collect();
                self.calculate_struct_size(field_types)
            }
            Type::Function { .. } => self.pointer_size, // Function pointer
            Type::Named { .. } => {
                // For named types, we'd need to look up the definition
                // For now, use a conservative estimate
                self.pointer_size
            }
            _ => self.pointer_size, // Conservative default
        }
    }

    /// Calculate the alignment of a type in bytes
    pub fn align_of(&self, ty: &Type) -> usize {
        match ty {
            Type::Primitive(prim) => self.primitive_alignment(prim),
            Type::Reference { .. } => self.pointer_alignment,
            Type::Array { element_type, .. } => self.align_of(element_type),
            Type::Tuple(elems) => elems.iter().map(|e| self.align_of(e)).max().unwrap_or(1),
            Type::Struct { fields, .. } => fields
                .iter()
                .map(|f| self.align_of(&f.ty))
                .max()
                .unwrap_or(1),
            Type::Function { .. } => self.pointer_alignment,
            _ => self.pointer_alignment, // Conservative default
        }
    }

    /// Get the size of a primitive type
    fn primitive_size(&self, prim: &zyntax_typed_ast::PrimitiveType) -> usize {
        use zyntax_typed_ast::PrimitiveType;
        match prim {
            PrimitiveType::Bool => 1,
            PrimitiveType::I8 | PrimitiveType::U8 => 1,
            PrimitiveType::I16 | PrimitiveType::U16 => 2,
            PrimitiveType::I32 | PrimitiveType::U32 => 4,
            PrimitiveType::I64 | PrimitiveType::U64 => 8,
            PrimitiveType::I128 | PrimitiveType::U128 => 16,
            PrimitiveType::F32 => 4,
            PrimitiveType::F64 => 8,
            PrimitiveType::Char => 4,
            PrimitiveType::String => self.pointer_size, // String is a pointer
            _ => self.pointer_size,
        }
    }

    /// Get the alignment of a primitive type
    fn primitive_alignment(&self, prim: &zyntax_typed_ast::PrimitiveType) -> usize {
        use zyntax_typed_ast::PrimitiveType;
        match prim {
            PrimitiveType::Bool => 1,
            PrimitiveType::I8 | PrimitiveType::U8 => 1,
            PrimitiveType::I16 | PrimitiveType::U16 => 2,
            PrimitiveType::I32 | PrimitiveType::U32 => 4,
            PrimitiveType::I64 | PrimitiveType::U64 => 8,
            PrimitiveType::I128 | PrimitiveType::U128 => {
                // i128 alignment varies by platform
                if self.architecture.contains("x86") {
                    8 // x86/x86_64 aligns i128 to 8 bytes
                } else {
                    16 // ARM, others align to 16
                }
            }
            PrimitiveType::F32 => 4,
            PrimitiveType::F64 => 8,
            PrimitiveType::Char => 4,
            PrimitiveType::String => self.pointer_alignment,
            _ => self.pointer_alignment,
        }
    }

    /// Calculate struct size with proper padding
    fn calculate_struct_size(&self, fields: Vec<&Type>) -> usize {
        if fields.is_empty() {
            return 0;
        }

        let mut offset = 0;
        let mut max_align = 1;

        for field in fields {
            let field_size = self.size_of(field);
            let field_align = self.align_of(field);
            max_align = max_align.max(field_align);

            // Align current offset
            offset = Self::align_to(offset, field_align);
            offset += field_size;
        }

        // Align total size to struct alignment
        Self::align_to(offset, max_align)
    }

    /// Round up to the next multiple of alignment
    fn align_to(value: usize, alignment: usize) -> usize {
        (value + alignment - 1) & !(alignment - 1)
    }
}

/// A body ready to be built into SSA form, see [`LoweringContext::body_job`].
struct BodyJob {
    builder: SsaBuilder,
    entry_block: HirId,
}

/// A body built into SSA form, checked and with its trivial phis removed.
struct BodyBuilt {
    ssa: crate::ssa::SsaForm,
    /// The `with` scopes of the body's own statements.
    with_scopes: Vec<crate::typed_cfg::WithScopeInfo>,
}

impl BodyJob {
    fn run(
        self,
        body: &zyntax_typed_ast::TypedBlock,
        trace: bool,
        name: InternedString,
    ) -> CompilerResult<BodyBuilt> {
        let stage = trace.then(web_time::Instant::now);
        let mut cfg_builder = crate::typed_cfg::TypedCfgBuilder::new();
        let typed_cfg = cfg_builder.build_from_block(body, self.entry_block)?;
        if let Some(stage) = stage {
            let ms = stage.elapsed().as_secs_f64() * 1000.0;
            if ms > 10.0 {
                eprintln!(
                    "[LOWER-FUNCTION] {ms:10.2} ms CFG {} nodes {} edges for {}",
                    typed_cfg.graph.node_count(),
                    typed_cfg.graph.edge_count(),
                    name.resolve_global().unwrap_or_default(),
                );
            }
        }
        let stage = trace.then(web_time::Instant::now);
        let mut ssa = self.builder.build_from_typed_cfg(&typed_cfg)?;
        if let Some(stage) = stage {
            let ms = stage.elapsed().as_secs_f64() * 1000.0;
            if ms > 10.0 {
                let instructions: usize = ssa
                    .function
                    .blocks
                    .values()
                    .map(|block| block.instructions.len())
                    .sum();
                eprintln!(
                    "[LOWER-FUNCTION] {ms:10.2} ms SSA {} blocks {} values {} instructions for {}",
                    ssa.function.blocks.len(),
                    ssa.function.values.len(),
                    instructions,
                    name.resolve_global().unwrap_or_default(),
                );
            }
        }
        ssa.verify()?;
        ssa.optimize_trivial_phis();
        Ok(BodyBuilt {
            ssa,
            with_scopes: std::mem::take(&mut cfg_builder.with_scopes),
        })
    }
}

/// The stack of a thread that builds bodies: as deep as the thread the
/// front ends run lowering on, since a body nests as deep as its source
/// does. Reserved, and touched only as far as a body goes.
const BODY_STACK_BYTES: usize = 1 << 30;

/// How many threads build the bodies of one round. `ZYNTAX_LOWER_THREADS`
/// sets it, 1 builds on the calling thread alone; safe to run with.
fn lowering_threads() -> usize {
    static THREADS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *THREADS.get_or_init(|| {
        std::env::var("ZYNTAX_LOWER_THREADS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or_else(|| {
                std::thread::available_parallelism()
                    .map(|n| n.get())
                    .unwrap_or(1)
                    .min(4)
            })
    })
}

/// Lowering context for a compilation unit
pub struct LoweringContext {
    /// Which module each function name was declared in, so a second
    /// declaration of the same name can say what it is shadowing.
    declared_in: indexmap::IndexMap<InternedString, Option<InternedString>>,
    /// Current module being lowered
    pub module: HirModule,
    /// The string-literal global holding each text the module's own
    /// lowered bodies spell, one per text.
    string_literals: std::collections::HashMap<InternedString, HirId>,
    /// Resolved named globals shared by SSA builders. Private literal globals
    /// do not change name resolution; named declarations invalidate this table.
    ssa_globals: Option<Arc<crate::ssa::ModuleGlobals>>,
    /// Bodies to lower, when lowering is skipping what nothing reaches.
    ///
    /// `None` lowers everything, which is what happens when no entry
    /// point was named or when something was found that reachability
    /// cannot account for.
    wanted: Option<std::collections::HashSet<InternedString>>,
    /// Functions whose bodies have been lowered, so revisiting a
    /// declaration for one of its other functions does not lower them
    /// a second time.
    lowered_fns: std::collections::HashSet<InternedString>,
    /// Where a skipped function was declared, so it can be lowered
    /// later without searching for it.
    skipped_at: std::collections::HashMap<InternedString, usize>,
    /// The program's own functions a closed program left for their
    /// first reach and has not built yet.
    deferred_own: std::collections::HashSet<InternedString>,
    /// Functions and globals whose targets an owed round has read, and
    /// the targets read that had nowhere to land yet.
    owed_scanned: std::collections::HashSet<crate::hir::HirId>,
    owed_targets: Vec<crate::hir::HirId>,
    /// Index of the declaration being lowered.
    current_decl: usize,
    /// Whether a lowered body reached a target no declaration can
    /// build. Nothing can say what else is reached, so skipping stops
    /// being safe once one appears.
    saw_indirect_call: bool,
    /// Whether the program named an entry point, so that only what it
    /// reaches had to be built. Stays set when a call through a value
    /// later forced every body to be built anyway.
    entered: bool,
    /// What [`Self::entered_functions`] answers once the module has
    /// been handed out of the context.
    entered_names: Option<Vec<String>>,
    /// Functions an import brought in, by name. Everything else in the
    /// module is the program's own and a host may call it.
    imported: std::collections::HashSet<InternedString>,
    /// The module's functions and globals whose call targets an
    /// adoption round has followed; a later round follows only what
    /// arrived since.
    adopt_followed: std::collections::HashSet<crate::hir::HirId>,
    /// Functions adopted so far, and the time spent decoding them, for
    /// the phase trace; the clock is read only when the trace is on.
    adopted: (usize, f64),
    /// Bodies kept in their split images while only their shells are in
    /// the lowered module.
    deferred_prelowered: crate::hir::IdHashMap<crate::hir::HirId, Arc<crate::bytecode::LazyModule>>,
    trace_phases: bool,
    /// Functions dropped because their body failed analysis, keyed by
    /// the id a call site still carries, with the name and what the
    /// analysis said. A drop is only tolerable while nothing calls the
    /// function; when something does, this is the explanation the
    /// caller is owed. Keyed by id because the name is what the drop
    /// removes.
    dropped_for: std::collections::HashMap<crate::hir::HirId, (InternedString, String)>,
    /// The reference types whose objects carry a header word, with the
    /// global each one's descriptor goes in; see [`crate::object_header`].
    type_descriptors: Vec<crate::object_header::TypeDescriptor>,
    /// Type registry for type conversions
    pub type_registry: Arc<zyntax_typed_ast::TypeRegistry>,
    /// String arena for creating mangled names
    pub arena: Arc<Mutex<AstArena>>,
    /// Symbol table for name resolution
    pub symbols: SymbolTable,
    /// Diagnostics collector (RefCell for interior mutability — convert_type is &self)
    pub diagnostics: std::cell::RefCell<zyntax_typed_ast::diagnostics::DiagnosticCollector>,
    /// Types whose fields `convert_type` is part-way through expanding.
    ///
    /// A type reached through one of its own fields would otherwise
    /// expand forever. It is a pointer wherever it appears, and a
    /// pointer's width does not depend on what it points at, so the
    /// second expansion is refused and the name alone is carried.
    converting: std::cell::RefCell<std::collections::HashSet<InternedString>>,
    /// Configuration options
    pub config: LoweringConfig,
    /// Vtable registry for trait dispatch
    pub vtable_registry: crate::vtable_registry::VtableRegistry,
    /// Associated type resolver for trait dispatch
    pub associated_type_resolver: crate::associated_type_resolver::AssociatedTypeResolver,
    /// Target data for precise size/alignment calculations
    pub target_data: TargetData,
    /// Import metadata for debugging
    pub import_metadata: Vec<ImportMetadata>,
    /// Import context for resolving imports during lowering
    pub import_context: ImportContext,
    /// Cache of already-resolved modules (module_path -> resolved imports)
    /// This avoids re-resolving the same module multiple times
    pub resolved_module_cache: std::collections::HashMap<Vec<String>, Vec<ResolvedImport>>,
    /// Ownership modes for values (tracks whether values are owned, borrowed, or copied)
    pub ownership_modes: HashMap<HirId, OwnershipMode>,
    /// Types that implement Copy trait (for deciding between move and copy semantics)
    pub copy_types: std::collections::HashSet<zyntax_typed_ast::TypeId>,
    /// Wrapper-class registry for built-in types. Cloned into every
    /// per-function `SsaBuilder` so the dispatch tables are
    /// consistent across the whole module. Embedders populate this
    /// via `ZyntaxRuntime::register_builtin_class` before
    /// compilation runs.
    pub builtin_registry: Arc<crate::builtin_class::BuiltinRegistry>,
    /// Cache of per-handler effect op-tables (handler name → op_table
    /// global id). Built lazily the first time a `with H` block needs
    /// H's op_table; reused across every subsequent `with H` site so
    /// the module carries one op_table global per handler, not one
    /// per use.
    pub handler_op_tables: HashMap<InternedString, HirId>,
    /// `with`-scopes discovered per function, processed after ALL
    /// functions are lowered (a `with H` needs H's op fns to already
    /// be in the module, which isn't guaranteed at the point the
    /// enclosing function is lowered).
    pub pending_with_scopes: Vec<(HirId, Vec<crate::typed_cfg::WithScopeInfo>)>,
    /// Bodies built ahead of their turn by [`Self::prebuild_bodies`], by name.
    prebuilt: std::collections::HashMap<InternedString, CompilerResult<BodyBuilt>>,
}

/// Symbol table for name resolution
#[derive(Debug, Default)]
pub struct SymbolTable {
    /// Functions by name. This and the tables below are shared with
    /// every function's SSA builder, which reads them, so they travel
    /// as `Arc`s and a writer takes `Arc::make_mut`.
    pub functions: Arc<indexmap::IndexMap<InternedString, crate::hir::HirId>>,
    /// Globals by name
    pub globals: indexmap::IndexMap<InternedString, crate::hir::HirId>,
    /// Types by name
    pub types: indexmap::IndexMap<InternedString, zyntax_typed_ast::TypeId>,
    /// Algebraic effects by name
    pub effects: indexmap::IndexMap<InternedString, crate::hir::HirId>,
    /// Effect handlers by name
    pub handlers: indexmap::IndexMap<InternedString, crate::hir::HirId>,
    /// External function link names (alias -> ZRTL symbol)
    /// e.g., "tensor_add" -> "$Tensor$add"
    pub extern_link_names: Arc<indexmap::IndexMap<InternedString, String>>,
    /// Default parameter info for functions with optional parameters
    /// Maps function name -> `Vec<TypedParameter>` (for filling in defaults at call sites)
    pub function_default_params:
        Arc<indexmap::IndexMap<InternedString, Vec<zyntax_typed_ast::typed_ast::TypedParameter>>>,
    /// Return types for declared functions
    /// Maps function name -> return Type (for resolving call expression types in SSA)
    pub function_return_types: Arc<indexmap::IndexMap<InternedString, zyntax_typed_ast::Type>>,
    /// Declared parameter types for every function, extern included.
    /// Maps function name -> parameter `Type`s, so a call site can
    /// coerce each argument to what the callee declared (boxing a
    /// concrete value passed into an `Any` parameter, for instance).
    pub function_param_types: Arc<indexmap::IndexMap<InternedString, Vec<zyntax_typed_ast::Type>>>,
    /// Names of `fiber def` functions (`signature.is_fiber == true`).
    /// SSA's Call handler consults this to detect when a call
    /// should construct a paused fiber (`FiberNew`) rather than
    /// running the body synchronously.
    pub fiber_fn_names: Arc<std::collections::HashSet<InternedString>>,
    /// Names this program declares with a body of its own
    /// (`is_external == false` and `body.is_some()`). A name here is a
    /// real definition, so nothing keyed on the bare name — an
    /// intrinsic alias, a later `extern def` — may take the call site
    /// away from it.
    pub body_fn_names: Arc<std::collections::HashSet<InternedString>>,
}

/// Import metadata for debugging and error messages
#[derive(Debug, Clone)]
pub struct ImportMetadata {
    /// Module path (e.g., ["std", "io", "println"])
    pub module_path: Vec<InternedString>,
    /// Imported items
    pub items: Vec<ImportedItem>,
    /// Source location
    pub span: zyntax_typed_ast::Span,
    /// Resolved imports (populated if import resolver is configured)
    pub resolved: Vec<ResolvedImport>,
}

/// An imported item
#[derive(Debug, Clone)]
pub struct ImportedItem {
    /// Original name in the source module
    pub name: InternedString,
    /// Local alias (if renamed)
    pub alias: Option<InternedString>,
    /// Whether this is a glob import
    pub is_glob: bool,
}

#[derive(Debug, Clone)]
struct CallParamSpec {
    name: InternedString,
    ty: Type,
}

// Re-export import resolver types from typed_ast
pub use zyntax_typed_ast::import_resolver::{
    BuiltinResolver, ChainedResolver, ExportedSymbol, ImportContext, ImportError, ImportManager,
    ImportResolver, ModuleArchitecture, ResolvedImport, SymbolKind,
};

/// Lowering configuration
#[derive(Clone)]
pub struct LoweringConfig {
    /// Enable debug information
    pub debug_info: bool,
    /// Optimization level (0-3)
    pub opt_level: u8,
    /// Target triple for platform-specific lowering
    pub target_triple: String,
    /// Enable hot-reloading support
    pub hot_reload: bool,
    /// Enable strict mode (fail on warnings)
    pub strict_mode: bool,
    /// Optional import resolver for resolving import statements
    pub import_resolver: Option<Arc<dyn ImportResolver>>,
    /// Builtin function mappings (e.g., "tensor_sum_f32" -> "$Tensor$sum_f32")
    /// These are added to extern_link_names for resolving extern calls
    pub builtins: indexmap::IndexMap<String, String>,
    /// Names a program can be entered through.
    ///
    /// An import brings a whole module with it, and most of what it
    /// brings is never called. Knowing where execution can begin lets
    /// lowering skip the bodies nothing reaches. Empty means nobody
    /// said, and then every body is lowered.
    pub entry_names: Vec<String>,
    /// Whether the host enters the program only through `entry_names`.
    /// A function the program declares is then built only once a built
    /// body calls it or takes its address, as an import's is; otherwise
    /// a host may call any of them by name and every one is built.
    pub closed: bool,
    /// Skip the legacy `AsyncCompiler` path inside `transform_async_function`.
    /// Async functions remain marked `is_async = true` after lowering, leaving
    /// them in shape for `krio_adapter` to transform via a post-lowering pass.
    /// Set by `zyntax_embed` when its `krio-async-backend` feature is on.
    pub use_krio_async: bool,
    /// Modules already lowered elsewhere, whose functions the program's
    /// declarations name. A declaration matching one of their functions
    /// is linked to it instead of being lowered, and the modules' contents
    /// join the program's module.
    pub prelowered: Vec<Arc<crate::bytecode::LazyModule>>,
    /// Keep reached prelowered functions as shells and return their split
    /// images as body sources for a lazy runtime.
    pub defer_prelowered_bodies: bool,
    /// Functions and globals of the prelowered modules that are already
    /// installed where this module is going: calls and reads reach them
    /// there, and they are not brought into this module again.
    pub linked: Arc<std::collections::HashSet<crate::hir::HirId>>,
    /// Whether a function value may carry an environment, so that a
    /// nested function can read the locals around it; see
    /// `SsaBuilder::with_function_environments`.
    pub function_environments: bool,
    /// The global that holds the language's pending error, if it keeps
    /// one; lowered with `HirGlobal::error_flag` set.
    pub error_flag_global: Option<InternedString>,
    /// Struct types the frontend guarantees exact; becomes
    /// `HirModule::exact_struct_types`.
    pub exact_struct_types: std::collections::HashSet<zyntax_typed_ast::TypeId>,
    /// Struct types the frontend guarantees are objects allocated on
    /// their own; becomes `HirModule::object_struct_types`.
    pub object_struct_types: std::collections::HashSet<zyntax_typed_ast::TypeId>,
}

impl std::fmt::Debug for LoweringConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LoweringConfig")
            .field("debug_info", &self.debug_info)
            .field("opt_level", &self.opt_level)
            .field("target_triple", &self.target_triple)
            .field("hot_reload", &self.hot_reload)
            .field("strict_mode", &self.strict_mode)
            .field(
                "import_resolver",
                &self.import_resolver.as_ref().map(|r| r.resolver_name()),
            )
            .finish()
    }
}

impl Default for LoweringConfig {
    fn default() -> Self {
        Self {
            debug_info: true,
            opt_level: 0,
            target_triple: "x86_64-unknown-linux-gnu".to_string(),
            hot_reload: false,
            strict_mode: false,
            import_resolver: None,
            builtins: indexmap::IndexMap::new(),
            entry_names: Vec::new(),
            closed: false,
            prelowered: Vec::new(),
            defer_prelowered_bodies: false,
            linked: Arc::default(),
            use_krio_async: false,
            function_environments: true,
            error_flag_global: None,
            exact_struct_types: std::collections::HashSet::new(),
            object_struct_types: std::collections::HashSet::new(),
        }
    }
}

/// Re-export the proper diagnostic types from typed_ast
pub use zyntax_typed_ast::diagnostics::{Diagnostic as LoweringDiagnostic, DiagnosticLevel};

/// Main AST lowering interface
pub trait AstLowering {
    /// Lower a typed program to HIR
    fn lower_program(&mut self, program: &mut TypedProgram) -> CompilerResult<HirModule>;
}

/// Lowering pipeline implementation
pub struct LoweringPipeline {
    passes: Vec<Box<dyn LoweringPass>>,
}

/// Individual lowering pass
pub trait LoweringPass: Send + Sync {
    /// Name of this pass
    fn name(&self) -> &'static str;

    /// Dependencies this pass requires
    fn dependencies(&self) -> &[&'static str];

    /// Run this pass
    fn run(&mut self, context: &mut LoweringContext) -> CompilerResult<()>;
}

impl LoweringContext {
    pub fn new(
        module_name: InternedString,
        type_registry: Arc<zyntax_typed_ast::TypeRegistry>,
        arena: Arc<Mutex<AstArena>>,
        config: LoweringConfig,
    ) -> Self {
        // Initialize symbol table with builtins from config
        let mut symbols = SymbolTable::default();
        if !config.builtins.is_empty() {
            log::debug!(
                "[LOWERING] Populating extern_link_names with {} builtins",
                config.builtins.len()
            );
        }
        for (alias, target) in &config.builtins {
            let alias_interned = InternedString::new_global(alias);
            Arc::make_mut(&mut symbols.extern_link_names).insert(alias_interned, target.clone());
            log::trace!("[LOWERING] Added builtin: '{}' -> '{}'", alias, target);
        }

        // Pre-register extern type trait methods as extern link names.
        // Trait impls for extern types (e.g., impl Clone for Tensor) dispatch to ZRTL
        // symbols. Register these before lowering functions so SSA can resolve them.
        for (trait_id, impls) in type_registry.iter_implementations() {
            for impl_def in impls {
                if let zyntax_typed_ast::Type::Extern { name, .. } = &impl_def.for_type {
                    let type_name = name.resolve_global().unwrap_or_default();
                    let base_type_name = type_name
                        .strip_prefix('$')
                        .unwrap_or(&type_name)
                        .to_string();
                    let trait_def = type_registry.get_trait_by_id(*trait_id);
                    let trait_name = trait_def
                        .and_then(|td| td.name.resolve_global())
                        .unwrap_or_default();

                    for method in &impl_def.methods {
                        let method_name =
                            method.signature.name.resolve_global().unwrap_or_default();
                        // SSA generates trait-mangled name: TypeName$TraitName$method
                        let mangled = format!("{}${}${}", base_type_name, trait_name, method_name);
                        // ZRTL exports inherent name: $TypeName$method (no trait name)
                        let symbol = format!("${}${}", base_type_name, method_name);
                        Arc::make_mut(&mut symbols.extern_link_names)
                            .insert(InternedString::new_global(&mangled), symbol);
                    }
                }
            }
        }

        Self {
            declared_in: indexmap::IndexMap::new(),
            module: HirModule {
                exact_struct_types: config.exact_struct_types.clone(),
                object_struct_types: config.object_struct_types.clone(),
                ..HirModule::new(module_name)
            },
            string_literals: std::collections::HashMap::new(),
            ssa_globals: None,
            wanted: None,
            lowered_fns: std::collections::HashSet::new(),
            skipped_at: std::collections::HashMap::new(),
            deferred_own: std::collections::HashSet::new(),
            owed_scanned: std::collections::HashSet::new(),
            owed_targets: Vec::new(),
            current_decl: 0,
            saw_indirect_call: false,
            entered: false,
            entered_names: None,
            imported: std::collections::HashSet::new(),
            adopt_followed: std::collections::HashSet::new(),
            adopted: (0, 0.0),
            deferred_prelowered: Default::default(),
            trace_phases: std::env::var_os("ZYNTAX_TRACE_LOWER_PHASES").is_some(),
            dropped_for: std::collections::HashMap::new(),
            type_descriptors: Vec::new(),
            type_registry,
            arena,
            symbols,
            converting: Default::default(),
            diagnostics: std::cell::RefCell::new(
                zyntax_typed_ast::diagnostics::DiagnosticCollector::new(),
            ),
            config,
            vtable_registry: crate::vtable_registry::VtableRegistry::new(),
            associated_type_resolver: crate::associated_type_resolver::AssociatedTypeResolver::new(
            ),
            target_data: TargetData::host(),
            import_metadata: Vec::new(),
            import_context: ImportContext::default(),
            resolved_module_cache: std::collections::HashMap::new(),
            ownership_modes: HashMap::new(),
            copy_types: std::collections::HashSet::new(),
            builtin_registry: Arc::new(crate::builtin_class::BuiltinRegistry::with_defaults()),
            handler_op_tables: HashMap::new(),
            pending_with_scopes: Vec::new(),
            prebuilt: std::collections::HashMap::new(),
        }
    }

    /// Replace the built-in wrapper-class registry. Called by
    /// `zyntax_embed::ZyntaxRuntime::lower_typed_program` to inject
    /// the runtime's registry (which may have embedder-registered
    /// classes on top of the defaults). The registry is shared via
    /// `Arc` so per-function `SsaBuilder` instances clone it
    /// cheaply.
    pub fn set_builtin_registry(&mut self, registry: Arc<crate::builtin_class::BuiltinRegistry>) {
        self.builtin_registry = registry;
    }

    /// Set the ownership mode for a value
    pub fn set_ownership_mode(&mut self, id: HirId, mode: OwnershipMode) {
        self.ownership_modes.insert(id, mode);
    }

    /// Get the ownership mode for a value
    pub fn get_ownership_mode(&self, id: &HirId) -> Option<&OwnershipMode> {
        self.ownership_modes.get(id)
    }

    /// Check if a type implements Copy (can be duplicated without moving)
    pub fn is_copy_type(&self, ty: &Type) -> bool {
        // Primitive types are always Copy
        match ty {
            Type::Primitive(_) => true,
            Type::Named { id, .. } => self.copy_types.contains(id),
            // Tuples are Copy if all elements are Copy
            Type::Tuple(elements) => elements.iter().all(|e| self.is_copy_type(e)),
            // References are Copy (regardless of mutability)
            Type::Reference { .. } => true,
            // Function types are Copy
            Type::Function { .. } => true,
            // Other types are not Copy by default
            _ => false,
        }
    }

    /// Determine the ownership mode for using a value based on its type
    pub fn determine_ownership_mode(&self, ty: &Type) -> OwnershipMode {
        if self.is_copy_type(ty) {
            OwnershipMode::Copied
        } else {
            OwnershipMode::Owned
        }
    }

    /// Initialize the set of Copy types from the type registry
    /// This looks for types that implement the Copy trait
    fn initialize_copy_types(&mut self) {
        // Look for Copy trait in the registry
        let copy_trait_name = zyntax_typed_ast::arena::InternedString::new_global("Copy");

        if let Some(copy_trait) = self.type_registry.get_trait_by_name(copy_trait_name) {
            // Find all implementations of Copy trait
            for (trait_id, impls) in self.type_registry.iter_implementations() {
                if *trait_id == copy_trait.id {
                    for impl_def in impls {
                        // Extract the type that implements Copy
                        if let Type::Named { id, .. } = &impl_def.for_type {
                            self.copy_types.insert(*id);
                        }
                    }
                }
            }
        }

        // TODO: Also check for types with Copy annotation/attribute
    }

    /// Create a borrow of a value, returning the borrow's HirId
    pub fn create_borrow(&mut self, value_id: HirId, is_mutable: bool) -> HirId {
        let borrow_id = HirId::new();
        let lifetime = HirLifetime::anonymous();

        // Track the borrow in ownership_modes
        let mode = if is_mutable {
            OwnershipMode::BorrowedMut(lifetime.clone())
        } else {
            OwnershipMode::Borrowed(lifetime)
        };
        self.ownership_modes.insert(borrow_id, mode);

        borrow_id
    }

    /// Add a diagnostic
    pub fn emit_diagnostic(&self, diagnostic: LoweringDiagnostic) {
        let _ = self.diagnostics.borrow_mut().add(diagnostic);
    }

    /// The id a function declared under `name` lowers to: the one a
    /// prelowered module already gave it, or a fresh one.
    fn function_id_for(&self, name: InternedString) -> crate::hir::HirId {
        self.prelowered_function_id(name)
            .unwrap_or_else(crate::hir::HirId::new)
    }

    /// The function a prelowered module holds under `name`, so a
    /// declaration of it takes that id; a later module's wins.
    fn prelowered_function_id(&self, name: InternedString) -> Option<crate::hir::HirId> {
        if self.config.prelowered.is_empty() {
            return None;
        }
        let name = name.resolve_global()?;
        self.config
            .prelowered
            .iter()
            .rev()
            .find_map(|m| m.function_id(&name))
    }

    /// The global a prelowered module holds under `name`; a later
    /// module's wins.
    fn prelowered_global_id(&self, name: InternedString) -> Option<crate::hir::HirId> {
        if self.config.prelowered.is_empty() {
            return None;
        }
        let name = name.resolve_global()?;
        self.config
            .prelowered
            .iter()
            .rev()
            .find_map(|m| m.global_id(&name))
    }

    /// The global `id` of a prelowered module, decoded.
    fn prelowered_global<'a>(
        prelowered: &'a [Arc<crate::bytecode::LazyModule>],
        id: crate::hir::HirId,
    ) -> Option<&'a crate::hir::HirGlobal> {
        prelowered.iter().find_map(|m| m.global(id))
    }

    /// Put each exact or object struct type's HIR spelling in
    /// `module.types`, where
    /// the optimiser finds the name its pointers carry. A type whose name
    /// another registered type of a different layout shares is left out:
    /// a pointer spelled with that name need not point at the exact one.
    /// Copies of one type under one name are the same spelling.
    fn record_exact_struct_types(&mut self) {
        let exact: std::collections::HashSet<_> = self
            .module
            .exact_struct_types
            .union(&self.module.object_struct_types)
            .copied()
            .collect();
        if exact.is_empty() {
            return;
        }
        let mut names: HashMap<InternedString, Vec<zyntax_typed_ast::TypeId>> = HashMap::new();
        for def in self.type_registry.get_all_types() {
            names.entry(def.name).or_default().push(def.id);
        }
        let spelled = |this: &Self, id| {
            this.convert_type(&Type::Named {
                id,
                type_args: vec![],
                const_args: vec![],
                variance: vec![],
                nullability: zyntax_typed_ast::type_registry::NullabilityKind::NonNull,
            })
        };
        for id in exact {
            let Some(def) = self.type_registry.get_type_by_id(id) else {
                continue;
            };
            let ty = spelled(self, id);
            let alone = names.get(&def.name).is_some_and(|ids| {
                ids.iter()
                    .all(|&other| other == id || spelled(self, other) == ty)
            });
            if !alone {
                continue;
            }
            self.module.types.entry(id).or_insert(ty);
        }
    }

    /// Whether a prelowered module already holds this function's body. A
    /// body is lowered for such a name only when the module holds a
    /// declaration without one: the module then calls whatever the
    /// program defines under the name.
    fn is_prelowered(&self, name: InternedString) -> bool {
        !self.config.prelowered.is_empty()
            && name.resolve_global().is_some_and(|name| {
                self.config
                    .prelowered
                    .iter()
                    .any(|m| m.has_body_named(&name))
            })
    }

    /// Bring prelowered state and types into the module. Private string
    /// literals follow the bodies that use them when those bodies are
    /// adopted eagerly. Functions follow as they are reached: see
    /// [`Self::adopt_prelowered_reached`] and
    /// [`Self::adopt_all_prelowered`].
    fn adopt_prelowered(&mut self) {
        for prelowered in &self.config.prelowered {
            let follow_literals = self.wanted.is_some();
            let mut globals = Vec::new();
            prelowered.for_each_global(|id, private_literal| {
                if !(self.config.linked.contains(&id) || follow_literals && private_literal) {
                    globals.push(id);
                }
            });
            for id in globals {
                let Some(global) = prelowered.global(id) else {
                    continue;
                };
                let mut global = global.clone();
                global.error_flag |= self.config.error_flag_global == Some(global.name);
                self.module.globals.insert(id, global);
            }
            for (id, ty) in &prelowered.outline().types {
                self.module.types.entry(*id).or_insert_with(|| ty.clone());
            }
        }
    }

    /// Every prelowered function, for a program with no entry point:
    /// a host may call any of them.
    fn adopt_all_prelowered(&mut self) {
        for prelowered in &self.config.prelowered {
            for (id, global) in prelowered.globals() {
                if !self.config.linked.contains(&id) {
                    let global = self
                        .module
                        .globals
                        .entry(id)
                        .or_insert_with(|| global.clone());
                    global.error_flag |= self.config.error_flag_global == Some(global.name);
                }
            }
            if self.config.defer_prelowered_bodies {
                let mut functions = Vec::new();
                prelowered.for_each_function(|_, id, has_body| {
                    functions.push((id, has_body));
                });
                for (id, has_body) in functions {
                    if self.config.linked.contains(&id) {
                        continue;
                    }
                    let Some(signature) = prelowered.signature(id) else {
                        continue;
                    };
                    if !signature.signature.type_params.is_empty()
                        || !signature.signature.const_params.is_empty()
                    {
                        if let Some(function) = prelowered.function(id) {
                            self.module.functions.insert(id, function);
                        }
                        continue;
                    }
                    let mut function = signature.clone();
                    function.attributes.deferred |= has_body;
                    self.module.functions.insert(id, function);
                    if has_body {
                        self.deferred_prelowered.insert(id, Arc::clone(prelowered));
                    }
                }
                continue;
            }
            for (id, function) in prelowered.functions() {
                if !self.config.linked.contains(&id) {
                    self.module.functions.insert(id, function);
                }
            }
        }
    }

    /// The prelowered functions the module's bodies reach, directly or
    /// through one another, and nothing else: a program calls a little
    /// of a library, and copying the rest in only to drop it again is
    /// what an import would otherwise cost. A round follows the calls
    /// of what arrived since the last one; a body followed once is
    /// never rewritten. Returns whether anything was adopted.
    fn adopt_prelowered_reached(&mut self) -> bool {
        use crate::hir::{HirCallable, HirInstruction};
        if self.config.prelowered.is_empty() {
            return false;
        }
        let targets_of = |function: &crate::hir::HirFunction| -> Vec<crate::hir::HirId> {
            let mut targets = Vec::new();
            targets.extend(function.values.values().filter_map(|v| match v.kind {
                crate::hir::HirValueKind::Global(id) => Some(id),
                _ => None,
            }));
            for block in function.blocks.values() {
                for inst in &block.instructions {
                    match inst {
                        HirInstruction::Call {
                            callee: HirCallable::Function(target) | HirCallable::FuncRef(target),
                            ..
                        } => targets.push(*target),
                        HirInstruction::CreateClosure { function, .. } => targets.push(*function),
                        _ => {}
                    }
                }
            }
            targets
        };
        let mut pending: Vec<crate::hir::HirId> = Vec::new();
        // Host entry points can name a snapshot body without any local caller.
        if let Some(wanted) = &self.wanted {
            pending.extend(
                wanted
                    .iter()
                    .filter_map(|name| self.prelowered_function_id(*name)),
            );
        }
        for (id, function) in &self.module.functions {
            // An extern declaration can be replaced later by a body under
            // the same id (a frontend hook declared by the linked library,
            // for example). Do not call the empty shell followed: its body
            // still has to be scanned when it arrives.
            if function.blocks.is_empty() {
                continue;
            }
            if self.adopt_followed.insert(*id) {
                pending.extend(targets_of(function));
            }
        }
        pending.extend(
            self.config
                .prelowered
                .iter()
                .flat_map(|m| m.host_entered())
                .filter(|id| !self.config.linked.contains(id)),
        );
        for (id, global) in &self.module.globals {
            if self.adopt_followed.insert(*id)
                && let Some(init) = &global.initializer
            {
                crate::dce::collect_vtable_funcs(init, &mut pending);
            }
        }
        let mut adopted = false;
        while let Some(target) = pending.pop() {
            if self.module.functions.contains_key(&target) || self.config.linked.contains(&target) {
                continue;
            }
            if self.module.globals.contains_key(&target) {
                continue;
            }
            if let Some(global) = Self::prelowered_global(&self.config.prelowered, target) {
                self.module.globals.insert(target, global.clone());
                adopted = true;
                continue;
            }
            let Some(m) = self
                .config
                .prelowered
                .iter()
                .position(|module| module.has_function(target))
            else {
                continue;
            };
            let decoding = self.trace_phases.then(web_time::Instant::now);
            let source = Arc::clone(&self.config.prelowered[m]);
            // Specialization needs a template's instructions; concrete callees
            // can remain encoded until execution or native compilation needs them.
            let generic = self.config.defer_prelowered_bodies
                && source.signature(target).is_some_and(|f| {
                    !f.signature.type_params.is_empty() || !f.signature.const_params.is_empty()
                });
            let (function, targets) = if self.config.defer_prelowered_bodies && !generic {
                let Some(mut function) = source.signature(target).cloned() else {
                    continue;
                };
                if !function.is_external {
                    function.attributes.deferred = true;
                    self.deferred_prelowered.insert(target, Arc::clone(&source));
                }
                // The globals the body reads, private literals among them,
                // follow it as they follow a body adopted whole.
                if let Some(refs) = &function.attributes.shell_refs {
                    pending.extend(refs.globals.iter().copied());
                }
                let targets = source.direct_callees(target).unwrap_or_default();
                (function, targets)
            } else {
                let Some(function) = source.function(target) else {
                    continue;
                };
                let targets = targets_of(&function);
                (function, targets)
            };
            self.adopted.0 += 1;
            if let Some(decoding) = decoding {
                self.adopted.1 += decoding.elapsed().as_secs_f64() * 1000.0;
            }
            // A deferred shell has no instructions for
            // `calls_with_nowhere_to_land` to scan. Its split-module
            // directory still tells us every direct callee, so carry those
            // targets into the ordinary owed-body pass. This is especially
            // important for a linked library calling a hook supplied by the
            // program: the hook already has an extern shell in the module,
            // and `pending` alone would skip it as present without asking
            // lowering to build its body.
            if self.config.defer_prelowered_bodies {
                self.owed_targets.extend(targets.iter().copied());
            }
            pending.extend(targets);
            if !function.blocks.is_empty() {
                self.adopt_followed.insert(target);
            }
            self.module.functions.insert(target, function);
            adopted = true;
        }
        adopted
    }

    /// The functions the program can be entered through, once
    /// `lower_program` has run: everything it built of its own, since a
    /// host may call any of those by name, but nothing an import brought
    /// in, which only matters if one of the former reaches it. `None`
    /// when the program named no entry point, so a host may call
    /// anything and nothing may be left out.
    /// The reference types this module allocates with a header word, and
    /// the global each one's descriptor goes in.
    pub fn type_descriptors(&self) -> &[crate::object_header::TypeDescriptor] {
        &self.type_descriptors
    }

    /// Give every header-bearing reference type a descriptor global, 0
    /// until the runtime fills it, and record what a host is told about
    /// the type. A global a linked module already declares is used as it
    /// is.
    fn declare_type_descriptors(&mut self) {
        self.ssa_globals = None;
        use crate::object_header::{
            DescribedField, TypeDescriptor, descriptor_name, field_layout, has_header,
            header_field, qualified_name,
        };
        let defs: Vec<_> = self
            .type_registry
            .get_all_types()
            .filter(|def| {
                has_header(def) && matches!(def.kind, zyntax_typed_ast::TypeKind::Struct { .. })
            })
            .cloned()
            .collect();
        for def in defs {
            let global = descriptor_name(&def);
            let name = InternedString::new_global(&global);
            if !self.symbols.globals.contains_key(&name) {
                let global_def = crate::hir::HirGlobal {
                    id: crate::hir::HirId::new(),
                    name,
                    ty: HirType::I64,
                    initializer: Some(crate::hir::HirConstant::I64(0)),
                    is_const: false,
                    is_thread_local: false,
                    error_flag: false,
                    linkage: crate::hir::Linkage::Internal,
                    visibility: crate::hir::Visibility::Default,
                };
                self.symbols.globals.insert(name, global_def.id);
                self.module.add_global(global_def);
            }
            let types: Vec<HirType> = std::iter::once(header_field())
                .chain(def.fields.iter().map(|f| self.component_type(&f.ty)))
                .collect();
            let (offsets, size) = field_layout(&types);
            let fields = def
                .fields
                .iter()
                .enumerate()
                .map(|(i, f)| DescribedField {
                    name: f.name.resolve_global().unwrap_or_default(),
                    offset: offsets[i + 1],
                    size: crate::ssa::hir_ty_size(&types[i + 1]) as u64,
                    kind: self.field_kind(&f.ty, &types[i + 1]),
                })
                .collect();
            self.type_descriptors.push(TypeDescriptor {
                global,
                name: qualified_name(&def),
                size,
                fields,
            });
        }
    }

    /// How a host reads a field of `ty`, lowered to `hir`.
    fn field_kind(&self, ty: &Type, hir: &HirType) -> crate::object_header::FieldKind {
        use crate::object_header::FieldKind;
        use zyntax_typed_ast::PrimitiveType as P;
        match ty {
            Type::Primitive(P::Bool) => FieldKind::Bool,
            Type::Primitive(P::String) => FieldKind::Str,
            Type::Primitive(P::F32 | P::F64) => FieldKind::Float,
            Type::Primitive(P::U8 | P::U16 | P::U32 | P::U64 | P::U128 | P::USize) => {
                FieldKind::UInt
            }
            Type::Primitive(_) => FieldKind::Int,
            Type::Any | Type::Dynamic => FieldKind::Any,
            Type::Named { id, .. } => match self.type_registry.get_type_by_id(*id) {
                Some(def) if def.metadata.is_reference => {
                    FieldKind::Object(crate::object_header::qualified_name(def))
                }
                _ if matches!(hir, HirType::Ptr(_)) => FieldKind::Pointer,
                _ => FieldKind::Raw,
            },
            Type::Unresolved(name) => match self.type_registry.get_type_by_name(*name) {
                Some(def) if def.metadata.is_reference => {
                    FieldKind::Object(crate::object_header::qualified_name(def))
                }
                _ if matches!(hir, HirType::Ptr(_)) => FieldKind::Pointer,
                _ => FieldKind::Raw,
            },
            _ if matches!(hir, HirType::Ptr(_)) => FieldKind::Pointer,
            _ => FieldKind::Raw,
        }
    }

    pub fn entered_functions(&self) -> Option<Vec<String>> {
        if !self.entered {
            return None;
        }
        if let Some(names) = &self.entered_names {
            return Some(names.clone());
        }
        Some(
            self.module
                .functions
                .values()
                .filter(|f| !self.imported.contains(&f.name))
                .filter_map(|f| f.name.resolve_global())
                .collect(),
        )
    }

    /// Split images that still hold the bodies represented by shells in
    /// the lowered module.
    pub fn deferred_prelowered(
        &self,
    ) -> crate::hir::IdHashMap<crate::hir::HirId, Arc<crate::bytecode::LazyModule>> {
        self.deferred_prelowered.clone()
    }

    /// Display all collected lowering diagnostics using the proper formatter.
    /// Call this after `lower_program` completes.
    pub fn display_diagnostics(&self, program: &zyntax_typed_ast::TypedProgram) {
        let diag = self.diagnostics.borrow();
        if diag.warning_count() > 0 || diag.has_errors() {
            use zyntax_typed_ast::diagnostics::AriadneDiagnosticDisplay;
            use zyntax_typed_ast::source::SourceMap;

            let mut source_map = SourceMap::new();
            for source_file in &program.source_files {
                source_map.add_file(source_file.name.clone(), source_file.content.clone());
            }
            let display = AriadneDiagnosticDisplay::default();
            let output = diag.display_all(&display, &source_map);
            eprint!("{}", output);
        }
    }
}

/// Times consecutive phases, and reads no clock when it is off.
///
/// `web_time` rather than `std::time`, whose `Instant::now` panics on
/// wasm32.
struct PhaseTimer {
    at: Option<web_time::Instant>,
}

impl PhaseTimer {
    fn new(on: bool) -> Self {
        Self {
            at: on.then(web_time::Instant::now),
        }
    }

    fn on(&self) -> bool {
        self.at.is_some()
    }

    /// Milliseconds since the last lap, and start the next one.
    fn lap(&mut self) -> f64 {
        match &mut self.at {
            Some(at) => {
                let ms = at.elapsed().as_secs_f64() * 1000.0;
                *at = web_time::Instant::now();
                ms
            }
            None => 0.0,
        }
    }

    /// Start a lap, discarding what came before it.
    fn mark(&mut self) {
        self.lap();
    }
}

/// A function's name as it is held and as a program spells it: a
/// method's `Type$method` is `Type::method` in a message.
fn spellings(name: InternedString) -> impl Iterator<Item = String> {
    name.resolve_global()
        .into_iter()
        .flat_map(|held| [held.clone(), held.replace('$', "::")])
}

impl AstLowering for LoweringContext {
    fn lower_program(&mut self, program: &mut TypedProgram) -> CompilerResult<HirModule> {
        self.ssa_globals = None;
        crate::module_init::prepare(program);
        if self.config.closed || !self.config.entry_names.is_empty() {
            self.config
                .entry_names
                .extend(program.declarations.iter().filter_map(|d| match &d.node {
                    TypedDeclaration::Function(f) if crate::module_init::is_initializer(f) => {
                        f.name.resolve_global()
                    }
                    _ => None,
                }));
            self.config
                .entry_names
                .extend(self.config.prelowered.iter().flat_map(|m| {
                    m.outline()
                        .initializers
                        .iter()
                        .filter_map(|id| m.signature(*id).and_then(|f| f.name.resolve_global()))
                }));
            self.config.entry_names.sort_unstable();
            self.config.entry_names.dedup();
        }
        // Phase -1: Initialize Copy types from the type registry
        // Types that implement the Copy trait can be duplicated instead of moved
        // Phase timings, behind the same env var the embedder's phase
        // trace uses, so one switch reports the whole front half. The
        // timer reads no clock unless the trace is on.
        let mut phase = PhaseTimer::new(self.trace_phases);
        self.initialize_copy_types();
        let copy_ms = phase.lap();

        // Phase 0: Run type checking and inference (Issue 0 Phase 1)
        // This validates types and performs type inference, reporting any errors
        // Skip type checking if SKIP_TYPE_CHECK env var is set (for debugging)
        if std::env::var("SKIP_TYPE_CHECK").is_err() {
            self.run_type_checking(program)?;
        }
        let typecheck_ms = phase.lap();

        // Phase 0.5: Resolve method call return types
        // This updates MethodCall expression types by looking up trait implementations
        self.resolve_method_call_types(program)?;
        let methods_ms = phase.lap();

        // First pass: collect all declarations
        self.collect_declarations(program)?;
        self.wanted = self.initial_wanted(program);
        self.adopt_prelowered();
        let named_initializers: rustc_hash::FxHashSet<_> = program
            .declarations
            .iter()
            .filter_map(|d| match &d.node {
                TypedDeclaration::Function(f) if crate::module_init::is_initializer(f) => {
                    Some(f.name)
                }
                _ => None,
            })
            .collect();
        let mut seen_initializers: crate::hir::IdHashSet<_> =
            self.module.initializers.iter().copied().collect();
        for source in &self.config.prelowered {
            for id in &source.outline().initializers {
                let named = source
                    .signature(*id)
                    .is_some_and(|f| named_initializers.contains(&f.name));
                if !named && !self.config.linked.contains(id) && seen_initializers.insert(*id) {
                    self.module.initializers.push(*id);
                }
            }
        }
        for declaration in &program.declarations {
            if let TypedDeclaration::Function(f) = &declaration.node
                && crate::module_init::is_initializer(f)
            {
                let id = self.symbols.functions[&f.name];
                if !self.config.linked.contains(&id) && seen_initializers.insert(id) {
                    self.module.initializers.push(id);
                }
            }
        }
        self.declare_type_descriptors();
        let collect_ms = phase.lap();

        // Wrap typed-AST `Call(...)` expressions for fiber defs so
        // their resolved type is `Fiber<T>` (what callers see) rather
        // than the function's declared yield type T. The type checker
        // doesn't know about `is_fiber` and would otherwise leave
        // call.ty = T, which downstream method dispatch (`.next()`)
        // can't dispatch against.
        let returns = &self.symbols.function_return_types;
        let fiber_returns = (self.symbols.fiber_fn_names.iter())
            .filter_map(|name| Some((*name, returns.get(name)?.clone())))
            .collect();
        Self::wrap_fiber_call_types(program, &fiber_returns);

        // Second pass: lower each declaration.
        //
        // An import brings a whole module, and a program calls a little
        // of it. Bodies are built starting from where the program can
        // be entered, then from whatever those bodies turned out to
        // call, until nothing is left owing. What an import brought in
        // and nothing reaches is never built.
        phase.mark();
        self.entered = self.wanted.is_some();
        if self.wanted.is_none() {
            self.adopt_all_prelowered();
        }
        let deferred = self.defer_own_functions(program);

        // Effects first, whatever order the declarations arrive in. A
        // function that declares one resolves the operations it may
        // perform against the effects lowered so far, so an effect
        // lowered after it leaves those calls looking like calls to
        // functions that do not exist. An import appends what it
        // brought to the end of the program, which puts every imported
        // effect after every function that could name it, so a perform
        // of an imported effect never resolved.
        // Globals too: a body reads and writes them by name, so they
        // exist before any body is built.
        for (index, decl) in program.declarations.iter().enumerate() {
            if matches!(
                decl.node,
                TypedDeclaration::Effect(_) | TypedDeclaration::Variable(_)
            ) {
                self.current_decl = index;
                self.lower_declaration(decl)?;
            }
        }
        let mut slowest: Vec<(f64, String)> = Vec::new();
        for (index, decl) in program.declarations.iter().enumerate() {
            if matches!(
                decl.node,
                TypedDeclaration::Effect(_) | TypedDeclaration::Variable(_)
            ) || deferred.contains(&index)
            {
                continue;
            }
            self.current_decl = index;
            let at = phase.on().then(web_time::Instant::now);
            self.lower_declaration(decl)?;
            if let Some(at) = at {
                let ms = at.elapsed().as_secs_f64() * 1000.0;
                if ms > 0.5 {
                    let what = match &decl.node {
                        TypedDeclaration::Function(f) => {
                            format!("fn {}", f.name.resolve_global().unwrap_or_default())
                        }
                        TypedDeclaration::Class(c) => {
                            format!("class {}", c.name.resolve_global().unwrap_or_default())
                        }
                        _ => "other".to_string(),
                    };
                    slowest.push((ms, what));
                }
            }
        }
        let declared_ms = phase.lap();
        if phase.on() && !slowest.is_empty() {
            slowest.sort_by(|a, b| b.0.total_cmp(&a.0));
            for (ms, what) in slowest.iter().take(6) {
                eprintln!("[LOWER-PROGRAM]   {ms:8.2} ms {what}");
            }
        }
        self.lower_until_nothing_is_owed(program)?;

        // `with H { }` post-pass: now that every function (including
        // synthesised handler op fns) is in the module, emit
        // push_handler/pop_handler for each recorded scope. The
        // function is taken out of the module while mutated so
        // `build_op_table` can read the rest of the module freely.
        let bodies_ms = phase.lap();
        if phase.on() {
            eprintln!(
                "[LOWER-PROGRAM] copy_types = {copy_ms:.2}  typecheck = {typecheck_ms:.2}  \
                 method_types = {methods_ms:.2}  collect_decls = {collect_ms:.2}  \
                 declarations = {declared_ms:.2} ms ({}, {} own functions left until \
                 reached, {} never reached)  bodies = {bodies_ms:.2} ms \
                 (adopted {} functions, decoded in {:.2} ms; {} globals)",
                program.declarations.len(),
                deferred.len(),
                self.deferred_own.len(),
                self.adopted.0,
                self.adopted.1,
                self.module.globals.len()
            );
        }

        let pending = std::mem::take(&mut self.pending_with_scopes);
        for (fn_id, scopes) in pending {
            if let Some(mut func) = self.module.functions.swap_remove(&fn_id) {
                self.lower_with_scopes(&mut func, &scopes)?;
                self.module.functions.insert(fn_id, func);
            }
        }

        // Every declared handler gets an op table, whether or not a
        // `with` scope in this module names it: an embedder can push a
        // handler frame around code it drives (a host-resumed fiber),
        // and that push needs the table compiled into the module.
        // Cached, so handlers the scopes above already built are free.
        let handler_names: Vec<_> = self.module.handlers.values().map(|h| h.name).collect();
        for name in handler_names {
            let _ = self.build_op_table(name);
        }

        // New Phase: Lower trait implementations and generate vtables
        self.lower_implementations()?;

        // Third pass: resolve forward references
        self.resolve_references()?;

        // Increment version for hot-reloading
        if self.config.hot_reload {
            self.module.increment_version();
        }

        // What a `mut` or `own` parameter claims is a claim about the
        // caller, so it is checked here, where every call in the module
        // is present. An analysis deciding what may run at once reads
        // those parameters as naming different buffers, and is only
        // entitled to once this has passed.
        if let Some(first) = crate::exclusive_args::check_module(&self.module).first() {
            return Err(crate::CompilerError::Analysis(first.message()));
        }

        // Checked here because only now is every call in the module
        // present, and because every backend is downstream of it.
        self.report_reached_functions_without_a_body()?;
        self.report_calls_with_wrong_arity()?;
        for id in &self.module.initializers {
            if !self.module.functions.contains_key(id) {
                return Err(crate::CompilerError::Analysis(
                    "module initializer has no body".into(),
                ));
            }
        }
        self.record_exact_struct_types();

        // The module leaves the context rather than being copied out;
        // what is still asked of the context afterwards is kept.
        if self.config.closed {
            self.entered_names = Some(self.config.entry_names.clone());
        }
        self.entered_names = self.entered_functions();
        // The literals' globals leave with the module.
        self.string_literals.clear();
        let name = self.module.name;
        Ok(std::mem::replace(&mut self.module, HirModule::new(name)))
    }
}

impl LoweringContext {
    /// Run type checking and inference on the program
    /// This is Issue 0 Phase 1: integrate type inference into lowering
    fn run_type_checking(&mut self, program: &mut TypedProgram) -> CompilerResult<()> {
        use zyntax_typed_ast::type_checker::{TypeCheckOptions, TypeChecker};

        // Create type checker - needs Box<TypeRegistry>
        let registry = Box::new((*self.type_registry).clone());
        let mut type_checker = TypeChecker::with_options(
            registry,
            TypeCheckOptions {
                strict_nulls: false, // Be lenient for now
                strict_functions: false,
                no_implicit_any: false, // Allow Unknown types
                check_unreachable: false,
            },
        );

        // Run type checking (validates and performs internal inference)
        type_checker.check_program(program);

        // Apply resolved types from inference to the AST
        // This propagates Type::Any resolutions back to the AST nodes
        type_checker.apply_inferred_types(program);

        // Check for type errors and display diagnostics
        let diagnostics_collector = type_checker.diagnostics();
        let total_errors = diagnostics_collector.error_count();
        let total_warnings = diagnostics_collector.warning_count();

        // Check if errors include stdlib (prelude/tensor) — known false positives.
        // The stdlib is concatenated into the user's source, so check for import
        // declarations or stdlib/ paths as indicators.
        let has_stdlib = program
            .source_files
            .iter()
            .any(|sf| sf.name.contains("stdlib/"))
            || program
                .declarations
                .iter()
                .any(|d| matches!(&d.node, TypedDeclaration::Import(_)));

        // Display diagnostics using the built-in pretty formatter
        if total_errors > 0 || total_warnings > 0 {
            // If stdlib is included, suppress diagnostic output
            // (these are known false positives from generic/trait type checking)
            if !has_stdlib {
                use zyntax_typed_ast::diagnostics::AriadneDiagnosticDisplay;
                use zyntax_typed_ast::source::SourceMap;
                if std::env::var("ZYNTAX_DEBUG_TYPES").is_ok() {
                    eprintln!("\n=== Type Checking Diagnostics ===");

                    // Create a source map and populate it with source files from the program
                    let mut source_map = SourceMap::new();
                    for source_file in &program.source_files {
                        source_map.add_file(source_file.name.clone(), source_file.content.clone());
                    }
                    let display = AriadneDiagnosticDisplay::default();

                    // Use the built-in pretty formatter
                    let diagnostic_output =
                        diagnostics_collector.display_all(&display, &source_map);
                    eprintln!("{}", diagnostic_output);

                    eprintln!("=================================\n");
                }
            }
        }

        // Suppress error count if stdlib errors (known false positives from generics)
        let (error_count, warning_count) = if has_stdlib {
            (0, 0)
        } else {
            (total_errors, total_warnings)
        };

        // TODO (Issue 0 Phase 2): Make type checking stricter once inference properly modifies AST
        // For now, just warn about errors rather than failing compilation
        if error_count > 0 {
            log::trace!(
                "WARNING: Type checking found {} error(s), {} warning(s) - continuing compilation",
                error_count,
                warning_count
            );

            if std::env::var("ZYNTAX_STRICT_TYPES").is_ok() {
                return Err(crate::CompilerError::Lowering(format!(
                    "Type checking failed with {} error(s), {} warning(s)",
                    error_count, warning_count
                )));
            }
        }

        // Warn about Unknown types (for debugging Issue 0)
        if std::env::var("ZYNTAX_DEBUG_TYPES").is_ok() {
            self.check_for_unknown_types(program);
        }

        Ok(())
    }

    /// Resolve method call return types by looking up trait implementations
    /// This updates MethodCall expressions with Type::Any to have the correct return type
    fn resolve_method_call_types(&mut self, program: &mut TypedProgram) -> CompilerResult<()> {
        use std::collections::HashMap;
        use zyntax_typed_ast::Type;
        use zyntax_typed_ast::TypedExpression;
        use zyntax_typed_ast::typed_ast::TypedDeclaration;

        let function_param_specs = self.collect_declared_function_param_specs(program);

        // Iterate through all declarations and resolve method calls
        for decl in &mut program.declarations {
            match &mut decl.node {
                TypedDeclaration::Function(func) => {
                    if let Some(body) = &mut func.body {
                        let mut var_types = HashMap::new();
                        for param in &func.params {
                            var_types.insert(param.name, param.ty.clone());
                        }
                        self.resolve_method_calls_in_block(
                            body,
                            &mut var_types,
                            &function_param_specs,
                            &func.return_type,
                        )?;
                    }
                }
                _ => {}
            }
        }
        Ok(())
    }

    /// Recursively resolve method calls in a block
    fn resolve_method_calls_in_block(
        &self,
        block: &mut zyntax_typed_ast::TypedBlock,
        var_types: &mut std::collections::HashMap<
            zyntax_typed_ast::InternedString,
            zyntax_typed_ast::Type,
        >,
        function_param_specs: &std::collections::HashMap<
            zyntax_typed_ast::InternedString,
            Vec<CallParamSpec>,
        >,
        function_return_type: &zyntax_typed_ast::Type,
    ) -> CompilerResult<()> {
        for stmt in &mut block.statements {
            self.resolve_method_calls_in_statement(
                stmt,
                var_types,
                function_param_specs,
                function_return_type,
            )?;
        }
        Ok(())
    }

    /// Recursively resolve method calls in a statement
    fn resolve_method_calls_in_statement(
        &self,
        stmt: &mut zyntax_typed_ast::TypedNode<zyntax_typed_ast::typed_ast::TypedStatement>,
        var_types: &mut std::collections::HashMap<
            zyntax_typed_ast::InternedString,
            zyntax_typed_ast::Type,
        >,
        function_param_specs: &std::collections::HashMap<
            zyntax_typed_ast::InternedString,
            Vec<CallParamSpec>,
        >,
        function_return_type: &zyntax_typed_ast::Type,
    ) -> CompilerResult<()> {
        use zyntax_typed_ast::typed_ast::TypedStatement;
        use zyntax_typed_ast::{PrimitiveType, Type};

        match &mut stmt.node {
            TypedStatement::Expression(expr) => {
                self.resolve_method_calls_in_expression(expr, var_types, function_param_specs)?;
            }
            TypedStatement::Let(let_stmt) => {
                if let Some(init) = &mut let_stmt.initializer {
                    self.resolve_method_calls_in_expression(init, var_types, function_param_specs)?;

                    if !matches!(let_stmt.ty, Type::Any | Type::Unknown) {
                        if let Some(converted) =
                            self.try_implicit_from_conversion((**init).clone(), &let_stmt.ty)
                        {
                            *init = Box::new(converted);
                        }
                    }

                    // If the let statement has type Any/Unknown and the initializer has a resolved type, update it
                    let needs_update = matches!(let_stmt.ty, Type::Any | Type::Unknown);
                    let has_resolved = !matches!(init.ty, Type::Any | Type::Unknown);
                    if needs_update && has_resolved {
                        let_stmt.ty = init.ty.clone();
                    }
                    // Register the variable's type for later lookups
                    var_types.insert(let_stmt.name, let_stmt.ty.clone());
                }
            }
            TypedStatement::Return(opt_expr) => {
                if let Some(expr) = opt_expr {
                    self.resolve_method_calls_in_expression(expr, var_types, function_param_specs)?;

                    if !matches!(function_return_type, Type::Any | Type::Unknown)
                        && !matches!(
                            function_return_type,
                            Type::Primitive(zyntax_typed_ast::PrimitiveType::Unit)
                        )
                    {
                        if let Some(converted) = self
                            .try_implicit_from_conversion((**expr).clone(), function_return_type)
                        {
                            *expr = Box::new(converted);
                        }
                    }
                }
            }
            TypedStatement::Yield(expr) => {
                self.resolve_method_calls_in_expression(expr, var_types, function_param_specs)?;
            }
            TypedStatement::If(if_stmt) => {
                self.resolve_method_calls_in_expression(
                    &mut if_stmt.condition,
                    var_types,
                    function_param_specs,
                )?;
                self.resolve_method_calls_in_block(
                    &mut if_stmt.then_block,
                    var_types,
                    function_param_specs,
                    function_return_type,
                )?;
                if let Some(else_block) = &mut if_stmt.else_block {
                    self.resolve_method_calls_in_block(
                        else_block,
                        var_types,
                        function_param_specs,
                        function_return_type,
                    )?;
                }
            }
            TypedStatement::While(while_stmt) => {
                self.resolve_method_calls_in_expression(
                    &mut while_stmt.condition,
                    var_types,
                    function_param_specs,
                )?;
                self.resolve_method_calls_in_block(
                    &mut while_stmt.body,
                    var_types,
                    function_param_specs,
                    function_return_type,
                )?;
            }
            TypedStatement::Block(block) => {
                self.resolve_method_calls_in_block(
                    block,
                    var_types,
                    function_param_specs,
                    function_return_type,
                )?;
            }
            TypedStatement::For(for_stmt) => {
                self.resolve_method_calls_in_expression(
                    &mut for_stmt.iterator,
                    var_types,
                    function_param_specs,
                )?;
                self.resolve_method_calls_in_block(
                    &mut for_stmt.body,
                    var_types,
                    function_param_specs,
                    function_return_type,
                )?;
            }
            TypedStatement::ForCStyle(for_stmt) => {
                if let Some(init) = &mut for_stmt.init {
                    self.resolve_method_calls_in_statement(
                        init,
                        var_types,
                        function_param_specs,
                        function_return_type,
                    )?;
                }
                if let Some(condition) = &mut for_stmt.condition {
                    self.resolve_method_calls_in_expression(
                        condition,
                        var_types,
                        function_param_specs,
                    )?;
                }
                if let Some(update) = &mut for_stmt.update {
                    self.resolve_method_calls_in_expression(
                        update,
                        var_types,
                        function_param_specs,
                    )?;
                }
                self.resolve_method_calls_in_block(
                    &mut for_stmt.body,
                    var_types,
                    function_param_specs,
                    function_return_type,
                )?;
            }
            TypedStatement::Loop(loop_stmt) => match loop_stmt {
                zyntax_typed_ast::typed_ast::TypedLoop::ForEach { iterator, body, .. } => {
                    self.resolve_method_calls_in_expression(
                        iterator,
                        var_types,
                        function_param_specs,
                    )?;
                    self.resolve_method_calls_in_block(
                        body,
                        var_types,
                        function_param_specs,
                        function_return_type,
                    )?;
                }
                zyntax_typed_ast::typed_ast::TypedLoop::ForCStyle {
                    init,
                    condition,
                    update,
                    body,
                } => {
                    if let Some(init_stmt) = init {
                        self.resolve_method_calls_in_statement(
                            init_stmt,
                            var_types,
                            function_param_specs,
                            function_return_type,
                        )?;
                    }
                    if let Some(condition_expr) = condition {
                        self.resolve_method_calls_in_expression(
                            condition_expr,
                            var_types,
                            function_param_specs,
                        )?;
                    }
                    if let Some(update_expr) = update {
                        self.resolve_method_calls_in_expression(
                            update_expr,
                            var_types,
                            function_param_specs,
                        )?;
                    }
                    self.resolve_method_calls_in_block(
                        body,
                        var_types,
                        function_param_specs,
                        function_return_type,
                    )?;
                }
                zyntax_typed_ast::typed_ast::TypedLoop::While { condition, body } => {
                    self.resolve_method_calls_in_expression(
                        condition,
                        var_types,
                        function_param_specs,
                    )?;
                    self.resolve_method_calls_in_block(
                        body,
                        var_types,
                        function_param_specs,
                        function_return_type,
                    )?;
                }
                zyntax_typed_ast::typed_ast::TypedLoop::DoWhile { body, condition } => {
                    self.resolve_method_calls_in_block(
                        body,
                        var_types,
                        function_param_specs,
                        function_return_type,
                    )?;
                    self.resolve_method_calls_in_expression(
                        condition,
                        var_types,
                        function_param_specs,
                    )?;
                }
                zyntax_typed_ast::typed_ast::TypedLoop::Infinite { body } => {
                    self.resolve_method_calls_in_block(
                        body,
                        var_types,
                        function_param_specs,
                        function_return_type,
                    )?;
                }
            },
            TypedStatement::Match(match_stmt) => {
                self.resolve_method_calls_in_expression(
                    &mut match_stmt.scrutinee,
                    var_types,
                    function_param_specs,
                )?;
                for arm in &mut match_stmt.arms {
                    if let Some(guard) = &mut arm.guard {
                        self.resolve_method_calls_in_expression(
                            guard,
                            var_types,
                            function_param_specs,
                        )?;
                    }
                    self.resolve_method_calls_in_expression(
                        &mut arm.body,
                        var_types,
                        function_param_specs,
                    )?;
                }
            }
            TypedStatement::Try(try_stmt) => {
                self.resolve_method_calls_in_block(
                    &mut try_stmt.body,
                    var_types,
                    function_param_specs,
                    function_return_type,
                )?;
                for catch in &mut try_stmt.catch_clauses {
                    self.resolve_method_calls_in_block(
                        &mut catch.body,
                        var_types,
                        function_param_specs,
                        function_return_type,
                    )?;
                }
                if let Some(finally_block) = &mut try_stmt.finally_block {
                    self.resolve_method_calls_in_block(
                        finally_block,
                        var_types,
                        function_param_specs,
                        function_return_type,
                    )?;
                }
            }
            TypedStatement::Throw(expr) => {
                self.resolve_method_calls_in_expression(expr, var_types, function_param_specs)?;
            }
            TypedStatement::Break(value) => {
                if let Some(value_expr) = value {
                    self.resolve_method_calls_in_expression(
                        value_expr,
                        var_types,
                        function_param_specs,
                    )?;
                }
            }
            TypedStatement::LetPattern(let_pattern) => {
                self.resolve_method_calls_in_expression(
                    &mut let_pattern.initializer,
                    var_types,
                    function_param_specs,
                )?;
                // The names no longer have the types they had before.
                let mut names = indexmap::IndexSet::new();
                crate::ssa::pattern_names(&let_pattern.pattern, &mut names);
                for name in names {
                    var_types.remove(&name);
                }
            }
            TypedStatement::Coroutine(coroutine) => {
                self.resolve_method_calls_in_expression(
                    &mut coroutine.body,
                    var_types,
                    function_param_specs,
                )?;
                for param in &mut coroutine.params {
                    self.resolve_method_calls_in_expression(
                        param,
                        var_types,
                        function_param_specs,
                    )?;
                }
            }
            TypedStatement::Defer(defer_stmt) => {
                self.resolve_method_calls_in_expression(
                    &mut defer_stmt.body,
                    var_types,
                    function_param_specs,
                )?;
            }
            TypedStatement::Select(select_stmt) => {
                for arm in &mut select_stmt.arms {
                    match &mut arm.operation {
                        zyntax_typed_ast::typed_ast::TypedSelectOperation::Receive {
                            channel,
                            pattern: _,
                        } => {
                            self.resolve_method_calls_in_expression(
                                channel,
                                var_types,
                                function_param_specs,
                            )?;
                        }
                        zyntax_typed_ast::typed_ast::TypedSelectOperation::Send {
                            channel,
                            value,
                        } => {
                            self.resolve_method_calls_in_expression(
                                channel,
                                var_types,
                                function_param_specs,
                            )?;
                            self.resolve_method_calls_in_expression(
                                value,
                                var_types,
                                function_param_specs,
                            )?;
                        }
                        zyntax_typed_ast::typed_ast::TypedSelectOperation::Timeout { duration } => {
                            self.resolve_method_calls_in_expression(
                                duration,
                                var_types,
                                function_param_specs,
                            )?;
                        }
                    }
                    self.resolve_method_calls_in_block(
                        &mut arm.body,
                        var_types,
                        function_param_specs,
                        function_return_type,
                    )?;
                }
                if let Some(default_block) = &mut select_stmt.default {
                    self.resolve_method_calls_in_block(
                        default_block,
                        var_types,
                        function_param_specs,
                        function_return_type,
                    )?;
                }
            }
            TypedStatement::With(with_stmt) => {
                for handler in &mut with_stmt.handlers {
                    for arg in &mut handler.args {
                        self.resolve_method_calls_in_expression(
                            arg,
                            var_types,
                            function_param_specs,
                        )?;
                    }
                }
                self.resolve_method_calls_in_block(
                    &mut with_stmt.body,
                    var_types,
                    function_param_specs,
                    function_return_type,
                )?;
            }
            TypedStatement::Continue | TypedStatement::Label(_) | TypedStatement::Goto(_) => {}
        }
        Ok(())
    }

    /// Recursively resolve method calls in an expression
    fn resolve_method_calls_in_expression(
        &self,
        expr: &mut zyntax_typed_ast::TypedNode<zyntax_typed_ast::TypedExpression>,
        var_types: &std::collections::HashMap<
            zyntax_typed_ast::InternedString,
            zyntax_typed_ast::Type,
        >,
        function_param_specs: &std::collections::HashMap<
            zyntax_typed_ast::InternedString,
            Vec<CallParamSpec>,
        >,
    ) -> CompilerResult<()> {
        use zyntax_typed_ast::{Type, TypedExpression};

        match &mut expr.node {
            TypedExpression::MethodCall(method_call) => {
                // Recursively process receiver and arguments FIRST
                self.resolve_method_calls_in_expression(
                    &mut method_call.receiver,
                    var_types,
                    function_param_specs,
                )?;
                for arg in &mut method_call.positional_args {
                    self.resolve_method_calls_in_expression(arg, var_types, function_param_specs)?;
                }
                for arg in &mut method_call.named_args {
                    self.resolve_method_calls_in_expression(
                        &mut arg.value,
                        var_types,
                        function_param_specs,
                    )?;
                }

                // If the method call has Type::Any or Type::Unknown, resolve it
                // First, get the actual receiver type (may need to look up from var_types)
                if matches!(expr.ty, Type::Any | Type::Unknown) {
                    let receiver_type = if let TypedExpression::Variable(var_name) =
                        &method_call.receiver.node
                    {
                        // First check if this is a type name (static method call like Tensor::arange)
                        if let Some(type_def) = self.type_registry.get_type_by_name(*var_name) {
                            // This is a static method call - look for the method in the type's methods
                            for method in &type_def.methods {
                                if method.name == method_call.method {
                                    expr.ty = method.return_type.clone();
                                    return Ok(());
                                }
                            }
                            // Also check impl blocks for this type
                            for (_trait_id, impls) in self.type_registry.iter_implementations() {
                                for impl_def in impls {
                                    // Check if this impl is for our type (by name comparison for extern types)
                                    let impl_for_this_type = match &impl_def.for_type {
                                        Type::Named { id, .. } => *id == type_def.id,
                                        Type::Extern { name, .. } => *name == *var_name,
                                        Type::Unresolved(name) => *name == *var_name,
                                        _ => false,
                                    };
                                    if impl_for_this_type {
                                        for method in &impl_def.methods {
                                            if method.signature.name == method_call.method {
                                                expr.ty = method.signature.return_type.clone();
                                                return Ok(());
                                            }
                                        }
                                    }
                                }
                            }
                            // Type found but method not found - return type as Named
                            Type::Named {
                                id: type_def.id,
                                type_args: vec![],
                                const_args: vec![],
                                variance: vec![],
                                nullability:
                                    zyntax_typed_ast::type_registry::NullabilityKind::NonNull,
                            }
                        } else {
                            // Not a type name, try looking up as variable
                            var_types
                                .get(var_name)
                                .cloned()
                                .unwrap_or_else(|| method_call.receiver.ty.clone())
                        }
                    } else {
                        method_call.receiver.ty.clone()
                    };

                    if let Type::Named {
                        id: receiver_type_id,
                        ..
                    } = &receiver_type
                    {
                        // Also get the type name for matching extern impls
                        let receiver_type_name = self
                            .type_registry
                            .get_type_by_id(*receiver_type_id)
                            .map(|td| td.name);
                        // Look up the trait implementation
                        for (_trait_id, impls) in self.type_registry.iter_implementations() {
                            for impl_def in impls {
                                let impl_matches = match &impl_def.for_type {
                                    Type::Named {
                                        id: impl_type_id, ..
                                    } => *impl_type_id == *receiver_type_id,
                                    Type::Extern { name, .. } => {
                                        receiver_type_name.map_or(false, |n| n == *name)
                                    }
                                    Type::Unresolved(name) => {
                                        receiver_type_name.map_or(false, |n| n == *name)
                                    }
                                    _ => false,
                                };
                                if impl_matches {
                                    // Find the method in this impl
                                    for method in &impl_def.methods {
                                        if method.signature.name == method_call.method {
                                            expr.ty = method.signature.return_type.clone();
                                            break;
                                        }
                                    }
                                }
                            }
                        }
                        // Also check inherent methods on the type definition (for extern struct methods)
                        if matches!(expr.ty, Type::Any | Type::Unknown) {
                            if let Some(type_def) =
                                self.type_registry.get_type_by_id(*receiver_type_id)
                            {
                                for method in &type_def.methods {
                                    if method.name == method_call.method {
                                        expr.ty = method.return_type.clone();
                                        break;
                                    }
                                }
                            }
                        }
                    } else if let Type::Extern {
                        name: extern_name, ..
                    } = &receiver_type
                    {
                        // Look up methods in impl blocks for extern types (e.g., Tensor)
                        // This enables chained method calls like t.reshape([2,3]).transpose()
                        for (_trait_id, impls) in self.type_registry.iter_implementations() {
                            for impl_def in impls {
                                let impl_for_this_extern = match &impl_def.for_type {
                                    Type::Extern { name, .. } => name == extern_name,
                                    Type::Unresolved(name) => name == extern_name,
                                    _ => false,
                                };
                                if impl_for_this_extern {
                                    for method in &impl_def.methods {
                                        if method.signature.name == method_call.method {
                                            expr.ty = method.signature.return_type.clone();
                                            break;
                                        }
                                    }
                                }
                            }
                        }
                        // Also check inherent methods on the type definition
                        if matches!(expr.ty, Type::Any | Type::Unknown) {
                            if let Some(type_def) =
                                self.type_registry.get_type_by_name(*extern_name)
                            {
                                for method in &type_def.methods {
                                    if method.name == method_call.method {
                                        expr.ty = method.return_type.clone();
                                        break;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            TypedExpression::Call(call) => {
                let mut associated_param_specs: Option<Vec<CallParamSpec>> = None;

                // Check if this is an associated function call (Type::method syntax)
                // First check for Path expressions (Tensor::arange parsed as Path)
                if let TypedExpression::Path(path) = &call.callee.node {
                    if path.segments.len() == 2 {
                        let type_name_interned = path.segments[0];
                        let method_name_interned = path.segments[1];
                        let type_name = type_name_interned.resolve_global().unwrap_or_default();
                        let method_name = method_name_interned.resolve_global().unwrap_or_default();

                        // Look up the type and find the method return type
                        if let Some(type_def) =
                            self.type_registry.get_type_by_name(type_name_interned)
                        {
                            // First check inherent methods on the type
                            for method in &type_def.methods {
                                if method.name == method_name_interned {
                                    // Found it! Set the Call expression's return type
                                    expr.ty = method.return_type.clone();
                                    associated_param_specs =
                                        Some(self.param_specs_from_method_sig(method));
                                    break;
                                }
                            }

                            // If not found in inherent methods, check impl blocks
                            if matches!(expr.ty, Type::Any | Type::Unknown) {
                                for (_trait_id, impls) in self.type_registry.iter_implementations()
                                {
                                    for impl_def in impls {
                                        let impl_for_this_type = match &impl_def.for_type {
                                            Type::Named { id, .. } => *id == type_def.id,
                                            Type::Extern { name, .. } => {
                                                *name == type_name_interned
                                            }
                                            Type::Unresolved(name) => *name == type_name_interned,
                                            _ => false,
                                        };
                                        if impl_for_this_type {
                                            for method in &impl_def.methods {
                                                if method.signature.name == method_name_interned {
                                                    expr.ty = method.signature.return_type.clone();
                                                    associated_param_specs =
                                                        Some(self.param_specs_from_method_sig(
                                                            &method.signature,
                                                        ));
                                                    break;
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }

                        // Also try to resolve the mangled name
                        if let Some(mangled_name) =
                            self.resolve_associated_function_to_mangled(&type_name, &method_name)
                        {
                            // Replace the Path with the mangled Variable name
                            let mangled_interned = InternedString::new_global(&mangled_name);
                            call.callee.node = TypedExpression::Variable(mangled_interned);
                        }
                    }
                }
                // Also check for Variable with "::" in name (fallback for other parsing)
                else if let TypedExpression::Variable(func_name) = &call.callee.node {
                    let func_name_str = func_name.resolve_global().or_else(|| {
                        let arena = self.arena.lock().unwrap();
                        arena.resolve_string(*func_name).map(|s| s.to_string())
                    });

                    if let Some(name_str) = func_name_str {
                        // Check if this looks like an associated function call (contains ::)
                        if name_str.contains("::") {
                            // Parse Type::method
                            let parts: Vec<&str> = name_str.split("::").collect();
                            if parts.len() == 2 {
                                let type_name = parts[0];
                                let method_name = parts[1];

                                // Look up the type and find the trait impl
                                if let Some(mangled_name) = self
                                    .resolve_associated_function_to_mangled(type_name, method_name)
                                {
                                    // Replace the Variable with the mangled name
                                    let mangled_interned =
                                        InternedString::new_global(&mangled_name);
                                    call.callee.node = TypedExpression::Variable(mangled_interned);
                                }
                            }
                        }
                    }
                }

                self.resolve_method_calls_in_expression(
                    &mut call.callee,
                    var_types,
                    function_param_specs,
                )?;
                for arg in &mut call.positional_args {
                    self.resolve_method_calls_in_expression(arg, var_types, function_param_specs)?;
                }
                for arg in &mut call.named_args {
                    self.resolve_method_calls_in_expression(
                        &mut arg.value,
                        var_types,
                        function_param_specs,
                    )?;
                }

                let expected_params = if let Some(params) = associated_param_specs {
                    Some(params)
                } else if let TypedExpression::Variable(callee_name) = &call.callee.node {
                    function_param_specs.get(callee_name).cloned()
                } else {
                    None
                };

                if let Some(params) = expected_params {
                    self.apply_implicit_from_to_call_args(
                        &mut call.positional_args,
                        &mut call.named_args,
                        &params,
                    );
                }
            }
            TypedExpression::Binary(binary) => {
                self.resolve_method_calls_in_expression(
                    &mut binary.left,
                    var_types,
                    function_param_specs,
                )?;
                self.resolve_method_calls_in_expression(
                    &mut binary.right,
                    var_types,
                    function_param_specs,
                )?;

                if matches!(binary.op, zyntax_typed_ast::BinaryOp::Assign)
                    || Self::supports_rhs_implicit_conversion(binary.op)
                {
                    if let Some(converted) =
                        self.try_implicit_from_conversion((*binary.right).clone(), &binary.left.ty)
                    {
                        binary.right = Box::new(converted);
                    }
                }
            }
            TypedExpression::Unary(unary) => {
                self.resolve_method_calls_in_expression(
                    &mut unary.operand,
                    var_types,
                    function_param_specs,
                )?;
            }
            TypedExpression::Field(field_access) => {
                self.resolve_method_calls_in_expression(
                    &mut field_access.object,
                    var_types,
                    function_param_specs,
                )?;
            }
            TypedExpression::Struct(struct_lit) => {
                for field in &mut struct_lit.fields {
                    self.resolve_method_calls_in_expression(
                        &mut field.value,
                        var_types,
                        function_param_specs,
                    )?;
                }
            }
            TypedExpression::Variable(_var_name) => {
                // Variable types are looked up from var_types when needed (see MethodCall case above)
            }
            // Everything below carries an expression without deciding
            // anything about it, and a call nested in one still has to
            // be visited.
            TypedExpression::Cast(cast) => {
                self.resolve_method_calls_in_expression(
                    &mut cast.expr,
                    var_types,
                    function_param_specs,
                )?;
            }
            TypedExpression::Index(index) => {
                self.resolve_method_calls_in_expression(
                    &mut index.object,
                    var_types,
                    function_param_specs,
                )?;
                self.resolve_method_calls_in_expression(
                    &mut index.index,
                    var_types,
                    function_param_specs,
                )?;
            }
            TypedExpression::Tuple(elems) | TypedExpression::Array(elems) => {
                for e in elems {
                    self.resolve_method_calls_in_expression(e, var_types, function_param_specs)?;
                }
            }
            TypedExpression::Reference(reference) => {
                self.resolve_method_calls_in_expression(
                    &mut reference.expr,
                    var_types,
                    function_param_specs,
                )?;
            }
            TypedExpression::Dereference(inner)
            | TypedExpression::Await(inner)
            | TypedExpression::Try(inner) => {
                self.resolve_method_calls_in_expression(inner, var_types, function_param_specs)?;
            }
            TypedExpression::If(if_expr) => {
                self.resolve_method_calls_in_expression(
                    &mut if_expr.condition,
                    var_types,
                    function_param_specs,
                )?;
                self.resolve_method_calls_in_expression(
                    &mut if_expr.then_branch,
                    var_types,
                    function_param_specs,
                )?;
                self.resolve_method_calls_in_expression(
                    &mut if_expr.else_branch,
                    var_types,
                    function_param_specs,
                )?;
            }
            _ => {}
        }

        Ok(())
    }

    fn collect_declared_function_param_specs(
        &self,
        program: &TypedProgram,
    ) -> std::collections::HashMap<InternedString, Vec<CallParamSpec>> {
        use zyntax_typed_ast::typed_ast::TypedDeclaration;

        let mut specs = std::collections::HashMap::new();
        for decl in &program.declarations {
            if let TypedDeclaration::Function(func) = &decl.node {
                let params = func
                    .params
                    .iter()
                    .map(|p| CallParamSpec {
                        name: p.name,
                        ty: p.ty.clone(),
                    })
                    .collect();
                specs.insert(func.name, params);
            }
        }
        specs
    }

    fn param_specs_from_method_sig(
        &self,
        method: &zyntax_typed_ast::type_registry::MethodSig,
    ) -> Vec<CallParamSpec> {
        method
            .params
            .iter()
            .filter(|p| !p.is_self)
            .map(|p| CallParamSpec {
                name: p.name,
                ty: p.ty.clone(),
            })
            .collect()
    }

    fn apply_implicit_from_to_call_args(
        &self,
        positional_args: &mut Vec<zyntax_typed_ast::TypedNode<zyntax_typed_ast::TypedExpression>>,
        named_args: &mut Vec<zyntax_typed_ast::typed_ast::TypedNamedArg>,
        expected_params: &[CallParamSpec],
    ) {
        for (arg, expected) in positional_args.iter_mut().zip(expected_params.iter()) {
            if let Some(converted) = self.try_implicit_from_conversion(arg.clone(), &expected.ty) {
                *arg = converted;
            }
        }

        for named in named_args.iter_mut() {
            if let Some(expected) = expected_params.iter().find(|p| p.name == named.name) {
                if let Some(converted) =
                    self.try_implicit_from_conversion((*named.value).clone(), &expected.ty)
                {
                    named.value = Box::new(converted);
                }
            }
        }
    }

    fn supports_rhs_implicit_conversion(op: zyntax_typed_ast::BinaryOp) -> bool {
        matches!(
            op,
            zyntax_typed_ast::BinaryOp::Add
                | zyntax_typed_ast::BinaryOp::Sub
                | zyntax_typed_ast::BinaryOp::Mul
                | zyntax_typed_ast::BinaryOp::MatMul
                | zyntax_typed_ast::BinaryOp::Div
                | zyntax_typed_ast::BinaryOp::Rem
                | zyntax_typed_ast::BinaryOp::Eq
                | zyntax_typed_ast::BinaryOp::Ne
                | zyntax_typed_ast::BinaryOp::Lt
                | zyntax_typed_ast::BinaryOp::Le
                | zyntax_typed_ast::BinaryOp::Gt
                | zyntax_typed_ast::BinaryOp::Ge
                | zyntax_typed_ast::BinaryOp::BitAnd
                | zyntax_typed_ast::BinaryOp::BitOr
                | zyntax_typed_ast::BinaryOp::BitXor
                | zyntax_typed_ast::BinaryOp::Shl
                | zyntax_typed_ast::BinaryOp::Shr
        )
    }

    /// Debug helper: check for Unknown types in the program
    fn check_for_unknown_types(&self, program: &TypedProgram) {
        if std::env::var("ZYNTAX_DEBUG_TYPES").is_err() {
            return;
        }
        use zyntax_typed_ast::Type;

        let mut unknown_count = 0;
        let mut func_count = 0;

        for decl in &program.declarations {
            if let zyntax_typed_ast::TypedDeclaration::Function(func) = &decl.node {
                func_count += 1;

                if matches!(func.return_type, Type::Unknown) {
                    eprintln!("  - Function has Unknown return type");
                    unknown_count += 1;
                }

                for param in &func.params {
                    if matches!(param.ty, Type::Unknown) {
                        eprintln!("  - Parameter has Unknown type");
                        unknown_count += 1;
                    }
                }
            }
        }

        if unknown_count > 0 {
            eprintln!(
                "\n[ZYNTAX_DEBUG_TYPES] Found {} Unknown types in {} functions",
                unknown_count, func_count
            );
        }
    }

    /// Collect all declarations for forward references
    fn collect_declarations(&mut self, program: &TypedProgram) -> CompilerResult<()> {
        for decl in &program.declarations {
            match &decl.node {
                TypedDeclaration::Function(func) => {
                    let func_id = self.function_id_for(func.name);
                    // Imported modules are merged into the program
                    // before this runs, so two of them declaring the
                    // same name arrive as two declarations and the
                    // second silently takes the name. Which one a call
                    // then means is decided by declaration order and
                    // nothing else. Saying so is not a fix, but it is
                    // the difference between a wrong call and an
                    // invisible one.
                    let has_body = !func.is_external && func.body.is_some();
                    // An `extern def` sharing a name with something this
                    // program defines is a declaration of a different thing
                    // that happens to be spelled the same. It must not take
                    // the name away from the body already collected, or the
                    // call reaches a stub instead of the definition.
                    let keeps_body = !has_body && self.symbols.body_fn_names.contains(&func.name);
                    if has_body {
                        Arc::make_mut(&mut self.symbols.body_fn_names).insert(func.name);
                    }
                    // Two modules that declare one runtime symbol under one
                    // name agree, so there is nothing to tell of.
                    let same_symbol = func.is_external
                        && !self.symbols.body_fn_names.contains(&func.name)
                        && self
                            .symbols
                            .extern_link_names
                            .get(&func.name)
                            .map(String::as_str)
                            == func.link_name.and_then(|link| link.as_str());
                    let displaced = if keeps_body {
                        self.symbols.functions.get(&func.name).copied()
                    } else {
                        Arc::make_mut(&mut self.symbols.functions).insert(func.name, func_id)
                    };
                    if displaced.is_some() && !same_symbol {
                        let where_from = |module: Option<zyntax_typed_ast::InternedString>| {
                            module
                                .and_then(|m| m.resolve_global())
                                .unwrap_or_else(|| "this program".to_string())
                        };
                        log::warn!(
                            "'{}' is declared in {} and again in {}; calls to it reach the last \
                             one declared",
                            func.name.resolve_global().unwrap_or_default(),
                            where_from(self.declared_in.get(&func.name).copied().flatten()),
                            where_from(func.module),
                        );
                    }
                    self.declared_in.insert(func.name, func.module);
                    if func.is_fiber {
                        Arc::make_mut(&mut self.symbols.fiber_fn_names).insert(func.name);
                    }
                    // An extern's link name is known before any body is
                    // lowered, so a call site earlier in the program than
                    // the declaration still knows it is calling a symbol.
                    if func.is_external && !keeps_body {
                        if let Some(link_name) = func.link_name {
                            Arc::make_mut(&mut self.symbols.extern_link_names).insert(
                                func.name,
                                link_name
                                    .resolve_global()
                                    .unwrap_or_else(|| link_name.to_string()),
                            );
                        }
                    }
                    // Record return type for call-site type resolution. A
                    // declaration with no stated return type gets one from
                    // its body — the same type the signature is built from,
                    // so caller and callee cannot disagree.
                    let effective_return_type = crate::return_infer::effective_return_type(func);
                    // `fiber def NAME(): T` declares T as the body's
                    // yield type. Callers see `Fiber<T>` — wrap here
                    // so the type checker, call-site type
                    // resolution, and method dispatch all reason
                    // about the call result as the first-class
                    // `Type::Fiber(T)` variant.
                    let publicly_visible_return = if func.is_fiber {
                        zyntax_typed_ast::Type::Fiber(Box::new(effective_return_type))
                    } else {
                        effective_return_type
                    };
                    // Same rule as the symbol itself: an extern sharing
                    // the name does not get to describe the signature the
                    // call site coerces its arguments to.
                    if !keeps_body {
                        Arc::make_mut(&mut self.symbols.function_return_types)
                            .insert(func.name, publicly_visible_return);
                        Arc::make_mut(&mut self.symbols.function_param_types).insert(
                            func.name,
                            func.params.iter().map(|p| p.ty.clone()).collect(),
                        );
                        // Record default parameter info for functions with
                        // optional params
                        if func.params.iter().any(|p| p.default_value.is_some()) {
                            Arc::make_mut(&mut self.symbols.function_default_params)
                                .insert(func.name, func.params.clone());
                        }
                    }
                }

                TypedDeclaration::Class(class_decl) => {
                    // Pre-register class methods in symbol table
                    for method in &class_decl.methods {
                        // Methods become mangled names: ClassName_methodName
                        let mangled_name = self.mangle_method_name(class_decl.name, method.name);
                        let method_id = self.function_id_for(mangled_name);
                        Arc::make_mut(&mut self.symbols.functions).insert(mangled_name, method_id);
                    }

                    // Pre-register constructors
                    for (i, _ctor) in class_decl.constructors.iter().enumerate() {
                        // Constructors: ClassName_constructor_N
                        // Use resolve_global() for portability across interner sources
                        let class_name_str = class_decl
                            .name
                            .resolve_global()
                            .unwrap_or_else(|| "UnknownClass".to_string());
                        let mut arena = self.arena.lock().unwrap();
                        let ctor_name =
                            arena.intern_string(&format!("{}_constructor_{}", class_name_str, i));
                        drop(arena);
                        let ctor_id = self.function_id_for(ctor_name);
                        Arc::make_mut(&mut self.symbols.functions).insert(ctor_name, ctor_id);
                    }
                }

                TypedDeclaration::Interface(_trait_decl) => {
                    // NOTE: Trait/interface lowering not yet implemented.
                    // Requires: (1) Trait method table, (2) Vtable generation, (3) Dynamic dispatch infrastructure
                    // WORKAROUND: Skipped (works for code without traits)
                    // FUTURE (v2.0): Implement trait system
                    // Estimated effort: 40-60 hours (major feature - requires runtime support)
                }

                TypedDeclaration::Impl(impl_block) => {
                    // Pre-register impl block methods in symbol table WITH MANGLED NAMES
                    // This must match the mangling done in lower_impl_block

                    // Check if implementing type is extern struct
                    let is_extern_struct =
                        matches!(&impl_block.for_type, zyntax_typed_ast::Type::Extern { .. });

                    // Get the implementing type name
                    let type_name = match &impl_block.for_type {
                        zyntax_typed_ast::Type::Named { id, .. } => {
                            if let Some(type_def) = self.type_registry.get_type_by_id(*id) {
                                type_def.name
                            } else {
                                continue; // Can't resolve type, skip
                            }
                        }
                        zyntax_typed_ast::Type::Unresolved(name) => {
                            if let Some(type_def) = self.type_registry.get_type_by_name(*name) {
                                type_def.name
                            } else {
                                continue; // Can't resolve type, skip
                            }
                        }
                        zyntax_typed_ast::Type::Extern { name, .. } => {
                            // Handle extern types (e.g., Tensor, Vector)
                            if let Some(type_def) = self.type_registry.get_type_by_name(*name) {
                                type_def.name
                            } else {
                                // Try with fresh InternedString in case of arena mismatch
                                let name_str = name.resolve_global().unwrap_or_default();
                                let fresh_name = InternedString::new_global(&name_str);
                                if let Some(type_def) =
                                    self.type_registry.get_type_by_name(fresh_name)
                                {
                                    type_def.name
                                } else {
                                    // For extern struct, use the name directly
                                    *name
                                }
                            }
                        }
                        _ => continue, // Non-named types, skip
                    };

                    // Check if this is an inherent impl (empty trait name)
                    let trait_name_str = impl_block.trait_name.resolve_global().unwrap_or_default();
                    let is_inherent = trait_name_str.is_empty();

                    for method in &impl_block.methods {
                        // Generate mangled name matching lower_impl_block
                        let mangled_name = if is_inherent {
                            let type_name_str = type_name
                                .resolve_global()
                                .unwrap_or_else(|| "UnknownType".to_string());
                            // Strip $ prefix if present (extern struct names have runtime_prefix)
                            let base_type_name =
                                type_name_str.strip_prefix('$').unwrap_or(&type_name_str);
                            let method_name_str = method
                                .name
                                .resolve_global()
                                .unwrap_or_else(|| "unknown_method".to_string());

                            // Use consistent TypeName$method naming for all extern struct methods
                            // ZRTL symbols start with $ (e.g., $Tensor$sum_f32), so no collision
                            InternedString::new_global(&format!(
                                "{}${}",
                                base_type_name, method_name_str
                            ))
                        } else {
                            // Trait method: {TypeName}${TraitName}${method_name}
                            self.mangle_trait_method_name(
                                type_name,
                                impl_block.trait_name,
                                method.name,
                            )
                        };

                        let method_id = self.function_id_for(mangled_name);
                        Arc::make_mut(&mut self.symbols.functions).insert(mangled_name, method_id);
                        // The declared parameter types, so a call site can
                        // know what it is passing into before it lowers the
                        // argument. Only free functions were recorded, which
                        // left a list literal at a method call laid out by
                        // what it infers about itself rather than by the
                        // parameter it is going into.
                        Arc::make_mut(&mut self.symbols.function_param_types).insert(
                            mangled_name,
                            method.params.iter().map(|p| p.ty.clone()).collect(),
                        );
                        // What it returns, where it says so, so a call
                        // lowered before the method knows it as well.
                        if method.body.is_some()
                            && !crate::return_infer::is_unstated(&method.return_type)
                        {
                            let returned = self.method_return_type(
                                &method.return_type,
                                &self.registered_type(&impl_block.for_type),
                            );
                            Arc::make_mut(&mut self.symbols.function_return_types)
                                .insert(mangled_name, returned);
                        }
                    }
                }

                TypedDeclaration::Effect(effect) => {
                    // Pre-register effect in symbol table
                    let effect_id = HirId::new();
                    self.symbols.effects.insert(effect.name, effect_id);
                }

                TypedDeclaration::EffectHandler(handler) => {
                    // Pre-register handler in symbol table
                    let handler_id = HirId::new();
                    self.symbols.handlers.insert(handler.name, handler_id);
                }

                _ => {}
            }
        }

        Ok(())
    }

    /// Walk the typed program and rewrite the `.ty` of every
    /// `Call(callee=Variable(name))` expression where `name` is in
    /// `fiber_returns` so it becomes `Type::Fiber(T)` — wrapping
    /// the function's declared yield type T.
    ///
    /// The type checker doesn't know about `is_fiber`, so it leaves
    /// the call expression typed as the function's declared return
    /// (the yield type). This pass corrects that view AFTER type
    /// checking but BEFORE SSA, so downstream method dispatch
    /// (`f.next()`) sees the receiver as `Fiber<T>` and routes
    /// through `FiberClass` rather than failing as a primitive.
    fn wrap_fiber_call_types(
        program: &mut TypedProgram,
        fiber_returns: &std::collections::HashMap<InternedString, zyntax_typed_ast::Type>,
    ) {
        use zyntax_typed_ast::Type;
        use zyntax_typed_ast::typed_ast::{TypedDeclaration, TypedExpression, TypedStatement};

        fn rewrite_expr(
            node: &mut zyntax_typed_ast::TypedNode<TypedExpression>,
            fns: &std::collections::HashMap<InternedString, Type>,
        ) {
            // Pre-order: rewrite this node, then descend into children.
            if let TypedExpression::Call(call) = &node.node {
                if let TypedExpression::Variable(name) = &call.callee.node {
                    let declared = fns.get(name).or_else(|| {
                        let resolved = name.resolve_global().unwrap_or_default();
                        (!resolved.is_empty())
                            .then(|| fns.get(&InternedString::new_global(&resolved)))
                            .flatten()
                    });
                    if let Some(declared) = declared {
                        // A call no pass gave a type has the declared one.
                        node.ty = match std::mem::take(&mut node.ty) {
                            Type::Any | Type::Unknown => declared.clone(),
                            yielded => Type::Fiber(Box::new(yielded)),
                        };
                    }
                }
            }
            descend_expr(node, fns);
        }

        fn descend_expr(
            node: &mut zyntax_typed_ast::TypedNode<TypedExpression>,
            fns: &std::collections::HashMap<InternedString, Type>,
        ) {
            match &mut node.node {
                TypedExpression::Call(call) => {
                    rewrite_expr(&mut call.callee, fns);
                    for arg in &mut call.positional_args {
                        rewrite_expr(arg, fns);
                    }
                    for named in &mut call.named_args {
                        rewrite_expr(&mut named.value, fns);
                    }
                }
                TypedExpression::MethodCall(mc) => {
                    rewrite_expr(&mut mc.receiver, fns);
                    for arg in &mut mc.positional_args {
                        rewrite_expr(arg, fns);
                    }
                    for named in &mut mc.named_args {
                        rewrite_expr(&mut named.value, fns);
                    }
                }
                TypedExpression::Binary(b) => {
                    rewrite_expr(&mut b.left, fns);
                    rewrite_expr(&mut b.right, fns);
                }
                TypedExpression::Unary(u) => rewrite_expr(&mut u.operand, fns),
                TypedExpression::Field(f) => rewrite_expr(&mut f.object, fns),
                TypedExpression::Index(i) => {
                    rewrite_expr(&mut i.object, fns);
                    rewrite_expr(&mut i.index, fns);
                }
                TypedExpression::Array(elems) => {
                    for e in elems {
                        rewrite_expr(e, fns);
                    }
                }
                TypedExpression::Tuple(elems) => {
                    for e in elems {
                        rewrite_expr(e, fns);
                    }
                }
                TypedExpression::Block(b) => rewrite_block(b, fns),
                TypedExpression::If(if_expr) => {
                    rewrite_expr(&mut if_expr.condition, fns);
                    rewrite_expr(&mut if_expr.then_branch, fns);
                    rewrite_expr(&mut if_expr.else_branch, fns);
                }
                TypedExpression::Match(m) => {
                    rewrite_expr(&mut m.scrutinee, fns);
                    for arm in &mut m.arms {
                        if let Some(g) = &mut arm.guard {
                            rewrite_expr(g, fns);
                        }
                        rewrite_expr(&mut arm.body, fns);
                    }
                }
                TypedExpression::Cast(c) => rewrite_expr(&mut c.expr, fns),
                TypedExpression::Await(inner) => rewrite_expr(inner, fns),
                TypedExpression::Try(inner) => rewrite_expr(inner, fns),
                TypedExpression::Reference(r) => rewrite_expr(&mut r.expr, fns),
                TypedExpression::Dereference(d) => rewrite_expr(d, fns),
                TypedExpression::Range(r) => {
                    if let Some(s) = &mut r.start {
                        rewrite_expr(s, fns);
                    }
                    if let Some(e) = &mut r.end {
                        rewrite_expr(e, fns);
                    }
                }
                TypedExpression::Struct(s) => {
                    for f in &mut s.fields {
                        rewrite_expr(&mut f.value, fns);
                    }
                }
                _ => {} // leaves: Literal, Variable, etc.
            }
        }

        fn rewrite_stmt(
            stmt: &mut zyntax_typed_ast::TypedNode<TypedStatement>,
            fns: &std::collections::HashMap<InternedString, Type>,
        ) {
            match &mut stmt.node {
                TypedStatement::Expression(e) => rewrite_expr(e, fns),
                TypedStatement::Let(let_stmt) => {
                    if let Some(init) = &mut let_stmt.initializer {
                        rewrite_expr(init, fns);
                        // If the initializer is now `Fiber<T>` (the
                        // pre-pass just wrapped a fiber-fn Call),
                        // the let binding's recorded type must
                        // match. The type checker had it as T
                        // (gen's declared return); update to
                        // Fiber<T> so the Let handler in SSA stores
                        // the right thing in `var_typed_ast_types`.
                        if let Type::Fiber(_) = &init.ty {
                            let_stmt.ty = init.ty.clone();
                        }
                    }
                }
                TypedStatement::LetPattern(l) => rewrite_expr(&mut l.initializer, fns),
                TypedStatement::Return(Some(e)) => rewrite_expr(e, fns),
                TypedStatement::Yield(e) => rewrite_expr(e, fns),
                TypedStatement::If(if_stmt) => {
                    rewrite_expr(&mut if_stmt.condition, fns);
                    rewrite_block(&mut if_stmt.then_block, fns);
                    if let Some(else_b) = &mut if_stmt.else_block {
                        rewrite_block(else_b, fns);
                    }
                }
                TypedStatement::While(w) => {
                    rewrite_expr(&mut w.condition, fns);
                    rewrite_block(&mut w.body, fns);
                }
                TypedStatement::For(f) => {
                    rewrite_expr(&mut f.iterator, fns);
                    rewrite_block(&mut f.body, fns);
                }
                TypedStatement::Match(m) => {
                    rewrite_expr(&mut m.scrutinee, fns);
                    for arm in &mut m.arms {
                        rewrite_expr(&mut arm.body, fns);
                    }
                }
                TypedStatement::Block(block) => rewrite_block(block, fns),
                _ => {}
            }
        }

        fn rewrite_block(
            block: &mut zyntax_typed_ast::TypedBlock,
            fns: &std::collections::HashMap<InternedString, Type>,
        ) {
            for stmt in &mut block.statements {
                rewrite_stmt(stmt, fns);
            }
        }

        for decl in &mut program.declarations {
            if let TypedDeclaration::Function(f) = &mut decl.node {
                if let Some(body) = &mut f.body {
                    rewrite_block(body, fiber_returns);
                }
            }
        }
    }

    /// Lower a declaration
    fn lower_declaration(&mut self, decl: &TypedNode<TypedDeclaration>) -> CompilerResult<()> {
        static TIMING: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let timing = *TIMING.get_or_init(|| std::env::var_os("ZYNTAX_TRACE_LOWER_DECLS").is_some());
        let started = timing.then(web_time::Instant::now);
        let result = self.lower_declaration_inner(decl);
        if let Some(started) = started {
            let (kind, name) = match &decl.node {
                TypedDeclaration::Function(f) => {
                    ("function", f.name.resolve_global().unwrap_or_default())
                }
                TypedDeclaration::Class(c) => {
                    ("class", c.name.resolve_global().unwrap_or_default())
                }
                TypedDeclaration::Extern(_) => ("extern", String::new()),
                _ => ("other", String::new()),
            };
            eprintln!(
                "[LOWER-DECL] {:8.3} ms {kind} {name}",
                started.elapsed().as_secs_f64() * 1000.0
            );
        }
        result
    }

    fn lower_declaration_inner(
        &mut self,
        decl: &TypedNode<TypedDeclaration>,
    ) -> CompilerResult<()> {
        match &decl.node {
            TypedDeclaration::Function(func) => {
                // Generic functions are allowed to fail here: their
                // monomorphic instantiations come from call sites
                // via `monomorphize_module`, so failing to lower
                // the original generic decl is benign. Keep the
                // existing swallow-with-trace for that case.
                //
                // Non-generic functions failing is a REAL bug —
                // either in the SSA builder or in the input
                // TypedProgram. The historical code swallowed
                // these too (at `log::trace!`, invisible by
                // default), which hid a function disappearing into
                // an empty success result. Propagate
                // the error instead — the compilation should fail
                // loudly with the underlying SSA/lowering error
                // instead of silently producing a module that's
                // missing one of its functions.
                let is_generic = !func.type_params.is_empty();
                if is_generic {
                    if let Err(e) = self.lower_function(func) {
                        let func_name = func.name.resolve_global().unwrap_or_default();
                        LOWERING_SKIPPED_FUNCTIONS.fetch_add(1, Ordering::Relaxed);
                        log::trace!(
                            "[LOWERING] skipping generic function '{}' \
                             (monomorphic instances emitted at call sites): {:?}",
                            func_name,
                            e,
                        );
                        self.drop_function(func.name, e.to_string());
                    }
                } else if let Err(e) = self.lower_function(func) {
                    let e = self.calls_dropped(e);
                    // Two error classes from lower_function:
                    //
                    //   * `CompilerError::Analysis(...)` — the body
                    //     is structurally well-formed but uses a
                    //     construct in a way the analyser rejects
                    //     (`yield` outside `compute`, await inside
                    //     a non-async fn, …). Skip the function,
                    //     warn, and continue: the rest of the
                    //     module is still useful and the surface
                    //     semantic test (`functions.is_empty()`)
                    //     catches that this specific fn didn't
                    //     export.
                    //
                    //   * Everything else (`Lowering`, `Backend`,
                    //     `Optimization`) — propagate. These point
                    //     at SSA-builder bugs or genuinely
                    //     malformed input (a function silently
                    //     dropping). Surfacing
                    //     them is what turned a confusing
                    //     "Function not found: render_view" into
                    //     an actionable lowering error.
                    let func_name = func.name.resolve_global().unwrap_or_default();
                    if matches!(e, crate::CompilerError::Analysis(_)) {
                        LOWERING_SKIPPED_FUNCTIONS.fetch_add(1, Ordering::Relaxed);
                        log::warn!(
                            "[LOWERING] skipping function '{}' due to analysis error: {}",
                            func_name,
                            e,
                        );
                        if std::env::var("ZYNTAX_TRACE_LOWERING_DROP").is_ok() {
                            eprintln!("[LOWERING-DROP] '{func_name}': {e}");
                        }
                        self.drop_function(func.name, e.to_string());
                    } else {
                        return Err(e);
                    }
                }
            }

            TypedDeclaration::Variable(var) => {
                self.lower_global_variable(var)?;
            }

            TypedDeclaration::Import(import) => {
                self.lower_import(import)?;
            }

            TypedDeclaration::Class(class_decl) => {
                self.lower_class(class_decl)?;
            }

            TypedDeclaration::Enum(enum_decl) => {
                self.lower_enum(enum_decl)?;
            }

            TypedDeclaration::Impl(impl_block) => {
                // A handler-scoping annotation never applied any scoping,
                // and the catch below would turn that rejection into a
                // method that merely went missing. Reject it here, where
                // the error still reaches the caller.
                for method in &impl_block.methods {
                    if method
                        .annotations
                        .iter()
                        .any(|a| a.name.as_str() == Some("with"))
                    {
                        return Err(crate::CompilerError::Lowering(format!(
                            "a handler-scoping annotation on `{}` is no longer supported (it \
                             never applied handler scoping — silently a no-op). Scope the \
                             handler over the code that performs the effect with a \
                             handler-scoping region instead.",
                            method.name.resolve_global().unwrap_or_default()
                        )));
                    }
                }
                // Catch and warn about impl block failures - complex generics may fail
                // but we shouldn't fail the entire compilation for unused code
                if let Err(e) = self.lower_impl_block(impl_block) {
                    let trait_name = impl_block.trait_name.resolve_global().unwrap_or_default();
                    let type_name = match &impl_block.for_type {
                        zyntax_typed_ast::Type::Named { id, .. } => self
                            .type_registry
                            .get_type_by_id(*id)
                            .map(|t| t.name.resolve_global().unwrap_or_default())
                            .unwrap_or_else(|| format!("{:?}", id)),
                        _ => format!("{:?}", impl_block.for_type),
                    };
                    log::trace!(
                        "[LOWERING WARN] Skipping impl {} for {}: {:?}",
                        trait_name,
                        type_name,
                        e
                    );
                }
            }

            TypedDeclaration::Effect(effect) => {
                self.lower_effect(effect)?;
            }

            TypedDeclaration::EffectHandler(handler) => {
                self.lower_effect_handler(handler)?;
            }

            _ => {
                // NOTE: Other declaration types not yet lowered.
                // Includes: TypeAlias, Interface (trait lowering), etc.
                // Most type declarations are handled during type conversion, not as standalone declarations.
                //
                // WORKAROUND: Skipped (types registered on-demand during usage)
                // FUTURE (v2.0): Add explicit lowering for type declarations
                // Estimated effort: Interface/trait lowering ~40-60 hours
            }
        }

        Ok(())
    }

    /// Whether this function's body has to be built now.
    ///
    /// A function an import brought in is built only once something
    /// reaches it. Anything the program itself declares is built
    /// regardless: a host can call it by name, a handler's operations
    /// are entered through an effect rather than a call, and a fiber's
    /// body is entered by the scheduler. None of those appear as a call
    /// site, so none of them can be discovered by following calls. A
    /// closed program's own functions that can only be called are held
    /// back before this, by [`Self::defer_own_functions`].
    fn should_lower(&mut self, func: &TypedFunction) -> bool {
        let Some(wanted) = self.wanted.as_ref() else {
            return true;
        };
        // Declared by the program rather than brought in by an import.
        if func.module.is_none() {
            return true;
        }
        if wanted.contains(&func.name) {
            return true;
        }
        self.skipped_at.insert(func.name, self.current_decl);
        false
    }

    /// The declarations of a closed program's own functions to leave
    /// for [`Self::lower_until_nothing_is_owed`], by index.
    ///
    /// The host enters a closed program only through its entry points,
    /// so an own function is reached only by a built body calling it or
    /// taking its address: a record, a closure, a dispatch table or a
    /// library's call to a hook the program defines. Each is built when
    /// the first of those appears. Kept are the entry points and what
    /// is entered some other way or does work at lowering: externs and
    /// bodiless declarations, fiber and async bodies, generics,
    /// functions with effects or handlers, and a name given two bodies,
    /// whose meaning depends on the order its declarations are built.
    ///
    /// `ZYNTAX_DISABLE_REACH_LOWERING=1` builds every own function up
    /// front, as for an open program; safe to run with.
    fn defer_own_functions(&mut self, program: &TypedProgram) -> std::collections::HashSet<usize> {
        let mut deferred = std::collections::HashSet::new();
        let Some(wanted) = self.wanted.as_ref() else {
            return deferred;
        };
        if !self.config.closed || std::env::var_os("ZYNTAX_DISABLE_REACH_LOWERING").is_some() {
            return deferred;
        }
        // Only bodies count: a body beside a bodiless declaration of its
        // name, as a hook the program defines for a library's extern, has
        // one meaning, and the extern stands for it until it is built.
        let mut seen = std::collections::HashSet::new();
        let mut twice = std::collections::HashSet::new();
        for decl in &program.declarations {
            if let TypedDeclaration::Function(f) = &decl.node
                && f.body.is_some()
                && !seen.insert(f.name)
            {
                twice.insert(f.name);
            }
        }
        for (index, decl) in program.declarations.iter().enumerate() {
            let TypedDeclaration::Function(f) = &decl.node else {
                continue;
            };
            let kept = f.module.is_some()
                || f.is_external
                || f.body.is_none()
                || f.is_fiber
                || f.is_async
                || !f.type_params.is_empty()
                || !f.effects.is_empty()
                || !f.with_handlers.is_empty()
                || wanted.contains(&f.name)
                || twice.contains(&f.name)
                || self.is_prelowered(f.name);
            if kept {
                continue;
            }
            self.skipped_at.insert(f.name, index);
            self.deferred_own.insert(f.name);
            deferred.insert(index);
        }
        deferred
    }

    /// The names lowering starts from, or `None` to build everything.
    ///
    /// Building only what is reached needs somewhere to start. A host
    /// that never said where a program begins can call anything, so
    /// nothing may be skipped. Neither may anything be skipped when the
    /// named entry points are not among the declarations, which is what
    /// happens when a host compiles a module to call into piecemeal.
    fn initial_wanted(
        &self,
        program: &TypedProgram,
    ) -> Option<std::collections::HashSet<InternedString>> {
        if self.config.entry_names.is_empty() {
            return self.config.closed.then(Default::default);
        }
        // An escape hatch for deciding whether a miscompile is this.
        if std::env::var_os("ZYNTAX_LOWER_ALL").is_some() {
            return None;
        }
        let mut roots = std::collections::HashSet::new();
        for name in &self.config.entry_names {
            roots.insert(InternedString::new_global(name));
        }
        let declared = roots
            .iter()
            .any(|name| self.prelowered_function_id(*name).is_some())
            || program.declarations.iter().any(|d| match &d.node {
                TypedDeclaration::Function(f) => roots.contains(&f.name),
                _ => false,
            });
        if !declared {
            return None;
        }
        Some(roots)
    }

    /// Build the bodies that lowered code turned out to call.
    ///
    /// A body built this round can call further, so rounds continue
    /// until one adds nothing. Each round asks the module which calls
    /// have nowhere to land and builds exactly those, rather than
    /// giving up and building everything: a program that calls a
    /// handful of an import's functions would otherwise pay for all of
    /// them the moment it called one.
    ///
    /// A call through a value reaches only what some built body took
    /// the address of, or what a dispatch table holds, and those are
    /// owed as they appear. One thing ends the scheme instead of
    /// settling it: a call whose target was never skipped here cannot
    /// be answered by building anything, and falls back to building
    /// every skipped body, which is the behaviour that came before any
    /// of this.
    fn lower_until_nothing_is_owed(&mut self, program: &TypedProgram) -> CompilerResult<()> {
        if self.wanted.is_none() {
            return Ok(());
        }
        let forced = std::env::var_os("ZYNTAX_LOWER_FORCE_FALLBACK").is_some();

        loop {
            // What a body reaches in a prelowered module is copied in
            // first, so its own calls are seen by the round below.
            while self.adopt_prelowered_reached() {}
            let owed = if forced {
                Vec::new()
            } else {
                self.calls_with_nowhere_to_land()
            };
            if !forced && !self.saw_indirect_call && owed.is_empty() {
                return Ok(());
            }

            let mut sites: Vec<usize> = Vec::new();
            let mut progressed = false;
            if !self.saw_indirect_call && !forced {
                for name in &owed {
                    if let Some(index) = self.skipped_at.get(name).copied() {
                        if let Some(wanted) = self.wanted.as_mut() {
                            progressed |= wanted.insert(*name);
                        }
                        sites.push(index);
                    }
                }
            }

            if progressed {
                sites.sort_unstable();
                sites.dedup();
                self.prebuild_bodies(program, &sites);
                for index in sites {
                    self.current_decl = index;
                    let at = self.trace_phases.then(web_time::Instant::now);
                    self.lower_declaration(&program.declarations[index])?;
                    if let Some(at) = at {
                        let ms = at.elapsed().as_secs_f64() * 1000.0;
                        if ms > 0.5 {
                            let what = match &program.declarations[index].node {
                                TypedDeclaration::Function(f) => {
                                    f.name.resolve_global().unwrap_or_default()
                                }
                                _ => "other".to_string(),
                            };
                            eprintln!("[LOWER-PROGRAM] {ms:10.2} ms reached {what}");
                        }
                    }
                }
                // A body built under an id an adoption round already
                // followed, as a stub for a hook the program defines,
                // has its calls followed afresh.
                for name in &owed {
                    self.deferred_own.remove(name);
                    if let Some(id) = self.symbols.functions.get(name) {
                        self.adopt_followed.remove(id);
                        self.owed_scanned.remove(id);
                    }
                }
                continue;
            }

            // Nothing owed is anything skipped here, so no round can
            // settle it. Build the rest and stop assuming.
            self.wanted = None;
            self.deferred_own.clear();
            if !self.config.defer_prelowered_bodies {
                self.adopt_all_prelowered();
            }
            let mut rest: Vec<usize> = self.skipped_at.values().copied().collect();
            rest.sort_unstable();
            rest.dedup();
            log::debug!(
                "[LOWERING] a call cannot be answered by anything skipped here; \
                 building the remaining {} declaration(s)",
                rest.len(),
            );
            if self.trace_phases {
                eprintln!(
                    "[LOWER-PROGRAM] a call nothing skipped answers: building the remaining {} \
                     declarations",
                    rest.len()
                );
            }
            for index in rest {
                self.current_decl = index;
                self.lower_declaration(&program.declarations[index])?;
            }
            // Split snapshots keep enough directory metadata to follow
            // every direct call, closure and dispatch-table entry without
            // decoding unrelated functions. The conservative fallback
            // still builds every remaining program declaration, then adopts
            // only the snapshot closure those bodies actually expose.
            if self.config.defer_prelowered_bodies {
                while self.adopt_prelowered_reached() {}
            }
            // Everything that could be built has been. A call still
            // landing nowhere reaches a function with no body, which
            // runs as a silent no-op and returns whatever the ABI
            // leaves behind, so the program does nothing and says it
            // succeeded. Report it instead, with the analysis error
            // that dropped the body where there is one.
            return Ok(());
        }
    }

    /// Leave a function out of the module, and keep why.
    fn drop_function(&mut self, name: InternedString, why: String) {
        if let Some(id) = Arc::make_mut(&mut self.symbols.functions).remove(&name) {
            self.dropped_for.insert(id, (name, why));
        }
    }

    /// The type a name stands for, when the registry has one.
    fn registered_type(&self, ty: &Type) -> Type {
        match ty {
            Type::Unresolved(name) => self
                .type_registry
                .get_type_by_name(*name)
                .map(|def| Type::Named {
                    id: def.id,
                    type_args: vec![],
                    const_args: vec![],
                    variance: vec![],
                    nullability: zyntax_typed_ast::type_registry::NullabilityKind::NonNull,
                })
                .unwrap_or_else(|| ty.clone()),
            _ => ty.clone(),
        }
    }

    /// The type a method of `implementing` states it returns. `Self` is
    /// read as `Any`.
    fn method_return_type(&self, stated: &Type, implementing: &Type) -> Type {
        match stated {
            Type::Any => implementing.clone(),
            _ => self.registered_type(stated),
        }
    }

    /// A call of a function that was left out is undefined only for that
    /// reason, so it leaves its caller out as well and does not end the
    /// build; what reaches either is refused with the first cause.
    fn calls_dropped(&self, error: crate::CompilerError) -> crate::CompilerError {
        match error {
            crate::CompilerError::Lowering(why)
                if self.dropped_for.values().any(|(name, _)| {
                    spellings(*name)
                        .any(|name| why.contains(&format!("undefined function '{name}'")))
                }) =>
            {
                crate::CompilerError::Analysis(why)
            }
            other => other,
        }
    }

    /// Refuse a program that gets to a function whose body could not be
    /// built, starting from its entry points and initializers.
    ///
    /// Without an entry point a host may never call what is missing, and
    /// it is told which functions there are.
    fn report_reached_functions_without_a_body(&self) -> CompilerResult<()> {
        use crate::hir::{HirCallable, HirInstruction};

        if !self.entered || self.dropped_for.is_empty() {
            return Ok(());
        }
        let missing = |id: &crate::hir::HirId| {
            let built = self.module.functions.get(id);
            let built = built.is_some_and(|f| !f.blocks.is_empty());
            self.dropped_for.get(id).filter(|_| !built)
        };
        let is_entry = |name: InternedString| {
            name.as_str()
                .is_some_and(|name| self.config.entry_names.iter().any(|entry| entry == name))
        };
        let mut left: Vec<crate::hir::HirId> = self.module.initializers.clone();
        left.extend(
            self.dropped_for
                .iter()
                .filter(|(_, (name, _))| is_entry(*name))
                .map(|(id, _)| *id),
        );
        left.extend(
            self.module
                .functions
                .iter()
                .filter(|(_, f)| is_entry(f.name))
                .map(|(id, _)| *id),
        );
        let mut seen = crate::hir::IdHashSet::default();
        while let Some(id) = left.pop() {
            if !seen.insert(id) {
                continue;
            }
            if let Some((name, why)) = missing(&id) {
                let (name, why) = self.first_cause(*name, why);
                return Err(crate::CompilerError::Analysis(format!(
                    "'{}' cannot be built: {why}",
                    spellings(name).last().unwrap_or_else(|| "?".to_string())
                )));
            }
            let Some(function) = self.module.functions.get(&id) else {
                continue;
            };
            for inst in function.blocks.values().flat_map(|b| &b.instructions) {
                match inst {
                    HirInstruction::Call {
                        callee: HirCallable::Function(target) | HirCallable::FuncRef(target),
                        ..
                    } => left.push(*target),
                    HirInstruction::CreateClosure { function, .. } => left.push(*function),
                    _ => {}
                }
            }
        }
        Ok(())
    }

    /// The function that made others go missing: one whose own error does
    /// not name a further missing one.
    fn first_cause<'a>(
        &'a self,
        mut name: InternedString,
        mut why: &'a str,
    ) -> (InternedString, &'a str) {
        let mut seen = std::collections::HashSet::from([name]);
        while let Some((next, next_why)) = self.dropped_for.values().find(|(other, _)| {
            !seen.contains(other)
                && spellings(*other).any(|other| why.contains(&format!("'{other}'")))
        }) {
            seen.insert(*next);
            (name, why) = (*next, next_why.as_str());
        }
        (name, why)
    }

    /// Fail on a call whose argument count its callee cannot accept.
    ///
    /// Cranelift's verifier already catches this, but the response
    /// there is to skip the function: a body that fails to compile is
    /// dropped and calling it becomes a no-op, so a program with a
    /// mistyped call runs, does nothing, and reports success. The
    /// mismatch is a fact about the module, so it is decided here,
    /// where every call is present and every backend is downstream.
    ///
    /// Defaults are filled before this point, so the counts are exact.
    /// A variadic takes its declared parameters and any number after.
    fn report_calls_with_wrong_arity(&mut self) -> CompilerResult<()> {
        use crate::hir::{HirCallable, HirInstruction};

        let mut name_of: std::collections::HashMap<crate::hir::HirId, InternedString> =
            std::collections::HashMap::new();
        for (name, id) in self.symbols.functions.iter() {
            name_of.insert(*id, *name);
        }

        for function in self.module.functions.values() {
            for block in function.blocks.values() {
                for inst in &block.instructions {
                    let HirInstruction::Call { callee, args, .. } = inst else {
                        continue;
                    };
                    // A FuncRef takes the function's address; it is not a call.
                    let target = match callee {
                        HirCallable::Function(t) => *t,
                        _ => continue,
                    };
                    let Some(target_fn) = self.module.functions.get(&target) else {
                        continue;
                    };
                    let want = target_fn.signature.params.len();
                    let got = args.len();
                    let ok = if target_fn.signature.is_variadic {
                        got >= want
                    } else {
                        got == want
                    };
                    if ok {
                        continue;
                    }
                    let callee_name = name_of
                        .get(&target)
                        .and_then(|n| n.resolve_global())
                        .or_else(|| target_fn.name.resolve_global())
                        .unwrap_or_else(|| format!("{target:?}"));
                    let caller = function
                        .name
                        .resolve_global()
                        .unwrap_or_else(|| format!("{:?}", function.name));
                    let plural = if want == 1 { "" } else { "s" };
                    return Err(crate::CompilerError::Analysis(format!(
                        "'{callee_name}' takes {want} argument{plural} but is called with \
                         {got} in '{caller}'"
                    )));
                }
            }
        }
        Ok(())
    }

    /// Names of functions that lowered code calls, or takes the address
    /// of, but which have no body to land in, either declared empty or
    /// never built at all.
    ///
    /// A call through a value owes nothing on its own: the value holds
    /// an address some built body took, or a dispatch table holds, and
    /// those are owed here as they appear.
    fn calls_with_nowhere_to_land(&mut self) -> Vec<InternedString> {
        use crate::hir::{HirCallable, HirInstruction};

        // Each round reads only the bodies and globals that arrived since
        // the last, and carries forward the targets still unsettled, so a
        // program reached a layer per round costs one read of each body.
        let mut targets = std::mem::take(&mut self.owed_targets);
        for (id, function) in &self.module.functions {
            if function.blocks.is_empty() || !self.owed_scanned.insert(*id) {
                continue;
            }
            for block in function.blocks.values() {
                for inst in &block.instructions {
                    match inst {
                        HirInstruction::Call {
                            callee: HirCallable::Function(target) | HirCallable::FuncRef(target),
                            ..
                        } => targets.push(*target),
                        HirInstruction::CreateClosure { function, .. } => targets.push(*function),
                        _ => {}
                    }
                }
            }
        }
        for (id, global) in &self.module.globals {
            if let Some(init) = &global.initializer
                && self.owed_scanned.insert(*id)
            {
                crate::dce::collect_vtable_funcs(init, &mut targets);
            }
        }

        // An extern stands for a hook the program defines until the
        // program's body for it is built.
        targets.retain(|target| {
            let Some(target_fn) = self.module.functions.get(target) else {
                return true;
            };
            let awaits_own_body =
                target_fn.is_external && self.deferred_own.contains(&target_fn.name);
            let has_deferred_body = self.deferred_prelowered.contains_key(target);
            !((target_fn.is_external && !awaits_own_body)
                || !target_fn.blocks.is_empty()
                || has_deferred_body)
        });
        if targets.is_empty() {
            return Vec::new();
        }

        // A target that was skipped is not in the module, so its name
        // has to come from what the declarations registered.
        let mut name_of: std::collections::HashMap<crate::hir::HirId, InternedString> =
            std::collections::HashMap::new();
        for (name, id) in self.symbols.functions.iter() {
            name_of.insert(*id, *name);
        }
        // A dropped function is no longer in the table, and without
        // this its call site looks like a call through a value.
        for (id, (name, _)) in &self.dropped_for {
            name_of.insert(*id, *name);
        }

        let mut owed: Vec<InternedString> = Vec::new();
        let mut seen = std::collections::HashSet::new();
        let mut unsettled = std::collections::HashSet::new();
        for target in targets {
            if !unsettled.insert(target) {
                continue;
            }
            // Installed where the module is going.
            if self.config.linked.contains(&target) {
                continue;
            }
            let Some(name) = name_of.get(&target).copied() else {
                // A target with no name behind it cannot be built by
                // visiting a declaration.
                self.saw_indirect_call = true;
                return Vec::new();
            };
            self.owed_targets.push(target);
            if seen.insert(name) {
                owed.push(name);
            }
        }
        owed
    }

    /// What passing an argument to this parameter does to the caller's
    /// claim on it.
    ///
    /// A parameter says so itself where the source states it. Where it
    /// does not, the type decides: anything held behind a pointer is
    /// borrowed, because the caller still has it afterwards and is still
    /// the one that has to release it, and anything held by value is
    /// copied. Only an explicit statement produces `Owned`, so adding
    /// this changes the meaning of no existing program.
    fn param_ownership(
        param: &zyntax_typed_ast::TypedParameter,
        hir_type: &HirType,
    ) -> crate::hir::ParamOwnership {
        use crate::hir::ParamOwnership;
        if param.ownership != ParamOwnership::Copied {
            return param.ownership;
        }
        match hir_type {
            HirType::Ptr(_) | HirType::Ref { .. } => ParamOwnership::Borrowed,
            _ => ParamOwnership::Copied,
        }
    }

    /// Lower a function
    fn lower_function(&mut self, func: &TypedFunction) -> CompilerResult<()> {
        if func.module.is_some() {
            self.imported.insert(func.name);
        }
        // The body is already in the module, under the id the
        // declaration was given.
        if self.is_prelowered(func.name) {
            return Ok(());
        }
        // An extern spelled like something this program defines is a
        // declaration of it, not a replacement for it.
        if func.is_external && self.symbols.body_fn_names.contains(&func.name) {
            return Ok(());
        }
        if !self.should_lower(func) {
            return Ok(());
        }
        // Revisiting a declaration to reach one of its functions would
        // otherwise lower the rest of them again.
        if self.wanted.is_some() && !self.lowered_fns.insert(func.name) {
            return Ok(());
        }
        // The `@with(H)` annotation is removed. It never lowered — a
        // function tagged `@with` silently ran with NO handler scoping,
        // a quiet miscompilation. `with H { }` block statements replace
        // it (real regional handler dispatch). Reject `@with` loudly so
        // the silent no-op can't recur. (`func.with_handlers` is
        // populated from the annotation by the effect-extraction pass.)
        let has_with_annotation = func
            .annotations
            .iter()
            .any(|a| a.name.as_str() == Some("with"))
            || !func.with_handlers.is_empty();
        if has_with_annotation {
            return Err(crate::CompilerError::Lowering(format!(
                "a handler-scoping annotation on `{}` is no longer supported (it never \
                 applied handler scoping — silently a no-op). Scope the handler over the \
                 code that performs the effect with a handler-scoping region instead.",
                func.name.resolve_global().unwrap_or_default()
            )));
        }

        // Gap 11: Handle extern functions
        if func.is_external {
            let mut hir_func = self.new_hir_function(func)?;
            // Mark as external in HIR
            hir_func.is_external = true;

            // Set calling convention
            hir_func.calling_convention = self.convert_calling_convention(func.calling_convention);

            // Set link_name if specified (maps alias to actual symbol)
            // e.g., "image_load" -> "$Image$load"
            if let Some(ref link_name) = func.link_name {
                let link_name_str = link_name
                    .resolve_global()
                    .unwrap_or_else(|| link_name.to_string());
                hir_func.link_name = Some(link_name_str.clone());

                // Register the alias -> link_name mapping for SSA call resolution
                Arc::make_mut(&mut self.symbols.extern_link_names).insert(func.name, link_name_str);
            }

            // Extern functions have no body - clear the default entry block
            hir_func.blocks.clear();

            // Add to module and return early
            self.module.add_function(hir_func);
            return Ok(());
        }

        // Regular function: build CFG and SSA from body
        let body = func.body.as_ref().ok_or_else(|| {
            crate::CompilerError::Lowering(format!(
                "Non-extern function '{}' must have a body",
                func.name
            ))
        })?;

        // The body's SSA form: built ahead on another thread when this
        // round's bodies were prebuilt, here otherwise.
        let built = match self.prebuilt.remove(&func.name) {
            Some(done) => done?,
            None => {
                let hir_func = self.new_hir_function(func)?;
                self.body_job(func, hir_func)
                    .run(body, self.trace_phases, func.name)?
            }
        };
        let BodyBuilt {
            ssa,
            with_scopes: body_with_scopes,
        } = built;
        let mut ssa = ssa;
        let nested_with_scopes = std::mem::take(&mut ssa.with_scopes);
        let mut hir_func = ssa.function;

        // Fiber drop-site insertion: free fibers created (and not
        // moved out) in this function before it returns.
        Self::emit_fiber_drops(&mut hir_func);

        // `with H { }` handler scoping: record the scopes now, emit
        // push/pop in a post-pass after ALL functions are lowered — a
        // `with H` needs H's op fns present in the module, which isn't
        // guaranteed when the enclosing function is lowered. Block ids
        // are preserved from the typed CFG, so the recorded scope ids
        // stay valid in the finished function.
        if !body_with_scopes.is_empty() {
            self.pending_with_scopes
                .push((hir_func.id, body_with_scopes));
        }
        let mut nested_by_fn: indexmap::IndexMap<
            crate::hir::HirId,
            Vec<crate::typed_cfg::WithScopeInfo>,
        > = indexmap::IndexMap::new();
        for (fn_id, scope) in nested_with_scopes {
            nested_by_fn.entry(fn_id).or_default().push(scope);
        }
        self.pending_with_scopes.extend(nested_by_fn);

        // Add string globals generated during SSA construction: one per
        // text, which every body reading that text shares.
        let mut same: crate::hir::IdHashMap<HirId, HirId> = Default::default();
        for global in ssa.string_globals {
            let Some(crate::hir::HirConstant::String(text)) = global.initializer else {
                self.module.globals.insert(global.id, global);
                continue;
            };
            match self.string_literals.entry(text) {
                std::collections::hash_map::Entry::Occupied(first) => {
                    same.insert(global.id, *first.get());
                }
                std::collections::hash_map::Entry::Vacant(slot) => {
                    slot.insert(global.id);
                    self.module.globals.insert(global.id, global);
                }
            }
        }
        let mut closures = ssa.closure_functions;
        if !same.is_empty() {
            for function in std::iter::once(&mut hir_func).chain(closures.iter_mut()) {
                for value in function.values.values_mut() {
                    if let crate::hir::HirValueKind::Global(id) = &mut value.kind
                        && let Some(first) = same.get(id)
                    {
                        *id = *first;
                    }
                }
            }
        }

        // Add closure/lambda functions generated during SSA construction
        for closure_func in closures {
            self.module.add_function(closure_func);
        }

        // Gap 6 Phase 2: Transform async functions to state machines.
        // When `use_krio_async` is set, the legacy AsyncCompiler path is
        // skipped so a downstream `krio_adapter` pass can do the captures-
        // lift transform. The function stays `is_async = true` so the
        // krio post-pass can find it.
        if func.is_async && !self.config.use_krio_async {
            log::trace!(
                "[LOWERING] Before transform_async_function: {:?} with {} values, {} blocks",
                hir_func.name,
                hir_func.values.len(),
                hir_func.blocks.len()
            );
            hir_func = self.transform_async_function(hir_func)?;
        }

        // Add to module
        self.module.add_function(hir_func);

        Ok(())
    }

    /// The HIR function a typed function lowers into, with its signature,
    /// the id its declaration was given and its attributes, and no body.
    fn new_hir_function(&self, func: &TypedFunction) -> CompilerResult<HirFunction> {
        let signature = self.convert_function_signature(func)?;
        let mut hir_func = HirFunction::new(func.name, signature);
        hir_func.id = match self.symbols.functions.get(&func.name) {
            Some(&id) => id,
            None => {
                return Err(crate::CompilerError::Lowering(format!(
                    "function `{}` reached lowering without a collected symbol; \
                     it was added to the program after declaration collection ran",
                    func.name.resolve_global().unwrap_or_default()
                )));
            }
        };
        self.set_function_attributes(&mut hir_func, func);
        Ok(hir_func)
    }

    /// Everything building `func`'s body reads, gathered from the context.
    /// The job owns its inputs or shares them read-only, so it can run on
    /// any thread.
    fn body_job(&mut self, func: &TypedFunction, hir_func: HirFunction) -> BodyJob {
        let entry_block = hir_func.entry_block;
        // Phase H, M1.3: build the per-function effect-operation index.
        // For each effect this fn declares (`@effect(E)` → `func.effects`),
        // resolve E to its `HirEffect` in `self.module.effects` and
        // collect all its operations into a name → (effect_id, return_ty)
        // map. The SSA builder consults this to emit `PerformEffect`
        // instead of `Call` for effect-op call sites.
        let mut effect_op_map: indexmap::IndexMap<
            InternedString,
            (crate::hir::HirId, crate::hir::HirType),
        > = indexmap::IndexMap::new();
        for effect_name in &func.effects {
            if let Some(hir_effect) = self
                .module
                .effects
                .values()
                .find(|e| e.name == *effect_name)
            {
                for op in &hir_effect.operations {
                    effect_op_map.insert(op.name, (hir_effect.id, op.return_type.clone()));
                }
            } else {
                log::warn!(
                    "[LOWERING] @effect({}) referenced but no matching effect declaration found",
                    effect_name.resolve_global().unwrap_or_default()
                );
            }
        }

        // Phase H Tier 3: detect Resume<T>-typed parameters in this
        // function — the handler body uses these as continuations
        // (`k(value)` calls). Mirrors the resumability detection at
        // `convert_handler_impl` (this file, ~line 2962). Collect
        // their parameter NAMES — the SSA builder mints fresh HirIds
        // per param at `build_from_typed_cfg` time, so HirId-based
        // identification doesn't survive; name-based does, since the
        // SSA Call handler already matches on `Variable(name)`.
        let mut resume_param_names: std::collections::HashSet<InternedString> =
            std::collections::HashSet::new();
        for p in &func.params {
            let is_resume = matches!(&p.ty, Type::Named { id, .. } if {
                self.type_registry
                    .get_type_by_id(*id)
                    .map(|def| def.name.as_str() == Some("Resume"))
                    .unwrap_or(false)
            });
            if is_resume {
                resume_param_names.insert(p.name);
            }
        }

        // Collect parameter typed-AST types up-front so the SSA
        // layer can see the un-stripped `Array<Body>` / `List<T>`
        // shape rather than the HirType round-trip's
        // `Named { type_args: [] }` (which drops the `<T>`).
        let mut param_typed_ast_types: indexmap::IndexMap<InternedString, Type> =
            indexmap::IndexMap::new();
        for p in &func.params {
            param_typed_ast_types.insert(p.name, p.ty.clone());
        }

        // Convert to SSA form, processing TypedStatements to emit HIR instructions
        // The tables are shared, not copied: the builder reads them.
        let builder = SsaBuilder::with_builtin_registry(
            hir_func,
            self.type_registry.clone(),
            self.arena.clone(),
            Arc::clone(&self.symbols.functions),
            self.builtin_registry.clone(),
        )
        .with_return_type(func.return_type.clone())
        .with_extern_link_names(Arc::clone(&self.symbols.extern_link_names))
        .with_function_default_params(Arc::clone(&self.symbols.function_default_params))
        .with_function_return_types(Arc::clone(&self.symbols.function_return_types))
        .with_function_param_types(Arc::clone(&self.symbols.function_param_types))
        .with_effect_op_map(effect_op_map)
        .with_resume_param_names(resume_param_names)
        .with_param_typed_ast_types(param_typed_ast_types)
        .with_fiber_fn_names(Arc::clone(&self.symbols.fiber_fn_names))
        .with_body_fn_names(Arc::clone(&self.symbols.body_fn_names))
        .with_function_environments(self.config.function_environments)
        .with_module_globals(self.module_globals());
        BodyJob {
            builder,
            entry_block,
        }
    }

    /// Build the SSA form of the bodies of `sites` that are not built yet,
    /// on several threads, and keep them for [`Self::lower_function`] to
    /// take in its own turn. Everything that changes the module stays on
    /// this thread and in the order of `sites`. A body that cannot be
    /// prepared is left for the ordinary path, which reports why.
    fn prebuild_bodies(&mut self, program: &TypedProgram, sites: &[usize]) {
        let threads = lowering_threads();
        if threads < 2 || sites.len() < 3 {
            return;
        }
        let mut jobs: Vec<(
            InternedString,
            BodyJob,
            &zyntax_typed_ast::TypedBlock,
            usize,
        )> = Vec::new();
        for &index in sites {
            let TypedDeclaration::Function(func) = &program.declarations[index].node else {
                continue;
            };
            let Some(body) = func.body.as_ref() else {
                continue;
            };
            let eligible = !func.is_external
                && !func.is_async
                && !func.is_fiber
                && func.with_handlers.is_empty()
                && !func
                    .annotations
                    .iter()
                    .any(|a| a.name.as_str() == Some("with"))
                && !self.is_prelowered(func.name)
                && !self.lowered_fns.contains(&func.name)
                && !self.prebuilt.contains_key(&func.name)
                && (func.module.is_none()
                    || self.wanted.as_ref().is_none_or(|w| w.contains(&func.name)));
            if !eligible {
                continue;
            }
            let Ok(hir_func) = self.new_hir_function(func) else {
                continue;
            };
            jobs.push((
                func.name,
                self.body_job(func, hir_func),
                body,
                body.statements.len(),
            ));
        }
        if jobs.len() < 3 {
            return;
        }
        // The largest first, so the last ones to start are the cheap ones.
        jobs.sort_by_key(|job| std::cmp::Reverse(job.3));
        let trace = self.trace_phases;
        let queue: Vec<_> = jobs
            .into_iter()
            .map(|(name, job, body, _)| (name, std::sync::Mutex::new(Some(job)), body))
            .collect();
        let done: Vec<std::sync::Mutex<Option<CompilerResult<BodyBuilt>>>> =
            queue.iter().map(|_| std::sync::Mutex::new(None)).collect();
        let next = std::sync::atomic::AtomicUsize::new(0);
        let work = || {
            loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                let Some((name, job, body)) = queue.get(i) else {
                    break;
                };
                let job = job.lock().unwrap().take().expect("each job is taken once");
                *done[i].lock().unwrap() = Some(job.run(body, trace, *name));
            }
        };
        let started = trace.then(web_time::Instant::now);
        let used = threads.min(queue.len());
        std::thread::scope(|scope| {
            for _ in 1..used {
                let spawned = std::thread::Builder::new()
                    .name("zyntax-lower".into())
                    .stack_size(BODY_STACK_BYTES)
                    .spawn_scoped(scope, work);
                if spawned.is_err() {
                    break;
                }
            }
            work();
        });
        if let Some(started) = started {
            eprintln!(
                "[LOWER-PROGRAM] {:10.2} ms built {} bodies ahead on {used} threads",
                started.elapsed().as_secs_f64() * 1000.0,
                queue.len(),
            );
        }
        for ((name, _, _), built) in queue.iter().zip(done) {
            if let Some(built) = built.into_inner().unwrap() {
                self.prebuilt.insert(*name, built);
            }
        }
    }

    /// Insert `FiberDrop` before every `Return` for each fiber this
    /// function creates and does NOT move out. Fibers are heap-backed
    /// (a `Box<Fiber>` + an mmap'd stack); without a drop they leak.
    ///
    /// Conservative + safe for the first cut:
    ///   * Only fibers created by a `FiberNew` in the ENTRY block are
    ///     considered — those are created unconditionally and dominate
    ///     every return, so dropping them at each return can't free an
    ///     uninitialised handle.
    ///   * A fiber that ESCAPES — appears in any `Return`'s values, or
    ///     flows through any phi (so it may be returned on some path) —
    ///     is never dropped here (it becomes the caller's obligation).
    ///     That trades a possible leak on conditional-return paths for
    ///     a guarantee of no double-free.
    /// Fibers created in inner (conditional/loop) blocks are left to a
    /// later, liveness-based drop pass; they leak for now. Runs before
    /// `apply_krio_fiber_lowering`, which rewrites `FiberDrop` into a
    /// `krio_fiber_free` call.
    fn emit_fiber_drops(func: &mut crate::hir::HirFunction) {
        use crate::hir::{HirInstruction, HirTerminator};

        let entry = func.entry_block;
        let mut fiber_vals: Vec<HirId> = Vec::new();
        if let Some(eb) = func.blocks.get(&entry) {
            for inst in &eb.instructions {
                if let HirInstruction::FiberNew { result, .. } = inst {
                    fiber_vals.push(*result);
                }
            }
        }
        if fiber_vals.is_empty() {
            return;
        }

        // Escape set: any value returned, or fed into a phi.
        let mut escapes: std::collections::HashSet<HirId> = std::collections::HashSet::new();
        for block in func.blocks.values() {
            if let HirTerminator::Return { values } = &block.terminator {
                escapes.extend(values.iter().copied());
            }
            for phi in &block.phis {
                for (val, _blk) in &phi.incoming {
                    escapes.insert(*val);
                }
            }
        }

        let droppable: Vec<HirId> = fiber_vals
            .into_iter()
            .filter(|v| !escapes.contains(v))
            .collect();
        if droppable.is_empty() {
            return;
        }

        for block in func.blocks.values_mut() {
            if matches!(block.terminator, HirTerminator::Return { .. }) {
                for &fiber in &droppable {
                    block.instructions.push(HirInstruction::FiberDrop { fiber });
                }
            }
        }
    }

    /// Build (or reuse) the effect op-table global for `handler_name`.
    /// The op-table is a fn-pointer array — `op_table[i]` is the
    /// handler's implementation of the effect's i-th operation — laid
    /// out exactly like a trait vtable and materialised through the
    /// same `write_function_addr` relocation path. Returns
    /// `(effect_id, op_table_global_id)`, or `None` if the handler or
    /// effect can't be resolved.
    fn build_op_table(&mut self, handler_name: InternedString) -> Option<(HirId, HirId)> {
        // Resolve the handler declaration.
        let handler = self
            .module
            .handlers
            .values()
            .find(|h| h.name == handler_name)?
            .clone();
        let effect_id = handler.effect_id;

        // Cached?
        if let Some(&global_id) = self.handler_op_tables.get(&handler_name) {
            return Some((effect_id, global_id));
        }

        // Effect operations define the op ordering (op_index).
        let effect = self.module.effects.get(&effect_id)?.clone();

        // For each effect op, in declaration order, find the handler's
        // implementing function by its mangled name (`Handler$op`).
        use crate::hir::{HirMethodSignature, HirVTable, HirVTableEntry};
        let mut methods: Vec<HirVTableEntry> = Vec::with_capacity(effect.operations.len());
        for op in &effect.operations {
            let mangled = crate::effect_codegen::mangle_handler_op_name(handler_name, op.name);
            let func_id = self
                .module
                .functions
                .iter()
                .find(|(_, f)| f.name.as_str() == Some(mangled.as_str()))
                .map(|(id, _)| *id);
            let Some(func_id) = func_id else {
                log::warn!(
                    "[with] handler {} has no implementation fn for op {}, so its \
                     op-table slot is left empty",
                    handler_name.resolve_global().unwrap_or_default(),
                    op.name.resolve_global().unwrap_or_default(),
                );
                // The slot is kept and left empty rather than dropped.
                // A perform names its operation by position, counted in
                // the effect's declaration order, and reads that slot of
                // this table. Dropping one moves every operation after
                // it a slot early, so the last operation of the effect
                // reads past the end of the table and calls whatever
                // follows it in memory. That arrives as a jump to an
                // address that is not code, with nothing to say which
                // operation was meant.
                //
                // A fresh id names no function, so the backend finds
                // nothing to relocate and the slot keeps the zero it was
                // defined with. A perform of a missing operation then
                // reads null, which the perform site can see.
                methods.push(HirVTableEntry {
                    method_name: op.name,
                    function_id: crate::hir::HirId::new(),
                    signature: HirMethodSignature {
                        name: op.name,
                        params: op.params.iter().map(|p| p.ty.clone()).collect(),
                        return_type: op.return_type.clone(),
                        is_static: false,
                        is_async: false,
                    },
                });
                continue;
            };
            methods.push(HirVTableEntry {
                method_name: op.name,
                function_id: func_id,
                // Signature is inert for materialisation (only
                // `function_id` is read when emitting the fn-ptr
                // relocations); fill a minimal placeholder.
                signature: HirMethodSignature {
                    name: op.name,
                    params: op.params.iter().map(|p| p.ty.clone()).collect(),
                    return_type: op.return_type.clone(),
                    is_static: false,
                    is_async: false,
                },
            });
        }

        let vtable = HirVTable {
            id: HirId::new(),
            trait_id: zyntax_typed_ast::TypeId::new(0),
            for_type: crate::hir::HirType::Void,
            methods,
        };
        let global_id = vtable.id;
        let global_name = {
            let mut arena = self.arena.lock().unwrap();
            arena.intern_string(&format!(
                "$optable${}",
                handler_name.resolve_global().unwrap_or_default()
            ))
        };
        let global = crate::trait_lowering::create_vtable_global(vtable, global_name);
        self.module.add_global(global);
        self.handler_op_tables.insert(handler_name, global_id);
        Some((effect_id, global_id))
    }

    /// Emit `push_handler` at each `with`-scope entry and
    /// `pop_handler` on every edge that leaves the scope. This is the
    /// shared exit-edge emitter the plan calls for; Phase 2's
    /// `FiberDrop` will reuse the same edge-classification shape.
    fn lower_with_scopes(
        &mut self,
        func: &mut crate::hir::HirFunction,
        scopes: &[crate::typed_cfg::WithScopeInfo],
    ) -> CompilerResult<()> {
        use crate::hir::{
            HirCallable, HirConstant, HirInstruction, HirType, HirValue, HirValueKind,
        };

        for scope in scopes {
            let Some((effect_id, op_table_global_id)) = self.build_op_table(scope.handler_name)
            else {
                log::warn!(
                    "[with] could not resolve handler {} — scope left un-pushed (static dispatch still applies)",
                    scope.handler_name.resolve_global().unwrap_or_default()
                );
                continue;
            };

            // Handler state (Phase 3): a stateful handler carries a `H$state`
            // region allocated per `with` scope. Find its `H$new` constructor
            // so we can call it at scope entry and pass the pointer to
            // push_handler (instead of a null state). Stateless handlers keep
            // the null-state fast path.
            let state_new_fn = self
                .module
                .handlers
                .values()
                .find(|h| h.name == scope.handler_name)
                .filter(|h| !h.state_fields.is_empty())
                .and_then(|_| {
                    let new_name = format!(
                        "{}$new",
                        scope.handler_name.resolve_global().unwrap_or_default()
                    );
                    self.module
                        .functions
                        .iter()
                        .find(|(_, f)| f.name.as_str() == Some(new_name.as_str()))
                        .map(|(id, _)| *id)
                });

            // Helper to mint a fresh SSA value in the function.
            let mut mint = |ty: HirType, kind: HirValueKind| -> HirId {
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
            };

            // Constants + op-table address.
            let effect_id_val = mint(
                HirType::I64,
                HirValueKind::Constant(HirConstant::I64(effect_id.as_u32() as i64)),
            );
            // Handler state: the constructor result for a stateful handler, or
            // a null constant for a stateless one.
            let state_val = if state_new_fn.is_some() {
                mint(
                    HirType::Ptr(std::sync::Arc::new(HirType::Void)),
                    HirValueKind::Instruction,
                )
            } else {
                mint(HirType::I64, HirValueKind::Constant(HirConstant::I64(0)))
            };
            let op_table_addr = mint(
                HirType::Ptr(std::sync::Arc::new(HirType::Void)),
                HirValueKind::Global(op_table_global_id),
            );
            let frame_id_val = mint(HirType::I64, HirValueKind::Instruction);

            // Async mask: bit i set = this handler's op at index i (in the
            // effect's declaration order) is async. Lets a perform under this
            // `with` scope pick the drive-vs-call convention at runtime, so an
            // operation can have both async and sync handlers in different
            // scopes.
            let async_mask: u64 = {
                let handler = self
                    .module
                    .handlers
                    .values()
                    .find(|h| h.name == scope.handler_name);
                match (handler, self.module.effects.get(&effect_id)) {
                    (Some(h), Some(effect)) => {
                        let mut mask = 0u64;
                        for (idx, op) in effect.operations.iter().enumerate().take(64) {
                            if h.implementations
                                .iter()
                                .any(|i| i.op_name == op.name && i.is_async)
                            {
                                mask |= 1u64 << idx;
                            }
                        }
                        mask
                    }
                    _ => 0,
                }
            };
            let async_mask_val = mint(
                HirType::I64,
                HirValueKind::Constant(HirConstant::I64(async_mask as i64)),
            );

            // push_handler(effect_id, handler_state, op_table, async_mask) -> frame_id
            let push_inst = HirInstruction::Call {
                result: Some(frame_id_val),
                callee: HirCallable::Symbol("__zyntax_effect_push_handler".to_string()),
                args: vec![effect_id_val, state_val, op_table_addr, async_mask_val],
                type_args: vec![],
                const_args: vec![],
                is_tail: false,
            };
            // Prepend push at the very start of the scope entry block, then the
            // constructor call before it (so `state_val` is defined first).
            if let Some(entry_block) = func.blocks.get_mut(&scope.entry) {
                entry_block.instructions.insert(0, push_inst);
                if let Some(new_id) = state_new_fn {
                    entry_block.instructions.insert(
                        0,
                        HirInstruction::Call {
                            result: Some(state_val),
                            callee: HirCallable::Function(new_id),
                            args: vec![],
                            type_args: vec![],
                            const_args: vec![],
                            is_tail: false,
                        },
                    );
                }
            } else {
                continue;
            }

            // pop_handler on every scope-exit edge. A block's terminator
            // "leaves" when it returns, or branches to a block outside
            // the scope. CondBranch/Switch
            // with MIXED in/out targets need edge splitting — deferred;
            // logged so it's visible rather than silently wrong.
            let mut scope_set: indexmap::IndexSet<HirId> = indexmap::IndexSet::new();
            let mut reached = vec![scope.entry];
            while let Some(id) = reached.pop() {
                if scope.exits.contains(&id) || !scope_set.insert(id) {
                    continue;
                }
                if let Some(block) = func.blocks.get(&id) {
                    reached.extend(block.terminator.targets());
                }
            }
            for &bid in &scope_set {
                let Some(block) = func.blocks.get(&bid) else {
                    continue;
                };
                let leaves = match &block.terminator {
                    crate::hir::HirTerminator::Return { .. } => true,
                    crate::hir::HirTerminator::Branch { target } => !scope_set.contains(target),
                    crate::hir::HirTerminator::CondBranch {
                        true_target,
                        false_target,
                        ..
                    } => {
                        let t_out = !scope_set.contains(true_target);
                        let f_out = !scope_set.contains(false_target);
                        if t_out != f_out {
                            log::warn!(
                                "[with] mixed in/out CondBranch in handler scope {} — pop on one edge not yet emitted (edge-split follow-up)",
                                scope.handler_name.resolve_global().unwrap_or_default()
                            );
                            false
                        } else {
                            t_out && f_out
                        }
                    }
                    _ => false,
                };
                if leaves {
                    let pop_inst = HirInstruction::Call {
                        result: None,
                        callee: HirCallable::Symbol("__zyntax_effect_pop_handler".to_string()),
                        args: vec![frame_id_val],
                        type_args: vec![],
                        const_args: vec![],
                        is_tail: false,
                    };
                    if let Some(block) = func.blocks.get_mut(&bid) {
                        block.instructions.push(pop_inst);
                        // Free the handler-state region on the same exit edge.
                        // It escaped into push_handler so drop-insert won't
                        // touch it; the pop above guarantees no later perform
                        // can still reach it.
                        if state_new_fn.is_some() {
                            block.instructions.push(HirInstruction::Call {
                                result: None,
                                callee: HirCallable::Intrinsic(crate::hir::Intrinsic::Free),
                                args: vec![state_val],
                                type_args: vec![],
                                const_args: vec![],
                                is_tail: false,
                            });
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// Transform async function into Promise-returning function
    ///
    /// The new design:
    /// - `async fn foo(x: i32) -> i32` becomes `fn foo(x: i32) -> Promise<i32>`
    /// - Promise contains `{state_machine: *mut u8, poll_fn: fn(*mut u8) -> i64}`
    /// - The poll function is generated internally (not exposed as `_poll`)
    /// - When you call foo(x), you get a Promise that holds the state machine and poll fn
    fn transform_async_function(
        &mut self,
        original_func: HirFunction,
    ) -> CompilerResult<HirFunction> {
        // Create async compiler
        let mut async_compiler = crate::async_support::AsyncCompiler::new();

        // Compile the async function into a state machine
        let state_machine = async_compiler.compile_async_function(&original_func)?;

        // Generate state machine infrastructure
        let (poll_wrapper, async_entry_func) = {
            let mut arena = self.arena.lock().unwrap();

            // 1. Generate the state machine struct type (needed for size calculation)
            let _struct_type =
                async_compiler.generate_state_machine_struct(&state_machine, &mut *arena);

            // 2. Generate the poll() function (internal, prefixed with __)
            let poll_wrapper = async_compiler.generate_poll_function(
                &state_machine,
                &mut *arena,
                &original_func,
            )?;

            // 3. Generate the async entry function that returns Promise<T>
            // This keeps the ORIGINAL function name and returns Promise
            let async_entry_func = async_compiler.generate_async_entry_function(
                &state_machine,
                &poll_wrapper,
                &original_func,
                &mut *arena,
            )?;

            (poll_wrapper, async_entry_func)
        };

        // Add the poll() function to the module (internal implementation detail)
        self.module.add_function(poll_wrapper);

        // Return the async entry function as the replacement
        // This function has the SAME NAME as the original async function
        // and returns Promise<T>
        Ok(async_entry_func)
    }

    /// Convert function signature
    fn convert_function_signature(
        &self,
        func: &TypedFunction,
    ) -> CompilerResult<HirFunctionSignature> {
        let mut params = Vec::new();

        let func_name = func.name.resolve_global().unwrap_or_default();
        for param in &func.params {
            // Warn about untyped parameters: they will be treated as Dynamic.
            // Skip warnings for: main(), internal runtime functions ($-prefixed),
            // externs bound to a runtime symbol (the symbol's registered
            // signature types them), parameters with no source location (a
            // frontend synthesized them and meant the type), and stdlib IO
            // functions that intentionally accept DynamicBox.
            if matches!(param.ty, Type::Any | Type::Unknown | Type::Dynamic) {
                let param_name = param.name.resolve_global().unwrap_or_default();
                // A frontend whose parameters are dynamic unless annotated
                // marks them `dynamic`; the type is then what was meant.
                let declared_dynamic = param
                    .attributes
                    .iter()
                    .any(|a| a.name.as_str() == Some("dynamic"));
                let is_internal = func_name == "main"
                    || (func.is_external && func.link_name.is_some())
                    || param.span.is_empty()
                    || declared_dynamic
                    || func_name.starts_with('$')
                    || func_name.starts_with("__")
                    || matches!(
                        func_name.as_str(),
                        "println"
                            | "print"
                            | "eprintln"
                            | "eprint"
                            | "println_dynamic"
                            | "print_dynamic"
                            | "eprintln_dynamic"
                            | "eprint_dynamic"
                            | "format_dynamic"
                            | "to_string"
                    );
                if !is_internal {
                    self.emit_diagnostic(
                        LoweringDiagnostic::warning(format!(
                            "parameter `{}` in function `{}` has no type annotation",
                            param_name, func_name
                        ))
                        .with_code(zyntax_typed_ast::diagnostics::codes::W0001)
                        .with_help(format!(
                            "consider adding a type annotation to `{}`", param_name
                        ))
                        .with_note(
                            "untyped parameters are treated as dynamically typed and their type is resolved at runtime"
                        ),
                    );
                }
            }

            let hir_type = self.convert_type(&param.ty);
            let attributes = self.compute_param_attributes(&param.ty, param.mutability);
            let ownership = Self::param_ownership(param, &hir_type);

            params.push(HirParam {
                id: crate::hir::HirId::new(),
                name: param.name,
                ty: hir_type,
                attributes,
                ownership,
            });
        }

        // A stated return type is used as written. An unstated one comes
        // from the body, via the same helper the call-site table uses, so
        // caller and callee always agree.
        let stated_return_type = !crate::return_infer::is_unstated(&func.return_type);
        let effective_return_type = crate::return_infer::effective_return_type(func);
        let hir_return_type = self.convert_type(&effective_return_type);

        // Void is an empty returns vec, not vec![Void].
        let returns = if matches!(hir_return_type, HirType::Void) {
            vec![]
        } else {
            if !stated_return_type {
                // Only warn for user-defined functions, not internal/stdlib
                let is_internal = func_name == "main"
                    || func_name.starts_with('$')
                    || func_name.starts_with("__")
                    || func_name.contains('$')
                    || matches!(
                        func_name.as_str(),
                        "for_each"
                            | "map"
                            | "filter"
                            | "fold"
                            | "reduce"
                            | "enumerate"
                            | "zip"
                            | "take"
                            | "skip"
                            | "println"
                            | "print"
                            | "eprintln"
                            | "eprint"
                            | "println_dynamic"
                            | "print_dynamic"
                            | "format_dynamic"
                            | "to_string"
                    );
                if !is_internal {
                    let note = if matches!(effective_return_type, Type::Dynamic) {
                        "the return paths do not agree on a type, so it is resolved at runtime"
                            .to_string()
                    } else {
                        format!("inferred `{:?}` from the body", hir_return_type)
                    };
                    self.emit_diagnostic(
                        LoweringDiagnostic::warning(format!(
                            "function `{}` returns a value but has no return type annotation",
                            func_name
                        ))
                        .with_code(zyntax_typed_ast::diagnostics::codes::W0002)
                        .with_help(format!(
                            "consider adding a return type annotation to `{}`",
                            func_name
                        ))
                        .with_note(note),
                    );
                }
            }
            vec![hir_return_type]
        };

        // Split the generic params: ordinary type params become
        // `HirTypeParam`; const generic params (`const N: usize`) become
        // `HirConstParam` carrying an integer type the monomorphizer binds
        // against a use site's const args.
        let mut hir_type_params: Vec<crate::hir::HirTypeParam> = Vec::new();
        let mut hir_const_params: Vec<crate::hir::HirConstParam> = Vec::new();
        for tp in &func.type_params {
            if tp.is_const {
                hir_const_params.push(crate::hir::HirConstParam {
                    name: tp.name,
                    ty: self.const_param_hir_type(tp.const_ty.as_ref()),
                    default: None,
                });
            } else {
                hir_type_params.push(crate::hir::HirTypeParam {
                    name: tp.name,
                    constraints: vec![], // TODO: Convert bounds to constraints
                });
            }
        }

        Ok(HirFunctionSignature {
            params,
            returns,
            type_params: hir_type_params,
            const_params: hir_const_params,
            lifetime_params: vec![],
            is_variadic: false,
            is_async: func.is_async,
            is_fiber: func.is_fiber,
            effects: func.effects.clone(),
            is_pure: func.is_pure,
        })
    }

    /// Map a const generic parameter's declared type (`const N: usize`) to
    /// its HIR integer type. `usize`/`isize` are not grammar primitives —
    /// they parse to a named type — so normalize the common integer
    /// spellings by name; anything else defaults to `U64` (const shapes are
    /// non-negative sizes).
    fn const_param_hir_type(&self, ty: Option<&Type>) -> HirType {
        if let Some(Type::Named { id, .. }) = ty {
            if let Some(n) = self
                .type_registry
                .get_type_by_id(*id)
                .and_then(|d| d.name.resolve_global())
            {
                return match n.as_str() {
                    "isize" | "i64" => HirType::I64,
                    "i32" => HirType::I32,
                    "u32" => HirType::U32,
                    _ => HirType::U64,
                };
            }
        }
        match ty {
            Some(t) => self.convert_type(t),
            None => HirType::U64,
        }
    }

    /// Set function attributes
    fn set_function_attributes(&self, hir_func: &mut HirFunction, func: &TypedFunction) {
        // Set visibility-based attributes
        match func.visibility {
            Visibility::Public => {
                hir_func.attributes.hot = true; // Public functions might be hot
            }
            Visibility::Private => {
                hir_func.attributes.inline = crate::hir::InlineHint::Hint;
            }
            _ => {}
        }

        // Set calling convention. All user-defined functions get `C` —
        // i.e. the platform default ABI (SysV on Unix x86_64,
        // WindowsFastcall on x86_64-msvc, AppleAarch64 on ARM macOS).
        //
        // The previous policy (`Public → C`, otherwise → `Fast`) was a
        // foot-gun for embedders: any host that obtains a function
        // pointer via `CraneliftBackend::get_function_ptr` invariably
        // transmutes it as `extern "C" fn(...)` and invokes it through
        // the platform ABI. Cranelift's `CallConv::Fast` register
        // layout overlaps with SysV closely enough that those calls
        // happened to work on macOS / Linux x86_64 / Apple aarch64 by
        // coincidence — but on `x86_64-pc-windows-msvc` the Microsoft
        // x64 ABI (rcx/rdx/r8/r9 + 32-byte shadow space + rax return)
        // diverges sharply, and the call corrupts argument registers
        // or the return value. A generated FSM guard fn (a
        // private TypedFunction returning i32, invoked from Rust as
        // `extern "C" fn() -> i32`) hit this on Windows CI as a
        // 0xC0000005 access violation. Defaulting every user function
        // to `C` removes the coincidence — the ABI matches the
        // transmute everywhere.
        hir_func.calling_convention = crate::hir::CallingConvention::C;

        let annotated = |name: &str| {
            func.annotations
                .iter()
                .any(|a| a.name.as_str() == Some(name))
        };
        // `@cold`: rarely runs, so it is never worth copying into a
        // caller. `@noinline`: stays a call whatever its size.
        if annotated("cold") {
            hir_func.attributes.cold = true;
            hir_func.attributes.hot = false;
        }
        if annotated("noinline") {
            hir_func.attributes.no_inline = true;
            hir_func.attributes.inline = crate::hir::InlineHint::Never;
        }
        hir_func.attributes.strict_fp = annotated("strict_fp");
        // Facts about the error-flag global the frontend proved: see
        // `FunctionAttributes::sets_error_flag`, `nothrow` and
        // `queries_error_flag`.
        hir_func.attributes.sets_error_flag = annotated("sets_error_flag");
        hir_func.attributes.nothrow = annotated("nothrow");
        hir_func.attributes.queries_error_flag = annotated("queries_error_flag");
        // `@inline_always`: the inliner copies it into every caller its
        // size and recursion rules allow.
        if annotated("inline_always") {
            hir_func.attributes.inline = crate::hir::InlineHint::Always;
            hir_func.attributes.always_inline = true;
        }
        // `@cooperative` (short alias `@coop`) marks an async function whose
        // fiber steps may interleave at the executor's yield points. Recorded
        // here so both spellings are recognized; the interleaving lowering
        // that acts on it is a later phase.
        hir_func.attributes.cooperative = annotated("cooperative") || annotated("coop");
    }

    /// Compute parameter attributes
    fn compute_param_attributes(&self, ty: &Type, mutability: Mutability) -> ParamAttributes {
        let mut attrs = ParamAttributes::default();

        // Large structs passed by reference
        if self.is_large_type(ty) {
            attrs.by_ref = true;
        }

        // Immutable references are readonly
        if matches!(ty, Type::Reference { .. }) && mutability == Mutability::Immutable {
            attrs.readonly = true;
            attrs.noalias = true;
        }

        // Non-null pointers
        if matches!(ty, Type::Reference { .. }) {
            attrs.nonnull = true;
        }

        attrs
    }

    /// Check if a type is considered "large" for ABI decisions
    fn is_large_type(&self, ty: &Type) -> bool {
        // Use precise TargetData size calculation
        // Types larger than 16 bytes are typically passed by reference in most ABIs
        matches!(ty, Type::Struct { .. } | Type::Tuple(_) if self.target_data.size_of(ty) > 16)
    }

    /// Get the size of a type in bytes (delegates to TargetData)
    fn estimate_type_size(&self, ty: &Type) -> usize {
        self.target_data.size_of(ty)
    }

    /// Convert a lifetime from TypedAST to HIR
    fn convert_lifetime(&self, lifetime: &zyntax_typed_ast::Lifetime) -> crate::hir::HirLifetime {
        crate::hir::HirLifetime {
            id: crate::hir::LifetimeId::new(),
            name: Some(lifetime.name),
            bounds: lifetime
                .bounds
                .iter()
                .map(|bound| match bound {
                    zyntax_typed_ast::LifetimeBound::Outlives(other) => {
                        crate::hir::LifetimeBound::Outlives(crate::hir::LifetimeId::new())
                    }
                    zyntax_typed_ast::LifetimeBound::Static => crate::hir::LifetimeBound::Static,
                })
                .collect(),
        }
    }

    fn try_parse_builtin_simd_type(name: InternedString) -> Option<HirType> {
        let raw = name.resolve_global()?;
        let (elem_ty, lanes) = match raw.as_str() {
            "f32x4" => (HirType::F32, 4),
            "f64x2" => (HirType::F64, 2),
            "i32x4" => (HirType::I32, 4),
            "i64x2" => (HirType::I64, 2),
            _ => return None,
        };
        Some(HirType::Vector(Box::new(elem_ty), lanes))
    }

    fn looks_like_simd_alias(name: InternedString) -> bool {
        let Some(raw) = name.resolve_global() else {
            return false;
        };
        let Some((prefix, lanes_str)) = raw.split_once('x') else {
            return false;
        };
        if lanes_str.parse::<u32>().is_err() {
            return false;
        }
        matches!(
            prefix,
            "f16" | "f32" | "f64" | "i8" | "i16" | "i32" | "i64" | "u8" | "u16" | "u32" | "u64"
        )
    }

    /// Convert frontend type to HIR type
    /// Convert a type to its ABI representation (for function signatures)
    /// Abstract types are converted to their underlying types for zero-cost abstraction
    fn convert_type_to_abi(&self, ty: &Type) -> HirType {
        // For abstract types, use the underlying type for ABI
        if let Type::Named { id, .. } = ty {
            if let Some(type_def) = self.type_registry.get_type_by_id(*id) {
                if let zyntax_typed_ast::TypeKind::Abstract {
                    underlying_type, ..
                } = &type_def.kind
                {
                    log::trace!(
                        "[CONVERT_ABI] Abstract type '{}' → underlying ABI type",
                        type_def.name.resolve_global().unwrap_or_default()
                    );
                    return self.convert_type(underlying_type);
                }
            }
        }
        // For non-abstract types, use normal conversion
        self.convert_type(ty)
    }

    /// Specialize a generic struct's field type by the use-site type and
    /// const arguments at monomorphization.
    ///
    /// `type_subst` maps each ordinary type-parameter name to its concrete
    /// type argument (`T` → `f32`); `const_subst` maps each const-parameter
    /// name to its concrete value (`N` → `4`). The walk:
    ///   - replaces a bare parameter reference — whether stored as
    ///     `Unresolved(T)`, a named `TypeVar`, or a `Named` placeholder whose
    ///     resolved name matches a type parameter — with its type argument;
    ///   - replaces an array size / `Named` const arg of
    ///     `ConstValue::Variable(N)` with the matching const argument
    ///     (`[T; N]` → `[f32; 4]`);
    ///   - recurses into array element types and `Named` type arguments.
    /// Unmatched parameters are left untouched.
    fn substitute_field_type(
        &self,
        ty: &Type,
        type_subst: &std::collections::HashMap<zyntax_typed_ast::InternedString, Type>,
        const_subst: &std::collections::HashMap<
            zyntax_typed_ast::InternedString,
            zyntax_typed_ast::ConstValue,
        >,
    ) -> Type {
        use zyntax_typed_ast::ConstValue;

        // Resolve a const value, replacing a matching `Variable(N)`.
        let resolve_const = |cv: &ConstValue| -> ConstValue {
            if let ConstValue::Variable(n) = cv {
                if let Some(replacement) = const_subst.get(n) {
                    return replacement.clone();
                }
            }
            cv.clone()
        };

        match ty {
            Type::Unresolved(name) => type_subst.get(name).cloned().unwrap_or_else(|| ty.clone()),
            Type::TypeVar(tv) => tv
                .name
                .and_then(|n| type_subst.get(&n))
                .cloned()
                .unwrap_or_else(|| ty.clone()),
            Type::Named {
                id,
                type_args,
                const_args,
                variance,
                nullability,
            } => {
                // A bare reference to a type parameter lowers to a `Named`
                // placeholder carrying no args; match it by its resolved name.
                if type_args.is_empty() && const_args.is_empty() {
                    if let Some(def) = self.type_registry.get_type_by_id(*id) {
                        if let Some(replacement) = type_subst.get(&def.name) {
                            return replacement.clone();
                        }
                    }
                }
                Type::Named {
                    id: *id,
                    type_args: type_args
                        .iter()
                        .map(|a| self.substitute_field_type(a, type_subst, const_subst))
                        .collect(),
                    const_args: const_args.iter().map(&resolve_const).collect(),
                    variance: variance.clone(),
                    nullability: *nullability,
                }
            }
            Type::Array {
                element_type,
                size,
                nullability,
            } => Type::Array {
                element_type: Box::new(self.substitute_field_type(
                    element_type,
                    type_subst,
                    const_subst,
                )),
                size: size.as_ref().map(&resolve_const),
                nullability: *nullability,
            },
            _ => ty.clone(),
        }
    }

    /// The registry entry that actually declares `id`'s layout.
    ///
    /// A use site can register a placeholder under a name the program
    /// also declares, leaving two entries where only one has fields.
    /// Returns `id` unchanged unless it names a fieldless entry that a
    /// same-named entry with fields supersedes, so a type that is
    /// genuinely fieldless (an `extern struct`) is left alone.
    fn declaring_type_id(&self, id: zyntax_typed_ast::TypeId) -> zyntax_typed_ast::TypeId {
        let Some(def) = self.type_registry.get_type_by_id(id) else {
            return id;
        };
        if !def.fields.is_empty() {
            return id;
        }
        let Some(name) = def.name.resolve_global() else {
            return id;
        };
        self.type_registry
            .get_all_types()
            .find(|other| !other.fields.is_empty() && other.name.as_str() == Some(name.as_str()))
            .map(|other| other.id)
            .unwrap_or(id)
    }

    /// How a struct, tuple, enum, optional or result holds a value of type
    /// `ty`: as `SsaBuilder::component_type` says.
    fn component_type(&self, ty: &Type) -> HirType {
        let is_list = match ty {
            Type::Array { size: None, .. } => true,
            Type::Named { id, .. } => self
                .type_registry
                .get_type_by_id(*id)
                .is_some_and(|def| def.name.as_str() == Some("List")),
            _ => false,
        };
        if is_list {
            return HirType::Ptr(std::sync::Arc::new(crate::ssa::list_header_type()));
        }
        self.convert_type(ty)
    }

    fn convert_type(&self, ty: &Type) -> HirType {
        use zyntax_typed_ast::PrimitiveType;

        match ty {
            Type::Never => HirType::Void,
            Type::Primitive(prim) => match prim {
                PrimitiveType::Bool => HirType::Bool,
                PrimitiveType::I8 => HirType::I8,
                PrimitiveType::I16 => HirType::I16,
                PrimitiveType::I32 => HirType::I32,
                PrimitiveType::I64 => HirType::I64,
                PrimitiveType::I128 => HirType::I128,
                PrimitiveType::U8 => HirType::U8,
                PrimitiveType::U16 => HirType::U16,
                PrimitiveType::U32 => HirType::U32,
                PrimitiveType::U64 => HirType::U64,
                PrimitiveType::U128 => HirType::U128,
                PrimitiveType::F32 => HirType::F32,
                PrimitiveType::F64 => HirType::F64,
                PrimitiveType::Unit => HirType::Void,
                PrimitiveType::Char => HirType::U32, // Unicode scalar
                PrimitiveType::String => HirType::Ptr(std::sync::Arc::new(HirType::I8)),
                PrimitiveType::USize => HirType::USize,
                PrimitiveType::ISize => HirType::ISize,
                _ => HirType::I64, // Default
            },

            Type::Optional(inner) => crate::hir::optional_type(self.component_type(inner)),
            Type::Fiber(inner) => HirType::Fiber(Box::new(self.component_type(inner))),
            Type::Result { ok_type, err_type } => {
                crate::hir::result_type(self.component_type(ok_type), self.component_type(err_type))
            }
            Type::Union(members) => {
                crate::hir::anonymous_union_type(members.iter().map(|t| self.component_type(t)))
            }
            Type::Tuple(types) if types.is_empty() => HirType::Void,
            Type::Tuple(types) => HirType::Struct(crate::hir::HirStructType {
                name: None,
                fields: types.iter().map(|t| self.component_type(t)).collect(),
                packed: false,
            }),

            Type::Reference {
                ty,
                mutability,
                lifetime,
                ..
            } => {
                // Convert lifetime if present
                let hir_lifetime = if let Some(lt) = lifetime {
                    self.convert_lifetime(lt)
                } else {
                    // Anonymous lifetime
                    crate::hir::HirLifetime {
                        id: crate::hir::LifetimeId::new(),
                        name: None,
                        bounds: vec![],
                    }
                };

                HirType::Ref {
                    lifetime: Box::new(hir_lifetime),
                    pointee: std::sync::Arc::new(self.convert_type(ty)),
                    mutable: *mutability == Mutability::Mutable,
                }
            }

            Type::Array {
                element_type,
                size: Some(size_val),
                ..
            } => {
                let size = match size_val {
                    zyntax_typed_ast::ConstValue::UInt(u) => *u,
                    zyntax_typed_ast::ConstValue::Int(i) => *i as u64,
                    _ => 0,
                };
                HirType::Array(std::sync::Arc::new(self.component_type(element_type)), size)
            }
            Type::Array { size: None, .. } => crate::ssa::list_header_type(),

            Type::Function {
                params,
                return_type,
                is_varargs,
                ..
            } => {
                // Note: Lifetime parameters are embedded in the parameter types themselves
                // (e.g., Type::Reference contains lifetime information). They are preserved
                // during convert_type() and don't need separate tracking here.
                let ret = self.convert_type(return_type);
                HirType::Function(Box::new(crate::hir::HirFunctionType {
                    params: params.iter().map(|p| self.convert_type(&p.ty)).collect(),
                    returns: if ret == HirType::Void {
                        vec![]
                    } else {
                        vec![ret]
                    },
                    lifetime_params: vec![], // Lifetimes tracked in parameter types
                    is_variadic: *is_varargs,
                }))
            }

            Type::Projection { base, item } => {
                // Handle projections like T::AssocType
                // For now, we don't have full associated type information in TypedAST
                // This will be used when TypedAST is extended with associated types
                // TODO: Enhance when TypedAST gets AssociatedType variant with trait_id
                HirType::Opaque(*item)
            }

            Type::Associated {
                trait_name,
                type_name,
            } => {
                // Associated types in traits (not yet fully integrated)
                // TODO: Resolve using trait_name and type_name when trait registry is enhanced
                HirType::Opaque(*type_name)
            }

            Type::Extern { name, .. } => {
                // External/opaque types from ZRTL plugins
                // These are represented as opaque pointers at the HIR level
                HirType::Opaque(*name)
            }

            Type::Unresolved(name) => {
                // Look up the type in TypeRegistry - first try aliases, then try named types
                if let Some(resolved_type) = self.type_registry.resolve_alias(*name) {
                    // Recursively convert the resolved type
                    self.convert_type(resolved_type)
                } else if let Some(type_def) = self.type_registry.get_type_by_name(*name) {
                    // Found a named type (struct, enum, etc.) - convert it as Named type
                    let named_type = Type::Named {
                        id: type_def.id,
                        type_args: vec![],
                        const_args: vec![],
                        variance: vec![],
                        nullability: zyntax_typed_ast::type_registry::NullabilityKind::NonNull,
                    };
                    self.convert_type(&named_type)
                } else if let Some(simd_ty) = Self::try_parse_builtin_simd_type(*name) {
                    simd_ty
                } else if Self::looks_like_simd_alias(*name) {
                    self.emit_diagnostic(
                        LoweringDiagnostic::warning(format!(
                            "unsupported SIMD type `{}`",
                            name.resolve_global().unwrap_or_default()
                        ))
                        .with_help("supported SIMD types: f32x4, f64x2, i32x4, i64x2"),
                    );
                    HirType::Opaque(*name)
                } else if let Some(prim) = name
                    .resolve_global()
                    .and_then(|n| zyntax_typed_ast::PrimitiveType::from_type_name(&n))
                {
                    // A primitive spelled as a bare name. `impl f64 { ... }`
                    // types its `self` from the impl target, which the
                    // parser records as a name rather than a resolved type.
                    self.convert_type(&Type::Primitive(prim))
                } else if name
                    .resolve_global()
                    .is_some_and(|n| crate::cast_classify::is_optional_type_name(&n))
                {
                    // The language's optional, reaching lowering as a bare
                    // name because the spelling lost its argument on the
                    // way. The payload is unknown, so it lowers as an
                    // optional over a dynamic value rather than as an
                    // undeclared nominal type.
                    self.convert_type(&Type::Optional(Box::new(Type::Any)))
                } else {
                    let type_name = name.resolve_global().unwrap_or_default();
                    // Suppress warnings for generic type params (T, U, E, etc.)
                    // These are known false positives from stdlib generic types
                    let is_generic_param =
                        type_name.len() <= 2 && type_name.chars().all(|c| c.is_ascii_uppercase());
                    if !is_generic_param {
                        self.emit_diagnostic(
                            LoweringDiagnostic::warning(format!(
                                "could not resolve type `{}`",
                                type_name
                            ))
                            .with_note("this type will be treated as a dynamically typed value"),
                        );
                    }
                    HirType::I64 // Fallback
                }
            }

            Type::Named {
                id,
                type_args,
                const_args,
                ..
            } => {
                // A name can reach the registry twice, once as the
                // placeholder a use site created and once as the
                // declaration. Only the declaration carries the fields,
                // so converting the placeholder would give a fieldless
                // struct whose field offsets are all wrong.
                let id = &self.declaring_type_id(*id);
                // Look up type definition in registry
                if let Some(type_def) = self.type_registry.get_type_by_id(*id) {
                    // `Array<T, N>` with a concrete const size lowers to a
                    // fixed-size HIR array (the `[T; N]` spelling takes the
                    // `Type::Array` path instead). A const-generic *variable*
                    // size resolves to no literal here and falls through to
                    // normal handling until monomorphization binds it.
                    if type_def.name.as_str() == Some("Array") {
                        let literal_size = const_args.iter().find_map(|c| match c {
                            zyntax_typed_ast::ConstValue::UInt(u) => Some(*u),
                            zyntax_typed_ast::ConstValue::Int(i) => Some((*i).max(0) as u64),
                            _ => None,
                        });
                        if let Some(size) = literal_size {
                            let elem = type_args
                                .first()
                                .map(|t| self.component_type(t))
                                .unwrap_or(HirType::I64);
                            return HirType::Array(std::sync::Arc::new(elem), size);
                        }
                    }
                    // Phase I.1: Resume<T> is the reified continuation
                    // passed to resumable effect handlers. Represented in HIR
                    // as `Ptr(U8)` — opaque pointer to a `Resume` struct
                    // (defined in `effect_runtime.rs::Resume`, layout
                    // `{poll_fn_ptr, state_machine_ptr, result_slot_offset,
                    // next_state}`). The struct itself stays opaque at the
                    // HIR/Cranelift level; the runtime symbol
                    // `__zyntax_effect_resume` reinterprets the pointer.
                    // Under the placeholder ABI (Phase H), the pointer is
                    // always null and the runtime symbol just returns the
                    // value — Phase I.2 will replace the perform-site
                    // padding with real struct allocation.
                    if type_def.name.as_str() == Some("Resume") {
                        return HirType::Ptr(std::sync::Arc::new(HirType::U8));
                    }

                    if let Some(header) = crate::ssa::undeclared_list_layout(type_def) {
                        return header;
                    }

                    match &type_def.kind {
                        zyntax_typed_ast::TypeKind::Struct { fields, .. } => {
                            // A node type holds two of its own kind. Expanding
                            // those reaches the same two fields again, so a
                            // definition that mentions itself is carried as the
                            // name alone the second time round and the layout
                            // is expanded again at the use site that needs one.
                            if !self.converting.borrow_mut().insert(type_def.name) {
                                let opaque = HirType::Struct(crate::hir::HirStructType {
                                    name: Some(type_def.name),
                                    fields: Vec::new().into(),
                                    packed: false,
                                });
                                return if type_def.metadata.is_reference {
                                    HirType::Ptr(std::sync::Arc::new(opaque))
                                } else {
                                    opaque
                                };
                            }
                            // Convert struct fields, specializing field types by
                            // the use-site type/const arguments so a generic
                            // `Buffer<T, const N>` used as `Buffer<f32, 4>` lowers
                            // its `data: [T; N]` field to `Array(F32, 4)`.
                            let field_types: Vec<_> =
                                if type_args.is_empty() && const_args.is_empty() {
                                    // Plain / non-instantiated use — behavior unchanged.
                                    fields
                                        .iter()
                                        .map(|field| self.component_type(&field.ty))
                                        .collect()
                                } else {
                                    // Build name→arg maps from the declared params
                                    // (split by kind, in declaration order) zipped
                                    // against the use-site args.
                                    let type_subst: std::collections::HashMap<_, _> = type_def
                                        .type_params
                                        .iter()
                                        .filter(|tp| !tp.is_const)
                                        .map(|tp| tp.name)
                                        .zip(type_args.iter().cloned())
                                        .collect();
                                    let const_subst: std::collections::HashMap<_, _> = type_def
                                        .type_params
                                        .iter()
                                        .filter(|tp| tp.is_const)
                                        .map(|tp| tp.name)
                                        .zip(const_args.iter().cloned())
                                        .collect();
                                    fields
                                        .iter()
                                        .map(|field| {
                                            // Substitute both the type param (`T` → `f32`)
                                            // and const param (`N` → `4`) into the field
                                            // type, then lower.
                                            let subst = self.substitute_field_type(
                                                &field.ty,
                                                &type_subst,
                                                &const_subst,
                                            );
                                            self.component_type(&subst)
                                        })
                                        .collect()
                                };
                            self.converting.borrow_mut().remove(&type_def.name);

                            // Strict V1 reference-class lowering: classes
                            // annotated with `@reference` use heap layout —
                            // instances are pointers to the struct rather
                            // than value-typed aggregates.
                            if type_def.metadata.is_reference {
                                // Ahead of the fields, the word the type owns.
                                let fields = crate::object_header::has_header(type_def)
                                    .then(crate::object_header::header_field)
                                    .into_iter()
                                    .chain(field_types)
                                    .collect();
                                return HirType::Ptr(std::sync::Arc::new(HirType::Struct(
                                    crate::hir::HirStructType {
                                        name: Some(type_def.name),
                                        fields,
                                        packed: false,
                                    },
                                )));
                            }

                            HirType::Struct(crate::hir::HirStructType {
                                name: Some(type_def.name),
                                fields: field_types.into(),
                                packed: false,
                            })
                        }

                        zyntax_typed_ast::TypeKind::Enum { variants } => {
                            // Convert enum to discriminated union
                            let hir_variants: Vec<_> = variants
                                .iter()
                                .enumerate()
                                .map(|(variant_index, variant)| {
                                    let substitute = |ty: &Type| {
                                        zyntax_typed_ast::TypeRegistry::substitute_type_params(
                                            ty,
                                            &type_def.type_params,
                                            type_args,
                                        )
                                    };
                                    let variant_ty = match &variant.fields {
                                        zyntax_typed_ast::VariantFields::Unit => HirType::Void,
                                        zyntax_typed_ast::VariantFields::Tuple(types)
                                            if types.len() == 1 =>
                                        {
                                            self.component_type(&substitute(&types[0]))
                                        }
                                        zyntax_typed_ast::VariantFields::Tuple(types) => {
                                            let fields: Vec<_> = types
                                                .iter()
                                                .map(|ty| self.component_type(&substitute(ty)))
                                                .collect();
                                            HirType::Struct(crate::hir::HirStructType {
                                                name: None,
                                                fields: fields.into(),
                                                packed: false,
                                            })
                                        }
                                        zyntax_typed_ast::VariantFields::Named(fields) => {
                                            let field_types: Vec<_> = fields
                                                .iter()
                                                .map(|field| {
                                                    self.component_type(&substitute(&field.ty))
                                                })
                                                .collect();
                                            HirType::Struct(crate::hir::HirStructType {
                                                name: Some(variant.name),
                                                fields: field_types.into(),
                                                packed: false,
                                            })
                                        }
                                    };

                                    crate::hir::HirUnionVariant {
                                        name: variant.name,
                                        ty: variant_ty,
                                        discriminant: variant
                                            .discriminant
                                            .unwrap_or(variant_index as i64)
                                            as u64,
                                    }
                                })
                                .collect();

                            HirType::Union(Box::new(crate::hir::HirUnionType {
                                name: Some(type_def.name),
                                variants: hir_variants,
                                discriminant_type: Box::new(HirType::U32),
                                is_c_union: false,
                            }))
                        }

                        zyntax_typed_ast::TypeKind::Abstract { .. } => {
                            // Abstract types are zero-cost wrappers with struct layout
                            // Convert them as structs so field access works
                            // Fields are stored in type_def.fields, not in the TypeKind::Abstract itself
                            if !self.converting.borrow_mut().insert(type_def.name) {
                                return HirType::Struct(crate::hir::HirStructType {
                                    name: Some(type_def.name),
                                    fields: Vec::new().into(),
                                    packed: false,
                                });
                            }
                            let field_types: Vec<_> = type_def
                                .fields
                                .iter()
                                .map(|field| self.component_type(&field.ty))
                                .collect();
                            self.converting.borrow_mut().remove(&type_def.name);

                            log::trace!(
                                "[CONVERT TYPE] Abstract type '{}' → struct with {} fields",
                                type_def.name.resolve_global().unwrap_or_default(),
                                field_types.len()
                            );

                            HirType::Struct(crate::hir::HirStructType {
                                name: Some(type_def.name),
                                fields: field_types.into(),
                                packed: false,
                            })
                        }

                        zyntax_typed_ast::TypeKind::Interface { .. } => {
                            // Interfaces/Traits become opaque for now
                            // Full trait support requires vtable generation
                            HirType::Opaque(type_def.name)
                        }

                        zyntax_typed_ast::TypeKind::Alias { target } => {
                            // Recursively resolve alias
                            self.convert_type(target)
                        }

                        _ => HirType::Opaque(type_def.name),
                    }
                } else {
                    // Type not found - create opaque placeholder
                    // Use a simple string representation
                    HirType::I64 // Fallback
                }
            }

            Type::TypeVar(tv)
                if tv.kind == zyntax_typed_ast::TypeVarKind::Parameter && tv.name.is_some() =>
            {
                HirType::Opaque(tv.name.unwrap())
            }
            Type::Any => crate::zrtl::dynamic_box_pointer_type(),
            Type::Vector(inner, lanes) => {
                // First-class SIMD surface type lowers directly to the
                // HIR vector variant — identical shape to the builtin
                // name bridge (`f32x4` → `Vector(F32, 4)`), so both the
                // typed and stringly spellings converge on inline vector
                // instructions in every backend.
                HirType::Vector(Box::new(self.convert_type(inner)), *lanes as u32)
            }

            _ => HirType::I64, // Default for unsupported types
        }
    }

    /// The module's globals by name, with their ids and types. Literal globals
    /// added while lowering bodies are private and never enter this table.
    fn module_globals(&mut self) -> Arc<crate::ssa::ModuleGlobals> {
        Arc::clone(self.ssa_globals.get_or_insert_with(|| {
            Arc::new(
                self.symbols
                    .globals
                    .iter()
                    .filter_map(|(name, id)| {
                        // A linked global is where the module is going, not in it.
                        let global =
                            self.module.globals.get(id).or_else(|| {
                                Self::prelowered_global(&self.config.prelowered, *id)
                            })?;
                        let constant = global.initializer.as_ref().filter(|c| {
                            global.is_const
                                && match c {
                                    HirConstant::String(_) => {
                                        matches!(&global.ty, HirType::Ptr(to) if **to == HirType::I8)
                                    }
                                    c => crate::value_layout::is_scalar_of(c, &global.ty),
                                }
                        });
                        Some((
                            *name,
                            crate::ssa::ModuleGlobal {
                                id: *id,
                                ty: global.ty.clone(),
                                constant: constant.cloned(),
                            },
                        ))
                    })
                    .collect(),
            )
        }))
    }

    fn lower_global_variable(
        &mut self,
        var: &zyntax_typed_ast::TypedVariable,
    ) -> CompilerResult<()> {
        self.ssa_globals = None;
        // A declaration explicitly exposes a prelowered global by name.
        if let Some(id) = self.prelowered_global_id(var.name) {
            self.symbols.globals.insert(var.name, id);
            if !self.config.linked.contains(&id)
                && let Some(global) = Self::prelowered_global(&self.config.prelowered, id)
            {
                let global = self
                    .module
                    .globals
                    .entry(id)
                    .or_insert_with(|| global.clone());
                global.error_flag |= self.config.error_flag_global == Some(var.name);
            }
            return Ok(());
        }
        // A list global holds its header's address, as a list element does,
        // so every function names the one list and sees it grow.
        let hir_type = match &var.ty {
            Type::Array { size: None, .. } => {
                HirType::Ptr(std::sync::Arc::new(crate::ssa::list_header_type()))
            }
            ty => self.convert_type(ty),
        };

        // Evaluate initializer expression if present
        let initializer = if let Some(init_expr) = &var.initializer {
            let constant = self
                .eval_const_expression(&init_expr.node, &hir_type)
                .and_then(|constant| match constant {
                    HirConstant::String(_) if var.mutability == Mutability::Mutable => {
                        Err(crate::CompilerError::Analysis(
                            "a global that changes cannot start as a string".into(),
                        ))
                    }
                    constant => Ok(constant),
                });
            let constant = constant.map_err(|e| {
                let reason = match e {
                    crate::CompilerError::Analysis(reason) => reason,
                    other => other.to_string(),
                };
                crate::CompilerError::Lowering(format!(
                    "global '{}' starts as something other than a constant: {reason} (at {}..{})",
                    var.name.as_str().unwrap_or("?"),
                    init_expr.span.start,
                    init_expr.span.end
                ))
            })?;
            Some(constant)
        } else {
            None
        };

        let global = crate::hir::HirGlobal {
            id: crate::hir::HirId::new(),
            name: var.name,
            ty: hir_type,
            initializer,
            is_const: var.mutability == Mutability::Immutable,
            is_thread_local: false,
            error_flag: self.config.error_flag_global == Some(var.name),
            linkage: self.convert_linkage(var.visibility),
            visibility: self.convert_visibility(var.visibility),
        };

        self.symbols.globals.insert(var.name, global.id);
        self.module.add_global(global);

        Ok(())
    }

    /// Lower an enum declaration to HIR Union type
    fn lower_enum(
        &mut self,
        enum_decl: &zyntax_typed_ast::typed_ast::TypedEnum,
    ) -> CompilerResult<()> {
        use crate::hir::{HirType, HirUnionType, HirUnionVariant};
        use zyntax_typed_ast::typed_ast::TypedVariantFields;

        // Determine discriminant type based on number of variants
        let discriminant_type = if enum_decl.variants.len() <= 256 {
            HirType::U8
        } else if enum_decl.variants.len() <= 65536 {
            HirType::U16
        } else {
            HirType::U32
        };

        // Convert variants
        let mut hir_variants = Vec::new();
        for (variant_idx, variant) in enum_decl.variants.iter().enumerate() {
            // Determine discriminant value
            let discriminant = if let Some(disc_expr) = &variant.discriminant {
                // Evaluate constant expression for explicit discriminant
                match self.eval_const_expression(&disc_expr.node, &discriminant_type) {
                    Ok(crate::hir::HirConstant::U8(v)) => v as u64,
                    Ok(crate::hir::HirConstant::U16(v)) => v as u64,
                    Ok(crate::hir::HirConstant::U32(v)) => v as u64,
                    Ok(crate::hir::HirConstant::U64(v)) => v,
                    Ok(crate::hir::HirConstant::I8(v)) => v as u64,
                    Ok(crate::hir::HirConstant::I16(v)) => v as u64,
                    Ok(crate::hir::HirConstant::I32(v)) => v as u64,
                    Ok(crate::hir::HirConstant::I64(v)) => v as u64,
                    _ => {
                        self.emit_diagnostic(
                            LoweringDiagnostic::error(format!(
                                "Invalid discriminant for enum variant '{}'",
                                variant.name
                            ))
                            .with_primary(variant.span, "invalid discriminant value"),
                        );
                        variant_idx as u64
                    }
                }
            } else {
                variant_idx as u64
            };

            // Convert variant fields to HIR type
            let variant_ty = match &variant.fields {
                TypedVariantFields::Unit => {
                    // Unit variant - use void type
                    HirType::Void
                }
                TypedVariantFields::Tuple(field_types) => {
                    if field_types.len() == 1 {
                        // Single field - use type directly
                        self.convert_type(&field_types[0])
                    } else {
                        // Multiple fields - create tuple struct
                        let fields: Vec<HirType> =
                            field_types.iter().map(|ty| self.convert_type(ty)).collect();
                        HirType::Struct(crate::hir::HirStructType {
                            name: None, // Anonymous tuple struct
                            fields: fields.into(),
                            packed: false,
                        })
                    }
                }
                TypedVariantFields::Named(named_fields) => {
                    // Named fields - create named struct
                    let fields: Vec<HirType> = named_fields
                        .iter()
                        .map(|field| self.convert_type(&field.ty))
                        .collect();
                    HirType::Struct(crate::hir::HirStructType {
                        name: Some(variant.name), // Use variant name
                        fields: fields.into(),
                        packed: false,
                    })
                }
            };

            hir_variants.push(HirUnionVariant {
                name: variant.name,
                ty: variant_ty,
                discriminant,
            });
        }

        // Create HIR union type
        let union_type = HirUnionType {
            name: Some(enum_decl.name),
            variants: hir_variants,
            discriminant_type: Box::new(discriminant_type),
            is_c_union: false, // Tagged union with discriminant
        };

        // Register the enum type in the module
        // Look up the type ID from the type registry (should already be registered by type checker)
        if let Some(type_id) = self
            .type_registry
            .get_type_by_name(enum_decl.name)
            .map(|def| def.id)
        {
            self.module
                .types
                .insert(type_id, HirType::Union(Box::new(union_type)));
        } else if !enum_decl
            .name
            .resolve_global()
            .is_some_and(|n| crate::cast_classify::is_optional_type_name(&n))
        {
            // Type not found in registry - this shouldn't happen for well-typed programs
            self.emit_diagnostic(
                LoweringDiagnostic::warning(format!(
                    "Enum type '{}' not found in type registry",
                    enum_decl.name
                ))
                .with_primary(enum_decl.span, "unknown enum type"),
            );
        }

        Ok(())
    }

    /// Lower an algebraic effect declaration to HIR
    fn lower_effect(&mut self, effect: &TypedEffect) -> CompilerResult<()> {
        // Get the pre-registered effect ID
        let effect_id = *self.symbols.effects.get(&effect.name).ok_or_else(|| {
            crate::CompilerError::Lowering(format!(
                "Effect '{}' not found in symbol table",
                effect.name
            ))
        })?;

        // Convert type parameters
        let type_params: Vec<HirTypeParam> = effect
            .type_params
            .iter()
            .map(|tp| HirTypeParam {
                name: tp.name,
                constraints: vec![],
            })
            .collect();

        // Convert effect operations
        let operations: Vec<HirEffectOp> = effect
            .operations
            .iter()
            .map(|op| {
                // Convert operation type parameters
                let op_type_params: Vec<HirTypeParam> = op
                    .type_params
                    .iter()
                    .map(|tp| HirTypeParam {
                        name: tp.name,
                        constraints: vec![],
                    })
                    .collect();

                // Convert operation parameters
                let params: Vec<HirParam> = op
                    .params
                    .iter()
                    .map(|p| HirParam {
                        id: HirId::new(),
                        name: p.name,
                        ty: self.convert_type(&p.ty),
                        attributes: ParamAttributes::default(),
                        ownership: crate::hir::ParamOwnership::default(),
                    })
                    .collect();

                HirEffectOp {
                    id: HirId::new(),
                    name: op.name,
                    type_params: op_type_params,
                    params,
                    return_type: self.convert_type(&op.return_type),
                }
            })
            .collect();

        // Create HIR effect
        let hir_effect = HirEffect {
            id: effect_id,
            name: effect.name,
            type_params,
            operations,
        };

        // Add to module
        self.module.effects.insert(effect_id, hir_effect);

        Ok(())
    }

    /// Lower an effect handler declaration to HIR
    fn lower_effect_handler(&mut self, handler: &TypedEffectHandler) -> CompilerResult<()> {
        // Get the pre-registered handler ID
        let handler_id = *self.symbols.handlers.get(&handler.name).ok_or_else(|| {
            crate::CompilerError::Lowering(format!(
                "Handler '{}' not found in symbol table",
                handler.name
            ))
        })?;

        // Find the effect being handled
        let effect_id = *self
            .symbols
            .effects
            .get(&handler.effect_name)
            .ok_or_else(|| {
                crate::CompilerError::Lowering(format!(
                    "Effect '{}' not found for handler '{}'",
                    handler.effect_name, handler.name
                ))
            })?;

        // Convert type parameters
        let type_params: Vec<HirTypeParam> = handler
            .type_params
            .iter()
            .map(|tp| HirTypeParam {
                name: tp.name,
                constraints: vec![],
            })
            .collect();

        // Convert handler state fields
        let state_fields: Vec<HirHandlerField> = handler
            .fields
            .iter()
            .map(|f| HirHandlerField {
                name: f.name,
                ty: self.convert_type(&f.ty),
            })
            .collect();

        // Convert handler implementations
        // For now, we only store the metadata - actual implementation lowering
        // happens when we compile the handler's functions
        let implementations: Vec<HirEffectHandlerImpl> = handler
            .handlers
            .iter()
            .map(|impl_| {
                // Convert type parameters for this implementation
                let impl_type_params: Vec<HirTypeParam> = impl_
                    .type_params
                    .iter()
                    .map(|tp| HirTypeParam {
                        name: tp.name,
                        constraints: vec![],
                    })
                    .collect();

                // Convert parameters (including the resume continuation if present)
                let params: Vec<HirParam> = impl_
                    .params
                    .iter()
                    .map(|p| HirParam {
                        id: HirId::new(),
                        name: p.name,
                        ty: self.convert_type(&p.ty),
                        attributes: ParamAttributes::default(),
                        ownership: crate::hir::ParamOwnership::default(),
                    })
                    .collect();

                // Check if this handler is resumable (has a Resume parameter)
                let is_resumable = impl_.params.iter().any(|p| {
                    matches!(&p.ty, Type::Named { id, .. } if {
                        self.type_registry.get_type_by_id(*id)
                            .map(|def| def.name.as_str() == Some("Resume"))
                            .unwrap_or(false)
                    })
                });

                HirEffectHandlerImpl {
                    op_name: impl_.op_name,
                    type_params: impl_type_params,
                    params,
                    return_type: self.convert_type(&impl_.return_type),
                    entry_block: HirId::new(),
                    blocks: indexmap::IndexMap::new(), // Will be filled in when we compile the body
                    is_resumable,
                    is_async: impl_.is_async,
                }
            })
            .collect();

        // Create HIR effect handler
        let hir_handler = HirEffectHandler {
            id: handler_id,
            name: handler.name,
            effect_id,
            type_params,
            state_fields,
            implementations,
        };

        // Add to module
        self.module.handlers.insert(handler_id, hir_handler);

        Ok(())
    }

    /// Re-type expressions in a block that reference self parameters with resolved types
    fn retype_block_with_self(
        &self,
        block: &zyntax_typed_ast::TypedBlock,
        self_params: &[(zyntax_typed_ast::InternedString, zyntax_typed_ast::Type)], // (param_name, resolved_type)
    ) -> zyntax_typed_ast::TypedBlock {
        use zyntax_typed_ast::TypedBlock;

        log::trace!(
            "[RETYPE_BLOCK] Processing {} statements",
            block.statements.len()
        );
        let retyped_statements = block
            .statements
            .iter()
            .enumerate()
            .map(|(idx, stmt_node)| {
                log::trace!("[RETYPE_BLOCK] Processing statement {}", idx);
                self.retype_statement_with_self(stmt_node, self_params)
            })
            .collect();

        TypedBlock {
            statements: retyped_statements,
            span: block.span,
        }
    }

    /// Re-type a statement node's expressions that reference self parameters
    fn retype_statement_with_self(
        &self,
        stmt_node: &zyntax_typed_ast::TypedNode<zyntax_typed_ast::TypedStatement>,
        self_params: &[(zyntax_typed_ast::InternedString, zyntax_typed_ast::Type)],
    ) -> zyntax_typed_ast::TypedNode<zyntax_typed_ast::TypedStatement> {
        use zyntax_typed_ast::{TypedLet, TypedNode, TypedStatement};

        let retyped_stmt = match &stmt_node.node {
            TypedStatement::Expression(expr) => {
                let retyped = self.retype_expression_node_with_self(expr, self_params);
                TypedStatement::Expression(Box::new(retyped))
            }
            TypedStatement::Let(let_stmt) => TypedStatement::Let(TypedLet {
                name: let_stmt.name,
                ty: let_stmt.ty.clone(),
                mutability: let_stmt.mutability,
                initializer: let_stmt
                    .initializer
                    .as_ref()
                    .map(|init| Box::new(self.retype_expression_node_with_self(init, self_params))),
                span: let_stmt.span,
            }),
            TypedStatement::LetPattern(l) => {
                TypedStatement::LetPattern(zyntax_typed_ast::typed_ast::TypedLetPattern {
                    pattern: l.pattern.clone(),
                    initializer: Box::new(
                        self.retype_expression_node_with_self(&l.initializer, self_params),
                    ),
                    span: l.span,
                })
            }
            TypedStatement::Return(opt_expr) => TypedStatement::Return(
                opt_expr
                    .as_ref()
                    .map(|expr| Box::new(self.retype_expression_node_with_self(expr, self_params))),
            ),
            TypedStatement::Break(_)
            | TypedStatement::Continue
            | TypedStatement::Label(_)
            | TypedStatement::Goto(_) => stmt_node.node.clone(),
            TypedStatement::If(if_stmt) => {
                use zyntax_typed_ast::TypedIf;
                TypedStatement::If(TypedIf {
                    condition: Box::new(
                        self.retype_expression_node_with_self(&if_stmt.condition, self_params),
                    ),
                    then_block: self.retype_block_with_self(&if_stmt.then_block, self_params),
                    else_block: if_stmt
                        .else_block
                        .as_ref()
                        .map(|block| self.retype_block_with_self(block, self_params)),
                    span: if_stmt.span,
                })
            }
            TypedStatement::While(while_stmt) => {
                use zyntax_typed_ast::TypedWhile;
                TypedStatement::While(TypedWhile {
                    condition: Box::new(
                        self.retype_expression_node_with_self(&while_stmt.condition, self_params),
                    ),
                    body: self.retype_block_with_self(&while_stmt.body, self_params),
                    span: while_stmt.span,
                })
            }
            TypedStatement::For(for_stmt) => {
                use zyntax_typed_ast::TypedFor;
                TypedStatement::For(TypedFor {
                    pattern: for_stmt.pattern.clone(),
                    iterator: Box::new(
                        self.retype_expression_node_with_self(&for_stmt.iterator, self_params),
                    ),
                    body: self.retype_block_with_self(&for_stmt.body, self_params),
                })
            }
            TypedStatement::Block(block) => {
                TypedStatement::Block(self.retype_block_with_self(block, self_params))
            }
            // Handle other statement types that may contain expressions
            _ => stmt_node.node.clone(),
        };

        TypedNode::new(retyped_stmt, stmt_node.ty.clone(), stmt_node.span)
    }

    /// Re-type an expression node if it references a self parameter
    fn retype_expression_node_with_self(
        &self,
        expr_node: &zyntax_typed_ast::TypedNode<zyntax_typed_ast::TypedExpression>,
        self_params: &[(zyntax_typed_ast::InternedString, zyntax_typed_ast::Type)],
    ) -> zyntax_typed_ast::TypedNode<zyntax_typed_ast::TypedExpression> {
        use zyntax_typed_ast::{
            Type, TypedBinary, TypedCall, TypedExpression, TypedFieldAccess, TypedNode, TypedUnary,
        };

        let (retyped_expr, new_ty) = match &expr_node.node {
            // Variable reference - check if it's a self parameter and retype if needed
            TypedExpression::Variable(name) => {
                // Check if this variable is a self parameter
                if let Some((_, resolved_ty)) = self_params
                    .iter()
                    .find(|(param_name, _)| param_name == name)
                {
                    // Only retype if current type is Any or Unresolved
                    if matches!(expr_node.ty, Type::Any)
                        || matches!(expr_node.ty, Type::Unresolved(_))
                    {
                        return TypedNode::new(
                            TypedExpression::Variable(*name),
                            resolved_ty.clone(),
                            expr_node.span,
                        );
                    }
                }
                (expr_node.node.clone(), expr_node.ty.clone())
            }

            // Field access - retype the object expression and possibly update field type
            TypedExpression::Field(field_access) => {
                let retyped_object =
                    self.retype_expression_node_with_self(&field_access.object, self_params);
                let retyped_field_access = TypedFieldAccess {
                    object: Box::new(retyped_object),
                    field: field_access.field,
                };
                // Keep the original field result type - it should have been correctly typed by the parser
                (
                    TypedExpression::Field(retyped_field_access),
                    expr_node.ty.clone(),
                )
            }

            // Binary operation - retype both operands
            TypedExpression::Binary(binary) => {
                let retyped_binary = TypedBinary {
                    op: binary.op,
                    left: Box::new(
                        self.retype_expression_node_with_self(&binary.left, self_params),
                    ),
                    right: Box::new(
                        self.retype_expression_node_with_self(&binary.right, self_params),
                    ),
                };
                (
                    TypedExpression::Binary(retyped_binary),
                    expr_node.ty.clone(),
                )
            }

            // Unary operation - retype the operand
            TypedExpression::Unary(unary) => {
                let retyped_unary = TypedUnary {
                    op: unary.op,
                    operand: Box::new(
                        self.retype_expression_node_with_self(&unary.operand, self_params),
                    ),
                };
                (TypedExpression::Unary(retyped_unary), expr_node.ty.clone())
            }

            // Function call - retype callee and arguments
            TypedExpression::Call(call) => {
                let retyped_call = TypedCall {
                    callee: Box::new(
                        self.retype_expression_node_with_self(&call.callee, self_params),
                    ),
                    positional_args: call
                        .positional_args
                        .iter()
                        .map(|arg| self.retype_expression_node_with_self(arg, self_params))
                        .collect(),
                    named_args: call.named_args.clone(), // Named args don't need retyping of names
                    type_args: call.type_args.clone(),
                };
                (TypedExpression::Call(retyped_call), expr_node.ty.clone())
            }

            // Struct literal - retype field values
            TypedExpression::Struct(struct_lit) => {
                use zyntax_typed_ast::TypedStructLiteral;
                let retyped_struct = TypedStructLiteral {
                    name: struct_lit.name,
                    fields: struct_lit
                        .fields
                        .iter()
                        .map(|field_init| {
                            use zyntax_typed_ast::TypedFieldInit;
                            TypedFieldInit {
                                name: field_init.name,
                                value: Box::new(self.retype_expression_node_with_self(
                                    &field_init.value,
                                    self_params,
                                )),
                            }
                        })
                        .collect(),
                };
                (
                    TypedExpression::Struct(retyped_struct),
                    expr_node.ty.clone(),
                )
            }

            // Method call - retype the receiver and arguments
            TypedExpression::MethodCall(method_call) => {
                use zyntax_typed_ast::TypedMethodCall;
                let retyped_receiver =
                    self.retype_expression_node_with_self(&method_call.receiver, self_params);
                let retyped_positional_args = method_call
                    .positional_args
                    .iter()
                    .map(|arg| self.retype_expression_node_with_self(arg, self_params))
                    .collect();
                let retyped_method_call = TypedMethodCall {
                    receiver: Box::new(retyped_receiver),
                    method: method_call.method,
                    type_args: method_call.type_args.clone(),
                    positional_args: retyped_positional_args,
                    named_args: method_call.named_args.clone(),
                };
                (
                    TypedExpression::MethodCall(retyped_method_call),
                    expr_node.ty.clone(),
                )
            }

            // All other expression types - just clone
            _ => (expr_node.node.clone(), expr_node.ty.clone()),
        };

        TypedNode::new(retyped_expr, new_ty, expr_node.span)
    }

    /// Lower an impl block by extracting and lowering its methods
    fn lower_impl_block(
        &mut self,
        impl_block: &zyntax_typed_ast::typed_ast::TypedTraitImpl,
    ) -> CompilerResult<()> {
        use zyntax_typed_ast::{Type, TypeId, TypedFunction};

        log::trace!(
            "[LOWERING IMPL] Starting lower_impl_block for_type={:?}, trait_name={:?}, {} methods",
            impl_block.for_type,
            impl_block.trait_name,
            impl_block.methods.len()
        );

        // Resolve the implementing type if it's still unresolved
        // The parser uses Unresolved types, we need to look them up in the registry
        let implementing_type = self.registered_type(&impl_block.for_type);
        log::trace!(
            "[LOWERING] Impl block implementing_type after resolution: {:?}",
            implementing_type
        );

        // Check if this is an inherent impl (empty trait name) or a trait impl
        let trait_name_str = {
            let arena = self.arena.lock().unwrap();
            arena
                .resolve_string(impl_block.trait_name)
                .map(|s| s.to_string())
                .unwrap_or_else(|| String::new())
        };

        let is_inherent = trait_name_str.is_empty();
        log::trace!(
            "[LOWERING] Impl block is_inherent: {}, trait_name: '{}'",
            is_inherent,
            trait_name_str
        );

        // Check if the implementing type is an extern struct
        // For extern structs, methods should automatically map to ZRTL symbols
        let is_extern_struct = matches!(&implementing_type, Type::Extern { .. });
        let extern_type_name = if let Type::Extern { name, .. } = &implementing_type {
            let name_str = name.resolve_global().unwrap_or_default();
            // The extern type name may have a leading $ (runtime_prefix) - strip it for the base name
            // e.g., "$Tensor" -> "Tensor"
            let base_name = name_str.strip_prefix('$').unwrap_or(&name_str);
            Some(base_name.to_string())
        } else {
            None
        };
        log::trace!(
            "[LOWERING] is_extern_struct: {}, extern_type_name: {:?}",
            is_extern_struct,
            extern_type_name
        );

        // For trait impls, register the implementation in the type registry
        let trait_id = if !is_inherent {
            let trait_def = self
                .type_registry
                .get_trait_by_name(impl_block.trait_name)
                .ok_or_else(|| {
                    crate::CompilerError::Analysis(format!(
                        "Trait '{}' not found in registry",
                        trait_name_str
                    ))
                })?;
            Some(trait_def.id)
        } else {
            None
        };

        // Build MethodImpl list from the impl block methods
        let method_impls: Vec<zyntax_typed_ast::type_registry::MethodImpl> = impl_block
            .methods
            .iter()
            .map(|method| {
                // Build parameter definitions
                let params: Vec<zyntax_typed_ast::type_registry::ParamDef> = method
                    .params
                    .iter()
                    .map(|p| zyntax_typed_ast::type_registry::ParamDef {
                        name: p.name,
                        ty: p.ty.clone(),
                        is_self: p.is_self,
                        is_varargs: false,
                        is_mut: matches!(
                            p.mutability,
                            zyntax_typed_ast::type_registry::Mutability::Mutable
                        ),
                    })
                    .collect();

                // Convert TypedTypeParam to TypeParam
                let type_params: Vec<zyntax_typed_ast::type_registry::TypeParam> = method
                    .type_params
                    .iter()
                    .map(|tp| {
                        // Convert TypedTypeBound to TypeBound
                        let bounds: Vec<zyntax_typed_ast::type_registry::TypeBound> =
                            tp.bounds
                                .iter()
                                .filter_map(|bound| {
                                    match bound {
                                        zyntax_typed_ast::typed_ast::TypedTypeBound::Trait(
                                            trait_type,
                                        ) => {
                                            // Extract name and args from the trait type
                                            match trait_type {
                                Type::Named { id: _, type_args, .. } => {
                                    // Get the trait name from the type
                                    // For now, just use a placeholder since we don't have easy access to the name
                                    Some(zyntax_typed_ast::type_registry::TypeBound::Trait {
                                        name: zyntax_typed_ast::InternedString::new_global("Trait"),
                                        args: type_args.clone(),
                                    })
                                }
                                Type::Unresolved(name) => {
                                    Some(zyntax_typed_ast::type_registry::TypeBound::Trait {
                                        name: *name,
                                        args: vec![],
                                    })
                                }
                                _ => None,
                            }
                                        }
                                        _ => None, // Skip other bounds for now
                                    }
                                })
                                .collect();

                        zyntax_typed_ast::type_registry::TypeParam {
                            name: tp.name,
                            bounds,
                            variance: zyntax_typed_ast::type_registry::Variance::Invariant,
                            default: tp.default.clone(),
                            span: tp.span,
                            is_const: tp.is_const,
                            const_ty: tp.const_ty.clone(),
                        }
                    })
                    .collect();

                let method_sig = zyntax_typed_ast::type_registry::MethodSig {
                    name: method.name,
                    type_params,
                    params,
                    return_type: method.return_type.clone(),
                    where_clause: vec![],
                    is_static: false,
                    is_async: method.is_async,
                    visibility: zyntax_typed_ast::type_registry::Visibility::Public,
                    span: method.span,
                    is_extension: false,
                };

                zyntax_typed_ast::type_registry::MethodImpl {
                    signature: method_sig,
                    is_default: false,
                }
            })
            .collect();

        // Create ImplDef and register it (only for trait impls, not inherent impls)
        if let Some(tid) = trait_id {
            let impl_def = zyntax_typed_ast::type_registry::ImplDef {
                trait_id: tid,
                for_type: implementing_type.clone(),
                type_args: vec![],
                methods: method_impls,
                associated_types: std::collections::HashMap::new(),
                where_clause: vec![],
                span: impl_block.span,
            };

            // TODO: Register impl in type registry before lowering starts
            // self.type_registry is Arc (immutable), so we can't register here
            // For now, method resolution relies on mangled names being available in SSA phase
            log::trace!(
                "[LOWERING] Built impl def for trait {:?} for type {:?} (registration TODO)",
                tid,
                implementing_type
            );
            log::trace!("[LOWERING] ImplDef has {} methods", impl_def.methods.len());
        } else {
            log::trace!("[LOWERING] Skipping ImplDef creation for inherent impl (no trait)");
        }

        // For each method in the impl block, convert it to a function and lower it
        for (method_idx, method) in impl_block.methods.iter().enumerate() {
            log::trace!(
                "[LOWERING] Processing method {} of {}: {}",
                method_idx + 1,
                impl_block.methods.len(),
                method.name.resolve_global().unwrap_or_default()
            );

            // Resolve parameter types and track self parameters for body retyping
            let mut self_param_mappings: Vec<(zyntax_typed_ast::InternedString, Type)> = Vec::new();

            let params: Vec<zyntax_typed_ast::TypedParameter> = method
                .params
                .iter()
                .map(|p| {
                    log::trace!("[LOWERING] Param is_self={}, ty={:?}", p.is_self, p.ty);
                    let resolved_ty = if p.is_self
                        && (matches!(p.ty, Type::Any) || matches!(p.ty, Type::Unresolved(_)))
                    {
                        // Self parameter without explicit type -> use implementing type
                        log::trace!("[LOWERING] Resolving self param to {:?}", implementing_type);
                        let resolved = implementing_type.clone();
                        // Track this parameter for body retyping
                        self_param_mappings.push((p.name, resolved.clone()));
                        resolved
                    } else {
                        p.ty.clone()
                    };

                    zyntax_typed_ast::TypedParameter {
                        name: p.name,
                        ty: resolved_ty,
                        mutability: p.mutability,
                        kind: p.kind.clone(),
                        default_value: p.default_value.clone(),
                        attributes: p.attributes.clone(),
                        span: p.span,
                        // What the method stated, not the default. This
                        // rebuild dropped it, so `own self: T` parsed,
                        // lowered as a borrow, and a method saying it
                        // releases its receiver was accepted and
                        // ignored. Nothing else states consumption, so
                        // there was no way to say it at all.
                        ownership: p.ownership,
                    }
                })
                .collect();

            // Re-type the method body to update self references
            log::trace!(
                "[LOWERING] Retyping method body, self_param_mappings: {:?}",
                self_param_mappings
            );
            let retyped_body = method.body.as_ref().map(|body| {
                let result = self.retype_block_with_self(body, &self_param_mappings);
                log::trace!("[LOWERING] Retyping complete");
                result
            });

            // Resolve return type: convert Self -> implementing_type, Unresolved -> lookup
            let resolved_return_type =
                self.method_return_type(&method.return_type, &implementing_type);

            // Mangle the method name to include trait and type info
            // For extern struct methods WITH bodies (wrappers): use _zyntax_ext_{Type}_{method} to avoid ZRTL collision
            // For extern struct methods WITHOUT bodies: auto-map creates external function with ZRTL link
            // For regular structs: {TypeName}${method_name} or {TypeName}${TraitName}${method_name}
            let mangled_name = {
                let type_name = match &implementing_type {
                    Type::Named { id, .. } => {
                        if let Some(type_def) = self.type_registry.get_type_by_id(*id) {
                            type_def.name
                        } else {
                            method.name // Fallback to original name
                        }
                    }
                    Type::Extern { name, .. } => *name, // Use the extern struct's name
                    _ => method.name,                   // For other types, use original name
                };

                // For inherent impls (empty trait name), use simpler mangling
                if is_inherent {
                    let type_name_str = type_name
                        .resolve_global()
                        .unwrap_or_else(|| "UnknownType".to_string());
                    // Strip $ prefix if present (extern struct names have runtime_prefix)
                    let base_type_name = type_name_str.strip_prefix('$').unwrap_or(&type_name_str);
                    let method_name_str = method
                        .name
                        .resolve_global()
                        .unwrap_or_else(|| "unknown_method".to_string());

                    // Use consistent TypeName$method naming for all extern struct methods
                    // ZRTL symbols start with $ (e.g., $Tensor$sum_f32), so no collision
                    let mangled = format!("{}${}", base_type_name, method_name_str);
                    InternedString::new_global(&mangled)
                } else {
                    // For trait impls, include trait name
                    let trait_name = impl_block.trait_name;
                    self.mangle_trait_method_name(type_name, trait_name, method.name)
                }
            };

            log::trace!("[LOWERING] Mangled method name: {:?}", mangled_name);

            // Get the existing function_id from collect_declarations, or create new if missing
            // This ensures consistency between the two phases
            let function_id = if let Some(&existing_id) = self.symbols.functions.get(&mangled_name)
            {
                log::trace!(
                    "[LOWERING] Using existing function_id for {:?}",
                    mangled_name
                );
                existing_id
            } else {
                // Fallback: create new (shouldn't happen if collect_declarations ran first)
                log::trace!(
                    "[LOWERING] WARNING: Creating new function_id for {:?} (should have been pre-registered)",
                    mangled_name
                );
                let new_id = self.function_id_for(mangled_name);
                Arc::make_mut(&mut self.symbols.functions).insert(mangled_name, new_id);
                new_id
            };

            // For extern struct methods WITHOUT a body, create external function declaration
            // that automatically maps to ZRTL symbol: $TypeName$method_name
            // If the method has an explicit body, use that body as an override
            if is_extern_struct && method.body.is_none() {
                if let Some(ref type_name) = extern_type_name {
                    let method_name_str = method.name.resolve_global().unwrap_or_default();
                    // ZRTL symbol format: $TypeName$method_name (e.g., $Tensor$matmul)
                    let zrtl_symbol = format!("${}${}", type_name, method_name_str);
                    log::trace!(
                        "[LOWERING] Extern struct method: {} -> ZRTL symbol: {} (params: {})",
                        mangled_name.resolve_global().unwrap_or_default(),
                        zrtl_symbol,
                        params.len()
                    );

                    let (effects, with_handlers) =
                        zyntax_typed_ast::effect_annotation_lists(&method.annotations);
                    let func = TypedFunction {
                        name: mangled_name,
                        annotations: method.annotations.clone(),
                        effects,
                        with_handlers,
                        type_params: vec![],
                        params,
                        return_type: resolved_return_type,
                        body: None, // No body - external function
                        visibility: zyntax_typed_ast::type_registry::Visibility::Public,
                        is_async: method.is_async,
                        is_fiber: false,
                        is_pure: false,
                        is_external: true, // Mark as external
                        calling_convention:
                            zyntax_typed_ast::type_registry::CallingConvention::Default,
                        link_name: Some(InternedString::new_global(&zrtl_symbol)), // Link to ZRTL symbol
                        // Where the implementation came from, so a method
                        // an import brought in is not mistaken for one the
                        // program wrote.
                        module: impl_block.module,
                    };

                    if let Err(e) = self.lower_function(&func) {
                        let method_name_str = mangled_name.resolve_global().unwrap_or_default();
                        log::trace!(
                            "[LOWERING WARN] Skipping extern method '{}': {:?}",
                            method_name_str,
                            e
                        );
                        Arc::make_mut(&mut self.symbols.functions).remove(&mangled_name);
                        continue;
                    }
                    continue; // Skip regular function lowering
                }
            }

            // Create a function from the method (regular, non-extern struct)
            let (effects, with_handlers) =
                zyntax_typed_ast::effect_annotation_lists(&method.annotations);
            let func = TypedFunction {
                name: mangled_name, // Use mangled name for trait method
                annotations: method.annotations.clone(),
                effects,
                with_handlers,
                type_params: vec![],
                params,
                return_type: resolved_return_type,
                body: retyped_body, // Use retyped body with updated self types
                visibility: zyntax_typed_ast::type_registry::Visibility::Public,
                is_async: method.is_async,
                is_fiber: false,
                is_pure: false,
                is_external: false,
                calling_convention: zyntax_typed_ast::type_registry::CallingConvention::Default,
                link_name: None,
                // Where the implementation came from, so a method
                // an import brought in is not mistaken for one the
                // program wrote.
                module: impl_block.module,
            };

            // What comes back, for the call sites to read. Taken from
            // the same `TypedFunction` the signature is built from, so
            // the two cannot disagree, which is the invariant free
            // functions have always had. Without an entry a call site fell
            // through to guessing, and the guess ended in `I64`: a
            // method written without a return type had its result
            // bound at every call to a function that returns nothing.
            // Cranelift absorbs that and LLVM refuses it, so one such
            // method took the whole LLVM tier down.
            Arc::make_mut(&mut self.symbols.function_return_types).insert(
                mangled_name,
                crate::return_infer::effective_return_type(&func),
            );

            // Lower the method as a regular function
            // Catch errors for individual methods - complex generic methods may fail
            // but we don't want to fail the entire impl block
            if let Err(e) = self.lower_function(&func) {
                let method_name_str = mangled_name.resolve_global().unwrap_or_default();
                log::trace!(
                    "[LOWERING WARN] Skipping method '{}': {:?}",
                    method_name_str,
                    e
                );
                // Remove the function from the symbols table so SSA doesn't try to process it
                self.drop_function(mangled_name, e.to_string());
                continue;
            }
        }

        Ok(())
    }

    /// Evaluate a TypedExpression as a compile-time constant
    fn eval_const_expression(
        &self,
        expr: &zyntax_typed_ast::TypedExpression,
        expected_ty: &crate::hir::HirType,
    ) -> CompilerResult<crate::hir::HirConstant> {
        use crate::hir::HirConstant;
        use zyntax_typed_ast::{TypedExpression, TypedLiteral};

        match expr {
            // Simple literals
            TypedExpression::Literal(lit) => match lit {
                TypedLiteral::Bool(b) => Ok(HirConstant::Bool(*b)),
                TypedLiteral::Integer(i) => {
                    // Convert to appropriate integer type based on expected type
                    match expected_ty {
                        crate::hir::HirType::I8 => Ok(HirConstant::I8(*i as i8)),
                        crate::hir::HirType::I16 => Ok(HirConstant::I16(*i as i16)),
                        crate::hir::HirType::I32 => Ok(HirConstant::I32(*i as i32)),
                        crate::hir::HirType::I64 => Ok(HirConstant::I64(*i as i64)),
                        crate::hir::HirType::I128 => Ok(HirConstant::I128(*i)),
                        crate::hir::HirType::U8 => Ok(HirConstant::U8(*i as u8)),
                        crate::hir::HirType::U16 => Ok(HirConstant::U16(*i as u16)),
                        crate::hir::HirType::U32 => Ok(HirConstant::U32(*i as u32)),
                        crate::hir::HirType::U64 => Ok(HirConstant::U64(*i as u64)),
                        crate::hir::HirType::U128 => Ok(HirConstant::U128(*i as u128)),
                        crate::hir::HirType::ISize => Ok(HirConstant::ISize(*i as i64)),
                        crate::hir::HirType::USize => Ok(HirConstant::USize(*i as u64)),
                        crate::hir::HirType::F32 => Ok(HirConstant::F32(*i as f32)),
                        crate::hir::HirType::F64 => Ok(HirConstant::F64(*i as f64)),
                        _ => Ok(HirConstant::I32(*i as i32)), // Default to i32
                    }
                }
                TypedLiteral::Float(f) => {
                    match expected_ty {
                        crate::hir::HirType::F32 => Ok(HirConstant::F32(*f as f32)),
                        crate::hir::HirType::F64 => Ok(HirConstant::F64(*f)),
                        _ => Ok(HirConstant::F64(*f)), // Default to f64
                    }
                }
                TypedLiteral::String(s) => Ok(HirConstant::String(*s)),
                TypedLiteral::Char(c) => Ok(HirConstant::U32(*c as u32)),
                TypedLiteral::Unit => {
                    // Unit type maps to null pointer type
                    Ok(HirConstant::Null(expected_ty.clone()))
                }
                TypedLiteral::Null => {
                    // Null literal for optional types
                    Ok(HirConstant::Null(expected_ty.clone()))
                }
                TypedLiteral::Undefined => {
                    // Undefined - use zeroed memory as placeholder
                    Ok(HirConstant::I32(0))
                }
            },

            // Array literals
            TypedExpression::Array(elements) => {
                let element_ty = match expected_ty {
                    crate::hir::HirType::Array(elem_ty, _) => elem_ty.as_ref().clone(),
                    _ => {
                        return Err(crate::CompilerError::Analysis(
                            "a list is only made once the program runs".into(),
                        ));
                    }
                };

                let mut const_elements = Vec::new();
                for elem in elements {
                    const_elements.push(self.eval_const_expression(&elem.node, &element_ty)?);
                }

                Ok(HirConstant::Array(const_elements))
            }

            // Struct literals
            TypedExpression::Struct(struct_lit) => {
                let field_types = match expected_ty {
                    crate::hir::HirType::Struct(s) => &s.fields,
                    _ => {
                        return Err(crate::CompilerError::Analysis(
                            "Struct initializer for non-struct type".into(),
                        ));
                    }
                };

                // The value has its fields in the order of the declaration,
                // which a literal need not follow.
                let declared = self
                    .type_registry
                    .get_type_by_name(struct_lit.name)
                    .map(|def| &def.fields)
                    .filter(|fields| fields.len() == field_types.len());
                let mut const_fields = Vec::new();
                for (i, field_ty) in field_types.iter().enumerate() {
                    let field_init = match declared {
                        Some(fields) => struct_lit
                            .fields
                            .iter()
                            .find(|init| init.name == fields[i].name),
                        None => struct_lit.fields.get(i),
                    };
                    let field_init = field_init.ok_or_else(|| {
                        crate::CompilerError::Analysis(
                            "Struct initializer does not name every field".into(),
                        )
                    })?;
                    const_fields
                        .push(self.eval_const_expression(&field_init.value.node, field_ty)?);
                }

                Ok(HirConstant::Struct(const_fields))
            }

            // Binary operations (for simple const arithmetic)
            TypedExpression::Binary(binary) => {
                let left = self.eval_const_expression(&binary.left.node, expected_ty)?;
                let right = self.eval_const_expression(&binary.right.node, expected_ty)?;
                self.eval_const_binary_op(&binary.op, &left, &right)
            }

            // Unary operations
            TypedExpression::Unary(unary) => {
                let operand = self.eval_const_expression(&unary.operand.node, expected_ty)?;
                self.eval_const_unary_op(&unary.op, &operand)
            }

            _ => Err(crate::CompilerError::Analysis(
                "its value is only known once the program runs".into(),
            )),
        }
    }

    /// Evaluate a binary operation on constants
    fn eval_const_binary_op(
        &self,
        op: &zyntax_typed_ast::BinaryOp,
        left: &crate::hir::HirConstant,
        right: &crate::hir::HirConstant,
    ) -> CompilerResult<crate::hir::HirConstant> {
        use crate::hir::HirConstant;
        use zyntax_typed_ast::BinaryOp;

        // Integers wrap at their own width, as they do in a function.
        macro_rules! int_op {
            ($wrapping:ident, $float:tt) => {
                int_op!(@ |l, r| Some(l.$wrapping(*r)), |l, r| l $float r)
            };
            (checked $checked:ident, $wrapping:ident, $float:tt) => {
                int_op!(@ |l, r| l.$checked(*r).or((*r != 0).then(|| l.$wrapping(*r))), |l, r| l $float r)
            };
            (@ |$l:ident, $r:ident| $int:expr, |$fl:ident, $fr:ident| $float:expr) => {
                match (left, right) {
                    (HirConstant::I8($l), HirConstant::I8($r)) => $int.map(HirConstant::I8),
                    (HirConstant::I16($l), HirConstant::I16($r)) => $int.map(HirConstant::I16),
                    (HirConstant::I32($l), HirConstant::I32($r)) => $int.map(HirConstant::I32),
                    (HirConstant::I64($l), HirConstant::I64($r)) => $int.map(HirConstant::I64),
                    (HirConstant::I128($l), HirConstant::I128($r)) => $int.map(HirConstant::I128),
                    (HirConstant::U8($l), HirConstant::U8($r)) => $int.map(HirConstant::U8),
                    (HirConstant::U16($l), HirConstant::U16($r)) => $int.map(HirConstant::U16),
                    (HirConstant::U32($l), HirConstant::U32($r)) => $int.map(HirConstant::U32),
                    (HirConstant::U64($l), HirConstant::U64($r)) => $int.map(HirConstant::U64),
                    (HirConstant::U128($l), HirConstant::U128($r)) => $int.map(HirConstant::U128),
                    (HirConstant::F32($fl), HirConstant::F32($fr)) => Some(HirConstant::F32($float)),
                    (HirConstant::F64($fl), HirConstant::F64($fr)) => Some(HirConstant::F64($float)),
                    _ => {
                        return Err(crate::CompilerError::Analysis(
                            "Type mismatch in const binary operation".into(),
                        ));
                    }
                }
            };
        }

        let result = match op {
            BinaryOp::Add => int_op!(wrapping_add, +),
            BinaryOp::Sub => int_op!(wrapping_sub, -),
            BinaryOp::Mul => int_op!(wrapping_mul, *),
            BinaryOp::Div => int_op!(checked checked_div, wrapping_div, /),
            BinaryOp::Rem => int_op!(checked checked_rem, wrapping_rem, %),
            _ => {
                return Err(crate::CompilerError::Analysis(format!(
                    "Binary operator {:?} not supported in const context",
                    op
                )));
            }
        };
        result.ok_or_else(|| crate::CompilerError::Analysis("division by zero".into()))
    }

    /// Evaluate a unary operation on a constant
    fn eval_const_unary_op(
        &self,
        op: &zyntax_typed_ast::UnaryOp,
        operand: &crate::hir::HirConstant,
    ) -> CompilerResult<crate::hir::HirConstant> {
        use crate::hir::HirConstant;
        use zyntax_typed_ast::UnaryOp;

        match op {
            UnaryOp::Minus => match operand {
                HirConstant::I8(v) => Ok(HirConstant::I8(v.wrapping_neg())),
                HirConstant::I16(v) => Ok(HirConstant::I16(v.wrapping_neg())),
                HirConstant::I32(v) => Ok(HirConstant::I32(v.wrapping_neg())),
                HirConstant::I64(v) => Ok(HirConstant::I64(v.wrapping_neg())),
                HirConstant::F32(v) => Ok(HirConstant::F32(-v)),
                HirConstant::F64(v) => Ok(HirConstant::F64(-v)),
                _ => Err(crate::CompilerError::Analysis(
                    "Cannot negate non-numeric constant".into(),
                )),
            },
            UnaryOp::Not => match operand {
                HirConstant::Bool(v) => Ok(HirConstant::Bool(!v)),
                _ => Err(crate::CompilerError::Analysis(
                    "Cannot apply NOT to non-boolean constant".into(),
                )),
            },
            _ => Err(crate::CompilerError::Analysis(format!(
                "Unary operator {:?} not supported in const context",
                op
            ))),
        }
    }

    /// Lower an import declaration
    ///
    /// If an import resolver is configured, this will attempt to resolve the import
    /// and register the resolved symbols in the HIR module. Already-resolved modules
    /// are cached to avoid redundant resolution.
    fn lower_import(
        &mut self,
        import: &zyntax_typed_ast::typed_ast::TypedImport,
    ) -> CompilerResult<()> {
        use zyntax_typed_ast::typed_ast::TypedImportItem;

        // Convert import items to our internal representation
        let items: Vec<ImportedItem> = import
            .items
            .iter()
            .map(|item| match item {
                TypedImportItem::Named { name, alias } => ImportedItem {
                    name: *name,
                    alias: *alias,
                    is_glob: false,
                },
                TypedImportItem::Glob => ImportedItem {
                    name: {
                        let mut arena = self.arena.lock().unwrap();
                        arena.intern_string("*")
                    },
                    alias: None,
                    is_glob: true,
                },
                TypedImportItem::Default(name) => ImportedItem {
                    name: *name,
                    alias: None,
                    is_glob: false,
                },
            })
            .collect();

        // Convert module path to string vec for cache lookup
        let module_path_strings: Vec<String> = import
            .module_path
            .iter()
            .filter_map(|s| s.resolve_global())
            .collect();

        // Check cache first - avoid re-resolving already resolved modules
        let resolved = if let Some(cached) = self.resolved_module_cache.get(&module_path_strings) {
            log::debug!(
                "Using cached resolution for {:?}: {} symbols",
                module_path_strings,
                cached.len()
            );
            cached.clone()
        } else if let Some(ref resolver) = self.config.import_resolver {
            // Resolve the import
            match resolver.resolve_import(import, &self.import_context) {
                Ok(resolved_imports) => {
                    log::debug!(
                        "Resolved import {:?}: {} symbols",
                        module_path_strings,
                        resolved_imports.len()
                    );
                    // Cache the result
                    self.resolved_module_cache
                        .insert(module_path_strings.clone(), resolved_imports.clone());
                    resolved_imports
                }
                Err(e) => {
                    // Log the error but don't fail - imports might be resolved externally
                    self.emit_diagnostic(
                        LoweringDiagnostic::warning(format!("Import resolution warning: {}", e))
                            .with_primary(import.span, "failed to resolve import"),
                    );
                    Vec::new()
                }
            }
        } else {
            Vec::new()
        };

        // Lower resolved imports to HIR - register symbols for codegen
        for resolved_import in &resolved {
            self.register_resolved_import(resolved_import, &items)?;
        }

        // Track the module path in import context to detect cycles
        self.import_context
            .imported_modules
            .push(module_path_strings);

        // Store import metadata
        self.import_metadata.push(ImportMetadata {
            module_path: import.module_path.clone(),
            items,
            span: import.span,
            resolved,
        });

        Ok(())
    }

    /// Register a resolved import in the HIR module for codegen
    ///
    /// This makes the resolved symbols available for code generation.
    fn register_resolved_import(
        &mut self,
        resolved: &ResolvedImport,
        items: &[ImportedItem],
    ) -> CompilerResult<()> {
        use crate::hir::{HirFunctionSignature, HirImport, HirParam, ImportAttributes, ImportKind};

        match resolved {
            ResolvedImport::Function {
                qualified_name,
                params,
                return_type,
                is_extern,
            } => {
                // Register as an external function declaration in HIR
                let func_name = qualified_name
                    .last()
                    .map(|s| s.as_str())
                    .unwrap_or("unknown");

                let interned_name = {
                    let mut arena = self.arena.lock().unwrap();
                    arena.intern_string(func_name)
                };

                // Check if we need to apply an alias
                let local_name = items
                    .iter()
                    .find(|item| {
                        item.name
                            .resolve_global()
                            .map(|n| n == func_name)
                            .unwrap_or(false)
                    })
                    .and_then(|item| item.alias)
                    .unwrap_or(interned_name);

                // Convert typed_ast types to HIR types
                let hir_params: Vec<HirParam> = params
                    .iter()
                    .enumerate()
                    .map(|(i, ty)| {
                        let hir_type = self.convert_type(ty);
                        let param_name = {
                            let mut arena = self.arena.lock().unwrap();
                            arena.intern_string(&format!("arg{}", i))
                        };
                        HirParam {
                            id: crate::hir::HirId::new(),
                            name: param_name,
                            ty: hir_type,
                            attributes: Default::default(),
                            ownership: crate::hir::ParamOwnership::default(),
                        }
                    })
                    .collect();
                let hir_return = self.convert_type(return_type);

                // Create the function signature
                let signature = HirFunctionSignature {
                    params: hir_params,
                    returns: vec![hir_return],
                    type_params: Vec::new(),
                    const_params: Vec::new(),
                    lifetime_params: Vec::new(),
                    is_variadic: false,
                    is_async: false,
                    is_fiber: false,
                    effects: Vec::new(),
                    is_pure: false,
                };

                // Create an import entry for the external function
                let hir_import = HirImport {
                    name: local_name,
                    kind: ImportKind::Function(signature),
                    attributes: ImportAttributes::default(),
                };

                // Add to module's imports
                self.module.imports.push(hir_import);

                log::debug!(
                    "Registered imported function '{}' (alias: {:?})",
                    func_name,
                    if local_name != interned_name {
                        Some(local_name)
                    } else {
                        None
                    }
                );
            }

            ResolvedImport::Type {
                qualified_name,
                ty,
                is_extern,
            } => {
                // Register the type in our symbol table and as an import
                let type_name = qualified_name
                    .last()
                    .map(|s| s.as_str())
                    .unwrap_or("unknown");

                let interned_name = {
                    let mut arena = self.arena.lock().unwrap();
                    arena.intern_string(type_name)
                };

                // Check if we need to apply an alias
                let local_name = items
                    .iter()
                    .find(|item| {
                        item.name
                            .resolve_global()
                            .map(|n| n == type_name)
                            .unwrap_or(false)
                    })
                    .and_then(|item| item.alias)
                    .unwrap_or(interned_name);

                // Convert to HIR type
                let hir_type = self.convert_type(ty);

                // Get or create a TypeId for this imported type
                // For named types, try to get the existing ID from the registry
                let type_id = match ty {
                    zyntax_typed_ast::Type::Named { id, .. } => *id,
                    _ => {
                        // For other types, create a synthetic TypeId from hash
                        zyntax_typed_ast::TypeId::new(hash_string(&qualified_name.join("::")) as u32)
                    }
                };

                // Register in the module's type table
                self.module.types.insert(type_id, hir_type.clone());

                // Register in symbol table for name resolution
                self.symbols.types.insert(local_name, type_id);

                // Create an import entry for the type
                let hir_import = HirImport {
                    name: local_name,
                    kind: ImportKind::Type {
                        ty: hir_type,
                        type_id,
                    },
                    attributes: ImportAttributes::default(),
                };

                self.module.imports.push(hir_import);
            }

            ResolvedImport::Module { path, exports } => {
                // For module imports, register all exported symbols
                for export in exports {
                    if !export.is_public {
                        continue;
                    }

                    let symbol_name = {
                        let mut arena = self.arena.lock().unwrap();
                        arena.intern_string(&export.name)
                    };

                    // Register based on symbol kind
                    match export.kind {
                        SymbolKind::Function => {
                            // Create a placeholder function signature
                            // The actual signature will be resolved when the function is used
                            let signature = HirFunctionSignature {
                                params: Vec::new(),
                                returns: vec![crate::hir::HirType::Void],
                                type_params: Vec::new(),
                                const_params: Vec::new(),
                                lifetime_params: Vec::new(),
                                is_variadic: false,
                                is_async: false,
                                is_fiber: false,
                                effects: Vec::new(),
                                is_pure: false,
                            };

                            let hir_import = HirImport {
                                name: symbol_name,
                                kind: ImportKind::Function(signature),
                                attributes: ImportAttributes::default(),
                            };

                            self.module.imports.push(hir_import);
                        }
                        SymbolKind::Type
                        | SymbolKind::Class
                        | SymbolKind::Enum
                        | SymbolKind::Interface
                        | SymbolKind::Trait => {
                            // Create an opaque type for the imported type
                            let hir_type = crate::hir::HirType::Opaque(symbol_name);
                            let type_id = zyntax_typed_ast::TypeId::new(hash_string(&format!(
                                "{}::{}",
                                path.join("::"),
                                export.name
                            ))
                                as u32);

                            self.module.types.insert(type_id, hir_type.clone());
                            self.symbols.types.insert(symbol_name, type_id);

                            let hir_import = HirImport {
                                name: symbol_name,
                                kind: ImportKind::Type {
                                    ty: hir_type,
                                    type_id,
                                },
                                attributes: ImportAttributes::default(),
                            };

                            self.module.imports.push(hir_import);
                        }
                        SymbolKind::Constant | SymbolKind::Module => {
                            // Constants and submodules - create global import
                            let hir_import = HirImport {
                                name: symbol_name,
                                kind: ImportKind::Global(crate::hir::HirType::Void),
                                attributes: ImportAttributes::default(),
                            };

                            self.module.imports.push(hir_import);
                        }
                    }
                }
            }

            ResolvedImport::Constant { qualified_name, ty } => {
                // Register as a global import
                let const_name = qualified_name
                    .last()
                    .map(|s| s.as_str())
                    .unwrap_or("unknown");

                let interned_name = {
                    let mut arena = self.arena.lock().unwrap();
                    arena.intern_string(const_name)
                };

                let hir_type = self.convert_type(ty);

                let hir_import = HirImport {
                    name: interned_name,
                    kind: ImportKind::Global(hir_type),
                    attributes: ImportAttributes::default(),
                };

                self.module.imports.push(hir_import);
            }

            ResolvedImport::Glob {
                module_path,
                symbols,
            } => {
                // For glob imports, register all public symbols from the module
                for symbol in symbols {
                    if !symbol.is_public {
                        continue;
                    }

                    let symbol_name = {
                        let mut arena = self.arena.lock().unwrap();
                        arena.intern_string(&symbol.name)
                    };

                    match symbol.kind {
                        SymbolKind::Function => {
                            let signature = HirFunctionSignature {
                                params: Vec::new(),
                                returns: vec![crate::hir::HirType::Void],
                                type_params: Vec::new(),
                                const_params: Vec::new(),
                                lifetime_params: Vec::new(),
                                is_variadic: false,
                                is_async: false,
                                is_fiber: false,
                                effects: Vec::new(),
                                is_pure: false,
                            };

                            let hir_import = HirImport {
                                name: symbol_name,
                                kind: ImportKind::Function(signature),
                                attributes: ImportAttributes::default(),
                            };

                            self.module.imports.push(hir_import);
                        }
                        SymbolKind::Type
                        | SymbolKind::Class
                        | SymbolKind::Enum
                        | SymbolKind::Interface
                        | SymbolKind::Trait => {
                            let hir_type = crate::hir::HirType::Opaque(symbol_name);
                            let type_id = zyntax_typed_ast::TypeId::new(hash_string(&format!(
                                "{}::{}",
                                module_path.join("::"),
                                symbol.name
                            ))
                                as u32);

                            self.module.types.insert(type_id, hir_type.clone());
                            self.symbols.types.insert(symbol_name, type_id);

                            let hir_import = HirImport {
                                name: symbol_name,
                                kind: ImportKind::Type {
                                    ty: hir_type,
                                    type_id,
                                },
                                attributes: ImportAttributes::default(),
                            };

                            self.module.imports.push(hir_import);
                        }
                        SymbolKind::Constant | SymbolKind::Module => {
                            let hir_import = HirImport {
                                name: symbol_name,
                                kind: ImportKind::Global(crate::hir::HirType::Void),
                                attributes: ImportAttributes::default(),
                            };

                            self.module.imports.push(hir_import);
                        }
                    }
                }
            }
        }

        Ok(())
    }

    /// Lower a class declaration
    fn lower_class(
        &mut self,
        class: &zyntax_typed_ast::typed_ast::TypedClass,
    ) -> CompilerResult<()> {
        // Lower each method as a free function with mangled name
        for method in &class.methods {
            self.lower_method(class.name, method)?;
        }

        // Lower constructors
        for (i, ctor) in class.constructors.iter().enumerate() {
            self.lower_constructor(class.name, i, ctor)?;
        }

        Ok(())
    }

    /// Lower a method to a free function with `self` parameter
    fn lower_method(
        &mut self,
        class_name: InternedString,
        method: &zyntax_typed_ast::typed_ast::TypedMethod,
    ) -> CompilerResult<()> {
        use zyntax_typed_ast::type_registry::{NullabilityKind, Type, TypeId};
        use zyntax_typed_ast::typed_ast::{
            ParameterKind, TypedFunction, TypedParameter, typed_node,
        };

        // Create mangled function name
        let mangled_name = self.mangle_method_name(class_name, method.name);

        // Build parameters: self parameter + method parameters
        let mut params = Vec::new();

        // Add self parameter if not static
        if !method.is_static {
            // Look up the class TypeId from the registry
            let class_type_id = self
                .type_registry
                .get_type_by_name(class_name)
                .map(|def| def.id)
                .unwrap_or_else(|| TypeId::new(0)); // Fallback if not found

            let self_type = Type::Named {
                id: class_type_id,
                type_args: vec![],
                const_args: vec![],
                variance: vec![],
                nullability: NullabilityKind::NonNull,
            };

            let self_name = {
                let mut arena = self.arena.lock().unwrap();
                arena.intern_string("self")
            };

            let self_param = TypedParameter {
                name: self_name,
                ty: self_type,
                mutability: Mutability::Immutable,
                kind: ParameterKind::Regular,
                default_value: None,
                attributes: vec![],
                span: method.span,
                ownership: Default::default(),
            };
            params.push(self_param);
        }

        // Add method parameters
        for method_param in &method.params {
            let param = TypedParameter {
                name: method_param.name,
                ty: method_param.ty.clone(),
                mutability: method_param.mutability,
                kind: ParameterKind::Regular,
                default_value: method_param.default_value.clone(),
                attributes: vec![],
                span: method_param.span,
                ownership: Default::default(),
            };
            params.push(param);
        }

        // Create a function from the method
        let func = TypedFunction {
            name: mangled_name,
            annotations: vec![],
            effects: vec![],
            with_handlers: vec![],
            type_params: method.type_params.clone(),
            params,
            return_type: method.return_type.clone(),
            body: method.body.clone().or_else(|| {
                Some(zyntax_typed_ast::typed_ast::TypedBlock {
                    statements: vec![],
                    span: method.span,
                })
            }),
            visibility: method.visibility,
            is_async: method.is_async,
            is_fiber: false,
            is_pure: false,
            is_external: false,
            calling_convention: zyntax_typed_ast::CallingConvention::Default,
            link_name: None,
            module: None,
        };

        // Lower as a regular function
        self.lower_function(&func)
    }

    /// Lower a constructor
    fn lower_constructor(
        &mut self,
        class_name: InternedString,
        index: usize,
        ctor: &zyntax_typed_ast::typed_ast::TypedConstructor,
    ) -> CompilerResult<()> {
        use zyntax_typed_ast::type_registry::{NullabilityKind, Type, TypeId};
        use zyntax_typed_ast::typed_ast::{ParameterKind, TypedFunction, TypedParameter};

        // Constructor name: ClassName_constructor_N
        // Use resolve_global() for portability across interner sources
        let ctor_name = {
            let class_name_str = class_name
                .resolve_global()
                .unwrap_or_else(|| "UnknownClass".to_string());
            let mut arena = self.arena.lock().unwrap();
            arena.intern_string(&format!("{}_constructor_{}", class_name_str, index))
        };

        // Build parameters from constructor
        let params: Vec<TypedParameter> = ctor
            .params
            .iter()
            .map(|p| TypedParameter {
                name: p.name,
                ty: p.ty.clone(),
                mutability: p.mutability,
                kind: ParameterKind::Regular,
                default_value: p.default_value.clone(),
                attributes: vec![],
                span: p.span,
                ownership: Default::default(),
            })
            .collect();

        // Constructor returns an instance of the class
        let class_type_id = self
            .type_registry
            .get_type_by_name(class_name)
            .map(|def| def.id)
            .unwrap_or_else(|| TypeId::new(0)); // Fallback if not found

        let return_type = Type::Named {
            id: class_type_id,
            type_args: vec![],
            const_args: vec![],
            variance: vec![],
            nullability: NullabilityKind::NonNull,
        };

        let func = TypedFunction {
            name: ctor_name,
            annotations: vec![],
            effects: vec![],
            with_handlers: vec![],
            type_params: vec![],
            params,
            return_type,
            body: Some(ctor.body.clone()),
            visibility: ctor.visibility,
            is_async: false,
            is_fiber: false,
            is_pure: false,
            is_external: false,
            calling_convention: zyntax_typed_ast::CallingConvention::Default,
            link_name: None,
            module: None,
        };

        self.lower_function(&func)
    }

    /// Resolve associated function call (Type::method) to mangled method name
    /// Returns None if the function cannot be resolved
    fn resolve_associated_function_to_mangled(
        &self,
        type_name: &str,
        method_name: &str,
    ) -> Option<String> {
        // First, check for inherent impl methods (including extern struct methods)
        // Try wrapper method name first: _zyntax_ext_{Type}_{method}
        let wrapper_name = format!("_zyntax_ext_{}_{}", type_name, method_name);
        let wrapper_interned = InternedString::new_global(&wrapper_name);
        if self.symbols.functions.contains_key(&wrapper_interned) {
            return Some(wrapper_name);
        }

        // Try standard inherent method: {Type}${method}
        let inherent_name = format!("{}${}", type_name, method_name);
        let inherent_interned = InternedString::new_global(&inherent_name);
        if self.symbols.functions.contains_key(&inherent_interned) {
            return Some(inherent_name);
        }

        // Inherent impl methods on extern structs registered via
        // the runtime's extern-link-name map (ZRTL trait-impls
        // forwarded from `LoweringConfig::builtins`, etc.). Same
        // lookup shape as the inherent check above, but in the
        // link-name table.
        if self
            .symbols
            .extern_link_names
            .contains_key(&inherent_interned)
        {
            return Some(inherent_name);
        }

        // Try the extern-type convention: ${Type}${method}. ZRTL
        // plugins export their associated functions with a leading
        // `$` (e.g. `$Tensor$arange`); some impls register the
        // qualified key directly.
        let extern_name = format!("${}${}", type_name, method_name);
        let extern_interned = InternedString::new_global(&extern_name);
        if self.symbols.functions.contains_key(&extern_interned) {
            return Some(extern_name);
        }
        if self
            .symbols
            .extern_link_names
            .contains_key(&extern_interned)
        {
            return Some(extern_name);
        }

        // Last attempt: stdlib `impl <Type> { extern def NAME ... }`
        // blocks register their methods under the bare method name
        // (e.g. `arange`) pointing at the ZRTL link (`$Tensor$arange`).
        // That works for ordinary `arange(...)` calls but the dot-
        // static rewrite (`Tensor.arange(...)`) tries the qualified
        // forms first. Fall back to the bare method name when the
        // link target's `$<Type>$` prefix confirms the binding
        // really belongs to the requested type — otherwise we'd
        // hijack a same-named global for a different type.
        let bare_interned = InternedString::new_global(method_name);
        if let Some(target) = self.symbols.extern_link_names.get(&bare_interned) {
            let expected_prefix = format!("${}$", type_name);
            if target.starts_with(&expected_prefix) {
                return Some(method_name.to_string());
            }
        }

        // Search through all trait implementations to find the method
        for (_trait_id, impls) in self.type_registry.iter_implementations() {
            for impl_def in impls {
                // Check if this impl is for our type
                if let Type::Named { id, .. } = &impl_def.for_type {
                    // Get the type definition to get its name
                    if let Some(type_def) = self.type_registry.get_type_by_id(*id) {
                        let impl_type_name = {
                            let arena = self.arena.lock().unwrap();
                            arena
                                .resolve_string(type_def.name)
                                .map(|s| s.to_string())
                                .unwrap_or_default()
                        };

                        if impl_type_name == type_name {
                            // Check if this impl has the method we're looking for
                            for method in &impl_def.methods {
                                let impl_method_name = {
                                    let arena = self.arena.lock().unwrap();
                                    arena
                                        .resolve_string(method.signature.name)
                                        .map(|s| s.to_string())
                                        .unwrap_or_default()
                                };

                                if impl_method_name == method_name {
                                    // Found it! Return mangled name
                                    // Format: {TypeName}${TraitName}${method_name}
                                    let trait_def =
                                        self.type_registry.get_trait_by_id(impl_def.trait_id);
                                    if let Some(trait_def) = trait_def {
                                        let trait_name = {
                                            let arena = self.arena.lock().unwrap();
                                            arena
                                                .resolve_string(trait_def.name)
                                                .map(|s| s.to_string())
                                                .unwrap_or_default()
                                        };

                                        let mangled =
                                            format!("{}${}${}", type_name, trait_name, method_name);
                                        return Some(mangled);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        None
    }

    /// Check if there's a From<SourceType> impl for target_type
    /// Returns the mangled From::from function name if found
    fn find_from_impl(&self, source_type: &Type, target_type: &Type) -> Option<String> {
        use zyntax_typed_ast::TypeId;

        // Only works for Named types
        let target_type_id = match target_type {
            Type::Named { id, .. } => *id,
            _ => return None,
        };

        // Get target type name
        let target_type_def = self.type_registry.get_type_by_id(target_type_id)?;
        let target_type_name = {
            let arena = self.arena.lock().unwrap();
            arena
                .resolve_string(target_type_def.name)
                .map(|s| s.to_string())
                .unwrap_or_default()
        };

        // Look for From<SourceType> impl for TargetType
        for (_trait_id, impls) in self.type_registry.iter_implementations() {
            for impl_def in impls {
                // Check if this is an impl for our target type
                if let Type::Named { id, .. } = &impl_def.for_type {
                    if *id == target_type_id {
                        // Check if this is a From trait
                        if let Some(trait_def) =
                            self.type_registry.get_trait_by_id(impl_def.trait_id)
                        {
                            let trait_name = {
                                let arena = self.arena.lock().unwrap();
                                arena
                                    .resolve_string(trait_def.name)
                                    .map(|s| s.to_string())
                                    .unwrap_or_default()
                            };

                            if trait_name == "From" {
                                // Check if the type arg matches source_type
                                if !impl_def.type_args.is_empty() {
                                    // Simple comparison - can be enhanced for complex types
                                    if &impl_def.type_args[0] == source_type {
                                        // Found From<SourceType> for TargetType!
                                        // Return mangled name: TargetType$From$from
                                        let mangled = format!("{}$From$from", target_type_name);
                                        return Some(mangled);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        None
    }

    fn can_implicitly_convert_numeric(
        from: zyntax_typed_ast::PrimitiveType,
        to: zyntax_typed_ast::PrimitiveType,
    ) -> bool {
        use zyntax_typed_ast::PrimitiveType::*;

        if from == to {
            return true;
        }

        match (from, to) {
            // Widening signed integer conversions
            (I8, I16 | I32 | I64 | I128) => true,
            (I16, I32 | I64 | I128) => true,
            (I32, I64 | I128) => true,
            (I64, I128) => true,

            // Widening unsigned integer conversions
            (U8, U16 | U32 | U64 | U128) => true,
            (U16, U32 | U64 | U128) => true,
            (U32, U64 | U128) => true,
            (U64, U128) => true,

            // Float widening
            (F32, F64) => true,

            // Integer to float promotions
            (I8 | I16 | I32, F32 | F64) => true,
            (I64, F64) => true,
            (U8 | U16 | U32, F32 | F64) => true,
            (U64, F64) => true,

            // Platform-sized integers (conservative defaults)
            (ISize, I64 | I128 | F64) => true,
            (USize, U64 | U128 | F64) => true,

            _ => false,
        }
    }

    fn try_implicit_numeric_conversion(
        &self,
        expr: zyntax_typed_ast::TypedNode<zyntax_typed_ast::TypedExpression>,
        expected_type: &Type,
    ) -> Option<zyntax_typed_ast::TypedNode<zyntax_typed_ast::TypedExpression>> {
        use zyntax_typed_ast::{TypedCast, TypedExpression, typed_ast::typed_node};

        let source_prim = match expr.ty {
            Type::Primitive(p) if p.is_numeric() => p,
            _ => return None,
        };

        let target_prim = match expected_type {
            Type::Primitive(p) if p.is_numeric() => *p,
            _ => return None,
        };

        if !Self::can_implicitly_convert_numeric(source_prim, target_prim) {
            return None;
        }

        let span = expr.span;
        Some(typed_node(
            TypedExpression::Cast(TypedCast {
                expr: Box::new(expr),
                target_type: expected_type.clone(),
            }),
            expected_type.clone(),
            span,
        ))
    }

    /// Try to insert an implicit From conversion if types don't match
    /// Returns a new expression wrapped in either an implicit numeric cast
    /// or Type::from() call when available.
    fn try_implicit_from_conversion(
        &self,
        expr: zyntax_typed_ast::TypedNode<zyntax_typed_ast::TypedExpression>,
        expected_type: &Type,
    ) -> Option<zyntax_typed_ast::TypedNode<zyntax_typed_ast::TypedExpression>> {
        use zyntax_typed_ast::{TypedCall, TypedExpression, typed_ast::typed_node};

        // Don't convert if types already match
        if &expr.ty == expected_type {
            return None;
        }

        // Don't convert if either type is Any or Unknown (type inference not done)
        if matches!(expr.ty, Type::Any | Type::Unknown)
            || matches!(expected_type, Type::Any | Type::Unknown)
        {
            return None;
        }

        // Prefer direct numeric casts for primitive numeric conversions.
        if let Some(cast_expr) = self.try_implicit_numeric_conversion(expr.clone(), expected_type) {
            return Some(cast_expr);
        }

        // Check if there's a From<expr.ty> impl for expected_type
        if let Some(from_func) = self.find_from_impl(&expr.ty, expected_type) {
            log::trace!(
                "[IMPLICIT_CONVERSION] Converting {:?} to {:?} via {}",
                expr.ty,
                expected_type,
                from_func
            );

            // Capture span before moving expr
            let span = expr.span;

            // Create Type::from(expr) call
            let from_func_name = InternedString::new_global(&from_func);
            let call = TypedCall {
                callee: Box::new(typed_node(
                    TypedExpression::Variable(from_func_name),
                    Type::Any, // Function type
                    span,
                )),
                positional_args: vec![expr],
                named_args: vec![],
                type_args: vec![],
            };

            return Some(typed_node(
                TypedExpression::Call(call),
                expected_type.clone(),
                span,
            ));
        }

        None
    }

    /// Mangle method name: ClassName_methodName
    fn mangle_method_name(
        &self,
        class_name: InternedString,
        method_name: InternedString,
    ) -> InternedString {
        // Use resolve_global() since InternedStrings may come from different sources
        // (global interner from ZynPEG runtime, local arena from JSON deserialization, etc.)
        let class_name_str = class_name
            .resolve_global()
            .unwrap_or_else(|| "UnknownClass".to_string());
        let method_name_str = method_name
            .resolve_global()
            .unwrap_or_else(|| "unknown_method".to_string());
        let mut arena = self.arena.lock().unwrap();
        arena.intern_string(&format!("{}_{}", class_name_str, method_name_str))
    }

    /// Mangle trait method name: Type$Trait$method
    /// This is used for trait implementations to avoid name collisions
    fn mangle_trait_method_name(
        &self,
        type_name: InternedString,
        trait_name: InternedString,
        method_name: InternedString,
    ) -> InternedString {
        let type_name_str = type_name
            .resolve_global()
            .unwrap_or_else(|| "UnknownType".to_string());
        let trait_name_str = trait_name
            .resolve_global()
            .unwrap_or_else(|| "UnknownTrait".to_string());
        let method_name_str = method_name
            .resolve_global()
            .unwrap_or_else(|| "unknown_method".to_string());

        let mangled = format!("{}${}${}", type_name_str, trait_name_str, method_name_str);
        InternedString::new_global(&mangled)
    }

    /// Convert visibility to linkage
    fn convert_linkage(&self, vis: Visibility) -> crate::hir::Linkage {
        match vis {
            Visibility::Public => crate::hir::Linkage::External,
            Visibility::Private => crate::hir::Linkage::Private,
            Visibility::Protected => crate::hir::Linkage::Internal,
            Visibility::Internal => crate::hir::Linkage::Internal,
        }
    }

    /// Convert visibility
    fn convert_visibility(&self, vis: Visibility) -> crate::hir::Visibility {
        match vis {
            Visibility::Public => crate::hir::Visibility::Default,
            Visibility::Private => crate::hir::Visibility::Hidden,
            Visibility::Protected => crate::hir::Visibility::Protected,
            Visibility::Internal => crate::hir::Visibility::Hidden,
        }
    }

    /// Convert TypedAST calling convention to HIR calling convention (Gap 11)
    fn convert_calling_convention(
        &self,
        cc: zyntax_typed_ast::CallingConvention,
    ) -> crate::hir::CallingConvention {
        use zyntax_typed_ast::CallingConvention as TypedCC;
        match cc {
            // Default uses System which resolves to platform-native in backend (AppleAarch64 on ARM Mac, SystemV on x86)
            // This matches ZRTL plugin calling conventions
            TypedCC::Default => crate::hir::CallingConvention::System,
            TypedCC::Rust => crate::hir::CallingConvention::Fast,
            TypedCC::Cdecl => crate::hir::CallingConvention::C,
            TypedCC::System => crate::hir::CallingConvention::System,
            TypedCC::Stdcall | TypedCC::Fastcall | TypedCC::Thiscall | TypedCC::Vectorcall => {
                // These platform-specific conventions map to C for now
                // Backends can handle them differently if needed
                crate::hir::CallingConvention::C
            }
        }
    }

    /// Lower trait implementations and generate vtables
    ///
    /// This method iterates over all trait implementations in the TypeRegistry
    /// and lowers them to HIR, generating vtables and registering methods in
    /// the VtableRegistry.
    ///
    /// Integration status:
    /// - ✅ TypeRegistry.iter_implementations() available
    /// - ✅ TypeRegistry.get_trait_by_id() available
    /// - ⚠️ Method body lowering needed (lower_impl_method placeholder)
    /// - ⚠️ Vtable globals emission needed (backend work)
    fn lower_implementations(&mut self) -> CompilerResult<()> {
        // Collect implementations to avoid borrow checker issues
        // (iter_implementations borrows self.type_registry immutably,
        //  but lower_impl borrows self mutably)
        let implementations: Vec<_> = self
            .type_registry
            .iter_implementations()
            .map(|(trait_id, impl_defs)| (*trait_id, impl_defs.clone()))
            .collect();

        // Lower each implementation
        for (trait_id, impl_defs) in implementations {
            for impl_def in &impl_defs {
                // Skip impls that fail - methods may not have been lowered
                if let Err(e) = self.lower_impl(trait_id, impl_def) {
                    let type_name = match &impl_def.for_type {
                        zyntax_typed_ast::Type::Named { id, .. } => self
                            .type_registry
                            .get_type_by_id(*id)
                            .map(|t| t.name.resolve_global().unwrap_or_default().to_string())
                            .unwrap_or_else(|| format!("{:?}", id)),
                        zyntax_typed_ast::Type::Extern { name, .. } => {
                            name.resolve_global().unwrap_or_default().to_string()
                        }
                        other => format!("{:?}", other),
                    };
                    log::trace!(
                        "[LOWERING WARN] Skipping trait impl for '{}': {:?}",
                        type_name,
                        e
                    );
                }
            }
        }

        Ok(())
    }

    /// Lower a single trait implementation
    ///
    /// This method:
    /// 1. Converts impl for_type to HIR type
    /// 2. Generates trait method table
    /// 3. Validates implementation satisfies trait
    /// 4. Lowers each method and registers in VtableRegistry
    /// 5. Generates vtable with real function IDs
    /// 6. Creates vtable global and adds to module
    ///
    /// NOTE: Ready to use once TypeRegistry provides access to ImplDef
    #[allow(dead_code)] // Will be used when TypeRegistry integration is complete
    fn lower_impl(
        &mut self,
        trait_id: TypeId,
        impl_def: &zyntax_typed_ast::ImplDef,
    ) -> CompilerResult<()> {
        use crate::trait_lowering::{
            convert_type, create_vtable_global, generate_trait_method_table, generate_vtable,
            validate_trait_implementation,
        };

        // Step 1: Convert for_type to HIR type
        let for_type_hir = convert_type(&impl_def.for_type, &self.type_registry)?;

        // Step 2: Extract type_id from for_type (nominal types only)
        let type_id = match &impl_def.for_type {
            zyntax_typed_ast::Type::Named { id, .. } => *id,
            zyntax_typed_ast::Type::Extern { .. } => {
                // Extern types use ZRTL for trait dispatch — already registered
                // in LoweringContext::new() during early extern link name setup.
                return Ok(());
            }
            zyntax_typed_ast::Type::Unresolved(name) => {
                // Unresolved types are generic type parameters (like I, T, etc.)
                // Skip trait impl lowering for these as they require monomorphization
                log::trace!(
                    "[LOWERING WARN] Skipping trait impl for unresolved type '{}' - requires monomorphization",
                    name.resolve_global().unwrap_or_default()
                );
                return Ok(());
            }
            _ => {
                return Err(crate::CompilerError::Analysis(
                    "Impl for_type must be a named type (nominal typing only)".to_string(),
                ));
            }
        };

        // Step 2.5: Register implementation in AssociatedTypeResolver
        // This enables resolution of associated types like <T as Trait>::Item
        self.associated_type_resolver
            .register_impl(trait_id, type_id, Arc::new(impl_def.clone()));

        // Step 3: Generate trait method table
        let trait_def = self
            .type_registry
            .get_trait_def(trait_id)
            .ok_or_else(|| crate::CompilerError::Analysis("Trait not found".to_string()))?;
        let trait_method_table =
            generate_trait_method_table(trait_def, trait_id, &self.type_registry)?;

        // Step 4: Validate implementation
        validate_trait_implementation(&trait_method_table, impl_def)?;

        // Step 5: Lower each method and register in VtableRegistry
        for method_impl in &impl_def.methods {
            // Lower method body to HIR function
            let method_func_id = self.lower_impl_method(trait_id, type_id, method_impl)?;

            // Register method in vtable registry
            self.vtable_registry.register_method(
                trait_id,
                type_id,
                method_impl.signature.name,
                method_func_id,
            );
        }

        // Step 6: Generate vtable (requires trait_method_table from step 3)
        let vtable = generate_vtable(
            &trait_method_table,
            impl_def,
            for_type_hir.clone(),
            type_id,
            &self.vtable_registry,
        )?;

        // Step 7: Create vtable global
        // Generate vtable name: vtable_TraitName_TypeName
        let vtable_name = {
            let name_str = format!(
                "vtable_{}_{}",
                self.type_registry
                    .get_trait_def(trait_id)
                    .map(|t| t.name.to_string())
                    .unwrap_or("unknown".to_string()),
                format!("{:?}", impl_def.for_type)
            );
            self.arena.lock().unwrap().intern_string(name_str)
        };
        let vtable_global = create_vtable_global(vtable.clone(), vtable_name);

        // Step 8: Register vtable in registry
        let vtable_id = self.vtable_registry.register_vtable(
            trait_id,
            type_id,
            vtable.clone(),
            vtable_global.clone(),
        );

        // Step 9: Add vtable to module globals
        self.module.globals.insert(vtable_global.id, vtable_global);

        Ok(())
    }

    /// Lower an impl method to HIR function
    ///
    /// This method looks up the already-lowered class method function.
    /// Class methods are lowered during lower_class(), so we just need to
    /// find the corresponding function ID from the symbol table.
    ///
    /// Returns the function ID for vtable registration.
    #[allow(dead_code)] // Will be used when TypeRegistry integration is complete
    fn lower_impl_method(
        &mut self,
        trait_id: TypeId,
        type_id: TypeId,
        method_impl: &zyntax_typed_ast::MethodImpl,
    ) -> CompilerResult<crate::hir::HirId> {
        // Get type name and trait name
        let type_def = self.type_registry.get_type_by_id(type_id).ok_or_else(|| {
            crate::CompilerError::Analysis(format!("Type {:?} not found in registry", type_id))
        })?;
        let type_name = type_def.name;

        // Try trait-based mangling first (Type$Trait$method)
        // This is what lower_impl_block uses for trait implementations
        let trait_def = self.type_registry.get_trait_def(trait_id);
        if let Some(trait_def) = trait_def {
            let trait_mangled_name = self.mangle_trait_method_name(
                type_name,
                trait_def.name,
                method_impl.signature.name,
            );

            // Check if already lowered by lower_impl_block
            if let Some(&method_id) = self.symbols.functions.get(&trait_mangled_name) {
                return Ok(method_id);
            }
        }

        // Fallback: try class method mangling (ClassName::methodName)
        // This is for inherent methods on classes
        let class_mangled_name = self.mangle_method_name(type_name, method_impl.signature.name);

        // Lookup the already-lowered function ID from symbol table
        let method_id = self.symbols.functions.get(&class_mangled_name)
            .copied()
            .ok_or_else(|| crate::CompilerError::Analysis(
                format!("Method function not found in symbol table: {:?} or {:?}. \
                        This likely means the method was not lowered yet. \
                        Ensure lower_class() or lower_impl_block() runs before lower_implementations().",
                        class_mangled_name, trait_def.map(|t| t.name))
            ))?;

        Ok(method_id)
    }

    /// Verify that all references have been resolved (defensive check)
    fn resolve_references(&mut self) -> CompilerResult<()> {
        // Verification pass: ensure all functions and globals in the module
        // have entries in the symbol table. This is a defensive check since
        // the type checker should have already resolved everything.

        let mut missing_symbols = Vec::new();

        // Check all functions
        for (func_id, func) in &self.module.functions {
            if !self.symbols.functions.values().any(|id| id == func_id) {
                missing_symbols.push(format!(
                    "Function '{}' has no symbol table entry",
                    func.name
                ));
            }
        }

        // Check all globals
        for (global_id, global) in &self.module.globals {
            if !self.symbols.globals.values().any(|id| id == global_id) {
                missing_symbols.push(format!(
                    "Global '{}' has no symbol table entry",
                    global.name
                ));
            }
        }

        if !missing_symbols.is_empty() {
            // Only report symbol table inconsistencies in debug/strict mode
            // These are internal compiler diagnostics, not useful for end users
            if self.config.debug_info || self.config.strict_mode {
                for msg in &missing_symbols {
                    log::trace!("Symbol table inconsistency: {}", msg);
                }
            }

            if self.config.strict_mode {
                return Err(crate::CompilerError::Analysis(format!(
                    "Symbol table verification failed: {} unresolved references",
                    missing_symbols.len()
                )));
            }
        }

        Ok(())
    }
}

impl LoweringPipeline {
    pub fn new() -> Self {
        Self { passes: Vec::new() }
    }

    /// Add a pass to the pipeline
    pub fn add_pass(&mut self, pass: Box<dyn LoweringPass>) {
        self.passes.push(pass);
    }

    /// Run all passes
    pub fn run(&mut self, context: &mut LoweringContext) -> CompilerResult<()> {
        // Sort passes by dependencies
        self.sort_passes();

        // Run each pass
        for pass in &mut self.passes {
            let pass_name = pass.name();

            if context.config.debug_info {
                context.emit_diagnostic(LoweringDiagnostic::new(
                    DiagnosticLevel::Note,
                    format!("Running lowering pass: {}", pass_name),
                ));
            }

            pass.run(context)?;
        }

        Ok(())
    }

    /// Sort passes by dependencies using topological sort (Kahn's algorithm)
    fn sort_passes(&mut self) {
        use std::collections::{HashMap, HashSet, VecDeque};

        if self.passes.is_empty() {
            return;
        }

        // Build dependency graph
        let mut in_degree: HashMap<&'static str, usize> = HashMap::new();
        let mut adjacency: HashMap<&'static str, Vec<usize>> = HashMap::new();
        let mut name_to_idx: HashMap<&'static str, usize> = HashMap::new();

        // Initialize data structures
        for (idx, pass) in self.passes.iter().enumerate() {
            let name = pass.name();
            name_to_idx.insert(name, idx);
            in_degree.insert(name, 0);
            adjacency.insert(name, Vec::new());
        }

        // Count in-degrees and build adjacency list
        for (idx, pass) in self.passes.iter().enumerate() {
            for dep in pass.dependencies() {
                // Check if dependency exists
                if !name_to_idx.contains_key(dep) {
                    panic!(
                        "Pass '{}' depends on '{}' which is not registered",
                        pass.name(),
                        dep
                    );
                }

                // Add edge: dep -> current pass
                adjacency.get_mut(dep).unwrap().push(idx);
                *in_degree.get_mut(pass.name()).unwrap() += 1;
            }
        }

        // Kahn's algorithm: start with passes that have no dependencies
        let mut queue: VecDeque<usize> = VecDeque::new();
        for (idx, pass) in self.passes.iter().enumerate() {
            if *in_degree.get(pass.name()).unwrap() == 0 {
                queue.push_back(idx);
            }
        }

        // Topological sort
        let mut sorted_indices: Vec<usize> = Vec::new();
        let mut visited: HashSet<&'static str> = HashSet::new();

        while let Some(idx) = queue.pop_front() {
            let pass_name = self.passes[idx].name();
            sorted_indices.push(idx);
            visited.insert(pass_name);

            // Reduce in-degree for dependent passes
            for &dependent_idx in adjacency.get(pass_name).unwrap() {
                let dependent_name = self.passes[dependent_idx].name();
                let degree = in_degree.get_mut(dependent_name).unwrap();
                *degree -= 1;

                if *degree == 0 {
                    queue.push_back(dependent_idx);
                }
            }
        }

        // Detect cycles
        if sorted_indices.len() != self.passes.len() {
            let mut unvisited: Vec<&'static str> = Vec::new();
            for pass in &self.passes {
                if !visited.contains(pass.name()) {
                    unvisited.push(pass.name());
                }
            }
            panic!("Circular dependency detected among passes: {:?}", unvisited);
        }

        // Reorder passes based on sorted indices
        let mut sorted_passes: Vec<Box<dyn LoweringPass>> = Vec::new();
        for idx in sorted_indices {
            // We need to temporarily take ownership - use swap_remove and rebuild
            sorted_passes.push(std::mem::replace(
                &mut self.passes[idx],
                Box::new(passes::CfgConstructionPass), // Dummy placeholder
            ));
        }

        self.passes = sorted_passes;
    }
}

/// Standard lowering passes
pub mod passes {
    use super::*;

    /// CFG construction pass
    pub struct CfgConstructionPass;

    impl LoweringPass for CfgConstructionPass {
        fn name(&self) -> &'static str {
            "cfg-construction"
        }

        fn dependencies(&self) -> &[&'static str] {
            &[]
        }

        fn run(&mut self, _context: &mut LoweringContext) -> CompilerResult<()> {
            // CFG is built during function lowering
            Ok(())
        }
    }

    /// SSA construction pass
    pub struct SsaConstructionPass;

    impl LoweringPass for SsaConstructionPass {
        fn name(&self) -> &'static str {
            "ssa-construction"
        }

        fn dependencies(&self) -> &[&'static str] {
            &["cfg-construction"]
        }

        fn run(&mut self, _context: &mut LoweringContext) -> CompilerResult<()> {
            // SSA is built during function lowering
            Ok(())
        }
    }

    /// Type validation pass
    pub struct TypeValidationPass;

    impl LoweringPass for TypeValidationPass {
        fn name(&self) -> &'static str {
            "type-validation"
        }

        fn dependencies(&self) -> &[&'static str] {
            &["ssa-construction"]
        }

        fn run(&mut self, context: &mut LoweringContext) -> CompilerResult<()> {
            // Validate all types in HIR
            let functions: Vec<_> = context.module.functions.values().cloned().collect();
            for func in &functions {
                Self::validate_function_types(func, context)?;
            }

            Ok(())
        }
    }

    impl TypeValidationPass {
        fn validate_function_types(
            func: &HirFunction,
            context: &mut LoweringContext,
        ) -> CompilerResult<()> {
            // Validate parameter types
            for param in &func.signature.params {
                if !Self::is_valid_hir_type(&param.ty) {
                    context.emit_diagnostic(LoweringDiagnostic::error(format!(
                        "Invalid parameter type in function {}: {:?}",
                        func.name, param.ty
                    )));
                }
            }

            // Validate return types
            for ret_ty in &func.signature.returns {
                if !Self::is_valid_hir_type(ret_ty) {
                    context.emit_diagnostic(LoweringDiagnostic::error(format!(
                        "Invalid return type in function {}: {:?}",
                        func.name, ret_ty
                    )));
                }
            }

            Ok(())
        }

        fn is_valid_hir_type(ty: &HirType) -> bool {
            match ty {
                HirType::Ptr(inner) => Self::is_valid_hir_type(inner),
                HirType::Array(inner, _) => Self::is_valid_hir_type(inner),
                HirType::Vector(inner, _) => Self::is_valid_hir_type(inner),
                HirType::Struct(s) => s.fields.iter().all(Self::is_valid_hir_type),
                HirType::Function(f) => {
                    f.params.iter().all(Self::is_valid_hir_type)
                        && f.returns.iter().all(Self::is_valid_hir_type)
                }
                _ => true,
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use zyntax_typed_ast::AstArena;

    // Test passes for topological sort
    struct PassA;
    impl LoweringPass for PassA {
        fn name(&self) -> &'static str {
            "pass-a"
        }
        fn dependencies(&self) -> &[&'static str] {
            &[]
        }
        fn run(&mut self, _context: &mut LoweringContext) -> CompilerResult<()> {
            Ok(())
        }
    }

    struct PassB;
    impl LoweringPass for PassB {
        fn name(&self) -> &'static str {
            "pass-b"
        }
        fn dependencies(&self) -> &[&'static str] {
            &["pass-a"]
        }
        fn run(&mut self, _context: &mut LoweringContext) -> CompilerResult<()> {
            Ok(())
        }
    }

    struct PassC;
    impl LoweringPass for PassC {
        fn name(&self) -> &'static str {
            "pass-c"
        }
        fn dependencies(&self) -> &[&'static str] {
            &["pass-a"]
        }
        fn run(&mut self, _context: &mut LoweringContext) -> CompilerResult<()> {
            Ok(())
        }
    }

    struct PassD;
    impl LoweringPass for PassD {
        fn name(&self) -> &'static str {
            "pass-d"
        }
        fn dependencies(&self) -> &[&'static str] {
            &["pass-b", "pass-c"]
        }
        fn run(&mut self, _context: &mut LoweringContext) -> CompilerResult<()> {
            Ok(())
        }
    }

    #[test]
    fn test_pass_topological_sort_simple() {
        // Test: B depends on A
        // Expected order: A, B
        let mut pipeline = LoweringPipeline { passes: Vec::new() };
        pipeline.passes.push(Box::new(PassB));
        pipeline.passes.push(Box::new(PassA));

        pipeline.sort_passes();

        assert_eq!(pipeline.passes.len(), 2);
        assert_eq!(pipeline.passes[0].name(), "pass-a");
        assert_eq!(pipeline.passes[1].name(), "pass-b");
    }

    #[test]
    fn test_pass_topological_sort_diamond() {
        // Test: Diamond dependency
        //       A
        //      / \
        //     B   C
        //      \ /
        //       D
        // Expected order: A, then B and C (either order), then D
        let mut pipeline = LoweringPipeline { passes: Vec::new() };
        pipeline.passes.push(Box::new(PassD));
        pipeline.passes.push(Box::new(PassC));
        pipeline.passes.push(Box::new(PassB));
        pipeline.passes.push(Box::new(PassA));

        pipeline.sort_passes();

        assert_eq!(pipeline.passes.len(), 4);
        assert_eq!(pipeline.passes[0].name(), "pass-a");
        // B and C can be in either order
        let middle: Vec<&str> = vec![pipeline.passes[1].name(), pipeline.passes[2].name()];
        assert!(middle.contains(&"pass-b"));
        assert!(middle.contains(&"pass-c"));
        assert_eq!(pipeline.passes[3].name(), "pass-d");
    }

    #[test]
    fn test_pass_topological_sort_independent() {
        // Test: Independent passes maintain stable order
        let mut pipeline = LoweringPipeline { passes: Vec::new() };
        pipeline.passes.push(Box::new(PassA));
        pipeline.passes.push(Box::new(PassC));

        let original_order = vec![pipeline.passes[0].name(), pipeline.passes[1].name()];

        pipeline.sort_passes();

        assert_eq!(pipeline.passes.len(), 2);
        let sorted_order = vec![pipeline.passes[0].name(), pipeline.passes[1].name()];

        // Independent passes keep their original relative order
        assert!(sorted_order == original_order);
    }

    #[test]
    #[should_panic(expected = "Circular dependency detected")]
    fn test_pass_circular_dependency() {
        // Test circular dependencies are detected
        struct PassX;
        impl LoweringPass for PassX {
            fn name(&self) -> &'static str {
                "pass-x"
            }
            fn dependencies(&self) -> &[&'static str] {
                &["pass-y"]
            }
            fn run(&mut self, _context: &mut LoweringContext) -> CompilerResult<()> {
                Ok(())
            }
        }

        struct PassY;
        impl LoweringPass for PassY {
            fn name(&self) -> &'static str {
                "pass-y"
            }
            fn dependencies(&self) -> &[&'static str] {
                &["pass-x"]
            }
            fn run(&mut self, _context: &mut LoweringContext) -> CompilerResult<()> {
                Ok(())
            }
        }

        let mut pipeline = LoweringPipeline { passes: Vec::new() };
        pipeline.passes.push(Box::new(PassX));
        pipeline.passes.push(Box::new(PassY));

        pipeline.sort_passes(); // Should panic
    }

    #[test]
    #[should_panic(expected = "depends on")]
    fn test_pass_missing_dependency() {
        // Test missing dependencies are detected
        struct PassMissing;
        impl LoweringPass for PassMissing {
            fn name(&self) -> &'static str {
                "pass-missing"
            }
            fn dependencies(&self) -> &[&'static str] {
                &["nonexistent-pass"]
            }
            fn run(&mut self, _context: &mut LoweringContext) -> CompilerResult<()> {
                Ok(())
            }
        }

        let mut pipeline = LoweringPipeline { passes: Vec::new() };
        pipeline.passes.push(Box::new(PassMissing));

        pipeline.sort_passes(); // Should panic
    }

    #[test]
    fn test_builtin_simd_aliases_convert_to_hir_vectors() {
        let mut arena = AstArena::new();

        let f32x4 = arena.intern_string("f32x4");
        let f64x2 = arena.intern_string("f64x2");
        let i32x4 = arena.intern_string("i32x4");
        let i64x2 = arena.intern_string("i64x2");

        assert!(matches!(
            LoweringContext::try_parse_builtin_simd_type(f32x4),
            Some(HirType::Vector(elem, 4)) if matches!(*elem, HirType::F32)
        ));
        assert!(matches!(
            LoweringContext::try_parse_builtin_simd_type(f64x2),
            Some(HirType::Vector(elem, 2)) if matches!(*elem, HirType::F64)
        ));
        assert!(matches!(
            LoweringContext::try_parse_builtin_simd_type(i32x4),
            Some(HirType::Vector(elem, 4)) if matches!(*elem, HirType::I32)
        ));
        assert!(matches!(
            LoweringContext::try_parse_builtin_simd_type(i64x2),
            Some(HirType::Vector(elem, 2)) if matches!(*elem, HirType::I64)
        ));
    }

    #[test]
    fn test_simd_alias_detection_for_unsupported_shapes() {
        let mut arena = AstArena::new();
        let unsupported = arena.intern_string("i16x8");
        let nonsimd = arena.intern_string("Tensor");

        assert!(LoweringContext::looks_like_simd_alias(unsupported));
        assert!(LoweringContext::try_parse_builtin_simd_type(unsupported).is_none());
        assert!(!LoweringContext::looks_like_simd_alias(nonsimd));
    }
}
