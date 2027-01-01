//! # LLVM JIT Backend
//!
//! Compiles HIR → LLVM IR and installs the result into the running
//! process. Two installers are available, selected by `use_mcjit`.
//!
//! ## MCJIT (default)
//!
//! 1. **Lower**: HIR → LLVM IR (via `LLVMBackend`), at tier >= 1 with a
//!    resume point per selected loop header, then the pass pipeline over
//!    all of it.
//! 2. **Stamp**: give each function the host's `target-cpu` and
//!    `target-features`, which the engine does not infer on its own.
//! 3. **Verify**: `module.verify()`.
//! 4. **Install**: add a private module to the retained MCJIT engine, bind
//!    runtime symbols, resolve code addresses, and release the module IR.
//!
//! Nothing outside the process is involved, so installation costs
//! milliseconds and needs no toolchain on the machine running the code.
//!
//! ## Object-file fallback
//!
//! 1. **Lower**, then pre-pass `module.verify()`, `default<O3>` (or the
//!    matching level), then post-pass `verify()`.
//! 2. **Emit**: `TargetMachine::write_to_file(FileType::Object)` to a
//!    tempfile. Reloc mode `PIC`, code model `Default`.
//! 3. **Trampolines**: synthesise an assembly file defining each runtime
//!    symbol as a real function whose body loads the host pointer and
//!    tail-jumps — this path's stand-in for `add_global_mapping`.
//! 4. **Link**: shell out to `cc`/`clang`/`gcc` with `-shared` (Linux) or
//!    `-dynamiclib` (macOS). See [`crate::llvm_link::link_to_dylib`].
//! 5. **Load**: `dlopen(RTLD_NOW | RTLD_GLOBAL)` and `dlsym` each function
//!    symbol into `function_pointers`.
//!
//! This route needs a C toolchain present at run time, so it suits
//! producing an artefact more than serving a process.
//!
//! ## vs AOT LLVM Backend
//! - AOT (`llvm_backend.rs`): compile entire program to standalone exe.
//! - JIT (this file): same lowering but loaded back into the running
//!   process via dlopen. Suitable for tiered compilation.
//!
//! Both share the HIR → LLVM IR translation logic.

use crate::hir::{HirFunction, HirId, HirModule, HirType};
use crate::llvm_backend::LLVMBackend;
use crate::{CompilerError, CompilerResult};
use indexmap::IndexMap;
use inkwell::{
    OptimizationLevel,
    context::Context,
    execution_engine::ExecutionEngine,
    passes::PassBuilderOptions,
    targets::{CodeModel, FileType, RelocMode, Target, TargetMachine},
};
use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{LazyLock, Mutex};

/// Process-global cache of fully-loaded JIT dylibs, keyed by a content
/// hash supplied by the caller. The library is leaked into the cache
/// so its mapped code pages stay alive for the rest of the process —
/// dropping it would munmap the pages and dangle every function
/// pointer we ever resolved through it. The cache survives across
/// fresh `LLVMJitBackend` instances within the same process, which is
/// exactly the bench-harness pattern (each kernel iteration creates
/// a fresh runtime + fresh backend but reuses the same source).
///
/// The map's value is the dlsym'd `function_name → host_address` table
/// that the cached library exports. When a cache hit lands, the
/// caller rebuilds its `HirId → host_address` map against the current
/// HirModule's `get_function_symbols` output without touching the
/// linker or dlopen — saving the dominant ~370 ms install cost on
/// macOS aarch64 and ~70 ms on Linux x86_64.
static DYLIB_CACHE: LazyLock<Mutex<HashMap<String, &'static HashMap<String, usize>>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

/// Monotonic counter for tempfile naming uniqueness within a process.
static AOT_TMP_COUNTER: AtomicUsize = AtomicUsize::new(0);

/// `ZYNTAX_DISABLE_LLVM_INSTALL=1` makes every in-process install fail, so
/// each function stays on its Cranelift code; safe to run with.
fn installs_disabled() -> bool {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OFF.get_or_init(|| std::env::var_os("ZYNTAX_DISABLE_LLVM_INSTALL").is_some())
}

/// Compiles HIR to native code through MCJIT, or through the optional
/// object-file/linker installer. Published code lives with the backend.
pub struct LLVMJitBackend<'ctx> {
    /// The context the caller made, unless it is made at the first compile
    /// (`deferred_context`).
    context: Option<&'ctx Context>,

    /// The module a promotion recompiles out of.
    ///
    /// Supplies callee signatures and globals for cross-tier links, or
    /// callee bodies when compiling without those links.
    module_context: Option<std::sync::Arc<HirModule>>,
    /// Functions of the module context whose address is observable,
    /// which changes how they return an aggregate; read with the
    /// context.
    address_taken: crate::hir::IdHashSet<HirId>,

    /// How a promotion reaches the rest of the program without
    /// compiling it: the cell registry key of the tier that holds the
    /// callees, and where that tier keeps each module global. Set by the
    /// runtime; without it a promotion compiles its callee closure. See
    /// [`Self::set_cross_tier_links`].
    cross_tier_key: Option<u64>,
    global_resolver: Option<std::sync::Arc<dyn Fn(HirId) -> Option<usize> + Send + Sync>>,
    /// The body each tier compiles of a module function, when it is not
    /// the module context's own; a callee compiled alongside a promoted
    /// function takes it. See [`Self::set_body_source`].
    #[allow(clippy::type_complexity)]
    body_source:
        Option<std::sync::Arc<dyn Fn(HirId) -> Option<std::sync::Arc<HirFunction>> + Send + Sync>>,
    /// What the module being compiled reaches across tiers, handed to
    /// the lowering.
    pending_cross_tier: HashMap<HirId, crate::llvm_backend::CrossTierCallee>,
    pending_shared_globals: HashMap<HirId, usize>,
    pending_entry_abi: Option<(HirId, crate::abi::FunctionAbi)>,

    /// Loaded shared object. Holding this `Library` keeps the mapped
    /// code pages alive — dropping it would munmap them and any held
    /// function pointer would dangle. Stored after a successful
    /// `compile_module` so the runtime can keep dispatching.
    loaded_lib: Option<libloading::Library>,

    /// Function pointers cache (stored as usize for thread safety).
    pub(crate) function_pointers: IndexMap<HirId, usize>,

    /// Optimization level.
    opt_level: OptimizationLevel,

    /// The host-tuned target machine, created by the first LLVM compile and
    /// reused for subsequent modules and resume points.
    target_machine: once_cell::unsync::OnceCell<TargetMachine>,
    /// Milliseconds the last compile spent lowering to IR and in the
    /// optimisation passes, for the trace.
    last_ir_ms: std::cell::Cell<(f64, f64)>,

    /// Runtime symbols available to JIT-compiled code. Each entry is a
    /// host-side function pointer that will get baked into a
    /// trampoline stub during link.
    pub(crate) runtime_symbols: IndexMap<String, usize>,

    /// Symbol signatures for auto-boxing (symbol name → signature).
    symbol_signatures: Vec<crate::zrtl::RuntimeSymbolInfo>,

    /// Optional reachable-from-`main` function filter passed through
    /// to `LLVMBackend::set_only_compile_reachable` on every
    /// `compile_module`. Set by the runtime via
    /// `set_only_compile_reachable`; mirrors the Cranelift JIT path
    /// that the runtime already gates on `reachable_function_ids`.
    only_compile_reachable: Option<crate::hir::IdHashSet<HirId>>,
    /// The functions a host enters through, which keep their source
    /// name so something outside can still ask for them by it.
    entry_names: std::collections::HashSet<String>,

    /// Optional content-hash cache key supplied by the caller. When
    /// set, `compile_module` checks `DYLIB_CACHE` for a previously
    /// loaded dylib with the same effective key (caller key + a
    /// runtime-address fingerprint) and short-circuits the install
    /// pipeline on a hit. See [`Self::set_cache_key`].
    cache_key: Option<String>,

    /// Install code through an in-process MCJIT engine instead of the
    /// object-file + linker + `dlopen` pipeline. See
    /// [`Self::set_use_mcjit`].
    use_mcjit: bool,

    /// Owns emitted code for the lifetime of every published pointer.
    /// Each install releases its module IR after resolving its addresses.
    engine: Option<ExecutionEngine<'ctx>>,
    /// Distinguishes symbols from repeated entry and OSR installs.
    install_serial: u64,

    /// Tier the next compile targets. OSR helpers are emitted at tier >= 1
    /// only; tier 0 is what back-edges are probed from.
    compile_tier: usize,

    /// `(function, site_key, helper_address)` from the last install.
    ///
    /// The function is carried because `compile_module` installs a whole
    /// module at once while helper slots are keyed by bead, and only the
    /// caller knows which bead a function belongs to.
    pending_osr_helpers: Vec<(HirId, u64, usize)>,

    /// The resume points the next install makes, as site keys; `None`
    /// makes one at every header. See [`Self::set_osr_helper_sites`].
    osr_helper_sites: Option<std::collections::HashSet<u64>>,
    /// Emit only the requested resume points; leave normal entry cells alone.
    osr_helpers_only: bool,

    /// Declared last, so it is dropped after every module and engine made
    /// in it.
    deferred_context: Option<DeferredContext>,
}

/// A context made when it is first asked for, after the image's static
/// initialisers have run ([`crate::llvm_targets::run_static_initializers`]):
/// a runtime that never compiles at this tier never touches LLVM.
#[derive(Default)]
struct DeferredContext(std::sync::OnceLock<OwnedContext>);

struct OwnedContext(Box<Context>);

// SAFETY: the context is only reached through its backend, which callers
// serialise (`ZyntaxLlvmBackend` holds it under a mutex).
unsafe impl Send for OwnedContext {}
unsafe impl Sync for OwnedContext {}

impl DeferredContext {
    fn get(&self) -> &Context {
        &self
            .0
            .get_or_init(|| {
                crate::llvm_targets::run_static_initializers();
                OwnedContext(Box::new(Context::create()))
            })
            .0
    }
}

impl LLVMJitBackend<'static> {
    /// A backend that makes its own context at its first compile.
    pub fn deferred() -> CompilerResult<Self> {
        let mut backend = Self::with_context(None, OptimizationLevel::Aggressive);
        backend.deferred_context = Some(DeferredContext::default());
        Ok(backend)
    }
}

impl<'ctx> LLVMJitBackend<'ctx> {
    /// The context modules are made in.
    fn context(&self) -> &'ctx Context {
        if let Some(context) = self.context {
            return context;
        }
        let deferred = self
            .deferred_context
            .as_ref()
            .expect("a backend is given a context or makes its own");
        // SAFETY: only `deferred` makes a backend without a given context,
        // and it makes an `LLVMJitBackend<'static>`; the context lives in
        // the backend's last field, dropped after everything made in it.
        unsafe { &*(deferred.get() as *const Context) }
    }
    /// Create a new LLVM JIT backend with aggressive optimisation.
    pub fn new(context: &'ctx Context) -> CompilerResult<Self> {
        Self::with_opt_level(context, OptimizationLevel::Aggressive)
    }

    /// Create with custom optimisation level.
    pub fn with_opt_level(
        context: &'ctx Context,
        opt_level: OptimizationLevel,
    ) -> CompilerResult<Self> {
        Ok(Self::with_context(Some(context), opt_level))
    }

    fn with_context(context: Option<&'ctx Context>, opt_level: OptimizationLevel) -> Self {
        let mut backend = Self {
            context,
            module_context: None,
            address_taken: Default::default(),
            cross_tier_key: None,
            global_resolver: None,
            body_source: None,
            pending_cross_tier: HashMap::new(),
            pending_shared_globals: HashMap::new(),
            pending_entry_abi: None,
            loaded_lib: None,
            function_pointers: IndexMap::new(),
            opt_level,
            target_machine: once_cell::unsync::OnceCell::new(),
            last_ir_ms: std::cell::Cell::new((0.0, 0.0)),
            runtime_symbols: IndexMap::new(),
            symbol_signatures: Vec::new(),
            only_compile_reachable: None,
            entry_names: Default::default(),
            cache_key: None,
            use_mcjit: Self::default_use_mcjit(),
            engine: None,
            install_serial: 0,
            compile_tier: 0,
            pending_osr_helpers: Vec::new(),
            osr_helper_sites: None,
            osr_helpers_only: false,
            deferred_context: None,
        };

        // The allocation intrinsics call into the runtime's pools. Both
        // installers resolve anything they were not handed with
        // `dlsym(RTLD_DEFAULT)`, which finds libc's `malloc` but not a
        // `#[no_mangle]` symbol living in an rlib: that never reaches
        // the executable's dynamic symbol table. Handing over the
        // addresses is what makes them findable.
        backend.register_symbols(&crate::pool_alloc::alloc_runtime_symbols());
        backend.register_symbols(&crate::string_intrinsics::string_runtime_symbols());

        backend
    }

    /// Set a content-hash cache key for subsequent `compile_module`
    /// calls. When supplied, the install path consults the
    /// process-global `DYLIB_CACHE`: a cache hit reuses the already-
    /// loaded dylib's `dlsym`'d address table and skips the LLVM IR
    /// emit + opt + linker + dlopen chain (saves ~370 ms on macOS
    /// aarch64, ~70 ms on Linux x86_64). The effective key combines
    /// `key` with a runtime-address fingerprint so cache entries
    /// stale across process restarts (ASLR moves runtime symbols)
    /// invalidate automatically.
    ///
    /// Pass `None` to disable caching for this backend.
    pub fn set_cache_key(&mut self, key: Option<String>) {
        self.cache_key = key;
    }

    /// Default install path: MCJIT.
    ///
    /// The object path needs a C toolchain and a writable temp directory on
    /// the machine running the code, which a deployed runtime may not have,
    /// and it costs a link plus `dlopen` per install rather than compiling
    /// in process.
    ///
    /// `ZYNTAX_LLVM_MCJIT` overrides in both directions — `0`/`off`/`false`
    /// forces the object path, any other value forces MCJIT.
    fn default_use_mcjit() -> bool {
        match std::env::var("ZYNTAX_LLVM_MCJIT")
            .ok()
            .as_deref()
            .map(str::trim)
        {
            Some("0") | Some("off") | Some("false") => false,
            _ => true,
        }
    }

    /// Set the tier the next compile targets. OSR helpers are emitted at
    /// tier >= 1 only.
    pub fn set_compile_tier(&mut self, tier: usize) {
        self.compile_tier = tier;
    }

    /// Limit the resume points the next tier >= 1 install makes to these
    /// sites. A helper is the function from its header on, optimised like
    /// the entry, so one is made only where a frame can take it; `None`
    /// makes one at every header.
    pub fn set_osr_helper_sites(&mut self, sites: Option<std::collections::HashSet<u64>>) {
        self.osr_helper_sites = sites;
    }

    /// Drain `(function, site_key, helper_address)` from the last install.
    pub fn take_pending_osr_helpers(&mut self) -> Vec<(HirId, u64, *mut ())> {
        std::mem::take(&mut self.pending_osr_helpers)
            .into_iter()
            .map(|(id, site, addr)| (id, site, addr as *mut ()))
            .collect()
    }

    /// Install through an in-process MCJIT engine rather than emitting an
    /// object file, invoking the system linker and `dlopen`-ing the result.
    ///
    /// The object-file path needs a C toolchain and a writable temp
    /// directory on the machine running the code, which a deployed runtime
    /// may not have. MCJIT needs neither, and installs without a link step.
    ///
    /// Defaults to MCJIT; `ZYNTAX_LLVM_MCJIT=0`/`off`/`false` selects the
    /// object-file path instead.
    pub fn set_use_mcjit(&mut self, on: bool) {
        self.use_mcjit = on;
    }

    /// Whether installs go through MCJIT.
    pub fn uses_mcjit(&self) -> bool {
        self.use_mcjit
    }

    /// `ZYNTAX_LLVM_ARGS` holds LLVM command-line options (space
    /// separated, as `opt` takes them), parsed once per process before
    /// the first compile; safe to run with when the options are.
    fn parse_llvm_args() {
        static PARSED: std::sync::Once = std::sync::Once::new();
        PARSED.call_once(|| {
            crate::llvm_targets::run_static_initializers();
            let Some(args) = std::env::var_os("ZYNTAX_LLVM_ARGS") else {
                return;
            };
            let args: Vec<std::ffi::CString> = std::iter::once("zyntax")
                .chain(args.to_string_lossy().split_whitespace())
                .filter_map(|a| std::ffi::CString::new(a).ok())
                .collect();
            let argv: Vec<*const std::ffi::c_char> = args.iter().map(|a| a.as_ptr()).collect();
            // SAFETY: `argv` holds `argc` pointers to NUL-terminated
            // strings that outlive the call, and LLVM copies what it
            // keeps.
            unsafe {
                inkwell::llvm_sys::support::LLVMParseCommandLineOptions(
                    argv.len() as std::ffi::c_int,
                    argv.as_ptr(),
                    std::ptr::null(),
                );
            }
        });
    }

    /// A target machine tuned to the host. PIC reloc mode is what a
    /// shared object needs; the default code model serves both x86_64
    /// and aarch64.
    fn host_target_machine(opt_level: OptimizationLevel) -> CompilerResult<TargetMachine> {
        let target_triple = TargetMachine::get_default_triple();
        let target = Target::from_triple(&target_triple).map_err(|e| {
            CompilerError::Backend(format!("Failed to resolve target from triple: {}", e))
        })?;
        target
            .create_target_machine(
                &target_triple,
                TargetMachine::get_host_cpu_name()
                    .to_str()
                    .unwrap_or("generic"),
                TargetMachine::get_host_cpu_features()
                    .to_str()
                    .unwrap_or(""),
                opt_level,
                RelocMode::PIC,
                CodeModel::Default,
            )
            .ok_or_else(|| CompilerError::Backend("Failed to create host target machine".into()))
    }

    /// Interpreter and baseline execution need no LLVM target registration or
    /// machine. Configuration is retained until the first LLVM compilation.
    fn target_machine(&self) -> CompilerResult<&TargetMachine> {
        self.target_machine.get_or_try_init(|| {
            crate::llvm_targets::initialize_host();
            Self::parse_llvm_args();
            Self::host_target_machine(self.opt_level)
        })
    }

    /// The pass pipeline for an optimisation level.
    fn pass_pipeline(opt_level: OptimizationLevel) -> &'static str {
        match opt_level {
            OptimizationLevel::None => "default<O0>",
            OptimizationLevel::Less => "default<O1>",
            OptimizationLevel::Default => "default<O2>",
            OptimizationLevel::Aggressive => "default<O3>",
        }
    }

    /// Tag every defined function with the host's `target-cpu` and
    /// `target-features`.
    ///
    /// A `TargetMachine` handed an explicit CPU applies it to the whole
    /// module, but MCJIT constructs its own and would otherwise generate
    /// for a generic CPU. Per-function attributes reach the same codegen
    /// decisions, so the two install paths tune identically.
    fn stamp_host_target_attributes(context: &'ctx Context, backend: &LLVMBackend<'ctx>) {
        let cpu = TargetMachine::get_host_cpu_name();
        let features = TargetMachine::get_host_cpu_features();
        let cpu = cpu.to_str().unwrap_or("generic");
        let features = features.to_str().unwrap_or("");

        let cpu_attr = context.create_string_attribute("target-cpu", cpu);
        let feat_attr = context.create_string_attribute("target-features", features);

        let mut func = backend.module().get_first_function();
        while let Some(f) = func {
            // Declarations carry no body to generate, and attributing them
            // would say something about host code we do not compile.
            if f.count_basic_blocks() > 0 {
                f.add_attribute(inkwell::attributes::AttributeLoc::Function, cpu_attr);
                f.add_attribute(inkwell::attributes::AttributeLoc::Function, feat_attr);
            }
            func = f.get_next_function();
        }
    }

    /// Install `hir_module` through an in-process execution engine.
    ///
    /// Runtime symbols are bound with `add_global_mapping` — the direct
    /// equivalent of the trampoline stubs the object path synthesises.
    /// The engine is retained because it owns the code pages.
    fn install_via_mcjit(&mut self, hir_module: &HirModule) -> CompilerResult<()> {
        if installs_disabled() {
            return Err(CompilerError::Backend("LLVM installs are disabled".into()));
        }
        let started = web_time::Instant::now();
        crate::profiling::install_trace(format_args!(
            "start tier={} functions={}",
            self.compile_tier,
            hir_module.functions.len()
        ));
        if crate::osr::osr_trace_enabled() {
            eprintln!(
                "[osr] llvm install tier={} functions={}",
                self.compile_tier,
                hir_module.functions.len()
            );
        }
        // Tier >= 1 additionally carries a resume point per selected loop
        // header, so a frame already running tier-0 code can finish here
        // rather than waiting for the next call. They are built with the
        // bodies, before the pass pipeline, so they are optimised like
        // them; the engine takes ownership until installation is complete.
        let (backend, helper_names) =
            self.compile_module_to_ir(hir_module, self.compile_tier >= 1)?;
        let ir_ms = started.elapsed().as_secs_f64() * 1e3;

        // Resolve declarations before attaching the module: a failed install
        // must not leave an unresolved module for a later codegen to visit.
        let mut functions = Vec::new();
        for func in backend.module().get_functions() {
            if func.count_basic_blocks() != 0 {
                continue;
            }
            let name = func.get_name().to_string_lossy();
            if name.starts_with("llvm.") {
                continue;
            }
            let addr = match self.runtime_symbols.get(name.as_ref()) {
                Some(addr) => *addr,
                None => {
                    let c_name = std::ffi::CString::new(name.as_bytes()).map_err(|_| {
                        CompilerError::Backend(format!("symbol name {name:?} contains NUL"))
                    })?;
                    crate::late_symbols::lookup(&name).map_or_else(
                        || unsafe { libc::dlsym(libc::RTLD_DEFAULT, c_name.as_ptr()) as usize },
                        |a| a as usize,
                    )
                }
            };
            if addr == 0 {
                return Err(CompilerError::Backend(format!(
                    "unresolved symbol {name} in MCJIT install"
                )));
            }
            functions.push((func, addr));
        }
        let mut globals: Vec<_> = backend
            .shared_global_bindings()
            .iter()
            .filter_map(|(name, addr)| backend.module().get_global(name).map(|g| (g, *addr)))
            .collect();
        // A declared global no shared binding covers is a runtime data
        // symbol whose address the code takes.
        for global in backend.module().get_globals() {
            if global.get_initializer().is_some() || globals.iter().any(|(g, _)| *g == global) {
                continue;
            }
            let name = global.get_name().to_string_lossy().into_owned();
            if let Some(addr) = self
                .runtime_symbols
                .get(&name)
                .copied()
                .or_else(|| crate::symbol_address::resolve(&name))
            {
                globals.push((global, addr));
            }
        }

        self.install_serial = self
            .install_serial
            .checked_add(1)
            .ok_or_else(|| CompilerError::Backend("MCJIT install serial exhausted".into()))?;
        let names = Self::namespace_install(backend.module(), self.install_serial);
        let backend = if let Some(engine) = &self.engine {
            engine.add_module(backend.module()).map_err(|()| {
                CompilerError::Backend("MCJIT module already belongs to an engine".into())
            })?;
            backend
        } else {
            let (backend, engine) = Self::engine_for(backend, self.opt_level)?;
            self.engine = Some(engine);
            backend
        };
        let engine = self.engine.as_ref().unwrap();
        let engine_ms = started.elapsed().as_secs_f64() * 1e3 - ir_ms;
        for (func, addr) in functions {
            engine.add_global_mapping(&func, addr);
        }
        for (global, addr) in globals {
            engine.add_global_mapping(&global, addr);
        }

        for (hir_id, name) in self.get_function_symbols(hir_module) {
            let Some(name) = names.get(&name) else {
                continue;
            };
            if let Ok(addr) = engine.get_function_address(name) {
                if crate::osr::osr_trace_enabled() {
                    eprintln!("[ptrs] llvm {hir_id:?} {name} -> {:#x}", addr as usize);
                }
                self.function_pointers.insert(hir_id, addr as usize);
            }
        }
        for (func_id, site, name) in helper_names {
            let Some(name) = names.get(&name) else {
                continue;
            };
            let resolved = engine.get_function_address(name);
            if crate::osr::osr_trace_enabled() {
                eprintln!(
                    "[osr] llvm helper {name} site={site:#x} -> {:?}",
                    resolved.as_ref().ok().map(|a| *a as usize)
                );
            }
            if let Ok(addr) = resolved {
                self.pending_osr_helpers
                    .push((func_id, site, addr as usize));
            }
        }

        if crate::osr::osr_trace_enabled() {
            let total_ms = started.elapsed().as_secs_f64() * 1e3;
            let (lowered_ms, opt_ms) = self.last_ir_ms.get();
            eprintln!(
                "[osr] llvm install {total_ms:.2} ms: ir {lowered_ms:.2}, opt {opt_ms:.2}, \
                 verify {:.2}, engine {engine_ms:.2}, codegen {:.2}",
                ir_ms - lowered_ms - opt_ms,
                total_ms - ir_ms - engine_ms
            );
        }

        // MCJIT retains the loaded object and its code/data sections after
        // detaching the module. Only the IR is released when backend drops.
        if let Err(error) = engine.remove_module(backend.module()) {
            log::warn!("MCJIT retained module IR: {error:?}");
        }
        crate::profiling::install_trace(format_args!(
            "end took {:.2} ms",
            started.elapsed().as_secs_f64() * 1e3
        ));
        Ok(())
    }

    /// The first engine, made for the module of `backend`, which it owns
    /// until the module is removed.
    fn engine_for(
        backend: LLVMBackend<'ctx>,
        opt_level: OptimizationLevel,
    ) -> CompilerResult<(LLVMBackend<'ctx>, ExecutionEngine<'ctx>)> {
        match backend.module().create_jit_execution_engine(opt_level) {
            Ok(engine) => Ok((backend, engine)),
            Err(error) => {
                let error = CompilerError::Backend(format!("MCJIT engine: {error}"));
                // LLVM frees the module it makes no engine for, and dropping
                // `backend` would free it again.
                std::mem::forget(backend);
                Err(error)
            }
        }
    }

    /// Give every install its own symbols, including mapped declarations:
    /// later installs may replace their host addresses or global storage.
    fn namespace_install(
        module: &inkwell::module::Module<'ctx>,
        serial: u64,
    ) -> HashMap<String, String> {
        use inkwell::llvm_sys::core::*;
        let mut names = HashMap::new();
        // SAFETY: all values belong to the live module. Renaming updates IR
        // references without deleting values or invalidating the iterators.
        unsafe {
            for (first, next) in [
                (
                    LLVMGetFirstFunction as unsafe extern "C" fn(_) -> _,
                    LLVMGetNextFunction as unsafe extern "C" fn(_) -> _,
                ),
                (LLVMGetFirstGlobal, LLVMGetNextGlobal),
                (LLVMGetFirstGlobalAlias, LLVMGetNextGlobalAlias),
                (LLVMGetFirstGlobalIFunc, LLVMGetNextGlobalIFunc),
            ] {
                let mut value = first(module.as_mut_ptr());
                while !value.is_null() {
                    let mut len = 0;
                    let ptr = LLVMGetValueName2(value, &mut len);
                    let old = if len == 0 {
                        String::new()
                    } else {
                        String::from_utf8_lossy(std::slice::from_raw_parts(ptr.cast::<u8>(), len))
                            .into_owned()
                    };
                    if !old.starts_with("llvm.") {
                        let name = format!("__zyntax_install_{serial}_{}", names.len());
                        LLVMSetValueName2(value, name.as_ptr().cast(), name.len());
                        // LLVM may disambiguate a collision with an existing name.
                        let ptr = LLVMGetValueName2(value, &mut len);
                        let actual = String::from_utf8_lossy(std::slice::from_raw_parts(
                            ptr.cast::<u8>(),
                            len,
                        ))
                        .into_owned();
                        names.insert(old, actual);
                    }
                    value = next(value);
                }
            }
        }
        names
    }

    /// Register symbol signatures for auto-boxing support.
    pub fn register_symbol_signatures(&mut self, symbols: &[crate::zrtl::RuntimeSymbolInfo]) {
        self.symbol_signatures.extend(symbols.iter().cloned());
    }

    /// Register a runtime symbol callable from JIT-compiled code.
    ///
    /// Call before `compile_module`. Each registered symbol becomes
    /// a trampoline stub in the linked dylib, so the .so's calls to
    /// `<name>` land on a thin shim that jumps to `ptr`.
    /// Limit subsequent `compile_module` calls to the supplied
    /// reachable-from-entry subset. Mirrors
    /// `CraneliftBackend::set_only_compile_reachable` so the LLVM AOT
    /// install pays the same scope as the Cranelift install. Without
    /// this the LLVM backend lowers + verifies + O3s every prelude
    /// helper (~100 functions on a typical bench), even when the
    /// kernel reaches only a handful.
    pub fn set_only_compile_reachable(&mut self, allowed: Option<crate::hir::IdHashSet<HirId>>) {
        self.only_compile_reachable = allowed;
    }

    /// Name the functions a host enters the program through.
    ///
    /// An entry keeps the name it was written with; every other local
    /// function is mangled to its id, which is what stops two of them
    /// sharing a symbol. Which names those are is configured, in a
    /// grammar's metadata or by the host, and this layer has no entry
    /// point of its own to guess at.
    pub fn set_entry_names(&mut self, names: std::collections::HashSet<String>) {
        self.entry_names = names;
    }

    /// Whether a function keeps the name it was written with.
    fn keeps_source_name(&self, func: &HirFunction, name: &str) -> bool {
        func.is_external || self.entry_names.contains(name)
    }

    pub fn register_symbol(&mut self, name: impl Into<String>, ptr: *const u8) {
        self.runtime_symbols.insert(name.into(), ptr as usize);
    }

    /// Register multiple runtime symbols at once.
    pub fn register_symbols(&mut self, symbols: &[(&str, *const u8)]) {
        for (name, ptr) in symbols {
            self.runtime_symbols
                .insert((*name).to_string(), *ptr as usize);
        }
    }

    /// Build `PassBuilderOptions` for LLVM optimisation passes.
    ///
    /// Loop vectorisation (LV) and SLP vectorisation stay on — those
    /// are the headline x86_64 wins for the numerical kernels.
    ///
    /// `set_loop_unrolling(true)` is deliberately NOT set: under
    /// `default<O3>`, forcing it overrides LLVM's own size/trip-count
    /// heuristic — on kernels with very large trip counts (e.g.
    /// inlined_call's 100M-iter loop with an inlinable callee) the
    /// forced unroller tries to fully unroll and the pipeline hangs.
    /// Without this override, `default<O3>` still runs the standard
    /// unroller with its built-in trip-count cap.
    ///
    /// `set_loop_interleaving(true)` is left off because it composes
    /// with the unroller. `merge_functions(true)` is on because it's
    /// cheap and shrinks dispatch tables for monomorphised generics.
    fn create_pass_options() -> PassBuilderOptions {
        let opts = PassBuilderOptions::create();
        opts.set_loop_vectorization(true);
        opts.set_loop_slp_vectorization(true);
        opts.set_merge_functions(true);
        opts
    }

    /// Mangle a function-symbol name for export through the system
    /// linker / dlsym pipeline.
    ///
    /// The MCJIT-era naming scheme used `format!("func_{:?}", id)`
    /// which produces `func_HirId(42)` — parens are linker-hostile
    /// and the `,`/`<`/`>` chars from generic Debug formats would
    /// also break ELF/Mach-O symbol parsers. This helper sanitises to
    /// `[A-Za-z0-9_$]` (all of which are accepted by the system
    /// linker on both ELF and Mach-O — `$` is widely supported, and
    /// we already use it for handler-op names like `Console$info`).
    pub fn mangle_function_name(name: &str) -> String {
        let mut s = String::with_capacity(name.len());
        for c in name.chars() {
            match c {
                'A'..='Z' | 'a'..='z' | '0'..='9' | '_' | '$' => s.push(c),
                '(' => s.push_str("_LP_"),
                ')' => s.push_str("_RP_"),
                '<' => s.push_str("_LT_"),
                '>' => s.push_str("_GT_"),
                ',' => s.push_str("_C_"),
                ' ' => s.push_str("_S_"),
                '-' => s.push_str("_D_"),
                ':' => s.push_str("_K_"),
                '.' => s.push_str("_P_"),
                _ => {
                    s.push_str(&format!("_X{:x}_", c as u32));
                }
            }
        }
        s
    }

    /// Compute the exported name a given function will carry in the
    /// dylib. Mirrors `llvm_backend.rs:281`: external functions and
    /// the `main` entry keep their original name; everything else
    /// gets the mangled `func_<HirId>` form.
    ///
    /// We mangle the raw `HirId` Debug string (which contains
    /// `HirId(<n>)` parens) so the dlsym side sees a valid symbol.
    /// The LLVM IR emit side currently uses the raw Debug form; we
    /// patch the IR-side naming to use the same mangled form in
    /// [`Self::compile_module_to_ir`].
    fn exported_name_for(&self, func: &HirFunction, id: HirId) -> String {
        let actual_name = func
            .name
            .resolve_global()
            .unwrap_or_else(|| format!("{:?}", func.name));
        if self.keeps_source_name(func, &actual_name) {
            actual_name
        } else {
            Self::mangle_function_name(&format!("func_{:?}", id))
        }
    }

    /// Patch the names of every internal (non-extern, non-main)
    /// function in an already-lowered LLVM module to use the
    /// `[A-Za-z0-9_$]` mangling. The HIR-lowering pass at
    /// `llvm_backend.rs:285` emits `format!("func_{:?}", id)` which
    /// contains parens. We rename in place so the symbols come out
    /// of the linker with a name the loader will accept.
    fn rename_mangled_functions(
        &self,
        backend: &LLVMBackend<'ctx>,
        hir_module: &HirModule,
    ) -> CompilerResult<()> {
        for (id, func) in &hir_module.functions {
            // An extern names a symbol somebody else owns, and an entry
            // keeps the name a host asks for it by.
            let actual_name = func
                .name
                .resolve_global()
                .unwrap_or_else(|| format!("{:?}", func.name));
            if self.keeps_source_name(func, &actual_name) {
                continue;
            }
            let raw = format!("func_{:?}", id);
            let mangled = Self::mangle_function_name(&raw);
            if raw == mangled {
                continue;
            }
            if let Some(fv) = backend.module().get_function(&raw) {
                fv.as_global_value().set_name(&mangled);
            }
        }
        Ok(())
    }

    /// Steps (1) to (2) of the pipeline: lower HIR → LLVM IR, verify, run
    /// the optimisation passes under the host target machine. The
    /// resulting `LLVMBackend` owns a `Module` ready for object-file
    /// emission via [`Self::compile_to_object_file`].
    fn compile_module_to_ir(
        &self,
        hir_module: &HirModule,
        with_osr_helpers: bool,
    ) -> CompilerResult<(LLVMBackend<'ctx>, Vec<(HirId, u64, String)>)> {
        let target_machine = self.target_machine()?;
        // Step 1: Lower HIR → LLVM IR.
        let mut backend = LLVMBackend::new(self.context(), "zyntax_jit");
        backend.register_symbol_signatures(&self.symbol_signatures);
        backend.set_only_compile_reachable(self.only_compile_reachable.clone());
        backend.set_cross_tier_callees(self.pending_cross_tier.clone());
        backend.set_shared_globals(self.pending_shared_globals.clone());
        if let Some((id, abi)) = &self.pending_entry_abi {
            backend.set_entry_abi(*id, abi.clone());
        }
        // The name a function is declared under and the name its address
        // is looked up by have to be decided the same way, and they are
        // decided in two places. Without this the entry is declared
        // mangled here and asked for by its source name there, every
        // lookup misses, and the tier installs nothing while reporting
        // that it is ready.
        backend.set_entry_names(self.entry_names.clone());
        // On-host JIT: target == host, so the target's VNNI capability is
        // the host's (the TargetMachine below is likewise built from
        // `get_host_cpu_features()`). A cross/portable-AOT compile would
        // instead derive this from the AOT target's declared features so
        // no host-only `vpdpbusd` is baked into the object.
        #[cfg(target_arch = "x86_64")]
        backend.set_x86_target_vnni(
            std::arch::is_x86_feature_detected!("avxvnni")
                || std::arch::is_x86_feature_detected!("avx512vnni"),
        );
        let lowering = web_time::Instant::now();
        if self.osr_helpers_only {
            // Internal calls, including recursion into the original function,
            // use the installed tier's cells. Only externs need declarations.
            backend.set_only_compile_reachable(Some(
                hir_module
                    .functions
                    .iter()
                    .filter(|(_, f)| f.is_external)
                    .map(|(id, _)| *id)
                    .collect(),
            ));
        }
        backend.lower_module(hir_module)?;

        // Patch internal function names to a linker-safe mangling.
        self.rename_mangled_functions(&backend, hir_module)?;

        let helper_names = if with_osr_helpers {
            self.emit_osr_helpers(&mut backend, hir_module)
        } else {
            Vec::new()
        };
        self.last_ir_ms
            .set((lowering.elapsed().as_secs_f64() * 1e3, 0.0));

        // Step 2: the module targets the host machine.
        backend.module().set_triple(&target_machine.get_triple());
        backend
            .module()
            .set_data_layout(&target_machine.get_target_data().get_data_layout());
        // Both optimization cost models and MCJIT codegen use the host CPU.
        Self::stamp_host_target_attributes(self.context(), &backend);

        if std::env::var("ZYNTAX_DUMP_LLVM_IR").is_ok() {
            let ir = backend.module().print_to_string().to_string();
            static DUMP_COUNTER: std::sync::atomic::AtomicU64 =
                std::sync::atomic::AtomicU64::new(0);
            let n = DUMP_COUNTER.fetch_add(1, Ordering::Relaxed);
            let fname = format!("zyntax_llvm_ir_preopt_{n:04}.ll");
            let path = std::env::temp_dir().join(fname);
            if std::fs::write(&path, &ir).is_ok() {
                eprintln!(
                    "[LLVM-IR] pre-opt IR written to {} ({} bytes)",
                    path.display(),
                    ir.len()
                );
            }
        }

        // Pre-pass verification — catches HIR→LLVM lowering bugs
        // before the optimiser amplifies them.
        if let Err(msg) = backend.module().verify() {
            let path = std::env::temp_dir().join("zyntax_llvm_ir_failed.ll");
            let _ = std::fs::write(&path, backend.module().print_to_string().to_string());
            let _ = std::fs::write(
                std::env::temp_dir().join("zyntax_llvm_verify_msg.txt"),
                msg.to_string(),
            );
            return Err(CompilerError::Backend(format!(
                "LLVM module verification failed (pre-opt): {} (IR at {})",
                msg.to_string(),
                path.display()
            )));
        }

        // Step 3: Run the optimisation pipeline.
        if self.opt_level != OptimizationLevel::None {
            let passes = Self::pass_pipeline(self.opt_level);
            let pass_options = Self::create_pass_options();
            let optimising = web_time::Instant::now();
            backend
                .module()
                .run_passes(passes, target_machine, pass_options)
                .map_err(|e| {
                    CompilerError::Backend(format!("LLVM optimisation passes failed: {}", e))
                })?;
            // x86 codegen's cmov converter only handles integer selects.
            // Price floating-point recurrences before instruction selection;
            // modules without them need no additional analyses.
            if cfg!(target_arch = "x86_64")
                && matches!(
                    self.opt_level,
                    OptimizationLevel::Default | OptimizationLevel::Aggressive
                )
                && backend.module().get_functions().any(|f| {
                    f.get_basic_blocks().iter().any(|b| {
                        b.get_instructions().any(|i| {
                            i.get_opcode() == inkwell::values::InstructionOpcode::Select
                                && i.get_type().is_float_type()
                        })
                    })
                })
            {
                backend
                    .module()
                    .run_passes(
                        "require<profile-summary>,function(select-optimize)",
                        target_machine,
                        Self::create_pass_options(),
                    )
                    .map_err(|e| {
                        CompilerError::Backend(format!("LLVM select optimisation failed: {e}"))
                    })?;
            }
            self.last_ir_ms.set((
                self.last_ir_ms.get().0,
                optimising.elapsed().as_secs_f64() * 1e3,
            ));

            if let Err(msg) = backend.module().verify() {
                return Err(CompilerError::Backend(format!(
                    "LLVM module verification failed (post-opt): {}",
                    msg.to_string()
                )));
            }

            if std::env::var("ZYNTAX_DUMP_LLVM_IR").is_ok() {
                let ir = backend.module().print_to_string().to_string();
                static POSTOPT_COUNTER: std::sync::atomic::AtomicU64 =
                    std::sync::atomic::AtomicU64::new(0);
                let n = POSTOPT_COUNTER.fetch_add(1, Ordering::Relaxed);
                let fname = format!("zyntax_llvm_ir_postopt_{n:04}.ll");
                let path = std::env::temp_dir().join(fname);
                if std::fs::write(&path, &ir).is_ok() {
                    eprintln!(
                        "[LLVM-IR] post-opt IR written to {} ({} bytes)",
                        path.display(),
                        ir.len()
                    );
                }
            }
        }

        Ok((backend, helper_names))
    }

    /// Emit a resume point for each loop header of `hir_module` that
    /// admits a layout and is among [`Self::set_osr_helper_sites`], as
    /// `(function, site, helper name)`.
    fn emit_osr_helpers(
        &self,
        backend: &mut LLVMBackend<'ctx>,
        hir_module: &HirModule,
    ) -> Vec<(HirId, u64, String)> {
        let trace = crate::osr::osr_trace_enabled();
        let mut helper_names = Vec::new();
        for (func_id, func) in hir_module.functions.iter() {
            if func.is_external {
                continue;
            }
            if let Some(allowed) = &self.only_compile_reachable {
                if !allowed.contains(func_id) {
                    continue;
                }
            }
            let name = func.name.resolve_global().unwrap_or_default();
            for header in crate::osr::find_loop_headers(func) {
                let layout = match crate::osr::osr_layout(func, header) {
                    Ok(l) => l,
                    Err(reason) => {
                        if trace {
                            eprintln!("[osr] no layout for {name:?} {header:?}: {reason:?}");
                        }
                        continue;
                    }
                };
                let site = layout.site_key();
                if self
                    .osr_helper_sites
                    .as_ref()
                    .is_some_and(|sites| !sites.contains(&site))
                {
                    continue;
                }
                let resumed = crate::osr::resumable(func, &layout);
                match backend.compile_osr_helper(&resumed, &layout) {
                    Ok(helper) => {
                        if trace {
                            eprintln!(
                                "[osr] {helper}: phis={} live_ins={:?}",
                                layout.phi_count, layout.live_in_types
                            );
                        }
                        helper_names.push((*func_id, site, helper));
                    }
                    // A header the helper shape cannot express just means
                    // no resume point for that loop.
                    Err(e) => {
                        if trace {
                            eprintln!("[osr] no helper for {name:?} {header:?}: {e}");
                        }
                    }
                }
            }
        }
        helper_names
    }

    /// Write the LLVM module to a position-independent object file.
    ///
    /// Mirrors rayzor's `compile_to_object_file` (rayzor
    /// llvm_jit_backend.rs:1191). Uses the host-tuned TargetMachine
    /// from `Self::compile_module_to_ir` for codegen options. The
    /// resulting `.o` is ready for the system linker.
    pub fn compile_to_object_file(
        &self,
        backend: &LLVMBackend<'ctx>,
        target_machine: &TargetMachine,
        output_path: &Path,
    ) -> CompilerResult<()> {
        target_machine
            .write_to_file(backend.module(), FileType::Object, output_path)
            .map_err(|e| CompilerError::Backend(format!("Failed to emit object file: {}", e)))
    }

    /// Enumerate every emitted-with-body function in the module as
    /// `(HirId, exported-symbol-name)`. Externs are excluded — they
    /// are call targets, not export targets.
    ///
    /// The returned names already use the mangled form, so callers
    /// can feed them straight to dlsym.
    pub fn get_function_symbols(&self, hir_module: &HirModule) -> BTreeMap<HirId, String> {
        let mut map = BTreeMap::new();
        if self.osr_helpers_only {
            return map;
        }
        for (id, function) in &hir_module.functions {
            if function.is_external {
                continue;
            }
            if let Some(allowed) = &self.only_compile_reachable {
                if !allowed.contains(id) {
                    continue;
                }
            }
            map.insert(*id, self.exported_name_for(function, *id));
        }
        map
    }

    /// Build a unique tempfile path with the supplied extension.
    fn build_temp_path(extension: &str) -> std::path::PathBuf {
        let counter = AOT_TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let nanos = web_time::SystemTime::now()
            .duration_since(web_time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let mut p = std::env::temp_dir();
        p.push(format!("zyntax_llvm_{nanos}_{pid}_{counter}.{extension}"));
        p
    }

    /// Compile a HIR module through the selected installer. Published
    /// function pointers remain valid for the lifetime of the MCJIT engine.
    ///
    /// Errors:
    /// - HIR → LLVM IR lowering / verification / optimisation failure
    ///   surface as `CompilerError::Backend`.
    /// - No system linker found / link errors / dlopen errors surface
    ///   as `CompilerError::Backend` too. The runtime's calling code
    ///   treats any error as a soft-fail and stays on Cranelift.
    pub fn compile_module(&mut self, hir_module: &HirModule) -> CompilerResult<()> {
        use crate::llvm_link::{Triple, link_to_dylib, load_dylib};

        // Reset state from any previous compile.
        self.function_pointers.clear();
        self.loaded_lib = None;

        if self.use_mcjit {
            return self.install_via_mcjit(hir_module);
        }

        // Cache check. The effective key is `caller_key ⊕ runtime-
        // address fingerprint`: the fingerprint catches stale entries
        // across process restarts (ASLR moves library-resident symbols
        // like `println_dynamic`, the BC interp's tick callbacks, etc.
        // — the cached dylib's trampolines hardcode those addresses so
        // we have to invalidate when they change). When the caller
        // didn't supply a key, caching is off entirely.
        let cache_id = self.cache_key.as_ref().map(|k| {
            let mut h = fnv1a_64(k.as_bytes());
            // Domain separator + sorted (name, addr) so the fingerprint
            // is independent of `runtime_symbols` insertion order.
            h = fnv1a_64_update(h, b"\0syms\0");
            let mut sorted: Vec<(&String, &usize)> = self.runtime_symbols.iter().collect();
            sorted.sort_by(|a, b| a.0.cmp(b.0));
            for (name, addr) in sorted {
                h = fnv1a_64_update(h, name.as_bytes());
                h = fnv1a_64_update(h, &(*addr as u64).to_le_bytes());
            }
            format!("{h:016x}")
        });
        if let Some(id) = cache_id.as_ref() {
            if let Some(name_to_ptr) = DYLIB_CACHE.lock().unwrap().get(id).copied() {
                // Cache hit. Re-resolve current HirModule's function
                // symbols against the cached `name → addr` table.
                let func_syms = self.get_function_symbols(hir_module);
                for (hir_id, name) in &func_syms {
                    if let Some(ptr) = name_to_ptr.get(name) {
                        self.function_pointers.insert(*hir_id, *ptr);
                    }
                }
                // `loaded_lib` stays None; the library lives in the
                // cache for the rest of the process.
                return Ok(());
            }
        }

        // (1) to (3) Lower + optimise.
        let (backend, _) = self.compile_module_to_ir(hir_module, false)?;

        // (4) Write PIC object file to a tempfile.
        let triple = Triple::host();
        let obj_path = Self::build_temp_path("o");
        let dylib_path = Self::build_temp_path(triple.dylib_ext());
        self.compile_to_object_file(&backend, self.target_machine()?, &obj_path)?;
        // The module is no longer needed; drop it so the LLVM
        // resources are freed before the slow linker stage.
        drop(backend);

        // (5) Synthesise trampolines + link to dylib. The runtime
        // symbols list comes from `self.runtime_symbols` — populated
        // by `register_symbol[s]` before this call.
        let symbols: Vec<(String, usize)> = self
            .runtime_symbols
            .iter()
            .map(|(n, p)| (n.clone(), *p))
            .collect();
        let link_result = link_to_dylib(&obj_path, &dylib_path, &symbols);
        if let Err(e) = link_result {
            let _ = std::fs::remove_file(&obj_path);
            return Err(CompilerError::Backend(format!("link: {e}")));
        }

        // The .o is no longer needed once the .dylib exists.
        let _ = std::fs::remove_file(&obj_path);

        // (6) dlopen + dlsym every exported function symbol.
        let func_syms = self.get_function_symbols(hir_module);
        let names: Vec<String> = func_syms.values().cloned().collect();
        let load_result = load_dylib(&dylib_path, &names);
        let (lib, name_to_ptr) = match load_result {
            Ok(v) => v,
            Err(e) => {
                let _ = std::fs::remove_file(&dylib_path);
                return Err(CompilerError::Backend(format!("load: {e}")));
            }
        };

        // (7) Populate function_pointers from the dlsym results.
        for (hir_id, name) in &func_syms {
            if let Some(ptr) = name_to_ptr.get(name) {
                self.function_pointers.insert(*hir_id, *ptr);
            }
        }

        // (8) The mapping is now mmap'd; the inode can go. POSIX
        // dlopen pins the inode + mapping past unlink so this is
        // safe on macOS and Linux.
        let _ = std::fs::remove_file(&dylib_path);

        // Populate the process-global cache if a key was supplied.
        // Leaks the library and the `name → addr` map into 'static
        // storage — both have to stay alive for the lifetime of every
        // future cache hit, and a leak is the simplest way to express
        // "alive for the rest of the process". For runs without a
        // cache key, no leak occurs (the library is moved into
        // `self.loaded_lib` as before).
        if let Some(id) = cache_id {
            let leaked_map: &'static HashMap<String, usize> =
                Box::leak(Box::new(name_to_ptr.clone()));
            Box::leak(Box::new(lib));
            DYLIB_CACHE.lock().unwrap().insert(id, leaked_map);
        } else {
            // Pin the library — dropping it would unmap the code pages
            // and any held function pointer would dangle.
            self.loaded_lib = Some(lib);
        }

        Ok(())
    }

    /// The module a later promotion recompiles out of.
    ///
    /// Call this with the whole module before promoting any function from
    /// it; see [`Self::module_context`].
    pub fn set_module_context(&mut self, module: std::sync::Arc<HirModule>) {
        let same = self
            .module_context
            .as_ref()
            .is_some_and(|m| std::sync::Arc::ptr_eq(m, &module));
        if !same {
            self.address_taken = crate::dce::address_taken_functions(&module);
        }
        self.module_context = Some(module);
    }

    /// How a promoted function reaches functions and globals another
    /// tier compiled: callees through their cells under `key`, globals
    /// at the addresses `globals` answers. With these a promotion
    /// compiles the one function.
    pub fn set_cross_tier_links(
        &mut self,
        key: u64,
        globals: std::sync::Arc<dyn Fn(HirId) -> Option<usize> + Send + Sync>,
    ) {
        self.cross_tier_key = Some(key);
        self.global_resolver = Some(globals);
    }

    /// Where a callee compiled alongside a promoted function takes its
    /// body from: `bodies` answers with the body every tier compiles of
    /// a function, or `None` for one whose module-context body is that.
    #[allow(clippy::type_complexity)]
    pub fn set_body_source(
        &mut self,
        bodies: std::sync::Arc<dyn Fn(HirId) -> Option<std::sync::Arc<HirFunction>> + Send + Sync>,
    ) {
        self.body_source = Some(bodies);
    }

    /// Separate helpers need stable cross-tier call cells. An outlined region
    /// already shares its entry body with its reentry helper.
    pub(crate) fn can_compile_helpers_only(&self, function: &HirFunction) -> bool {
        self.use_mcjit
            && self.cross_tier_key.is_some()
            && !function.attributes.osr_region
            && !self.address_taken.contains(&function.id)
    }

    /// Compile selected resume points without replacing or duplicating the entry.
    pub(crate) fn compile_resume_points(
        &mut self,
        id: HirId,
        function: &HirFunction,
    ) -> CompilerResult<()> {
        self.osr_helpers_only = self.can_compile_helpers_only(function);
        let entries = self
            .osr_helpers_only
            .then(|| std::mem::take(&mut self.function_pointers));
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            self.compile_function(id, function)
        }));
        self.osr_helpers_only = false;
        if let Some(entries) = entries {
            self.function_pointers = entries;
        }
        result.unwrap_or_else(|panic| std::panic::resume_unwind(panic))
    }

    /// Compile one function using cross-tier call cells and shared globals.
    /// Without MCJIT cross-tier links, compile its reachable callee closure
    /// from the module context alongside it.
    pub fn compile_function(&mut self, id: HirId, function: &HirFunction) -> CompilerResult<()> {
        use std::collections::HashSet;

        let mut functions: crate::hir::IdMap<HirId, HirFunction> = Default::default();
        functions.insert(id, function.clone());
        let mut globals = crate::hir::IdMap::default();
        let mut types = crate::hir::IdMap::default();
        let mut effects = crate::hir::IdMap::default();
        let mut handlers = crate::hir::IdMap::default();
        self.pending_cross_tier.clear();
        self.pending_shared_globals.clear();
        self.pending_entry_abi = None;
        if let Some(ctx) = self.module_context.clone() {
            let own_module = self.cross_tier_key.is_some() && self.use_mcjit;
            if own_module {
                // The function alone. Its entry is published where callers
                // of the tier below reach it, so its own convention has
                // to be one both tiers read the same way.
                let abi = crate::abi::function_abi(function, self.address_taken.contains(&id));
                if !crate::abi::llvm_entry_abi_supported(function, self.address_taken.contains(&id))
                {
                    return Err(CompilerError::Backend(format!(
                        "{} has an unsupported LLVM entry ABI",
                        function.name.resolve_global().unwrap_or_default()
                    )));
                }
                self.pending_entry_abi = Some((id, abi));
                let key = self.cross_tier_key.unwrap_or_default();
                for callee in direct_callees(function) {
                    if callee == id && !self.osr_helpers_only {
                        continue;
                    }
                    let Some(f) = (if callee == id {
                        Some(function)
                    } else {
                        ctx.functions.get(&callee)
                    }) else {
                        continue;
                    };
                    if f.is_external {
                        functions.insert(callee, f.clone());
                        continue;
                    }
                    let abi = crate::abi::function_abi(f, self.address_taken.contains(&callee));
                    self.pending_cross_tier.insert(
                        callee,
                        crate::llvm_backend::CrossTierCallee {
                            name: f.name.resolve_global().unwrap_or_default(),
                            params: f.signature.params.iter().map(|p| p.ty.clone()).collect(),
                            returns: f.signature.returns.clone(),
                            abi,
                            cell: crate::reload::call_cell_addr(key, callee),
                        },
                    );
                }
                // The globals these functions name, and no other: the
                // rest of the module's would be declared and bound for
                // nothing.
                let used: HashSet<HirId> = functions
                    .values()
                    .flat_map(|f| f.values.values())
                    .filter_map(|v| match v.kind {
                        crate::hir::HirValueKind::Global(gid) => Some(gid),
                        _ => None,
                    })
                    .collect();
                for gid in &used {
                    if let Some(g) = ctx.globals.get(gid) {
                        globals.insert(*gid, g.clone());
                    }
                }
                if let Some(resolve) = &self.global_resolver {
                    for gid in &used {
                        if let Some(addr) = resolve(*gid) {
                            self.pending_shared_globals.insert(*gid, addr);
                        }
                    }
                }
            } else {
                for callee in crate::dce::reachable_from_roots(&ctx, vec![id]) {
                    if callee == id {
                        continue;
                    }
                    let tier_body = self.body_source.as_ref().and_then(|body| body(callee));
                    if let Some(f) = tier_body {
                        crate::opt_audit::note_llvm_body(callee, &f);
                        functions.insert(callee, (*f).clone());
                    } else if let Some(f) = ctx.functions.get(&callee) {
                        functions.insert(callee, f.clone());
                    }
                }
            }
            // Type and effect tables are shared by whatever came along;
            // carrying the module's wholesale is cheaper than tracing
            // which of them each callee touches. A module compiled with
            // its callee closure takes every global too.
            if !own_module {
                globals = ctx.globals.clone();
            }
            types = ctx.types.clone();
            effects = ctx.effects.clone();
            handlers = ctx.handlers.clone();
        }

        if crate::osr::osr_trace_enabled() {
            eprintln!(
                "[osr] promote {:?}: context={} closure={}",
                id,
                self.module_context.is_some(),
                functions.len()
            );
        }
        let temp_module = HirModule {
            id: HirId::new(),
            name: function.name,
            functions,
            globals,
            types,
            imports: Vec::new(),
            exports: Vec::new(),
            initializers: Vec::new(),
            version: 0,
            dependencies: HashSet::new(),
            effects,
            handlers,
            automatic_release: false,
            exact_struct_types: Default::default(),
            object_struct_types: Default::default(),
        };
        self.compile_module(&temp_module)?;
        Ok(())
    }

    /// Get a function pointer for a HirId, if it was emitted and
    /// dlsym'd successfully.
    pub fn get_function_pointer(&self, func_id: HirId) -> Option<*const u8> {
        self.function_pointers
            .get(&func_id)
            .map(|&addr| addr as *const u8)
    }

    /// Get optimisation level.
    pub fn optimization_level(&self) -> OptimizationLevel {
        self.opt_level
    }
}

/// The module functions `function` calls or takes the address of, once
/// each.
fn direct_callees(function: &HirFunction) -> Vec<HirId> {
    use crate::hir::{HirCallable, HirInstruction};
    let mut seen = std::collections::HashSet::new();
    let mut out = Vec::new();
    for block in function.blocks.values() {
        for inst in &block.instructions {
            let target = match inst {
                HirInstruction::Call {
                    callee: HirCallable::Function(id) | HirCallable::FuncRef(id),
                    ..
                } => Some(*id),
                HirInstruction::CreateClosure { function, .. } => Some(*function),
                _ => None,
            };
            if let Some(id) = target {
                if seen.insert(id) {
                    out.push(id);
                }
            }
        }
    }
    out
}

/// 64-bit FNV-1a — fast, allocation-free, good enough for cache keys
/// where we just need collision resistance, not cryptographic strength.
fn fnv1a_64(input: &[u8]) -> u64 {
    fnv1a_64_update(0xcbf29ce484222325, input)
}

fn fnv1a_64_update(mut h: u64, input: &[u8]) -> u64 {
    for &b in input {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

/// Function signature type for JIT-compiled functions.
pub type JitFunctionPointer = unsafe extern "C" fn() -> ();

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_llvm_jit_backend_creation() {
        let context = Context::create();
        let mut backend = LLVMJitBackend::new(&context).unwrap();
        backend.register_symbol("cold_symbol", std::ptr::null());
        backend.set_entry_names(std::collections::HashSet::from(["main".into()]));
        assert!(backend.target_machine.get().is_none());
    }

    #[test]
    fn test_llvm_jit_backend_opt_levels() {
        let context = Context::create();
        for opt_level in &[
            OptimizationLevel::None,
            OptimizationLevel::Less,
            OptimizationLevel::Default,
            OptimizationLevel::Aggressive,
        ] {
            let backend = LLVMJitBackend::with_opt_level(&context, *opt_level);
            assert!(backend.is_ok());
            assert_eq!(backend.unwrap().optimization_level(), *opt_level);
        }
    }

    #[test]
    fn test_mangle_function_name_clean_pass_through() {
        assert_eq!(LLVMJitBackend::mangle_function_name("foo"), "foo");
        assert_eq!(LLVMJitBackend::mangle_function_name("a_b_c"), "a_b_c");
        // `$` is preserved (used by handler-op names).
        assert_eq!(
            LLVMJitBackend::mangle_function_name("Console$info"),
            "Console$info"
        );
    }

    #[test]
    fn test_mangle_function_name_parens_and_specials() {
        // The MCJIT-era format produced "func_HirId(42)" — parens are
        // linker-hostile.
        let mangled = LLVMJitBackend::mangle_function_name("func_HirId(42)");
        assert!(mangled.contains("_LP_"));
        assert!(mangled.contains("_RP_"));
        assert!(!mangled.contains('('));
        assert!(!mangled.contains(')'));
    }

    /// End-to-end AOT-via-object pipeline test: build a tiny HIR
    /// module containing `def add(a, b) { return a + b }`, run it
    /// through the full lower→opt→object→link→dlopen pipeline, then
    /// call the resulting function pointer and assert correctness.
    ///
    /// This is the single canonical proof that the AOT tier works
    /// when LLVM lowering doesn't trip on the existing prelude opaque-
    /// type issues that affect the bench kernels. Soft-falls if the
    /// host has no system linker (CI containers).
    #[test]
    fn test_aot_end_to_end_add() {
        use crate::hir::{
            BinaryOp, HirBlock, HirFunction, HirFunctionSignature, HirInstruction, HirParam,
            HirTerminator, HirType, HirValue, HirValueKind, ParamAttributes,
        };
        use std::collections::HashSet;
        use zyntax_typed_ast::InternedString;

        // Skip if there's no linker available — CI cells without a
        // toolchain still need to pass.
        if crate::llvm_link::find_linker().is_err() {
            eprintln!("test_aot_end_to_end_add: no linker available, skipping");
            return;
        }

        // Build `def add(a: i64, b: i64): i64 { return a + b }`.
        let p0_id = HirId::new();
        let p1_id = HirId::new();
        let sig = HirFunctionSignature {
            params: vec![
                HirParam {
                    id: p0_id,
                    name: InternedString::new_global("a"),
                    ty: HirType::I64,
                    attributes: ParamAttributes::default(),
                    ownership: Default::default(),
                },
                HirParam {
                    id: p1_id,
                    name: InternedString::new_global("b"),
                    ty: HirType::I64,
                    attributes: ParamAttributes::default(),
                    ownership: Default::default(),
                },
            ],
            returns: vec![HirType::I64],
            type_params: vec![],
            const_params: vec![],
            lifetime_params: vec![],
            is_variadic: false,
            is_async: false,
            is_fiber: false,
            effects: vec![],
            is_pure: false,
        };
        let mut func = HirFunction::new(InternedString::new_global("aot_add"), sig);
        func.values.insert(
            p0_id,
            HirValue {
                id: p0_id,
                ty: HirType::I64,
                kind: HirValueKind::Parameter(0),
                span: None,
            },
        );
        func.values.insert(
            p1_id,
            HirValue {
                id: p1_id,
                ty: HirType::I64,
                kind: HirValueKind::Parameter(1),
                span: None,
            },
        );
        let sum_id = HirId::new();
        func.values.insert(
            sum_id,
            HirValue {
                id: sum_id,
                ty: HirType::I64,
                kind: HirValueKind::Instruction,
                span: None,
            },
        );
        let entry_id = func.entry_block;
        let entry: &mut HirBlock = func.blocks.get_mut(&entry_id).unwrap();
        entry.instructions.push(HirInstruction::Binary {
            result: sum_id,
            op: BinaryOp::Add,
            ty: HirType::I64,
            left: p0_id,
            right: p1_id,
        });
        entry.terminator = HirTerminator::Return {
            values: vec![sum_id],
        };

        let mut module = HirModule::new(InternedString::new_global("aot_test"));
        let func_id = func.id;
        module.functions.insert(func_id, func);

        // Drive the AOT pipeline.
        let context = Context::create();
        let mut backend = LLVMJitBackend::new(&context).expect("backend init");
        assert!(backend.target_machine.get().is_none());
        backend
            .compile_module(&module)
            .expect("AOT compile_module should succeed for trivial add");
        assert!(backend.target_machine.get().is_some());

        let ptr = backend
            .get_function_pointer(func_id)
            .expect("dlsym should produce a function pointer");
        let f: unsafe extern "C" fn(i64, i64) -> i64 = unsafe { std::mem::transmute(ptr) };
        let result = unsafe { f(7, 35) };
        assert_eq!(result, 42, "AOT-linked add(7, 35) should return 42");
    }

    /// The module of a refused engine is gone, and is freed once.
    #[test]
    fn a_refused_engine_is_an_error() {
        crate::llvm_targets::run_static_initializers();
        let context = Context::create();
        let backend = LLVMBackend::new(&context, "refused");
        backend
            .module()
            .set_triple(&inkwell::targets::TargetTriple::create("no-such-target"));
        assert!(LLVMJitBackend::engine_for(backend, OptimizationLevel::None).is_err());
    }
}
