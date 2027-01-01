//! The target and pass pipeline an LLVM module is optimised with, shared
//! by the in-process tier and by objects written ahead of time.

use crate::{CompilerError, CompilerResult};
use inkwell::{
    OptimizationLevel,
    attributes::AttributeLoc,
    context::Context,
    module::Module,
    passes::PassBuilderOptions,
    targets::{CodeModel, RelocMode, Target, TargetMachine},
};

/// The processor code is generated for, as LLVM names it, and the
/// features it is given beyond that processor's own.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TargetCpu {
    name: String,
    features: String,
}

impl TargetCpu {
    /// The processor this process runs on, with everything it supports.
    pub fn host() -> Self {
        crate::llvm_targets::run_static_initializers();
        Self {
            name: TargetMachine::get_host_cpu_name()
                .to_str()
                .unwrap_or("generic")
                .to_string(),
            features: TargetMachine::get_host_cpu_features()
                .to_str()
                .unwrap_or("")
                .to_string(),
        }
    }

    /// What every processor of the architecture has: code for it runs on
    /// another machine.
    pub fn baseline() -> Self {
        Self::named("generic")
    }

    /// The processor LLVM calls `name`.
    pub fn named(name: &str) -> Self {
        Self {
            name: name.to_string(),
            features: String::new(),
        }
    }

    /// The processor a command line asks for: `native` is this one,
    /// `baseline` any of the architecture, and another name LLVM's own.
    pub fn parse(name: &str) -> Self {
        match name {
            "native" => Self::host(),
            "baseline" => Self::baseline(),
            _ => Self::named(name),
        }
    }

    pub fn name(&self) -> &str {
        &self.name
    }
}

/// `ZYNTAX_LLVM_ARGS` holds LLVM command-line options (space
/// separated, as `opt` takes them), parsed once per process before
/// the first compile; safe to run with when the options are.
pub(crate) fn parse_llvm_args() {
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

/// A target machine of the host's architecture tuned to `cpu`. PIC reloc
/// mode is what a shared object and a position-independent executable
/// need; the default code model serves both x86_64 and aarch64.
pub fn target_machine(
    cpu: &TargetCpu,
    opt_level: OptimizationLevel,
) -> CompilerResult<TargetMachine> {
    crate::llvm_targets::initialize_host();
    parse_llvm_args();
    let target_triple = TargetMachine::get_default_triple();
    let target = Target::from_triple(&target_triple).map_err(|e| {
        CompilerError::Backend(format!("Failed to resolve target from triple: {}", e))
    })?;
    target
        .create_target_machine(
            &target_triple,
            &cpu.name,
            &cpu.features,
            opt_level,
            RelocMode::PIC,
            CodeModel::Default,
        )
        .ok_or_else(|| {
            CompilerError::Backend(format!(
                "Failed to create a target machine for {}",
                cpu.name
            ))
        })
}

/// Make `module` one for `machine`: its triple, its data layout, and the
/// processor on every function it defines.
///
/// A `TargetMachine` handed an explicit CPU applies it to the whole
/// module, but MCJIT constructs its own and would otherwise generate
/// for a generic CPU. Per-function attributes reach the same codegen
/// decisions, so the two install paths tune identically.
pub fn set_target(
    context: &Context,
    module: &Module<'_>,
    machine: &TargetMachine,
    cpu: &TargetCpu,
) {
    module.set_triple(&machine.get_triple());
    module.set_data_layout(&machine.get_target_data().get_data_layout());

    let cpu_attr = context.create_string_attribute("target-cpu", &cpu.name);
    let feat_attr = context.create_string_attribute("target-features", &cpu.features);
    let mut func = module.get_first_function();
    while let Some(f) = func {
        // Declarations carry no body to generate, and attributing them
        // would say something about code that is not compiled here.
        if f.count_basic_blocks() > 0 {
            f.add_attribute(AttributeLoc::Function, cpu_attr);
            f.add_attribute(AttributeLoc::Function, feat_attr);
        }
        func = f.get_next_function();
    }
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

/// Build `PassBuilderOptions` for LLVM optimisation passes.
///
/// Loop vectorisation (LV) and SLP vectorisation stay on for numerical
/// kernels.
///
/// `set_loop_unrolling(true)` is deliberately NOT set: under
/// `default<O3>`, forcing it overrides LLVM's own size/trip-count
/// heuristic, and a loop with a very large trip count and an inlinable
/// callee is unrolled in full, which does not end. Without this
/// override, `default<O3>` still runs the standard unroller with its
/// built-in trip-count cap.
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

/// Run the optimiser over a verified `module` and verify what it made.
/// At [`OptimizationLevel::None`] the module is left as it is.
pub fn optimize(
    module: &Module<'_>,
    machine: &TargetMachine,
    opt_level: OptimizationLevel,
) -> CompilerResult<()> {
    if opt_level == OptimizationLevel::None {
        return Ok(());
    }
    module
        .run_passes(pass_pipeline(opt_level), machine, create_pass_options())
        .map_err(|e| CompilerError::Backend(format!("LLVM optimisation passes failed: {}", e)))?;
    // x86 codegen's cmov converter only handles integer selects.
    // Price floating-point recurrences before instruction selection;
    // modules without them need no additional analyses.
    if cfg!(target_arch = "x86_64")
        && matches!(
            opt_level,
            OptimizationLevel::Default | OptimizationLevel::Aggressive
        )
        && module.get_functions().any(|f| {
            f.get_basic_blocks().iter().any(|b| {
                b.get_instructions().any(|i| {
                    i.get_opcode() == inkwell::values::InstructionOpcode::Select
                        && i.get_type().is_float_type()
                })
            })
        })
    {
        module
            .run_passes(
                "require<profile-summary>,function(select-optimize)",
                machine,
                create_pass_options(),
            )
            .map_err(|e| CompilerError::Backend(format!("LLVM select optimisation failed: {e}")))?;
    }
    module.verify().map_err(|msg| {
        CompilerError::Backend(format!(
            "LLVM module verification failed (post-opt): {}",
            msg.to_string()
        ))
    })
}
