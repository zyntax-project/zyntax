//! WebAssembly output: a program as one `.wasm` module.

use std::path::PathBuf;
use zyntax_compiler::hir::HirModule;

/// Compile `module` from its entry point into a module that brings its own
/// memory, exports the entry point, and imports the runtime symbols the
/// program names under `env`.
#[cfg(feature = "wasm-backend")]
pub fn compile_wasm(
    module: HirModule,
    output: Option<PathBuf>,
    entry_candidates: &[String],
    verbose: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    use colored::Colorize;
    use zyntax_compiler::wasm_backend::{WasmProgram, signature_code};

    let entry = entry_candidates
        .iter()
        .find_map(|name| {
            module
                .functions
                .values()
                .find(|f| !f.is_external && f.name.resolve_global().as_ref() == Some(name))
        })
        .ok_or_else(|| format!("No entry point found. Tried: {entry_candidates:?}"))?;

    let program = WasmProgram::standalone(&module, &[entry.id])
        .map_err(|e| format!("Compilation failed: {e}"))?;
    let output_path = output.unwrap_or_else(|| PathBuf::from("a.wasm"));
    std::fs::write(&output_path, &program.module.bytes)
        .map_err(|e| format!("Failed to write {}: {e}", output_path.display()))?;

    println!(
        "{} Successfully compiled to {}",
        "success:".green().bold(),
        output_path.display()
    );
    if verbose {
        for export in &program.exports {
            let signature = signature_code(&export.params, export.result);
            println!("{} exports {} {signature}", "info:".blue(), export.name);
        }
        for import in &program.imports {
            let signature = signature_code(&import.params, import.result);
            println!(
                "{} imports {}.{} {signature}",
                "info:".blue(),
                import.module,
                import.name
            );
        }
    }
    Ok(())
}

/// Compile to WebAssembly (stub when the feature is not enabled).
#[cfg(not(feature = "wasm-backend"))]
pub fn compile_wasm(
    _module: HirModule,
    _output: Option<PathBuf>,
    _entry_candidates: &[String],
    _verbose: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    Err("WebAssembly backend not enabled. Rebuild with --features wasm-backend".into())
}
