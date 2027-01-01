//! Programs compiled in one process and run in another.

use super::*;
use crate::program_image::{ImageCode, Library, Parts, ProgramImage};
use crate::snapshot::{portable_code_allowed, portable_code_declined};
use zyntax_compiler::{bytecode, const_boxes, dce, drop_insert, module_init};
use zyntax_typed_ast::TypedProgram;

/// What the boxed-constant initializer of a stored program is named
/// after: no library module can have this name.
const PROGRAM: &str = "$program";

/// The ways a runtime may ask for a program's loops, with OSR probes for
/// a tier above to take them over or without: an image carries the code
/// of each this build can choose.
const PROBES: &[bool] = if cfg!(feature = "llvm-backend") {
    &[false, true]
} else {
    &[false]
};

fn refused(why: impl std::fmt::Display) -> RuntimeError {
    RuntimeError::Execution(format!("the program cannot be built: {why}"))
}

impl TieredRuntime {
    /// Compile `program` for another process to run: what
    /// [`Self::load_program_image`] reads there, in a runtime set up as
    /// this one is. The program is entered through `entry`, and
    /// `resources` are stored with it for the frontend to read back, and
    /// `code` says which of its functions come as machine code.
    /// Nothing runs and this runtime is left as it was.
    pub fn program_image(
        &self,
        program: TypedProgram,
        entry: &str,
        resources: &[(&str, &[u8])],
        code: ImageCode,
    ) -> RuntimeResult<Vec<u8>> {
        let builtins = self.builtin_aliases.clone();
        self.image_of(program, builtins, entry, resources, code)
    }

    /// [`Self::program_image`] of a source file, in the language its
    /// extension names.
    pub fn program_image_of_file<P: AsRef<Path>>(
        &self,
        path: P,
        entry: &str,
        resources: &[(&str, &[u8])],
        code: ImageCode,
    ) -> RuntimeResult<Vec<u8>> {
        let path = path.as_ref();
        let (language, source) = self.read_module_file(path)?;
        let grammar = &self.grammars[&language];
        let program = grammar
            .parse_with_signatures(&source, &path.to_string_lossy(), &self.plugin_signatures)
            .map_err(|e| RuntimeError::Execution(e.to_string()))?;
        let builtins = grammar
            .builtins()
            .functions
            .iter()
            .map(|(name, symbol)| (name.clone(), symbol.clone()))
            .collect();
        self.image_of(program, builtins, entry, resources, code)
    }

    fn image_of(
        &self,
        mut program: TypedProgram,
        builtins: indexmap::IndexMap<String, String>,
        entry: &str,
        resources: &[(&str, &[u8])],
        code: ImageCode,
    ) -> RuntimeResult<Vec<u8>> {
        if zyntax_compiler::host_heap::is_installed() {
            return Err(refused(
                "its values live in the host's heap, whose type words belong to this process",
            ));
        }
        if !portable_code_allowed() {
            return Err(refused(
                "a ZYNTAX_ variable in the environment changes how code compiles; unset it",
            ));
        }
        // The events a program declares are for a host that loads it.
        capture_runtime_events_from_program(&mut program, &mut Vec::new(), None);
        let (mut module, _, deferred) = self.lower_typed_program(program, builtins)?;
        module.automatic_release = self.automatic_release;
        let whole_bodies = !module.effects.is_empty()
            || !module.handlers.is_empty()
            || module
                .functions
                .values()
                .any(|f| f.signature.is_async || f.signature.is_fiber);
        for (id, source) in deferred {
            let body = source
                .function(id)
                .ok_or_else(|| refused("a library function's body does not decode"))?;
            module.functions.insert(id, body);
        }
        apply_krio_async_lowering(&mut module)?;
        apply_krio_effect_lowering(&mut module)?;
        apply_krio_fiber_lowering(&mut module);

        if !module
            .functions
            .values()
            .any(|f| !f.is_external && f.name.as_str() == Some(entry))
        {
            return Err(RuntimeError::FunctionNotFound(entry.to_string()));
        }
        // Nothing else enters it, whatever a host of its language could.
        let mut names = vec![entry.to_string()];
        names.extend(module_init::entries(&module)?.into_iter().map(|(_, n)| n));
        names.extend(const_boxes::library_init_functions(&module));
        keep_reached(&mut module, &names);

        self.optimize_program(&mut module);

        names.extend(const_boxes::library_init_functions(&module));
        keep_reached(&mut module, &names);
        zyntax_compiler::extern_signatures::declare_from_calls(&mut module, &|name| {
            self.backend.has_symbol_signature(name)
        });

        let encoded = |e: bytecode::BytecodeError| refused(e);
        let hir = bytecode::serialize_module_split(&module).map_err(encoded)?;
        // The module as the process that runs it reads it, at the same ids.
        let source =
            bytecode::deserialize_module_lazy_at(hir.clone(), 0, false).map_err(encoded)?;
        let code = PROBES
            .iter()
            .map(|probes| self.backend.compile_portable(&source, *probes))
            .collect::<Result<Vec<_>, _>>()?
            .into_iter()
            .flatten()
            .map(|mut compiled| {
                if code == ImageCode::Libraries {
                    compiled
                        .functions
                        .retain(|f| self.is_library_function(HirId::from_raw(f.id)));
                }
                compiled.encode().map_err(refused)
            })
            .collect::<RuntimeResult<Vec<_>>>()?;
        Parts {
            entry,
            libraries: self.decoded_libraries(),
            whole_bodies,
            hir,
            code,
            resources,
        }
        .encode()
        .map_err(refused)
    }

    /// Take every function still as lowered through the passes its first
    /// compile would give it, and leave the module as one whose bodies
    /// are final.
    fn optimize_program(&self, module: &mut HirModule) {
        if let Some(name) = self.error_flag_global {
            for global in module.globals.values_mut().filter(|g| g.name == name) {
                global.error_flag = true;
            }
        }
        zyntax_compiler::boxes::set_interning(true);
        const_boxes::run_library(module, PROGRAM);
        // It runs once, and stores what it allocates.
        let init = const_boxes::library_init_function(PROGRAM);
        for f in module.functions.values_mut() {
            if f.name.as_str() == Some(init.as_str()) {
                f.attributes.optimized = true;
            }
        }
        // Read before the box readers become loads, which hides what a
        // result aliases.
        let facts = drop_insert::facts_of(module);
        if self.run_interp_opts {
            zyntax_compiler::run_program_opts(module);
        }
        // For a release analysis that does not see the bodies, as none
        // does in the process that runs the program.
        drop_insert::record_facts(module, &facts);
        zyntax_compiler::mark_optimized(module);
        for f in module.functions.values_mut() {
            f.attributes.deferred = false;
        }
    }

    /// The installed snapshots, each once.
    fn snapshots(&self) -> Vec<&Arc<crate::Snapshot>> {
        let mut read: Vec<&Arc<crate::Snapshot>> = Vec::new();
        for snapshot in self.snapshot_modules.values() {
            if !read.iter().any(|seen| Arc::ptr_eq(seen, snapshot)) {
                read.push(snapshot);
            }
        }
        read
    }

    /// Whether `id` is a function of a library module lowered against.
    fn is_library_function(&self, id: HirId) -> bool {
        self.snapshots().iter().any(|s| s.has_function(id))
    }

    /// Where the library modules lowered against so far have their ids.
    fn decoded_libraries(&self) -> Vec<Library> {
        let mut libraries: Vec<Library> = self
            .snapshots()
            .into_iter()
            .flat_map(|snapshot| {
                snapshot
                    .id_bases()
                    .into_iter()
                    .map(|(module, id_base)| Library {
                        language: snapshot.language().to_string(),
                        module: module.to_string(),
                        id_base,
                    })
            })
            .collect();
        libraries.sort_by(|a, b| (&a.language, &a.module).cmp(&(&b.language, &b.module)));
        libraries
    }

    /// Make the program [`Self::program_image`] compiled the one this
    /// runtime runs, to be called through [`ProgramImage::entry`]. The
    /// runtime has loaded nothing yet, and has the languages, plugins and
    /// settings the one that built the image had. Its functions run from
    /// the machine code in the image, or are compiled from its HIR when
    /// the environment asks for that.
    pub fn load_program_image(&mut self, image: &ProgramImage) -> RuntimeResult<()> {
        let unreadable =
            |e: crate::program_image::ProgramImageError| RuntimeError::Execution(e.to_string());
        if !self.installed.is_empty() {
            return Err(RuntimeError::Execution(
                "a compiled program loads into a runtime that runs nothing yet".into(),
            ));
        }
        // A program that compiles more of itself links the library
        // functions the image holds, by the ids they have in it.
        for library in image.libraries() {
            let key = (library.language.clone(), library.module.clone());
            let snapshot = self.snapshot_modules.get(&key).ok_or_else(|| {
                RuntimeError::Execution(format!(
                    "the program was built with module '{}' of '{}', which is not installed",
                    library.module, library.language
                ))
            })?;
            snapshot
                .set_id_base(&library.module, library.id_base)
                .map_err(|e| RuntimeError::Execution(e.to_string()))?;
        }
        let declined = portable_code_declined();
        if let Some(why) = declined
            && std::env::var_os("ZYNTAX_TRACE_PORTABLE").is_some()
        {
            eprintln!("[portable] program: no machine code: {why}");
        }
        let source = Arc::new(image.module(declined.is_some()).map_err(unreadable)?);
        let mut module = source.shell().clone();
        module.automatic_release = self.automatic_release;
        if image.whole_bodies() {
            module.functions.extend(source.functions());
        }
        // The build kept only what the program reaches, so all of it is
        // entered: a walk over shells would miss what only a body names.
        let mut names = Vec::new();
        let mut bodies: IdHashMap<HirId, Arc<bytecode::LazyModule>> = IdHashMap::default();
        for (id, f) in module.functions.iter().filter(|(_, f)| !f.is_external) {
            names.extend(f.name.resolve_global());
            bodies.insert(*id, Arc::clone(&source));
        }
        self.compile_module_entered(module, Some(names), bodies, false)
    }
}

/// Drop the functions `names` do not reach.
fn keep_reached(module: &mut HirModule, names: &[String]) {
    let names: Vec<&str> = names.iter().map(String::as_str).collect();
    let keep = dce::reachable_function_ids(module, &names);
    module.functions.retain(|id, _| keep.contains(id));
}
