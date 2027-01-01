//! WebAssembly made while a program runs.
//!
//! A module compiled here shares this module's memory and calls its Rust
//! functions straight from the function table, so nothing between the two
//! is written in JavaScript. A call into one passes the address of its
//! words; see `zyntax_compiler::wasm_backend::WasmProgram::hosted` for what
//! each side promises.

use crate::with_active;
use js_sys::{Function, Object, Reflect, Uint8Array, WebAssembly};
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::sync::Mutex;
use wasm_bindgen::prelude::*;
use zyntax_compiler::hir::{HirConstant, HirId, HirModule};
use zyntax_compiler::hir_interp::{InterpError, Memory, WasmTier};
use zyntax_compiler::wasm_backend::{WasmHost, WasmProgram};

/// Bytes of stack compiled code has for what it takes the address of. The
/// engine keeps the rest of a frame on its own stack.
const STACK_SIZE: usize = 1 << 20;

#[wasm_bindgen]
extern "C" {
    #[wasm_bindgen(js_namespace = console, js_name = warn)]
    fn console_warn(message: &str);
}

/// What every module imports from `host`.
struct Host {
    services: Object,
    stack_pointer: WebAssembly::Global,
    stack_top: u32,
}

#[derive(Default)]
struct Entries {
    last: u32,
    by_handle: HashMap<u32, Function>,
}

thread_local! {
    static HOST: Option<Host> = Host::new()
        .map_err(|e| console_warn(&format!("no WebAssembly tier: {}", message_of(&e))))
        .ok();

    static ENTRIES: RefCell<Entries> = RefCell::default();

    /// How many calls into compiled code are on the stack.
    static DEPTH: Cell<u32> = const { Cell::new(0) };

    /// The error behind the trap a host service has asked its caller for.
    static FAILURE: Cell<Option<InterpError>> = const { Cell::new(None) };
}

impl Host {
    fn new() -> Result<Self, JsValue> {
        // Kept for the life of the page: the modules of every run use it.
        let stack: &'static mut [u128] = vec![0u128; STACK_SIZE / 16].leak();
        let bottom = stack.as_mut_ptr() as usize as u32;
        let stack_top = bottom + STACK_SIZE as u32;
        let stack_pointer = global(stack_top, true)?;

        let services = Object::new();
        set(&services, "memory", &wasm_bindgen::memory())?;
        set(&services, "stack_pointer", &stack_pointer)?;
        set(&services, "stack_limit", &global(bottom, false)?)?;
        for (name, address) in [
            ("malloc", malloc as *const u8),
            ("free", free as *const u8),
            ("realloc", realloc as *const u8),
            ("call", call as *const u8),
            ("math_sin", math_sin as *const u8),
            ("math_cos", math_cos as *const u8),
            ("math_log", math_log as *const u8),
            ("math_exp", math_exp as *const u8),
            ("math_pow", math_pow as *const u8),
            ("math_fmod", math_fmod as *const u8),
        ] {
            set(&services, name, &function_at(address)?)?;
        }
        Ok(Self {
            services,
            stack_pointer,
            stack_top,
        })
    }
}

fn set(object: &Object, name: &str, value: &impl AsRef<JsValue>) -> Result<(), JsValue> {
    Reflect::set(object, &JsValue::from_str(name), value.as_ref()).map(|_| ())
}

/// An `i32` global.
fn global(value: u32, mutable: bool) -> Result<WebAssembly::Global, JsValue> {
    let descriptor = Object::new();
    set(&descriptor, "value", &JsValue::from_str("i32"))?;
    set(&descriptor, "mutable", &JsValue::from_bool(mutable))?;
    WebAssembly::Global::new(&descriptor, &JsValue::from_f64(value as f64))
}

/// The function whose address in this module is `address`, which on wasm is
/// its index in the function table. An importer gets it with its own types,
/// and the engine refuses to link a mismatch.
fn function_at(address: *const u8) -> Result<Function, JsValue> {
    let table: WebAssembly::Table = wasm_bindgen::function_table().unchecked_into();
    table.get(address as usize as u32)
}

fn message_of(error: &JsValue) -> String {
    match error.dyn_ref::<js_sys::Error>() {
        Some(error) => String::from(error.message()),
        None => format!("{error:?}"),
    }
}

// ----- the services -----

extern "C" fn malloc(size: u32) -> u32 {
    let block = with_active(|rt| rt.memory_mut().alloc_zeroed(size as usize));
    block.unwrap_or(core::ptr::null_mut()) as usize as u32
}

extern "C" fn free(block: u32) {
    with_active(|rt| rt.memory_mut().free(block as usize as *mut u8));
}

extern "C" fn realloc(block: u32, size: u32) -> u32 {
    let block = block as usize as *mut u8;
    let block = with_active(|rt| rt.memory_mut().realloc(block, size as usize));
    block.unwrap_or(core::ptr::null_mut()) as usize as u32
}

/// Call the function with the id `function` on the `count` words at
/// `words`, leaving its result in the first. Not zero when it failed.
extern "C" fn call(function: u32, words: *mut u64, count: u32) -> u32 {
    // SAFETY: the caller made room for them on its stack.
    let given = unsafe { core::slice::from_raw_parts(words, count as usize) }.to_vec();
    let called = with_active(|rt| rt.call_words(HirId::from_raw(function), &given, words.cast()));
    let error = match called {
        Some(Ok(true)) => return 0,
        Some(Ok(false)) => InterpError::Host(format!(
            "a call of function {function} with {count} words, which it does not take"
        )),
        Some(Err(error)) => error,
        None => InterpError::Host("a call with no program running".to_string()),
    };
    FAILURE.with(|f| f.set(Some(error)));
    1
}

extern "C" fn math_sin(x: f64) -> f64 {
    x.sin()
}

extern "C" fn math_cos(x: f64) -> f64 {
    x.cos()
}

extern "C" fn math_log(x: f64) -> f64 {
    x.ln()
}

extern "C" fn math_exp(x: f64) -> f64 {
    x.exp()
}

extern "C" fn math_pow(x: f64, y: f64) -> f64 {
    x.powf(y)
}

extern "C" fn math_fmod(x: f64, y: f64) -> f64 {
    x % y
}

// ----- the tier -----

/// The compiled functions of one runtime.
pub struct Jit {
    /// The runtime symbols that take and return `i64`, by address.
    symbols: HashMap<String, usize>,
    /// This runtime's entries in [`ENTRIES`], which go with it: they name
    /// constants in its memory.
    handles: Mutex<Vec<u32>>,
}

impl Jit {
    pub fn new(symbols: HashMap<String, usize>) -> Self {
        Self {
            symbols,
            handles: Mutex::default(),
        }
    }

    /// Instantiate `program` and return its entry.
    fn instantiate(&self, program: &WasmProgram) -> Result<Function, JsValue> {
        let symbols = Object::new();
        for import in program.imports.iter().filter(|i| i.module == "extern") {
            let Some(address) = self.symbols.get(&import.name) else {
                return Err(JsValue::from_str(&format!("no symbol {}", import.name)));
            };
            set(&symbols, &import.name, &function_at(*address as *const u8)?)?;
        }
        let imports = Object::new();
        HOST.with(|host| match host {
            Some(host) => set(&imports, "host", &host.services),
            None => Err(JsValue::from_str("no host services")),
        })?;
        set(&imports, "extern", &symbols)?;
        let bytes = Uint8Array::from(program.module.bytes.as_slice());
        let module = WebAssembly::Module::new(&bytes)?;
        let instance = WebAssembly::Instance::new(&module, &imports)?;
        let entry = Reflect::get(&instance.exports(), &JsValue::from_str("entry"))?;
        entry.dyn_into::<Function>()
    }
}

impl Drop for Jit {
    fn drop(&mut self) {
        let handles = self.handles.get_mut().map(std::mem::take);
        // The thread ends with its entries when they are gone already.
        let _ = ENTRIES.try_with(|entries| {
            let mut entries = entries.borrow_mut();
            for handle in handles.unwrap_or_default() {
                entries.by_handle.remove(&handle);
            }
        });
    }
}

impl WasmTier for Jit {
    fn compile(&self, module: &HirModule, function: HirId, memory: &mut Memory) -> Option<u32> {
        if HOST.with(|host| host.is_none()) {
            return None;
        }
        let mut constants = Constants {
            module,
            memory,
            symbols: &self.symbols,
        };
        // A refusal is a function to interpret.
        let program = WasmProgram::hosted(module, function, &mut constants).ok()?;
        let entry = match self.instantiate(&program) {
            Ok(entry) => entry,
            Err(e) => {
                console_warn(&format!(
                    "a compiled module was not accepted, and its function is interpreted: {}",
                    message_of(&e)
                ));
                return None;
            }
        };
        let handle = ENTRIES.with(|entries| {
            let mut entries = entries.borrow_mut();
            entries.last += 1;
            let handle = entries.last;
            entries.by_handle.insert(handle, entry);
            handle
        });
        self.handles.lock().ok()?.push(handle);
        Some(handle)
    }

    fn call(&self, handle: u32, words: &mut [u64]) -> Result<(), InterpError> {
        let entry = ENTRIES.with(|entries| entries.borrow().by_handle.get(&handle).cloned());
        let Some(entry) = entry else {
            return Err(InterpError::Host(format!("no compiled function {handle}")));
        };
        let words = JsValue::from_f64(words.as_mut_ptr() as usize as f64);
        let outer = DEPTH.with(|depth| depth.replace(depth.get() + 1));
        let result = entry.call1(&JsValue::UNDEFINED, &words);
        DEPTH.with(|depth| depth.set(outer));
        let Err(trap) = result else { return Ok(()) };
        if outer == 0 {
            // A trap leaves the frames it ended on the stack.
            HOST.with(|host| {
                if let Some(host) = host {
                    let top = JsValue::from_f64(host.stack_top as f64);
                    host.stack_pointer.set_value(&top);
                }
            });
        }
        if let Some(error) = FAILURE.with(|f| f.take()) {
            return Err(error);
        }
        if let Some(message) = zyntax_compiler::string_intrinsics::take_failure() {
            return Err(InterpError::Stopped(message));
        }
        let message = message_of(&trap);
        // Each engine words it differently.
        Err(if message.contains("by zero") {
            InterpError::DivisionByZero
        } else {
            InterpError::Host(message)
        })
    }
}

/// The constants of a module, placed in the interpreter's memory.
struct Constants<'a> {
    module: &'a HirModule,
    memory: &'a mut Memory,
    symbols: &'a HashMap<String, usize>,
}

impl WasmHost for Constants<'_> {
    fn global(&mut self, id: HirId) -> Option<u32> {
        let global = self.module.globals.get(&id)?;
        // The interpreter places a dispatch table without its entries.
        if let Some(HirConstant::VTable(_)) = &global.initializer {
            return None;
        }
        let address = self.memory.global_address(global).ok()?;
        Some(address as usize as u32)
    }

    fn string(&mut self, bytes: &[u8]) -> Option<u32> {
        Some(self.memory.string_constant(bytes) as usize as u32)
    }

    fn symbol(&mut self, name: &str) -> bool {
        self.symbols.contains_key(name)
    }
}
