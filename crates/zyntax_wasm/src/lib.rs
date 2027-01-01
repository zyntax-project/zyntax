//! wasm-bindgen entry shim for the Zyntax/ZynML interpreter.
//!
//! Modeled directly on `wren_lift/wasm/src/lib.rs`. Two things are
//! exported to JS / wasi hosts:
//!
//!   * `version()` — returns a build-identifying string, useful as a
//!     smoke test that the wasm module loaded at all.
//!   * `run(source: &str) -> RunResult` — parses the source as a
//!     ZynML module, lowers it to HIR, drives the BC interpreter,
//!     and returns the captured result plus an `ok` flag.
//!
//! No plugin loading from disk, no fs / sockets: this is the minimal
//! browser demo surface. Functions run as WebAssembly made while the
//! program runs ([`jit`]); the interpreter takes those with no such form.

#![cfg_attr(not(target_arch = "wasm32"), allow(unused))]

#[cfg(target_arch = "wasm32")]
mod jit;
pub mod worker_pool;

use wasm_bindgen::prelude::*;

use zyntax_compiler::hir::{HirId, HirModule};
use zyntax_compiler::hir_interp::{InterpError, value_to_f64, value_to_i64};
use zyntax_embed::host_futures;
use zyntax_embed::interp_runtime::InterpRuntime;
use zyntax_embed::{Grammar2, ZyntaxString, ZyntaxValue};

// ---------------------------------------------------------------------------
// ZynML grammar — included at build time so the wasm module is self-contained.
// ---------------------------------------------------------------------------
//
// The `zynml` crate also `include_str!`s these, but the wasm shim
// doesn't depend on `zynml` (which itself pulls in the full native
// runtime + CLI deps). Including the grammar files directly here
// keeps the wasm dep tree minimal: zyntax_embed (parse-only) + the
// SDK + wasm-bindgen, nothing else.
const ZYNML_GRAMMAR: &str = include_str!("../../zynml/ml.zyn");

// ---------------------------------------------------------------------------
// Public types
// ---------------------------------------------------------------------------

/// Result of a single `run` call. Exported to JS as a structural
/// object via wasm-bindgen's getter convention.
#[wasm_bindgen]
pub struct RunResult {
    output: String,
    ok: bool,
    error_kind: ErrorKind,
}

/// Classification of run outcomes, mirroring `wren_lift`'s shape so
/// host UIs can branch on the same categories.
#[wasm_bindgen]
#[derive(Clone, Copy, Debug)]
pub enum ErrorKind {
    /// `ok == true`. No error.
    None,
    /// Grammar / parse / lowering failed before the interpreter ran.
    CompileError,
    /// The interpreter started executing and then failed.
    RuntimeError,
}

#[wasm_bindgen]
impl RunResult {
    #[wasm_bindgen(getter)]
    pub fn output(&self) -> String {
        self.output.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn ok(&self) -> bool {
        self.ok
    }

    #[wasm_bindgen(getter, js_name = errorKind)]
    pub fn error_kind(&self) -> ErrorKind {
        self.error_kind
    }
}

// ---------------------------------------------------------------------------
// Init helpers
// ---------------------------------------------------------------------------

/// Install the panic hook so unhandled Rust panics surface as
/// `console.error` with a stack trace instead of an opaque
/// "unreachable executed" wasm trap. Called automatically by the
/// `#[wasm_bindgen(start)]` shim below; hosts that load the wasm
/// module by other means can call this themselves.
#[wasm_bindgen]
pub fn init_panic_hook() {
    #[cfg(target_arch = "wasm32")]
    {
        console_error_panic_hook::set_once();
    }
}

#[wasm_bindgen(start)]
fn on_load() {
    init_panic_hook();
}

/// Build identifier — useful as a smoke test that the module loaded
/// and exposes the expected exports.
#[wasm_bindgen]
pub fn version() -> String {
    format!("zyntax_wasm {} (wasm32 build)", env!("CARGO_PKG_VERSION"),)
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
extern "C" {
    /// JS-provided cooperative-async completion shim. Phase H+.
    /// When the scheduler hands a parked task its final result —
    /// either synchronously after `_zyntax_run_async` returns, or
    /// asynchronously when a host bridge's `_zyntax_resolve_future`
    /// drives the parked SM to Ready — we call this to notify the
    /// JS-side Promise resolver registry.
    ///
    /// ```js
    /// globalThis._zyntax_complete_task = (taskId, value, ok) => {
    ///   const r = taskResolvers.get(taskId);
    ///   if (!r) return;
    ///   taskResolvers.delete(taskId);
    ///   r.resolve({ output: String(value), ok, errorKind: 0 });
    /// };
    /// ```
    ///
    /// `ok` is 1 on normal completion and 0 for a task that failed on a
    /// page without `_zyntax_fail_task`.
    #[wasm_bindgen(js_namespace = globalThis, js_name = _zyntax_complete_task)]
    fn js_complete_task(task_id: i64, value: i64, ok: u32);

    /// `globalThis._zyntax_fail_task(taskId, message)`: a parked task ended
    /// with an error. Throws when the page installs no such function.
    #[wasm_bindgen(js_namespace = globalThis, js_name = _zyntax_fail_task, catch)]
    fn js_try_fail_task(task_id: i64, message: &str) -> Result<(), JsValue>;
}

/// Tell the page that a task failed, with its message where the page takes
/// one, else as a completion that is not ok.
#[cfg(target_arch = "wasm32")]
fn js_fail_task(task_id: i64, message: &str) {
    if js_try_fail_task(task_id, message).is_err() {
        js_complete_task(task_id, 0, 0);
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn js_complete_task(_task_id: i64, _value: i64, _ok: u32) {}

#[cfg(not(target_arch = "wasm32"))]
fn js_fail_task(_task_id: i64, _message: &str) {}

use std::cell::{Cell, RefCell};
use std::collections::HashMap;

// ---------------------------------------------------------------------------
// The running program
// ---------------------------------------------------------------------------

thread_local! {
    /// The runtime whose program is running, null between runs. Compiled
    /// code calls back into it while the call that led to that code is
    /// still on the stack.
    static ACTIVE_RUNTIME: Cell<*mut InterpRuntime> = const { Cell::new(core::ptr::null_mut()) };
}

/// Run `work` on `runtime`, as the one compiled code calls back into.
///
/// # Safety
///
/// `runtime` lives until `work` returns. Whatever else holds it is a caller
/// waiting for `work`.
unsafe fn enter<T>(runtime: *mut InterpRuntime, work: impl FnOnce(&mut InterpRuntime) -> T) -> T {
    let outer = ACTIVE_RUNTIME.with(|r| r.replace(runtime));
    let result = work(unsafe { &mut *runtime });
    ACTIVE_RUNTIME.with(|r| r.set(outer));
    result
}

/// Run `work` on the runtime whose program is running.
fn with_active<T>(work: impl FnOnce(&mut InterpRuntime) -> T) -> Option<T> {
    let runtime = ACTIVE_RUNTIME.with(|r| r.get());
    if runtime.is_null() {
        return None;
    }
    // SAFETY: `enter` set it, and its caller waits for this one.
    Some(work(unsafe { &mut *runtime }))
}

// -- Cooperative-async exports (Phase G) ------------------------
//
// Thin wasm-bindgen wrappers around `zyntax_embed::host_futures`.
// JS-side host bridges (`_wlift_set_timeout`-style shims in
// `web/zynml.mjs`) call these when their Promise settles to
// advance the parked state machine by one poll.
//
// `_zyntax_resolve_future(handle, value)` writes `value` into the
// parked SM's result slot, advances its state, and polls once.
// Returns an i32 outcome code: 0 = re-parked (SM yielded again),
// 1 = ready (SM reached terminal Return), 2 = unknown handle,
// 3 = the poll failed.
//
// `_zyntax_reject_future(handle, msg)` is the failure path —
// currently resolves with -1 as a sentinel; richer error
// propagation (typed Result return) is the follow-up.

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
pub fn _zyntax_resolve_future(handle: i64, value: i64) -> i32 {
    zyntax_embed::host_futures::resolve_future(handle, value).as_i32()
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
pub fn _zyntax_reject_future(handle: i64, msg: &str) -> i32 {
    zyntax_embed::host_futures::reject_future(handle, msg).as_i32()
}

#[cfg(not(target_arch = "wasm32"))]
#[allow(dead_code)]
pub fn _zyntax_resolve_future(handle: i64, value: i64) -> i32 {
    zyntax_embed::host_futures::resolve_future(handle, value).as_i32()
}

#[cfg(not(target_arch = "wasm32"))]
#[allow(dead_code)]
pub fn _zyntax_reject_future(handle: i64, msg: &str) -> i32 {
    zyntax_embed::host_futures::reject_future(handle, msg).as_i32()
}

/// Runtime symbols whose parameters are not all integers. The interpreter
/// calls a symbol as one that takes and returns `i64`, which wasm checks at
/// the call, so these are called here in their own types.
#[cfg(target_arch = "wasm32")]
const TYPED_SYMBOLS: [&str; 2] = ["__zyntax_register_future", "$IO$println_f64"];

#[cfg(target_arch = "wasm32")]
fn call_typed_symbol(
    name: &str,
    args: Vec<ZyntaxValue>,
) -> Result<Option<ZyntaxValue>, InterpError> {
    if !TYPED_SYMBOLS.contains(&name) {
        return Ok(None);
    }
    let word = |i: usize| args.get(i).and_then(value_to_i64);
    let wrong = || InterpError::Host(format!("{name} called with {args:?}"));
    match name {
        "__zyntax_register_future" => {
            let mut words = [0i64; 6];
            for (i, slot) in words.iter_mut().enumerate() {
                *slot = word(i).ok_or_else(wrong)?;
            }
            let handle = zyntax_embed::__zyntax_register_future(
                words[0] as usize as *const u8,
                words[1] as usize as *mut u8,
                words[2],
                words[3],
                words[4],
                words[5],
            );
            Ok(Some(ZyntaxValue::Int(handle)))
        }
        _ => {
            let value = args.first().and_then(value_to_f64).ok_or_else(wrong)?;
            js_console_log(&format!("{value}"));
            Ok(Some(ZyntaxValue::Int(0)))
        }
    }
}

// ---------------------------------------------------------------------------
// Static plugin registration
// ---------------------------------------------------------------------------
//
// Plugins are statically linked into the wasm module as path deps
// (see Cargo.toml — Phase C wires `zrtl::StaticPlugin` and
// `InterpRuntime::register_static_plugin`). For now no plugins are
// pinned here; once we add `zrtl_io` etc. as wasm deps, this is the
// seam:
//
//     fn register_static_plugins(rt: &mut InterpRuntime) {
//         rt.register_static_plugin(zrtl_io::static_plugin());
//         rt.register_static_plugin(zrtl_string::static_plugin());
//         // ...
//     }
fn register_static_plugins(rt: &mut InterpRuntime) {
    // Intentionally empty for the initial demo: a pure-arithmetic
    // `def main(): i64 { ... }` exercises the parse → lower →
    // interpret pipeline without needing any ZRTL symbols.

    // Doubles its argument: a symbol `test/node_smoke.mjs` calls from
    // compiled code.
    rt.register_symbol("__zw_test_double", __zw_test_double as *const u8, 1);

    // Phase I.3 — cooperative-async runtime symbols for wasm32.
    //
    // On native, `register_effect_runtime_symbols` wires these into
    // a `ZyntaxRuntime`. The wasm path doesn't go through that
    // (different runtime shape), so we register the same set here
    // manually for the BC interpreter to find.
    //
    // `__zyntax_register_future` is target-uniform — same C ABI
    // function on native and wasm32. Always points at the
    // zyntax_embed implementation.
    rt.register_symbol(
        "__zyntax_register_future",
        zyntax_embed::__zyntax_register_future as *const u8,
        6,
    );
    // What a finished poll returns for its value, and the value back.
    rt.register_symbol(
        "krio_async_ready",
        zyntax_embed::krio_async_ready as *const u8,
        1,
    );
    rt.register_symbol(
        "krio_async_value",
        zyntax_embed::krio_async_value as *const u8,
        1,
    );
    // `__zyntax_async_set_timeout` is target-divergent. The
    // zyntax_embed wasm32 impl is a no-op stub (it can't call into
    // JS without the wasm-bindgen dep, which we keep in this crate
    // only). Substitute a wasm-bindgen-backed wrapper that routes
    // to `globalThis._zyntax_call_host_async_set_timeout`, which
    // `web/zynml.mjs::installCompleteTaskHook` (and worker.js)
    // wire to `setTimeout(ms, resolve_future(handle, 0))`.
    #[cfg(target_arch = "wasm32")]
    {
        rt.register_symbol(
            "__zyntax_async_set_timeout",
            __zw_async_set_timeout_via_js as *const u8,
            2,
        );
    }
    // Native: the zyntax_embed impl spawns a worker thread; usable
    // as-is.
    #[cfg(not(target_arch = "wasm32"))]
    {
        rt.register_symbol(
            "__zyntax_async_set_timeout",
            zyntax_embed::__zyntax_async_set_timeout as *const u8,
            2,
        );
    }

    // Browser `$IO$*` shims: route ZynML's `println` / `print` to JS
    // so the output shows up in DevTools (and in any custom UI sink
    // a host page wires up). The default JS side calls `console.log`.
    //
    // Wired manually rather than pulling zrtl_io as a wasm dep
    // because zrtl_io's `println!` would write to a wasm-stdout the
    // browser doesn't surface.
    #[cfg(target_arch = "wasm32")]
    {
        rt.register_symbol("$IO$print", __zw_io_print as *const u8, 1);
        rt.register_symbol("$IO$println", __zw_io_println as *const u8, 1);
        rt.register_symbol("$IO$eprintln", __zw_io_eprintln as *const u8, 1);
        rt.register_symbol("$IO$print_i64", __zw_io_print_i64 as *const u8, 1);
        rt.register_symbol("$IO$println_i64", __zw_io_println_i64 as *const u8, 1);
        rt.register_symbol("$IO$println_bool", __zw_io_println_bool as *const u8, 1);
    }
}

/// Doubles its argument.
extern "C" fn __zw_test_double(x: i64) -> i64 {
    x.wrapping_mul(2)
}

/// Wire user-level `println` / `print` / `eprintln` etc. aliases to the
/// matching `$IO$*` extern symbols registered in `register_static_plugins`.
/// Mirrors the `sleep → __zyntax_async_set_timeout` pattern just above —
/// `LoweringConfig.builtins` is what the SSA Call lowering consults to
/// turn an unresolved `Variable("println")` callee into a
/// `HirCallable::Symbol("$IO$println")`.
fn install_io_builtin_aliases(config: &mut zyntax_compiler::CompilationConfig) {
    for (alias, target) in [
        ("print", "$IO$print"),
        ("println", "$IO$println"),
        ("eprintln", "$IO$eprintln"),
        ("print_i64", "$IO$print_i64"),
        ("println_i64", "$IO$println_i64"),
        ("println_f64", "$IO$println_f64"),
        ("println_bool", "$IO$println_bool"),
    ] {
        config
            .builtins
            .insert(alias.to_string(), target.to_string());
    }
}

// ─── Browser `println` bridge ──────────────────────────────────────────
//
// `register_static_plugins` registers a small set of `$IO$*` symbols
// (the names ZynML's compiler maps `println(...)` calls to on the
// extern path) against wasm32-only wrappers that route the output
// through wasm-bindgen to `globalThis._zyntax_console_log(line)`. The
// host page is free to override that JS function — the default
// implementation in `web/zynml.mjs` calls `console.log`.
//
// Why not use `zrtl_io` directly? The zrtl_io plugin's `io_println`
// calls Rust's `println!`, which on wasm32 writes to a stdout that
// the browser never surfaces. The wrappers below preserve the same
// ABI (i.e. `extern "C" fn(StringConstPtr)`) but redirect the bytes
// to JS, so user code keeps using plain `println("hello")` and the
// output shows up in DevTools.

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
extern "C" {
    /// JS-side line sink. `zynml.mjs` installs a default that
    /// console.logs each line; host pages can override to capture
    /// output into a DOM element or a JS test harness.
    #[wasm_bindgen(js_namespace = globalThis, js_name = _zyntax_console_log)]
    fn js_console_log(line: &str);

    /// `print` variant (no trailing newline). The default
    /// implementation in `zynml.mjs` accumulates partial lines and
    /// flushes on `\n` so console.log boundaries match user intent.
    #[wasm_bindgen(js_namespace = globalThis, js_name = _zyntax_console_log_partial)]
    fn js_console_log_partial(chunk: &str);
}

/// Read a ZRTL `StringConstPtr` into a
/// borrowed &str. Returns "" on null / malformed UTF-8 so the caller
/// always has a valid view.
///
/// Accepts the pointer as a raw `i64` because the BC interpreter's
/// `call_extern_symbol` transmutes every registered fn to
/// `extern "C" fn(i64, …) -> i64` — on wasm32 a `fn(*const i32)`
/// surfaces in the function table with an `i32` arg, which mismatches
/// the transmute and traps with "function signature mismatch". The
/// uniform-i64 wrappers below match the table signature exactly and
/// cast back to the pointer inside.
///
/// # Safety
///
/// Caller guarantees the low bits of `ptr` (when cast to a pointer)
/// either are null or point at a ZRTL string.
#[cfg(target_arch = "wasm32")]
unsafe fn zrtl_str_borrow_i64<'a>(ptr: i64) -> &'a str {
    zrtl::string_as_str(ptr as usize as *const i32).unwrap_or("")
}

#[cfg(target_arch = "wasm32")]
extern "C" fn __zw_io_print(s_ptr: i64) -> i64 {
    js_console_log_partial(unsafe { zrtl_str_borrow_i64(s_ptr) });
    0
}

#[cfg(target_arch = "wasm32")]
extern "C" fn __zw_io_println(s_ptr: i64) -> i64 {
    js_console_log(unsafe { zrtl_str_borrow_i64(s_ptr) });
    0
}

#[cfg(target_arch = "wasm32")]
extern "C" fn __zw_io_println_i64(v: i64) -> i64 {
    js_console_log(&format!("{v}"));
    0
}

#[cfg(target_arch = "wasm32")]
extern "C" fn __zw_io_print_i64(v: i64) -> i64 {
    js_console_log_partial(&format!("{v}"));
    0
}

#[cfg(target_arch = "wasm32")]
extern "C" fn __zw_io_println_bool(v: i64) -> i64 {
    js_console_log(if v != 0 { "true" } else { "false" });
    0
}

#[cfg(target_arch = "wasm32")]
extern "C" fn __zw_io_eprintln(s_ptr: i64) -> i64 {
    // Same channel — JS host can split eprintln into console.error
    // by inspecting the registered symbol if it cares; demo path
    // just goes through console.log for simplicity.
    js_console_log(unsafe { zrtl_str_borrow_i64(s_ptr) });
    0
}

// ----- Cooperative-async host-bridge JS hooks (Phase I.3) ------
//
// Called through the symbol table (see `register_static_plugins`).

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
extern "C" {
    /// JS-provided cooperative-async setTimeout shim:
    ///
    /// ```js
    /// globalThis._zyntax_call_host_async_set_timeout = (handle, ms) => {
    ///   setTimeout(
    ///     () => bindings._zyntax_resolve_future(handle, 0n),
    ///     Number(ms),
    ///   );
    /// };
    /// ```
    #[wasm_bindgen(
        js_namespace = globalThis,
        js_name = _zyntax_call_host_async_set_timeout
    )]
    fn js_host_async_set_timeout(handle: i64, ms: i64);
}

#[cfg(target_arch = "wasm32")]
extern "C" fn __zw_async_set_timeout_via_js(handle: i64, ms: i64) -> i64 {
    js_host_async_set_timeout(handle, ms);
    0
}

// ---------------------------------------------------------------------------
// run() — the demo entry point
// ---------------------------------------------------------------------------

/// Compile + interpret a ZynML source string.
///
/// Returns a `RunResult` whose `output` field carries the
/// stringified return value of `main()` (or the error message on
/// failure). `ok` is `true` iff `main()` returned normally.
///
/// The host page is expected to call this once per run — each
/// invocation builds a fresh `InterpRuntime` so state doesn't bleed
/// between scripts.
#[wasm_bindgen]
pub fn run(source: &str) -> RunResult {
    run_impl(source)
}

// ---------------------------------------------------------------------------
// Cooperative-async top-level scheduler (Phase H)
// ---------------------------------------------------------------------------
//
// `_zyntax_run_async(source, task_id)` is the Promise-routed entry
// point. For sync programs it behaves like `run` but additionally
// calls back into JS via `js_complete_task(task_id, value, ok)`
// before returning, so the JS-side `taskResolvers` map can resolve
// the Promise. For programs that eventually park on a host bridge
// (Phase I+), the wasm side returns the initial "parked" RunResult
// while the InterpRuntime stays alive in `RUNTIME_HOLDER`; later
// `resolve_future` calls drive the SM to Ready and host_futures'
// installed callback fires `js_complete_task` at that point.
//
// Phase H ships the synchronous half — no parking yet — so the
// Promise plumbing is testable end-to-end without waiting on
// Phase I's krio_adapter sentinel work.
//
// `RUNTIME_HOLDER` is keyed by task, so several tasks can be parked at once.

thread_local! {
    /// The runtime of each task that has started and not ended, with its
    /// state machines' memory. Boxed: compiled code and `ACTIVE_RUNTIME`
    /// hold the address.
    static RUNTIME_HOLDER: RefCell<HashMap<i64, Box<InterpRuntime>>> =
        RefCell::new(HashMap::new());

    static TASK_BRIDGE_INSTALLED: Cell<bool> = const { Cell::new(false) };
}

/// Drop the runtime of a task that ended. The caller tells JS afterwards,
/// which can start another run at once.
fn end_task(task_id: i64) {
    let runtime = RUNTIME_HOLDER.with(|h| h.borrow_mut().remove(&task_id));
    drop(runtime);
}

/// Connect `host_futures`, which resumes parked tasks, to the runtimes here
/// and to the page's promises.
fn install_task_bridge() {
    if TASK_BRIDGE_INSTALLED.with(|c| c.replace(true)) {
        return;
    }
    host_futures::set_complete_task_callback(Box::new(|task_id, value| {
        end_task(task_id);
        js_complete_task(task_id, value, 1);
    }));
    host_futures::set_fail_task_callback(Box::new(|task_id, why| {
        end_task(task_id);
        js_fail_task(task_id, &format!("runtime error: {why}"));
    }));
    #[cfg(target_arch = "wasm32")]
    host_futures::set_poll_dispatcher(Box::new(|function, machine| {
        poll(function, machine).map_err(|e| e.to_string())
    }));
}

/// The task whose program holds `function`, and its runtime. Ids are never
/// used twice, so at most one does.
fn task_holding(function: HirId) -> Option<(i64, *mut InterpRuntime)> {
    RUNTIME_HOLDER.with(|h| {
        h.borrow_mut().iter_mut().find_map(|(task_id, runtime)| {
            let module = runtime.module()?;
            module
                .functions
                .contains_key(&function)
                .then_some((*task_id, &mut **runtime as *mut InterpRuntime))
        })
    })
}

/// Poll the state machine at `machine` once with the poll function at
/// `function`; zero while it is pending.
fn poll(function: i64, machine: *mut u8) -> Result<i64, InterpError> {
    let id = HirId::from_raw(function as u32);
    let (task_id, runtime) = task_holding(id)
        .ok_or_else(|| InterpError::UnknownFunction(format!("the address {function}")))?;
    let outer = host_futures::current_task_id();
    // A future the poll parks belongs to this task.
    host_futures::set_current_task_id(task_id);
    // SAFETY: the holder keeps the runtime until the task ends, which its
    // poll cannot do.
    let result = unsafe {
        enter(runtime, |rt| {
            rt.call_function_id(id, vec![ZyntaxValue::Pointer(machine)])
        })
    };
    host_futures::set_current_task_id(outer);
    Ok(value_to_i64(&result?).unwrap_or(0))
}

/// Run `source`, delivering the result through `js_complete_task` as well as
/// the returned `RunResult`. A result that is not `ok` is one that failed
/// before the task could park, and then nothing else is delivered. An `ok`
/// one with an empty `output` is a task that parked: its value or error
/// comes later through `js_complete_task` or `js_fail_task`.
#[wasm_bindgen]
pub fn _zyntax_run_async(source: &str, task_id: i64) -> RunResult {
    install_task_bridge();
    run_async_impl(source, task_id)
}

/// A native build has no page to park for, so this is [`run`].
#[cfg(not(target_arch = "wasm32"))]
fn run_async_impl(source: &str, task_id: i64) -> RunResult {
    let result = run_impl(source);
    if result.ok {
        let value = result.output.parse::<i64>().unwrap_or(0);
        js_complete_task(task_id, value, 1);
    }
    result
}

#[cfg(target_arch = "wasm32")]
fn run_async_impl(source: &str, task_id: i64) -> RunResult {
    let Program {
        module,
        main_is_async,
    } = match compile(source, "<run_async>", true) {
        Ok(program) => program,
        Err(result) => return result,
    };
    let runtime = Box::new(start(module));
    let address = RUNTIME_HOLDER.with(|h| {
        let mut h = h.borrow_mut();
        h.insert(task_id, runtime);
        let held = h.get_mut(&task_id).expect("just inserted");
        &mut **held as *mut InterpRuntime
    });

    let outer = host_futures::current_task_id();
    host_futures::set_current_task_id(task_id);
    // SAFETY: the holder keeps the runtime until `end_task` below.
    let result = unsafe { enter(address, |rt| rt.call_function("main", vec![])) };
    host_futures::set_current_task_id(outer);
    let (output, value) = match (result, main_is_async) {
        (Ok(value), false) => {
            let output = format_value(&value);
            let value = output.parse::<i64>().unwrap_or(0);
            (output, value)
        }
        (Ok(promise), true) => match first_poll(&promise).map(zyntax_embed::polled) {
            // Parked: the runtime stays until the task ends.
            Ok(None) => return ran(String::new()),
            Ok(Some(value)) => (value.to_string(), value),
            Err(e) => {
                end_task(task_id);
                return runtime_err(format!("runtime error: {e}"));
            }
        },
        (Err(e), _) => {
            end_task(task_id);
            return runtime_err(format!("runtime error: {e}"));
        }
    };
    end_task(task_id);
    js_complete_task(task_id, value, 1);
    ran(output)
}

/// Start the task behind `promise`, which an async function returned: the
/// address of its state machine, then at offset 8 its poll function.
#[cfg(target_arch = "wasm32")]
fn first_poll(promise: &ZyntaxValue) -> Result<i64, InterpError> {
    let address = match value_to_i64(promise) {
        Some(address) if address != 0 => address as usize as *const u8,
        _ => {
            return Err(InterpError::TypeMismatch {
                expected: "a promise".to_string(),
                got: format!("{promise:?}"),
            });
        }
    };
    // SAFETY: the entry of an async function returns a promise it has just
    // made, and the runtime that holds it is alive.
    let (machine, function) = unsafe {
        (
            (address as *const *mut u8).read_unaligned(),
            (address.add(8) as *const i64).read_unaligned(),
        )
    };
    poll(function, machine)
}

/// A program ready to run.
struct Program {
    module: HirModule,
    /// `main` returns a promise to poll.
    main_is_async: bool,
}

/// Parse and lower `source`. `cooperative` has `await` park the task for the
/// page to resume, rather than poll until it is ready.
fn compile(source: &str, name: &str, cooperative: bool) -> Result<Program, RunResult> {
    let grammar = Grammar2::from_source(ZYNML_GRAMMAR)
        .map_err(|e| compile_err(format!("ZynML grammar failed to load: {e}")))?;
    let mut program = grammar
        .parse_with_filename(source, name)
        .map_err(|e| compile_err(format!("parse error: {e}")))?;
    let type_registry = std::sync::Arc::new(program.type_registry.clone());
    let mut config = zyntax_compiler::CompilationConfig::default();
    // Its passes are for the native backends; `run_interp_safe_opts` below
    // is what the interpreter and the WebAssembly tier take.
    config.opt_level = 0;
    config.use_krio_async = cooperative;
    for (alias, symbol) in [
        ("__zw_test_double", "__zw_test_double"),
        ("sleep", "__zyntax_async_set_timeout"),
        ("__zyntax_async_set_timeout", "__zyntax_async_set_timeout"),
    ] {
        config
            .builtins
            .insert(alias.to_string(), symbol.to_string());
    }
    install_io_builtin_aliases(&mut config);
    let mut module = zyntax_compiler::compile_to_hir(&mut program, type_registry, config)
        .map_err(|e| compile_err(format!("HIR lowering failed: {e}")))?;

    // Asked before the async lowering, which replaces an async function by
    // one that returns a promise and is not marked async.
    let main_is_async = module
        .functions
        .values()
        .any(|f| f.name.as_str() == Some("main") && f.signature.is_async);
    zyntax_embed::krio_lowering::apply_krio_async_lowering(&mut module)
        .map_err(|e| compile_err(format!("krio-async lowering failed: {e}")))?;
    zyntax_embed::krio_lowering::apply_krio_effect_lowering(&mut module)
        .map_err(|e| compile_err(format!("krio-effect lowering failed: {e}")))?;
    // After the lowerings above, so that it sees the code that runs.
    zyntax_compiler::run_interp_safe_opts(&mut module);
    Ok(Program {
        module,
        main_is_async,
    })
}

/// A runtime with `module` installed and its host symbols registered.
fn start(module: HirModule) -> InterpRuntime {
    let mut runtime = InterpRuntime::new();
    register_static_plugins(&mut runtime);
    #[cfg(target_arch = "wasm32")]
    {
        runtime.install_symbol_call_dispatcher(Box::new(call_typed_symbol));
        let symbols = runtime
            .symbol_table_snapshot()
            .into_iter()
            .filter(|(name, _, _)| !TYPED_SYMBOLS.contains(&name.as_str()))
            .map(|(name, address, _)| (name, address as usize))
            .collect();
        runtime.install_wasm_tier(std::sync::Arc::new(jit::Jit::new(symbols)));
    }
    runtime.compile_module(module);
    runtime
}

fn run_impl(source: &str) -> RunResult {
    let program = match compile(source, "<run>", false) {
        Ok(program) => program,
        Err(result) => return result,
    };
    let mut runtime = start(program.module);
    // SAFETY: the runtime is a local of this function.
    match unsafe { enter(&mut runtime, |rt| rt.call_function("main", vec![])) } {
        Ok(value) => ran(format_value(&value)),
        Err(e) => runtime_err(format!("runtime error: {e}")),
    }
}

fn ran(output: String) -> RunResult {
    RunResult {
        output,
        ok: true,
        error_kind: ErrorKind::None,
    }
}

fn compile_err(msg: impl Into<String>) -> RunResult {
    RunResult {
        output: msg.into(),
        ok: false,
        error_kind: ErrorKind::CompileError,
    }
}

fn runtime_err(msg: impl Into<String>) -> RunResult {
    RunResult {
        output: msg.into(),
        ok: false,
        error_kind: ErrorKind::RuntimeError,
    }
}

/// Render a `ZyntaxValue` for the `output` field. The browser demo
/// only inspects primitive returns from `main()`; richer types
/// (structs, arrays) just get their `{:?}` form until a proper
/// `Display` adapter is wired through.
fn format_value(v: &ZyntaxValue) -> String {
    match v {
        ZyntaxValue::Int(n) => n.to_string(),
        ZyntaxValue::UInt(n) => n.to_string(),
        ZyntaxValue::Float(n) => n.to_string(),
        ZyntaxValue::Bool(b) => b.to_string(),
        ZyntaxValue::String(s) => s.as_str().to_string(),
        ZyntaxValue::Null => "null".to_string(),
        _ => format!("{:?}", v),
    }
}

// Marker so `ZyntaxString` is visible to rust-analyzer in unused-
// import diagnostics on non-wasm builds.
#[allow(dead_code)]
fn _zs_marker(_s: ZyntaxString) {}
