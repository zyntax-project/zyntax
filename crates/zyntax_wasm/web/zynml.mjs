// Thin JS shim over the wasm-pack output.
//
// Lets host pages / tests import a clean ESM API instead of poking at
// `pkg-web/zyntax_wasm.js`'s wasm-bindgen surface directly:
//
//     import { initZynml, run, version, ErrorKind } from "./zynml.mjs";
//     await initZynml();                        // browser only
//     const r = run("def main(): i64 { return 7 }");
//     console.log(r.output, r.ok, r.errorKind);
//
// Two consumers:
//   * Browser pages — point `--target web` output at this. The
//     wasm-bindgen `default` export must be called once with the
//     wasm URL or a fetch promise before `run()` is callable.
//   * Node.js — `--target nodejs` output is auto-initialised, so
//     `initZynml()` returns immediately.
//
// Keeping the shim small means the user-visible API stays stable
// across wasm-bindgen versions; if `pkg-*` regenerates with new
// internals we only have to update the import path here.

/**
 * Initialise the wasm module. Call once at startup.
 *
 * @param {Object} [opts]
 * @param {URL|RequestInfo} [opts.module]
 *        URL of the `.wasm` file. Browser-only; ignored under Node.
 *        When omitted, wasm-bindgen's default resolution (same dir
 *        as the JS glue) is used.
 * @returns {Promise<void>}
 */
export async function initZynml(opts = {}) {
    // Console sink defaults: the wasm-bindgen externs that
    // route println bind to globalThis at instantiate time.
    installConsoleHook();

    // Lazy load so the shim works under both targets without
    // up-front conditional imports.
    if (typeof process !== "undefined" && process.versions && process.versions.node) {
        // Node: the wasm-pack output auto-initialises on require.
        await import("../pkg-node/zyntax_wasm.js");
    } else {
        const mod = await import("../pkg-web/zyntax_wasm.js");
        await mod.default(opts.module);
        zynmlBindings = mod;
    }
}

// In Node mode the bindings come from the require()d module; in
// browser mode we capture them inside `initZynml`. Either way,
// `run()` and `version()` route through this binding.
let zynmlBindings = null;

async function bindings() {
    if (zynmlBindings) return zynmlBindings;
    if (typeof process !== "undefined" && process.versions && process.versions.node) {
        // Node-target wasm-pack output auto-instantiates on import.
        installConsoleHook();
        zynmlBindings = await import("../pkg-node/zyntax_wasm.js");
        return zynmlBindings;
    }
    throw new Error("zynml: call initZynml() before run()/version() in browser");
}

/**
 * Parse a ZynML source string and execute its `main()` function.
 * Returns a `RunResult` object exposing `output`, `ok`, `errorKind`.
 *
 * @param {string} source - ZynML source code
 */
export async function run(source) {
    const b = await bindings();
    return b.run(source);
}

// ---------------------------------------------------------------------------
// Cooperative-async resolver registry (Phase H)
// ---------------------------------------------------------------------------
//
// `call_async` returns a Promise that resolves when the runtime
// hands back a result through `_zyntax_complete_task(taskId,
// value, ok)`. For sync programs the callback fires inline during
// `_zyntax_run_async`'s call; for programs that park on host
// bridges (Phase I+) it fires later when the SM eventually
// reaches Ready.
//
// `taskResolvers` lives on `globalThis` so the wasm-imported
// `_zyntax_complete_task` (which wasm-bindgen resolves through
// `js_namespace = globalThis`) can find it regardless of module
// scope. Worker mode installs its own copy in the worker's
// `globalThis`.

const taskResolvers = new Map();
let nextTaskId = 1;

// The host-bridge call goes through a JS hook because zyntax_embed
// (where the symbol table lives) doesn't depend on wasm-bindgen. The
// wasm-side wrapper
// (`__zw_async_set_timeout_via_js` in zyntax_wasm/src/lib.rs)
// invokes this hook through wasm-bindgen's globalThis lookup.
function installHostBridgeHooks() {
    if (globalThis._zyntax_call_host_async_set_timeout) return;
    globalThis._zyntax_call_host_async_set_timeout = (handle, ms) => {
        const ms_n = typeof ms === "bigint" ? Number(ms) : ms;
        setTimeout(() => {
            if (zynmlBindings) {
                zynmlBindings._zyntax_resolve_future(handle, 0n);
            }
        }, ms_n);
    };
}

/**
 * Default console sink wired into the wasm-side `$IO$println` /
 * `$IO$print` shims. Host pages can replace either of these globals
 * to capture output (e.g. for a custom DOM log panel, a test
 * harness, or anything else):
 *
 *     globalThis._zyntax_console_log = (line) => { ... };
 *     globalThis._zyntax_console_log_partial = (chunk) => { ... };
 *
 * `installConsoleHook` only installs defaults — it never overwrites
 * a host-provided implementation, so the override-from-host pattern
 * keeps working.
 */
function installConsoleHook() {
    if (!globalThis._zyntax_console_log) {
        globalThis._zyntax_console_log = (line) => console.log(line);
    }
    if (!globalThis._zyntax_console_log_partial) {
        // Accumulate partial chunks until a `\n` arrives; emit a
        // single console.log per logical line so DevTools shows the
        // same line breaks the user's program intended.
        let buf = "";
        globalThis._zyntax_console_log_partial = (chunk) => {
            buf += chunk;
            let nl;
            while ((nl = buf.indexOf("\n")) !== -1) {
                globalThis._zyntax_console_log(buf.slice(0, nl));
                buf = buf.slice(nl + 1);
            }
        };
    }
}

function installCompleteTaskHook() {
    installHostBridgeHooks();
    if (!globalThis._zyntax_fail_task) {
        globalThis._zyntax_fail_task = (taskId, message) => {
            const id = Number(taskId);
            const r = taskResolvers.get(id);
            if (!r) return;
            taskResolvers.delete(id);
            r.resolve({ output: message, ok: false, errorKind: ErrorKind.RuntimeError });
        };
    }
    if (globalThis._zyntax_complete_task) return;
    globalThis._zyntax_complete_task = (taskId, value, ok) => {
        // Bigint inputs from wasm-bindgen i64 marshalling.
        const id = typeof taskId === "bigint" ? Number(taskId) : taskId;
        const r = taskResolvers.get(id);
        if (!r) return;
        taskResolvers.delete(id);
        // For Phase H we marshal the value through `RunResult.output`
        // (the synchronous return value the wasm-side `run_impl`
        // already formatted). The bare `value` (an i64) is the
        // resume-slot bridge value used by Phase I+ parking; for
        // sync completions it's the parsed numeric form of the
        // same output and either field works.
        // Parked-path RunResult.output is intentionally "" (the
        // value isn't known synchronously) — treat empty-string the
        // same as null and fall back to the i64 we got handed.
        const done = ok === 1 || ok === 1n;
        r.resolve({
            output: r.output ? r.output : String(value),
            ok: done,
            errorKind: done ? ErrorKind.None : ErrorKind.RuntimeError,
        });
    };
}

/**
 * Promise-returning entry that routes through `_zyntax_run_async`.
 * For sync programs, the Promise resolves on the next microtask
 * after `_zyntax_complete_task` fires inline from wasm. For
 * programs that park on host bridges (sleep / fetch / WebSocket
 * — Phase I+), the Promise stays pending until the parked SM
 * reaches Ready and host_futures' completion callback drives
 * `_zyntax_complete_task` asynchronously.
 *
 * The shape is forward-compatible: today's call site continues to
 * work when Phase I lands actual yielding behavior without
 * changing this signature.
 */
export async function call_async(source) {
    const b = await bindings();
    installCompleteTaskHook();
    return new Promise((resolve, reject) => {
        const taskId = nextTaskId++;
        // Pre-register the resolver before kicking off the wasm
        // call. The wasm-side `_zyntax_run_async` may fire
        // `_zyntax_complete_task` synchronously, in which case
        // the resolver entry must already be in place.
        taskResolvers.set(taskId, { resolve, reject, output: null });
        let initial;
        try {
            initial = b._zyntax_run_async(source, BigInt(taskId));
        } catch (e) {
            taskResolvers.delete(taskId);
            reject(e);
            return;
        }
        // Compile / runtime errors don't fire complete_task. Stash
        // the RunResult's `output` so the synchronous-success path
        // below also has it available, then resolve directly with
        // the failure payload.
        if (!initial.ok) {
            taskResolvers.delete(taskId);
            resolve({
                output: initial.output,
                ok: false,
                errorKind: initial.errorKind,
            });
            return;
        }
        // Synchronous-success path: wasm already fired
        // _zyntax_complete_task, which removed the resolver entry
        // and resolved the Promise. If the entry's still around,
        // wasm didn't fire complete_task — that means the task
        // parked (Phase I+). Either way nothing else to do here.
        const stillPending = taskResolvers.get(taskId);
        if (stillPending) {
            // Phase I+: task is parked. `initial.output` is "" on
            // the parked path (the user value isn't known until the
            // SM resumes and complete_task fires) — only attach it
            // when non-empty so we don't shadow the eventual
            // `String(value)` fallback inside complete_task.
            if (initial.output) {
                stillPending.output = initial.output;
            }
        }
    });
}

/**
 * Build identifier of the loaded wasm module.
 */
export async function version() {
    const b = await bindings();
    return b.version();
}

/** Mirror of the Rust-side `ErrorKind` enum. */
export const ErrorKind = Object.freeze({
    None: 0,
    CompileError: 1,
    RuntimeError: 2,
});

// ---------------------------------------------------------------------------
// Worker-mode entry (mirrors wren_lift's `createWlift`)
// ---------------------------------------------------------------------------
//
// The default ESM API above (`initZynml` + `run` + `call_async`) runs
// the interpreter inline on whatever thread imported the module — the
// UI thread in a browser, or the Node main thread under `node`. That
// works but blocks the page on long-running programs.
//
// `createZyntax({ mode: "worker" })` (browser only) spawns a Web
// Worker hosting `worker.js`, which loads its own copy of the wasm
// module and runs the interpreter off the UI thread. The returned
// handle has the same `.run(source)` / `.call_async(source)` /
// `.version()` surface, but each call is async-by-construction and
// the UI thread stays responsive regardless of how long the program
// takes to finish.
//
// `mode: "main"` is the inline path — same as calling `initZynml` +
// `run` directly. Exists so embedders can pick at construction time
// and keep the call site identical across modes.

let __workerNextId = 1;

class WorkerZyntax {
    constructor({ workerUrl } = {}) {
        // `import.meta.url` resolves the worker beside this file so
        // the consumer doesn't have to thread URLs through itself.
        // Override with `workerUrl` for bundlers that rewrite paths.
        const url = workerUrl ?? new URL("./worker.js", import.meta.url);
        this.worker = new Worker(url, { type: "module" });
        this.pending = new Map();
        this.ready = new Promise((resolve) => {
            const onReady = (ev) => {
                if (ev.data?.cmd === "ready") {
                    this.worker.removeEventListener("message", onReady);
                    this.version_ = ev.data.version;
                    resolve(this);
                }
            };
            this.worker.addEventListener("message", onReady);
        });
        this.worker.addEventListener("message", (ev) => {
            const m = ev.data;
            if (!m || typeof m.cmd !== "string") return;
            if (m.cmd === "ready") return; // handled above
            const entry = this.pending.get(m.id);
            if (!entry) return;
            this.pending.delete(m.id);
            if (m.cmd === "error") {
                entry.reject(new Error(m.message));
                return;
            }
            entry.resolve(m);
        });
    }

    _send(cmd, payload) {
        const id = __workerNextId++;
        const p = new Promise((resolve, reject) => {
            this.pending.set(id, { resolve, reject });
        });
        this.worker.postMessage({ cmd, id, ...payload });
        return p;
    }

    /**
     * Run a ZynML source in the worker. Returns a Promise of a
     * `RunResult`-shaped object: `{ output, ok, errorKind }`.
     */
    async run(source) {
        const r = await this._send("run", { source });
        return { output: r.output, ok: r.ok, errorKind: r.errorKind };
    }

    /** Same surface as `run`; exists so worker-mode + main-mode have
     *  identical APIs. The worker is already async by construction. */
    async call_async(source) {
        return this.run(source);
    }

    /** Worker-side wasm build identifier. */
    async version() {
        if (this.version_) return this.version_;
        const r = await this._send("version", {});
        return r.version;
    }

    /** Mirror of `isolated()` above. Worker contexts inherit the
     *  page's isolation state, so this still answers the page-level
     *  question. */
    isolated() {
        return isolated();
    }

    /** Tear down the Worker. Pending operations reject with the
     *  given reason (or a default). After `terminate`, the handle
     *  is unusable. */
    terminate(reason = "terminated") {
        for (const { reject } of this.pending.values()) {
            reject(new Error(reason));
        }
        this.pending.clear();
        this.worker.terminate();
    }
}

class MainZyntax {
    constructor() {
        this.version_ = null;
    }

    async init(opts) {
        await initZynml(opts);
        this.version_ = (await bindings()).version();
        return this;
    }

    async run(source) {
        const b = await bindings();
        return b.run(source);
    }

    async call_async(source) {
        return call_async(source);
    }

    async version() {
        return this.version_ ?? (await bindings()).version();
    }

    isolated() {
        return isolated();
    }

    terminate() {
        // No-op for main mode — the wasm module stays loaded for
        // the lifetime of the page. Provided so embedders can call
        // `terminate()` without branching on mode.
    }
}

/**
 * Create a Zyntax handle backed by either a Web Worker (default) or
 * the calling thread. Mirrors `wren_lift`'s `createWlift({ mode })`.
 *
 * @param {Object} [opts]
 * @param {"worker"|"main"} [opts.mode="worker"]
 *        `"worker"` (browser only) spawns a Worker hosting
 *        `worker.js`. `"main"` runs inline on the calling thread.
 *        Node has no Workers in the browser sense, so `mode` is
 *        forced to `"main"` there.
 * @param {URL|string} [opts.workerUrl]
 *        Override the Worker script URL. Defaults to `./worker.js`
 *        resolved relative to this file.
 * @param {URL|RequestInfo} [opts.module]
 *        Passed through to `initZynml` in main mode; ignored in
 *        worker mode (the worker resolves its own wasm URL).
 * @returns {Promise<WorkerZyntax|MainZyntax>}
 */
export async function createZyntax(opts = {}) {
    const isNode =
        typeof process !== "undefined" &&
        process.versions &&
        process.versions.node;
    const mode = isNode ? "main" : opts.mode ?? "worker";
    if (mode === "worker") {
        const z = new WorkerZyntax({ workerUrl: opts.workerUrl });
        await z.ready;
        return z;
    }
    if (mode === "main") {
        return await new MainZyntax().init({ module: opts.module });
    }
    throw new Error(
        `createZyntax: unknown mode '${mode}', expected 'worker' or 'main'`,
    );
}

/**
 * Whether the host page is cross-origin isolated. Returns `false` in
 * Node, `globalThis.crossOriginIsolated` in browsers. Cross-origin
 * isolation is what lets a page use `SharedArrayBuffer`, `Atomics`,
 * and the threading-flavoured wasm features that a future Phase F
 * worker-pool runtime would need; it requires the page to ship
 * with both:
 *
 *     Cross-Origin-Opener-Policy:   same-origin
 *     Cross-Origin-Embedder-Policy: require-corp
 *
 * Without isolation, `run()` still works on a single thread — the
 * algebraic-effects runtime falls back to direct synchronous polling
 * — but features that need atomics will throw at the call site
 * instead of silently corrupting. See `docs/wasm-deployment.md` for
 * hosting recipes.
 */
export function isolated() {
    if (typeof globalThis === "undefined") return false;
    return globalThis.crossOriginIsolated === true;
}
