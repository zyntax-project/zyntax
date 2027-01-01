//! Pluggable backend for first-class fibers.
//!
//! `FiberCfg` is the contract every fiber backend implements. The
//! contract is C-ABI-shaped so the same vtable serves the BC interp's
//! typed FFI marshalling, Cranelift's direct calls, and LLVM's
//! external symbol resolution. The runtime symbol stubs in [`crate::zrtl`]
//! delegate every fiber op to the currently-installed backend; one
//! global install slot, set once at runtime construction.
//!
//! ## Available backends
//!
//! * **`krio_adapter::fiber::KrioFiberBackend`** — stackful, native,
//!   default. Wraps krio-fiber's per-fiber `mmap`-allocated stacks +
//!   per-arch context switch.
//! * *(future)* a wasm stack-switching backend once the proposal
//!   stabilises on wasmtime / browsers.
//! * *(future)* a stackless-emulation backend for wasm targets without
//!   stack switching — runs a whole-program transform at lower time
//!   rather than at fiber-creation time.
//!
//! Frontends never see the backend choice — the HIR's fiber ops lower
//! to `Call::Symbol("krio_fiber_*")` and the symbol resolution does the
//! rest.
//!
//! ## Install
//!
//! [`install_fiber_backend`] is set-once, backed by a `OnceLock`. The
//! first caller wins; every later call returns `false` and changes
//! nothing. There is no reset — parallel test harnesses share one
//! process-global slot, so a replaceable backend would let one test
//! swap the backend out from under another.

use crate::zrtl::FiberRepr;
use std::sync::OnceLock;

/// C-ABI-shaped contract for fiber primitives. Each method maps 1-1
/// with a `krio_fiber_*` symbol the HIR lowering pass emits.
///
/// Implementors must be `Send + Sync` — the backend itself is shared
/// across threads. Per-fiber state stays thread-local; the caller is
/// expected to resume each `FiberRepr` on the same thread that created
/// it (matches the constraint stackful fiber runtimes universally
/// have).
pub trait FiberCfg: Send + Sync {
    /// Construct a paused fiber from a closure handle and stack size
    /// hint. The closure handle's encoding is backend-defined; today
    /// it's an `extern "C" fn()` pointer (no captured environment).
    /// When the frontend gains closure-with-captures support, the
    /// handle becomes a richer struct pointer.
    ///
    /// Returns an opaque `*mut FiberRepr` handle the runtime threads
    /// through subsequent ops.
    ///
    /// # Safety
    /// `closure` must be a valid pointer the backend knows how to
    /// invoke. `stack_size` is a byte hint; backends may round up to
    /// page size.
    unsafe fn fiber_new(&self, closure: *mut u8, stack_size: i64) -> *mut FiberRepr;

    /// Drive the fiber until its next yield or completion. Returns a
    /// packed `FiberStep` encoding:
    /// * bits 0..2 — tag: 0 = Yielded, 1 = Done, 2 = Errored
    /// * bits 2..64 — payload (the yielded u64 value when tag = Yielded)
    ///
    /// # Safety
    /// `fiber` must be a handle returned by `fiber_new` (or a prior
    /// `fiber_resume*`) that hasn't been moved between threads.
    unsafe fn fiber_resume(&self, fiber: *mut FiberRepr) -> i64;

    /// Resume the fiber, delivering `value` as the result of its
    /// currently-blocked `FiberYield`. Same packed return shape as
    /// [`Self::fiber_resume`].
    unsafe fn fiber_resume_with(&self, fiber: *mut FiberRepr, value: i64) -> i64;

    /// Suspend the enclosing fiber. Only valid from inside a fiber
    /// body — the backend looks up the current fiber via a thread-
    /// local and yields it with `value`.
    fn fiber_yield(&self, value: i64);

    /// Read and clear the scalar delivered by the most recent
    /// [`Self::fiber_resume_with`] of the currently-running fiber.
    ///
    /// This is the receiving half of bidirectional yield. It is valid only
    /// from inside a resumed fiber body. Backends without bidirectional input
    /// support return zero until they implement this method.
    fn fiber_take_input(&self) -> i64 {
        0
    }

    /// [`Self::fiber_new`] with an environment the body reads back
    /// through [`Self::fiber_env`] once it runs: how a fiber body that
    /// takes no parameters is given its arguments and captures.
    ///
    /// # Safety
    /// As [`Self::fiber_new`]. `env` is kept as an address only.
    unsafe fn fiber_new_with_env(
        &self,
        closure: *mut u8,
        env: *mut u8,
        stack_size: i64,
    ) -> *mut FiberRepr {
        let _ = env;
        self.fiber_new(closure, stack_size)
    }

    /// The environment of the fiber running now, null when it was made
    /// without one or nothing is running. Valid only inside a body.
    fn fiber_env(&self) -> *mut u8 {
        std::ptr::null_mut()
    }

    /// The word yielded at the last step that was a yield on this thread,
    /// whole. The payload of a packed step has lost its top bits.
    fn fiber_yielded(&self) -> i64;

    /// Symmetric switch — abandon the caller and transfer to `target`
    /// with `value`. Returns the value the current fiber receives when
    /// somebody later transfers back to it. Packed return shape
    /// matches [`Self::fiber_resume`].
    ///
    /// # Safety
    /// `target` must be a valid fiber handle.
    unsafe fn fiber_transfer(&self, target: *mut FiberRepr, value: i64) -> i64;

    /// Cooperative cancel — set the flag the fiber polls via
    /// `should_yield_early`. The fiber is responsible for checking
    /// and exiting cleanly.
    ///
    /// # Safety
    /// `fiber` must be a valid handle.
    unsafe fn fiber_cancel(&self, fiber: *mut FiberRepr);

    /// Free the fiber's backing storage (its box, mmap'd stack, guard
    /// page) and clear any per-fiber runtime state keyed by the
    /// handle. Called at the scope exit of a fiber that isn't moved
    /// out. After this the handle is dangling — the caller must not
    /// use it again. Default is a no-op (backends that leak).
    ///
    /// # Safety
    /// `fiber` must be a valid handle returned by `fiber_new` that
    /// hasn't already been freed.
    unsafe fn fiber_free(&self, _fiber: *mut FiberRepr) {}

    /// Abort the currently-running fiber with an error payload.
    /// Wren-style: called from inside the fiber body (no handle
    /// argument — the backend looks up the active fiber via its
    /// thread-local), surfaces to the caller's next `fiber_resume`
    /// as `FIBER_STEP_ERRORED`.
    ///
    /// The `variant` carries the `FiberError` enum tag (1 = Message,
    /// 2 = Custom) and `payload` is the variant-typed payload (a
    /// string pointer for Message, an arbitrary i64 for Custom).
    /// The backend stashes both so the caller-side `fiber_take_error`
    /// can return a typed value.
    ///
    /// The default impl is a no-op so backends that haven't wired
    /// abort yet don't have to ship a stub. Override on real backends.
    fn fiber_abort_with(&self, _variant: i64, _payload: i64) {}

    /// Read and clear the abort payload for `fiber`. Returns a packed
    /// i64:
    ///   * bit 0: present (1 if the fiber aborted, 0 otherwise)
    ///   * bits 1-2: variant tag (1 = Message, 2 = Custom)
    ///   * bits 3-63: payload (i64 sign-extended back from the high
    ///     bits after right shift)
    ///
    /// Returns 0 (present=0) for fibers that completed normally or
    /// haven't been resumed yet. Default no-op for backends that
    /// haven't wired abort yet.
    ///
    /// # Safety
    /// `fiber` must be a valid handle.
    unsafe fn fiber_take_error(&self, _fiber: *mut FiberRepr) -> i64 {
        0
    }

    /// The native stack windows a conservative collector reads, as
    /// `(low, high)` address pairs, given the collector's own stack
    /// pointer and the top of the thread's stack. A backend with
    /// fibers of its own reports each suspended fiber's live window and
    /// splits the running chain where one stack was left for another;
    /// without fibers there is the one window.
    fn stack_windows(&self, sp: usize, host_top: usize, out: &mut dyn FnMut(usize, usize)) {
        out(sp, host_top);
    }

    /// Heap addresses the backend keeps on the program's behalf, such
    /// as fiber environments, which a collector treats as roots.
    fn held_addresses(&self, _out: &mut dyn FnMut(usize)) {}
}

/// `FiberError` variant tags matching the prelude enum declaration:
///   `enum FiberError { Message(String), Custom(i64) }`
/// Message is variant 0, Custom is variant 1 — but the runtime
/// adds 1 so the tag is non-zero (the `take_error` packing uses
/// 0 to mean "no error present").
pub const FIBER_ERROR_VARIANT_MESSAGE: i64 = 1;
pub const FIBER_ERROR_VARIANT_CUSTOM: i64 = 2;

/// The FiberStep tag returned by `fiber_resume*` in the low bits.
pub const FIBER_STEP_YIELDED: i64 = 0;
pub const FIBER_STEP_DONE: i64 = 1;
pub const FIBER_STEP_ERRORED: i64 = 2;

/// Bit shift between the tag and the packed payload.
pub const FIBER_STEP_TAG_BITS: u32 = 2;

/// Pack a (tag, payload) pair into a single `i64`. Used by backends
/// implementing [`FiberCfg::fiber_resume`].
#[inline]
pub fn pack_fiber_step(tag: i64, payload: i64) -> i64 {
    debug_assert!(tag >= 0 && tag <= FIBER_STEP_ERRORED, "invalid step tag");
    (payload << FIBER_STEP_TAG_BITS) | tag
}

/// Unpack a `FiberStep` value into `(tag, payload)`. Useful for tests
/// and for the future HIR-level decoder.
#[inline]
pub fn unpack_fiber_step(step: i64) -> (i64, i64) {
    let tag = step & ((1 << FIBER_STEP_TAG_BITS) - 1);
    let payload = step >> FIBER_STEP_TAG_BITS;
    (tag, payload)
}

static FIBER_BACKEND: OnceLock<Box<dyn FiberCfg>> = OnceLock::new();

/// Install `backend` as the global fiber backend. Returns `true` on
/// success, `false` if a backend was already installed. Set-once
/// semantics: a freshly-constructed runtime can install its preferred
/// backend, and subsequent calls are silent no-ops (so test harnesses
/// running in parallel don't fight over the slot).
pub fn install_fiber_backend(backend: Box<dyn FiberCfg>) -> bool {
    FIBER_BACKEND.set(backend).is_ok()
}

/// Look up the installed backend. Returns `None` if nothing has been
/// installed yet — the runtime symbol stubs in `zrtl` then panic with
/// a clear "no backend installed" message rather than silently
/// running broken code.
pub fn installed_fiber_backend() -> Option<&'static dyn FiberCfg> {
    FIBER_BACKEND.get().map(|b| b.as_ref())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pack_unpack_round_trip() {
        for tag in [FIBER_STEP_YIELDED, FIBER_STEP_DONE, FIBER_STEP_ERRORED] {
            for payload in [0i64, 1, 42, -1, -7, i64::MAX >> FIBER_STEP_TAG_BITS] {
                let packed = pack_fiber_step(tag, payload);
                let (t, p) = unpack_fiber_step(packed);
                assert_eq!(t, tag, "tag round-trip failed at payload={payload}");
                assert_eq!(p, payload, "payload round-trip failed at tag={tag}");
            }
        }
    }
}
