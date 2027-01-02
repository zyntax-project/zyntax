//! Cooperative-async future table for the browser runtime.
//!
//! ## Why this exists
//!
//! On native, krio_adapter-produced state machines drive themselves:
//! `__zyntax_effect_resume` spin-polls until Ready, the os has other
//! threads doing I/O, and everything makes progress. In a browser the
//! wasm module is the only thread that exists — any spin-poll
//! freezes the page until the loop reaches Ready. A ZynML program
//! that does `await fetch(url)` can't make progress because the JS
//! event loop never gets a chance to run the fetch callback that
//! would deliver the result.
//!
//! This module is the parking layer that breaks the spin-poll. When
//! a state machine reaches an `await __builtin_host_*` site, the
//! krio_adapter-emitted code calls `register_future` to stash the
//! SM's resume info in a thread-local table, calls the host bridge
//! (which kicks off a JS Promise and returns immediately), and
//! returns `0` (Pending) from the poll fn. Control flows back to the
//! wasm entry point, which returns to JS — the event loop now gets
//! to run, the JS Promise settles, and the host-side shim calls
//! `resolve_future` back into wasm to advance the SM by one step.
//!
//! Per-poll discipline: every call to `resolve_future` invokes the
//! parked SM's poll fn **exactly once**. If the SM reaches Ready,
//! the value bubbles up to the top-level task and resolves the JS
//! Promise. If the SM yields again (synchronously calls
//! `register_future` for the next host op during the poll), it gets
//! re-parked under the new handle. That single-poll-per-resolve
//! discipline is what enforces cooperative yielding — the wasm
//! thread never holds the event loop hostage.
//!
//! ## Native parity
//!
//! Native targets get the same surface — host bridges like
//! `__zyntax_async_set_timeout` simply spawn an std::thread that
//! does the work synchronously and calls `resolve_future` when
//! done. The native InterpRuntime continues to drive the SM
//! synchronously; `register_future` returns a handle but on native
//! the caller can choose to ignore parking and spin-poll instead
//! (the existing `__zyntax_effect_resume` behavior). This keeps the
//! ZynML stdlib body identical across targets — only the per-bridge
//! native implementation differs.
//!
//! ## Lifetime
//!
//! Parked SM pointers MUST outlive the future-table entry. The
//! host's top-level task scheduler (`crates/zyntax_wasm/src/lib.rs`
//! Phase H) holds the InterpRuntime + HIR module + SM allocation
//! alive in a `RuntimeHolder` keyed by `task_id`. When a future
//! resolves and the SM reaches Ready, the host invokes
//! `complete_task`, which the scheduler uses to drop its
//! RuntimeHolder entry.

use std::cell::{Cell, RefCell};
use std::collections::HashMap;

use zyntax_compiler::host_heap::Hold;

/// Layout of a parked SM's resume info. Mirrors the field set of
/// the `Resume<T>` struct in `effect_runtime.rs:226–232`, plus the
/// `task_id` linkage to the top-level Promise resolver.
///
/// `result_slot_offset` and `refcount_offset` are byte offsets into
/// `state_machine_ptr` (pre-multiplied by 8 to match Cranelift's
/// `Store` instruction shape). `next_state` is the dispatcher
/// state-id the caller's Switch should route to on the next poll
/// — written as a full i64 to the state slot at offset 0 (writing
/// only the low u32 left garbage in the upper bytes on Windows; see
/// the long comment in `effect_runtime.rs:265–284`).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct ParkedFuture {
    pub poll_fn_ptr: *const u8,
    pub state_machine_ptr: *mut u8,
    pub result_slot_offset: i64,
    pub next_state: i64,
    pub refcount_offset: i64,
    /// The top-level task this future feeds into. When the SM reaches
    /// Ready, `complete_task(task_id, value)` notifies the JS Promise
    /// resolver registry.
    pub task_id: i64,
}

// SAFETY: ParkedFuture holds raw pointers but the FutureTable is
// thread-local — pointers never cross threads. Single-threaded
// wasm makes this trivially sound; on native the host-bridge thread
// that calls `resolve_future` does so by re-entering through the
// main thread's runtime, so the table itself stays single-threaded.
unsafe impl Send for ParkedFuture {}

/// Result of advancing a parked SM by one poll.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResolveOutcome {
    /// The SM yielded again during the poll. It must have called
    /// `register_future` synchronously for the next host op, so it's
    /// now parked under a fresh handle.
    ReParked,
    /// The SM reached Ready. The value is the program-level result.
    /// The caller (typically the wasm-bindgen export shim) is
    /// expected to forward this to `complete_task`.
    Ready(i64),
    /// The provided handle wasn't in the future table. Caused by a
    /// double-resolve, a stale callback after the SM unwound, or a
    /// handle from a different task that's already been cleaned up.
    UnknownHandle,
    /// The poll itself failed. The task is over, and the callback of
    /// [`set_fail_task_callback`] has its message.
    Failed,
}

impl ResolveOutcome {
    /// Stable i32 encoding for wasm-bindgen exports.
    ///
    ///   0 = ReParked, 1 = Ready, 2 = UnknownHandle, 3 = Failed
    ///
    /// `Ready` callers extract the value via a side channel
    /// (`complete_task`); the wasm export only forwards the
    /// outcome code. JS-side code keys off this for the rare case
    /// where it wants to distinguish "still pending" from "done."
    pub fn as_i32(self) -> i32 {
        match self {
            ResolveOutcome::ReParked => 0,
            ResolveOutcome::Ready(_) => 1,
            ResolveOutcome::UnknownHandle => 2,
            ResolveOutcome::Failed => 3,
        }
    }
}

/// Polls a state machine for a host whose poll functions are not native
/// code. Takes what stands where the function's address would and the
/// machine, and returns what the poll gave (zero while pending) or why it
/// failed.
pub type PollDispatcher = Box<dyn Fn(i64, *mut u8) -> Result<i64, String>>;

thread_local! {
    /// All currently-parked futures. Keyed by the i64 handle returned
    /// from `register_future`; cleared on `resolve_future` (one
    /// way or another — the entry is removed before the poll runs so
    /// a re-park inside the poll fn doesn't collide with itself).
    static FUTURE_TABLE: RefCell<HashMap<i64, (ParkedFuture, Hold)>> =
        RefCell::new(HashMap::new());

    /// See [`set_poll_dispatcher`]. Without one the poll function is called
    /// as the native code it is.
    static POLL_DISPATCH: RefCell<Option<PollDispatcher>> = const { RefCell::new(None) };

    /// Monotonic handle counter. Starts at 1 so `0` can stay a
    /// "no handle" sentinel for the krio_adapter sentinel emitter.
    static NEXT_HANDLE: Cell<i64> = const { Cell::new(1) };

    /// Callback invoked when a future resolves and the parked SM
    /// reaches Ready. Set by the top-level scheduler (Phase H);
    /// `None` means "no scheduler attached, drop the Ready value on
    /// the floor" — which is the right behavior for the native unit
    /// tests that only exercise the FutureTable itself.
    static COMPLETE_TASK_CALLBACK: RefCell<Option<CompleteTaskFn>> =
        const { RefCell::new(None) };

    /// See [`set_fail_task_callback`].
    static FAIL_TASK_CALLBACK: RefCell<Option<FailTaskFn>> = const { RefCell::new(None) };

    /// Id of the task the executor is currently driving. The state
    /// machine's `register_future` call hardcodes task_id 0 (codegen
    /// doesn't thread a per-task id yet), so the multi-task executor
    /// stamps the real id here before each poll/resolve; `register_future`
    /// picks it up so a parked future knows which task it belongs to and
    /// completion routes back to the right promise. Single-task drivers
    /// leave it at 0.
    static CURRENT_TASK_ID: Cell<i64> = const { Cell::new(0) };
}

/// Set the id of the task about to be driven (see `CURRENT_TASK_ID`).
/// Also stamps the fiber backend so a fiber the task creates is attributed
/// to it (and freed if the task is cancelled).
pub fn set_current_task_id(id: i64) {
    CURRENT_TASK_ID.with(|c| c.set(id));
    #[cfg(not(target_arch = "wasm32"))]
    krio_adapter::fiber::set_fiber_task_id(id);
}

thread_local! {
    /// State machines that reached Ready via a NESTED resume — i.e. a
    /// performer that an async handler's `k(v)` drove to completion from
    /// inside the executor's drive of the handler, rather than from the
    /// executor's own poll of the performer's promise. Keyed by the SM
    /// pointer (which both the `Resume` struct and the performer's promise
    /// hold), valued by the program result. The executor consumes this
    /// before polling a promise: if its SM completed nested, mark it Ready
    /// WITHOUT re-polling (re-polling would re-enter an already-finished SM
    /// — the use-after-free the removed sync-completion latch once guarded).
    static SM_COMPLETIONS: RefCell<std::collections::HashMap<usize, (i64, [Hold; 2])>> =
        RefCell::new(std::collections::HashMap::new());
}

/// Record that the SM at `sm_ptr` reached Ready with `value` during a nested
/// resume. Called by `__zyntax_effect_resume` when it drives a performer to
/// completion.
pub fn record_sm_completion(sm_ptr: *mut u8, value: i64) {
    SM_COMPLETIONS.with(|c| {
        c.borrow_mut().insert(
            sm_ptr as usize,
            (value, completion_holds(sm_ptr as usize, value)),
        );
    });
}

/// Take a nested-completion value for `sm_ptr`, if one was recorded. Clears
/// it. The executor calls this before polling a promise.
pub fn take_sm_completion(sm_ptr: *mut u8) -> Option<i64> {
    SM_COMPLETIONS.with(|c| c.borrow_mut().remove(&(sm_ptr as usize)).map(|(v, _)| v))
}

/// A recorded completion keeps its machine and, should its value be an
/// address, what it names.
fn completion_holds(sm: usize, value: i64) -> [Hold; 2] {
    [
        Hold::new(sm as *const u8),
        Hold::new(value as usize as *const u8),
    ]
}

thread_local! {
    /// Async-handler SM ptr → the performer SM ptr it handles. An async
    /// handler HANDLES the performer's computation, so the handler's RETURN
    /// value is the perform's result (this matters for multi-shot: the
    /// handler's return combines its `k(v)` results, and that combination —
    /// not the last resume — is what the performer completes with). When the
    /// handler reaches Ready, its result is routed to the performer via
    /// `record_sm_completion`.
    static HANDLER_TO_PERFORMER: RefCell<std::collections::HashMap<usize, (usize, [Hold; 2])>> =
        RefCell::new(std::collections::HashMap::new());
}

/// Register that the async handler SM `handler_sm` handles the performer SM
/// `performer_sm`. Called when the handler is launched.
pub fn register_handler_performer(handler_sm: *mut u8, performer_sm: *mut u8) {
    HANDLER_TO_PERFORMER.with(|m| {
        m.borrow_mut().insert(
            handler_sm as usize,
            (
                performer_sm as usize,
                [
                    Hold::new(handler_sm as *const u8),
                    Hold::new(performer_sm as *const u8),
                ],
            ),
        );
    });
}

/// If `handler_sm` is a registered async handler, record its `value` as the
/// completion of the performer it handles and drop the mapping. Returns true
/// if it routed. Called on every SM Ready so a handler completing (inline or
/// executor-driven) finishes its parked performer with the HANDLER's return.
pub fn route_handler_completion(handler_sm: *mut u8, value: i64) -> bool {
    let performer = HANDLER_TO_PERFORMER.with(|m| m.borrow_mut().remove(&(handler_sm as usize)));
    if let Some((performer, _)) = performer {
        SM_COMPLETIONS.with(|c| {
            c.borrow_mut()
                .insert(performer, (value, completion_holds(performer, value)));
        });
        true
    } else {
        false
    }
}

#[cfg(not(target_arch = "wasm32"))]
thread_local! {
    /// Pending native timers: `(deadline, future handle)`. The cooperative
    /// executor sleeps until the nearest deadline, then resolves that
    /// handle's future — re-driving the parked state machine one step.
    /// This replaces the old synchronous `thread::sleep` + inline resolve
    /// inside `__zyntax_async_set_timeout`, so a task parks (returns
    /// Pending) instead of blocking the thread, and multiple tasks can
    /// interleave. On wasm the JS event loop plays this role, so the queue
    /// is native-only.
    static TIMER_QUEUE: RefCell<Vec<(web_time::Instant, i64)>> =
        RefCell::new(Vec::new());
}

/// Schedule `handle`'s future to resolve after `ms` milliseconds. Records
/// the deadline and returns immediately (the cooperative-park replacement
/// for a blocking sleep).
#[cfg(not(target_arch = "wasm32"))]
pub fn schedule_timer(handle: i64, ms: i64) {
    let deadline = web_time::Instant::now() + std::time::Duration::from_millis(ms.max(0) as u64);
    TIMER_QUEUE.with(|q| q.borrow_mut().push((deadline, handle)));
}

/// True if any native timer is pending.
#[cfg(not(target_arch = "wasm32"))]
pub fn has_pending_timers() -> bool {
    TIMER_QUEUE.with(|q| !q.borrow().is_empty())
}

/// The earliest pending timer deadline, if any. Lets a driver decide
/// whether to sleep-drive it or bail (e.g. on a timeout that fires first).
#[cfg(not(target_arch = "wasm32"))]
pub fn next_timer_deadline() -> Option<web_time::Instant> {
    TIMER_QUEUE.with(|q| q.borrow().iter().map(|(d, _)| *d).min())
}

/// Number of live fibers attributed to `task_id` (diagnostics/tests) —
/// 0 after the task completes or is cancelled.
#[cfg(not(target_arch = "wasm32"))]
pub fn task_fiber_count(task_id: i64) -> usize {
    krio_adapter::fiber::task_fiber_count(task_id)
}

/// Current handler-stack depth (diagnostics/tests) — back to baseline (0
/// at top level) between task drives.
pub fn handler_stack_depth() -> usize {
    crate::effect_runtime::handler_stack_depth()
}

/// Number of tasks holding a saved handler segment (diagnostics/tests) —
/// 0 once every task's `with`-block frames were popped or forgotten.
pub fn task_handler_segment_count() -> usize {
    crate::effect_runtime::task_handler_segment_count()
}

/// Drive the nearest pending timer: sleep until its deadline, then resolve
/// its future (advancing the parked SM one step). Returns the resolve
/// outcome, or `None` if no timers are pending.
#[cfg(not(target_arch = "wasm32"))]
pub fn drive_next_timer() -> Option<ResolveOutcome> {
    let entry = TIMER_QUEUE.with(|q| {
        let mut q = q.borrow_mut();
        if q.is_empty() {
            return None;
        }
        // Pop the earliest-deadline entry (small N — linear scan is fine).
        let mut min_i = 0;
        for i in 1..q.len() {
            if q[i].0 < q[min_i].0 {
                min_i = i;
            }
        }
        Some(q.swap_remove(min_i))
    })?;
    let (deadline, handle) = entry;
    let now = web_time::Instant::now();
    if deadline > now {
        zyntax_compiler::host_heap::blocking(|| std::thread::sleep(deadline - now));
    }
    Some(resolve_future(handle, 0))
}

/// Like [`drive_next_timer`], but also returns the id of the task whose
/// future was resolved (so a multi-task executor can route the outcome
/// back to the right promise). Sets `CURRENT_TASK_ID` to that task before
/// resolving, so any re-park inside the resolve stamps the same id.
#[cfg(not(target_arch = "wasm32"))]
pub fn drive_next_timer_with_task() -> Option<(i64, ResolveOutcome)> {
    let entry = TIMER_QUEUE.with(|q| {
        let mut q = q.borrow_mut();
        if q.is_empty() {
            return None;
        }
        let mut min_i = 0;
        for i in 1..q.len() {
            if q[i].0 < q[min_i].0 {
                min_i = i;
            }
        }
        Some(q.swap_remove(min_i))
    })?;
    let (deadline, handle) = entry;
    let task_id =
        FUTURE_TABLE.with(|t| t.borrow().get(&handle).map(|(p, _)| p.task_id).unwrap_or(0));
    set_current_task_id(task_id);
    let now = web_time::Instant::now();
    if deadline > now {
        zyntax_compiler::host_heap::blocking(|| std::thread::sleep(deadline - now));
    }
    // Bracket the SM drive with the task's handler-stack segment so a
    // `with`-block it opened across the suspend is re-pushed for this step
    // and lifted back out afterwards (isolated from other tasks).
    let baseline = crate::effect_runtime::task_handler_enter(task_id);
    let outcome = resolve_future(handle, 0);
    crate::effect_runtime::task_handler_leave(task_id, baseline);
    Some((task_id, outcome))
}

/// Current task id (the one the executor is driving, or a driver id set by
/// a nested handler drive). Public so the effect-runtime handler driver can
/// save/restore it around a nested drive.
pub fn current_task_id() -> i64 {
    CURRENT_TASK_ID.with(|c| c.get())
}

thread_local! {
    /// Fresh ids for driving a handler's OWN await chain. Negative so they
    /// can never collide with a real top-level task id (which start at 0 and
    /// increase) — a handler drive tags its awaits with one of these, and
    /// `drive_own_timer` advances only timers carrying it, so the drive never
    /// touches another task's state (no cross-task re-poll / affinity break).
    static NEXT_DRIVER_TASK_ID: Cell<i64> = const { Cell::new(-2) };
}

/// Allocate a fresh negative task id for a self-contained handler drive.
pub fn alloc_driver_task_id() -> i64 {
    NEXT_DRIVER_TASK_ID.with(|c| {
        let v = c.get();
        c.set(v - 1);
        v
    })
}

/// Drive the nearest pending timer that belongs to `task_id` ONLY, then
/// resolve its future (advancing that SM one step). Returns the outcome, or
/// `None` if no timer for `task_id` is pending. Unlike
/// [`drive_next_timer_with_task`] (which drains the globally-nearest timer
/// and interleaves other tasks), this advances just one task's own await
/// chain — the isolation a self-contained handler drive needs so it never
/// re-polls, frees, or misattributes another task.
#[cfg(not(target_arch = "wasm32"))]
pub fn drive_own_timer(task_id: i64) -> Option<ResolveOutcome> {
    let entry = TIMER_QUEUE.with(|q| {
        let mut q = q.borrow_mut();
        let mut best: Option<usize> = None;
        for i in 0..q.len() {
            let handle = q[i].1;
            let owned = FUTURE_TABLE
                .with(|t| t.borrow().get(&handle).map(|(p, _)| p.task_id) == Some(task_id));
            if owned && best.map_or(true, |b| q[i].0 < q[b].0) {
                best = Some(i);
            }
        }
        best.map(|i| q.swap_remove(i))
    })?;
    let (deadline, handle) = entry;
    let now = web_time::Instant::now();
    if deadline > now {
        zyntax_compiler::host_heap::blocking(|| std::thread::sleep(deadline - now));
    }
    Some(resolve_future(handle, 0))
}

/// The handle of `task_id`'s earliest timer that is due at `now`, taken
/// off the queue; `None` when none of its timers is due. Never sleeps.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn take_due_timer(task_id: i64, now: web_time::Instant) -> Option<i64> {
    TIMER_QUEUE.with(|q| {
        let mut q = q.borrow_mut();
        let mut best: Option<usize> = None;
        for i in 0..q.len() {
            let (deadline, handle) = q[i];
            let owned = FUTURE_TABLE
                .with(|t| t.borrow().get(&handle).map(|(p, _)| p.task_id) == Some(task_id));
            if owned && deadline <= now && best.is_none_or(|b| deadline < q[b].0) {
                best = Some(i);
            }
        }
        best.map(|i| q.swap_remove(i).1)
    })
}

/// When `task_id`'s earliest timer is due, if it has one.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn task_next_deadline(task_id: i64) -> Option<web_time::Instant> {
    TIMER_QUEUE.with(|q| {
        q.borrow()
            .iter()
            .filter(|(_, handle)| {
                FUTURE_TABLE
                    .with(|t| t.borrow().get(handle).map(|(p, _)| p.task_id) == Some(task_id))
            })
            .map(|(deadline, _)| *deadline)
            .min()
    })
}

/// The handlers that have yet to finish a perform of the machine at `sm`.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn handlers_of(sm: *mut u8) -> Vec<usize> {
    HANDLER_TO_PERFORMER.with(|m| {
        m.borrow()
            .iter()
            .filter(|(_, (performer, _))| *performer == sm as usize)
            .map(|(handler, _)| *handler)
            .collect()
    })
}

/// Whether the machine at `sm`, polled for `task_id`, waits on something that
/// will poll it again: a future the task parked, its own or one of a function
/// it awaits, or a handler of it. Those in `resuming` are running: they
/// resumed the machine and wait on it.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn machine_waits(sm: *mut u8, task_id: i64, resuming: &[usize]) -> bool {
    FUTURE_TABLE.with(|t| {
        t.borrow()
            .values()
            .any(|(p, _)| p.task_id == task_id || p.state_machine_ptr == sm)
    }) || handlers_of(sm)
        .iter()
        .any(|handler| !resuming.contains(handler))
}

/// Whether a future `task_id` parked still waits to be resolved.
pub(crate) fn task_has_parked(task_id: i64) -> bool {
    FUTURE_TABLE.with(|t| t.borrow().values().any(|(p, _)| p.task_id == task_id))
}

/// Drop every parked future and pending timer belonging to `task_id`.
/// Used when a task is cancelled so the executor stops driving its (now
/// dead) state machine and its timers don't fire into freed memory. The
/// state-machine-level cleanup of resources the task owned (fibers,
/// handler frames) is a separate codegen concern; this only tears down
/// the parking layer.
#[cfg(not(target_arch = "wasm32"))]
pub fn deregister_task(task_id: i64) {
    let handles: Vec<i64> = FUTURE_TABLE.with(|t| {
        t.borrow()
            .iter()
            .filter(|(_, (p, _))| p.task_id == task_id)
            .map(|(h, _)| *h)
            .collect()
    });
    TIMER_QUEUE.with(|q| q.borrow_mut().retain(|(_, h)| !handles.contains(h)));
    FUTURE_TABLE.with(|t| t.borrow_mut().retain(|_, (p, _)| p.task_id != task_id));
    // Free any fibers the cancelled task created but never dropped (it
    // won't reach its normal scope-exit `FiberDrop`s).
    krio_adapter::fiber::free_task_fibers(task_id);
    // Drop its open handler-stack segment (the `pop_handler`s it never
    // reached) so a `with`-block it left open doesn't linger.
    crate::effect_runtime::task_handler_forget(task_id);
}

/// Signature for the top-level task completion callback. Receives
/// the task_id (matched to the JS-side Promise resolver) and the
/// final value. The scheduler is expected to drop its
/// RuntimeHolder entry for the task_id before returning so the
/// InterpRuntime + SM allocation are freed.
pub type CompleteTaskFn = Box<dyn Fn(i64, i64)>;

/// Install the top-level task completion callback. Replaces any
/// previously-installed callback; intended to be called once at
/// runtime startup by the scheduler module.
pub fn set_complete_task_callback(cb: CompleteTaskFn) {
    COMPLETE_TASK_CALLBACK.with(|slot| {
        *slot.borrow_mut() = Some(cb);
    });
}

/// Receives the id of a task whose poll failed, and why. The scheduler
/// drops what it holds for the task, as [`CompleteTaskFn`] does.
pub type FailTaskFn = Box<dyn Fn(i64, &str)>;

/// Install the callback for tasks that fail.
pub fn set_fail_task_callback(cb: FailTaskFn) {
    FAIL_TASK_CALLBACK.with(|slot| {
        *slot.borrow_mut() = Some(cb);
    });
}

/// Have `dispatch` poll the parked state machines of this thread.
pub fn set_poll_dispatcher(dispatch: PollDispatcher) {
    POLL_DISPATCH.with(|slot| {
        *slot.borrow_mut() = Some(dispatch);
    });
}

/// Clear the callbacks and the poll dispatcher. Idempotent. Mostly useful for
/// test teardown so a panicked test on the same thread doesn't
/// leave the next test's table entries firing into stale state.
pub fn clear_complete_task_callback() {
    COMPLETE_TASK_CALLBACK.with(|slot| {
        *slot.borrow_mut() = None;
    });
    FAIL_TASK_CALLBACK.with(|slot| {
        *slot.borrow_mut() = None;
    });
    POLL_DISPATCH.with(|slot| {
        *slot.borrow_mut() = None;
    });
}

/// Notify the scheduler that the SM behind `task_id` has reached
/// Ready with `value`. Invoked by `resolve_future` when the
/// post-resume poll returns non-zero; intentionally exposed so
/// host bridges that complete synchronously (no parking step at
/// all) can take the same code path.
pub fn complete_task(task_id: i64, value: i64) {
    COMPLETE_TASK_CALLBACK.with(|slot| {
        if let Some(cb) = slot.borrow().as_ref() {
            cb(task_id, value);
        }
    });
}

/// Notify the scheduler that `task_id` ended without a value.
fn fail_task(task_id: i64, why: &str) {
    FAIL_TASK_CALLBACK.with(|slot| {
        if let Some(cb) = slot.borrow().as_ref() {
            cb(task_id, why);
        }
    });
}

/// Park `f` in the future table and return a fresh handle. The
/// handle is what the host-side bridge shim ultimately threads to
/// `resolve_future` when its JS Promise settles.
///
/// The handle is non-zero. Sequential calls produce increasing
/// values; the counter is per-thread and wraps after 2^63 calls
/// (which never happens in practice). Reuse of a handle within
/// the same wrap-around window can only happen after the entry
/// is removed via `resolve_future` / `reject_future`.
pub fn register_future(f: ParkedFuture) -> i64 {
    let handle = NEXT_HANDLE.with(|c| {
        let h = c.get();
        c.set(h.wrapping_add(1));
        h
    });
    FUTURE_TABLE.with(|t| {
        t.borrow_mut()
            .insert(handle, (f, Hold::new(f.state_machine_ptr)));
    });
    handle
}

/// Advance the SM parked under `handle` by one poll, with `value`
/// written into its result slot. Returns [`ResolveOutcome::Ready`]
/// with the SM's final value if the poll reaches Ready,
/// [`ResolveOutcome::ReParked`] if the SM yielded again (i.e.
/// synchronously called `register_future` for the next host op),
/// or [`ResolveOutcome::UnknownHandle`] if the handle is unknown.
///
/// On Ready, the parked future's `task_id` is forwarded to the
/// installed completion callback (if any). The caller doesn't need
/// to dispatch separately.
///
/// # Safety
///
/// The caller is responsible for ensuring the parked SM's pointer
/// is still valid — i.e. the SM allocation hasn't been freed by a
/// concurrent unwinding caller. The top-level scheduler enforces
/// this via the RuntimeHolder lifetime.
pub fn resolve_future(handle: i64, value: i64) -> ResolveOutcome {
    // The hold goes with the guard at the end of the resolve: the machine
    // stays named while it is polled.
    let parked = FUTURE_TABLE.with(|t| t.borrow_mut().remove(&handle));
    let Some((parked, _hold)) = parked else {
        return ResolveOutcome::UnknownHandle;
    };
    // Write `value` into the SM's result slot, set the dispatcher
    // state to next_state, then poll once. Same dance as
    // __zyntax_effect_resume but without the loop — single poll
    // per resolve is the cooperative-yield invariant.
    unsafe {
        let result_slot = parked
            .state_machine_ptr
            .add(parked.result_slot_offset as usize) as *mut i64;
        *result_slot = value;
        *(parked.state_machine_ptr as *mut i64) = parked.next_state;
        let rc = match poll_parked_sm(&parked) {
            Ok(rc) => rc,
            Err(why) => {
                fail_task(parked.task_id, &why);
                return ResolveOutcome::Failed;
            }
        };
        if let Some(rc) = polled(rc) {
            // SM reached Ready. If it's an async handler op, route its return
            // value to the performer it handles (the handler's return IS the
            // perform's result). Otherwise forward to the scheduler.
            if !route_handler_completion(parked.state_machine_ptr, rc) {
                // Record the completion by SM ptr as well: a nested driver may
                // be spinning THIS same SM (e.g. `__zyntax_effect_resume`
                // driving a performer that itself awaited). Resolving the
                // performer's timer polls it to Ready HERE — the outer driver
                // must observe that and NOT re-poll the finished SM (a re-poll
                // re-enters its post-await region, e.g. re-resuming a fiber the
                // scope-exit already freed). The driver reads this via
                // `take_sm_completion(sm)`; the top-level executor's `harvest`
                // consumes it the same way.
                record_sm_completion(parked.state_machine_ptr, rc);
                complete_task(parked.task_id, rc);
            }
            ResolveOutcome::Ready(rc)
        } else {
            // SM yielded again. It must have synchronously called
            // `register_future` for the next host op; that new
            // handle is now in the table. Nothing else to do here.
            ResolveOutcome::ReParked
        }
    }
}

/// What a poll returns for a ready value that cannot be its own code: 0 is
/// pending, and a host's poll function reports a failure below 0.
pub(crate) const SET_ASIDE: i64 = i64::MIN;

thread_local! {
    /// The value of the machine that last finished with [`SET_ASIDE`].
    static READY: std::cell::Cell<i64> = const { std::cell::Cell::new(0) };
}

/// The code of a finished machine's `value`: the value itself above 0, and
/// [`SET_ASIDE`] otherwise. Whoever polled reads it back before polling
/// anything else.
#[unsafe(no_mangle)]
pub extern "C" fn krio_async_ready(value: i64) -> i64 {
    if value > 0 {
        return value;
    }
    READY.with(|ready| ready.set(value));
    SET_ASIDE
}

/// The value a poll's `code` stands for.
#[unsafe(no_mangle)]
pub extern "C" fn krio_async_value(code: i64) -> i64 {
    if code == SET_ASIDE {
        READY.with(std::cell::Cell::get)
    } else {
        code
    }
}

/// The value of a poll, or `None` while it is pending.
pub fn polled(code: i64) -> Option<i64> {
    (code != 0).then(|| krio_async_value(code))
}

/// Poll the state machine once, through the dispatcher when the host has
/// one. wasm32 has no address to call, so there a host must.
///
/// # Safety
///
/// `parked.state_machine_ptr` is live, and with no dispatcher installed
/// `parked.poll_fn_ptr` is the native code of its poll function.
unsafe fn poll_parked_sm(parked: &ParkedFuture) -> Result<i64, String> {
    let dispatched = POLL_DISPATCH.with(|slot| {
        let slot = slot.borrow();
        let dispatch = slot.as_ref()?;
        Some(dispatch(
            parked.poll_fn_ptr as i64,
            parked.state_machine_ptr,
        ))
    });
    if let Some(result) = dispatched {
        return result;
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let poll_fn: extern "C" fn(*mut u8) -> i64 = core::mem::transmute(parked.poll_fn_ptr);
        Ok(poll_fn(parked.state_machine_ptr))
    }
    #[cfg(target_arch = "wasm32")]
    {
        Err("a parked task was resumed with no poll dispatcher installed".to_string())
    }
}

/// Reject the future parked under `handle`. Today this is wired
/// through the same code path as a value resolve with a sentinel
/// `-1` value; richer error propagation (panic, exception, typed
/// error variant) is the follow-up when ZynML grows a `Result`-
/// returning bridge API. The `msg` parameter is accepted for
/// future compatibility but currently discarded — JS-side fetch
/// failures, etc., should also log via `console.error` so the
/// developer sees the reason.
pub fn reject_future(handle: i64, _msg: &str) -> ResolveOutcome {
    // Placeholder behavior: resolve with -1 so the program at
    // least makes progress instead of hanging. Replace with real
    // exception propagation when the language has a story for it.
    resolve_future(handle, -1)
}

/// True while any of this thread's async tables still names `sm`.
///
/// The state machine outlives its promise whenever something else can
/// still reach it: a parked future waiting on a timer, a completion
/// latched during a nested poll, or a handler/performer pairing. A
/// caller releasing the region has to see all of them, so this is the
/// single place that knows the full set.
///
/// Only meaningful on the thread that ran the task, since every table
/// here is thread-local. A caller on another thread would see them
/// empty and conclude, wrongly, that nothing refers to `sm`.
pub fn sm_is_referenced(sm: *mut u8) -> bool {
    let k = sm as usize;
    FUTURE_TABLE.with(|t| {
        t.borrow()
            .values()
            .any(|(p, _)| p.state_machine_ptr as usize == k)
    }) || SM_COMPLETIONS.with(|c| c.borrow().contains_key(&k))
        || HANDLER_TO_PERFORMER.with(|m| {
            let m = m.borrow();
            m.contains_key(&k) || m.values().any(|(v, _)| *v == k)
        })
}

/// Test-only: peek at the number of parked futures. Lets unit
/// tests assert "the table was cleaned up after the SM completed"
/// without exposing the internal structure.
#[doc(hidden)]
pub fn parked_count() -> usize {
    FUTURE_TABLE.with(|t| t.borrow().len())
}

/// Test-only: clear the future table. For test teardown so a
/// panicked earlier test doesn't poison the next one running on
/// the same thread.
#[doc(hidden)]
pub fn clear_for_tests() {
    FUTURE_TABLE.with(|t| t.borrow_mut().clear());
    NEXT_HANDLE.with(|c| c.set(1));
    clear_complete_task_callback();
}

// -- Externs invoked from krio_adapter-emitted SM code ----------
//
// These are the C ABI symbols the wasm-emitting backend (and
// Cranelift on native) emit calls to at the `await __builtin_host_*`
// sites. The SM passes its own offsets in; the runtime returns
// the handle.

/// C ABI wrapper for `register_future`. Receives the parked SM's
/// info inline so the emitted code doesn't have to construct a
/// `ParkedFuture` struct on the wasm side — every arg comes through
/// as an i64 (or pointer-sized) value compatible with the krio_adapter
/// emit shape.
#[unsafe(no_mangle)]
pub extern "C" fn __zyntax_register_future(
    poll_fn_ptr: *const u8,
    state_machine_ptr: *mut u8,
    result_slot_offset: i64,
    next_state: i64,
    refcount_offset: i64,
    task_id: i64,
) -> i64 {
    // Codegen hardcodes task_id 0; when the executor is driving a specific
    // task it stamps the real id in `CURRENT_TASK_ID`. Prefer an explicit
    // non-zero task_id if one is ever threaded through.
    let task_id = if task_id == 0 {
        CURRENT_TASK_ID.with(|c| c.get())
    } else {
        task_id
    };
    register_future(ParkedFuture {
        poll_fn_ptr,
        state_machine_ptr,
        result_slot_offset,
        next_state,
        refcount_offset,
        task_id,
    })
}

/// C ABI wrapper for `resolve_future`. Returns the i32 outcome
/// code so callers that re-enter through the C boundary (e.g. the
/// wasm-bindgen export, or a native test harness) can branch
/// without re-parsing the enum.
#[unsafe(no_mangle)]
pub extern "C" fn __zyntax_resolve_future(handle: i64, value: i64) -> i32 {
    resolve_future(handle, value).as_i32()
}

/// C ABI wrapper for [`reject_future`]. `msg_ptr` + `msg_len`
/// describe a UTF-8 string in linear memory (wasm) or any byte
/// buffer (native). The msg is accepted for forward compatibility;
/// today only its presence matters, not its content.
///
/// # Safety
///
/// `msg_ptr` + `msg_len` must describe a valid UTF-8 byte slice
/// owned by the caller for the duration of this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __zyntax_reject_future(
    handle: i64,
    msg_ptr: *const u8,
    msg_len: usize,
) -> i32 {
    let msg = if msg_ptr.is_null() || msg_len == 0 {
        ""
    } else {
        let slice = core::slice::from_raw_parts(msg_ptr, msg_len);
        core::str::from_utf8(slice).unwrap_or("<invalid utf-8>")
    };
    reject_future(handle, msg).as_i32()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};

    // A hand-rolled SM that walks states 0 → 1 → 2. State slot at
    // offset 0; result slot at offset 8; total size 16 bytes.
    // poll_fn returns Pending (0) for states 0 and 1, Ready
    // (the loaded result value) for state 2.
    //
    // Layout:
    //   [0..8 ]  state  (i64)
    //   [8..16]  result (i64)
    extern "C" fn three_state_poll(sm: *mut u8) -> i64 {
        unsafe {
            let state = *(sm as *const i64);
            match state {
                0 => 0, // Pending
                1 => 0, // Pending
                2 => *((sm as *const u8).add(8) as *const i64),
                _ => i64::MIN, // bug if we get here
            }
        }
    }

    #[test]
    fn register_and_resolve_walks_to_ready() {
        clear_for_tests();
        // SM allocation owned by the test — pretend the scheduler
        // holds it alive.
        let sm: Arc<Mutex<[i64; 2]>> = Arc::new(Mutex::new([0, 0]));
        let sm_ptr = sm.lock().unwrap().as_mut_ptr() as *mut u8;

        // Park at state 1 with result-slot offset 8.
        let h0 = register_future(ParkedFuture {
            poll_fn_ptr: three_state_poll as *const u8,
            state_machine_ptr: sm_ptr,
            result_slot_offset: 8,
            next_state: 1,
            refcount_offset: 0,
            task_id: 99,
        });
        assert!(h0 >= 1);
        assert_eq!(parked_count(), 1);

        // First resolve: advances state 1 → poll returns Pending
        // → caller is supposed to have re-parked, but our test
        // poll fn doesn't (it just returns 0). So outcome is
        // ReParked but the table is empty afterward.
        let r = resolve_future(h0, 11);
        assert_eq!(r, ResolveOutcome::ReParked);
        assert_eq!(parked_count(), 0);

        // Park again at state 2, set result to 42 via the resolve
        // (next_state=2 means "advance to state 2 then poll, which
        // reads result from slot 8").
        let h1 = register_future(ParkedFuture {
            poll_fn_ptr: three_state_poll as *const u8,
            state_machine_ptr: sm_ptr,
            result_slot_offset: 8,
            next_state: 2,
            refcount_offset: 0,
            task_id: 99,
        });
        let r = resolve_future(h1, 42);
        assert_eq!(r, ResolveOutcome::Ready(42));
        assert_eq!(parked_count(), 0);
    }

    #[test]
    fn unknown_handle_is_not_an_error() {
        clear_for_tests();
        let r = resolve_future(9999, 0);
        assert_eq!(r, ResolveOutcome::UnknownHandle);
    }

    #[test]
    fn complete_task_callback_fires_on_ready() {
        clear_for_tests();
        let received: Arc<Mutex<Vec<(i64, i64)>>> = Arc::new(Mutex::new(Vec::new()));
        let received_cb = received.clone();
        set_complete_task_callback(Box::new(move |task_id, value| {
            received_cb.lock().unwrap().push((task_id, value));
        }));

        let mut sm = [2i64, 0];
        let sm_ptr = sm.as_mut_ptr() as *mut u8;
        let h = register_future(ParkedFuture {
            poll_fn_ptr: three_state_poll as *const u8,
            state_machine_ptr: sm_ptr,
            result_slot_offset: 8,
            next_state: 2,
            refcount_offset: 0,
            task_id: 7,
        });
        let r = resolve_future(h, 123);
        assert_eq!(r, ResolveOutcome::Ready(123));
        let captured = received.lock().unwrap().clone();
        assert_eq!(captured, vec![(7, 123)]);
        clear_for_tests();
    }

    #[test]
    fn a_failed_poll_ends_its_task_with_the_message() {
        clear_for_tests();
        let ended: Arc<Mutex<Vec<(i64, String)>>> = Arc::default();
        let failed = ended.clone();
        set_fail_task_callback(Box::new(move |task_id, why| {
            failed.lock().unwrap().push((task_id, why.to_string()));
        }));
        let completed = ended.clone();
        set_complete_task_callback(Box::new(move |task_id, value| {
            completed.lock().unwrap().push((task_id, value.to_string()));
        }));
        set_poll_dispatcher(Box::new(|function, machine| {
            assert_eq!(function, 5);
            match unsafe { *(machine as *const i64) } {
                1 => Ok(0),
                2 => Ok(17),
                state => Err(format!("no state {state}")),
            }
        }));

        let mut sm = [0i64, 0];
        let machine = sm.as_mut_ptr() as *mut u8;
        let park = |next_state| {
            register_future(ParkedFuture {
                poll_fn_ptr: 5usize as *const u8,
                state_machine_ptr: machine,
                result_slot_offset: 8,
                next_state,
                refcount_offset: 0,
                task_id: 7 + next_state,
            })
        };
        let outcomes = [1, 2, 3].map(|state| resolve_future(park(state), 0));
        clear_for_tests();
        assert_eq!(
            outcomes,
            [
                ResolveOutcome::ReParked,
                ResolveOutcome::Ready(17),
                ResolveOutcome::Failed
            ]
        );
        assert_eq!(outcomes[2].as_i32(), 3);
        assert_eq!(
            *ended.lock().unwrap(),
            [(9, "17".to_string()), (10, "no state 3".to_string())]
        );
    }

    #[test]
    fn reject_resolves_with_sentinel() {
        clear_for_tests();
        let mut sm = [2i64, 0];
        let sm_ptr = sm.as_mut_ptr() as *mut u8;
        let h = register_future(ParkedFuture {
            poll_fn_ptr: three_state_poll as *const u8,
            state_machine_ptr: sm_ptr,
            result_slot_offset: 8,
            next_state: 2,
            refcount_offset: 0,
            task_id: 0,
        });
        let r = reject_future(h, "fetch failed");
        // -1 sentinel — temporary; replace with Result-shaped
        // propagation when ZynML grows the language story.
        assert_eq!(r, ResolveOutcome::Ready(-1));
    }
}
