//! Promises: what a compiled async function hands back.
//!
//! A promise owns the state machine a compiled `async fn` was lowered
//! to, drives it when polled, and carries the combinators built on top
//! of that: all, race, and all-settled.

use super::types::{NativeSignature, RuntimeError, RuntimeResult};
use super::{ZyntaxRuntime, native_call::call_with_signature};
use crate::convert::FromZyntax;
use crate::value::ZyntaxValue;
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::Duration;
use zyntax_compiler::host_heap::{lock, yield_now};
use zyntax_compiler::zrtl::DynamicValue;

/// A promise representing an async operation
///
/// `ZyntaxPromise` wraps a Zyntax async function call and provides methods
/// to await or poll the result.
///
/// # States
///
/// - `Pending`: The operation is still in progress
/// - `Ready`: The operation completed successfully with a value
/// - `Failed`: The operation failed with an error
///
/// # Example
///
/// ```ignore
/// let promise = runtime.call_async("fetch", &[url.into()])?;
///
/// // Block until complete
/// let result: String = promise.await_result()?;
///
/// // Or poll manually
/// loop {
///     match promise.poll() {
///         PromiseState::Ready(value) => break,
///         PromiseState::Pending => std::thread::yield_now(),
///         PromiseState::Failed(err) => return Err(err),
///     }
/// }
/// ```
pub struct ZyntaxPromise {
    /// Taken through [`lock`]: a poll runs program code while it holds it.
    state: Arc<Mutex<PromiseInner>>,
}

/// Poll result from async state machine
///
/// This matches the Zyntax async ABI where poll functions return a discriminated union.
#[repr(C, u8)]
#[derive(Clone, Debug)]
pub enum AsyncPollResult {
    /// Still pending, needs more polls
    Pending = 0,
    /// Completed with a value (the DynamicValue)
    Ready(DynamicValue) = 1,
    /// Failed with an error message
    Failed(*const u8, usize) = 2, // (ptr, len) for error string
}

struct PromiseInner {
    /// Function pointer for creating the state machine
    init_fn: *const u8,
    /// Poll function pointer (once state machine is created)
    poll_fn: Option<*const u8>,
    /// Arguments to pass
    args: Vec<DynamicValue>,
    /// Current state
    state: PromiseState,
    /// State machine pointer (for Zyntax async functions)
    state_machine: Option<*mut u8>,
    /// The machine is a [`MachineBox`] that a poll allocated.
    boxed: bool,
    /// Keeps the state machine for a collector, which cannot read this
    /// struct.
    held: Option<zyntax_compiler::host_heap::Hold>,
    /// Ready queue for waker integration
    ready_queue: Arc<Mutex<std::collections::VecDeque<usize>>>,
    /// Task ID for waker
    task_id: usize,
    /// Poll count for timeout detection
    poll_count: usize,
    /// Waker for Rust Future integration
    waker: Option<std::task::Waker>,
    /// What the threads that wait for the promise sleep on, each raised
    /// once as it settles.
    waiters: Vec<Arc<Signal>>,
    /// Thread that ran this task. The tables that can still name the
    /// state machine are thread-local, so only this thread can tell
    /// whether the region is free to release.
    owner_thread: std::thread::ThreadId,
}

impl Drop for PromiseInner {
    fn drop(&mut self) {
        // The state machine is a `malloc` from the async entry function
        // and nothing else releases it. It can go once the task is
        // finished and no async table still names it: a parked timer, a
        // latched completion, or a handler/performer pairing all mean
        // something can still poll it.
        let Some(sm) = self.state_machine else {
            return;
        };
        if matches!(self.state, PromiseState::Pending) {
            return;
        }
        if std::thread::current().id() != self.owner_thread {
            return;
        }
        // A completion latched for this task is ours and nobody can read
        // it now, so clear it. Leaving it would keep the map growing and,
        // once the region below is freed, let a later allocation landing
        // on the same address look already-complete.
        let _ = crate::host_futures::take_sm_completion(sm);
        if crate::host_futures::sm_is_referenced(sm) {
            return;
        }
        // SAFETY: the task is finished, nothing on this thread can reach
        // the region, and it came from the entry function's `malloc`.
        unsafe { crate::effect_runtime::free_handler_state(sm) };
    }
}

/// The bytes [`ZyntaxPromise::poll`] allocates for the machine of a
/// promise made with a constructor.
type MachineBox = [u8; 64];

/// Something a thread sleeps on until another raises it. Its lock is held
/// for no longer than it takes to look, and never where a region ends.
#[derive(Default)]
struct Signal {
    raised: Mutex<bool>,
    changed: Condvar,
}

impl Signal {
    fn raise(&self) {
        *self.raised.lock().unwrap_or_else(|e| e.into_inner()) = true;
        self.changed.notify_all();
    }

    /// Sleep until the signal is raised.
    fn wait(&self) {
        let raised = self.raised.lock().unwrap_or_else(|e| e.into_inner());
        let _raised = self
            .changed
            .wait_while(raised, |raised| !*raised)
            .unwrap_or_else(|e| e.into_inner());
    }

    /// Sleep until the signal is raised, `limit` at most, and lower it.
    fn wait_for(&self, limit: Duration) {
        let raised = self.raised.lock().unwrap_or_else(|e| e.into_inner());
        let (mut raised, _) = self
            .changed
            .wait_timeout_while(raised, limit, |raised| !*raised)
            .unwrap_or_else(|e| e.into_inner());
        *raised = false;
    }
}

/// Give the promise `inner` guards its last state, and wake what waits for
/// it once the lock is free.
fn settle(mut inner: MutexGuard<'_, PromiseInner>, state: PromiseState) {
    inner.state = state;
    let waiters = std::mem::take(&mut inner.waiters);
    let waker = inner.waker.take();
    drop(inner);
    for waiter in waiters {
        waiter.raise();
    }
    if let Some(waker) = waker {
        waker.wake();
    }
}

/// Have `signal` raised when `promise` settles; `false` if it has.
fn notify(promise: &Mutex<PromiseInner>, signal: &Arc<Signal>) -> bool {
    let mut inner = lock(promise).unwrap();
    let pending = matches!(inner.state, PromiseState::Pending);
    if pending {
        inner.waiters.push(signal.clone());
    }
    pending
}

/// Where a wait that polls `promises` stands between polls.
///
/// A poll that advanced its machine is followed by the next at once: a
/// compiled machine gives up the thread after each `await`, finished or
/// not. While the polls change nothing, the wait sleeps in one region at a
/// time, each as long as it has waited so far up to [`Pause::LONGEST`],
/// unless another thread settles a promise.
struct Pause<'a> {
    promises: &'a [ZyntaxPromise],
    deadline: Option<web_time::Instant>,
    #[cfg(not(target_arch = "wasm32"))]
    idle_since: Option<web_time::Instant>,
    /// Made for the first sleep, and with each promise until the wait ends.
    #[cfg(not(target_arch = "wasm32"))]
    signal: Option<Arc<Signal>>,
}

impl<'a> Pause<'a> {
    #[cfg(not(target_arch = "wasm32"))]
    const SHORTEST: Duration = Duration::from_millis(1);
    #[cfg(not(target_arch = "wasm32"))]
    const LONGEST: Duration = Duration::from_millis(100);

    fn new(promises: &'a [ZyntaxPromise], deadline: Option<web_time::Instant>) -> Self {
        Self {
            promises,
            deadline,
            #[cfg(not(target_arch = "wasm32"))]
            idle_since: None,
            #[cfg(not(target_arch = "wasm32"))]
            signal: None,
        }
    }

    /// Between one poll of every pending promise, in which `advanced` says
    /// whether a machine did, and the next.
    #[cfg(not(target_arch = "wasm32"))]
    fn before_next(&mut self, advanced: bool) {
        if advanced {
            self.idle_since = None;
            return yield_now();
        }
        let now = web_time::Instant::now();
        let waited = now - *self.idle_since.get_or_insert(now);
        if waited < Self::SHORTEST {
            return yield_now();
        }
        let mut sleep = waited.min(Self::LONGEST);
        if let Some(deadline) = self.deadline {
            sleep = sleep.min(deadline.saturating_duration_since(now));
        }
        let signal = self.signal.get_or_insert_with(|| {
            let signal = Arc::<Signal>::default();
            for promise in self.promises {
                // One settled since its poll ends the sleep at once.
                if !notify(&promise.state, &signal) {
                    signal.raise();
                }
            }
            signal
        });
        zyntax_compiler::host_heap::blocking(|| signal.wait_for(sleep));
    }

    /// The event loop that settles promises runs when the program returns
    /// to it, and the thread cannot sleep.
    #[cfg(target_arch = "wasm32")]
    fn before_next(&mut self, _advanced: bool) {
        let _ = (self.promises, self.deadline);
        yield_now();
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl Drop for Pause<'_> {
    fn drop(&mut self) {
        let Some(signal) = &self.signal else {
            return;
        };
        for promise in self.promises {
            if let Ok(mut inner) = lock(&promise.state) {
                inner.waiters.retain(|w| !Arc::ptr_eq(w, signal));
            }
        }
    }
}

// SAFETY: Promise state is protected by mutex
unsafe impl Send for PromiseInner {}
unsafe impl Sync for PromiseInner {}

/// The state of a promise
#[derive(Debug, Clone)]
pub enum PromiseState {
    /// The operation is still in progress
    Pending,
    /// The operation completed with a value
    Ready(ZyntaxValue),
    /// The operation failed with an error
    Failed(String),
    /// The operation was cancelled
    Cancelled,
}

/// The state machine and poll function of the promise an async entry
/// returned, `{state_machine @0, poll_fn @8}`, and the 16 bytes released:
/// the entry mallocs them only to hand the pair back. The state machine is
/// a separate allocation and stays.
///
/// # Safety
/// `promise` is null or a promise an async entry returned, read once.
unsafe fn take_promise(promise: *mut u8) -> (*mut u8, *const u8) {
    if promise.is_null() {
        return (std::ptr::null_mut(), std::ptr::null());
    }
    unsafe {
        let state_machine = *(promise as *const *mut u8);
        let poll_fn = *(promise.add(8) as *const *const u8);
        crate::effect_runtime::free_handler_state(promise);
        (state_machine, poll_fn)
    }
}

/// Global task ID counter for promise wakers
static NEXT_TASK_ID: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

impl ZyntaxPromise {
    /// Create a new promise for an async function call
    fn new(func_ptr: *const u8, args: Vec<DynamicValue>) -> Self {
        let task_id = NEXT_TASK_ID.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        Self {
            state: Arc::new(Mutex::new(PromiseInner {
                init_fn: func_ptr,
                poll_fn: None,
                args,
                state: PromiseState::Pending,
                state_machine: None,
                boxed: false,
                held: None,
                ready_queue: Arc::new(Mutex::new(std::collections::VecDeque::new())),
                task_id,
                poll_count: 0,
                waker: None,
                waiters: Vec::new(),
                owner_thread: std::thread::current().id(),
            })),
        }
    }

    /// Create a promise from a function that returns `*Promise<T>`
    ///
    /// The new Promise-based async ABI:
    /// - `async fn foo(x: i32) -> i32` compiles to `fn foo(x: i32) -> *Promise<i32>`
    /// - Promise is a struct on the stack: `{state_machine: *mut u8, poll_fn: fn(*mut u8) -> i64}`
    /// - Calling the function allocates state machine and returns pointer to Promise
    ///
    /// Uses the provided signature to properly invoke the function with the correct
    /// number and types of arguments.
    pub unsafe fn from_async_call(
        func_ptr: *const u8,
        args: Vec<DynamicValue>,
        signature: &NativeSignature,
    ) -> Self {
        let task_id = NEXT_TASK_ID.fetch_add(1, std::sync::atomic::Ordering::SeqCst);

        // Call the function to get the Promise pointer using signature-based dynamic dispatch
        // Promise layout at pointer: offset 0 = state_machine (8 bytes), offset 8 = poll_fn (8 bytes)
        let (state_machine, poll_fn) = unsafe {
            let promise_ptr: *const u8 = call_with_signature(func_ptr, &args, signature);
            take_promise(promise_ptr as *mut u8)
        };
        Self::of_machine(func_ptr, args, task_id, state_machine, poll_fn)
    }

    /// The promise an async function's entry returned, which the caller
    /// made the call for itself; the 16 bytes go, as they do for
    /// [`Self::from_async_call`].
    ///
    /// # Safety
    /// `promise` is null or what an async entry returned, not yet adopted.
    pub unsafe fn adopt(promise: *mut u8) -> Self {
        let task_id = NEXT_TASK_ID.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let (state_machine, poll_fn) = unsafe { take_promise(promise) };
        Self::of_machine(
            std::ptr::null(),
            Vec::new(),
            task_id,
            state_machine,
            poll_fn,
        )
    }

    fn of_machine(
        func_ptr: *const u8,
        args: Vec<DynamicValue>,
        task_id: usize,
        state_machine: *mut u8,
        poll_fn: *const u8,
    ) -> Self {
        Self {
            state: Arc::new(Mutex::new(PromiseInner {
                init_fn: func_ptr, // Keep for reference
                poll_fn: if poll_fn.is_null() {
                    None
                } else {
                    Some(poll_fn)
                },
                args,
                state: PromiseState::Pending,
                state_machine: if state_machine.is_null() {
                    None
                } else {
                    Some(state_machine)
                },
                boxed: false,
                held: (!state_machine.is_null())
                    .then(|| zyntax_compiler::host_heap::Hold::new(state_machine)),
                ready_queue: Arc::new(Mutex::new(std::collections::VecDeque::new())),
                task_id,
                poll_count: 0,
                waker: None,
                waiters: Vec::new(),
                owner_thread: std::thread::current().id(),
            })),
        }
    }

    /// Create a new promise with separate constructor and poll functions
    ///
    /// This follows the legacy Zyntax async ABI where:
    /// - `init_fn`: `{fn}_new(params...) -> *mut StateMachine` - constructor
    /// - `poll_fn`: `async_wrapper(self: *StateMachine, cx: *Context) -> Poll` - poll function
    ///
    /// See `crates/compiler/src/async_support.rs` for the full async ABI.
    pub fn with_poll_fn(init_fn: *const u8, poll_fn: *const u8, args: Vec<DynamicValue>) -> Self {
        let task_id = NEXT_TASK_ID.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        Self {
            state: Arc::new(Mutex::new(PromiseInner {
                init_fn,
                poll_fn: Some(poll_fn),
                args,
                state: PromiseState::Pending,
                state_machine: None,
                boxed: false,
                held: None,
                ready_queue: Arc::new(Mutex::new(std::collections::VecDeque::new())),
                task_id,
                poll_count: 0,
                waker: None,
                waiters: Vec::new(),
                owner_thread: std::thread::current().id(),
            })),
        }
    }

    /// Set the poll function for this promise
    ///
    /// Call this before polling if the promise was created with just an init function.
    pub fn set_poll_fn(&self, poll_fn: *const u8) {
        let mut inner = lock(&self.state).unwrap();
        inner.poll_fn = Some(poll_fn);
    }

    /// Poll the promise for completion
    ///
    /// Returns the current state without blocking.
    ///
    /// # Async ABI
    ///
    /// Zyntax async functions follow this ABI:
    /// 1. `init_fn(args...) -> *mut StateMachine` - Creates the state machine
    /// 2. `poll_fn(state_machine: *mut u8, waker_data: *const u8) -> AsyncPollResult`
    ///
    /// The poll function advances the state machine until it yields or completes.
    pub fn poll(&self) -> PromiseState {
        self.advance().0
    }

    /// [`Self::poll`], and whether the promise settled or its machine
    /// advanced. A machine that `poll` allocated advanced if its bytes
    /// changed. One that an entry made does so after each `await`, unless
    /// the poll ended at a wait for something outside the program.
    fn advance(&self) -> (PromiseState, bool) {
        let mut inner = lock(&self.state).unwrap();

        // If already complete or cancelled, return the state
        match &inner.state {
            PromiseState::Ready(_) | PromiseState::Failed(_) | PromiseState::Cancelled => {
                return (inner.state.clone(), true);
            }
            PromiseState::Pending => {}
        }

        inner.poll_count += 1;
        let settle = |inner: MutexGuard<'_, PromiseInner>, state: PromiseState| {
            settle(inner, state.clone());
            (state, true)
        };

        // Try to advance the state machine
        if let Some(state_machine) = inner.state_machine {
            if let Some(poll_fn) = inner.poll_fn {
                unsafe {
                    // Call the poll function on the state machine
                    // New ABI: poll(state_machine: *mut u8) -> i64
                    // Return value: 0 = Pending, a code of `krio_async_ready` =
                    // Ready(value), any other negative = Failed

                    // Drive the state machine one step. Under the cooperative
                    // executor the host bridges park a timer and return, so
                    // this poll advances to the next suspension (Pending) or
                    // to completion (non-zero); it never runs the whole task
                    // inline. Completion of a parked task happens later via
                    // `resolve_future` in the executor's timer loop.
                    let f: extern "C" fn(*mut u8) -> i64 = std::mem::transmute(poll_fn);
                    let bytes = || (state_machine as *const MachineBox).read_unaligned();
                    let before = inner.boxed.then(bytes);
                    let waits = zyntax_compiler::zrtl::outside_waits();
                    let result = f(state_machine);

                    match crate::host_futures::polled(result) {
                        None => {
                            let advanced = match before {
                                Some(before) => before != bytes(),
                                None => waits == zyntax_compiler::zrtl::outside_waits(),
                            };
                            (PromiseState::Pending, advanced)
                        }
                        Some(_) if result < 0 && result != crate::host_futures::SET_ASIDE => {
                            let why = format!("Async operation failed with code {result}");
                            settle(inner, PromiseState::Failed(why))
                        }
                        Some(value) => settle(inner, PromiseState::Ready(ZyntaxValue::Int(value))),
                    }
                }
            } else {
                // No poll function available, mark as complete with void
                // This handles sync functions wrapped as async
                settle(inner, PromiseState::Ready(ZyntaxValue::Void))
            }
        } else {
            // Initialize the state machine on first poll
            // Initialize state machine on first poll (legacy path)
            unsafe {
                // The init function creates the state machine and returns a pointer to it.
                // ABI: init_fn(args...) -> *mut StateMachine
                //
                // For Zyntax async functions, the constructor takes the same parameters
                // as the original async function and returns a state machine struct.

                if inner.init_fn.is_null() {
                    let why = "Null async function pointer".to_string();
                    return settle(inner, PromiseState::Failed(why));
                }

                // Call the init function with the provided arguments
                // The state machine struct is returned by value (as a struct), not as a pointer
                // For Cranelift, structs are returned via pointer in the first hidden argument
                // We'll allocate space and pass the pointer
                let state_machine: *mut u8 = match inner.args.len() {
                    0 => {
                        // No arguments - allocate state machine on stack and call init()
                        // Allocate a fixed-size buffer for the state machine (state: u32 + local_x: i32 = 8 bytes)
                        let buffer = Box::into_raw(Box::<MachineBox>::new([0u8; 64])) as *mut u8;
                        let f: extern "C" fn(*mut u8) = std::mem::transmute(inner.init_fn);
                        f(buffer);
                        buffer
                    }
                    1 => {
                        // Single argument (common case: async fn foo(x: i32) ...)
                        // Allocate space for state machine, pass it as first arg (sret), original arg as second
                        let arg0 = inner.args[0]
                            .get_i32()
                            .map(|i| i as i64)
                            .or_else(|| inner.args[0].get_i64())
                            .unwrap_or(0i64);
                        let buffer = Box::into_raw(Box::<MachineBox>::new([0u8; 64])) as *mut u8;
                        let f: extern "C" fn(*mut u8, i64) = std::mem::transmute(inner.init_fn);
                        f(buffer, arg0);
                        buffer
                    }
                    _ => {
                        // Multiple arguments not yet supported
                        let why = format!(
                            "Async functions with {} arguments not yet supported",
                            inner.args.len()
                        );
                        return settle(inner, PromiseState::Failed(why));
                    }
                };

                if state_machine.is_null() {
                    let why = "Failed to create async state machine".to_string();
                    return settle(inner, PromiseState::Failed(why));
                }

                inner.state_machine = Some(state_machine);
                inner.held = Some(zyntax_compiler::host_heap::Hold::new(state_machine));
                inner.boxed = true;

                // The async ABI in Zyntax generates two functions:
                // 1. Constructor: `{fn}_new(params...) -> StateMachine` (init_fn)
                // 2. Poll: `{fn}_poll(self: *StateMachine, cx: *Context) -> i64`
                //    where 0 = Pending, non-zero = Ready(value)
                (PromiseState::Pending, true)
            }
        }
    }

    /// Poll with a maximum number of iterations
    ///
    /// This is useful for avoiding infinite loops when the async function
    /// might be stuck or taking too long.
    pub fn poll_with_limit(&self, max_polls: usize) -> PromiseState {
        let inner = lock(&self.state).unwrap();
        if inner.poll_count >= max_polls {
            let why = format!("Async operation timed out after {max_polls} polls");
            let state = PromiseState::Failed(why);
            settle(inner, state.clone());
            return state;
        }
        drop(inner);
        self.poll()
    }

    /// Block until the promise completes and return the result
    pub fn await_result<T: FromZyntax>(&self) -> RuntimeResult<T> {
        let mut pause = Pause::new(std::slice::from_ref(self), None);
        loop {
            let (state, advanced) = self.advance();
            match state {
                PromiseState::Pending => pause.before_next(advanced),
                PromiseState::Ready(value) => {
                    return T::from_zyntax(value).map_err(RuntimeError::from);
                }
                PromiseState::Failed(err) => {
                    return Err(RuntimeError::Promise(err));
                }
                PromiseState::Cancelled => {
                    return Err(RuntimeError::Promise("Promise was cancelled".to_string()));
                }
            }
        }
    }

    /// Block until the promise completes and return the raw value.
    /// Cooperatively drives the shared timer queue (native); on wasm the
    /// JS event loop drives resolution, so it just spins on `poll()`.
    pub fn await_raw(&self) -> RuntimeResult<ZyntaxValue> {
        #[cfg(not(target_arch = "wasm32"))]
        {
            drive_until(std::slice::from_ref(self), None, |ps| ps[0].is_complete());
        }
        #[cfg(target_arch = "wasm32")]
        loop {
            if !matches!(self.poll(), PromiseState::Pending) {
                break;
            }
            std::thread::yield_now();
        }
        match self.state() {
            PromiseState::Ready(value) => Ok(value),
            PromiseState::Failed(err) => Err(RuntimeError::Promise(err)),
            PromiseState::Cancelled => {
                Err(RuntimeError::Promise("Promise was cancelled".to_string()))
            }
            PromiseState::Pending => {
                Err(RuntimeError::Promise("Task did not complete".to_string()))
            }
        }
    }

    /// Check if the promise is complete
    pub fn is_complete(&self) -> bool {
        let inner = lock(&self.state).unwrap();
        !matches!(inner.state, PromiseState::Pending)
    }

    /// Check if the promise is pending
    pub fn is_pending(&self) -> bool {
        let inner = lock(&self.state).unwrap();
        matches!(inner.state, PromiseState::Pending)
    }

    /// Check if the promise was cancelled
    pub fn is_cancelled(&self) -> bool {
        let inner = lock(&self.state).unwrap();
        matches!(inner.state, PromiseState::Cancelled)
    }

    /// Cancel the promise
    ///
    /// Returns `true` if the promise was successfully cancelled (was pending),
    /// `false` if the promise was already complete or cancelled.
    ///
    /// Once cancelled, any subsequent polls will return `PromiseState::Cancelled`.
    /// Any code waiting on this promise will receive a cancellation error.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// let promise = runtime.call_async("slow_task", &[])?;
    ///
    /// // Cancel if taking too long
    /// std::thread::sleep(std::time::Duration::from_secs(1));
    /// if promise.is_pending() {
    ///     promise.cancel();
    /// }
    /// ```
    pub fn cancel(&self) -> bool {
        let inner = lock(&self.state).unwrap();
        if matches!(inner.state, PromiseState::Pending) {
            settle(inner, PromiseState::Cancelled);
            true
        } else {
            false
        }
    }

    /// Get the current state without polling
    pub fn state(&self) -> PromiseState {
        lock(&self.state).unwrap().state.clone()
    }

    /// Block until the promise completes with a timeout.
    ///
    /// Returns `Err` if the timeout is exceeded. On timeout the task is
    /// cancelled and its parked future/timer torn down so the executor
    /// stops driving it.
    pub fn await_with_timeout(&self, timeout: std::time::Duration) -> RuntimeResult<ZyntaxValue> {
        #[cfg(not(target_arch = "wasm32"))]
        {
            let deadline = web_time::Instant::now() + timeout;
            let completed = drive_until(std::slice::from_ref(self), Some(deadline), |ps| {
                ps[0].is_complete()
            });
            if !completed {
                self.cancel();
                crate::host_futures::deregister_task(0);
                return Err(RuntimeError::Promise(format!(
                    "Async operation timed out after {:?}",
                    timeout
                )));
            }
        }
        #[cfg(target_arch = "wasm32")]
        {
            let start = web_time::Instant::now();
            loop {
                if start.elapsed() > timeout {
                    return Err(RuntimeError::Promise(format!(
                        "Async operation timed out after {:?}",
                        timeout
                    )));
                }
                if !matches!(self.poll(), PromiseState::Pending) {
                    break;
                }
                std::thread::yield_now();
            }
        }
        match self.state() {
            PromiseState::Ready(value) => Ok(value),
            PromiseState::Failed(err) => Err(RuntimeError::Promise(err)),
            PromiseState::Cancelled => {
                Err(RuntimeError::Promise("Promise was cancelled".to_string()))
            }
            PromiseState::Pending => {
                Err(RuntimeError::Promise("Task did not complete".to_string()))
            }
        }
    }

    /// Get the number of times this promise has been polled
    pub fn poll_count(&self) -> usize {
        lock(&self.state).unwrap().poll_count
    }

    /// Chain another operation to run when this promise completes
    pub fn then<F>(&self, f: F) -> ZyntaxPromise
    where
        F: FnOnce(ZyntaxValue) -> ZyntaxValue + Send + 'static,
    {
        let source = self.state.clone();
        let task_id = NEXT_TASK_ID.fetch_add(1, std::sync::atomic::Ordering::SeqCst);

        // Create a new promise that depends on this one
        let new_promise = ZyntaxPromise {
            state: Arc::new(Mutex::new(PromiseInner {
                init_fn: std::ptr::null(),
                poll_fn: None,
                args: vec![],
                state: PromiseState::Pending,
                state_machine: None,
                boxed: false,
                held: None,
                ready_queue: Arc::new(Mutex::new(std::collections::VecDeque::new())),
                task_id,
                poll_count: 0,
                waker: None,
                waiters: Vec::new(),
                owner_thread: std::thread::current().id(),
            })),
        };

        when_settled(source, new_promise.state.clone(), |settled| match settled {
            PromiseState::Ready(value) => PromiseState::Ready(f(value)),
            other => other,
        });

        new_promise
    }

    /// Handle errors from this promise
    pub fn catch<F>(&self, f: F) -> ZyntaxPromise
    where
        F: FnOnce(String) -> ZyntaxValue + Send + 'static,
    {
        let source = self.state.clone();
        let task_id = NEXT_TASK_ID.fetch_add(1, std::sync::atomic::Ordering::SeqCst);

        let new_promise = ZyntaxPromise {
            state: Arc::new(Mutex::new(PromiseInner {
                init_fn: std::ptr::null(),
                poll_fn: None,
                args: vec![],
                state: PromiseState::Pending,
                state_machine: None,
                boxed: false,
                held: None,
                ready_queue: Arc::new(Mutex::new(std::collections::VecDeque::new())),
                task_id,
                poll_count: 0,
                waker: None,
                waiters: Vec::new(),
                owner_thread: std::thread::current().id(),
            })),
        };

        when_settled(source, new_promise.state.clone(), |settled| match settled {
            PromiseState::Failed(err) => PromiseState::Ready(f(err)),
            // For catch, treat cancellation as an error to recover from
            PromiseState::Cancelled => PromiseState::Ready(f("Promise was cancelled".to_string())),
            other => other,
        });

        new_promise
    }
}

/// Run `f`, which runs program code, on the state `source` settles in, on a
/// thread of its own, and give `target` the state it makes of it. The
/// thread sleeps until then, holds nothing, and stays out of the heap.
fn when_settled(
    source: Arc<Mutex<PromiseInner>>,
    target: Arc<Mutex<PromiseInner>>,
    f: impl FnOnce(PromiseState) -> PromiseState + Send + 'static,
) {
    /// Not inlined, so that all it holds lies below the top of the stack
    /// the thread gave.
    #[inline(never)]
    fn run(
        source: Arc<Mutex<PromiseInner>>,
        target: Arc<Mutex<PromiseInner>>,
        f: impl FnOnce(PromiseState) -> PromiseState,
    ) {
        let settled = lock(&source).unwrap().state.clone();
        let state = f(settled);
        settle(lock(&target).unwrap(), state);
    }
    std::thread::spawn(move || {
        let signal = Arc::default();
        if notify(&source, &signal) {
            signal.wait();
        }
        let _heap = zyntax_compiler::host_heap::ThreadGuard::enter();
        zyntax_compiler::host_heap::attach();
        run(source, target, f);
    });
}

impl Clone for ZyntaxPromise {
    fn clone(&self) -> Self {
        Self {
            state: self.state.clone(),
        }
    }
}

/// Cooperatively drive `promises` (each stamped with its slice index as
/// task id), advancing them via the shared timer queue, until `done`
/// returns true or `deadline` (if any) passes. Returns true if `done` was
/// reached, false on timeout. A task that becomes `Cancelled` mid-drive
/// has its parked futures/timers torn down so the executor stops driving
/// its (now dead) state machine.
///
/// This is the single cooperative core under `await_raw`, `drive_tasks`,
/// the timeout variants, and the `Promise.all`/`Promise.race` combinators.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn drive_until(
    promises: &[ZyntaxPromise],
    deadline: Option<web_time::Instant>,
    mut done: impl FnMut(&[ZyntaxPromise]) -> bool,
) -> bool {
    use crate::host_futures::{
        ResolveOutcome, deregister_task, drive_next_timer_with_task, next_timer_deadline,
        set_current_task_id,
    };

    // Drive one task's poll, stamped with its id and bracketed by its
    // handler-stack segment (so a `with`-block it opens across an await
    // stays isolated from other tasks).
    let poll_task = |i: usize, p: &ZyntaxPromise| {
        set_current_task_id(i as i64);
        let baseline = crate::effect_runtime::task_handler_enter(i as i64);
        let (_, advanced) = p.advance();
        crate::effect_runtime::task_handler_leave(i as i64, baseline);
        advanced
    };

    // Mark any promise whose SM was completed by a NESTED resume (an async
    // handler's `k(v)` drove a parked performer to Ready from inside the
    // executor's drive of the handler). Its top-level poll returned Pending
    // and it has no timer of its own, so the executor would otherwise never
    // finish it — and must NOT re-poll it (the finished SM would re-enter).
    let harvest = |promises: &[ZyntaxPromise]| {
        for p in promises.iter() {
            let inner = lock(&p.state).unwrap();
            if matches!(inner.state, PromiseState::Pending) {
                if let Some(sm) = inner.state_machine {
                    if let Some(v) = crate::host_futures::take_sm_completion(sm) {
                        settle(inner, PromiseState::Ready(ZyntaxValue::Int(v)));
                    }
                }
            }
        }
    };

    // Initial drive: poll each task once (parks its first `await` timer,
    // stamped with its index, or completes synchronously).
    for (i, p) in promises.iter().enumerate() {
        poll_task(i, p);
    }
    harvest(promises);

    let mut pause = Pause::new(promises, deadline);
    loop {
        // Tear down the parking of any newly-cancelled tasks.
        for (i, p) in promises.iter().enumerate() {
            if p.is_cancelled() {
                deregister_task(i as i64);
            }
        }
        harvest(promises);
        if done(promises) {
            return true;
        }
        if let Some(dl) = deadline {
            if web_time::Instant::now() >= dl {
                return false;
            }
        }

        match next_timer_deadline() {
            Some(td) => {
                // If the timeout fires before the next timer, wait it out
                // and report timeout rather than driving past the deadline.
                if let Some(dl) = deadline {
                    if td > dl {
                        let now = web_time::Instant::now();
                        if dl > now {
                            zyntax_compiler::host_heap::blocking(|| std::thread::sleep(dl - now));
                        }
                        return false;
                    }
                }
                if let Some((task_id, ResolveOutcome::Ready(v))) = drive_next_timer_with_task() {
                    if let Some(p) = promises.get(task_id as usize) {
                        let inner = lock(&p.state).unwrap();
                        if matches!(inner.state, PromiseState::Pending) {
                            settle(inner, PromiseState::Ready(ZyntaxValue::Int(v)));
                        }
                    }
                }
            }
            None => {
                // No parked timers, yet a task is unfinished: one that
                // advances by re-polling, or one that waits for something
                // outside. Re-poll the pending ones; the loop's `done` and
                // `deadline` checks end it.
                let mut advanced = false;
                for (i, p) in promises.iter().enumerate() {
                    if p.is_pending() {
                        advanced |= poll_task(i, p);
                    }
                }
                pause.before_next(advanced);
            }
        }
    }
}

/// `Promise.all` completion predicate: done when any child failed
/// (fast-fail) or all children are complete.
fn promise_all_done(ps: &[ZyntaxPromise]) -> bool {
    ps.iter()
        .any(|p| matches!(p.state(), PromiseState::Failed(_)))
        || ps.iter().all(|p| p.is_complete())
}

/// Collect the values of a completed promise group, fast-failing on the
/// first failure / cancellation / unfinished task.
fn collect_all(ps: &[ZyntaxPromise]) -> RuntimeResult<Vec<ZyntaxValue>> {
    let mut values = Vec::with_capacity(ps.len());
    for p in ps {
        match p.state() {
            PromiseState::Ready(v) => values.push(v),
            PromiseState::Failed(e) => return Err(RuntimeError::Promise(e)),
            PromiseState::Cancelled => {
                return Err(RuntimeError::Promise("Promise was cancelled".to_string()));
            }
            PromiseState::Pending => {
                return Err(RuntimeError::Promise("Task did not complete".to_string()));
            }
        }
    }
    Ok(values)
}

/// Drive multiple async tasks cooperatively to completion, interleaving
/// them via the shared timer queue: while one task is parked on its
/// `await` timer, another advances. Returns each task's result in order.
#[cfg(not(target_arch = "wasm32"))]
pub fn drive_tasks(promises: &[ZyntaxPromise]) -> Vec<RuntimeResult<ZyntaxValue>> {
    drive_until(promises, None, |ps| ps.iter().all(|p| p.is_complete()));
    promises
        .iter()
        .map(|p| match p.state() {
            PromiseState::Ready(v) => Ok(v),
            PromiseState::Failed(e) => Err(RuntimeError::Promise(e)),
            PromiseState::Cancelled => {
                Err(RuntimeError::Promise("Promise was cancelled".to_string()))
            }
            PromiseState::Pending => {
                Err(RuntimeError::Promise("Task did not complete".to_string()))
            }
        })
        .collect()
}

/// What one [`HostTask::step`] left the task as.
#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HostTaskStep {
    /// Finished, with the poll function's result word: the result as the
    /// function's type casts it to `i64` (a float by its bits, a pointer by
    /// its address), or 1 for a function that returns nothing.
    Ready(i64),
    /// Waits on a timer of its own, due at this instant.
    Timer(web_time::Instant),
    /// Waits on a future it parked, which the host bridge that took it
    /// resolves.
    Parked,
    /// Waits on nothing it parked: step it again.
    Yield,
}

/// The first id a [`HostTask`] takes: above any slice index `drive_until`
/// stamps, and positive where handler drives are negative.
static NEXT_HOST_TASK_ID: std::sync::atomic::AtomicI64 = std::sync::atomic::AtomicI64::new(1 << 32);

/// A fresh id from the space [`HostTask`] ids and host handler segments
/// share.
pub(crate) fn next_host_task_id() -> i64 {
    NEXT_HOST_TASK_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
}

/// A top-level async task a host's own scheduler steps: each step advances
/// it as far as it goes without waiting, and says what it waits on next, so
/// the host decides when to step it again. It never sleeps the thread.
///
/// A step is stamped with the task's id and bracketed by its handler-stack
/// segment, as `drive_until` brackets each poll. The task's futures,
/// timers and segment are this thread's; step and drop it on the thread
/// that made it. Dropping it before it finishes tears its parking down,
/// as a cancel does.
#[cfg(not(target_arch = "wasm32"))]
pub struct HostTask {
    id: i64,
    promise: ZyntaxPromise,
    started: bool,
    result: Option<i64>,
}

#[cfg(not(target_arch = "wasm32"))]
impl HostTask {
    /// The task of the promise an async function's call returned.
    pub fn new(promise: ZyntaxPromise) -> HostTask {
        HostTask {
            id: next_host_task_id(),
            promise,
            started: false,
            result: None,
        }
    }

    /// The id the task's futures and timers are stamped with.
    pub fn id(&self) -> i64 {
        self.id
    }

    /// Advance the task as far as it goes without waiting.
    pub fn step(&mut self) -> HostTaskStep {
        use crate::host_futures::{current_task_id, set_current_task_id};
        if let Some(value) = self.result {
            return HostTaskStep::Ready(value);
        }
        let previous = current_task_id();
        set_current_task_id(self.id);
        let baseline = crate::effect_runtime::task_handler_enter(self.id);
        let step = self.advance();
        crate::effect_runtime::task_handler_leave(self.id, baseline);
        set_current_task_id(previous);
        if let HostTaskStep::Ready(value) = step {
            self.result = Some(value);
            settle(
                lock(&self.promise.state).unwrap(),
                PromiseState::Ready(ZyntaxValue::Int(value)),
            );
        }
        step
    }

    fn advance(&mut self) -> HostTaskStep {
        use crate::host_futures::{
            resolve_future, take_due_timer, take_sm_completion, task_has_parked, task_next_deadline,
        };
        let (state_machine, poll_fn) = {
            let inner = lock(&self.promise.state).unwrap();
            (inner.state_machine, inner.poll_fn)
        };
        // A promise with no machine is a synchronous function's, finished.
        let (Some(sm), Some(poll_fn)) = (state_machine, poll_fn) else {
            return HostTaskStep::Ready(1);
        };
        // SAFETY: the poll function the entry stored, of the C signature
        // section 6.3 of docs/ASYNC_EFFECTS_FIBERS.md fixes.
        let poll: extern "C" fn(*mut u8) -> i64 = unsafe { std::mem::transmute(poll_fn) };
        let resumed = self.started;
        if resumed {
            // Its due timers resume the machines that parked them. A
            // machine parked on a bridge already saved its next state, so
            // it is only ever resumed through its future, never polled.
            let now = web_time::Instant::now();
            while let Some(handle) = take_due_timer(self.id, now) {
                resolve_future(handle, 0);
            }
        } else {
            self.started = true;
            if let Some(value) = crate::host_futures::polled(poll(sm)) {
                return HostTaskStep::Ready(value);
            }
        }
        // Finished by a resolve or a nested resume, so not polled again.
        if let Some(value) = take_sm_completion(sm) {
            return HostTaskStep::Ready(value);
        }
        // With nothing of its own parked, the machine is polled: what it
        // awaited finished under a resolve, or it advances by polling.
        if resumed && !task_has_parked(self.id) {
            if let Some(value) = crate::host_futures::polled(poll(sm)) {
                return HostTaskStep::Ready(value);
            }
            if let Some(value) = take_sm_completion(sm) {
                return HostTaskStep::Ready(value);
            }
        }
        match task_next_deadline(self.id) {
            Some(deadline) => HostTaskStep::Timer(deadline),
            None if task_has_parked(self.id) => HostTaskStep::Parked,
            None => HostTaskStep::Yield,
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl Drop for HostTask {
    fn drop(&mut self) {
        if self.result.is_some() {
            return;
        }
        let inner = lock(&self.promise.state).unwrap();
        if std::thread::current().id() != inner.owner_thread {
            return;
        }
        crate::host_futures::deregister_task(self.id);
        settle(inner, PromiseState::Cancelled);
    }
}

// ============================================================================
// Promise Combinators (Promise.all, Promise.race, etc.)
// ============================================================================

/// Result of awaiting multiple promises in parallel
///
/// Similar to JavaScript's `Promise.all()`, this collects the results of
/// multiple async operations that run concurrently.
#[derive(Debug, Clone)]
pub enum PromiseAllState {
    /// All promises are still pending or some are in progress
    Pending,
    /// All promises completed successfully with their values (in order)
    AllReady(Vec<ZyntaxValue>),
    /// At least one promise failed (first failure encountered)
    Failed(String),
}

/// Await multiple promises in parallel, similar to JavaScript's `Promise.all()`
///
/// This polls all promises concurrently and resolves when ALL promises complete.
/// If any promise fails, the entire operation fails with the first error.
///
/// # Example
///
/// ```rust,ignore
/// use zyntax_embed::{ZyntaxRuntime, ZyntaxValue, PromiseAll};
///
/// // Create multiple async calls
/// let promises = vec![
///     runtime.call_async("compute", &[ZyntaxValue::Int(1)])?,
///     runtime.call_async("compute", &[ZyntaxValue::Int(2)])?,
///     runtime.call_async("compute", &[ZyntaxValue::Int(3)])?,
/// ];
///
/// // Wait for all to complete
/// let mut all = PromiseAll::new(promises);
/// let results = all.await_all()?;
/// // results = [result1, result2, result3]
/// ```
pub struct PromiseAll {
    promises: Vec<ZyntaxPromise>,
    poll_count: usize,
}

impl PromiseAll {
    /// Create a new PromiseAll from a vector of promises
    pub fn new(promises: Vec<ZyntaxPromise>) -> Self {
        Self {
            promises,
            poll_count: 0,
        }
    }

    /// Create a PromiseAll from an iterator of promises
    pub fn from_iter<I: IntoIterator<Item = ZyntaxPromise>>(iter: I) -> Self {
        Self::new(iter.into_iter().collect())
    }

    /// Poll all promises once, advancing each state machine
    ///
    /// Returns the combined state of all promises.
    pub fn poll(&mut self) -> PromiseAllState {
        self.poll_count += 1;

        let mut all_ready = true;
        let mut results = Vec::with_capacity(self.promises.len());

        for promise in &self.promises {
            match promise.poll() {
                PromiseState::Pending => {
                    all_ready = false;
                    results.push(ZyntaxValue::Void); // Placeholder
                }
                PromiseState::Ready(value) => {
                    results.push(value);
                }
                PromiseState::Failed(err) => {
                    // Fast-fail on first error
                    return PromiseAllState::Failed(err);
                }
                PromiseState::Cancelled => {
                    // Fast-fail on cancellation
                    return PromiseAllState::Failed("Promise was cancelled".to_string());
                }
            }
        }

        if all_ready {
            PromiseAllState::AllReady(results)
        } else {
            PromiseAllState::Pending
        }
    }

    /// Poll with a maximum number of iterations per promise
    pub fn poll_with_limit(&mut self, max_polls: usize) -> PromiseAllState {
        if self.poll_count >= max_polls {
            return PromiseAllState::Failed(format!(
                "PromiseAll timed out after {} polls",
                max_polls
            ));
        }
        self.poll()
    }

    /// Block until all promises complete
    ///
    /// Returns all results in order, or the first error encountered.
    pub fn await_all(&mut self) -> RuntimeResult<Vec<ZyntaxValue>> {
        #[cfg(not(target_arch = "wasm32"))]
        drive_until(&self.promises, None, promise_all_done);
        #[cfg(target_arch = "wasm32")]
        loop {
            match self.poll() {
                PromiseAllState::Pending => std::thread::yield_now(),
                PromiseAllState::AllReady(values) => return Ok(values),
                PromiseAllState::Failed(err) => return Err(RuntimeError::Promise(err)),
            }
        }
        collect_all(&self.promises)
    }

    /// Block until all promises complete with a timeout (drives all
    /// children cooperatively; concurrent, not one-after-the-other).
    pub fn await_all_with_timeout(
        &mut self,
        timeout: std::time::Duration,
    ) -> RuntimeResult<Vec<ZyntaxValue>> {
        #[cfg(not(target_arch = "wasm32"))]
        {
            let deadline = web_time::Instant::now() + timeout;
            let done = drive_until(&self.promises, Some(deadline), promise_all_done);
            if !done {
                for (i, p) in self.promises.iter().enumerate() {
                    if p.cancel() {
                        crate::host_futures::deregister_task(i as i64);
                    }
                }
                return Err(RuntimeError::Promise(format!(
                    "PromiseAll timed out after {:?}",
                    timeout
                )));
            }
        }
        #[cfg(target_arch = "wasm32")]
        {
            let start = web_time::Instant::now();
            loop {
                if start.elapsed() > timeout {
                    return Err(RuntimeError::Promise(format!(
                        "PromiseAll timed out after {:?}",
                        timeout
                    )));
                }
                match self.poll() {
                    PromiseAllState::Pending => std::thread::yield_now(),
                    PromiseAllState::AllReady(values) => return Ok(values),
                    PromiseAllState::Failed(err) => return Err(RuntimeError::Promise(err)),
                }
            }
        }
        collect_all(&self.promises)
    }

    /// Get the number of promises in this group
    pub fn len(&self) -> usize {
        self.promises.len()
    }

    /// Check if this group is empty
    pub fn is_empty(&self) -> bool {
        self.promises.is_empty()
    }

    /// Get the total poll count
    pub fn poll_count(&self) -> usize {
        self.poll_count
    }

    /// Check if all promises are complete (without polling)
    pub fn is_complete(&self) -> bool {
        self.promises.iter().all(|p| p.is_complete())
    }
}

/// Await the first promise to complete, similar to JavaScript's `Promise.race()`
///
/// This polls all promises concurrently and resolves as soon as ANY promise completes
/// (either successfully or with an error).
///
/// # Example
///
/// ```rust,ignore
/// use zyntax_embed::{ZyntaxRuntime, ZyntaxValue, PromiseRace};
///
/// let promises = vec![
///     runtime.call_async("slow_task", &[])?,
///     runtime.call_async("fast_task", &[])?,
/// ];
///
/// let mut race = PromiseRace::new(promises);
/// let (index, result) = race.await_first()?;
/// // index = index of the first promise to complete
/// // result = the value from that promise
/// ```
pub struct PromiseRace {
    promises: Vec<ZyntaxPromise>,
    poll_count: usize,
}

/// Result of a promise race
#[derive(Debug, Clone)]
pub enum PromiseRaceState {
    /// No promise has completed yet
    Pending,
    /// A promise completed successfully (index, value)
    Winner(usize, ZyntaxValue),
    /// A promise failed (index, error)
    Failed(usize, String),
}

impl PromiseRace {
    /// Create a new PromiseRace from a vector of promises
    pub fn new(promises: Vec<ZyntaxPromise>) -> Self {
        Self {
            promises,
            poll_count: 0,
        }
    }

    /// Poll all promises once, checking for the first completion
    pub fn poll(&mut self) -> PromiseRaceState {
        self.poll_count += 1;
        Self::poll_each(&self.promises).0
    }

    /// Poll the promises up to the first that has settled, and say whether
    /// a machine advanced.
    fn poll_each(promises: &[ZyntaxPromise]) -> (PromiseRaceState, bool) {
        let mut advanced = false;
        for (index, promise) in promises.iter().enumerate() {
            let (state, one) = promise.advance();
            advanced |= one;
            let settled = match state {
                PromiseState::Ready(value) => PromiseRaceState::Winner(index, value),
                PromiseState::Failed(err) => PromiseRaceState::Failed(index, err),
                PromiseState::Cancelled => {
                    PromiseRaceState::Failed(index, "Promise was cancelled".to_string())
                }
                // Continue checking other promises
                PromiseState::Pending => continue,
            };
            return (settled, true);
        }
        (PromiseRaceState::Pending, advanced)
    }

    /// Block until any promise completes, then cancel the losers.
    ///
    /// Returns the index and value of the first promise to complete. The
    /// still-pending promises are cancelled and their parked futures/timers
    /// torn down so the executor stops driving them.
    pub fn await_first(&mut self) -> RuntimeResult<(usize, ZyntaxValue)> {
        #[cfg(not(target_arch = "wasm32"))]
        {
            drive_until(&self.promises, None, |ps| {
                ps.iter().any(|p| !p.is_pending())
            });
            // Cancel the losers (anything still pending) and free their
            // parking.
            for (i, p) in self.promises.iter().enumerate() {
                if p.cancel() {
                    crate::host_futures::deregister_task(i as i64);
                }
            }
            for (index, p) in self.promises.iter().enumerate() {
                match p.state() {
                    PromiseState::Ready(value) => return Ok((index, value)),
                    PromiseState::Failed(err) => {
                        return Err(RuntimeError::Promise(format!(
                            "Promise {index} failed: {err}"
                        )));
                    }
                    _ => {}
                }
            }
            Err(RuntimeError::Promise("No promise completed".to_string()))
        }
        #[cfg(target_arch = "wasm32")]
        loop {
            match self.poll() {
                PromiseRaceState::Pending => std::thread::yield_now(),
                PromiseRaceState::Winner(index, value) => return Ok((index, value)),
                PromiseRaceState::Failed(index, err) => {
                    return Err(RuntimeError::Promise(format!(
                        "Promise {index} failed: {err}"
                    )));
                }
            }
        }
    }

    /// Block until any promise completes with a timeout
    pub fn await_first_with_timeout(
        &mut self,
        timeout: std::time::Duration,
    ) -> RuntimeResult<(usize, ZyntaxValue)> {
        // None for a timeout no clock reaches.
        let deadline = web_time::Instant::now().checked_add(timeout);
        let mut pause = Pause::new(&self.promises, deadline);
        loop {
            if deadline.is_some_and(|deadline| web_time::Instant::now() > deadline) {
                return Err(RuntimeError::Promise(format!(
                    "PromiseRace timed out after {:?}",
                    timeout
                )));
            }
            self.poll_count += 1;
            let (state, advanced) = Self::poll_each(&self.promises);
            match state {
                PromiseRaceState::Pending => pause.before_next(advanced),
                PromiseRaceState::Winner(index, value) => {
                    return Ok((index, value));
                }
                PromiseRaceState::Failed(index, err) => {
                    return Err(RuntimeError::Promise(format!(
                        "Promise {} failed: {}",
                        index, err
                    )));
                }
            }
        }
    }

    /// Get the number of promises in the race
    pub fn len(&self) -> usize {
        self.promises.len()
    }

    /// Check if the race is empty
    pub fn is_empty(&self) -> bool {
        self.promises.is_empty()
    }

    /// Get the total poll count
    pub fn poll_count(&self) -> usize {
        self.poll_count
    }
}

/// Await all promises, collecting both successes and failures
///
/// Similar to JavaScript's `Promise.allSettled()`, this waits for ALL promises
/// to complete regardless of success or failure.
///
/// # Example
///
/// ```rust,ignore
/// use zyntax_embed::{ZyntaxRuntime, ZyntaxValue, PromiseAllSettled, SettledResult};
///
/// let promises = vec![
///     runtime.call_async("might_fail", &[ZyntaxValue::Int(1)])?,
///     runtime.call_async("might_fail", &[ZyntaxValue::Int(2)])?,
/// ];
///
/// let mut settled = PromiseAllSettled::new(promises);
/// let results = settled.await_all();
/// for result in results {
///     match result {
///         SettledResult::Fulfilled(value) => println!("Success: {:?}", value),
///         SettledResult::Rejected(err) => println!("Failed: {}", err),
///     }
/// }
/// ```
pub struct PromiseAllSettled {
    promises: Vec<ZyntaxPromise>,
    poll_count: usize,
}

/// Result for a single promise in allSettled
#[derive(Debug, Clone)]
pub enum SettledResult {
    /// Promise completed successfully
    Fulfilled(ZyntaxValue),
    /// Promise failed with an error
    Rejected(String),
}

impl PromiseAllSettled {
    /// Create a new PromiseAllSettled from a vector of promises
    pub fn new(promises: Vec<ZyntaxPromise>) -> Self {
        Self {
            promises,
            poll_count: 0,
        }
    }

    /// Poll all promises once
    ///
    /// Returns None if any promise is still pending, or Some with all results.
    pub fn poll(&mut self) -> Option<Vec<SettledResult>> {
        self.poll_count += 1;
        Self::poll_each(&self.promises).0
    }

    /// Poll the promises, and say whether a machine of a pending one
    /// advanced.
    fn poll_each(promises: &[ZyntaxPromise]) -> (Option<Vec<SettledResult>>, bool) {
        let mut all_settled = true;
        let mut advanced = false;
        let mut results = Vec::with_capacity(promises.len());

        for promise in promises {
            let (state, one) = promise.advance();
            match state {
                PromiseState::Pending => {
                    all_settled = false;
                    advanced |= one;
                    results.push(SettledResult::Rejected("pending".to_string()));
                    // Placeholder
                }
                PromiseState::Ready(value) => {
                    results.push(SettledResult::Fulfilled(value));
                }
                PromiseState::Failed(err) => {
                    results.push(SettledResult::Rejected(err));
                }
                PromiseState::Cancelled => {
                    results.push(SettledResult::Rejected("Promise was cancelled".to_string()));
                }
            }
        }

        (all_settled.then_some(results), advanced)
    }

    /// Block until all promises settle (complete or fail)
    pub fn await_all(&mut self) -> Vec<SettledResult> {
        let mut pause = Pause::new(&self.promises, None);
        loop {
            self.poll_count += 1;
            let (results, advanced) = Self::poll_each(&self.promises);
            if let Some(results) = results {
                return results;
            }
            pause.before_next(advanced);
        }
    }

    /// Block until all promises settle with a timeout
    pub fn await_all_with_timeout(
        &mut self,
        timeout: std::time::Duration,
    ) -> RuntimeResult<Vec<SettledResult>> {
        // None for a timeout no clock reaches.
        let deadline = web_time::Instant::now().checked_add(timeout);
        let mut pause = Pause::new(&self.promises, deadline);
        loop {
            if deadline.is_some_and(|deadline| web_time::Instant::now() > deadline) {
                return Err(RuntimeError::Promise(format!(
                    "PromiseAllSettled timed out after {:?}",
                    timeout
                )));
            }
            self.poll_count += 1;
            let (results, advanced) = Self::poll_each(&self.promises);
            if let Some(results) = results {
                return Ok(results);
            }
            pause.before_next(advanced);
        }
    }

    /// Get the number of promises
    pub fn len(&self) -> usize {
        self.promises.len()
    }

    /// Check if empty
    pub fn is_empty(&self) -> bool {
        self.promises.is_empty()
    }

    /// Get the total poll count
    pub fn poll_count(&self) -> usize {
        self.poll_count
    }
}

// ============================================================================
// Variadic Function Calling Support
// ============================================================================

/// Implement Rust's Future trait for ZyntaxPromise
impl std::future::Future for ZyntaxPromise {
    type Output = RuntimeResult<ZyntaxValue>;

    fn poll(
        self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Self::Output> {
        let mut state = ZyntaxPromise::poll(&self);
        if matches!(state, PromiseState::Pending) {
            // Another thread may have settled it since.
            let mut inner = lock(&self.state).unwrap();
            inner.waker = Some(cx.waker().clone());
            state = inner.state.clone();
        }
        match state {
            PromiseState::Ready(value) => std::task::Poll::Ready(Ok(value)),
            PromiseState::Failed(err) => std::task::Poll::Ready(Err(RuntimeError::Promise(err))),
            PromiseState::Cancelled => std::task::Poll::Ready(Err(RuntimeError::Promise(
                "Promise was cancelled".to_string(),
            ))),
            PromiseState::Pending => std::task::Poll::Pending,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The wait has no signal yet when another thread settles the promise
    /// between the poll and the first sleep.
    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn a_promise_settled_since_its_poll_ends_the_sleep() {
        let settled = [ZyntaxPromise::new(std::ptr::null(), vec![])];
        assert!(settled[0].cancel());
        let slept = (0..5).map(|_| {
            let mut pause = Pause::new(&settled, None);
            let long_ago = web_time::Instant::now().checked_sub(Pause::LONGEST * 2);
            pause.idle_since = Some(long_ago.expect("a clock past its start"));
            let started = web_time::Instant::now();
            pause.before_next(false);
            started.elapsed()
        });
        let shortest = slept.min().unwrap();
        assert!(shortest < Pause::LONGEST, "{shortest:?}");
    }

    #[test]
    fn test_promise_state() {
        let promise = ZyntaxPromise {
            state: Arc::new(Mutex::new(PromiseInner {
                init_fn: std::ptr::null(),
                poll_fn: None,
                args: vec![],
                state: PromiseState::Ready(ZyntaxValue::Int(42)),
                state_machine: None,
                boxed: false,
                held: None,
                ready_queue: Arc::new(Mutex::new(std::collections::VecDeque::new())),
                task_id: 0,
                poll_count: 0,
                waker: None,
                waiters: Vec::new(),
                owner_thread: std::thread::current().id(),
            })),
        };

        assert!(promise.is_complete());
        assert!(!promise.is_pending());

        match promise.state() {
            PromiseState::Ready(ZyntaxValue::Int(42)) => {}
            _ => panic!("Expected Ready(42)"),
        }
    }

    #[test]
    fn test_promise_then() {
        let promise = ZyntaxPromise {
            state: Arc::new(Mutex::new(PromiseInner {
                init_fn: std::ptr::null(),
                poll_fn: None,
                args: vec![],
                state: PromiseState::Ready(ZyntaxValue::Int(10)),
                state_machine: None,
                boxed: false,
                held: None,
                ready_queue: Arc::new(Mutex::new(std::collections::VecDeque::new())),
                task_id: 0,
                poll_count: 0,
                waker: None,
                waiters: Vec::new(),
                owner_thread: std::thread::current().id(),
            })),
        };

        let chained = promise.then(|v| {
            if let ZyntaxValue::Int(n) = v {
                ZyntaxValue::Int(n * 2)
            } else {
                v
            }
        });

        // Wait for the chain to complete
        std::thread::sleep(std::time::Duration::from_millis(50));

        match chained.state() {
            PromiseState::Ready(ZyntaxValue::Int(20)) => {}
            state => panic!("Expected Ready(20), got {:?}", state),
        }
    }
}
