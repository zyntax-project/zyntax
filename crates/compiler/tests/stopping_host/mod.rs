//! A host's heap whose collector waits for every entered thread, for the
//! tests of what the runtime tells one.
//!
//! It marks conservatively from the stopped threads' stacks and the
//! registered roots, and reclaims the rest. A thread that enters, leaves,
//! begins a wait or ends one is held while a collection runs, as the table
//! allows. Each slot checks that the runtime keeps to the table's rules; a
//! failed check ends the process, which fails the test.
//!
//! The table is process-wide, so a test binary that installs it holds
//! nothing else, and its tests take turns.

#![allow(dead_code)]

use std::collections::{BTreeMap, HashMap};
use std::ffi::c_void;
use std::sync::{Condvar, LazyLock, Mutex, MutexGuard};
use std::thread::ThreadId;
use std::time::{Duration, Instant};

use zyntax_compiler::host_heap::{self, HOST_HEAP_VERSION, HeapKind, HostHeap, SpanReader};

/// How long a collection waits for the threads to stop.
pub const LIMIT: Duration = Duration::from_secs(10);
/// The stack of a thread [`program`] starts.
pub const STACK: usize = 64 << 20;
/// As much of its own stack as such a thread uses.
const USED: usize = 1 << 20;
/// What a reclaimed block is filled with.
const DEAD: u8 = 0xdd;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum State {
    Running,
    /// At a safepoint.
    Parked,
    /// Between `thread_block` and the end of `thread_unblock`.
    Blocked,
}

#[derive(Debug)]
struct Thread {
    name: String,
    top: usize,
    state: State,
    /// The lowest live word of its stack while it is stopped.
    low: usize,
}

struct Block {
    size: usize,
    kind: HeapKind,
    marked: bool,
}

enum Root {
    Range(usize),
    Spans(usize, SpanReader),
}

/// Calls of the slots so far.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Calls {
    pub enter: usize,
    pub leave: usize,
    pub block: usize,
    pub unblock: usize,
    pub safepoint: usize,
}

#[derive(Default)]
struct World {
    threads: HashMap<ThreadId, Thread>,
    /// Threads held in `thread_enter`.
    entering: usize,
    /// Threads the host does not count that wait for the heap's lock.
    outside: usize,
    /// A collection wants the threads to stop, or runs.
    stopping: bool,
    blocks: BTreeMap<usize, Block>,
    roots: BTreeMap<usize, Root>,
    calls: Calls,
    collections: usize,
}

static WORLD: LazyLock<Mutex<World>> = LazyLock::new(Default::default);
static CHANGED: Condvar = Condvar::new();

fn world() -> MutexGuard<'static, World> {
    WORLD.lock().unwrap_or_else(|e| e.into_inner())
}

fn wait(world: MutexGuard<'static, World>) -> MutexGuard<'static, World> {
    CHANGED.wait(world).unwrap_or_else(|e| e.into_inner())
}

fn id() -> ThreadId {
    std::thread::current().id()
}

/// The address of a word in the caller's callee, below all the caller holds
/// in memory.
#[inline(never)]
fn here() -> usize {
    let word = 0u8;
    std::hint::black_box(&word) as *const u8 as usize
}

/// Every slot but `thread_unblock` is for a thread outside a region.
fn check_outside_a_region(w: &World) {
    if let Some(t) = w.threads.get(&id()) {
        assert_ne!(t.state, State::Blocked, "{} is in a region", t.name);
    }
}

/// Stop here, if entered, while a collection wants it.
fn poll(mut w: MutexGuard<'static, World>) -> MutexGuard<'static, World> {
    check_outside_a_region(&w);
    let id = id();
    if !w.threads.contains_key(&id) {
        return w;
    }
    while w.stopping {
        let t = w.threads.get_mut(&id).unwrap();
        t.state = State::Parked;
        t.low = here();
        CHANGED.notify_all();
        w = wait(w);
    }
    w.threads.get_mut(&id).unwrap().state = State::Running;
    w
}

/// A thread the host does not count waits for the heap's own lock, which a
/// collection holds.
fn heap_lock() -> MutexGuard<'static, World> {
    let mut w = poll(world());
    w.outside += 1;
    while w.stopping {
        w = wait(w);
    }
    w.outside -= 1;
    w
}

fn layout(size: usize) -> std::alloc::Layout {
    std::alloc::Layout::from_size_align(size.max(16), 16).unwrap()
}

unsafe extern "C" fn alloc(_cx: *mut c_void, size: usize, kind: HeapKind) -> *mut u8 {
    let mut w = heap_lock();
    let p = unsafe { std::alloc::alloc_zeroed(layout(size)) };
    let marked = false;
    w.blocks.insert(p as usize, Block { size, kind, marked });
    p
}

unsafe extern "C" fn free(_cx: *mut c_void, ptr: *mut u8) {
    let block = heap_lock().blocks.remove(&(ptr as usize));
    if let Some(block) = block {
        unsafe { std::alloc::dealloc(ptr, layout(block.size)) };
    }
}

unsafe extern "C" fn realloc(cx: *mut c_void, ptr: *mut u8, size: usize) -> *mut u8 {
    let (old, kind) = match world().blocks.get(&(ptr as usize)) {
        Some(b) => (b.size, b.kind),
        None => return std::ptr::null_mut(),
    };
    unsafe {
        let fresh = alloc(cx, size, kind);
        std::ptr::copy_nonoverlapping(ptr, fresh, old.min(size));
        free(cx, ptr);
        fresh
    }
}

unsafe extern "C" fn owns(_cx: *mut c_void, ptr: *const u8) -> bool {
    block_at(&world(), ptr as usize).is_some()
}

unsafe extern "C" fn add_root_range(_cx: *mut c_void, start: *const u8, len: usize) {
    heap_lock().roots.insert(start as usize, Root::Range(len));
}

unsafe extern "C" fn add_root_spans(
    _cx: *mut c_void,
    start: *const u8,
    word: usize,
    reader: SpanReader,
) {
    heap_lock()
        .roots
        .insert(start as usize, Root::Spans(word, reader));
}

unsafe extern "C" fn remove_root_range(_cx: *mut c_void, start: *const u8) {
    heap_lock().roots.remove(&(start as usize));
}

unsafe extern "C" fn thread_enter(_cx: *mut c_void, top: *const u8) {
    let mut w = world();
    w.entering += 1;
    CHANGED.notify_all();
    while w.stopping {
        w = wait(w);
    }
    w.entering -= 1;
    w.calls.enter += 1;
    let thread = Thread {
        name: std::thread::current()
            .name()
            .unwrap_or("unnamed")
            .to_string(),
        top: top as usize,
        state: State::Running,
        low: 0,
    };
    let again = w.threads.insert(id(), thread);
    assert!(again.is_none(), "{again:?} entered twice");
    CHANGED.notify_all();
}

unsafe extern "C" fn thread_leave(_cx: *mut c_void) {
    let mut w = world();
    check_outside_a_region(&w);
    let left = w.threads.remove(&id());
    assert!(left.is_some(), "a thread left without having entered");
    w.calls.leave += 1;
    CHANGED.notify_all();
    while w.stopping {
        w = wait(w);
    }
}

unsafe extern "C" fn thread_block(_cx: *mut c_void, stack_low: *const u8) {
    let mut w = world();
    let Some(t) = w.threads.get_mut(&id()) else {
        return;
    };
    assert_eq!(t.state, State::Running, "{} blocked twice", t.name);
    t.state = State::Blocked;
    t.low = stack_low as usize;
    w.calls.block += 1;
    CHANGED.notify_all();
    while w.stopping {
        w = wait(w);
    }
}

unsafe extern "C" fn thread_unblock(_cx: *mut c_void) {
    let mut w = world();
    if !w.threads.contains_key(&id()) {
        return;
    }
    while w.stopping {
        w = wait(w);
    }
    let t = w.threads.get_mut(&id()).unwrap();
    assert_eq!(t.state, State::Blocked, "{} was not blocked", t.name);
    t.state = State::Running;
    w.calls.unblock += 1;
}

unsafe extern "C" fn thread_safepoint(_cx: *mut c_void) {
    poll(world()).calls.safepoint += 1;
}

fn block_at(w: &World, a: usize) -> Option<usize> {
    let (start, block) = w.blocks.range(..=a).next_back()?;
    (a < start + block.size.max(1)).then_some(*start)
}

fn mark(w: &mut World, spans: Vec<(usize, usize)>) {
    let mut work = spans;
    while let Some((lo, hi)) = work.pop() {
        for at in (lo.next_multiple_of(8)..hi & !7).step_by(8) {
            // SAFETY: a stopped thread's stack, a registered root or a block.
            let word = unsafe { std::ptr::read_volatile(at as *const usize) };
            if let Some(start) = block_at(w, word) {
                let block = w.blocks.get_mut(&start).unwrap();
                if !block.marked {
                    block.marked = true;
                    work.push((start, start + block.size));
                }
            }
        }
    }
}

unsafe extern "C" fn add_span(cx: *mut c_void, lo: usize, hi: usize) {
    unsafe { &mut *(cx as *mut Vec<(usize, usize)>) }.push((lo, hi));
}

/// What a collection reads first.
fn roots(w: &World) -> Vec<(usize, usize)> {
    let mut spans = Vec::new();
    for t in w.threads.values() {
        if t.low <= t.top && t.top - t.low < STACK / 2 {
            spans.push((t.low, t.top));
        } else {
            // On a fiber's stack, which is a root of its own.
            spans.push((t.top - USED, t.top));
        }
    }
    for (start, root) in &w.roots {
        match root {
            Root::Range(len) => spans.push((*start, start + len)),
            Root::Spans(word, reader) => unsafe {
                let cx = &mut spans as *mut Vec<(usize, usize)> as *mut c_void;
                reader(*start as *const u8, *word, add_span, cx)
            },
        }
    }
    let held = |(start, b): (&usize, &Block)| {
        (b.kind == HeapKind::Held).then_some((*start, start + b.size))
    };
    spans.extend(w.blocks.iter().filter_map(held));
    spans
}

/// Stop the world, reclaim what nothing reaches and start it again; or say
/// which threads did not stop. From any thread, entered or not.
#[inline(never)]
pub fn collect() -> Result<(), String> {
    let me = id();
    // One collection at a time.
    let mut w = heap_lock();
    w.stopping = true;
    if let Some(t) = w.threads.get_mut(&me) {
        t.state = State::Parked;
        t.low = here();
    }
    let deadline = Instant::now() + LIMIT;
    let result = loop {
        let mut running = w
            .threads
            .values()
            .filter(|t| t.state == State::Running)
            .map(|t| t.name.as_str())
            .peekable();
        if running.peek().is_none() {
            break Ok(());
        }
        let now = Instant::now();
        if now >= deadline {
            break Err(format!("still running: {:?}", running.collect::<Vec<_>>()));
        }
        drop(running);
        w = CHANGED
            .wait_timeout(w, deadline - now)
            .unwrap_or_else(|e| e.into_inner())
            .0;
    };
    if result.is_ok() {
        let spans = roots(&w);
        mark(&mut w, spans);
        w.blocks.retain(|start, block| {
            let keep = std::mem::take(&mut block.marked) || block.kind == HeapKind::Held;
            if !keep {
                // Overwritten and never handed out again, so a wrong one
                // shows wherever it is read.
                unsafe { std::ptr::write_bytes(*start as *mut u8, DEAD, block.size) };
            }
            keep
        });
        w.collections += 1;
    }
    w.stopping = false;
    if let Some(t) = w.threads.get_mut(&me) {
        t.state = State::Running;
    }
    CHANGED.notify_all();
    result
}

/// The table, all of version 3.
pub fn table() -> HostHeap {
    HostHeap {
        version: HOST_HEAP_VERSION,
        size: std::mem::size_of::<HostHeap>() as u32,
        context: std::ptr::null_mut(),
        alloc,
        free,
        realloc,
        owns,
        add_root_range,
        add_root_spans,
        remove_root_range,
        thread_enter,
        thread_leave,
        type_header: None,
        thread_block: Some(thread_block),
        thread_unblock: Some(thread_unblock),
        thread_safepoint: Some(thread_safepoint),
    }
}

/// Take a turn, with the host installed.
pub fn turn() -> MutexGuard<'static, ()> {
    static TURN: Mutex<()> = Mutex::new(());
    static ONCE: std::sync::Once = std::sync::Once::new();
    let turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    ONCE.call_once(|| unsafe { host_heap::install(&table()) }.expect("installs"));
    turn
}

pub fn calls() -> Calls {
    world().calls
}

/// The names of the entered threads.
pub fn entered() -> Vec<String> {
    world().threads.values().map(|t| t.name.clone()).collect()
}

/// Whether the entered thread `name` is between `thread_block` and
/// `thread_unblock`.
pub fn blocked(name: &str) -> bool {
    let w = world();
    let mut threads = w.threads.values();
    threads.any(|t| t.name == name && t.state == State::Blocked)
}

/// Whether a collection waits for the threads to stop, or runs.
pub fn stopping() -> bool {
    world().stopping
}

/// How many roots are registered.
pub fn rooted() -> usize {
    world().roots.len()
}

/// Threads held in `thread_enter`.
pub fn entering() -> usize {
    world().entering
}

/// Uncounted threads that wait for the heap's lock.
pub fn outside() -> usize {
    world().outside
}

/// Whether a block of the heap is at `ptr`.
pub fn is_live(ptr: *const u8) -> bool {
    world().blocks.contains_key(&(ptr as usize))
}

/// The calling thread as one of the host's own, until this drops.
pub struct Mutator;

impl Mutator {
    #[inline(always)]
    pub fn enter() -> Self {
        let top = 0u8;
        unsafe { thread_enter(std::ptr::null_mut(), std::hint::black_box(&top)) };
        Mutator
    }
}

impl Drop for Mutator {
    fn drop(&mut self) {
        unsafe { thread_leave(std::ptr::null_mut()) };
    }
}

/// Map what a collection reads of a thread's own stack while it is on a
/// fiber.
#[inline(never)]
fn map_used() {
    let used = [0u8; USED];
    std::hint::black_box(&used);
}

/// Run `f` on a thread of the host's with `stack` bytes of stack.
pub fn program_on<R: Send + 'static>(
    stack: usize,
    f: impl FnOnce() -> R + Send + 'static,
) -> std::thread::JoinHandle<R> {
    #[inline(never)]
    fn run<R>(f: impl FnOnce() -> R) -> R {
        f()
    }
    std::thread::Builder::new()
        .name("program".into())
        .stack_size(stack)
        .spawn(move || {
            if stack > 2 * USED {
                map_used();
            }
            let _mutator = Mutator::enter();
            run(f)
        })
        .unwrap()
}

pub fn program<R: Send + 'static>(
    f: impl FnOnce() -> R + Send + 'static,
) -> std::thread::JoinHandle<R> {
    program_on(STACK, f)
}

/// Collect over and over until `thread` ends, and give what it returns.
#[track_caller]
pub fn collect_beside<R>(thread: std::thread::JoinHandle<R>) -> R {
    let started = Instant::now();
    while !thread.is_finished() {
        collect().expect("a collection beside the program");
        assert!(started.elapsed() < LIMIT * 12, "the program hangs");
        std::thread::sleep(Duration::from_micros(50));
    }
    match thread.join() {
        Ok(result) => result,
        Err(panic) => std::panic::resume_unwind(panic),
    }
}

/// Wait for `done`, without a part in the heap.
#[track_caller]
pub fn until(what: &str, done: impl Fn() -> bool) {
    let deadline = Instant::now() + LIMIT;
    while !done() {
        assert!(Instant::now() < deadline, "{what} did not happen");
        std::thread::sleep(Duration::from_millis(1));
    }
}

#[repr(C)]
struct Node {
    next: *mut Node,
    tag: usize,
}

/// A list of `len` blocks of the program's heap.
pub fn chain(len: usize, tag: usize) -> *mut u8 {
    let mut head: *mut Node = std::ptr::null_mut();
    for _ in 0..len {
        // In memory, where a collection at the next allocation reads it.
        std::hint::black_box(&head);
        let size = std::mem::size_of::<Node>();
        let node = unsafe { zyntax_compiler::pool_alloc::zyntax_alloc(size) } as *mut Node;
        unsafe { node.write(Node { next: head, tag }) };
        head = node;
    }
    head as *mut u8
}

/// Blocks that nothing refers to.
pub fn garbage() -> Vec<*mut u8> {
    let block = || unsafe { zyntax_compiler::pool_alloc::zyntax_alloc(32) };
    std::iter::repeat_with(block).take(64).collect()
}

/// Whether a collection reclaimed any of `garbage`: a word on a stack may
/// look like the address of one.
pub fn reclaimed(garbage: &[*mut u8]) -> bool {
    garbage.iter().any(|&block| !is_live(block))
}

/// Whether the list at `head` is as [`chain`] made it.
pub fn intact(head: *mut u8, len: usize, tag: usize) -> bool {
    let mut node = head as *mut Node;
    for _ in 0..len {
        if !is_live(node as *const u8) || unsafe { (*node).tag } != tag {
            return false;
        }
        node = unsafe { (*node).next };
    }
    node.is_null()
}
