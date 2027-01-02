//! A conservative mark-sweep collector over the pool's storage.
//!
//! The drop analysis releases an allocation where it can prove nothing
//! else holds it. A value that is stored into a container, captured, or
//! handed to a callee that may keep it falls outside that proof, and
//! without this it stays allocated for the life of the process. This
//! reclaims those: from time to time, everything the pool has handed
//! out that no root reaches goes back on the free lists.
//!
//! ## What it assumes
//!
//! Roots are found conservatively: every aligned word on the native
//! stacks, in the registered global ranges, and in what the fiber
//! runtime holds is taken for a pointer when it lands inside a pool
//! block, and every word of a reached block is followed the same way.
//! An integer that happens to look like an address keeps a block alive
//! a while longer; nothing is ever freed while a word anywhere still
//! names it. A pointer just past a block's end names the block after
//! it, not the block: compiled code keeps a buffer's base live for as
//! long as it indexes into it, so the end alone never has to.
//!
//! A reached block is read to the end of its size class, so every
//! word of a block the program has not written must be zero: the pool
//! clears the bytes past a request, and a list clears the capacity it
//! allocates or gains and the slots it vacates. A word left from a
//! block's previous occupant would otherwise keep alive whatever that
//! occupant held.
//!
//! Compiled code keeps every live pointer in a stack slot or a
//! callee-saved register at a call, and a collection only ever starts
//! inside an allocation call, so spilling the callee-saved registers
//! and reading the stack sees them all. Values the interpreter holds in
//! its own registers are not on any stack, so a program that runs
//! interpreted must not turn this on.
//!
//! One mutator thread. Slabs are shared between threads, but the free
//! lists the sweep rebuilds are the collecting thread's, and another
//! thread's stack is never read. The thread that enables the collector
//! is the one it runs on; the first allocation or release from any
//! other thread turns it off. Turning it off also forgets the roots,
//! since they belong to the runtime that registered them; a runtime
//! that enables it again registers its own.
//!
//! ## When it runs
//!
//! Each collection grants a budget of storage: as much as it found
//! live, or a floor below which no collection is worth its time. The
//! pool spends the budget on what it carves from slab space, takes
//! from libc, or hands back out from what the last sweep reclaimed;
//! a block the program itself released and takes again costs nothing,
//! unless the program sees objects die (finalizers, weak entries): then
//! released storage is spent too, and once the budget is used up it is
//! kept from reuse until the collection that is due has run.
//! So a program whose drop analysis releases everything it makes
//! never collects at all, and one that releases nothing collects once
//! per live set's worth of allocation, with the heap held near twice
//! the live set. A slab the sweep finds wholly unreached is set aside
//! whole and carved again under any class, so the sweep costs by the
//! live slabs rather than by every dead block, and storage freed in
//! one size class serves another.
//!
//! Marking a large live set runs on helper threads as well: they only
//! read heap blocks while the mutator waits, and never allocate from the
//! pool or read a stack. `ZYNTAX_GC_THREADS=n` sets how many mark in
//! all, counting the collecting one; safe, it only changes who does the
//! work.
//!
//! `ZYNTAX_DISABLE_GC=1` keeps it off however it was enabled; safe, the
//! program merely leaks what it would have collected. `ZYNTAX_TRACE_GC=1`
//! reports each collection, `=2` what each root range reaches, `=3`
//! which words anchored the most. `ZYNTAX_GC_FLOOR_KB=<n>` sets the heap size
//! below which nothing is collected; a small value collects constantly,
//! which is how a missed root is found. `ZYNTAX_GC_EXPLAIN=1` records
//! which word first reached each block, for [`Marking::why`]; safe,
//! slower.
//!
//! ## Weak references
//!
//! A frontend whose language has weak references keeps them in pool
//! storage the marker must not follow. It registers [`WeakHooks`]: the
//! storage blocks to hold (reached, never read), a trace that marks
//! what that storage holds strongly until nothing new is reached (an
//! ephemeron's value once its key is), and a settle step that may
//! resurrect objects for finalization. A sweeper registered with
//! [`add_weak_sweeper`] then drops what died, before the sweep reuses
//! it; [`add_after_collection`] runs code once the world runs again,
//! which is where finalizers run. With nothing registered a collection
//! runs none of this.
//!
//! The collector is process state, so it is tested from a process of
//! its own: a program that runs under it with the floor lowered, as
//! the Python frontend's pressure test does.

use std::cell::Cell;
use std::collections::hash_map::Entry;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU8, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock};

use crate::pool_alloc;

mod wide;

/// Which collector a runtime runs behind the drop analysis.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Collector {
    /// None: what the analysis cannot prove released stays allocated.
    #[default]
    None,
    /// This module's conservative mark-sweep.
    MarkSweep,
}

/// The least budget a collection grants, and what the first one waits
/// for: small enough to keep a short program's memory small, large
/// enough that a collection sweeps a worthwhile amount against the
/// roots and live set it marks each time.
const MIN_HEAP: usize = 32 << 20;

/// How many times the live set a productive collection grants before
/// the next. Every collection marks the whole live set again, so a
/// program that keeps a large structure while it churns through small
/// ones pays that mark once per budget: twice the live set halves the
/// number of marks for a heap that peaks at three times what it holds.
/// `ZYNTAX_GC_GROWTH=n` overrides it; safe, trades memory for time.
fn growth_default() -> usize {
    static G: OnceLock<usize> = OnceLock::new();
    *G.get_or_init(|| {
        std::env::var("ZYNTAX_GC_GROWTH")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|g| *g >= 1)
            .unwrap_or(2)
    })
}

fn heap_floor() -> usize {
    static FLOOR: OnceLock<usize> = OnceLock::new();
    *FLOOR.get_or_init(|| {
        std::env::var("ZYNTAX_GC_FLOOR_KB")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .map(|kb| kb << 10)
            .unwrap_or(MIN_HEAP)
    })
}

/// Bits in a slab's mark and free maps: one per block, at the most
/// blocks a slab can hold.
const SLAB_BITS: usize = pool_alloc::SLAB_BYTES / 16;
const SLAB_WORDS: usize = SLAB_BITS / 64;

/// Everything the collector knows across collections.
struct Registry {
    /// Base address of every slab the pool has carved.
    slabs: BTreeSet<usize>,
    /// Large blocks by payload address, with their total length.
    large: BTreeMap<usize, usize>,
    /// Memory outside the heap that may hold pointers into it, by
    /// start address: its length, and for memory whose layout its
    /// owner knows, the reader of the spans that can hold a pointer.
    roots: BTreeMap<usize, (usize, Option<RootSpans>)>,
    /// Bytes reached by the last collection.
    live: usize,
    collections: usize,
    /// Threads the last collection marked on.
    mark_threads: usize,
    /// How many times the live set the next budget is: [`MAX_GROWTH`]
    /// after a collection that found little to free in the slabs,
    /// [`growth_default`] after one that found plenty.
    growth: usize,
}

/// The most the budget grows past the live set, in multiples of it.
const MAX_GROWTH: usize = 4;

static ENABLED: AtomicBool = AtomicBool::new(false);
/// Bumped whenever the owner changes, so a thread's cached answer to
/// "am I the owner" is only trusted for the owner it was made for.
static OWNER_GENERATION: AtomicUsize = AtomicUsize::new(0);
static REGISTRY: Mutex<Registry> = Mutex::new(Registry {
    slabs: BTreeSet::new(),
    large: BTreeMap::new(),
    roots: BTreeMap::new(),
    live: 0,
    collections: 0,
    mark_threads: 1,
    growth: 1,
});
/// The thread the collector was enabled on, which is the only one it
/// runs on.
static OWNER: Mutex<Option<std::thread::ThreadId>> = Mutex::new(None);
/// Whether a spent budget starts a collection; [`collect`] runs
/// either way.
static AUTOMATIC: AtomicBool = AtomicBool::new(true);
static WEAK_HOOKS: Mutex<Vec<WeakHooks>> = Mutex::new(Vec::new());
static WEAK_SWEEPERS: Mutex<Vec<fn(&dyn Fn(usize) -> bool)>> = Mutex::new(Vec::new());
static AFTER_COLLECTION: Mutex<Vec<fn()>> = Mutex::new(Vec::new());
/// Weak hooks are registered: when a collection runs is observable.
static CLEARS_DEAD_FRAMES: AtomicBool = AtomicBool::new(false);
/// Whether any registered hooks are [`WeakHooks::visible`].
static DEATHS_VISIBLE: AtomicBool = AtomicBool::new(false);
/// Whether a front end said such hooks are to come; see
/// [`expect_visible_deaths`].
static DEATHS_EXPECTED: AtomicBool = AtomicBool::new(false);

/// What the collector keeps per thread, in one place so a request
/// pays one thread-local access, not one per fact.
#[derive(Clone, Copy)]
struct Local {
    /// Bytes the heap holds: slab space taken and large blocks out.
    heap: usize,
    /// Bytes spent against the budget since the last collection.
    spent: usize,
    /// Bytes the last collection allowed before the next.
    budget: usize,
    /// What `spent` was when the stack was last cleared (see
    /// [`stack_clear_due`]).
    cleared_at: usize,
    collecting: bool,
}

thread_local! {
    static LOCAL: std::cell::Cell<Local> = const {
        std::cell::Cell::new(Local {
            heap: 0,
            spent: 0,
            budget: MIN_HEAP,
            cleared_at: 0,
            collecting: false,
        })
    };
}

#[inline]
fn local() -> Local {
    LOCAL.with(|l| l.get())
}

#[inline]
fn update(f: impl FnOnce(&mut Local)) {
    LOCAL.with(|l| {
        let mut v = l.get();
        f(&mut v);
        l.set(v);
    });
}

fn registry() -> MutexGuard<'static, Registry> {
    REGISTRY.lock().unwrap_or_else(|e| e.into_inner())
}

fn trace() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("ZYNTAX_TRACE_GC").is_some())
}

fn trace_level() -> u8 {
    static LEVEL: OnceLock<u8> = OnceLock::new();
    *LEVEL.get_or_init(|| {
        std::env::var("ZYNTAX_TRACE_GC")
            .ok()
            .and_then(|v| v.parse::<u8>().ok())
            .unwrap_or(0)
    })
}

fn trace_detail() -> bool {
    trace_level() >= 2
}

/// `ZYNTAX_TRACE_GC=3`: each collection also reports what anchored
/// the most bytes, by root word and by the class and offset of the
/// heap word. Marking follows each root word to the end before the
/// next, which is slower and counts everything as reached directly in
/// the summary line; safe otherwise.
fn trace_attribution() -> bool {
    trace_level() >= 3
}

/// `ZYNTAX_GC_EXPLAIN=1`: marking records which word first reached
/// each block, so [`Marking::why`] can answer.
pub fn explaining() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("ZYNTAX_GC_EXPLAIN").is_some())
}

fn disabled_by_env() -> bool {
    static OFF: OnceLock<bool> = OnceLock::new();
    *OFF.get_or_init(|| std::env::var_os("ZYNTAX_DISABLE_GC").is_some())
}

/// Turn the collector on, on this thread. Roots registered before are
/// forgotten: they belonged to whatever enabled it last.
pub fn enable() {
    // With a host's heap the host's collector reclaims, and this one stays off.
    if crate::host_heap::is_installed() {
        #[cfg(unix)]
        crate::immix_heap::claim_owner();
        return;
    }
    if disabled_by_env() {
        return;
    }
    let mut owner = OWNER.lock().unwrap_or_else(|e| e.into_inner());
    if *owner != Some(std::thread::current().id()) {
        *owner = Some(std::thread::current().id());
        OWNER_GENERATION.fetch_add(1, Ordering::SeqCst);
    }
    drop(owner);
    {
        let mut reg = registry();
        reg.roots.clear();
        reg.growth = 1;
    }
    update(|l| {
        l.spent = 0;
        l.budget = heap_floor();
    });
    ENABLED.store(true, Ordering::SeqCst);
    crate::host_heap::root_holds_again();
}

/// Turn the collector off and forget its roots; what is allocated
/// stays allocated.
pub fn disable() {
    ENABLED.store(false, Ordering::SeqCst);
    registry().roots.clear();
}

pub fn is_enabled() -> bool {
    ENABLED.load(Ordering::Relaxed)
}

/// Whether anything collects, so a root registered now is read: this
/// collector, or a host heap's.
#[inline]
pub fn roots_wanted() -> bool {
    is_enabled() || crate::host_heap::is_installed()
}

/// Whether the calling thread is the one the collector belongs to.
fn on_owner_thread() -> bool {
    pool_alloc::with_mutator_mark(owner_by_mark)
}

/// Whether the calling thread is the one the collector belongs to,
/// read from the mark the pool keeps for the thread: the owner
/// generation the thread was last confirmed for, or a value that is
/// none until it is. A thread that is not the owner is never marked,
/// so it asks each time; it asks once, since the answer ends the
/// collector.
#[inline]
pub(crate) fn owner_by_mark(mark: &Cell<usize>) -> bool {
    let generation = OWNER_GENERATION.load(Ordering::Relaxed);
    mark.get() == generation || confirm_owner(mark, generation)
}

#[inline(never)]
fn confirm_owner(mark: &Cell<usize>, generation: usize) -> bool {
    let owner =
        *OWNER.lock().unwrap_or_else(|e| e.into_inner()) == Some(std::thread::current().id());
    if owner {
        mark.set(generation);
    }
    owner
}

/// A slab the pool has just taken from the system.
pub(crate) fn note_slab(slab: usize) {
    registry().slabs.insert(slab);
    note_grown(pool_alloc::SLAB_BYTES);
}

/// A large block the pool has just handed out. Recorded whether or
/// not the collector is on: the registry says what is allocated, and
/// an entry a later collection would find stale is a read of memory
/// that may no longer be mapped.
pub(crate) fn note_large(payload: usize, total: usize) {
    registry().large.insert(payload, total);
    if is_enabled() {
        note_carved(total);
        note_grown(total);
    }
}

/// A large block the program has released itself: its total length,
/// or none for an address that is not a large block of the pool's.
pub(crate) fn forget_large(payload: usize) -> Option<usize> {
    let total = registry().large.remove(&payload)?;
    if is_enabled() && on_owner_thread() {
        update(|l| l.heap = l.heap.saturating_sub(total));
    }
    Some(total)
}

/// The total length of the large block at `payload`, if it is one.
pub(crate) fn large_total(payload: usize) -> Option<usize> {
    registry().large.get(&payload).copied()
}

/// The calling thread uses the pool: whether the collector is on and
/// this is its thread. A second mutator thread has a stack the
/// collector would never read, so it ends the collector.
pub(crate) fn note_thread() -> bool {
    if !is_enabled() {
        return false;
    }
    if on_owner_thread() {
        return true;
    }
    second_thread();
    false
}

/// [`note_thread`] for the pool's release path, given the mark it
/// already has in hand.
#[inline]
pub(crate) fn note_thread_mark(mark: &Cell<usize>) {
    if is_enabled() && !owner_by_mark(mark) {
        second_thread();
    }
}

#[inline(never)]
fn second_thread() {
    disable();
    if trace() {
        eprintln!("[gc] off: the pool is used from a second thread");
    }
}

/// Fresh bytes the pool has handed out, spent against the budget.
pub(crate) fn note_carved(bytes: usize) {
    if !note_thread() {
        return;
    }
    update(|l| l.spent += bytes);
}

/// A reclaimed block handed out again, spent against the budget. Only
/// the collecting thread has any, so there is no thread to check.
#[inline]
pub(crate) fn note_spent(bytes: usize) {
    update(|l| l.spent += bytes);
}

/// Count a block of `bytes` the program released, and say whether it is
/// kept from reuse until the next collection. Where the program sees
/// objects die it waits for collections, so storage that only goes round
/// the free lists has to bring one on too. Elsewhere a released block
/// costs nothing.
#[inline]
pub(crate) fn parks_released(bytes: usize) -> bool {
    DEATHS_VISIBLE.load(Ordering::Relaxed) && spend_released(bytes)
}

#[inline(never)]
fn spend_released(bytes: usize) -> bool {
    note_spent(bytes);
    wants_collection()
}

/// Whether this collector runs and the calling thread is the one it
/// belongs to.
pub fn collecting_here() -> bool {
    #[cfg(unix)]
    if crate::immix_heap::collecting_here() {
        return true;
    }
    is_enabled() && on_owner_thread()
}

/// Memory held outside the heap on the collector's behalf (a fiber's
/// stack), spent against the budget so a program that makes much of it
/// and allocates little in the pool still collects.
pub fn note_external(bytes: usize) {
    if is_enabled() && on_owner_thread() {
        update(|l| l.spent += bytes);
    }
}

/// Fresh bytes the heap has grown by.
pub(crate) fn note_grown(bytes: usize) {
    if !is_enabled() || !on_owner_thread() {
        return;
    }
    update(|l| l.heap += bytes);
}

/// Whether what was spent since the last collection has used up its
/// budget.
pub(crate) fn wants_collection() -> bool {
    if !is_enabled() {
        return false;
    }
    let l = local();
    l.spent >= l.budget && !l.collecting && AUTOMATIC.load(Ordering::Relaxed) && on_owner_thread()
}

/// Whether a spent budget starts a collection. Off, the heap grows
/// until [`collect`] is called or it is turned on again.
pub fn set_automatic(on: bool) {
    #[cfg(unix)]
    crate::immix_heap::set_automatic(on);
    AUTOMATIC.store(on, Ordering::Relaxed);
}

pub fn is_automatic() -> bool {
    AUTOMATIC.load(Ordering::Relaxed)
}

/// Memory outside the heap the collector must read for pointers: a
/// global the program writes, for one.
pub fn add_root_range(ptr: *const u8, len: usize) {
    if len == 0 {
        return;
    }
    if let Some(host) = crate::host_heap::installed() {
        return crate::host_heap::add_root_range(host, ptr, len);
    }
    registry().roots.insert(ptr as usize, (len, None));
}

/// Hands `visit` each span `[lo, hi)` that can hold a pointer, for the
/// root registered at `start`, `len` bytes long. The spans may lie
/// outside that range: the range can describe where they are.
pub type RootSpans = fn(start: *const u8, len: usize, visit: &mut dyn FnMut(usize, usize));

/// [`add_root_range`] for a root its owner knows the layout of: the
/// collector reads the spans `spans` names and nothing else, where
/// bytes a shorter value left behind would read as pointers.
pub fn add_root_range_with(ptr: *const u8, len: usize, spans: RootSpans) {
    if len == 0 {
        return;
    }
    if let Some(host) = crate::host_heap::installed() {
        return crate::host_heap::add_root_spans(host, ptr, len, spans);
    }
    registry().roots.insert(ptr as usize, (len, Some(spans)));
}

/// Forget a range [`add_root_range`] registered, once what it held is
/// gone: an interpreter frame's registers, for one.
pub fn remove_root_range(ptr: *const u8) {
    if let Some(host) = crate::host_heap::installed() {
        return crate::host_heap::remove_root(host, ptr);
    }
    if !is_enabled() {
        return;
    }
    registry().roots.remove(&(ptr as usize));
}

/// What a collection found and did.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Stats {
    pub collections: usize,
    /// Bytes reached by the last collection.
    pub live: usize,
    /// Bytes spent against the budget since the last collection, on
    /// the calling thread: fresh storage, reclaimed blocks handed out
    /// again and, where the program sees objects die, what it released.
    pub allocated: usize,
    /// Threads the last collection marked on, counting the one that
    /// collected.
    pub mark_threads: usize,
}

pub fn stats() -> Stats {
    #[cfg(unix)]
    if crate::immix_heap::active() {
        return crate::immix_heap::stats();
    }
    let allocated = local().spent;
    let r = registry();
    Stats {
        collections: r.collections,
        live: r.live,
        allocated,
        mark_threads: r.mark_threads,
    }
}

/// Marking as a weak-reference hook sees it.
pub trait Marking {
    /// Whether the block `a` lands in is reached. An address the
    /// collector does not manage (a static, an interned box, anything
    /// outside the pool's slabs and large blocks) counts as reached.
    fn is_marked(&self, a: usize) -> bool;
    /// Reach the block `a` lands in, and everything it holds.
    fn mark(&mut self, a: usize);
    /// Under `ZYNTAX_GC_EXPLAIN`, the chain of words by which the block
    /// `a` lands in was reached, from the root: a stack word by the
    /// function whose frame holds it. None otherwise.
    fn why(&self, _a: usize) -> Option<String> {
        None
    }
}

/// A frontend's weak references, as a collection consults them. Each
/// runs on the mutator thread with the world stopped, and must not
/// allocate or free through the pool or run program code.
#[derive(Clone, Copy)]
pub struct WeakHooks {
    /// Before the roots are read: name each storage block holding
    /// weak entries. A named block counts as reached, and its words
    /// are left to `trace`.
    pub hold: fn(&mut dyn FnMut(usize)),
    /// Once marking has drained: mark what held storage keeps
    /// strongly. Called again after anything it marks is followed,
    /// until a round reaches nothing new.
    pub trace: fn(&mut dyn Marking),
    /// Once tracing settles: may mark more, as a finalizer's object is
    /// resurrected for one cycle; tracing then resumes, and this is
    /// called again until it marks nothing.
    pub settle: fn(&mut dyn Marking),
    /// Whether the program sees when an entry dies: a finalizer runs, or
    /// a weak entry it reads goes empty. Not so for storage the runtime
    /// alone takes back.
    pub visible: bool,
}

/// Register weak-reference hooks; idempotent per `hold` function.
pub fn add_weak_hooks(hooks: WeakHooks) {
    let mut all = WEAK_HOOKS.lock().unwrap_or_else(|e| e.into_inner());
    if !all.iter().any(|h| std::ptr::fn_addr_eq(h.hold, hooks.hold)) {
        all.push(hooks);
    }
    CLEARS_DEAD_FRAMES.store(true, Ordering::Relaxed);
    if hooks.visible {
        DEATHS_VISIBLE.store(true, Ordering::Relaxed);
    }
}

/// Say that a program about to be compiled can see its objects die,
/// ahead of the hooks it registers as it runs: code compiled before then,
/// or for another process to run, counts on it too.
pub fn expect_visible_deaths() {
    DEATHS_EXPECTED.store(true, Ordering::Relaxed);
}

/// Whether an allocation nothing reads has to stay in compiled code. A
/// program that sees its objects die can wait for that in a loop, and
/// only what the loop allocates brings on the collection that ends it.
pub fn allocations_are_seen() -> bool {
    DEATHS_EXPECTED.load(Ordering::Relaxed) || DEATHS_VISIBLE.load(Ordering::Relaxed)
}

/// Whether a runtime whose frames leave words behind when they return
/// (an interpreter's native temporaries) clears them: once weak hooks
/// are registered, a stale word read as a root delays a finalizer or
/// keeps a weak entry, which the program can see. Without them it only
/// delays the reuse of storage, and nothing is cleared.
#[inline]
pub fn clears_dead_frames() -> bool {
    CLEARS_DEAD_FRAMES.load(Ordering::Relaxed)
}

/// How many times at most the stack is cleared on one budget.
const CLEARS_PER_BUDGET: usize = 256;

/// Whether an interpreter about to call compiled code zeroes the stack
/// that code's frames will lie in, so a slot a frame has not written yet
/// names nothing an earlier call left there. A stale word costs only when
/// a collection runs, so the clearing goes by what was allocated since the
/// last: a short call that allocates little is not worth one, and a call
/// that runs long enough to collect follows one closely. Each time where
/// the program sees what a stale word keeps, or where a host heap
/// collects by a budget of its own.
#[inline]
pub fn stack_clear_due() -> bool {
    if crate::host_heap::is_installed() {
        return true;
    }
    if !is_enabled() {
        return false;
    }
    if DEATHS_VISIBLE.load(Ordering::Relaxed) {
        return true;
    }
    let l = local();
    // A collection starts the count again, below the last clearing's.
    let due = l
        .spent
        .checked_sub(l.cleared_at)
        .is_none_or(|since| since >= l.budget / CLEARS_PER_BUDGET);
    if due {
        update(|l| l.cleared_at = l.spent);
    }
    due
}

thread_local! {
    /// The lowest stack address a noted frame has reached since the
    /// last [`clear_dead_frames`] below it.
    static DEEPEST_FRAME: Cell<usize> = const { Cell::new(usize::MAX) };
}

/// Note that the caller's frame reaches this deep, for the next
/// [`clear_dead_frames`] of a frame above it.
#[inline]
pub fn note_frame_depth() {
    if clears_dead_frames() {
        note_frame_depth_now();
    }
}

#[inline(never)]
fn note_frame_depth_now() {
    let mark = stack_mark();
    let (lo, hi) = host_stack();
    // A frame on another stack (a fiber's) is not the thread's to clear.
    if (lo..hi).contains(&mark) {
        DEEPEST_FRAME.with(|d| d.set(d.get().min(mark)));
    }
}

/// After a call returns: zero the stack below the caller's frame down
/// to the deepest noted frame, which has returned. A frame that later
/// takes that stack and never writes some slot would otherwise hand the
/// word left there to the collector as a root. The caller's own frame
/// is noted, for the frame above it to clear once it returns.
#[inline]
pub fn clear_dead_frames() {
    if clears_dead_frames() {
        clear_dead_frames_now();
    }
}

#[inline(never)]
fn clear_dead_frames_now() {
    let here = stack_mark();
    let (lo, hi) = host_stack();
    if !(lo..hi).contains(&here) {
        return;
    }
    let low = DEEPEST_FRAME.with(|d| d.replace(here));
    // Every noted mark lies on this stack; the bounds keep one clear
    // short however deep the stack once went, and its last chunk off
    // the guard page.
    if low < here && here - low <= MAX_CLEARED_STACK && low >= lo + STACK_CLEAR_RESERVE {
        clear_stack_chunk(low);
    }
}

/// Before a frame of `bytes` is made below the caller: zero that much
/// stack, which a frame that returned earlier (compiled code, which
/// notes nothing) may have left words in.
#[inline]
pub fn clear_stack_below(bytes: usize) {
    if clears_dead_frames() && bytes > 0 {
        clear_stack_below_now(bytes);
    }
}

#[inline(never)]
fn clear_stack_below_now(bytes: usize) {
    let here = stack_mark();
    let (lo, hi) = host_stack();
    if (lo..hi).contains(&here)
        && bytes <= MAX_CLEARED_STACK
        && here.saturating_sub(bytes) >= lo + STACK_CLEAR_RESERVE
    {
        clear_stack_chunk(here - bytes);
    }
}

thread_local! {
    /// Stack ranges collections do not read, by key: an interpreted
    /// frame's own storage while it waits on a call. Its live values are
    /// rooted exactly through its registers then; the rest of that
    /// storage is temporaries it will not read again.
    static HIDDEN: std::cell::RefCell<Vec<(usize, usize, usize)>> =
        const { std::cell::RefCell::new(Vec::new()) };
    static NEXT_HIDDEN: Cell<usize> = const { Cell::new(0) };
}

/// Leave `lo..hi` of the calling thread's stacks out of collections
/// until [`show_stack`] is called with the key returned. Keyed rather
/// than nested: a fiber switch can end ranges out of order.
pub fn hide_stack(lo: usize, hi: usize) -> usize {
    let key = NEXT_HIDDEN.with(|n| {
        let k = n.get();
        n.set(k.wrapping_add(1));
        k
    });
    HIDDEN.with(|h| h.borrow_mut().push((key, lo, hi)));
    key
}

/// Read again the range [`hide_stack`] returned `key` for.
pub fn show_stack(key: usize) {
    HIDDEN.with(|h| {
        let mut h = h.borrow_mut();
        if let Some(i) = h.iter().rposition(|&(k, _, _)| k == key) {
            h.swap_remove(i);
        }
    });
}

/// The stack `lo..hi` is going, and the frames on it will not end: forget
/// the ranges they hid, as another stack may be made there.
pub fn stack_gone(lo: usize, hi: usize) {
    HIDDEN.with(|h| h.borrow_mut().retain(|&(_, a, b)| a < lo || b > hi));
}

/// `windows` less the hidden ranges.
pub(crate) fn without_hidden(windows: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    let hidden: Vec<(usize, usize)> =
        HIDDEN.with(|h| h.borrow().iter().map(|&(_, lo, hi)| (lo, hi)).collect());
    let mut out = windows;
    for (hlo, hhi) in hidden {
        out = out
            .into_iter()
            .flat_map(|(lo, hi)| {
                if hhi <= lo || hlo >= hi {
                    return vec![(lo, hi)];
                }
                let mut parts = Vec::new();
                if lo < hlo {
                    parts.push((lo, hlo));
                }
                if hhi < hi {
                    parts.push((hhi, hi));
                }
                parts
            })
            .collect();
    }
    out
}

/// An address just below the caller's frame.
#[inline(never)]
pub fn stack_mark() -> usize {
    let word = 0usize;
    std::hint::black_box(&word) as *const usize as usize
}

/// The most stack [`clear_dead_frames`] zeroes at once.
const MAX_CLEARED_STACK: usize = 4 << 20;
/// Stack [`clear_dead_frames`] leaves free below the deepest address it
/// clears to, for its own last chunk.
const STACK_CLEAR_RESERVE: usize = 64 << 10;

/// One chunk of [`clear_dead_frames`], then the next below it. The chunk
/// is read again after the recursive call, so the call is not a tail
/// call and each level keeps a frame of its own.
#[inline(never)]
fn clear_stack_chunk(low: usize) {
    let mut chunk = [0usize; 128];
    std::hint::black_box(&mut chunk);
    if chunk.as_ptr() as usize > low {
        clear_stack_chunk(low);
    }
    std::hint::black_box(&mut chunk);
}

/// Register a weak sweeper; idempotent per function. Every collection
/// calls each, after marking and before the sweep, on the mutator
/// thread with the world stopped, with whether an address is reached
/// (as [`Marking::is_marked`] answers). Running before the sweep means
/// a dying block leaves every weak table before its storage can be
/// handed out again.
///
/// A sweeper must not allocate, free through the pool, or call program
/// code: it may only drop its own references, or rebuild its own table
/// from memory it already owns (a rebuild that needs a new table is
/// sized before the collection, or reuses the old one in place). A
/// caller that allocates on a weak-table miss must probe again after
/// the allocation, which may have collected and rebuilt the table.
pub fn add_weak_sweeper(f: fn(&dyn Fn(usize) -> bool)) {
    let mut all = WEAK_SWEEPERS.lock().unwrap_or_else(|e| e.into_inner());
    if !all.iter().any(|g| std::ptr::fn_addr_eq(*g, f)) {
        all.push(f);
    }
}

/// Register a function to run after each collection, on the mutator
/// thread, once the world runs again; idempotent per function. It may
/// allocate and run program code (a collection it starts runs its
/// hooks again), so it is where finalizers run.
pub fn add_after_collection(f: fn()) {
    let mut all = AFTER_COLLECTION.lock().unwrap_or_else(|e| e.into_inner());
    if !all.iter().any(|g| std::ptr::fn_addr_eq(*g, f)) {
        all.push(f);
    }
}

/// One slab as a collection sees it: its layout, and a mark bit and a
/// free bit per sixteen bytes.
struct SlabBits {
    class: usize,
    slot: usize,
    /// `2^32 / slot`, rounded up: a multiply and a shift divide an
    /// offset within the slab by the slot size exactly.
    recip: u64,
    /// Blocks carved so far.
    count: usize,
    /// A byte per block, which marking threads set for the blocks they
    /// reach: a plain store does not hold up the thread making it, as an
    /// atomic OR into `marks` would. Two threads that reach a block at
    /// once may both read it, and none misses it. Made on first use and
    /// folded into `marks` when the threads are done.
    claims: AtomicPtr<AtomicU8>,
    /// Atomic so one set of words serves marking on one thread, as plain
    /// loads and stores, and the sweep.
    marks: [AtomicU64; SLAB_WORDS],
    free: [u64; SLAB_WORDS],
}

impl SlabBits {
    /// # Safety
    /// `slab` must be the base of a live slab.
    unsafe fn read(slab: usize) -> Box<Self> {
        let (class, used) = pool_alloc::slab_layout(slab);
        // A slab set aside holds nothing until it is carved again.
        let (slot, count) = if pool_alloc::is_retired_class(class) {
            (pool_alloc::SLAB_BYTES, 0)
        } else {
            let slot = pool_alloc::class_slot_bytes(class);
            (slot, (used - pool_alloc::SLAB_HEADER) / slot)
        };
        Box::new(SlabBits {
            class,
            slot,
            recip: ((1u64 << 32) + slot as u64 - 1) / slot as u64,
            count,
            claims: AtomicPtr::new(std::ptr::null_mut()),
            marks: [const { AtomicU64::new(0) }; SLAB_WORDS],
            free: [0; SLAB_WORDS],
        })
    }

    fn claim_layout(&self) -> std::alloc::Layout {
        std::alloc::Layout::from_size_align(self.count.next_multiple_of(8).max(8), 8)
            .expect("a slab's blocks fit in a layout")
    }

    /// The byte that records block `idx` as reached by a marking thread.
    #[inline(always)]
    fn claim(&self, idx: usize) -> &AtomicU8 {
        let mut p = self.claims.load(Ordering::Acquire);
        if p.is_null() {
            p = self.make_claims();
        }
        // SAFETY: the map holds a byte for each of `count` blocks and
        // lives until `fold` or the drop.
        unsafe { &*p.add(idx) }
    }

    #[cold]
    fn make_claims(&self) -> *mut AtomicU8 {
        let layout = self.claim_layout();
        // SAFETY: a non-zero size.
        let fresh = unsafe { std::alloc::alloc_zeroed(layout) } as *mut AtomicU8;
        assert!(!fresh.is_null(), "out of memory for a mark map");
        match self.claims.compare_exchange(
            std::ptr::null_mut(),
            fresh,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(_) => fresh,
            Err(other) => {
                // SAFETY: `fresh` was never shared.
                unsafe { std::alloc::dealloc(fresh as *mut u8, layout) };
                other
            }
        }
    }

    /// Records the blocks marking threads reached in `marks`, and drops
    /// the map. No thread may be marking.
    fn fold(&self) {
        let p = self.claims.swap(std::ptr::null_mut(), Ordering::AcqRel);
        if p.is_null() {
            return;
        }
        for k in 0..self.count.div_ceil(8) {
            // SAFETY: the map is padded to whole words, and nothing
            // writes it now.
            let mut v = u64::from_le(unsafe { (p as *const u64).add(k).read() });
            while v != 0 {
                let byte = v.trailing_zeros() as usize / 8;
                v &= !(0xFFu64 << (byte * 8));
                let (w, m) = bit(k * 8 + byte);
                let word = self.marks[w].load(Ordering::Relaxed);
                self.marks[w].store(word | m, Ordering::Relaxed);
            }
        }
        // SAFETY: allocated with this layout, and now unreachable.
        unsafe { std::alloc::dealloc(p as *mut u8, self.claim_layout()) };
    }

    /// The block at `offset` from the slab base, as its index, or none
    /// past what is carved.
    #[inline]
    fn block_at(&self, offset: usize) -> Option<usize> {
        if offset < pool_alloc::SLAB_HEADER {
            return None;
        }
        // Exact while the offset and the slot both fit in sixteen bits,
        // which a slab's size guarantees.
        let idx = (((offset - pool_alloc::SLAB_HEADER) as u64 * self.recip) >> 32) as usize;
        (idx < self.count).then_some(idx)
    }

    #[inline]
    fn base(&self, idx: usize) -> usize {
        pool_alloc::SLAB_HEADER + idx * self.slot
    }
}

/// Hashes a slab address: the bits above the slab alignment, spread by
/// one multiplication. A general hasher costs more than the lookup it
/// serves, on a key that is a multiple of the slab size.
#[derive(Default)]
struct SlabHasher(u64);

impl Hasher for SlabHasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, _bytes: &[u8]) {
        unreachable!("slab keys are written as usize")
    }
    fn write_usize(&mut self, key: usize) {
        self.0 = ((key >> 16) as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    }
}

type SlabMap<V> = HashMap<usize, V, BuildHasherDefault<SlabHasher>>;

/// Slabs per page of the marker's table.
const PAGE_SLABS: usize = 1024;
const PAGE_SPAN: usize = PAGE_SLABS * pool_alloc::SLAB_BYTES;

/// One page of the table: the bits of a span of slabs, by slot.
type Page = [AtomicPtr<SlabBits>; PAGE_SLABS];

/// The bits of every slab touched by a collection, found by address:
/// a page per span of [`PAGE_SLABS`] slabs, made on first touch, and
/// a slot per slab in it. The page last used is kept to hand, so a
/// heap that sits together costs a compare and a load per lookup.
struct SlabTable {
    pages: SlabMap<Box<Page>>,
    last_page: usize,
    last: *const Page,
}

/// A thread's own record of the page it used last, for lookups that
/// leave the table untouched.
struct PageCache {
    page: usize,
    at: *const Page,
}

impl PageCache {
    fn new() -> Self {
        PageCache {
            page: usize::MAX,
            at: std::ptr::null(),
        }
    }
}

// SAFETY: once every page is made, lookups only read the map and the
// slots, which are atomic, and the bits a slot names are never freed
// while the table lives.
unsafe impl Sync for SlabTable {}

impl SlabTable {
    fn new(slabs: usize) -> Self {
        SlabTable {
            pages: SlabMap::with_capacity_and_hasher(slabs / PAGE_SLABS + 1, Default::default()),
            last_page: usize::MAX,
            last: std::ptr::null(),
        }
    }

    fn new_page() -> Box<Page> {
        Box::new([const { AtomicPtr::new(std::ptr::null_mut()) }; PAGE_SLABS])
    }

    /// The slot of `slab` in its page, making the page if `make` and
    /// there is none.
    #[inline]
    fn slot(&mut self, slab: usize, make: bool) -> Option<&AtomicPtr<SlabBits>> {
        let page = slab / PAGE_SPAN;
        if page != self.last_page {
            let entry = match self.pages.entry(page) {
                Entry::Occupied(e) => e.into_mut(),
                Entry::Vacant(v) => {
                    if !make {
                        return None;
                    }
                    v.insert(Self::new_page())
                }
            };
            self.last_page = page;
            self.last = &**entry;
        }
        // SAFETY: a page is never removed while the table lives, and
        // is boxed, so it stays put while the map grows.
        Some(unsafe { &(*self.last)[(slab % PAGE_SPAN) / pool_alloc::SLAB_BYTES] })
    }

    #[inline]
    fn get(&mut self, slab: usize) -> Option<&mut SlabBits> {
        let p = self.slot(slab, false)?.load(Ordering::Relaxed);
        // SAFETY: a non-null slot holds the address of bits this table
        // owns for as long as it lives.
        (!p.is_null()).then(|| unsafe { &mut *p })
    }

    /// [`Self::get`] without moving the page kept to hand.
    fn peek(&self, slab: usize) -> Option<&SlabBits> {
        let page = self.pages.get(&(slab / PAGE_SPAN))?;
        let p = page[(slab % PAGE_SPAN) / pool_alloc::SLAB_BYTES].load(Ordering::Relaxed);
        // SAFETY: as in `get`.
        (!p.is_null()).then(|| unsafe { &*p })
    }

    fn insert(&mut self, slab: usize, bits: Box<SlabBits>) -> &mut SlabBits {
        let p = Box::into_raw(bits);
        self.slot(slab, true)
            .expect("a page is made on demand")
            .store(p, Ordering::Relaxed);
        // SAFETY: as in `get`.
        unsafe { &mut *p }
    }

    /// Makes the page of every slab in `slabs`, so that threads can look
    /// slabs up without changing the map.
    fn make_pages(&mut self, slabs: impl Iterator<Item = usize>) {
        for slab in slabs {
            let _ = self.slot(slab, true);
        }
    }

    /// The bits of `slab` as many threads see them: made on first touch
    /// by whichever thread gets there first. None for an address in no
    /// slab. Every page must have been made.
    #[inline]
    fn shared(&self, cache: &mut PageCache, slab: usize) -> Option<&SlabBits> {
        let page = slab / PAGE_SPAN;
        if page != cache.page {
            cache.at = &**self.pages.get(&page)?;
            cache.page = page;
        }
        // SAFETY: the page lives as long as the table.
        let slot = unsafe { &(*cache.at)[(slab % PAGE_SPAN) / pool_alloc::SLAB_BYTES] };
        let p = slot.load(Ordering::Acquire);
        if !p.is_null() {
            // SAFETY: as in `get`.
            return Some(unsafe { &*p });
        }
        if !pool_alloc::in_a_slab_at(slab) {
            return None;
        }
        // SAFETY: a registered slab is live for the life of the process.
        let made = Box::into_raw(unsafe { SlabBits::read(slab) });
        match slot.compare_exchange(
            std::ptr::null_mut(),
            made,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            // SAFETY: as in `get`.
            Ok(_) => Some(unsafe { &*made }),
            Err(other) => {
                // Another thread made them first.
                // SAFETY: `made` was never shared.
                drop(unsafe { Box::from_raw(made) });
                // SAFETY: as in `get`.
                Some(unsafe { &*other })
            }
        }
    }
}

impl Drop for SlabBits {
    fn drop(&mut self) {
        let p = *self.claims.get_mut();
        if !p.is_null() {
            // SAFETY: allocated with this layout and not freed since.
            unsafe { std::alloc::dealloc(p as *mut u8, self.claim_layout()) };
        }
    }
}

impl Drop for SlabTable {
    fn drop(&mut self) {
        for page in self.pages.values() {
            for slot in page.iter() {
                let p = slot.load(Ordering::Relaxed);
                if !p.is_null() {
                    // SAFETY: each slot owns what it names, and the
                    // table is dropped once.
                    drop(unsafe { Box::from_raw(p) });
                }
            }
        }
    }
}

/// Blocks the marker holds between asking memory for them and reading
/// them.
const READ_AHEAD: usize = 32;

/// Asks memory for the line at `address` ahead of its read.
#[inline(always)]
fn prefetch(address: usize) {
    #[cfg(target_arch = "aarch64")]
    // SAFETY: a prefetch reads nothing and faults at no address.
    unsafe {
        std::arch::asm!(
            "prfm pldl1keep, [{}]",
            in(reg) address,
            options(nostack, readonly, preserves_flags)
        );
    }
    #[cfg(target_arch = "x86_64")]
    // SAFETY: as above.
    unsafe {
        std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(address as *const i8);
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    let _ = address;
}

/// The word and mask of block `idx`'s bit.
#[inline]
fn bit(idx: usize) -> (usize, u64) {
    (idx / 64, 1u64 << (idx % 64))
}

/// Pointers the marker remembers having marked through.
const SEEN: usize = 4;

/// Where a marked block was reached from, under the attribution trace.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
enum Anchor {
    /// A word outside the heap, by address: credited with everything
    /// reached through it.
    Root(usize),
    /// A word of a pooled block, by the block's class and the word's
    /// offset in it: credited with the blocks it is the first to
    /// name.
    Slot(usize, usize),
    /// A word of a large block, by offset, credited as a slot is.
    Large(usize),
}

/// What the attribution trace gathers over one collection.
#[derive(Default)]
struct Attribution {
    /// Bytes credited to each anchor.
    through: HashMap<Anchor, usize>,
    /// The pointer a root word held and the block it reached, for the
    /// report.
    root_targets: HashMap<usize, (usize, usize)>,
    /// Blocks and bytes marked per class; the last entry is the large
    /// blocks.
    classes: Vec<(usize, usize)>,
}

/// Anchors named in the attribution report.
const ATTRIBUTION_TOP: usize = 12;

/// One collection's working state.
struct Marker<'a> {
    reg: &'a Registry,
    /// The slabs touched so far: made on first touch, so a slab
    /// nothing reaches costs nothing to mark and is set aside whole by
    /// the sweep.
    bits: SlabTable,
    /// The lowest and highest addresses any block may have, so most
    /// words are turned away without a lookup.
    lo: usize,
    hi: usize,
    /// Every slab-sized span some large block covers, so a word that
    /// lands in no slab is turned away without a search.
    large_spans: HashSet<usize, BuildHasherDefault<SlabHasher>>,
    /// The last few pointers found to be marked already, which many
    /// blocks repeat: a shared constant, a class, a key every row
    /// carries. A first pointer to a block is not kept, so a block
    /// pointed to once does not push those out.
    seen: [usize; SEEN],
    seen_at: usize,
    /// Payloads of the large blocks reached. Behind a lock because marking
    /// threads share it; large blocks are few.
    large_marked: Mutex<HashSet<usize>>,
    /// Reached blocks whose words are still to be read: base and length.
    work: Vec<(usize, usize)>,
    marked_bytes: usize,
    /// Present under the attribution trace.
    attribution: Option<Box<Attribution>>,
    /// Under `ZYNTAX_GC_EXPLAIN`: each reached block's base, and the
    /// address of the word that first reached it (0 for a block a weak
    /// hook or the fiber runtime named).
    origins: Option<HashMap<usize, usize>>,
    /// The address of the word being read, while `origins` is kept.
    reading: usize,
    /// The stack range the roots are read from.
    stack: (usize, usize),
    /// Threads the main drain ran on; none when it ran on one.
    wide_threads: usize,
}

impl<'a> Marker<'a> {
    fn new(reg: &'a Registry) -> Self {
        let bits = SlabTable::new(reg.slabs.len());
        let mut large_spans = HashSet::with_hasher(Default::default());
        for (&payload, &total) in &reg.large {
            for span in
                payload / pool_alloc::SLAB_BYTES..=(payload + total) / pool_alloc::SLAB_BYTES
            {
                large_spans.insert(span * pool_alloc::SLAB_BYTES);
            }
        }
        let mut lo = reg.slabs.iter().next().copied().unwrap_or(usize::MAX);
        let mut hi = reg
            .slabs
            .iter()
            .next_back()
            .map(|s| s + pool_alloc::SLAB_BYTES)
            .unwrap_or(0);
        if let Some((&first, _)) = reg.large.iter().next() {
            lo = lo.min(first);
        }
        if let Some((&last, &total)) = reg.large.iter().next_back() {
            hi = hi.max(last + total);
        }
        Marker {
            reg,
            bits,
            lo,
            hi,
            large_spans,
            seen: [0; SEEN],
            seen_at: 0,
            large_marked: Mutex::new(HashSet::new()),
            work: Vec::new(),
            marked_bytes: 0,
            attribution: trace_attribution().then(|| {
                Box::new(Attribution {
                    classes: vec![(0, 0); pool_alloc::CLASS_COUNT + 1],
                    ..Default::default()
                })
            }),
            origins: explaining().then(HashMap::new),
            reading: 0,
            stack: (0, 0),
            wide_threads: 0,
        }
    }

    /// The bits of the slab at `slab`, made on first touch; none for
    /// an address outside every slab.
    #[inline]
    fn slab_bits(&mut self, slab: usize) -> Option<&mut SlabBits> {
        if let Some(bits) = self.bits.get(slab) {
            // Handed back through a fresh borrow: the one `get` made
            // cannot be returned from a branch that also inserts.
            let p: *mut SlabBits = bits;
            // SAFETY: the table owns the bits for as long as it lives.
            return Some(unsafe { &mut *p });
        }
        if !pool_alloc::in_a_slab_at(slab) {
            return None;
        }
        // SAFETY: a registered slab is live for the life of the process.
        Some(self.bits.insert(slab, unsafe { SlabBits::read(slab) }))
    }

    /// Note a block on a free list, which is not storage to follow.
    fn note_free(&mut self, block: usize) {
        let slab = block & !(pool_alloc::SLAB_BYTES - 1);
        if let Some(bits) = self.slab_bits(slab) {
            if let Some(idx) = bits.block_at(block - slab) {
                let (w, m) = bit(idx);
                bits.free[w] |= m;
            }
        }
    }

    /// Take `a` for a pointer and mark what it lands in.
    #[inline(always)]
    fn consider(&mut self, a: usize) {
        if a < self.lo || a >= self.hi || self.seen.contains(&a) {
            return;
        }
        let slab = a & !(pool_alloc::SLAB_BYTES - 1);
        let seen_at = self.seen_at;
        let Some(bits) = self.slab_bits(slab) else {
            // A static the collector does not follow is in no slab and
            // is no large block.
            return self.consider_large(a);
        };
        let Some(idx) = bits.block_at(a - slab) else {
            return;
        };
        let (w, m) = bit(idx);
        let marks = bits.marks[w].load(Ordering::Relaxed);
        let reached = (bits.free[w] | marks) & m != 0;
        bits.marks[w].store(marks | m, Ordering::Relaxed);
        let len = bits.slot;
        let base = slab + bits.base(idx);
        let class = bits.class;
        if reached {
            self.seen[seen_at] = a;
            self.seen_at = (seen_at + 1) % SEEN;
        } else {
            self.marked_bytes += len;
            self.work.push((base, len));
            if let Some(o) = self.origins.as_mut() {
                o.insert(base, self.reading);
            }
            if let Some(attr) = self.attribution.as_deref_mut() {
                attr.classes[class].0 += 1;
                attr.classes[class].1 += len;
            }
        }
    }

    /// [`Self::consider`] of an address in no slab.
    #[inline(never)]
    fn consider_large(&mut self, a: usize) {
        if let Some((payload, len)) = self.large_block(a)
            && self.mark_large(payload)
        {
            if !mapped(payload, payload + len) {
                eprintln!(
                    "[gc] large block {payload:#x}..{:#x} is not mapped; skipped",
                    payload + len
                );
                return;
            }
            let total = len + pool_alloc::SLAB_HEADER;
            self.marked_bytes += total;
            self.work.push((payload, len));
            if let Some(o) = self.origins.as_mut() {
                o.insert(payload, self.reading);
            }
            if let Some(attr) = self.attribution.as_deref_mut() {
                let last = attr.classes.len() - 1;
                attr.classes[last].0 += 1;
                attr.classes[last].1 += total;
            }
        }
    }

    /// The large block `a` lands in, by payload address and length.
    fn large_block(&self, a: usize) -> Option<(usize, usize)> {
        let slab = a & !(pool_alloc::SLAB_BYTES - 1);
        if !self.large_spans.contains(&slab) {
            return None;
        }
        let (&payload, &total) = self.reg.large.range(..=a).next_back()?;
        let len = total - pool_alloc::SLAB_HEADER;
        (a < payload + len).then_some((payload, len))
    }

    /// Records the large block at `payload` as reached; whether this was
    /// the first to.
    fn mark_large(&self, payload: usize) -> bool {
        self.large_marked
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(payload)
    }

    fn large_is_marked(&self, payload: usize) -> bool {
        self.large_marked
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .contains(&payload)
    }

    /// Whether the block `a` lands in is reached: the lookup
    /// [`Self::consider`] makes, marking nothing. What the collector
    /// does not manage counts as reached, so it is never taken for
    /// dead.
    fn is_marked(&self, a: usize) -> bool {
        if a < self.lo || a >= self.hi || crate::interned::is_interned(a) {
            return true;
        }
        let slab = a & !(pool_alloc::SLAB_BYTES - 1);
        if pool_alloc::in_a_slab_at(slab) {
            // A slab no word has reached has nothing marked in it.
            let Some(bits) = self.bits.peek(slab) else {
                return false;
            };
            let Some(idx) = bits.block_at(a - slab) else {
                return true;
            };
            let (w, m) = bit(idx);
            return bits.marks[w].load(Ordering::Relaxed) & m != 0;
        }
        match self.large_block(a) {
            Some((payload, _)) => self.large_is_marked(payload),
            None => true,
        }
    }

    /// Take the block `a` lands in as reached without reading it: its
    /// words are a weak-reference hook's to follow.
    fn hold(&mut self, a: usize) {
        if a < self.lo || a >= self.hi || crate::interned::is_interned(a) {
            return;
        }
        let slab = a & !(pool_alloc::SLAB_BYTES - 1);
        if let Some(bits) = self.slab_bits(slab) {
            let Some(idx) = bits.block_at(a - slab) else {
                return;
            };
            let (w, m) = bit(idx);
            let marks = bits.marks[w].load(Ordering::Relaxed);
            if (bits.free[w] | marks) & m == 0 {
                bits.marks[w].store(marks | m, Ordering::Relaxed);
                self.marked_bytes += bits.slot;
            }
            return;
        }
        if let Some((payload, len)) = self.large_block(a)
            && self.mark_large(payload)
        {
            self.marked_bytes += len + pool_alloc::SLAB_HEADER;
        }
    }

    /// [`Self::scan`] of memory outside the heap, checked to be mapped
    /// first: a range registered by something that has since gone is
    /// the one fault a collection can take, and a skipped range with a
    /// report beats a dead process.
    fn scan_outside(&mut self, what: &str, lo: usize, hi: usize) {
        if !mapped(lo, hi) {
            eprintln!("[gc] {what} {lo:#x}..{hi:#x} is not mapped; skipped");
            return;
        }
        self.scan(lo, hi);
    }

    /// Read every aligned word in `[lo, hi)` as a possible pointer,
    /// except one back into the range itself, which is reached already.
    fn scan(&mut self, lo: usize, hi: usize) {
        if self.attribution.is_some() {
            return self.scan_attributing(lo, hi, None);
        }
        if self.origins.is_some() {
            return self.scan_recording(lo, hi);
        }
        let mut p = (lo + 7) & !7;
        while p + 8 <= hi {
            // SAFETY: the caller hands over memory it owns and that is
            // mapped for the whole range.
            let w = unsafe { std::ptr::read_volatile(p as *const usize) };
            if self.lo <= w && w < self.hi && (w < lo || w >= hi) {
                self.consider(w);
            }
            p += 8;
        }
    }

    /// [`Self::scan`] noting, for each block it reaches first, the
    /// word that reached it.
    fn scan_recording(&mut self, lo: usize, hi: usize) {
        let mut p = (lo + 7) & !7;
        while p + 8 <= hi {
            // SAFETY: as in `scan`.
            let w = unsafe { std::ptr::read_volatile(p as *const usize) };
            if w < lo || w >= hi {
                self.reading = p;
                self.consider(w);
            }
            p += 8;
        }
        self.reading = 0;
    }

    /// The base of the block `a` lands in, reached or not.
    fn block_of(&self, a: usize) -> Option<usize> {
        let slab = a & !(pool_alloc::SLAB_BYTES - 1);
        if let Some(bits) = self.bits.peek(slab) {
            return bits.block_at(a - slab).map(|idx| slab + bits.base(idx));
        }
        self.large_block(a).map(|(payload, _)| payload)
    }

    /// The chain [`Marking::why`] reports.
    fn explain(&self, a: usize) -> Option<String> {
        use std::fmt::Write;
        let origins = self.origins.as_ref()?;
        let mut at = self.block_of(a)?;
        let mut out = format!("{at:#x}");
        // A chain is acyclic, since each block is reached once; the
        // bound only keeps a report short.
        for _ in 0..64 {
            let Some(&word) = origins.get(&at) else {
                out.push_str(" (not reached)");
                break;
            };
            if word == 0 {
                out.push_str(" <- a weak hook or the fiber runtime");
                break;
            }
            if let Some(block) = self.block_of(word) {
                let _ = write!(out, " <- {block:#x}+{}", word - block);
                at = block;
                continue;
            }
            let (lo, hi) = self.stack;
            if (lo..hi).contains(&word) {
                let _ = write!(
                    out,
                    " <- stack word sp+{:#x} in {}",
                    word - lo,
                    frame_owning(word, hi)
                );
            } else {
                let _ = write!(out, " <- root word {word:#x} ({})", symbol_at(word));
            }
            break;
        }
        Some(out)
    }

    /// [`Self::scan`] under the attribution trace. A root word that
    /// reaches something new is followed to the end before the next
    /// and credited with all of it; a heap word is credited with the
    /// block it names. `block` is the class of a pooled block being
    /// read; a root or a large block has none.
    fn scan_attributing(&mut self, lo: usize, hi: usize, block: Option<usize>) {
        let mut p = (lo + 7) & !7;
        while p + 8 <= hi {
            // SAFETY: as in `scan`.
            let w = unsafe { std::ptr::read_volatile(p as *const usize) };
            if w < lo || w >= hi {
                let before = self.marked_bytes;
                let pending = self.work.len();
                self.consider(w);
                if self.marked_bytes != before {
                    let anchor = match block {
                        Some(class) => Anchor::Slot(class, p - lo),
                        None if self.reg.large.contains_key(&lo) => Anchor::Large(p - lo),
                        None => Anchor::Root(p),
                    };
                    let target = self.work.last().map_or(0, |(base, _)| *base);
                    if let Anchor::Root(at) = anchor {
                        self.drain_to(pending);
                        let attr = self.attribution.as_deref_mut().expect("attributing");
                        attr.root_targets.insert(at, (w, target));
                    }
                    let reached = self.marked_bytes - before;
                    let attr = self.attribution.as_deref_mut().expect("attributing");
                    *attr.through.entry(anchor).or_insert(0) += reached;
                }
            }
            p += 8;
        }
    }

    /// Follow what has been reached until nothing new is.
    fn drain(&mut self) {
        self.drain_to(0);
    }

    /// [`Self::drain`] for the drain that follows the roots, which is
    /// most of a collection. This thread reads the first blocks alone;
    /// helper threads join only if much is still waiting then, so a small
    /// live set never pays for waking them. The traces that name the word
    /// that reached a block read in order, on one.
    fn drain_main(&mut self) {
        if self.attribution.is_none() && self.origins.is_none() && !self.work.is_empty() {
            let budget = wide::budget();
            if !budget.is_zero() && wide::helpers() > 0 && !self.drain_ahead(0, Some(budget)) {
                return;
            }
            if let Some(threads) = wide::drain(self) {
                self.wide_threads = threads;
                return;
            }
        }
        self.drain();
    }

    /// Follow what was reached after the work list held `pending`
    /// entries, leaving those for the caller that queued them.
    fn drain_to(&mut self, pending: usize) {
        self.drain_ahead(pending, None);
    }

    /// [`Self::drain_to`] that, given a `budget`, stops and leaves the
    /// rest in the work list once it has run that long, many blocks still
    /// wait, and reading has kept reaching new ones: the structure goes
    /// on. Whether it stopped.
    fn drain_ahead(&mut self, pending: usize, budget: Option<std::time::Duration>) -> bool {
        // Blocks are asked of memory as they join this queue and read as
        // they leave it, so the loads of several overlap.
        let mut ahead = [(0usize, 0usize); READ_AHEAD];
        let (mut first, mut held) = (0usize, 0usize);
        let started = budget.map(|_| web_time::Instant::now());
        let marked_at_start = self.marked_bytes;
        let mut scanned = 0usize;
        let mut stopped = false;
        loop {
            while held < READ_AHEAD && self.work.len() > pending {
                let item = self.work.pop().expect("above the mark");
                prefetch(item.0);
                ahead[(first + held) % READ_AHEAD] = item;
                held += 1;
            }
            if held == 0 {
                break;
            }
            // The clock is read once in a while, not for every block.
            if let (Some(budget), Some(started)) = (budget, started)
                && scanned % wide::LOOK_EVERY == 0
                && self.work.len() + held >= wide::WAITING
                && self.marked_bytes - marked_at_start >= wide::GROWTH
                && started.elapsed() >= budget
            {
                for k in 0..held {
                    self.work.push(ahead[(first + k) % READ_AHEAD]);
                }
                stopped = true;
                break;
            }
            let (base, len) = ahead[first];
            first = (first + 1) % READ_AHEAD;
            held -= 1;
            scanned += 1;
            if self.attribution.is_some() {
                let class = pool_alloc::in_a_slab_at(base).then(|| {
                    // SAFETY: a registered slab is live.
                    unsafe { pool_alloc::slab_layout(base & !(pool_alloc::SLAB_BYTES - 1)) }.0
                });
                self.scan_attributing(base, base + len, class);
            } else {
                self.scan(base, base + len);
            }
        }
        // Cleared so that no later frame laid over this one holds a block
        // address a collection would take for a root.
        for entry in &mut ahead {
            // SAFETY: a write to a live local.
            unsafe { std::ptr::write_volatile(entry, (0, 0)) };
        }
        stopped
    }

    /// The class of the pooled block at `block`, as a slot size, or
    /// "large".
    fn describe_block(block: usize) -> String {
        if pool_alloc::in_a_slab_at(block) {
            // SAFETY: a registered slab is live.
            let (c, _) = unsafe { pool_alloc::slab_layout(block & !(pool_alloc::SLAB_BYTES - 1)) };
            format!("{} B", pool_alloc::class_slot_bytes(c))
        } else {
            "large".to_string()
        }
    }

    /// Print what the attribution trace gathered: the classes marked,
    /// then the anchors credited with the most bytes.
    fn report_attribution(&self, sp: usize) {
        let Some(attr) = self.attribution.as_deref() else {
            return;
        };
        let large = attr.classes.len() - 1;
        let mut classes: Vec<(usize, usize, usize)> = attr
            .classes
            .iter()
            .enumerate()
            .filter(|(_, (n, _))| *n > 0)
            .map(|(c, (n, b))| (c, *n, *b))
            .collect();
        classes.sort_by(|a, b| b.2.cmp(&a.2));
        for (class, blocks, bytes) in classes.iter().take(ATTRIBUTION_TOP) {
            if *class == large {
                eprintln!("[gc]   large blocks: {blocks} marked, {} KB", bytes >> 10);
            } else {
                eprintln!(
                    "[gc]   class {} B: {blocks} marked, {} KB",
                    pool_alloc::class_slot_bytes(*class),
                    bytes >> 10
                );
            }
        }
        let mut anchors: Vec<(Anchor, usize)> =
            attr.through.iter().map(|(a, b)| (*a, *b)).collect();
        anchors.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        for (anchor, bytes) in anchors.iter().take(ATTRIBUTION_TOP) {
            match anchor {
                Anchor::Root(at) => {
                    let (held, block) = attr.root_targets.get(at).copied().unwrap_or((0, 0));
                    let place = if *at >= sp {
                        format!("stack word sp+{:#x}", at - sp)
                    } else {
                        format!("root word {at:#x}")
                    };
                    eprintln!(
                        "[gc]   {place} holds {held:#x}, a {} block at {block:#x}: {} KB through it",
                        Self::describe_block(block),
                        bytes >> 10
                    );
                }
                Anchor::Slot(class, offset) => eprintln!(
                    "[gc]   class {} B offset {offset}: {} KB first named by it",
                    pool_alloc::class_slot_bytes(*class),
                    bytes >> 10
                ),
                Anchor::Large(offset) => {
                    eprintln!(
                        "[gc]   large block offset {offset}: {} KB first named by it",
                        bytes >> 10
                    )
                }
            }
        }
    }

    /// Put every unreached block back on the free lists, the lists
    /// being rebuilt from nothing so a block is on one exactly once.
    /// Returns the blocks and bytes that were not free before, and the
    /// bytes on the free lists afterwards.
    fn sweep(&mut self) -> (usize, usize, usize) {
        pool_alloc::clear_free_lists();
        let mut freed_blocks = 0usize;
        let mut freed_bytes = 0usize;
        let mut free_bytes = 0usize;
        // Highest first, so the lowest addresses come off the lists
        // first. A slab's blocks are chained here and joined to the
        // list in one go.
        for &slab in self.reg.slabs.iter().rev() {
            let Some(bits) = self.bits.get(slab) else {
                // Never touched: nothing in it is reached or on a list,
                // so whatever it holds is garbage.
                // SAFETY: a registered slab is live.
                let (class, used) = unsafe { pool_alloc::slab_layout(slab) };
                if pool_alloc::is_retired_class(class) {
                    continue;
                }
                let slot = pool_alloc::class_slot_bytes(class);
                let count = (used - pool_alloc::SLAB_HEADER) / slot;
                if count == 0 {
                    continue;
                }
                freed_blocks += count;
                freed_bytes += count * slot;
                // SAFETY: nothing reaches any block of the slab.
                unsafe { pool_alloc::retire_slab(slab) };
                continue;
            };
            if bits.count == 0 {
                continue;
            }
            // A slab with nothing reached is set aside whole rather
            // than threaded block by block, and can serve any class.
            if bits.marks.iter().all(|w| w.load(Ordering::Relaxed) == 0) {
                for idx in 0..bits.count {
                    let (w, m) = bit(idx);
                    if bits.free[w] & m == 0 {
                        freed_blocks += 1;
                        freed_bytes += bits.slot;
                    }
                }
                // SAFETY: nothing reaches any block of the slab, and the
                // lists that held its free blocks were emptied above.
                unsafe { pool_alloc::retire_slab(slab) };
                continue;
            }
            let mut head = 0usize;
            let mut tail = 0usize;
            for idx in (0..bits.count).rev() {
                let base = bits.base(idx);
                let (w, m) = bit(idx);
                if bits.marks[w].load(Ordering::Relaxed) & m != 0 {
                    continue;
                }
                let block = slab + base;
                free_bytes += bits.slot;
                // SAFETY: nothing reaches the block; the sweep owns it.
                unsafe {
                    if bits.free[w] & m == 0 {
                        freed_blocks += 1;
                        freed_bytes += bits.slot;
                        pool_alloc::poison(block, bits.class);
                    }
                    *(block as *mut usize) = head;
                }
                head = block;
                if tail == 0 {
                    tail = block;
                }
            }
            if head != 0 {
                // SAFETY: the chain holds only unreached blocks of this
                // slab's class.
                unsafe { pool_alloc::push_free_chain(bits.class, head, tail) };
            }
        }
        (freed_blocks, freed_bytes, free_bytes)
    }
}

impl Marking for Marker<'_> {
    fn is_marked(&self, a: usize) -> bool {
        Marker::is_marked(self, a)
    }

    fn mark(&mut self, a: usize) {
        self.consider(a);
        self.drain();
    }

    fn why(&self, a: usize) -> Option<String> {
        self.explain(a)
    }
}

/// The function whose frame holds the stack word at `word`, found by
/// the frame-pointer chain from here up to `top`: the frame above the
/// saved frame pointer at `fp` belongs to the caller its return address
/// lands in.
#[inline(never)]
fn frame_owning(word: usize, top: usize) -> String {
    let mut fp: usize;
    #[cfg(target_arch = "aarch64")]
    // SAFETY: reads the frame-pointer register.
    unsafe {
        std::arch::asm!("mov {}, x29", out(reg) fp, options(nomem, nostack, preserves_flags));
    }
    #[cfg(target_arch = "x86_64")]
    // SAFETY: reads the frame-pointer register.
    unsafe {
        std::arch::asm!("mov {}, rbp", out(reg) fp, options(nomem, nostack, preserves_flags));
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        fp = 0;
    }
    let here = &fp as *const usize as usize;
    // A chain that leaves the stack, goes down or is misaligned ends
    // the walk: a frame without a frame pointer breaks it.
    let mut low = here;
    while fp >= low && fp % 8 == 0 && fp + 16 <= top {
        // SAFETY: inside the live stack, checked above.
        let (next, ret) = unsafe { (*(fp as *const usize), *((fp + 8) as *const usize)) };
        if (fp + 16..next.saturating_add(16)).contains(&word) || (next <= fp && word >= fp + 16) {
            return format!(
                "the frame of {}, {:#x} above its stack pointer",
                symbol_at(ret),
                word - (fp + 16)
            );
        }
        low = fp + 16;
        fp = next;
    }
    "a frame the frame-pointer chain does not reach".to_string()
}

/// The symbol `a` lands in and the offset into it, or the image and
/// the offset into that when the symbol is not exported, or the bare
/// address (code the JIT made).
fn symbol_at(a: usize) -> String {
    #[cfg(unix)]
    {
        // SAFETY: dladdr fills the struct or returns 0.
        let mut info: libc::Dl_info = unsafe { std::mem::zeroed() };
        if unsafe { libc::dladdr(a as *const libc::c_void, &mut info) } != 0 {
            let name = |p: *const libc::c_char| {
                // SAFETY: dladdr hands back NUL-terminated strings.
                unsafe { std::ffi::CStr::from_ptr(p) }.to_string_lossy()
            };
            if !info.dli_sname.is_null() {
                return format!(
                    "{}+{:#x}",
                    name(info.dli_sname),
                    a - info.dli_saddr as usize
                );
            }
            if !info.dli_fname.is_null() {
                return format!(
                    "{}+{:#x}",
                    name(info.dli_fname),
                    a - info.dli_fbase as usize
                );
            }
        }
    }
    format!("{a:#x}")
}

/// A marking the weak-reference rounds can drive: how much it has
/// reached, and a way to follow what it has reached.
pub(crate) trait Tracing: Marking {
    fn reached_bytes(&self) -> usize;
    fn follow(&mut self);
}

impl Tracing for Marker<'_> {
    fn reached_bytes(&self) -> usize {
        self.marked_bytes
    }

    fn follow(&mut self) {
        self.drain();
    }
}

/// Run the weak-reference hooks over a marking that has drained: trace
/// to a fixpoint, settle, and again while settling reaches anything.
pub(crate) fn settle_weak<M: Tracing>(marker: &mut M, hooks: &[WeakHooks]) {
    loop {
        loop {
            let before = marker.reached_bytes();
            for h in hooks {
                (h.trace)(marker);
            }
            marker.follow();
            if marker.reached_bytes() == before {
                break;
            }
        }
        let before = marker.reached_bytes();
        for h in hooks {
            (h.settle)(marker);
        }
        marker.follow();
        if marker.reached_bytes() == before {
            break;
        }
    }
}

/// The registered weak hooks and sweepers, as a collection takes them.
pub(crate) fn weak_registry() -> (Vec<WeakHooks>, Vec<fn(&dyn Fn(usize) -> bool)>) {
    let hooks = WEAK_HOOKS.lock().unwrap_or_else(|e| e.into_inner()).clone();
    let sweepers = WEAK_SWEEPERS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone();
    (hooks, sweepers)
}

/// Run the registered after-collection functions, with no collector
/// lock held.
pub(crate) fn run_after_collection() {
    let after = AFTER_COLLECTION
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone();
    for f in after {
        f();
    }
}

/// Whether every page of `[lo, hi)` is mapped. `msync` refuses a range
/// with a hole in it.
#[cfg(unix)]
pub(crate) fn mapped(lo: usize, hi: usize) -> bool {
    static PAGE: OnceLock<usize> = OnceLock::new();
    // SAFETY: a query with no side effect.
    let page = *PAGE.get_or_init(|| unsafe {
        match libc::sysconf(libc::_SC_PAGESIZE) {
            n if n > 0 => n as usize,
            _ => 4096,
        }
    });
    let start = lo & !(page - 1);
    let end = (hi + page - 1) & !(page - 1);
    if end <= start {
        return true;
    }
    // SAFETY: asks the kernel about the range; nothing is read.
    unsafe { libc::msync(start as *mut libc::c_void, end - start, libc::MS_ASYNC) == 0 }
}

#[cfg(not(unix))]
fn mapped(_lo: usize, _hi: usize) -> bool {
    true
}

/// How far the calling thread's stack can still grow from the caller,
/// or `None` when the caller runs on another stack (a fiber's) or the
/// thread's cannot be found.
pub fn stack_room() -> Option<usize> {
    let mark = stack_mark();
    let (lo, hi) = host_stack();
    (lo < mark && mark <= hi).then(|| mark - lo)
}

/// The highest address of the calling thread's stack.
pub(crate) fn host_stack_top() -> usize {
    host_stack().1
}

/// The calling thread's stack, lowest and highest address; (0, 0) when
/// it cannot be found.
fn host_stack() -> (usize, usize) {
    thread_local! {
        static STACK: Cell<Option<(usize, usize)>> = const { Cell::new(None) };
    }
    STACK.with(|t| match t.get() {
        Some(range) => range,
        None => {
            let range = query_stack();
            t.set(Some(range));
            range
        }
    })
}

#[cfg(target_os = "macos")]
fn query_stack() -> (usize, usize) {
    // SAFETY: querying the calling thread.
    let (top, size) = unsafe {
        let me = libc::pthread_self();
        (
            libc::pthread_get_stackaddr_np(me) as usize,
            libc::pthread_get_stacksize_np(me),
        )
    };
    (top.saturating_sub(size), top)
}

#[cfg(all(unix, not(target_os = "macos")))]
fn query_stack() -> (usize, usize) {
    // SAFETY: the attribute is initialised by getattr and destroyed
    // after the read; every pointer handed in is to a live local.
    unsafe {
        let mut attr: libc::pthread_attr_t = std::mem::zeroed();
        if libc::pthread_getattr_np(libc::pthread_self(), &mut attr) != 0 {
            return (0, 0);
        }
        let mut addr: *mut libc::c_void = std::ptr::null_mut();
        let mut size: libc::size_t = 0;
        let rc = libc::pthread_attr_getstack(&attr, &mut addr, &mut size);
        libc::pthread_attr_destroy(&mut attr);
        if rc != 0 {
            return (0, 0);
        }
        (addr as usize, addr as usize + size)
    }
}

#[cfg(windows)]
fn query_stack() -> (usize, usize) {
    #[repr(C)]
    struct MemoryBasicInformation {
        base: usize,
        allocation_base: usize,
        allocation_protect: u32,
        partition_id: u16,
        region_size: usize,
        state: u32,
        protect: u32,
        kind: u32,
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentThreadStackLimits(low: *mut usize, high: *mut usize);
        fn VirtualQuery(
            address: *const std::ffi::c_void,
            info: *mut MemoryBasicInformation,
            length: usize,
        ) -> usize;
    }
    let (mut low, mut high) = (0usize, 0usize);
    // SAFETY: both pointers are to live locals.
    unsafe { GetCurrentThreadStackLimits(&mut low, &mut high) };
    // The low limit is the base of the thread's stack reservation. The
    // high one is the TEB's stack base, which a fiber switch replaces
    // with the fiber's, so the top is where the reservation ends.
    let mut end = low;
    loop {
        let mut info = std::mem::MaybeUninit::<MemoryBasicInformation>::zeroed();
        // SAFETY: `info` has room for the structure whose size is passed.
        let got = unsafe {
            VirtualQuery(
                end as *const std::ffi::c_void,
                info.as_mut_ptr(),
                std::mem::size_of::<MemoryBasicInformation>(),
            )
        };
        if got == 0 {
            break;
        }
        // SAFETY: zeroed, then filled by VirtualQuery.
        let info = unsafe { info.assume_init() };
        if info.allocation_base != low || info.region_size == 0 {
            break;
        }
        end = info.base + info.region_size;
    }
    if low == 0 || end <= low {
        return (0, 0);
    }
    (low, end)
}

#[cfg(not(any(unix, windows)))]
fn query_stack() -> (usize, usize) {
    (0, 0)
}

/// Run a collection now, on the calling thread.
///
/// The callee-saved registers are spilled into this frame first, so a
/// pointer that compiled code kept in one is read off the stack with
/// the rest.
#[inline(never)]
pub fn collect() {
    #[cfg(unix)]
    if crate::immix_heap::active() {
        let mut regs = [0usize; 12];
        spill_callee_saved(&mut regs);
        crate::immix_heap::collect_from_sp(regs.as_ptr() as usize);
        std::hint::black_box(&regs);
        return;
    }
    if !is_enabled() || !on_owner_thread() || local().collecting {
        return;
    }
    let mut regs = [0usize; 12];
    spill_callee_saved(&mut regs);
    let sp = regs.as_ptr() as usize;
    collect_from(sp);
    std::hint::black_box(&regs);
}

/// Store the callee-saved registers in `regs`, so a pointer held only
/// in one lies in the stack range a collection reads.
#[inline(always)]
pub(crate) fn spill_callee_saved(regs: &mut [usize; 12]) {
    #[cfg(target_arch = "aarch64")]
    // SAFETY: twelve words of the local array are written.
    unsafe {
        std::arch::asm!(
            "stp x19, x20, [{p}]",
            "stp x21, x22, [{p}, #16]",
            "stp x23, x24, [{p}, #32]",
            "stp x25, x26, [{p}, #48]",
            "stp x27, x28, [{p}, #64]",
            "stp x29, x30, [{p}, #80]",
            p = in(reg) regs.as_mut_ptr(),
            options(nostack, preserves_flags)
        );
    }
    #[cfg(target_arch = "x86_64")]
    // SAFETY: six words of the local array are written.
    unsafe {
        std::arch::asm!(
            "mov [{p}], rbx",
            "mov [{p} + 8], rbp",
            "mov [{p} + 16], r12",
            "mov [{p} + 24], r13",
            "mov [{p} + 32], r14",
            "mov [{p} + 40], r15",
            p = in(reg) regs.as_mut_ptr(),
            options(nostack, preserves_flags)
        );
    }
    // Two more are callee-saved there.
    #[cfg(all(target_arch = "x86_64", windows))]
    // SAFETY: the next two words of the local array are written.
    unsafe {
        std::arch::asm!(
            "mov [{p} + 48], rdi",
            "mov [{p} + 56], rsi",
            p = in(reg) regs.as_mut_ptr(),
            options(nostack, preserves_flags)
        );
    }
}

/// A collection whose deepest live stack word is at `sp`.
///
/// Its own frame lies below `sp` and is not read: the marking state it
/// holds names blocks, and read at the next collection as stale words
/// it would keep alive whatever the last one marked.
#[inline(never)]
fn collect_from(sp: usize) {
    let host_top = host_stack_top();
    // The stacks to read: the host's from where its code stopped, and
    // each running fiber's, which may lie anywhere in the address space.
    let backend = crate::fiber_backend::installed_fiber_backend();
    let mut windows: Vec<(usize, usize)> = Vec::new();
    match backend {
        Some(backend) => backend.stack_windows(sp, host_top, &mut |lo, hi| windows.push((lo, hi))),
        None => windows.push((sp, host_top)),
    }
    if !windows.iter().any(|&(lo, hi)| hi == host_top && lo < hi) {
        // No way to bound the host's stack; leave the heap as it is. The
        // budget stays spent, so the next allocation that needs fresh
        // storage asks again, from wherever it runs then.
        if trace() {
            eprintln!("[gc] skipped: the stack's extent is unknown");
        }
        return;
    }
    let windows = without_hidden(windows);
    update(|l| l.collecting = true);
    let started = web_time::Instant::now();
    let mut reg = registry();
    let carved = local().spent;
    update(|l| l.spent = 0);

    let (hooks, sweepers) = weak_registry();

    let (live, mark_threads, freed_blocks, freed_bytes, free_bytes, large_freed) = {
        let mut marker = Marker::new(&reg);
        marker.stack = (sp, host_top);
        let built_at = started.elapsed();
        pool_alloc::for_each_free_block(|b| marker.note_free(b));
        for h in &hooks {
            (h.hold)(&mut |a| marker.hold(a));
        }
        let free_walked_at = started.elapsed();

        // Roots: the stacks, the globals, what the fiber runtime holds.
        if let Some(backend) = backend {
            backend.held_addresses(&mut |a| marker.consider(a));
        }
        if trace_detail() {
            eprintln!(
                "[gc]   {} slabs, {} large blocks, {} root ranges",
                marker.reg.slabs.len(),
                marker.reg.large.len(),
                marker.reg.roots.len()
            );
        }
        for (lo, hi) in windows {
            if lo < hi {
                if trace_detail() {
                    eprintln!("[gc]   stack {lo:#x}..{hi:#x} ({} KB)", (hi - lo) >> 10);
                }
                let before = marker.marked_bytes;
                marker.scan_outside("stack", lo, hi);
                if trace_detail() {
                    let direct = marker.marked_bytes - before;
                    marker.drain();
                    eprintln!(
                        "[gc]     {} KB reached directly, {} KB through it",
                        direct >> 10,
                        (marker.marked_bytes - before) >> 10
                    );
                }
            }
        }
        let roots: Vec<(usize, (usize, Option<RootSpans>))> =
            marker.reg.roots.iter().map(|(a, r)| (*a, *r)).collect();
        for (a, (l, spans)) in roots {
            let before = marker.marked_bytes;
            match spans {
                Some(spans) => spans(a as *const u8, l, &mut |lo, hi| marker.scan(lo, hi)),
                None => marker.scan_outside("global", a, a + l),
            }
            // Under the detailed trace each range is followed to the
            // end before the next, so what it alone keeps alive shows.
            if trace_detail() {
                marker.drain();
                eprintln!(
                    "[gc]   global {a:#x} ({l} bytes): {} KB reached through it",
                    (marker.marked_bytes - before) >> 10
                );
            }
        }
        let direct = marker.marked_bytes;
        let roots_at = started.elapsed();
        marker.drain_main();
        let drained_at = started.elapsed();
        if !hooks.is_empty() {
            settle_weak(&mut marker, &hooks);
        }
        if !sweepers.is_empty() {
            let reached = |a: usize| marker.is_marked(a);
            for f in &sweepers {
                f(&reached);
            }
        }
        let marked_at = started.elapsed();
        marker.report_attribution(sp);
        let (freed_blocks, freed_bytes, free_bytes) = marker.sweep();
        if trace() {
            let ms = |d: std::time::Duration| d.as_secs_f64() * 1e3;
            eprintln!(
                "[gc]   {} KB reached directly, {} KB through what they hold; tables {:.2} ms, free lists {:.2} ms, roots {:.2} ms, mark {:.2} ms, sweep {:.2} ms",
                direct >> 10,
                (marker.marked_bytes - direct) >> 10,
                ms(built_at),
                ms(free_walked_at - built_at),
                ms(roots_at - free_walked_at),
                ms(drained_at - roots_at),
                ms(started.elapsed() - marked_at)
            );
            if marker.wide_threads > 0 {
                eprintln!("[gc]   marked on {} threads", marker.wide_threads);
            }
            if !hooks.is_empty() || !sweepers.is_empty() {
                eprintln!(
                    "[gc]   {} weak hooks and {} sweepers: {:.2} ms",
                    hooks.len(),
                    sweepers.len(),
                    ms(marked_at - drained_at)
                );
            }
        }
        let dead_large: Vec<usize> = marker
            .reg
            .large
            .keys()
            .copied()
            .filter(|p| !marker.large_is_marked(*p))
            .collect();
        (
            marker.marked_bytes,
            marker.wide_threads.max(1),
            freed_blocks,
            freed_bytes,
            free_bytes,
            dead_large,
        )
    };
    let large_count = large_freed.len();
    let pool_freed = freed_bytes;
    let mut freed_bytes = freed_bytes;
    for payload in large_freed {
        if let Some(total) = reg.large.remove(&payload) {
            freed_bytes += total;
            update(|l| l.heap = l.heap.saturating_sub(total));
            // SAFETY: unreached, and taken out of the registry first.
            unsafe { pool_alloc::free_large(payload) };
        }
    }
    reg.live = live;
    reg.collections += 1;
    reg.mark_threads = mark_threads;
    // A multiple of what is live before the next one, more while
    // collections find little: a program building up a table is marked
    // at each doubling of its size otherwise, and the work of that is
    // the sum of the sizes, twice the final one. Only the slabs count:
    // a large block is freed without being marked, and one dead buffer
    // says nothing about the rest of the heap.
    reg.growth = if pool_freed * 8 < live {
        MAX_GROWTH
    } else {
        growth_default()
    };
    update(|l| l.budget = (live * reg.growth).max(heap_floor()));
    if trace() {
        eprintln!(
            "[gc] #{}: heap {} KB, {} KB carved since last, {} KB reached, {} blocks / {} KB and {} large freed, {} KB free, next after {} KB, {:.2} ms",
            reg.collections,
            local().heap >> 10,
            carved >> 10,
            live >> 10,
            freed_blocks,
            freed_bytes >> 10,
            large_count,
            free_bytes >> 10,
            local().budget >> 10,
            started.elapsed().as_secs_f64() * 1e3
        );
    }
    drop(reg);
    update(|l| l.collecting = false);
    run_after_collection();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_stack_that_goes_takes_its_hidden_ranges() {
        let gone = hide_stack(0x2100, 0x2200);
        let stays = hide_stack(0x8100, 0x8200);
        stack_gone(0x2000, 0x3000);
        assert_eq!(
            without_hidden(vec![(0x2000, 0x3000), (0x8000, 0x9000)]),
            [(0x2000, 0x3000), (0x8000, 0x8100), (0x8200, 0x9000)]
        );
        // The frame that hid the range ends later, if at all.
        show_stack(gone);
        show_stack(stays);
        assert_eq!(without_hidden(vec![(0x8000, 0x9000)]), [(0x8000, 0x9000)]);
    }
}
