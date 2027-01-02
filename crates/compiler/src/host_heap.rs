//! A host's heap as the runtime's: the seam an embedder fills so that
//! what a program allocates comes from the host's allocator, and what the
//! runtime roots is reported to the host's collector.
//!
//! The host installs a [`HostHeap`] table once. From then on
//! [`crate::pool_alloc`]'s allocation entry points delegate to it, root
//! ranges are registered with it rather than with this crate's collector
//! (which stays off), and every thread the runtime starts announces itself
//! before it runs program code. Without a table nothing changes.

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::ffi::c_void;
use std::mem::ManuallyDrop;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{LockResult, Mutex, MutexGuard, OnceLock, TryLockError};

/// The table layout this runtime reads. A host fills [`HostHeap::version`]
/// with it, or with an earlier version, whose table ends before the
/// slots later versions append.
pub const HOST_HEAP_VERSION: u32 = 3;

/// How a field of a [`HostTypeInfo`] is read.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HostFieldKind {
    /// A signed integer of the field's size.
    Int = 0,
    /// An unsigned integer of the field's size.
    UInt = 1,
    /// A float of the field's size.
    Float = 2,
    Bool = 3,
    /// A runtime string: a pointer to its header.
    Str = 4,
    /// A pointer to an object of the type [`HostFieldInfo::type_name`]
    /// names.
    Object = 5,
    /// A dynamic value's box.
    Any = 6,
    /// Any other pointer.
    Pointer = 7,
    /// Bytes with no reading.
    Raw = 8,
}

/// One field of a [`HostTypeInfo`].
#[repr(C)]
pub struct HostFieldInfo {
    pub name: *const std::ffi::c_char,
    /// Byte offset from the object's start; the header word is at 0.
    pub offset: u32,
    pub size: u32,
    pub kind: HostFieldKind,
    /// For [`HostFieldKind::Object`], the field's type, qualified as
    /// [`HostTypeInfo::name`] is; null otherwise.
    pub type_name: *const std::ffi::c_char,
}

/// A type whose objects carry the header word, as the runtime describes
/// it to [`HostHeap::type_header`]. Valid for the duration of the call.
#[repr(C)]
pub struct HostTypeInfo {
    /// `module.Name`.
    pub name: *const std::ffi::c_char,
    /// The object's size in bytes, header included.
    pub size: u32,
    pub field_count: u32,
    pub fields: *const HostFieldInfo,
}

/// What an allocation is for.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HeapKind {
    /// A program's allocation: the host's collector may reclaim it once
    /// nothing reaches it, and a free is a hint that it is dead.
    Collected = 0,
    /// Storage the runtime keeps and frees itself: the host keeps it
    /// until it is freed, and scans it for pointers.
    Held = 1,
}

/// Called by a span reader for each span `[lo, hi)` the host should scan.
pub type SpanVisit = unsafe extern "C" fn(cx: *mut c_void, lo: usize, hi: usize);

/// Hands `visit` the spans to scan for the root registered at `start`
/// with `word`, as they are when the host's collector runs. Called with
/// every mutator stopped: it neither allocates nor takes a lock a stopped
/// thread can hold, and `visit` reads each span before it returns.
pub type SpanReader =
    unsafe extern "C" fn(start: *const u8, word: usize, visit: SpanVisit, cx: *mut c_void);

/// The host's heap, as the runtime calls it. Every slot may be called
/// from any thread.
///
/// `alloc` returns memory aligned to 16 bytes, or null when it has none.
/// The contents are unspecified, as the runtime's own pool leaves them:
/// the runtime writes memory before it reads it. `realloc` keeps the
/// contents. `free` and `realloc` are only passed blocks `owns` answers
/// for, and `free` of a block the host already reclaimed does nothing.
///
/// # Waits
///
/// The host's collector waits for each thread between `thread_enter` and
/// `thread_leave` to stop. `thread_block` and `thread_unblock` bracket a
/// wait, such as a sleep, a join or a read: the thread counts as stopped
/// for all of it. The runtime gives both or neither, and keeps this to it:
///
/// - It calls them on the thread that waits, in pairs, for the outermost
///   of nested regions alone, and calls `thread_unblock` too when a panic
///   ends the region. On a thread the host does not count, both do nothing.
/// - Inside the region the thread calls no slot of the table and neither
///   reads nor writes an object of the heap. It switches no fiber and
///   yields no task.
/// - What the thread holds stays in the words from `stack_low` up to the
///   stack's top until `thread_unblock` returns, the callee-saved registers
///   among them. Each collection meanwhile reads them anew: the wait stores
///   its result there, and a band another thread runs may store a pointer.
///   What lies below belongs to the wait and holds no root.
/// - A `stack_low` outside the stack `thread_enter` named is on a fiber's.
///   The runtime registers that stack as a root, with every fiber that is
///   running or suspended, and the host reads the thread's own stack whole,
///   as far as it is mapped.
/// - Either slot may wait for a collection. So may `thread_enter` and
///   `thread_leave`. The runtime calls them while it holds no lock that
///   another counted thread waits for outside a region.
/// - A thread can leave, and make a last pair after that, while its thread
///   locals are dropped.
///
/// `thread_block` wakes a collector that waits for the thread.
/// `thread_unblock` does not return while the world is stopping or stopped,
/// and the thread counts as stopped until it does.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct HostHeap {
    /// [`HOST_HEAP_VERSION`].
    pub version: u32,
    /// `size_of::<HostHeap>()` as the host built it; slots appended by a
    /// later version lie past a size an older host gives.
    pub size: u32,
    /// Passed back to every slot.
    pub context: *mut c_void,
    pub alloc: unsafe extern "C" fn(cx: *mut c_void, size: usize, kind: HeapKind) -> *mut u8,
    pub free: unsafe extern "C" fn(cx: *mut c_void, ptr: *mut u8),
    pub realloc: unsafe extern "C" fn(cx: *mut c_void, ptr: *mut u8, size: usize) -> *mut u8,
    /// Whether `ptr` is a block of the host's heap, interior addresses
    /// included.
    pub owns: unsafe extern "C" fn(cx: *mut c_void, ptr: *const u8) -> bool,
    /// Memory outside the heap to scan word by word for as long as it is
    /// registered. Roots come and go on any thread, entered or not.
    pub add_root_range: unsafe extern "C" fn(cx: *mut c_void, start: *const u8, len: usize),
    /// A root whose spans `reader` gives at each collection, passed
    /// `start` and `word` as registered.
    pub add_root_spans:
        unsafe extern "C" fn(cx: *mut c_void, start: *const u8, word: usize, reader: SpanReader),
    /// Forget the root registered at `start`, either kind.
    pub remove_root_range: unsafe extern "C" fn(cx: *mut c_void, start: *const u8),
    /// The calling thread runs program code from here until
    /// `thread_leave`; its stack ends at `stack_top`. An idle thread is
    /// out, so one thread may enter and leave many times.
    pub thread_enter: unsafe extern "C" fn(cx: *mut c_void, stack_top: *const u8),
    pub thread_leave: unsafe extern "C" fn(cx: *mut c_void),
    /// Version 2. The word every new object of the described type starts
    /// with, asked once per type and layout; null leaves it 0.
    pub type_header:
        Option<unsafe extern "C" fn(cx: *mut c_void, info: *const HostTypeInfo) -> *const c_void>,
    /// Version 3. The calling thread is about to wait, with what it holds
    /// at `stack_low` and above. See [Waits](HostHeap#waits).
    pub thread_block: Option<unsafe extern "C" fn(cx: *mut c_void, stack_low: *const u8)>,
    /// Version 3. The wait is over: the calling thread runs program code
    /// again once this returns.
    pub thread_unblock: Option<unsafe extern "C" fn(cx: *mut c_void)>,
    /// Version 3, and optional beside the two above. The calling thread can
    /// stop here, as in `alloc`, for a collection that waits for it. Called
    /// from loops that poll, so it returns at once when none does. Without
    /// it the runtime makes an empty region.
    pub thread_safepoint: Option<unsafe extern "C" fn(cx: *mut c_void)>,
}

/// The size of a version-1 table, which ends before `type_header`.
const V1_SIZE: u32 = std::mem::offset_of!(HostHeap, type_header) as u32;
/// The size of a version-2 table, which ends before `thread_block`.
const V2_SIZE: u32 = std::mem::offset_of!(HostHeap, thread_block) as u32;

struct Installed(HostHeap);

// SAFETY: the host promises every slot may be called from any thread
// with its context.
unsafe impl Send for Installed {}
unsafe impl Sync for Installed {}

static HOST: OnceLock<Installed> = OnceLock::new();

/// The installed table has slots for a wait, so a [`blocking`] region does
/// something.
static REGIONS_COUNT: AtomicBool = AtomicBool::new(false);

/// Whether a [`blocking`] region does anything, for a plugin's copy of the
/// SDK to read before it makes one.
pub fn region_flag() -> &'static AtomicBool {
    &REGIONS_COUNT
}

/// Why [`install`] refused a table.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InstallError {
    /// A table already went in; the first stays.
    AlreadyInstalled,
    /// The table is of a layout this runtime does not read.
    Version { found: u32, expected: u32 },
    /// The table is shorter than the layout of the version it names.
    TooShort {
        version: u32,
        found: u32,
        expected: u32,
    },
    /// One of `thread_block` and `thread_unblock` came without the other.
    Unpaired,
}

impl std::fmt::Display for InstallError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            InstallError::AlreadyInstalled => write!(f, "a host heap is already installed"),
            InstallError::Version { found, expected } => write!(
                f,
                "the host heap table is version {found}; this runtime reads versions 1 to {expected}"
            ),
            InstallError::TooShort {
                version,
                found,
                expected,
            } => write!(
                f,
                "the host heap table is {found} bytes; version {version} needs {expected}"
            ),
            InstallError::Unpaired => write!(
                f,
                "the host heap table has one of thread_block and thread_unblock; it needs both or neither"
            ),
        }
    }
}

impl std::error::Error for InstallError {}

/// Make `table` the runtime's heap. Blocks allocated before keep their
/// own allocator; everything after comes from the host.
///
/// # Safety
/// Every slot must behave as [`HostHeap`] describes for the rest of the
/// process, and `table.context` must stay valid that long.
pub unsafe fn install(table: *const HostHeap) -> Result<(), InstallError> {
    // The version and size lead every layout.
    let (version, size) = unsafe { ((*table).version, (*table).size) };
    let expected = match version {
        1 => V1_SIZE,
        2 => V2_SIZE,
        HOST_HEAP_VERSION => std::mem::size_of::<HostHeap>() as u32,
        found => {
            return Err(InstallError::Version {
                found,
                expected: HOST_HEAP_VERSION,
            });
        }
    };
    if size < expected {
        return Err(InstallError::TooShort {
            version,
            found: size,
            expected,
        });
    }
    // Only the bytes the host's version has are read; the slots it
    // predates stay empty.
    let mut copy = std::mem::MaybeUninit::<HostHeap>::zeroed();
    unsafe {
        std::ptr::copy_nonoverlapping(
            table as *const u8,
            copy.as_mut_ptr() as *mut u8,
            expected as usize,
        )
    };
    let copy = unsafe { copy.assume_init() };
    if copy.thread_block.is_some() != copy.thread_unblock.is_some() {
        return Err(InstallError::Unpaired);
    }
    if HOST.set(Installed(copy)).is_err() {
        return Err(InstallError::AlreadyInstalled);
    }
    REGIONS_COUNT.store(knows_waits(), Ordering::SeqCst);
    // This crate's collector stays off from here, and what it rooted is
    // the host's to root now.
    crate::collector::disable();
    root_holds_again();
    Ok(())
}

/// The installed table. Every slot call starts here, so a debug build
/// refuses one made under a lock that a reader of spans takes.
#[inline]
pub(crate) fn installed() -> Option<&'static HostHeap> {
    #[cfg(debug_assertions)]
    READERS_LOCK.with(|held| {
        assert!(
            !held.get(),
            "a slot of the host heap is called under a lock that a span reader takes"
        )
    });
    HOST.get().map(|h| &h.0)
}

#[cfg(debug_assertions)]
thread_local! {
    /// The calling thread holds [`HOLDS`].
    static READERS_LOCK: Cell<bool> = const { Cell::new(false) };
}

#[cfg(debug_assertions)]
thread_local! {
    /// The calling thread said that it [`only_compiles`].
    static ONLY_COMPILES: Cell<bool> = const { Cell::new(false) };
}

/// The calling thread uses no object of the program's heap from here to its
/// end: what it reads and makes is the compiler's. A collector therefore
/// neither waits for it nor reads its stack, and it is not announced. It may
/// register and forget roots, which a thread outside the heap does too. A
/// debug build refuses it an allocation, a release and a [`hold`].
#[inline]
pub fn only_compiles() {
    #[cfg(debug_assertions)]
    ONLY_COMPILES.with(|only| only.set(true));
}

/// The calling thread uses an object of the program's heap.
#[inline(always)]
pub(crate) fn uses_heap() {
    // A thread may use the heap while its thread locals are dropped.
    #[cfg(debug_assertions)]
    assert!(
        !ONLY_COMPILES.try_with(Cell::get).unwrap_or(false),
        "a thread that only compiles uses the program's heap"
    );
}

/// Whether a host heap is installed.
#[inline]
pub fn is_installed() -> bool {
    HOST.get().is_some()
}

/// Storage the runtime keeps and frees itself, which holds pointers into
/// the program's heap: from the host as [`HeapKind::Held`], so its
/// collector scans it, or from the pool without one.
///
/// # Safety
/// As [`crate::pool_alloc::zyntax_alloc`]; release it with
/// [`crate::pool_alloc::zyntax_free`].
pub unsafe fn alloc_held(size: usize) -> *mut u8 {
    uses_heap();
    match installed() {
        Some(h) => (h.alloc)(h.context, size.max(1), HeapKind::Held),
        None => crate::pool_alloc::zyntax_alloc(size),
    }
}

/// A span root as registered with the host: the reader and length the
/// runtime registered it with. Its address is the word the host passes
/// back, so a reader finds it without a lookup a stopped thread could
/// hold a lock on.
struct SpanRoot {
    reader: crate::collector::RootSpans,
    len: usize,
}

/// Each span root's [`SpanRoot`], by start, for its removal. Readers never
/// take this lock.
static SPAN_ROOTS: Mutex<Option<HashMap<usize, usize>>> = Mutex::new(None);

unsafe extern "C" fn read_spans(start: *const u8, word: usize, visit: SpanVisit, cx: *mut c_void) {
    // SAFETY: `word` is a `SpanRoot` that stays until its root is removed.
    let root = unsafe { &*(word as *const SpanRoot) };
    (root.reader)(start, root.len, &mut |lo, hi| unsafe { visit(cx, lo, hi) });
}

pub(crate) fn add_root_range(h: &HostHeap, start: *const u8, len: usize) {
    unsafe { (h.add_root_range)(h.context, start, len) }
}

pub(crate) fn add_root_spans(
    h: &HostHeap,
    start: *const u8,
    len: usize,
    reader: crate::collector::RootSpans,
) {
    let root = Box::into_raw(Box::new(SpanRoot { reader, len })) as usize;
    let replaced = SPAN_ROOTS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_with(HashMap::new)
        .insert(start as usize, root);
    unsafe { (h.add_root_spans)(h.context, start, root, read_spans) }
    if let Some(old) = replaced {
        // SAFETY: made above for the root this registration replaced.
        drop(unsafe { Box::from_raw(old as *mut SpanRoot) });
    }
}

pub(crate) fn remove_root(h: &HostHeap, start: *const u8) {
    unsafe { (h.remove_root_range)(h.context, start) }
    let root = SPAN_ROOTS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_mut()
        .and_then(|m| m.remove(&(start as usize)));
    if let Some(root) = root {
        // SAFETY: the host no longer calls the reader with it.
        drop(unsafe { Box::from_raw(root as *mut SpanRoot) });
    }
}

/// A thread the runtime started, announced to the host's heap for as
/// long as the guard lives.
/// Made first thing on the thread, so its stack top is above anything the
/// thread later holds. Holds that address, 0 if not announced.
pub struct ThreadGuard(usize);

thread_local! {
    /// The calling thread is in the host's heap, by a guard.
    static ENTERED: Cell<bool> = const { Cell::new(false) };
    /// The guard of a thread that came by [`attach`], which leaves as the
    /// thread ends.
    static ATTACHED: RefCell<Option<ThreadGuard>> = const { RefCell::new(None) };
}

impl ThreadGuard {
    /// Inlined, so the stack top lies in the caller's frame, above every
    /// frame the caller then calls.
    #[inline(always)]
    pub fn enter() -> ThreadGuard {
        if !is_installed() {
            return ThreadGuard(0);
        }
        let top = 0u8;
        ThreadGuard::enter_below(std::hint::black_box(&top as *const u8) as usize)
    }

    fn enter_below(top: usize) -> ThreadGuard {
        let Some(h) = installed() else {
            return ThreadGuard(0);
        };
        unsafe { (h.thread_enter)(h.context, top as *const u8) };
        ENTERED.with(|e| e.set(true));
        ThreadGuard(top)
    }
}

impl Drop for ThreadGuard {
    fn drop(&mut self) {
        if self.0 != 0
            && let Some(h) = installed()
        {
            ENTERED.with(|e| e.set(false));
            unsafe { (h.thread_leave)(h.context) };
        }
    }
}

/// Addresses the runtime names from its own tables, which no collector
/// can read: each kept alive while held.
struct Holds {
    /// One entry per hold, so a block held twice stays until both go.
    addresses: Vec<usize>,
    registered: bool,
}

static HOLDS: Mutex<Holds> = Mutex::new(Holds {
    addresses: Vec::new(),
    registered: false,
});

/// The root [`HOLDS`] is registered under: its storage moves as it
/// grows, so the root is a fixed address read through [`hold_spans`].
static HOLDS_ROOT: u8 = 0;

/// [`HOLDS`], locked. [`hold_spans`] takes the lock while the collector
/// holds the world, so a thread that holds it calls no slot of the table.
struct HeldHolds(MutexGuard<'static, Holds>);

fn lock_holds() -> HeldHolds {
    let guard = HOLDS.lock().unwrap_or_else(|e| e.into_inner());
    #[cfg(debug_assertions)]
    READERS_LOCK.with(|held| held.set(true));
    HeldHolds(guard)
}

#[cfg(debug_assertions)]
impl Drop for HeldHolds {
    fn drop(&mut self) {
        READERS_LOCK.with(|held| held.set(false));
    }
}

impl std::ops::Deref for HeldHolds {
    type Target = Holds;
    fn deref(&self) -> &Holds {
        &self.0
    }
}

impl std::ops::DerefMut for HeldHolds {
    fn deref_mut(&mut self) -> &mut Holds {
        &mut self.0
    }
}

fn hold_spans(_start: *const u8, _len: usize, visit: &mut dyn FnMut(usize, usize)) {
    // No thread allocates while it holds the lock, so none is stopped
    // holding it.
    let holds = lock_holds();
    let lo = holds.addresses.as_ptr() as usize;
    visit(
        lo,
        lo + holds.addresses.len() * std::mem::size_of::<usize>(),
    );
}

/// Keep `address`, a program object the runtime is about to name from a
/// table of its own, alive until [`unhold`].
pub fn hold(address: *const u8) {
    uses_heap();
    // With no collector nothing reads the holds, and none is turned on
    // once a program has run.
    if address.is_null() || !crate::collector::roots_wanted() {
        return;
    }
    // The set's storage grows outside its lock: a collection reads it
    // with every mutator stopped at an allocation, so none may stop there
    // holding the lock.
    let mut holds = lock_holds();
    while holds.addresses.len() == holds.addresses.capacity() {
        let want = (holds.addresses.capacity() * 2).max(64);
        drop(holds);
        let mut grown: Vec<usize> = Vec::with_capacity(want);
        holds = lock_holds();
        if grown.capacity() > holds.addresses.capacity() {
            grown.extend_from_slice(&holds.addresses);
            std::mem::swap(&mut holds.addresses, &mut grown);
        }
        drop(holds);
        drop(grown);
        holds = lock_holds();
    }
    holds.addresses.push(address as usize);
    if !holds.registered && crate::collector::roots_wanted() {
        holds.registered = true;
        drop(holds);
        crate::collector::add_root_range_with(&HOLDS_ROOT as *const u8, 1, hold_spans);
    }
}

/// Register the holds as a root again once a collector forgot its roots
/// on being turned on.
pub(crate) fn root_holds_again() {
    let mut holds = lock_holds();
    holds.registered = !holds.addresses.is_empty();
    if holds.registered {
        drop(holds);
        crate::collector::add_root_range_with(&HOLDS_ROOT as *const u8, 1, hold_spans);
    }
}

/// Give up one [`hold`] of `address`.
pub fn unhold(address: *const u8) {
    if address.is_null() {
        return;
    }
    let mut holds = lock_holds();
    if let Some(i) = holds.addresses.iter().rposition(|a| *a == address as usize) {
        holds.addresses.swap_remove(i);
    }
}

thread_local! {
    /// How many [`blocking`] regions the calling thread is in.
    static REGIONS: Cell<u32> = const { Cell::new(0) };
}

/// The calling thread's place in one more region, which ends when this
/// drops, so on a panic too.
struct Region {
    /// The outermost region's `thread_unblock`.
    unblock: Option<(&'static HostHeap, unsafe extern "C" fn(*mut c_void))>,
}

impl Drop for Region {
    fn drop(&mut self) {
        REGIONS.with(|n| n.set(n.get() - 1));
        if let Some((h, unblock)) = self.unblock {
            unsafe { unblock(h.context) };
        }
    }
}

/// Run `f` as a blocking region of the program's heap: a collection on
/// another thread does not wait for this one until `f` returns. `f` waits;
/// it touches no heap object, allocates nothing there, and registers and
/// forgets no root. What the caller holds is read meanwhile, and a heap
/// pointer that only `f`'s own frames hold is not. Where there is no such
/// heap, or its table has no slots for a wait, `f` just runs.
///
/// The region's end can wait for a collection, so the caller holds no lock
/// that another thread waits for outside a region. [`lock`] is such a wait.
#[inline]
pub fn blocking<R>(f: impl FnOnce() -> R) -> R {
    match installed() {
        Some(h) => match (h.thread_block, h.thread_unblock) {
            (Some(block), Some(unblock)) => region(h, block, unblock, f),
            _ => f(),
        },
        None => f(),
    }
}

#[inline(never)]
fn region<R>(
    h: &'static HostHeap,
    block: unsafe extern "C" fn(*mut c_void, *const u8),
    unblock: unsafe extern "C" fn(*mut c_void),
    f: impl FnOnce() -> R,
) -> R {
    // A pointer the caller keeps in a register alone lies in this frame
    // until the host counts the thread as running again.
    let mut regs = [0usize; 12];
    let outermost = REGIONS.with(|n| n.replace(n.get() + 1)) == 0;
    let region = Region {
        unblock: outermost.then_some((h, unblock)),
    };
    if outermost {
        crate::collector::spill_callee_saved(&mut regs);
        unsafe { block(h.context, regs.as_ptr().cast()) };
    }
    let result = f();
    drop(region);
    std::hint::black_box(&regs);
    result
}

/// Lock `mutex`, waiting for it in a [`blocking`] region: for a lock that
/// both program code and a thread that can be stopped take. The wait gives
/// the lock up inside the region, whose end can wait for a collection, and
/// takes it again outside.
pub fn lock<T>(mutex: &Mutex<T>) -> LockResult<MutexGuard<'_, T>> {
    if !knows_waits() {
        return mutex.lock();
    }
    loop {
        match mutex.try_lock() {
            Ok(guard) => return Ok(guard),
            Err(TryLockError::Poisoned(e)) => return Err(e),
            Err(TryLockError::WouldBlock) => blocking(|| drop(mutex.lock())),
        }
    }
}

/// One turn of a wait that polls: give the processor up, and stop for a
/// collection that waits for this thread. No region, which would count as
/// a wait each time; a wait that goes on sleeps in one instead.
pub fn yield_now() {
    safepoint();
    std::thread::yield_now();
}

/// A value whose drop waits, for threads it joins say: it drops in a
/// [`blocking`] region, so it holds no object of the heap and no root.
pub struct DropsInRegion<T>(ManuallyDrop<T>);

impl<T> DropsInRegion<T> {
    pub fn new(value: T) -> Self {
        Self(ManuallyDrop::new(value))
    }
}

impl<T> std::ops::Deref for DropsInRegion<T> {
    type Target = T;
    fn deref(&self) -> &T {
        &self.0
    }
}

impl<T> Drop for DropsInRegion<T> {
    fn drop(&mut self) {
        // SAFETY: dropped here alone, and not used again.
        blocking(|| unsafe { ManuallyDrop::drop(&mut self.0) });
    }
}

/// Whether the installed heap counts a thread in [`blocking`] as stopped.
fn knows_waits() -> bool {
    installed().is_some_and(|h| h.thread_block.is_some())
}

/// Whether a collector counts a thread in [`blocking`] as running, its
/// table having no slots for a wait.
pub(crate) fn blocking_counts_as_running() -> bool {
    is_installed() && !knows_waits()
}

/// Stop here while a collection on another thread waits for this one.
#[inline]
pub fn safepoint() {
    let Some(h) = installed() else {
        return;
    };
    match h.thread_safepoint {
        // A thread in a region counts as stopped already.
        Some(poll) if REGIONS.with(|n| n.get()) == 0 => unsafe { poll(h.context) },
        Some(_) => {}
        None => blocking(|| ()),
    }
}

/// Whether the installed heap is this crate's own, which reads the fibers
/// of each thread from where that thread stopped. Any other is given each
/// fiber's stack as a root.
pub fn reads_fibers_itself() -> bool {
    #[cfg(unix)]
    {
        crate::immix_heap::active()
    }
    #[cfg(not(unix))]
    {
        false
    }
}

/// Count the calling thread among those a collection reads, until it ends.
/// A thread the runtime or a plugin started, and the host did not enter
/// itself, calls it before it takes a pointer of the program's.
pub fn attach() {
    #[cfg(unix)]
    if crate::immix_heap::active() {
        return crate::immix_heap::attach();
    }
    if !is_installed() || ENTERED.with(Cell::get) {
        return;
    }
    // The stack above this frame may hold pointers already, so its end is
    // the top; the last words of it are the system's.
    let top = crate::collector::host_stack_top().saturating_sub(16);
    if top != 0 {
        // Made once the thread is in: values of a thread are dropped latest
        // first, so this one goes before what the host made for the thread.
        let guard = ThreadGuard::enter_below(top);
        ATTACHED.with(|a| *a.borrow_mut() = Some(guard));
    }
}

/// How many holds are outstanding (diagnostics and tests).
pub fn hold_count() -> usize {
    lock_holds().addresses.len()
}

/// One [`hold`] of an address, given up when the guard drops: for an
/// entry of a runtime table that names a program object, kept with it.
#[derive(Debug)]
pub struct Hold(usize);

impl Hold {
    pub fn new(address: *const u8) -> Hold {
        hold(address);
        Hold(address as usize)
    }
}

impl Drop for Hold {
    fn drop(&mut self) {
        unhold(self.0 as *const u8);
    }
}

/// A table over the system allocator, which collects nothing: what a
/// host's table must do, in its simplest form, and a way to run any
/// program through the seam.
pub mod reference {
    use super::{HeapKind, HostHeap, SpanReader};
    use std::collections::BTreeMap;
    use std::ffi::c_void;
    use std::sync::Mutex;

    static BLOCKS: Mutex<BTreeMap<usize, usize>> = Mutex::new(BTreeMap::new());

    fn layout(size: usize) -> std::alloc::Layout {
        std::alloc::Layout::from_size_align(size.max(16), 16).expect("a block layout")
    }

    unsafe extern "C" fn alloc(_cx: *mut c_void, size: usize, _kind: HeapKind) -> *mut u8 {
        let p = unsafe { std::alloc::alloc_zeroed(layout(size)) };
        if !p.is_null() {
            BLOCKS
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(p as usize, size);
        }
        p
    }

    unsafe extern "C" fn free(_cx: *mut c_void, ptr: *mut u8) {
        let size = BLOCKS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&(ptr as usize));
        if let Some(size) = size {
            unsafe { std::alloc::dealloc(ptr, layout(size)) };
        }
    }

    unsafe extern "C" fn realloc(cx: *mut c_void, ptr: *mut u8, size: usize) -> *mut u8 {
        let old = BLOCKS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&(ptr as usize))
            .copied();
        let Some(old) = old else {
            return std::ptr::null_mut();
        };
        let fresh = unsafe { alloc(cx, size, HeapKind::Collected) };
        if !fresh.is_null() {
            unsafe {
                std::ptr::copy_nonoverlapping(ptr, fresh, old.min(size));
                free(cx, ptr);
            }
        }
        fresh
    }

    unsafe extern "C" fn owns(_cx: *mut c_void, ptr: *const u8) -> bool {
        let a = ptr as usize;
        BLOCKS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .range(..=a)
            .next_back()
            .is_some_and(|(start, size)| a < start + (*size).max(1))
    }

    unsafe extern "C" fn add_root_range(_cx: *mut c_void, _start: *const u8, _len: usize) {}
    unsafe extern "C" fn add_root_spans(
        _cx: *mut c_void,
        _start: *const u8,
        _len: usize,
        _reader: SpanReader,
    ) {
    }
    unsafe extern "C" fn remove_root_range(_cx: *mut c_void, _start: *const u8) {}
    unsafe extern "C" fn thread_enter(_cx: *mut c_void, _top: *const u8) {}
    unsafe extern "C" fn thread_leave(_cx: *mut c_void) {}

    /// The table.
    pub fn table() -> HostHeap {
        HostHeap {
            version: super::HOST_HEAP_VERSION,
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
            thread_block: None,
            thread_unblock: None,
            thread_safepoint: None,
        }
    }
}

/// The word objects of the type `descriptor` describes start with: the
/// host heap's answer, or 0 without one or without its `type_header`.
pub fn type_header(descriptor: &crate::object_header::TypeDescriptor) -> u64 {
    use crate::object_header::FieldKind;
    use std::ffi::CString;
    let Some(h) = installed() else {
        return 0;
    };
    let Some(slot) = h.type_header else {
        return 0;
    };
    let text = |s: &str| CString::new(s.replace('\0', "")).unwrap_or_default();
    let name = text(&descriptor.name);
    let names: Vec<CString> = descriptor.fields.iter().map(|f| text(&f.name)).collect();
    let types: Vec<Option<CString>> = descriptor
        .fields
        .iter()
        .map(|f| match &f.kind {
            FieldKind::Object(t) => Some(text(t)),
            _ => None,
        })
        .collect();
    let fields: Vec<HostFieldInfo> = descriptor
        .fields
        .iter()
        .enumerate()
        .map(|(i, f)| HostFieldInfo {
            name: names[i].as_ptr(),
            offset: f.offset as u32,
            size: f.size as u32,
            kind: match f.kind {
                FieldKind::Int => HostFieldKind::Int,
                FieldKind::UInt => HostFieldKind::UInt,
                FieldKind::Float => HostFieldKind::Float,
                FieldKind::Bool => HostFieldKind::Bool,
                FieldKind::Str => HostFieldKind::Str,
                FieldKind::Object(_) => HostFieldKind::Object,
                FieldKind::Any => HostFieldKind::Any,
                FieldKind::Pointer => HostFieldKind::Pointer,
                FieldKind::Raw => HostFieldKind::Raw,
            },
            type_name: types[i].as_ref().map_or(std::ptr::null(), |t| t.as_ptr()),
        })
        .collect();
    let info = HostTypeInfo {
        name: name.as_ptr(),
        size: descriptor.size as u32,
        field_count: fields.len() as u32,
        fields: fields.as_ptr(),
    };
    unsafe { slot(h.context, &info) as u64 }
}

/// `ZYNTAX_HOST_HEAP=reference` runs the program on [`reference`]'s
/// table: everything through the seam, nothing collected. Safe; slower.
/// `=immix` runs it on [`crate::immix_heap`]. Safe; changes memory use
/// and speed.
pub fn install_from_env() {
    match std::env::var("ZYNTAX_HOST_HEAP").as_deref() {
        Ok("reference") => {
            let _ = unsafe { install(&reference::table()) };
        }
        #[cfg(unix)]
        Ok("immix") => match crate::immix_heap::table() {
            Some(table) => {
                let _ = unsafe { install(&table) };
            }
            None => eprintln!("ZYNTAX_HOST_HEAP=immix: the heap could not be reserved"),
        },
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[cfg(debug_assertions)]
    fn no_slot_call_under_the_lock_of_the_holds() {
        let call = || std::panic::catch_unwind(|| installed().is_some());
        let holds = lock_holds();
        let refused = call();
        drop(holds);
        assert!(refused.is_err(), "a slot call under the lock");
        assert!(call().is_ok(), "a slot call after it");
    }
}
