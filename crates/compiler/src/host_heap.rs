//! A host's heap as the runtime's: the seam an embedder fills so that
//! what a program allocates comes from the host's allocator, and what the
//! runtime roots is reported to the host's collector.
//!
//! The host installs a [`HostHeap`] table once. From then on
//! [`crate::pool_alloc`]'s allocation entry points delegate to it, root
//! ranges are registered with it rather than with this crate's collector
//! (which stays off), and every thread the runtime starts announces itself
//! before it runs program code. Without a table nothing changes.

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::{Mutex, OnceLock};

/// The table layout this runtime reads. A host fills [`HostHeap::version`]
/// with it, or with an earlier version, whose table ends before the
/// slots later versions append.
pub const HOST_HEAP_VERSION: u32 = 2;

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
    /// registered.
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
}

/// The size of a version-1 table, which ends before `type_header`.
const V1_SIZE: u32 = std::mem::offset_of!(HostHeap, type_header) as u32;

struct Installed(HostHeap);

// SAFETY: the host promises every slot may be called from any thread
// with its context.
unsafe impl Send for Installed {}
unsafe impl Sync for Installed {}

static HOST: OnceLock<Installed> = OnceLock::new();

/// Why [`install`] refused a table.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InstallError {
    /// A table already went in; the first stays.
    AlreadyInstalled,
    /// The table is of a layout this runtime does not read.
    Version { found: u32, expected: u32 },
    /// The table is shorter than this version's layout.
    TooShort { found: u32, expected: u32 },
}

impl std::fmt::Display for InstallError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            InstallError::AlreadyInstalled => write!(f, "a host heap is already installed"),
            InstallError::Version { found, expected } => write!(
                f,
                "the host heap table is version {found}; this runtime reads version {expected}"
            ),
            InstallError::TooShort { found, expected } => write!(
                f,
                "the host heap table is {found} bytes; version {HOST_HEAP_VERSION} needs {expected}"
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
    if HOST.set(Installed(copy)).is_err() {
        return Err(InstallError::AlreadyInstalled);
    }
    // This crate's collector stays off from here, and what it rooted is
    // the host's to root now.
    crate::collector::disable();
    root_holds_again();
    Ok(())
}

#[inline]
pub(crate) fn installed() -> Option<&'static HostHeap> {
    HOST.get().map(|h| &h.0)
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
/// long as the guard lives, but for the waits [`ThreadGuard::idle`] makes.
/// Made first thing on the thread, so its stack top is above anything the
/// thread later holds. Holds that address, 0 while not announced.
pub struct ThreadGuard(usize);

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
        ThreadGuard(top)
    }

    fn leave(&mut self) -> usize {
        let top = std::mem::take(&mut self.0);
        if top != 0
            && let Some(h) = installed()
        {
            unsafe { (h.thread_leave)(h.context) };
        }
        top
    }

    /// Run `wait` with the thread out of the host's heap, whose collector
    /// then neither waits for the thread nor reads its stack, and enter
    /// again, under the same stack top, if it gives something. A thread
    /// with nothing more to do stays out.
    ///
    /// Only for a thread between jobs: neither its frames nor its thread
    /// locals may hold a pointer into the heap across the call. Entering
    /// can wait for a collection, so no announced thread may be waiting
    /// for this one to get through it.
    pub(crate) fn idle<R>(&mut self, wait: impl FnOnce() -> Option<R>) -> Option<R> {
        let top = self.leave();
        let found = wait()?;
        if top != 0 {
            *self = ThreadGuard::enter_below(top);
        }
        Some(found)
    }
}

impl Drop for ThreadGuard {
    fn drop(&mut self) {
        self.leave();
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

fn hold_spans(_start: *const u8, _len: usize, visit: &mut dyn FnMut(usize, usize)) {
    // No thread allocates while it holds the lock, so none is stopped
    // holding it.
    let holds = HOLDS.lock().unwrap_or_else(|e| e.into_inner());
    let lo = holds.addresses.as_ptr() as usize;
    visit(
        lo,
        lo + holds.addresses.len() * std::mem::size_of::<usize>(),
    );
}

/// Keep `address`, a program object the runtime is about to name from a
/// table of its own, alive until [`unhold`].
pub fn hold(address: *const u8) {
    // With no collector nothing reads the holds, and none is turned on
    // once a program has run.
    if address.is_null() || !crate::collector::roots_wanted() {
        return;
    }
    // The set's storage grows outside its lock: a collection reads it
    // with every mutator stopped at an allocation, so none may stop there
    // holding the lock.
    let mut holds = HOLDS.lock().unwrap_or_else(|e| e.into_inner());
    while holds.addresses.len() == holds.addresses.capacity() {
        let want = (holds.addresses.capacity() * 2).max(64);
        drop(holds);
        let mut grown: Vec<usize> = Vec::with_capacity(want);
        holds = HOLDS.lock().unwrap_or_else(|e| e.into_inner());
        if grown.capacity() > holds.addresses.capacity() {
            grown.extend_from_slice(&holds.addresses);
            std::mem::swap(&mut holds.addresses, &mut grown);
        }
        drop(holds);
        drop(grown);
        holds = HOLDS.lock().unwrap_or_else(|e| e.into_inner());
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
    let mut holds = HOLDS.lock().unwrap_or_else(|e| e.into_inner());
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
    let mut holds = HOLDS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(i) = holds.addresses.iter().rposition(|a| *a == address as usize) {
        holds.addresses.swap_remove(i);
    }
}

/// Run `f` as a blocking region of the program's heap: a collection on
/// another thread does not wait for this one until `f` returns, and `f`
/// touches no heap object. Where there is no such heap, `f` just runs.
pub fn blocking<R>(f: impl FnOnce() -> R) -> R {
    #[cfg(unix)]
    {
        crate::immix_heap::blocking(f)
    }
    #[cfg(not(unix))]
    {
        f()
    }
}

/// Whether a collector counts a thread in [`blocking`] as running: a
/// host's does, as its table has no slot for the wait. An idle thread then
/// leaves the heap instead ([`ThreadGuard::idle`]).
pub(crate) fn blocking_counts_as_running() -> bool {
    // This crate's own heap does know a waiting thread.
    #[cfg(unix)]
    {
        is_installed() && !crate::immix_heap::active()
    }
    #[cfg(not(unix))]
    {
        is_installed()
    }
}

/// Stop here while a collection on another thread waits for this one.
pub fn safepoint() {
    #[cfg(unix)]
    crate::immix_heap::safepoint();
}

/// Count the calling thread among those a collection reads. A thread
/// that runs program code calls it before it takes a pointer.
pub fn attach() {
    #[cfg(unix)]
    crate::immix_heap::attach();
}

/// How many holds are outstanding (diagnostics and tests).
pub fn hold_count() -> usize {
    HOLDS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .addresses
        .len()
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
