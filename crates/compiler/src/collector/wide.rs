//! Marking on several threads.
//!
//! The mutator is stopped for the whole of a collection, so any number
//! of threads can read the blocks it reached. A thread that reaches a
//! block records it in a byte of the slab's claim map with a plain
//! store, which does not hold up its later loads as an atomic OR into
//! the mark bits would. Two threads that reach a block at the same
//! moment may both read it; none misses one. When the threads are done
//! they fold the claim maps into the mark bits.
//!
//! Threads pass work to each other in chunks: a thread with more than it
//! needs gives the oldest half of its work list to the queue when another
//! is waiting, and a thread with none takes a chunk from it. The oldest
//! entries lead to the largest unread parts of the heap, so a chunk keeps
//! its taker busy for a while. Marking is over when every thread is
//! waiting and the queue is empty.
//!
//! The helper threads never allocate from the pool and never read a
//! stack. They live for the life of the process and sleep between
//! collections.

use std::collections::{BTreeMap, HashSet};
use std::hash::BuildHasherDefault;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock};
use std::time::Duration;

use super::{Marker, PageCache, READ_AHEAD, SEEN, SlabHasher, SlabTable, bit, mapped, prefetch};
use crate::pool_alloc;

/// How long the collecting thread marks alone before helpers may join,
/// so that a collection that is over soon never pays to wake them.
const BUDGET: Duration = Duration::from_micros(100);

/// Blocks waiting, past the budget, that are worth sharing.
pub(super) const WAITING: usize = 32;

/// Bytes newly reached while the collecting thread read alone, past
/// which the structure is taken to go on.
pub(super) const GROWTH: usize = 256 << 10;

/// Blocks the collecting thread reads between looks at the clock.
pub(super) const LOOK_EVERY: usize = 32;

/// `ZYNTAX_GC_WIDE_US=n` sets the microseconds the collecting thread
/// marks alone before helpers join; 0 has them from the start, which is
/// how a test exercises them. Safe: it changes who does the work.
pub(super) fn budget() -> Duration {
    static N: OnceLock<Duration> = OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("ZYNTAX_GC_WIDE_US")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .map_or(BUDGET, Duration::from_micros)
    })
}

/// Threads that mark, counting the collecting one, unless
/// `ZYNTAX_GC_THREADS` says otherwise.
const DEFAULT_THREADS: usize = 4;
const MAX_THREADS: usize = 16;

/// Times a thread with nothing to read looks for given work before it
/// sleeps.
const LOOKS: usize = 4000;

/// The longest run of a block one thread reads before the rest of it
/// can go to another.
const PIECE: usize = 32 << 10;

/// Threads that help mark, besides the collecting one. `ZYNTAX_GC_THREADS=n`
/// sets how many mark in all; 1 marks on one thread. Safe: it changes
/// who does the work, not what is reached.
pub(super) fn helpers() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        if cfg!(target_arch = "wasm32") {
            return 0;
        }
        std::env::var("ZYNTAX_GC_THREADS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|n| *n >= 1)
            .unwrap_or_else(|| {
                std::thread::available_parallelism()
                    .map_or(1, |n| n.get())
                    .min(DEFAULT_THREADS)
            })
            .min(MAX_THREADS)
            - 1
    })
}

fn locked<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// What a helper thread runs for one collection.
#[derive(Clone, Copy)]
struct Job(&'static (dyn Fn() + Sync));

struct Slot {
    generation: u64,
    job: Option<Job>,
    /// Helpers still running the current job.
    outstanding: usize,
}

struct PoolState {
    slot: Mutex<Slot>,
    start: Condvar,
    finished: Condvar,
}

/// Helper threads that sleep until a collection gives them a job.
struct Pool {
    state: Arc<PoolState>,
    helpers: usize,
}

fn helper(state: Arc<PoolState>) {
    let mut seen = 0u64;
    loop {
        let job = {
            let mut s = locked(&state.slot);
            while s.generation == seen {
                s = state.start.wait(s).unwrap_or_else(|e| e.into_inner());
            }
            seen = s.generation;
            s.job.expect("a job is posted with its generation")
        };
        (job.0)();
        let mut s = locked(&state.slot);
        s.outstanding -= 1;
        if s.outstanding == 0 {
            state.finished.notify_all();
        }
    }
}

fn pool() -> Option<&'static Pool> {
    static POOL: OnceLock<Option<Pool>> = OnceLock::new();
    POOL.get_or_init(|| {
        let want = helpers();
        if want == 0 {
            return None;
        }
        let state = Arc::new(PoolState {
            slot: Mutex::new(Slot {
                generation: 0,
                job: None,
                outstanding: 0,
            }),
            start: Condvar::new(),
            finished: Condvar::new(),
        });
        let mut live = 0;
        for _ in 0..want {
            let state = Arc::clone(&state);
            let spawned = std::thread::Builder::new()
                .name("zyntax-gc-mark".into())
                .stack_size(256 << 10)
                .spawn(move || helper(state));
            if spawned.is_err() {
                break;
            }
            live += 1;
        }
        (live > 0).then_some(Pool {
            state,
            helpers: live,
        })
    })
    .as_ref()
}

impl Pool {
    /// Runs `job` on every helper and on the calling thread, and returns
    /// when all have finished.
    fn run(&self, job: &(dyn Fn() + Sync)) {
        // SAFETY: this does not return until every helper has finished
        // the job, so none holds it past the borrow.
        let erased: &'static (dyn Fn() + Sync) = unsafe { std::mem::transmute(job) };
        {
            let mut s = locked(&self.state.slot);
            s.job = Some(Job(erased));
            s.outstanding = self.helpers;
            s.generation += 1;
        }
        self.state.start.notify_all();
        job();
        let mut s = locked(&self.state.slot);
        while s.outstanding > 0 {
            s = self
                .state
                .finished
                .wait(s)
                .unwrap_or_else(|e| e.into_inner());
        }
        s.job = None;
    }
}

/// Ends the process if marking unwinds: what was not reached would be
/// freed.
struct AbortOnPanic;

impl Drop for AbortOnPanic {
    fn drop(&mut self) {
        if std::thread::panicking() {
            eprintln!("[gc] a marking thread panicked");
            std::process::abort();
        }
    }
}

struct Queue {
    chunks: Vec<Vec<(usize, usize)>>,
    /// Threads waiting for a chunk.
    idle: usize,
    done: bool,
}

/// What the marking threads of one collection share.
struct Wide<'m> {
    bits: &'m SlabTable,
    lo: usize,
    hi: usize,
    large_spans: &'m HashSet<usize, BuildHasherDefault<SlabHasher>>,
    large: &'m BTreeMap<usize, usize>,
    large_marked: &'m Mutex<HashSet<usize>>,
    threads: usize,
    queue: Mutex<Queue>,
    wake: Condvar,
    /// Waiting threads no queued chunk is meant for, read without the
    /// lock by a thread deciding whether to give some work away.
    wanted: AtomicUsize,
    /// Chunks queued, read by a waiting thread before it takes the lock.
    queued: AtomicUsize,
    finished: AtomicBool,
    /// Bytes the threads marked, added up as each finishes.
    marked: AtomicUsize,
    /// Every slab, for the threads to fold the claim bytes of.
    slabs: Vec<usize>,
    joined: AtomicUsize,
}

impl Wide<'_> {
    /// The large block `a` lands in, by payload address and length.
    fn large_block(&self, a: usize) -> Option<(usize, usize)> {
        let slab = a & !(pool_alloc::SLAB_BYTES - 1);
        if !self.large_spans.contains(&slab) {
            return None;
        }
        let (&payload, &total) = self.large.range(..=a).next_back()?;
        let len = total - pool_alloc::SLAB_HEADER;
        (a < payload + len).then_some((payload, len))
    }

    fn mark_large(&self, payload: usize) -> bool {
        locked(self.large_marked).insert(payload)
    }

    /// Gives `chunk` to a waiting thread.
    fn give(&self, chunk: Vec<(usize, usize)>) {
        let mut q = locked(&self.queue);
        q.chunks.push(chunk);
        self.note(&q);
        drop(q);
        self.wake.notify_one();
    }

    /// Publishes what a thread outside the lock may look at.
    fn note(&self, q: &Queue) {
        self.queued.store(q.chunks.len(), Ordering::Relaxed);
        self.wanted
            .store(q.idle.saturating_sub(q.chunks.len()), Ordering::Relaxed);
    }

    /// A chunk of work, waiting for one if there is none; none once
    /// every thread is waiting, which is when nothing is left to read.
    /// A thread looks for a short while before it sleeps, since work
    /// that is given away is usually given soon.
    fn take(&self) -> Option<Vec<(usize, usize)>> {
        let mut q = locked(&self.queue);
        if let Some(chunk) = q.chunks.pop() {
            self.note(&q);
            return Some(chunk);
        }
        q.idle += 1;
        if q.idle == self.threads {
            q.done = true;
            self.finished.store(true, Ordering::Release);
            self.wake.notify_all();
            return None;
        }
        self.note(&q);
        drop(q);
        for _ in 0..LOOKS {
            if self.queued.load(Ordering::Relaxed) > 0 || self.finished.load(Ordering::Acquire) {
                break;
            }
            std::hint::spin_loop();
        }
        let mut q = locked(&self.queue);
        loop {
            if q.done {
                return None;
            }
            if let Some(chunk) = q.chunks.pop() {
                q.idle -= 1;
                self.note(&q);
                return Some(chunk);
            }
            q = self.wake.wait(q).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// One thread's part: take chunks and read them until none is left.
    fn participate(&self) {
        let _abort = AbortOnPanic;
        let mut walker = Walker {
            shared: self,
            cache: PageCache::new(),
            seen: [0; SEEN],
            seen_at: 0,
            work: Vec::new(),
            marked: 0,
        };
        walker.run();
        self.marked.fetch_add(walker.marked, Ordering::Relaxed);
        // Every thread is done reading once any is out of work, so each
        // folds its share of the slabs.
        let me = self.joined.fetch_add(1, Ordering::Relaxed);
        for &slab in self.slabs.iter().skip(me).step_by(self.threads) {
            if let Some(bits) = self.bits.peek(slab) {
                bits.fold();
            }
        }
    }
}

/// One marking thread's state.
struct Walker<'w, 'm> {
    shared: &'w Wide<'m>,
    cache: PageCache,
    seen: [usize; SEEN],
    seen_at: usize,
    /// Reached blocks still to read: base and length.
    work: Vec<(usize, usize)>,
    marked: usize,
}

impl Walker<'_, '_> {
    /// Take `a` for a pointer and claim what it lands in; a thread that
    /// finds a block unclaimed reads it.
    #[inline(always)]
    fn consider(&mut self, a: usize) {
        let s = self.shared;
        if a < s.lo || a >= s.hi || self.seen.contains(&a) {
            return;
        }
        let slab = a & !(pool_alloc::SLAB_BYTES - 1);
        let Some(bits) = s.bits.shared(&mut self.cache, slab) else {
            return self.consider_large(a);
        };
        let Some(idx) = bits.block_at(a - slab) else {
            return;
        };
        let (w, m) = bit(idx);
        // `marks` holds what the roots reached before the threads began
        // and is only read here; what the threads reach is in the claim
        // bytes.
        let marks = bits.marks[w].load(Ordering::Relaxed);
        let claim = bits.claim(idx);
        let claimed = claim.load(Ordering::Relaxed) != 0;
        let reached = (bits.free[w] | marks) & m != 0 || claimed;
        if !claimed && marks & m == 0 {
            claim.store(1, Ordering::Relaxed);
        }
        if reached {
            self.seen[self.seen_at] = a;
            self.seen_at = (self.seen_at + 1) % SEEN;
        } else {
            self.marked += bits.slot;
            self.work.push((slab + bits.base(idx), bits.slot));
        }
    }

    /// [`Self::consider`] of an address in no slab.
    #[inline(never)]
    fn consider_large(&mut self, a: usize) {
        let s = self.shared;
        if let Some((payload, len)) = s.large_block(a)
            && s.mark_large(payload)
        {
            if !mapped(payload, payload + len) {
                eprintln!(
                    "[gc] large block {payload:#x}..{:#x} is not mapped; skipped",
                    payload + len
                );
                return;
            }
            self.marked += len + pool_alloc::SLAB_HEADER;
            self.work.push((payload, len));
        }
    }

    /// Read every aligned word in `[lo, hi)` as a possible pointer,
    /// except one back into the range itself, which is reached already.
    fn scan(&mut self, lo: usize, hi: usize) {
        let (min, max) = (self.shared.lo, self.shared.hi);
        let mut p = (lo + 7) & !7;
        while p + 8 <= hi {
            // SAFETY: the range is a reached block or a large block that
            // was checked to be mapped, and nothing writes it while the
            // mutator is stopped.
            let w = unsafe { std::ptr::read_volatile(p as *const usize) };
            if min <= w && w < max && (w < lo || w >= hi) {
                self.consider(w);
            }
            p += 8;
        }
    }

    /// Gives the older half of the work list away if a thread waits.
    #[cold]
    fn share(&mut self) {
        let half = self.work.len() / 2;
        let chunk: Vec<(usize, usize)> = self.work.drain(..half).collect();
        self.shared.give(chunk);
    }

    fn run(&mut self) {
        // Blocks are asked of memory as they join this queue and read as
        // they leave it, so the loads of several overlap.
        let mut ahead = [(0usize, 0usize); READ_AHEAD];
        let (mut first, mut held) = (0usize, 0usize);
        loop {
            while held < READ_AHEAD {
                let Some(item) = self.work.pop() else { break };
                prefetch(item.0);
                ahead[(first + held) % READ_AHEAD] = item;
                held += 1;
            }
            if held == 0 {
                match self.shared.take() {
                    Some(chunk) => {
                        self.work = chunk;
                        continue;
                    }
                    None => break,
                }
            }
            let (base, mut len) = ahead[first];
            first = (first + 1) % READ_AHEAD;
            held -= 1;
            if len > PIECE {
                // The rest of a large block becomes work of its own.
                let end = base + len;
                let mut at = base + PIECE;
                while at < end {
                    let n = PIECE.min(end - at);
                    self.work.push((at, n));
                    at += n;
                }
                len = PIECE;
            }
            self.scan(base, base + len);
            if self.work.len() >= 2 && self.shared.wanted.load(Ordering::Relaxed) > 0 {
                self.share();
            }
        }
        // Cleared so that no later frame laid over this one holds a block
        // address a collection would take for a root.
        for entry in &mut ahead {
            // SAFETY: a write to a live local.
            unsafe { std::ptr::write_volatile(entry, (0, 0)) };
        }
        for word in &mut self.seen {
            // SAFETY: as above.
            unsafe { std::ptr::write_volatile(word, 0) };
        }
    }
}

/// Reads what `marker` has reached and what that reaches, on the
/// helper threads and this one, and says how many threads took part.
/// None when there are no helpers, with nothing done.
pub(super) fn drain(marker: &mut Marker<'_>) -> Option<usize> {
    let pool = pool()?;
    marker.bits.make_pages(marker.reg.slabs.iter().copied());
    let work = std::mem::take(&mut marker.work);
    let threads = pool.helpers + 1;
    let mut chunks = Vec::with_capacity(threads);
    let per = work.len().div_ceil(threads).max(1);
    for part in work.chunks(per) {
        chunks.push(part.to_vec());
    }
    let wide = Wide {
        bits: &marker.bits,
        lo: marker.lo,
        hi: marker.hi,
        large_spans: &marker.large_spans,
        large: &marker.reg.large,
        large_marked: &marker.large_marked,
        threads,
        queue: Mutex::new(Queue {
            chunks,
            idle: 0,
            done: false,
        }),
        wake: Condvar::new(),
        wanted: AtomicUsize::new(0),
        queued: AtomicUsize::new(0),
        finished: AtomicBool::new(false),
        marked: AtomicUsize::new(0),
        slabs: marker.reg.slabs.iter().copied().collect(),
        joined: AtomicUsize::new(0),
    };
    pool.run(&|| wide.participate());
    marker.marked_bytes += wide.marked.load(Ordering::Relaxed);
    Some(threads)
}
