//! Which benchmark kernel accounts for the memory the suite uses.
//!
//! Peak RSS for a full run is measured in gigabytes, which is far more
//! than any kernel's buffers. This loads each kernel the way the suite
//! does, one at a time, and reports resident size after each, so the
//! growth can be attributed to a kernel rather than to the harness.

mod resident;

use std::panic::AssertUnwindSafe;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::time::Duration;
use zynml::ZynML;

/// How long one kernel may run before the probe fails on it: many
/// times what any kernel takes on Linux or macOS, so it fires only on
/// one that does not return.
const KERNEL_LIMIT: Duration = Duration::from_secs(120);

/// Runs kernels one at a time on a thread of its own, so the test
/// thread can give up on one that does not return and name it. The one
/// thread runs every kernel of a test, as the test thread itself did,
/// so the allocator's thread-local free lists carry over between them.
struct Prober {
    jobs: Sender<PathBuf>,
    done: Receiver<std::thread::Result<()>>,
}

impl Prober {
    fn new() -> Prober {
        let (jobs, queue) = mpsc::channel::<PathBuf>();
        let (report, done) = mpsc::channel();
        // No stack size of its own: it gets the one the harness gives
        // its test threads, which `RUST_MIN_STACK` sets.
        std::thread::Builder::new()
            .name("kernel probe".into())
            .spawn(move || {
                for path in queue {
                    let ran = std::panic::catch_unwind(AssertUnwindSafe(|| run_kernel(&path)));
                    if report.send(ran).is_err() {
                        break;
                    }
                }
            })
            .expect("spawn the probe thread");
        Prober { jobs, done }
    }

    /// Run one kernel, failing the test with its name when it does not
    /// return within [`KERNEL_LIMIT`]. The name goes straight to the
    /// process's stderr first, past the test harness's capture, so it
    /// is in the log however the run ends.
    fn run(&self, path: &Path) {
        use std::io::Write;
        let name = path.file_stem().unwrap_or_default().to_string_lossy();
        let _ = writeln!(std::io::stderr(), "[probe] {name}");
        self.jobs
            .send(path.to_path_buf())
            .expect("the probe thread has gone");
        match self.done.recv_timeout(KERNEL_LIMIT) {
            Ok(Ok(())) => {}
            Ok(Err(panic)) => std::panic::resume_unwind(panic),
            Err(RecvTimeoutError::Timeout) => panic!(
                "kernel `{name}` did not return within {} s",
                KERNEL_LIMIT.as_secs()
            ),
            Err(RecvTimeoutError::Disconnected) => {
                panic!("the probe thread ended while running `{name}`")
            }
        }
    }
}

/// Load and run one kernel the way one harness iteration does, then
/// drop it.
fn run_kernel(path: &Path) {
    let Ok(src) = std::fs::read_to_string(path) else {
        return;
    };
    let Ok(mut rt) = ZynML::new() else {
        return;
    };
    if rt.load_source(&src).is_ok() {
        let _ = rt.call_with_result::<i64>("main");
    }
}

fn kernels() -> Vec<PathBuf> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("benchmarks");
    let mut v: Vec<PathBuf> = std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x == "zynml"))
        .collect();
    v.sort();
    v
}

/// Passes run after the first, over which growth is averaged.
const LATER_PASSES: i64 = 3;

/// A later pass over the same kernels must not cost what the first did.
/// The first pays for compilation and allocator arenas, so growth after
/// it is storage a program kept.
///
/// The bound is a fraction of the first pass's growth: a program that
/// allocates per iteration and releases nothing makes every pass cost
/// what the first did, while an absolute bound would follow how much this
/// set of kernels allocates. Averaging over later passes damps how a
/// reading moves both ways between passes, which a leak does not.
#[test]
fn a_later_pass_does_not_cost_what_the_first_did() {
    let files = kernels();
    let probe = Prober::new();
    let pass = |number: i64| {
        for f in &files {
            probe.run(f);
        }
        let after = resident::mb() as i64;
        println!("  after pass {number}: {after} MB");
        after
    };
    let before_first = resident::mb() as i64;
    let after_first = pass(1);
    let mut after_last = after_first;
    for later in 0..LATER_PASSES {
        after_last = pass(later + 2);
    }
    let growth = (after_last - after_first) / LATER_PASSES;
    let first_growth = (after_first - before_first).max(1);
    println!("  first-pass growth: {first_growth} MB");
    println!("  growth per later pass: {growth} MB");
    assert!(
        growth * 2 < first_growth,
        "each later pass grew {growth} MB against the first pass's \
         {first_growth} MB. A pass that costs anything like the first \
         is the shape of a program allocating per iteration and \
         releasing nothing."
    );

    // Attribute what is left, now that first-time costs are paid.
    println!("\n  one more pass, per kernel:");
    let mut prev = resident::mb();
    for f in &files {
        let name = f.file_stem().unwrap().to_string_lossy().to_string();
        probe.run(f);
        let now = resident::mb();
        let d = now as i64 - prev as i64;
        if d != 0 {
            println!("    {name:<34}{d:>6} MB");
        }
        prev = now;
    }
}

/// Prints what each kernel adds. It has no bound, and the reading covers
/// the whole process, so it runs on request and not beside the test above.
#[test]
#[ignore = "a report: run with --ignored --nocapture"]
fn report_memory_per_kernel() {
    let probe = Prober::new();
    let base = resident::mb();
    println!("\n  {:<34}{:>10}{:>10}", "kernel", "after MB", "delta MB");
    println!("  {}", "-".repeat(54));
    let mut prev = base;
    let mut rows: Vec<(String, u64)> = Vec::new();
    for f in kernels() {
        let name = f.file_stem().unwrap().to_string_lossy().to_string();
        probe.run(&f);
        let now = resident::mb();
        println!("  {:<34}{:>10}{:>10}", name, now, now as i64 - prev as i64);
        rows.push((name, now.saturating_sub(prev)));
        prev = now;
    }
    println!("  {}", "-".repeat(54));
    println!(
        "  start {base} MB, end {prev} MB, growth {} MB",
        prev - base
    );
    rows.sort_by_key(|(_, d)| std::cmp::Reverse(*d));
    println!("\n  largest contributors:");
    for (name, d) in rows.iter().take(5) {
        println!("    {name:<32}{d:>8} MB");
    }
}
