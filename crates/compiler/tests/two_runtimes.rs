//! Several tiered backends live in one process: each answers the first
//! calls and the requests of its own functions, whichever was made,
//! loaded or stopped last.

#![cfg(feature = "cranelift-backend")]

mod common;

use std::sync::Barrier;

use common::Adders;
use zyntax_compiler::hir::HirModule;
use zyntax_compiler::osr;
use zyntax_typed_ast::InternedString;

#[test]
fn first_calls_in_turn_reach_their_own_runtime() {
    let (a, b, c) = (
        Adders::loaded(0, 8),
        Adders::loaded(100, 8),
        Adders::loaded(200, 8),
    );
    for at in 0..8 {
        a.check(at);
        b.check(at);
        c.check(at);
    }
}

#[test]
fn a_runtime_goes_on_when_another_stops() {
    let (older, mut stopped, newer) = (
        Adders::loaded(0, 4),
        Adders::loaded(100, 4),
        Adders::loaded(200, 4),
    );
    older.check(0);
    stopped.check(0);
    newer.check(0);
    drop(stopped);
    older.check(1);
    newer.check(1);

    // One stopped and used again starts over.
    stopped = Adders::loaded(300, 2);
    stopped.backend.shutdown();
    stopped.entries.clear();
    stopped.load(400, 2);
    stopped.check_all();

    drop(newer);
    older.check_all();
}

#[test]
fn modules_loaded_in_turn_keep_their_runtime() {
    let (mut a, mut b) = (Adders::loaded(0, 4), Adders::loaded(100, 4));
    a.load(10, 4);
    b.check(0);
    b.load(110, 4);
    a.check_all();
    b.check_all();
}

#[test]
fn threads_with_a_runtime_each_call_and_stop_side_by_side() {
    const THREADS: i32 = 8;
    let barrier = Barrier::new(THREADS as usize);
    std::thread::scope(|scope| {
        for thread in 0..THREADS {
            let barrier = &barrier;
            scope.spawn(move || {
                for round in 0..10 {
                    let adders = Adders::loaded(thread * 1000 + round * 10, 6);
                    if round == 0 {
                        barrier.wait();
                    }
                    adders.check_all();
                }
            });
        }
    });
}

/// A reload installs its runtime's requester anew, and no other's.
#[test]
fn requests_reach_their_own_runtime_after_a_reload() {
    let (mut a, b) = (Adders::loaded(0, 2), Adders::loaded(100, 2));
    let beads = |adders: &Adders| -> Vec<u64> {
        let (_, _, bead_of) = adders.backend.interpreter_bridge();
        adders.ids.iter().filter_map(|id| bead_of(*id)).collect()
    };
    let (beads_a, beads_b) = (beads(&a), beads(&b));
    assert_eq!((beads_a.len(), beads_b.len()), (2, 2));

    let mut edited = HirModule::new(InternedString::new_global("adders"));
    for (name, n) in [("add_0", 50), ("add_1", 1)] {
        let mut function = common::lazy_adder(name, n);
        function.attributes.deferred = false;
        edited.functions.insert(function.id, function);
    }
    let report = a.backend.reload_module(&edited).expect("a reload");
    assert_eq!(report.reloaded, ["add_0"]);

    let asked = osr::Requester::Compiled { site: osr::NO_SITE };
    for bead in beads_a.into_iter().chain(beads_b) {
        assert!(osr::run_promotion(bead, asked), "bead {bead} has no answer");
        assert!(osr::lazy_optimized_body(bead).is_some());
    }
    assert_eq!((a.entries[0].0)(1), 51);
    a.check(1);
    b.check_all();
}

/// Nothing can run a first call once its runtime is gone: the process
/// says so and stops, another runtime's compiler never being asked.
#[test]
fn a_first_call_after_its_runtime_stopped_aborts() {
    const CHILD: &str = "ZYNTAX_TEST_CALL_A_STOPPED_RUNTIME";
    if std::env::var_os(CHILD).is_some() {
        let (stopped, other) = (Adders::loaded(0, 2), Adders::loaded(100, 2));
        stopped.check(0);
        let (call, _) = stopped.entries[1];
        drop(stopped);
        other.check_all();
        call(1);
        unreachable!("the call had nothing to run");
    }
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "a_first_call_after_its_runtime_stopped_aborts"])
        .arg("--nocapture")
        .env(CHILD, "1")
        .output()
        .expect("the test runs itself");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(!output.status.success(), "{stderr}");
    assert!(
        stderr.contains("was called after its runtime stopped (bead "),
        "{stderr}"
    );
}

/// The older of two backends with an optimizing tier still promotes, and
/// makes the resume points its frames ask for afterwards.
#[cfg(feature = "llvm-backend")]
#[test]
fn each_runtime_promotes_its_own_functions() {
    use std::time::{Duration, Instant};
    use zyntax_compiler::tiered_backend::{Tier2Backend, TieredBackend, TieredConfig};

    fn until(what: &str, done: impl Fn() -> bool) {
        let deadline = Instant::now() + Duration::from_secs(20);
        while !done() {
            assert!(Instant::now() < deadline, "{what} did not land");
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    let load = || {
        let (mut function, header) = common::counted_loop();
        function.attributes.optimized = true;
        function.attributes.deferred = true;
        let id = function.id;
        let site = osr::osr_layout(&function, header).unwrap().site_key();
        let mut module = HirModule::new(InternedString::new_global("loops"));
        module.functions.insert(id, function);
        let mut backend = TieredBackend::new(TieredConfig {
            tier2_backend: Tier2Backend::LLVM,
            enable_osr: true,
            ..TieredConfig::default()
        })
        .expect("tiered backend");
        let all = || [id].into_iter().collect();
        backend
            .compile_module_lazily(module, None, all(), all(), false)
            .expect("lazy module");
        let (_, _, bead_of) = backend.interpreter_bridge();
        let bead = bead_of(id).expect("a bead");
        (backend, id, bead, site)
    };
    let runtimes = [load(), load(), load()];
    let check = |(backend, id, bead, site): &(TieredBackend, _, u64, u64)| {
        let stub = backend.get_function_pointer(*id).expect("a stub");
        // SAFETY: the stub stands for `count_to`, `fn(i32) -> i32`.
        let call: extern "C" fn(i32) -> i32 = unsafe { std::mem::transmute(stub) };
        assert_eq!(call(5), 10);
        let baseline = osr::published_entry(*bead);
        // Asked at the entry, the promotion makes no resume point; the
        // frame asking after the install gets one from the same tier.
        osr::osr_request_promotion(*bead, osr::NO_SITE);
        until("the promotion", || osr::published_entry(*bead) != baseline);
        osr::osr_request_promotion(*bead, *site);
        until("the resume point", || {
            osr::is_llvm_helper(osr::helper_for(*bead, *site) as usize)
        });
        assert_eq!(call(5), 10);
    };
    let [oldest, stopped, newest] = runtimes;
    check(&newest);
    drop(stopped);
    check(&oldest);
}
