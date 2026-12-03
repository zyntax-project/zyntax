//! A child past its CPU-time cap ends without help from the process
//! that started it.
#![cfg(unix)]

mod common;

use std::os::unix::process::ExitStatusExt;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

#[test]
fn a_spinning_child_ends_at_its_cpu_cap() {
    let mut cmd = Command::new("sh");
    cmd.args(["-c", "while :; do :; done"])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    common::cap_cpu_time(&mut cmd, 1);
    let mut child = cmd.spawn().unwrap();
    // Nothing here ends the child but the cap, so a bound keeps a cap
    // that failed from hanging the test.
    let started = Instant::now();
    let status = loop {
        if let Some(status) = child.try_wait().unwrap() {
            break status;
        }
        if started.elapsed() > Duration::from_secs(60) {
            let _ = child.kill();
            let _ = child.wait();
            panic!("the child outlived its CPU cap");
        }
        std::thread::sleep(Duration::from_millis(20));
    };
    assert_eq!(status.signal(), Some(libc::SIGXCPU));
}

#[test]
fn a_bounded_run_caps_cpu_time_at_a_multiple_of_its_deadline() {
    let mut cmd = Command::new("sh");
    cmd.args(["-c", "ulimit -t"]);
    let outcome = common::run_bounded(cmd, Duration::from_secs(5));
    assert_eq!(outcome.status, 0);
    assert_eq!(String::from_utf8_lossy(&outcome.stdout).trim(), "40");
}
