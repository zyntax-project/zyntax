//! Programs with the lines they print, or the error they are refused
//! with, under every profile the command runs.

mod async_aggregates;
mod async_functions;
mod characters;
mod coverage;
mod effects;
mod elements;
mod fibers;
mod files;
mod iterators;
mod layout;
mod lines;
mod list_positions;
mod lists;
mod loops;
mod names;
mod sequences;
mod shared_lists;
mod slices;
mod text;
mod type_arguments;

use std::io::Write;
use std::process::{Command, Output};

const PROFILES: &[&str] = &[
    "classic",
    "tiered-dev",
    "tiered-prod",
    #[cfg(feature = "llvm-backend")]
    "tiered-llvm",
];

/// What `source` does under each profile.
fn run(source: &str) -> Vec<(&'static str, Output)> {
    let mut script = tempfile::Builder::new()
        .suffix(".zynml")
        .tempfile()
        .expect("a file for the program");
    write!(script, "import prelude\n{source}").expect("the program is written");
    PROFILES
        .iter()
        .map(|profile| {
            let output = Command::new(env!("CARGO_BIN_EXE_zynml"))
                .args(["run", "--profile", profile])
                .arg(script.path())
                .output()
                .expect("zynml starts");
            (*profile, output)
        })
        .collect()
}

fn prints(source: &str, lines: &[&str]) {
    for (profile, output) in run(source) {
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(output.status.success(), "{profile}\n{stdout}\n{stderr}");
        assert_eq!(
            stdout.lines().collect::<Vec<_>>(),
            lines,
            "{profile}\n{stderr}"
        );
    }
}

/// The program is refused before any of it runs, with `parts` in the error.
fn refuses(source: &str, parts: &[&str]) {
    for (profile, output) in run(source) {
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_eq!(output.status.code(), Some(1), "{profile}\n{stderr}");
        assert_eq!(stdout, "", "{profile}");
        for part in parts {
            assert!(stderr.contains(part), "{profile}: {part:?} in {stderr}");
        }
    }
}

/// The program prints `lines` and then ends with an error that has `parts`.
fn stops(source: &str, lines: &[&str], parts: &[&str]) {
    for (profile, output) in run(source) {
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_eq!(
            output.status.code(),
            Some(1),
            "{profile}\n{stdout}\n{stderr}"
        );
        assert_eq!(
            stdout.lines().collect::<Vec<_>>(),
            lines,
            "{profile}\n{stderr}"
        );
        for part in parts {
            assert!(stderr.contains(part), "{profile}: {part:?} in {stderr}");
        }
    }
}
