//! What the bundled `os`, `pathlib`, `datetime` and `math` modules ask of
//! the system: the environment, directories, the local time zone, the
//! clocks in whole nanoseconds and the less usual functions of a number.
//! A list of names goes over as one text with a NUL between them, and a
//! failure as the system's error number.

use crate::host::path_of;
use zrtl::{StringConstPtr, StringPtr, string_new};

/// The environment, `NAME=value` after `NAME=value`.
pub(crate) extern "C" fn host_environ() -> StringPtr {
    let all: Vec<String> = std::env::vars_os()
        .map(|(k, v)| format!("{}={}", k.to_string_lossy(), v.to_string_lossy()))
        .collect();
    string_new(&all.join("\0"))
}

pub(crate) extern "C" fn host_getcwd() -> StringPtr {
    let dir = std::env::current_dir().unwrap_or_default();
    string_new(&dir.to_string_lossy())
}

pub(crate) extern "C" fn host_getpid() -> i64 {
    i64::from(std::process::id())
}

/// The names in the directory `path`, none when it cannot be read.
pub(crate) extern "C" fn host_listdir(path: StringConstPtr) -> StringPtr {
    let names: Vec<String> = path_of(path)
        .and_then(|p| std::fs::read_dir(p).ok())
        .into_iter()
        .flatten()
        .flatten()
        .map(|entry| entry.file_name().to_string_lossy().into_owned())
        .collect();
    string_new(&names.join("\0"))
}

/// What `path` names: 0 nothing, 1 a file, 2 a directory, 3 something
/// else.
pub(crate) extern "C" fn host_path_kind(path: StringConstPtr) -> i64 {
    match path_of(path).and_then(|p| std::fs::metadata(p).ok()) {
        None => 0,
        Some(m) if m.is_file() => 1,
        Some(m) if m.is_dir() => 2,
        Some(_) => 3,
    }
}

/// The size of the file at `path`, -1 when there is none.
pub(crate) extern "C" fn host_path_size(path: StringConstPtr) -> i64 {
    path_of(path)
        .and_then(|p| std::fs::metadata(p).ok())
        .map_or(-1, |m| m.len() as i64)
}

/// Act on `path`: 0 tries to read it as a directory, 1 makes one, 2
/// removes one, 3 renames it to `to`, 4 works in it and 5 removes a file.
/// 0, or the error number.
pub(crate) extern "C" fn host_path_change(
    op: i64,
    path: StringConstPtr,
    to: StringConstPtr,
) -> i64 {
    let (Some(path), Some(to)) = (path_of(path), path_of(to)) else {
        return 2;
    };
    let done = match op {
        0 => std::fs::read_dir(path).map(|_| ()),
        1 => std::fs::create_dir(path),
        2 => std::fs::remove_dir(path),
        3 => std::fs::rename(path, to),
        4 => std::env::set_current_dir(path),
        _ => std::fs::remove_file(path),
    };
    match done {
        Ok(()) => 0,
        Err(e) => i64::from(e.raw_os_error().unwrap_or(5)),
    }
}

/// Seconds the local time is ahead of UTC at the moment `t`, seconds since
/// the epoch.
pub(crate) extern "C" fn host_local_offset(t: i64) -> i64 {
    // time_t is narrower than i64 on some platforms.
    #[allow(clippy::unnecessary_cast)]
    let time = t as libc::time_t;
    // SAFETY: a `tm` of zeros is a value, and both are ours to write.
    let mut tm: libc::tm = unsafe { std::mem::zeroed() };
    #[cfg(unix)]
    let ok = unsafe { !libc::localtime_r(&time, &mut tm).is_null() };
    #[cfg(windows)]
    let ok = unsafe { libc::localtime_s(&mut tm, &time) == 0 };
    if !ok {
        return 0;
    }
    // The local time read as if it were UTC, by the days of its year.
    let years = i64::from(tm.tm_year) + 1899;
    let days = years * 365 + years / 4 - years / 100 + years / 400 - 719162 + i64::from(tm.tm_yday);
    let local = ((days * 24 + i64::from(tm.tm_hour)) * 60 + i64::from(tm.tm_min)) * 60
        + i64::from(tm.tm_sec);
    local - t
}

pub(crate) extern "C" fn host_sleep(seconds: f64) {
    if let Ok(time) = std::time::Duration::try_from_secs_f64(seconds) {
        zrtl::heap::blocking(|| std::thread::sleep(time));
    }
}

pub(crate) extern "C" fn host_time_ns() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos() as i64)
}

pub(crate) extern "C" fn host_perf_counter_ns() -> i64 {
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    START
        .get_or_init(std::time::Instant::now)
        .elapsed()
        .as_nanos() as i64
}

/// Everything left on standard input.
pub(crate) extern "C" fn host_stdin_rest() -> StringPtr {
    use std::io::Read;
    let mut bytes = Vec::new();
    // What was read before an error is the input.
    let _ = zrtl::heap::blocking(|| std::io::stdin().lock().read_to_end(&mut bytes));
    string_new(&String::from_utf8_lossy(&bytes))
}

unsafe extern "C" {
    fn ldexp(x: f64, e: libc::c_int) -> f64;
}

/// The function numbered `op` of `math`'s less usual ones, of `x`. Each
/// rounds the exact result once, so the answer is the same on every
/// platform; the C libraries differ from one another in the last digit.
pub(crate) extern "C" fn host_libm(op: i64, x: f64) -> f64 {
    match op {
        0 => pxfm::f_cbrt(x),
        1 => pxfm::f_expm1(x),
        2 => pxfm::f_log1p(x),
        3 => pxfm::f_asinh(x),
        4 => pxfm::f_acosh(x),
        5 => pxfm::f_atanh(x),
        6 => pxfm::f_erf(x),
        7 => pxfm::f_erfc(x),
        _ => pxfm::f_exp2(x),
    }
}

/// `x` times two to the power `e`.
pub(crate) extern "C" fn host_ldexp(x: f64, e: i64) -> f64 {
    let e = e.clamp(-5000, 5000) as libc::c_int;
    // SAFETY: a function of two numbers, with no other condition.
    unsafe { ldexp(x, e) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_local_offset_is_a_zone() {
        for t in [0, 1_700_000_000, 1_720_000_000] {
            let offset = host_local_offset(t);
            assert!(offset.abs() <= 15 * 3600, "{offset}");
            assert_eq!(offset % 60, 0);
        }
    }

    /// The expected values are the exact results, rounded to nearest.
    #[test]
    fn math_functions_round_the_exact_result() {
        for (op, x, expected) in [
            (0, -2.0, -1.2599210498948732),
            (0, 1e300, 1e100),
            (1, 0.5, 0.6487212707001282),
            (1, -30.0, -0.9999999999999064),
            (2, 1e-05, 9.999950000333332e-06),
            (2, 1e300, 690.7755278982137),
            (3, -0.3, -0.29567304756342244),
            (3, 1e200, 461.2101657793691),
            (4, 1.0000001, 0.0004472135919037347),
            (4, 1e200, 461.2101657793691),
            (5, 0.5, 0.5493061443340549),
            (5, -0.999, -3.8002011672501994),
            (6, 0.1, 0.1124629160182849),
            (6, 3.0, 0.9999779095030014),
            (7, 0.5, 0.4795001221869535),
            (7, 10.0, 2.088487583762545e-45),
            (8, 0.1, 1.0717734625362931),
            (8, -7.3, 0.0063457218465330905),
        ] {
            assert_eq!(host_libm(op, x), expected, "function {op} of {x:?}");
        }
    }

    #[test]
    fn math_functions_keep_their_limits() {
        assert_eq!(host_libm(2, -1.0), f64::NEG_INFINITY);
        assert_eq!(host_libm(5, 1.0), f64::INFINITY);
        assert_eq!(host_libm(8, 1024.0), f64::INFINITY);
        assert!(host_libm(4, 0.5).is_nan());
        assert!(host_libm(5, 1.5).is_nan());
        assert!(host_libm(3, -0.0).is_sign_negative());
        for op in 0..9 {
            assert!(host_libm(op, f64::NAN).is_nan(), "function {op}");
        }
    }

    #[test]
    fn scaling_by_a_power_of_two_is_exact() {
        assert_eq!(host_ldexp(0.75, 4), 12.0);
        assert_eq!(host_ldexp(1.0, i64::MAX), f64::INFINITY);
        assert_eq!(host_ldexp(1.0, i64::MIN), 0.0);
    }
}
