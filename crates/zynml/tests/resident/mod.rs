//! The memory this process holds, as the operating system counts it: the
//! resident set on Linux, the working set on Windows, and the physical
//! footprint on macOS, which keeps counting a page the kernel compresses.
//!
//! A test that bounds memory growth includes this with `mod resident;`.
//! A reading that cannot be taken panics rather than returning 0, since
//! a bound on growth measured from 0 to 0 passes whatever the program
//! did.

/// Bytes this process holds.
pub fn bytes() -> u64 {
    match read() {
        Ok(0) => panic!("this process's resident size read as 0 bytes"),
        Ok(n) => n,
        Err(e) => panic!("cannot read this process's resident size: {e}"),
    }
}

/// The same in KiB.
#[allow(dead_code)]
pub fn kb() -> i64 {
    (bytes() / 1024) as i64
}

/// The same in MiB.
#[allow(dead_code)]
pub fn mb() -> u64 {
    bytes() / (1024 * 1024)
}

#[cfg(target_os = "linux")]
fn read() -> Result<u64, String> {
    let status = std::fs::read_to_string("/proc/self/status")
        .map_err(|e| format!("/proc/self/status: {e}"))?;
    let line = status
        .lines()
        .find(|l| l.starts_with("VmRSS:"))
        .ok_or("/proc/self/status has no VmRSS line")?;
    let kb: u64 = line["VmRSS:".len()..]
        .trim()
        .trim_end_matches("kB")
        .trim()
        .parse()
        .map_err(|e| format!("`{line}`: {e}"))?;
    Ok(kb * 1024)
}

#[cfg(target_os = "macos")]
fn read() -> Result<u64, String> {
    /// `rusage_info_v0`.
    #[repr(C)]
    struct RusageInfo {
        uuid: [u8; 16],
        user_time: u64,
        system_time: u64,
        pkg_idle_wkups: u64,
        interrupt_wkups: u64,
        pageins: u64,
        wired_size: u64,
        resident_size: u64,
        phys_footprint: u64,
        proc_start_abstime: u64,
        proc_exit_abstime: u64,
    }
    const RUSAGE_INFO_V0: i32 = 0;
    unsafe extern "C" {
        fn getpid() -> i32;
        fn proc_pid_rusage(pid: i32, flavor: i32, buffer: *mut RusageInfo) -> i32;
    }
    let mut info = std::mem::MaybeUninit::<RusageInfo>::zeroed();
    // SAFETY: `info` is the structure the flavor asks for, and the pid is
    // this process's own.
    let failed = unsafe { proc_pid_rusage(getpid(), RUSAGE_INFO_V0, info.as_mut_ptr()) };
    if failed != 0 {
        return Err(format!(
            "proc_pid_rusage: {}",
            std::io::Error::last_os_error()
        ));
    }
    // SAFETY: filled by the successful call above.
    Ok(unsafe { info.assume_init() }.phys_footprint)
}

#[cfg(windows)]
fn read() -> Result<u64, String> {
    /// `PROCESS_MEMORY_COUNTERS`.
    #[repr(C)]
    struct ProcessMemoryCounters {
        cb: u32,
        page_fault_count: u32,
        peak_working_set_size: usize,
        working_set_size: usize,
        quota_peak_paged_pool_usage: usize,
        quota_paged_pool_usage: usize,
        quota_peak_non_paged_pool_usage: usize,
        quota_non_paged_pool_usage: usize,
        pagefile_usage: usize,
        peak_pagefile_usage: usize,
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentProcess() -> *mut std::ffi::c_void;
        fn K32GetProcessMemoryInfo(
            process: *mut std::ffi::c_void,
            counters: *mut ProcessMemoryCounters,
            cb: u32,
        ) -> i32;
    }
    // SAFETY: all-zero is a valid value of a struct of integers.
    let mut counters: ProcessMemoryCounters = unsafe { std::mem::zeroed() };
    counters.cb = std::mem::size_of::<ProcessMemoryCounters>() as u32;
    // SAFETY: the pseudo-handle names this process, and `counters` is
    // as large as `cb` says.
    let ok = unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut counters, counters.cb) };
    if ok == 0 {
        return Err(format!(
            "K32GetProcessMemoryInfo: {}",
            std::io::Error::last_os_error()
        ));
    }
    Ok(counters.working_set_size as u64)
}

#[cfg(not(any(target_os = "linux", target_os = "macos", windows)))]
fn read() -> Result<u64, String> {
    Err("no resident-size reader for this platform".into())
}
