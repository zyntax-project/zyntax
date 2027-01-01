//! ZRTL Network Plugin
//!
//! Provides TCP and UDP networking for Zyntax-based languages.
//!
//! ## Exported Symbols
//!
//! ### TCP Client
//! - `$Net$tcp_connect` - Connect to a TCP server
//! - `$Net$tcp_read` - Read bytes from TCP connection
//! - `$Net$tcp_write` - Write bytes to TCP connection
//! - `$Net$tcp_close` - Close TCP connection
//!
//! ### TCP Server
//! - `$Net$tcp_listen` - Create TCP listener
//! - `$Net$tcp_accept` - Accept incoming connection
//! - `$Net$tcp_listener_close` - Close listener
//!
//! ### UDP
//! - `$Net$udp_bind` - Create UDP socket
//! - `$Net$udp_send_to` - Send UDP packet
//! - `$Net$udp_recv_from` - Receive UDP packet
//! - `$Net$udp_close` - Close UDP socket
//!
//! ## Async Operations
//! - `$Net$tcp_connect_async` - Connect asynchronously (returns ZrtlPromise)
//! - `$Net$tcp_accept_async` - Accept connection asynchronously
//! - `$Net$tcp_read_async` - Read asynchronously

use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream, UdpSocket, SocketAddr, ToSocketAddrs};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use std::thread;
use zrtl::heap::blocking;
use zrtl::{
    zrtl_plugin,
    StringConstPtr, ArrayPtr,
    string_length, string_data,
    array_new, array_push, array_length, array_data,
    ZrtlPromise, PollResult, StateMachineHeader,
};

// ============================================================================
// Handle Management
// ============================================================================

static HANDLE_COUNTER: AtomicU64 = AtomicU64::new(1);

// Shared, so that a wait on a socket holds no lock on its table.
type TcpStreamMap = HashMap<u64, Arc<TcpStream>>;
type TcpListenerMap = HashMap<u64, Arc<TcpListener>>;
type UdpSocketMap = HashMap<u64, Arc<UdpSocket>>;

static TCP_STREAMS: Mutex<Option<TcpStreamMap>> = Mutex::new(None);
static TCP_LISTENERS: Mutex<Option<TcpListenerMap>> = Mutex::new(None);
static UDP_SOCKETS: Mutex<Option<UdpSocketMap>> = Mutex::new(None);

fn next_handle() -> u64 {
    HANDLE_COUNTER.fetch_add(1, Ordering::SeqCst)
}

macro_rules! get_map {
    ($static:ident) => {{
        let mut guard = $static.lock().unwrap();
        if guard.is_none() {
            *guard = Some(HashMap::new());
        }
        guard
    }};
}

// ============================================================================
// Helper
// ============================================================================

/// A copy of a program's string: what a wait reads is not in its heap.
unsafe fn zrtl_string_to_str(s: StringConstPtr) -> Option<String> {
    zrtl::string_as_str(s).map(str::to_string)
}

/// The socket `handle` names.
fn socket<S>(table: &Mutex<Option<HashMap<u64, Arc<S>>>>, handle: u64) -> Option<Arc<S>> {
    table.lock().unwrap().as_ref()?.get(&handle).cloned()
}

/// A copy of a program's bytes, or none of a null pointer.
unsafe fn copied(data: *const u8, len: usize) -> Vec<u8> {
    if data.is_null() {
        return Vec::new();
    }
    std::slice::from_raw_parts(data, len).to_vec()
}

fn byte_array(bytes: &[u8]) -> ArrayPtr {
    let arr = array_new::<u8>(bytes.len());
    if !arr.is_null() {
        for &byte in bytes {
            unsafe { array_push(arr, byte) };
        }
    }
    arr
}

/// Read up to `max_bytes` with `read`, which waits.
fn read_array(max_bytes: u32, read: impl FnOnce(&mut [u8]) -> std::io::Result<usize>) -> ArrayPtr {
    let mut buf = vec![0u8; max_bytes as usize];
    match blocking(|| read(&mut buf)) {
        Ok(n) => byte_array(&buf[..n]),
        Err(_) => std::ptr::null_mut(),
    }
}

// ============================================================================
// TCP Client Functions
// ============================================================================

/// Connect to a TCP server
///
/// Address should be in format "host:port"
/// Returns a handle on success, 0 on error.
///
/// # Safety
/// Address must be a valid ZRTL string pointer.
#[no_mangle]
pub unsafe extern "C" fn net_tcp_connect(address: StringConstPtr) -> u64 {
    let addr_str = match zrtl_string_to_str(address) {
        Some(s) => s,
        None => return 0,
    };

    match blocking(|| TcpStream::connect(&addr_str)) {
        Ok(stream) => {
            let handle = next_handle();
            let mut streams = get_map!(TCP_STREAMS);
            if let Some(ref mut m) = *streams {
                m.insert(handle, Arc::new(stream));
            }
            handle
        }
        Err(_) => 0,
    }
}

/// Connect with a timeout (in milliseconds)
///
/// # Safety
/// Address must be a valid ZRTL string pointer.
#[no_mangle]
pub unsafe extern "C" fn net_tcp_connect_timeout(address: StringConstPtr, timeout_ms: u64) -> u64 {
    let addr_str = match zrtl_string_to_str(address) {
        Some(s) => s,
        None => return 0,
    };

    // Resolve address
    let addrs: Vec<SocketAddr> = match blocking(|| addr_str.to_socket_addrs()) {
        Ok(iter) => iter.collect(),
        Err(_) => return 0,
    };

    if addrs.is_empty() {
        return 0;
    }

    let timeout = Duration::from_millis(timeout_ms);
    match blocking(|| TcpStream::connect_timeout(&addrs[0], timeout)) {
        Ok(stream) => {
            let handle = next_handle();
            let mut streams = get_map!(TCP_STREAMS);
            if let Some(ref mut m) = *streams {
                m.insert(handle, Arc::new(stream));
            }
            handle
        }
        Err(_) => 0,
    }
}

/// Read bytes from a TCP connection
///
/// Returns a ZRTL array of bytes, or null on error.
/// Reads up to `max_bytes` bytes.
///
/// # Safety
/// Handle must be valid.
#[no_mangle]
pub extern "C" fn net_tcp_read(handle: u64, max_bytes: u32) -> ArrayPtr {
    match socket(&TCP_STREAMS, handle) {
        Some(stream) => read_array(max_bytes, |buf| (&*stream).read(buf)),
        None => std::ptr::null_mut(),
    }
}

fn tcp_write(handle: u64, bytes: Vec<u8>) -> i64 {
    let Some(stream) = socket(&TCP_STREAMS, handle) else {
        return -1;
    };
    match blocking(|| (&*stream).write(&bytes)) {
        Ok(n) => n as i64,
        Err(_) => -1,
    }
}

/// Write bytes to a TCP connection
///
/// Returns number of bytes written, or -1 on error.
///
/// # Safety
/// Handle must be valid, data must be a valid ZRTL array.
#[no_mangle]
pub unsafe extern "C" fn net_tcp_write(handle: u64, data: ArrayPtr) -> i64 {
    if data.is_null() {
        return -1;
    }
    let len = array_length(data) as usize;
    let ptr = array_data::<u8>(data);
    if ptr.is_null() && len > 0 {
        return -1;
    }
    tcp_write(handle, copied(ptr, len))
}

/// Write a ZRTL string to a TCP connection
///
/// Returns number of bytes written, or -1 on error.
///
/// # Safety
/// Handle must be valid, data must be a valid ZRTL string.
#[no_mangle]
pub unsafe extern "C" fn net_tcp_write_string(handle: u64, data: StringConstPtr) -> i64 {
    if data.is_null() {
        return -1;
    }
    tcp_write(handle, copied(string_data(data), string_length(data) as usize))
}

/// Close a TCP connection
#[no_mangle]
pub extern "C" fn net_tcp_close(handle: u64) {
    let mut streams = get_map!(TCP_STREAMS);
    if let Some(ref mut m) = *streams {
        m.remove(&handle);
    }
}

/// Set read timeout on TCP connection (milliseconds, 0 = no timeout)
#[no_mangle]
pub extern "C" fn net_tcp_set_read_timeout(handle: u64, timeout_ms: u64) -> i32 {
    let streams = get_map!(TCP_STREAMS);
    if let Some(ref m) = *streams {
        if let Some(stream) = m.get(&handle) {
            let timeout = if timeout_ms == 0 {
                None
            } else {
                Some(Duration::from_millis(timeout_ms))
            };
            match stream.set_read_timeout(timeout) {
                Ok(()) => return 0,
                Err(_) => return -1,
            }
        }
    }
    -1
}

/// Set write timeout on TCP connection (milliseconds, 0 = no timeout)
#[no_mangle]
pub extern "C" fn net_tcp_set_write_timeout(handle: u64, timeout_ms: u64) -> i32 {
    let streams = get_map!(TCP_STREAMS);
    if let Some(ref m) = *streams {
        if let Some(stream) = m.get(&handle) {
            let timeout = if timeout_ms == 0 {
                None
            } else {
                Some(Duration::from_millis(timeout_ms))
            };
            match stream.set_write_timeout(timeout) {
                Ok(()) => return 0,
                Err(_) => return -1,
            }
        }
    }
    -1
}

// ============================================================================
// TCP Server Functions
// ============================================================================

/// Create a TCP listener
///
/// Address should be in format "host:port" (e.g., "127.0.0.1:8080")
/// Returns a handle on success, 0 on error.
///
/// # Safety
/// Address must be a valid ZRTL string pointer.
#[no_mangle]
pub unsafe extern "C" fn net_tcp_listen(address: StringConstPtr) -> u64 {
    let addr_str = match zrtl_string_to_str(address) {
        Some(s) => s,
        None => return 0,
    };

    match TcpListener::bind(addr_str) {
        Ok(listener) => {
            let handle = next_handle();
            let mut listeners = get_map!(TCP_LISTENERS);
            if let Some(ref mut m) = *listeners {
                m.insert(handle, Arc::new(listener));
            }
            handle
        }
        Err(_) => 0,
    }
}

/// Accept an incoming TCP connection
///
/// Returns a stream handle on success, 0 on error.
/// This call blocks until a connection arrives.
#[no_mangle]
pub extern "C" fn net_tcp_accept(listener_handle: u64) -> u64 {
    let Some(listener) = socket(&TCP_LISTENERS, listener_handle) else {
        return 0;
    };
    match blocking(|| listener.accept()) {
        Ok((stream, _addr)) => {
            let handle = next_handle();
            let mut streams = get_map!(TCP_STREAMS);
            if let Some(ref mut m) = *streams {
                m.insert(handle, Arc::new(stream));
            }
            handle
        }
        Err(_) => 0,
    }
}

/// Close a TCP listener
#[no_mangle]
pub extern "C" fn net_tcp_listener_close(handle: u64) {
    let mut listeners = get_map!(TCP_LISTENERS);
    if let Some(ref mut m) = *listeners {
        m.remove(&handle);
    }
}

// ============================================================================
// UDP Functions
// ============================================================================

/// Create and bind a UDP socket
///
/// Address should be in format "host:port"
/// Returns a handle on success, 0 on error.
///
/// # Safety
/// Address must be a valid ZRTL string pointer.
#[no_mangle]
pub unsafe extern "C" fn net_udp_bind(address: StringConstPtr) -> u64 {
    let addr_str = match zrtl_string_to_str(address) {
        Some(s) => s,
        None => return 0,
    };

    match UdpSocket::bind(addr_str) {
        Ok(socket) => {
            let handle = next_handle();
            let mut sockets = get_map!(UDP_SOCKETS);
            if let Some(ref mut m) = *sockets {
                m.insert(handle, Arc::new(socket));
            }
            handle
        }
        Err(_) => 0,
    }
}

/// Send UDP packet to address
///
/// Returns number of bytes sent, or -1 on error.
///
/// # Safety
/// Handle must be valid, address and data must be valid ZRTL strings/arrays.
#[no_mangle]
pub unsafe extern "C" fn net_udp_send_to(handle: u64, address: StringConstPtr, data: ArrayPtr) -> i64 {
    let addr_str = match zrtl_string_to_str(address) {
        Some(s) => s,
        None => return -1,
    };

    if data.is_null() {
        return -1;
    }

    let Some(socket) = socket(&UDP_SOCKETS, handle) else {
        return -1;
    };
    let bytes = copied(array_data::<u8>(data), array_length(data) as usize);
    match blocking(|| socket.send_to(&bytes, &addr_str)) {
        Ok(n) => n as i64,
        Err(_) => -1,
    }
}

/// Receive UDP packet
///
/// Returns a ZRTL array of bytes, or null on error.
/// The source address is not returned in this simple API.
#[no_mangle]
pub extern "C" fn net_udp_recv(handle: u64, max_bytes: u32) -> ArrayPtr {
    match socket(&UDP_SOCKETS, handle) {
        Some(socket) => read_array(max_bytes, |buf| socket.recv(buf)),
        None => std::ptr::null_mut(),
    }
}

/// Close UDP socket
#[no_mangle]
pub extern "C" fn net_udp_close(handle: u64) {
    let mut sockets = get_map!(UDP_SOCKETS);
    if let Some(ref mut m) = *sockets {
        m.remove(&handle);
    }
}

/// Set UDP socket to non-blocking mode
#[no_mangle]
pub extern "C" fn net_udp_set_nonblocking(handle: u64, nonblocking: i32) -> i32 {
    let sockets = get_map!(UDP_SOCKETS);
    if let Some(ref m) = *sockets {
        if let Some(socket) = m.get(&handle) {
            match socket.set_nonblocking(nonblocking != 0) {
                Ok(()) => return 0,
                Err(_) => return -1,
            }
        }
    }
    -1
}

// ============================================================================
// Plugin Export
// ============================================================================

zrtl_plugin! {
    name: "zrtl_net",
    symbols: [
        // TCP Client
        ("$Net$tcp_connect", net_tcp_connect),
        ("$Net$tcp_connect_timeout", net_tcp_connect_timeout),
        ("$Net$tcp_read", net_tcp_read),
        ("$Net$tcp_write", net_tcp_write),
        ("$Net$tcp_write_string", net_tcp_write_string),
        ("$Net$tcp_close", net_tcp_close),
        ("$Net$tcp_set_read_timeout", net_tcp_set_read_timeout),
        ("$Net$tcp_set_write_timeout", net_tcp_set_write_timeout),

        // TCP Server
        ("$Net$tcp_listen", net_tcp_listen),
        ("$Net$tcp_accept", net_tcp_accept),
        ("$Net$tcp_listener_close", net_tcp_listener_close),

        // UDP
        ("$Net$udp_bind", net_udp_bind),
        ("$Net$udp_send_to", net_udp_send_to),
        ("$Net$udp_recv", net_udp_recv),
        ("$Net$udp_close", net_udp_close),
        ("$Net$udp_set_nonblocking", net_udp_set_nonblocking),

        // Async API
        ("$Net$tcp_connect_async", net_tcp_connect_async),
        ("$Net$tcp_accept_async", net_tcp_accept_async),
        ("$Net$tcp_read_async", net_tcp_read_async),
        ("$Net$async_read_result", net_async_read_result),
        ("$Net$promise_free", net_promise_free),
    ]
}

// ============================================================================
// Async Operations
// ============================================================================

/// Promise type tags for proper cleanup
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq)]
enum NetPromiseType {
    TcpConnect = 1,
    TcpAccept = 2,
    TcpRead = 3,
}

/// Async future state using thread + Arc<Mutex>
struct NetFuture {
    state: std::sync::Arc<std::sync::Mutex<NetFutureState>>,
}

struct NetFutureState {
    completed: bool,
    result: Option<Result<u64, i32>>,
    data: Option<Vec<u8>>,  // For read operations
}

impl NetFuture {
    fn spawn_tcp_connect(address: String) -> Self {
        let state = std::sync::Arc::new(std::sync::Mutex::new(NetFutureState {
            completed: false,
            result: None,
            data: None,
        }));

        let state_clone = state.clone();
        thread::spawn(move || {
            let result = match TcpStream::connect(&address) {
                Ok(stream) => {
                    let handle = next_handle();
                    let mut streams = get_map!(TCP_STREAMS);
                    if let Some(ref mut m) = *streams {
                        m.insert(handle, Arc::new(stream));
                        Ok(handle)
                    } else {
                        Err(-2)
                    }
                }
                Err(_) => Err(-1),
            };

            if let Ok(mut state) = state_clone.lock() {
                state.completed = true;
                state.result = Some(result);
            }
        });

        NetFuture { state }
    }

    fn spawn_tcp_accept(listener_handle: u64) -> Self {
        let state = std::sync::Arc::new(std::sync::Mutex::new(NetFutureState {
            completed: false,
            result: None,
            data: None,
        }));

        let state_clone = state.clone();
        thread::spawn(move || {
            let result = match socket(&TCP_LISTENERS, listener_handle) {
                Some(listener) => match listener.accept() {
                    Ok((stream, _addr)) => {
                        let handle = next_handle();
                        let mut streams = get_map!(TCP_STREAMS);
                        if let Some(ref mut m) = *streams {
                            m.insert(handle, Arc::new(stream));
                            Ok(handle)
                        } else {
                            Err(-3)
                        }
                    }
                    Err(_) => Err(-1),
                },
                None => Err(-2),
            };

            if let Ok(mut state) = state_clone.lock() {
                state.completed = true;
                state.result = Some(result);
            }
        });

        NetFuture { state }
    }

    fn spawn_tcp_read(stream_handle: u64, max_bytes: u32) -> Self {
        let state = std::sync::Arc::new(std::sync::Mutex::new(NetFutureState {
            completed: false,
            result: None,
            data: None,
        }));

        let state_clone = state.clone();
        thread::spawn(move || {
            let result = match socket(&TCP_STREAMS, stream_handle) {
                Some(stream) => {
                    let mut buf = vec![0u8; max_bytes as usize];
                    match (&*stream).read(&mut buf) {
                        Ok(n) => {
                            buf.truncate(n);
                            if let Ok(mut s) = state_clone.lock() {
                                s.data = Some(buf);
                            }
                            Ok(n as u64)
                        }
                        Err(_) => Err(-1),
                    }
                }
                None => Err(-2),
            };

            if let Ok(mut state) = state_clone.lock() {
                state.completed = true;
                state.result = Some(result);
            }
        });

        NetFuture { state }
    }

    fn poll(&self) -> PollResult {
        if let Ok(state) = self.state.lock() {
            if state.completed {
                match state.result {
                    Some(Ok(v)) => PollResult::Ready(v as i64),
                    Some(Err(e)) => PollResult::Failed(e),
                    None => PollResult::Failed(-4),
                }
            } else {
                PollResult::Pending
            }
        } else {
            PollResult::Failed(-5)
        }
    }
}

// Storage for active futures
lazy_static::lazy_static! {
    static ref NET_FUTURES: Mutex<HashMap<u64, NetFuture>> = Mutex::new(HashMap::new());
}

static NEXT_FUTURE_ID: AtomicU64 = AtomicU64::new(1);

/// State for async network promise
#[repr(C)]
struct NetPromiseState {
    header: StateMachineHeader,
    promise_type: NetPromiseType,
    future_id: u64,
}

/// Poll function for async network operations
unsafe extern "C" fn net_async_poll(state: *mut u8) -> i64 {
    let sm = &mut *(state as *mut NetPromiseState);

    if sm.header.async_state().is_finished() {
        return PollResult::Failed(-1).to_abi();
    }

    if let Ok(futures) = NET_FUTURES.lock() {
        if let Some(future) = futures.get(&sm.future_id) {
            let result = future.poll();
            match result {
                PollResult::Ready(v) => {
                    sm.header.set_completed();
                    return PollResult::Ready(v).to_abi();
                }
                PollResult::Failed(e) => {
                    sm.header.set_failed();
                    return PollResult::Failed(e).to_abi();
                }
                PollResult::Pending => {
                    return PollResult::Pending.to_abi();
                }
            }
        }
    }

    sm.header.set_failed();
    PollResult::Failed(-6).to_abi()
}

/// Connect to TCP server asynchronously
/// Returns a ZrtlPromise pointer. Poll until ready, result is stream handle.
#[no_mangle]
pub unsafe extern "C" fn net_tcp_connect_async(address: StringConstPtr) -> *const ZrtlPromise {
    let addr_str = match zrtl_string_to_str(address) {
        Some(s) => s.to_string(),
        None => {
            let state = Box::new(NetPromiseState {
                header: StateMachineHeader::new(),
                promise_type: NetPromiseType::TcpConnect,
                future_id: 0,
            });
            let state_ptr = Box::into_raw(state) as *mut u8;
            (*(state_ptr as *mut NetPromiseState)).header.set_failed();
            let promise = Box::new(ZrtlPromise::new(state_ptr, net_async_poll));
            return Box::into_raw(promise);
        }
    };

    let future = NetFuture::spawn_tcp_connect(addr_str);
    let future_id = NEXT_FUTURE_ID.fetch_add(1, Ordering::SeqCst);

    if let Ok(mut futures) = NET_FUTURES.lock() {
        futures.insert(future_id, future);
    }

    let state = Box::new(NetPromiseState {
        header: StateMachineHeader::new(),
        promise_type: NetPromiseType::TcpConnect,
        future_id,
    });
    let state_ptr = Box::into_raw(state) as *mut u8;

    let promise = Box::new(ZrtlPromise::new(state_ptr, net_async_poll));
    Box::into_raw(promise)
}

/// Accept TCP connection asynchronously
/// Returns a ZrtlPromise pointer. Poll until ready, result is stream handle.
#[no_mangle]
pub extern "C" fn net_tcp_accept_async(listener_handle: u64) -> *const ZrtlPromise {
    let future = NetFuture::spawn_tcp_accept(listener_handle);
    let future_id = NEXT_FUTURE_ID.fetch_add(1, Ordering::SeqCst);

    if let Ok(mut futures) = NET_FUTURES.lock() {
        futures.insert(future_id, future);
    }

    let state = Box::new(NetPromiseState {
        header: StateMachineHeader::new(),
        promise_type: NetPromiseType::TcpAccept,
        future_id,
    });
    let state_ptr = Box::into_raw(state) as *mut u8;

    let promise = Box::new(unsafe { ZrtlPromise::new(state_ptr, net_async_poll) });
    Box::into_raw(promise)
}

/// Read from TCP connection asynchronously
/// Returns a ZrtlPromise pointer. Poll until ready, result is bytes read count.
/// Use net_async_read_result to get the actual data.
#[no_mangle]
pub extern "C" fn net_tcp_read_async(handle: u64, max_bytes: u32) -> *const ZrtlPromise {
    let future = NetFuture::spawn_tcp_read(handle, max_bytes);
    let future_id = NEXT_FUTURE_ID.fetch_add(1, Ordering::SeqCst);

    if let Ok(mut futures) = NET_FUTURES.lock() {
        futures.insert(future_id, future);
    }

    let state = Box::new(NetPromiseState {
        header: StateMachineHeader::new(),
        promise_type: NetPromiseType::TcpRead,
        future_id,
    });
    let state_ptr = Box::into_raw(state) as *mut u8;

    let promise = Box::new(unsafe { ZrtlPromise::new(state_ptr, net_async_poll) });
    Box::into_raw(promise)
}

/// Get the data from a completed read promise
#[no_mangle]
pub extern "C" fn net_async_read_result(promise: *const ZrtlPromise) -> ArrayPtr {
    if promise.is_null() {
        return std::ptr::null_mut();
    }

    unsafe {
        let promise_ref = &*promise;
        let state = promise_ref.state_machine as *mut NetPromiseState;
        if state.is_null() {
            return std::ptr::null_mut();
        }

        // Copied out, so that the array is made with no lock held.
        let data = NET_FUTURES.lock().ok().and_then(|futures| {
            let state = futures.get(&(*state).future_id)?.state.lock().ok()?;
            state.data.clone()
        });
        data.map_or(std::ptr::null_mut(), |data| byte_array(&data))
    }
}

/// Free a network promise after use
#[no_mangle]
pub extern "C" fn net_promise_free(promise: *mut ZrtlPromise) {
    if promise.is_null() {
        return;
    }

    unsafe {
        let promise_box = Box::from_raw(promise);
        if !promise_box.state_machine.is_null() {
            let state = Box::from_raw(promise_box.state_machine as *mut NetPromiseState);
            // Clean up the future
            if let Ok(mut futures) = NET_FUTURES.lock() {
                futures.remove(&state.future_id);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::c_void;
    use std::sync::atomic::AtomicUsize;
    use zrtl::{string_free, string_new};

    // A host that counts the waits a plugin tells it of.
    static WAITS: AtomicUsize = AtomicUsize::new(0);

    unsafe extern "C" fn wait(call: unsafe extern "C" fn(*mut c_void), data: *mut c_void) {
        WAITS.fetch_add(1, Ordering::SeqCst);
        unsafe { call(data) };
    }

    unsafe extern "C" fn poll() {}

    /// Run `f` on a thread, and go on once it waits.
    fn waiting<R: Send + 'static>(f: impl FnOnce() -> R + Send + 'static) -> thread::JoinHandle<R> {
        zrtl::heap::set_blocking(wait, poll);
        let before = WAITS.load(Ordering::SeqCst);
        let waiter = thread::spawn(f);
        while WAITS.load(Ordering::SeqCst) == before {
            thread::yield_now();
        }
        waiter
    }

    /// Run `f` beside a wait: it must not need a lock the wait holds.
    fn beside<R: Send + 'static>(f: impl FnOnce() -> R + Send + 'static) -> R {
        let (send, done) = std::sync::mpsc::channel();
        thread::spawn(move || send.send(f()));
        done.recv_timeout(Duration::from_secs(20))
            .expect("the wait holds a lock")
    }

    #[test]
    fn a_wait_on_a_socket_holds_no_lock() {
        let listener = unsafe { net_tcp_listen(string_new("127.0.0.1:0")) };
        assert_ne!(listener, 0);
        let address = socket(&TCP_LISTENERS, listener).unwrap().local_addr().unwrap();
        let accept = waiting(move || net_tcp_accept(listener));
        let other = beside(|| unsafe { net_tcp_listen(string_new("127.0.0.1:0")) });
        assert_ne!(other, 0);
        net_tcp_listener_close(other);
        let near = unsafe { net_tcp_connect(string_new(&address.to_string())) };
        let far = accept.join().unwrap();

        let read = waiting(move || {
            let array = net_tcp_read(far, 16);
            unsafe { copied(array_data::<u8>(array), array_length(array) as usize) }
        });
        let sent = beside(move || unsafe { net_tcp_write_string(near, string_new("hello")) });
        assert_eq!(sent, 5);
        assert_eq!(read.join().unwrap(), b"hello");
        for stream in [near, far] {
            net_tcp_close(stream);
        }
        net_tcp_listener_close(listener);
    }

    #[test]
    fn test_tcp_listener() {
        // Just test that we can create and close a listener
        let addr = string_new("127.0.0.1:0"); // Port 0 = OS assigns port
        unsafe {
            let handle = net_tcp_listen(addr);
            // May fail in CI due to network restrictions
            if handle != 0 {
                net_tcp_listener_close(handle);
            }
            string_free(addr);
        }
    }

    #[test]
    fn test_udp_socket() {
        // Just test that we can create and close a UDP socket
        let addr = string_new("127.0.0.1:0");
        unsafe {
            let handle = net_udp_bind(addr);
            // May fail in CI due to network restrictions
            if handle != 0 {
                net_udp_close(handle);
            }
            string_free(addr);
        }
    }

    #[test]
    fn test_async_connect_invalid() {
        // Test async connect with invalid address
        let addr = zrtl::string_new("invalid:99999");
        unsafe {
            let promise = net_tcp_connect_async(addr);
            assert!(!promise.is_null());
            // Don't wait for it - just verify promise was created
            net_promise_free(promise as *mut ZrtlPromise);
            string_free(addr);
        }
    }
}
