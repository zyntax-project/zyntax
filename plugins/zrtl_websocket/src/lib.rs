//! ZRTL WebSocket Plugin
//!
//! Provides WebSocket client functionality for real-time bidirectional communication.
//!
//! ## Connection
//! - `$WebSocket$connect` - Connect to a WebSocket server
//! - `$WebSocket$close` - Close connection
//! - `$WebSocket$is_connected` - Check if connected
//!
//! ## Messaging
//! - `$WebSocket$send` - Send text message
//! - `$WebSocket$send_binary` - Send binary message
//! - `$WebSocket$recv` - Receive message (blocking)
//! - `$WebSocket$try_recv` - Try to receive message (non-blocking)
//!
//! ## Async Operations
//! - `$WebSocket$connect_async` - Connect asynchronously (returns ZrtlPromise)
//! - `$WebSocket$recv_async` - Receive message asynchronously (returns ZrtlPromise)
//! - `$WebSocket$send_async` - Send message asynchronously (returns ZrtlPromise)

use std::collections::HashMap;
use std::sync::{Arc, Mutex, TryLockError};
use std::sync::atomic::{AtomicBool, AtomicI64, Ordering};
use std::net::TcpStream;
use tungstenite::{WebSocket, Message, connect, stream::MaybeTlsStream};
use zrtl::heap::{blocking, Hold};
use zrtl::{
    zrtl_plugin, StringPtr, ArrayPtr, string_new, string_as_str, array_new, array_push, array_as_slice,
    ZrtlPromise, PollResult, StateMachineHeader,
};

// ============================================================================
// Handle Management
// ============================================================================

static NEXT_WS_ID: AtomicI64 = AtomicI64::new(1);

type Socket = WebSocket<MaybeTlsStream<TcpStream>>;

struct WsConnection {
    socket: Mutex<Socket>,
    connected: AtomicBool,
}

impl WsConnection {
    /// Run `f`, which waits for the network, on the socket. The lock is
    /// taken and given up inside the region: its end can wait for a
    /// collection, and nobody waits for the lock outside one.
    fn with_socket<R>(&self, f: impl FnOnce(&mut Socket) -> R) -> Option<R> {
        blocking(|| {
            let mut socket = self.socket.lock().ok()?;
            Some(f(&mut socket))
        })
    }

    fn is_connected(&self) -> bool {
        self.connected.load(Ordering::SeqCst)
    }

    fn disconnect(&self) {
        self.connected.store(false, Ordering::SeqCst);
    }

    /// Send a message; an error ends the connection.
    fn send(&self, message: Message) -> bool {
        let sent = self.is_connected()
            && matches!(self.with_socket(|socket| socket.send(message)), Some(Ok(_)));
        if !sent {
            self.disconnect();
        }
        sent
    }
}

lazy_static::lazy_static! {
    /// Locked to look a connection up, never through a wait.
    static ref CONNECTIONS: Mutex<HashMap<i64, Arc<WsConnection>>> = Mutex::new(HashMap::new());
}

/// The open connection of `handle`.
fn connection(handle: i64) -> Option<Arc<WsConnection>> {
    let conn = CONNECTIONS.lock().ok()?.get(&handle).cloned()?;
    conn.is_connected().then_some(conn)
}

/// Connect, which waits for the network, and keep the connection.
fn open(url: &str) -> Option<i64> {
    let (socket, _response) = blocking(|| connect(url)).ok()?;
    let conn = WsConnection { socket: Mutex::new(socket), connected: AtomicBool::new(true) };
    let id = NEXT_WS_ID.fetch_add(1, Ordering::SeqCst);
    CONNECTIONS.lock().ok()?.insert(id, Arc::new(conn));
    Some(id)
}

/// Wait for the next text or binary message; `None` once the connection is
/// closed.
fn receive(handle: i64) -> Option<Message> {
    let conn = connection(handle)?;
    let message = conn.with_socket(|socket| loop {
        match socket.read() {
            Ok(message @ (Message::Text(_) | Message::Binary(_))) => break Some(message),
            Ok(Message::Ping(data)) => {
                // Respond to ping with pong
                let _ = socket.send(Message::Pong(data));
            }
            Ok(Message::Pong(_) | Message::Frame(_)) => {}
            Ok(Message::Close(_)) | Err(_) => break None,
        }
    });
    let message = message.flatten();
    if message.is_none() {
        conn.disconnect();
    }
    message
}

/// A message's text; the hex of bytes that are no text.
fn text_of(message: Message) -> String {
    match message {
        Message::Text(text) => text,
        other => String::from_utf8(other.into_data())
            .unwrap_or_else(|e| e.into_bytes().iter().map(|b| format!("{:02x}", b)).collect()),
    }
}

// ============================================================================
// Connection Management
// ============================================================================

/// Connect to a WebSocket server
/// Returns handle on success, 0 on error
#[no_mangle]
pub extern "C" fn ws_connect(url: StringPtr) -> i64 {
    // A copy: the wait reads nothing of the program's heap.
    match unsafe { string_as_str(url) }.map(str::to_string) {
        Some(url) => open(&url).unwrap_or(0),
        None => 0,
    }
}

/// Close WebSocket connection
#[no_mangle]
pub extern "C" fn ws_close(handle: i64) {
    let removed = CONNECTIONS.lock().ok().and_then(|mut conns| conns.remove(&handle));
    if let Some(conn) = removed {
        conn.disconnect();
        let _ = conn.with_socket(|socket| socket.close(None));
    }
}

/// Check if connection is still open
#[no_mangle]
pub extern "C" fn ws_is_connected(handle: i64) -> i32 {
    connection(handle).is_some() as i32
}

// ============================================================================
// Send Messages
// ============================================================================

/// Send a text message
/// Returns 1 on success, 0 on error
#[no_mangle]
pub extern "C" fn ws_send(handle: i64, message: StringPtr) -> i32 {
    let message = match unsafe { string_as_str(message) } {
        Some(s) => Message::Text(s.to_string()),
        None => return 0,
    };
    connection(handle).is_some_and(|conn| conn.send(message)) as i32
}

/// Send a binary message
/// Returns 1 on success, 0 on error
#[no_mangle]
pub extern "C" fn ws_send_binary(handle: i64, data: ArrayPtr) -> i32 {
    let bytes = if data.is_null() {
        vec![]
    } else {
        unsafe { array_as_slice::<u8>(data).to_vec() }
    };

    connection(handle).is_some_and(|conn| conn.send(Message::Binary(bytes))) as i32
}

/// Send a ping
/// Returns 1 on success, 0 on error
#[no_mangle]
pub extern "C" fn ws_ping(handle: i64) -> i32 {
    connection(handle).is_some_and(|conn| conn.send(Message::Ping(vec![]))) as i32
}

// ============================================================================
// Receive Messages
// ============================================================================

/// Receive a text message (blocking)
/// Returns the message, or empty string on error/close
#[no_mangle]
pub extern "C" fn ws_recv(handle: i64) -> StringPtr {
    string_new(&receive(handle).map(text_of).unwrap_or_default())
}

/// Receive a binary message (blocking)
/// Returns the data, or empty array on error/close
#[no_mangle]
pub extern "C" fn ws_recv_binary(handle: i64) -> ArrayPtr {
    let data = receive(handle).map(Message::into_data).unwrap_or_default();
    let mut arr = array_new::<u8>(data.len());
    for byte in data {
        arr = unsafe { array_push(arr, byte) };
    }
    arr
}

// ============================================================================
// Message Type Constants
// ============================================================================

/// Message type: Text
pub const MSG_TYPE_TEXT: i32 = 1;
/// Message type: Binary
pub const MSG_TYPE_BINARY: i32 = 2;
/// Message type: Close
pub const MSG_TYPE_CLOSE: i32 = 3;
/// Message type: Ping
pub const MSG_TYPE_PING: i32 = 4;
/// Message type: Pong
pub const MSG_TYPE_PONG: i32 = 5;
/// Message type: Error/None
pub const MSG_TYPE_NONE: i32 = 0;

/// Receive and get message type (blocking)
/// Sets the message content in the provided callback
/// Returns message type constant
#[no_mangle]
pub extern "C" fn ws_recv_type(handle: i64) -> i32 {
    let Some(conn) = connection(handle) else {
        return MSG_TYPE_NONE;
    };
    let kind = conn.with_socket(|socket| match socket.read() {
        Ok(Message::Text(_)) => Some(MSG_TYPE_TEXT),
        Ok(Message::Binary(_)) => Some(MSG_TYPE_BINARY),
        Ok(Message::Close(_)) => Some(MSG_TYPE_CLOSE),
        Ok(Message::Ping(data)) => {
            let _ = socket.send(Message::Pong(data));
            Some(MSG_TYPE_PING)
        }
        Ok(Message::Pong(_)) => Some(MSG_TYPE_PONG),
        Ok(Message::Frame(_)) => Some(MSG_TYPE_NONE),
        Err(_) => None,
    });
    let kind = kind.flatten();
    if matches!(kind, None | Some(MSG_TYPE_CLOSE)) {
        conn.disconnect();
    }
    kind.unwrap_or(MSG_TYPE_NONE)
}

// ============================================================================
// Plugin Export
// ============================================================================

zrtl_plugin! {
    name: "zrtl_websocket",
    symbols: [
        // Connection
        ("$WebSocket$connect", ws_connect),
        ("$WebSocket$close", ws_close),
        ("$WebSocket$is_connected", ws_is_connected),

        // Send
        ("$WebSocket$send", ws_send),
        ("$WebSocket$send_binary", ws_send_binary),
        ("$WebSocket$ping", ws_ping),

        // Receive
        ("$WebSocket$recv", ws_recv),
        ("$WebSocket$recv_binary", ws_recv_binary),
        ("$WebSocket$recv_type", ws_recv_type),

        // Async Operations
        ("$WebSocket$connect_async", ws_connect_async),
        ("$WebSocket$recv_async", ws_recv_async),
        ("$WebSocket$send_async", ws_send_async),
        ("$WebSocket$async_recv_result", ws_async_recv_result),
        ("$WebSocket$promise_free", ws_promise_free),
    ]
}

// ============================================================================
// Async Operations
// ============================================================================

/// Promise type tags for proper cleanup
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq)]
enum WsPromiseType {
    Connect = 1,
    Recv = 2,
    Send = 3,
}

/// State for async WebSocket connect
#[repr(C)]
struct ConnectState {
    header: StateMachineHeader,
    promise_type: WsPromiseType,
    url: String,
    result: i64,
}

/// Poll function for async connect
unsafe extern "C" fn connect_poll(state: *mut u8) -> i64 {
    let sm = &mut *(state as *mut ConnectState);

    // If already completed, return result
    if sm.header.async_state().is_finished() {
        return if sm.result > 0 {
            PollResult::Ready(sm.result).to_abi()
        } else {
            PollResult::Failed(-1).to_abi()
        };
    }

    // Try to connect
    match open(&sm.url) {
        Some(id) => {
            sm.result = id;
            sm.header.set_completed();
            PollResult::Ready(id).to_abi()
        }
        None => {
            sm.header.set_failed();
            PollResult::Failed(-1).to_abi()
        }
    }
}

/// Connect to WebSocket server asynchronously
/// Returns a ZrtlPromise pointer
#[no_mangle]
pub extern "C" fn ws_connect_async(url: StringPtr) -> *const ZrtlPromise {
    let url_str = match unsafe { string_as_str(url) } {
        Some(s) => s.to_string(),
        None => {
            // Return a failed promise
            let state = Box::new(ConnectState {
                header: StateMachineHeader::new(),
                promise_type: WsPromiseType::Connect,
                url: String::new(),
                result: 0,
            });
            let state_ptr = Box::into_raw(state) as *mut u8;
            // Mark as failed immediately
            unsafe { (*(state_ptr as *mut ConnectState)).header.set_failed(); }

            let promise = Box::new(unsafe { ZrtlPromise::new(state_ptr, connect_poll) });
            return Box::into_raw(promise);
        }
    };

    let state = Box::new(ConnectState {
        header: StateMachineHeader::new(),
        promise_type: WsPromiseType::Connect,
        url: url_str,
        result: 0,
    });
    let state_ptr = Box::into_raw(state) as *mut u8;

    let promise = Box::new(unsafe { ZrtlPromise::new(state_ptr, connect_poll) });
    Box::into_raw(promise)
}

/// State for async WebSocket receive
#[repr(C)]
struct RecvState {
    header: StateMachineHeader,
    promise_type: WsPromiseType,
    handle: i64,
    result_ptr: StringPtr,
    /// Keeps the result while it is here, where no collector reads.
    held: Option<Hold>,
}

/// Poll function for async receive - non-blocking check
unsafe extern "C" fn recv_poll(state: *mut u8) -> i64 {
    let sm = &mut *(state as *mut RecvState);

    // If already completed, return result
    if sm.header.async_state().is_finished() {
        return if !sm.result_ptr.is_null() {
            // Return handle value (we store it elsewhere, just signal ready)
            PollResult::Ready(sm.handle).to_abi()
        } else {
            PollResult::Failed(-1).to_abi()
        };
    }

    let Some(conn) = connection(sm.handle) else {
        sm.header.set_failed();
        return PollResult::Failed(-1).to_abi();
    };
    let read = match conn.socket.try_lock() {
        Ok(mut socket) => read_if_ready(&mut socket),
        // Another thread reads or sends.
        Err(TryLockError::WouldBlock) => Ok(None),
        Err(TryLockError::Poisoned(_)) => Err(-3),
    };
    match read {
        Ok(Some(message)) => {
            sm.result_ptr = string_new(&text_of(message));
            sm.held = Some(Hold::new(sm.result_ptr as i64));
            sm.header.set_completed();
            PollResult::Ready(sm.handle).to_abi()
        }
        Ok(None) => PollResult::Pending.to_abi(),
        Err(code) => {
            conn.disconnect();
            sm.header.set_failed();
            PollResult::Failed(code).to_abi()
        }
    }
}

/// The text or binary message that has come, if one has, without a wait;
/// the code of the failure once the connection has ended.
fn read_if_ready(socket: &mut Socket) -> Result<Option<Message>, i32> {
    let nonblocking = |socket: &mut Socket, on: bool| {
        if let MaybeTlsStream::Plain(tcp) = socket.get_mut() {
            let _ = tcp.set_nonblocking(on);
        }
    };
    nonblocking(socket, true);
    let read = match socket.read() {
        Ok(message @ (Message::Text(_) | Message::Binary(_))) => Ok(Some(message)),
        Ok(Message::Ping(data)) => {
            let _ = socket.send(Message::Pong(data));
            Ok(None)
        }
        Ok(Message::Pong(_) | Message::Frame(_)) => Ok(None),
        Ok(Message::Close(_)) => Err(-2),
        Err(tungstenite::Error::Io(e)) if e.kind() == std::io::ErrorKind::WouldBlock => Ok(None),
        Err(_) => Err(-1),
    };
    nonblocking(socket, false);
    read
}

/// Receive from WebSocket asynchronously
/// Returns a ZrtlPromise pointer. Poll result gives handle, use ws_async_recv_result to get string.
#[no_mangle]
pub extern "C" fn ws_recv_async(handle: i64) -> *const ZrtlPromise {
    let state = Box::new(RecvState {
        header: StateMachineHeader::new(),
        promise_type: WsPromiseType::Recv,
        handle,
        result_ptr: std::ptr::null_mut(),
        held: None,
    });
    let state_ptr = Box::into_raw(state) as *mut u8;

    let promise = Box::new(unsafe { ZrtlPromise::new(state_ptr, recv_poll) });
    Box::into_raw(promise)
}

/// Get the received message from a completed recv promise
/// The promise pointer should be from ws_recv_async after it completed
#[no_mangle]
pub extern "C" fn ws_async_recv_result(promise: *const ZrtlPromise) -> StringPtr {
    if promise.is_null() {
        return string_new("");
    }

    unsafe {
        let promise_ref = &*promise;
        let state = promise_ref.state_machine as *mut RecvState;
        if state.is_null() {
            return string_new("");
        }
        (*state).result_ptr
    }
}

/// State for async WebSocket send
#[repr(C)]
struct SendState {
    header: StateMachineHeader,
    promise_type: WsPromiseType,
    handle: i64,
    message: String,
}

/// Poll function for async send
unsafe extern "C" fn send_poll(state: *mut u8) -> i64 {
    let sm = &mut *(state as *mut SendState);

    if sm.header.async_state().is_finished() {
        return PollResult::Ready(1).to_abi();
    }

    let message = Message::Text(sm.message.clone());
    if connection(sm.handle).is_some_and(|conn| conn.send(message)) {
        sm.header.set_completed();
        PollResult::Ready(1).to_abi()
    } else {
        sm.header.set_failed();
        PollResult::Failed(-1).to_abi()
    }
}

/// Send message asynchronously
/// Returns a ZrtlPromise pointer
#[no_mangle]
pub extern "C" fn ws_send_async(handle: i64, message: StringPtr) -> *const ZrtlPromise {
    let msg_str = unsafe { string_as_str(message) }.unwrap_or("").to_string();

    let state = Box::new(SendState {
        header: StateMachineHeader::new(),
        promise_type: WsPromiseType::Send,
        handle,
        message: msg_str,
    });
    let state_ptr = Box::into_raw(state) as *mut u8;

    let promise = Box::new(unsafe { ZrtlPromise::new(state_ptr, send_poll) });
    Box::into_raw(promise)
}

/// Free a promise after use (for memory cleanup)
///
/// This properly deallocates the state machine based on the promise type tag
/// stored in the state. The type tag is at a fixed offset after the header.
#[no_mangle]
pub extern "C" fn ws_promise_free(promise: *mut ZrtlPromise) {
    if promise.is_null() {
        return;
    }

    unsafe {
        let promise_box = Box::from_raw(promise);
        if !promise_box.state_machine.is_null() {
            // Read the promise type tag (it's right after the header in all state types)
            // ConnectState, RecvState, SendState all have: header, promise_type, ...
            let type_ptr = promise_box.state_machine.add(std::mem::size_of::<StateMachineHeader>());
            let promise_type = *(type_ptr as *const WsPromiseType);

            // Free the appropriate state type
            match promise_type {
                WsPromiseType::Connect => {
                    let _ = Box::from_raw(promise_box.state_machine as *mut ConnectState);
                }
                WsPromiseType::Recv => {
                    let state = Box::from_raw(promise_box.state_machine as *mut RecvState);
                    // Also free the result string if it was allocated
                    if !state.result_ptr.is_null() {
                        zrtl::string_free(state.result_ptr);
                    }
                }
                WsPromiseType::Send => {
                    let _ = Box::from_raw(promise_box.state_machine as *mut SendState);
                }
            }
        }
        // promise_box is dropped here, freeing the ZrtlPromise struct
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::c_void;
    use std::net::TcpListener;
    use std::sync::atomic::AtomicUsize;
    use std::thread::{self, JoinHandle};
    use std::time::Duration;

    // A host that counts the waits a plugin tells it of.
    static WAITS: AtomicUsize = AtomicUsize::new(0);

    unsafe extern "C" fn wait(call: unsafe extern "C" fn(*mut c_void), data: *mut c_void) {
        WAITS.fetch_add(1, Ordering::SeqCst);
        unsafe { call(data) };
    }

    unsafe extern "C" fn poll() {}

    /// Run `f` on a thread, and go on once it waits.
    fn waiting<R: Send + 'static>(f: impl FnOnce() -> R + Send + 'static) -> JoinHandle<R> {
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

    /// A connection, and the server's end of it.
    fn connected() -> (i64, WebSocket<TcpStream>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("ws://{}", listener.local_addr().unwrap());
        let server = thread::spawn(move || tungstenite::accept(listener.accept().unwrap().0));
        let handle = ws_connect(string_new(&url));
        assert_ne!(handle, 0);
        (handle, server.join().unwrap().unwrap())
    }

    fn text(s: StringPtr) -> String {
        unsafe { string_as_str(s) }.unwrap().to_string()
    }

    #[test]
    fn a_wait_for_a_message_holds_up_no_other_connection() {
        let (quiet, mut quiet_server) = connected();
        let (busy, mut busy_server) = connected();
        let read = waiting(move || text(ws_recv(quiet)));

        assert_eq!(beside(move || ws_send(busy, string_new("hello"))), 1);
        assert_eq!(busy_server.read().unwrap(), Message::Text("hello".into()));
        assert_eq!(beside(move || ws_is_connected(quiet)), 1);
        // A poll of the connection that is read is pending, not a wait.
        let polled = beside(move || unsafe {
            let promise = ws_recv_async(quiet) as *mut ZrtlPromise;
            let pending = (*promise).poll().is_pending();
            ws_promise_free(promise);
            pending
        });
        assert!(polled);

        quiet_server.send(Message::Text("late".into())).unwrap();
        assert_eq!(read.join().unwrap(), "late");
        // The server's end is gone, so the close does not wait for it.
        drop((quiet_server, busy_server));
        ws_close(quiet);
        ws_close(busy);
        assert_eq!(ws_is_connected(busy), 0);
    }

    #[test]
    fn a_poll_takes_the_message_that_came() {
        let (handle, mut server) = connected();
        let promise = ws_recv_async(handle) as *mut ZrtlPromise;
        assert!(unsafe { (*promise).poll() }.is_pending());
        server.send(Message::Ping(vec![1])).unwrap();
        server.send(Message::Binary(vec![0xff, 0x01])).unwrap();
        while unsafe { (*promise).poll() }.is_pending() {
            thread::yield_now();
        }
        assert_eq!(text(ws_async_recv_result(promise)), "ff01");
        ws_promise_free(promise);
        // The socket waits again, as a blocking receive needs.
        let read = waiting(move || text(ws_recv(handle)));
        server.send(Message::Text("next".into())).unwrap();
        assert_eq!(read.join().unwrap(), "next");
    }

    #[test]
    fn test_invalid_url() {
        let handle = ws_connect(string_new("not a valid url"));
        assert_eq!(handle, 0);
    }

    #[test]
    fn test_connection_refused() {
        // This will fail to connect but shouldn't crash
        let handle = ws_connect(string_new("ws://127.0.0.1:1"));
        assert_eq!(handle, 0);
    }

    #[test]
    fn test_is_connected_invalid_handle() {
        assert_eq!(ws_is_connected(999), 0);
    }

    #[test]
    fn test_send_invalid_handle() {
        assert_eq!(ws_send(999, string_new("test")), 0);
    }

    #[test]
    fn test_async_connect_invalid_url() {
        // Test that async connect with invalid URL returns a promise
        let url = string_new("not a valid url");
        let promise = ws_connect_async(url);
        assert!(!promise.is_null());

        // Poll it - should fail
        unsafe {
            let promise_mut = promise as *mut ZrtlPromise;
            let result = (*promise_mut).poll();
            assert!(result.is_failed());
        }
    }
}
