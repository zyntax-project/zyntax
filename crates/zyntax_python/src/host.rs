//! What the host hands a program: the arguments it was started with,
//! reached from the library as `$Host$argc` and `$Host$argv`, the
//! clocks, `$Host$time` and `$Host$perf_counter`, byte strings and
//! whole files.
//!
//! A byte string is laid out as a string is, so the two share storage
//! and release; what differs is that its bytes are not text, so
//! nothing here reads them as UTF-8, and what is made only as bytes
//! carries no TEXT flag.

use std::sync::OnceLock;
use zrtl::{StringConstPtr, StringPtr};

static ARGS: OnceLock<Vec<String>> = OnceLock::new();

/// The program's arguments, `sys.argv` in Python's terms: the script's
/// path first. Set once per process; a later call keeps the first.
pub fn set_args(args: Vec<String>) {
    let _ = ARGS.set(args);
}

extern "C" fn host_argc() -> i64 {
    ARGS.get().map_or(0, |args| args.len() as i64)
}

extern "C" fn host_argv(i: i64) -> zrtl::StringPtr {
    match usize::try_from(i)
        .ok()
        .and_then(|i| ARGS.get().and_then(|args| args.get(i)))
    {
        Some(arg) => zrtl::string_new(arg),
        None => std::ptr::null_mut(),
    }
}

/// Where the host keeps temporary files: `TMPDIR` or `/tmp` on Unix,
/// the system's temporary directory on Windows.
extern "C" fn host_temp_dir() -> zrtl::StringPtr {
    let dir = std::env::temp_dir();
    let text = dir.to_string_lossy();
    // Python's has no separator at its end, a root excepted.
    let trimmed = text.trim_end_matches(['/', '\\']);
    zrtl::string_new(if trimmed.is_empty() { &text } else { trimmed })
}

/// Seconds since the Unix epoch, as `time.time()` gives them.
extern "C" fn host_time() -> f64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

/// Seconds on a clock that only goes forward, from the first reading.
extern "C" fn host_perf_counter() -> f64 {
    static START: OnceLock<std::time::Instant> = OnceLock::new();
    START
        .get_or_init(std::time::Instant::now)
        .elapsed()
        .as_secs_f64()
}

/// The one address a call through a function value passes for an
/// argument it leaves out; the function's code replaces it by the
/// default it keeps. Shaped like a box so that reading it by mistake
/// finds None rather than garbage.
static MISSING_ARG: [u64; 6] = [0; 6];

extern "C" fn host_missing_arg() -> *const u8 {
    MISSING_ARG.as_ptr() as *const u8
}

/// The bytes of a blob, empty for null.
unsafe fn blob<'a>(p: StringConstPtr) -> &'a [u8] {
    // SAFETY: null or a string the program holds.
    unsafe { zrtl::string_as_bytes(p) }
}

/// A blob of the one byte `v`.
extern "C" fn host_bytes_of_byte(v: i64) -> StringPtr {
    zrtl::bytes_new(&[v as u8])
}

/// The box category of a byte string, the tag's low byte.
const BYTES_TAG: u32 = 6;

extern "C" fn drop_blob(p: *mut u8) {
    if !p.is_null() {
        // SAFETY: the box's payload is a blob this module copied.
        unsafe { zrtl::string::string_free(p as StringPtr) }
    }
}

/// Box a byte string: the box owns a copy, as a string's box does, and
/// frees it with itself.
extern "C" fn host_bytes_box(a: StringConstPtr) -> *mut zrtl::DynamicBox {
    // SAFETY: a blob the program holds.
    let copy = unsafe { zrtl::string::string_copy(a) };
    zrtl::DynamicBox {
        tag: zrtl::TypeTag::from_raw(BYTES_TAG),
        size: std::mem::size_of::<*const u8>() as u32,
        data: copy as *mut u8,
        dropper: Some(drop_blob),
        display_fn: None,
    }
    .into_raw()
}

extern "C" fn host_bytes_repeat(a: StringConstPtr, n: i64) -> StringPtr {
    // SAFETY: a blob the program holds.
    let a = unsafe { blob(a) };
    zrtl::bytes_new(&a.repeat(usize::try_from(n).unwrap_or(0)))
}

/// The byte at `i`, counted from the end when negative; -1 out of range.
extern "C" fn host_bytes_at(a: StringConstPtr, i: i64) -> i64 {
    // SAFETY: a blob the program holds.
    let a = unsafe { blob(a) };
    let i = if i < 0 { i + a.len() as i64 } else { i };
    usize::try_from(i)
        .ok()
        .and_then(|i| a.get(i))
        .map_or(-1, |b| *b as i64)
}

/// The bytes from `start` to `end`, both clamped into the blob.
extern "C" fn host_bytes_slice(a: StringConstPtr, start: i64, end: i64) -> StringPtr {
    // SAFETY: a blob the program holds.
    let a = unsafe { blob(a) };
    let n = a.len() as i64;
    let start = start.clamp(0, n) as usize;
    let end = end.clamp(start as i64, n) as usize;
    zrtl::bytes_new(&a[start..end])
}

extern "C" fn host_bytes_eq(a: StringConstPtr, b: StringConstPtr) -> i32 {
    // SAFETY: blobs the program holds.
    unsafe { zrtl::string::string_equals(a, b) as i32 }
}

extern "C" fn host_bytes_hash(a: StringConstPtr) -> i64 {
    // SAFETY: a blob the program holds.
    let a = unsafe { blob(a) };
    // FNV-1a, folded to a non-negative value like a string's hash.
    (zrtl::fnv1a_bytes(a) >> 1) as i64
}

/// `repr(b)`: the bytes as Python spells a bytes literal.
extern "C" fn host_bytes_repr(a: StringConstPtr) -> StringPtr {
    // SAFETY: a blob the program holds.
    let a = unsafe { blob(a) };
    let quote = if a.contains(&b'\'') && !a.contains(&b'"') {
        b'"'
    } else {
        b'\''
    };
    let mut out = Vec::with_capacity(a.len() + 3);
    out.push(b'b');
    out.push(quote);
    for &byte in a {
        match byte {
            b'\\' => out.extend_from_slice(b"\\\\"),
            b'\n' => out.extend_from_slice(b"\\n"),
            b'\r' => out.extend_from_slice(b"\\r"),
            b'\t' => out.extend_from_slice(b"\\t"),
            b if b == quote => {
                out.push(b'\\');
                out.push(b);
            }
            0x20..=0x7e => out.push(byte),
            _ => out.extend_from_slice(format!("\\x{byte:02x}").as_bytes()),
        }
    }
    out.push(quote);
    zrtl::string::string_from_bytes(&out)
}

/// The blob as text, when its bytes are UTF-8; null otherwise.
extern "C" fn host_bytes_decode(a: StringConstPtr) -> StringPtr {
    // SAFETY: a blob the program holds.
    let a = unsafe { blob(a) };
    match std::str::from_utf8(a) {
        Ok(_) => zrtl::string::string_from_bytes(a),
        Err(_) => std::ptr::null_mut(),
    }
}

/// A list as the library lays it out: storage, length, capacity.
#[repr(C)]
struct ListHeader {
    data: *const u8,
    len: i64,
    capacity: i64,
}

/// The elements of a list, `width` bytes each, as the bytes they are.
unsafe fn list_bytes<'a>(list: *const ListHeader, width: usize) -> &'a [u8] {
    if list.is_null() {
        return &[];
    }
    // SAFETY: a list header the program holds, with `len` elements.
    let header = unsafe { &*list };
    let n = usize::try_from(header.len).unwrap_or(0) * width;
    if header.data.is_null() || n == 0 {
        return &[];
    }
    unsafe { std::slice::from_raw_parts(header.data, n) }
}

/// `bytes(ints)`: each value 0 to 255; null when one is not.
extern "C" fn host_bytes_from_ints(list: *const ListHeader) -> StringPtr {
    // SAFETY: a list of i64 the program holds.
    let values = unsafe { list_bytes(list, 8) };
    let mut out = Vec::with_capacity(values.len() / 8);
    for v in values.as_chunks::<8>().0 {
        match u8::try_from(i64::from_ne_bytes(*v)) {
            Ok(b) => out.push(b),
            Err(_) => return std::ptr::null_mut(),
        }
    }
    zrtl::bytes_new(&out)
}

/// `bytes(n)`: `n` zero bytes.
extern "C" fn host_bytes_zeros(n: i64) -> StringPtr {
    zrtl::bytes_new(&vec![0u8; usize::try_from(n).unwrap_or(0)])
}

/// A byte buffer built up, as a blob.
extern "C" fn host_bytes_from_buffer(list: *const ListHeader) -> StringPtr {
    // SAFETY: a list of u8 the program holds.
    zrtl::string::string_from_bytes(unsafe { list_bytes(list, 1) })
}

/// Bytes `start` to `end` of a byte buffer, both clamped into it.
extern "C" fn host_bytes_from_buffer_range(
    list: *const ListHeader,
    start: i64,
    end: i64,
) -> StringPtr {
    // SAFETY: a list of u8 the program holds.
    let all = unsafe { list_bytes(list, 1) };
    let n = all.len() as i64;
    let start = start.clamp(0, n) as usize;
    let end = end.clamp(start as i64, n) as usize;
    zrtl::string::string_from_bytes(&all[start..end])
}

/// `array.tobytes()`: the storage of a list of `width`-byte elements.
extern "C" fn host_bytes_of_storage(list: *const ListHeader, width: i64) -> StringPtr {
    // SAFETY: a list the program holds, of elements `width` bytes wide.
    zrtl::bytes_new(unsafe { list_bytes(list, width.max(0) as usize) })
}

/// A blob's bytes copied to `data`, which holds room for them; the
/// count copied.
extern "C" fn host_bytes_copy_out(a: StringConstPtr, data: i64) -> i64 {
    // SAFETY: a blob the program holds; the caller sized the buffer.
    let a = unsafe { blob(a) };
    if data != 0 && !a.is_empty() {
        unsafe { std::ptr::copy_nonoverlapping(a.as_ptr(), data as *mut u8, a.len()) };
    }
    a.len() as i64
}

pub(crate) fn path_of(p: StringConstPtr) -> Option<String> {
    // SAFETY: a string the program holds.
    unsafe { zrtl::string::string_as_str(p) }.map(str::to_string)
}

/// Write `data` to the file at `path`, appending when `append` is not
/// zero; 0 on success, -1 on failure.
extern "C" fn host_file_write(path: StringConstPtr, data: StringConstPtr, append: i64) -> i64 {
    let Some(path) = path_of(path) else {
        return -1;
    };
    // SAFETY: a blob the program holds.
    let data = zrtl::heap::outside_heap(unsafe { blob(data) });
    let written = zrtl::heap::blocking(|| {
        if append != 0 {
            std::fs::OpenOptions::new()
                .append(true)
                .create(true)
                .open(&path)
                .and_then(|mut f| std::io::Write::write_all(&mut f, &data))
        } else {
            std::fs::write(&path, &data)
        }
    });
    if written.is_ok() { 0 } else { -1 }
}

/// The whole file at `path` as a blob; null when it cannot be read.
extern "C" fn host_file_read(path: StringConstPtr) -> StringPtr {
    let Some(path) = path_of(path) else {
        return std::ptr::null_mut();
    };
    match zrtl::heap::blocking(|| std::fs::read(&path)) {
        Ok(bytes) => zrtl::string::string_from_bytes(&bytes),
        Err(_) => std::ptr::null_mut(),
    }
}

/// Whether `s` is what `int()` accepts: optional sign and digits, with
/// surrounding whitespace and underscores between digits.
extern "C" fn host_is_int_literal(s: StringConstPtr) -> i64 {
    // SAFETY: a string the program holds.
    let text = unsafe { zrtl::string::string_as_str(s) };
    let Some(text) = text else {
        return 0;
    };
    let text = text.trim();
    let digits = text.strip_prefix(['+', '-']).unwrap_or(text);
    let ok = !digits.is_empty()
        && digits.as_bytes()[0].is_ascii_digit()
        && digits.as_bytes()[digits.len() - 1].is_ascii_digit()
        && digits
            .as_bytes()
            .iter()
            .all(|b| b.is_ascii_digit() || *b == b'_')
        && !digits.contains("__");
    ok as i64
}

/// Whether `s` is what `float()` accepts and `int()` does not.
extern "C" fn host_is_float_literal(s: StringConstPtr) -> i64 {
    // SAFETY: a string the program holds.
    let text = unsafe { zrtl::string::string_as_str(s) };
    let Some(text) = text else {
        return 0;
    };
    let text = text.trim();
    let bytes = text.as_bytes();
    let between_digits = |i: usize| {
        i > 0 && bytes[i - 1].is_ascii_digit() && bytes.get(i + 1).is_some_and(u8::is_ascii_digit)
    };
    if !(0..bytes.len()).all(|i| bytes[i] != b'_' || between_digits(i)) {
        return 0;
    }
    let text = text.replace('_', "");
    (text.parse::<f64>().is_ok()
        || matches!(
            text.to_ascii_lowercase().as_str(),
            "inf" | "-inf" | "+inf" | "nan" | "infinity" | "-infinity"
        )) as i64
}

/// The MD5 digest of a blob, 16 bytes. RFC 1321, straight through: the
/// benchmarks hash a few megabytes once.
extern "C" fn host_md5(a: StringConstPtr) -> StringPtr {
    // SAFETY: a blob the program holds.
    let data = unsafe { blob(a) };
    zrtl::bytes_new(&md5(data))
}

fn md5(data: &[u8]) -> [u8; 16] {
    const S: [u32; 64] = [
        7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 5, 9, 14, 20, 5, 9, 14, 20, 5,
        9, 14, 20, 5, 9, 14, 20, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 6, 10,
        15, 21, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21,
    ];
    let k: Vec<u32> = (0..64)
        .map(|i| ((i as f64 + 1.0).sin().abs() * 4294967296.0) as u32)
        .collect();
    let (mut a0, mut b0, mut c0, mut d0) =
        (0x67452301u32, 0xefcdab89u32, 0x98badcfeu32, 0x10325476u32);
    let mut message = data.to_vec();
    message.push(0x80);
    while message.len() % 64 != 56 {
        message.push(0);
    }
    message.extend_from_slice(&((data.len() as u64).wrapping_mul(8)).to_le_bytes());
    for chunk in message.as_chunks::<64>().0 {
        let m: Vec<u32> = chunk
            .as_chunks::<4>()
            .0
            .iter()
            .map(|w| u32::from_le_bytes(*w))
            .collect();
        let (mut a, mut b, mut c, mut d) = (a0, b0, c0, d0);
        for i in 0..64 {
            let (f, g) = match i / 16 {
                0 => ((b & c) | (!b & d), i),
                1 => ((d & b) | (!d & c), (5 * i + 1) % 16),
                2 => (b ^ c ^ d, (3 * i + 5) % 16),
                _ => (c ^ (b | !d), (7 * i) % 16),
            };
            let f = f.wrapping_add(a).wrapping_add(k[i]).wrapping_add(m[g]);
            a = d;
            d = c;
            c = b;
            b = b.wrapping_add(f.rotate_left(S[i]));
        }
        a0 = a0.wrapping_add(a);
        b0 = b0.wrapping_add(b);
        c0 = c0.wrapping_add(c);
        d0 = d0.wrapping_add(d);
    }
    let mut out = [0u8; 16];
    out[..4].copy_from_slice(&a0.to_le_bytes());
    out[4..8].copy_from_slice(&b0.to_le_bytes());
    out[8..12].copy_from_slice(&c0.to_le_bytes());
    out[12..].copy_from_slice(&d0.to_le_bytes());
    out
}

/// `codecs.decode(b, 'hex')` / `bytes.fromhex`: the bytes two hex digits
/// spell each; null when a digit is not one.
extern "C" fn host_bytes_from_hex(a: StringConstPtr) -> StringPtr {
    // SAFETY: a blob the program holds.
    let text = unsafe { blob(a) };
    let digits: Vec<u8> = text
        .iter()
        .copied()
        .filter(|b| !b.is_ascii_whitespace())
        .collect();
    if !digits.len().is_multiple_of(2) {
        return std::ptr::null_mut();
    }
    let mut out = Vec::with_capacity(digits.len() / 2);
    for pair in digits.as_chunks::<2>().0 {
        let hi = (pair[0] as char).to_digit(16);
        let lo = (pair[1] as char).to_digit(16);
        match (hi, lo) {
            (Some(h), Some(l)) => out.push((h * 16 + l) as u8),
            _ => return std::ptr::null_mut(),
        }
    }
    zrtl::bytes_new(&out)
}

/// A string as JSON spells it: quoted, with `"`, `\\` and the control
/// characters escaped and everything past ASCII as `\uXXXX`, as
/// `json.dumps` writes by default.
extern "C" fn host_json_escape(s: StringConstPtr) -> StringPtr {
    // SAFETY: a string the program holds.
    let text = unsafe { zrtl::string::string_as_str(s) }.unwrap_or("");
    let mut out = String::with_capacity(text.len() + 2);
    out.push('"');
    for c in text.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 || (c as u32) > 0x7e => {
                let mut units = [0u16; 2];
                for unit in c.encode_utf16(&mut units) {
                    out.push_str(&format!("\\u{unit:04x}"));
                }
            }
            c => out.push(c),
        }
    }
    out.push('"');
    zrtl::string::string_from_bytes(out.as_bytes())
}

/// Whether `json.dumps` writes a string as it is between quotes:
/// printable ASCII with no `"` or `\\`. 1 when it does, 0 otherwise.
extern "C" fn host_json_plain(s: StringConstPtr) -> i64 {
    // SAFETY: a string the program holds.
    let text = unsafe { zrtl::string::string_as_str(s) }.unwrap_or("");
    text.bytes()
        .all(|b| (0x20..=0x7e).contains(&b) && b != b'"' && b != b'\\') as i64
}

/// `struct.unpack`: the integer of `size` bytes at `offset`, signed or
/// not, big-endian or little. An unsigned value past i64 is clamped to
/// i64::MAX, the widest int here.
extern "C" fn host_struct_int(
    a: StringConstPtr,
    offset: i64,
    size: i64,
    signed: i64,
    big: i64,
) -> i64 {
    // SAFETY: a blob the program holds; the caller checked the length.
    let data = unsafe { blob(a) };
    let start = offset as usize;
    let bytes = &data[start..start + size as usize];
    let mut value: u64 = 0;
    if big != 0 {
        for b in bytes {
            value = (value << 8) | *b as u64;
        }
    } else {
        for b in bytes.iter().rev() {
            value = (value << 8) | *b as u64;
        }
    }
    if signed != 0 {
        let shift = 64 - 8 * size as u32;
        ((value << shift) as i64) >> shift
    } else {
        i64::try_from(value).unwrap_or(i64::MAX)
    }
}

/// `struct.unpack`: the float of `size` bytes (4 or 8) at `offset`.
extern "C" fn host_struct_float(a: StringConstPtr, offset: i64, size: i64, big: i64) -> f64 {
    // SAFETY: a blob the program holds; the caller checked the length.
    let data = unsafe { blob(a) };
    let start = offset as usize;
    let bytes = &data[start..start + size as usize];
    if size == 4 {
        let raw: [u8; 4] = bytes.try_into().expect("four bytes");
        if big != 0 {
            f32::from_be_bytes(raw) as f64
        } else {
            f32::from_le_bytes(raw) as f64
        }
    } else {
        let raw: [u8; 8] = bytes.try_into().expect("eight bytes");
        if big != 0 {
            f64::from_be_bytes(raw)
        } else {
            f64::from_le_bytes(raw)
        }
    }
}

/// `bytes.hex()`: two lowercase hex digits per byte.
extern "C" fn host_bytes_hex(a: StringConstPtr) -> StringPtr {
    // SAFETY: a blob the program holds.
    let data = unsafe { blob(a) };
    let mut out = String::with_capacity(data.len() * 2);
    for b in data {
        out.push_str(&format!("{b:02x}"));
    }
    zrtl::string::string_from_bytes(out.as_bytes())
}

/// `b` alone when it starts at a root, else `b` after `a` with one `/`
/// between them: the join of the bundled `os.path` module, which every
/// host shares.
fn join_paths(a: &str, b: &str) -> String {
    if std::path::Path::new(b).has_root() {
        return b.to_string();
    }
    if a.is_empty() || a.ends_with(std::path::is_separator) {
        return format!("{a}{b}");
    }
    format!("{a}/{b}")
}

/// `os.path.join(a, b)`.
extern "C" fn host_path_join(a: StringConstPtr, b: StringConstPtr) -> StringPtr {
    let (Some(a), Some(b)) = (path_of(a), path_of(b)) else {
        return std::ptr::null_mut();
    };
    zrtl::string::string_from_bytes(join_paths(&a, &b).as_bytes())
}

/// `os.path.dirname(p)`.
extern "C" fn host_path_dirname(p: StringConstPtr) -> StringPtr {
    let Some(p) = path_of(p) else {
        return std::ptr::null_mut();
    };
    let dir = std::path::Path::new(&p)
        .parent()
        .map(|d| d.to_string_lossy().into_owned())
        .unwrap_or_default();
    zrtl::string::string_from_bytes(dir.as_bytes())
}

/// `os.path.basename(p)`.
extern "C" fn host_path_basename(p: StringConstPtr) -> StringPtr {
    let Some(p) = path_of(p) else {
        return std::ptr::null_mut();
    };
    let base = std::path::Path::new(&p)
        .file_name()
        .map(|d| d.to_string_lossy().into_owned())
        .unwrap_or_default();
    zrtl::string::string_from_bytes(base.as_bytes())
}

/// Remove the file at `path`; 0 on success, -1 when it cannot be.
extern "C" fn host_file_remove(path: StringConstPtr) -> i64 {
    match path_of(path).map(std::fs::remove_file) {
        Some(Ok(())) => 0,
        _ => -1,
    }
}

extern "C" fn host_file_exists(path: StringConstPtr) -> i64 {
    path_of(path).is_some_and(|p| std::path::Path::new(&p).exists()) as i64
}

static INFO: zrtl::ZrtlInfo = zrtl::ZrtlInfo::new(c"python_host".as_ptr());
static SYMBOLS: [zrtl::ZrtlSymbol; 89] = [
    zrtl::ZrtlSymbol::new(
        c"$Host$environ".as_ptr(),
        crate::host_os::host_environ as *const u8,
    ),
    zrtl::ZrtlSymbol::new(
        c"$Host$getcwd".as_ptr(),
        crate::host_os::host_getcwd as *const u8,
    ),
    zrtl::ZrtlSymbol::new(
        c"$Host$getpid".as_ptr(),
        crate::host_os::host_getpid as *const u8,
    ),
    zrtl::ZrtlSymbol::new(
        c"$Host$listdir".as_ptr(),
        crate::host_os::host_listdir as *const u8,
    ),
    zrtl::ZrtlSymbol::new(
        c"$Host$path_kind".as_ptr(),
        crate::host_os::host_path_kind as *const u8,
    ),
    zrtl::ZrtlSymbol::new(
        c"$Host$path_size".as_ptr(),
        crate::host_os::host_path_size as *const u8,
    ),
    zrtl::ZrtlSymbol::new(
        c"$Host$path_change".as_ptr(),
        crate::host_os::host_path_change as *const u8,
    ),
    zrtl::ZrtlSymbol::new(
        c"$Host$local_offset".as_ptr(),
        crate::host_os::host_local_offset as *const u8,
    ),
    zrtl::ZrtlSymbol::new(
        c"$Host$sleep".as_ptr(),
        crate::host_os::host_sleep as *const u8,
    ),
    zrtl::ZrtlSymbol::new(
        c"$Host$time_ns".as_ptr(),
        crate::host_os::host_time_ns as *const u8,
    ),
    zrtl::ZrtlSymbol::new(
        c"$Host$perf_counter_ns".as_ptr(),
        crate::host_os::host_perf_counter_ns as *const u8,
    ),
    zrtl::ZrtlSymbol::new(
        c"$Host$stdin_rest".as_ptr(),
        crate::host_os::host_stdin_rest as *const u8,
    ),
    zrtl::ZrtlSymbol::new(
        c"$Host$libm".as_ptr(),
        crate::host_os::host_libm as *const u8,
    ),
    zrtl::ZrtlSymbol::new(
        c"$Host$ldexp".as_ptr(),
        crate::host_os::host_ldexp as *const u8,
    ),
    zrtl::ZrtlSymbol::new(c"$Host$temp_dir".as_ptr(), host_temp_dir as *const u8),
    zrtl::ZrtlSymbol::new(
        c"$Host$big_int_arith".as_ptr(),
        crate::host_bigval::host_int_arith as *const u8,
    ),
    zrtl::ZrtlSymbol::new(
        c"$Host$big_int_divmod".as_ptr(),
        crate::host_bigval::host_int_divmod as *const u8,
    ),
    zrtl::ZrtlSymbol::new(
        c"$Host$big_int_arith_words".as_ptr(),
        crate::host_bigval::host_int_arith_words as *const u8,
    ),
    zrtl::ZrtlSymbol::new(
        c"$Host$big_int_of_halves".as_ptr(),
        crate::host_bigval::host_int_of_halves as *const u8,
    ),
    zrtl::ZrtlSymbol::new(
        c"$Host$big_int_cmp".as_ptr(),
        crate::host_bigval::host_int_cmp as *const u8,
    ),
    zrtl::ZrtlSymbol::new(
        c"$Host$big_int_cmp_f64".as_ptr(),
        crate::host_bigval::host_int_cmp_f64 as *const u8,
    ),
    zrtl::ZrtlSymbol::new(
        c"$Host$big_int_f64".as_ptr(),
        crate::host_bigval::host_int_f64 as *const u8,
    ),
    zrtl::ZrtlSymbol::new(
        c"$Host$big_int_truediv".as_ptr(),
        crate::host_bigval::host_int_truediv as *const u8,
    ),
    zrtl::ZrtlSymbol::new(
        c"$Host$big_int_of_f64".as_ptr(),
        crate::host_bigval::host_int_of_f64 as *const u8,
    ),
    zrtl::ZrtlSymbol::new(
        c"$Host$big_int_hash".as_ptr(),
        crate::host_bigval::host_int_hash as *const u8,
    ),
    zrtl::ZrtlSymbol::new(
        c"$Host$big_int_digits".as_ptr(),
        crate::host_bigval::host_int_digits as *const u8,
    ),
    zrtl::ZrtlSymbol::new(
        c"$Host$big_int_str".as_ptr(),
        crate::host_bigval::host_int_str as *const u8,
    ),
    zrtl::ZrtlSymbol::new(
        c"$Host$big_int_parse".as_ptr(),
        crate::host_bigval::host_int_parse as *const u8,
    ),
    zrtl::ZrtlSymbol::new(
        c"$Host$big_int_bits".as_ptr(),
        crate::host_bigval::host_int_bits as *const u8,
    ),
    zrtl::ZrtlSymbol::new(
        c"$Host$big_int_powmod".as_ptr(),
        crate::host_bigval::host_int_powmod as *const u8,
    ),
    zrtl::ZrtlSymbol::new(
        c"$Host$big_int_isqrt".as_ptr(),
        crate::host_bigval::host_int_isqrt as *const u8,
    ),
    zrtl::ZrtlSymbol::new(
        c"$Host$big_int_mulmod".as_ptr(),
        crate::host_bigval::host_int_mulmod as *const u8,
    ),
    zrtl::ZrtlSymbol::new(
        c"$Host$big_int_gcd".as_ptr(),
        crate::host_bigval::host_int_gcd as *const u8,
    ),
    zrtl::ZrtlSymbol::new(
        c"$Host$big_int_round".as_ptr(),
        crate::host_bigval::host_int_round as *const u8,
    ),
    zrtl::ZrtlSymbol::new(
        c"$Host$big_int_bytes".as_ptr(),
        crate::host_bigval::host_int_bytes as *const u8,
    ),
    zrtl::ZrtlSymbol::new(
        c"$Host$big_int_of_bytes".as_ptr(),
        crate::host_bigval::host_int_of_bytes as *const u8,
    ),
    zrtl::ZrtlSymbol::new(
        c"$Host$int_bit_length".as_ptr(),
        crate::host_numbers::host_int_bit_length as *const u8,
    ),
    zrtl::ZrtlSymbol::new(
        c"$Host$int_bit_count".as_ptr(),
        crate::host_numbers::host_int_bit_count as *const u8,
    ),
    zrtl::ZrtlSymbol::new(
        c"$Host$int_to_bytes".as_ptr(),
        crate::host_numbers::host_int_to_bytes as *const u8,
    ),
    zrtl::ZrtlSymbol::new(
        c"$Host$float_is_integer".as_ptr(),
        crate::host_numbers::host_float_is_integer as *const u8,
    ),
    zrtl::ZrtlSymbol::new(
        c"$Host$bytes_expandtabs".as_ptr(),
        crate::host_bytes::host_bytes_expandtabs as *const u8,
    ),
    zrtl::ZrtlSymbol::new(
        c"$Host$bytes_translate".as_ptr(),
        crate::host_bytes::host_bytes_translate as *const u8,
    ),
    zrtl::ZrtlSymbol::new(
        c"$Host$bytes_maketrans".as_ptr(),
        crate::host_bytes::host_bytes_maketrans as *const u8,
    ),
    zrtl::ZrtlSymbol::new(
        c"$Host$bytes_find".as_ptr(),
        crate::host_bytes::host_bytes_find as *const u8,
    ),
    zrtl::ZrtlSymbol::new(
        c"$Host$bytes_edge".as_ptr(),
        crate::host_bytes::host_bytes_edge as *const u8,
    ),
    zrtl::ZrtlSymbol::new(
        c"$Host$bytes_replace_n".as_ptr(),
        crate::host_bytes::host_bytes_replace_n as *const u8,
    ),
    zrtl::ZrtlSymbol::new(
        c"$Host$bytes_case_map".as_ptr(),
        crate::host_bytes::host_bytes_case_map as *const u8,
    ),
    zrtl::ZrtlSymbol::new(
        c"$Host$bytes_check".as_ptr(),
        crate::host_bytes::host_bytes_check as *const u8,
    ),
    zrtl::ZrtlSymbol::new(
        c"$Host$bytes_strip".as_ptr(),
        crate::host_bytes::host_bytes_strip as *const u8,
    ),
    zrtl::ZrtlSymbol::new(
        c"$Host$bytes_justify".as_ptr(),
        crate::host_bytes::host_bytes_justify as *const u8,
    ),
    zrtl::ZrtlSymbol::new(
        c"$Host$bytes_cuts".as_ptr(),
        crate::host_bytes::host_bytes_cuts as *const u8,
    ),
    zrtl::ZrtlSymbol::new(
        c"$Host$bytes_cut_at".as_ptr(),
        crate::host_bytes::host_bytes_cut_at as *const u8,
    ),
    zrtl::ZrtlSymbol::new(c"$Host$argc".as_ptr(), host_argc as *const u8),
    zrtl::ZrtlSymbol::new(c"$Host$argv".as_ptr(), host_argv as *const u8),
    zrtl::ZrtlSymbol::new(c"$Host$time".as_ptr(), host_time as *const u8),
    zrtl::ZrtlSymbol::new(
        c"$Host$perf_counter".as_ptr(),
        host_perf_counter as *const u8,
    ),
    zrtl::ZrtlSymbol::new(c"$Host$missing_arg".as_ptr(), host_missing_arg as *const u8),
    zrtl::ZrtlSymbol::new(
        c"$Host$bytes_of_byte".as_ptr(),
        host_bytes_of_byte as *const u8,
    ),
    zrtl::ZrtlSymbol::new(c"$Host$bytes_box".as_ptr(), host_bytes_box as *const u8),
    zrtl::ZrtlSymbol::new(
        c"$Host$bytes_of_storage".as_ptr(),
        host_bytes_of_storage as *const u8,
    ),
    zrtl::ZrtlSymbol::new(
        c"$Host$bytes_from_buffer_range".as_ptr(),
        host_bytes_from_buffer_range as *const u8,
    ),
    zrtl::ZrtlSymbol::new(
        c"$Host$bytes_repeat".as_ptr(),
        host_bytes_repeat as *const u8,
    ),
    zrtl::ZrtlSymbol::new(c"$Host$bytes_at".as_ptr(), host_bytes_at as *const u8),
    zrtl::ZrtlSymbol::new(c"$Host$bytes_slice".as_ptr(), host_bytes_slice as *const u8),
    zrtl::ZrtlSymbol::new(c"$Host$bytes_eq".as_ptr(), host_bytes_eq as *const u8),
    zrtl::ZrtlSymbol::new(c"$Host$bytes_hash".as_ptr(), host_bytes_hash as *const u8),
    zrtl::ZrtlSymbol::new(c"$Host$bytes_repr".as_ptr(), host_bytes_repr as *const u8),
    zrtl::ZrtlSymbol::new(
        c"$Host$bytes_decode".as_ptr(),
        host_bytes_decode as *const u8,
    ),
    zrtl::ZrtlSymbol::new(
        c"$Host$bytes_from_ints".as_ptr(),
        host_bytes_from_ints as *const u8,
    ),
    zrtl::ZrtlSymbol::new(c"$Host$bytes_zeros".as_ptr(), host_bytes_zeros as *const u8),
    zrtl::ZrtlSymbol::new(
        c"$Host$bytes_from_buffer".as_ptr(),
        host_bytes_from_buffer as *const u8,
    ),
    zrtl::ZrtlSymbol::new(
        c"$Host$bytes_copy_out".as_ptr(),
        host_bytes_copy_out as *const u8,
    ),
    zrtl::ZrtlSymbol::new(c"$Host$file_write".as_ptr(), host_file_write as *const u8),
    zrtl::ZrtlSymbol::new(c"$Host$file_read".as_ptr(), host_file_read as *const u8),
    zrtl::ZrtlSymbol::new(c"$Host$file_remove".as_ptr(), host_file_remove as *const u8),
    zrtl::ZrtlSymbol::new(c"$Host$md5".as_ptr(), host_md5 as *const u8),
    zrtl::ZrtlSymbol::new(c"$Host$bytes_hex".as_ptr(), host_bytes_hex as *const u8),
    zrtl::ZrtlSymbol::new(c"$Host$struct_int".as_ptr(), host_struct_int as *const u8),
    zrtl::ZrtlSymbol::new(
        c"$Host$struct_float".as_ptr(),
        host_struct_float as *const u8,
    ),
    zrtl::ZrtlSymbol::new(c"$Host$json_escape".as_ptr(), host_json_escape as *const u8),
    zrtl::ZrtlSymbol::new(c"$Host$json_plain".as_ptr(), host_json_plain as *const u8),
    zrtl::ZrtlSymbol::new(
        c"$Host$bytes_from_hex".as_ptr(),
        host_bytes_from_hex as *const u8,
    ),
    zrtl::ZrtlSymbol::new(c"$Host$path_join".as_ptr(), host_path_join as *const u8),
    zrtl::ZrtlSymbol::new(
        c"$Host$path_dirname".as_ptr(),
        host_path_dirname as *const u8,
    ),
    zrtl::ZrtlSymbol::new(
        c"$Host$path_basename".as_ptr(),
        host_path_basename as *const u8,
    ),
    zrtl::ZrtlSymbol::new(
        c"$Host$is_int_literal".as_ptr(),
        host_is_int_literal as *const u8,
    ),
    zrtl::ZrtlSymbol::new(
        c"$Host$is_float_literal".as_ptr(),
        host_is_float_literal as *const u8,
    ),
    zrtl::ZrtlSymbol::new(
        c"$Host$float_hash".as_ptr(),
        crate::host_numbers::host_float_hash as *const u8,
    ),
    zrtl::ZrtlSymbol::new(c"$Host$file_exists".as_ptr(), host_file_exists as *const u8),
];

/// The host's symbols as a plugin the runtime links like any other.
pub(crate) fn static_plugin() -> zrtl::StaticPlugin {
    zrtl::StaticPlugin {
        info: &INFO,
        symbols: &SYMBOLS,
    }
}

#[cfg(test)]
mod tests {
    use super::join_paths;

    #[test]
    fn paths_join_with_a_forward_slash() {
        assert_eq!(join_paths("/x", "y"), "/x/y");
        assert_eq!(join_paths("a/", "b"), "a/b");
        assert_eq!(join_paths("a", "/b"), "/b");
        assert_eq!(join_paths("", "b"), "b");
        assert_eq!(join_paths("a", ""), "a/");
    }
}
