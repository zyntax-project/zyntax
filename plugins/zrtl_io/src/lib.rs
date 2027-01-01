//! ZRTL I/O Plugin
//!
//! Provides standard I/O operations for Zyntax-based languages using
//! the ZRTL SDK string format.
//!
//! ## Exported Symbols
//!
//! ### String Output
//! - `$IO$print` - Print ZRTL string to stdout (no newline)
//! - `$IO$println` - Print ZRTL string with newline to stdout
//! - `$IO$eprint` - Print ZRTL string to stderr (no newline)
//! - `$IO$eprintln` - Print ZRTL string with newline to stderr
//!
//! ### Primitive Output
//! - `$IO$print_i64`, `$IO$println_i64` - Print integers
//! - `$IO$print_f64`, `$IO$println_f64` - Print floats
//! - `$IO$print_bool`, `$IO$println_bool` - Print booleans
//!
//! ### Input
//! - `$IO$read_line` - Read line from stdin, returns ZRTL string
//! - `$IO$input` - Read line with prompt, returns ZRTL string
//!
//! ### Formatting
//! - `$IO$format_i64` - Format integer as ZRTL string
//! - `$IO$format_f64` - Format float as ZRTL string
//! - `$IO$format_bool` - Format boolean as ZRTL string

use std::io::{self, BufRead, Write};
use zrtl::heap::blocking;
use zrtl::{string_free, string_length, string_new, zrtl_plugin, StringConstPtr, StringPtr};

// ============================================================================
// DynamicBox Dropper Functions
// ============================================================================

/// Dropper for DynamicBox values whose `data` field is a ZRTL string pointer.
/// Frees the string using the ZRTL allocation layout (header + data bytes).
extern "C" fn drop_zrtl_string(ptr: *mut u8) {
    if ptr.is_null() {
        return;
    }
    unsafe { string_free(ptr as StringPtr) }
}

// ============================================================================
// String I/O Functions (using ZRTL string format)
// ============================================================================

/// Print a ZRTL string to stdout (no newline)
///
/// # Safety
/// The pointer must be a valid ZRTL string pointer.
#[no_mangle]
pub unsafe extern "C" fn io_print(s: StringConstPtr) {
    if s.is_null() {
        return;
    }
    if string_length(s) > 0 {
        if let Some(str_slice) = zrtl::string_as_str(s) {
            print!("{}", str_slice);
        }
    }
}

/// Print a ZRTL string to stdout with newline
///
/// # Safety
/// The pointer must be a valid ZRTL string pointer.
#[no_mangle]
pub unsafe extern "C" fn io_println(s: StringConstPtr) {
    if s.is_null() {
        println!();
        return;
    }
    if string_length(s) > 0 {
        if let Some(str_slice) = zrtl::string_as_str(s) {
            println!("{}", str_slice);
        } else {
            println!();
        }
    } else {
        println!();
    }
}

/// Print a ZRTL string to stderr (no newline)
///
/// # Safety
/// The pointer must be a valid ZRTL string pointer.
#[no_mangle]
pub unsafe extern "C" fn io_eprint(s: StringConstPtr) {
    if s.is_null() {
        return;
    }
    if string_length(s) > 0 {
        if let Some(str_slice) = zrtl::string_as_str(s) {
            eprint!("{}", str_slice);
        }
    }
}

/// Print a ZRTL string to stderr with newline
///
/// # Safety
/// The pointer must be a valid ZRTL string pointer.
#[no_mangle]
pub unsafe extern "C" fn io_eprintln(s: StringConstPtr) {
    if s.is_null() {
        eprintln!();
        return;
    }
    if string_length(s) > 0 {
        if let Some(str_slice) = zrtl::string_as_str(s) {
            eprintln!("{}", str_slice);
        } else {
            eprintln!();
        }
    } else {
        eprintln!();
    }
}

// ============================================================================
// Primitive I/O Functions
// ============================================================================

/// Print an i64 to stdout
#[no_mangle]
pub extern "C" fn io_print_i64(value: i64) {
    print!("{}", value);
}

/// Print an i64 to stdout with newline
#[no_mangle]
pub extern "C" fn io_println_i64(value: i64) {
    println!("{}", value);
}

/// Print a u64 to stdout
#[no_mangle]
pub extern "C" fn io_print_u64(value: u64) {
    print!("{}", value);
}

/// Print a u64 to stdout with newline
#[no_mangle]
pub extern "C" fn io_println_u64(value: u64) {
    println!("{}", value);
}

/// Print an f64 to stdout
#[no_mangle]
pub extern "C" fn io_print_f64(value: f64) {
    print!("{}", value);
}

/// Print an f64 to stdout with newline
#[no_mangle]
pub extern "C" fn io_println_f64(value: f64) {
    println!("{}", value);
}

/// Print a boolean to stdout
#[no_mangle]
pub extern "C" fn io_print_bool(value: bool) {
    print!("{}", value);
}

/// Print a boolean to stdout with newline
#[no_mangle]
pub extern "C" fn io_println_bool(value: bool) {
    println!("{}", value);
}

/// Print a single character (Unicode codepoint) to stdout
#[no_mangle]
pub extern "C" fn io_print_char(codepoint: u32) {
    if let Some(c) = char::from_u32(codepoint) {
        print!("{}", c);
    }
}

/// Print a single character with newline
#[no_mangle]
pub extern "C" fn io_println_char(codepoint: u32) {
    if let Some(c) = char::from_u32(codepoint) {
        println!("{}", c);
    } else {
        println!();
    }
}

// ============================================================================
// Flush Functions
// ============================================================================

/// Flush stdout
/// Returns 0 on success, -1 on error
#[no_mangle]
pub extern "C" fn io_flush() -> i32 {
    match io::stdout().flush() {
        Ok(()) => 0,
        Err(_) => -1,
    }
}

/// Flush stderr
/// Returns 0 on success, -1 on error
#[no_mangle]
pub extern "C" fn io_flush_stderr() -> i32 {
    match io::stderr().flush() {
        Ok(()) => 0,
        Err(_) => -1,
    }
}

// ============================================================================
// Input Functions (returning ZRTL strings)
// ============================================================================

/// Read a line from stdin
///
/// Returns a ZRTL string pointer.
/// The caller must free this memory using `string_free` from the SDK.
/// Returns null on EOF or error.
#[no_mangle]
pub extern "C" fn io_read_line() -> StringPtr {
    let mut buffer = String::new();

    match blocking(|| io::stdin().lock().read_line(&mut buffer)) {
        Ok(0) => std::ptr::null_mut(), // EOF
        Ok(_) => {
            // Remove trailing newline
            if buffer.ends_with('\n') {
                buffer.pop();
                if buffer.ends_with('\r') {
                    buffer.pop();
                }
            }
            // Return as ZRTL string
            string_new(&buffer)
        }
        Err(_) => std::ptr::null_mut(),
    }
}

/// Read a line from stdin with a prompt
///
/// The prompt is a ZRTL string that will be printed before reading.
/// Returns a ZRTL string pointer, caller must free with `string_free`.
///
/// # Safety
/// The prompt pointer must be a valid ZRTL string pointer or null.
#[no_mangle]
pub unsafe extern "C" fn io_input(prompt: StringConstPtr) -> StringPtr {
    // Print prompt if provided
    if !prompt.is_null() {
        io_print(prompt);
        let _ = io::stdout().flush();
    }
    io_read_line()
}

// ============================================================================
// Formatting Functions (returning ZRTL strings)
// ============================================================================

/// Format an i64 as a ZRTL string
///
/// Returns a ZRTL string pointer, caller must free with `string_free`.
#[no_mangle]
pub extern "C" fn io_format_i64(value: i64) -> StringPtr {
    let formatted = format!("{}", value);
    string_new(&formatted)
}

/// Format a u64 as a ZRTL string
#[no_mangle]
pub extern "C" fn io_format_u64(value: u64) -> StringPtr {
    let formatted = format!("{}", value);
    string_new(&formatted)
}

/// Format an f64 as a ZRTL string
#[no_mangle]
pub extern "C" fn io_format_f64(value: f64) -> StringPtr {
    let formatted = format!("{}", value);
    string_new(&formatted)
}

/// Format an f64 with specified decimal precision
#[no_mangle]
pub extern "C" fn io_format_f64_precision(value: f64, precision: u32) -> StringPtr {
    let formatted = format!("{:.prec$}", value, prec = precision as usize);
    string_new(&formatted)
}

/// Format a boolean as a ZRTL string ("true" or "false")
#[no_mangle]
pub extern "C" fn io_format_bool(value: bool) -> StringPtr {
    string_new(if value { "true" } else { "false" })
}

/// Format an i64 in hexadecimal (lowercase)
#[no_mangle]
pub extern "C" fn io_format_hex(value: i64) -> StringPtr {
    let formatted = format!("{:x}", value);
    string_new(&formatted)
}

/// Format an i64 in hexadecimal (uppercase)
#[no_mangle]
pub extern "C" fn io_format_hex_upper(value: i64) -> StringPtr {
    let formatted = format!("{:X}", value);
    string_new(&formatted)
}

/// Format an i64 in binary
#[no_mangle]
pub extern "C" fn io_format_binary(value: i64) -> StringPtr {
    let formatted = format!("{:b}", value);
    string_new(&formatted)
}

/// Format an i64 in octal
#[no_mangle]
pub extern "C" fn io_format_octal(value: i64) -> StringPtr {
    let formatted = format!("{:o}", value);
    string_new(&formatted)
}

/// Format a Unicode codepoint as a ZRTL string
#[no_mangle]
pub extern "C" fn io_format_char(codepoint: u32) -> StringPtr {
    if let Some(c) = char::from_u32(codepoint) {
        let formatted = format!("{}", c);
        string_new(&formatted)
    } else {
        string_new("")
    }
}

// ============================================================================
// String Memory Management (re-exported from SDK)
// ============================================================================

/// Free a ZRTL string allocated by this module
///
/// # Safety
/// The pointer must have been allocated by io_read_line, io_input, or io_format_*
#[no_mangle]
pub unsafe extern "C" fn io_string_free(s: StringPtr) {
    string_free(s);
}

/// A fresh copy of a string, owned by the caller and released with
/// `string_free`. What compiled code makes of a string it does not own
/// before it starts replacing it in a loop.
///
/// # Safety
/// `s` must be null or a valid string pointer.
#[no_mangle]
pub unsafe extern "C" fn io_string_copy(s: StringConstPtr) -> StringPtr {
    zrtl::string_copy(s)
}

// ============================================================================
// Dynamic Print (DynamicBox) - Handles ALL known ZRTL types
// ============================================================================

use std::fmt::Write as FmtWrite;

/// Format a DynamicBox value to a String (internal helper)
///
/// This handles ALL known ZRTL runtime types including:
/// - Primitives: Void, Bool, Int, UInt, Float
/// - String: ZRTL string
/// - Array: ZRTL array format [i32 cap][i32 len][elements]
/// - Tuple: Sequence of DynamicBox values
/// - Optional: None or Some(value)
/// - Pointer: Raw pointer display
/// - Struct/Class: Named struct with fields
/// - Enum: Variant index + optional payload
/// - Function: Function pointer
/// - Map: Key-value pairs (simplified display)
/// - TraitObject: Trait object (vtable + data)
/// - Opaque/Custom: Hex dump for unknown types
unsafe fn format_dynamic_box(value: &zrtl::DynamicBox, output: &mut String) {
    use zrtl::TypeCategory;

    if value.is_null() {
        output.push_str("null");
        return;
    }

    match value.category() {
        TypeCategory::Void => {
            output.push_str("void");
        }

        TypeCategory::Bool => {
            if let Some(b) = value.as_ref::<bool>() {
                let _ = write!(output, "{}", b);
            } else if let Some(b) = value.as_ref::<u8>() {
                let _ = write!(output, "{}", *b != 0);
            }
        }

        TypeCategory::Int => match value.size {
            1 => {
                if let Some(v) = value.as_ref::<i8>() {
                    let _ = write!(output, "{}", v);
                }
            }
            2 => {
                if let Some(v) = value.as_ref::<i16>() {
                    let _ = write!(output, "{}", v);
                }
            }
            4 => {
                if let Some(v) = value.as_ref::<i32>() {
                    let _ = write!(output, "{}", v);
                }
            }
            8 => {
                if let Some(v) = value.as_ref::<i64>() {
                    let _ = write!(output, "{}", v);
                }
            }
            16 => {
                if let Some(v) = value.as_ref::<i128>() {
                    let _ = write!(output, "{}", v);
                }
            }
            _ => {
                let _ = write!(output, "<int{}>", value.size * 8);
            }
        },

        TypeCategory::UInt if value.tag.0 == zrtl::TypeTag::CHAR.0 => {
            let number = value.as_ref::<u32>().copied().unwrap_or_default();
            output.push(char::from_u32(number).unwrap_or(char::REPLACEMENT_CHARACTER));
        }

        TypeCategory::UInt => match value.size {
            1 => {
                if let Some(v) = value.as_ref::<u8>() {
                    let _ = write!(output, "{}", v);
                }
            }
            2 => {
                if let Some(v) = value.as_ref::<u16>() {
                    let _ = write!(output, "{}", v);
                }
            }
            4 => {
                if let Some(v) = value.as_ref::<u32>() {
                    let _ = write!(output, "{}", v);
                }
            }
            8 => {
                if let Some(v) = value.as_ref::<u64>() {
                    let _ = write!(output, "{}", v);
                }
            }
            16 => {
                if let Some(v) = value.as_ref::<u128>() {
                    let _ = write!(output, "{}", v);
                }
            }
            _ => {
                let _ = write!(output, "<uint{}>", value.size * 8);
            }
        },

        TypeCategory::Float => match value.size {
            4 => {
                if let Some(v) = value.as_ref::<f32>() {
                    let _ = write!(output, "{}", v);
                }
            }
            8 => {
                if let Some(v) = value.as_ref::<f64>() {
                    let _ = write!(output, "{}", v);
                }
            }
            _ => {
                let _ = write!(output, "<float{}>", value.size * 8);
            }
        },

        TypeCategory::String => {
            let ptr = value.data as StringConstPtr;
            if !ptr.is_null() {
                let len = string_length(ptr);
                if len > 0 {
                    if let Some(s) = zrtl::string_as_str(ptr) {
                        output.push_str(s);
                    } else {
                        let _ = write!(output, "<invalid utf8, {} bytes>", len);
                    }
                }
            }
        }

        TypeCategory::Array => {
            // ZRTL array format: [i32 capacity][i32 length][elements...]
            let arr_ptr = value.data as zrtl::ArrayConstPtr;
            if arr_ptr.is_null() {
                output.push_str("[]");
                return;
            }

            let capacity = zrtl::array_capacity(arr_ptr) as usize;
            let len = zrtl::array_length(arr_ptr) as usize;

            // Validate: length must not exceed capacity
            if len > capacity || capacity > (1 << 28) {
                let _ = write!(output, "<array len={} cap={} (invalid)>", len, capacity);
                return;
            }

            output.push('[');

            // Determine element type from size (heuristic)
            // For now, assume elements are same size as (total_size - 8) / len
            let elem_size = if len > 0 && value.size > 8 {
                ((value.size as usize) - 8) / len
            } else {
                4 // Default to 4 bytes (i32/f32)
            };

            // Try to print elements based on common element sizes
            let data_ptr = zrtl::array_data::<u8>(arr_ptr);
            if data_ptr.is_null() {
                output.push_str("<null data>");
                output.push(']');
                return;
            }

            let display_len = len.min(10);
            for i in 0..display_len {
                if i > 0 {
                    output.push_str(", ");
                }

                match elem_size {
                    4 => {
                        // Could be i32 or f32, try f32 first for tensor arrays
                        let elem = *(data_ptr.add(i * 4) as *const f32);
                        if elem.is_finite() && elem.abs() < 1e10 {
                            let _ = write!(output, "{}", elem);
                        } else {
                            let elem_i = *(data_ptr.add(i * 4) as *const i32);
                            let _ = write!(output, "{}", elem_i);
                        }
                    }
                    8 => {
                        let elem = *(data_ptr.add(i * 8) as *const f64);
                        if elem.is_finite() && elem.abs() < 1e15 {
                            let _ = write!(output, "{}", elem);
                        } else {
                            let elem_i = *(data_ptr.add(i * 8) as *const i64);
                            let _ = write!(output, "{}", elem_i);
                        }
                    }
                    1 => {
                        let elem = *data_ptr.add(i);
                        let _ = write!(output, "{}", elem);
                    }
                    2 => {
                        let elem = *(data_ptr.add(i * 2) as *const i16);
                        let _ = write!(output, "{}", elem);
                    }
                    _ => {
                        let _ = write!(output, "?");
                    }
                }
            }

            if len > 10 {
                let _ = write!(output, ", ... ({} more)", len - 10);
            }
            output.push(']');
        }

        TypeCategory::Tuple => {
            // Tuple is stored as consecutive DynamicBox values
            // Size tells us total bytes, each DynamicBox is 32 bytes (on 64-bit)
            let box_size = std::mem::size_of::<zrtl::DynamicBox>();
            if box_size == 0 || (value.size as usize) % box_size != 0 {
                let _ = write!(output, "<tuple {} bytes (misaligned)>", value.size);
                return;
            }
            let num_elements = value.size as usize / box_size;
            if num_elements > 256 {
                let _ = write!(output, "<tuple {} elements (suspicious)>", num_elements);
                return;
            }
            output.push('(');
            let elements = value.data as *const zrtl::DynamicBox;
            if elements.is_null() {
                output.push_str("<null>)");
                return;
            }
            let display_count = num_elements.min(10);
            for i in 0..display_count {
                if i > 0 {
                    output.push_str(", ");
                }
                let elem = &*elements.add(i);
                format_dynamic_box(elem, output);
            }
            if num_elements > 10 {
                let _ = write!(output, ", ... ({} more)", num_elements - 10);
            }
            output.push(')');
        }

        TypeCategory::Optional => {
            // Optional: first byte is 0 (None) or 1 (Some), followed by value
            if value.size == 0 || value.data.is_null() {
                output.push_str("None");
            } else {
                let has_value = *value.data;
                if has_value == 0 {
                    output.push_str("None");
                } else {
                    output.push_str("Some(");
                    // The actual value follows the discriminant
                    // This is a simplified representation
                    let _ = write!(output, "<{} bytes>", value.size - 1);
                    output.push(')');
                }
            }
        }

        TypeCategory::Result => {
            // Result: first byte is 0 (Ok) or 1 (Err), followed by value
            if value.size == 0 || value.data.is_null() {
                output.push_str("Result(?)");
            } else {
                let is_err = *value.data;
                if is_err == 0 {
                    output.push_str("Ok(...)");
                } else {
                    output.push_str("Err(...)");
                }
            }
        }

        TypeCategory::Pointer => {
            let ptr_val = if value.size == 8 {
                value.as_ref::<u64>().map(|p| *p as usize).unwrap_or(0)
            } else {
                value.as_ref::<u32>().map(|p| *p as usize).unwrap_or(0)
            };
            let _ = write!(output, "0x{:x}", ptr_val);
        }

        TypeCategory::Function => {
            let _ = write!(output, "<fn@{:p}>", value.data);
        }

        TypeCategory::Struct | TypeCategory::Class => {
            // For struct/class, we don't have field names, just show a generic representation
            let _ = write!(output, "<struct {} bytes@{:p}>", value.size, value.data);
        }

        TypeCategory::Enum => {
            // Enum: typically a tag byte followed by payload
            if value.size > 0 && !value.data.is_null() {
                let tag = *value.data;
                let _ = write!(output, "<enum variant {}@{:p}>", tag, value.data);
            } else {
                output.push_str("<enum>");
            }
        }

        TypeCategory::Union => {
            let _ = write!(output, "<union {} bytes@{:p}>", value.size, value.data);
        }

        TypeCategory::Map => {
            let _ = write!(output, "<map@{:p}>", value.data);
        }

        TypeCategory::TraitObject => {
            let _ = write!(output, "<dyn trait@{:p}>", value.data);
        }

        TypeCategory::Opaque | TypeCategory::Custom => {
            // Check if this opaque type has a Display trait implementation
            if let Some(display_fn) = value.display_fn {
                // Call the display function to format the value
                let formatted_ptr = display_fn(value.data as *const u8);
                if !formatted_ptr.is_null() {
                    // Display function returned a heap-allocated ZRTL string pointer
                    let str_ptr = formatted_ptr as StringConstPtr;
                    if let Some(formatted_str) = zrtl::string_as_str(str_ptr) {
                        output.push_str(formatted_str);
                    } else {
                        output.push_str("<opaque (display invalid utf8)>");
                    }
                    // Free the display function's returned string (it was heap-allocated)
                    string_free(formatted_ptr as StringPtr);
                } else {
                    // Display function returned null - fall back to hex dump
                    output.push_str("<opaque (display failed)>");
                }
            } else {
                // No Display trait - do NOT dereference opaque data pointers.
                // Some runtime-backed values point to foreign allocations that are
                // not safely readable as raw bytes from this plugin.
                let kind = if value.category() == TypeCategory::Custom {
                    "custom"
                } else {
                    "opaque"
                };
                let type_id = value.tag.type_id();
                if value.data.is_null() {
                    let _ = write!(output, "<{} type_id={} null>", kind, type_id);
                } else {
                    let _ = write!(output, "<{} type_id={} @{:p}>", kind, type_id, value.data);
                }
            }
        }
    }
}

/// Print any DynamicBox value (inspects type tag to determine format)
///
/// Supports ALL known ZRTL runtime types including Array, Tuple, Optional, etc.
///
/// # Safety
/// The pointer must point to a valid DynamicBox
#[no_mangle]
pub unsafe extern "C" fn io_print_dynamic(value_ptr: *const zrtl::DynamicBox) {
    if value_ptr.is_null() {
        print!("null");
        return;
    }
    let mut output = String::new();
    format_dynamic_box(&*value_ptr, &mut output);
    print!("{}", output);
}

/// Print any DynamicBox value with newline
#[no_mangle]
pub unsafe extern "C" fn io_println_dynamic(value_ptr: *const zrtl::DynamicBox) {
    if value_ptr.is_null() {
        println!("null");
        return;
    }
    let mut output = String::new();
    format_dynamic_box(&*value_ptr, &mut output);
    println!("{}", output);
}

/// Print any DynamicBox value to stderr
#[no_mangle]
pub unsafe extern "C" fn io_eprint_dynamic(value_ptr: *const zrtl::DynamicBox) {
    if value_ptr.is_null() {
        eprint!("null");
        return;
    }
    let mut output = String::new();
    format_dynamic_box(&*value_ptr, &mut output);
    eprint!("{}", output);
}

/// Print any DynamicBox value to stderr with newline
#[no_mangle]
pub unsafe extern "C" fn io_eprintln_dynamic(value_ptr: *const zrtl::DynamicBox) {
    if value_ptr.is_null() {
        eprintln!("null");
        return;
    }
    let mut output = String::new();
    format_dynamic_box(&*value_ptr, &mut output);
    eprintln!("{}", output);
}

/// Format a DynamicBox value to a ZRTL string
///
/// Returns a new ZRTL string that must be freed with string_free.
#[no_mangle]
pub unsafe extern "C" fn io_format_dynamic(value_ptr: *const zrtl::DynamicBox) -> StringPtr {
    if value_ptr.is_null() {
        return string_new("null");
    }
    let mut output = String::new();
    format_dynamic_box(&*value_ptr, &mut output);
    string_new(&output)
}

// ============================================================================
// Formats
// ============================================================================

/// A format as the compiler packs it: the fill in 21 bits, the alignment,
/// the sign and the type in 7 each, the width in 12, and in 10 the precision
/// plus one. Nothing stated is 0.
#[derive(Clone, Copy)]
struct Format(i64);

impl Format {
    fn bits(self, at: u32, count: u32) -> u32 {
        ((self.0 >> at) & ((1 << count) - 1)) as u32
    }

    fn kind(self) -> u8 {
        self.bits(35, 7) as u8
    }

    fn precision(self) -> Option<usize> {
        self.bits(54, 10).checked_sub(1).map(|n| n as usize)
    }

    /// `digits` in its field, after `-` where `negative`. Numbers go to the
    /// right of the field and other text to the left.
    fn number(self, negative: bool, digits: &str) -> StringPtr {
        let sign = match self.bits(28, 7) as u8 {
            _ if negative => "-",
            b'+' => "+",
            b' ' => " ",
            _ => "",
        };
        self.place(sign, digits, b'>')
    }

    fn place(self, sign: &str, text: &str, side: u8) -> StringPtr {
        let fill = char::from_u32(self.bits(0, 21)).unwrap_or(' ');
        let used = sign.len() + text.chars().count();
        let room = (self.bits(42, 12) as usize).saturating_sub(used);
        let side = match self.bits(21, 7) as u8 {
            0 => side,
            stated => stated,
        };
        let (before, inside, after) = match side {
            b'<' => (0, 0, room),
            b'^' => (room / 2, 0, room - room / 2),
            b'=' => (0, room, 0),
            _ => (room, 0, 0),
        };
        let pad = |count: usize| std::iter::repeat(fill).take(count);
        let out: String = pad(before)
            .chain(sign.chars())
            .chain(pad(inside))
            .chain(text.chars())
            .chain(pad(after))
            .collect();
        string_new(&out)
    }

    fn integer(self, negative: bool, size: u64) -> StringPtr {
        let digits = match self.kind() {
            b'x' => format!("{size:x}"),
            b'X' => format!("{size:X}"),
            b'o' => format!("{size:o}"),
            b'b' => format!("{size:b}"),
            _ => size.to_string(),
        };
        self.number(negative, &digits)
    }
}

/// Text of an integer in a packed format.
#[no_mangle]
pub extern "C" fn io_format_int_as(value: i64, format: i64) -> StringPtr {
    Format(format).integer(value < 0, value.unsigned_abs())
}

/// Text of an unsigned integer in a packed format.
#[no_mangle]
pub extern "C" fn io_format_uint_as(value: u64, format: i64) -> StringPtr {
    Format(format).integer(false, value)
}

/// Text of a float in a packed format of type `f`, `e`, `E` or `%`, with six
/// digits after the point unless it says how many.
#[no_mangle]
pub extern "C" fn io_format_float_as(value: f64, format: i64) -> StringPtr {
    let format = Format(format);
    let digits = format.precision().unwrap_or(6);
    let size = value.abs();
    let text = match format.kind() {
        _ if !size.is_finite() => size.to_string(),
        kind @ (b'e' | b'E') => {
            // The exponent has a sign and at least two digits.
            let text = format!("{size:.digits$e}");
            let (number, power) = text.split_once('e').unwrap_or((&text, "0"));
            let (sign, power) = match power.strip_prefix('-') {
                Some(power) => ('-', power),
                None => ('+', power),
            };
            format!("{number}{}{sign}{power:0>2}", kind as char)
        }
        b'%' => format!("{:.digits$}%", size * 100.0),
        _ => format!("{size:.digits$}"),
    };
    format.number(value.is_sign_negative() && !value.is_nan(), &text)
}

/// The text of a number, in a packed format that says only where it goes.
///
/// # Safety
/// `text` must be a valid ZRTL string pointer or null.
#[no_mangle]
pub unsafe extern "C" fn io_format_digits_as(text: StringConstPtr, format: i64) -> StringPtr {
    let text = zrtl::string_as_str(text).unwrap_or("");
    match text.strip_prefix('-') {
        Some(digits) => Format(format).number(true, digits),
        None => Format(format).number(false, text),
    }
}

/// Text in a packed format, cut to its precision.
///
/// # Safety
/// `text` must be a valid ZRTL string pointer or null.
#[no_mangle]
pub unsafe extern "C" fn io_format_text_as(text: StringConstPtr, format: i64) -> StringPtr {
    let text = zrtl::string_as_str(text).unwrap_or("");
    let format = Format(format);
    let end = format
        .precision()
        .and_then(|count| text.char_indices().nth(count))
        .map_or(text.len(), |(at, _)| at);
    format.place("", &text[..end], b'<')
}

// ============================================================================
// Array Print Functions (direct, without DynamicBox wrapper)
// ============================================================================

/// Print a ZRTL array of f32 values
#[no_mangle]
pub unsafe extern "C" fn io_print_array_f32(arr: zrtl::ArrayConstPtr) {
    if arr.is_null() {
        print!("[]");
        return;
    }

    let len = zrtl::array_length(arr) as usize;
    let data: *const f32 = zrtl::array_data(arr);

    print!("[");
    for i in 0..len.min(10) {
        if i > 0 {
            print!(", ");
        }
        print!("{}", *data.add(i));
    }
    if len > 10 {
        print!(", ... ({} more)", len - 10);
    }
    print!("]");
}

/// Print a ZRTL array of i32 values
#[no_mangle]
pub unsafe extern "C" fn io_print_array_i32(arr: zrtl::ArrayConstPtr) {
    if arr.is_null() {
        print!("[]");
        return;
    }

    let len = zrtl::array_length(arr) as usize;
    let data: *const i32 = zrtl::array_data(arr);

    print!("[");
    for i in 0..len.min(10) {
        if i > 0 {
            print!(", ");
        }
        print!("{}", *data.add(i));
    }
    if len > 10 {
        print!(", ... ({} more)", len - 10);
    }
    print!("]");
}

/// Print a ZRTL array of i64 values
#[no_mangle]
pub unsafe extern "C" fn io_print_array_i64(arr: zrtl::ArrayConstPtr) {
    if arr.is_null() {
        print!("[]");
        return;
    }

    let len = zrtl::array_length(arr) as usize;
    let data: *const i64 = zrtl::array_data(arr);

    print!("[");
    for i in 0..len.min(10) {
        if i > 0 {
            print!(", ");
        }
        print!("{}", *data.add(i));
    }
    if len > 10 {
        print!(", ... ({} more)", len - 10);
    }
    print!("]");
}

/// Print a ZRTL array of f64 values
#[no_mangle]
pub unsafe extern "C" fn io_print_array_f64(arr: zrtl::ArrayConstPtr) {
    if arr.is_null() {
        print!("[]");
        return;
    }

    let len = zrtl::array_length(arr) as usize;
    let data: *const f64 = zrtl::array_data(arr);

    print!("[");
    for i in 0..len.min(10) {
        if i > 0 {
            print!(", ");
        }
        print!("{}", *data.add(i));
    }
    if len > 10 {
        print!(", ... ({} more)", len - 10);
    }
    print!("]");
}

/// Print a ZRTL array with newline (f32)
#[no_mangle]
pub unsafe extern "C" fn io_println_array_f32(arr: zrtl::ArrayConstPtr) {
    io_print_array_f32(arr);
    println!();
}

/// Print a ZRTL array with newline (i32)
#[no_mangle]
pub unsafe extern "C" fn io_println_array_i32(arr: zrtl::ArrayConstPtr) {
    io_print_array_i32(arr);
    println!();
}

/// Print a ZRTL array with newline (i64)
#[no_mangle]
pub unsafe extern "C" fn io_println_array_i64(arr: zrtl::ArrayConstPtr) {
    io_print_array_i64(arr);
    println!();
}

/// Print a ZRTL array with newline (f64)
#[no_mangle]
pub unsafe extern "C" fn io_println_array_f64(arr: zrtl::ArrayConstPtr) {
    io_print_array_f64(arr);
    println!();
}

// ============================================================================
// String Concatenation
// ============================================================================

/// Convert a string pointer to a DynamicBox (borrows the string, caller manages lifetime)
///
/// # Safety
/// - `s` must be a valid ZRTL string pointer or null
/// - The string must remain valid for the lifetime of the returned DynamicBox
/// - The caller must free the returned DynamicBox with `DynamicBox::free_raw`
#[no_mangle]
pub unsafe extern "C" fn io_string_to_dynamic(s: StringConstPtr) -> *mut zrtl::DynamicBox {
    use zrtl::{DynamicBox, TypeTag};

    if s.is_null() {
        return DynamicBox::null().into_raw();
    }

    // A cached string that is its own box needs no other.
    if zrtl::string::string_flags(s) & (zrtl::string::BOXED_PREFIX | zrtl::string::CACHED)
        == zrtl::string::BOXED_PREFIX | zrtl::string::CACHED
    {
        return (s as *mut u8).sub(zrtl::string::BOXED_PREFIX_SIZE) as *mut zrtl::DynamicBox;
    }
    // A host whose collector reclaims strings has the box hold the string
    // itself; any other box owns a copy it can free via its dropper.
    if zrtl::string::share_on_box() && zrtl::string::string_share(s as StringPtr) {
        return DynamicBox {
            tag: TypeTag::STRING,
            size: std::mem::size_of::<*const u8>() as u32,
            data: s as *mut u8,
            dropper: Some(drop_zrtl_string),
            display_fn: None,
        }
        .into_raw();
    }
    let copy = zrtl::string_copy(s);

    DynamicBox {
        tag: TypeTag::STRING,
        size: std::mem::size_of::<*const u8>() as u32,
        data: copy as *mut u8,
        dropper: Some(drop_zrtl_string),
        display_fn: None,
    }
    .into_raw()
}

/// Box a string the box then owns: no copy, released with the box.
///
/// # Safety
/// `s` must be null or a string the caller gives up, allocated the way
/// this plugin allocates strings.
#[no_mangle]
pub unsafe extern "C" fn io_string_adopt_dynamic(s: StringPtr) -> *mut zrtl::DynamicBox {
    use zrtl::{DynamicBox, TypeTag};

    if s.is_null() {
        return DynamicBox::null().into_raw();
    }
    DynamicBox {
        tag: TypeTag::STRING,
        size: std::mem::size_of::<*const u8>() as u32,
        data: s as *mut u8,
        dropper: Some(drop_zrtl_string),
        display_fn: None,
    }
    .into_raw()
}

/// Concatenate two strings into a box: the box and the joined string
/// share one allocation, which the box's release frees.
///
/// # Safety
/// The pointers must be null or valid strings.
#[no_mangle]
pub unsafe extern "C" fn io_string_concat_boxed(
    a: StringConstPtr,
    b: StringConstPtr,
) -> *mut zrtl::DynamicBox {
    let boxed = zrtl::string::string_concat_boxed(a, b);
    if !boxed.is_null() {
        return boxed;
    }
    io_string_adopt_dynamic(zrtl::string::string_concat(a, b))
}

/// Concatenate a string and the decimal text of an integer into a box,
/// as `io_string_concat_boxed` does for two strings.
///
/// # Safety
/// `a` must be null or a valid string.
#[no_mangle]
pub unsafe extern "C" fn io_string_concat_int_boxed(
    a: StringConstPtr,
    n: i64,
) -> *mut zrtl::DynamicBox {
    let boxed = zrtl::string::string_concat_int_boxed(a, n);
    if !boxed.is_null() {
        return boxed;
    }
    let digits = zrtl::string::string_from_bytes(n.to_string().as_bytes());
    let joined = zrtl::string::string_concat(a, digits);
    zrtl::string::string_free(digits);
    io_string_adopt_dynamic(joined)
}

/// Concatenate two ZRTL strings
///
/// Returns a new ZRTL string, caller must free with `string_free`.
#[no_mangle]
pub unsafe extern "C" fn io_string_concat(a: StringConstPtr, b: StringConstPtr) -> StringPtr {
    zrtl::string::string_concat(a, b)
}

/// Concatenate two values (DynamicBox) and return a DynamicBox containing the resulting string
/// Used by f-string desugaring so the result works with println_dynamic
#[no_mangle]
pub unsafe extern "C" fn io_concat_dynamic(
    a: *const zrtl::DynamicBox,
    b: *const zrtl::DynamicBox,
) -> *mut zrtl::DynamicBox {
    use zrtl::{DynamicBox, TypeCategory, TypeTag};

    let mut result = String::new();

    // Format first argument
    if !a.is_null() {
        let box_a = &*a;
        // Check if it's a string type - if so, extract directly
        if box_a.tag.category() == TypeCategory::String {
            let ptr = box_a.data as StringConstPtr;
            if let Some(s) = zrtl::string_as_str(ptr) {
                result.push_str(s);
            }
        } else {
            // Use format_dynamic_box for other types
            format_dynamic_box(box_a, &mut result);
        }
    }

    // Format second argument
    if !b.is_null() {
        let box_b = &*b;
        if box_b.tag.category() == TypeCategory::String {
            let ptr = box_b.data as StringConstPtr;
            if let Some(s) = zrtl::string_as_str(ptr) {
                result.push_str(s);
            }
        } else {
            format_dynamic_box(box_b, &mut result);
        }
    }

    // Create a new ZRTL string and wrap in DynamicBox
    let str_ptr = string_new(&result);

    DynamicBox {
        tag: TypeTag::STRING,
        size: std::mem::size_of::<*const u8>() as u32,
        data: str_ptr as *mut u8,
        dropper: Some(drop_zrtl_string),
        display_fn: None,
    }
    .into_raw()
}

// ============================================================================
// Plugin Export
// ============================================================================

zrtl_plugin! {
    name: "zrtl_io",
    symbols: [
        // String output (ZRTL string format) - takes StringConstPtr (i64 pointer)
        ("$IO$print", io_print, (i64) -> void),
        ("$IO$println", io_println, (i64) -> void),
        ("$IO$eprint", io_eprint, (i64) -> void),
        ("$IO$eprintln", io_eprintln, (i64) -> void),

        // Primitive output
        ("$IO$print_i64", io_print_i64),
        ("$IO$println_i64", io_println_i64),
        ("$IO$print_u64", io_print_u64),
        ("$IO$println_u64", io_println_u64),
        ("$IO$print_f64", io_print_f64),
        ("$IO$println_f64", io_println_f64),
        ("$IO$print_bool", io_print_bool),
        ("$IO$println_bool", io_println_bool),
        ("$IO$print_char", io_print_char),
        ("$IO$println_char", io_println_char),

        // Flush
        ("$IO$flush", io_flush),
        ("$IO$flush_stderr", io_flush_stderr),

        // Input (returns ZRTL strings)
        ("$IO$read_line", io_read_line, () -> string),
        ("$IO$input", io_input, (i64) -> string),

        // Formatting (returns ZRTL strings)
        ("$IO$format_i64", io_format_i64),
        ("$IO$format_u64", io_format_u64, (u64) -> opaque),
        ("$IO$format_f64", io_format_f64),
        ("$IO$format_f64_precision", io_format_f64_precision),
        ("$IO$format_bool", io_format_bool),
        ("$IO$format_hex", io_format_hex),
        ("$IO$format_hex_upper", io_format_hex_upper),
        ("$IO$format_binary", io_format_binary),
        ("$IO$format_octal", io_format_octal),
        ("$IO$format_char", io_format_char),

        // Formatting by a packed format
        ("$IO$format_int_as", io_format_int_as, (i64, i64) -> opaque),
        ("$IO$format_uint_as", io_format_uint_as, (u64, i64) -> opaque),
        ("$IO$format_float_as", io_format_float_as, (f64, i64) -> opaque),
        ("$IO$format_digits_as", io_format_digits_as, (i64, i64) -> opaque),
        ("$IO$format_text_as", io_format_text_as, (i64, i64) -> opaque),

        // Memory management
        ("$IO$string_free", io_string_free),
        ("$IO$string_copy", io_string_copy, (i64) -> i64),

        // Dynamic (DynamicBox) printing - handles ALL ZRTL types
        // These functions expect DynamicBox, so compiler will auto-box arguments
        ("$IO$print_dynamic", io_print_dynamic, dynamic(1) -> void),
        ("$IO$println_dynamic", io_println_dynamic, dynamic(1) -> void),
        ("$IO$eprint_dynamic", io_eprint_dynamic, dynamic(1) -> void),
        ("$IO$eprintln_dynamic", io_eprintln_dynamic, dynamic(1) -> void),
        ("$IO$format_dynamic", io_format_dynamic, dynamic(1) -> dynamic),

        // Array printing (direct, type-specific)
        ("$IO$print_array_f32", io_print_array_f32),
        ("$IO$println_array_f32", io_println_array_f32),
        ("$IO$print_array_i32", io_print_array_i32),
        ("$IO$println_array_i32", io_println_array_i32),
        ("$IO$print_array_i64", io_print_array_i64),
        ("$IO$println_array_i64", io_println_array_i64),
        ("$IO$print_array_f64", io_print_array_f64),
        ("$IO$println_array_f64", io_println_array_f64),

        // String operations
        ("$IO$string_concat", io_string_concat, (i64, i64) -> opaque),
        ("$IO$string_adopt_dynamic", io_string_adopt_dynamic, (i64) -> i64),
        ("$IO$string_to_dynamic", io_string_to_dynamic, (i64) -> i64),
        ("$IO$string_concat_boxed", io_string_concat_boxed, (i64, i64) -> i64),
        ("$IO$string_concat_int_boxed", io_string_concat_int_boxed, (i64, i64) -> i64),
        ("$IO$concat_dynamic", io_concat_dynamic, dynamic(2) -> dynamic),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use zrtl::{string_as_str, TypeCategory, TypeFlags, TypeTag};

    #[test]
    fn test_format_i64() {
        let result = io_format_i64(42);
        assert!(!result.is_null());
        unsafe {
            assert_eq!(string_as_str(result), Some("42"));
            string_free(result);
        }
    }

    #[test]
    fn test_format_f64() {
        let result = io_format_f64(12.34);
        assert!(!result.is_null());
        unsafe {
            let s = string_as_str(result);
            assert!(s.is_some());
            assert!(s.unwrap().starts_with("12.34"));
            string_free(result);
        }
    }

    #[test]
    fn test_format_f64_precision() {
        let result = io_format_f64_precision(12.34567, 2);
        assert!(!result.is_null());
        unsafe {
            assert_eq!(string_as_str(result), Some("12.35"));
            string_free(result);
        }
    }

    #[test]
    fn test_format_hex() {
        let result = io_format_hex(255);
        assert!(!result.is_null());
        unsafe {
            assert_eq!(string_as_str(result), Some("ff"));
            string_free(result);
        }
    }

    #[test]
    fn test_format_binary() {
        let result = io_format_binary(5);
        assert!(!result.is_null());
        unsafe {
            assert_eq!(string_as_str(result), Some("101"));
            string_free(result);
        }
    }

    #[test]
    fn test_format_bool() {
        let result_true = io_format_bool(true);
        let result_false = io_format_bool(false);
        assert!(!result_true.is_null());
        assert!(!result_false.is_null());
        unsafe {
            assert_eq!(string_as_str(result_true), Some("true"));
            assert_eq!(string_as_str(result_false), Some("false"));
            string_free(result_true);
            string_free(result_false);
        }
    }

    #[test]
    fn test_print_zrtl_string() {
        let s = string_new("Hello, ZRTL!");
        assert!(!s.is_null());
        // Just verify it doesn't crash
        unsafe {
            io_print(s);
            io_println(s);
            string_free(s);
        }
    }

    #[test]
    fn test_format_dynamic_opaque_includes_type_id_without_dereference() {
        // Deliberately use an invalid raw pointer value to verify formatting
        // does not dereference opaque/custom payload bytes.
        let boxed = zrtl::DynamicBox {
            tag: TypeTag::new(TypeCategory::Opaque, 0x1234, TypeFlags::NONE),
            size: 8,
            data: std::ptr::dangling_mut::<u8>(),
            dropper: None,
            display_fn: None,
        };

        let formatted = unsafe { io_format_dynamic(&boxed as *const zrtl::DynamicBox) };
        assert!(!formatted.is_null());
        unsafe {
            let rendered = string_as_str(formatted).unwrap_or_default();
            assert!(
                rendered.contains("type_id=4660"),
                "expected opaque type_id in output, got: {}",
                rendered
            );
            string_free(formatted);
        }
    }

    #[test]
    fn test_concat_boxed_shares_one_block() {
        use zrtl::string::{
            string_as_str, string_flags, string_free, string_new, BOXED_PREFIX, BOXED_PREFIX_SIZE,
        };
        unsafe {
            let (a, b) = (string_new("alpha"), string_new("42"));
            let boxed = io_string_concat_boxed(a, b);
            assert_eq!((*boxed).tag.0, zrtl::TypeTag::STRING.0);
            let joined = (*boxed).data as StringConstPtr;
            assert_eq!(string_as_str(joined), Some("alpha42"));
            assert_eq!(joined as usize, boxed as usize + BOXED_PREFIX_SIZE);
            assert!(string_flags(joined) & BOXED_PREFIX != 0);
            assert!((*boxed).dropper.is_none());
            // Releasing the string releases the block it shares with the box.
            string_free(joined as zrtl::StringPtr);

            // Too short to be a block of its own: boxed apart, an adopted string.
            let tiny = io_string_concat_boxed(string_new("a"), string_new("b"));
            assert_eq!(string_as_str((*tiny).data as StringConstPtr), Some("ab"));
            // A binary piece is joined the ordinary way.
            let binary = io_string_concat_boxed(
                zrtl::string::bytes_new(&[0xFF, 0xFE, 0x01]),
                string_new("x"),
            );
            assert_eq!(
                zrtl::string::string_as_bytes((*binary).data as StringConstPtr),
                &[0xFF, 0xFE, 0x01, b'x']
            );
        }
    }

    #[test]
    fn test_string_to_dynamic_copies_string() {
        // Verify io_string_to_dynamic creates an owned copy
        let original = string_new("hello");
        unsafe {
            let boxed_ptr = io_string_to_dynamic(original);
            assert!(!boxed_ptr.is_null());

            let boxed = &*boxed_ptr;
            assert_eq!(boxed.tag.category(), TypeCategory::String);
            assert!(boxed.dropper.is_some(), "DynamicBox should have a dropper");

            // The data pointer should be different from the original (it's a copy)
            assert_ne!(boxed.data as *const u8, original as *const u8 as *const u8);

            // Verify the copied string content
            let str_ptr = boxed.data as StringConstPtr;
            assert_eq!(string_as_str(str_ptr), Some("hello"));

            // Clean up: free the DynamicBox's string via dropper, the Box, and the original
            if let Some(dropper) = boxed.dropper {
                dropper(boxed.data);
            }
            zrtl::DynamicBox::free_raw(boxed_ptr);
            string_free(original);
        }
    }

    #[test]
    fn test_string_to_dynamic_null_input() {
        unsafe {
            let boxed_ptr = io_string_to_dynamic(std::ptr::null());
            assert!(!boxed_ptr.is_null());
            let boxed = &*boxed_ptr;
            assert!(
                boxed.data.is_null(),
                "null input should produce null DynamicBox"
            );
            zrtl::DynamicBox::free_raw(boxed_ptr);
        }
    }

    #[test]
    fn test_concat_dynamic_has_dropper() {
        // Verify io_concat_dynamic creates DynamicBox with string dropper
        let s1 = string_new("hello ");
        let s2 = string_new("world");

        unsafe {
            let box1 = io_string_to_dynamic(s1);
            let box2 = io_string_to_dynamic(s2);

            let result = io_concat_dynamic(box1, box2);
            assert!(!result.is_null());

            let result_box = &*result;
            assert_eq!(result_box.tag.category(), TypeCategory::String);
            assert!(
                result_box.dropper.is_some(),
                "concat result should have a string dropper"
            );

            // Verify content
            let str_ptr = result_box.data as StringConstPtr;
            assert_eq!(string_as_str(str_ptr), Some("hello world"));

            // Clean up (call dropper for the string, then free the Box)
            if let Some(dropper) = result_box.dropper {
                dropper(result_box.data);
            }
            zrtl::DynamicBox::free_raw(result);

            // Clean up inputs
            let b1 = &*box1;
            if let Some(dropper) = b1.dropper {
                dropper(b1.data);
            }
            zrtl::DynamicBox::free_raw(box1);
            let b2 = &*box2;
            if let Some(dropper) = b2.dropper {
                dropper(b2.data);
            }
            zrtl::DynamicBox::free_raw(box2);

            string_free(s1);
            string_free(s2);
        }
    }

    #[test]
    fn test_format_dynamic_null_safety() {
        unsafe {
            // Null pointer should return "null"
            let formatted = io_format_dynamic(std::ptr::null());
            assert!(!formatted.is_null());
            assert_eq!(string_as_str(formatted), Some("null"));
            string_free(formatted);
        }
    }

    #[test]
    fn test_format_dynamic_null_data_box() {
        // DynamicBox with null data field
        let boxed = zrtl::DynamicBox::null();
        unsafe {
            let formatted = io_format_dynamic(&boxed as *const zrtl::DynamicBox);
            assert!(!formatted.is_null());
            assert_eq!(string_as_str(formatted), Some("null"));
            string_free(formatted);
        }
    }

    #[test]
    fn test_format_dynamic_int_types() {
        // Test various integer sizes
        let val: i32 = -42;
        let boxed = zrtl::DynamicBox {
            tag: TypeTag::new(TypeCategory::Int, 0, TypeFlags::NONE),
            size: 4,
            data: &val as *const i32 as *mut u8,
            dropper: None,
            display_fn: None,
        };
        unsafe {
            let formatted = io_format_dynamic(&boxed as *const zrtl::DynamicBox);
            assert_eq!(string_as_str(formatted), Some("-42"));
            string_free(formatted);
        }

        let val64: i64 = 9999999;
        let boxed64 = zrtl::DynamicBox {
            tag: TypeTag::new(TypeCategory::Int, 0, TypeFlags::NONE),
            size: 8,
            data: &val64 as *const i64 as *mut u8,
            dropper: None,
            display_fn: None,
        };
        unsafe {
            let formatted = io_format_dynamic(&boxed64 as *const zrtl::DynamicBox);
            assert_eq!(string_as_str(formatted), Some("9999999"));
            string_free(formatted);
        }
    }

    #[test]
    fn test_format_dynamic_float_types() {
        let val: f64 = 3.14;
        let boxed = zrtl::DynamicBox {
            tag: TypeTag::new(TypeCategory::Float, 0, TypeFlags::NONE),
            size: 8,
            data: &val as *const f64 as *mut u8,
            dropper: None,
            display_fn: None,
        };
        unsafe {
            let formatted = io_format_dynamic(&boxed as *const zrtl::DynamicBox);
            let s = string_as_str(formatted).unwrap_or_default();
            assert!(s.starts_with("3.14"), "expected 3.14..., got: {}", s);
            string_free(formatted);
        }
    }

    #[test]
    fn test_format_dynamic_bool() {
        let val: u8 = 1;
        let boxed = zrtl::DynamicBox {
            tag: TypeTag::new(TypeCategory::Bool, 0, TypeFlags::NONE),
            size: 1,
            data: &val as *const u8 as *mut u8,
            dropper: None,
            display_fn: None,
        };
        unsafe {
            let formatted = io_format_dynamic(&boxed as *const zrtl::DynamicBox);
            assert_eq!(string_as_str(formatted), Some("true"));
            string_free(formatted);
        }
    }

    #[test]
    fn test_format_dynamic_string() {
        let s = string_new("test string");
        let boxed = zrtl::DynamicBox {
            tag: TypeTag::STRING,
            size: std::mem::size_of::<*const u8>() as u32,
            data: s as *mut u8,
            dropper: None,
            display_fn: None,
        };
        unsafe {
            let formatted = io_format_dynamic(&boxed as *const zrtl::DynamicBox);
            assert_eq!(string_as_str(formatted), Some("test string"));
            string_free(formatted);
            string_free(s);
        }
    }
}
