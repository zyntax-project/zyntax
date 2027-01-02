//! LLVM AOT backend compilation
//!
//! Compiles HIR modules to native executables using LLVM's optimizing compiler.
//! This backend produces highly optimized machine code suitable for production use.

use colored::Colorize;
use log::{debug, error, info};
use std::path::{Path, PathBuf};
use zyntax_compiler::hir::HirModule;

/// Standard library search paths for different platforms
#[cfg(all(feature = "llvm-backend", target_os = "macos"))]
const LIBRARY_SEARCH_PATHS: &[&str] = &[
    "/usr/local/lib",
    "/opt/homebrew/lib",
    "/usr/lib",
    "/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk/usr/lib",
];

#[cfg(all(feature = "llvm-backend", target_os = "linux"))]
const LIBRARY_SEARCH_PATHS: &[&str] = &[
    "/usr/local/lib",
    "/usr/lib",
    "/usr/lib/x86_64-linux-gnu",
    "/usr/lib/aarch64-linux-gnu",
    "/lib/x86_64-linux-gnu",
    "/lib/aarch64-linux-gnu",
];

#[cfg(all(feature = "llvm-backend", target_os = "windows"))]
const LIBRARY_SEARCH_PATHS: &[&str] = &["C:\\Windows\\System32", "C:\\Program Files\\Common Files"];

#[cfg(all(
    feature = "llvm-backend",
    not(any(target_os = "macos", target_os = "linux", target_os = "windows"))
))]
const LIBRARY_SEARCH_PATHS: &[&str] = &["/usr/local/lib", "/usr/lib"];

/// The runtime's string comparisons, characters and slices, and what it says
/// of a position that is not there, which lowering calls by name. An
/// executable links no runtime, so it carries them. A string's byte length
/// is at its start, its count of characters after that and its flags at 12.
/// Its bytes follow a header of `zrtl::string::STRING_HEADER_SIZE`, and the
/// index of its characters follows those in one that has it. A null one
/// sorts first and has no characters. What cannot be answered ends the program with a message.
#[cfg(feature = "llvm-backend")]
const STRING_INTRINSICS_IR: &str = r#"
@zrtl.index_signed = private unnamed_addr constant [75 x i8] c"runtime error: string index %lld is out of range: the string has %u %s\0A\00\00\00\00"
@zrtl.index_unsigned = private unnamed_addr constant [75 x i8] c"runtime error: string index %llu is out of range: the string has %u %s\0A\00\00\00\00"
@zrtl.one_character = private unnamed_addr constant [10 x i8] c"character\00"
@zrtl.characters = private unnamed_addr constant [11 x i8] c"characters\00"
@zrtl.number_signed = private unnamed_addr constant [56 x i8] c"runtime error: %lld is not the number of a character\0A\00\00\00"
@zrtl.number_unsigned = private unnamed_addr constant [56 x i8] c"runtime error: %llu is not the number of a character\0A\00\00\00"
@zrtl.list_index_signed = private unnamed_addr constant [70 x i8] c"runtime error: list index %lld is out of range: the list has %lld %s\0A\00"
@zrtl.step_signed = private unnamed_addr constant [57 x i8] c"runtime error: slice step %lld is not a positive number\0A\00"
@zrtl.slice_signed_signed = private unnamed_addr constant [59 x i8] c"runtime error: %s slice %lld%s%lld %s: the %s has %lld %s\0A\00"
@zrtl.slice_signed_unsigned = private unnamed_addr constant [59 x i8] c"runtime error: %s slice %lld%s%llu %s: the %s has %lld %s\0A\00"
@zrtl.list_index_unsigned = private unnamed_addr constant [70 x i8] c"runtime error: list index %llu is out of range: the list has %lld %s\0A\00"
@zrtl.step_unsigned = private unnamed_addr constant [57 x i8] c"runtime error: slice step %llu is not a positive number\0A\00"
@zrtl.slice_unsigned_signed = private unnamed_addr constant [59 x i8] c"runtime error: %s slice %llu%s%lld %s: the %s has %lld %s\0A\00"
@zrtl.slice_unsigned_unsigned = private unnamed_addr constant [59 x i8] c"runtime error: %s slice %llu%s%llu %s: the %s has %lld %s\0A\00"
@zrtl.one_element = private unnamed_addr constant [8 x i8] c"element\00"
@zrtl.elements = private unnamed_addr constant [9 x i8] c"elements\00"
@zrtl.list = private unnamed_addr constant [5 x i8] c"list\00"
@zrtl.string = private unnamed_addr constant [7 x i8] c"string\00"
@zrtl.dots = private unnamed_addr constant [3 x i8] c"..\00"
@zrtl.dots_last = private unnamed_addr constant [4 x i8] c"..=\00"
@zrtl.outside = private unnamed_addr constant [16 x i8] c"is out of range\00"
@zrtl.backwards = private unnamed_addr constant [22 x i8] c"ends before it starts\00"

declare ptr @malloc(i64)
declare i32 @memcmp(ptr, ptr, i64)
declare i32 @fflush(ptr)
declare i32 @dprintf(i32, ptr, ...)
declare void @exit(i32) noreturn

define linkonce_odr i64 @zrtl_string_char_count(ptr %s) nounwind {
entry:
  %none = icmp eq ptr %s, null
  br i1 %none, label %empty, label %counted
empty:
  ret i64 0
counted:
  %count_at = getelementptr i8, ptr %s, i64 4
  %count = load i32, ptr %count_at, align 4
  %wide = zext i32 %count to i64
  ret i64 %wide
}

define linkonce_odr i32 @zrtl_string_char(ptr %s, i64 %index, i32 %signed) nounwind {
entry:
  %count = call i64 @zrtl_string_char_count(ptr %s)
  %inside = icmp ult i64 %index, %count
  br i1 %inside, label %found, label %outside
outside:
  %is_signed = icmp ne i32 %signed, 0
  %format = select i1 %is_signed, ptr @zrtl.index_signed, ptr @zrtl.index_unsigned
  %single = icmp eq i64 %count, 1
  %noun = select i1 %single, ptr @zrtl.one_character, ptr @zrtl.characters
  %shown = trunc i64 %count to i32
  %flushed = call i32 @fflush(ptr null)
  %said = call i32 (i32, ptr, ...) @dprintf(i32 2, ptr %format, i64 %index, i32 %shown, ptr %noun)
  call void @exit(i32 1)
  unreachable
found:
  %len32 = load i32, ptr %s, align 4
  %len = zext i32 %len32 to i64
  %bytes = getelementptr i8, ptr %s, i64 16
  %single_bytes = icmp eq i64 %len, %count
  br i1 %single_bytes, label %direct, label %wide
direct:
  %one_at = getelementptr i8, ptr %bytes, i64 %index
  %one8 = load i8, ptr %one_at, align 1
  %one = zext i8 %one8 to i32
  %ascii = icmp ult i32 %one, 128
  %direct_char = select i1 %ascii, i32 %one, i32 65533
  ret i32 %direct_char
wide:
  %flags_at = getelementptr i8, ptr %s, i64 12
  %flags = load i32, ptr %flags_at, align 4
  %index_flag = and i32 %flags, 8
  %indexed = icmp ne i32 %index_flag, 0
  br i1 %indexed, label %record, label %walk
record:
  %padded = add i64 %len, 3
  %records_at = and i64 %padded, -4
  %records = getelementptr i8, ptr %bytes, i64 %records_at
  %block = lshr i64 %index, 6
  %block_at = mul i64 %block, 12
  %rec = getelementptr i8, ptr %records, i64 %block_at
  %start32 = load i32, ptr %rec, align 1
  %start = zext i32 %start32 to i64
  %eighth = lshr i64 %index, 3
  %sub = and i64 %eighth, 7
  %rest = and i64 %index, 7
  %first_sub = icmp eq i64 %sub, 0
  br i1 %first_sub, label %walk, label %within
within:
  %sub_at = add i64 %sub, 3
  %sub_ptr = getelementptr i8, ptr %rec, i64 %sub_at
  %sub8 = load i8, ptr %sub_ptr, align 1
  %sub_off = zext i8 %sub8 to i64
  %within_off = add i64 %start, %sub_off
  br label %walk
walk:
  %off = phi i64 [ 0, %wide ], [ %start, %record ], [ %within_off, %within ], [ %next_off, %step ]
  %left = phi i64 [ %index, %wide ], [ %rest, %record ], [ %rest, %within ], [ %next_left, %step ]
  %lead_at = getelementptr i8, ptr %bytes, i64 %off
  %lead8 = load i8, ptr %lead_at, align 1
  %lead = zext i8 %lead8 to i32
  %two = icmp uge i32 %lead, 192
  %three = icmp uge i32 %lead, 224
  %four = icmp uge i32 %lead, 240
  %two32 = zext i1 %two to i32
  %three32 = zext i1 %three to i32
  %four32 = zext i1 %four to i32
  %more_a = add i32 %two32, %three32
  %more = add i32 %more_a, %four32
  %here = icmp eq i64 %left, 0
  br i1 %here, label %decode, label %step
step:
  %more64 = zext i32 %more to i64
  %past = add i64 %off, %more64
  %next_off = add i64 %past, 1
  %next_left = sub i64 %left, 1
  br label %walk
decode:
  %alone = icmp eq i32 %more, 0
  br i1 %alone, label %narrow, label %joined
narrow:
  ret i32 %lead
joined:
  %low_mask = lshr i32 63, %more
  %low = and i32 %lead, %low_mask
  br label %join
join:
  %value = phi i32 [ %low, %joined ], [ %next_value, %join ]
  %at = phi i64 [ %off, %joined ], [ %next_at, %join ]
  %remain = phi i32 [ %more, %joined ], [ %next_remain, %join ]
  %next_at = add i64 %at, 1
  %part_at = getelementptr i8, ptr %bytes, i64 %next_at
  %part8 = load i8, ptr %part_at, align 1
  %part = zext i8 %part8 to i32
  %six = and i32 %part, 63
  %shifted = shl i32 %value, 6
  %next_value = or i32 %shifted, %six
  %next_remain = sub i32 %remain, 1
  %joined_all = icmp eq i32 %next_remain, 0
  br i1 %joined_all, label %done, label %join
done:
  ret i32 %next_value
}

define linkonce_odr i32 @zrtl_char_from_int(i64 %number, i32 %signed) nounwind {
entry:
  %small = icmp ult i64 %number, 1114112
  %group = lshr i64 %number, 11
  %whole = icmp ne i64 %group, 27
  %valid = and i1 %small, %whole
  br i1 %valid, label %given, label %refused
given:
  %char = trunc i64 %number to i32
  ret i32 %char
refused:
  %is_signed = icmp ne i32 %signed, 0
  %format = select i1 %is_signed, ptr @zrtl.number_signed, ptr @zrtl.number_unsigned
  %flushed = call i32 @fflush(ptr null)
  %said = call i32 (i32, ptr, ...) @dprintf(i32 2, ptr %format, i64 %number)
  call void @exit(i32 1)
  unreachable
}

define linkonce_odr i64 @zrtl.char_width(ptr %at, i1 %single) nounwind {
entry:
  br i1 %single, label %one, label %wide
one:
  ret i64 1
wide:
  %lead = load i8, ptr %at, align 1
  %two = icmp uge i8 %lead, 192
  %three = icmp uge i8 %lead, 224
  %four = icmp uge i8 %lead, 240
  %two64 = zext i1 %two to i64
  %three64 = zext i1 %three to i64
  %four64 = zext i1 %four to i64
  %a = add i64 %two64, %three64
  %b = add i64 %a, %four64
  %width = add i64 %b, 1
  ret i64 %width
}

define linkonce_odr ptr @zrtl_string_slice(ptr %s, i64 %start, i64 %end, i64 %step) nounwind {
entry:
  %none = icmp eq ptr %s, null
  br i1 %none, label %measured, label %find
find:
  %len32 = load i32, ptr %s, align 4
  %len = zext i32 %len32 to i64
  %count = call i64 @zrtl_string_char_count(ptr %s)
  %single = icmp eq i64 %len, %count
  %flags_at = getelementptr i8, ptr %s, i64 12
  %flags = load i32, ptr %flags_at, align 4
  %bytes = getelementptr i8, ptr %s, i64 16
  br label %seek
seek:
  ; The first character is found from the index when there is one.
  %index_flag = and i32 %flags, 8
  %indexed = icmp ne i32 %index_flag, 0
  %within = icmp slt i64 %start, %end
  %jump = and i1 %indexed, %within
  br i1 %jump, label %record, label %walk
record:
  %padded = add i64 %len, 3
  %records_at = and i64 %padded, -4
  %records = getelementptr i8, ptr %bytes, i64 %records_at
  %block = lshr i64 %start, 6
  %block_at = mul i64 %block, 12
  %rec = getelementptr i8, ptr %records, i64 %block_at
  %rec_off32 = load i32, ptr %rec, align 1
  %rec_off = zext i32 %rec_off32 to i64
  %from_record = getelementptr i8, ptr %bytes, i64 %rec_off
  %rec_first = and i64 %start, -64
  br label %walk
walk:
  %at = phi ptr [ %bytes, %seek ], [ %from_record, %record ], [ %at_next, %walk_on ]
  %i = phi i64 [ 0, %seek ], [ %rec_first, %record ], [ %i_next, %walk_on ]
  %there = icmp uge i64 %i, %start
  br i1 %there, label %measured, label %walk_on
walk_on:
  %walk_width = call i64 @zrtl.char_width(ptr %at, i1 %single)
  %at_next = getelementptr i8, ptr %at, i64 %walk_width
  %i_next = add i64 %i, 1
  br label %walk

measured:
  %first = phi ptr [ null, %entry ], [ %at, %walk ]
  %narrow = phi i1 [ true, %entry ], [ %single, %walk ]
  %kind = phi i32 [ 1, %entry ], [ %flags, %walk ]
  ; The bytes and the characters taken.
  br label %measure
measure:
  %m_at = phi ptr [ %first, %measured ], [ %m_at_next, %measure_on ]
  %m_i = phi i64 [ %start, %measured ], [ %m_i_next, %measure_on ]
  %m_wait = phi i64 [ 0, %measured ], [ %m_wait_next, %measure_on ]
  %size = phi i64 [ 0, %measured ], [ %size_next, %measure_on ]
  %taken = phi i64 [ 0, %measured ], [ %taken_next, %measure_on ]
  %m_more = icmp slt i64 %m_i, %end
  br i1 %m_more, label %measure_on, label %make
measure_on:
  %m_width = call i64 @zrtl.char_width(ptr %m_at, i1 %narrow)
  %m_take = icmp eq i64 %m_wait, 0
  %m_bytes = select i1 %m_take, i64 %m_width, i64 0
  %m_one = zext i1 %m_take to i64
  %size_next = add i64 %size, %m_bytes
  %taken_next = add i64 %taken, %m_one
  %m_left = select i1 %m_take, i64 %step, i64 %m_wait
  %m_wait_next = sub i64 %m_left, 1
  %m_at_next = getelementptr i8, ptr %m_at, i64 %m_width
  %m_i_next = add i64 %m_i, 1
  br label %measure

make:
  %wide = icmp ult i64 %taken, %size
  %long = icmp uge i64 %size, 64
  %has_index = and i1 %wide, %long
  %data_end = add i64 %size, 16
  %data_padded = add i64 %data_end, 3
  %index_at = and i64 %data_padded, -4
  %blocks_up = add i64 %taken, 63
  %blocks = lshr i64 %blocks_up, 6
  %index_size = mul i64 %blocks, 12
  %with_index = add i64 %index_at, %index_size
  %total = select i1 %has_index, i64 %with_index, i64 %data_end
  %new = call ptr @malloc(i64 %total)
  %size32 = trunc i64 %size to i32
  %taken32 = trunc i64 %taken to i32
  store i32 %size32, ptr %new, align 4
  %new_count = getelementptr i8, ptr %new, i64 4
  store i32 %taken32, ptr %new_count, align 4
  %new_aux = getelementptr i8, ptr %new, i64 8
  store i32 0, ptr %new_aux, align 4
  %text = and i32 %kind, 1
  %index_bit = select i1 %has_index, i32 8, i32 0
  %new_bits = or i32 %text, %index_bit
  %new_flags = or i32 %new_bits, -2147483648
  %new_flags_at = getelementptr i8, ptr %new, i64 12
  store i32 %new_flags, ptr %new_flags_at, align 4
  %data = getelementptr i8, ptr %new, i64 16
  %index = getelementptr i8, ptr %new, i64 %index_at
  br label %copy

copy:
  %c_at = phi ptr [ %first, %make ], [ %c_at_next, %copy_next ]
  %c_i = phi i64 [ %start, %make ], [ %c_i_next, %copy_next ]
  %c_wait = phi i64 [ 0, %make ], [ %c_wait_next, %copy_next ]
  %off = phi i64 [ 0, %make ], [ %off_next, %copy_next ]
  %k = phi i64 [ 0, %make ], [ %k_next, %copy_next ]
  %c_more = icmp slt i64 %c_i, %end
  br i1 %c_more, label %copy_on, label %made
copy_on:
  %c_width = call i64 @zrtl.char_width(ptr %c_at, i1 %narrow)
  %c_take = icmp eq i64 %c_wait, 0
  br i1 %c_take, label %take, label %copy_next
take:
  br i1 %has_index, label %note, label %move
note:
  ; Each block of 64 characters has its offset, and then those of every
  ; eighth character in it from there.
  %k_block = lshr i64 %k, 6
  %k_rec_at = mul i64 %k_block, 12
  %k_rec = getelementptr i8, ptr %index, i64 %k_rec_at
  %k_in = and i64 %k, 63
  %k_first = icmp eq i64 %k_in, 0
  br i1 %k_first, label %note_block, label %note_within
note_block:
  %off32 = trunc i64 %off to i32
  store i32 %off32, ptr %k_rec, align 1
  %subs = getelementptr i8, ptr %k_rec, i64 4
  store i64 0, ptr %subs, align 1
  br label %move
note_within:
  %k_low = and i64 %k, 7
  %k_eighth = icmp eq i64 %k_low, 0
  br i1 %k_eighth, label %note_sub, label %move
note_sub:
  %block_off32 = load i32, ptr %k_rec, align 1
  %block_off = zext i32 %block_off32 to i64
  %sub_off = sub i64 %off, %block_off
  %sub8 = trunc i64 %sub_off to i8
  %k_sub = lshr i64 %k_in, 3
  %k_sub_at = add i64 %k_sub, 3
  %sub_ptr = getelementptr i8, ptr %k_rec, i64 %k_sub_at
  store i8 %sub8, ptr %sub_ptr, align 1
  br label %move
move:
  %moved = phi i64 [ 0, %take ], [ 0, %note_block ], [ 0, %note_within ], [ 0, %note_sub ], [ %moved_next, %move ]
  %from_at = getelementptr i8, ptr %c_at, i64 %moved
  %byte = load i8, ptr %from_at, align 1
  %to_off = add i64 %off, %moved
  %to_at = getelementptr i8, ptr %data, i64 %to_off
  store i8 %byte, ptr %to_at, align 1
  %moved_next = add i64 %moved, 1
  %moved_all = icmp eq i64 %moved_next, %c_width
  br i1 %moved_all, label %copy_next, label %move
copy_next:
  %grown = phi i64 [ 0, %copy_on ], [ %c_width, %move ]
  %one = phi i64 [ 0, %copy_on ], [ 1, %move ]
  %left = phi i64 [ %c_wait, %copy_on ], [ %step, %move ]
  %off_next = add i64 %off, %grown
  %k_next = add i64 %k, %one
  %c_wait_next = sub i64 %left, 1
  %c_at_next = getelementptr i8, ptr %c_at, i64 %c_width
  %c_i_next = add i64 %c_i, 1
  br label %copy
made:
  ret ptr %new
}

define linkonce_odr i32 @zrtl_list_index_error(i64 %index, i32 %signed, i64 %len) nounwind {
entry:
  %is_signed = icmp ne i32 %signed, 0
  %format = select i1 %is_signed, ptr @zrtl.list_index_signed, ptr @zrtl.list_index_unsigned
  %single = icmp eq i64 %len, 1
  %noun = select i1 %single, ptr @zrtl.one_element, ptr @zrtl.elements
  %flushed = call i32 @fflush(ptr null)
  %said = call i32 (i32, ptr, ...) @dprintf(i32 2, ptr %format, i64 %index, i64 %len, ptr %noun)
  call void @exit(i32 1)
  unreachable
}

define linkonce_odr i32 @zrtl_slice_step_error(i64 %step, i32 %signed) nounwind {
entry:
  %is_signed = icmp ne i32 %signed, 0
  %format = select i1 %is_signed, ptr @zrtl.step_signed, ptr @zrtl.step_unsigned
  %flushed = call i32 @fflush(ptr null)
  %said = call i32 (i32, ptr, ...) @dprintf(i32 2, ptr %format, i64 %step)
  call void @exit(i32 1)
  unreachable
}

define linkonce_odr i32 @zrtl_slice_error(i64 %start, i64 %end, i32 %flags, i64 %len) nounwind {
entry:
  %start_bit = and i32 %flags, 1
  %end_bit = and i32 %flags, 2
  %last_bit = and i32 %flags, 4
  %text_bit = and i32 %flags, 8
  %start_signed = icmp ne i32 %start_bit, 0
  %end_signed = icmp ne i32 %end_bit, 0
  %last = icmp ne i32 %last_bit, 0
  %text = icmp ne i32 %text_bit, 0
  %both = select i1 %end_signed, ptr @zrtl.slice_signed_signed, ptr @zrtl.slice_signed_unsigned
  %neither = select i1 %end_signed, ptr @zrtl.slice_unsigned_signed, ptr @zrtl.slice_unsigned_unsigned
  %format = select i1 %start_signed, ptr %both, ptr %neither
  %what = select i1 %text, ptr @zrtl.string, ptr @zrtl.list
  %dots = select i1 %last, ptr @zrtl.dots_last, ptr @zrtl.dots
  %start_there = icmp ule i64 %start, %len
  %end_there = icmp ule i64 %end, %len
  %there = and i1 %start_there, %end_there
  %after = icmp ugt i64 %start, %end
  %turned = and i1 %there, %after
  %why = select i1 %turned, ptr @zrtl.backwards, ptr @zrtl.outside
  %single = icmp eq i64 %len, 1
  %one = select i1 %text, ptr @zrtl.one_character, ptr @zrtl.one_element
  %many = select i1 %text, ptr @zrtl.characters, ptr @zrtl.elements
  %noun = select i1 %single, ptr %one, ptr %many
  %flushed = call i32 @fflush(ptr null)
  %said = call i32 (i32, ptr, ...) @dprintf(i32 2, ptr %format, ptr %what, i64 %start, ptr %dots, i64 %end, ptr %why, ptr %what, i64 %len, ptr %noun)
  call void @exit(i32 1)
  unreachable
}

define linkonce_odr i32 @zrtl_string_compare(ptr %a, ptr %b) nounwind {
entry:
  %same = icmp eq ptr %a, %b
  br i1 %same, label %equal, label %first
first:
  %no_a = icmp eq ptr %a, null
  br i1 %no_a, label %before, label %second
second:
  %no_b = icmp eq ptr %b, null
  br i1 %no_b, label %after, label %bytes
bytes:
  %a_len = load i32, ptr %a, align 4
  %b_len = load i32, ptr %b, align 4
  %shorter = icmp ult i32 %a_len, %b_len
  %common = select i1 %shorter, i32 %a_len, i32 %b_len
  %count = zext i32 %common to i64
  %a_bytes = getelementptr i8, ptr %a, i64 16
  %b_bytes = getelementptr i8, ptr %b, i64 16
  %order = call i32 @memcmp(ptr %a_bytes, ptr %b_bytes, i64 %count)
  %differ = icmp ne i32 %order, 0
  br i1 %differ, label %ordered, label %lengths
ordered:
  ret i32 %order
lengths:
  %even = icmp eq i32 %a_len, %b_len
  br i1 %even, label %equal, label %uneven
uneven:
  br i1 %shorter, label %before, label %after
before:
  ret i32 -1
after:
  ret i32 1
equal:
  ret i32 0
}

define linkonce_odr i32 @zrtl_string_equals(ptr %a, ptr %b) nounwind {
  %order = call i32 @zrtl_string_compare(ptr %a, ptr %b)
  %equal = icmp eq i32 %order, 0
  %answer = zext i1 %equal to i32
  ret i32 %answer
}
"#;

/// Define the string intrinsics in `module` where it calls them.
#[cfg(feature = "llvm-backend")]
fn define_string_intrinsics(module: &inkwell::module::Module) -> Result<(), String> {
    use zyntax_compiler::string_intrinsics::{
        CHAR_FROM_INT, LIST_INDEX_ERROR, SLICE_ERROR, SLICE_STEP_ERROR, STRING_CHAR,
        STRING_CHAR_COUNT, STRING_COMPARE, STRING_EQUALS, STRING_SLICE,
    };
    let called = [
        STRING_COMPARE,
        STRING_EQUALS,
        STRING_CHAR,
        STRING_CHAR_COUNT,
        CHAR_FROM_INT,
        STRING_SLICE,
        LIST_INDEX_ERROR,
        SLICE_ERROR,
        SLICE_STEP_ERROR,
    ]
    .iter()
    .any(|name| module.get_function(name).is_some());
    if !called {
        return Ok(());
    }
    let text = inkwell::memory_buffer::MemoryBuffer::create_from_memory_range_copy(
        STRING_INTRINSICS_IR.as_bytes(),
        "string_intrinsics",
    );
    let intrinsics = module
        .get_context()
        .create_module_from_ir(text)
        .map_err(|e| e.to_string())?;
    module.link_in_module(intrinsics).map_err(|e| e.to_string())
}

/// Resolve a library path, searching standard locations if needed
///
/// If the path exists as-is, returns it unchanged.
/// If not, searches standard library paths for:
/// - The exact name
/// - lib{name}.a (Unix static library convention)
/// - {name}.lib (Windows static library convention)
#[cfg(feature = "llvm-backend")]
fn resolve_library_path(lib: &Path, verbose: bool) -> Option<PathBuf> {
    // If it's already an absolute path or exists, use it directly
    if lib.is_absolute() || lib.exists() {
        return Some(lib.to_path_buf());
    }

    let lib_name = lib.file_name()?.to_str()?;

    // Generate possible library file names
    let candidates: Vec<String> = if lib_name.starts_with("lib") && lib_name.ends_with(".a") {
        // Already in lib*.a format
        vec![lib_name.to_string()]
    } else if lib_name.ends_with(".a") || lib_name.ends_with(".lib") {
        // Has extension but no lib prefix
        vec![lib_name.to_string(), format!("lib{}", lib_name)]
    } else {
        // Bare name - try common conventions
        vec![
            format!("lib{}.a", lib_name), // Unix: libfoo.a
            format!("{}.lib", lib_name),  // Windows: foo.lib
            format!("{}.a", lib_name),    // Alternative: foo.a
            lib_name.to_string(),         // Exact name
        ]
    };

    if verbose {
        info!("Searching for library '{}' in standard paths...", lib_name);
    }

    // Search each path for each candidate
    for search_path in LIBRARY_SEARCH_PATHS {
        let search_dir = Path::new(search_path);
        if !search_dir.exists() {
            continue;
        }

        for candidate in &candidates {
            let full_path = search_dir.join(candidate);
            if full_path.exists() {
                if verbose {
                    info!("Found library: {:?}", full_path);
                }
                return Some(full_path);
            }
        }
    }

    if verbose {
        info!("Library '{}' not found in standard paths", lib_name);
    }

    None
}

/// Compile HIR module with LLVM AOT backend
#[cfg(feature = "llvm-backend")]
pub fn compile_llvm(
    module: HirModule,
    output: Option<PathBuf>,
    opt_level: u8,
    entry_point: Option<&str>,
    _pack_symbols: &[(&'static str, *const u8)],
    static_libs: &[PathBuf],
    verbose: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    use inkwell::OptimizationLevel;
    use inkwell::context::Context;
    use inkwell::targets::{CodeModel, FileType, RelocMode, Target, TargetMachine};
    use zyntax_compiler::llvm_backend::LLVMBackend;

    let output_path = output.unwrap_or_else(|| PathBuf::from("a.out"));

    if verbose {
        info!("Initializing LLVM backend...");
    }

    zyntax_compiler::llvm_targets::initialize_host();

    // Create LLVM context and backend
    let context = Context::create();
    let mut backend = LLVMBackend::new(&context, "zyntax_aot");
    backend.set_entry_names(entry_point.into_iter().map(str::to_string).collect());

    if verbose {
        info!("Compiling HIR to LLVM IR...");
    }

    // Compile HIR module to LLVM IR
    let llvm_ir = backend
        .compile_module(&module)
        .map_err(|e| format!("Compilation failed: {}", e))?;

    define_string_intrinsics(backend.module())
        .map_err(|e| format!("Failed to add the string intrinsics: {}", e))?;

    if verbose {
        info!("Generated {} bytes of LLVM IR", llvm_ir.len());
        debug!("LLVM IR:\n{}", llvm_ir);
        // Also write LLVM IR to file for debugging
        let ir_path = output_path.with_extension("ll");
        std::fs::write(&ir_path, &llvm_ir).unwrap_or_else(|e| {
            error!("Failed to write LLVM IR: {}", e);
        });
        info!("Wrote LLVM IR to {:?}", ir_path);
    }

    // Get target triple for the host machine
    let triple = TargetMachine::get_default_triple();
    let target =
        Target::from_triple(&triple).map_err(|e| format!("Failed to get target: {}", e))?;

    // Map optimization level
    let llvm_opt = match opt_level {
        0 => OptimizationLevel::None,
        1 => OptimizationLevel::Less,
        2 => OptimizationLevel::Default,
        _ => OptimizationLevel::Aggressive,
    };

    if verbose {
        info!(
            "Target: {}, Optimization: {:?}",
            triple.as_str().to_str().unwrap_or("unknown"),
            llvm_opt
        );
    }

    // Create target machine
    let target_machine = target
        .create_target_machine(
            &triple,
            "generic",
            "",
            llvm_opt,
            // `cc` links a position-independent executable where that is its
            // default, and such a link takes no absolute addresses.
            RelocMode::PIC,
            CodeModel::Default,
        )
        .ok_or("Failed to create target machine")?;

    // Write object file
    let obj_path = output_path.with_extension("o");

    if verbose {
        info!("Writing object file to {:?}...", obj_path);
    }

    target_machine
        .write_to_file(backend.module(), FileType::Object, &obj_path)
        .map_err(|e| format!("Failed to write object file: {}", e))?;

    // Link to create executable
    if verbose {
        info!("Linking executable...");
    }

    // Build linker command
    let mut linker = std::process::Command::new("cc");
    linker.arg(&obj_path);
    linker.arg("-o");
    linker.arg(&output_path);

    // Resolve and add static libraries
    // Libraries can be specified as:
    // - Full path: /path/to/libfoo.a
    // - Library name: foo (searches for libfoo.a in standard paths)
    // - Partial name: libfoo.a (searches in standard paths)
    let mut resolved_count = 0;
    for lib_path in static_libs {
        if let Some(resolved) = resolve_library_path(lib_path, verbose) {
            if verbose {
                info!("Linking static library: {:?}", resolved);
            }
            linker.arg(&resolved);
            resolved_count += 1;
        } else {
            // Library not found - pass to linker anyway, let it report the error
            // This allows using -l style library names that the linker can resolve
            let lib_str = lib_path.to_string_lossy();
            if !lib_str.starts_with('-') {
                // Pass as -l flag for the linker to search
                let lib_name = lib_path
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .map(|s| s.strip_prefix("lib").unwrap_or(s))
                    .unwrap_or(&lib_str);
                if verbose {
                    info!(
                        "Library '{}' not found, passing -l{} to linker",
                        lib_path.display(),
                        lib_name
                    );
                }
                linker.arg(format!("-l{}", lib_name));
            } else {
                linker.arg(lib_path);
            }
        }
    }

    // If no static libs provided, note that external symbols may fail
    if static_libs.is_empty() {
        if verbose {
            info!("No static libraries specified - external symbols may cause linker errors");
            info!("For AOT with runtime support, use: --lib <library>");
        }
    } else if verbose {
        info!(
            "Resolved {} of {} libraries",
            resolved_count,
            static_libs.len()
        );
    }

    let status = linker
        .status()
        .map_err(|e| format!("Failed to run linker: {}", e))?;

    if !status.success() {
        return Err(format!("Linker failed with status: {}", status).into());
    }

    // Clean up object file
    let _ = std::fs::remove_file(&obj_path);

    println!(
        "{} Successfully compiled to {}",
        "success:".green().bold(),
        output_path.display()
    );

    Ok(())
}

/// Compile HIR module with LLVM AOT backend (stub when feature not enabled)
#[cfg(not(feature = "llvm-backend"))]
pub fn compile_llvm(
    _module: HirModule,
    output: Option<PathBuf>,
    _opt_level: u8,
    _entry_point: Option<&str>,
    _pack_symbols: &[(&'static str, *const u8)],
    _static_libs: &[PathBuf],
    _verbose: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let output_path = output.unwrap_or_else(|| PathBuf::from("a.out"));

    error!("LLVM backend not enabled");
    error!("Rebuild with: cargo build --release --features llvm-backend");
    debug!("Output would be: {}", output_path.display());

    Err("LLVM backend not enabled. Rebuild with --features llvm-backend".into())
}

/// Compile and run with LLVM JIT backend
#[cfg(feature = "llvm-backend")]
pub fn compile_and_run_llvm(
    module: HirModule,
    opt_level: u8,
    entry_point: Option<&str>,
    pack_symbols: &[(&'static str, *const u8)],
    verbose: bool,
) -> Result<i64, Box<dyn std::error::Error>> {
    use inkwell::OptimizationLevel;
    use inkwell::context::Context;
    use zyntax_compiler::llvm_jit_backend::LLVMJitBackend;

    if verbose {
        info!("Initializing LLVM JIT backend...");
    }

    // Runtime symbols come exclusively from ZPack archives
    // This keeps the compiler frontend-agnostic - no built-in runtimes
    let runtime_symbols: Vec<(&'static str, *const u8)> = pack_symbols.to_vec();

    if runtime_symbols.is_empty() {
        info!("No runtime symbols loaded - external calls will fail");
        info!("For JIT with runtime support, use: --pack <runtime.zpack>");
    }

    if verbose {
        info!(
            "Loaded {} runtime symbols from zpacks",
            runtime_symbols.len()
        );
        for (name, _) in &runtime_symbols {
            debug!("  - {}", name);
        }
    }

    // Create LLVM context
    let context = Context::create();

    // Map optimization level
    let llvm_opt = match opt_level {
        0 => OptimizationLevel::None,
        1 => OptimizationLevel::Less,
        2 => OptimizationLevel::Default,
        _ => OptimizationLevel::Aggressive,
    };

    // Create JIT backend
    let mut backend = LLVMJitBackend::with_opt_level(&context, llvm_opt)
        .map_err(|e| format!("Failed to create JIT backend: {}", e))?;

    // Register runtime symbols with the LLVM JIT backend
    for (name, ptr) in &runtime_symbols {
        backend.register_symbol(*name, *ptr);
    }

    if verbose {
        info!("Compiling module with LLVM JIT...");
    }

    // Compile module
    backend
        .compile_module(&module)
        .map_err(|e| format!("JIT compilation failed: {}", e))?;

    // Find main function
    let (main_id, main_fn) = module
        .functions
        .iter()
        .find(|(_, func)| {
            func.name
                .resolve_global()
                .map(|name| name == "main")
                .unwrap_or(false)
        })
        .ok_or("No 'main' function found in module")?;

    let main_id = *main_id;

    // Get function pointer
    let fn_ptr = backend
        .get_function_pointer(main_id)
        .ok_or("Failed to get main function pointer")?;

    debug!("Got main function pointer: {:p}", fn_ptr);
    debug!("About to execute main()...");

    // Execute main function
    // IMPORTANT: Use extern "C" calling convention to match LLVM's default
    let result = unsafe {
        if main_fn.signature.returns.is_empty() {
            let f: extern "C" fn() = std::mem::transmute(fn_ptr);
            f();
            0
        } else {
            match &main_fn.signature.returns[0] {
                zyntax_compiler::hir::HirType::I32 => {
                    let f: extern "C" fn() -> i32 = std::mem::transmute(fn_ptr);
                    f() as i64
                }
                zyntax_compiler::hir::HirType::I64 => {
                    let f: extern "C" fn() -> i64 = std::mem::transmute(fn_ptr);
                    f()
                }
                zyntax_compiler::hir::HirType::F32 => {
                    let f: extern "C" fn() -> f32 = std::mem::transmute(fn_ptr);
                    f() as i64
                }
                zyntax_compiler::hir::HirType::F64 => {
                    let f: extern "C" fn() -> f64 = std::mem::transmute(fn_ptr);
                    f() as i64
                }
                zyntax_compiler::hir::HirType::Void => {
                    let f: extern "C" fn() = std::mem::transmute(fn_ptr);
                    f();
                    0
                }
                _ => {
                    return Err(format!(
                        "Unsupported return type: {:?}",
                        main_fn.signature.returns[0]
                    )
                    .into());
                }
            }
        }
    };

    println!("{} main() returned: {}", "result:".green().bold(), result);

    Ok(result)
}

/// Compile and run with LLVM JIT backend (stub when feature not enabled)
#[cfg(not(feature = "llvm-backend"))]
pub fn compile_and_run_llvm(
    _module: HirModule,
    _opt_level: u8,
    _entry_point: Option<&str>,
    _pack_symbols: &[(&'static str, *const u8)],
    _verbose: bool,
) -> Result<i64, Box<dyn std::error::Error>> {
    error!("LLVM JIT backend not enabled");
    error!("Rebuild with: cargo build --release --features llvm-backend");

    Err("LLVM backend not enabled. Rebuild with --features llvm-backend".into())
}
