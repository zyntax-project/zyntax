//! ZRTL (Zyntax Runtime Library) - Dynamic plugin format
//!
//! Similar to HashLink's HDLL format, ZRTL files are native dynamic libraries
//! (.so/.dylib/.dll) that export runtime symbols for the JIT/AOT compiler.
//!
//! # Creating a ZRTL Plugin
//!
//! ```c
//! // my_runtime.c
//! #include "zrtl.h"
//!
//! int32_t my_add(int32_t a, int32_t b) {
//!     return a + b;
//! }
//!
//! void my_print(const char* msg) {
//!     printf("%s\n", msg);
//! }
//!
//! // Symbol table - must be named _zrtl_symbols
//! ZRTL_EXPORT ZrtlSymbol _zrtl_symbols[] = {
//!     { "$MyRuntime$add", (void*)my_add },
//!     { "$MyRuntime$print", (void*)my_print },
//!     { NULL, NULL }  // Sentinel
//! };
//!
//! // Plugin info - must be named _zrtl_info
//! ZRTL_EXPORT ZrtlInfo _zrtl_info = {
//!     .version = ZRTL_VERSION,
//!     .name = "my_runtime",
//! };
//! ```
//!
//! Compile as shared library:
//! ```bash
//! # Linux
//! gcc -shared -fPIC -o my_runtime.zrtl my_runtime.c
//!
//! # macOS
//! clang -shared -fPIC -o my_runtime.zrtl my_runtime.c
//!
//! # Windows
//! cl /LD my_runtime.c /Fe:my_runtime.zrtl
//! ```
//!
//! # Loading ZRTL Plugins
//!
//! ```bash
//! zyntax compile --runtime my_runtime.zrtl --source input.hx
//! ```

use std::ffi::{CStr, OsStr};
use std::path::Path;
use std::sync::atomic::{AtomicI64, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use crate::hir::HirType;

/// Current ZRTL format version
pub const ZRTL_VERSION: u32 = 1;

// ============================================================
// Type Tags for Dynamic Type Identification
// ============================================================

/// Type categories for DynamicBox
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TypeCategory {
    Void = 0x00,
    Bool = 0x01,
    Int = 0x02,
    UInt = 0x03,
    Float = 0x04,
    String = 0x05,
    Array = 0x06,
    Map = 0x07,
    Struct = 0x08,
    Class = 0x09,
    Enum = 0x0A,
    Union = 0x0B,
    Function = 0x0C,
    Pointer = 0x0D,
    Optional = 0x0E,
    Result = 0x0F,
    Tuple = 0x10,
    TraitObject = 0x11,
    Opaque = 0x12,
    Custom = 0xFF,
}

/// Type flags
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct TypeFlags(pub u8);

impl TypeFlags {
    pub const NONE: Self = Self(0x00);
    pub const NULLABLE: Self = Self(0x01);
    pub const MUTABLE: Self = Self(0x02);
    pub const BOXED: Self = Self(0x04);
    pub const ARC: Self = Self(0x08);
    pub const WEAK: Self = Self(0x10);
    pub const PINNED: Self = Self(0x20);

    pub fn contains(&self, flag: Self) -> bool {
        (self.0 & flag.0) != 0
    }

    pub fn with(&self, flag: Self) -> Self {
        Self(self.0 | flag.0)
    }
}

/// Primitive size IDs
#[repr(u16)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrimitiveSize {
    Bits8 = 0x01,
    Bits16 = 0x02,
    Bits32 = 0x03,
    Bits64 = 0x04,
    Pointer = 0x05,
}

/// Type tag - 32-bit packed type identifier
/// Layout: `[flags:8][type_id:16][category:8]`
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct TypeTag(pub u32);

impl TypeTag {
    /// Create a new type tag
    pub const fn new(category: TypeCategory, type_id: u16, flags: TypeFlags) -> Self {
        Self(((flags.0 as u32) << 24) | ((type_id as u32) << 8) | (category as u32))
    }

    /// Get the category
    pub fn category(&self) -> TypeCategory {
        unsafe { std::mem::transmute((self.0 & 0xFF) as u8) }
    }

    /// Get the type ID
    pub fn type_id(&self) -> u16 {
        ((self.0 >> 8) & 0xFFFF) as u16
    }

    /// Get the flags
    pub fn flags(&self) -> TypeFlags {
        TypeFlags(((self.0 >> 24) & 0xFF) as u8)
    }

    /// Check if this matches a category
    pub fn is_category(&self, category: TypeCategory) -> bool {
        self.category() == category
    }

    // Pre-defined type tags
    pub const VOID: Self = Self::new(TypeCategory::Void, 0, TypeFlags::NONE);
    pub const BOOL: Self = Self::new(TypeCategory::Bool, 0, TypeFlags::NONE);
    pub const I8: Self = Self::new(
        TypeCategory::Int,
        PrimitiveSize::Bits8 as u16,
        TypeFlags::NONE,
    );
    pub const I16: Self = Self::new(
        TypeCategory::Int,
        PrimitiveSize::Bits16 as u16,
        TypeFlags::NONE,
    );
    pub const I32: Self = Self::new(
        TypeCategory::Int,
        PrimitiveSize::Bits32 as u16,
        TypeFlags::NONE,
    );
    pub const I64: Self = Self::new(
        TypeCategory::Int,
        PrimitiveSize::Bits64 as u16,
        TypeFlags::NONE,
    );
    pub const ISIZE: Self = Self::new(
        TypeCategory::Int,
        PrimitiveSize::Pointer as u16,
        TypeFlags::NONE,
    );
    pub const U8: Self = Self::new(
        TypeCategory::UInt,
        PrimitiveSize::Bits8 as u16,
        TypeFlags::NONE,
    );
    pub const U16: Self = Self::new(
        TypeCategory::UInt,
        PrimitiveSize::Bits16 as u16,
        TypeFlags::NONE,
    );
    pub const U32: Self = Self::new(
        TypeCategory::UInt,
        PrimitiveSize::Bits32 as u16,
        TypeFlags::NONE,
    );
    pub const U64: Self = Self::new(
        TypeCategory::UInt,
        PrimitiveSize::Bits64 as u16,
        TypeFlags::NONE,
    );
    pub const USIZE: Self = Self::new(
        TypeCategory::UInt,
        PrimitiveSize::Pointer as u16,
        TypeFlags::NONE,
    );
    pub const F32: Self = Self::new(
        TypeCategory::Float,
        PrimitiveSize::Bits32 as u16,
        TypeFlags::NONE,
    );
    /// The number of a character, shown as the character.
    pub const CHAR: Self = Self(::zrtl::TypeTag::CHAR.0);
    pub const F64: Self = Self::new(
        TypeCategory::Float,
        PrimitiveSize::Bits64 as u16,
        TypeFlags::NONE,
    );
    pub const STRING: Self = Self::new(TypeCategory::String, 0, TypeFlags::NONE);
}

/// Deterministically derive a non-zero opaque sub-id from a type name.
///
/// We reserve `0` for unknown/legacy opaque values and keep `0xFFFF` for
/// DynamicBox signature markers, so generated IDs stay in a safe range.
fn stable_opaque_type_sub_id(type_name: &str) -> u16 {
    let clean_name = type_name.trim_start_matches('$');
    if clean_name.is_empty() {
        return 1;
    }

    // FNV-1a (32-bit), deterministic across processes/platforms.
    let mut hash: u32 = 0x811C_9DC5;
    for byte in clean_name.as_bytes() {
        hash ^= *byte as u32;
        hash = hash.wrapping_mul(0x0100_0193);
    }

    let mut id = (hash as u16) & 0x7FFF;
    if id == 0 {
        id = 1;
    }
    id
}

fn dynamic_box_opaque_tag(opaque_name: &str) -> u32 {
    TypeTag::new(
        TypeCategory::Opaque,
        stable_opaque_type_sub_id(opaque_name),
        TypeFlags::NONE,
    )
    .0
}

/// Return the ZRTL dynamic-box tag and payload size for a HIR type.
///
/// This mapping is shared by every native backend so LLVM-only builds do not
/// depend on the Cranelift module being present.
pub(crate) fn dynamic_box_tag_and_size_for_hir_type(ty: &HirType) -> (u32, u32) {
    match ty {
        HirType::I8 => (TypeTag::I8.0, 1),
        HirType::I16 => (TypeTag::I16.0, 2),
        HirType::I32 => (TypeTag::I32.0, 4),
        HirType::I64 => (TypeTag::I64.0, 8),
        HirType::U8 => (TypeTag::U8.0, 1),
        HirType::U16 => (TypeTag::U16.0, 2),
        HirType::U32 => (TypeTag::U32.0, 4),
        HirType::U64 => (TypeTag::U64.0, 8),
        HirType::F32 => (TypeTag::F32.0, 4),
        HirType::F64 => (TypeTag::F64.0, 8),
        HirType::Bool => (TypeTag::BOOL.0, 1),
        HirType::Ptr(inner) if matches!(inner.as_ref(), HirType::I8) => (TypeTag::STRING.0, 8),
        HirType::Opaque(type_name) => {
            let type_name_str = type_name.resolve_global().unwrap_or_default();
            (dynamic_box_opaque_tag(&type_name_str), 8)
        }
        HirType::Ptr(inner) if matches!(inner.as_ref(), HirType::Opaque(_)) => {
            if let HirType::Opaque(type_name) = inner.as_ref() {
                let type_name_str = type_name.resolve_global().unwrap_or_default();
                (dynamic_box_opaque_tag(&type_name_str), 8)
            } else {
                unreachable!("checked by match guard");
            }
        }
        HirType::Ptr(_) => (
            TypeTag::new(
                TypeCategory::Pointer,
                PrimitiveSize::Pointer as u16,
                TypeFlags::NONE,
            )
            .0,
            8,
        ),
        other => {
            log::warn!(
                "[Boxing] Unhandled type: {:?}, defaulting to opaque tag",
                other
            );
            default_dynamic_box_opaque_tag_and_size()
        }
    }
}

pub(crate) fn default_dynamic_box_opaque_tag_and_size() -> (u32, u32) {
    (TypeTag::new(TypeCategory::Opaque, 1, TypeFlags::NONE).0, 8)
}

/// Whether a dynamic box carries this HIR value by pointer.
/// The opaque type a boxed `Any` value has in HIR. A value of this type
/// is already a `DynamicBox*`, so a call site that boxes its arguments
/// against a registered signature passes it through untouched.
pub(crate) const DYNAMIC_BOX_TYPE: &str = "DynamicBox";

pub(crate) fn dynamic_box_pointer_type() -> HirType {
    HirType::Ptr(std::sync::Arc::new(HirType::Opaque(
        zyntax_typed_ast::InternedString::new_global(DYNAMIC_BOX_TYPE),
    )))
}

pub(crate) fn is_dynamic_box_pointer(ty: &HirType) -> bool {
    match ty {
        HirType::Ptr(inner) => matches!(
            inner.as_ref(),
            HirType::Opaque(name) if name.as_str() == Some(DYNAMIC_BOX_TYPE)
        ),
        _ => false,
    }
}

pub(crate) fn dynamic_box_uses_direct_pointer(ty: &HirType) -> bool {
    match ty {
        HirType::Opaque(_) => true,
        HirType::Ptr(inner) => matches!(inner.as_ref(), HirType::Opaque(_) | HirType::I8),
        _ => false,
    }
}

// ============================================================
// DynamicValue - Runtime Tagged Pointer (C ABI compatible)
// ============================================================

/// Type ID for runtime type identification
///
/// This is a unique identifier for each type in the runtime.
/// Built-in types have well-known IDs, custom types get dynamically assigned IDs.
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct TypeId(pub u32);

impl TypeId {
    /// Create a new type ID
    pub const fn new(id: u32) -> Self {
        Self(id)
    }

    /// Create a type ID from category and sub-id
    pub const fn from_parts(category: TypeCategory, sub_id: u16) -> Self {
        Self(((category as u32) << 16) | (sub_id as u32))
    }

    /// Get the category
    pub fn category(&self) -> TypeCategory {
        unsafe { std::mem::transmute(((self.0 >> 16) & 0xFF) as u8) }
    }

    /// Get the sub-id within the category
    pub fn sub_id(&self) -> u16 {
        (self.0 & 0xFFFF) as u16
    }

    // Built-in type IDs
    pub const VOID: Self = Self::from_parts(TypeCategory::Void, 0);
    pub const NULL: Self = Self::from_parts(TypeCategory::Void, 1);
    pub const BOOL: Self = Self::from_parts(TypeCategory::Bool, 0);
    pub const I8: Self = Self::from_parts(TypeCategory::Int, PrimitiveSize::Bits8 as u16);
    pub const I16: Self = Self::from_parts(TypeCategory::Int, PrimitiveSize::Bits16 as u16);
    pub const I32: Self = Self::from_parts(TypeCategory::Int, PrimitiveSize::Bits32 as u16);
    pub const I64: Self = Self::from_parts(TypeCategory::Int, PrimitiveSize::Bits64 as u16);
    pub const ISIZE: Self = Self::from_parts(TypeCategory::Int, PrimitiveSize::Pointer as u16);
    pub const U8: Self = Self::from_parts(TypeCategory::UInt, PrimitiveSize::Bits8 as u16);
    pub const U16: Self = Self::from_parts(TypeCategory::UInt, PrimitiveSize::Bits16 as u16);
    pub const U32: Self = Self::from_parts(TypeCategory::UInt, PrimitiveSize::Bits32 as u16);
    pub const U64: Self = Self::from_parts(TypeCategory::UInt, PrimitiveSize::Bits64 as u16);
    pub const USIZE: Self = Self::from_parts(TypeCategory::UInt, PrimitiveSize::Pointer as u16);
    pub const F32: Self = Self::from_parts(TypeCategory::Float, PrimitiveSize::Bits32 as u16);
    pub const F64: Self = Self::from_parts(TypeCategory::Float, PrimitiveSize::Bits64 as u16);
    pub const STRING: Self = Self::from_parts(TypeCategory::String, 0);
    pub const DYNAMIC: Self = Self::from_parts(TypeCategory::Opaque, 0);
}

/// Drop function type for custom types (C ABI)
pub type DropFn = extern "C" fn(*mut u8);

/// Type metadata stored with each DynamicValue
///
/// This provides full runtime type information including:
/// - Type ID for quick equality checks
/// - Type category for type-safe operations
/// - Generic type arguments for parameterized types
/// - Drop function for cleanup
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct TypeMeta {
    /// Type ID for quick identification
    pub type_id: TypeId,
    /// Size of the value in bytes
    pub size: u32,
    /// Drop function (null if no cleanup needed)
    pub dropper: Option<DropFn>,
    /// Pointer to generic type args (null if non-generic)
    pub generic_args: *const GenericTypeArgs,
}

impl TypeMeta {
    /// Create a null type metadata
    pub const fn null() -> Self {
        Self {
            type_id: TypeId::NULL,
            size: 0,
            dropper: None,
            generic_args: std::ptr::null(),
        }
    }

    /// Create type metadata for a primitive type
    pub const fn primitive(type_id: TypeId, size: u32) -> Self {
        Self {
            type_id,
            size,
            dropper: None,
            generic_args: std::ptr::null(),
        }
    }

    /// Create type metadata with a drop function
    pub const fn with_dropper(type_id: TypeId, size: u32, dropper: DropFn) -> Self {
        Self {
            type_id,
            size,
            dropper: Some(dropper),
            generic_args: std::ptr::null(),
        }
    }

    // Pre-defined type metadata for primitives
    pub const META_VOID: Self = Self::null();
    pub const META_BOOL: Self = Self::primitive(TypeId::BOOL, 1);
    pub const META_I8: Self = Self::primitive(TypeId::I8, 1);
    pub const META_I16: Self = Self::primitive(TypeId::I16, 2);
    pub const META_I32: Self = Self::primitive(TypeId::I32, 4);
    pub const META_I64: Self = Self::primitive(TypeId::I64, 8);
    pub const META_U8: Self = Self::primitive(TypeId::U8, 1);
    pub const META_U16: Self = Self::primitive(TypeId::U16, 2);
    pub const META_U32: Self = Self::primitive(TypeId::U32, 4);
    pub const META_U64: Self = Self::primitive(TypeId::U64, 8);
    pub const META_F32: Self = Self::primitive(TypeId::F32, 4);
    pub const META_F64: Self = Self::primitive(TypeId::F64, 8);
}

impl Default for TypeMeta {
    fn default() -> Self {
        Self::null()
    }
}

// TypeMeta is safe to share across threads because:
// - The dropper function pointer is thread-safe (extern "C" functions are)
// - The generic_args pointer is only read, never mutated through TypeMeta
// - All other fields are Copy types
unsafe impl Sync for TypeMeta {}
unsafe impl Send for TypeMeta {}

/// Dynamic value: tagged union of (type_meta_ptr, value_ptr)
///
/// Runtime representation of a dynamically typed value.
/// The value_ptr points to heap-allocated memory containing the actual value.
/// The type_meta_ptr points to type metadata (can be static or heap-allocated).
///
/// Layout (16 bytes on 64-bit):
/// - type_meta_ptr: 8 bytes pointer to TypeMeta
/// - value_ptr: 8 bytes pointer to the actual data
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct DynamicValue {
    /// Pointer to type metadata (usually points to static TypeMeta)
    pub type_meta: *const TypeMeta,
    /// Pointer to the heap-allocated value (null for void/null types)
    pub value_ptr: *mut u8,
}

// Static type metadata for built-in types
static META_NULL: TypeMeta = TypeMeta::null();
static META_VOID: TypeMeta = TypeMeta::primitive(TypeId::VOID, 0);
static META_BOOL: TypeMeta = TypeMeta::primitive(TypeId::BOOL, 1);
static META_I32: TypeMeta = TypeMeta::primitive(TypeId::I32, 4);
static META_I64: TypeMeta = TypeMeta::primitive(TypeId::I64, 8);
static META_F32: TypeMeta = TypeMeta::primitive(TypeId::F32, 4);
static META_F64: TypeMeta = TypeMeta::primitive(TypeId::F64, 8);
static META_STRING: TypeMeta =
    TypeMeta::primitive(TypeId::STRING, std::mem::size_of::<String>() as u32);

impl DynamicValue {
    /// Create a null dynamic value
    pub const fn null() -> Self {
        Self {
            type_meta: &META_NULL as *const TypeMeta,
            value_ptr: std::ptr::null_mut(),
        }
    }

    /// Create a void dynamic value
    pub const fn void() -> Self {
        Self {
            type_meta: &META_VOID as *const TypeMeta,
            value_ptr: std::ptr::null_mut(),
        }
    }

    /// Check if this is a null value
    pub fn is_null(&self) -> bool {
        self.value_ptr.is_null()
    }

    /// Get the type metadata
    ///
    /// # Safety
    /// The type_meta pointer must be valid
    pub unsafe fn meta(&self) -> &TypeMeta {
        &*self.type_meta
    }

    /// Get the type ID
    pub fn type_id(&self) -> TypeId {
        unsafe { (*self.type_meta).type_id }
    }

    /// Check if this matches a type category
    pub fn is_category(&self, category: TypeCategory) -> bool {
        self.type_id().category() == category
    }

    /// Check if this matches a specific type
    pub fn is_type(&self, type_id: TypeId) -> bool {
        self.type_id() == type_id
    }

    /// Get the generic type arguments if present
    ///
    /// # Safety
    /// The type_meta and generic_args pointers must be valid
    pub unsafe fn generic_args(&self) -> Option<&GenericTypeArgs> {
        let meta = self.meta();
        if meta.generic_args.is_null() {
            None
        } else {
            Some(&*meta.generic_args)
        }
    }

    /// Create a dynamic value from a boxed value with type metadata
    pub fn from_box_with_meta<T>(value: Box<T>, meta: &'static TypeMeta) -> Self {
        Self {
            type_meta: meta,
            value_ptr: Box::into_raw(value) as *mut u8,
        }
    }

    /// Create a dynamic value from a boxed value with custom type metadata pointer
    ///
    /// # Safety
    /// The meta pointer must remain valid for the lifetime of this DynamicValue
    pub unsafe fn from_box_with_meta_ptr<T>(value: Box<T>, meta: *const TypeMeta) -> Self {
        Self {
            type_meta: meta,
            value_ptr: Box::into_raw(value) as *mut u8,
        }
    }

    /// Create a dynamic value for a primitive type
    pub fn from_i32(value: i32) -> Self {
        Self::from_box_with_meta(Box::new(value), &META_I32)
    }

    pub fn from_i64(value: i64) -> Self {
        Self::from_box_with_meta(Box::new(value), &META_I64)
    }

    pub fn from_f32(value: f32) -> Self {
        Self::from_box_with_meta(Box::new(value), &META_F32)
    }

    pub fn from_f64(value: f64) -> Self {
        Self::from_box_with_meta(Box::new(value), &META_F64)
    }

    pub fn from_bool(value: bool) -> Self {
        Self::from_box_with_meta(Box::new(value), &META_BOOL)
    }

    pub fn from_string(value: String) -> Self {
        Self::from_box_with_meta(Box::new(value), &META_STRING)
    }

    /// Get the value as a typed reference
    ///
    /// # Safety
    /// Caller must ensure type matches T
    pub unsafe fn as_ref<T>(&self) -> Option<&T> {
        if self.value_ptr.is_null() {
            None
        } else {
            Some(&*(self.value_ptr as *const T))
        }
    }

    /// Get the value as a typed mutable reference
    ///
    /// # Safety
    /// Caller must ensure type matches T
    pub unsafe fn as_mut<T>(&mut self) -> Option<&mut T> {
        if self.value_ptr.is_null() {
            None
        } else {
            Some(&mut *(self.value_ptr as *mut T))
        }
    }

    /// Take ownership of the boxed value
    ///
    /// # Safety
    /// Caller must ensure type matches T, and must not use this DynamicValue again
    pub unsafe fn into_box<T>(self) -> Option<Box<T>> {
        if self.value_ptr.is_null() {
            None
        } else {
            Some(Box::from_raw(self.value_ptr as *mut T))
        }
    }

    /// Drop the contained value using the type's drop function
    ///
    /// # Safety
    /// This should be called when the DynamicValue is no longer needed.
    pub unsafe fn drop_value(&mut self) {
        if !self.value_ptr.is_null() {
            let meta = self.meta();
            if let Some(dropper) = meta.dropper {
                dropper(self.value_ptr);
            }
            self.value_ptr = std::ptr::null_mut();
            self.type_meta = &META_NULL;
        }
    }

    /// Drop the contained value assuming it's type T
    ///
    /// # Safety
    /// Caller must ensure the actual type is T
    pub unsafe fn drop_as<T>(&mut self) {
        if !self.value_ptr.is_null() {
            let _ = Box::from_raw(self.value_ptr as *mut T);
            self.value_ptr = std::ptr::null_mut();
            self.type_meta = &META_NULL;
        }
    }

    /// Safe accessors for primitive types (with type checking)
    pub fn get_i32(&self) -> Option<i32> {
        if self.type_id() == TypeId::I32 {
            unsafe { self.as_ref::<i32>().copied() }
        } else {
            None
        }
    }

    pub fn get_i64(&self) -> Option<i64> {
        if self.type_id() == TypeId::I64 {
            unsafe { self.as_ref::<i64>().copied() }
        } else {
            None
        }
    }

    pub fn get_f32(&self) -> Option<f32> {
        if self.type_id() == TypeId::F32 {
            unsafe { self.as_ref::<f32>().copied() }
        } else {
            None
        }
    }

    pub fn get_f64(&self) -> Option<f64> {
        if self.type_id() == TypeId::F64 {
            unsafe { self.as_ref::<f64>().copied() }
        } else {
            None
        }
    }

    pub fn get_bool(&self) -> Option<bool> {
        if self.type_id() == TypeId::BOOL {
            unsafe { self.as_ref::<bool>().copied() }
        } else {
            None
        }
    }

    pub fn get_string(&self) -> Option<&String> {
        if self.type_id() == TypeId::STRING {
            unsafe { self.as_ref::<String>() }
        } else {
            None
        }
    }
}

impl Default for DynamicValue {
    fn default() -> Self {
        Self::null()
    }
}

// Note: DynamicValue does NOT implement Drop automatically!
// The user must explicitly call drop_value() or drop_as<T>() to free memory.
// This is intentional for C ABI compatibility and ownership transfer.

// ============================================================
// Generic Type Arguments
// ============================================================

/// Maximum type arguments for a generic type
pub const MAX_TYPE_ARGS: usize = 8;

/// Generic type arguments for parameterized types
#[derive(Debug, Clone)]
pub struct GenericTypeArgs {
    /// Number of type arguments
    pub count: u8,
    /// Type IDs for each argument
    pub args: [TypeId; MAX_TYPE_ARGS],
    /// Nested generic args (for nested generics like Array<Map<K,V>>)
    pub nested: [Option<Box<GenericTypeArgs>>; MAX_TYPE_ARGS],
}

impl Default for GenericTypeArgs {
    fn default() -> Self {
        Self {
            count: 0,
            args: [TypeId::VOID; MAX_TYPE_ARGS],
            nested: Default::default(),
        }
    }
}

impl GenericTypeArgs {
    /// Create new generic type args with given count
    pub fn new(count: u8) -> Self {
        Self {
            count,
            ..Default::default()
        }
    }

    /// Create for `Array<T>`
    pub fn array(element_type: TypeId) -> Self {
        let mut args = Self::new(1);
        args.args[0] = element_type;
        args
    }

    /// Create for `Map<K, V>`
    pub fn map(key_type: TypeId, value_type: TypeId) -> Self {
        let mut args = Self::new(2);
        args.args[0] = key_type;
        args.args[1] = value_type;
        args
    }

    /// Create for `Optional<T>`
    pub fn optional(inner_type: TypeId) -> Self {
        let mut args = Self::new(1);
        args.args[0] = inner_type;
        args
    }

    /// Create for Result<T, E>
    pub fn result(ok_type: TypeId, err_type: TypeId) -> Self {
        let mut args = Self::new(2);
        args.args[0] = ok_type;
        args.args[1] = err_type;
        args
    }
}

/// Extended DynamicValue with generic type info
#[derive(Debug, Clone, Copy)]
pub struct GenericValue {
    /// Base dynamic value
    pub base: DynamicValue,
    /// Pointer to generic type arguments (null if non-generic)
    /// This points to heap-allocated GenericTypeArgs
    pub type_args_ptr: *const GenericTypeArgs,
}

impl GenericValue {
    /// Create a null generic value
    pub const fn null() -> Self {
        Self {
            base: DynamicValue::null(),
            type_args_ptr: std::ptr::null(),
        }
    }

    /// Create from a DynamicValue without generics
    pub const fn from_value(value: DynamicValue) -> Self {
        Self {
            base: value,
            type_args_ptr: std::ptr::null(),
        }
    }

    /// Create from a DynamicValue with generic type args
    pub fn with_type_args(value: DynamicValue, args: Box<GenericTypeArgs>) -> Self {
        Self {
            base: value,
            type_args_ptr: Box::into_raw(args),
        }
    }

    /// Check if this is a generic type
    pub fn is_generic(&self) -> bool {
        !self.type_args_ptr.is_null()
    }

    /// Get the generic type arguments
    ///
    /// # Safety
    /// The type_args_ptr must be valid if not null
    pub unsafe fn type_args(&self) -> Option<&GenericTypeArgs> {
        if self.type_args_ptr.is_null() {
            None
        } else {
            Some(&*self.type_args_ptr)
        }
    }

    /// Get type argument at index
    ///
    /// # Safety
    /// The type_args_ptr must be valid if not null
    pub unsafe fn type_arg(&self, index: usize) -> Option<TypeId> {
        self.type_args().and_then(|args| {
            if index < args.count as usize {
                Some(args.args[index])
            } else {
                None
            }
        })
    }

    /// Drop the generic type args if present
    ///
    /// # Safety
    /// Should only be called once, when the GenericValue is no longer needed
    pub unsafe fn drop_type_args(&mut self) {
        if !self.type_args_ptr.is_null() {
            let _ = Box::from_raw(self.type_args_ptr as *mut GenericTypeArgs);
            self.type_args_ptr = std::ptr::null();
        }
    }
}

impl Default for GenericValue {
    fn default() -> Self {
        Self::null()
    }
}

// ============================================================
// Type Registry for Custom Types
// ============================================================

/// Type info for registered custom types
#[derive(Debug, Clone)]
pub struct TypeInfo {
    /// Type name
    pub name: String,
    /// Size in bytes
    pub size: u32,
    /// Alignment requirement
    pub alignment: u32,
    /// Optional destructor (C ABI function pointer)
    pub dropper: Option<DropFn>,
    /// Type category
    pub category: TypeCategory,
}

/// Registry for custom runtime types
#[derive(Debug, Default)]
pub struct TypeRegistry {
    types: Vec<TypeInfo>,
    /// Base ID for custom types (to avoid collision with built-in types)
    base_id: u32,
}

impl TypeRegistry {
    pub fn new() -> Self {
        Self {
            types: Vec::new(),
            // Custom types start at 0x10000 to avoid collision with built-in type IDs
            base_id: 0x00010000,
        }
    }

    /// Register a custom type, returns its TypeId
    pub fn register(&mut self, info: TypeInfo) -> TypeId {
        let id = self.base_id + self.types.len() as u32;
        self.types.push(info);
        TypeId::new(id)
    }

    /// Get type info by TypeId
    pub fn get(&self, type_id: TypeId) -> Option<&TypeInfo> {
        let id = type_id.0;
        if id >= self.base_id {
            self.types.get((id - self.base_id) as usize)
        } else {
            None
        }
    }

    /// Get the drop function for a type
    pub fn get_dropper(&self, type_id: TypeId) -> Option<DropFn> {
        self.get(type_id).and_then(|info| info.dropper)
    }

    /// Drop a DynamicValue using the registry
    ///
    /// # Safety
    /// The DynamicValue must have been created with a type_id from this registry
    pub unsafe fn drop_value(&self, value: &mut DynamicValue) {
        if !value.value_ptr.is_null() {
            if let Some(dropper) = self.get_dropper(value.type_id()) {
                dropper(value.value_ptr);
            }
            value.value_ptr = std::ptr::null_mut();
            value.type_meta = &META_NULL;
        }
    }
}

/// File extension for ZRTL files
#[cfg(target_os = "windows")]
pub const ZRTL_EXTENSION: &str = "zrtl";

#[cfg(not(target_os = "windows"))]
pub const ZRTL_EXTENSION: &str = "zrtl";

/// Maximum number of parameters in a function signature
pub const MAX_PARAMS: usize = 16;

/// Function signature for ZRTL symbols (C ABI compatible)
///
/// Describes parameter and return types for a plugin function.
/// The compiler uses this to determine whether to auto-box arguments.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ZrtlSymbolSig {
    /// Number of parameters
    pub param_count: u8,
    /// Flags for the function signature
    pub flags: ZrtlSigFlags,
    /// Return type (VOID if no return)
    pub return_type: TypeTag,
    /// Parameter types (up to MAX_PARAMS)
    pub params: [TypeTag; MAX_PARAMS],
}

impl ZrtlSymbolSig {
    /// Check if parameter at index expects DynamicBox
    pub fn param_is_dynamic(&self, index: usize) -> bool {
        if index >= self.param_count as usize {
            return false;
        }
        self.params[index].is_category(TypeCategory::Opaque)
            || self.flags.contains(ZrtlSigFlags::ALL_DYNAMIC)
    }

    /// Check if return type is DynamicBox
    pub fn returns_dynamic(&self) -> bool {
        self.return_type.is_category(TypeCategory::Opaque)
    }
}

/// Flags for function signatures
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ZrtlSigFlags(pub u8);

impl ZrtlSigFlags {
    /// No flags
    pub const NONE: Self = Self(0);
    /// All parameters should be passed as DynamicBox
    pub const ALL_DYNAMIC: Self = Self(1 << 0);
    /// Function is variadic
    pub const VARIADIC: Self = Self(1 << 1);
    /// Function may have side effects
    pub const EFFECTFUL: Self = Self(1 << 2);

    /// Check if flag is set
    pub const fn contains(self, flag: Self) -> bool {
        (self.0 & flag.0) != 0
    }
}

/// Symbol entry in the ZRTL symbol table (C ABI compatible)
#[repr(C)]
pub struct ZrtlSymbol {
    /// Symbol name (null-terminated C string)
    /// Convention: "$TypeName$method_name"
    pub name: *const std::ffi::c_char,
    /// Function pointer
    pub ptr: *const u8,
    /// Optional pointer to function signature (null if not provided)
    pub sig: *const ZrtlSymbolSig,
}

impl ZrtlSymbol {
    /// Check if this symbol has signature information
    pub fn has_sig(&self) -> bool {
        !self.sig.is_null()
    }

    /// Get the signature if available
    pub unsafe fn get_sig(&self) -> Option<&ZrtlSymbolSig> {
        if self.sig.is_null() {
            None
        } else {
            Some(&*self.sig)
        }
    }
}

// SAFETY: ZrtlSymbol contains only immutable pointers to static data:
// - name: const pointer to static C string
// - ptr: const pointer to static function
// - sig: const pointer to static signature
// These are inherently thread-safe as they cannot be modified.
unsafe impl Sync for ZrtlSymbol {}
unsafe impl Send for ZrtlSymbol {}

/// Plugin metadata (C ABI compatible)
#[repr(C)]
pub struct ZrtlInfo {
    /// ZRTL format version (must match ZRTL_VERSION)
    pub version: u32,
    /// Plugin name (null-terminated C string)
    pub name: *const std::ffi::c_char,
}

// SAFETY: ZrtlInfo contains only:
// - version: u32 (Copy, Sync)
// - name: const pointer to static C string (immutable, thread-safe)
unsafe impl Sync for ZrtlInfo {}
unsafe impl Send for ZrtlInfo {}

/// Symbol with optional signature information
#[derive(Debug, Clone)]
pub struct RuntimeSymbolInfo {
    /// Symbol name
    pub name: &'static str,
    /// Function pointer
    pub ptr: *const u8,
    /// Optional signature (for auto-boxing support)
    pub sig: Option<ZrtlSymbolSig>,
}

// SAFETY: RuntimeSymbolInfo contains only immutable pointers to static data
unsafe impl Sync for RuntimeSymbolInfo {}
unsafe impl Send for RuntimeSymbolInfo {}

/// A loaded ZRTL plugin
///
/// The `library` field exists only when `dynamic-plugins` is enabled
/// (i.e. on native targets that support `dlopen`). On wasm32, the
/// struct still exists for API consistency but plugins are statically
/// registered (Phase C of the wasm-target plan), and `library` is
/// absent.
pub struct ZrtlPlugin {
    /// The loaded dynamic library (kept alive to prevent unloading).
    /// Only present when the crate was built with `dynamic-plugins`.
    #[cfg(feature = "dynamic-plugins")]
    #[allow(dead_code)]
    library: libloading::Library,
    /// Plugin name
    name: String,
    /// Collected symbols with signature info
    symbols_with_sig: Vec<RuntimeSymbolInfo>,
    /// Legacy symbols list (for backwards compatibility)
    symbols: Vec<(&'static str, *const u8)>,
}

impl ZrtlPlugin {
    /// Load a ZRTL plugin from a file path
    ///
    /// # Safety
    /// The plugin library must be valid and not modified while loaded.
    #[cfg(feature = "dynamic-plugins")]
    pub fn load<P: AsRef<Path>>(path: P) -> Result<Self, ZrtlError> {
        let path = path.as_ref();

        // Verify extension
        let ext = path.extension().and_then(OsStr::to_str);
        if ext != Some(ZRTL_EXTENSION)
            && ext != Some("so")
            && ext != Some("dylib")
            && ext != Some("dll")
        {
            log::warn!(
                "ZRTL plugin '{}' has unexpected extension (expected .{})",
                path.display(),
                ZRTL_EXTENSION
            );
        }

        unsafe {
            // Load the dynamic library
            let library = libloading::Library::new(path).map_err(|e| ZrtlError::LoadFailed {
                path: path.to_path_buf(),
                reason: e.to_string(),
            })?;

            // Get plugin info
            let info_sym: libloading::Symbol<*const ZrtlInfo> = library
                .get(b"_zrtl_info\0")
                .map_err(|_| ZrtlError::MissingInfo {
                    path: path.to_path_buf(),
                })?;

            let info = &**info_sym;

            // Verify version
            if info.version != ZRTL_VERSION {
                return Err(ZrtlError::VersionMismatch {
                    path: path.to_path_buf(),
                    expected: ZRTL_VERSION,
                    found: info.version,
                });
            }

            // Get plugin name
            let name = if info.name.is_null() {
                path.file_stem()
                    .and_then(OsStr::to_str)
                    .unwrap_or("unknown")
                    .to_string()
            } else {
                CStr::from_ptr(info.name)
                    .to_str()
                    .map_err(|_| ZrtlError::InvalidUtf8 {
                        path: path.to_path_buf(),
                        field: "name".to_string(),
                    })?
                    .to_string()
            };

            // Get symbol table
            let symbols_sym: libloading::Symbol<*const ZrtlSymbol> = library
                .get(b"_zrtl_symbols\0")
                .map_err(|_| ZrtlError::MissingSymbols {
                    path: path.to_path_buf(),
                })?;

            // A plugin built with the SDK allocates its strings and
            // boxes from the program's heap once told where that is.
            type SetAllocator = unsafe extern "C" fn(
                unsafe extern "C" fn(usize) -> *mut u8,
                unsafe extern "C" fn(*mut u8),
            );
            if let Ok(set) = library.get::<SetAllocator>(b"_zrtl_set_allocator\0") {
                set(
                    crate::pool_alloc::zyntax_alloc,
                    crate::pool_alloc::zyntax_free,
                );
            }
            // And the blocking region and safepoint of the collector, so
            // a wait in the plugin does not hold up a collection.
            type SetBlocking = unsafe extern "C" fn(
                unsafe extern "C" fn(
                    unsafe extern "C" fn(*mut std::ffi::c_void),
                    *mut std::ffi::c_void,
                ),
                unsafe extern "C" fn(),
            );
            if let Ok(set) = library.get::<SetBlocking>(b"_zrtl_set_blocking\0") {
                set(
                    crate::pool_alloc::zyntax_blocking,
                    crate::pool_alloc::zyntax_safepoint,
                );
            }
            // And whether that region does anything, so a wait costs
            // nothing more where no heap counts threads.
            type SetRegionFlag = unsafe extern "C" fn(*const std::sync::atomic::AtomicBool);
            if let Ok(set) = library.get::<SetRegionFlag>(b"_zrtl_set_region_flag\0") {
                set(crate::host_heap::region_flag());
            }
            // And the thread attachment and holds, so a thread the plugin
            // starts is read and a pointer it queues stays alive.
            type SetRoots = unsafe extern "C" fn(
                unsafe extern "C" fn(),
                unsafe extern "C" fn(*const u8),
                unsafe extern "C" fn(*const u8),
            );
            if let Ok(set) = library.get::<SetRoots>(b"_zrtl_set_roots\0") {
                set(
                    crate::pool_alloc::zyntax_attach,
                    crate::pool_alloc::zyntax_hold,
                    crate::pool_alloc::zyntax_unhold,
                );
            }
            // And what tells a wait for a promise to sleep.
            type SetPending = unsafe extern "C" fn(unsafe extern "C" fn());
            if let Ok(set) = library.get::<SetPending>(b"_zrtl_set_pending\0") {
                set(zyntax_note_pending);
            }
            // And hands out the host's immortal strings, which the
            // host's release recognises, rather than its own copy's.
            type SetImmortals = unsafe extern "C" fn(*const ::zrtl::string::ImmortalTable);
            if let Ok(set) = library.get::<SetImmortals>(b"_zrtl_set_immortal_table\0") {
                set(::zrtl::string::immortal_table());
            }

            // Collect symbols until sentinel (null name)
            let mut symbols = Vec::new();
            let mut symbols_with_sig = Vec::new();
            let mut sym_ptr = *symbols_sym;

            while !(*sym_ptr).name.is_null() {
                let sym_name = CStr::from_ptr((*sym_ptr).name).to_str().map_err(|_| {
                    ZrtlError::InvalidUtf8 {
                        path: path.to_path_buf(),
                        field: "symbol name".to_string(),
                    }
                })?;

                // Leak the string to get a 'static lifetime
                // This is intentional - symbols live for the program's lifetime
                let static_name: &'static str = Box::leak(sym_name.to_string().into_boxed_str());

                // Read signature if available
                let sig = (*sym_ptr).get_sig().cloned();

                symbols.push((static_name, (*sym_ptr).ptr));
                symbols_with_sig.push(RuntimeSymbolInfo {
                    name: static_name,
                    ptr: (*sym_ptr).ptr,
                    sig,
                });

                sym_ptr = sym_ptr.add(1);
            }

            let sig_count = symbols_with_sig.iter().filter(|s| s.sig.is_some()).count();
            log::info!(
                "Loaded ZRTL plugin '{}' with {} symbols ({} with signatures) from {}",
                name,
                symbols.len(),
                sig_count,
                path.display()
            );

            Ok(Self {
                library,
                name,
                symbols_with_sig,
                symbols,
            })
        }
    }

    /// Get the plugin name
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Get all symbols exported by this plugin
    pub fn symbols(&self) -> &[(&'static str, *const u8)] {
        &self.symbols
    }

    /// Get all symbols with signature information
    pub fn symbols_with_signatures(&self) -> &[RuntimeSymbolInfo] {
        &self.symbols_with_sig
    }

    /// Get signature for a specific symbol
    pub fn get_signature(&self, name: &str) -> Option<&ZrtlSymbolSig> {
        self.symbols_with_sig
            .iter()
            .find(|s| s.name == name)
            .and_then(|s| s.sig.as_ref())
    }

    /// Check if a symbol expects DynamicBox for a parameter
    pub fn param_is_dynamic(&self, symbol_name: &str, param_index: usize) -> bool {
        self.get_signature(symbol_name)
            .map(|sig| sig.param_is_dynamic(param_index))
            .unwrap_or(false)
    }

    /// Convert to RuntimePlugin symbols format
    pub fn runtime_symbols(&self) -> Vec<(&'static str, *const u8)> {
        self.symbols.clone()
    }

    /// Get runtime symbols with signature info
    pub fn runtime_symbols_with_sig(&self) -> Vec<RuntimeSymbolInfo> {
        self.symbols_with_sig.clone()
    }
}

/// Errors that can occur when loading ZRTL plugins
#[derive(Debug)]
pub enum ZrtlError {
    /// Failed to load the dynamic library
    LoadFailed {
        path: std::path::PathBuf,
        reason: String,
    },
    /// Plugin is missing the _zrtl_info symbol
    MissingInfo { path: std::path::PathBuf },
    /// Plugin is missing the _zrtl_symbols symbol
    MissingSymbols { path: std::path::PathBuf },
    /// Plugin version doesn't match
    VersionMismatch {
        path: std::path::PathBuf,
        expected: u32,
        found: u32,
    },
    /// Invalid UTF-8 in plugin metadata
    InvalidUtf8 {
        path: std::path::PathBuf,
        field: String,
    },
}

impl std::fmt::Display for ZrtlError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ZrtlError::LoadFailed { path, reason } => {
                write!(
                    f,
                    "Failed to load ZRTL plugin '{}': {}",
                    path.display(),
                    reason
                )
            }
            ZrtlError::MissingInfo { path } => {
                write!(
                    f,
                    "ZRTL plugin '{}' is missing _zrtl_info symbol",
                    path.display()
                )
            }
            ZrtlError::MissingSymbols { path } => {
                write!(
                    f,
                    "ZRTL plugin '{}' is missing _zrtl_symbols symbol",
                    path.display()
                )
            }
            ZrtlError::VersionMismatch {
                path,
                expected,
                found,
            } => {
                write!(
                    f,
                    "ZRTL plugin '{}' version mismatch: expected {}, found {}",
                    path.display(),
                    expected,
                    found
                )
            }
            ZrtlError::InvalidUtf8 { path, field } => {
                write!(
                    f,
                    "ZRTL plugin '{}' has invalid UTF-8 in {}",
                    path.display(),
                    field
                )
            }
        }
    }
}

impl std::error::Error for ZrtlError {}

/// Registry for ZRTL plugins
pub struct ZrtlRegistry {
    plugins: Vec<ZrtlPlugin>,
}

impl ZrtlRegistry {
    /// Create a new empty registry
    pub fn new() -> Self {
        Self {
            plugins: Vec::new(),
        }
    }

    /// Load and register a ZRTL plugin from a file path
    #[cfg(feature = "dynamic-plugins")]
    pub fn load_plugin<P: AsRef<Path>>(&mut self, path: P) -> Result<(), ZrtlError> {
        let plugin = ZrtlPlugin::load(path)?;
        self.plugins.push(plugin);
        Ok(())
    }

    /// Load all ZRTL plugins from a directory
    #[cfg(feature = "dynamic-plugins")]
    pub fn load_directory<P: AsRef<Path>>(&mut self, dir: P) -> Result<usize, ZrtlError> {
        let dir = dir.as_ref();
        let mut count = 0;

        if !dir.exists() {
            return Ok(0);
        }

        let entries = std::fs::read_dir(dir).map_err(|e| ZrtlError::LoadFailed {
            path: dir.to_path_buf(),
            reason: e.to_string(),
        })?;

        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().and_then(OsStr::to_str) == Some(ZRTL_EXTENSION) {
                match self.load_plugin(&path) {
                    Ok(()) => count += 1,
                    Err(e) => {
                        log::warn!("Failed to load ZRTL plugin {}: {}", path.display(), e);
                    }
                }
            }
        }

        Ok(count)
    }

    /// Get all symbols from all loaded plugins
    pub fn collect_symbols(&self) -> Vec<(&'static str, *const u8)> {
        let mut symbols = Vec::new();
        for plugin in &self.plugins {
            symbols.extend(plugin.runtime_symbols());
        }
        symbols
    }

    /// Get all symbols with signature information from all loaded plugins
    pub fn collect_symbols_with_signatures(&self) -> Vec<RuntimeSymbolInfo> {
        let mut symbols = Vec::new();
        for plugin in &self.plugins {
            symbols.extend_from_slice(plugin.symbols_with_signatures());
        }
        symbols
    }

    /// List all loaded plugin names
    pub fn list_plugins(&self) -> Vec<&str> {
        self.plugins.iter().map(|p| p.name()).collect()
    }
}

impl Default for ZrtlRegistry {
    fn default() -> Self {
        Self::new()
    }
}

// ============================================================
// C ABI Value Conversion Functions
// ============================================================
//
// These functions are called by the Cranelift backend to convert
// between compiler values and ZRTL values.

/// Raw closure function type matching ZRTL's RawClosureFn
pub type RawClosureFn = extern "C" fn(*mut u8, i64) -> i64;

/// ZrtlClosure layout (must match sdk/zrtl/src/closure.rs)
#[repr(C)]
pub struct ZrtlClosureRepr {
    pub inner: *const (),
    pub call_fn: extern "C" fn(*const (), i64) -> i64,
    pub call_void_fn: extern "C" fn(*const (), i64),
    pub drop_fn: extern "C" fn(*const ()),
    pub clone_fn: extern "C" fn(*const ()) -> *const (),
}

/// DynamicBox layout (must match sdk/zrtl/src/dynamic_box.rs)
#[repr(C)]
pub struct DynamicBoxRepr {
    pub tag: u32,  // TypeTag
    pub size: u32, // Size in bytes
    pub data: *mut u8,
    pub dropper: Option<extern "C" fn(*mut u8)>,
    pub display_fn: Option<extern "C" fn(*const u8) -> *const u8>,
}

thread_local! {
    /// Polls on this thread that wait for something outside the program.
    static OUTSIDE_WAITS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// A poll function on this thread returns pending because what it waits
/// for outside the program has not come.
pub extern "C" fn zyntax_note_pending() {
    OUTSIDE_WAITS.with(|n| n.set(n.get().wrapping_add(1)));
}

/// How many polls on this thread called [`zyntax_note_pending`]: one that
/// changes it ended at such a wait.
pub fn outside_waits() -> usize {
    OUTSIDE_WAITS.with(|n| n.get())
}

/// Convert compiler closure to ZrtlClosure
///
/// This creates a ZrtlClosure from a raw function pointer and environment.
/// The function signature must be `fn(env: *mut u8, arg: i64) -> i64`.
///
/// # Arguments
/// * `fn_ptr` - Function pointer (cast from closure implementation)
/// * `env_ptr` - Pointer to captured environment data
/// * `env_size` - Size of environment in bytes (0 if no captures)
///
/// # Returns
/// Pointer to heap-allocated ZrtlClosure. Caller must free with `zrtl_closure_free`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zyntax_closure_to_zrtl(
    fn_ptr: RawClosureFn,
    env_ptr: *const u8,
    env_size: usize,
) -> *mut ZrtlClosureRepr {
    // Allocate and copy environment if present
    let env_copy = if env_size > 0 && !env_ptr.is_null() {
        // Held: the captures name program objects, and a collector must
        // read them while the closure lives.
        let ptr = crate::host_heap::alloc_held(env_size);
        std::ptr::copy_nonoverlapping(env_ptr, ptr, env_size);
        ptr
    } else {
        std::ptr::null_mut()
    };

    // Create inner raw closure wrapper
    let inner = Box::new(RawClosureWrapper {
        func: fn_ptr,
        env: env_copy,
        env_size,
    });
    let inner_ptr = Box::into_raw(inner) as *const ();

    // Create the ZrtlClosure struct
    let closure = Box::new(ZrtlClosureRepr {
        inner: inner_ptr,
        call_fn: raw_closure_call,
        call_void_fn: raw_closure_call_void,
        drop_fn: raw_closure_drop,
        clone_fn: raw_closure_clone,
    });

    Box::into_raw(closure)
}

/// Internal wrapper for raw closures
struct RawClosureWrapper {
    func: RawClosureFn,
    env: *mut u8,
    env_size: usize,
}

impl Drop for RawClosureWrapper {
    fn drop(&mut self) {
        if !self.env.is_null() && self.env_size > 0 {
            unsafe { crate::pool_alloc::zyntax_free(self.env) }
        }
    }
}

// SAFETY: Raw closures are designed to be thread-safe
unsafe impl Send for RawClosureWrapper {}
unsafe impl Sync for RawClosureWrapper {}

extern "C" fn raw_closure_call(ptr: *const (), arg: i64) -> i64 {
    unsafe {
        let wrapper = &*(ptr as *const RawClosureWrapper);
        (wrapper.func)(wrapper.env, arg)
    }
}

extern "C" fn raw_closure_call_void(ptr: *const (), arg: i64) {
    unsafe {
        let wrapper = &*(ptr as *const RawClosureWrapper);
        let _ = (wrapper.func)(wrapper.env, arg);
    }
}

extern "C" fn raw_closure_drop(ptr: *const ()) {
    unsafe {
        let _ = Box::from_raw(ptr as *mut RawClosureWrapper);
    }
}

extern "C" fn raw_closure_clone(ptr: *const ()) -> *const () {
    unsafe {
        let wrapper = &*(ptr as *const RawClosureWrapper);

        // Copy environment
        let env_copy = if wrapper.env_size > 0 && !wrapper.env.is_null() {
            let new_ptr = crate::host_heap::alloc_held(wrapper.env_size);
            std::ptr::copy_nonoverlapping(wrapper.env, new_ptr, wrapper.env_size);
            new_ptr
        } else {
            std::ptr::null_mut()
        };

        let cloned = Box::new(RawClosureWrapper {
            func: wrapper.func,
            env: env_copy,
            env_size: wrapper.env_size,
        });

        Box::into_raw(cloned) as *const ()
    }
}

/// Free a ZrtlClosure created by zyntax_closure_to_zrtl
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zyntax_closure_free(closure: *mut ZrtlClosureRepr) {
    if !closure.is_null() {
        let c = Box::from_raw(closure);
        (c.drop_fn)(c.inner);
    }
}

/// Convert a primitive value to a DynamicBox
///
/// # Arguments
/// * `value_ptr` - Pointer to the value data
/// * `type_tag` - ZRTL TypeTag (packed u32)
/// * `size` - Size of value in bytes
///
/// # Returns
/// Pointer to heap-allocated DynamicBox. Caller must free with `zyntax_box_free`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zyntax_primitive_to_box(
    value_ptr: *const u8,
    type_tag: u32,
    size: u32,
) -> *mut DynamicBoxRepr {
    // Allocate and copy value data
    let data = if size > 0 && !value_ptr.is_null() {
        let ptr = crate::pool_alloc::zyntax_alloc(size as usize);
        std::ptr::copy_nonoverlapping(value_ptr, ptr, size as usize);
        ptr
    } else {
        std::ptr::null_mut()
    };

    box_on_heap(DynamicBoxRepr {
        tag: type_tag,
        size,
        data,
        dropper: Some(drop_box_scalar),
        display_fn: None,
    })
}

/// Put a box on the program's heap, where `zyntax_box_free` releases
/// it and the collector sees it.
///
/// # Safety
/// The pool serves any request this size.
unsafe fn box_on_heap(repr: DynamicBoxRepr) -> *mut DynamicBoxRepr {
    // A string box carries a word after the header for its hash, zero
    // until something computes it.
    let size = if repr.tag == TypeTag::STRING.0 {
        std::mem::size_of::<DynamicBoxRepr>() + STRING_HASH_SIZE
    } else {
        std::mem::size_of::<DynamicBoxRepr>()
    };
    let p = crate::pool_alloc::zyntax_alloc(size) as *mut DynamicBoxRepr;
    p.write(repr);
    if size > std::mem::size_of::<DynamicBoxRepr>() {
        (p as *mut u8)
            .add(std::mem::size_of::<DynamicBoxRepr>())
            .write_bytes(0, STRING_HASH_SIZE);
    }
    p
}

/// Bytes after a string box's header for its hash.
const STRING_HASH_SIZE: usize = 8;

/// The hash a string box carries, zero while none has been computed.
///
/// # Safety
/// `boxed` must be a live string box.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zyntax_box_hash(boxed: *const DynamicBoxRepr) -> i64 {
    *((boxed as *const u8).add(std::mem::size_of::<DynamicBoxRepr>()) as *const i64)
}

/// Record the hash of a string box.
///
/// # Safety
/// As [`zyntax_box_hash`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zyntax_box_set_hash(boxed: *mut DynamicBoxRepr, hash: i64) {
    *((boxed as *mut u8).add(std::mem::size_of::<DynamicBoxRepr>()) as *mut i64) = hash;
}

/// A scalar payload on the program's heap.
///
/// # Safety
/// As [`box_on_heap`].
unsafe fn scalar_on_heap<T: Copy>(value: T) -> *mut u8 {
    let p = crate::pool_alloc::zyntax_alloc(std::mem::size_of::<T>().max(1)) as *mut T;
    p.write(value);
    p as *mut u8
}

/// Create a DynamicBox for an i32 value
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zyntax_box_i32(value: i32) -> *mut DynamicBoxRepr {
    box_on_heap(DynamicBoxRepr {
        tag: TypeTag::I32.0,
        size: 4,
        data: scalar_on_heap(value),
        dropper: Some(drop_box_scalar),
        display_fn: None,
    })
}

/// Create a DynamicBox for a character, given its number
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zyntax_box_char(value: i32) -> *mut DynamicBoxRepr {
    box_on_heap(DynamicBoxRepr {
        tag: TypeTag::CHAR.0,
        size: 4,
        data: scalar_on_heap(value),
        dropper: Some(drop_box_scalar),
        display_fn: None,
    })
}

/// Create a DynamicBox for an i64 value
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zyntax_box_i64(value: i64) -> *mut DynamicBoxRepr {
    box_on_heap(DynamicBoxRepr {
        tag: TypeTag::I64.0,
        size: 8,
        data: scalar_on_heap(value),
        dropper: Some(drop_box_scalar),
        display_fn: None,
    })
}

/// Create a DynamicBox for an f32 value
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zyntax_box_f32(value: f32) -> *mut DynamicBoxRepr {
    box_on_heap(DynamicBoxRepr {
        tag: TypeTag::F32.0,
        size: 4,
        data: scalar_on_heap(value),
        dropper: Some(drop_box_scalar),
        display_fn: None,
    })
}

/// Create a DynamicBox for an f64 value
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zyntax_box_f64(value: f64) -> *mut DynamicBoxRepr {
    box_on_heap(DynamicBoxRepr {
        tag: TypeTag::F64.0,
        size: 8,
        data: scalar_on_heap(value),
        dropper: Some(drop_box_scalar),
        display_fn: None,
    })
}

/// Create a DynamicBox for a bool value
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zyntax_box_bool(value: i32) -> *mut DynamicBoxRepr {
    box_on_heap(DynamicBoxRepr {
        tag: TypeTag::BOOL.0,
        size: 1,
        data: scalar_on_heap(value as u8),
        dropper: Some(drop_box_scalar),
        display_fn: None,
    })
}

/// Width of the length header `zyntax_box_opaque` puts in front of its
/// payload, and the alignment the payload therefore gets.
const OPAQUE_BOX_HEADER: usize = 8;

/// Create a DynamicBox holding a copy of `size` bytes read from `data`.
///
/// The scalar constructors each know the shape they box. This one does
/// not: it takes the bytes and the size, which is what lets a value of
/// a type declared in source (a struct the runtime has no Rust twin
/// for) cross into an `Any` slot. The copy is owned by the box, so the
/// original may be a stack slot that goes out of scope.
///
/// # Safety
/// `data` must point to at least `size` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zyntax_box_opaque(
    data: *const u8,
    size: u32,
    tag: u32,
) -> *mut DynamicBoxRepr {
    if data.is_null() || size == 0 {
        return std::ptr::null_mut();
    }
    // The dropper is handed the payload pointer and nothing else, so
    // the allocation carries its own length in a header. The header is
    // one max-align word wide, which also leaves the payload aligned
    // for whatever the boxed type needs.
    let base = crate::pool_alloc::zyntax_alloc(OPAQUE_BOX_HEADER + size as usize);
    if base.is_null() {
        return std::ptr::null_mut();
    }
    (base as *mut u64).write(size as u64);
    let copied = base.add(OPAQUE_BOX_HEADER);
    std::ptr::copy_nonoverlapping(data, copied, size as usize);
    box_on_heap(DynamicBoxRepr {
        tag,
        size,
        data: copied,
        dropper: Some(drop_box_opaque),
        display_fn: None,
    })
}

/// Box a string by reference. Strings are immutable and outlive the
/// box, so the box carries the pointer and owns nothing.
///
/// # Safety
/// `s` must be null or a live ZRTL string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zyntax_box_str(s: *mut u8) -> *mut DynamicBoxRepr {
    box_on_heap(DynamicBoxRepr {
        tag: TypeTag::STRING.0,
        size: std::mem::size_of::<*mut u8>() as u32,
        data: s,
        dropper: None,
        display_fn: None,
    })
}

/// Box a pointer by reference under a tag of the caller's choosing: the
/// box carries the pointer and owns nothing. For a frontend's own
/// heap types, whose tags it defines and reads back itself.
///
/// # Safety
/// `p` must stay valid for as long as the box is read.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zyntax_box_ptr(p: *mut u8, tag: u32) -> *mut DynamicBoxRepr {
    box_on_heap(DynamicBoxRepr {
        tag,
        size: std::mem::size_of::<*mut u8>() as u32,
        data: p,
        dropper: None,
        display_fn: None,
    })
}

/// Borrow the bytes a `zyntax_box_opaque` box holds.
///
/// The pointer stays owned by the box, so it is valid until the box is
/// freed, and reading a struct back out of an `Any` is a field read
/// through it rather than a copy.
///
/// # Safety
/// `boxed` must be null or a live box.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zyntax_box_get_opaque(boxed: *const DynamicBoxRepr) -> *mut u8 {
    if boxed.is_null() {
        return std::ptr::null_mut();
    }
    (*boxed).data
}

/// Free a DynamicBox created by zyntax_box_* functions.
///
/// The header goes back through the pool's release, which hands a block
/// it did not make to the system allocator: a box may have been made by
/// the runtime here (the system allocator), by a plugin through the SDK
/// (the same), or by compiled code through the allocation intrinsic
/// (the pool), and this is the one release all three reach.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zyntax_box_free(boxed: *mut DynamicBoxRepr) {
    if boxed.is_null() {
        return;
    }
    // The short-string table holds this box: the collector frees it.
    if (*boxed).tag == TypeTag::STRING.0
        && ::zrtl::string::is_cached_box(boxed as *const u8, (*boxed).data)
    {
        return;
    }
    if let Some(dropper) = (*boxed).dropper {
        if !(*boxed).data.is_null() {
            dropper((*boxed).data);
        }
    }
    crate::pool_alloc::zyntax_free(boxed as *mut u8);
}

/// Release a growable list's element storage and its header, both from
/// the allocation intrinsic, when the caller knows nothing else names
/// either.
///
/// # Safety
/// `list` must be null or the header of a live list no one reads again.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zyntax_list_free(list: *mut [usize; 3]) {
    if list.is_null() {
        return;
    }
    crate::pool_alloc::zyntax_free((*list)[0] as *mut u8);
    crate::pool_alloc::zyntax_free(list as *mut u8);
}

/// Get the value from a DynamicBox as i64
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zyntax_box_get_i64(boxed: *const DynamicBoxRepr) -> i64 {
    if boxed.is_null() || (*boxed).data.is_null() {
        return 0;
    }
    match (*boxed).size {
        1 => *((*boxed).data as *const i8) as i64,
        2 => *((*boxed).data as *const i16) as i64,
        4 => *((*boxed).data as *const i32) as i64,
        8 => *((*boxed).data as *const i64),
        _ => 0,
    }
}

/// Get the value from a DynamicBox as i32. Reads through the box's
/// `data` pointer using the recorded `size` so source values stored
/// as i8/i16 widen losslessly. Returns 0 on null box.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zyntax_box_get_i32(boxed: *const DynamicBoxRepr) -> i32 {
    if boxed.is_null() || (*boxed).data.is_null() {
        return 0;
    }
    match (*boxed).size {
        1 => *((*boxed).data as *const i8) as i32,
        2 => *((*boxed).data as *const i16) as i32,
        4 => *((*boxed).data as *const i32),
        8 if [TypeTag::I64.0, TypeTag::U64.0].contains(&(*boxed).tag) => {
            *((*boxed).data as *const i64) as i32
        }
        _ => 0,
    }
}

/// Get the value from a DynamicBox as f32. Source f64 narrows.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zyntax_box_get_f32(boxed: *const DynamicBoxRepr) -> f32 {
    if boxed.is_null() || (*boxed).data.is_null() {
        return 0.0;
    }
    match (*boxed).size {
        4 => *((*boxed).data as *const f32),
        8 => *((*boxed).data as *const f64) as f32,
        _ => 0.0,
    }
}

/// Get the value from a DynamicBox as f64. Source f32 widens.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zyntax_box_get_f64(boxed: *const DynamicBoxRepr) -> f64 {
    if boxed.is_null() || (*boxed).data.is_null() {
        return 0.0;
    }
    match (*boxed).size {
        4 => *((*boxed).data as *const f32) as f64,
        8 => *((*boxed).data as *const f64),
        _ => 0.0,
    }
}

/// The payload readers of a box the caller has already checked: the box
/// is not null, and its tag says its payload has the width read. Each is
/// the loads it names and nothing else, so the compiler replaces a call
/// to one with those loads (`boxes`); the symbols stand for the
/// paths that keep the call.
///
/// # Safety
/// `boxed` must be a live box whose payload is at least as wide as the
/// value read.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zyntax_box_data(boxed: *const DynamicBoxRepr) -> *mut u8 {
    (*boxed).data
}

/// See [`zyntax_box_data`]. The pointer a `zyntax_box_ptr` box holds:
/// the box does not own what it points at, so the result is not the
/// box's storage under another name and outlives the box.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zyntax_box_pointer(boxed: *const DynamicBoxRepr) -> *mut u8 {
    (*boxed).data
}

/// See [`zyntax_box_data`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zyntax_box_header_tag(boxed: *const DynamicBoxRepr) -> u32 {
    (*boxed).tag
}

/// See [`zyntax_box_data`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zyntax_box_payload_i64(boxed: *const DynamicBoxRepr) -> i64 {
    *((*boxed).data as *const i64)
}

/// See [`zyntax_box_data`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zyntax_box_payload_f64(boxed: *const DynamicBoxRepr) -> f64 {
    *((*boxed).data as *const f64)
}

/// See [`zyntax_box_data`]. A bool payload is one byte.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zyntax_box_payload_bool(boxed: *const DynamicBoxRepr) -> i32 {
    (*((*boxed).data as *const u8) != 0) as i32
}

/// Get the value from a DynamicBox as bool (returned as i32 for FFI).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zyntax_box_get_bool(boxed: *const DynamicBoxRepr) -> i32 {
    if boxed.is_null() || (*boxed).data.is_null() {
        return 0;
    }
    if (*boxed).size == 0 {
        return 0;
    }
    if *((*boxed).data as *const u8) != 0 {
        1
    } else {
        0
    }
}

/// Get the TypeTag from a DynamicBox
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zyntax_box_get_tag(boxed: *const DynamicBoxRepr) -> u32 {
    if boxed.is_null() {
        return TypeTag::VOID.0;
    }
    (*boxed).tag
}

/// Release a scalar payload the runtime put on the program's heap.
extern "C" fn drop_box_scalar(ptr: *mut u8) {
    unsafe { crate::pool_alloc::zyntax_free(ptr) }
}

/// Free a `zyntax_box_opaque` payload, which sits behind its length
/// header.
extern "C" fn drop_box_opaque(ptr: *mut u8) {
    if ptr.is_null() {
        return;
    }
    unsafe { crate::pool_alloc::zyntax_free(ptr.sub(OPAQUE_BOX_HEADER)) }
}

/// Get the TypeTag for a HIR type.
///
/// This is called at compile time (during lowering) to get the
/// ZRTL TypeTag for a given type.
pub fn type_tag_for_hir_type(ty: &crate::hir::HirType) -> TypeTag {
    use crate::hir::HirType;

    match ty {
        HirType::Void => TypeTag::VOID,
        HirType::Bool => TypeTag::BOOL,
        HirType::I8 => TypeTag::I8,
        HirType::I16 => TypeTag::I16,
        HirType::I32 => TypeTag::I32,
        HirType::I64 => TypeTag::I64,
        HirType::I128 => TypeTag::new(TypeCategory::Int, 0x10, TypeFlags::NONE), // 128-bit
        HirType::U8 => TypeTag::U8,
        HirType::U16 => TypeTag::U16,
        HirType::U32 => TypeTag::U32,
        HirType::U64 => TypeTag::U64,
        HirType::U128 => TypeTag::new(TypeCategory::UInt, 0x10, TypeFlags::NONE), // 128-bit
        HirType::F32 => TypeTag::F32,
        HirType::F64 => TypeTag::F64,
        // An address as a number marshals as the target's word.
        HirType::USize => {
            if crate::target_pointer_size() == 8 {
                TypeTag::U64
            } else {
                TypeTag::U32
            }
        }
        HirType::ISize => {
            if crate::target_pointer_size() == 8 {
                TypeTag::I64
            } else {
                TypeTag::I32
            }
        }
        HirType::Ptr(_) => TypeTag::new(TypeCategory::Pointer, 0, TypeFlags::NONE),
        HirType::Ref { .. } => TypeTag::new(TypeCategory::Pointer, 1, TypeFlags::NONE),
        HirType::Array(_, _) => TypeTag::new(TypeCategory::Array, 0, TypeFlags::NONE),
        HirType::Vector(_, _) => TypeTag::new(TypeCategory::Array, 1, TypeFlags::NONE), // SIMD vector
        HirType::Struct(_) => TypeTag::new(TypeCategory::Struct, 0, TypeFlags::NONE),
        HirType::Union(_) => TypeTag::new(TypeCategory::Union, 0, TypeFlags::NONE),
        HirType::Function(_) => TypeTag::new(TypeCategory::Function, 0, TypeFlags::NONE),
        HirType::Closure(_) => TypeTag::new(TypeCategory::Function, 1, TypeFlags::NONE), // Closure
        HirType::Opaque(type_name) => {
            let type_name_str = type_name.resolve_global().unwrap_or_default();
            TypeTag::new(
                TypeCategory::Opaque,
                stable_opaque_type_sub_id(&type_name_str),
                TypeFlags::NONE,
            )
        }
        HirType::ConstGeneric(_) => TypeTag::new(TypeCategory::Opaque, 1, TypeFlags::NONE),
        HirType::Generic(_) => TypeTag::new(TypeCategory::Custom, 0, TypeFlags::NONE),
        HirType::TraitObject { .. } => TypeTag::new(TypeCategory::TraitObject, 0, TypeFlags::NONE),
        HirType::Interface { .. } => TypeTag::new(TypeCategory::TraitObject, 1, TypeFlags::NONE),
        HirType::Promise(_) => TypeTag::new(TypeCategory::Opaque, 2, TypeFlags::NONE), // Promise
        HirType::Fiber(_) => TypeTag::new(TypeCategory::Opaque, 5, TypeFlags::NONE),   // Fiber
        HirType::AssociatedType { .. } => TypeTag::new(TypeCategory::Opaque, 3, TypeFlags::NONE), // Associated type
        HirType::Continuation { .. } => TypeTag::new(TypeCategory::Function, 2, TypeFlags::NONE), // Continuation
        HirType::EffectRow { .. } => TypeTag::new(TypeCategory::Opaque, 4, TypeFlags::NONE), // Effect row
    }
}

/// Return the list of `zyntax_box_*` runtime helpers as `(name, fn
/// pointer, arity)` triples. The runtime (BC interp + Cranelift JIT
/// + LLVM AOT) registers these by default so any module that
/// reaches the autobox / autounbox code paths in SSA lowering finds
/// the symbol resolved.
///
/// Mirrors the per-symbol `register_function_typed` shape that the
/// effect-runtime registration uses, but flat — the box helpers are
/// pure FFI with no effect bookkeeping needed.
pub fn box_runtime_symbols() -> Vec<(&'static str, *const u8, u8)> {
    vec![
        ("zyntax_box_i32", zyntax_box_i32 as *const u8, 1),
        ("zyntax_box_char", zyntax_box_char as *const u8, 1),
        ("zyntax_box_i64", zyntax_box_i64 as *const u8, 1),
        ("zyntax_box_f32", zyntax_box_f32 as *const u8, 1),
        ("zyntax_box_f64", zyntax_box_f64 as *const u8, 1),
        ("zyntax_box_bool", zyntax_box_bool as *const u8, 1),
        ("zyntax_box_str", zyntax_box_str as *const u8, 1),
        ("zyntax_box_ptr", zyntax_box_ptr as *const u8, 2),
        ("zyntax_box_opaque", zyntax_box_opaque as *const u8, 3),
        (
            "zyntax_box_get_opaque",
            zyntax_box_get_opaque as *const u8,
            1,
        ),
        ("zyntax_box_free", zyntax_box_free as *const u8, 1),
        ("zyntax_list_free", zyntax_list_free as *const u8, 1),
        ("zyntax_box_get_i32", zyntax_box_get_i32 as *const u8, 1),
        ("zyntax_box_get_i64", zyntax_box_get_i64 as *const u8, 1),
        ("zyntax_box_get_f32", zyntax_box_get_f32 as *const u8, 1),
        ("zyntax_box_get_f64", zyntax_box_get_f64 as *const u8, 1),
        ("zyntax_box_get_bool", zyntax_box_get_bool as *const u8, 1),
        ("zyntax_box_get_tag", zyntax_box_get_tag as *const u8, 1),
        ("zyntax_box_data", zyntax_box_data as *const u8, 1),
        ("zyntax_box_pointer", zyntax_box_pointer as *const u8, 1),
        (
            "zyntax_box_header_tag",
            zyntax_box_header_tag as *const u8,
            1,
        ),
        (
            "zyntax_box_payload_i64",
            zyntax_box_payload_i64 as *const u8,
            1,
        ),
        (
            "zyntax_box_payload_f64",
            zyntax_box_payload_f64 as *const u8,
            1,
        ),
        (
            "zyntax_box_payload_bool",
            zyntax_box_payload_bool as *const u8,
            1,
        ),
        ("zyntax_box_hash", zyntax_box_hash as *const u8, 1),
        ("zyntax_box_set_hash", zyntax_box_set_hash as *const u8, 2),
    ]
}

// ─────────────────────────────────────────────────────────────────
// First-class fiber runtime symbols.
//
// Scaffold stubs. Each `krio_fiber_*` symbol panics with
// `unimplemented!()` so that — until a backend impl is wired in —
// an accidentally-emitted fiber op fails loudly with a localised
// stack instead of running broken code.
//
// The eventual impls live behind a `FiberCfg` trait in the
// `krio_adapter` fiber backend; the function pointers below get
// swapped for the trait impl during runtime construction
// (mirroring how krio-async wires into runtime today). On
// platforms with no stack-switching support (browser wasm pre
// stack-switching proposal) the runtime can substitute a stackless
// emulation impl behind the same symbols.
//
// Signatures (the typed FFI marshalling path the BC interp now
// uses respects these):
//   krio_fiber_new(closure: *mut u8, stack_size: i64)
//       -> *mut FiberRepr
//   krio_fiber_resume(fiber: *mut FiberRepr) -> i64        (FiberStep tag)
//   krio_fiber_resume_with(fiber: *mut FiberRepr, value: i64)
//       -> i64                                              (FiberStep tag)
//   krio_fiber_yield(value: i64)
//   krio_fiber_take_input() -> i64
//   krio_fiber_transfer(target: *mut FiberRepr, value: i64) -> i64
//   krio_fiber_cancel(fiber: *mut FiberRepr)
//
// `FiberRepr` is opaque to the compiler; the runtime owns its
// layout. The HIR sees only `Ptr(Opaque("$Fiber"))`.
// ─────────────────────────────────────────────────────────────────

/// Opaque fiber handle. The runtime owns its layout; the compiler
/// only threads `*mut FiberRepr` through the HIR.
#[repr(C)]
pub struct FiberRepr {
    _opaque: [u8; 0],
}

/// Look up the installed fiber backend or panic with a descriptive
/// message. All `krio_fiber_*` extern stubs route through this
/// helper, so a runtime that didn't install a backend fails loudly at
/// the op site instead of silently corrupting state.
#[inline(always)]
fn fiber_backend() -> &'static dyn crate::fiber_backend::FiberCfg {
    crate::fiber_backend::installed_fiber_backend().expect(
        "fiber backend not installed — call `install_fiber_backend` (or a higher-\
         level installer like `register_fiber_runtime_symbols`) during runtime \
         construction before any fiber op runs",
    )
}

/// `krio_fiber_new` — construct a paused fiber backed by `closure`
/// with `stack_size` bytes of stack. Returns an opaque handle.
///
/// # Safety
/// `closure` must be a pointer the installed backend can interpret
/// (today: an `extern "C" fn()` pointer with no captured environment).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn krio_fiber_new(closure: *mut u8, stack_size: i64) -> *mut FiberRepr {
    fiber_backend().fiber_new(closure, stack_size)
}

/// `krio_fiber_resume` — drive `fiber` until its next yield or
/// completion. Returns a packed `FiberStep` (tag in the low
/// `FIBER_STEP_TAG_BITS`, yielded payload in the upper bits).
///
/// # Safety
/// `fiber` must be a handle returned by `krio_fiber_new` (or a
/// previous `krio_fiber_resume*`) that hasn't been moved between
/// threads.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn krio_fiber_resume(fiber: *mut FiberRepr) -> i64 {
    fiber_backend().fiber_resume(fiber)
}

/// `krio_fiber_resume_with` — bidirectional resume. Delivers
/// `value` to the suspended fiber as the result of its currently-
/// blocked `FiberYield`. Same packed return shape as
/// [`krio_fiber_resume`].
///
/// # Safety
/// Same as [`krio_fiber_resume`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn krio_fiber_resume_with(fiber: *mut FiberRepr, value: i64) -> i64 {
    fiber_backend().fiber_resume_with(fiber, value)
}

/// `krio_fiber_yield` — suspend the enclosing fiber, surfacing
/// `value` to whoever called the matching resume. Only valid from
/// inside a fiber body — the backend looks up the current fiber via
/// a thread-local.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn krio_fiber_yield(value: i64) {
    fiber_backend().fiber_yield(value)
}

/// `krio_fiber_new_with_env` — [`krio_fiber_new`] with an environment
/// pointer the body reads back through [`krio_fiber_env`].
///
/// # Safety
/// As [`krio_fiber_new`]; `env` is stored as an address only.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn krio_fiber_new_with_env(
    closure: *mut u8,
    env: *mut u8,
    stack_size: i64,
) -> *mut FiberRepr {
    fiber_backend().fiber_new_with_env(closure, env, stack_size)
}

/// `krio_fiber_env` — the environment of the fiber running now, null
/// outside any fiber or for one made without an environment.
#[unsafe(no_mangle)]
pub extern "C" fn krio_fiber_env() -> *mut u8 {
    fiber_backend().fiber_env()
}

/// `krio_fiber_yielded`: the word the fiber resumed last on this thread
/// yielded, whole; the packed step has room for 62 bits of it.
#[unsafe(no_mangle)]
pub extern "C" fn krio_fiber_yielded() -> i64 {
    fiber_backend().fiber_yielded()
}

/// `krio_fiber_take_input` — read and clear the scalar delivered by the most
/// recent bidirectional resume of the currently-running fiber.
///
/// This must be called from inside a fiber body after that body has previously
/// yielded and was resumed with [`krio_fiber_resume_with`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn krio_fiber_take_input() -> i64 {
    fiber_backend().fiber_take_input()
}

/// `krio_fiber_transfer` — symmetric switch. Abandons the caller
/// and transfers to `target` with `value`. Returns the value the
/// current fiber later receives when somebody transfers BACK to it.
///
/// # Safety
/// `target` must be a valid fiber handle on the calling thread.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn krio_fiber_transfer(target: *mut FiberRepr, value: i64) -> i64 {
    fiber_backend().fiber_transfer(target, value)
}

/// `krio_fiber_cancel` — cooperative cancel signal. Sets a flag
/// the fiber polls; the fiber is responsible for exiting cleanly.
/// No-op if already done or errored.
///
/// # Safety
/// `fiber` must be a valid handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn krio_fiber_cancel(fiber: *mut FiberRepr) {
    fiber_backend().fiber_cancel(fiber)
}

/// `krio_fiber_free` — release a fiber's backing storage (box +
/// mmap'd stack + guard page) and clear its per-fiber runtime state.
/// Emitted at the scope exit of a fiber that isn't moved out. The
/// handle is dangling afterwards.
///
/// # Safety
/// `fiber` must be a valid handle returned by `krio_fiber_new` that
/// hasn't already been freed; it must not be used after this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn krio_fiber_free(fiber: *mut FiberRepr) {
    fiber_backend().fiber_free(fiber)
}

/// `krio_fiber_abort_with` — Wren-style abort from inside the
/// fiber body. Stashes `(variant, payload)` and yields; the
/// caller's next `krio_fiber_resume` returns a step with
/// `FIBER_STEP_ERRORED` and the backend remembers the payload
/// for later `krio_fiber_take_error` retrieval. Only valid from
/// inside a running fiber.
///
/// `variant` is the `FiberError` enum tag:
///   * 1 = Message — `payload` is a `String` pointer
///   * 2 = Custom  — `payload` is a `DynamicBox` pointer
///
/// SSA-side dispatch picks the variant based on the argument
/// type at the call site.
#[unsafe(no_mangle)]
pub extern "C" fn krio_fiber_abort_with(variant: i64, payload: i64) {
    fiber_backend().fiber_abort_with(variant, payload)
}

/// `krio_fiber_take_error` — caller-side accessor. Reads the
/// error payload latched by a prior `krio_fiber_abort_with` on
/// `fiber`. Returns a packed i64:
///   * bit 0       — present flag (1 if errored, 0 otherwise)
///   * bits 1-2    — variant tag (1 = Message, 2 = Custom)
///   * bits 3-63   — payload pointer (sign-extended back via shr)
///
/// The slot is cleared on read so `f.error()` is idempotent and
/// the next call returns `None`.
///
/// # Safety
/// `fiber` must be a valid handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn krio_fiber_take_error(fiber: *mut FiberRepr) -> i64 {
    fiber_backend().fiber_take_error(fiber)
}

/// Return the list of `krio_fiber_*` runtime helpers as `(name, fn
/// pointer, arity)` triples. Same surface as
/// [`box_runtime_symbols`]; the runtime registers these
/// up-front so an HIR module that reaches a fiber op finds the
/// symbol resolved (and panics with a clear message if it actually
/// fires before the real backend is installed).
pub fn fiber_runtime_symbols() -> Vec<(&'static str, *const u8, u8)> {
    vec![
        ("krio_fiber_new", krio_fiber_new as *const u8, 2),
        (
            "krio_fiber_new_with_env",
            krio_fiber_new_with_env as *const u8,
            3,
        ),
        ("krio_fiber_env", krio_fiber_env as *const u8, 0),
        ("krio_fiber_yielded", krio_fiber_yielded as *const u8, 0),
        ("krio_fiber_resume", krio_fiber_resume as *const u8, 1),
        (
            "krio_fiber_resume_with",
            krio_fiber_resume_with as *const u8,
            2,
        ),
        ("krio_fiber_yield", krio_fiber_yield as *const u8, 1),
        (
            "krio_fiber_take_input",
            krio_fiber_take_input as *const u8,
            0,
        ),
        ("krio_fiber_transfer", krio_fiber_transfer as *const u8, 2),
        ("krio_fiber_cancel", krio_fiber_cancel as *const u8, 1),
        ("krio_fiber_free", krio_fiber_free as *const u8, 1),
        (
            "krio_fiber_abort_with",
            krio_fiber_abort_with as *const u8,
            2,
        ),
        (
            "krio_fiber_take_error",
            krio_fiber_take_error as *const u8,
            1,
        ),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_zrtl_symbol_layout() {
        // Verify C ABI compatibility
        // ZrtlSymbol now has 3 pointer-sized fields: name, ptr, sig
        assert_eq!(
            std::mem::size_of::<ZrtlSymbol>(),
            std::mem::size_of::<*const u8>() * 3
        );
    }

    #[test]
    fn test_zrtl_info_layout() {
        // Verify C ABI compatibility
        assert_eq!(
            std::mem::size_of::<ZrtlInfo>(),
            std::mem::size_of::<u32>() + std::mem::size_of::<*const u8>() + 4 // padding
        );
    }
}

// ── Data-parallel band dispatch ───────────────────────────────────
//
// Spreading a counted loop across cores is worth doing only where the
// iterations do not interfere, which the compiler decides
// (`parallel_safe`). This is the other half: given a range and a
// function that computes one band of it, run the bands on several
// threads and return when all have finished.
//
// The pool is created once and its workers live for the process. A
// dispatch hands each worker a band and waits. Work is claimed from a
// shared cursor rather than split into equal shares, because a machine
// with both fast and slow cores finishes an equal split at the pace of
// its slowest.
//
// **The blocking is load-bearing, not a simplification.** A captured
// environment is a stack slot: `CreateClosure` allocates one in the
// caller's frame and does not check whether it escapes. So an `env`
// handed to a worker is only valid while the caller is still in the
// frame that built it. Blocking is what makes that true. A dispatch
// that returned before its bands finished, or handed work to something
// detached, would give a worker a pointer into a frame that had gone.
// Anything of that shape has to wait for captured environments to be
// heap-allocated when they escape.

/// A band of a counted loop: `[lo, hi)`, plus whatever the body needs.
///
/// The pointer is opaque here. It addresses the caller's own storage,
/// which outlives the dispatch because the dispatch blocks.
pub type BandFn = unsafe extern "C" fn(lo: i64, hi: i64, env: *mut u8);

struct Job {
    band: BandFn,
    env: usize,
    cursor: AtomicI64,
    hi: i64,
    chunk: i64,
    /// The pool's threads the dispatch waits for.
    remaining: AtomicUsize,
}

// The env pointer is the caller's, and the caller is blocked for the
// whole dispatch, so every worker sees storage that cannot move.
unsafe impl Send for Job {}
unsafe impl Sync for Job {}

/// How long the dispatching thread watches for the last band before it
/// sleeps on it.
const STRAGGLER_SPINS: u32 = 20_000;

/// One turn of a wait loop.
///
/// The pause hint is issued only where it pays. On x86 a bare spin runs
/// the core at full power and machine-clears on the shared cell, so the
/// hint is worth its cost; on aarch64 the hint costs more in the hot
/// join than the spinning it moderates, and there is no thermal
/// pressure to trade against.
#[inline(always)]
fn relax() {
    #[cfg(target_arch = "x86_64")]
    std::hint::spin_loop();
}

/// Whether this thread is already inside a band.
///
/// A band that dispatches again would be asking the pool for threads
/// that are, in part, itself: it would wait for a job that only it can
/// take, and the dispatch would never complete. Nested work runs where
/// it is instead, which is the answer a pool with no idle thread would
/// give anyway.
thread_local! {
    static IN_BAND: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// A pool of threads that stay warm between dispatches.
///
/// Threads are created once and live for the process. A dispatch posts
/// one job to each and every thread claims bands from a shared cursor
/// until the range is gone, rather than each taking an equal share,
/// because a machine with fast and slow cores finishes an equal split
/// at the pace of its slowest.
///
/// Each thread has its own queue rather than all of them watching one
/// slot, and each sleeps on it rather than watching for work. Both of
/// those were tried the other way and measured, because a pool exists
/// to make handing work over cheap and there is no reading the answer
/// off the source.
///
/// One shared slot the threads raced for cost 123 microseconds a
/// dispatch against 48 for a queue each: nine threads waking to queue
/// behind one lock is worse than nine independent handoffs. Keeping
/// them awake instead, watching a cell of their own and yielding before
/// sleeping, was worse again and much less predictable: alternating
/// prebuilt binaries eight times gave a best of 92 against 34 here and
/// a worst of 1.7 milliseconds, because threads held awake for work
/// that has not arrived are threads competing with the one still doing
/// the work. A queued job also cannot be missed by a thread that had
/// not started yet, which a cell can.
///
/// **The blocking is load-bearing, not a simplification.** A captured
/// environment is a stack slot, so an `env` handed to a thread is only
/// valid while the caller is still in the frame that built it. Blocking
/// is what makes that true. A dispatch that returned before its bands
/// finished, or handed work to something detached, would give a thread
/// a pointer into a frame that had gone. Anything of that shape has to
/// wait for captured environments to be heap-allocated when they
/// escape.
///
/// A band runs program code, so it can start a collection, which waits
/// for every thread in the heap. An idle thread and a dispatching one
/// wait in blocking regions, so it does not wait for them. Under a host's
/// heap whose table has no slots for a wait there are no threads, and the
/// dispatching one runs the range: waiting for a band that collects, it
/// would hold that collection up.
pub struct BandPool {
    queues: Vec<std::sync::mpsc::Sender<Arc<Job>>>,
    done: Arc<(Mutex<()>, Condvar)>,
    workers: usize,
}

/// How many threads to run. One per core the machine reports, capped so
/// a very large machine does not pay more in dispatch than it saves.
fn worker_count() -> usize {
    if crate::host_heap::blocking_counts_as_running() {
        return 1;
    }
    std::env::var("ZYNTAX_PARALLEL_THREADS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .or_else(|| std::thread::available_parallelism().ok().map(|n| n.get()))
        .unwrap_or(4)
        .clamp(1, 32)
}

static POOL: OnceLock<BandPool> = OnceLock::new();

impl BandPool {
    /// The pool every dispatch uses. Built on first use.
    pub fn shared() -> &'static BandPool {
        POOL.get_or_init(BandPool::new)
    }

    fn new() -> BandPool {
        let workers = worker_count();
        let done = Arc::new((Mutex::new(()), Condvar::new()));
        let mut queues = Vec::with_capacity(workers.saturating_sub(1));
        for _ in 0..workers.saturating_sub(1) {
            let (send, recv) = std::sync::mpsc::channel::<Arc<Job>>();
            queues.push(send);
            let done = Arc::clone(&done);
            std::thread::spawn(move || {
                let _heap = crate::host_heap::ThreadGuard::enter();
                // Bands run program code, so a collection reads this
                // thread before its first job, not at its first allocation.
                crate::host_heap::attach();
                // No job is held across the wait, and a job's environment
                // is the dispatcher's to keep.
                while let Ok(job) = crate::host_heap::blocking(|| recv.recv()) {
                    run_bands(&job);
                    // The last thread out wakes whoever is waiting.
                    if job.remaining.fetch_sub(1, Ordering::AcqRel) == 1 {
                        let (lock, cv) = &*done;
                        let _g = lock.lock().unwrap_or_else(|e| e.into_inner());
                        cv.notify_all();
                    }
                }
            });
        }
        BandPool {
            queues,
            done,
            workers,
        }
    }

    /// How many threads take part, counting the one that dispatches.
    pub fn workers(&self) -> usize {
        self.workers
    }

    /// Run `band` over `[lo, hi)` across the pool, returning once every
    /// part of the range has been computed exactly once.
    ///
    /// `grain` is the smallest run of iterations worth handing to
    /// another thread, and it is the caller's to state because only the
    /// caller knows what one iteration costs. A thousand iterations of
    /// an elementwise pass are worth less than ten rows of a matrix
    /// multiply, and a number picked here would have to be wrong for
    /// one of them. Below twice the grain the whole range runs on this
    /// thread, so a loop too short to spread does not pay for threads
    /// it cannot use.
    ///
    /// # Safety
    /// `band` must be a valid function pointer, and `env` must stay
    /// valid for the call, which it does because this blocks.
    pub unsafe fn parallel_for(&self, lo: i64, hi: i64, grain: i64, band: BandFn, env: *mut u8) {
        let total = hi - lo;
        if total <= 0 {
            return;
        }
        let grain = grain.max(1);
        // Running where we are is right for three separate reasons: too
        // little work to share, nobody to share it with, or already
        // inside a band and so unable to wait on a thread that is
        // partly this one.
        if self.workers < 2 || total < grain * 2 || IN_BAND.with(|f| f.get()) {
            run_one(band, lo, hi, env);
            return;
        }

        // Bands smaller than the even split, so a thread that finishes
        // early takes more instead of idling. Below four iterations a
        // thread the range is in the regime where one iteration is
        // itself large: claim them singly so every thread gets one,
        // because the cursor traffic is nothing against the work and an
        // even split would hand the whole range to the first claimant.
        let claimants = self.workers as i64;
        let chunk = if total < claimants * 4 {
            1
        } else {
            (total / (claimants * 8)).max(8).min(total)
        };
        let job = Arc::new(Job {
            band,
            env: env as usize,
            cursor: AtomicI64::new(lo),
            hi,
            chunk,
            remaining: AtomicUsize::new(self.queues.len()),
        });
        for q in &self.queues {
            // A thread that has gone away leaves its share on the
            // cursor for the others, so a send failure is not fatal.
            let _ = q.send(Arc::clone(&job));
        }

        // The dispatching thread takes bands too rather than waiting
        // idle for threads it just woke.
        run_bands(&job);

        // By the time this thread runs out of bands to claim, what is
        // left is one straggler finishing the band it already has. That
        // is a short wait, and sleeping through it costs a pair of
        // context switches to save nothing, so look first.
        for _ in 0..STRAGGLER_SPINS {
            if job.remaining.load(Ordering::Acquire) == 0 {
                return;
            }
            relax();
        }
        // Past that the wait is no longer short, and holding a core to
        // watch for it would take one away from whoever is still
        // working. A thread that has not taken the job yet may be held by
        // a collection, which this one must not hold up in turn.
        let (lock, cv) = &*self.done;
        crate::host_heap::blocking(|| {
            let mut g = lock.lock().unwrap_or_else(|e| e.into_inner());
            while job.remaining.load(Ordering::Acquire) > 0 {
                g = cv.wait(g).unwrap_or_else(|e| e.into_inner());
            }
        });
    }
}

/// One band, with the flag that stops it dispatching again set for as
/// long as it runs.
fn run_one(band: BandFn, lo: i64, hi: i64, env: *mut u8) {
    let outer = IN_BAND.with(|f| f.replace(true));
    // Safety: the caller established that `band` and `env` are valid,
    // and the dispatch blocks for as long as any band can run.
    unsafe { band(lo, hi, env) };
    IN_BAND.with(|f| f.set(outer));
}

/// Claim bands from the shared cursor until the range is exhausted.
fn run_bands(job: &Job) {
    loop {
        let lo = job.cursor.fetch_add(job.chunk, Ordering::Relaxed);
        if lo >= job.hi {
            return;
        }
        let hi = (lo + job.chunk).min(job.hi);
        run_one(job.band, lo, hi, job.env as *mut u8);
    }
}

/// The dispatch a compiled loop calls.
///
/// # Safety
/// `band` must be a valid function pointer and `env` must remain valid
/// for the call, which it does because this blocks.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zyntax_parallel_for(
    lo: i64,
    hi: i64,
    grain: i64,
    band: BandFn,
    env: *mut u8,
) {
    BandPool::shared().parallel_for(lo, hi, grain, band, env)
}
