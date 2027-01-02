//! # High-level Intermediate Representation (HIR)
//!
//! Platform-agnostic IR that can be lowered to both Cranelift IR and LLVM IR.
//! This representation maintains high-level type information while being close
//! enough to machine semantics for efficient code generation.
//!
//! ## Design Goals
//!
//! - Compatible with both Cranelift and LLVM type systems
//! - Supports SSA form with explicit phi nodes
//! - Preserves type information for optimization
//! - Enables hot-reloading via function versioning
//! - Memory safe with explicit lifetime tracking

use indexmap::IndexMap;

/// The hasher of the HIR's id-keyed maps. Ids and type ids are small
/// integers: one multiply spreads them over the table, where SipHash
/// runs its full rounds; every pass looks blocks and values up by id.
pub type IdHasher = rustc_hash::FxBuildHasher;

/// An insertion-ordered map keyed by HIR ids, hashed by [`IdHasher`].
pub type IdMap<K, V> = IndexMap<K, V, IdHasher>;

/// A `HashMap` hashed by [`IdHasher`], for a pass's own id-keyed maps.
pub type IdHashMap<K, V> = std::collections::HashMap<K, V, IdHasher>;

/// A `HashSet` hashed by [`IdHasher`].
pub type IdHashSet<K> = std::collections::HashSet<K, IdHasher>;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};
use zyntax_typed_ast::{InternedString, Span, Type, TypeId};

/// Shared representation for `Type::Optional` in signatures and SSA values.
pub fn optional_type(payload: HirType) -> HirType {
    HirType::Union(Box::new(HirUnionType {
        name: None,
        variants: vec![
            HirUnionVariant {
                name: InternedString::new_global("None"),
                ty: HirType::Void,
                discriminant: 0,
            },
            HirUnionVariant {
                name: InternedString::new_global("Some"),
                ty: payload,
                discriminant: 1,
            },
        ],
        discriminant_type: Box::new(HirType::U32),
        is_c_union: false,
    }))
}

/// Shared representation for `Type::Result` in signatures and SSA values:
/// `Ok` is variant 0 and `Err` variant 1.
pub fn result_type(ok: HirType, err: HirType) -> HirType {
    HirType::Union(Box::new(HirUnionType {
        name: None,
        variants: vec![
            HirUnionVariant {
                name: InternedString::new_global("Ok"),
                ty: ok,
                discriminant: 0,
            },
            HirUnionVariant {
                name: InternedString::new_global("Err"),
                ty: err,
                discriminant: 1,
            },
        ],
        discriminant_type: Box::new(HirType::U32),
        is_c_union: false,
    }))
}

/// Stable names for the positional alternatives of an anonymous union.
pub fn union_variant_name(index: usize) -> InternedString {
    match index {
        0 => InternedString::new_global("Union0"),
        1 => InternedString::new_global("Union1"),
        2 => InternedString::new_global("Union2"),
        3 => InternedString::new_global("Union3"),
        _ => InternedString::new_global(&format!("Union{index}")),
    }
}

/// `Type::Union` uses the same tagged storage in signatures and SSA values.
pub fn anonymous_union_type(members: impl IntoIterator<Item = HirType>) -> HirType {
    HirType::Union(Box::new(HirUnionType {
        name: None,
        variants: members
            .into_iter()
            .enumerate()
            .map(|(index, ty)| HirUnionVariant {
                name: union_variant_name(index),
                ty,
                discriminant: index as u64,
            })
            .collect(),
        discriminant_type: Box::new(HirType::U32),
        is_c_union: false,
    }))
}

// ============================================================================
// Algebraic Effects - HIR Types
// ============================================================================

/// Effect declaration in HIR
///
/// Represents an algebraic effect with its operations.
/// Effects are compiled to handler dispatch mechanisms.
///
/// Example:
/// ```ignore
/// effect State<S> {
///     def get(): S
///     def put(s: S)
/// }
/// ```
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HirEffect {
    pub id: HirId,
    pub name: InternedString,
    pub type_params: Vec<HirTypeParam>,
    pub operations: Vec<HirEffectOp>,
}

/// Effect operation signature
///
/// Each operation can be performed within the effect's scope
/// and will be handled by the active handler.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HirEffectOp {
    pub id: HirId,
    pub name: InternedString,
    pub type_params: Vec<HirTypeParam>,
    pub params: Vec<HirParam>,
    pub return_type: HirType,
}

/// Effect handler definition in HIR
///
/// A handler provides implementations for all operations of an effect.
/// Handlers can be stateful (capturing variables from the enclosing scope).
///
/// Example:
/// ```ignore
/// handler StateHandler<S> for State<S> {
///     def get(): S { ... }
///     def put(s: S) { ... }
/// }
/// ```
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HirEffectHandler {
    pub id: HirId,
    pub name: InternedString,
    pub effect_id: HirId,
    pub type_params: Vec<HirTypeParam>,
    /// Handler state fields (captured from enclosing scope)
    pub state_fields: Vec<HirHandlerField>,
    /// Operation implementations
    pub implementations: Vec<HirEffectHandlerImpl>,
}

/// Field in a handler's state
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HirHandlerField {
    pub name: InternedString,
    pub ty: HirType,
}

/// Implementation of a single effect operation in a handler
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HirEffectHandlerImpl {
    pub op_name: InternedString,
    pub type_params: Vec<HirTypeParam>,
    pub params: Vec<HirParam>,
    pub return_type: HirType,
    /// Function body (basic blocks)
    pub entry_block: HirId,
    pub blocks: IndexMap<HirId, HirBlock>,
    /// Whether this handler uses the continuation (resumable)
    pub is_resumable: bool,
    /// Whether the op body suspends (awaits) — the handler is driven as a
    /// task and the performer parks until the handler resumes it.
    #[serde(default)]
    pub is_async: bool,
}

/// Lifetime identifier for memory safety tracking.
///
/// A dense 32-bit counter rather than a UUID, for the same reasons as
/// [`HirId`]: deterministic codegen across compiles and cheap hashing.
/// Sentinels `0` (static) and `u32::MAX` (anonymous) are reserved; the
/// monotonic counter starts at 1 and stops short of `u32::MAX`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct LifetimeId(u32);

static LIFETIME_ID_COUNTER: AtomicU32 = AtomicU32::new(1);

impl LifetimeId {
    pub fn new() -> Self {
        LifetimeId(LIFETIME_ID_COUNTER.fetch_add(1, Ordering::Relaxed))
    }

    /// Static lifetime (lives for the entire program)
    pub fn static_lifetime() -> Self {
        LifetimeId(0)
    }

    /// Anonymous lifetime (inferred)
    pub fn anonymous() -> Self {
        LifetimeId(u32::MAX)
    }
}

/// Lifetime parameter in HIR
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct HirLifetime {
    pub id: LifetimeId,
    pub name: Option<InternedString>,
    pub bounds: Vec<LifetimeBound>,
}

/// Lifetime bounds and constraints
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum LifetimeBound {
    /// 'a: 'b (lifetime 'a outlives lifetime 'b)
    Outlives(LifetimeId),
    /// Static lifetime bound
    Static,
}

impl HirLifetime {
    pub fn new(name: Option<InternedString>) -> Self {
        Self {
            id: LifetimeId::new(),
            name,
            bounds: Vec::new(),
        }
    }

    pub fn static_lifetime() -> Self {
        // For now, create a placeholder static lifetime name
        // TODO: Use proper string interning from arena
        Self {
            id: LifetimeId::static_lifetime(),
            name: None, // Use None for static lifetime until we have proper arena access
            bounds: vec![LifetimeBound::Static],
        }
    }

    pub fn anonymous() -> Self {
        Self {
            id: LifetimeId::anonymous(),
            name: None,
            bounds: Vec::new(),
        }
    }
}

/// Unique identifier for HIR entities.
///
/// A dense 32-bit counter rather than a UUID. Two reasons:
///
/// 1. **Determinism.** With a UUID source, every compile minted fresh
///    random IDs, which then participated in `IndexMap` iteration order
///    inside Cranelift codegen → different optimization decisions across
///    processes → wide spread in `exec_ms` for the same kernel.
///    A monotonic `AtomicU32` makes IDs reproducible across compiles.
/// 2. **Hash cost.** Hashing a `Uuid` runs SipHash13 over 16 bytes;
///    hashing a `u32` is essentially free. `HirId` is a hot HashMap key
///    throughout the compiler.
///
/// The counter starts at 1; `0` is reserved as a sentinel.
///
/// Ids are written out raw and read back shifted by the relocation
/// base in force on the reading thread (see [`HirId::relocated_by`]),
/// so a module lowered in another process lands above every id this
/// one has minted, and every reference inside it moves with it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize)]
pub struct HirId(u32);

static HIR_ID_COUNTER: AtomicU32 = AtomicU32::new(1);

thread_local! {
    static RELOCATION: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

impl<'de> serde::Deserialize<'de> for HirId {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(rename = "HirId")]
        struct Raw(u32);
        let Raw(raw) = Raw::deserialize(deserializer)?;
        Ok(HirId::relocate(raw))
    }
}

impl HirId {
    pub fn new() -> Self {
        HirId(HIR_ID_COUNTER.fetch_add(1, Ordering::Relaxed))
    }

    /// The id the counter would hand out next. Ids relocated above it
    /// cannot collide with anything minted so far.
    pub fn next_unminted() -> u32 {
        HIR_ID_COUNTER.load(Ordering::Relaxed)
    }

    /// Run `read` with every id it deserializes on this thread shifted
    /// up by `base`. The sentinel stays where it is.
    pub fn relocated_by<R>(base: u32, read: impl FnOnce() -> R) -> R {
        let previous = RELOCATION.replace(base);
        let out = read();
        RELOCATION.set(previous);
        out
    }

    fn relocate(raw: u32) -> Self {
        Self::shifted(raw, RELOCATION.get())
    }

    /// The id written as `raw`, shifted up by `base` as
    /// [`Self::relocated_by`] shifts one it reads.
    pub(crate) fn shifted(raw: u32, base: u32) -> Self {
        if raw == 0 {
            return HirId(0);
        }
        HirId(raw.saturating_add(base))
    }

    /// Construct a HirId from a raw u32. For deserialization /
    /// reconstruction paths (e.g. bytecode round-trip).
    pub fn from_raw(raw: u32) -> Self {
        HirId(raw)
    }

    /// Advance the global id counter so it is strictly greater than
    /// `raw`. Deserialization rebuilds ids via [`Self::from_raw`] without
    /// touching the counter; a subsequent [`Self::new`] could then hand
    /// back an id already present in the loaded module and, when inserted
    /// into a value/block map keyed by id, silently overwrite the
    /// existing entry (e.g. a pass minting a new value with the same id
    /// as a function parameter, dropping the parameter). Callers that
    /// load a module from bytes must call this with the module's maximum
    /// id to keep freshly minted ids collision-free.
    pub fn ensure_counter_above(raw: u32) {
        HIR_ID_COUNTER.fetch_max(raw.saturating_add(1), Ordering::Relaxed);
    }

    /// Get the underlying u32.
    pub fn as_u32(self) -> u32 {
        self.0
    }

    /// Stable string form of the id. Used as a stable string identifier
    /// where one is needed — e.g. encoding a cross-function reference
    /// into a wasm import name (`internal.<id>@<arity>`) so the host's
    /// per-import dispatcher can route the call back to the right HIR
    /// function.
    pub fn to_hex(&self) -> String {
        self.0.to_string()
    }

    /// 64-bit "closure handle" baked into JIT'd wasm modules. The
    /// WasmBackend's i64-funneled ABI carries one 64-bit value through
    /// each register; the u32 id fits trivially.
    pub fn to_handle_hash(&self) -> i64 {
        self.0 as i64
    }
}

/// HIR module representing a compilation unit
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HirModule {
    pub id: HirId,
    pub name: InternedString,
    pub functions: IdMap<HirId, HirFunction>,
    pub globals: IdMap<HirId, HirGlobal>,
    pub types: IdMap<TypeId, HirType>,
    pub imports: Vec<HirImport>,
    pub exports: Vec<HirExport>,
    /// Host-entered initialization functions in dependency order, before ordinary entry points.
    #[serde(default)]
    pub initializers: Vec<HirId>,
    /// Metadata for hot-reloading support
    pub version: u64,
    pub dependencies: HashSet<HirId>,
    /// Algebraic effect declarations
    pub effects: IdMap<HirId, HirEffect>,
    /// Effect handler definitions
    pub handlers: IdMap<HirId, HirEffectHandler>,
    /// Whether storage is released for this module across blocks and
    /// through returned storage, in addition to the release of a value
    /// that dies where it was made. For a language whose programs never
    /// release anything themselves; a program that does keeps this off,
    /// or its own release frees what was already freed.
    #[serde(default)]
    pub automatic_release: bool,
    /// Struct types whose every `*S` points at an object laid out as
    /// `S`, never at one of another type viewed through it: pointers to
    /// two different such types never name the same bytes. Filled from
    /// `LoweringConfig::exact_struct_types`.
    #[serde(default)]
    pub exact_struct_types: HashSet<TypeId>,
    /// Struct types whose every `*S` points at an object allocated on its
    /// own, never into a list's element storage. Filled from
    /// `LoweringConfig::object_struct_types`.
    #[serde(default)]
    pub object_struct_types: HashSet<TypeId>,
}

/// HIR function with CFG and SSA form
#[derive(Debug, Serialize, Deserialize)]
pub struct HirFunction {
    pub id: HirId,
    pub name: InternedString,
    pub signature: HirFunctionSignature,
    pub entry_block: HirId,
    pub blocks: IdMap<HirId, HirBlock>,
    pub locals: IdMap<HirId, HirLocal>,
    /// SSA values defined in this function
    pub values: IdMap<HirId, HirValue>,
    /// For hot-reloading: previous version of this function
    pub previous_version: Option<HirId>,
    pub is_external: bool,
    pub calling_convention: CallingConvention,
    pub attributes: FunctionAttributes,
    /// Override symbol name for linking (e.g., "$IO$println")
    pub link_name: Option<String>,
}

/// Function signature compatible with both backends
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HirFunctionSignature {
    pub params: Vec<HirParam>,
    pub returns: Vec<HirType>,
    pub type_params: Vec<HirTypeParam>,
    pub const_params: Vec<HirConstParam>,
    pub lifetime_params: Vec<HirLifetime>,
    pub is_variadic: bool,
    pub is_async: bool,
    /// `true` for `fiber def` functions. The lowering pass routes
    /// `yield expr` inside the body to `HirInstruction::FiberYield`
    /// instead of the compute-reduction yield-stack path; callers
    /// wrap invocations in `FiberNew`. Mutually exclusive with
    /// `is_async` — the grammar rejects `async fiber def` at parse.
    pub is_fiber: bool,
    /// Effects this function may perform (algebraic effects)
    pub effects: Vec<InternedString>,
    /// Whether this function is pure (no effects, no side effects)
    pub is_pure: bool,
}

/// Method signature for trait/interface methods
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct HirMethodSignature {
    pub name: InternedString,
    pub params: Vec<HirType>, // Parameter types only (no names/IDs)
    pub return_type: HirType,
    pub is_static: bool,
    pub is_async: bool,
}

/// Function parameter
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HirParam {
    pub id: HirId,
    pub name: InternedString,
    pub ty: HirType,
    pub attributes: ParamAttributes,
    /// What passing an argument here does to the caller's claim on it.
    #[serde(default)]
    pub ownership: ParamOwnership,
}

pub use zyntax_typed_ast::ParamOwnership;

/// Parameter attributes for ABI compatibility
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ParamAttributes {
    pub by_ref: bool,
    pub sret: bool, // Structure return
    pub zext: bool, // Zero extend
    pub sext: bool, // Sign extend
    pub noalias: bool,
    pub nonnull: bool,
    pub readonly: bool,
    /// Valid accesses through this pointer stay within allocated storage,
    /// disjoint from static global storage. Other pointers may still alias it.
    #[serde(default)]
    pub allocation_backed: bool,
    /// Runtime symbol that releases an owned value carried by this
    /// parameter when its HIR type does not encode that policy. OSR uses
    /// this for opaque scalar handles.
    #[serde(default)]
    pub release_symbol: Option<String>,
}

/// Basic block in SSA form
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HirBlock {
    pub id: HirId,
    pub label: Option<InternedString>,
    /// Phi nodes must come first
    pub phis: Vec<HirPhi>,
    /// Regular instructions
    pub instructions: Vec<HirInstruction>,
    /// Terminator instruction (must be last)
    pub terminator: HirTerminator,
    /// Dominance frontier for SSA construction
    pub dominance_frontier: HashSet<HirId>,
    pub predecessors: Vec<HirId>,
    pub successors: Vec<HirId>,
}

/// SSA phi node
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HirPhi {
    pub result: HirId,
    pub ty: HirType,
    pub incoming: Vec<(HirId, HirId)>, // (value, block)
}

/// HIR instruction - compatible with both backends
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum HirInstruction {
    /// Arithmetic operations
    Binary {
        op: BinaryOp,
        result: HirId,
        ty: HirType,
        left: HirId,
        right: HirId,
    },

    /// Unary operations
    Unary {
        op: UnaryOp,
        result: HirId,
        ty: HirType,
        operand: HirId,
    },

    /// Memory allocation
    Alloca {
        result: HirId,
        ty: HirType,
        count: Option<HirId>,
        align: u32,
    },

    /// Memory load
    Load {
        result: HirId,
        ty: HirType,
        ptr: HirId,
        align: u32,
        volatile: bool,
    },

    /// Memory store
    Store {
        value: HirId,
        ptr: HirId,
        align: u32,
        volatile: bool,
    },

    /// Get element pointer (GEP)
    GetElementPtr {
        result: HirId,
        ty: HirType,
        ptr: HirId,
        indices: Vec<HirId>,
    },

    /// Function call
    Call {
        result: Option<HirId>,
        callee: HirCallable,
        args: Vec<HirId>,
        /// Type arguments for generic function calls (e.g., `identity<i32>(42)`)
        type_args: Vec<HirType>,
        /// Const arguments for const generic calls (e.g., `array<i32, 5>()`)
        const_args: Vec<HirConstant>,
        is_tail: bool,
    },

    /// Indirect call through function pointer (for trait dispatch)
    IndirectCall {
        result: Option<HirId>,
        func_ptr: HirId,
        args: Vec<HirId>,
        return_ty: HirType,
    },

    /// Type cast
    Cast {
        op: CastOp,
        result: HirId,
        ty: HirType,
        operand: HirId,
    },

    /// Select (ternary conditional)
    Select {
        result: HirId,
        ty: HirType,
        condition: HirId,
        true_val: HirId,
        false_val: HirId,
    },

    /// Extract value from aggregate
    ExtractValue {
        result: HirId,
        ty: HirType,
        aggregate: HirId,
        indices: Vec<u32>,
    },

    /// Insert value into aggregate
    InsertValue {
        result: HirId,
        ty: HirType,
        aggregate: HirId,
        value: HirId,
        indices: Vec<u32>,
    },

    /// Atomic operations
    Atomic {
        op: AtomicOp,
        result: HirId,
        ty: HirType,
        ptr: HirId,
        value: Option<HirId>,
        ordering: AtomicOrdering,
    },

    /// Memory fence
    Fence { ordering: AtomicOrdering },

    /// Create a union value with specified variant
    CreateUnion {
        result: HirId,
        union_ty: HirType,
        variant_index: u32,
        value: HirId,
    },

    /// Get discriminant value from a union
    GetUnionDiscriminant { result: HirId, union_val: HirId },

    /// Extract value from union variant (unsafe - assumes correct variant)
    ExtractUnionValue {
        result: HirId,
        ty: HirType,
        union_val: HirId,
        variant_index: u32,
    },

    /// Create a trait object (fat pointer) with data and vtable pointers
    CreateTraitObject {
        result: HirId,
        trait_id: zyntax_typed_ast::TypeId,
        data_ptr: HirId,
        vtable_id: HirId, // Global vtable ID
    },

    /// Upcast a trait object to a super-trait
    ///
    /// Converts a trait object for SubTrait to a trait object for SuperTrait.
    /// Both trait objects share the same data pointer but have different vtables.
    ///
    /// Example: Shape: Drawable
    /// ```ignore
    /// let shape: dyn Shape = ...;
    /// let drawable: dyn Drawable = shape;  // Upcast
    /// ```
    ///
    /// Implementation:
    /// 1. Extract data pointer from sub-trait object (fat pointer field 0)
    /// 2. Load super-trait vtable for the same concrete type
    /// 3. Create new fat pointer { data_ptr, super_vtable_ptr }
    UpcastTraitObject {
        result: HirId,
        sub_trait_object: HirId, // Source fat pointer (dyn SubTrait)
        sub_trait_id: zyntax_typed_ast::TypeId,
        super_trait_id: zyntax_typed_ast::TypeId,
        super_vtable_id: HirId, // Global ID of super-trait vtable
    },

    /// Call a method on a trait object (dynamic dispatch)
    ///
    /// This performs the following operations:
    /// 1. Extract vtable pointer from trait object (fat pointer field 1)
    /// 2. Load function pointer from `vtable[method_index]`
    /// 3. Extract data pointer from trait object (fat pointer field 0)
    /// 4. Call function pointer with (self=data_ptr, ...args)
    TraitMethodCall {
        result: Option<HirId>,
        trait_object: HirId,            // Fat pointer { *data, *vtable }
        method_index: usize,            // Index into vtable
        method_sig: HirMethodSignature, // Method signature for type-safe call
        args: Vec<HirId>,               // Arguments (not including self)
        return_ty: HirType, // Redundant with method_sig.return_type but kept for backward compat
    },

    /// Create a closure with captured values
    CreateClosure {
        result: HirId,
        closure_ty: HirType,
        function: HirId,      // Function that implements the closure
        captures: Vec<HirId>, // Values to capture
    },

    /// Call a closure
    CallClosure {
        result: Option<HirId>,
        closure: HirId,
        args: Vec<HirId>,
    },

    /// Create a reference with lifetime tracking
    CreateRef {
        result: HirId,
        value: HirId,
        lifetime: HirLifetime,
        mutable: bool,
    },

    /// Dereference a reference
    Deref {
        result: HirId,
        ty: HirType,
        reference: HirId,
    },

    /// Move a value (transfer ownership)
    Move {
        result: HirId,
        ty: HirType,
        source: HirId,
    },

    /// Copy a value (for Copy types)
    Copy {
        result: HirId,
        ty: HirType,
        source: HirId,
    },

    /// Begin a lifetime scope
    BeginLifetime { lifetime: HirLifetime },

    /// End a lifetime scope
    EndLifetime { lifetime: HirLifetime },

    /// Assert that a lifetime outlives another
    LifetimeConstraint {
        longer: HirLifetime,
        shorter: HirLifetime,
    },

    // ========================================================================
    // Algebraic Effects Instructions
    // ========================================================================
    /// Perform an effect operation
    ///
    /// Invokes an effect operation, which will be handled by the nearest
    /// enclosing handler for this effect. The handler may resume the
    /// computation or abort it.
    ///
    /// Example:
    /// ```ignore
    /// let value = perform State.get()  // Perform 'get' operation on State effect
    /// ```
    PerformEffect {
        result: Option<HirId>,
        /// Effect being performed
        effect_id: HirId,
        /// Operation name within the effect
        op_name: InternedString,
        /// Arguments to the operation
        args: Vec<HirId>,
        /// Return type of the operation
        return_ty: HirType,
    },

    /// Install an effect handler for a computation
    ///
    /// Wraps the computation in `body_block` with the given handler.
    /// When effect operations are performed in the body, they will be
    /// dispatched to this handler.
    ///
    /// For non-resumable handlers, this can be compiled to simple inlining.
    /// For resumable handlers, this requires CPS transformation or
    /// continuation capture.
    HandleEffect {
        result: Option<HirId>,
        /// The handler to install
        handler_id: HirId,
        /// Handler state (captured variables)
        handler_state: Vec<HirId>,
        /// The computation to wrap
        body_block: HirId,
        /// Block to continue to after the handled computation completes
        continuation_block: HirId,
        /// Return type of the handled computation
        return_ty: HirType,
    },

    /// Resume a suspended computation (continuation)
    ///
    /// Used in effect handler implementations to resume the computation
    /// that performed the effect operation. The value is passed to the
    /// effect operation's result.
    ///
    /// Example:
    /// ```ignore
    /// handler StateHandler for State<S> {
    ///     def get(): S {
    ///         resume(self.state)  // Resume with current state
    ///     }
    /// }
    /// ```
    Resume {
        /// Value to pass to the effect operation's result
        value: HirId,
        /// The continuation to resume
        continuation: HirId,
    },

    /// Abort the current effect handler scope
    ///
    /// Used in effect handlers to abort the computation without resuming.
    /// The value becomes the result of the HandleEffect instruction.
    AbortEffect {
        /// Value to return from the handler
        value: HirId,
        /// The handler scope being aborted
        handler_scope: HirId,
    },

    /// Capture the current continuation
    ///
    /// Creates a reified continuation that can be stored and resumed later.
    /// Used for multi-shot effects (where a handler may resume multiple times).
    CaptureContinuation {
        result: HirId,
        /// Type of value the continuation expects when resumed
        resume_ty: HirType,
    },

    // ========================================================================
    // SIMD / Vector Instructions
    // ========================================================================
    /// Broadcast a scalar value to all lanes of a SIMD vector.
    ///
    /// `ty` must be `HirType::Vector(elem_ty, lanes)`.
    /// `scalar` must be a value of type `elem_ty`.
    VectorSplat {
        result: HirId,
        ty: HirType,
        scalar: HirId,
    },

    /// Extract a single lane from a SIMD vector register to a scalar.
    ///
    /// `ty` is the scalar element type (output).
    /// `lane` must be less than the vector's lane count.
    VectorExtractLane {
        result: HirId,
        ty: HirType,
        vector: HirId,
        lane: u8,
    },

    /// Insert a scalar into a specific lane of a SIMD vector.
    ///
    /// `ty` must be `HirType::Vector(elem_ty, lanes)` (output type).
    /// `scalar` must match the element type of `vector`.
    VectorInsertLane {
        result: HirId,
        ty: HirType,
        vector: HirId,
        scalar: HirId,
        lane: u8,
    },

    /// Reduce all lanes of a SIMD vector to a single scalar using a
    /// commutative binary operation.
    ///
    /// `ty` is the scalar output type (element type of `vector`).
    /// Supported ops: Add, Sub, FAdd, FSub — only Add and FAdd make sense
    /// semantically for reductions; Sub/FSub reduce left-to-right.
    VectorHorizontalReduce {
        result: HirId,
        ty: HirType,
        vector: HirId,
        op: BinaryOp,
    },

    /// Load a SIMD vector from a memory pointer.
    ///
    /// `ty` must be `HirType::Vector(elem_ty, lanes)`.
    /// `ptr` must point to the first element (element type, not vector type).
    /// Loads `lanes` contiguous elements starting at `ptr`.
    VectorLoad {
        result: HirId,
        ty: HirType,
        ptr: HirId,
        align: u32,
    },

    /// Store a SIMD vector to a memory pointer.
    ///
    /// `value` must have type `HirType::Vector(elem_ty, lanes)`.
    /// `ptr` must point to the first element (element type, not vector type).
    /// Stores `lanes` contiguous elements starting at `ptr`.
    VectorStore {
        value: HirId,
        ptr: HirId,
        align: u32,
    },

    /// Element-wise SIMD unary op (sqrt/abs/neg/ceil/floor/trunc/round).
    ///
    /// `ty` must be `HirType::Vector(elem_ty, lanes)` — the operand and result
    /// type. Float lanes only.
    VectorUnaryOp {
        result: HirId,
        ty: HirType,
        op: VectorUnaryKind,
        operand: HirId,
    },

    /// Element-wise SIMD min/max.
    ///
    /// `ty` must be `HirType::Vector(elem_ty, lanes)`. `left`/`right` share it.
    VectorMinMax {
        result: HirId,
        ty: HirType,
        op: VectorMinMaxKind,
        left: HirId,
        right: HirId,
    },

    /// Fused widening dot-accumulate: `result = acc + dot(a, b)`.
    ///
    /// The hardware primitive behind the quantised hot path: 16 `i8` lanes in
    /// each of `a`/`b` are (widening-) multiplied and pairwise-summed into 4
    /// `i32` lanes, added to the `i32x4` accumulator `acc`. Lowers to AArch64
    /// `SDOT`/`USDOT` / x86 VNNI `VPDPBUSD` / wasm `i32x4.dot_i8x16`, with a
    /// widen→mul→pairwise-add fallback where the fused instruction is absent.
    ///
    /// `acc` is `Vector(I32, 4)`; `a`/`b` are `Vector(I8, 16)`; `result` is
    /// `Vector(I32, 4)`. `rhs_unsigned` selects the signed×unsigned kernel
    /// (VPDPBUSD/USDOT); `rhs_i7` opts into the relaxed 7-bit dot on targets
    /// that offer it.
    VectorDot {
        result: HirId,
        acc: HirId,
        a: HirId,
        b: HirId,
        rhs_i7: bool,
        rhs_unsigned: bool,
    },

    /// Save an SSA value into the async state machine's frame at a
    /// fixed slot index. Emitted by `krio_adapter` before a yielding
    /// `Return` so the value can be reloaded on resume.
    ///
    /// `frame` is the future-struct pointer (the poll fn's `self`
    /// argument). `slot` is the slot index krio's transform allocates
    /// — one slot per unique live-across-suspension SSA value, sized
    /// for an i64 (values are bit-cast through i64; matches the OSR
    /// helper ABI).
    AsyncSaveSlot {
        frame: HirId,
        slot: u32,
        value: HirId,
    },

    /// Reload an SSA value from the async state machine's frame at a
    /// fixed slot index. Emitted at the start of each resume entry
    /// block. `result` is a fresh SSA value of `ty`; the krio_adapter
    /// rewrites downstream uses of the original (saved) value to use
    /// `result` after the load.
    AsyncLoadSlot {
        result: HirId,
        ty: HirType,
        frame: HirId,
        slot: u32,
    },

    // ─────────────────────────────────────────────────────────────
    // First-class fibers.
    //
    // Six ops that form the cross-frontend, cross-backend contract
    // for stackful coroutines. Frontend syntax (`fiber def` in one
    // DSL, `coro fn` in another) lowers to these; backend impls
    // (native fiber runtime / wasm stack-switching proposal /
    // stackless-emulation fallback) all see the same opcode set
    // behind a common runtime trait.
    //
    // The HIR carries the abstraction so the choice of stackful vs
    // stackless lives at the lowering pass, not at the frontend.
    // ─────────────────────────────────────────────────────────────
    /// Construct a paused fiber from a typed function reference.
    ///
    /// `closure` is the fiber body — an SSA value holding a callable
    /// handle (function pointer, closure struct ptr, or capture-env
    /// box, depending on backend). `stack_size` is the initial
    /// per-fiber stack allocation in bytes; backends may round up to
    /// platform page size. `result` is a `Ptr(Opaque("$Fiber"))` —
    /// the opaque handle the rest of the fiber ops thread through.
    /// `environment` is the block the body reads its arguments from.
    ///
    /// Lowers to `krio_fiber_new` on native, `cont.new` on wasm
    /// stack-switching, or a state-machine lift on stackless.
    FiberNew {
        result: HirId,
        ty: HirType,
        closure: HirId,
        stack_size: HirId,
        environment: Option<HirId>,
    },

    /// Drive a paused fiber until its next yield or completion.
    ///
    /// `fiber` is the opaque handle returned by `FiberNew` (or
    /// rebound by a prior `FiberResume*`). `result` is a tagged-union
    /// value the backend marshals into the frontend's `FiberStep<T>`
    /// shape — `Yielded(value)` / `Done(return)` / `Errored(e)`.
    ///
    /// Lowers to `krio_fiber_resume` / `resume` / state-machine
    /// dispatch poll respectively.
    FiberResume {
        result: HirId,
        ty: HirType,
        fiber: HirId,
    },

    /// Resume a fiber, delivering a value to it as the result of
    /// its currently-blocked `FiberYield`. The bidirectional form —
    /// what `let r = yield expr` (expression-position yield) lowers
    /// the receiving half to.
    FiberResumeWith {
        result: HirId,
        ty: HirType,
        fiber: HirId,
        value: HirId,
    },

    /// Suspend the enclosing fiber, surfacing `value` to whoever
    /// called the matching `FiberResume*`. Only valid inside a
    /// fiber body. No `result` — the receive half of a bidirectional
    /// yield is wired by the frontend lowering as a separate
    /// `take_input`-style op or as a follow-on `Load` from a slot.
    FiberYield { value: HirId },

    /// Symmetric switch — abandon the caller and transfer to a peer
    /// fiber with `value`. The current fiber's continuation is left
    /// suspended; the peer's matching yield receives `value` and the
    /// peer resumes. `result` is the value the current fiber will
    /// see when somebody later transfers BACK to it.
    ///
    /// Not yet implemented in any backend — the HIR op exists so
    /// frontends can target it now and the runtime impls can land
    /// progressively. krio-fiber needs symmetric transfer added
    /// upstream; wasm stack-switching has `resume` + `cont.bind`
    /// that compose into the equivalent shape.
    FiberTransfer {
        result: HirId,
        ty: HirType,
        target: HirId,
        value: HirId,
    },

    /// Cooperative cancel signal. Sets a flag the fiber polls via
    /// the runtime helper (`is_cancelled` / `should_yield_early`);
    /// the fiber is responsible for checking and exiting cleanly.
    /// No-op if the fiber is already `Done` or `Errored`.
    FiberCancel { fiber: HirId },

    /// Free a fiber's backing storage (its `Box<Fiber>` + mmap'd
    /// stack + guard page) and clear any per-fiber runtime state
    /// keyed by its handle. Emitted at the scope exit of a
    /// `Type::Fiber` binding that is not moved out. Lowered to
    /// `krio_fiber_free`.
    FiberDrop { fiber: HirId },
}

/// Block terminator instructions
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum HirTerminator {
    /// Return from function
    Return { values: Vec<HirId> },

    /// Unconditional branch
    Branch { target: HirId },

    /// Conditional branch
    CondBranch {
        condition: HirId,
        true_target: HirId,
        false_target: HirId,
    },

    /// Multi-way branch (switch)
    Switch {
        value: HirId,
        default: HirId,
        cases: Vec<(HirConstant, HirId)>,
    },

    /// Unreachable code
    Unreachable,

    /// Exception handling
    Invoke {
        callee: HirCallable,
        args: Vec<HirId>,
        normal: HirId,
        unwind: HirId,
    },

    /// Pattern match on a value
    PatternMatch {
        value: HirId,
        patterns: Vec<HirPattern>,
        default: Option<HirId>,
    },
}

impl HirInstruction {
    /// Replace uses of old values with new values according to the replacement map
    pub fn replace_uses<S: std::hash::BuildHasher>(
        &mut self,
        replacements: &IndexMap<HirId, HirId, S>,
    ) {
        fn replace<S: std::hash::BuildHasher>(id: &mut HirId, map: &IndexMap<HirId, HirId, S>) {
            if let Some(&new_id) = map.get(id) {
                *id = new_id;
            }
        }

        match self {
            HirInstruction::Binary { left, right, .. } => {
                replace(left, replacements);
                replace(right, replacements);
            }
            HirInstruction::Unary { operand, .. } => {
                replace(operand, replacements);
            }
            HirInstruction::Alloca { count, .. } => {
                if let Some(c) = count {
                    replace(c, replacements);
                }
            }
            HirInstruction::Load { ptr, .. } => {
                replace(ptr, replacements);
            }
            HirInstruction::Store { value, ptr, .. } => {
                replace(value, replacements);
                replace(ptr, replacements);
            }
            HirInstruction::GetElementPtr { ptr, indices, .. } => {
                replace(ptr, replacements);
                for idx in indices {
                    replace(idx, replacements);
                }
            }
            HirInstruction::Call { callee, args, .. } => {
                // A callee reached through a pointer is an operand like
                // any other.
                if let HirCallable::Indirect(target) = callee {
                    replace(target, replacements);
                }
                for arg in args {
                    replace(arg, replacements);
                }
            }
            HirInstruction::IndirectCall { func_ptr, args, .. } => {
                replace(func_ptr, replacements);
                for arg in args {
                    replace(arg, replacements);
                }
            }
            HirInstruction::Cast { operand, .. } => {
                replace(operand, replacements);
            }
            HirInstruction::Select {
                condition,
                true_val,
                false_val,
                ..
            } => {
                replace(condition, replacements);
                replace(true_val, replacements);
                replace(false_val, replacements);
            }
            HirInstruction::ExtractValue { aggregate, .. } => {
                replace(aggregate, replacements);
            }
            HirInstruction::InsertValue {
                aggregate, value, ..
            } => {
                replace(aggregate, replacements);
                replace(value, replacements);
            }
            HirInstruction::Atomic { ptr, value, .. } => {
                replace(ptr, replacements);
                if let Some(v) = value {
                    replace(v, replacements);
                }
            }
            HirInstruction::Fence { .. } => {}
            HirInstruction::CreateUnion { value, .. } => {
                replace(value, replacements);
            }
            HirInstruction::GetUnionDiscriminant { union_val, .. } => {
                replace(union_val, replacements);
            }
            HirInstruction::ExtractUnionValue { union_val, .. } => {
                replace(union_val, replacements);
            }
            HirInstruction::CreateTraitObject {
                data_ptr,
                vtable_id,
                ..
            } => {
                replace(data_ptr, replacements);
                replace(vtable_id, replacements);
            }
            HirInstruction::UpcastTraitObject {
                sub_trait_object,
                super_vtable_id,
                ..
            } => {
                replace(sub_trait_object, replacements);
                replace(super_vtable_id, replacements);
            }
            HirInstruction::TraitMethodCall {
                trait_object, args, ..
            } => {
                replace(trait_object, replacements);
                for arg in args {
                    replace(arg, replacements);
                }
            }
            HirInstruction::CreateClosure {
                function, captures, ..
            } => {
                replace(function, replacements);
                for cap in captures {
                    replace(cap, replacements);
                }
            }
            HirInstruction::CallClosure { closure, args, .. } => {
                replace(closure, replacements);
                for arg in args {
                    replace(arg, replacements);
                }
            }
            HirInstruction::CreateRef { value, .. } => {
                replace(value, replacements);
            }
            HirInstruction::Deref { reference, .. } => {
                replace(reference, replacements);
            }
            HirInstruction::Move { source, .. } => {
                replace(source, replacements);
            }
            HirInstruction::Copy { source, .. } => {
                replace(source, replacements);
            }
            HirInstruction::BeginLifetime { .. }
            | HirInstruction::EndLifetime { .. }
            | HirInstruction::LifetimeConstraint { .. } => {}
            // Algebraic effects
            HirInstruction::PerformEffect {
                effect_id, args, ..
            } => {
                replace(effect_id, replacements);
                for arg in args {
                    replace(arg, replacements);
                }
            }
            HirInstruction::HandleEffect {
                handler_id,
                handler_state,
                body_block,
                continuation_block,
                ..
            } => {
                replace(handler_id, replacements);
                for s in handler_state {
                    replace(s, replacements);
                }
                replace(body_block, replacements);
                replace(continuation_block, replacements);
            }
            HirInstruction::Resume {
                value,
                continuation,
            } => {
                replace(value, replacements);
                replace(continuation, replacements);
            }
            HirInstruction::AbortEffect {
                value,
                handler_scope,
            } => {
                replace(value, replacements);
                replace(handler_scope, replacements);
            }
            HirInstruction::CaptureContinuation { .. } => {}
            // SIMD instructions
            HirInstruction::VectorSplat { scalar, .. } => {
                replace(scalar, replacements);
            }
            HirInstruction::VectorExtractLane { vector, .. } => {
                replace(vector, replacements);
            }
            HirInstruction::VectorInsertLane { vector, scalar, .. } => {
                replace(vector, replacements);
                replace(scalar, replacements);
            }
            HirInstruction::VectorHorizontalReduce { vector, .. } => {
                replace(vector, replacements);
            }
            HirInstruction::VectorLoad { ptr, .. } => {
                replace(ptr, replacements);
            }
            HirInstruction::VectorStore { value, ptr, .. } => {
                replace(value, replacements);
                replace(ptr, replacements);
            }
            HirInstruction::VectorUnaryOp { operand, .. } => {
                replace(operand, replacements);
            }
            HirInstruction::VectorMinMax { left, right, .. } => {
                replace(left, replacements);
                replace(right, replacements);
            }
            HirInstruction::VectorDot { acc, a, b, .. } => {
                replace(acc, replacements);
                replace(a, replacements);
                replace(b, replacements);
            }
            HirInstruction::AsyncSaveSlot { frame, value, .. } => {
                replace(frame, replacements);
                replace(value, replacements);
            }
            HirInstruction::AsyncLoadSlot { frame, .. } => {
                replace(frame, replacements);
            }
            HirInstruction::FiberNew {
                closure,
                stack_size,
                environment,
                ..
            } => {
                replace(closure, replacements);
                replace(stack_size, replacements);
                if let Some(environment) = environment {
                    replace(environment, replacements);
                }
            }
            HirInstruction::FiberResume { fiber, .. } => {
                replace(fiber, replacements);
            }
            HirInstruction::FiberResumeWith { fiber, value, .. } => {
                replace(fiber, replacements);
                replace(value, replacements);
            }
            HirInstruction::FiberYield { value } => {
                replace(value, replacements);
            }
            HirInstruction::FiberTransfer { target, value, .. } => {
                replace(target, replacements);
                replace(value, replacements);
            }
            HirInstruction::FiberCancel { fiber } => {
                replace(fiber, replacements);
            }
            HirInstruction::FiberDrop { fiber } => {
                replace(fiber, replacements);
            }
        }
    }

    /// The value this instruction defines, if it defines one.
    ///
    /// The counterpart to [`HirInstruction::operands`], and kept beside
    /// it: a pass walking from operands to results needs both, and a
    /// variant added to one without the other is the kind of hole that
    /// reads as a missing use rather than as a missing arm.
    pub fn result_id(&self) -> Option<HirId> {
        match self {
            HirInstruction::Binary { result, .. } => Some(*result),
            HirInstruction::Unary { result, .. } => Some(*result),
            HirInstruction::Alloca { result, .. } => Some(*result),
            HirInstruction::Load { result, .. } => Some(*result),
            HirInstruction::GetElementPtr { result, .. } => Some(*result),
            HirInstruction::Cast { result, .. } => Some(*result),
            HirInstruction::Select { result, .. } => Some(*result),
            HirInstruction::ExtractValue { result, .. } => Some(*result),
            HirInstruction::InsertValue { result, .. } => Some(*result),
            HirInstruction::Atomic { result, .. } => Some(*result),
            HirInstruction::CreateUnion { result, .. } => Some(*result),
            HirInstruction::GetUnionDiscriminant { result, .. } => Some(*result),
            HirInstruction::ExtractUnionValue { result, .. } => Some(*result),
            HirInstruction::CreateTraitObject { result, .. } => Some(*result),
            HirInstruction::UpcastTraitObject { result, .. } => Some(*result),
            HirInstruction::CreateClosure { result, .. } => Some(*result),
            HirInstruction::CreateRef { result, .. } => Some(*result),
            HirInstruction::Deref { result, .. } => Some(*result),
            HirInstruction::Move { result, .. } => Some(*result),
            HirInstruction::Copy { result, .. } => Some(*result),
            HirInstruction::CaptureContinuation { result, .. } => Some(*result),
            HirInstruction::VectorSplat { result, .. } => Some(*result),
            HirInstruction::VectorExtractLane { result, .. } => Some(*result),
            HirInstruction::VectorInsertLane { result, .. } => Some(*result),
            HirInstruction::VectorHorizontalReduce { result, .. } => Some(*result),
            HirInstruction::VectorLoad { result, .. } => Some(*result),
            HirInstruction::VectorUnaryOp { result, .. } => Some(*result),
            HirInstruction::VectorMinMax { result, .. } => Some(*result),
            HirInstruction::VectorDot { result, .. } => Some(*result),
            HirInstruction::AsyncLoadSlot { result, .. } => Some(*result),
            HirInstruction::FiberNew { result, .. } => Some(*result),
            HirInstruction::FiberResume { result, .. } => Some(*result),
            HirInstruction::FiberResumeWith { result, .. } => Some(*result),
            HirInstruction::FiberTransfer { result, .. } => Some(*result),
            HirInstruction::Call { result, .. } => *result,
            HirInstruction::IndirectCall { result, .. } => *result,
            HirInstruction::TraitMethodCall { result, .. } => *result,
            HirInstruction::CallClosure { result, .. } => *result,
            HirInstruction::PerformEffect { result, .. } => *result,
            HirInstruction::HandleEffect { result, .. } => *result,
            _ => None,
        }
    }

    /// The value this instruction defines, to rename in place. Covers
    /// exactly the variants [`HirInstruction::result_id`] does.
    pub fn result_id_mut(&mut self) -> Option<&mut HirId> {
        match self {
            HirInstruction::Binary { result, .. }
            | HirInstruction::Unary { result, .. }
            | HirInstruction::Alloca { result, .. }
            | HirInstruction::Load { result, .. }
            | HirInstruction::GetElementPtr { result, .. }
            | HirInstruction::Cast { result, .. }
            | HirInstruction::Select { result, .. }
            | HirInstruction::ExtractValue { result, .. }
            | HirInstruction::InsertValue { result, .. }
            | HirInstruction::Atomic { result, .. }
            | HirInstruction::CreateUnion { result, .. }
            | HirInstruction::GetUnionDiscriminant { result, .. }
            | HirInstruction::ExtractUnionValue { result, .. }
            | HirInstruction::CreateTraitObject { result, .. }
            | HirInstruction::UpcastTraitObject { result, .. }
            | HirInstruction::CreateClosure { result, .. }
            | HirInstruction::CreateRef { result, .. }
            | HirInstruction::Deref { result, .. }
            | HirInstruction::Move { result, .. }
            | HirInstruction::Copy { result, .. }
            | HirInstruction::CaptureContinuation { result, .. }
            | HirInstruction::VectorSplat { result, .. }
            | HirInstruction::VectorExtractLane { result, .. }
            | HirInstruction::VectorInsertLane { result, .. }
            | HirInstruction::VectorHorizontalReduce { result, .. }
            | HirInstruction::VectorLoad { result, .. }
            | HirInstruction::VectorUnaryOp { result, .. }
            | HirInstruction::VectorMinMax { result, .. }
            | HirInstruction::VectorDot { result, .. }
            | HirInstruction::AsyncLoadSlot { result, .. }
            | HirInstruction::FiberNew { result, .. }
            | HirInstruction::FiberResume { result, .. }
            | HirInstruction::FiberResumeWith { result, .. }
            | HirInstruction::FiberTransfer { result, .. } => Some(result),
            HirInstruction::Call { result, .. }
            | HirInstruction::IndirectCall { result, .. }
            | HirInstruction::TraitMethodCall { result, .. }
            | HirInstruction::CallClosure { result, .. }
            | HirInstruction::PerformEffect { result, .. }
            | HirInstruction::HandleEffect { result, .. } => result.as_mut(),
            _ => None,
        }
    }

    /// Get all operand HirIds used by this instruction
    pub fn operands(&self) -> Vec<HirId> {
        let mut ops = Vec::new();
        self.for_each_operand(|id| ops.push(id));
        ops
    }

    /// Whether some operand satisfies `f`, without collecting them.
    pub fn any_operand(&self, mut f: impl FnMut(HirId) -> bool) -> bool {
        let mut found = false;
        self.for_each_operand(|id| {
            if !found && f(id) {
                found = true;
            }
        });
        found
    }

    /// Call `f` on every operand this instruction uses, in operand order,
    /// without building a list.
    pub fn for_each_operand(&self, mut f: impl FnMut(HirId)) {
        match self {
            HirInstruction::Binary { left, right, .. } => {
                f(*left);
                f(*right);
            }
            HirInstruction::Unary { operand, .. } => {
                f(*operand);
            }
            HirInstruction::Alloca { count, .. } => {
                if let Some(c) = count {
                    f(*c);
                }
            }
            HirInstruction::Load { ptr, .. } => {
                f(*ptr);
            }
            HirInstruction::Store { value, ptr, .. } => {
                f(*value);
                f(*ptr);
            }
            HirInstruction::GetElementPtr { ptr, indices, .. } => {
                f(*ptr);
                indices.iter().copied().for_each(&mut f);
            }
            HirInstruction::Call { callee, args, .. } => {
                if let HirCallable::Indirect(target) = callee {
                    f(*target);
                }
                args.iter().copied().for_each(&mut f);
            }
            HirInstruction::IndirectCall { func_ptr, args, .. } => {
                f(*func_ptr);
                args.iter().copied().for_each(&mut f);
            }
            HirInstruction::Cast { operand, .. } => {
                f(*operand);
            }
            HirInstruction::Select {
                condition,
                true_val,
                false_val,
                ..
            } => {
                f(*condition);
                f(*true_val);
                f(*false_val);
            }
            HirInstruction::ExtractValue { aggregate, .. } => {
                f(*aggregate);
            }
            HirInstruction::InsertValue {
                aggregate, value, ..
            } => {
                f(*aggregate);
                f(*value);
            }
            HirInstruction::Atomic { ptr, value, .. } => {
                f(*ptr);
                if let Some(v) = value {
                    f(*v);
                }
            }
            HirInstruction::Fence { .. } => {}
            HirInstruction::CreateUnion { value, .. } => {
                f(*value);
            }
            HirInstruction::GetUnionDiscriminant { union_val, .. } => {
                f(*union_val);
            }
            HirInstruction::ExtractUnionValue { union_val, .. } => {
                f(*union_val);
            }
            HirInstruction::CreateTraitObject {
                data_ptr,
                vtable_id,
                ..
            } => {
                f(*data_ptr);
                f(*vtable_id);
            }
            HirInstruction::UpcastTraitObject {
                sub_trait_object,
                super_vtable_id,
                ..
            } => {
                f(*sub_trait_object);
                f(*super_vtable_id);
            }
            HirInstruction::TraitMethodCall {
                trait_object, args, ..
            } => {
                f(*trait_object);
                args.iter().copied().for_each(&mut f);
            }
            HirInstruction::CreateClosure {
                function, captures, ..
            } => {
                f(*function);
                captures.iter().copied().for_each(&mut f);
            }
            HirInstruction::CallClosure { closure, args, .. } => {
                f(*closure);
                args.iter().copied().for_each(&mut f);
            }
            HirInstruction::CreateRef { value, .. } => {
                f(*value);
            }
            HirInstruction::Deref { reference, .. } => {
                f(*reference);
            }
            HirInstruction::Move { source, .. } => {
                f(*source);
            }
            HirInstruction::Copy { source, .. } => {
                f(*source);
            }
            HirInstruction::BeginLifetime { .. }
            | HirInstruction::EndLifetime { .. }
            | HirInstruction::LifetimeConstraint { .. } => {}
            // Algebraic effects
            HirInstruction::PerformEffect {
                effect_id, args, ..
            } => {
                f(*effect_id);
                args.iter().copied().for_each(&mut f);
            }
            HirInstruction::HandleEffect {
                handler_id,
                handler_state,
                body_block,
                continuation_block,
                ..
            } => {
                f(*handler_id);
                handler_state.iter().copied().for_each(&mut f);
                f(*body_block);
                f(*continuation_block);
            }
            HirInstruction::Resume {
                value,
                continuation,
            } => {
                f(*value);
                f(*continuation);
            }
            HirInstruction::AbortEffect {
                value,
                handler_scope,
            } => {
                f(*value);
                f(*handler_scope);
            }
            HirInstruction::CaptureContinuation { .. } => {}
            // SIMD instructions
            HirInstruction::VectorSplat { scalar, .. } => {
                f(*scalar);
            }
            HirInstruction::VectorExtractLane { vector, .. } => {
                f(*vector);
            }
            HirInstruction::VectorInsertLane { vector, scalar, .. } => {
                f(*vector);
                f(*scalar);
            }
            HirInstruction::VectorHorizontalReduce { vector, .. } => {
                f(*vector);
            }
            HirInstruction::VectorLoad { ptr, .. } => {
                f(*ptr);
            }
            HirInstruction::VectorStore { value, ptr, .. } => {
                f(*value);
                f(*ptr);
            }
            HirInstruction::VectorUnaryOp { operand, .. } => {
                f(*operand);
            }
            HirInstruction::VectorMinMax { left, right, .. } => {
                f(*left);
                f(*right);
            }
            HirInstruction::VectorDot { acc, a, b, .. } => {
                f(*acc);
                f(*a);
                f(*b);
            }
            HirInstruction::AsyncSaveSlot { frame, value, .. } => {
                f(*frame);
                f(*value);
            }
            HirInstruction::AsyncLoadSlot { frame, .. } => {
                f(*frame);
            }
            HirInstruction::FiberNew {
                closure,
                stack_size,
                environment,
                ..
            } => {
                f(*closure);
                f(*stack_size);
                environment.iter().for_each(|e| f(*e));
            }
            HirInstruction::FiberResume { fiber, .. } => {
                f(*fiber);
            }
            HirInstruction::FiberResumeWith { fiber, value, .. } => {
                f(*fiber);
                f(*value);
            }
            HirInstruction::FiberYield { value } => {
                f(*value);
            }
            HirInstruction::FiberTransfer { target, value, .. } => {
                f(*target);
                f(*value);
            }
            HirInstruction::FiberCancel { fiber } => {
                f(*fiber);
            }
            HirInstruction::FiberDrop { fiber } => {
                f(*fiber);
            }
        }
    }
}

impl HirTerminator {
    /// Call `f` on every value this terminator reads.
    pub fn for_each_operand(&self, mut f: impl FnMut(HirId)) {
        match self {
            HirTerminator::Return { values } => values.iter().copied().for_each(&mut f),
            HirTerminator::CondBranch { condition, .. } => f(*condition),
            HirTerminator::Switch { value, .. } => f(*value),
            HirTerminator::Invoke { args, .. } => args.iter().copied().for_each(&mut f),
            HirTerminator::PatternMatch { value, .. } => f(*value),
            HirTerminator::Branch { .. } | HirTerminator::Unreachable => {}
        }
    }

    /// Replace uses of old values with new values according to the replacement map
    pub fn replace_uses<S: std::hash::BuildHasher>(
        &mut self,
        replacements: &IndexMap<HirId, HirId, S>,
    ) {
        fn replace<S: std::hash::BuildHasher>(id: &mut HirId, map: &IndexMap<HirId, HirId, S>) {
            if let Some(&new_id) = map.get(id) {
                *id = new_id;
            }
        }

        match self {
            HirTerminator::Return { values } => {
                for v in values {
                    replace(v, replacements);
                }
            }
            HirTerminator::Branch { .. } => {}
            HirTerminator::CondBranch { condition, .. } => {
                replace(condition, replacements);
            }
            HirTerminator::Switch { value, .. } => {
                replace(value, replacements);
            }
            HirTerminator::Unreachable => {}
            HirTerminator::Invoke { args, .. } => {
                for arg in args {
                    replace(arg, replacements);
                }
            }
            HirTerminator::PatternMatch { value, .. } => {
                replace(value, replacements);
            }
        }
    }

    /// [`Self::targets`], without making the list.
    pub fn for_each_target(&self, mut f: impl FnMut(HirId)) {
        match self {
            HirTerminator::Branch { target } => f(*target),
            HirTerminator::CondBranch {
                true_target,
                false_target,
                ..
            } => {
                f(*true_target);
                f(*false_target);
            }
            HirTerminator::Switch { default, cases, .. } => {
                f(*default);
                cases.iter().for_each(|(_, b)| f(*b));
            }
            HirTerminator::Invoke { normal, unwind, .. } => {
                f(*normal);
                f(*unwind);
            }
            HirTerminator::PatternMatch {
                patterns, default, ..
            } => {
                patterns.iter().for_each(|p| f(p.target));
                default.iter().for_each(|b| f(*b));
            }
            HirTerminator::Return { .. } | HirTerminator::Unreachable => {}
        }
    }

    /// The blocks this terminator can go to, in operand order.
    pub fn targets(&self) -> Vec<HirId> {
        match self {
            HirTerminator::Branch { target } => vec![*target],
            HirTerminator::CondBranch {
                true_target,
                false_target,
                ..
            } => vec![*true_target, *false_target],
            HirTerminator::Switch { default, cases, .. } => {
                let mut v = vec![*default];
                v.extend(cases.iter().map(|(_, b)| *b));
                v
            }
            HirTerminator::Invoke { normal, unwind, .. } => vec![*normal, *unwind],
            HirTerminator::PatternMatch {
                patterns, default, ..
            } => {
                let mut v: Vec<HirId> = patterns.iter().map(|p| p.target).collect();
                v.extend(default.iter().copied());
                v
            }
            HirTerminator::Return { .. } | HirTerminator::Unreachable => Vec::new(),
        }
    }

    /// Point every edge that went to `from` at `to`.
    pub fn retarget(&mut self, from: HirId, to: HirId) {
        let swap = |t: &mut HirId| {
            if *t == from {
                *t = to;
            }
        };
        match self {
            HirTerminator::Branch { target } => swap(target),
            HirTerminator::CondBranch {
                true_target,
                false_target,
                ..
            } => {
                swap(true_target);
                swap(false_target);
            }
            HirTerminator::Switch { default, cases, .. } => {
                swap(default);
                for (_, t) in cases.iter_mut() {
                    swap(t);
                }
            }
            HirTerminator::Invoke { normal, unwind, .. } => {
                swap(normal);
                swap(unwind);
            }
            HirTerminator::PatternMatch {
                patterns, default, ..
            } => {
                for p in patterns.iter_mut() {
                    swap(&mut p.target);
                }
                if let Some(d) = default {
                    swap(d);
                }
            }
            HirTerminator::Return { .. } | HirTerminator::Unreachable => {}
        }
    }
}

/// HIR value in SSA form
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HirValue {
    pub id: HirId,
    pub ty: HirType,
    pub kind: HirValueKind,
    pub span: Option<Box<Span>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum HirValueKind {
    /// Function parameter
    Parameter(u32),
    /// Instruction result
    Instruction,
    /// Constant value
    Constant(HirConstant),
    /// Global reference
    Global(HirId),
    /// Undefined value (for optimizations)
    Undef,
}

/// HIR types - subset compatible with both backends
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum HirType {
    /// Void type
    Void,

    /// Boolean (i1)
    Bool,

    /// Integer types
    I8,
    I16,
    I32,
    I64,
    I128,
    U8,
    U16,
    U32,
    U64,
    U128,

    /// Floating point types
    F32,
    F64,

    /// Pointer-width integers: an address as a number, sized by the
    /// target rather than fixed at 64 bits.
    USize,
    ISize,

    /// Pointer type. The pointee is shared: a pointer to a struct is
    /// cloned with every value of its type.
    Ptr(Arc<HirType>),

    /// Reference type with lifetime
    Ref {
        lifetime: Box<HirLifetime>,
        pointee: Arc<HirType>,
        mutable: bool,
    },

    /// Array type
    Array(Arc<HirType>, u64),

    /// Vector type (SIMD)
    Vector(Box<HirType>, u32),

    /// Structure type
    Struct(HirStructType),

    /// Union type (tagged union with discriminant)
    Union(Box<HirUnionType>),

    /// Function type
    Function(Box<HirFunctionType>),

    /// Closure type (function with captured environment)
    Closure(Box<HirClosureType>),

    /// Opaque type (for forward declarations)
    Opaque(InternedString),

    /// Const generic parameter reference
    ConstGeneric(InternedString),

    /// Type with const generic arguments
    Generic(Box<HirGenericType>),

    /// Trait object type (dyn Trait)
    /// Represents a trait object with dynamic dispatch
    TraitObject {
        trait_id: zyntax_typed_ast::TypeId,
        vtable: Option<HirId>, // vtable global ID (resolved during lowering)
    },

    /// Interface type (structural or nominal)
    /// Used for both Go-style structural interfaces and Java-style nominal interfaces
    Interface {
        methods: Box<[HirMethodSignature]>,
        is_structural: bool, // true for duck-typing, false for nominal
    },

    /// Promise type for async functions
    ///
    /// An async function `async fn foo() -> T` returns `Promise<T>`.
    /// The Promise contains:
    /// - A pointer to the state machine struct
    /// - A function pointer to the poll function
    ///
    /// At runtime, Promise is represented as a struct:
    /// ```ignore
    /// struct Promise<T> {
    ///     state_machine: *mut StateMachine,
    ///     poll_fn: fn(*mut StateMachine, *Context) -> PollResult<T>,
    /// }
    /// ```
    Promise(Box<HirType>),

    /// First-class fiber type — `Fiber<T>` — a stackful coroutine
    /// that yields values of T. Symmetric to `Type::Fiber` at the
    /// typed-AST layer. The HIR `FiberNew` op produces values of
    /// this type; the SSA `MethodCall` handler matches on this
    /// variant to intercept `.next()` and emit `FiberResume` plus
    /// an `Option<T>` decode.
    ///
    /// At runtime, a fiber value is an opaque `*mut FiberRepr`
    /// (pointer-sized i64 on the platforms we target). Backends
    /// that don't need fiber-specific behaviour can treat this as
    /// an `i64` handle for storage; only the SSA dispatch path
    /// needs to know it's a fiber.
    Fiber(Box<HirType>),

    /// Associated type projection
    /// Represents an associated type in a trait, e.g., `<T as Iterator>::Item`
    ///
    /// During monomorphization, this gets resolved to a concrete type based on
    /// the trait implementation's associated type binding.
    ///
    /// Example:
    /// ```ignore
    /// trait Iterator {
    ///     type Item;  // Associated type declaration
    ///     fn next(&mut self) -> Option<Self::Item>;
    /// }
    ///
    /// impl Iterator for Vec<i32> {
    ///     type Item = i32;  // Associated type binding
    ///     fn next(&mut self) -> Option<i32> { ... }
    /// }
    /// ```
    ///
    /// In HIR, `<Vec<i32> as Iterator>::Item` becomes:
    /// ```ignore
    /// HirType::AssociatedType {
    ///     trait_id: Iterator,
    ///     self_ty: Vec<i32>,
    ///     name: "Item"
    /// }
    /// ```
    ///
    /// Which resolves to `HirType::I32` during monomorphization.
    AssociatedType {
        trait_id: zyntax_typed_ast::TypeId,
        self_ty: Box<HirType>, // The implementing type
        name: InternedString,  // Associated type name (e.g., "Item")
    },

    /// Continuation type for algebraic effects
    ///
    /// Represents a captured continuation that can be resumed.
    /// The `resume_ty` is the type of value that can be passed when resuming.
    /// The `result_ty` is the type of value returned when the continuation completes.
    ///
    /// Example:
    /// In a handler for `effect State<S> { def get(): S }`,
    /// the continuation type would be `Continuation<S, T>` where S is
    /// passed to `get()`'s result and T is the return type of the handled computation.
    Continuation {
        /// Type of value passed when resuming (becomes the effect operation result)
        resume_ty: Box<HirType>,
        /// Type of value returned when the continuation completes
        result_ty: Box<HirType>,
    },

    /// Effect row type for effect polymorphism
    ///
    /// Represents a set of effects that a function may perform.
    /// Used for effect inference and checking.
    EffectRow {
        /// Known effects in the row
        effects: Box<[InternedString]>,
        /// Optional tail variable for open effect rows
        tail: Option<InternedString>,
    },
}

/// How the native backends read a value of the type, or of each lane.
#[cfg(any(feature = "cranelift-backend", feature = "llvm-backend"))]
impl HirType {
    #[cfg(feature = "cranelift-backend")]
    pub(crate) fn is_float(&self) -> bool {
        match self {
            HirType::F32 | HirType::F64 => true,
            HirType::Vector(elem_ty, _) => elem_ty.is_float(),
            _ => false,
        }
    }

    pub(crate) fn is_signed(&self) -> bool {
        match self {
            HirType::I8
            | HirType::I16
            | HirType::I32
            | HirType::I64
            | HirType::I128
            | HirType::ISize => true,
            HirType::Vector(elem_ty, _) => elem_ty.is_signed(),
            _ => false,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct HirStructType {
    pub name: Option<InternedString>,
    pub fields: Box<[HirType]>,
    pub packed: bool,
}

/// A generic type applied to its arguments, before monomorphization.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct HirGenericType {
    pub base: HirType,
    pub type_args: Vec<HirType>,
    pub const_args: Vec<HirConstant>,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct HirUnionType {
    pub name: Option<InternedString>,
    /// Variants with their names and types
    pub variants: Vec<HirUnionVariant>,
    /// Discriminant type (usually u8 or u32)
    pub discriminant_type: Box<HirType>,
    /// Whether this is a C-style union (no discriminant)
    pub is_c_union: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct HirUnionVariant {
    pub name: InternedString,
    pub ty: HirType,
    /// Discriminant value for this variant
    pub discriminant: u64,
}

/// Pattern for pattern matching
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HirPattern {
    pub kind: HirPatternKind,
    pub target: HirId,                    // Block to jump to if pattern matches
    pub bindings: Vec<HirPatternBinding>, // Variables to bind if pattern matches
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum HirPatternKind {
    /// Literal constant pattern
    Constant(HirConstant),
    /// Union variant pattern
    UnionVariant {
        union_ty: HirType,
        variant_index: u32,
        /// Sub-pattern for the variant's value
        inner_pattern: Option<Box<HirPattern>>,
    },
    /// Struct destructuring pattern
    Struct {
        struct_ty: HirType,
        field_patterns: Vec<(u32, HirPattern)>, // (field_index, pattern)
    },
    /// Wildcard pattern (matches anything)
    Wildcard,
    /// Binding pattern (binds to a variable)
    Binding(InternedString),
    /// Guard pattern (pattern with additional condition)
    Guard {
        pattern: Box<HirPattern>,
        condition: HirId, // Boolean expression that must be true
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HirPatternBinding {
    pub name: InternedString,
    pub value_id: HirId,
    pub ty: HirType,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct HirFunctionType {
    pub params: Vec<HirType>,
    pub returns: Vec<HirType>,
    pub lifetime_params: Vec<HirLifetime>,
    pub is_variadic: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct HirClosureType {
    pub function_type: HirFunctionType,
    pub captures: Vec<HirCapture>,
    /// Whether this closure can be called once (FnOnce), multiple times (Fn), or mutably (FnMut)
    pub call_mode: HirClosureCallMode,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct HirCapture {
    pub name: InternedString,
    pub ty: HirType,
    pub mode: HirCaptureMode,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum HirCaptureMode {
    /// Capture by value (move)
    ByValue,
    /// Capture by immutable reference
    ByRef,
    /// Capture by mutable reference
    ByMutRef,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum HirClosureCallMode {
    /// Can only be called once (FnOnce)
    Once,
    /// Can be called multiple times immutably (Fn)
    Fn,
    /// Can be called multiple times mutably (FnMut)
    FnMut,
}

/// Constant values
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum HirConstant {
    Bool(bool),
    I8(i8),
    I16(i16),
    I32(i32),
    I64(i64),
    I128(i128),
    U8(u8),
    U16(u16),
    U32(u32),
    U64(u64),
    U128(u128),
    F32(f32),
    F64(f64),
    /// A pointer-width integer constant.
    USize(u64),
    ISize(i64),
    Null(HirType),
    Array(Vec<HirConstant>),
    Struct(Vec<HirConstant>),
    String(InternedString),
    /// Virtual method table for trait dispatch
    VTable(Box<HirVTable>),
    /// The address of the runtime symbol `name` plus `offset` bytes, as a
    /// pointer-width integer. Each backend binds it where it binds calls
    /// to runtime symbols, so code holding it can run in another process.
    SymbolAddress {
        name: InternedString,
        offset: i64,
    },
}

impl Eq for HirConstant {}

impl std::hash::Hash for HirConstant {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        use HirConstant::*;
        std::mem::discriminant(self).hash(state);
        match self {
            Bool(v) => v.hash(state),
            I8(v) => v.hash(state),
            I16(v) => v.hash(state),
            I32(v) => v.hash(state),
            I64(v) => v.hash(state),
            I128(v) => v.hash(state),
            U8(v) => v.hash(state),
            U16(v) => v.hash(state),
            U32(v) => v.hash(state),
            U64(v) => v.hash(state),
            U128(v) => v.hash(state),
            USize(v) => v.hash(state),
            ISize(v) => v.hash(state),
            // For floating point, hash the bits representation
            F32(v) => v.to_bits().hash(state),
            F64(v) => v.to_bits().hash(state),
            Null(ty) => ty.hash(state),
            Array(vals) => vals.hash(state),
            Struct(vals) => vals.hash(state),
            String(s) => s.hash(state),
            VTable(vtable) => vtable.id.hash(state), // Hash by ID
            SymbolAddress { name, offset } => {
                name.hash(state);
                offset.hash(state);
            }
        }
    }
}

/// Binary operations supported by both backends
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BinaryOp {
    // Arithmetic
    Add,
    Sub,
    Mul,
    Div,
    Rem,
    // Bitwise
    And,
    Or,
    Xor,
    Shl,
    Shr,
    // Comparison
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    // Floating point
    FAdd,
    FSub,
    FMul,
    FDiv,
    FRem,
    // Floating point comparison
    FEq,
    FNe,
    FLt,
    FLe,
    FGt,
    FGe,
}

/// Unary operations
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum UnaryOp {
    Neg,
    Not,
    FNeg,
}

/// Element-wise SIMD unary operation kinds (see [`HirInstruction::VectorUnaryOp`]).
/// Float lanes only; each maps to a native per-lane vector instruction
/// (e.g. Cranelift `fsqrt`/`fabs`/`fneg`/`ceil`/`floor`/`trunc`/`nearest`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum VectorUnaryKind {
    Sqrt,
    Abs,
    Neg,
    Ceil,
    Floor,
    Trunc,
    Round,
}

/// Element-wise SIMD min/max kinds (see [`HirInstruction::VectorMinMax`]).
/// Maps to native `fmin`/`fmax` (float) per lane.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum VectorMinMaxKind {
    Min,
    Max,
}

/// Cast operations
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CastOp {
    // Integer casts
    Trunc,
    ZExt,
    SExt,
    // Float casts
    FpTrunc,
    FpExt,
    // Float/Int conversions
    FpToUi,
    FpToSi,
    UiToFp,
    SiToFp,
    // Pointer casts
    PtrToInt,
    IntToPtr,
    // Bitcast (reinterpret)
    Bitcast,
}

/// Atomic operations
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AtomicOp {
    Load,
    Store,
    Exchange,
    Add,
    Sub,
    And,
    Or,
    Xor,
    CompareExchange,
}

/// Memory ordering for atomics
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AtomicOrdering {
    Relaxed,
    Acquire,
    Release,
    AcqRel,
    SeqCst,
}

/// Calling conventions
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CallingConvention {
    Fast,   // Internal functions
    C,      // C calling convention
    System, // Platform default
    WebKit, // For JS interop
}

/// Function attributes
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct FunctionAttributes {
    pub inline: InlineHint,
    pub no_return: bool,
    pub no_unwind: bool,
    pub no_inline: bool,
    pub always_inline: bool,
    pub cold: bool,
    pub hot: bool,
    pub pure: bool,
    pub const_fn: bool,
    /// Preserve separate IEEE-754 rounding steps in source arithmetic.
    #[serde(default)]
    pub strict_fp: bool,
    /// Set by the `@cooperative` (alias `@coop`) function annotation. Marks
    /// an async function whose fiber steps may interleave with other tasks
    /// at the cooperative executor's yield points. Currently only recorded
    /// — no codegen consumes it yet; the fiber-step interleaving lowering
    /// that reads this flag is a later phase.
    #[serde(default)]
    pub cooperative: bool,
    /// The body has been through the optimisation pipeline already, in
    /// the module it was compiled with, and nothing has changed it
    /// since. A pass that rewrites functions one at a time leaves it
    /// alone; one that does change it clears this.
    #[serde(default)]
    pub optimized: bool,
    /// The body is compiled on its first call, not with the module, so
    /// no module-wide pass spends time on it now; what it still needs
    /// runs on it alone when the call comes.
    #[serde(default)]
    pub deferred: bool,
    /// The body is a loop region outlined from another function's, its
    /// parameters the values that function had live at the header:
    /// pointers among them may name one object, so nothing takes two
    /// of them for distinct memory.
    #[serde(default)]
    pub osr_region: bool,
    /// The region is the loop alone, run by a frame that comes back from
    /// it: its entries are not calls of the function it was outlined from.
    #[serde(default)]
    pub osr_loop_region: bool,
    /// What the release pass found of this body when its module was
    /// optimised, for a module that links the body later to read
    /// instead of recomputing. Holds for the body as recorded: a pass
    /// that rewrites the body clears it.
    #[serde(default)]
    pub release_facts: Option<ReleaseFacts>,
    /// Every return leaves the module's error-flag global (see
    /// `HirGlobal::error_flag`) non-null.
    #[serde(default)]
    pub sets_error_flag: bool,
    /// A call leaves the error-flag global as it found it: the body
    /// leaves no error pending that it did not catch, and calls nothing
    /// that does.
    #[serde(default)]
    pub nothrow: bool,
    /// The body reports whether an error is pending, so it may be
    /// entered with the error-flag global set: nothing about the flag
    /// holds at its entry.
    #[serde(default)]
    pub queries_error_flag: bool,
    /// A call leaves the error-flag global exactly as it found it, set
    /// or clear: found of the body when its module was built, for a
    /// module holding only the function's shell to read in its place.
    #[serde(default)]
    pub keeps_error_flag: bool,
    /// Every return hands back a value that is never zero or null: found
    /// of the body (`sign_fold::record_nonnull_returns`) or known of a
    /// runtime function.
    #[serde(default)]
    pub returns_nonnull: bool,
    /// The body has been through [`crate::int_exit`], or is not to go.
    #[serde(default)]
    pub int_exits: bool,
    /// What code from outside the module the body was built in a call may
    /// run, found then ([`crate::int_exit::record_unseen`]).
    #[serde(default)]
    pub unseen: Option<Box<UnseenCode>>,
    /// On a signature shell standing for a body kept elsewhere, what
    /// that body refers to.
    #[serde(default)]
    pub shell_refs: Option<Box<ShellRefs>>,
}

/// What a body runs, by itself or through what it calls, that the module it
/// was built in does not hold.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct UnseenCode {
    /// The functions it declares and another module defines.
    pub named: Vec<String>,
    /// Whether it calls through a pointer, or is suspended.
    pub handed: bool,
}

/// What a body refers to, recorded on the signature shell that stands
/// for it while the body is kept out of the module: what reading the
/// body would otherwise be needed for.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShellRefs {
    /// The functions whose address the body takes; see
    /// [`crate::dce::address_taken_functions`].
    pub taken: Vec<HirId>,
    /// The names the body calls functions by.
    pub named: Vec<String>,
    /// The globals the body reads, which have to be in the module
    /// before the body is.
    pub globals: Vec<HirId>,
}

impl ShellRefs {
    /// What `function`'s body refers to; `None` for nothing.
    pub fn of(function: &HirFunction) -> Option<Box<ShellRefs>> {
        let mut refs = ShellRefs::default();
        refs.globals
            .extend(function.values.values().filter_map(|v| match v.kind {
                HirValueKind::Global(id) => Some(id),
                _ => None,
            }));
        for block in function.blocks.values() {
            for inst in &block.instructions {
                match inst {
                    HirInstruction::Call {
                        callee: HirCallable::FuncRef(target),
                        ..
                    } => refs.taken.push(*target),
                    HirInstruction::Call {
                        callee: HirCallable::Symbol(name),
                        ..
                    } => refs.named.push(name.clone()),
                    HirInstruction::CreateClosure { function, .. } => refs.taken.push(*function),
                    _ => {}
                }
            }
        }
        for ids in [&mut refs.taken, &mut refs.globals] {
            ids.sort_unstable_by_key(|id| id.as_u32());
            ids.dedup();
        }
        refs.named.sort_unstable();
        refs.named.dedup();
        let empty = refs.taken.is_empty() && refs.named.is_empty() && refs.globals.is_empty();
        (!empty).then(|| Box::new(refs))
    }
}

/// The release pass's per-function facts; see
/// `FunctionAttributes::release_facts`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReleaseFacts {
    /// The result is storage the caller owns.
    pub returns_owned: bool,
    /// Per parameter, whether it may come back as the result.
    pub returns_param: Vec<bool>,
    /// Whether the module released storage automatically when these
    /// were computed; they hold only for a module that does the same.
    pub automatic_release: bool,
    /// The body only boxes its one string parameter, so a call means
    /// what the copying box call means.
    #[serde(default)]
    pub boxes_string: bool,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum InlineHint {
    #[default]
    None,
    Hint,
    Always,
    Never,
}

/// Global variable
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HirGlobal {
    pub id: HirId,
    pub name: InternedString,
    pub ty: HirType,
    pub initializer: Option<HirConstant>,
    pub is_const: bool,
    pub is_thread_local: bool,
    pub linkage: Linkage,
    pub visibility: Visibility,
    /// The language's pending-error indicator: null while no error is
    /// pending, and only stores, `sets_error_flag` functions and calls
    /// not marked `nothrow` change it.
    #[serde(default)]
    pub error_flag: bool,
}

/// Virtual method table (vtable) for trait objects
///
/// A vtable contains function pointers for all methods of a trait implementation.
/// Layout: [method_0_ptr, method_1_ptr, ..., method_N_ptr]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HirVTable {
    pub id: HirId,
    pub trait_id: zyntax_typed_ast::TypeId,
    pub for_type: HirType,
    pub methods: Vec<HirVTableEntry>,
}

/// Entry in a vtable mapping method name to implementation
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HirVTableEntry {
    pub method_name: InternedString,
    pub function_id: HirId, // ID of the implementing function
    pub signature: HirMethodSignature,
}

/// Import declaration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HirImport {
    pub name: InternedString,
    pub kind: ImportKind,
    pub attributes: ImportAttributes,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum ImportKind {
    /// External function import
    Function(HirFunctionSignature),
    /// External global/constant import
    Global(HirType),
    /// External type import (opaque or defined)
    Type {
        /// The HIR representation of the type
        ty: HirType,
        /// Type ID for symbol table registration
        type_id: zyntax_typed_ast::TypeId,
    },
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ImportAttributes {
    pub dll_import: Option<String>,
    pub weak: bool,
}

/// Export declaration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HirExport {
    pub name: InternedString,
    pub internal_name: InternedString,
    pub kind: ExportKind,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum ExportKind {
    Function(HirId),
    Global(HirId),
}

/// Linkage types
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Linkage {
    External,
    Internal,
    Private,
    Weak,
    LinkOnce,
}

/// Visibility
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Visibility {
    Default,
    Hidden,
    Protected,
}

/// Callable target
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum HirCallable {
    /// Direct function call
    Function(HirId),
    /// Indirect call through function pointer
    Indirect(HirId),
    /// Intrinsic function
    Intrinsic(Intrinsic),
    /// External symbol call (e.g., "$IO$println" for runtime functions)
    /// The symbol name is looked up in the runtime symbol registry at link time
    Symbol(String),
    /// Get function address as a pointer value (for passing functions as arguments)
    FuncRef(HirId),
}

/// Compiler intrinsics
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Intrinsic {
    // Memory
    Memcpy,
    Memset,
    Memmove,
    // Math
    Sqrt,
    /// Reciprocal square root. Equivalent to `1.0 / sqrt(x)` but lowered
    /// as a single intrinsic. Standard `math.h`-style operation used in
    /// vector normalization (graphics, physics), attention scaling
    /// (transformers), RMSNorm (LLMs), Adam/RMSprop optimizers,
    /// Gaussian/chi-squared distributions, inverse-square potentials
    /// (Coulomb, gravity), and any `1/||x||` normalization.
    Rsqrt,
    Fabs,
    /// Round toward negative infinity.
    Floor,
    /// Fused multiply-add: `fma(a, b, c) = a * b + c` with a single
    /// IEEE-754 round at the end. Emitted by the `fma_contract` pass
    /// when it recognises an `fadd(fmul a b, c)` pattern.
    Fma,
    Sin,
    Cos,
    Pow,
    Log,
    Exp,
    // Bit manipulation
    Ctpop,
    Ctlz,
    Cttz,
    Bswap,
    // Type queries
    SizeOf,
    AlignOf,
    // Overflow checking
    /// Whether the exact result of `a op b` on two signed 64-bit ints leaves
    /// 64 bits: a boolean. The wrapped result is the plain instruction.
    AddOverflows,
    SubOverflows,
    MulOverflows,
    // Memory management
    Malloc,  // Allocate heap memory
    Free,    // Free heap memory
    Realloc, // Resize allocation
    Drop,    // Call destructor
    // Reference counting (optional)
    IncRef, // Increment reference count
    DecRef, // Decrement reference count
    // Stack allocation (already exists as instruction)
    Alloca, // Stack allocation
    // Garbage collection
    GCSafepoint, // GC safepoint for collection
    // Async/coroutine support
    Await, // Await a future
    Yield, // Yield a value (generators)
    // Error handling (Gap 8)
    Panic, // Panic with message (unrecoverable error)
    Abort, // Abort execution immediately (no cleanup)

    // ZRTL Value Conversion (for extern/plugin calls)
    /// Convert closure to ZrtlClosure: (fn_ptr, env_ptr, env_size) -> *ZrtlClosure
    /// Args: fn_ptr (raw function pointer), env_ptr (captured environment), env_size (i64)
    ClosureToZrtl,
    /// Convert DynamicBox to ZRTL DynamicBox: (tag, value_ptr) -> *DynamicBox
    /// Args: type_tag (i32), value_ptr (pointer to value)
    BoxToZrtl,
    /// Convert primitive to DynamicBox: (value, type_tag) -> *DynamicBox
    /// Args: value (any primitive), type_tag (i32)
    PrimitiveToBox,
    /// Get type tag for a type: () -> i32
    /// Computes ZRTL TypeTag from HIR type
    TypeTagOf,
    /// Leave this body for another that goes on from here:
    /// `(target, site, live values...)`. Calls `target` with the rest. The
    /// result is an int, or the address of a result of any other type. See
    /// [`crate::int_exit`].
    IntExit,
}

/// Local variable
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HirLocal {
    pub id: HirId,
    pub name: InternedString,
    pub ty: HirType,
    pub is_mutable: bool,
    pub lifetime: Option<HirLifetime>,
}

/// Type parameter for generics
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HirTypeParam {
    pub name: InternedString,
    pub constraints: Vec<TypeConstraint>,
}

/// Const parameter for const generics
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HirConstParam {
    pub name: InternedString,
    pub ty: HirType,
    pub default: Option<HirConstant>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum TypeConstraint {
    /// Must implement trait/interface
    Trait(InternedString),
    /// Must be a subtype
    Subtype(HirType),
    /// Size constraint
    Sized,
}

/// Borrow checking context for a function
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BorrowCheckContext {
    /// Active borrows at each program point
    pub active_borrows: IndexMap<HirId, Vec<BorrowInfo>>,
    /// Move information
    pub moves: IndexMap<HirId, MoveInfo>,
    /// Lifetime constraints
    pub lifetime_constraints: Vec<LifetimeConstraint>,
    /// Local variable lifetimes
    pub local_lifetimes: IndexMap<HirId, HirLifetime>,
}

/// Information about an active borrow
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BorrowInfo {
    pub borrow_id: HirId,
    pub borrowed_value: HirId,
    pub lifetime: HirLifetime,
    pub is_mutable: bool,
    pub borrow_location: Option<Span>,
}

/// Information about a move operation
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MoveInfo {
    pub moved_value: HirId,
    pub move_location: Option<Span>,
    pub destination: HirId,
}

/// Lifetime constraint information
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LifetimeConstraint {
    pub longer_lifetime: HirLifetime,
    pub shorter_lifetime: HirLifetime,
    pub constraint_location: Option<Span>,
}

/// Ownership mode for values
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum OwnershipMode {
    /// Value is owned (moved)
    Owned,
    /// Value is borrowed immutably
    Borrowed(HirLifetime),
    /// Value is borrowed mutably
    BorrowedMut(HirLifetime),
    /// Value is copied (for Copy types)
    Copied,
}

impl BorrowCheckContext {
    pub fn new() -> Self {
        Self {
            active_borrows: IndexMap::new(),
            moves: IndexMap::new(),
            lifetime_constraints: Vec::new(),
            local_lifetimes: IndexMap::new(),
        }
    }

    /// Add a new borrow
    pub fn add_borrow(&mut self, point: HirId, borrow: BorrowInfo) {
        self.active_borrows
            .entry(point)
            .or_insert_with(Vec::new)
            .push(borrow);
    }

    /// Record a move operation
    pub fn add_move(&mut self, moved_value: HirId, move_info: MoveInfo) {
        self.moves.insert(moved_value, move_info);
    }

    /// Add a lifetime constraint
    pub fn add_lifetime_constraint(&mut self, constraint: LifetimeConstraint) {
        self.lifetime_constraints.push(constraint);
    }

    /// Check if a value has been moved
    pub fn is_moved(&self, value: HirId) -> bool {
        self.moves.contains_key(&value)
    }

    /// Get active borrows at a program point
    pub fn get_active_borrows(&self, point: HirId) -> &[BorrowInfo] {
        self.active_borrows
            .get(&point)
            .map(|v| v.as_slice())
            .unwrap_or(&[])
    }
}

impl HirModule {
    pub fn new(name: InternedString) -> Self {
        Self {
            id: HirId::new(),
            name,
            functions: IdMap::default(),
            globals: IdMap::default(),
            types: IdMap::default(),
            imports: Vec::new(),
            exports: Vec::new(),
            initializers: Vec::new(),
            version: 0,
            dependencies: HashSet::new(),
            effects: IdMap::default(),
            handlers: IdMap::default(),
            automatic_release: false,
            exact_struct_types: Default::default(),
            object_struct_types: Default::default(),
        }
    }

    /// Add a function to the module
    pub fn add_function(&mut self, func: HirFunction) {
        self.functions.insert(func.id, func);
    }

    /// Add an effect declaration to the module
    pub fn add_effect(&mut self, effect: HirEffect) {
        self.effects.insert(effect.id, effect);
    }

    /// Add an effect handler to the module
    pub fn add_handler(&mut self, handler: HirEffectHandler) {
        self.handlers.insert(handler.id, handler);
    }

    /// Add a global to the module
    pub fn add_global(&mut self, global: HirGlobal) {
        self.globals.insert(global.id, global);
    }

    /// Increment version for hot-reloading
    pub fn increment_version(&mut self) {
        self.version += 1;
    }

    /// A copy of this module without its functions.
    pub fn without_functions(&self) -> HirModule {
        let Self {
            id,
            name,
            functions: _,
            globals,
            types,
            imports,
            exports,
            initializers,
            version,
            dependencies,
            effects,
            handlers,
            automatic_release,
            exact_struct_types,
            object_struct_types,
        } = self;
        HirModule {
            id: *id,
            name: *name,
            functions: IdMap::default(),
            globals: globals.clone(),
            types: types.clone(),
            imports: imports.clone(),
            exports: exports.clone(),
            initializers: initializers.clone(),
            version: *version,
            dependencies: dependencies.clone(),
            effects: effects.clone(),
            handlers: handlers.clone(),
            automatic_release: *automatic_release,
            exact_struct_types: exact_struct_types.clone(),
            object_struct_types: object_struct_types.clone(),
        }
    }
}

impl HirFunction {
    /// A copy of this function without its body: no blocks, locals or
    /// values.
    pub fn shell(&self) -> HirFunction {
        HirFunction {
            id: self.id,
            name: self.name,
            signature: self.signature.clone(),
            entry_block: self.entry_block,
            blocks: IdMap::default(),
            locals: IdMap::default(),
            values: IdMap::default(),
            previous_version: self.previous_version,
            is_external: self.is_external,
            calling_convention: self.calling_convention,
            attributes: self.attributes.clone(),
            link_name: self.link_name.clone(),
        }
    }

    /// The functions this body calls by id, through a call or an invoke,
    /// once per call site.
    pub fn direct_call_targets(&self) -> impl Iterator<Item = HirId> + '_ {
        self.blocks.values().flat_map(|b| {
            let calls = b.instructions.iter().filter_map(|inst| match inst {
                HirInstruction::Call {
                    callee: HirCallable::Function(target),
                    ..
                } => Some(*target),
                _ => None,
            });
            let invoke = match &b.terminator {
                HirTerminator::Invoke {
                    callee: HirCallable::Function(target),
                    ..
                } => Some(*target),
                _ => None,
            };
            calls.chain(invoke)
        })
    }

    /// Set every block's successor and predecessor lists from the
    /// terminators, which are the edges that run. The lists are not
    /// kept up to date by every pass, and an analysis reading them
    /// (dominators, loops) reads them as they are. Predecessors come
    /// in block order, so they are the same on every run.
    pub fn rebuild_cfg_edges(&mut self) {
        self.rebuild_edges(true);
    }

    /// [`Self::rebuild_cfg_edges`] for the passes that read a pattern
    /// match as a terminator with no successors.
    pub(crate) fn rebuild_cfg_edges_ignoring_patterns(&mut self) {
        self.rebuild_edges(false);
    }

    fn rebuild_edges(&mut self, patterns: bool) {
        // The lists keep the room they have. A predecessor list fills in
        // block order, then in each terminator's operand order.
        for block in self.blocks.values_mut() {
            block.predecessors.clear();
            block.successors.clear();
        }
        for at in 0..self.blocks.len() {
            let Some((&id, block)) = self.blocks.get_index(at) else {
                break;
            };
            let mut targets: smallvec::SmallVec<[HirId; 4]> = smallvec::SmallVec::new();
            if patterns || !matches!(block.terminator, HirTerminator::PatternMatch { .. }) {
                block.terminator.for_each_target(|t| targets.push(t));
            }
            for &t in &targets {
                if let Some(target) = self.blocks.get_mut(&t) {
                    target.predecessors.push(id);
                }
            }
            if let Some((_, block)) = self.blocks.get_index_mut(at) {
                block.successors.extend(targets);
            }
        }
    }

    pub fn new(name: InternedString, signature: HirFunctionSignature) -> Self {
        let entry_block_id = HirId::new();
        let mut blocks = IdMap::default();
        blocks.insert(entry_block_id, HirBlock::new(entry_block_id));

        Self {
            id: HirId::new(),
            name,
            signature,
            entry_block: entry_block_id,
            blocks,
            locals: IdMap::default(),
            values: IdMap::default(),
            previous_version: None,
            is_external: false,
            // The platform C ABI, because that is what the call sites
            // use: a signature built from the module's default convention
            // is the platform's, and a host calling in through
            // `extern "C"` is too. `Fast` differs from both on a target
            // whose C convention is not SystemV-shaped, which leaves a
            // definition and its callers disagreeing about where the
            // arguments are. A function that genuinely wants `Fast` sets
            // it after construction.
            calling_convention: CallingConvention::C,
            attributes: FunctionAttributes::default(),
            link_name: None,
        }
    }

    /// Create a new basic block
    pub fn create_block(&mut self) -> HirId {
        let block_id = HirId::new();
        self.blocks.insert(block_id, HirBlock::new(block_id));
        block_id
    }

    /// Create a new SSA value
    pub fn create_value(&mut self, ty: HirType, kind: HirValueKind) -> HirId {
        let value_id = HirId::new();
        let value = HirValue {
            id: value_id,
            ty,
            kind,
            span: None,
        };
        self.values.insert(value_id, value);
        value_id
    }

    /// Drop every value no parameter, instruction, phi or terminator
    /// names. Construction and the passes leave such values behind (an
    /// undef made for a path no definition reaches, the result of a phi
    /// since pruned), and everything downstream sizes itself by the
    /// value table: the interpreter a register per value, the backends
    /// a stack slot per undefined aggregate.
    pub fn sweep_unreferenced_values(&mut self) -> usize {
        let mut named: IdHashSet<HirId> =
            IdHashSet::with_capacity_and_hasher(self.values.len(), IdHasher::default());
        for param in &self.signature.params {
            named.insert(param.id);
        }
        for block in self.blocks.values() {
            for phi in &block.phis {
                named.insert(phi.result);
                named.extend(phi.incoming.iter().map(|(v, _)| *v));
            }
            for inst in &block.instructions {
                if let Some(result) = inst.result_id() {
                    named.insert(result);
                }
                inst.for_each_operand(|v| {
                    named.insert(v);
                });
            }
            block.terminator.for_each_operand(|v| {
                named.insert(v);
            });
        }
        let before = self.values.len();
        self.values
            .retain(|id, v| named.contains(id) || matches!(v.kind, HirValueKind::Parameter(_)));
        // Construction can build many more values and blocks than it
        // keeps; the tables give the slack back once most of it is dead.
        if self.values.len() < self.values.capacity() / 2 {
            self.values.shrink_to_fit();
        }
        if self.blocks.len() < self.blocks.capacity() / 2 {
            self.blocks.shrink_to_fit();
        }
        before - self.values.len()
    }
}

/// A copy of `map` with capacity for its entries only, in the same order.
/// `IndexMap::clone` reserves up to the source's capacity instead.
fn clone_exact<K: Clone + std::hash::Hash + Eq, V: Clone>(map: &IdMap<K, V>) -> IdMap<K, V> {
    let mut out = IdMap::with_capacity_and_hasher(map.len(), IdHasher::default());
    out.extend(map.iter().map(|(k, v)| (k.clone(), v.clone())));
    out
}

impl Clone for HirFunction {
    fn clone(&self) -> Self {
        #[cfg(feature = "allocation-audit")]
        let _allocations =
            crate::allocation_audit::Scope::enter(crate::allocation_audit::Phase::HirClone);
        let Self {
            id,
            name,
            signature,
            entry_block,
            blocks,
            locals,
            values,
            previous_version,
            is_external,
            calling_convention,
            attributes,
            link_name,
        } = self;
        Self {
            id: *id,
            name: *name,
            signature: signature.clone(),
            entry_block: *entry_block,
            blocks: clone_exact(blocks),
            locals: clone_exact(locals),
            values: clone_exact(values),
            previous_version: *previous_version,
            is_external: *is_external,
            calling_convention: *calling_convention,
            attributes: attributes.clone(),
            link_name: link_name.clone(),
        }
    }
}

impl HirModule {
    /// The functions a per-function pass still has work in: those not
    /// marked `optimized`.
    pub fn functions_to_optimize(&mut self) -> impl Iterator<Item = &mut HirFunction> {
        self.functions
            .values_mut()
            .filter(|f| !f.attributes.optimized)
    }

    /// The ids of [`Self::functions_to_optimize`].
    pub fn ids_to_optimize(&self) -> Vec<HirId> {
        self.functions
            .iter()
            .filter(|(_, f)| !f.attributes.optimized)
            .map(|(id, _)| *id)
            .collect()
    }
}

impl HirBlock {
    pub fn new(id: HirId) -> Self {
        Self {
            id,
            label: None,
            phis: Vec::new(),
            instructions: Vec::new(),
            terminator: HirTerminator::Unreachable,
            dominance_frontier: HashSet::new(),
            predecessors: Vec::new(),
            successors: Vec::new(),
        }
    }

    /// Add a phi node
    pub fn add_phi(&mut self, phi: HirPhi) {
        self.phis.push(phi);
    }

    /// Add an instruction
    pub fn add_instruction(&mut self, inst: HirInstruction) {
        self.instructions.push(inst);
    }

    /// Set the terminator
    pub fn set_terminator(&mut self, term: HirTerminator) {
        self.terminator = term;
    }
}

#[cfg(test)]
mod capacity_tests {
    use super::*;

    fn function_with_param() -> (HirFunction, HirId) {
        let sig = HirFunctionSignature {
            params: vec![HirParam {
                id: HirId::new(),
                name: InternedString::new_global("p"),
                ty: HirType::I64,
                attributes: ParamAttributes::default(),
                ownership: Default::default(),
            }],
            returns: vec![HirType::I64],
            type_params: vec![],
            const_params: vec![],
            lifetime_params: vec![],
            is_variadic: false,
            is_async: false,
            is_fiber: false,
            effects: vec![],
            is_pure: false,
        };
        let mut f = HirFunction::new(InternedString::new_global("f"), sig);
        let param = f.create_value(HirType::I64, HirValueKind::Parameter(0));
        (f, param)
    }

    /// Many values and blocks built, few kept: the sweep leaves tables
    /// sized to what they hold, keeps the order and the parameter.
    #[test]
    fn a_sweep_gives_back_the_capacity_of_what_it_dropped() {
        let (mut f, param) = function_with_param();
        let made: Vec<HirId> = (0..4096)
            .map(|i| f.create_value(HirType::I64, HirValueKind::Constant(HirConstant::I64(i))))
            .collect();
        let kept: Vec<HirId> = made.iter().step_by(512).copied().collect();
        let blocks: Vec<HirId> = (0..1024).map(|_| f.create_block()).collect();
        let entry = f.entry_block;
        f.blocks
            .retain(|id, _| *id == entry || *id == blocks[7] || *id == blocks[900]);
        f.blocks[&entry].terminator = HirTerminator::Return {
            values: kept.clone(),
        };

        f.sweep_unreferenced_values();

        let order: Vec<HirId> = f.values.keys().copied().collect();
        let mut expected = vec![param];
        expected.extend(&kept);
        assert_eq!(order, expected);
        assert!(f.values.capacity() <= 2 * f.values.len());
        assert!(f.blocks.capacity() <= 2 * f.blocks.len());
        assert_eq!(
            f.blocks.keys().copied().collect::<Vec<_>>(),
            vec![entry, blocks[7], blocks[900]]
        );
    }

    /// A clone holds exactly its entries and serializes like its source.
    #[test]
    fn a_clone_carries_no_slack() {
        let (mut f, _) = function_with_param();
        for i in 0..1000 {
            f.create_value(HirType::I64, HirValueKind::Constant(HirConstant::I64(i)));
            f.create_block();
        }
        f.values.truncate(10);
        f.blocks.truncate(5);
        assert!(f.values.capacity() > f.values.len());

        let g = f.clone();
        assert_eq!(g.values.capacity(), g.values.len());
        assert_eq!(g.blocks.capacity(), g.blocks.len());
        assert_eq!(g.locals.capacity(), g.locals.len());
        assert_eq!(
            postcard::to_allocvec(&f).unwrap(),
            postcard::to_allocvec(&g).unwrap()
        );
    }
}

#[cfg(test)]
mod error_flag_tests {
    use super::*;

    /// The error-flag facts and exact struct types ride in the bytes a
    /// snapshot stores.
    #[test]
    fn error_flag_facts_survive_encoding() {
        let name = InternedString::new_global("m");
        let mut module = HirModule::new(name);
        let ty = zyntax_typed_ast::TypeId::next();
        module.exact_struct_types.insert(ty);
        let global = HirGlobal {
            id: HirId::new(),
            name: InternedString::new_global("flag"),
            ty: HirType::Ptr(std::sync::Arc::new(HirType::I8)),
            initializer: None,
            is_const: false,
            is_thread_local: false,
            error_flag: true,
            linkage: Linkage::External,
            visibility: Visibility::Default,
        };
        let attrs = FunctionAttributes {
            sets_error_flag: true,
            nothrow: true,
            keeps_error_flag: true,
            ..FunctionAttributes::default()
        };
        let global: HirGlobal =
            postcard::from_bytes(&postcard::to_allocvec(&global).unwrap()).unwrap();
        let attrs: FunctionAttributes =
            postcard::from_bytes(&postcard::to_allocvec(&attrs).unwrap()).unwrap();
        let exact: HashSet<zyntax_typed_ast::TypeId> =
            postcard::from_bytes(&postcard::to_allocvec(&module.exact_struct_types).unwrap())
                .unwrap();
        assert!(global.error_flag);
        assert!(attrs.sets_error_flag && attrs.nothrow && attrs.keeps_error_flag);
        assert!(exact.contains(&ty));
    }
}
