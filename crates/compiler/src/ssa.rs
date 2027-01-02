//! # SSA Form Construction
//!
//! Converts CFG to Static Single Assignment form for both Cranelift and LLVM.
//! Uses the efficient algorithm from "Simple and Efficient Construction of SSA Form"
//! by Braun et al.

use crate::CompilerResult;
use crate::cfg::{BasicBlock, ControlFlowGraph};
use crate::hir::{
    CastOp, HirBlock, HirConstant, HirFunction, HirFunctionSignature, HirId, HirInstruction,
    HirParam, HirPhi, HirTerminator, HirType, HirValueKind,
};
use indexmap::IndexMap;
use petgraph::visit::EdgeRef; // For .source() method on edges
use std::collections::{HashMap, HashSet};

use crate::hir::{IdHasher, IdMap};

/// The builder's own maps and sets, keyed by ids and interned names and
/// hashed like the HIR's own maps, on lookups made for every variable
/// read.
type IdHashMap<K, V> = HashMap<K, V, IdHasher>;
type IdHashSet<K> = HashSet<K, IdHasher>;
use std::sync::Arc;
use zyntax_typed_ast::{
    ConstValue, InternedString, Type,
    typed_ast::{TypedExpression, TypedNode, TypedStatement},
};

/// Kernel types recognised in `compute()` body statements (M2).
///
/// `@kernel elementwise` / `@kernel reduce` inside a compute body are
/// lowered by the grammar into a sentinel call statement:
///   `Call { callee: Variable("kernel"), args: [Variable("elementwise")] }`
/// `extract_kernel_type` scans the body for that call and returns the
/// matching variant.
#[derive(Debug, Clone, PartialEq)]
enum ComputeKernelType {
    /// `@kernel elementwise` — each output element independently computed.
    Elementwise,
    /// `@kernel reduce` — body accumulates a scalar result.
    Reduce,
    /// No `@kernel` directive; fall back to runtime dispatch.
    Generic,
}

/// Classification of the type the `?` operator is applied to.
/// Both forms compile to a CondBranch on the discriminant; they
/// differ in what payload the error path's early return constructs.
#[derive(Debug, Clone)]
enum TryTarget {
    /// `Result<T, E>` — early-return re-wraps the extracted Err value.
    Result { ok: Type, err: Type },
    /// `Option<T>` — early-return constructs a bare `None`.
    Option { inner: Type },
}

/// Internal alias used when lowering `compute(...) { ... }` expressions.
/// This must not collide with user code.
const INTERNAL_COMPUTE_ALIAS: &str = "__internal_compute_dispatch";
const INTERNAL_RENDER_EVENT_ALIAS: &str = "__internal_render_event";
const INTERNAL_STREAM_EVENT_ALIAS: &str = "__internal_stream_event";

/// SSA builder state
/// Look up an entry in `function_symbols` by the resolved-string
/// form of its `InternedString` key. Used as a fallback when the
/// direct InternedString lookup misses because two `InternedString`
/// instances carry the same underlying global string but compare
/// unequal at the `IndexMap` key level (different interner arenas).
///
/// O(N) in the map size; only called on the call-resolution
/// fall-through path after the direct lookup has already missed,
/// so the cost is amortised against the much rarer Indirect
/// fallback.
fn lookup_by_resolved_name(map: &IndexMap<InternedString, HirId>, target: &str) -> Option<HirId> {
    map.iter()
        .find(|(k, _)| k.as_str() == Some(target))
        .map(|(_, v)| *v)
}

/// Same shape for `extern_link_names: IndexMap<InternedString, String>`.
fn lookup_link_by_resolved_name(
    map: &IndexMap<InternedString, String>,
    target: &str,
) -> Option<String> {
    map.iter()
        .find(|(k, _)| k.as_str() == Some(target))
        .map(|(_, v)| v.clone())
}

/// A type-appropriate zero `HirConstant` for a given `HirType`.
///
/// Used by the lambda-body translator when a block-bodied closure has
/// no trailing expression — we still need a value-typed operand for
/// the synthesised `Return`. Falls back to `I32(0)` for shapes that
/// don't have an obvious zero (struct, opaque, closure values); the
/// closure semantics in those cases are best-effort until the broader
/// "block-as-expression" lowering lands.
fn default_const_for(ty: &HirType) -> crate::hir::HirConstant {
    use crate::hir::HirConstant;
    match ty {
        HirType::I8 => HirConstant::I8(0),
        HirType::I16 => HirConstant::I16(0),
        HirType::I32 => HirConstant::I32(0),
        HirType::I64 => HirConstant::I64(0),
        HirType::U8 => HirConstant::U8(0),
        HirType::U16 => HirConstant::U16(0),
        HirType::U32 => HirConstant::U32(0),
        HirType::U64 => HirConstant::U64(0),
        HirType::F32 => HirConstant::F32(0.0),
        HirType::F64 => HirConstant::F64(0.0),
        HirType::Bool => HirConstant::Bool(false),
        _ => HirConstant::I32(0),
    }
}

/// The integer constant `n` at type `ty`.
fn int_const_for(ty: &HirType, n: i128) -> crate::hir::HirConstant {
    use crate::hir::HirConstant;
    match ty {
        HirType::I8 => HirConstant::I8(n as i8),
        HirType::I16 => HirConstant::I16(n as i16),
        HirType::I32 => HirConstant::I32(n as i32),
        HirType::U8 => HirConstant::U8(n as u8),
        HirType::U16 => HirConstant::U16(n as u16),
        HirType::U32 => HirConstant::U32(n as u32),
        HirType::U64 => HirConstant::U64(n as u64),
        HirType::USize => HirConstant::USize(n as u64),
        HirType::ISize => HirConstant::ISize(n as i64),
        _ => HirConstant::I64(n as i64),
    }
}

// Aggregate-aware size in bytes for an HIR type. Needed by array-literal
// lowering: bench n-body `[sun, jupiter, ...]` allocates 5 × 56-byte `Body`
// structs; without walking into `HirType::Struct`/`Array` the per-elem
// stride falls back to 8, so each 56-byte memcpy overlaps the next slot
// and Bodies 2..4 read uninitialised stack → NaN → `as i64` (fcvt_to_sint)
// traps as UDF 0xc11f at runtime. Mirrors `size_of_hir_ty` in
// `aggregate_split.rs`; kept local to avoid widening that module's API.
//
// Shared with `drop_glue`, which reads a field back out of the layout
// this computes. The two have to agree on where a field sits or a
// release reads one from the wrong offset.
/// The `{ data, len, capacity }` header every list value points at.
pub(crate) fn list_header_type() -> HirType {
    HirType::Struct(crate::hir::HirStructType {
        name: Some(InternedString::new_global("List")),
        fields: vec![HirType::I64, HirType::I64, HirType::I64].into(),
        packed: false,
    })
}

/// Whether a value of this type is a list header, on the heap: the
/// header itself or a pointer to it, since a call hands one back as
/// the struct and a local names it through the pointer.
pub(crate) fn is_list_header(ty: &HirType) -> bool {
    let s = match ty {
        HirType::Ptr(inner) => match &**inner {
            HirType::Struct(s) => s,
            _ => return false,
        },
        HirType::Struct(s) => s,
        _ => return false,
    };
    s.fields.len() == 3
        && s.name
            .and_then(|n| n.resolve_global())
            .is_some_and(|n| n == "List")
}

pub(crate) fn hir_ty_size(ty: &HirType) -> usize {
    match ty {
        HirType::Bool | HirType::I8 | HirType::U8 => 1,
        HirType::I16 | HirType::U16 => 2,
        HirType::I32 | HirType::U32 | HirType::F32 => 4,
        HirType::I64 | HirType::U64 | HirType::F64 => 8,
        HirType::Ptr(_) | HirType::USize | HirType::ISize => crate::target_pointer_size(),
        HirType::I128 | HirType::U128 => 16,
        HirType::Struct(_) => crate::value_layout::size_of_hir_ty(ty).max(1),
        HirType::Array(elem, n) => hir_ty_size(elem).saturating_mul(*n as usize),
        HirType::Union(u) => crate::value_layout::union_layout(u).size,
        _ => 8,
    }
}

/// Whether a declared list element type may override what the literal
/// infers about itself. An integer literal types as i64 and a float
/// literal as f64, so the annotation is what says how wide the slots
/// really are, but it may only say so within one class of scalar: a
/// `List<Body>` annotation over float elements describes a different
/// layout rather than a wider one, and following it would store the
/// elements under a size they do not have.
fn elem_layouts_agree(declared: &Type, inferred: &Type) -> bool {
    use zyntax_typed_ast::PrimitiveType as P;
    let class = |t: &Type| match t {
        Type::Primitive(p) => match p {
            P::I8 | P::I16 | P::I32 | P::I64 | P::I128 | P::ISize => Some("int"),
            P::U8 | P::U16 | P::U32 | P::U64 | P::U128 | P::USize => Some("uint"),
            P::F32 | P::F64 => Some("float"),
            P::Bool => Some("bool"),
            P::Char => Some("char"),
            P::String => Some("string"),
            P::Unit => Some("unit"),
        },
        _ => None,
    };
    if matches!(inferred, Type::Any | Type::Unknown | Type::Never) {
        return true;
    }
    match (class(declared), class(inferred)) {
        // Signed and unsigned share a layout, and a literal carries no
        // sign of its own, so an annotation may pick either.
        (Some(a), Some(b)) => a == b || matches!((a, b), ("int", "uint") | ("uint", "int")),
        _ => declared == inferred,
    }
}

/// Map a scalar type name (`i8`, `u32`, `f64`, …) to its `HirType`. Used
/// to read the element type named in a typed memory intrinsic.
fn scalar_hir_type(name: &str) -> Option<HirType> {
    Some(match name {
        "i8" => HirType::I8,
        "i16" => HirType::I16,
        "i32" => HirType::I32,
        "i64" => HirType::I64,
        "u8" => HirType::U8,
        "u16" => HirType::U16,
        "u32" => HirType::U32,
        "u64" => HirType::U64,
        "f32" => HirType::F32,
        "f64" => HirType::F64,
        _ => return None,
    })
}

/// Map a SIMD short alias (`i8x16`, `i32x4`, `f32x4`, …) to a vector
/// `HirType`, mirroring the type resolver's `<prim>x<lanes>` spelling.
fn simd_alias_hir_type(name: &str) -> Option<HirType> {
    let (prim, lanes) = name.split_once('x')?;
    let elem = scalar_hir_type(prim)?;
    let lanes: u32 = lanes.parse().ok()?;
    (lanes > 0).then(|| HirType::Vector(Box::new(elem), lanes))
}

/// The largest body whose predecessor index a debug build checks
/// against a scan of every terminator.
#[cfg(debug_assertions)]
const SCANNED_PREDS_MAX_BLOCKS: usize = 512;

/// The blocks whose terminator branches to each block, and what each
/// block's terminator was last read to target. Only the edges
/// `current_preds_of` counts are kept: branches, conditional branches
/// and switches.
#[derive(Default)]
struct TermIndex {
    by_target: IdHashMap<HirId, smallvec::SmallVec<[HirId; 4]>>,
    targets_of: IdHashMap<HirId, smallvec::SmallVec<[HirId; 2]>>,
}

impl TermIndex {
    fn targets(term: &HirTerminator) -> smallvec::SmallVec<[HirId; 2]> {
        let mut out = smallvec::SmallVec::new();
        match term {
            HirTerminator::Branch { target } => out.push(*target),
            HirTerminator::CondBranch {
                true_target,
                false_target,
                ..
            } => {
                out.push(*true_target);
                if false_target != true_target {
                    out.push(*false_target);
                }
            }
            HirTerminator::Switch { cases, default, .. } => {
                out.push(*default);
                for (_, b) in cases {
                    if !out.contains(b) {
                        out.push(*b);
                    }
                }
            }
            _ => {}
        }
        out
    }

    /// Re-read `block`'s terminator.
    fn update(&mut self, block: HirId, term: Option<&HirTerminator>) {
        if let Some(old) = self.targets_of.remove(&block) {
            for t in old {
                if let Some(sources) = self.by_target.get_mut(&t) {
                    sources.retain(|s| *s != block);
                }
            }
        }
        let Some(term) = term else {
            return;
        };
        let new = Self::targets(term);
        for t in &new {
            self.by_target.entry(*t).or_default().push(block);
        }
        if !new.is_empty() {
            self.targets_of.insert(block, new);
        }
    }
}

/// Named module storage available to a function during SSA construction.
pub type ModuleGlobals = IndexMap<InternedString, (HirId, HirType)>;

pub struct SsaBuilder {
    /// Current function being built
    function: HirFunction,
    /// Variable definitions per block
    definitions: IdMap<HirId, IdMap<InternedString, HirId>>,
    /// Incomplete phi nodes to be filled
    incomplete_phis: IdMap<(HirId, InternedString), HirId>,
    /// Variable counter for versioning
    var_counter: IdMap<InternedString, u32>,
    /// Type information for variables
    var_types: IdMap<InternedString, HirType>,
    /// TypedAST type information for variables (preserves nominal types for method dispatch)
    var_typed_ast_types: IdMap<InternedString, Type>,
    /// Sealed blocks (all predecessors known)
    sealed_blocks: IdHashSet<HirId>,
    /// Filled blocks (all definitions complete)
    filled_blocks: IdHashSet<HirId>,
    /// Type registry for field lookups and type information
    type_registry: Arc<zyntax_typed_ast::TypeRegistry>,
    /// Arena for interning strings
    arena: Arc<std::sync::Mutex<zyntax_typed_ast::AstArena>>,
    /// Generated closure functions (collected during translation)
    closure_functions: Vec<HirFunction>,
    /// Function symbol table for resolving function references
    function_symbols: Arc<IndexMap<InternedString, HirId>>,
    /// Generated string globals (collected during translation)
    string_globals: Vec<crate::hir::HirGlobal>,
    /// Track which variables are written in each block (for loop phi placement)
    variable_writes: IdMap<HirId, IdHashSet<InternedString>>,
    /// Flag: after IDF placement, don't create new phis
    idf_placement_done: bool,
    /// Values replaced by another while phis are filled, applied to
    /// the instruction stream in one pass by
    /// [`Self::apply_substitutions`]; a read resolves through it
    /// meanwhile. Walking the function per replaced value cost the
    /// square of a loop-heavy body.
    pending_subst: IdHashMap<HirId, HirId>,
    /// Which blocks branch to each block, by their terminators, while the
    /// predecessor lists are not yet exact. Built on the first read that
    /// needs it; each terminator written since is listed in `term_dirty`
    /// and re-read before the next lookup. `None` after the function
    /// being built is swapped out, which rebuilds it.
    term_index: Option<TermIndex>,
    term_dirty: Vec<HirId>,
    /// `ZYNTAX_SSA_TRACE=1` traces variable reads; read once.
    ssa_trace: bool,
    /// Set once the predecessor lists were recomputed from the
    /// terminators and no block has been wired since: they are then
    /// the truth, and a read need not consult every terminator.
    edges_exact: bool,
    /// The dominator tree while the CFG stands still, for the back-edge
    /// test each self-referencing phi incoming asks.
    dominators: Option<crate::osr::Dominators>,
    /// Current match context (scrutinee and discriminant for pattern matching)
    match_context: Option<MatchContext>,
    /// Element type a list/array literal is being assigned INTO.
    ///
    /// A literal types itself from its elements, so `[10, 20, 30]` is a
    /// list of i32 whatever it is being stored in. Left at that, a
    /// `let xs: List<i64>` lays the data out with a 4-byte stride and
    /// then reads it back 8 bytes at a time. The annotation is the
    /// authority, so the binding pushes it down here.
    expected_elem_ty: Option<Type>,
    /// Whether the literal being translated is bound to a growable list
    /// (`let xs: List<T> = [...]`, or a `List<T>` parameter), and so
    /// belongs on the heap.
    expected_growable: bool,
    /// Continuation block for control flow expressions (if/match)
    /// When set, indicates that control flow has branched and this is the merge/end block
    continuation_block: Option<HirId>,
    /// Original return type from TypedAST (for auto-wrapping Result returns)
    original_return_type: Option<Type>,
    /// Variables that have their address taken (need stack allocation)
    address_taken_vars: IdHashSet<InternedString>,
    /// Stack slots for address-taken variables (var name -> alloca result)
    stack_slots: IndexMap<InternedString, HirId>,
    /// Module globals by name, with the global's id and type. A name a
    /// `let` or parameter binds in this function shadows the global.
    module_globals: Option<Arc<ModuleGlobals>>,
    /// Address values for the globals this function has touched.
    global_refs: IndexMap<InternedString, HirId>,
    /// The one undefined value of each scalar type, see `create_undef`.
    shared_undefs: IdHashMap<HirType, HirId>,
    /// The values already made for a scalar constant, by constant, so a
    /// constant read in many places is one value. See `create_value`.
    shared_constants: IdHashMap<(u8, u128), smallvec::SmallVec<[HirId; 2]>>,
    /// Every name a `let` in this function binds, whatever its type.
    let_names: IdHashSet<InternedString>,
    /// External function link names (alias -> ZRTL symbol)
    /// e.g., "tensor_add" -> "$Tensor$add"
    extern_link_names: Arc<IndexMap<InternedString, String>>,
    /// Captured yield values for active compute-expression lowering contexts.
    /// Empty outside compute expression translation.
    compute_yield_stack: Vec<Vec<HirId>>,
    /// After a `@kernel elementwise` SIMD loop is emitted inside a
    /// `compute()` expression, this field holds the `after_block` ID.
    /// `process_statement` picks it up and redirects the current block so
    /// that subsequent statements land in the correct block.
    simd_continue_block: Option<HirId>,
    /// Default parameter info for functions with optional parameters.
    /// Maps function name -> `Vec<TypedParameter>` (for filling in defaults at call sites).
    function_default_params:
        Arc<IndexMap<InternedString, Vec<zyntax_typed_ast::typed_ast::TypedParameter>>>,
    /// Return types for user-defined functions.
    /// Maps function name -> Type (for resolving call expression types when parser sets Unit).
    function_return_types: Arc<IndexMap<InternedString, Type>>,
    /// Declared parameter types per function, extern included, so a
    /// call site can coerce each argument to what the callee declared.
    function_param_types: Arc<IndexMap<InternedString, Vec<Type>>>,
    /// Phase H, M1.3: effect-operation index for the enclosing
    /// function. If `self.function.signature.effects` is non-empty,
    /// the caller (LoweringContext) builds this map from the
    /// `@effect(E)` declarations' operations and passes it in via
    /// `with_effect_op_map`. The SSA builder consults it when
    /// translating `TypedExpression::Call`: a call to a name in this
    /// map becomes `HirInstruction::PerformEffect` rather than a
    /// regular `HirInstruction::Call`.
    ///
    /// Key: operation name (e.g. `"get"`).
    /// Value: `(effect_id, return_type)` from the corresponding
    /// `HirEffectOp`.
    effect_op_map: IndexMap<InternedString, (HirId, HirType)>,
    /// Phase H Tier 3: the set of parameter NAMES that have type
    /// `Resume<T>` in the enclosing function. When the SSA builder
    /// translates a call whose callee is `TypedExpression::Variable(name)`
    /// and `name` is in this set, the call is rewritten to
    /// `HirCallable::Symbol("__zyntax_effect_resume")` taking
    /// `(callee_value, supplied_arg)`. The runtime symbol then walks
    /// the `Resume<T>` struct to advance the caller's state machine.
    ///
    /// Names rather than HirIds because the SSA builder mints fresh
    /// per-param HirIds at `build_from_typed_cfg` time (see
    /// `Parameter(idx)` value-kind path) — those don't match the
    /// `hir_func.signature.params[i].id` the lowering context sees.
    /// Name-based lookup is unambiguous since we already match on
    /// `Variable(name)` for the call.
    ///
    /// Populated by `LoweringContext::convert_function` for handler
    /// functions whose source-level declaration includes a `Resume<T>`
    /// parameter — matching the `is_resumable` detection at
    /// `lowering.rs:2962`.
    resume_param_names: HashSet<InternedString>,

    /// Original typed-AST parameter types, keyed by parameter name.
    /// The HIR's `param.ty: HirType` strips generic type-args, so
    /// `Array<Body>` arrives as a bare `Named` without `<Body>`. We
    /// need the un-stripped form to chase element types through
    /// `resolve_expr_type::Index`. The lowering layer fills this in
    /// before `build_from_typed_cfg` runs; empty otherwise.
    preset_param_typed_ast_types: IndexMap<InternedString, Type>,

    /// Source-side names that should be rewritten to direct HIR
    /// intrinsics at call-site lowering time. Populated at construction
    /// with the stdlib intrinsic-aliased functions (e.g. `sqrt` →
    /// `Intrinsic::Sqrt`). When the Call handler sees a callee
    /// `Variable(name)` whose name is in this map, it emits
    /// `HirCallable::Intrinsic(..)` instead of
    /// `HirCallable::Function(..)`, so the body in `prelude.zynml`
    /// (a stub returning the argument) is never lowered — every call
    /// becomes a single Cranelift `fsqrt` (or libm-backed `sin`/`cos`)
    /// instruction.
    intrinsic_alias_map: IndexMap<InternedString, crate::hir::Intrinsic>,
    /// When set, the next `@reference`-class struct literal that
    /// gets lowered uses this pointer as its allocation site INSTEAD
    /// of emitting a fresh `Malloc`. Used by the array-of-`@reference`
    /// literal lowering to pool-allocate the N bodies into one
    /// contiguous buffer: spatial locality on cache-bound architectures
    /// (x86 GHA runners) gets you the value-type access pattern while
    /// preserving the pointer-array semantics user code expects.
    ///
    /// Always `None` outside the array-of-`@reference` literal path.
    /// The array lowering pushes a slot pointer before each element
    /// expression and clears it immediately after, so nested struct
    /// literals don't get accidentally placed.
    array_pool_placement: Option<HirId>,
    /// Wrapper-class registry for compiler-known built-in types
    /// (`Fiber<T>`, future `SimdVector<T, N>`, ...). The `MethodCall`
    /// handler consults this before normal trait method resolution.
    ///
    /// `Arc` shared with the runtime so embedders
    /// (`zyntax_embed::ZyntaxRuntime`) can register additional
    /// built-in classes via `runtime.register_builtin_class(...)`
    /// before any compilation runs. Callers that don't need
    /// extensibility use `BuiltinRegistry::with_defaults`.
    builtin_registry: Arc<crate::builtin_class::BuiltinRegistry>,
    /// Set of function names whose declaration was a `fiber def`
    /// (signature.is_fiber == true). The Call handler consults this
    /// to detect when a call should lower to `FiberNew` instead of
    /// a regular `Call(Function)` — calling a fiber def constructs
    /// a paused fiber rather than running the body synchronously.
    ///
    /// Populated by lowering before any body is processed (fiber
    /// defs can be called from anywhere).
    fiber_fn_names: Arc<HashSet<InternedString>>,
    /// Names this program declares with a body of its own. The Call
    /// handler consults it before the intrinsic alias map: a name the
    /// program defines is that definition, not a built-in that happens
    /// to share the spelling.
    body_fn_names: Arc<HashSet<InternedString>>,
    /// Types whose fields `convert_type` is part-way through expanding.
    ///
    /// A type that reaches itself through one of its own fields would
    /// otherwise expand forever. Consulted by [`SsaBuilder::convert_type`],
    /// which hands back an unexpanded pointer to the name instead of
    /// descending a second time.
    converting: std::cell::RefCell<HashSet<InternedString>>,
    /// Statement lists nested in expressions split so far; names each
    /// split's hidden locals apart from the others'.
    nested_splits: u32,
    /// `with` scopes found in nested statement lists, by the function
    /// whose blocks they name.
    nested_with_scopes: Vec<(HirId, crate::typed_cfg::WithScopeInfo)>,
    /// The innermost loop around the block being lowered, as (continue
    /// target, exit): what a `break` or `continue` in a nested statement
    /// list with no loop of its own acts on.
    enclosing_loop: Option<(HirId, HirId)>,
}

/// Context for pattern matching
#[derive(Debug, Clone)]
struct MatchContext {
    /// The scrutinee value being matched
    scrutinee_value: HirId,
    /// The extracted discriminant (for union types)
    discriminant_value: Option<HirId>,
    /// The union type being matched (if applicable)
    union_type: Option<Box<crate::hir::HirUnionType>>,
    /// The scrutinee's typed-AST type — used by pattern binders to
    /// recover the typed-AST type of an extracted variant payload
    /// (e.g. `case Some(e) { e.method() }`: the HIR `e.ty` is the
    /// variant's HirType, but downstream method dispatch needs the
    /// typed-AST type, which only the scrutinee's `Type::Optional`
    /// / `Type::Result` carries).
    scrutinee_typed_ast_type: Option<Type>,
}

/// SSA form representation
#[derive(Debug)]
pub struct SsaForm {
    pub function: HirFunction,
    /// Closure functions generated during translation
    pub closure_functions: Vec<HirFunction>,
    /// String globals generated during translation
    pub string_globals: Vec<crate::hir::HirGlobal>,
    /// `with` scopes in statement lists nested in expressions, by the
    /// function (this one or a closure) whose blocks they name.
    pub with_scopes: Vec<(HirId, crate::typed_cfg::WithScopeInfo)>,
}

/// Phi node during construction
#[derive(Debug, Clone)]
pub struct PhiNode {
    pub result: HirId,
    pub variable: InternedString,
    pub block: HirId,
    pub operands: Vec<(HirId, HirId)>, // (value, predecessor_block)
}

/// Where a typed CFG needs each written variable's value, so that a phi is
/// placed only where something reads it.
struct VariableLiveness {
    uses: rustc_hash::FxHashMap<InternedString, VariableUses>,
    /// The CFG predecessors of each block, by node index.
    preds: Vec<Vec<u32>>,
    /// The variable each block was last found live for, and last written by.
    live: Vec<u32>,
    written: Vec<u32>,
    round: u32,
}

/// The blocks that read a variable before writing it, and those that
/// write it whatever path runs through them.
#[derive(Default)]
struct VariableUses {
    exposed: Vec<u32>,
    killed: Vec<u32>,
}

impl VariableLiveness {
    fn of(
        cfg: &crate::typed_cfg::TypedControlFlowGraph,
        variables: impl Iterator<Item = InternedString>,
    ) -> Self {
        use crate::typed_cfg::TypedTerminator;
        use zyntax_typed_ast::names::{for_each_name_in_expression, for_each_name_in_statement};
        use zyntax_typed_ast::typed_ast::BinaryOp;

        /// Note a read of `name` in block `at`, unless a write there came first.
        fn read(
            uses: &mut rustc_hash::FxHashMap<InternedString, VariableUses>,
            at: u32,
            name: InternedString,
        ) {
            if let Some(u) = uses.get_mut(&name)
                && u.killed.last() != Some(&at)
                && u.exposed.last() != Some(&at)
            {
                u.exposed.push(at);
            }
        }

        let mut uses: rustc_hash::FxHashMap<InternedString, VariableUses> =
            variables.map(|v| (v, VariableUses::default())).collect();
        let count = cfg.graph.node_count();
        let mut preds: Vec<Vec<u32>> = vec![Vec::new(); count];
        for edge in cfg.graph.edge_references() {
            preds[edge.target().index()].push(edge.source().index() as u32);
        }
        for node in cfg.graph.node_indices() {
            let at = node.index() as u32;
            let block = &cfg.graph[node];
            // A jump out of the middle of the block leaves before the
            // writes that follow it.
            let whole = !cfg.loop_of.contains_key(&block.id)
                || crate::typed_cfg::escaping_jumps(block) == (false, false);
            if let Some(check) = &block.pattern_check {
                for_each_name_in_expression(&check.scrutinee, &mut |n| read(&mut uses, at, n));
            }
            for stmt in &block.statements {
                let written = match &stmt.node {
                    TypedStatement::Let(l) => l.initializer.as_ref().map(|init| {
                        for_each_name_in_expression(init, &mut |n| read(&mut uses, at, n));
                        l.name
                    }),
                    TypedStatement::Expression(e) => match &e.node {
                        TypedExpression::Binary(b)
                            if matches!(b.op, BinaryOp::Assign)
                                && let TypedExpression::Variable(name) = &b.left.node =>
                        {
                            for_each_name_in_expression(&b.right, &mut |n| read(&mut uses, at, n));
                            Some(*name)
                        }
                        _ => {
                            for_each_name_in_expression(e, &mut |n| read(&mut uses, at, n));
                            None
                        }
                    },
                    other => {
                        for_each_name_in_statement(other, &mut |n| read(&mut uses, at, n));
                        None
                    }
                };
                if let Some(name) = written
                    && whole
                    && let Some(u) = uses.get_mut(&name)
                    && u.killed.last() != Some(&at)
                {
                    u.killed.push(at);
                }
            }
            match &block.terminator {
                TypedTerminator::CondBranch { condition: e, .. }
                | TypedTerminator::Return(Some(e)) => {
                    for_each_name_in_expression(e, &mut |n| read(&mut uses, at, n));
                }
                _ => {}
            }
        }
        Self {
            uses,
            preds,
            live: vec![0; count],
            written: vec![0; count],
            round: 0,
        }
    }

    /// Settle where `var` is live on entry; [`Self::is_live`] then answers
    /// for it. False when nothing reads it across a block.
    fn select(&mut self, var: InternedString) -> bool {
        let Some(uses) = self.uses.get(&var) else {
            return false;
        };
        if uses.exposed.is_empty() {
            return false;
        }
        self.round += 1;
        for &b in &uses.killed {
            self.written[b as usize] = self.round;
        }
        let mut work = uses.exposed.clone();
        for &b in &work {
            self.live[b as usize] = self.round;
        }
        while let Some(b) = work.pop() {
            for &p in &self.preds[b as usize] {
                let at = p as usize;
                if self.live[at] != self.round && self.written[at] != self.round {
                    self.live[at] = self.round;
                    work.push(p);
                }
            }
        }
        true
    }

    fn is_live(&self, block: petgraph::graph::NodeIndex) -> bool {
        self.live[block.index()] == self.round
    }
}

/// Dominance information for SSA construction
/// Computed using Cooper-Harvey-Kennedy algorithm
#[derive(Debug, Clone)]
struct DominanceInfo {
    /// Immediate dominator for each block
    idom: IdMap<HirId, HirId>,
    /// Dominance frontiers for each block
    dom_frontier: IdMap<HirId, IdHashSet<HirId>>,
    /// Reverse postorder traversal
    rpo: Vec<HirId>,
}

impl DominanceInfo {
    /// Compute dominance information from TypedCFG
    fn compute(cfg: &crate::typed_cfg::TypedControlFlowGraph) -> Self {
        use petgraph::Direction;
        use petgraph::visit::Dfs;

        // Step 1: Compute reverse postorder (RPO)
        let mut rpo = Vec::new();
        let mut visited = HashSet::new();
        Self::postorder_dfs(cfg, cfg.entry, &mut visited, &mut rpo);
        rpo.reverse();

        // Step 2: Compute immediate dominators using Cooper-Harvey-Kennedy
        let mut idom: IdMap<HirId, HirId> = IdMap::default();
        let entry_id = cfg.node_map[&cfg.entry];
        idom.insert(entry_id, entry_id); // Entry dominates itself

        // Each block's position in the reverse postorder, which the
        // intersections walk by.
        let rpo_map: IdHashMap<HirId, usize> = rpo
            .iter()
            .enumerate()
            .map(|(i, &idx)| (cfg.graph[idx].id, i))
            .collect();
        let mut changed = true;
        while changed {
            changed = false;
            for &block_idx in rpo.iter().skip(1) {
                let block = &cfg.graph[block_idx];
                let block_id = block.id;

                // Find new idom from processed predecessors
                let mut new_idom = None;
                for edge in cfg.graph.edges_directed(block_idx, Direction::Incoming) {
                    let pred_idx = edge.source();
                    let pred_id = cfg.graph[pred_idx].id;

                    if idom.contains_key(&pred_id) {
                        new_idom = match new_idom {
                            None => Some(pred_id),
                            Some(current) => {
                                Some(Self::intersect(&idom, current, pred_id, &rpo_map))
                            }
                        };
                    }
                }

                if let Some(new_idom_val) = new_idom {
                    if idom.get(&block_id) != Some(&new_idom_val) {
                        idom.insert(block_id, new_idom_val);
                        changed = true;
                    }
                }
            }
        }

        // Step 3: Compute dominance frontiers
        let dom_frontier = Self::compute_frontiers(cfg, &idom);

        DominanceInfo {
            idom,
            dom_frontier,
            rpo: rpo.iter().map(|&idx| cfg.graph[idx].id).collect(),
        }
    }

    /// Postorder DFS traversal
    fn postorder_dfs(
        cfg: &crate::typed_cfg::TypedControlFlowGraph,
        node: petgraph::graph::NodeIndex,
        visited: &mut HashSet<petgraph::graph::NodeIndex>,
        postorder: &mut Vec<petgraph::graph::NodeIndex>,
    ) {
        if visited.contains(&node) {
            return;
        }
        visited.insert(node);

        for edge in cfg
            .graph
            .edges_directed(node, petgraph::Direction::Outgoing)
        {
            Self::postorder_dfs(cfg, edge.target(), visited, postorder);
        }

        postorder.push(node);
    }

    /// Find intersection of two dominators
    fn intersect(
        idom: &IdMap<HirId, HirId>,
        mut b1: HirId,
        mut b2: HirId,
        rpo_map: &IdHashMap<HirId, usize>,
    ) -> HirId {
        while b1 != b2 {
            while rpo_map.get(&b1).unwrap_or(&usize::MAX) > rpo_map.get(&b2).unwrap_or(&usize::MAX)
            {
                b1 = idom[&b1];
            }
            while rpo_map.get(&b2).unwrap_or(&usize::MAX) > rpo_map.get(&b1).unwrap_or(&usize::MAX)
            {
                b2 = idom[&b2];
            }
        }
        b1
    }

    /// Compute dominance frontiers
    fn compute_frontiers(
        cfg: &crate::typed_cfg::TypedControlFlowGraph,
        idom: &IdMap<HirId, HirId>,
    ) -> IdMap<HirId, IdHashSet<HirId>> {
        use petgraph::Direction;

        let mut frontiers: IdMap<HirId, IdHashSet<HirId>> = IdMap::default();

        for node_idx in cfg.graph.node_indices() {
            let block = &cfg.graph[node_idx];
            let block_id = block.id;

            // Get predecessors
            let preds: Vec<_> = cfg
                .graph
                .edges_directed(node_idx, Direction::Incoming)
                .map(|e| cfg.graph[e.source()].id)
                .collect();

            if preds.len() >= 2 {
                // Block with multiple predecessors - compute its dominance frontier
                for &pred in &preds {
                    let mut runner = pred;
                    // Walk up dominator tree from pred until we reach block's idom
                    while runner != idom.get(&block_id).copied().unwrap_or(block_id) {
                        frontiers
                            .entry(runner)
                            .or_insert_with(IdHashSet::default)
                            .insert(block_id);
                        let next_runner = idom.get(&runner).copied();
                        if next_runner.is_none() || next_runner == Some(runner) {
                            break; // Reached entry or self-dom
                        }
                        runner = next_runner.unwrap();
                    }
                }
            }
        }

        frontiers
    }

    /// Check if block `a` dominates block `b`
    fn dominates(&self, a: HirId, b: HirId) -> bool {
        let mut current = b;
        while let Some(&dom) = self.idom.get(&current) {
            if dom == a {
                return true;
            }
            if dom == current {
                break; // Reached entry
            }
            current = dom;
        }
        false
    }
}

/// The callee names that ask whether `a op b` on two 64-bit ints overflows.
pub const ADD_OVERFLOWS: &str = "%add_overflows";
pub const SUB_OVERFLOWS: &str = "%sub_overflows";
pub const MUL_OVERFLOWS: &str = "%mul_overflows";

/// Build the default source-name → HIR-intrinsic alias map.
///
/// Names are interned through the *global* interner — the same one
/// `func_name.resolve_global()` reads when the Call handler looks up
/// `intrinsic_alias_map.get(func_name)`. This guarantees the
/// stdlib-side `def sqrt(...)` call site, parsed through the typed-AST
/// pipeline (which interns via `InternedString::new_global`), resolves
/// to the same key inserted here.
fn default_intrinsic_alias_map() -> IndexMap<InternedString, crate::hir::Intrinsic> {
    let mut m = IndexMap::new();
    m.insert(
        InternedString::new_global("sqrt"),
        crate::hir::Intrinsic::Sqrt,
    );
    m.insert(
        InternedString::new_global("abs"),
        crate::hir::Intrinsic::Fabs,
    );
    m.insert(
        InternedString::new_global("pow"),
        crate::hir::Intrinsic::Pow,
    );
    m.insert(
        InternedString::new_global("floor"),
        crate::hir::Intrinsic::Floor,
    );
    m.insert(
        InternedString::new_global("fma"),
        crate::hir::Intrinsic::Fma,
    );
    // `free(p)` releases an `alloc<T>` buffer (ML roadmap Phase 0.3),
    // rewritten to a direct `Intrinsic::Free` call. `alloc` needs the
    // element type for sizing so it goes through `try_emit_simd_intrinsic`;
    // `free` takes just the pointer and fits the alias map.
    m.insert(
        InternedString::new_global("free"),
        crate::hir::Intrinsic::Free,
    );
    // Whether an operation on two 64-bit ints overflows. No source spells
    // these names, so no definition of a program takes their place.
    for (name, intrinsic) in [
        (ADD_OVERFLOWS, crate::hir::Intrinsic::AddOverflows),
        (SUB_OVERFLOWS, crate::hir::Intrinsic::SubOverflows),
        (MUL_OVERFLOWS, crate::hir::Intrinsic::MulOverflows),
    ] {
        m.insert(InternedString::new_global(name), intrinsic);
    }
    m
}

impl SsaBuilder {
    /// Construct an `SsaBuilder` using the default built-in registry.
    /// Most call sites use this — callers that need to register
    /// additional `BuiltinClass` entries (typically `zyntax_embed`)
    /// build a shared `Arc<BuiltinRegistry>` ahead of time and pass
    /// it through [`Self::with_builtin_registry`].
    pub fn new(
        function: HirFunction,
        type_registry: Arc<zyntax_typed_ast::TypeRegistry>,
        arena: Arc<std::sync::Mutex<zyntax_typed_ast::AstArena>>,
        function_symbols: Arc<IndexMap<InternedString, HirId>>,
    ) -> Self {
        Self::with_builtin_registry(
            function,
            type_registry,
            arena,
            function_symbols,
            Arc::new(crate::builtin_class::BuiltinRegistry::with_defaults()),
        )
    }

    /// Like [`Self::new`] but with an externally-managed
    /// `BuiltinRegistry`. The runtime owns the registry as an
    /// `Arc<BuiltinRegistry>` populated with defaults plus any
    /// embedder-registered classes, and clones the `Arc` into every
    /// per-function builder.
    pub fn with_builtin_registry(
        function: HirFunction,
        type_registry: Arc<zyntax_typed_ast::TypeRegistry>,
        arena: Arc<std::sync::Mutex<zyntax_typed_ast::AstArena>>,
        function_symbols: Arc<IndexMap<InternedString, HirId>>,
        builtin_registry: Arc<crate::builtin_class::BuiltinRegistry>,
    ) -> Self {
        Self {
            function,
            definitions: IdMap::default(),
            incomplete_phis: IdMap::default(),
            var_counter: IdMap::default(),
            var_types: IdMap::default(),
            var_typed_ast_types: IdMap::default(),
            sealed_blocks: IdHashSet::default(),
            filled_blocks: IdHashSet::default(),
            type_registry,
            arena,
            closure_functions: Vec::new(),
            function_symbols,
            string_globals: Vec::new(),
            variable_writes: IdMap::default(),
            idf_placement_done: false,
            pending_subst: IdHashMap::default(),
            term_index: None,
            term_dirty: Vec::new(),
            ssa_trace: std::env::var_os("ZYNTAX_SSA_TRACE").is_some(),
            edges_exact: false,
            dominators: None,
            match_context: None,
            expected_elem_ty: None,
            expected_growable: false,
            continuation_block: None,
            original_return_type: None,
            address_taken_vars: IdHashSet::default(),
            stack_slots: IndexMap::new(),
            module_globals: None,
            global_refs: IndexMap::new(),
            shared_undefs: IdHashMap::default(),
            shared_constants: IdHashMap::default(),
            let_names: IdHashSet::default(),
            extern_link_names: Arc::default(),
            compute_yield_stack: Vec::new(),
            simd_continue_block: None,
            function_default_params: Arc::default(),
            function_return_types: Arc::default(),
            function_param_types: Arc::default(),
            effect_op_map: IndexMap::new(),
            resume_param_names: HashSet::new(),
            preset_param_typed_ast_types: IndexMap::new(),
            intrinsic_alias_map: default_intrinsic_alias_map(),
            array_pool_placement: None,
            builtin_registry,
            fiber_fn_names: Arc::default(),
            body_fn_names: Arc::default(),
            converting: Default::default(),
            nested_splits: 0,
            nested_with_scopes: Vec::new(),
            enclosing_loop: None,
        }
    }

    /// Create an `SsaBuilder` that wraps an existing `HirFunction`.
    ///
    /// Intended for tests and for code that directly emits HIR blocks
    /// (e.g. via `emit_elementwise_simd_loop`) without going through the
    /// full frontend pipeline.  All blocks present in `function` at
    /// construction time are pre-registered in the `definitions` map.
    pub fn new_from_function(function: HirFunction) -> Self {
        use std::sync::Mutex;
        let type_registry = Arc::new(zyntax_typed_ast::TypeRegistry::new());
        let arena = Arc::new(Mutex::new(zyntax_typed_ast::AstArena::new()));
        let mut builder = Self {
            definitions: IdMap::default(),
            incomplete_phis: IdMap::default(),
            var_counter: IdMap::default(),
            var_types: IdMap::default(),
            var_typed_ast_types: IdMap::default(),
            sealed_blocks: IdHashSet::default(),
            filled_blocks: IdHashSet::default(),
            type_registry,
            arena,
            closure_functions: Vec::new(),
            function_symbols: Arc::default(),
            string_globals: Vec::new(),
            variable_writes: IdMap::default(),
            idf_placement_done: false,
            pending_subst: IdHashMap::default(),
            term_index: None,
            term_dirty: Vec::new(),
            ssa_trace: std::env::var_os("ZYNTAX_SSA_TRACE").is_some(),
            edges_exact: false,
            dominators: None,
            match_context: None,
            expected_elem_ty: None,
            expected_growable: false,
            continuation_block: None,
            original_return_type: None,
            address_taken_vars: IdHashSet::default(),
            stack_slots: IndexMap::new(),
            module_globals: None,
            global_refs: IndexMap::new(),
            shared_undefs: IdHashMap::default(),
            shared_constants: IdHashMap::default(),
            let_names: IdHashSet::default(),
            extern_link_names: Arc::default(),
            compute_yield_stack: Vec::new(),
            simd_continue_block: None,
            function_default_params: Arc::default(),
            function_return_types: Arc::default(),
            function_param_types: Arc::default(),
            effect_op_map: IndexMap::new(),
            resume_param_names: HashSet::new(),
            preset_param_typed_ast_types: IndexMap::new(),
            intrinsic_alias_map: default_intrinsic_alias_map(),
            array_pool_placement: None,
            builtin_registry: Arc::new(crate::builtin_class::BuiltinRegistry::with_defaults()),
            fiber_fn_names: Arc::default(),
            body_fn_names: Arc::default(),
            converting: Default::default(),
            nested_splits: 0,
            nested_with_scopes: Vec::new(),
            enclosing_loop: None,
            function,
        };
        // Pre-register all existing blocks in the definitions map
        let block_ids: Vec<HirId> = builder.function.blocks.keys().copied().collect();
        for blk in block_ids {
            builder.definitions.insert(blk, IdMap::default());
        }
        builder
    }

    /// Consume the builder and return the completed `HirFunction`.
    ///
    /// Construction leaves behind undefined values nothing reads: a
    /// variable read on a path no definition reaches gets one per block,
    /// and most are substituted away or never used. They are dropped
    /// here, since every later consumer sizes itself by the value table.
    pub fn finish(mut self) -> HirFunction {
        self.function.sweep_unreferenced_values();
        self.function
    }

    /// Allocate a new HIR value in the function (convenience for tests and direct emitters).
    pub fn alloc_value(&mut self, ty: HirType, kind: HirValueKind) -> HirId {
        self.function.create_value(ty, kind)
    }

    /// Append an instruction to a block (convenience for tests and direct emitters).
    pub fn push_instruction(&mut self, block_id: HirId, inst: HirInstruction) {
        if let Some(blk) = self.function.blocks.get_mut(&block_id) {
            blk.add_instruction(inst);
        }
    }

    /// Set the terminator on a block (convenience for tests and direct emitters).
    pub fn set_terminator(&mut self, block_id: HirId, term: HirTerminator) {
        if let Some(blk) = self.function.blocks.get_mut(&block_id) {
            blk.set_terminator(term);
        }
    }

    /// Create SsaBuilder with original return type information
    /// This is needed for auto-wrapping return values in Result::Ok for error union types
    pub fn with_return_type(mut self, return_type: Type) -> Self {
        self.original_return_type = Some(return_type);
        self
    }

    /// Set external function link names for alias resolution
    /// Maps alias names (e.g., "tensor_add") to ZRTL symbols (e.g., "$Tensor$add")
    pub fn with_extern_link_names(
        mut self,
        link_names: Arc<IndexMap<InternedString, String>>,
    ) -> Self {
        self.extern_link_names = link_names;
        self
    }

    /// Set the set of function names whose declaration was a
    /// `fiber def` (signature.is_fiber == true). The Call handler
    /// uses this to detect when a call should lower to `FiberNew`
    /// instead of a regular `Call(Function)` — calling a fiber def
    /// constructs a paused fiber rather than running the body.
    pub fn with_fiber_fn_names(mut self, names: Arc<HashSet<InternedString>>) -> Self {
        self.fiber_fn_names = names;
        self
    }

    /// Set the set of function names this program declares with a body
    /// of its own. The Call handler will not rewrite a call to one of
    /// them into a same-named built-in intrinsic.
    /// The module's global variables, for reads and writes by name.
    pub fn with_module_globals(mut self, globals: impl Into<Arc<ModuleGlobals>>) -> Self {
        self.module_globals = Some(globals.into());
        self
    }

    pub fn with_body_fn_names(mut self, names: Arc<HashSet<InternedString>>) -> Self {
        self.body_fn_names = names;
        self
    }

    /// Whether this program declares `name` with a body of its own,
    /// matching on the resolved string as well as on identity so a
    /// callee interned through another arena still matches.
    fn defines_own_body(&self, name: &InternedString, name_str: &str) -> bool {
        self.body_fn_names.contains(name)
            || self
                .body_fn_names
                .iter()
                .any(|n| n.as_str() == Some(name_str))
    }

    /// Set default parameter info for functions with optional parameters
    pub fn with_function_default_params(
        mut self,
        params: Arc<IndexMap<InternedString, Vec<zyntax_typed_ast::typed_ast::TypedParameter>>>,
    ) -> Self {
        self.function_default_params = params;
        self
    }

    /// Set return types for user-defined functions (for call-site type resolution)
    pub fn with_function_return_types(
        mut self,
        return_types: Arc<IndexMap<InternedString, Type>>,
    ) -> Self {
        self.function_return_types = return_types;
        self
    }

    /// Declared parameter types per function, used to coerce each
    /// argument at a call site to the type the callee declared.
    pub fn with_function_param_types(
        mut self,
        param_types: Arc<IndexMap<InternedString, Vec<Type>>>,
    ) -> Self {
        self.function_param_types = param_types;
        self
    }

    /// Phase H, M1.3: set the effect-operation index for the enclosing
    /// function. When non-empty, `TypedExpression::Call` whose callee
    /// matches an entry will lower to `HirInstruction::PerformEffect`
    /// instead of `HirInstruction::Call`.
    pub fn with_effect_op_map(mut self, map: IndexMap<InternedString, (HirId, HirType)>) -> Self {
        self.effect_op_map = map;
        self
    }

    /// Phase H Tier 3: provide the set of `Resume<T>` parameter names
    /// for the enclosing function. A `k(value)` call inside a handler
    /// body, where `k` is one of these names, lowers to a call to the
    /// runtime symbol `__zyntax_effect_resume`. See the
    /// `resume_param_names` field doc for details.
    pub fn with_resume_param_names(mut self, names: HashSet<InternedString>) -> Self {
        self.resume_param_names = names;
        self
    }

    /// Register the original typed-AST type of every parameter, keyed
    /// by name. The HIR-level `param.ty: HirType` already lives on
    /// the function signature, but converting it back via
    /// `hir_type_to_typed_ast_type` drops generic type-arg information
    /// — `Array<Body>` arrives as `Named { id, type_args: vec![] }`
    /// (the `<Body>` is gone) which trips the
    /// `resolve_expr_type::Index` arm because there's no element
    /// type to chase. Passing the original `param.ty` here keeps
    /// the generic info intact for downstream lookups.
    pub fn with_param_typed_ast_types(mut self, types: IndexMap<InternedString, Type>) -> Self {
        self.preset_param_typed_ast_types = types;
        self
    }

    /// Build SSA form from CFG
    pub fn build_from_cfg(mut self, cfg: &ControlFlowGraph) -> CompilerResult<SsaForm> {
        // Initialize blocks
        for (block_id, _) in &self.function.blocks {
            self.definitions.insert(*block_id, IdMap::default());
        }

        // Process blocks in dominance order
        let dom_order = self.compute_dominance_order(cfg);

        for block_id in dom_order {
            self.process_block(block_id, cfg)?;
            self.seal_block(block_id);
        }

        // Fill remaining incomplete phis
        self.recompute_cfg_edges();
        self.fill_incomplete_phis();

        Ok(SsaForm {
            function: self.function,
            closure_functions: self.closure_functions,
            string_globals: self.string_globals,
            with_scopes: self.nested_with_scopes,
        })
    }

    /// Build SSA form from TypedControlFlowGraph
    /// This is the new approach that processes TypedAST directly
    pub fn build_from_typed_cfg(
        mut self,
        cfg: &crate::typed_cfg::TypedControlFlowGraph,
    ) -> CompilerResult<SsaForm> {
        // Create HirBlocks for all blocks in the CFG (except entry which already exists)
        for node_idx in cfg.graph.node_indices() {
            let typed_block = &cfg.graph[node_idx];
            let block_id = typed_block.id;

            // Skip if block already exists (entry block)
            if !self.function.blocks.contains_key(&block_id) {
                let hir_block = HirBlock::new(block_id);
                self.function.blocks.insert(block_id, hir_block);
            }
        }

        // Set up predecessors based on CFG edges
        for node_idx in cfg.graph.node_indices() {
            let typed_block = &cfg.graph[node_idx];
            let block_id = typed_block.id;

            // Find predecessors from incoming edges
            let mut predecessors = Vec::new();
            for edge in cfg
                .graph
                .edges_directed(node_idx, petgraph::Direction::Incoming)
            {
                let pred_node = edge.source();
                let pred_id = cfg.graph[pred_node].id;
                predecessors.push(pred_id);
            }

            if let Some(hir_block) = self.function.blocks.get_mut(&block_id) {
                hir_block.predecessors = predecessors;
            }
        }

        // Initialize definitions for all blocks
        for (block_id, _) in &self.function.blocks {
            self.definitions.insert(*block_id, IdMap::default());
        }

        // CRITICAL FIX: Initialize function parameters as HIR values in entry block
        // Without this, parameters are treated as undefined variables and phi nodes are created!
        // Clone params first to avoid borrow checker issues
        let params = self.function.signature.params.clone();
        let entry_block = self.function.entry_block;

        for (param_index, param) in params.iter().enumerate() {
            let param_value_id = self.create_value(
                param.ty.clone(),
                HirValueKind::Parameter(param_index as u32),
            );

            // Store parameter type for SSA variable tracking
            self.var_types.insert(param.name, param.ty.clone());

            // Also store typed AST type for binary op float detection.
            // Prefer the lowering-supplied original typed-AST type when
            // we have one — converting back from `HirType` loses
            // generic type-args (`Array<Body>` becomes a bare
            // `Named { id, type_args: vec![] }`), which then breaks
            // `resolve_expr_type::Index`'s element-type chase.
            let typed_ast_type = self
                .preset_param_typed_ast_types
                .get(&param.name)
                .cloned()
                .unwrap_or_else(|| self.hir_type_to_typed_ast_type(&param.ty));
            self.var_typed_ast_types.insert(param.name, typed_ast_type);

            // Define parameter in entry block so it's available to all code
            self.write_variable(param.name, entry_block, param_value_id);
        }

        // CRITICAL: Seal entry block immediately after defining parameters
        // Entry block has no predecessors, so it can be sealed right away
        // This allows other blocks to read parameters from the entry block
        self.seal_block(entry_block);
        self.filled_blocks.insert(entry_block);

        // CRITICAL: Scan for address-taken variables BEFORE processing blocks
        // These variables need stack allocation instead of SSA registers
        self.scan_cfg_for_address_taken_vars(cfg);

        let written = self.place_phis_using_idf(cfg);
        self.idf_placement_done = true;

        // Make each read-only parameter visible in every typed-CFG block.
        // Generated expression blocks inherit their definitions separately.
        let param_defs: Vec<_> = self
            .definitions
            .get(&entry_block)
            .map(|defs| {
                defs.iter()
                    .filter(|(var, _)| !written.contains(*var))
                    .map(|(&var, &val)| (var, val))
                    .collect()
            })
            .unwrap_or_default();
        for block_id in self.function.blocks.keys() {
            if *block_id != entry_block {
                for (var, val) in &param_defs {
                    if let Some(defs) = self.definitions.get_mut(block_id) {
                        defs.entry(*var).or_insert(*val);
                    }
                }
            }
        }

        // Process blocks in dominance-friendly order
        // For now, we use a simple worklist algorithm that processes blocks when their
        // non-back-edge predecessors are ready
        let mut worklist: Vec<_> = cfg.graph.node_indices().collect();
        let mut processed_blocks: IdHashSet<HirId> = IdHashSet::default();
        processed_blocks.insert(entry_block);

        // Process entry block statements and terminator
        let mut found_entry = false;
        for node_idx in cfg.graph.node_indices() {
            let typed_block = &cfg.graph[node_idx];
            if typed_block.id == entry_block {
                found_entry = true;
                self.lower_typed_block(typed_block, true, &cfg.loop_of)?;
                break;
            }
        }
        if !found_entry {
            log::trace!(
                "[SSA DEBUG] WARNING: entry_block {:?} NOT FOUND in CFG!",
                entry_block
            );
        }

        // Keep processing until worklist is empty
        // Use a shared error cell to capture errors from the closure
        use std::cell::RefCell;
        let first_error: RefCell<Option<crate::CompilerError>> = RefCell::new(None);

        while !worklist.is_empty() {
            let mut made_progress = false;

            worklist.retain(|&node_idx| {
                // If we already have an error, just remove remaining items
                if first_error.borrow().is_some() {
                    return false;
                }

                let typed_block = &cfg.graph[node_idx];
                let block_id = typed_block.id;

                // Skip entry block - already processed
                if block_id == entry_block {
                    return false; // Remove from worklist
                }

                // Skip if already processed
                if processed_blocks.contains(&block_id) {
                    return false; // Remove from worklist
                }

                // Check if we can process this block
                // Process when at least one predecessor is filled for forward progress
                let block_info = self.function.blocks.get(&block_id).unwrap();
                let has_filled_pred = block_info
                    .predecessors
                    .iter()
                    .any(|pred| self.filled_blocks.contains(pred));

                if !has_filled_pred {
                    return true; // Keep in worklist
                }

                // Seal block only if all predecessors are filled
                let all_preds_filled = block_info
                    .predecessors
                    .iter()
                    .all(|pred| self.filled_blocks.contains(pred));
                if all_preds_filled && !self.sealed_blocks.contains(&block_id) {
                    self.seal_block(block_id);
                }

                if let Err(e) = self.lower_typed_block(typed_block, true, &cfg.loop_of) {
                    *first_error.borrow_mut() = Some(e);
                    return false;
                }

                // Mark block as filled
                self.filled_blocks.insert(block_id);

                if !self.sealed_blocks.contains(&block_id) {
                    self.seal_block(block_id);
                }

                processed_blocks.insert(block_id);
                made_progress = true;
                false // Remove from worklist
            });

            // Check if there was an error during the retain
            if let Some(err) = first_error.borrow_mut().take() {
                return Err(err);
            }

            if !made_progress && !worklist.is_empty() {
                // No progress made but worklist not empty - force process remaining blocks
                for &node_idx in &worklist {
                    let typed_block = &cfg.graph[node_idx];
                    let block_id = typed_block.id;

                    if processed_blocks.contains(&block_id) {
                        continue;
                    }

                    self.lower_typed_block(typed_block, true, &cfg.loop_of)?;
                    self.filled_blocks.insert(block_id);
                    if !self.sealed_blocks.contains(&block_id) {
                        self.seal_block(block_id);
                    }
                    processed_blocks.insert(block_id);
                }
                break;
            }
        }

        // Fill remaining incomplete phis (from IDF placement)
        self.recompute_cfg_edges();
        self.remove_unreachable_blocks();
        self.fill_incomplete_phis();
        self.collapse_trivial_phis();
        // Only now is every value named that will be: a phi filled above
        // reads a variable's current definition, which nothing else may
        // have named yet.
        self.function.sweep_unreferenced_values();

        // NOTE: verify_and_fix_phi_incoming() is DISABLED because it can create new phis
        // via read_variable(), which breaks Cranelift block parameter mapping.
        // If IDF is correct, all phis should already have all incoming values.
        // self.verify_and_fix_phi_incoming();

        Ok(SsaForm {
            function: self.function,
            closure_functions: self.closure_functions,
            string_globals: self.string_globals,
            with_scopes: self.nested_with_scopes,
        })
    }

    /// Lower one block of a typed CFG: its match-arm bindings, its
    /// statements, and, when `terminate`, its terminator. Returns the
    /// block evaluation ended in, which a control-flow expression among
    /// the statements may have moved past `tb.id`. `loops` gives the
    /// loop around each block of the CFG.
    fn lower_typed_block(
        &mut self,
        tb: &crate::typed_cfg::TypedBasicBlock,
        terminate: bool,
        loops: &HashMap<HirId, (HirId, HirId)>,
    ) -> CompilerResult<HirId> {
        let outer = std::mem::replace(&mut self.enclosing_loop, loops.get(&tb.id).copied());
        let lowered = self.lower_typed_block_in_loop(tb, terminate);
        self.enclosing_loop = outer;
        lowered
    }

    fn lower_typed_block_in_loop(
        &mut self,
        tb: &crate::typed_cfg::TypedBasicBlock,
        terminate: bool,
    ) -> CompilerResult<HirId> {
        // variant_index is Some for enum patterns, None for struct patterns.
        if let Some(pattern_info) = &tb.pattern_check {
            let variant_idx = pattern_info.variant_index.unwrap_or(0);
            self.extract_pattern_bindings(tb.id, &pattern_info.pattern, variant_idx)?;
        }
        let mut current = tb.id;
        for stmt in &tb.statements {
            current = self.process_statement(current, stmt)?;
        }
        if terminate {
            self.process_typed_terminator(current, &tb.terminator, &tb.pattern_check)?;
        }
        Ok(current)
    }

    /// Whether lowering `stmt` in a nested statement list takes the
    /// CFG split: it branches, loops, or jumps.
    fn splits_control_flow(stmt: &TypedNode<TypedStatement>) -> bool {
        matches!(
            stmt.node,
            TypedStatement::If(_)
                | TypedStatement::While(_)
                | TypedStatement::For(_)
                | TypedStatement::ForCStyle(_)
                | TypedStatement::Loop(_)
                | TypedStatement::With(_)
                | TypedStatement::Label(_)
                | TypedStatement::Goto(_)
                | TypedStatement::Block(_)
                | TypedStatement::Match(_)
                | TypedStatement::Break(_)
                | TypedStatement::Continue
        )
    }

    /// Lower statements nested in an expression (a block used as a
    /// value, a closure body), starting in `block_id`, and return the
    /// block control continues in.
    ///
    /// Control flow among them is split into blocks by the same
    /// `TypedCfgBuilder` pass a function body goes through, and each
    /// block is lowered as a function-level one is. No dominance
    /// frontier phis were placed for these blocks, so a block is sealed
    /// only once every predecessor is lowered: until then a read in it
    /// leaves an incomplete phi, filled from the predecessors' final
    /// definitions. A `break` or `continue` no loop of the list encloses
    /// acts on the loop around the block the list is lowered in.
    ///
    /// When control cannot fall out of the list, the returned block has
    /// no predecessors, so what follows is unreachable.
    fn lower_nested_statements(
        &mut self,
        block_id: HirId,
        stmts: &[TypedNode<TypedStatement>],
    ) -> CompilerResult<HirId> {
        use crate::typed_cfg::TypedTerminator;

        if !stmts.iter().any(Self::splits_control_flow) {
            let mut current = block_id;
            for stmt in stmts {
                current = self.process_statement(current, stmt)?;
            }
            return Ok(current);
        }

        self.nested_splits += 1;
        let outer_loop = self.enclosing_loop;
        let mut builder = crate::typed_cfg::TypedCfgBuilder::nested(
            &format!("n{}", self.nested_splits),
            outer_loop,
        );
        let (blocks, _, exit) = builder.split_statements(stmts, block_id, false)?;
        let fn_id = self.function.id;
        self.nested_with_scopes
            .extend(builder.with_scopes.into_iter().map(|scope| (fn_id, scope)));
        let loops = builder.loop_of;
        // A jump to the loop around the list leaves it. The block holding
        // the list counted that edge before lowering it.
        let leaves = |t: HirId| outer_loop.is_some_and(|(c, x)| t == c || t == x);

        let targets = |tb: &crate::typed_cfg::TypedBasicBlock| -> Vec<HirId> {
            let mut out = match &tb.terminator {
                TypedTerminator::Jump(t) => vec![*t],
                TypedTerminator::CondBranch {
                    true_target,
                    false_target,
                    ..
                } => vec![*true_target, *false_target],
                TypedTerminator::Return(_) | TypedTerminator::Unreachable => vec![],
            };
            // An enum pattern check branches to the next arm on a miss.
            if let TypedTerminator::Jump(_) = tb.terminator
                && let Some(p) = &tb.pattern_check
                && let (Some(_), Some(false_target)) = (p.variant_index, p.false_target)
            {
                out.push(false_target);
            }
            out
        };

        // Only blocks reachable from the entry are lowered: the builder
        // leaves a block behind for whatever follows a jump.
        let index: IdHashMap<HirId, usize> =
            blocks.iter().enumerate().map(|(i, b)| (b.id, i)).collect();
        if !index.contains_key(&block_id) {
            return Err(crate::CompilerError::Analysis(
                "splitting a nested statement list gave no entry block".into(),
            ));
        }
        let mut reachable: IdHashSet<HirId> = IdHashSet::default();
        let mut stack = vec![block_id];
        let mut preds: IdHashMap<HirId, Vec<HirId>> = IdHashMap::default();
        while let Some(id) = stack.pop() {
            if !reachable.insert(id) {
                continue;
            }
            let Some(&i) = index.get(&id) else {
                return Err(crate::CompilerError::Lowering(format!(
                    "a jump in a nested statement list leaves it: a label its `goto` \
                     names must lie in the same list (at {:?})",
                    stmts.first().map(|s| s.span)
                )));
            };
            let mut out = targets(&blocks[i]);
            // A `break` or `continue` in a block value of this block
            // leaves from inside it; see `escaping_jumps`.
            if let Some(&(continue_target, loop_exit)) = loops.get(&id) {
                let (breaks, continues) = crate::typed_cfg::escaping_jumps(&blocks[i]);
                for (jumps, t) in [(breaks, loop_exit), (continues, continue_target)] {
                    if jumps && !out.contains(&t) {
                        out.push(t);
                    }
                }
            }
            for t in out {
                if leaves(t) {
                    continue;
                }
                if t == block_id {
                    return Err(crate::CompilerError::Lowering(
                        "a nested statement list jumps back to its own first block".into(),
                    ));
                }
                let list = preds.entry(t).or_default();
                if !list.contains(&id) {
                    list.push(id);
                }
                stack.push(t);
            }
        }

        let order: Vec<usize> = (0..blocks.len())
            .filter(|&i| reachable.contains(&blocks[i].id))
            .collect();
        for &i in &order {
            let id = blocks[i].id;
            if id == block_id {
                continue;
            }
            let mut hir_block = HirBlock::new(id);
            hir_block.predecessors = preds.get(&id).cloned().unwrap_or_default();
            self.function.blocks.insert(id, hir_block);
            self.definitions.insert(id, IdMap::default());
        }

        let entry = &blocks[index[&block_id]];
        let mut end = self.lower_typed_block(entry, entry.id != exit, &loops)?;
        let mut done: IdHashSet<HirId> = IdHashSet::from_iter([block_id]);
        let mut pending: Vec<usize> = order
            .into_iter()
            .filter(|&i| blocks[i].id != block_id)
            .collect();
        let all_done = |done: &IdHashSet<HirId>, id: HirId| {
            preds
                .get(&id)
                .is_none_or(|ps| ps.iter().all(|p| done.contains(p)))
        };
        while !pending.is_empty() {
            let Some(pos) = pending.iter().position(|&i| {
                preds
                    .get(&blocks[i].id)
                    .is_some_and(|ps| ps.iter().any(|p| done.contains(p)))
            }) else {
                return Err(crate::CompilerError::Analysis(
                    "a nested statement list has a block no lowered block reaches".into(),
                ));
            };
            let tb = &blocks[pending.remove(pos)];
            if all_done(&done, tb.id) {
                self.seal_block(tb.id);
            }
            let current = self.lower_typed_block(tb, tb.id != exit, &loops)?;
            if tb.id == exit {
                end = current;
            }
            done.insert(tb.id);
            // A block lowered before its last predecessor (a loop header,
            // a join reached first from one side) is sealed now.
            let successors: Vec<HirId> = preds
                .iter()
                .filter(|(_, ps)| ps.contains(&tb.id))
                .map(|(t, _)| *t)
                .collect();
            for t in successors {
                if t != block_id
                    && done.contains(&t)
                    && !self.sealed_blocks.contains(&t)
                    && all_done(&done, t)
                {
                    self.seal_block(t);
                }
            }
        }

        let falls_through = reachable.contains(&exit)
            && matches!(
                blocks[index[&exit]].terminator,
                TypedTerminator::Unreachable
            );
        if falls_through {
            return Ok(end);
        }
        let dead = self.new_block();
        self.sealed_blocks.insert(dead);
        Ok(dead)
    }

    /// Process a typed terminator
    fn process_typed_terminator(
        &mut self,
        block_id: HirId,
        terminator: &crate::typed_cfg::TypedTerminator,
        pattern_check: &Option<crate::typed_cfg::PatternCheckInfo>,
    ) -> CompilerResult<()> {
        use crate::typed_cfg::TypedTerminator;

        // First, translate expressions (requires mutable self)
        let hir_terminator = match terminator {
            TypedTerminator::Return(expr_opt) => {
                if let Some(expr) = expr_opt {
                    let mut value_id = self.translate_expression(block_id, expr)?;
                    if expr.ty == Type::Never {
                        let target = self.continuation_block.take().unwrap_or(block_id);
                        self.term_dirty.push(target);
                        self.function.blocks.get_mut(&target).unwrap().terminator =
                            HirTerminator::Unreachable;
                        return Ok(());
                    }

                    // Auto-wrap return value in Result::Ok if function returns error union (!T)
                    // and the expression is not already a Result type
                    if let Some(Type::Result { ok_type, err_type }) = &self.original_return_type {
                        // Check if the expression type is NOT already a Result
                        // If it's a plain value, wrap it in Ok(value)
                        if !matches!(&expr.ty, Type::Result { .. }) {
                            // Create Result union type
                            use crate::hir::{HirUnionType, HirUnionVariant};

                            let ok_hir_ty = self.convert_type(ok_type);
                            let err_hir_ty = self.convert_type(err_type);

                            let mut arena = self.arena.lock().unwrap();
                            let ok_name = arena.intern_string("Ok");
                            let err_name = arena.intern_string("Err");
                            drop(arena);

                            let union_ty = HirUnionType {
                                name: None,
                                variants: vec![
                                    HirUnionVariant {
                                        name: ok_name,
                                        ty: ok_hir_ty.clone(),
                                        discriminant: 0,
                                    },
                                    HirUnionVariant {
                                        name: err_name,
                                        ty: err_hir_ty,
                                        discriminant: 1,
                                    },
                                ],
                                discriminant_type: Box::new(HirType::U32),
                                is_c_union: false,
                            };

                            let union_hir_ty = HirType::Union(Box::new(union_ty));
                            let result_id =
                                self.create_value(union_hir_ty.clone(), HirValueKind::Instruction);

                            self.add_instruction(
                                block_id,
                                HirInstruction::CreateUnion {
                                    result: result_id,
                                    union_ty: union_hir_ty,
                                    variant_index: 0, // Ok variant
                                    value: value_id,
                                },
                            );

                            value_id = result_id;
                        }
                    }

                    // The value leaves as the type the function declared,
                    // so returning an `Any` from a function declared to
                    // return a concrete type unboxes here rather than
                    // handing the caller a `DynamicBox` pointer to read
                    // as that type.
                    // The conversion belongs where evaluation ended: an
                    // expression that branched leaves the value in its
                    // merge block, not the one this return started in.
                    if let Some(declared) = self.original_return_type.clone() {
                        if !matches!(declared, Type::Result { .. }) {
                            let at = self.continuation_block.unwrap_or(block_id);
                            value_id = self.coerce_for_transfer(at, value_id, expr, &declared);
                            if !matches!(declared, Type::Any | Type::Unknown) {
                                value_id = self.bind_at_declared_width(at, value_id, &declared);
                            }
                        }
                    }

                    // Check whether the function actually returns a value.
                    // The HirFunction signature is the source of truth — it was set by
                    // convert_function_signature which already detects `return <expr>`
                    // in functions with no type annotation.
                    let is_void_return = self.function.signature.returns.is_empty();

                    // Check if the expression set a continuation block (for control flow expressions)
                    if let Some(continuation) = self.continuation_block.take() {
                        let cont_block =
                            self.function.blocks.get_mut(&continuation).ok_or_else(|| {
                                crate::CompilerError::Analysis(
                                    "Continuation block not found".into(),
                                )
                            })?;
                        self.term_dirty.push(continuation);
                        cont_block.terminator = if is_void_return {
                            HirTerminator::Return { values: vec![] }
                        } else {
                            HirTerminator::Return {
                                values: vec![value_id],
                            }
                        };
                        return Ok(());
                    } else if is_void_return {
                        HirTerminator::Return { values: vec![] }
                    } else {
                        HirTerminator::Return {
                            values: vec![value_id],
                        }
                    }
                } else if let Some(continuation) = self.continuation_block.take() {
                    // The block's last statement left it for a continuation
                    // block of its own; the return ends that one.
                    let cont_block =
                        self.function.blocks.get_mut(&continuation).ok_or_else(|| {
                            crate::CompilerError::Analysis("Continuation block not found".into())
                        })?;
                    self.term_dirty.push(continuation);
                    cont_block.terminator = HirTerminator::Return { values: vec![] };
                    return Ok(());
                } else {
                    HirTerminator::Return { values: vec![] }
                }
            }

            TypedTerminator::Jump(target) => {
                // Check if this is a pattern check block (has pattern_check with false_target)
                if let Some(pattern_info) = pattern_check {
                    if let (Some(variant_index), Some(false_target)) =
                        (pattern_info.variant_index, pattern_info.false_target)
                    {
                        // This is an enum pattern check - generate discriminant comparison
                        self.generate_pattern_discriminant_check(
                            block_id,
                            *target,
                            false_target,
                            variant_index,
                        )?
                    } else {
                        // Body block or non-enum pattern, just jump
                        HirTerminator::Branch { target: *target }
                    }
                } else {
                    // Check if a try expression created a continuation block
                    // If so, the Jump should be placed on the continuation block
                    if let Some(continuation) = self.continuation_block.take() {
                        // Update predecessor relationship: continuation -> target
                        {
                            let target_block = self.function.blocks.get_mut(target).unwrap();
                            // Replace block_id with continuation in predecessors
                            if let Some(pos) = target_block
                                .predecessors
                                .iter()
                                .position(|&p| p == block_id)
                            {
                                target_block.predecessors[pos] = continuation;
                            } else {
                                target_block.predecessors.push(continuation);
                            }
                        }
                        // Update successor relationship
                        {
                            let cont_block = self.function.blocks.get_mut(&continuation).unwrap();
                            cont_block.successors.push(*target);
                            self.term_dirty.push(continuation);
                            cont_block.terminator = HirTerminator::Branch { target: *target };
                        }
                        // Return early - don't set terminator on original block
                        return Ok(());
                    }
                    // Regular jump, no pattern check
                    HirTerminator::Branch { target: *target }
                }
            }

            TypedTerminator::CondBranch {
                condition,
                true_target,
                false_target,
            } => {
                let cond_val = self.translate_expression(block_id, condition)?;
                // A short-circuit `and`/`or` in the condition builds its
                // own blocks and leaves control in its merge block. The
                // branch has to be made from there, as the jump above
                // already is: made from the block this started in, it
                // would overwrite the terminator that enters the
                // short-circuit's blocks, orphan them, and branch on a
                // value defined in one of them.
                if let Some(continuation) = self.continuation_block.take() {
                    for target in [true_target, false_target] {
                        let target_block = self.function.blocks.get_mut(target).unwrap();
                        if let Some(pos) = target_block
                            .predecessors
                            .iter()
                            .position(|&p| p == block_id)
                        {
                            target_block.predecessors[pos] = continuation;
                        } else {
                            target_block.predecessors.push(continuation);
                        }
                    }
                    let cont_block = self.function.blocks.get_mut(&continuation).unwrap();
                    cont_block.successors = vec![*true_target, *false_target];
                    self.term_dirty.push(continuation);
                    cont_block.terminator = HirTerminator::CondBranch {
                        condition: cond_val,
                        true_target: *true_target,
                        false_target: *false_target,
                    };
                    return Ok(());
                }
                HirTerminator::CondBranch {
                    condition: cond_val,
                    true_target: *true_target,
                    false_target: *false_target,
                }
            }

            TypedTerminator::Unreachable => {
                // Handle implicit returns for functions without explicit return statements.
                // BC interp errors on Op::Unreachable but in practice never reaches it
                // (real returns elsewhere fire first); the Cranelift and LLVM backends
                // emit a runtime trap for non-void functions which surfaces as a
                // UnreachableCodeReached fault on otherwise-correct code (nbody's
                // nested-while main was the first kernel to hit it). Synthesise a
                // Return with zero-valued operands so the JIT matches BC interp's
                // observable behaviour for paths the program never executes.
                let terminator = if self.function.signature.returns.is_empty() {
                    HirTerminator::Return { values: vec![] }
                } else {
                    let zero_values: Vec<HirId> = self
                        .function
                        .signature
                        .returns
                        .clone()
                        .into_iter()
                        .map(|ret_ty| {
                            // An aggregate is held by address: a scalar
                            // zero in its place is no address at all.
                            if matches!(
                                ret_ty,
                                HirType::Struct(_) | HirType::Array(_, _) | HirType::Union(_)
                            ) {
                                return self.create_value(ret_ty, HirValueKind::Undef);
                            }
                            let konst = default_const_for(&ret_ty);
                            self.create_value(ret_ty, HirValueKind::Constant(konst))
                        })
                        .collect();
                    HirTerminator::Return {
                        values: zero_values,
                    }
                };
                // The block's last statement may have left it for a
                // continuation block of its own, as an explicit return's
                // value does; the return then ends the continuation.
                if let Some(continuation) = self.continuation_block.take() {
                    let cont_block =
                        self.function.blocks.get_mut(&continuation).ok_or_else(|| {
                            crate::CompilerError::Analysis("Continuation block not found".into())
                        })?;
                    self.term_dirty.push(continuation);
                    cont_block.terminator = terminator;
                    return Ok(());
                }
                terminator
            }
        };

        // Then set it (requires mutable block access)
        let hir_block = self
            .function
            .blocks
            .get_mut(&block_id)
            .ok_or_else(|| crate::CompilerError::Analysis("Block not found".into()))?;
        self.term_dirty.push(block_id);
        hir_block.terminator = hir_terminator;

        Ok(())
    }

    /// Generate discriminant check for pattern matching
    /// Returns a CondBranch terminator that checks if discriminant == variant_index
    fn generate_pattern_discriminant_check(
        &mut self,
        block_id: HirId,
        true_target: HirId,
        false_target: HirId,
        variant_index: u32,
    ) -> CompilerResult<HirTerminator> {
        // Get the discriminant from match context
        let discriminant_val = self
            .match_context
            .as_ref()
            .and_then(|ctx| ctx.discriminant_value)
            .ok_or_else(|| {
                crate::CompilerError::Analysis(
                    "Pattern check block has no match context with discriminant".into(),
                )
            })?;

        // Create constant for the variant index we're checking
        let variant_const = crate::hir::HirConstant::U32(variant_index);
        let const_id = HirId::new();
        self.function.values.insert(
            const_id,
            crate::hir::HirValue {
                id: const_id,
                ty: HirType::U32,
                kind: crate::hir::HirValueKind::Constant(variant_const),
                span: None,
            },
        );

        // Generate comparison: discriminant == variant_index
        let cmp_result = HirId::new();
        self.add_instruction(
            block_id,
            HirInstruction::Binary {
                result: cmp_result,
                op: crate::hir::BinaryOp::Eq,
                left: discriminant_val,
                right: const_id,
                ty: HirType::Bool,
            },
        );

        log::debug!(
            "[SSA] Generated pattern check: discriminant({:?}) == {} -> {:?}",
            discriminant_val,
            variant_index,
            cmp_result
        );

        // Use the false_target provided by CFG (next pattern check or unreachable block)
        Ok(HirTerminator::CondBranch {
            condition: cmp_result,
            true_target,
            false_target,
        })
    }

    /// Extract pattern bindings for a match arm body
    /// Generates ExtractUnionValue or ExtractValue instructions for pattern variables
    fn extract_pattern_bindings(
        &mut self,
        block_id: HirId,
        pattern: &zyntax_typed_ast::TypedNode<zyntax_typed_ast::typed_ast::TypedPattern>,
        variant_index: u32,
    ) -> CompilerResult<()> {
        use zyntax_typed_ast::typed_ast::TypedPattern;

        // Get the scrutinee value from match context
        let (scrutinee_val, union_type, scrutinee_ast_ty) = if let Some(ctx) = &self.match_context {
            (
                ctx.scrutinee_value,
                ctx.union_type.clone(),
                ctx.scrutinee_typed_ast_type.clone(),
            )
        } else {
            return Ok(()); // No match context, nothing to extract
        };

        // Handle struct/tuple/array patterns recursively (no union_type needed)
        if matches!(
            &pattern.node,
            TypedPattern::Struct { .. } | TypedPattern::Tuple(_) | TypedPattern::Array(_)
        ) {
            self.extract_pattern_recursive(block_id, scrutinee_val, pattern)?;
            return Ok(());
        }

        let union_type = match union_type {
            Some(ty) => ty,
            None => return Ok(()), // Not a union type, no extraction needed
        };

        // Extract bindings from the pattern. Both `Enum { fields }`
        // and `Constructor { pattern }` shapes show up in practice
        // for `Some(x)` / `Ok(v)` style binders, depending on how
        // far the parser resolved the enum context — handle both.
        let inner_pattern: Option<&zyntax_typed_ast::TypedNode<TypedPattern>> = match &pattern.node
        {
            TypedPattern::Enum { fields, .. } if fields.len() == 1 => Some(&fields[0]),
            TypedPattern::Constructor { pattern, .. } => Some(pattern.as_ref()),
            _ => None,
        };

        if let Some(inner) = inner_pattern {
            if let TypedPattern::Identifier { name, .. } = &inner.node {
                let variant = union_type
                    .variants
                    .iter()
                    .find(|v| v.discriminant == variant_index as u64)
                    .ok_or_else(|| {
                        crate::CompilerError::Analysis(format!(
                            "Variant with index {} not found",
                            variant_index
                        ))
                    })?;

                // Register the extracted value in the SSA value map
                // with the variant's payload type. Without this,
                // downstream consumers (println's DynamicBox path,
                // f-string formatters) can't look up the value's
                // HIR type and fall back to opaque rendering.
                let extracted_id = self.create_value(variant.ty.clone(), HirValueKind::Instruction);
                self.add_instruction(
                    block_id,
                    HirInstruction::ExtractUnionValue {
                        result: extracted_id,
                        union_val: scrutinee_val,
                        variant_index,
                        ty: variant.ty.clone(),
                    },
                );

                self.write_variable(*name, block_id, extracted_id);
                self.var_types.insert(*name, variant.ty.clone());

                // Propagate the typed-AST payload type to the pattern
                // binding so downstream method dispatch (e.g.
                // `case Some(e) { e.to_string() }`) can resolve. The
                // scrutinee's typed-AST type is the source of truth —
                // `Type::Optional(T)`'s Some variant holds T;
                // `Type::Result { ok_type, err_type }`'s Ok / Err hold
                // the corresponding inner type. Other shapes are
                // skipped (their typed-AST type isn't recoverable from
                // the variant index alone).
                if let Some(ast_ty) = &scrutinee_ast_ty {
                    let payload_ast_ty = match ast_ty {
                        Type::Optional(inner) if variant_index == 1 => Some(inner.as_ref().clone()),
                        Type::Result { ok_type, .. } if variant_index == 0 => {
                            Some(ok_type.as_ref().clone())
                        }
                        Type::Result { err_type, .. } if variant_index == 1 => {
                            Some(err_type.as_ref().clone())
                        }
                        _ => None,
                    };
                    if let Some(ty) = payload_ast_ty {
                        self.var_typed_ast_types.insert(*name, ty);
                    }
                }

                log::debug!(
                    "[SSA] Extracted union value for pattern variable {:?}: val={:?}",
                    name,
                    extracted_id
                );
            }
        }

        Ok(())
    }

    /// Element type a declared list/array type carries, when it is
    /// concrete.
    ///
    /// Accepts both shapes the front-end produces: a raw `Type::Array`
    /// and the `List<T>` / `Array<T>` spelling that resolves to a
    /// `Type::Named` naming the prelude type.
    /// Whether a declared type is a growable list.
    fn declares_list(&self, ty: &Type) -> bool {
        match ty {
            Type::Array { size: None, .. } => true,
            Type::Optional(inner) => self.declares_list(inner),
            Type::Named { id, .. } => self
                .type_registry
                .get_type_by_id(*id)
                .and_then(|td| td.name.resolve_global())
                .is_some_and(|n| n == "List"),
            _ => false,
        }
    }

    fn declared_element_type(&self, ty: &Type) -> Option<Type> {
        let concrete = |t: &Type| {
            if matches!(t, Type::Any | Type::Unknown) {
                None
            } else {
                Some(t.clone())
            }
        };
        match ty {
            Type::Array { element_type, .. } => concrete(element_type),
            Type::Optional(inner) => self.declared_element_type(inner),
            Type::Named { id, type_args, .. } if !type_args.is_empty() => {
                let n = self
                    .type_registry
                    .get_type_by_id(*id)?
                    .name
                    .resolve_global()?;
                if n == "List" || n == "Array" {
                    concrete(&type_args[0])
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    /// Recursively extract bindings from struct/tuple patterns.
    /// `aggregate` is the HIR value being matched against `pattern`.
    /// `aggregate_ty` is the value's TypedAST type (if known) — used to record
    /// types for binding identifiers so subsequent field access can resolve.
    fn extract_pattern_recursive(
        &mut self,
        block_id: HirId,
        aggregate: HirId,
        pattern: &zyntax_typed_ast::TypedNode<zyntax_typed_ast::typed_ast::TypedPattern>,
    ) -> CompilerResult<()> {
        self.extract_pattern_recursive_with_ty(block_id, aggregate, None, pattern)
    }

    fn extract_pattern_recursive_with_ty(
        &mut self,
        block_id: HirId,
        aggregate: HirId,
        aggregate_ty: Option<Type>,
        pattern: &zyntax_typed_ast::TypedNode<zyntax_typed_ast::typed_ast::TypedPattern>,
    ) -> CompilerResult<()> {
        use zyntax_typed_ast::typed_ast::TypedPattern;

        match &pattern.node {
            // Wildcards, literals, and rest patterns don't bind anything
            TypedPattern::Wildcard | TypedPattern::Literal(_) | TypedPattern::Rest { .. } => Ok(()),

            // Identifier pattern: bind the aggregate value directly to this name.
            // Record both the HIR type (from value map) and TypedAST type (if provided).
            TypedPattern::Identifier { name, .. } => {
                self.write_variable(*name, block_id, aggregate);
                if let Some(v) = self.function.values.get(&aggregate) {
                    self.var_types.insert(*name, v.ty.clone());
                }
                if let Some(ty) = aggregate_ty {
                    self.var_typed_ast_types.insert(*name, ty);
                }
                Ok(())
            }

            // Struct pattern: extract each named field and recurse into its sub-pattern
            TypedPattern::Struct {
                name: struct_name,
                fields: field_patterns,
            } => {
                // Resolve the struct type from the aggregate's HIR type
                let aggregate_hir_ty = self.function.values.get(&aggregate).map(|v| v.ty.clone());

                let resolved_name = if struct_name.as_str() == Some("") {
                    // Anonymous record: get name from HIR type
                    aggregate_hir_ty.as_ref().and_then(|t| match t {
                        HirType::Struct(st) => st.name,
                        _ => None,
                    })
                } else {
                    Some(*struct_name)
                };

                let resolved_name = resolved_name.ok_or_else(|| {
                    crate::CompilerError::Analysis(
                        "Cannot resolve struct type for record pattern".into(),
                    )
                })?;

                // Snapshot field info from the type registry
                let field_info: Vec<(InternedString, usize, Type)> = {
                    let type_def = self
                        .type_registry
                        .get_type_by_name(resolved_name)
                        .ok_or_else(|| {
                            crate::CompilerError::Analysis(format!(
                                "Struct type {:?} not in registry",
                                resolved_name
                            ))
                        })?;
                    type_def
                        .fields
                        .iter()
                        .enumerate()
                        .map(|(idx, f)| (f.name, idx, f.ty.clone()))
                        .collect()
                };
                let num_fields = field_info.len();

                for fp in field_patterns {
                    let (_, field_idx, field_ty_ast) = field_info
                        .iter()
                        .find(|(name, _, _)| *name == fp.name)
                        .ok_or_else(|| {
                            crate::CompilerError::Analysis(format!(
                                "Field {:?} not found in struct {:?}",
                                fp.name, resolved_name
                            ))
                        })?
                        .clone();
                    let field_ty = self.convert_type(&field_ty_ast);

                    // Single-field structs are flattened by Cranelift's ABI
                    let field_val = if num_fields == 1 && field_idx == 0 {
                        aggregate
                    } else {
                        let extracted_id = self
                            .create_value(field_ty.clone(), crate::hir::HirValueKind::Instruction);
                        self.add_instruction(
                            block_id,
                            HirInstruction::ExtractValue {
                                result: extracted_id,
                                ty: field_ty,
                                aggregate,
                                indices: vec![field_idx as u32],
                            },
                        );
                        extracted_id
                    };

                    // Recurse into the sub-pattern with the extracted value
                    // Pass the field's TypedAST type so identifier bindings record it.
                    self.extract_pattern_recursive_with_ty(
                        block_id,
                        field_val,
                        Some(field_ty_ast),
                        &fp.pattern,
                    )?;
                }
                Ok(())
            }

            // Array pattern: load each element by index from the List's data pointer.
            // [a, b, c] binds a, b, c to elements 0, 1, 2 of the list.
            // [a, b, ..] (with Rest) binds first elements, ignores the rest.
            TypedPattern::Array(element_patterns) => {
                use zyntax_typed_ast::typed_ast::TypedPattern;

                // The aggregate must be a pointer to a List struct.
                // Use I64 as the element type — works for any pointer-sized
                // primitive (matches array literal lowering which stores i64 elems).
                let elem_ty = HirType::I64;

                let data_ptr = self.emit_list_data_ptr(block_id, aggregate, &elem_ty)?;
                let elem_size: i64 = 8;

                for (i, elem_pat) in element_patterns.iter().enumerate() {
                    // Stop at rest pattern
                    if matches!(&elem_pat.node, TypedPattern::Rest { .. }) {
                        break;
                    }

                    // Compute element pointer: data_ptr + i * elem_size
                    let offset_const = self.create_value(
                        HirType::I64,
                        HirValueKind::Constant(crate::hir::HirConstant::I64(
                            (i as i64) * elem_size,
                        )),
                    );
                    let elem_ptr = self.create_value(
                        HirType::Ptr(std::sync::Arc::new(elem_ty.clone())),
                        HirValueKind::Instruction,
                    );
                    self.add_instruction(
                        block_id,
                        HirInstruction::GetElementPtr {
                            result: elem_ptr,
                            ty: HirType::U8, // byte-offset GEP
                            ptr: data_ptr,
                            indices: vec![offset_const],
                        },
                    );

                    // Load the element
                    let elem_val = self.create_value(elem_ty.clone(), HirValueKind::Instruction);
                    self.add_instruction(
                        block_id,
                        HirInstruction::Load {
                            result: elem_val,
                            ty: elem_ty.clone(),
                            ptr: elem_ptr,
                            align: 8,
                            volatile: false,
                        },
                    );

                    self.extract_pattern_recursive(block_id, elem_val, elem_pat)?;
                }
                Ok(())
            }

            // Tuple pattern: extract each element by index and recurse
            TypedPattern::Tuple(element_patterns) => {
                let aggregate_hir_ty = self.function.values.get(&aggregate).map(|v| v.ty.clone());

                let element_types: Vec<HirType> = match &aggregate_hir_ty {
                    Some(HirType::Struct(st)) => st.fields.to_vec(),
                    _ => return Ok(()), // Can't extract — type mismatch
                };

                let num_elements = element_types.len();
                for (i, elem_pat) in element_patterns.iter().enumerate() {
                    if i >= num_elements {
                        break;
                    }
                    let elem_hir_ty = element_types[i].clone();

                    // Every backend reads a struct carried as its single
                    // field through the same extractvalue.
                    let elem_val = {
                        let extracted_id = self.create_value(
                            elem_hir_ty.clone(),
                            crate::hir::HirValueKind::Instruction,
                        );
                        self.add_instruction(
                            block_id,
                            HirInstruction::ExtractValue {
                                result: extracted_id,
                                ty: elem_hir_ty.clone(),
                                aggregate,
                                indices: vec![i as u32],
                            },
                        );
                        extracted_id
                    };

                    // Reconstruct a TypedAST type from the HIR type for nested
                    // bindings (so field access on tuple elements can resolve).
                    let elem_typed_ast_ty = match &elem_hir_ty {
                        HirType::Struct(st) => st.name.and_then(|n| {
                            self.type_registry
                                .get_type_by_name(n)
                                .map(|td| Type::Named {
                                    id: td.id,
                                    type_args: vec![],
                                    const_args: vec![],
                                    variance: vec![],
                                    nullability:
                                        zyntax_typed_ast::type_registry::NullabilityKind::NonNull,
                                })
                        }),
                        _ => None,
                    };

                    self.extract_pattern_recursive_with_ty(
                        block_id,
                        elem_val,
                        elem_typed_ast_ty,
                        elem_pat,
                    )?;
                }
                Ok(())
            }

            _ => Ok(()),
        }
    }

    /// Translate enum constructors (Some, None, Ok, Err) to CreateUnion instructions
    pub fn translate_enum_constructor(
        &mut self,
        block_id: HirId,
        constructor_name: &str,
        args: &[TypedNode<TypedExpression>],
        result_ty: &Type,
    ) -> CompilerResult<HirId> {
        use crate::hir::{HirInstruction, HirType, HirUnionType, HirUnionVariant};
        let started = block_id;

        // Determine variant index and extract inner type
        let (variant_index, inner_ty, union_type) = match constructor_name {
            "None" => {
                // None: Optional<T> with discriminant 0, void value
                // Extract T from Optional<T> or infer from context
                let inner_hir_ty = if let Type::Optional(inner) = result_ty {
                    self.convert_type(inner)
                } else {
                    // Fallback: use void if type is unclear
                    HirType::Void
                };

                let mut arena = self.arena.lock().unwrap();
                let none_name = arena.intern_string("None");
                let some_name = arena.intern_string("Some");
                drop(arena);

                let union_ty = HirUnionType {
                    name: None,
                    variants: vec![
                        HirUnionVariant {
                            name: none_name,
                            ty: HirType::Void,
                            discriminant: 0,
                        },
                        HirUnionVariant {
                            name: some_name,
                            ty: inner_hir_ty.clone(),
                            discriminant: 1,
                        },
                    ],
                    discriminant_type: Box::new(HirType::U32),
                    is_c_union: false,
                };

                (0, HirType::Void, union_ty)
            }
            "Some" => {
                // Some(value): Optional<T> with discriminant 1
                if args.len() != 1 {
                    return Err(crate::CompilerError::Analysis(format!(
                        "Some() requires exactly 1 argument, got {}",
                        args.len()
                    )));
                }

                let value_ty = self.convert_type(&args[0].ty);

                let mut arena = self.arena.lock().unwrap();
                let none_name = arena.intern_string("None");
                let some_name = arena.intern_string("Some");
                drop(arena);

                let union_ty = HirUnionType {
                    name: None,
                    variants: vec![
                        HirUnionVariant {
                            name: none_name,
                            ty: HirType::Void,
                            discriminant: 0,
                        },
                        HirUnionVariant {
                            name: some_name,
                            ty: value_ty.clone(),
                            discriminant: 1,
                        },
                    ],
                    discriminant_type: Box::new(HirType::U32),
                    is_c_union: false,
                };

                (1, value_ty, union_ty)
            }
            "Ok" => {
                // Ok(value): Result<T,E> with discriminant 0
                if args.len() != 1 {
                    log::debug!(
                        "[SSA] ERROR: Ok() called with {} args, result_ty={:?}",
                        args.len(),
                        result_ty
                    );
                    return Err(crate::CompilerError::Analysis(format!(
                        "Ok() requires exactly 1 argument, got {}",
                        args.len()
                    )));
                }

                let value_ty = self.convert_type(&args[0].ty);

                // Extract error type from Result<T,E> or default to i32
                let error_ty = if let Type::Result { err_type, .. } = result_ty {
                    self.convert_type(err_type)
                } else {
                    HirType::I32
                };

                let mut arena = self.arena.lock().unwrap();
                let ok_name = arena.intern_string("Ok");
                let err_name = arena.intern_string("Err");
                drop(arena);

                let union_ty = HirUnionType {
                    name: None,
                    variants: vec![
                        HirUnionVariant {
                            name: ok_name,
                            ty: value_ty.clone(),
                            discriminant: 0,
                        },
                        HirUnionVariant {
                            name: err_name,
                            ty: error_ty,
                            discriminant: 1,
                        },
                    ],
                    discriminant_type: Box::new(HirType::U32),
                    is_c_union: false,
                };

                (0, value_ty, union_ty)
            }
            "Err" => {
                // Err(error): Result<T,E> with discriminant 1
                if args.len() != 1 {
                    return Err(crate::CompilerError::Analysis(format!(
                        "Err() requires exactly 1 argument, got {}",
                        args.len()
                    )));
                }

                let error_ty = self.convert_type(&args[0].ty);

                // Extract value type from Result<T,E> or default to i32
                let value_ty = if let Type::Result { ok_type, .. } = result_ty {
                    self.convert_type(ok_type)
                } else {
                    HirType::I32
                };

                let mut arena = self.arena.lock().unwrap();
                let ok_name = arena.intern_string("Ok");
                let err_name = arena.intern_string("Err");
                drop(arena);

                let union_ty = HirUnionType {
                    name: None,
                    variants: vec![
                        HirUnionVariant {
                            name: ok_name,
                            ty: value_ty,
                            discriminant: 0,
                        },
                        HirUnionVariant {
                            name: err_name,
                            ty: error_ty.clone(),
                            discriminant: 1,
                        },
                    ],
                    discriminant_type: Box::new(HirType::U32),
                    is_c_union: false,
                };

                (1, error_ty, union_ty)
            }
            _ => {
                return Err(crate::CompilerError::Analysis(format!(
                    "Unknown enum constructor: {}",
                    constructor_name
                )));
            }
        };

        // Translate the value argument if present
        let value_id = if args.is_empty() {
            // For None: create a void/unit value
            self.create_undef(HirType::Void)
        } else {
            // For Some/Ok/Err: translate the argument
            self.translate_expression(block_id, &args[0])?
        };

        let block_id = self.continuation_block.take().unwrap_or(block_id);

        // Create the union value - must register in values map with Ptr type
        // Union values are represented as pointers to stack-allocated memory
        let union_hir_ty = HirType::Union(Box::new(union_type));
        let result_id = self.create_value(union_hir_ty.clone(), HirValueKind::Instruction);

        self.add_instruction(
            block_id,
            HirInstruction::CreateUnion {
                result: result_id,
                union_ty: union_hir_ty,
                variant_index,
                value: value_id,
            },
        );

        // Track use
        if !args.is_empty() {}

        log::debug!(
            "[SSA] Created union for {}: result={:?}, variant_index={}, value={:?}",
            constructor_name,
            result_id,
            variant_index,
            value_id
        );

        self.settle(started, block_id);
        Ok(result_id)
    }

    /// Process a basic block
    fn process_block(&mut self, block_id: HirId, cfg: &ControlFlowGraph) -> CompilerResult<()> {
        // Find the CFG block
        let cfg_node = cfg
            .block_map
            .get(&block_id)
            .and_then(|&node| cfg.graph.node_weight(node))
            .ok_or_else(|| crate::CompilerError::Analysis("Block not found in CFG".into()))?;

        // Process each statement
        // Track current block - may change if try expressions split the block
        let mut current_block = block_id;
        for (i, stmt) in cfg_node.statements.iter().enumerate() {
            log::debug!(
                "[SSA] process_block: stmt {} with current_block={:?}",
                i,
                current_block
            );
            current_block = self.process_statement(current_block, stmt)?;
            log::debug!(
                "[SSA] process_block: after stmt {}, current_block={:?}",
                i,
                current_block
            );
        }

        // Process terminator on the final current block
        if let Some(term) = &cfg_node.terminator {
            self.process_terminator(current_block, term)?;
        }

        self.filled_blocks.insert(block_id);
        Ok(())
    }

    /// Process a statement
    /// Returns the current block ID (may be different if a try expression created a continuation block)
    fn process_statement(
        &mut self,
        block_id: HirId,
        stmt: &zyntax_typed_ast::TypedNode<zyntax_typed_ast::typed_ast::TypedStatement>,
    ) -> CompilerResult<HirId> {
        use zyntax_typed_ast::typed_ast::TypedStatement;

        log::debug!(
            "[SSA] process_statement: block={:?}, stmt_variant={:?}",
            block_id,
            std::mem::discriminant(&stmt.node)
        );

        // `continuation_block` is left as a child expression set it until
        // the tail of this function, which hands it back as the block the
        // next statement lands in.

        match &stmt.node {
            TypedStatement::Let(let_stmt) => {
                // Evaluate the initializer if present
                if let Some(value) = &let_stmt.initializer {
                    // A list literal types itself from its elements, so
                    // the annotation has to reach it before it decides
                    // its layout. See `expected_elem_ty`.
                    let saved_expected = self.expected_elem_ty.take();
                    let saved_growable = self.expected_growable;
                    self.expected_elem_ty = self.declared_element_type(&let_stmt.ty);
                    self.expected_growable = self.declares_list(&let_stmt.ty);
                    let translated = self.translate_expression(block_id, value);
                    self.expected_elem_ty = saved_expected;
                    self.expected_growable = saved_growable;
                    let value_id = translated?;

                    // Check if a try expression set a continuation block
                    // If so, subsequent writes should go to that block
                    let write_block = self.continuation_block.unwrap_or(block_id);

                    // An annotated binding is a declared boundary like a
                    // parameter or a return, so a dynamically typed value
                    // bound to a concrete one unboxes here. Without this
                    // `let n: i64 = reads_any()` binds the box pointer
                    // and every later read of `n` sees an address.
                    let value_id = if matches!(let_stmt.ty, Type::Any | Type::Unknown) {
                        value_id
                    } else {
                        let coerced =
                            self.coerce_for_transfer(write_block, value_id, value, &let_stmt.ty);
                        self.bind_at_declared_width(write_block, coerced, &let_stmt.ty)
                    };

                    // Record variable type (both HIR and TypedAST versions).
                    // If let binding has no annotation (Type::Any/Unknown), resolve
                    // the actual type from the initializer expression so subsequent
                    // field access can find the struct type.
                    // Re-resolve when the let's annotation is Any/Unknown
                    // OR when it's an Array literal whose element_type
                    // is itself Any/Unknown (the parser builds these
                    // from the first element's `expr.ty`, which is Any
                    // for Variable elements — see
                    // `runtime2/interpreter.rs::construct_expression`).
                    // Without this `let bodies = [a]` ships
                    // `Array<Any>` and every `bodies[i].x` later loses
                    // type information.
                    let needs_resolve = matches!(let_stmt.ty, Type::Any | Type::Unknown)
                        || matches!(
                            &let_stmt.ty,
                            Type::Array { element_type, .. }
                                if matches!(**element_type, Type::Any | Type::Unknown)
                        );
                    let effective_ty = if needs_resolve {
                        self.resolve_expr_type(value)
                    } else {
                        let_stmt.ty.clone()
                    };
                    // A binding with no annotation and no resolvable
                    // typed-AST type has the type of the value it holds.
                    let hir_type = if matches!(effective_ty, Type::Any | Type::Unknown) {
                        self.function
                            .values
                            .get(&value_id)
                            .map(|v| v.ty.clone())
                            .filter(|t| !matches!(t, HirType::Void))
                            .unwrap_or_else(|| self.convert_type(&effective_ty))
                    } else {
                        self.convert_type(&effective_ty)
                    };
                    self.record_variable_type(let_stmt.name, hir_type.clone());

                    // For TypedAST type, use initializer's type if variable type is Any/Unknown
                    // This works around the issue where type inference doesn't update the AST
                    self.var_typed_ast_types.insert(let_stmt.name, effective_ty);

                    // Check if this variable has its address taken
                    if self.address_taken_vars.contains(&let_stmt.name) {
                        // Allocate stack slot and store value
                        let stack_slot = self.create_value(
                            HirType::Ptr(std::sync::Arc::new(hir_type.clone())),
                            HirValueKind::Instruction,
                        );

                        self.add_instruction(
                            write_block,
                            HirInstruction::Alloca {
                                result: stack_slot,
                                ty: hir_type.clone(),
                                count: None,
                                align: 8,
                            },
                        );

                        // Store initial value
                        self.add_instruction(
                            write_block,
                            HirInstruction::Store {
                                value: value_id,
                                ptr: stack_slot,
                                align: 8,
                                volatile: false,
                            },
                        );

                        // Track stack slot for this variable
                        self.stack_slots.insert(let_stmt.name, stack_slot);
                        log::debug!(
                            "[SSA] Allocated stack slot {:?} for address-taken var {:?}",
                            stack_slot,
                            let_stmt.name
                        );
                    } else {
                        // Normal SSA: Create assignment in the continuation block if set
                        self.write_variable(let_stmt.name, write_block, value_id);
                    }
                }
            }

            TypedStatement::Expression(expr) => {
                // Evaluate expression for side effects
                self.translate_expression(block_id, expr)?;
            }
            // A `return` nested in on-demand control flow (an `if` inside
            // a block expression): the CFG builder never saw it, so it is
            // terminated here. What follows in its block is unreached.
            TypedStatement::Return(expr) => {
                return self.emit_return(block_id, expr.as_deref());
            }
            TypedStatement::Block(block) => {
                return self.lower_nested_statements(block_id, &block.statements);
            }
            TypedStatement::Yield(expr) => {
                let yielded = self.translate_expression(block_id, expr)?;

                // Inside `fiber def NAME(...)` bodies, `yield expr`
                // is a suspension point — emit `FiberYield(value)`
                // which the fiber_lowering pass rewrites into a
                // `Call::Symbol("krio_fiber_yield")`. Outside fibers,
                // the legacy compute-reduction semantics apply:
                // push the value onto the yield stack the
                // surrounding `compute` block consumes.
                if self.function.signature.is_fiber {
                    // A value with control flow of its own is ready in the
                    // block it ends in.
                    let ready = self.continuation_block.unwrap_or(block_id);
                    self.add_instruction(ready, HirInstruction::FiberYield { value: yielded });
                } else if let Some(active_yields) = self.compute_yield_stack.last_mut() {
                    active_yields.push(yielded);
                } else {
                    return Err(crate::CompilerError::Analysis(
                        "yield is only valid inside a fiber function body or a reduction body"
                            .to_string(),
                    ));
                }
            }

            TypedStatement::Match(match_stmt) => {
                // Handle match statement: evaluate scrutinee
                log::debug!(
                    "[SSA] Match scrutinee expression: {:?}",
                    match_stmt.scrutinee.node
                );
                let scrutinee_val = self.translate_expression(block_id, &match_stmt.scrutinee)?;

                // Check if scrutinee is a union type. The typed AST
                // `.ty` is the primary source — but it defaults to
                // `Type::Primitive(Unit)` for `TypedExpression::MethodCall`
                // when the parser can't infer the result type (the
                // common case for built-in dispatch like
                // `Fiber<T>::next() -> Option<T>`). Fall back to the
                // SSA value's HIR type, which `emit_fiber_next` and
                // friends populate with the actual union shape, so
                // `match f.next() { ... }` correctly enters the
                // union dispatch path.
                let scrutinee_hir_type = {
                    let from_typed_ast = self.convert_type(&match_stmt.scrutinee.ty);
                    if matches!(from_typed_ast, HirType::Union(_)) {
                        from_typed_ast
                    } else {
                        // Fall back to the SSA value's declared type.
                        self.function
                            .values
                            .get(&scrutinee_val)
                            .map(|v| v.ty.clone())
                            .unwrap_or(from_typed_ast)
                    }
                };

                if let HirType::Union(union_type) = &scrutinee_hir_type {
                    // Extract discriminant for pattern matching
                    let discriminant_id = HirId::new();

                    self.add_instruction(
                        block_id,
                        HirInstruction::GetUnionDiscriminant {
                            result: discriminant_id,
                            union_val: scrutinee_val,
                        },
                    );

                    // Store match context for use in pattern check blocks
                    self.match_context = Some(MatchContext {
                        scrutinee_value: scrutinee_val,
                        discriminant_value: Some(discriminant_id),
                        union_type: Some(union_type.clone()),
                        // Resolve rather than reading `.ty`: for a
                        // variable scrutinee the parser leaves that as
                        // the literal default, so `match p` on a
                        // `p: ?Point` saw `Any`, the Some-arm binding
                        // never learned it held a `Point`, and the first
                        // field access on it dropped the whole function
                        // with "Cannot access fields on non-struct type".
                        scrutinee_typed_ast_type: Some(
                            self.resolve_expr_type(&match_stmt.scrutinee),
                        ),
                    });

                    log::debug!(
                        "[SSA] Match on union type: scrutinee={:?}, discriminant={:?}",
                        scrutinee_val,
                        discriminant_id
                    );
                } else {
                    // Non-union match (e.g., literals, structs)
                    self.match_context = Some(MatchContext {
                        scrutinee_value: scrutinee_val,
                        discriminant_value: None,
                        union_type: None,
                        // Resolve rather than reading `.ty`: for a
                        // variable scrutinee the parser leaves that as
                        // the literal default, so `match p` on a
                        // `p: ?Point` saw `Any`, the Some-arm binding
                        // never learned it held a `Point`, and the first
                        // field access on it dropped the whole function
                        // with "Cannot access fields on non-struct type".
                        scrutinee_typed_ast_type: Some(
                            self.resolve_expr_type(&match_stmt.scrutinee),
                        ),
                    });
                    log::debug!("[SSA] Match on non-union type: {:?}", scrutinee_hir_type);
                }

                // Pattern binding variables will be handled when the pattern arm body is processed
                // The CFG creates separate blocks for each pattern check and arm body
            }

            // Control flow the CFG builder never saw: statements nested
            // in an expression (a block used as a value, a closure body).
            // At function level these were split into blocks already.
            TypedStatement::If(_)
            | TypedStatement::While(_)
            | TypedStatement::For(_)
            | TypedStatement::ForCStyle(_)
            | TypedStatement::Loop(_)
            | TypedStatement::With(_)
            | TypedStatement::Label(_)
            | TypedStatement::Goto(_) => {
                return self.lower_nested_statements(block_id, std::slice::from_ref(stmt));
            }

            // Splitting turns these into jumps to the loop around them.
            // One that reaches here lies in no loop and does nothing, as
            // a statement of no effect.
            TypedStatement::Break(_) | TypedStatement::Continue => {}

            // Note: TypedStatement doesn't have Assign variant - assignments are expressions
            _ => {
                // Other statements handled by terminator processing
            }
        }

        // After a `@kernel elementwise` SIMD loop, simd_continue_block holds the
        // after-block.  Take it (clearing the field) and prefer it over continuation_block.
        if let Some(simd_after) = self.simd_continue_block.take() {
            log::debug!(
                "[SSA] process_statement: redirecting to simd_continue_block {:?}",
                simd_after
            );
            return Ok(simd_after);
        }

        // Where evaluation ended is where the next statement goes. Taken,
        // so a nested `return` placed later does not land on a block this
        // statement already terminated.
        let result_block = self.continuation_block.take().unwrap_or(block_id);
        if result_block != block_id {
            log::debug!(
                "[SSA] process_statement: returning continuation_block {:?} instead of {:?}",
                result_block,
                block_id
            );
        }
        Ok(result_block)
    }

    /// `return`: the value as the type the function declared, and the
    /// terminator on the block where evaluation ended. That block is
    /// returned.
    fn emit_return(
        &mut self,
        block_id: HirId,
        expr: Option<&zyntax_typed_ast::TypedNode<zyntax_typed_ast::typed_ast::TypedExpression>>,
    ) -> CompilerResult<HirId> {
        let values = if let Some(expr) = expr {
            // A literal returned as a list outlives this frame.
            let saved_growable = self.expected_growable;
            self.expected_growable = self
                .original_return_type
                .as_ref()
                .is_some_and(|t| self.declares_list(t));
            let value = self.translate_expression(block_id, expr);
            self.expected_growable = saved_growable;
            let value = value?;
            if expr.ty == Type::Never {
                let target = self.continuation_block.take().unwrap_or(block_id);
                self.term_dirty.push(target);
                self.function.blocks.get_mut(&target).unwrap().terminator =
                    HirTerminator::Unreachable;
                return Ok(target);
            }
            let value = match self.original_return_type.clone() {
                Some(declared) if !matches!(declared, Type::Result { .. }) => {
                    let at = self.continuation_block.unwrap_or(block_id);
                    self.coerce_for_transfer(at, value, expr, &declared)
                }
                _ => value,
            };
            vec![value]
        } else {
            vec![]
        };
        // A control-flow expression in the value moved evaluation to a
        // continuation block; the terminator goes there.
        let target_block = self.continuation_block.take().unwrap_or(block_id);
        let block = self.function.blocks.get_mut(&target_block).unwrap();
        self.term_dirty.push(target_block);
        block.terminator = HirTerminator::Return { values };
        Ok(target_block)
    }

    /// Process a terminator
    fn process_terminator(
        &mut self,
        block_id: HirId,
        term: &zyntax_typed_ast::TypedNode<zyntax_typed_ast::typed_ast::TypedStatement>,
    ) -> CompilerResult<()> {
        use zyntax_typed_ast::typed_ast::TypedStatement;

        match &term.node {
            TypedStatement::Return(expr) => {
                self.emit_return(block_id, expr.as_deref())?;
            }

            TypedStatement::If(if_stmt) => {
                let condition = &if_stmt.condition;
                let cond_value = self.translate_expression(block_id, condition)?;

                // The CFG builder already created the branches
                let block = self.function.blocks.get_mut(&block_id).unwrap();
                if block.successors.len() == 2 {
                    self.term_dirty.push(block_id);
                    block.terminator = HirTerminator::CondBranch {
                        condition: cond_value,
                        true_target: block.successors[0],
                        false_target: block.successors[1],
                    };
                }
            }

            _ => {
                // Default to branch to first successor
                let block = self.function.blocks.get_mut(&block_id).unwrap();
                if let Some(&target) = block.successors.first() {
                    self.term_dirty.push(block_id);
                    block.terminator = HirTerminator::Branch { target };
                }
            }
        }

        Ok(())
    }

    // ------------------------------------------------------------------
    // compute() kernel type classification (M2)
    // ------------------------------------------------------------------

    /// Returns `true` if `stmt` is the `@kernel <name>` sentinel call that the
    /// grammar emits as `Call { callee: Variable("kernel"), args: [Variable(name)] }`.
    /// These statements are pure metadata and must be skipped when lowering
    /// the compute body at runtime (they don't correspond to any real function).
    fn is_kernel_directive_stmt(
        stmt: &zyntax_typed_ast::TypedNode<zyntax_typed_ast::typed_ast::TypedStatement>,
    ) -> bool {
        use zyntax_typed_ast::typed_ast::{TypedExpression, TypedStatement};
        if let TypedStatement::Expression(expr_box) = &stmt.node {
            if let TypedExpression::Call(call) = &expr_box.node {
                if let TypedExpression::Variable(callee_name) = &call.callee.node {
                    return callee_name
                        .resolve_global()
                        .map_or(false, |s| s == "kernel");
                }
            }
        }
        false
    }

    fn extract_kernel_type(body: &zyntax_typed_ast::typed_ast::TypedBlock) -> ComputeKernelType {
        use zyntax_typed_ast::typed_ast::{TypedExpression, TypedStatement};

        for stmt in &body.statements {
            if let TypedStatement::Expression(expr_box) = &stmt.node {
                if let TypedExpression::Call(call) = &expr_box.node {
                    // Match `kernel(...)` callee
                    if let TypedExpression::Variable(callee_name) = &call.callee.node {
                        let is_kernel = callee_name
                            .resolve_global()
                            .map_or(false, |s| s == "kernel");
                        if is_kernel {
                            // First positional arg names the kernel kind
                            if let Some(first_arg) = call.positional_args.first() {
                                if let TypedExpression::Variable(kind_name) = &first_arg.node {
                                    match kind_name.as_str().unwrap_or("") {
                                        "elementwise" => return ComputeKernelType::Elementwise,
                                        "reduce" => return ComputeKernelType::Reduce,
                                        _ => {}
                                    }
                                }
                            }
                            // `@kernel` with no recognised sub-type still
                            // marks this as an explicitly-kernelled block.
                            return ComputeKernelType::Generic;
                        }
                    }
                }
            }
        }
        ComputeKernelType::Generic
    }

    fn translate_compute_dispatch_call(
        &mut self,
        block_id: HirId,
        expr: &TypedNode<TypedExpression>,
        compute: &zyntax_typed_ast::typed_ast::TypedComputeExpr,
    ) -> CompilerResult<HirId> {
        let compute_name = InternedString::new_global(INTERNAL_COMPUTE_ALIAS);
        let lowered = zyntax_typed_ast::typed_ast::TypedCall {
            callee: Box::new(zyntax_typed_ast::typed_node(
                TypedExpression::Variable(compute_name),
                Type::Any,
                expr.span,
            )),
            positional_args: compute.args.clone(),
            named_args: vec![],
            type_args: vec![],
        };
        let lowered_expr = zyntax_typed_ast::typed_node(
            TypedExpression::Call(lowered),
            expr.ty.clone(),
            expr.span,
        );
        self.translate_expression(block_id, &lowered_expr)
    }

    /// Emit a stride-4 SIMD vectorised elementwise loop.
    ///
    /// Transforms `entry_block` into a loop preamble that drives a
    /// vector-width (4-element) main loop with a scalar remainder path.
    ///
    /// # Parameters
    /// - `entry_block`   — block that precedes the loop; its terminator will be
    ///                     set to unconditionally enter the loop header.
    /// - `data_ptr`      — `*mut elem_ty` HIR value pointing to the first element.
    /// - `len`           — `i64` HIR value holding the element count.
    /// - `scalar`        — scalar operand applied to every element (same type as elements).
    /// - `vec_op`        — the `BinaryOp` to apply element-wise (e.g. `FMul`, `FAdd`).
    /// - `elem_ty`       — the scalar element type (`F32`, `F64`, `I32`, or `I64`).
    ///
    /// # Returns
    /// The `after_block` HIR block ID, which the caller should use for any
    /// instructions that follow the loop.
    pub fn emit_elementwise_simd_loop(
        &mut self,
        entry_block: HirId,
        data_ptr: HirId,
        len: HirId,
        scalar: HirId,
        vec_op: crate::hir::BinaryOp,
        elem_ty: HirType,
    ) -> CompilerResult<HirId> {
        use crate::hir::{BinaryOp, HirConstant};

        // Determine element byte size and vector width (always 4 lanes for stride-4)
        let elem_size: u32 = match &elem_ty {
            HirType::F32 | HirType::I32 | HirType::U32 => 4,
            HirType::F64 | HirType::I64 | HirType::U64 => 8,
            HirType::I16 | HirType::U16 => 2,
            HirType::I8 | HirType::U8 => 1,
            _ => 4,
        };
        let vec_ty = HirType::Vector(Box::new(elem_ty.clone()), 4);
        let stride: i64 = 4;

        // ----------------------------------------------------------------
        // Block IDs
        // ----------------------------------------------------------------
        let header_block = HirId::new();
        let vec_check_block = HirId::new();
        let vec_body_block = HirId::new();
        let scalar_body_block = HirId::new();
        let after_block = HirId::new();

        // Register all new blocks in the function
        for &blk in &[
            header_block,
            vec_check_block,
            vec_body_block,
            scalar_body_block,
            after_block,
        ] {
            self.function.blocks.insert(blk, HirBlock::new(blk));
            self.definitions.insert(blk, IdMap::default());
        }

        // ----------------------------------------------------------------
        // Preamble: allocate loop-counter stack slot, initialise to 0
        // ----------------------------------------------------------------
        let i_slot = self.create_value(
            HirType::Ptr(std::sync::Arc::new(HirType::I64)),
            HirValueKind::Instruction,
        );
        self.add_instruction(
            entry_block,
            HirInstruction::Alloca {
                result: i_slot,
                ty: HirType::I64,
                count: None,
                align: 8,
            },
        );
        let zero = self.create_value(HirType::I64, HirValueKind::Constant(HirConstant::I64(0)));
        self.add_instruction(
            entry_block,
            HirInstruction::Store {
                value: zero,
                ptr: i_slot,
                align: 8,
                volatile: false,
            },
        );

        // entry_block → header
        {
            let blk = self.function.blocks.get_mut(&entry_block).unwrap();
            self.term_dirty.push(entry_block);
            blk.terminator = HirTerminator::Branch {
                target: header_block,
            };
            blk.successors = vec![header_block];
        }
        self.function
            .blocks
            .get_mut(&header_block)
            .unwrap()
            .predecessors
            .push(entry_block);

        // ----------------------------------------------------------------
        // header_block: load i; if i < len → vec_check else → after
        // ----------------------------------------------------------------
        let i_val = self.create_value(HirType::I64, HirValueKind::Instruction);
        self.add_instruction(
            header_block,
            HirInstruction::Load {
                result: i_val,
                ty: HirType::I64,
                ptr: i_slot,
                align: 8,
                volatile: false,
            },
        );
        let cond_lt_len = self.create_value(HirType::Bool, HirValueKind::Instruction);
        self.add_instruction(
            header_block,
            HirInstruction::Binary {
                op: BinaryOp::Lt,
                result: cond_lt_len,
                ty: HirType::I64,
                left: i_val,
                right: len,
            },
        );
        {
            let blk = self.function.blocks.get_mut(&header_block).unwrap();
            self.term_dirty.push(header_block);
            blk.terminator = HirTerminator::CondBranch {
                condition: cond_lt_len,
                true_target: vec_check_block,
                false_target: after_block,
            };
            blk.successors = vec![vec_check_block, after_block];
        }
        self.function
            .blocks
            .get_mut(&vec_check_block)
            .unwrap()
            .predecessors
            .push(header_block);
        self.function
            .blocks
            .get_mut(&after_block)
            .unwrap()
            .predecessors
            .push(header_block);

        // ----------------------------------------------------------------
        // vec_check_block: if i + 3 < len → vec_body else → scalar_body
        // ----------------------------------------------------------------
        let three = self.create_value(HirType::I64, HirValueKind::Constant(HirConstant::I64(3)));
        let i_plus_3 = self.create_value(HirType::I64, HirValueKind::Instruction);
        self.add_instruction(
            vec_check_block,
            HirInstruction::Binary {
                op: BinaryOp::Add,
                result: i_plus_3,
                ty: HirType::I64,
                left: i_val,
                right: three,
            },
        );
        let vec_cond = self.create_value(HirType::Bool, HirValueKind::Instruction);
        self.add_instruction(
            vec_check_block,
            HirInstruction::Binary {
                op: BinaryOp::Lt,
                result: vec_cond,
                ty: HirType::I64,
                left: i_plus_3,
                right: len,
            },
        );
        {
            let blk = self.function.blocks.get_mut(&vec_check_block).unwrap();
            self.term_dirty.push(vec_check_block);
            blk.terminator = HirTerminator::CondBranch {
                condition: vec_cond,
                true_target: vec_body_block,
                false_target: scalar_body_block,
            };
            blk.successors = vec![vec_body_block, scalar_body_block];
        }
        self.function
            .blocks
            .get_mut(&vec_body_block)
            .unwrap()
            .predecessors
            .push(vec_check_block);
        self.function
            .blocks
            .get_mut(&scalar_body_block)
            .unwrap()
            .predecessors
            .push(vec_check_block);

        // ----------------------------------------------------------------
        // vec_body_block: ptr = gep(data_ptr, i), vload, splat, vec_op, vstore, i+=4
        // ----------------------------------------------------------------
        {
            // GEP to element address: data_ptr + i * elem_size
            // We compute the byte offset as i * elem_size then GEP as byte offset
            let byte_offset = if elem_size == 1 {
                i_val
            } else {
                let esz_val = self.create_value(
                    HirType::I64,
                    HirValueKind::Constant(HirConstant::I64(elem_size as i64)),
                );
                let off = self.create_value(HirType::I64, HirValueKind::Instruction);
                self.add_instruction(
                    vec_body_block,
                    HirInstruction::Binary {
                        op: BinaryOp::Mul,
                        result: off,
                        ty: HirType::I64,
                        left: i_val,
                        right: esz_val,
                    },
                );
                off
            };
            let elem_ptr = self.create_value(
                HirType::Ptr(std::sync::Arc::new(elem_ty.clone())),
                HirValueKind::Instruction,
            );
            self.add_instruction(
                vec_body_block,
                HirInstruction::GetElementPtr {
                    result: elem_ptr,
                    ty: HirType::U8, // byte-level offset
                    ptr: data_ptr,
                    indices: vec![byte_offset],
                },
            );

            // VectorLoad
            let vec_val = self.create_value(vec_ty.clone(), HirValueKind::Instruction);
            self.add_instruction(
                vec_body_block,
                HirInstruction::VectorLoad {
                    result: vec_val,
                    ty: vec_ty.clone(),
                    ptr: elem_ptr,
                    align: elem_size,
                },
            );

            // Splat scalar into vec type
            let splat_val = self.create_value(vec_ty.clone(), HirValueKind::Instruction);
            self.add_instruction(
                vec_body_block,
                HirInstruction::VectorSplat {
                    result: splat_val,
                    ty: vec_ty.clone(),
                    scalar,
                },
            );

            // Vector binary op
            let vec_result = self.create_value(vec_ty.clone(), HirValueKind::Instruction);
            self.add_instruction(
                vec_body_block,
                HirInstruction::Binary {
                    op: vec_op.clone(),
                    result: vec_result,
                    ty: vec_ty.clone(),
                    left: vec_val,
                    right: splat_val,
                },
            );

            // VectorStore back to same ptr
            self.add_instruction(
                vec_body_block,
                HirInstruction::VectorStore {
                    value: vec_result,
                    ptr: elem_ptr,
                    align: elem_size,
                },
            );

            // i += 4  →  store new i, jump to header
            let stride_val = self.create_value(
                HirType::I64,
                HirValueKind::Constant(HirConstant::I64(stride)),
            );
            let i_next = self.create_value(HirType::I64, HirValueKind::Instruction);
            self.add_instruction(
                vec_body_block,
                HirInstruction::Binary {
                    op: BinaryOp::Add,
                    result: i_next,
                    ty: HirType::I64,
                    left: i_val,
                    right: stride_val,
                },
            );
            self.add_instruction(
                vec_body_block,
                HirInstruction::Store {
                    value: i_next,
                    ptr: i_slot,
                    align: 8,
                    volatile: false,
                },
            );
            let blk = self.function.blocks.get_mut(&vec_body_block).unwrap();
            self.term_dirty.push(vec_body_block);
            blk.terminator = HirTerminator::Branch {
                target: header_block,
            };
            blk.successors = vec![header_block];
        }
        self.function
            .blocks
            .get_mut(&header_block)
            .unwrap()
            .predecessors
            .push(vec_body_block);

        // ----------------------------------------------------------------
        // scalar_body_block: ptr = gep(data_ptr, i), load, scalar_op, store, i+=1
        // ----------------------------------------------------------------
        {
            let byte_offset = if elem_size == 1 {
                i_val
            } else {
                let esz_val = self.create_value(
                    HirType::I64,
                    HirValueKind::Constant(HirConstant::I64(elem_size as i64)),
                );
                let off = self.create_value(HirType::I64, HirValueKind::Instruction);
                self.add_instruction(
                    scalar_body_block,
                    HirInstruction::Binary {
                        op: BinaryOp::Mul,
                        result: off,
                        ty: HirType::I64,
                        left: i_val,
                        right: esz_val,
                    },
                );
                off
            };
            let elem_ptr = self.create_value(
                HirType::Ptr(std::sync::Arc::new(elem_ty.clone())),
                HirValueKind::Instruction,
            );
            self.add_instruction(
                scalar_body_block,
                HirInstruction::GetElementPtr {
                    result: elem_ptr,
                    ty: HirType::U8,
                    ptr: data_ptr,
                    indices: vec![byte_offset],
                },
            );
            let scalar_val = self.create_value(elem_ty.clone(), HirValueKind::Instruction);
            self.add_instruction(
                scalar_body_block,
                HirInstruction::Load {
                    result: scalar_val,
                    ty: elem_ty.clone(),
                    ptr: elem_ptr,
                    align: elem_size,
                    volatile: false,
                },
            );
            let result_val = self.create_value(elem_ty.clone(), HirValueKind::Instruction);
            self.add_instruction(
                scalar_body_block,
                HirInstruction::Binary {
                    op: vec_op.clone(),
                    result: result_val,
                    ty: elem_ty.clone(),
                    left: scalar_val,
                    right: scalar,
                },
            );
            self.add_instruction(
                scalar_body_block,
                HirInstruction::Store {
                    value: result_val,
                    ptr: elem_ptr,
                    align: elem_size,
                    volatile: false,
                },
            );
            let one = self.create_value(HirType::I64, HirValueKind::Constant(HirConstant::I64(1)));
            let i_next = self.create_value(HirType::I64, HirValueKind::Instruction);
            self.add_instruction(
                scalar_body_block,
                HirInstruction::Binary {
                    op: BinaryOp::Add,
                    result: i_next,
                    ty: HirType::I64,
                    left: i_val,
                    right: one,
                },
            );
            self.add_instruction(
                scalar_body_block,
                HirInstruction::Store {
                    value: i_next,
                    ptr: i_slot,
                    align: 8,
                    volatile: false,
                },
            );
            let blk = self.function.blocks.get_mut(&scalar_body_block).unwrap();
            self.term_dirty.push(scalar_body_block);
            blk.terminator = HirTerminator::Branch {
                target: header_block,
            };
            blk.successors = vec![header_block];
        }
        self.function
            .blocks
            .get_mut(&header_block)
            .unwrap()
            .predecessors
            .push(scalar_body_block);

        Ok(after_block)
    }

    // ========== @kernel elementwise pattern extraction helpers ==========

    /// Try to extract an elementwise kernel pattern from a compute body.
    ///
    /// Looks for (after filtering out `@kernel` directive sentinels):
    ///   ```text
    ///   for <loop_var> in <range> {
    ///       arr[loop_var] = arr[loop_var] OP scalar
    ///   }
    ///   ```
    ///
    /// Returns `(arr_name, loop_var, hir_op, elem_ty_hint, scalar_expr)` if matched.
    fn try_extract_elementwise_pattern(
        body: &zyntax_typed_ast::typed_ast::TypedBlock,
    ) -> Option<(
        InternedString,
        InternedString,
        crate::hir::BinaryOp,
        HirType,
        zyntax_typed_ast::TypedNode<TypedExpression>,
    )> {
        use zyntax_typed_ast::typed_ast::{BinaryOp as AstOp, TypedPattern, TypedStatement};

        // Filter out @kernel directive sentinels.
        let non_kernel: Vec<_> = body
            .statements
            .iter()
            .filter(|s| !Self::is_kernel_directive_stmt(s))
            .collect();

        // Exactly one statement: the for loop.
        if non_kernel.len() != 1 {
            return None;
        }
        let TypedStatement::For(for_stmt) = &non_kernel[0].node else {
            return None;
        };

        // Extract the loop variable name from the pattern.
        let TypedPattern::Identifier { name: loop_var, .. } = &for_stmt.pattern.node else {
            return None;
        };
        let loop_var = *loop_var;

        // Body must have exactly one statement.
        if for_stmt.body.statements.len() != 1 {
            return None;
        }

        // That statement must be an Expression.
        let TypedStatement::Expression(assign_expr) = &for_stmt.body.statements[0].node else {
            return None;
        };

        // The expression must be a Binary Assign.
        let TypedExpression::Binary(assign_bin) = &assign_expr.node else {
            return None;
        };
        if assign_bin.op != AstOp::Assign {
            return None;
        }

        // LHS must be arr[loop_var].
        let TypedExpression::Index(lhs_idx) = &assign_bin.left.node else {
            return None;
        };
        let TypedExpression::Variable(arr_name) = &lhs_idx.object.node else {
            return None;
        };
        let arr_name = *arr_name;
        let TypedExpression::Variable(idx_var) = &lhs_idx.index.node else {
            return None;
        };
        if *idx_var != loop_var {
            return None;
        }

        // RHS must be arr[loop_var] OP scalar  (or  scalar OP arr[loop_var]).
        let TypedExpression::Binary(rhs_bin) = &assign_bin.right.node else {
            return None;
        };

        // Determine which side is the array access and which is the scalar.
        let (rhs_arr_name, scalar_expr): (
            InternedString,
            &zyntax_typed_ast::TypedNode<TypedExpression>,
        ) = match (&rhs_bin.left.node, &rhs_bin.right.node) {
            (TypedExpression::Index(idx), _) => {
                let TypedExpression::Variable(n) = &idx.object.node else {
                    return None;
                };
                (*n, rhs_bin.right.as_ref())
            }
            (_, TypedExpression::Index(idx)) => {
                let TypedExpression::Variable(n) = &idx.object.node else {
                    return None;
                };
                (*n, rhs_bin.left.as_ref())
            }
            _ => return None,
        };

        // Array names on both sides must match.
        if arr_name != rhs_arr_name {
            return None;
        }

        // Determine element type hint from scalar expression.
        let elem_ty = Self::hint_elem_ty_from_expr(scalar_expr);

        // Map AST op → HIR op (choosing float or integer variant based on elem_ty).
        let hir_op = Self::ast_arith_to_hir_op(&rhs_bin.op, &elem_ty)?;

        Some((arr_name, loop_var, hir_op, elem_ty, scalar_expr.clone()))
    }

    /// Determine an element type hint from a scalar expression's declared or inferred type.
    /// Defaults to `F32` (most common for ML kernels).
    fn hint_elem_ty_from_expr(expr: &zyntax_typed_ast::TypedNode<TypedExpression>) -> HirType {
        use zyntax_typed_ast::PrimitiveType;
        use zyntax_typed_ast::typed_ast::{TypedExpression as TE, TypedLiteral};

        // Try the declared type annotation first.
        // Note: We map F64 → F32 because the SIMD path uses 128-bit vectors which
        // support F32x4 (4 lanes) but only F64x2 (2 lanes).  ML kernels universally
        // use F32, and float literals are typed F64 by the grammar by default, so
        // normalising here keeps the most useful SIMD width.
        match &expr.ty {
            Type::Primitive(PrimitiveType::F32) | Type::Primitive(PrimitiveType::F64) => {
                return HirType::F32;
            }
            Type::Primitive(PrimitiveType::I32) => return HirType::I32,
            Type::Primitive(PrimitiveType::I64) => return HirType::I64,
            _ => {}
        }

        // Fallback: inspect the literal kind.
        match &expr.node {
            TE::Literal(TypedLiteral::Float(_)) => HirType::F32,
            TE::Literal(TypedLiteral::Integer(_)) => HirType::I32,
            _ => HirType::F32,
        }
    }

    /// Map an AST arithmetic operator to its HIR equivalent.
    ///
    /// Uses `elem_ty` to select the integer (`Add`) or float (`FAdd`) variant.
    fn ast_arith_to_hir_op(
        op: &zyntax_typed_ast::typed_ast::BinaryOp,
        elem_ty: &HirType,
    ) -> Option<crate::hir::BinaryOp> {
        use crate::hir::BinaryOp as HirOp;
        use zyntax_typed_ast::typed_ast::BinaryOp as AstOp;

        let is_float = matches!(elem_ty, HirType::F32 | HirType::F64);
        match op {
            AstOp::Add => Some(if is_float { HirOp::FAdd } else { HirOp::Add }),
            AstOp::Sub => Some(if is_float { HirOp::FSub } else { HirOp::Sub }),
            AstOp::Mul => Some(if is_float { HirOp::FMul } else { HirOp::Mul }),
            AstOp::Div => Some(if is_float { HirOp::FDiv } else { HirOp::Div }),
            _ => None,
        }
    }

    /// Load the element data pointer (field 0) from a `List<T>` struct pointer.
    ///
    /// Layout: `{ i64 data_ptr, i64 len, i64 cap }`.  Field 0 is the raw
    /// element buffer address stored as `i64`.  This helper loads it and
    /// casts it to `*mut elem_ty`.
    fn emit_list_data_ptr(
        &mut self,
        block_id: HirId,
        list_ptr: HirId,
        elem_ty: &HirType,
    ) -> CompilerResult<HirId> {
        // Load the data pointer directly as `Ptr(elem_ty)` from field 0 of
        // the List struct. The List struct's field-0 slot is still 8 bytes
        // (i64-sized in the HIR struct declaration) — at the Load instruction
        // level we ask for a pointer value, which is what backends produce
        // anyway. The previous Load{ty: I64} + IntToPtr cast chain blocked
        // LLVM's alias analysis past the inttoptr boundary, defeating LICM
        // of loop-invariant field reads in hot loops (see the nbody_ref
        // perf gap memory note). Cranelift treats Ptr and I64 identically at
        // the lowered-IR level on 64-bit targets, so no codegen change there.
        let ptr_ty = HirType::Ptr(std::sync::Arc::new(elem_ty.clone()));
        let data_ptr = self.create_value(ptr_ty.clone(), HirValueKind::Instruction);
        self.add_instruction(
            block_id,
            HirInstruction::Load {
                result: data_ptr,
                ty: ptr_ty,
                ptr: list_ptr,
                align: 8,
                volatile: false,
            },
        );
        Ok(data_ptr)
    }

    /// Load the element count (field 1, byte offset 8) from a `List<T>` pointer.
    fn emit_list_len(&mut self, block_id: HirId, list_ptr: HirId) -> CompilerResult<HirId> {
        let offset_8 = self.create_value(HirType::I64, HirValueKind::Constant(HirConstant::I64(8)));
        let len_field_ptr = self.create_value(
            HirType::Ptr(std::sync::Arc::new(HirType::I64)),
            HirValueKind::Instruction,
        );
        self.add_instruction(
            block_id,
            HirInstruction::GetElementPtr {
                result: len_field_ptr,
                ty: HirType::U8, // byte-offset GEP
                ptr: list_ptr,
                indices: vec![offset_8],
            },
        );

        let len = self.create_value(HirType::I64, HirValueKind::Instruction);
        self.add_instruction(
            block_id,
            HirInstruction::Load {
                result: len,
                ty: HirType::I64,
                ptr: len_field_ptr,
                align: 8,
                volatile: false,
            },
        );
        Ok(len)
    }

    fn int_type_width_and_sign(ty: &HirType) -> Option<(u8, bool)> {
        match ty {
            HirType::I8 => Some((8, true)),
            HirType::I16 => Some((16, true)),
            HirType::I32 => Some((32, true)),
            HirType::I64 => Some((64, true)),
            HirType::I128 => Some((128, true)),
            HirType::U8 => Some((8, false)),
            HirType::U16 => Some((16, false)),
            HirType::U32 => Some((32, false)),
            HirType::U64 => Some((64, false)),
            HirType::U128 => Some((128, false)),
            HirType::ISize => Some((crate::target_pointer_size() as u8 * 8, true)),
            HirType::USize => Some((crate::target_pointer_size() as u8 * 8, false)),
            _ => None,
        }
    }

    fn float_type_width(ty: &HirType) -> Option<u8> {
        match ty {
            HirType::F32 => Some(32),
            HirType::F64 => Some(64),
            _ => None,
        }
    }

    /// A cast between an integer and a growable list's header, which
    /// goes through the pointer to the header: int -> `Ptr(List)` ->
    /// `List`, or `List` -> `Ptr(List)` -> int. The integer is the
    /// address of the very header the list value names, so a list cast
    /// back and grown is the one every holder of the address sees.
    /// `None` for any other pair.
    fn list_header_cast(
        &mut self,
        block_id: HirId,
        operand: HirId,
        source_ty: &HirType,
        target_ty: &HirType,
    ) -> Option<HirId> {
        let is_int = |ty: &HirType| {
            matches!(
                ty,
                HirType::I64 | HirType::U64 | HirType::USize | HirType::ISize
            )
        };
        let header = |ty: &HirType| matches!(ty, HirType::Struct(_)) && is_list_header(ty);
        let step = |this: &mut Self, op: CastOp, value: HirId, ty: HirType| {
            let result = this.create_value(ty.clone(), HirValueKind::Instruction);
            this.add_instruction(
                block_id,
                HirInstruction::Cast {
                    op,
                    result,
                    ty,
                    operand: value,
                },
            );
            result
        };
        if is_int(source_ty) && header(target_ty) {
            let ptr = step(
                self,
                CastOp::IntToPtr,
                operand,
                HirType::Ptr(std::sync::Arc::new(target_ty.clone())),
            );
            return Some(step(self, CastOp::Bitcast, ptr, target_ty.clone()));
        }
        if header(source_ty) && is_int(target_ty) {
            let ptr = step(
                self,
                CastOp::Bitcast,
                operand,
                HirType::Ptr(std::sync::Arc::new(source_ty.clone())),
            );
            return Some(step(self, CastOp::PtrToInt, ptr, target_ty.clone()));
        }
        None
    }

    fn select_cast_op(&self, source_ty: &HirType, target_ty: &HirType) -> CastOp {
        use CastOp::*;

        if source_ty == target_ty {
            return Bitcast;
        }

        if matches!(source_ty, HirType::Bool) && Self::int_type_width_and_sign(target_ty).is_some()
        {
            return ZExt;
        }

        if let (Some((src_bits, src_signed)), Some((dst_bits, _dst_signed))) = (
            Self::int_type_width_and_sign(source_ty),
            Self::int_type_width_and_sign(target_ty),
        ) {
            if src_bits > dst_bits {
                return Trunc;
            }
            if src_bits < dst_bits {
                return if src_signed { SExt } else { ZExt };
            }
            return Bitcast;
        }

        if let (Some(src_bits), Some(dst_bits)) = (
            Self::float_type_width(source_ty),
            Self::float_type_width(target_ty),
        ) {
            if src_bits < dst_bits {
                return FpExt;
            }
            if src_bits > dst_bits {
                return FpTrunc;
            }
            return Bitcast;
        }

        if let (Some((_src_bits, src_signed)), Some(_dst_float_bits)) = (
            Self::int_type_width_and_sign(source_ty),
            Self::float_type_width(target_ty),
        ) {
            return if src_signed { SiToFp } else { UiToFp };
        }

        if let (Some(_src_float_bits), Some((_dst_bits, dst_signed))) = (
            Self::float_type_width(source_ty),
            Self::int_type_width_and_sign(target_ty),
        ) {
            return if dst_signed { FpToSi } else { FpToUi };
        }

        match (source_ty, target_ty) {
            (HirType::Ptr(_), HirType::I64 | HirType::U64 | HirType::USize | HirType::ISize) => {
                PtrToInt
            }
            (HirType::I64 | HirType::U64 | HirType::USize | HirType::ISize, HirType::Ptr(_)) => {
                IntToPtr
            }
            _ => Bitcast,
        }
    }

    /// Translate a typed expression into an SSA value in the current block.
    ///
    /// This is the builder's general expression-lowering entry point and is
    /// used throughout Zyntax compilation. It is public so compiler extensions,
    /// including registered [`BuiltinClass`](crate::builtin_class::BuiltinClass)
    /// implementations, can participate in the same lowering pipeline.
    pub fn translate_expression(
        &mut self,
        block_id: HirId,
        expr: &zyntax_typed_ast::TypedNode<zyntax_typed_ast::typed_ast::TypedExpression>,
    ) -> CompilerResult<HirId> {
        use crate::hir::{BinaryOp, UnaryOp};
        use zyntax_typed_ast::typed_ast::TypedExpression;

        match &expr.node {
            TypedExpression::Variable(name) => {
                if let Some((ptr, ty)) = self.global_slot(*name) {
                    let result = self.create_value(ty.clone(), HirValueKind::Instruction);
                    self.add_instruction(
                        block_id,
                        HirInstruction::Load {
                            result,
                            ty,
                            ptr,
                            align: 8,
                            volatile: false,
                        },
                    );
                    return Ok(result);
                }
                // Check if this is an address-taken variable - need to load from stack
                if let Some(&stack_slot) = self.stack_slots.get(name) {
                    let var_ty = self.var_types.get(name).cloned().unwrap_or(HirType::I64);
                    let result = self.create_value(var_ty.clone(), HirValueKind::Instruction);
                    self.add_instruction(
                        block_id,
                        HirInstruction::Load {
                            result,
                            ty: var_ty,
                            ptr: stack_slot,
                            align: 8,
                            volatile: false,
                        },
                    );
                    log::debug!(
                        "[SSA] Load address-taken var {:?} from stack slot {:?} -> {:?}",
                        name,
                        stack_slot,
                        result
                    );
                    return Ok(result);
                }

                // First try to read the variable - if it exists in scope, use it
                // Only treat as enum constructor if it's not a defined variable
                if let Some(value_id) = self.try_read_variable(*name, block_id) {
                    log::trace!("[SSA] Variable {:?} found in scope -> {:?}", name, value_id);
                    return Ok(value_id);
                }
                // A local defined in an earlier block is still the local:
                // it reaches here through a phi, and shadows any function
                // or constructor spelled the same.
                let is_local = self.var_types.contains_key(name)
                    || self.variable_writes.values().any(|w| w.contains(name));
                if is_local {
                    return Ok(self.read_variable(*name, block_id));
                }

                log::trace!("[SSA] Variable {:?} NOT found by try_read_variable!", name);

                // Variable not in scope - check for enum constructors
                // Use resolve_global() since the string may have been interned by a different arena (e.g., ZigBuilder)
                let name_str = name.resolve_global().unwrap_or_else(|| {
                    // Fallback to local arena if global resolution fails
                    let arena = self.arena.lock().unwrap();
                    arena
                        .resolve_string(*name)
                        .map(|s| s.to_string())
                        .unwrap_or_default()
                });

                log::debug!(
                    "[SSA] Variable not found: {:?} resolves to '{}', type: {:?}",
                    name,
                    name_str,
                    expr.ty
                );

                // Check for known enum constructors
                match name_str.as_str() {
                    "None" => {
                        log::debug!("[SSA] Recognized as enum constructor: {}", name_str);
                        return self.translate_enum_constructor(block_id, &name_str, &[], &expr.ty);
                    }
                    "Some" | "Ok" | "Err" => {
                        // These constructors require args - shouldn't appear as bare variables
                        // They should be Call expressions, not Variable expressions
                        // This likely means the Zig builder is producing the wrong AST
                        log::debug!(
                            "[SSA] ERROR: {} found as bare variable without args, type={:?}",
                            name_str,
                            expr.ty
                        );
                        // Read as undefined variable (will likely fail later)
                        Ok(self.read_variable(*name, block_id))
                    }
                    _ => {
                        // Check if this is a function name — emit a GetFunctionPointer call
                        // that the Cranelift backend will resolve to func_addr
                        if let Some(&func_id) = self.function_symbols.get(name) {
                            log::debug!(
                                "[SSA] Variable '{}' is a function — emitting function ref",
                                name_str
                            );
                            // Preserve the callable signature on the code address.
                            let ty = if matches!(expr.ty, Type::Function { .. }) {
                                self.convert_type(&expr.ty)
                            } else {
                                HirType::USize
                            };
                            let addr = self.create_value(ty, HirValueKind::Instruction);
                            self.add_instruction(
                                block_id,
                                HirInstruction::Call {
                                    result: Some(addr),
                                    callee: crate::hir::HirCallable::FuncRef(func_id),
                                    args: vec![],
                                    type_args: vec![],
                                    const_args: vec![],
                                    is_tail: false,
                                },
                            );
                            return Ok(addr);
                        }
                        // Not a function — reading as undefined variable
                        log::debug!(
                            "[SSA] Not an enum constructor or function, reading as undefined variable"
                        );
                        Ok(self.read_variable(*name, block_id))
                    }
                }
            }

            TypedExpression::Literal(lit) => {
                use zyntax_typed_ast::typed_ast::TypedLiteral;

                // String literals need to be stored as globals
                if let TypedLiteral::String(s) = lit {
                    Ok(self.create_string_global(*s))
                } else {
                    let ty = self.convert_type(&expr.ty);
                    let constant = self.translate_literal_with_type(lit, &ty);
                    Ok(self.create_value(ty, HirValueKind::Constant(constant)))
                }
            }

            TypedExpression::Binary(binary) => {
                use zyntax_typed_ast::typed_ast::BinaryOp as FrontendOp;

                let op = &binary.op;
                let left = &binary.left;
                let right = &binary.right;

                // Special handling for assignment
                if matches!(op, FrontendOp::Assign) {
                    return self.translate_assignment(block_id, left, right);
                }

                // `x == null` asks whether a reference is absent, which is
                // a question about which variant it holds.
                if matches!(op, FrontendOp::Eq | FrontendOp::Ne) {
                    if let Some(v) = self.translate_null_comparison(block_id, op, left, right)? {
                        return Ok(v);
                    }
                }

                // Logical AND/OR operators require short-circuit control flow.
                if matches!(op, FrontendOp::And | FrontendOp::Or) {
                    let left_val = self.translate_expression(block_id, left)?;
                    let left_block_id = self.continuation_block.take().unwrap_or(block_id);

                    let rhs_block_id = HirId::new();
                    let short_block_id = HirId::new();
                    let merge_block_id = HirId::new();

                    self.function
                        .blocks
                        .insert(rhs_block_id, HirBlock::new(rhs_block_id));
                    self.function
                        .blocks
                        .insert(short_block_id, HirBlock::new(short_block_id));
                    self.function
                        .blocks
                        .insert(merge_block_id, HirBlock::new(merge_block_id));

                    self.definitions.insert(rhs_block_id, IdMap::default());
                    self.definitions.insert(short_block_id, IdMap::default());
                    self.definitions.insert(merge_block_id, IdMap::default());

                    let (true_target, false_target, short_value) = match op {
                        FrontendOp::And => (rhs_block_id, short_block_id, false),
                        FrontendOp::Or => (short_block_id, rhs_block_id, true),
                        _ => unreachable!(),
                    };

                    self.term_dirty.push(left_block_id);
                    self.function
                        .blocks
                        .get_mut(&left_block_id)
                        .unwrap()
                        .terminator = HirTerminator::CondBranch {
                        condition: left_val,
                        true_target,
                        false_target,
                    };
                    self.function
                        .blocks
                        .get_mut(&left_block_id)
                        .unwrap()
                        .successors = vec![true_target, false_target];
                    self.function
                        .blocks
                        .get_mut(&rhs_block_id)
                        .unwrap()
                        .predecessors
                        .push(left_block_id);
                    self.function
                        .blocks
                        .get_mut(&short_block_id)
                        .unwrap()
                        .predecessors
                        .push(left_block_id);

                    let short_const = self.create_value(
                        HirType::Bool,
                        HirValueKind::Constant(crate::hir::HirConstant::Bool(short_value)),
                    );
                    self.term_dirty.push(short_block_id);
                    self.function
                        .blocks
                        .get_mut(&short_block_id)
                        .unwrap()
                        .terminator = HirTerminator::Branch {
                        target: merge_block_id,
                    };
                    self.function
                        .blocks
                        .get_mut(&short_block_id)
                        .unwrap()
                        .successors = vec![merge_block_id];
                    self.function
                        .blocks
                        .get_mut(&merge_block_id)
                        .unwrap()
                        .predecessors
                        .push(short_block_id);

                    let rhs_value = self.translate_expression(rhs_block_id, right)?;
                    let rhs_exit_block_id = self.continuation_block.take().unwrap_or(rhs_block_id);
                    self.term_dirty.push(rhs_exit_block_id);
                    self.function
                        .blocks
                        .get_mut(&rhs_exit_block_id)
                        .unwrap()
                        .terminator = HirTerminator::Branch {
                        target: merge_block_id,
                    };
                    self.function
                        .blocks
                        .get_mut(&rhs_exit_block_id)
                        .unwrap()
                        .successors = vec![merge_block_id];
                    self.function
                        .blocks
                        .get_mut(&merge_block_id)
                        .unwrap()
                        .predecessors
                        .push(rhs_exit_block_id);

                    // The merge of a short-circuit is a bool; a node typed
                    // dynamic or left untyped does not change that.
                    let result_type = match &expr.ty {
                        Type::Primitive(_) => self.convert_type(&expr.ty),
                        _ => HirType::Bool,
                    };
                    let result = self.create_value(result_type.clone(), HirValueKind::Instruction);
                    self.function
                        .blocks
                        .get_mut(&merge_block_id)
                        .unwrap()
                        .phis
                        .push(HirPhi {
                            result,
                            ty: result_type,
                            incoming: vec![
                                (short_const, short_block_id),
                                (rhs_value, rhs_exit_block_id),
                            ],
                        });

                    self.continuation_block = Some(merge_block_id);
                    return Ok(result);
                }

                // Check if this is a non-primitive type that might use operator overloading
                // For opaque/named types, try to dispatch to trait method
                // First, resolve the actual type from the variable if the expression is a Variable
                let left_actual_ty = self.resolve_actual_type(&left.node, &left.ty);
                let right_actual_ty = self.resolve_actual_type(&right.node, &right.ty);

                // Create a modified left/right with resolved types for trait dispatch
                let mut left_with_type = left.clone();
                let mut right_with_type = right.clone();
                left_with_type.ty = left_actual_ty;
                right_with_type.ty = right_actual_ty;

                if let Some(trait_call) = self.try_operator_trait_dispatch(
                    block_id,
                    op,
                    &left_with_type,
                    &right_with_type,
                    &expr.ty,
                )? {
                    return Ok(trait_call);
                }

                // `@` must dispatch through MatMul::matmul; do not silently alias to numeric `mul`.
                if matches!(op, FrontendOp::MatMul) {
                    // Lowering, not Analysis — `lower_declaration`
                    // routes Analysis errors through silent-drop
                    // (consistent with the historic
                    // yield-outside-compute policy). A missing
                    // matmul impl is a true lowering failure: the
                    // source asked for an operation that has no HIR
                    // encoding for the operand type, so the function
                    // can't be lowered at all and the caller must
                    // hear about it. Surfacing the error as Lowering
                    // makes `test_matmul_missing_impl_reports_clear_error`
                    // pass while leaving Analysis routing intact for
                    // genuinely-recoverable cases.
                    return Err(crate::CompilerError::Lowering(format!(
                        "matrix multiplication '@' requires MatMul::matmul implementation for lhs type {:?}",
                        left_with_type.ty
                    )));
                }

                // String concatenation: "a" + "b" → $IO$string_concat(a, b).
                // Either operand being a string decides it, and a nested
                // concatenation counts as one.
                let string_ty = Type::Primitive(zyntax_typed_ast::PrimitiveType::String);
                if matches!(op, FrontendOp::Add)
                    && (left_with_type.ty == string_ty
                        || right_with_type.ty == string_ty
                        || self.resolve_expr_type(left) == string_ty
                        || self.resolve_expr_type(right) == string_ty)
                {
                    let mut cur = block_id;
                    let left_val = self.translate_operand(&mut cur, left)?;
                    let right_val = self.translate_operand(&mut cur, right)?;
                    let result = self.create_value(
                        HirType::Ptr(std::sync::Arc::new(HirType::I8)),
                        HirValueKind::Instruction,
                    );
                    let call_inst = HirInstruction::Call {
                        result: Some(result),
                        callee: crate::hir::HirCallable::Symbol("$IO$string_concat".to_string()),
                        args: vec![left_val, right_val],
                        type_args: vec![],
                        const_args: vec![],
                        is_tail: false,
                    };
                    self.add_instruction(cur, call_inst);
                    self.settle(block_id, cur);
                    return Ok(result);
                }

                // Regular binary operations for primitive types
                let started = block_id;
                let mut block_id = block_id;
                let left_val = self.translate_operand(&mut block_id, left)?;
                let right_val = self.translate_operand(&mut block_id, right)?;

                // First-class SIMD: when either lowered operand is a
                // vector register this is element-wise vector
                // arithmetic. Route to an inline vector `Binary`
                // (broadcasting a scalar operand) and bypass the scalar
                // width / float-tag fixups below. Falls through for
                // operators with no vector encoding.
                let lhs_is_vec = matches!(
                    self.function.values.get(&left_val).map(|v| &v.ty),
                    Some(HirType::Vector(..))
                );
                let rhs_is_vec = matches!(
                    self.function.values.get(&right_val).map(|v| &v.ty),
                    Some(HirType::Vector(..))
                );
                if lhs_is_vec || rhs_is_vec {
                    if let Some(result) =
                        self.emit_vector_binary(block_id, op, left_val, right_val)?
                    {
                        self.settle(started, block_id);
                        return Ok(result);
                    }
                }

                if matches!(
                    op,
                    FrontendOp::FloorDiv | FrontendOp::FloorRem | FrontendOp::Pow
                ) {
                    let result = self.emit_floor_or_pow(&mut block_id, op, left_val, right_val);
                    self.settle(started, block_id);
                    return Ok(result);
                }

                if let Some(result) = self.emit_string_comparison(block_id, op, left_val, right_val)
                {
                    self.settle(started, block_id);
                    return Ok(result);
                }

                let (left_val, right_val) =
                    self.literal_at_operand_width(op, left, left_val, right, right_val);
                let result_type = self
                    .untyped_integer_result(expr, left, left_val, right_val)
                    .unwrap_or_else(|| self.convert_type(&expr.ty));

                // First-pass: pick the HIR op from the typed-AST operand
                // type. Then double-check against the *actual* lowered
                // SSA-value type — the typed AST sometimes infers e.g.
                // `Type::Int` for a sum-of-floats whose lowered HIR is
                // f64, and `convert_binary_op` would pick the integer
                // opcode in that case. Promote to the float opcode when
                // the operand register is actually f32 / f64.
                let mut hir_op = self.convert_binary_op(op, &left_with_type.ty);
                let lhs_hir_ty = self.function.values.get(&left_val).map(|v| v.ty.clone());
                let rhs_hir_ty = self.function.values.get(&right_val).map(|v| v.ty.clone());
                let lhs_is_float =
                    matches!(lhs_hir_ty.as_ref(), Some(HirType::F32) | Some(HirType::F64));
                let rhs_is_float =
                    matches!(rhs_hir_ty.as_ref(), Some(HirType::F32) | Some(HirType::F64));
                if lhs_is_float || rhs_is_float {
                    hir_op = match hir_op {
                        crate::hir::BinaryOp::Add => crate::hir::BinaryOp::FAdd,
                        crate::hir::BinaryOp::Sub => crate::hir::BinaryOp::FSub,
                        crate::hir::BinaryOp::Mul => crate::hir::BinaryOp::FMul,
                        crate::hir::BinaryOp::Div => crate::hir::BinaryOp::FDiv,
                        crate::hir::BinaryOp::Rem => crate::hir::BinaryOp::FRem,
                        crate::hir::BinaryOp::Eq => crate::hir::BinaryOp::FEq,
                        crate::hir::BinaryOp::Ne => crate::hir::BinaryOp::FNe,
                        crate::hir::BinaryOp::Lt => crate::hir::BinaryOp::FLt,
                        crate::hir::BinaryOp::Le => crate::hir::BinaryOp::FLe,
                        crate::hir::BinaryOp::Gt => crate::hir::BinaryOp::FGt,
                        crate::hir::BinaryOp::Ge => crate::hir::BinaryOp::FGe,
                        other => other,
                    };
                }

                // A comparison's value is a bool whatever the node was typed
                // as; its instruction runs at the operand type so the
                // backend knows the signedness.
                let comparison = matches!(
                    hir_op,
                    crate::hir::BinaryOp::Lt
                        | crate::hir::BinaryOp::Le
                        | crate::hir::BinaryOp::Gt
                        | crate::hir::BinaryOp::Ge
                        | crate::hir::BinaryOp::Eq
                        | crate::hir::BinaryOp::Ne
                        | crate::hir::BinaryOp::FLt
                        | crate::hir::BinaryOp::FLe
                        | crate::hir::BinaryOp::FGt
                        | crate::hir::BinaryOp::FGe
                        | crate::hir::BinaryOp::FEq
                        | crate::hir::BinaryOp::FNe
                );
                let result_type = if comparison {
                    HirType::Bool
                } else {
                    result_type
                };
                let inst_type = if comparison {
                    // The operand's own type decides the signedness of the
                    // compare; the node's type is what the frontend guessed.
                    match self.function.values.get(&left_val).map(|v| v.ty.clone()) {
                        Some(t) if !matches!(t, HirType::Void | HirType::Opaque(_)) => t,
                        _ => self.convert_type(&left.ty),
                    }
                } else {
                    result_type.clone()
                };

                // Float-op + integer-result-type mismatch: the typed AST
                // sometimes leaves `expr.ty` as `Type::Int` for arithmetic
                // expressions whose operands are floats (e.g.
                // `let r = 0.5 + 0.25` with no type annotation gets
                // `expr.ty = Type::Int`). `convert_binary_op` already
                // picked the float opcode from the left operand type
                // (FAdd / FSub / FMul / FDiv / FCmp*), but `inst_type`
                // came from `expr.ty` and stays I64. Downstream
                // dispatch in `crates/compiler/src/hir_interp.rs`
                // selects integer vs float by looking at `inst.ty`, so
                // a float op tagged I64 silently falls back to integer
                // arithmetic on the operand bit-patterns and truncates
                // the result. Patch up the type tag to match the
                // operand width so the op/type pair is internally
                // consistent.
                let is_float_op = matches!(
                    hir_op,
                    crate::hir::BinaryOp::FAdd
                        | crate::hir::BinaryOp::FSub
                        | crate::hir::BinaryOp::FMul
                        | crate::hir::BinaryOp::FDiv
                        | crate::hir::BinaryOp::FRem
                        | crate::hir::BinaryOp::FEq
                        | crate::hir::BinaryOp::FNe
                        | crate::hir::BinaryOp::FLt
                        | crate::hir::BinaryOp::FLe
                        | crate::hir::BinaryOp::FGt
                        | crate::hir::BinaryOp::FGe
                );
                let is_int_inst_ty =
                    !matches!(inst_type, HirType::F32 | HirType::F64 | HirType::Vector(..));
                let inst_type = if is_float_op && is_int_inst_ty {
                    let lhs_ty = self.convert_type(&left_with_type.ty);
                    match lhs_ty {
                        HirType::F32 | HirType::F64 => lhs_ty,
                        _ => {
                            let rhs_ty = self.convert_type(&right_with_type.ty);
                            match rhs_ty {
                                HirType::F32 | HirType::F64 => rhs_ty,
                                _ => HirType::F64,
                            }
                        }
                    }
                } else {
                    inst_type
                };

                // Same fix on the result-value's recorded type — for
                // non-comparison float ops the result is f64/f32 too.
                // Comparisons keep their Bool result type (they only had
                // the `inst.ty` tag corrected above).
                let result_type = if is_float_op
                    && !matches!(
                        hir_op,
                        crate::hir::BinaryOp::FEq
                            | crate::hir::BinaryOp::FNe
                            | crate::hir::BinaryOp::FLt
                            | crate::hir::BinaryOp::FLe
                            | crate::hir::BinaryOp::FGt
                            | crate::hir::BinaryOp::FGe
                    )
                    && !matches!(
                        result_type,
                        HirType::F32 | HirType::F64 | HirType::Vector(..)
                    ) {
                    inst_type.clone()
                } else {
                    result_type
                };

                // Normalize int operand widths for every Binary op so
                // backends never have to fix this up. Cranelift accepts
                // mismatched widths (it inserts an implicit extension)
                // but LLVM's verifier rejects every binary op — `icmp`,
                // `add`, `sub`, `mul`, etc. — when operands differ in
                // bit width. Patching that at the LLVM backend layer
                // would mean an extra `sext`/`zext` per op that bypasses
                // LLVM's instruction-selection heuristics. Emit the
                // width-promoting Cast here so both backends see
                // consistent IR and the HIR-level optimisers can hoist
                // the cast out of loops when the narrower side is a
                // loop invariant.
                //
                // Triggered when the typed AST lowered a literal as a
                // narrower int than the variable it interacts with
                // (e.g. `n * 2` where `n: i64` and the frontend types
                // the multiplier i32).
                //
                // Float ops are unaffected: the helper bails on the
                // first non-int operand.
                let (left_val, right_val) =
                    self.normalize_int_binary_operands(block_id, left_val, right_val);

                // The result of integer arithmetic is as wide as its
                // operands are computed at. When the typed AST declares a
                // wider result (`i * i` bound to an i64), the operands are
                // widened first so the operation happens at that width;
                // when it declares a narrower one, the operands decide.
                let is_comparison = matches!(
                    hir_op,
                    crate::hir::BinaryOp::Eq
                        | crate::hir::BinaryOp::Ne
                        | crate::hir::BinaryOp::Lt
                        | crate::hir::BinaryOp::Le
                        | crate::hir::BinaryOp::Gt
                        | crate::hir::BinaryOp::Ge
                );
                let (left_val, right_val, result_type, inst_type) = if is_comparison {
                    (left_val, right_val, result_type, inst_type)
                } else {
                    let operand_ty = self.function.values.get(&left_val).map(|v| v.ty.clone());
                    match (
                        operand_ty.as_ref().and_then(Self::int_type_width_and_sign),
                        Self::int_type_width_and_sign(&result_type),
                        operand_ty,
                    ) {
                        (Some((ow, _)), Some((rw, _)), Some(_)) if rw > ow => {
                            let l = self.coerce_scalar_to(block_id, left_val, &result_type);
                            let r = self.coerce_scalar_to(block_id, right_val, &result_type);
                            (l, r, result_type.clone(), result_type)
                        }
                        (Some((ow, _)), Some((rw, _)), Some(oty)) if rw < ow => {
                            (left_val, right_val, oty.clone(), oty)
                        }
                        (Some(_), Some(_), Some(oty)) => (left_val, right_val, result_type, oty),
                        _ => (left_val, right_val, result_type, inst_type),
                    }
                };

                // A float op is as wide as the operands it is given, and
                // the typed AST does not always agree: adding two `f32`
                // elements read out of a buffer is inferred `f64`,
                // because that is what a float literal defaults to. Every
                // backend takes the width from the operands, so a value
                // recorded at the other one contradicts its own
                // definition, and the next thing to consult the record
                // acts on a width the value never had. The operands are
                // the ones that decide.
                let float_operands = (
                    Self::float_scalar(self.function.values.get(&left_val).map(|v| &v.ty)).cloned(),
                    Self::float_scalar(self.function.values.get(&right_val).map(|v| &v.ty))
                        .cloned(),
                );
                // Two floats of different widths are brought to the wider
                // one first. `t.at(i, j) * 10.0` is an f32 against a
                // literal that defaults to f64, and an operation cannot
                // be performed at two widths at once: left alone, the
                // operands disagree with each other and with whatever
                // reads the result.
                let (left_val, right_val) = match &float_operands {
                    (Some(l), Some(r)) if l != r => {
                        let wider = if matches!(l, HirType::F64) { l } else { r };
                        let wider = wider.clone();
                        let left_val = self.coerce_scalar_to(block_id, left_val, &wider);
                        let right_val = self.coerce_scalar_to(block_id, right_val, &wider);
                        (left_val, right_val)
                    }
                    _ => (left_val, right_val),
                };
                let (result_type, inst_type) = match (
                    Self::float_scalar(self.function.values.get(&left_val).map(|v| &v.ty)),
                    Self::float_scalar(self.function.values.get(&right_val).map(|v| &v.ty)),
                ) {
                    (Some(l), Some(r)) if l == r && result_type != *l => {
                        let settled = l.clone();
                        // Comparisons keep their boolean result and only
                        // move the type the operation is performed at.
                        if matches!(result_type, HirType::F32 | HirType::F64) {
                            (settled.clone(), settled)
                        } else {
                            (result_type, settled)
                        }
                    }
                    _ => (result_type, inst_type),
                };

                let result = self.create_value(result_type.clone(), HirValueKind::Instruction);

                let inst = HirInstruction::Binary {
                    op: hir_op,
                    result,
                    ty: inst_type,
                    left: left_val,
                    right: right_val,
                };

                self.add_instruction(block_id, inst);
                self.settle(started, block_id);

                Ok(result)
            }

            TypedExpression::Unary(unary) => {
                let op = &unary.op;
                let operand = &unary.operand;

                // Resolve actual operand type for trait dispatch
                let operand_actual_ty = self.resolve_actual_type(&operand.node, &operand.ty);

                // Try trait dispatch for non-primitive types (e.g., -tensor → $Tensor$neg)
                let mut operand_with_type = operand.clone();
                operand_with_type.ty = operand_actual_ty;

                if let Some(trait_call) = self.try_unary_operator_trait_dispatch(
                    block_id,
                    op,
                    &operand_with_type,
                    &expr.ty,
                )? {
                    return Ok(trait_call);
                }

                // Regular unary operations for primitive types
                let started = block_id;
                let mut block_id = block_id;
                let operand_val = self.translate_operand(&mut block_id, operand)?;
                let operand_hir_ty = self
                    .function
                    .values
                    .get(&operand_val)
                    .map(|v| v.ty.clone())
                    .unwrap_or_else(|| self.convert_type(&operand_with_type.ty));

                // `+x` is `x`.
                if matches!(op, zyntax_typed_ast::typed_ast::UnaryOp::Plus) {
                    self.settle(started, block_id);
                    return Ok(operand_val);
                }

                // Logical not is a question about the value, not its bits:
                // a bool flips, a number asks whether it is zero. HIR `Not`
                // is the bitwise complement and stays for `BitNot`.
                if matches!(op, zyntax_typed_ast::typed_ast::UnaryOp::Not) {
                    let (bin_op, zero) = match &operand_hir_ty {
                        HirType::Bool => (crate::hir::BinaryOp::Xor, HirConstant::Bool(true)),
                        HirType::F32 | HirType::F64 => (
                            crate::hir::BinaryOp::FEq,
                            default_const_for(&operand_hir_ty),
                        ),
                        _ => (crate::hir::BinaryOp::Eq, default_const_for(&operand_hir_ty)),
                    };
                    let rhs =
                        self.create_value(operand_hir_ty.clone(), HirValueKind::Constant(zero));
                    let result = self.create_value(HirType::Bool, HirValueKind::Instruction);
                    self.add_instruction(
                        block_id,
                        HirInstruction::Binary {
                            op: bin_op,
                            result,
                            ty: operand_hir_ty,
                            left: operand_val,
                            right: rhs,
                        },
                    );
                    self.settle(started, block_id);
                    return Ok(result);
                }

                // Negation and complement keep the operand's type; the
                // typed AST's guess is used only when the operand has none.
                let result_type = match &operand_hir_ty {
                    HirType::Void | HirType::Opaque(_) => {
                        if matches!(expr.ty, Type::Unknown | Type::Any) {
                            self.convert_type(&operand_with_type.ty)
                        } else {
                            self.convert_type(&expr.ty)
                        }
                    }
                    ty => ty.clone(),
                };

                let hir_op = self.convert_unary_op(op);
                let result = self.create_value(result_type.clone(), HirValueKind::Instruction);

                let inst = HirInstruction::Unary {
                    op: hir_op,
                    result,
                    ty: result_type,
                    operand: operand_val,
                };

                self.add_instruction(block_id, inst);
                self.settle(started, block_id);

                Ok(result)
            }

            TypedExpression::Call(call) => {
                let callee = &call.callee;
                let args = &call.positional_args;

                // First-class SIMD constructors: `f32x4::splat(x)`,
                // `f32x4::new(a, b, c, d)`. The callee arrives as a
                // two-segment `Path` or a `$`-mangled `Variable`; the
                // type segment must name a `<prim>x<lanes>` vector. Every
                // constructor lowers to inline vector instructions.
                if let Some((type_name, member)) = Self::associated_call_parts(&callee.node) {
                    if let Some((elem_ty, lanes)) = Self::parse_simd_alias(&type_name) {
                        if let Some(result) =
                            self.emit_vector_constructor(block_id, &elem_ty, lanes, &member, args)?
                        {
                            return Ok(result);
                        }
                    }

                    // `Type::member(..)` still spelled as a path. The
                    // earlier resolve pass rewrites these to the mangled
                    // name, but it consults the declarations before they
                    // are collected, so a member declared in the program
                    // being lowered is not there to be found and the path
                    // survives to here. Translated as a value a path is
                    // nothing, and the call becomes an indirect one
                    // through an undef.
                    //
                    // Only a name that is actually a function is taken.
                    // Members that reach a target another way, extern
                    // struct methods among them, resolve no differently
                    // than before because none of them land here.
                    if matches!(callee.node, TypedExpression::Path(_)) {
                        let mangled = [
                            format!("{type_name}${member}"),
                            format!("_zyntax_ext_{type_name}_{member}"),
                            format!("${type_name}${member}"),
                        ]
                        .into_iter()
                        .map(|n| InternedString::new_global(&n))
                        .find(|n| {
                            self.function_symbols.contains_key(n)
                                || self.extern_link_names.contains_key(n)
                        });
                        if let Some(name) = mangled {
                            let mut direct = call.clone();
                            direct.callee = Box::new(zyntax_typed_ast::TypedNode {
                                node: TypedExpression::Variable(name),
                                ty: callee.ty.clone(),
                                span: callee.span,
                            });
                            let mut node = expr.clone();
                            node.node = TypedExpression::Call(direct);
                            return self.translate_expression(block_id, &node);
                        }
                    }
                }

                // F-string closure inlining: println(f"text {expr}") desugars to
                // println(__fstring__("text", expr)). Intercept this pattern and
                // emit individual print_dynamic() calls for each part, which properly
                // handle DynamicBox wrapping with Display trait dispatch for opaque types.
                if let TypedExpression::Variable(func_name) = &callee.node {
                    let outer_name = func_name.resolve_global().unwrap_or_default();
                    if (outer_name == "println"
                        || outer_name == "print"
                        || outer_name == "eprintln"
                        || outer_name == "eprint")
                        && args.len() == 1
                    {
                        if let TypedExpression::Call(inner_call) = &args[0].node {
                            if let TypedExpression::Variable(inner_name) = &inner_call.callee.node {
                                let inner_str = inner_name.resolve_global().unwrap_or_default();
                                if inner_str == "__fstring__" {
                                    // Flatten: emit print(part) for each f-string part
                                    let is_err = outer_name.starts_with('e');
                                    let print_symbol = if is_err {
                                        "$IO$eprint_dynamic".to_string()
                                    } else {
                                        "$IO$print_dynamic".to_string()
                                    };
                                    let println_symbol = if is_err {
                                        "$IO$eprintln_dynamic".to_string()
                                    } else {
                                        "$IO$println_dynamic".to_string()
                                    };

                                    let parts = &inner_call.positional_args;
                                    let last_idx = parts.len().saturating_sub(1);

                                    for (i, part) in parts.iter().enumerate() {
                                        let val = self.translate_expression(block_id, part)?;
                                        // Last part of println: use println_dynamic (adds newline)
                                        // All other parts: use print_dynamic (no newline)
                                        let symbol = if i == last_idx
                                            && (outer_name == "println" || outer_name == "eprintln")
                                        {
                                            &println_symbol
                                        } else {
                                            &print_symbol
                                        };

                                        let result = self
                                            .create_value(HirType::Void, HirValueKind::Instruction);
                                        let call_inst = HirInstruction::Call {
                                            result: Some(result),
                                            callee: crate::hir::HirCallable::Symbol(symbol.clone()),
                                            args: vec![val],
                                            type_args: vec![],
                                            const_args: vec![],
                                            is_tail: false,
                                        };
                                        self.add_instruction(block_id, call_inst);
                                    }

                                    // If println with no parts (empty f-string), or println
                                    // where the last part was handled by print (not println),
                                    // emit a final newline
                                    if parts.is_empty()
                                        && (outer_name == "println" || outer_name == "eprintln")
                                    {
                                        let newline_interned =
                                            zyntax_typed_ast::InternedString::new_global("");
                                        let newline_val =
                                            self.create_string_global(newline_interned);
                                        let result = self
                                            .create_value(HirType::Void, HirValueKind::Instruction);
                                        let call_inst = HirInstruction::Call {
                                            result: Some(result),
                                            callee: crate::hir::HirCallable::Symbol(println_symbol),
                                            args: vec![newline_val],
                                            type_args: vec![],
                                            const_args: vec![],
                                            is_tail: false,
                                        };
                                        self.add_instruction(block_id, call_inst);
                                    }

                                    return Ok(self.create_undef(HirType::Void));
                                }
                            }
                        }
                    }
                }

                // Phase H Tier 3: detect calls to a Resume<T>-typed
                // parameter — i.e. the handler body invoking its
                // continuation via `k(value)`. If the callee is a
                // `Variable(name)` and `name` is in our resume-params
                // set, translate the callee value (the Resume<T>
                // struct pointer) and the arg, then emit a Call to
                // `__zyntax_effect_resume(k, value)` instead of an
                // indirect call. The runtime symbol decodes the
                // Resume<T> struct (poll fn, state machine, result
                // slot, next state) and advances the caller's state
                // machine. Single-arg call is the only shape ZynML
                // supports for Resume<T> — multi-arg or named would
                // need a tuple/struct param anyway.
                if !self.resume_param_names.is_empty() {
                    if let TypedExpression::Variable(name) = &callee.node {
                        if self.resume_param_names.contains(name) {
                            let candidate_id = self.translate_expression(block_id, callee)?;
                            let value_arg = if let Some(arg) = call.positional_args.first() {
                                self.translate_expression(block_id, arg)?
                            } else {
                                self.create_value(
                                    HirType::I64,
                                    HirValueKind::Constant(crate::hir::HirConstant::I64(0)),
                                )
                            };
                            let result = self.create_value(HirType::I64, HirValueKind::Instruction);
                            let inst = HirInstruction::Call {
                                result: Some(result),
                                callee: crate::hir::HirCallable::Symbol(
                                    "__zyntax_effect_resume".to_string(),
                                ),
                                args: vec![candidate_id, value_arg],
                                type_args: vec![],
                                const_args: vec![],
                                is_tail: false,
                            };
                            self.add_instruction(block_id, inst);
                            return Ok(result);
                        }
                        // Phase H Tier 3: `abort(v)` inside a resumable
                        // handler body lowers to a call to
                        // `__zyntax_effect_abort` — the exception-like
                        // pattern where the handler returns to its
                        // caller WITHOUT resuming the continuation.
                        // Gated on resumable-handler context so a
                        // user-defined `abort` outside handlers doesn't
                        // accidentally get hijacked.
                        if name.as_str() == Some("abort") {
                            let value_arg = if let Some(arg) = call.positional_args.first() {
                                self.translate_expression(block_id, arg)?
                            } else {
                                self.create_value(
                                    HirType::I64,
                                    HirValueKind::Constant(crate::hir::HirConstant::I64(0)),
                                )
                            };
                            let result = self.create_value(HirType::I64, HirValueKind::Instruction);
                            let inst = HirInstruction::Call {
                                result: Some(result),
                                callee: crate::hir::HirCallable::Symbol(
                                    "__zyntax_effect_abort".to_string(),
                                ),
                                args: vec![value_arg],
                                type_args: vec![],
                                const_args: vec![],
                                is_tail: false,
                            };
                            self.add_instruction(block_id, inst);
                            return Ok(result);
                        }
                    }
                }

                // Phase H, M1.3: detect calls to effect operations.
                // If the enclosing function has `@effect(E)` and the
                // callee name matches an op of E, emit
                // `HirInstruction::PerformEffect` and short-circuit
                // the rest of Call handling. The lookup is a single
                // IndexMap probe — zero overhead for fns without
                // effects (empty map).
                if !self.effect_op_map.is_empty() {
                    if let TypedExpression::Variable(func_name) = &callee.node {
                        if let Some((effect_id, return_ty)) =
                            self.effect_op_map.get(func_name).cloned()
                        {
                            // Lower args.
                            let mut arg_vals = Vec::with_capacity(call.positional_args.len());
                            for arg in &call.positional_args {
                                arg_vals.push(self.translate_expression(block_id, arg)?);
                            }
                            // For Void-returning ops, emit no result; otherwise
                            // mint a fresh SSA value of the op's return type.
                            let result = if matches!(return_ty, HirType::Void) {
                                None
                            } else {
                                Some(
                                    self.create_value(return_ty.clone(), HirValueKind::Instruction),
                                )
                            };
                            let inst = HirInstruction::PerformEffect {
                                result,
                                effect_id,
                                op_name: *func_name,
                                args: arg_vals,
                                return_ty: return_ty.clone(),
                            };
                            self.add_instruction(block_id, inst);
                            return Ok(result.unwrap_or_else(|| self.create_undef(HirType::Void)));
                        }
                    }
                }

                // Fiber-def call-site lowering. When the callee is a
                // `fiber def` (signature.is_fiber == true), construct
                // a paused fiber via `FiberNew` instead of running
                // the body synchronously. The fiber-fn name set is
                // populated by lowering before any body is processed
                // so direct calls in either direction work.
                //
                // The function pointer to the fiber body is
                // materialised via `CreateClosure` with empty
                // captures — the cranelift backend lowers that to a
                // raw `func_addr`, which is exactly what
                // `krio_fiber_new` needs as its first argument.
                if let TypedExpression::Variable(func_name) = &callee.node {
                    let is_fiber_call = self.fiber_fn_names.contains(func_name) || {
                        let resolved = func_name.resolve_global().unwrap_or_default();
                        !resolved.is_empty()
                            && self
                                .fiber_fn_names
                                .contains(&InternedString::new_global(&resolved))
                    };
                    if is_fiber_call {
                        // Look up the fiber body's HirFunction id.
                        let fiber_fn_id = self
                            .function_symbols
                            .get(func_name)
                            .copied()
                            .or_else(|| {
                                let resolved = func_name.resolve_global().unwrap_or_default();
                                if resolved.is_empty() {
                                    None
                                } else {
                                    self.function_symbols
                                        .get(&InternedString::new_global(&resolved))
                                        .copied()
                                }
                            })
                            .ok_or_else(|| {
                                crate::CompilerError::Lowering(format!(
                                    "fiber function `{}` not found in function table",
                                    func_name.resolve_global().unwrap_or_default()
                                ))
                            })?;

                        // CreateClosure with no captures yields the
                        // raw function pointer, pointer-wide; see the
                        // backend's `func_addr` lowering for the op.
                        let fn_ptr = self.create_value(HirType::USize, HirValueKind::Instruction);
                        self.add_instruction(
                            block_id,
                            HirInstruction::CreateClosure {
                                result: fn_ptr,
                                closure_ty: HirType::USize,
                                function: fiber_fn_id,
                                captures: vec![],
                            },
                        );

                        // Stack size 0 → krio_fiber_new uses its
                        // default. A future API surface can plumb
                        // an explicit stack-size hint from a
                        // `@stack_size(N)` annotation.
                        let zero_stack = self.create_value(
                            HirType::I64,
                            HirValueKind::Constant(crate::hir::HirConstant::I64(0)),
                        );

                        // Result type is `Fiber<T>` where T is the
                        // fiber def's declared return (yield) type.
                        let fiber_inner = match &expr.ty {
                            Type::Fiber(inner) => inner.as_ref().clone(),
                            other => other.clone(),
                        };
                        let fiber_hir_ty =
                            HirType::Fiber(Box::new(self.convert_type(&fiber_inner)));
                        let result =
                            self.create_value(fiber_hir_ty.clone(), HirValueKind::Instruction);
                        self.add_instruction(
                            block_id,
                            HirInstruction::FiberNew {
                                result,
                                ty: fiber_hir_ty,
                                closure: fn_ptr,
                                stack_size: zero_stack,
                            },
                        );
                        return Ok(result);
                    }
                }

                // Check if callee is a function name (direct call) vs expression (indirect call)
                // Path expressions should be resolved to Variable during lowering/type resolution
                let (hir_callable, indirect_callee_val, callee_func_key) =
                    if let TypedExpression::Variable(func_name) = &callee.node {
                        // Resolve the function name string using global interner
                        // (InternedString.resolve_global() returns the actual string value)
                        let name_str = func_name.resolve_global().unwrap_or_else(|| {
                            // Fallback to local arena if global resolution fails
                            let arena = self.arena.lock().unwrap();
                            arena
                                .resolve_string(*func_name)
                                .map(|s| s.to_string())
                                .unwrap_or_default()
                        });

                        // ML SIMD intrinsics (Phase 0.2): a `dot_u8i8` /
                        // `vload` / etc. free-function call lowers directly to
                        // its dedicated HIR vector instruction. `fma` is NOT
                        // here — it routes through `intrinsic_alias_map` as an
                        // `Intrinsic::Fma` call below.
                        if let Some(result) = self.try_emit_simd_intrinsic(
                            block_id,
                            &name_str,
                            &call.positional_args,
                            &expr.ty,
                        )? {
                            return Ok(result);
                        }

                        if name_str == INTERNAL_RENDER_EVENT_ALIAS
                            || name_str == INTERNAL_STREAM_EVENT_ALIAS
                        {
                            // Internal runtime event calls are lowered as side-effect markers.
                            // Evaluate arguments for side effects, then erase the call from HIR.
                            for arg in &call.positional_args {
                                self.translate_expression(block_id, arg)?;
                            }
                            for named in &call.named_args {
                                self.translate_expression(block_id, &named.value)?;
                            }
                            return Ok(self.create_undef(HirType::Void));
                        }

                        // Check for enum constructors (Some, Ok, Err)
                        if name_str == "Some" || name_str == "Ok" || name_str == "Err" {
                            return self
                                .translate_enum_constructor(block_id, &name_str, args, &expr.ty);
                        } else if name_str.starts_with('$') {
                            // Check if this is an external runtime symbol (e.g., "$IO$println")
                            // External symbols start with '$' and are resolved at link time
                            (
                                crate::hir::HirCallable::Symbol(name_str),
                                None,
                                Some(*func_name),
                            )
                        } else if let Some(intrinsic) = self
                            .intrinsic_alias_map
                            .get(func_name)
                            .or_else(|| {
                                // The callee may have been interned through
                                // an arena distinct from the global interner
                                // used at alias-map construction. Re-key the
                                // probe through the resolved string so both
                                // sides see the same identity.
                                self.intrinsic_alias_map
                                    .get(&InternedString::new_global(&name_str))
                            })
                            .copied()
                            // The alias stands in for a stdlib `extern def`.
                            // A name this program defines with a body of its
                            // own is that definition, and the call has to
                            // reach it. Checked through the resolved string
                            // as well, for the same interning reason.
                            .filter(|_| !self.defines_own_body(func_name, &name_str))
                        {
                            // Route stdlib intrinsic-aliased fn (e.g. `sqrt`)
                            // to a direct Cranelift intrinsic. The body in
                            // `prelude.zynml` is a stub and never reached at
                            // codegen — every call site is rewritten here
                            // into `HirCallable::Intrinsic(..)`, which the
                            // Cranelift backend lowers to a single hardware
                            // instruction (FSQRT for Sqrt).
                            log::debug!(
                                "[SSA] Routed call '{}' to HIR intrinsic {:?}",
                                name_str,
                                intrinsic
                            );
                            (
                                crate::hir::HirCallable::Intrinsic(intrinsic),
                                None,
                                Some(*func_name),
                            )
                        } else if let Some(&func_id) = self.function_symbols.get(func_name) {
                            // Direct function call to known function
                            (
                                crate::hir::HirCallable::Function(func_id),
                                None,
                                Some(*func_name),
                            )
                        } else if let Some(link_name) = self.extern_link_names.get(func_name) {
                            // External function with link_name (e.g., tensor_add -> $Tensor$add)
                            log::debug!(
                                "[SSA] Resolved extern call '{}' -> '{}'",
                                name_str,
                                link_name
                            );
                            (
                                crate::hir::HirCallable::Symbol(link_name.clone()),
                                None,
                                Some(*func_name),
                            )
                        } else if let Some(func_id) =
                            lookup_by_resolved_name(&self.function_symbols, &name_str)
                        {
                            // Fallback: the callee's `InternedString`
                            // didn't match any registered key directly,
                            // but two `InternedString`s carrying the
                            // same underlying global string can exist
                            // when different parts of the pipeline
                            // intern through different arenas. The
                            // The lambda-body path (a body produced
                            // by `resolve_signal_calls`) hit this when
                            // the rewritten `Variable("__signal_set_i32")`
                            // had a different InternedString instance
                            // than the same name in `function_symbols`.
                            // String-equality fallback resolves it.
                            log::debug!(
                                "[SSA] Resolved Function call '{}' via name fallback \
                                 (direct InternedString lookup missed; same string)",
                                name_str,
                            );
                            (
                                crate::hir::HirCallable::Function(func_id),
                                None,
                                Some(*func_name),
                            )
                        } else if let Some(link_name) =
                            lookup_link_by_resolved_name(&self.extern_link_names, &name_str)
                        {
                            log::debug!(
                                "[SSA] Resolved extern call '{}' -> '{}' via name fallback",
                                name_str,
                                link_name,
                            );
                            (
                                crate::hir::HirCallable::Symbol(link_name),
                                None,
                                Some(*func_name),
                            )
                        } else {
                            // Debug: log every dimension of the miss so
                            // embedders can pinpoint
                            // why a known function isn't resolving.
                            let fs_keys: Vec<String> = self
                                .function_symbols
                                .keys()
                                .filter_map(|k| k.resolve_global())
                                .collect();
                            let extern_keys: Vec<String> = self
                                .extern_link_names
                                .keys()
                                .filter_map(|k| k.resolve_global())
                                .collect();
                            log::debug!(
                                "[SSA] Indirect fallback for callee '{}': \
                                 function_symbols has {} entries (sample: {:?}), \
                                 extern_link_names has {} entries (sample: {:?})",
                                name_str,
                                fs_keys.len(),
                                &fs_keys[..fs_keys.len().min(8)],
                                extern_keys.len(),
                                &extern_keys[..extern_keys.len().min(8)],
                            );
                            // Translate the callee — for a Variable, this either
                            // reads an existing local (a real function-pointer-typed
                            // value) or, if the name is truly unknown, synthesises
                            // an Undef placeholder via `read_variable`.
                            let callee_val = self.translate_expression(block_id, callee)?;

                            // Refuse to emit `Indirect(Undef)`. An indirect call
                            // through a null pointer either fails Cranelift
                            // verification (best case) or JITs to a call to address
                            // 0 and SIGSEGVs at runtime (worst case
                            // "Update — Layer 5"). Either outcome hides the real
                            // problem — a Call to a name that resolves to nothing
                            // in scope. Surface that as a clean compiler error so
                            // embedders see "declare your extern" instead of a
                            // crash with no IR context. Legitimate Indirect calls
                            // (e.g. a local `let f = some_function; f(42)`) yield
                            // a non-Undef callee_val and pass through unchanged.
                            let callee_is_undef = self
                                .function
                                .values
                                .get(&callee_val)
                                .map(|v| matches!(v.kind, HirValueKind::Undef))
                                .unwrap_or(true);
                            if callee_is_undef {
                                return Err(crate::CompilerError::Lowering(format!(
                                    "Call to undefined function '{name}'. \
                                     Declare it as `extern fn {name}(...)` if it's \
                                     host-provided, or define it in scope before \
                                     this call. ({fs_count} known functions, \
                                     {ext_count} known externs.)",
                                    name = name_str,
                                    fs_count = fs_keys.len(),
                                    ext_count = extern_keys.len(),
                                )));
                            }
                            (
                                crate::hir::HirCallable::Indirect(callee_val),
                                Some(callee_val),
                                Some(*func_name),
                            )
                        }
                    } else {
                        // General expression (e.g., field access, method call result)
                        let callee_val = self.translate_expression(block_id, callee)?;
                        (
                            crate::hir::HirCallable::Indirect(callee_val),
                            Some(callee_val),
                            None,
                        )
                    };

                // Arity-based dispatch: when a tensor constructor (zeros, ones)
                // is called with an array literal shape argument, redirect to the
                // dimension-specific variant and flatten the array elements.
                // e.g., Tensor::zeros([2, 3]) → $Tensor$zeros_2d(2, 3)
                // Arity-based dispatch for tensor shape constructors.
                // Tensor::zeros([2, 3]) → $Tensor$zeros_2d(2, 3)
                // Matches on callee function name pattern "Tensor$zeros" / "Tensor$ones".
                let mut arity_dispatched = false;
                let hir_callable = if args.len() == 1 {
                    let func_name_str = callee_func_key.and_then(|k| k.resolve_global());
                    let is_shape_constructor = func_name_str
                        .as_ref()
                        .map_or(false, |n| n == "Tensor$zeros" || n == "Tensor$ones");
                    if is_shape_constructor {
                        if let TypedExpression::Array(elements) = &args[0].node {
                            // Map function name to the $-prefixed ZRTL symbol with arity suffix
                            let base = if func_name_str.as_ref().unwrap().contains("zeros") {
                                "$Tensor$zeros"
                            } else {
                                "$Tensor$ones"
                            };
                            match elements.len() {
                                1 => {
                                    arity_dispatched = true;
                                    crate::hir::HirCallable::Symbol(format!("{}_1d", base))
                                }
                                2 => {
                                    arity_dispatched = true;
                                    crate::hir::HirCallable::Symbol(format!("{}_2d", base))
                                }
                                3 => {
                                    arity_dispatched = true;
                                    crate::hir::HirCallable::Symbol(format!("{}_3d", base))
                                }
                                _ => hir_callable,
                            }
                        } else {
                            hir_callable
                        }
                    } else {
                        hir_callable
                    }
                } else {
                    hir_callable
                };

                // Translate arguments — flatten array literals for arity-dispatched calls
                let started = block_id;
                let mut block_id = block_id;
                let mut arg_vals = Vec::new();
                if arity_dispatched && args.len() == 1 {
                    if let TypedExpression::Array(elements) = &args[0].node {
                        for elem in elements {
                            arg_vals.push(self.translate_operand(&mut block_id, elem)?);
                        }
                    }
                } else {
                    // Each argument reaches the callee as the type the
                    // callee declared, so a concrete value passed into
                    // an `Any` parameter is boxed here rather than
                    // arriving as a raw scalar the callee reads as a
                    // pointer. Only applied when the recorded
                    // parameter list lines up one-to-one with the
                    // arguments, so an implicit receiver or a
                    // defaulted tail leaves the values untouched.
                    // An extern bound to a runtime symbol is marshalled
                    // against the signature that symbol registered, by
                    // the backend, so its `Any` parameter is not a box
                    // here and handing it one would box twice. The
                    // `__name__` spelling marks the ones the compiler
                    // synthesises; the print names cover the aliases a
                    // prelude declares without a link name of their own.
                    let takes_raw_dynamic = callee_func_key.is_some_and(|key| {
                        if self.extern_link_names.contains_key(&key) {
                            return true;
                        }
                        let name = key.resolve_global().unwrap_or_default();
                        name.starts_with("__")
                            || matches!(
                                name.as_str(),
                                "println" | "print" | "eprintln" | "eprint" | "print_dynamic"
                            )
                    });
                    let declared_params = callee_func_key
                        .filter(|_| !takes_raw_dynamic)
                        .and_then(|key| self.function_param_types.get(&key).cloned())
                        .filter(|params| params.len() == args.len());
                    for (i, arg) in args.iter().enumerate() {
                        // A list literal is laid out as it is translated, so
                        // what it is being passed into has to be known
                        // first: `[2, 3]` is a list of i64 on its own and a
                        // `List<i32>` parameter needs it strided four bytes
                        // apart, which no coercion afterwards can undo.
                        // Same reasoning as the annotated binding.
                        let saved_expected = self.expected_elem_ty.take();
                        let saved_growable = self.expected_growable;
                        if let Some(params) = &declared_params {
                            self.expected_elem_ty = self.declared_element_type(&params[i]);
                            self.expected_growable = self.declares_list(&params[i]);
                        }
                        let value = self.translate_operand(&mut block_id, arg);
                        self.expected_elem_ty = saved_expected;
                        self.expected_growable = saved_growable;
                        let value = value?;
                        let value = match &declared_params {
                            Some(params) => {
                                let target = params[i].clone();
                                let value = self.coerce_for_transfer(block_id, value, arg, &target);
                                // And at the width the parameter declares.
                                // LLVM refuses a call whose argument is not
                                // as wide as its callee takes.
                                if matches!(target, Type::Primitive(_)) {
                                    self.bind_at_declared_width(block_id, value, &target)
                                } else {
                                    value
                                }
                            }
                            None => value,
                        };
                        arg_vals.push(value);
                    }
                }

                // Fill in default values for missing optional arguments
                if let Some(func_key) = callee_func_key {
                    if let Some(params) = self.function_default_params.get(&func_key).cloned() {
                        // Filter to non-self params only
                        let non_self_params: Vec<_> = params
                            .iter()
                            .filter(|p| {
                                let name = p.name.resolve_global().unwrap_or_default();
                                name != "self"
                            })
                            .collect();
                        while arg_vals.len() < non_self_params.len() {
                            let idx = arg_vals.len();
                            if let Some(default_expr) = &non_self_params[idx].default_value {
                                let default_val =
                                    self.translate_operand(&mut block_id, default_expr)?;
                                arg_vals.push(default_val);
                            } else {
                                break; // No more defaults available
                            }
                        }
                    }
                }

                // Translate type arguments for generic calls
                let type_args: Vec<HirType> = call
                    .type_args
                    .iter()
                    .map(|ty| self.convert_type(ty))
                    .collect();

                // Create call instruction — resolve return type from function table
                // when the parser hasn't propagated it (expr.ty is Unit/Unknown/Any)
                let result_type = {
                    let raw = self.convert_type(&expr.ty);
                    if matches!(raw, HirType::Void) || matches!(&expr.ty, Type::Unknown | Type::Any)
                    {
                        // Try to resolve from function_return_types
                        let from_table = callee_func_key.and_then(|fk| {
                            self.function_return_types
                                .get(&fk)
                                .map(|rt| self.convert_type(rt))
                        });
                        // Taken as stated, including when it is `Void`.
                        // The table and the signature the callee is
                        // compiled with both come from
                        // `return_infer::effective_return_type`, which
                        // exists so the two cannot disagree: a function
                        // with no annotation and no path returning a
                        // value is `Unit` on both sides.
                        //
                        // This used to answer `I64` for a `Void` entry
                        // unless the callee was one of four builtins
                        // named here, on the reasoning that every
                        // Cranelift call returns i64. It made the call
                        // site contradict the definition for every
                        // function written without a return type, which
                        // Cranelift absorbed and LLVM refused, taking
                        // the whole LLVM tier down for any program
                        // containing one.
                        from_table.unwrap_or(raw)
                    } else {
                        raw
                    }
                };
                let result = if result_type != HirType::Void {
                    Some(self.create_value(result_type.clone(), HirValueKind::Instruction))
                } else {
                    None
                };

                let inst = HirInstruction::Call {
                    result,
                    callee: hir_callable,
                    args: arg_vals.clone(),
                    type_args,          // Preserve type arguments from TypedCall
                    const_args: vec![], // TODO: Preserve const args when TypedCall supports them
                    // NOTE: Tail call detection requires control flow analysis.
                    // Need to verify: (1) call is last instruction, (2) no cleanup needed, (3) compatible calling convention
                    // WORKAROUND: Always false (safe, but misses optimization opportunity)
                    // FUTURE (v2.0): Add tail call analysis pass
                    // Estimated effort: 8-10 hours (requires CFG analysis)
                    is_tail: false,
                };

                self.add_instruction(block_id, inst);

                // Add uses (for indirect calls, track callee value)
                if let Some(callee_val) = indirect_callee_val {}

                // Track argument uses
                let result_or_void = result.unwrap_or_else(|| self.create_undef(HirType::Void));
                for arg in &arg_vals {}
                self.settle(started, block_id);

                Ok(result_or_void)
            }

            TypedExpression::Compute(compute) => {
                let kernel_ty = Self::extract_kernel_type(&compute.body);
                let has_direct_yield = compute.body.statements.iter().any(|stmt| {
                    matches!(
                        stmt.node,
                        zyntax_typed_ast::typed_ast::TypedStatement::Yield(_)
                    )
                });

                match kernel_ty {
                    // ----------------------------------------------------------------
                    // @kernel elementwise — stride-4 SIMD vectorised element transform.
                    //
                    // Pattern matched: for i in range { arr[i] = arr[i] OP scalar }
                    //
                    // Emits a stride-4 SIMD loop using `emit_elementwise_simd_loop`.
                    // Sets `simd_continue_block` so that `process_statement` redirects
                    // subsequent statements to the loop's after-block.
                    //
                    // Falls back to runtime dispatch if the body pattern is not recognised.
                    // ----------------------------------------------------------------
                    ComputeKernelType::Elementwise => {
                        if let Some((arr_name, _loop_var, vec_op, elem_ty, scalar_expr)) =
                            Self::try_extract_elementwise_pattern(&compute.body)
                        {
                            // Find the compute arg that matches the array variable.
                            let arr_arg = compute.args.iter().find(|a| {
                                matches!(&a.node, TypedExpression::Variable(n) if *n == arr_name)
                            });

                            if let Some(arr_arg) = arr_arg {
                                // Evaluate the array arg → *List<T> pointer.
                                let list_ptr = self.translate_expression(block_id, arr_arg)?;

                                // Extract data pointer (field 0 of the List struct).
                                let data_ptr =
                                    self.emit_list_data_ptr(block_id, list_ptr, &elem_ty)?;

                                // Extract length (field 1 of the List struct).
                                let len = self.emit_list_len(block_id, list_ptr)?;

                                // Evaluate the scalar operand.
                                let scalar_raw =
                                    self.translate_expression(block_id, &scalar_expr)?;

                                // Cast the scalar to elem_ty if necessary.
                                // Example: float literals default to F64 in the grammar,
                                // but the SIMD loop needs F32 when elem_ty = F32.
                                let scalar_needs_cast = matches!(
                                    (&scalar_expr.ty, &elem_ty),
                                    (
                                        zyntax_typed_ast::Type::Primitive(
                                            zyntax_typed_ast::PrimitiveType::F64
                                        ),
                                        HirType::F32
                                    )
                                );
                                let scalar = if scalar_needs_cast {
                                    let casted =
                                        self.create_value(HirType::F32, HirValueKind::Instruction);
                                    self.add_instruction(
                                        block_id,
                                        HirInstruction::Cast {
                                            result: casted,
                                            ty: HirType::F32,
                                            operand: scalar_raw,
                                            op: CastOp::FpTrunc,
                                        },
                                    );
                                    casted
                                } else {
                                    scalar_raw
                                };

                                log::debug!(
                                    "[SSA] compute(): @kernel elementwise → \
                                     emit_elementwise_simd_loop arr={:?} op={:?} elem={:?}",
                                    arr_name,
                                    vec_op,
                                    elem_ty
                                );

                                let after_block = self.emit_elementwise_simd_loop(
                                    block_id, data_ptr, len, scalar, vec_op, elem_ty,
                                )?;

                                // Signal to process_statement that subsequent code
                                // belongs in after_block, not the (now-terminated) block_id.
                                self.simd_continue_block = Some(after_block);

                                // The compute() expression's value is the list pointer
                                // (the array is mutated in-place).
                                return Ok(list_ptr);
                            }
                        }

                        // Pattern not matched — fall back to runtime dispatch.
                        log::debug!(
                            "[SSA] compute(): @kernel elementwise → runtime dispatch \
                             (pattern not matched)"
                        );
                        return self.translate_compute_dispatch_call(block_id, expr, compute);
                    }

                    // ----------------------------------------------------------------
                    // @kernel reduce — accumulation over a sequence.
                    // Uses the existing yield-stack path.  Full vector accumulator
                    // (VectorSplat + VectorHorizontalReduce) is planned for M3.
                    // ----------------------------------------------------------------
                    ComputeKernelType::Reduce => {
                        if !has_direct_yield {
                            // No yield in body — fall through to dispatch.
                            return self.translate_compute_dispatch_call(block_id, expr, compute);
                        }
                        // Fall through to the yield-stack path below.
                    }

                    // ----------------------------------------------------------------
                    // Generic (no recognised @kernel directive)
                    // ----------------------------------------------------------------
                    ComputeKernelType::Generic => {
                        if !has_direct_yield {
                            return self.translate_compute_dispatch_call(block_id, expr, compute);
                        }
                        // Fall through to yield-stack path.
                    }
                }

                // Yield-stack path: evaluate compute args for side-effects,
                // then process body statements collecting yielded HIR values.
                for arg in &compute.args {
                    self.translate_expression(block_id, arg)?;
                }

                self.compute_yield_stack.push(Vec::new());
                let mut current_block = block_id;
                for stmt in &compute.body.statements {
                    // Skip @kernel directive sentinels — they are metadata only
                    // and have no runtime representation.
                    if Self::is_kernel_directive_stmt(stmt) {
                        continue;
                    }
                    current_block =
                        self.lower_nested_statements(current_block, std::slice::from_ref(stmt))?;
                }

                let yields = self.compute_yield_stack.pop().unwrap_or_default();
                if let Some(last_yield) = yields.last().copied() {
                    Ok(last_yield)
                } else {
                    self.translate_compute_dispatch_call(block_id, expr, compute)
                }
            }

            TypedExpression::Field(field_access) => {
                let object = &field_access.object;
                let field = &field_access.field;
                let started = block_id;
                let mut block_id = block_id;
                let object_val = self.translate_operand(&mut block_id, object)?;
                // The read is straight-line from here, so it ends where the
                // object did.
                self.settle(started, block_id);

                // Resolve actual type — handles both variables (via var_typed_ast_types)
                // and nested field accesses (via type registry walk)
                let object_type = self.resolve_expr_type(object);

                // Special case: accessing 'value' field on an abstract type
                // Abstract types are zero-cost - they ARE their underlying value
                // So accessing the 'value' field just returns the value itself
                if let Type::Named { id, .. } = &object_type {
                    if let Some(type_def) = self.type_registry.get_type_by_id(*id) {
                        if matches!(
                            &type_def.kind,
                            zyntax_typed_ast::type_registry::TypeKind::Abstract { .. }
                        ) {
                            let field_name_str = {
                                let arena = self.arena.lock().unwrap();
                                arena
                                    .resolve_string(*field)
                                    .map(|s| s.to_string())
                                    .unwrap_or_default()
                            };

                            if field_name_str == "value" {
                                // Abstract types are zero-cost: .value just returns the object itself.
                                return Ok(object_val);
                            }
                        }
                    }
                }

                // Calculate field index
                let field_index = self.get_field_index(&object_type, field)?;

                // Strict V1 reference-class lowering: when the object's
                // SSA value is typed `Ptr(Struct{..})` the field lives on
                // the heap. Emit byte-offset GEP + Load (matching the
                // shape SRA expects). This must run BEFORE the
                // single-field-flatten / ExtractValue paths below — those
                // operate on value-typed aggregates and produce wrong
                // codegen for pointer-typed objects.
                let object_hir_ty = self.function.values.get(&object_val).map(|v| v.ty.clone());
                if let Some(HirType::Ptr(ref pointee)) = object_hir_ty {
                    if let HirType::Struct(ref hir_struct) = **pointee {
                        let hir_struct = &self.struct_body(hir_struct);
                        if let Some(field_ty) = hir_struct.fields.get(field_index as usize).cloned()
                        {
                            let offset = crate::object_header::field_layout(&hir_struct.fields).0
                                [field_index as usize];

                            let offset_id = self.create_value(
                                HirType::I64,
                                HirValueKind::Constant(crate::hir::HirConstant::I64(offset as i64)),
                            );
                            let gep_id = self.create_value(
                                HirType::Ptr(std::sync::Arc::new(HirType::U8)),
                                HirValueKind::Instruction,
                            );
                            self.add_instruction(
                                block_id,
                                HirInstruction::GetElementPtr {
                                    result: gep_id,
                                    ty: HirType::U8,
                                    ptr: object_val,
                                    indices: vec![offset_id],
                                },
                            );

                            let field_ptr = self.create_value(
                                HirType::Ptr(std::sync::Arc::new(field_ty.clone())),
                                HirValueKind::Instruction,
                            );
                            self.add_instruction(
                                block_id,
                                HirInstruction::Cast {
                                    result: field_ptr,
                                    ty: HirType::Ptr(std::sync::Arc::new(field_ty.clone())),
                                    op: crate::hir::CastOp::Bitcast,
                                    operand: gep_id,
                                },
                            );

                            let load_result =
                                self.create_value(field_ty.clone(), HirValueKind::Instruction);
                            self.add_instruction(
                                block_id,
                                HirInstruction::Load {
                                    result: load_result,
                                    ty: field_ty,
                                    ptr: field_ptr,
                                    align: 8,
                                    volatile: false,
                                },
                            );
                            // Unbox if the field is `Type::Any` and the
                            // use-site has a concrete target type. See
                            // `maybe_unbox_for_any_field` for the
                            // `zyntax_box_get_X` selection table.
                            return Ok(self.maybe_unbox_for_any_field(
                                block_id,
                                load_result,
                                &object_type,
                                field_index as usize,
                                &expr.ty,
                            ));
                        }
                    }
                }

                // Single-field structs MAY be flattened by Cranelift's ABI at
                // call/return boundaries (the struct value IS the field value,
                // so an ExtractValue on the bare scalar is invalid). But inside
                // a function body — particularly for `self` in an impl method,
                // or for struct literals constructed locally — the SSA value
                // still has `HirType::Struct{...}` and ExtractValue is the
                // right thing.
                //
                // Decide based on the SSA value's actual HirType, not a count.
                // If the value already lacks fields (i.e. Cranelift's ABI has
                // flattened the struct away), return as-is; otherwise do
                // ExtractValue.
                let num_fields = if let Type::Named { id, .. } = &object_type {
                    self.type_registry
                        .get_type_by_id(*id)
                        .map(|td| td.fields.len())
                        .unwrap_or(0)
                } else {
                    0
                };

                // Only take the shortcut when the value really HAS been
                // flattened. A locally built struct literal still carries
                // `HirType::Struct{..}` and its field has to come out with
                // ExtractValue; bitcasting there hands back the aggregate
                // itself, which composes into nonsense once the field is
                // another struct.
                let object_still_aggregate = matches!(
                    self.function.values.get(&object_val).map(|v| &v.ty),
                    Some(HirType::Struct(hs)) if !hs.fields.is_empty()
                );

                if num_fields == 1 && field_index == 0 && !object_still_aggregate {
                    // Cranelift's ABI flattens single-field structs at
                    // function-arg/return boundaries — the param's actual
                    // Cranelift value is the bare scalar even though the
                    // SSA `HirType` still says `Struct{[I32]}`. The
                    // original shortcut (`return object_val as-is`) is
                    // correct for the Cranelift VALUE (it IS the field),
                    // but the consumer reading `object_val`'s HirType saw
                    // `Struct{...}` and fell into wrong codegen paths —
                    // notably `print_dynamic`'s boxing taking the
                    // "Unhandled type" fallback that prints the field as
                    // an opaque pointer-tag instead of the i32 value.
                    //
                    // Fix: rebind the value with the field's actual type
                    // so downstream type-driven dispatch (boxing,
                    // arithmetic widening, etc.) sees the right HirType.
                    // The Cranelift value stays the same — we just emit a
                    // Bitcast which Cranelift will lower to a no-op when
                    // the IR types match (both i32 here).
                    let field_ty = if let Type::Named { id, .. } = &object_type {
                        self.type_registry
                            .get_type_by_id(*id)
                            .and_then(|td| td.fields.first().map(|f| self.convert_type(&f.ty)))
                    } else {
                        None
                    };
                    if let Some(field_hir_ty) = field_ty {
                        let object_hir_ty =
                            self.function.values.get(&object_val).map(|v| v.ty.clone());
                        let raw = if object_hir_ty.as_ref() != Some(&field_hir_ty) {
                            // Rebind with the field's HirType via Bitcast.
                            let rebind =
                                self.create_value(field_hir_ty.clone(), HirValueKind::Instruction);
                            self.add_instruction(
                                block_id,
                                HirInstruction::Cast {
                                    result: rebind,
                                    ty: field_hir_ty,
                                    op: crate::hir::CastOp::Bitcast,
                                    operand: object_val,
                                },
                            );
                            rebind
                        } else {
                            object_val
                        };
                        // Even on the single-field shortcut, the field
                        // may be declared `Type::Any` (box-pointer
                        // slot) — apply the same autounbox the
                        // ExtractValue path does so
                        // `let v: f64 = b.payload` round-trips when
                        // `b` is a single-field struct.
                        return Ok(self.maybe_unbox_for_any_field(
                            block_id,
                            raw,
                            &object_type,
                            field_index as usize,
                            &expr.ty,
                        ));
                    }
                    // Fall through to ExtractValue when we couldn't resolve
                    // the field type.
                }

                // Resolve the field's actual type from the struct definition.
                // The expr.ty may be Type::Unknown if the parser didn't propagate types.
                let result_type = if matches!(&expr.ty, Type::Unknown | Type::Any) {
                    if let Type::Named { id, .. } = &object_type {
                        self.typed_field_index(&object_type, field_index as usize)
                            .and_then(|i| self.type_registry.get_type_by_id(*id)?.fields.get(i))
                            .map(|f| self.convert_type(&f.ty))
                            .unwrap_or_else(|| self.convert_type(&expr.ty))
                    } else {
                        self.convert_type(&expr.ty)
                    }
                } else {
                    self.convert_type(&expr.ty)
                };
                let result = self.create_value(result_type.clone(), HirValueKind::Instruction);

                let inst = HirInstruction::ExtractValue {
                    result,
                    ty: result_type,
                    aggregate: object_val,
                    indices: vec![field_index],
                };

                self.add_instruction(block_id, inst);

                // Unbox if the declared field type is `Type::Any` and
                // the use-site has a concrete target type.
                Ok(self.maybe_unbox_for_any_field(
                    block_id,
                    result,
                    &object_type,
                    field_index as usize,
                    &expr.ty,
                ))
            }

            TypedExpression::Index(index_expr) => {
                let started = block_id;
                let mut block_id = block_id;
                let object = &index_expr.object;
                let index = &index_expr.index;
                let object_val = self.translate_operand(&mut block_id, object)?;
                let index_val = self.translate_operand(&mut block_id, index)?;

                // First-class SIMD: `v[i]` on a vector value is a static
                // lane extract, not a memory load. The lane index must
                // be a compile-time constant.
                if self.vector_layout_of(object_val).is_some() {
                    let lane = self.const_lane_index(index_val).ok_or_else(|| {
                        crate::CompilerError::Lowering(
                            "vector lane index must be a constant".to_string(),
                        )
                    })?;
                    let result = self.emit_vector_extract_lane(block_id, object_val, lane)?;
                    self.settle(started, block_id);
                    return Ok(result);
                }

                // A tuple is an aggregate value. Its fields must be extracted
                // from that value, rather than addressed as array elements.
                if let Type::Tuple(fields) = self.resolve_expr_type(object) {
                    let raw_index = self.const_integer_index(index_val).ok_or_else(|| {
                        crate::CompilerError::Lowering(
                            "tuple value index must be a constant".to_string(),
                        )
                    })?;
                    let index = if raw_index < 0 {
                        raw_index + fields.len() as i128
                    } else {
                        raw_index
                    };
                    let index = usize::try_from(index).map_err(|_| {
                        crate::CompilerError::Lowering(format!(
                            "tuple value index {raw_index} out of bounds"
                        ))
                    })?;
                    let field = fields.get(index).ok_or_else(|| {
                        crate::CompilerError::Lowering(format!(
                            "tuple value index {raw_index} out of bounds"
                        ))
                    })?;
                    let field_ty = self.convert_type(field);
                    let result = self.create_value(field_ty.clone(), HirValueKind::Instruction);
                    self.add_instruction(
                        block_id,
                        HirInstruction::ExtractValue {
                            result,
                            ty: field_ty,
                            aggregate: object_val,
                            indices: vec![index as u32],
                        },
                    );
                    self.settle(started, block_id);
                    return Ok(result);
                }

                // The grammar layer assigns `Type::Unknown` to every
                // Index expression (see
                // `runtime2/interpreter.rs::construct_expression`),
                // so `expr.ty` is rarely the actual element type.
                // Fall back to the resolved element type derived from
                // the object's type — the same chain the let-binding
                // and array-literal lowering use. Without this, the
                // load below picks up `HirType::I64` from
                // `convert_type(Type::Unknown)` and the Load reads
                // the wrong width.
                let mut elem_hir_ty = self.convert_type(&expr.ty);
                if matches!(elem_hir_ty, HirType::I64 | HirType::Void)
                    && matches!(&expr.ty, Type::Any | Type::Unknown | Type::Primitive(_))
                {
                    let resolved_elem = self.resolve_expr_type(expr);
                    let resolved_hir = self.convert_type(&resolved_elem);
                    if !matches!(resolved_hir, HirType::Void) {
                        elem_hir_ty = resolved_hir;
                    }
                }

                // For `List<T>` indexing, `object_val` is a pointer to a
                // `List<T>` struct `{ i64 data, i64 len, i64 cap }` (built by
                // `TypedExpression::Array` above). GEP'ing straight off that
                // pointer treats its first 8 bytes (the data pointer field)
                // as if they were the element buffer — `xs[0]` then returns
                // the high-half of the data-ptr address and `xs[1]` returns
                // the `len` field, etc. Load the data pointer first, then
                // GEP relative to that. For non-list types (raw arrays,
                // tuples, etc.) we keep the old direct-GEP path. Detection
                // works at the HIR-type level since the front-end may type
                // `xs` as either `Type::Array { .. }` (raw array literal)
                // or `Type::Named { .. }` (when it resolves the type alias
                // back to the `List` prelude struct).
                let object_hir_ty = self.function.values.get(&object_val).map(|v| v.ty.clone());
                // Three HIR shapes count as "List-typed" here:
                //   * `Ptr(Struct{i64, i64, i64})` — what
                //     `TypedExpression::Array` produces locally when
                //     it constructs the List struct in-place.
                //   * `Struct(name = "List" | "Array", …)` — what a
                //     value of List<T> looks like as a function-call
                //     return tag. The type registry pre-registers
                //     `List` with 0 fields and the declaration walker
                //     may not have re-flowed the real fields back, so
                //     we accept any field count and match on the
                //     name. (See memory snapshot "Generic Struct
                //     Field Access (List<T>)" for the ordering
                //     quirk.)
                //   * `Ptr(Struct{name = "List" | "Array"})` — same
                //     situation as the previous bullet but wrapped
                //     in a Ptr.
                let extract_struct = |ty: &HirType| -> Option<crate::hir::HirStructType> {
                    match ty {
                        HirType::Struct(s) => Some(s.clone()),
                        HirType::Ptr(inner) => match inner.as_ref() {
                            HirType::Struct(s) => Some(s.clone()),
                            _ => None,
                        },
                        _ => None,
                    }
                };
                let is_list_shape_hir = object_hir_ty
                    .as_ref()
                    .and_then(extract_struct)
                    .map(|s| {
                        let three_i64s = s.fields.len() == 3
                            && matches!(s.fields[0], HirType::I64)
                            && matches!(s.fields[1], HirType::I64)
                            && matches!(s.fields[2], HirType::I64);
                        let named_list_or_array = s
                            .name
                            .and_then(|n| n.resolve_global())
                            .map(|n| n == "List" || n == "Array")
                            .unwrap_or(false);
                        three_i64s || named_list_or_array
                    })
                    .unwrap_or(false);
                // Cross-call-boundary / function-parameter case: the
                // raw `object.ty` is `Type::Any` for a Variable
                // expression (per the parser's literal-default), but
                // `resolve_expr_type` chases through
                // `var_typed_ast_types` to the registered type — the
                // function parameter's full `Array<T>` / `List<T>` /
                // `Named { id }` shape. Check there for the list
                // shape: matches `Type::Array`, `Type::Named` whose
                // registry name is `Array` / `List`, or any other
                // type whose underlying HIR form is the same
                // pointer-to-`{data,len,cap}` struct.
                let resolved_object_ty = self.resolve_expr_type(object);
                let is_list_shape_named = match &resolved_object_ty {
                    Type::Array { .. } => true,
                    Type::Named { id, .. } => self
                        .type_registry
                        .get_type_by_id(*id)
                        .and_then(|td| td.name.resolve_global())
                        .map(|n| n == "Array" || n == "List")
                        .unwrap_or(false),
                    _ => false,
                };
                // A plain `Ptr<T>` says what its elements are, and says
                // it more reliably than the index expression does: the
                // grammar types every Index as `Type::Unknown`, and the
                // fallback above only recovers what `resolve_expr_type`
                // can see. Left at the `I64` that `Type::Unknown`
                // becomes, the load reads eight bytes of an `f32` buffer
                // and everything after it works on the wrong bits.
                if !is_list_shape_hir && !is_list_shape_named {
                    // `Ptr<T>` reaches here as either shape depending on
                    // where it came from: a local keeps `Ptr`, while a
                    // parameter or a struct field arrives as a reference.
                    // Both are the address of a `T`.
                    let pointee = match &object_hir_ty {
                        Some(HirType::Ptr(inner)) => Some(inner.as_ref()),
                        Some(HirType::Ref { pointee, .. }) => Some(pointee.as_ref()),
                        _ => None,
                    };
                    if let Some(pointee) = pointee {
                        if !matches!(pointee, HirType::Void) {
                            elem_hir_ty = pointee.clone();
                        }
                    }
                }

                if (is_list_shape_hir || is_list_shape_named)
                    && matches!(&expr.ty, Type::Array { size: None, .. })
                {
                    elem_hir_ty = self.element_storage_type(&expr.ty);
                }

                let gep_base = if is_list_shape_hir || is_list_shape_named {
                    // Load the data pointer directly as `Ptr(elem)` — see
                    // `emit_list_data_ptr` for the AA rationale (the previous
                    // I64 + IntToPtr round-trip blocked LICM in hot loops).
                    let data_ptr_ty = HirType::Ptr(std::sync::Arc::new(elem_hir_ty.clone()));
                    let data_ptr =
                        self.create_value(data_ptr_ty.clone(), HirValueKind::Instruction);
                    self.add_instruction(
                        block_id,
                        HirInstruction::Load {
                            result: data_ptr,
                            ty: data_ptr_ty,
                            ptr: object_val,
                            align: 8,
                            volatile: false,
                        },
                    );
                    data_ptr
                } else {
                    object_val
                };

                let result_type = HirType::Ptr(std::sync::Arc::new(elem_hir_ty.clone()));
                let gep_result = self.create_value(result_type.clone(), HirValueKind::Instruction);

                let gep_inst = HirInstruction::GetElementPtr {
                    result: gep_result,
                    ty: result_type,
                    ptr: gep_base,
                    indices: vec![index_val],
                };

                self.add_instruction(block_id, gep_inst);

                // Load the value
                let load_result = self.create_value(elem_hir_ty.clone(), HirValueKind::Instruction);

                let alignment = crate::value_layout::align_of_hir_ty(&elem_hir_ty) as u32;
                let load_inst = HirInstruction::Load {
                    result: load_result,
                    ty: elem_hir_ty,
                    ptr: gep_result,
                    align: alignment,
                    volatile: false,
                };

                self.add_instruction(block_id, load_inst);

                self.settle(started, block_id);
                Ok(load_result)
            }

            TypedExpression::If(if_expr) => {
                // Evaluate if expression with branches
                let condition = &if_expr.condition;
                let then_branch = &if_expr.then_branch;
                let else_branch = &if_expr.else_branch;

                let cond_val = self.translate_expression(block_id, condition)?;
                // Where control is once the condition has been evaluated.
                // A short-circuit `and`/`or` in the condition builds its
                // own blocks and leaves control in its merge block, not
                // in the one this expression started in. Branching from
                // the start block would overwrite the terminator that
                // enters the short-circuit's blocks, orphan them, and
                // branch on a value defined in one of them.
                let cond_block_id = self.continuation_block.take().unwrap_or(block_id);

                // Two small scalar arms that cannot trap or act are both
                // evaluated where the condition is, and one is selected.
                if Self::speculatable_scalar(&expr.ty)
                    && self.speculatable(then_branch, &mut 8)
                    && self.speculatable(else_branch, &mut 8)
                {
                    let then_val = self.translate_expression(cond_block_id, then_branch)?;
                    let else_val = self.translate_expression(cond_block_id, else_branch)?;
                    let ty = self.convert_type(&expr.ty);
                    let result = self.emit_select(cond_block_id, cond_val, then_val, else_val, &ty);
                    if cond_block_id != block_id {
                        self.continuation_block = Some(cond_block_id);
                    }
                    return Ok(result);
                }

                // Create blocks for then/else/merge
                let then_block_id = HirId::new();
                let else_block_id = HirId::new();
                let merge_block_id = HirId::new();

                // Create blocks in function
                self.function
                    .blocks
                    .insert(then_block_id, HirBlock::new(then_block_id));
                self.function
                    .blocks
                    .insert(else_block_id, HirBlock::new(else_block_id));
                self.function
                    .blocks
                    .insert(merge_block_id, HirBlock::new(merge_block_id));

                // The branch blocks read bindings through their single
                // predecessor without copying the entire definition map.
                self.definitions.insert(then_block_id, IdMap::default());
                self.definitions.insert(else_block_id, IdMap::default());
                self.definitions.insert(merge_block_id, IdMap::default());
                self.sealed_blocks.insert(then_block_id);
                self.sealed_blocks.insert(else_block_id);

                // Set conditional branch terminator for the block the
                // condition left control in
                self.term_dirty.push(cond_block_id);
                self.function
                    .blocks
                    .get_mut(&cond_block_id)
                    .unwrap()
                    .terminator = HirTerminator::CondBranch {
                    condition: cond_val,
                    true_target: then_block_id,
                    false_target: else_block_id,
                };

                // Update predecessors/successors
                self.function
                    .blocks
                    .get_mut(&cond_block_id)
                    .unwrap()
                    .successors = vec![then_block_id, else_block_id];
                self.function
                    .blocks
                    .get_mut(&then_block_id)
                    .unwrap()
                    .predecessors
                    .push(cond_block_id);
                self.function
                    .blocks
                    .get_mut(&else_block_id)
                    .unwrap()
                    .predecessors
                    .push(cond_block_id);

                // Translate then branch. The branch's translation may run
                // its own nested control flow (another if-expression / Block
                // chain) and end up in a DIFFERENT block — `continuation_block`
                // points at that tail. Wire the Branch-to-merge onto that
                // tail block, not the original `then_block_id`, otherwise
                // we clobber the nested CondBranch and the inner branches
                // get severed (Cranelift verifier then complains about
                // missing brif args / unreachable blocks).
                let saved_cont_before_then = self.continuation_block.take();
                let then_val = self.translate_expression(then_block_id, then_branch)?;
                let then_tail = self.continuation_block.take().unwrap_or(then_block_id);
                self.continuation_block = saved_cont_before_then;
                let then_val = self.meet_declared_any(then_tail, then_val, then_branch, &expr.ty);
                self.term_dirty.push(then_tail);
                self.function.blocks.get_mut(&then_tail).unwrap().terminator =
                    HirTerminator::Branch {
                        target: merge_block_id,
                    };
                self.function.blocks.get_mut(&then_tail).unwrap().successors = vec![merge_block_id];
                self.function
                    .blocks
                    .get_mut(&merge_block_id)
                    .unwrap()
                    .predecessors
                    .push(then_tail);

                // Translate else branch — same continuation-tail handling
                // as the then branch.
                let saved_cont_before_else = self.continuation_block.take();
                let else_val = self.translate_expression(else_block_id, else_branch)?;
                let else_tail = self.continuation_block.take().unwrap_or(else_block_id);
                self.continuation_block = saved_cont_before_else;
                let else_val = self.meet_declared_any(else_tail, else_val, else_branch, &expr.ty);
                self.term_dirty.push(else_tail);
                self.function.blocks.get_mut(&else_tail).unwrap().terminator =
                    HirTerminator::Branch {
                        target: merge_block_id,
                    };
                self.function.blocks.get_mut(&else_tail).unwrap().successors = vec![merge_block_id];
                self.function
                    .blocks
                    .get_mut(&merge_block_id)
                    .unwrap()
                    .predecessors
                    .push(else_tail);

                // Phi in merge block — only when the if-expression actually
                // produces a value (non-Void result type). Statement-like ifs
                // (lowered from `match` with side-effecting arms, blocks ending
                // in unit) declare `expr.ty = Unit` → Void. Emitting a phi with
                // ty:Void but incoming i32/i64 values from the branches' last
                // expressions fails Cranelift's verifier (mismatched arg types).
                // When the result is Void, return an undef-Void and skip the
                // phi entirely — the surrounding code is using the if for side
                // effects, not its value.
                let result_type = self.convert_type(&expr.ty);
                let result = if matches!(result_type, HirType::Void) {
                    self.create_value(HirType::Void, HirValueKind::Undef)
                } else {
                    let r = self.create_value(result_type.clone(), HirValueKind::Instruction);
                    self.function
                        .blocks
                        .get_mut(&merge_block_id)
                        .unwrap()
                        .phis
                        .push(HirPhi {
                            result: r,
                            ty: result_type,
                            incoming: vec![(then_val, then_tail), (else_val, else_tail)],
                        });
                    r
                };

                // Set continuation block so subsequent code executes in merge block
                self.continuation_block = Some(merge_block_id);

                Ok(result)
            }

            TypedExpression::Struct(struct_lit) => {
                // Build struct value directly using InsertValue operations
                let struct_ty = self.convert_type(&expr.ty);

                log::trace!(
                    "[SSA STRUCT LIT] Building struct literal with type {:?}, {} fields",
                    struct_ty,
                    struct_lit.fields.len()
                );

                // Strict V1 reference-class lowering: when `convert_type`
                // returns `Ptr(Struct{..})` the class is `@reference`. Emit
                // a heap allocation (`Intrinsic::Malloc`) and write each
                // field through a byte-offset GEP. `scalar_replace_alloc`
                // recognises this exact shape — single-block malloc +
                // tracked GEPs + Loads/Stores — and collapses the
                // allocation back to SSA registers when it does not
                // escape.
                if let HirType::Ptr(ref inner) = struct_ty {
                    if let HirType::Struct(ref hir_struct) = **inner {
                        // Compute per-field offsets using natural alignment
                        // (each field aligned to its own size, struct
                        // padded to the largest field). This mirrors the
                        // ABI Cranelift uses for value-typed structs and
                        // keeps Loads/Stores aligned.
                        let (offsets, total_size) =
                            crate::object_header::field_layout(&hir_struct.fields);
                        // The descriptor the object's type has, ahead of the
                        // literal's own fields.
                        let header = self.header_descriptor(&expr.ty);
                        let first_field = header.is_some() as usize;

                        // Allocation site. Two modes:
                        //   * Normal: emit `Call(Intrinsic::Malloc, [size])`
                        //     and field-store through the returned pointer.
                        //   * Pooled (`array_pool_placement = Some(ptr)`):
                        //     skip the malloc entirely — the array literal
                        //     lowering pre-allocated one big buffer for all
                        //     N bodies and handed us a pointer to slot i.
                        //     Field stores go directly to that slot, so the
                        //     N bodies end up contiguous in memory. Spatial
                        //     locality matches a value-type Array<Body> on
                        //     cache-bound architectures (x86 GHA runners)
                        //     while preserving the pointer-array surface
                        //     the rest of the compiler expects.
                        let malloc_result = if let Some(slot_ptr) = self.array_pool_placement {
                            slot_ptr
                        } else {
                            let size_const = self.create_value(
                                HirType::I64,
                                HirValueKind::Constant(crate::hir::HirConstant::I64(
                                    total_size as i64,
                                )),
                            );
                            let r = self.create_value(struct_ty.clone(), HirValueKind::Instruction);
                            self.add_instruction(
                                block_id,
                                HirInstruction::Call {
                                    result: Some(r),
                                    callee: crate::hir::HirCallable::Intrinsic(
                                        crate::hir::Intrinsic::Malloc,
                                    ),
                                    args: vec![size_const],
                                    type_args: vec![],
                                    const_args: vec![],
                                    is_tail: false,
                                },
                            );
                            r
                        };

                        if let Some(descriptor) = header {
                            let word = self.read_descriptor(block_id, descriptor);
                            self.store_at_offset(block_id, malloc_result, 0, word, HirType::I64);
                        }

                        // For each field: emit GEP (byte offset) + Store.
                        // GEPs use HirType::U8 + a single i64 byte-offset
                        // index, exactly the shape
                        // `aggregate_split` / `scalar_replace_alloc`
                        // expect.
                        let field_typed_types = self.get_field_typed_types(&expr.ty);
                        for (i, field) in struct_lit.fields.iter().enumerate() {
                            let field_ty = hir_struct.fields[i + first_field].clone();
                            let mut field_val =
                                self.translate_expecting(block_id, &field.value, &field_ty)?;
                            if let Some(types) = field_typed_types.as_ref() {
                                if matches!(types.get(i), Some(Type::Any)) {
                                    field_val = self.maybe_box_for_any_field(block_id, field_val);
                                }
                            }
                            let offset = offsets[i + first_field] as i64;

                            // Coerce the initializer to the field's declared
                            // width before storing. An integer literal types as
                            // i32, so `n: i64 = 0` would otherwise `Store` a
                            // 4-byte value into an 8-byte slot, leaving the high
                            // bytes of the freshly malloc'd (uninitialized) region
                            // intact — a garbage read on any allocator that
                            // doesn't hand back zeroed memory.
                            let field_val = self.coerce_scalar_to(block_id, field_val, &field_ty);

                            let offset_id = self.create_value(
                                HirType::I64,
                                HirValueKind::Constant(crate::hir::HirConstant::I64(offset)),
                            );
                            let gep_id = self.create_value(
                                HirType::Ptr(std::sync::Arc::new(HirType::U8)),
                                HirValueKind::Instruction,
                            );
                            self.add_instruction(
                                block_id,
                                HirInstruction::GetElementPtr {
                                    result: gep_id,
                                    ty: HirType::U8,
                                    ptr: malloc_result,
                                    indices: vec![offset_id],
                                },
                            );

                            // Cast u8 ptr → field ptr so Store sees the
                            // right pointee type. SRA tolerates the
                            // pointer-typed Cast (`cast_iidxs`).
                            let field_ptr = self.create_value(
                                HirType::Ptr(std::sync::Arc::new(field_ty.clone())),
                                HirValueKind::Instruction,
                            );
                            self.add_instruction(
                                block_id,
                                HirInstruction::Cast {
                                    result: field_ptr,
                                    ty: HirType::Ptr(std::sync::Arc::new(field_ty.clone())),
                                    op: crate::hir::CastOp::Bitcast,
                                    operand: gep_id,
                                },
                            );

                            self.add_instruction(
                                block_id,
                                HirInstruction::Store {
                                    value: field_val,
                                    ptr: field_ptr,
                                    align: 8,
                                    volatile: false,
                                },
                            );
                        }

                        log::trace!("[SSA STRUCT LIT REF] Returning heap-allocated struct pointer");
                        return Ok(malloc_result);
                    }
                }

                // For `Any` field autoboxing — when a field is declared
                // `Type::Any`, the slot is `HirType::I64` (pointer-sized,
                // intended to hold a `DynamicBox*`). If the value being
                // stored isn't already i64-shaped, we have to wrap it
                // through `zyntax_box_X(value)` so the slot ends up with
                // a real box pointer rather than a raw bit-pattern
                // (which currently crashes the LLVM backend at the
                // `bitcast i32 to i64` step).
                let field_typed_types = self.get_field_typed_types(&expr.ty);

                // Every field is evaluated before the first insertion, so a
                // field reading a struct this one replaces sees it whole.
                let mut field_vals = Vec::with_capacity(struct_lit.fields.len());
                for (i, field) in struct_lit.fields.iter().enumerate() {
                    let mut field_val = self.translate_expression(block_id, &field.value)?;
                    if let Some(types) = field_typed_types.as_ref() {
                        if matches!(types.get(i), Some(Type::Any)) {
                            field_val = self.maybe_box_for_any_field(block_id, field_val);
                        }
                    }

                    // Coerce to the field's declared width, exactly as the
                    // reference path above does. An integer literal types
                    // as i32, so `x: i64 = 1` would otherwise insert a
                    // 4-byte value into an 8-byte slot and leave the high
                    // half undefined — which reads back as the field plus
                    // whatever shared the slot.
                    if let HirType::Struct(ref hir_struct) = struct_ty {
                        if let Some(field_ty) = hir_struct.fields.get(i).cloned() {
                            field_val = self.coerce_scalar_to(block_id, field_val, &field_ty);
                        }
                    }
                    field_vals.push(field_val);
                }

                // Start with an undefined struct value
                let mut current_struct = self.create_value(struct_ty.clone(), HirValueKind::Undef);

                // Insert each field value into the struct
                for (i, field_val) in field_vals.into_iter().enumerate() {
                    log::trace!("[SSA STRUCT LIT] Inserting field {}", i);

                    // Create new struct value with the field inserted
                    let next_struct =
                        self.create_value(struct_ty.clone(), HirValueKind::Instruction);

                    self.add_instruction(
                        block_id,
                        HirInstruction::InsertValue {
                            result: next_struct,
                            ty: struct_ty.clone(),
                            aggregate: current_struct,
                            value: field_val,
                            indices: vec![i as u32],
                        },
                    );

                    current_struct = next_struct;
                }

                log::trace!("[SSA STRUCT LIT] Returning struct value");

                // Return the final struct value (not a pointer!)
                Ok(current_struct)
            }

            TypedExpression::Array(elements) => {
                let started = block_id;
                let mut block_id = block_id;
                // Lower array literal as List<T> struct: { data: i64 (ptr), len: i64, capacity: i64 }
                // This matches the List<T> struct definition in prelude.zynml and allows
                // field access (shape.data, shape.len) via extractvalue to work correctly.
                //
                // Pull the element type from `expr.ty` when the parser
                // managed to fill it in. If not (the typed-AST hands us
                // `Array { element_type: Any, .. }` for any literal whose
                // first element is a Variable expression, because
                // `construct_expression` defaults Variable to `Type::Any`),
                // re-resolve through the first element via the same
                // `resolve_expr_type` walk the let-binding uses. Without
                // this the alloca below is `[i64; n]` regardless of the
                // actual element type, and storing `Body` struct values
                // into i64 slots produces a verifier panic in Cranelift.
                // What the literal is being stored INTO wins over what it
                // infers about itself. `[10, 20, 30]` is a list of i32
                // whatever it is assigned to, so a `List<i64>` binding
                // would otherwise lay the data out four bytes apart and
                // read it back eight at a time.
                // A literal typed as `List<T>` or an array of `T` holds `T`,
                // whatever position it is in; one typed no further says by
                // its first element.
                let inferred_elem_ty = match self.declared_element_type(&expr.ty) {
                    Some(elem) => elem,
                    None => {
                        if let Some(first) = elements.first() {
                            self.resolve_expr_type(first)
                        } else {
                            Type::Any
                        }
                    }
                };
                // The binding only wins where the two agree on what kind of
                // scalar this is, so a widening annotation is honoured while
                // a mismatched one falls back to what the elements say
                // rather than laying them out under the wrong layout.
                let resolved_elem_ty = match self.expected_elem_ty.clone() {
                    Some(expected) if elem_layouts_agree(&expected, &inferred_elem_ty) => expected,
                    _ => inferred_elem_ty,
                };
                let elem_ty = self.element_storage_type(&resolved_elem_ty);
                let elem_ty = if matches!(elem_ty, HirType::Void) {
                    HirType::I64
                } else {
                    elem_ty
                };

                // Calculate element size, walking into aggregates so an array
                // of N-byte structs gets stride N (not the catch-all 8).
                let elem_size = hir_ty_size(&elem_ty);
                let num_elements = elements.len();

                // A literal declared as a list lives on the heap, since a
                // list grows and outlives the frame that built it. A
                // fixed-size array stays on the stack.
                let growable = self.expected_growable || self.declares_list(&expr.ty);
                // A nested literal decides for itself.
                self.expected_growable = false;
                let capacity = if growable {
                    num_elements.max(4)
                } else {
                    num_elements
                };

                // Step 1: Allocate element data buffer
                let data_buf_size = num_elements * elem_size;
                let data_alloc_ty =
                    HirType::Array(std::sync::Arc::new(elem_ty.clone()), num_elements as u64);
                let data_ptr = if growable {
                    let bytes = self.i64_const((capacity * elem_size.max(1)) as i64);
                    let data = self.emit_intrinsic(
                        block_id,
                        crate::hir::Intrinsic::Malloc,
                        vec![bytes],
                        &HirType::Ptr(std::sync::Arc::new(elem_ty.clone())),
                    );
                    // The slots past the elements hold whatever the
                    // block held before, and the collector reads the
                    // buffer to its capacity. Spare slots narrower than
                    // a word are four at most and lie in the sixteen
                    // bytes the pool clears at the block's end.
                    for i in num_elements..capacity {
                        let off = self.i64_const((i * elem_size) as i64);
                        let slot = self.emit_byte_gep(block_id, data, off, elem_ty.clone());
                        self.list_clear_slot(block_id, slot, &elem_ty);
                    }
                    data
                } else {
                    let data_ptr = self.create_value(
                        HirType::Ptr(std::sync::Arc::new(elem_ty.clone())),
                        HirValueKind::Instruction,
                    );
                    self.add_instruction(
                        block_id,
                        HirInstruction::Alloca {
                            result: data_ptr,
                            ty: data_alloc_ty,
                            count: None,
                            align: elem_size.min(8) as u32,
                        },
                    );
                    data_ptr
                };

                // Pool-allocation eligibility: `elem_ty` is `Ptr(Struct(..))`
                // (every element is an `@reference` class) AND every
                // `elem_expr` is a direct `TypedExpression::Struct`
                // literal. When eligible, we allocate ONE buffer of
                // `N * sizeof(Struct)` and hand each struct literal a
                // pre-computed slot pointer instead of letting it emit
                // its own `Malloc`. Bodies land contiguously in memory;
                // the pointer-array (`data_ptr` slots) still holds
                // distinct per-body pointers so identity semantics are
                // preserved.
                // A host heap takes each object as an allocation of its own,
                // which a pool of several is not.
                let pool_eligible = matches!(elem_ty, HirType::Ptr(ref inner) if matches!(**inner, HirType::Struct(_)))
                    && !crate::host_heap::is_installed()
                    && elements
                        .iter()
                        .all(|e| matches!(e.node, TypedExpression::Struct(_)));
                let (pool_buf_ptr, pool_slot_size) = if pool_eligible {
                    if let HirType::Ptr(ref inner) = elem_ty {
                        // A slot is an object as the literal lays it out.
                        let slot_size = match &**inner {
                            HirType::Struct(st) => {
                                crate::object_header::field_layout(&self.struct_body(st).fields).1
                                    as usize
                            }
                            other => hir_ty_size(other),
                        };
                        let pool_total = elements.len() * slot_size;
                        let size_const = self.create_value(
                            HirType::I64,
                            HirValueKind::Constant(crate::hir::HirConstant::I64(pool_total as i64)),
                        );
                        let pool = self.create_value(elem_ty.clone(), HirValueKind::Instruction);
                        self.add_instruction(
                            block_id,
                            HirInstruction::Call {
                                result: Some(pool),
                                callee: crate::hir::HirCallable::Intrinsic(
                                    crate::hir::Intrinsic::Malloc,
                                ),
                                args: vec![size_const],
                                type_args: vec![],
                                const_args: vec![],
                                is_tail: false,
                            },
                        );
                        (Some(pool), slot_size)
                    } else {
                        (None, 0)
                    }
                } else {
                    (None, 0)
                };

                // Step 2: Store each element into the data buffer
                for (i, elem_expr) in elements.iter().enumerate() {
                    // For pooled `@reference` arrays: compute slot_i =
                    // pool_buf + i*slot_size and hand it to the struct
                    // literal lowering via `array_pool_placement`. The
                    // struct literal will use this pointer instead of
                    // mallocing — fields land at pool_buf+i*slot_size+
                    // field_offset, exactly contiguous.
                    if let Some(pool) = pool_buf_ptr {
                        let offset = i * pool_slot_size;
                        let offset_const = self.create_value(
                            HirType::I64,
                            HirValueKind::Constant(crate::hir::HirConstant::I64(offset as i64)),
                        );
                        let slot_ptr =
                            self.create_value(elem_ty.clone(), HirValueKind::Instruction);
                        self.add_instruction(
                            block_id,
                            HirInstruction::GetElementPtr {
                                result: slot_ptr,
                                ty: HirType::U8,
                                ptr: pool,
                                indices: vec![offset_const],
                            },
                        );
                        self.array_pool_placement = Some(slot_ptr);
                    }
                    let elem_val = self.translate_operand(&mut block_id, elem_expr)?;
                    // Clear immediately so it doesn't leak into nested
                    // struct literals inside subsequent elements.
                    self.array_pool_placement = None;

                    let offset = i * elem_size;
                    let offset_const = self.create_value(
                        HirType::I64,
                        HirValueKind::Constant(crate::hir::HirConstant::I64(offset as i64)),
                    );
                    let elem_ptr = self.create_value(
                        HirType::Ptr(std::sync::Arc::new(elem_ty.clone())),
                        HirValueKind::Instruction,
                    );
                    self.add_instruction(
                        block_id,
                        HirInstruction::GetElementPtr {
                            result: elem_ptr,
                            ty: HirType::U8, // Base type for byte offset calculation
                            ptr: data_ptr,
                            indices: vec![offset_const],
                        },
                    );

                    // The slot is as wide as `elem_ty`, which an
                    // annotation may have widened past what the literal
                    // types itself as, so the value has to reach that
                    // width before it is written.
                    let elem_val = self.coerce_scalar_to(block_id, elem_val, &elem_ty);
                    self.add_instruction(
                        block_id,
                        HirInstruction::Store {
                            value: elem_val,
                            ptr: elem_ptr,
                            align: elem_size.min(8) as u32,
                            volatile: false,
                        },
                    );
                }

                // Step 3: Build List<T> struct: { data: i64 (ptr), len: i64, capacity: i64 }
                // A heap header carries the list type's name, which is
                // what tells a release to free the elements with it.
                let list_struct_ty = if growable {
                    list_header_type()
                } else {
                    HirType::Struct(crate::hir::HirStructType {
                        name: None,
                        fields: vec![HirType::I64, HirType::I64, HirType::I64].into(),
                        packed: false,
                    })
                };
                let list_alloc = if growable {
                    let bytes = self.i64_const(24);
                    self.emit_intrinsic(
                        block_id,
                        crate::hir::Intrinsic::Malloc,
                        vec![bytes],
                        &HirType::Ptr(std::sync::Arc::new(list_struct_ty.clone())),
                    )
                } else {
                    let list_alloc = self.create_value(
                        HirType::Ptr(std::sync::Arc::new(list_struct_ty.clone())),
                        HirValueKind::Instruction,
                    );
                    self.add_instruction(
                        block_id,
                        HirInstruction::Alloca {
                            result: list_alloc,
                            ty: list_struct_ty,
                            count: None,
                            align: 8,
                        },
                    );
                    list_alloc
                };

                // Store the data pointer (field 0) directly as a pointer
                // value. Symmetric to the load side: the previous PtrToInt
                // cast funneled the address through an i64 round-trip that
                // blocks LLVM AA. Same 8 bytes of memory either way; the
                // backends see only Load/Store types, not the struct field
                // declaration.
                self.add_instruction(
                    block_id,
                    HirInstruction::Store {
                        value: data_ptr,
                        ptr: list_alloc,
                        align: 8,
                        volatile: false,
                    },
                );

                // Store len (field 1) at offset 8
                let len_const = self.create_value(
                    HirType::I64,
                    HirValueKind::Constant(crate::hir::HirConstant::I64(num_elements as i64)),
                );
                let offset_8 = self.create_value(
                    HirType::I64,
                    HirValueKind::Constant(crate::hir::HirConstant::I64(8)),
                );
                let len_field_ptr = self.create_value(
                    HirType::Ptr(std::sync::Arc::new(HirType::I64)),
                    HirValueKind::Instruction,
                );
                self.add_instruction(
                    block_id,
                    HirInstruction::GetElementPtr {
                        result: len_field_ptr,
                        ty: HirType::U8, // byte offset
                        ptr: list_alloc,
                        indices: vec![offset_8],
                    },
                );
                self.add_instruction(
                    block_id,
                    HirInstruction::Store {
                        value: len_const,
                        ptr: len_field_ptr,
                        align: 8,
                        volatile: false,
                    },
                );

                // Store capacity (field 2) at offset 16
                let cap_const = self.create_value(
                    HirType::I64,
                    HirValueKind::Constant(crate::hir::HirConstant::I64(capacity as i64)),
                );
                let offset_16 = self.create_value(
                    HirType::I64,
                    HirValueKind::Constant(crate::hir::HirConstant::I64(16)),
                );
                let cap_field_ptr = self.create_value(
                    HirType::Ptr(std::sync::Arc::new(HirType::I64)),
                    HirValueKind::Instruction,
                );
                self.add_instruction(
                    block_id,
                    HirInstruction::GetElementPtr {
                        result: cap_field_ptr,
                        ty: HirType::U8, // byte offset
                        ptr: list_alloc,
                        indices: vec![offset_16],
                    },
                );
                self.add_instruction(
                    block_id,
                    HirInstruction::Store {
                        value: cap_const,
                        ptr: cap_field_ptr,
                        align: 8,
                        volatile: false,
                    },
                );

                // Return pointer to the List struct
                self.settle(started, block_id);
                Ok(list_alloc)
            }

            TypedExpression::Tuple(elements) => {
                // The struct has the fields the tuple's own type names,
                // and each element is brought to its field's type; an
                // expression typed as something else takes its fields
                // from the elements.
                let declared: Option<Vec<Type>> = match &expr.ty {
                    Type::Tuple(fields) if fields.len() == elements.len() => Some(fields.clone()),
                    _ => None,
                };
                let field_types: Vec<Type> =
                    declared.unwrap_or_else(|| elements.iter().map(|e| e.ty.clone()).collect());
                let field_hir: Vec<HirType> =
                    field_types.iter().map(|t| self.convert_type(t)).collect();

                let tuple_ty = HirType::Struct(crate::hir::HirStructType {
                    name: None,
                    fields: field_hir.clone().into(),
                    packed: false,
                });

                // Every element is evaluated before the first insertion,
                // so an element reading a tuple this one replaces sees it
                // whole. Elements may branch (a checked read, a
                // conditional), so each is translated where the previous
                // one left off.
                let started = block_id;
                let mut cur = block_id;
                let mut elems = Vec::with_capacity(elements.len());
                for (i, elem_expr) in elements.iter().enumerate() {
                    let raw = self.translate_operand(&mut cur, elem_expr)?;
                    let raw = self.coerce_for_transfer(cur, raw, elem_expr, &field_types[i]);
                    elems.push(self.coerce_scalar_to(cur, raw, &field_hir[i]));
                }

                // The value is built from an undefined struct, the way a
                // struct literal is; the last insertion is the tuple.
                let mut value = self.create_value(tuple_ty.clone(), HirValueKind::Undef);
                for (i, elem_val) in elems.into_iter().enumerate() {
                    let insert_result =
                        self.create_value(tuple_ty.clone(), HirValueKind::Instruction);
                    self.add_instruction(
                        cur,
                        HirInstruction::InsertValue {
                            result: insert_result,
                            ty: tuple_ty.clone(),
                            aggregate: value,
                            value: elem_val,
                            indices: vec![i as u32],
                        },
                    );
                    value = insert_result;
                }
                self.settle(started, cur);

                Ok(value)
            }

            TypedExpression::Cast(cast) => {
                let started = block_id;
                let mut block_id = block_id;
                let operand_val = self.translate_operand(&mut block_id, &cast.expr)?;

                if let Type::Union(members) = &cast.target_type {
                    if let Some(index) = members.iter().position(|t| t == &cast.expr.ty) {
                        let ty = self.convert_type(&cast.target_type);
                        let result = self.create_value(ty.clone(), HirValueKind::Instruction);
                        self.add_instruction(
                            block_id,
                            HirInstruction::CreateUnion {
                                result,
                                union_ty: ty,
                                variant_index: index as u32,
                                value: operand_val,
                            },
                        );
                        self.settle(started, block_id);
                        return Ok(result);
                    }
                    if cast.expr.ty != cast.target_type {
                        return Err(crate::CompilerError::Analysis(
                            "union conversion requires a member value or an explicit match".into(),
                        ));
                    }
                    self.settle(started, block_id);
                    return Ok(operand_val);
                }

                // Route the cast through the universal coercion
                // funnel first. For Any↔T pairs the classifier picks
                // UpcastBox / DowncastUnbox and emits the right
                // `zyntax_box_X` / `zyntax_box_get_X` call. The
                // funnel's HIR-type guard suppresses double-unboxing
                // when an earlier coercion site already widened the
                // value. For Identity / Convert the funnel returns
                // the input unchanged and we fall through to the
                // standard `HirInstruction::Cast` path below.
                let typed_source = self.resolve_expr_type(&cast.expr);
                let coerced =
                    self.emit_coercion(block_id, operand_val, &typed_source, &cast.target_type);
                if coerced != operand_val {
                    self.settle(started, block_id);
                    return Ok(coerced);
                }

                // Standard numeric/pointer conversion. The parser
                // leaves Variable / Binary / etc. expression types as
                // `Type::Any` / `Type::Unknown`, which would collapse
                // to `HirType::I64` in `convert_type` and force
                // `select_cast_op` to pick `Bitcast` instead of the
                // intended FpToSi / SiToFp. Use the actual HIR type
                // of the just-translated operand HirValue — that's
                // authoritative regardless of what the typed-AST
                // node claims.
                let source_ty = self
                    .function
                    .values
                    .get(&operand_val)
                    .map(|v| v.ty.clone())
                    .unwrap_or_else(|| self.convert_type(&typed_source));
                let target_ty = self.convert_type(&cast.target_type);
                if let Some(result) =
                    self.list_header_cast(block_id, operand_val, &source_ty, &target_ty)
                {
                    self.settle(started, block_id);
                    return Ok(result);
                }
                let result = self.create_value(target_ty.clone(), HirValueKind::Instruction);
                let cast_op = self.select_cast_op(&source_ty, &target_ty);

                self.add_instruction(
                    block_id,
                    HirInstruction::Cast {
                        op: cast_op,
                        result,
                        ty: target_ty,
                        operand: operand_val,
                    },
                );

                self.settle(started, block_id);
                Ok(result)
            }

            TypedExpression::Reference(reference) => {
                // Take reference of expression - return stack slot address for address-taken variables
                use zyntax_typed_ast::typed_ast::TypedExpression as TE;

                // Check if the inner expression is a variable with a stack slot
                if let TE::Variable(var_name) = &reference.expr.node {
                    if let Some(&stack_slot) = self.stack_slots.get(var_name) {
                        log::debug!(
                            "[SSA] Reference to address-taken var {:?} -> stack slot {:?}",
                            var_name,
                            stack_slot
                        );
                        return Ok(stack_slot);
                    }
                }

                // For non-stack-allocated expressions, this is an error in the current model
                // as SSA values don't have addresses
                log::debug!("[SSA] Warning: Taking reference of non-stack-allocated expression");
                let operand_val = self.translate_expression(block_id, &reference.expr)?;
                Ok(operand_val)
            }

            TypedExpression::Dereference(expr) => {
                // Dereference pointer
                let ptr_val = self.translate_expression(block_id, expr)?;
                let result_ty = self.convert_type(&expr.ty);
                let result = self.create_value(result_ty.clone(), HirValueKind::Instruction);

                self.add_instruction(
                    block_id,
                    HirInstruction::Load {
                        result,
                        ty: result_ty,
                        ptr: ptr_val,
                        align: 8,
                        volatile: false,
                    },
                );

                Ok(result)
            }

            TypedExpression::MethodCall(method_call) => {
                // Resolve receiver type - if receiver is a variable, look up its actual type
                // This works around the issue where type inference doesn't update variable references in the AST
                let receiver_type =
                    if let TypedExpression::Variable(var_name) = &method_call.receiver.node {
                        log::trace!(
                            "[METHOD_CALL] Receiver is variable '{}'",
                            var_name.resolve_global().unwrap_or_default()
                        );
                        // Look up the variable's actual type from when it was declared
                        if let Some(var_ty) = self.var_typed_ast_types.get(var_name) {
                            log::trace!("[METHOD_CALL] Found variable type: {:?}", var_ty);
                            var_ty.clone()
                        } else {
                            log::trace!(
                                "[METHOD_CALL] Variable type not found, using receiver type: {:?}",
                                method_call.receiver.ty
                            );
                            method_call.receiver.ty.clone()
                        }
                    } else {
                        // Non-variable expression - use the type directly
                        log::trace!(
                            "[METHOD_CALL] Receiver is expression with type: {:?}",
                            method_call.receiver.ty
                        );
                        method_call.receiver.ty.clone()
                    };

                // A receiver the parser left untyped still has a type
                // the registry knows: `h.cell.get()` reads `cell`'s
                // declared type off `Holder`. Without this the method
                // is unresolvable and the whole function is dropped.
                let receiver_type = if matches!(receiver_type, Type::Unknown | Type::Any) {
                    self.resolve_expr_type(&method_call.receiver)
                } else {
                    receiver_type
                };

                // `SignalCell.init()` names a type where a value would
                // go, which is a static call: the receiver is the type
                // itself and there is no `self` argument to pass. Only
                // considered once every value-shaped reading has come
                // back unknown, so a local named like a type still wins.
                let static_receiver = if matches!(receiver_type, Type::Unknown | Type::Any) {
                    match &method_call.receiver.node {
                        TypedExpression::Variable(name) => self
                            .type_registry
                            .get_type_by_name(*name)
                            .map(|def| Type::Named {
                                id: def.id,
                                type_args: vec![],
                                const_args: vec![],
                                variance: vec![],
                                nullability: zyntax_typed_ast::NullabilityKind::NonNull,
                            }),
                        _ => None,
                    }
                } else {
                    None
                };
                let is_static = static_receiver.is_some();
                let receiver_type = static_receiver.unwrap_or(receiver_type);

                // Built-in trait interception. Receivers whose type
                // is a compiler-known first-class variant
                // (e.g. `Type::Fiber(_)`) have their methods
                // resolved at HIR, not via runtime trait dispatch.
                // The interception dispatches on the type variant,
                // not on type-name strings.
                if let Some(intercepted) = self.maybe_intercept_builtin_method_call(
                    block_id,
                    &method_call.receiver,
                    &receiver_type,
                    method_call.method,
                    &method_call.positional_args,
                    &expr.ty,
                )? {
                    return Ok(intercepted);
                }

                // Resolve method to mangled function name
                let mangled_name =
                    self.resolve_method_to_function(&receiver_type, method_call.method)?;

                // Translate receiver and arguments. A static call's
                // receiver is a type name, which has no value to pass.
                let mut arg_vals = if is_static {
                    vec![]
                } else {
                    vec![self.translate_expression(block_id, &method_call.receiver)?]
                };
                // As at a free call: a list literal is laid out as it is
                // translated, so the parameter it is going into has to be
                // known first. An instance method's parameters begin with
                // `self`, which the positional arguments do not.
                let declared_method_params = self.function_param_types.get(&mangled_name).cloned();
                let self_offset = usize::from(!is_static);
                for (i, arg) in method_call.positional_args.iter().enumerate() {
                    let saved_expected = self.expected_elem_ty.take();
                    let saved_growable = self.expected_growable;
                    if let Some(params) = &declared_method_params {
                        if let Some(param_ty) = params.get(i + self_offset) {
                            self.expected_elem_ty = self.declared_element_type(param_ty);
                            self.expected_growable = self.declares_list(param_ty);
                        }
                    }
                    let arg_val = self.translate_expression(block_id, arg);
                    self.expected_elem_ty = saved_expected;
                    self.expected_growable = saved_growable;
                    arg_vals.push(arg_val?);
                }

                // Look up the function by mangled name - first in function_symbols, then extern_link_names
                let hir_callable = if let Some(&func_id) = self.function_symbols.get(&mangled_name)
                {
                    // Direct function call to known function
                    crate::hir::HirCallable::Function(func_id)
                } else if let Some(link_name) = self.extern_link_names.get(&mangled_name) {
                    // External function with link_name (e.g., Tensor$sum -> $Tensor$sum)
                    crate::hir::HirCallable::Symbol(link_name.clone())
                } else {
                    let name_str = mangled_name.resolve_global().unwrap_or_default();
                    return Err(crate::CompilerError::Analysis(format!(
                        "Method function '{}' not found in symbol table",
                        name_str
                    )));
                };

                // Determine result type based on the mangled function name
                // For extern methods like $Tensor$sum_f32, parse the return type from the suffix
                let result_type = if matches!(expr.ty, Type::Any | Type::Unknown) {
                    let mangled_str = mangled_name.resolve_global().unwrap_or_default();

                    // What the callee is being compiled with, when it is
                    // one this program declares. Taken as stated,
                    // including when it is `Void`: the table and the
                    // callee's own signature both come from
                    // `return_infer::effective_return_type`, so the two
                    // cannot disagree. The guesses below run only for a
                    // method with no entry, an extern one, and they end
                    // in an `I64` assumption that would otherwise bind a
                    // result to a call that returns nothing, which
                    // Cranelift absorbs and LLVM refuses, taking the
                    // whole tier down for any program with a method
                    // written without a return type.
                    if let Some(declared) = self.function_return_types.get(&mangled_name).cloned() {
                        self.convert_type(&declared)
                    } else {
                        // Check common return type suffixes for Tensor methods
                        // Methods like sum_f32, mean_f32 return f32
                        // Methods like zeros, ones, arange return Tensor (opaque ptr)
                        let hir_type = if mangled_str.ends_with("_f32")
                            || mangled_str.contains("$sum")
                            || mangled_str.contains("$mean")
                            || mangled_str.contains("$max")
                            || mangled_str.contains("$min")
                            || mangled_str.contains("$std")
                            || mangled_str.contains("$var")
                        {
                            // Reduction methods that return f32
                            log::debug!(
                                "[METHOD_CALL] Inferred F32 return type for '{}'",
                                mangled_str
                            );
                            HirType::F32
                        } else if mangled_str.contains("$ndim") || mangled_str.contains("$numel") {
                            // Methods that return i64
                            log::debug!(
                                "[METHOD_CALL] Inferred I64 return type for '{}'",
                                mangled_str
                            );
                            HirType::I64
                        } else if let Type::Named { id, .. } = &receiver_type {
                            // Fall back to looking up in trait implementations for named types
                            let receiver_type_id = *id;
                            // Also get the type name for matching extern impls
                            let receiver_type_name = self
                                .type_registry
                                .get_type_by_id(receiver_type_id)
                                .map(|td| td.name);
                            let mut method_return_type = None;
                            for (_trait_id, impls) in self.type_registry.iter_implementations() {
                                for impl_def in impls {
                                    let impl_matches = match &impl_def.for_type {
                                        Type::Named {
                                            id: impl_type_id, ..
                                        } => *impl_type_id == receiver_type_id,
                                        Type::Extern { name, .. } => {
                                            // Extern type impls match by name
                                            receiver_type_name.map_or(false, |n| n == *name)
                                        }
                                        Type::Unresolved(name) => {
                                            receiver_type_name.map_or(false, |n| n == *name)
                                        }
                                        _ => false,
                                    };
                                    if impl_matches {
                                        for method in &impl_def.methods {
                                            if method.signature.name == method_call.method {
                                                method_return_type =
                                                    Some(method.signature.return_type.clone());
                                                break;
                                            }
                                        }
                                    }
                                    if method_return_type.is_some() {
                                        break;
                                    }
                                }
                                if method_return_type.is_some() {
                                    break;
                                }
                            }
                            let typed_return_type = method_return_type
                                .unwrap_or(Type::Primitive(zyntax_typed_ast::PrimitiveType::I64));
                            self.convert_type(&typed_return_type)
                        } else {
                            // For extern types, assume opaque return (returns same type as receiver)
                            log::debug!(
                                "[METHOD_CALL] Assuming opaque return type for extern method '{}'",
                                mangled_str
                            );
                            self.convert_type(&receiver_type)
                        };
                        hir_type
                    }
                } else {
                    // Use the annotated type from the expression
                    self.convert_type(&expr.ty)
                };

                let result = if result_type != HirType::Void {
                    Some(self.create_value(result_type.clone(), HirValueKind::Instruction))
                } else {
                    None
                };

                self.add_instruction(
                    block_id,
                    HirInstruction::Call {
                        result,
                        callee: hir_callable,
                        args: arg_vals.clone(),
                        type_args: vec![],
                        const_args: vec![],
                        is_tail: false,
                    },
                );

                // Track argument uses
                let result_or_void = result.unwrap_or_else(|| self.create_undef(HirType::Void));
                for arg in &arg_vals {}

                Ok(result_or_void)
            }

            TypedExpression::Match(match_expr) => {
                self.translate_match(block_id, match_expr, &expr.ty)
            }

            TypedExpression::Await(async_expr) => {
                // Composition guardrail: `await` inside a `fiber def` body
                // has no coherent runtime semantics — a stackful fiber
                // suspends by switching stacks, not by parking on a
                // future, so there is no state machine to resume when the
                // future completes. Reject with a hard error rather than
                // emitting an `Intrinsic::Await` that no lowering pass
                // handles (which crashes codegen at the neighbouring
                // instruction). Drive the fiber from an async function
                // instead. Enforced here because SSA visits every
                // reachable expression regardless of nesting.
                if self.function.signature.is_fiber {
                    return Err(crate::CompilerError::Lowering(
                        "await is not allowed inside a fiber function — a fiber suspends by \
                         switching stacks, not by parking on a future, so there is no state \
                         machine to resume. Drive the fiber from an async function instead \
                         (advance it there and await)"
                            .to_string(),
                    ));
                }

                // Emit an Intrinsic::Await call for the async state machine transformation.
                // The AsyncCompiler will later detect these await points and split the function
                // into a state machine with states before/after each await.
                //
                // Translation: `await future_expr` becomes:
                //   %future = <translate future_expr>  -- this is a *Promise<T> pointer
                //   %result = call @intrinsic::await(%future)  -- this returns T
                //
                // The async transformation phase will then convert this into proper
                // state machine code that yields and resumes.

                // The result type is what the await expression evaluates to (T, not *Promise<T>)
                let result_ty = self.convert_type(&expr.ty);

                // The future type is *Promise<T> - the async call returns a Promise pointer
                let promise_ty = HirType::Ptr(std::sync::Arc::new(HirType::Opaque(
                    InternedString::new_global("Promise"),
                )));

                // Translate the expression being awaited (the future/async call)
                // We need to ensure the Call result has Promise pointer type, not the final value type
                // First check if it's a Call expression - if so, override its result type
                if let TypedExpression::Call(call) = &async_expr.node {
                    // Translate the call with Promise result type instead of the declared return type
                    let callee = &call.callee;
                    let args = &call.positional_args;

                    // Resolve the callable. Mirrors the resolution order
                    // used by the main `TypedExpression::Call` handler
                    // earlier in this file — function_symbols first,
                    // then extern_link_names (the alias mechanism the
                    // builtins map flows through). Without the
                    // extern_link_names step, calls like
                    // `await sleep(100)` where `sleep` is aliased to
                    // `__zyntax_async_set_timeout` via
                    // `config.builtins` fall through to `Indirect`
                    // (translating the bare `sleep` identifier as a
                    // value lookup), and the krio_adapter Phase I.2
                    // cooperative-await detection — which keys off
                    // `HirCallable::Symbol("__zyntax_async_*")` — never
                    // fires.
                    let (hir_callable, _) =
                        if let TypedExpression::Variable(func_name) = &callee.node {
                            let _name_str = func_name.resolve_global().unwrap_or_else(|| {
                                let arena = self.arena.lock().unwrap();
                                arena
                                    .resolve_string(*func_name)
                                    .map(|s| s.to_string())
                                    .unwrap_or_default()
                            });

                            if let Some(&func_id) = self.function_symbols.get(func_name) {
                                (crate::hir::HirCallable::Function(func_id), None)
                            } else if let Some(link_name) = self.extern_link_names.get(func_name) {
                                (crate::hir::HirCallable::Symbol(link_name.clone()), None)
                            } else {
                                let callee_val = self.translate_expression(block_id, callee)?;
                                (
                                    crate::hir::HirCallable::Indirect(callee_val),
                                    Some(callee_val),
                                )
                            }
                        } else {
                            let callee_val = self.translate_expression(block_id, callee)?;
                            (
                                crate::hir::HirCallable::Indirect(callee_val),
                                Some(callee_val),
                            )
                        };

                    // Translate arguments
                    let mut arg_vals = Vec::new();
                    for arg in args {
                        let arg_val = self.translate_expression(block_id, arg)?;
                        arg_vals.push(arg_val);
                    }

                    // Create the Call result with Promise pointer type (not the function's return type)
                    let future_val =
                        self.create_value(promise_ty.clone(), HirValueKind::Instruction);

                    let call_inst = HirInstruction::Call {
                        result: Some(future_val),
                        callee: hir_callable,
                        args: arg_vals,
                        type_args: vec![],
                        const_args: vec![],
                        is_tail: false,
                    };

                    self.add_instruction(block_id, call_inst);
                    log::trace!(
                        "[DEBUG] SSA: Created async Call with Promise result type, future_val={:?}",
                        future_val
                    );

                    // Create result value for the await (with actual T type)
                    let result = self.create_value(result_ty.clone(), HirValueKind::Instruction);

                    // Emit the intrinsic await call
                    let await_inst = HirInstruction::Call {
                        callee: crate::hir::HirCallable::Intrinsic(crate::hir::Intrinsic::Await),
                        args: vec![future_val],
                        result: Some(result),
                        type_args: vec![],
                        const_args: vec![],
                        is_tail: false,
                    };

                    self.add_instruction(block_id, await_inst);
                    Ok(result)
                } else {
                    // For non-call await expressions (e.g., await some_promise_variable)
                    let future_val = self.translate_expression(block_id, async_expr)?;
                    log::trace!("[SSA] Await non-call: future_val = {:?}", future_val);

                    // Create result value for the await
                    let result = self.create_value(result_ty.clone(), HirValueKind::Instruction);

                    // Emit the intrinsic await call
                    let await_inst = HirInstruction::Call {
                        callee: crate::hir::HirCallable::Intrinsic(crate::hir::Intrinsic::Await),
                        args: vec![future_val],
                        result: Some(result),
                        type_args: vec![],
                        const_args: vec![],
                        is_tail: false,
                    };

                    if let Some(block) = self.function.blocks.get_mut(&block_id) {
                        block.add_instruction(await_inst);
                    }

                    Ok(result)
                }
            }

            TypedExpression::Try(try_expr) => {
                // Gap 8 Phase 2: Rust-style ? operator for Result<T, E>
                //
                // Desugars: let value = operation()?;
                // Into:     let tmp = operation();
                //           let value = match tmp {
                //               Ok(v) => v,
                //               Err(e) => return Err(e),
                //           };
                //
                // This is different from exception-based try-catch.
                //
                // LIMITATION: The ? operator creates multiple basic blocks (ok_block, err_block, continue_block).
                // This works correctly, but subsequent instructions should ideally go into continue_block.
                // For now, the CFG is correct but the block continuation might need refinement for complex expressions.
                // This is fine for common cases like: let x = foo()?;
                self.translate_try_operator(block_id, try_expr, &expr.ty)
            }

            TypedExpression::Range(range) => {
                // Range expressions create range objects
                // This would need runtime support
                // For now, create a struct with start/end
                let start_val = if let Some(start) = &range.start {
                    self.translate_expression(block_id, start)?
                } else {
                    self.create_undef(HirType::I64)
                };
                let end_val = if let Some(end) = &range.end {
                    self.translate_expression(block_id, end)?
                } else {
                    self.create_undef(HirType::I64)
                };

                // Create a simple struct with two fields
                let range_ty = HirType::Struct(crate::hir::HirStructType {
                    name: None,
                    fields: vec![HirType::I64, HirType::I64].into(),
                    packed: false,
                });

                let alloc_result = self.create_value(range_ty.clone(), HirValueKind::Instruction);
                self.add_instruction(
                    block_id,
                    HirInstruction::Alloca {
                        result: alloc_result,
                        ty: range_ty.clone(),
                        count: None,
                        align: 8,
                    },
                );

                let insert1 = self.create_value(range_ty.clone(), HirValueKind::Instruction);
                self.add_instruction(
                    block_id,
                    HirInstruction::InsertValue {
                        result: insert1,
                        ty: range_ty.clone(),
                        aggregate: alloc_result,
                        value: start_val,
                        indices: vec![0],
                    },
                );

                let insert2 = self.create_value(range_ty.clone(), HirValueKind::Instruction);
                self.add_instruction(
                    block_id,
                    HirInstruction::InsertValue {
                        result: insert2,
                        ty: range_ty,
                        aggregate: insert1,
                        value: end_val,
                        indices: vec![1],
                    },
                );

                Ok(insert2)
            }

            TypedExpression::Lambda(lambda) => self.translate_closure(block_id, lambda, &expr.ty),

            TypedExpression::Block(block) => {
                // Block expression: evaluate all statements, return value of last expression.
                // Used by f-string desugaring (closure approach): the block contains
                // print() calls for each f-string part and ends with an empty string.
                //
                // Closure / lambda bodies pass through here too (the parser wraps the
                // body's statement list in `TypedExpression::Block`). Any control-flow
                // STATEMENT inside the body — `if`, `Block`, etc. — must be routed to
                // `process_statement` so its on-demand block-creation path runs;
                // dropping it on the `_ => {}` floor (as this arm did before) silently
                // skipped both branches of every if-statement inside a closure.
                let mut last_val = self.create_undef(HirType::Void);
                let mut current = block_id;
                for stmt in &block.statements {
                    match &stmt.node {
                        zyntax_typed_ast::typed_ast::TypedStatement::Expression(e) => {
                            last_val = self.translate_expression(current, e)?;
                        }
                        zyntax_typed_ast::typed_ast::TypedStatement::Let(let_stmt) => {
                            if let Some(init) = &let_stmt.initializer {
                                let val = self.translate_expression(current, init)?;
                                self.write_variable(let_stmt.name, current, val);
                                self.var_types
                                    .insert(let_stmt.name, self.convert_type(&let_stmt.ty));
                            }
                        }
                        zyntax_typed_ast::typed_ast::TypedStatement::Return(ret_expr) => {
                            if let Some(ret) = ret_expr {
                                let val = self.translate_expression(current, ret)?;
                                last_val = val;
                            }
                        }
                        _ => {
                            // Control flow is split into blocks here; the
                            // returned block is where the next statement
                            // lands.
                            current =
                                self.lower_nested_statements(current, std::slice::from_ref(stmt))?;
                            last_val = self.create_undef(HirType::Void);
                        }
                    }
                    // If a control-flow EXPRESSION (`TypedExpression::If`,
                    // match, …) branched and set up a merge/continuation
                    // block, every subsequent statement in this body must
                    // land there — not in the original `current`. Without
                    // this consumption the brif / merge phi is left
                    // unpopulated and Cranelift's verifier rejects with a
                    // "mismatched argument count" error.
                    if let Some(cont) = self.continuation_block.take() {
                        current = cont;
                    }
                }
                // A control-flow statement in this body carves its own
                // blocks and hands back a continuation, so `current` may no
                // longer be `block_id` — the block this expression started
                // in now ends in a CondBranch/Branch, and the trailing value
                // lives in `current`.
                //
                // Report that through `continuation_block`, the same channel
                // control-flow *expressions* use. Callers that attach a
                // terminator after evaluating an expression (the `Return`
                // arms, for instance) consult it and terminate the block
                // where evaluation actually ended, leaving the branch
                // terminators this body installed intact.
                if current != block_id {
                    self.continuation_block = Some(current);
                }
                Ok(last_val)
            }

            _ => {
                // Fallback for any remaining unhandled expressions
                Ok(self.create_undef(self.convert_type(&expr.ty)))
            }
        }
    }

    /// Translate a sub-expression and move `block` to where its
    /// evaluation ended. An expression that creates control flow (a
    /// conditional, a short-circuit, a match) finishes in a merge block
    /// rather than the one it started in, and whatever its parent emits
    /// next belongs there. A report already pending belongs to an enclosing
    /// expression, so the operand reads only the one its own evaluation
    /// makes and leaves the other in place.
    fn translate_operand(
        &mut self,
        block: &mut HirId,
        expr: &zyntax_typed_ast::TypedNode<zyntax_typed_ast::typed_ast::TypedExpression>,
    ) -> CompilerResult<HirId> {
        let pending = self.continuation_block.take();
        let value = self.translate_expression(*block, expr);
        let own = self.continuation_block.take();
        self.continuation_block = pending;
        if let Some(cont) = own {
            *block = cont;
        }
        value
    }

    /// Tell the parent where evaluation ended, when it moved. The
    /// counterpart of `translate_operand`, for the expression that used
    /// it.
    fn settle(&mut self, started: HirId, ended: HirId) {
        if ended != started {
            self.continuation_block = Some(ended);
        }
    }

    /// Write a variable in SSA form
    fn write_variable(&mut self, var: InternedString, block: HirId, value: HirId) {
        log::debug!("[SSA] write_variable({:?}, {:?}, {:?})", var, block, value);
        if self.ssa_trace {
            eprintln!(
                "[ssa] write {} at {:?} = {:?}",
                var.resolve_global().unwrap_or_default(),
                block,
                value
            );
            if std::env::var("ZYNTAX_SSA_TRACE").as_deref() == Ok("2") {
                eprintln!("{}", std::backtrace::Backtrace::force_capture());
            }
        }
        self.definitions.get_mut(&block).unwrap().insert(var, value);

        // Track variable writes for loop phi placement
        self.variable_writes
            .entry(block)
            .or_insert_with(IdHashSet::default)
            .insert(var);
    }

    /// Read a variable in SSA form
    /// Try to read a variable without creating phis - returns None if not found
    fn try_read_variable(&self, var: InternedString, block: HirId) -> Option<HirId> {
        self.definitions
            .get(&block)
            .and_then(|defs| defs.get(&var))
            .copied()
    }

    fn read_variable(&mut self, var: InternedString, block: HirId) -> HirId {
        let value = self.read_variable_unresolved(var, block);
        self.resolve_subst(value)
    }

    fn read_variable_unresolved(&mut self, var: InternedString, block: HirId) -> HirId {
        if self.ssa_trace {
            let preds = self
                .function
                .blocks
                .get(&block)
                .map(|b| b.predecessors.len())
                .unwrap_or(0);
            eprintln!(
                "[ssa] read {} at {:?} (preds={}, in_defs={}, sealed={}, idf_done={})",
                var.resolve_global().unwrap_or_default(),
                block,
                preds,
                self.definitions
                    .get(&block)
                    .is_some_and(|d| d.contains_key(&var)),
                self.sealed_blocks.contains(&block),
                self.idf_placement_done
            );
        }
        if let Some(&value) = self.definitions.get(&block).and_then(|defs| defs.get(&var)) {
            if self.ssa_trace {
                eprintln!("[ssa]   -> {value:?} (defs)");
            }
            return value;
        }

        log::debug!(
            "[SSA] read_variable({:?}, {:?}) - not in definitions, recursing",
            var,
            block
        );
        // Not defined in this block - need phi or recursive lookup
        self.read_variable_recursive(var, block)
    }

    /// Read a variable not defined in `block`, inserting phis as needed
    /// (before IDF); after IDF placement only existing phis are used.
    ///
    /// Walk a chain of sealed single-predecessor blocks instead of recursing.
    /// Inherited reads are not cached because that makes the definition maps
    /// dense in large functions.
    fn read_variable_recursive(&mut self, var: InternedString, block: HirId) -> HirId {
        let mut at = block;
        loop {
            if at != block
                && let Some(&v) = self.definitions.get(&at).and_then(|d| d.get(&var))
            {
                return v;
            }
            // Once the edges are exact the stored list is the answer, read
            // in place.
            let sole = if self.edges_exact {
                match self
                    .function
                    .blocks
                    .get(&at)
                    .map(|b| b.predecessors.as_slice())
                {
                    Some([pred]) => Some(*pred),
                    _ => None,
                }
            } else {
                match self.current_preds_of(at).as_slice() {
                    [pred] => Some(*pred),
                    _ => None,
                }
            };
            if let Some(pred) = sole
                && pred != at
                && self.sealed_blocks.contains(&at)
            {
                at = pred;
                continue;
            }
            break;
        }
        self.read_variable_at(var, at)
    }

    fn read_variable_at(&mut self, var: InternedString, block: HirId) -> HirId {
        let predecessors = self.current_preds_of(block);
        let is_sealed = self.sealed_blocks.contains(&block);
        if self.ssa_trace {
            eprintln!(
                "[ssa]   recursive {} at {:?}: live_preds={:?} sealed={}",
                var.resolve_global().unwrap_or_default(),
                block,
                predecessors,
                is_sealed
            );
        }
        log::trace!(
            "[SSA] read_variable_recursive({:?}, {:?}): sealed={}, predecessors={:?}",
            var,
            block,
            is_sealed,
            predecessors
        );

        if !is_sealed {
            // Block not sealed - create incomplete phi (ONLY if IDF not done yet)
            let phi_key = (block, var);

            if let Some(&phi_val) = self.incomplete_phis.get(&phi_key) {
                return phi_val;
            }

            // After IDF placement, don't create new phis
            // Instead, try to read from predecessors to find the value
            if self.idf_placement_done {
                // A block the IDF pass never saw: desugaring creates
                // blocks after phi placement ran, and its edges may still
                // be being wired (a loop body read while its header's
                // branch is being built). Nothing final is known about the
                // variable here, so an incomplete phi holds the place and
                // is filled once every edge exists; a phi that then turns
                // out to merge one value is collapsed with the rest.
                let ty = self.var_types.get(&var).cloned().unwrap_or(HirType::I64);
                let phi_val = self.create_value(ty.clone(), HirValueKind::Instruction);
                self.incomplete_phis.insert(phi_key, phi_val);
                self.function
                    .blocks
                    .get_mut(&block)
                    .unwrap()
                    .phis
                    .push(HirPhi {
                        result: phi_val,
                        ty,
                        incoming: vec![],
                    });
                self.write_variable(var, block, phi_val);
                return phi_val;
            }

            let ty = self.var_types.get(&var).cloned().unwrap_or(HirType::I64); // Default type
            let phi_val = self.create_value(ty.clone(), HirValueKind::Instruction);

            self.incomplete_phis.insert(phi_key, phi_val);
            self.function
                .blocks
                .get_mut(&block)
                .unwrap()
                .phis
                .push(HirPhi {
                    result: phi_val,
                    ty,
                    incoming: vec![],
                });

            phi_val
        } else if predecessors.len() == 1 {
            // Single predecessor - no phi needed
            self.read_variable(var, predecessors[0])
        } else {
            // Multiple predecessors - may need phi
            // After IDF, phis should already exist, so don't create new ones
            if self.idf_placement_done {
                // Check if a phi already exists for this variable in this block
                let phi_key = (block, var);
                if let Some(&phi_val) = self.incomplete_phis.get(&phi_key) {
                    return phi_val;
                }
                // Check if phi is in definitions (already filled)
                if let Some(defs) = self.definitions.get(&block) {
                    if let Some(&val) = defs.get(&var) {
                        return val;
                    }
                }
                // No phi found - variable doesn't need a phi (like read-only parameters)
                // IMPORTANT: To avoid infinite recursion with loops, we need to create a
                // temporary placeholder phi before recursing to predecessors.
                let ty = self.var_types.get(&var).cloned().unwrap_or(HirType::I64);
                let phi_val = self.create_value(ty.clone(), HirValueKind::Instruction);

                // Temporarily write to break cycles
                self.write_variable(var, block, phi_val);

                // Read every predecessor. A phi needs an incoming for
                // each edge — an undef predecessor contributes an
                // explicit undef, not a missing argument.
                let mut found_values = Vec::new();
                for pred in &predecessors {
                    let val = self.read_variable(var, *pred);
                    found_values.push((val, *pred));
                }

                // Undefined incomings count, as above: a value from one
                // predecessor beside an undef from another is defined on
                // one path only and keeps its phi.
                let unique_vals: IdHashSet<HirId> = found_values
                    .iter()
                    .map(|(v, _)| *v)
                    .filter(|&v| v != phi_val)
                    .collect();
                let all_undef = unique_vals.iter().all(|v| self.is_undef(*v));

                if unique_vals.is_empty() || all_undef {
                    // All predecessors returned undef or just this phi.
                    let undef = self.create_undef(ty);
                    self.write_variable(var, block, undef);
                    self.substitute_value(phi_val, undef);
                    return undef;
                } else if unique_vals.len() == 1 {
                    // All predecessors have same value - no phi needed.
                    // Sweep `phi_val` from any operand that observed
                    // it during the recursive predecessor probe
                    // before we resolved to `single_val`.
                    let single_val = *unique_vals.iter().next().unwrap();
                    self.write_variable(var, block, single_val);
                    self.substitute_value(phi_val, single_val);
                    return single_val;
                } else {
                    // Need a real phi node. A self-incoming is
                    // loop-invariance on a back edge; on a forward edge
                    // it means no definition reaches, and the value is
                    // undef.
                    let incoming = found_values
                        .into_iter()
                        .map(|(val, pred)| {
                            if val == phi_val && !self.edge_is_back(block, pred) {
                                (self.create_undef(ty.clone()), pred)
                            } else {
                                (val, pred)
                            }
                        })
                        .collect();
                    self.function
                        .blocks
                        .get_mut(&block)
                        .unwrap()
                        .phis
                        .push(HirPhi {
                            result: phi_val,
                            ty,
                            incoming,
                        });
                    return phi_val;
                }
            }

            let ty = self.var_types.get(&var).cloned().unwrap_or(HirType::I64);
            let phi_val = self.create_value(ty.clone(), HirValueKind::Instruction);

            // Temporarily write to avoid infinite recursion
            self.write_variable(var, block, phi_val);

            // Collect values from predecessors
            let mut incoming = Vec::new();

            log::debug!(
                "[SSA] Filling phi for var {:?} in block {:?} with {} predecessors",
                var,
                block,
                predecessors.len()
            );
            for pred in predecessors {
                let pred_val = self.read_variable(var, pred);
                log::debug!("[SSA]   Phi incoming: ({:?}, {:?})", pred_val, pred);
                incoming.push((pred_val, pred));
            }
            log::debug!("[SSA] Phi filled with {} incoming values", incoming.len());

            // Check if phi is trivial
            let non_phi_vals: HashSet<_> = incoming
                .iter()
                .map(|(val, _)| val)
                .filter(|&&v| v != phi_val)
                .collect();

            if non_phi_vals.len() == 1 {
                // Trivial phi - replace with the single value, then
                // sweep `phi_val` from any operand that observed it
                // during the recursive predecessor probe.
                let single_val = **non_phi_vals.iter().next().unwrap();
                self.write_variable(var, block, single_val);
                self.substitute_value(phi_val, single_val);
                single_val
            } else if non_phi_vals.is_empty() {
                // All inputs are this phi - undefined.
                let undef = self.create_undef(ty);
                self.substitute_value(phi_val, undef);
                undef
            } else {
                // Non-trivial phi. The `ty` slot was filled from
                // `var_types[var]` above, which falls back to `I64`
                // when the variable hasn't been registered yet —
                // typically when the let-binding lives INSIDE the
                // loop body but IDF placed a phi at the loop header
                // before that let was lowered. Re-derive the phi
                // result type from the actual incoming values so
                // Cranelift's IR verifier doesn't reject the
                // function with "arg N has type f64, expected i64"
                // (silently dropping it from the JIT'd module via
                // the per-function skip path).
                let derived_ty = incoming
                    .iter()
                    .find_map(|(val, _)| {
                        self.function.values.get(val).and_then(|v| {
                            if matches!(v.kind, HirValueKind::Undef) {
                                None
                            } else {
                                Some(v.ty.clone())
                            }
                        })
                    })
                    .unwrap_or(ty);
                let phi_ty = derived_ty;
                // Update the phi_val's recorded type too so any
                // downstream lookup against `function.values` sees
                // the corrected type.
                if let Some(v) = self.function.values.get_mut(&phi_val) {
                    v.ty = phi_ty.clone();
                }
                self.function
                    .blocks
                    .get_mut(&block)
                    .unwrap()
                    .phis
                    .push(HirPhi {
                        result: phi_val,
                        ty: phi_ty,
                        incoming,
                    });
                phi_val
            }
        }
    }

    /// Record a variable's concrete HIR type once its initializer has
    /// been lowered. IDF placement runs before lowering and may already
    /// have created loop phis with the I64 fallback for an unresolved
    /// binding. Repair those phis now, before an expression consuming
    /// one chooses representation-sensitive operations such as boxing.
    fn record_variable_type(&mut self, var: InternedString, ty: HirType) {
        self.var_types.insert(var, ty.clone());
        if matches!(ty, HirType::I64) {
            return;
        }

        let phis: Vec<(HirId, HirId)> = self
            .incomplete_phis
            .iter()
            .filter_map(|(&(block, name), &result)| (name == var).then_some((block, result)))
            .collect();
        for (block, result) in phis {
            let fallback = self
                .function
                .values
                .get(&result)
                .is_some_and(|value| matches!(value.ty, HirType::I64));
            if !fallback {
                continue;
            }
            if let Some(value) = self.function.values.get_mut(&result) {
                value.ty = ty.clone();
            }
            if let Some(phi) = self
                .function
                .blocks
                .get_mut(&block)
                .and_then(|block| block.phis.iter_mut().find(|phi| phi.result == result))
            {
                phi.ty = ty.clone();
            }
        }
    }

    /// Substitute every reference to `from` with `to` across all
    /// instructions, terminators, and phi incomings in the function.
    /// Used by `read_variable_recursive` after a placeholder HirId
    /// resolves to its real value — without this sweep the
    /// placeholder remains dangling in any operand that observed it
    /// before resolution finished (typically the loop header → body
    /// → header back-edge case).
    fn substitute_value(&mut self, from: HirId, to: HirId) {
        let to = self.resolve_subst(to);
        if from == to {
            return;
        }
        self.pending_subst.insert(from, to);
    }

    /// What `value` stands for once the pending substitutions apply.
    fn resolve_subst(&self, mut value: HirId) -> HirId {
        let mut steps = 0;
        while let Some(&next) = self.pending_subst.get(&value) {
            value = next;
            steps += 1;
            if steps > self.pending_subst.len() {
                break;
            }
        }
        value
    }

    /// Rewrite every use of a replaced value to what it stands for:
    /// the instructions, terminators and phi incomings, the per-block
    /// definitions a later read would return, and the recorded uses,
    /// which follow the value so the def-use chains read off them
    /// name definitions that exist.
    fn apply_substitutions(&mut self) {
        if self.pending_subst.is_empty() {
            return;
        }
        let mut map: IdMap<HirId, HirId> = IdMap::default();
        for from in self.pending_subst.keys().copied().collect::<Vec<_>>() {
            let to = self.resolve_subst(from);
            if to != from {
                map.insert(from, to);
            }
        }
        self.pending_subst.clear();
        for block in self.function.blocks.values_mut() {
            for inst in &mut block.instructions {
                inst.replace_uses(&map);
            }
            block.terminator.replace_uses(&map);
            for phi in &mut block.phis {
                for (incoming, _) in &mut phi.incoming {
                    if let Some(&to) = map.get(incoming) {
                        *incoming = to;
                    }
                }
            }
        }
        for block_defs in self.definitions.values_mut() {
            for (_var, val) in block_defs.iter_mut() {
                if let Some(&to) = map.get(val) {
                    *val = to;
                }
            }
        }
    }

    /// Seal a block (all predecessors known)
    fn seal_block(&mut self, block: HirId) {
        self.sealed_blocks.insert(block);

        // CRITICAL: When using IDF-based SSA, don't fill phis during sealing!
        // IDF places all phis upfront, and we fill them AFTER all blocks are processed.
        // Filling during sealing causes phis to be filled before their predecessor
        // blocks are processed, leading to undef values.
        if self.idf_placement_done {
            // Skip phi filling - will be done in batch after all blocks processed
            return;
        }

        // Process incomplete phis for this block (demand-driven SSA only)
        let incomplete: Vec<_> = self
            .incomplete_phis
            .iter()
            .filter(|((b, _), _)| *b == block)
            .map(|((b, v), _)| (*b, *v))
            .collect();

        for (_, var) in incomplete {
            self.fill_incomplete_phi(block, var);
        }
    }

    /// Fill an incomplete phi using pure IDF approach
    /// Uses read_variable() which may traverse phis, but won't create new ones after IDF
    fn fill_incomplete_phi(&mut self, block: HirId, var: InternedString) {
        let phi_key = (block, var);
        if let Some(phi_val) = self.incomplete_phis.remove(&phi_key) {
            // What the terminators say too: a block a nested statement
            // list wires is not in every stored list.
            let preds = self.current_preds_of(block);
            let mut incoming = Vec::new();

            log::debug!(
                "[SSA] fill_incomplete_phi: var={:?}, block={:?}, phi_val={:?}, predecessors={}",
                var,
                block,
                phi_val,
                preds.len()
            );
            for pred in preds {
                // Use read_variable to get the value - this will traverse phis if needed
                let pred_val = self.read_variable(var, pred);
                log::debug!("[SSA]   from pred {:?} → value {:?}", pred, pred_val);
                // A read that resolves to this phi through a forward
                // edge found no definition on that path.
                let pred_val = if pred_val == phi_val && !self.edge_is_back(block, pred) {
                    let ty = self
                        .function
                        .values
                        .get(&phi_val)
                        .map(|v| v.ty.clone())
                        .unwrap_or(crate::hir::HirType::I64);
                    self.create_undef(ty)
                } else {
                    pred_val
                };
                incoming.push((pred_val, pred));
            }

            log::debug!("[SSA] Phi complete with {} incoming values", incoming.len());

            // Update the phi
            if let Some(phi) = self
                .function
                .blocks
                .get_mut(&block)
                .and_then(|b| b.phis.iter_mut().find(|p| p.result == phi_val))
            {
                phi.incoming = incoming;
            }
        }
    }

    /// Current predecessors of `block`: the stored list unioned with
    /// what terminators say.
    ///
    /// Each source alone lies in a different direction. The stored
    /// lists are seeded from the typed CFG — the whole truth for
    /// CFG-level merges whose arms have not been translated yet — but
    /// desugaring wires new blocks without maintaining them. The
    /// terminators cover the desugared wiring, but say nothing about a
    /// CFG edge whose block the scheduler simply has not reached. A
    /// read that misses an edge from either side resolves a reachable
    /// path as undef and collapses a merge that needs a phi.
    ///
    /// A stored predecessor whose terminator is already written and goes
    /// elsewhere is stale: desugaring rewired it through a block of its
    /// own, which the terminators name. Keeping it would give a phi an
    /// incoming for an edge that does not exist.
    fn current_preds_of(&mut self, block: HirId) -> smallvec::SmallVec<[HirId; 4]> {
        let mut preds: smallvec::SmallVec<[HirId; 4]> = self
            .function
            .blocks
            .get(&block)
            .map(|b| smallvec::SmallVec::from_slice(&b.predecessors))
            .unwrap_or_default();
        if self.edges_exact {
            return preds;
        }
        preds.retain(|p| {
            self.function.blocks.get(p).is_none_or(|b| {
                matches!(b.terminator, crate::hir::HirTerminator::Unreachable)
                    || b.terminator.targets().contains(&block)
            })
        });
        // The blocks whose terminator branches here, in the function's
        // block order.
        self.refresh_term_index();
        let mut hits: smallvec::SmallVec<[HirId; 4]> = self
            .term_index
            .as_ref()
            .and_then(|index| index.by_target.get(&block))
            .map(|sources| {
                sources
                    .iter()
                    .copied()
                    .filter(|s| self.function.blocks.contains_key(s))
                    .collect()
            })
            .unwrap_or_default();
        hits.sort_by_key(|id| self.function.blocks.get_index_of(id));
        for id in hits {
            if !preds.contains(&id) {
                preds.push(id);
            }
        }
        // The scan reads every block, so large bodies skip it: checked on
        // each query, it makes a debug build quadratic in the body.
        #[cfg(debug_assertions)]
        if self.function.blocks.len() <= SCANNED_PREDS_MAX_BLOCKS {
            assert_eq!(
                preds,
                self.scanned_preds_of(block),
                "a terminator written without `term_dirty` hides an edge into {block:?}"
            );
        }
        preds
    }

    /// Bring `term_index` up to date: built from every block the first
    /// time, then from the blocks whose terminators were written since.
    fn refresh_term_index(&mut self) {
        match &mut self.term_index {
            None => {
                let mut index = TermIndex::default();
                for (id, b) in &self.function.blocks {
                    index.update(*id, Some(&b.terminator));
                }
                self.term_index = Some(index);
                self.term_dirty.clear();
            }
            Some(index) => {
                for id in self.term_dirty.drain(..) {
                    index.update(id, self.function.blocks.get(&id).map(|b| &b.terminator));
                }
            }
        }
    }

    /// `current_preds_of` by reading every terminator, which the index
    /// must agree with.
    #[cfg(debug_assertions)]
    fn scanned_preds_of(&self, block: HirId) -> smallvec::SmallVec<[HirId; 4]> {
        let mut preds: smallvec::SmallVec<[HirId; 4]> = self
            .function
            .blocks
            .get(&block)
            .map(|b| smallvec::SmallVec::from_slice(&b.predecessors))
            .unwrap_or_default();
        preds.retain(|p| {
            self.function.blocks.get(p).is_none_or(|b| {
                matches!(b.terminator, crate::hir::HirTerminator::Unreachable)
                    || b.terminator.targets().contains(&block)
            })
        });
        for (id, b) in &self.function.blocks {
            if TermIndex::targets(&b.terminator).contains(&block) && !preds.contains(id) {
                preds.push(*id);
            }
        }
        preds
    }

    /// Whether the CFG edge `pred -> block` is a back edge: `block`
    /// dominates `pred`. A phi incoming that names the phi itself is
    /// meaningful only on such an edge (the value is loop-invariant);
    /// on any other edge it means no definition reaches, and the
    /// incoming is undef. Reachability is not enough here — inside an
    /// enclosing loop every block reaches every other.
    fn edge_is_back(&mut self, block: HirId, pred: HirId) -> bool {
        if !self.edges_exact {
            return self.function.blocks.contains_key(&pred)
                && crate::osr::Dominators::compute(&self.function).dominates(block, pred);
        }
        let dominators = self
            .dominators
            .get_or_insert_with(|| crate::osr::Dominators::compute(&self.function));
        dominators.dominates(block, pred)
    }

    /// Recompute every block's predecessor and successor lists from its
    /// terminator. Desugaring — match arms, pattern chains, operators —
    /// creates blocks and wires terminators without maintaining the
    /// edge lists, and phi filling walks predecessors: a block whose
    /// list is missing an edge reads as unreachable and resolves
    /// variables to undef, silently collapsing phis its merges need.
    /// The terminators are the truth; derive the lists from them.
    fn recompute_cfg_edges(&mut self) {
        use std::collections::HashMap as Map;
        let mut preds: Map<HirId, Vec<HirId>> = Map::new();
        let mut succs: Map<HirId, Vec<HirId>> = Map::new();
        for (id, block) in &self.function.blocks {
            let targets: Vec<HirId> = match &block.terminator {
                crate::hir::HirTerminator::Branch { target } => vec![*target],
                crate::hir::HirTerminator::CondBranch {
                    true_target,
                    false_target,
                    ..
                } => vec![*true_target, *false_target],
                crate::hir::HirTerminator::Switch { cases, default, .. } => {
                    let mut t: Vec<HirId> = cases.iter().map(|(_, b)| *b).collect();
                    t.push(*default);
                    t
                }
                _ => vec![],
            };
            for target in &targets {
                let entry = preds.entry(*target).or_default();
                if !entry.contains(id) {
                    entry.push(*id);
                }
            }
            succs.insert(*id, targets);
        }
        for (id, block) in self.function.blocks.iter_mut() {
            block.predecessors = preds.remove(id).unwrap_or_default();
            block.successors = succs.remove(id).unwrap_or_default();
        }
        self.edges_exact = true;
        self.dominators = None;
    }

    /// Drop every block no path from the entry reaches. The typed CFG
    /// leaves such blocks behind (the fall-through after a `break` or a
    /// `return`), and each still branches to a merge: a variable read
    /// there is undefined, and a merge that counts it as a predecessor
    /// gets a phi of a real value and an undef where the value alone
    /// would do, a block parameter carried around every loop for
    /// nothing. Runs once the terminators are final, before the phis
    /// are filled from the predecessor lists.
    fn remove_unreachable_blocks(&mut self) {
        let mut reachable: IdHashSet<HirId> = IdHashSet::default();
        let mut stack = vec![self.function.entry_block];
        while let Some(id) = stack.pop() {
            if !reachable.insert(id) {
                continue;
            }
            if let Some(block) = self.function.blocks.get(&id) {
                stack.extend(block.terminator.targets());
                // A handler installation names the blocks it runs.
                for inst in &block.instructions {
                    if let HirInstruction::HandleEffect {
                        body_block,
                        continuation_block,
                        ..
                    } = inst
                    {
                        stack.push(*body_block);
                        stack.push(*continuation_block);
                    }
                }
            }
        }
        if reachable.len() == self.function.blocks.len() {
            return;
        }
        self.function.blocks.retain(|id, _| reachable.contains(id));
        for block in self.function.blocks.values_mut() {
            block.predecessors.retain(|p| reachable.contains(p));
            block.successors.retain(|s| reachable.contains(s));
            for phi in &mut block.phis {
                phi.incoming.retain(|(_, pred)| reachable.contains(pred));
            }
        }
        self.incomplete_phis
            .retain(|(block, _), _| reachable.contains(block));
        self.definitions
            .retain(|block, _| reachable.contains(block));
        self.sealed_blocks.retain(|block| reachable.contains(block));
        self.dominators = None;
    }

    /// Replace every phi that can only be one value with that value: a
    /// phi whose incomings, its own result aside, all name one value.
    /// Filling leaves such phis behind, where a read went through a
    /// block whose edges were not all wired yet, and a phi chain that
    /// merges nothing reads as a definition to everything downstream:
    /// ownership passes take it for a value of its own to release.
    fn collapse_trivial_phis(&mut self) {
        loop {
            let mut trivial: Vec<(HirId, HirId, HirType)> = Vec::new();
            for block in self.function.blocks.values() {
                for phi in &block.phis {
                    let mut others = phi
                        .incoming
                        .iter()
                        .map(|(v, _)| *v)
                        .filter(|v| *v != phi.result);
                    let Some(first) = others.next() else {
                        continue;
                    };
                    if others.all(|v| v == first) {
                        trivial.push((phi.result, first, phi.ty.clone()));
                    }
                }
            }
            if trivial.is_empty() {
                return;
            }
            // A phi collapsed to another phi collapsed in the same round
            // resolves to what that one resolves to; a ring of them
            // names nothing and is undefined.
            let map: IdHashMap<HirId, HirId> = trivial.iter().map(|(p, v, _)| (*p, *v)).collect();
            let removed: IdHashSet<HirId> = map.keys().copied().collect();
            for (phi, mut value, ty) in trivial {
                let mut steps = 0;
                while let Some(next) = map.get(&value).copied() {
                    steps += 1;
                    if next == phi || steps > map.len() {
                        value = self.create_undef(ty.clone());
                        break;
                    }
                    value = next;
                }
                self.substitute_value(phi, value);
            }
            for block in self.function.blocks.values_mut() {
                block.phis.retain(|p| !removed.contains(&p.result));
            }
            self.apply_substitutions();
        }
    }

    /// Fill all IDF-placed phis, and every phi that filling one adds:
    /// a read through a block sealed after placement leaves another
    /// incomplete phi behind.
    fn fill_incomplete_phis(&mut self) {
        // Every edge is known once the lists are exact, so every block is
        // sealed: a read through a merge then resolves it on the spot and
        // places a phi only where values differ.
        if self.edges_exact {
            let blocks: Vec<HirId> = self.function.blocks.keys().copied().collect();
            self.sealed_blocks.extend(blocks);
        }
        while !self.incomplete_phis.is_empty() {
            let incomplete: Vec<_> = self.incomplete_phis.keys().cloned().collect();
            for (block, var) in incomplete {
                self.fill_incomplete_phi(block, var);
            }
        }
        // No variable lookup follows phi filling. Release the construction
        // maps before substitution walks the finished function; retaining
        // and rewriting them keeps a dense block-by-variable matrix alive.
        self.definitions.clear();
        self.variable_writes.clear();
        self.apply_substitutions();
        // Conservative phi-type fix-up: when a phi result is typed
        // I64 (the `var_types[var].unwrap_or(I64)` fallback hit
        // because the let-binding lived inside the loop body and
        // hadn't been registered yet at IDF placement time) AND
        // every non-Undef incoming value is uniformly some other
        // primitive type T, promote the phi result to T. Skips
        // phis whose recorded type was *not* I64 — async state-
        // machine generation deliberately sets phi types from its
        // own analysis and they must not be overwritten or the SM
        // frame layout shifts (the AsyncSaveSlot / AsyncLoadSlot
        // offsets are computed against the recorded phi types).
        self.fix_fallback_phi_types();
    }

    fn fix_fallback_phi_types(&mut self) {
        let phi_locations: Vec<(HirId, HirId)> = self
            .function
            .blocks
            .iter()
            .flat_map(|(bid, b)| b.phis.iter().map(move |p| (*bid, p.result)))
            .collect();
        // Pre-compute which value-ids belong to phi results so the
        // type-derivation loop can skip them when they're still at
        // the I64 fallback (otherwise a chained phi-of-phi sees its
        // upstream phi's stale I64 type and bails out as "mixed").
        let phi_result_ids: IdHashSet<HirId> = phi_locations.iter().map(|(_, p)| *p).collect();
        for _ in 0..16 {
            let mut changed = false;
            for (bid, phi_result) in &phi_locations {
                let (current_ty, incoming_vals) = {
                    let block = match self.function.blocks.get(bid) {
                        Some(b) => b,
                        None => continue,
                    };
                    let phi = match block.phis.iter().find(|p| p.result == *phi_result) {
                        Some(p) => p,
                        None => continue,
                    };
                    (
                        phi.ty.clone(),
                        phi.incoming.iter().map(|(v, _)| *v).collect::<Vec<_>>(),
                    )
                };
                // Only touch phis still at the I64 fallback.
                if !matches!(current_ty, HirType::I64) {
                    continue;
                }
                // Find the common type across non-Undef incomings.
                // Skip phi-result incomings that are themselves still
                // typed I64 — they're unresolved and would falsely
                // appear as mixed against a concrete f64 sibling.
                let mut common: Option<HirType> = None;
                let mut any_undef = false;
                let mut bail = false;
                for v in &incoming_vals {
                    if *v == *phi_result {
                        // Self-edge — ignore for type derivation.
                        continue;
                    }
                    let value = match self.function.values.get(v) {
                        Some(v) => v,
                        None => {
                            bail = true;
                            break;
                        }
                    };
                    if matches!(value.kind, HirValueKind::Undef) {
                        any_undef = true;
                        continue;
                    }
                    // Skip still-stale phi incomings.
                    if phi_result_ids.contains(v) && matches!(value.ty, HirType::I64) {
                        continue;
                    }
                    match &common {
                        None => common = Some(value.ty.clone()),
                        Some(existing) if existing == &value.ty => {}
                        Some(_) => {
                            // Mixed concrete types — really mixed,
                            // leave the phi alone.
                            bail = true;
                            break;
                        }
                    }
                }
                if bail {
                    continue;
                }
                let new_ty = match common {
                    Some(t) if t != current_ty => t,
                    _ => continue,
                };
                if matches!(new_ty, HirType::Void) {
                    continue;
                }
                // Update phi and value entries.
                if let Some(block) = self.function.blocks.get_mut(bid) {
                    if let Some(phi) = block.phis.iter_mut().find(|p| p.result == *phi_result) {
                        phi.ty = new_ty.clone();
                    }
                }
                if let Some(v) = self.function.values.get_mut(phi_result) {
                    v.ty = new_ty.clone();
                }
                // An undef incoming follows the phi to its type, so the
                // Cranelift jump's argument matches the block parameter.
                // Undefs are shared per type, so the incoming is swapped
                // for the undef of the new type rather than retyped.
                if any_undef {
                    let stale: Vec<HirId> = incoming_vals
                        .iter()
                        .copied()
                        .filter(|v| {
                            self.function.values.get(v).is_some_and(|val| {
                                matches!(val.kind, HirValueKind::Undef) && val.ty != new_ty
                            })
                        })
                        .collect();
                    if !stale.is_empty() {
                        let fresh = self.create_undef(new_ty.clone());
                        if let Some(block) = self.function.blocks.get_mut(bid)
                            && let Some(phi) =
                                block.phis.iter_mut().find(|p| p.result == *phi_result)
                        {
                            for (v, _) in phi.incoming.iter_mut() {
                                if stale.contains(v) {
                                    *v = fresh;
                                }
                            }
                        }
                    }
                }
                changed = true;
            }
            if !changed {
                break;
            }
        }
    }

    /// Iteratively re-derive phi result types from their
    /// incoming values. The first pass through
    /// `fill_incomplete_phi` set each phi's type from its
    /// incomings, but when an incoming was itself a phi with a
    /// still-stale type, the derived type inherited that
    /// staleness. Each round of this loop promotes
    /// `var_types`'s I64 fallback to the actual operand type as
    /// the chain resolves.
    fn propagate_phi_types(&mut self) {
        let phi_locations: Vec<(HirId, HirId)> = self
            .function
            .blocks
            .iter()
            .flat_map(|(bid, b)| b.phis.iter().map(move |p| (*bid, p.result)))
            .collect();
        for _ in 0..8 {
            let mut changed = false;
            for (bid, phi_result) in &phi_locations {
                // Pull the (currently recorded) phi entry.
                let (current_ty, incoming_vals) = {
                    let block = match self.function.blocks.get(bid) {
                        Some(b) => b,
                        None => continue,
                    };
                    let phi = match block.phis.iter().find(|p| p.result == *phi_result) {
                        Some(p) => p,
                        None => continue,
                    };
                    (
                        phi.ty.clone(),
                        phi.incoming.iter().map(|(v, _)| *v).collect::<Vec<_>>(),
                    )
                };
                // Derive the best type from any non-self
                // non-undef incoming.
                let best_ty = incoming_vals.iter().find_map(|v| {
                    if *v == *phi_result {
                        return None;
                    }
                    let value = self.function.values.get(v)?;
                    if matches!(value.kind, HirValueKind::Undef) {
                        return None;
                    }
                    if matches!(value.ty, HirType::I64)
                        && self
                            .function
                            .blocks
                            .iter()
                            .any(|(_, b)| b.phis.iter().any(|p| p.result == *v))
                    {
                        // Skip phis still typed as the I64
                        // fallback — they'll resolve in a later
                        // round once their own incomings are
                        // promoted.
                        let phi_is_i64_fallback = incoming_vals.iter().any(|iv| iv != v);
                        if phi_is_i64_fallback {
                            return None;
                        }
                    }
                    Some(value.ty.clone())
                });
                if let Some(new_ty) = best_ty {
                    if new_ty != current_ty {
                        // Update both the phi entry and the
                        // function.values entry for the result.
                        if let Some(block) = self.function.blocks.get_mut(bid) {
                            if let Some(phi) =
                                block.phis.iter_mut().find(|p| p.result == *phi_result)
                            {
                                phi.ty = new_ty.clone();
                            }
                        }
                        if let Some(v) = self.function.values.get_mut(phi_result) {
                            v.ty = new_ty;
                        }
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }
    }

    /// Verify and fix phi incoming values
    /// Ensures all phis have incoming values from all predecessors
    fn verify_and_fix_phi_incoming(&mut self) {
        // Collect all blocks that have phis
        let blocks_with_phis: Vec<HirId> = self
            .function
            .blocks
            .iter()
            .filter(|(_, block)| !block.phis.is_empty())
            .map(|(id, _)| *id)
            .collect();

        for block_id in blocks_with_phis {
            // Get predecessors
            let preds = self.function.blocks[&block_id].predecessors.clone();

            // For each phi in this block
            let mut phi_fixes = Vec::new();

            {
                let block = &self.function.blocks[&block_id];
                for phi in &block.phis {
                    // Check if phi has incoming from all predecessors
                    let incoming_blocks: HashSet<_> =
                        phi.incoming.iter().map(|(_, block)| *block).collect();

                    // Find missing predecessors
                    let missing: Vec<_> = preds
                        .iter()
                        .filter(|pred| !incoming_blocks.contains(pred))
                        .copied()
                        .collect();

                    if !missing.is_empty() {
                        // We need to fix this phi
                        // Try to find which variable this phi is for by checking definitions
                        if let Some(var) = self.find_variable_for_phi(block_id, phi.result) {
                            phi_fixes.push((phi.result, var, missing));
                        }
                    }
                }
            }

            // Apply fixes
            for (phi_val, var, missing_preds) in phi_fixes {
                for pred in missing_preds {
                    // Read the variable value from the predecessor
                    let pred_val = self.read_variable(var, pred);

                    // Add to phi's incoming list
                    if let Some(block) = self.function.blocks.get_mut(&block_id) {
                        if let Some(phi) = block.phis.iter_mut().find(|p| p.result == phi_val) {
                            phi.incoming.push((pred_val, pred));
                        }
                    }
                }
            }
        }
    }

    /// Find which variable a phi corresponds to by checking definitions
    fn find_variable_for_phi(&self, block_id: HirId, phi_val: HirId) -> Option<InternedString> {
        if let Some(defs) = self.definitions.get(&block_id) {
            for (var, &val) in defs {
                if val == phi_val {
                    return Some(*var);
                }
            }
        }
        None
    }

    /// Scan CFG to collect variable types from Let statements
    /// This must be done before phi placement since phis need correct types
    /// The address and type of module global `name`, unless a binding
    /// in this function shadows it.
    fn global_slot(&mut self, name: InternedString) -> Option<(HirId, HirType)> {
        let (global_id, ty) = self.module_globals.as_ref()?.get(&name).cloned()?;
        if self.let_names.contains(&name)
            || self.var_types.contains_key(&name)
            || self
                .function
                .signature
                .params
                .iter()
                .any(|p| p.name == name)
        {
            return None;
        }
        let ptr = match self.global_refs.get(&name) {
            Some(ptr) => *ptr,
            None => {
                let ptr = self.create_value(
                    HirType::Ptr(std::sync::Arc::new(ty.clone())),
                    HirValueKind::Global(global_id),
                );
                self.global_refs.insert(name, ptr);
                ptr
            }
        };
        Some((ptr, ty))
    }

    fn scan_cfg_for_variable_types(&mut self, cfg: &crate::typed_cfg::TypedControlFlowGraph) {
        use zyntax_typed_ast::typed_ast::TypedStatement;

        for node_idx in cfg.graph.node_indices() {
            let typed_block = &cfg.graph[node_idx];

            // Scan all statements in the block
            for stmt in &typed_block.statements {
                match &stmt.node {
                    // Let statements have type annotations
                    TypedStatement::Let(let_stmt) => {
                        self.let_names.insert(let_stmt.name);
                        // Mirror the resolve-on-Any/Unknown logic the
                        // let-translation uses. Without it the scan
                        // records `Type::Any → HirType::I64` for
                        // unannotated bindings like `let mut a =
                        // bodies[i]`, which is the type used when IDF
                        // places phis for `a`. The let-statement
                        // translation later re-resolves the initialiser
                        // and updates `var_types`, but the IDF phi was
                        // already created with the wrong type. Result:
                        // every read of `a` inside the loop body
                        // returns a phi typed `I64` instead of the
                        // initialiser's real type (e.g. `Ptr<Body>`),
                        // which makes the ref-class field-assign
                        // Ptr<Struct> guard miss and forces the
                        // value-type InsertValue fallback to fire even
                        // for `@reference` structs.
                        let needs_resolve = matches!(let_stmt.ty, Type::Any | Type::Unknown)
                            || matches!(
                                &let_stmt.ty,
                                Type::Array { element_type, .. }
                                    if matches!(**element_type, Type::Any | Type::Unknown)
                            );
                        let effective_ty = if needs_resolve {
                            if let Some(init) = &let_stmt.initializer {
                                self.resolve_expr_type(init)
                            } else {
                                let_stmt.ty.clone()
                            }
                        } else {
                            let_stmt.ty.clone()
                        };
                        // A binding whose type nothing here can tell is
                        // left for the translation to record from the
                        // value it actually holds; guessing would give
                        // its phis the dynamic type.
                        if matches!(effective_ty, Type::Any | Type::Unknown) {
                            continue;
                        }
                        let hir_type = self.convert_type(&effective_ty);
                        self.var_types.insert(let_stmt.name, hir_type);
                    }
                    _ => {}
                }
            }
        }
    }

    /// Scan CFG to find which blocks write which variables
    /// This is done by analyzing TypedCFG WITHOUT translating to HIR
    fn scan_cfg_for_variable_writes(
        &self,
        cfg: &crate::typed_cfg::TypedControlFlowGraph,
    ) -> IndexMap<HirId, indexmap::IndexSet<InternedString>> {
        use zyntax_typed_ast::typed_ast::{BinaryOp, TypedExpression, TypedStatement};

        let mut writes: IndexMap<HirId, indexmap::IndexSet<InternedString>> = IndexMap::new();
        let mut nested: Vec<(HirId, &TypedNode<TypedExpression>)> = Vec::new();

        for node_idx in cfg.graph.node_indices() {
            let typed_block = &cfg.graph[node_idx];
            let block_id = typed_block.id;
            // Insertion-ordered on purpose: this set's iteration order
            // becomes phi order in the blocks that need one, and a
            // hash-ordered set makes that order vary run to run.
            let mut block_writes = indexmap::IndexSet::new();

            // Scan all statements in the block
            for stmt in &typed_block.statements {
                match &stmt.node {
                    // Let statements define variables
                    TypedStatement::Let(let_stmt) => {
                        if let_stmt.initializer.is_some() {
                            block_writes.insert(let_stmt.name);
                        }
                        if let Some(init) = &let_stmt.initializer {
                            nested.push((block_id, init));
                        }
                    }
                    // Expression statements might contain assignments
                    TypedStatement::Expression(expr) => {
                        self.collect_assigned_vars(expr, &mut block_writes);
                        nested.push((block_id, expr));
                    }
                    TypedStatement::Match(m) => nested.push((block_id, &m.scrutinee)),
                    TypedStatement::Yield(expr) => nested.push((block_id, expr)),
                    _ => {}
                }
            }
            match &typed_block.terminator {
                crate::typed_cfg::TypedTerminator::CondBranch { condition, .. } => {
                    nested.push((block_id, condition));
                }
                crate::typed_cfg::TypedTerminator::Return(Some(value)) => {
                    nested.push((block_id, value));
                }
                _ => {}
            }

            if !block_writes.is_empty() {
                writes.insert(block_id, block_writes);
            }
        }

        // Statements nested in expressions are lowered into blocks of
        // their own, and whatever they write is written, as far as the
        // blocks of this CFG can tell, by the block holding the
        // expression. A name a nested list binds and nothing outside
        // one does is local to that list and needs no phi out here,
        // whether or not the list also assigns it.
        let outer: HashSet<InternedString> = writes
            .values()
            .flatten()
            .copied()
            .chain(self.function.signature.params.iter().map(|p| p.name))
            .collect();
        for (block_id, expr) in nested {
            let mut assigned = indexmap::IndexSet::new();
            let mut bound = indexmap::IndexSet::new();
            Self::collect_nested_writes(expr, &mut assigned, &mut bound);
            let local = |name: &InternedString| bound.contains(name) && !outer.contains(name);
            let found: Vec<InternedString> = assigned
                .iter()
                .chain(bound.iter())
                .filter(|name| !local(name))
                .copied()
                .collect();
            if !found.is_empty() {
                writes.entry(block_id).or_default().extend(found);
            }
        }

        writes
    }

    /// The variables written inside `expr`: `assigned` gets the root of
    /// every assignment target, `bound` every name a nested statement
    /// list binds. Closure bodies are functions of their own and are
    /// not entered.
    fn collect_nested_writes(
        expr: &TypedNode<TypedExpression>,
        assigned: &mut indexmap::IndexSet<InternedString>,
        bound: &mut indexmap::IndexSet<InternedString>,
    ) {
        use crate::typed_cfg::Nested;
        use zyntax_typed_ast::typed_ast::{BinaryOp, TypedPattern};
        crate::typed_cfg::visit_nested_expression(expr, &mut |n| match n {
            Nested::Expr(e) => {
                if let TypedExpression::Binary(b) = &e.node
                    && matches!(b.op, BinaryOp::Assign)
                {
                    Self::collect_lvalue_root(&b.left, assigned);
                }
            }
            Nested::Stmt(st) => match &st.node {
                TypedStatement::Let(l) if l.initializer.is_some() => {
                    bound.insert(l.name);
                }
                TypedStatement::For(f) => {
                    if let TypedPattern::Identifier { name, .. } = &f.pattern.node {
                        bound.insert(*name);
                    }
                }
                _ => {}
            },
            Nested::LoopBodyStart | Nested::LoopBodyEnd => {}
        });
    }

    /// Scan CFG to find which variables have their address taken
    /// Variables with their address taken need stack allocation instead of SSA registers
    fn scan_cfg_for_address_taken_vars(&mut self, cfg: &crate::typed_cfg::TypedControlFlowGraph) {
        use zyntax_typed_ast::typed_ast::{TypedExpression, TypedStatement};

        for node_idx in cfg.graph.node_indices() {
            let typed_block = &cfg.graph[node_idx];

            // Scan all statements in the block
            for stmt in &typed_block.statements {
                match &stmt.node {
                    TypedStatement::Let(let_stmt) => {
                        // Check initializer for address-of expressions
                        if let Some(init) = &let_stmt.initializer {
                            self.collect_address_taken_vars_from_expr(init);
                        }
                    }
                    TypedStatement::Expression(expr) => {
                        self.collect_address_taken_vars_from_expr(expr);
                    }
                    _ => {}
                }
            }
            // A condition or a returned value takes addresses too.
            match &typed_block.terminator {
                crate::typed_cfg::TypedTerminator::CondBranch { condition, .. } => {
                    self.collect_address_taken_vars_from_expr(condition);
                }
                crate::typed_cfg::TypedTerminator::Return(Some(value)) => {
                    self.collect_address_taken_vars_from_expr(value);
                }
                _ => {}
            }
        }

        log::debug!(
            "[SSA] Address-taken variables: {:?}",
            self.address_taken_vars
        );
    }

    /// Recursively collect variables that have their address taken
    fn collect_address_taken_vars_from_expr(
        &mut self,
        expr: &zyntax_typed_ast::TypedNode<zyntax_typed_ast::typed_ast::TypedExpression>,
    ) {
        use zyntax_typed_ast::typed_ast::TypedExpression;

        match &expr.node {
            TypedExpression::Reference(reference) => {
                // If the reference is to a variable, mark it as address-taken
                if let TypedExpression::Variable(var_name) = &reference.expr.node {
                    self.address_taken_vars.insert(*var_name);
                    log::debug!("[SSA] Found address-taken variable: {:?}", var_name);
                }
                // Also recurse into the inner expression
                self.collect_address_taken_vars_from_expr(&reference.expr);
            }
            TypedExpression::Binary(binary) => {
                self.collect_address_taken_vars_from_expr(&binary.left);
                self.collect_address_taken_vars_from_expr(&binary.right);
            }
            TypedExpression::Unary(unary) => {
                self.collect_address_taken_vars_from_expr(&unary.operand);
            }
            TypedExpression::Call(call) => {
                self.collect_address_taken_vars_from_expr(&call.callee);
                for arg in &call.positional_args {
                    self.collect_address_taken_vars_from_expr(arg);
                }
            }
            TypedExpression::Field(field) => {
                self.collect_address_taken_vars_from_expr(&field.object);
            }
            TypedExpression::Index(index) => {
                self.collect_address_taken_vars_from_expr(&index.object);
                self.collect_address_taken_vars_from_expr(&index.index);
            }
            TypedExpression::Dereference(inner) => {
                self.collect_address_taken_vars_from_expr(inner);
            }
            TypedExpression::Cast(cast) => {
                self.collect_address_taken_vars_from_expr(&cast.expr);
            }
            TypedExpression::If(if_expr) => {
                self.collect_address_taken_vars_from_expr(&if_expr.condition);
                self.collect_address_taken_vars_from_expr(&if_expr.then_branch);
                self.collect_address_taken_vars_from_expr(&if_expr.else_branch);
            }
            TypedExpression::Block(block) => {
                for stmt in &block.statements {
                    if let zyntax_typed_ast::typed_ast::TypedStatement::Expression(e) = &stmt.node {
                        self.collect_address_taken_vars_from_expr(e);
                    }
                }
            }
            // Leaf nodes - no recursion needed
            TypedExpression::Literal(_) | TypedExpression::Variable(_) => {}
            // Handle other expression types as needed
            _ => {}
        }
    }

    /// Place phis using Iterated Dominance Frontier (IDF) algorithm
    /// This is the proper SSA construction approach that places phis only where needed
    /// Returns every variable some block of `cfg` writes.
    fn place_phis_using_idf(
        &mut self,
        cfg: &crate::typed_cfg::TypedControlFlowGraph,
    ) -> std::collections::HashSet<InternedString> {
        // CRITICAL: Scan CFG to collect variable types FIRST
        // Phis need correct types when they're created
        self.scan_cfg_for_variable_types(cfg);

        // Compute dominance information
        let dom_info = DominanceInfo::compute(cfg);

        // Scan CFG to find variable writes BEFORE translating blocks
        let scanned_writes = self.scan_cfg_for_variable_writes(cfg);

        // Group variable writes by variable name
        // This creates a map: variable -> set of blocks that define it
        let mut defs_per_var: IndexMap<InternedString, IdHashSet<HirId>> = IndexMap::new();

        // Use scanned writes instead of self.variable_writes
        for (block_id, vars) in &scanned_writes {
            for &var in vars {
                defs_per_var
                    .entry(var)
                    .or_insert_with(IdHashSet::default)
                    .insert(*block_id);
            }
        }

        // IMPORTANT: Only parameters are defined in entry block
        // Other variables (let statements) will be found by scan_cfg_for_variable_writes
        // So we DON'T need to add entry block for all variables

        let written = defs_per_var.keys().copied().collect();
        let mut liveness = VariableLiveness::of(cfg, defs_per_var.keys().copied());
        // For each variable, compute IDF and place phis
        for (var, def_blocks) in defs_per_var {
            if !liveness.select(var) {
                continue;
            }
            // Compute iterated dominance frontier
            let idf = self.compute_idf(&def_blocks, &dom_info);

            // Place phi at each block in IDF
            for &block_id in &idf {
                if !liveness.is_live(cfg.block_map[&block_id]) {
                    continue;
                }
                let phi_key = (block_id, var);

                // Skip if phi already exists (from demand-driven creation)
                if self.incomplete_phis.contains_key(&phi_key) {
                    continue;
                }

                // Get variable type
                let ty = self.var_types.get(&var).cloned().unwrap_or(HirType::I64);

                // Create incomplete phi
                let phi_val = self.create_value(ty.clone(), HirValueKind::Instruction);

                self.incomplete_phis.insert(phi_key, phi_val);
                self.function
                    .blocks
                    .get_mut(&block_id)
                    .unwrap()
                    .phis
                    .push(HirPhi {
                        result: phi_val,
                        ty,
                        incoming: vec![],
                    });

                // Define it in the block so reads find it
                self.definitions
                    .get_mut(&block_id)
                    .unwrap()
                    .insert(var, phi_val);
            }
        }
        written
    }

    /// Compute Iterated Dominance Frontier for a set of blocks
    fn compute_idf(
        &self,
        def_blocks: &IdHashSet<HirId>,
        dom_info: &DominanceInfo,
    ) -> IdHashSet<HirId> {
        let mut worklist: Vec<HirId> = def_blocks.iter().copied().collect();
        let mut idf = IdHashSet::default();
        let mut processed = IdHashSet::default();

        while let Some(block) = worklist.pop() {
            if !processed.insert(block) {
                continue; // Already processed
            }

            // Get dominance frontier of this block
            if let Some(frontier) = dom_info.dom_frontier.get(&block) {
                for &df_block in frontier {
                    if idf.insert(df_block) {
                        // New block added to IDF - process its frontier too
                        worklist.push(df_block);
                    }
                }
            }
        }

        idf
    }

    /// Collect variables written in loop blocks by analyzing TypedCFG
    fn collect_loop_vars_from_cfg(
        &self,
        cfg: &crate::typed_cfg::TypedControlFlowGraph,
        block_id: HirId,
        header_id: HirId,
        vars: &mut indexmap::IndexSet<InternedString>,
    ) {
        use zyntax_typed_ast::typed_ast::{TypedExpression, TypedStatement};

        // Avoid infinite recursion
        if block_id == header_id {
            return;
        }

        // Find the TypedBasicBlock for this block_id
        for node_idx in cfg.graph.node_indices() {
            let typed_block = &cfg.graph[node_idx];
            if typed_block.id == block_id {
                // Scan statements for variable assignments
                for stmt in &typed_block.statements {
                    match &stmt.node {
                        TypedStatement::Let(let_stmt) => {
                            // Variable declaration
                            vars.insert(let_stmt.name);
                        }
                        TypedStatement::Expression(expr) => {
                            // Check for assignment expressions
                            self.collect_assigned_vars(expr, vars);
                        }
                        _ => {}
                    }
                }

                // Recursively collect from predecessors
                if let Some(hir_block) = self.function.blocks.get(&block_id) {
                    for &pred in &hir_block.predecessors {
                        if pred != header_id && pred != self.function.entry_block {
                            self.collect_loop_vars_from_cfg(cfg, pred, header_id, vars);
                        }
                    }
                }
                break;
            }
        }
    }

    /// Helper to collect variables from assignment expressions
    fn collect_assigned_vars(
        &self,
        expr: &zyntax_typed_ast::TypedNode<zyntax_typed_ast::typed_ast::TypedExpression>,
        vars: &mut indexmap::IndexSet<InternedString>,
    ) {
        use zyntax_typed_ast::typed_ast::{BinaryOp, TypedExpression};

        match &expr.node {
            TypedExpression::Binary(bin) if matches!(bin.op, BinaryOp::Assign) => {
                // Assignment: target = value. Walk the lvalue to find the
                // root variable being mutated — a plain `Variable("a") =`,
                // a field assignment `a.x =`, an index assignment `xs[i] =`,
                // and any nested combination all mutate `a` / `xs`. Without
                // this the IDF phi placement misses the redefinition: in
                // a value-type struct lowering, `a.vx = expr` rebuilds `a`
                // with InsertValue and re-binds the variable, but if `a`
                // isn't in this block's write-set the phi-placement walk
                // never inserts a phi for it at the enclosing loop
                // header, and subsequent reads of `a` outside the
                // assignment-block fall back to the value at function
                // entry. That's the nbody `bodies[i] = a` bug where the
                // write-back stores the original `bodies[i]` load instead
                // of the j-loop's modified `a`.
                Self::collect_lvalue_root(&bin.left, vars);
            }
            _ => {}
        }
    }

    fn collect_lvalue_root(
        target: &zyntax_typed_ast::TypedNode<zyntax_typed_ast::typed_ast::TypedExpression>,
        vars: &mut indexmap::IndexSet<InternedString>,
    ) {
        use zyntax_typed_ast::typed_ast::TypedExpression;
        match &target.node {
            TypedExpression::Variable(name) => {
                vars.insert(*name);
            }
            TypedExpression::Field(field) => {
                Self::collect_lvalue_root(&field.object, vars);
            }
            TypedExpression::Index(idx) => {
                Self::collect_lvalue_root(&idx.object, vars);
            }
            TypedExpression::Dereference(inner) => {
                Self::collect_lvalue_root(inner, vars);
            }
            _ => {}
        }
    }

    /// Create a new SSA value. A scalar constant of a type already made
    /// with the same bits is that value again: constants are defined at
    /// function entry, so one value serves every block.
    fn create_value(&mut self, ty: HirType, kind: HirValueKind) -> HirId {
        let key = match &kind {
            HirValueKind::Constant(constant) if !matches!(ty, HirType::Vector(..)) => {
                scalar_constant_key(constant)
            }
            _ => None,
        };
        let Some(key) = key else {
            return self.function.create_value(ty, kind);
        };
        if let Some(candidates) = self.shared_constants.get(&key)
            && let Some(&id) = candidates
                .iter()
                .find(|id| self.function.values.get(*id).is_some_and(|v| v.ty == ty))
        {
            return id;
        }
        let id = self.function.create_value(ty, kind);
        self.shared_constants.entry(key).or_default().push(id);
        id
    }

    /// Normalize a pair of integer-valued operands so they share the
    /// same HIR bit-width before being handed to a Binary instruction.
    ///
    /// LLVM's verifier rejects every binary integer op — `icmp`,
    /// `add`, `sub`, `mul`, etc. — when the operands differ in width.
    /// Fixing this at codegen time (per-op `sext`/`zext`) prevents
    /// LLVM's instruction-selection heuristics from folding the cast
    /// into the surrounding arithmetic. Emitting an explicit HIR Cast
    /// here lets the backend see a uniformly-typed op and lets the
    /// HIR-level optimisation passes hoist the cast out of the loop
    /// when the narrower value is a loop invariant.
    ///
    /// Sign-extends signed source types, zero-extends unsigned source
    /// types. No-op when widths already match or either value isn't
    /// a known fixed-width integer (floats / pointers / vectors fall
    /// through unchanged).
    fn normalize_int_binary_operands(
        &mut self,
        block_id: HirId,
        left: HirId,
        right: HirId,
    ) -> (HirId, HirId) {
        fn int_width(ty: &HirType) -> Option<(u8, bool)> {
            // Returns (bit_width, is_signed) for integer types; None for
            // non-int / Bool / Ptr.
            SsaBuilder::int_type_width_and_sign(ty)
        }

        let lhs_ty = match self.function.values.get(&left).map(|v| v.ty.clone()) {
            Some(t) => t,
            None => return (left, right),
        };
        let rhs_ty = match self.function.values.get(&right).map(|v| v.ty.clone()) {
            Some(t) => t,
            None => return (left, right),
        };
        let (lw, l_signed) = match int_width(&lhs_ty) {
            Some(w) => w,
            None => return (left, right),
        };
        let (rw, r_signed) = match int_width(&rhs_ty) {
            Some(w) => w,
            None => return (left, right),
        };

        if lw == rw {
            return (left, right);
        }

        let (narrow, narrow_signed, target_ty) = if lw < rw {
            (left, l_signed, rhs_ty)
        } else {
            (right, r_signed, lhs_ty)
        };

        let cast_op = if narrow_signed {
            crate::hir::CastOp::SExt
        } else {
            crate::hir::CastOp::ZExt
        };

        let widened = self.create_value(target_ty.clone(), HirValueKind::Instruction);
        let cast_inst = HirInstruction::Cast {
            op: cast_op,
            result: widened,
            ty: target_ty,
            operand: narrow,
        };
        self.add_instruction(block_id, cast_inst);

        if lw < rw {
            (widened, right)
        } else {
            (left, widened)
        }
    }

    /// Whether `v` is an undefined value.
    fn is_undef(&self, v: HirId) -> bool {
        matches!(
            self.function.values.get(&v).map(|v| &v.kind),
            Some(HirValueKind::Undef)
        )
    }

    /// Create an undefined value. A scalar undef is shared per type:
    /// nothing tells two apart. An aggregate undef is storage its
    /// insertions fill in, so each stays its own.
    fn create_undef(&mut self, ty: HirType) -> HirId {
        let scalar = matches!(
            ty,
            HirType::Bool
                | HirType::I8
                | HirType::I16
                | HirType::I32
                | HirType::I64
                | HirType::U8
                | HirType::U16
                | HirType::U32
                | HirType::U64
                | HirType::F32
                | HirType::F64
                | HirType::Ptr(_)
        );
        if !scalar {
            return self.create_value(ty, HirValueKind::Undef);
        }
        if let Some(id) = self.shared_undefs.get(&ty) {
            return *id;
        }
        let id = self.create_value(ty.clone(), HirValueKind::Undef);
        self.shared_undefs.insert(ty, id);
        id
    }

    /// Create a global string constant and return a value referencing it
    fn create_string_global(&mut self, string_name: InternedString) -> HirId {
        use crate::hir::{HirConstant, HirGlobal, Linkage, Visibility};

        // Create a unique global ID and name
        let global_id = HirId::new();

        // Create the global with the string data
        let global = HirGlobal {
            id: global_id,
            name: string_name, // Use the interned string name as the global name
            ty: HirType::Ptr(std::sync::Arc::new(HirType::I8)), // String is a pointer to i8
            initializer: Some(HirConstant::String(string_name)),
            is_const: true,
            is_thread_local: false,
            error_flag: false,
            linkage: Linkage::Private,
            visibility: Visibility::Default,
        };

        // Store the global for later addition to the module
        self.string_globals.push(global);

        // Create a value that references this global
        let value_id = self.create_value(
            HirType::Ptr(std::sync::Arc::new(HirType::I8)),
            HirValueKind::Global(global_id),
        );

        value_id
    }

    /// Add an instruction to a block
    fn add_instruction(&mut self, block: HirId, inst: HirInstruction) {
        log::debug!(
            "[SSA] add_instruction: block={:?}, inst={:?}",
            block,
            std::mem::discriminant(&inst)
        );
        if let HirInstruction::Binary { result, op, .. } = &inst {
            log::debug!("[SSA]   -> Binary op={:?}, result={:?}", op, result);
        }
        self.function
            .blocks
            .get_mut(&block)
            .unwrap()
            .add_instruction(inst);
    }

    /// Compute dominance order for processing
    fn compute_dominance_order(&self, _cfg: &ControlFlowGraph) -> Vec<HirId> {
        // Simple DFS order for now
        let mut order = Vec::new();
        let mut visited = HashSet::new();
        let mut stack = vec![self.function.entry_block];

        while let Some(block) = stack.pop() {
            if visited.insert(block) {
                order.push(block);

                if let Some(block_info) = self.function.blocks.get(&block) {
                    for &succ in &block_info.successors {
                        if !visited.contains(&succ) {
                            stack.push(succ);
                        }
                    }
                }
            }
        }

        order
    }

    /// Build def-use and use-def chains
    /// Resolve a method call to a mangled function name
    /// Looks up which trait impl provides the method for the receiver type
    fn resolve_method_to_function(
        &self,
        receiver_type: &Type,
        method_name: InternedString,
    ) -> CompilerResult<InternedString> {
        use zyntax_typed_ast::TypeId;

        // Get the type ID from Named type
        let type_id = match receiver_type {
            Type::Named { id, .. } => *id,
            Type::Extern { name, .. } => {
                // For extern types, first try the inherent method name
                let arena = self.arena.lock().unwrap();
                let type_name_str = arena.resolve_string(*name).ok_or_else(|| {
                    crate::CompilerError::Analysis("Could not resolve extern type name".into())
                })?;
                let method_name_str = arena.resolve_string(method_name).ok_or_else(|| {
                    crate::CompilerError::Analysis("Could not resolve method name".into())
                })?;

                let base_type_name = type_name_str
                    .strip_prefix('$')
                    .unwrap_or(&type_name_str)
                    .to_string();
                let method_name_owned = method_name_str.to_string();
                let inherent_mangled = format!("{}${}", base_type_name, method_name_owned);
                drop(arena);

                let inherent_name = InternedString::new_global(&inherent_mangled);

                // Check if the inherent name resolves to a known function or extern
                if self.function_symbols.contains_key(&inherent_name)
                    || self.extern_link_names.contains_key(&inherent_name)
                {
                    return Ok(inherent_name);
                }

                // Inherent name not found — check trait implementations
                for (_trait_id, impls) in self.type_registry.iter_implementations() {
                    for impl_def in impls {
                        // Match impl blocks by comparing type name strings
                        let impl_matches = match &impl_def.for_type {
                            Type::Named {
                                id: impl_type_id, ..
                            } => self
                                .type_registry
                                .get_type_by_id(*impl_type_id)
                                .map(|td| {
                                    td.name
                                        .resolve_global()
                                        .map(|n| n == base_type_name)
                                        .unwrap_or(false)
                                })
                                .unwrap_or(false),
                            Type::Extern {
                                name: impl_name, ..
                            } => self
                                .arena
                                .lock()
                                .unwrap()
                                .resolve_string(*impl_name)
                                .map(|n| {
                                    let n = n.strip_prefix('$').unwrap_or(&n);
                                    n == base_type_name
                                })
                                .unwrap_or(false),
                            _ => false,
                        };

                        if impl_matches {
                            for method in &impl_def.methods {
                                if method.signature.name == method_name {
                                    let trait_def = self
                                        .type_registry
                                        .get_trait_by_id(impl_def.trait_id)
                                        .ok_or_else(|| {
                                            crate::CompilerError::Analysis(format!(
                                                "Trait {:?} not found in registry",
                                                impl_def.trait_id
                                            ))
                                        })?;

                                    let trait_mangled = {
                                        let arena = self.arena.lock().unwrap();
                                        let trait_name_str = arena
                                            .resolve_string(trait_def.name)
                                            .unwrap_or_default();
                                        format!(
                                            "{}${}${}",
                                            base_type_name, trait_name_str, method_name_owned
                                        )
                                    };

                                    log::trace!(
                                        "[METHOD DISPATCH] Found trait method for extern type '{}' (trait: {:?})",
                                        base_type_name,
                                        impl_def.trait_id
                                    );
                                    return Ok(InternedString::new_global(&trait_mangled));
                                }
                            }
                        }
                    }
                }

                // Fall back to inherent name (may fail at link time with a clear error)
                return Ok(inherent_name);
            }
            Type::Unknown | Type::Any => {
                let method_name_str = self
                    .arena
                    .lock()
                    .unwrap()
                    .resolve_string(method_name)
                    .unwrap_or_default()
                    .to_string();
                return Err(crate::CompilerError::Analysis(format!(
                    "Cannot resolve method '{}' on unknown type - add a type annotation to the variable",
                    method_name_str
                )));
            }
            _ => {
                return Err(crate::CompilerError::Analysis(format!(
                    "Cannot call methods on non-nominal type: {:?}",
                    receiver_type
                )));
            }
        };

        // First, check for inherent methods (impl Type { ... } without trait)
        // Inherent methods take priority over trait methods
        log::trace!(
            "[METHOD DISPATCH] Looking up type_id {:?} in type_registry",
            type_id
        );
        if let Some(type_def) = self.type_registry.get_type_by_id(type_id) {
            log::trace!(
                "[METHOD DISPATCH] Checking type {} ({:?}), {} inherent methods",
                type_def.name.resolve_global().unwrap_or_default(),
                type_id,
                type_def.methods.len()
            );
            for method in &type_def.methods {
                if method.name == method_name {
                    // Found inherent method!
                    // Format for inherent methods: {TypeName}${method_name}
                    let mangled = {
                        let arena = self.arena.lock().unwrap();
                        let type_name_str = arena.resolve_string(type_def.name).unwrap_or_default();
                        let method_name_str = arena.resolve_string(method_name).unwrap_or_default();
                        format!("{}${}", type_name_str, method_name_str)
                    };

                    log::trace!(
                        "[METHOD DISPATCH] Found inherent method '{}' for type '{}'",
                        method_name,
                        type_def.name
                    );
                    return Ok(InternedString::new_global(&mangled));
                }
            }
        } else {
            log::trace!(
                "[METHOD DISPATCH] Type {:?} not found in type_registry!",
                type_id
            );
        }

        // Resolve the type name for name-based matching
        let type_name_for_match = self
            .type_registry
            .get_type_by_id(type_id)
            .and_then(|td| td.name.resolve_global().map(|s| s.to_string()));

        // Look up which traits this type implements
        // Check all implementations in the type registry
        for (_trait_id, impls) in self.type_registry.iter_implementations() {
            for impl_def in impls {
                // Check if this impl is for our type
                // Match by TypeId for Named types, or by name for Extern types
                let impl_matches = match &impl_def.for_type {
                    Type::Named {
                        id: impl_type_id, ..
                    } => *impl_type_id == type_id,
                    Type::Extern {
                        name: impl_name, ..
                    } => {
                        // Extern impl blocks match Named receiver types by name
                        if let Some(ref tn) = type_name_for_match {
                            self.arena
                                .lock()
                                .unwrap()
                                .resolve_string(*impl_name)
                                .map(|n| {
                                    let n = n.strip_prefix('$').unwrap_or(&n);
                                    n == tn.as_str()
                                })
                                .unwrap_or(false)
                        } else {
                            false
                        }
                    }
                    _ => false,
                };

                if impl_matches {
                    // Check if this impl has the method we're looking for
                    for method in &impl_def.methods {
                        if method.signature.name == method_name {
                            // Found it! Return mangled name
                            // Format: {TypeName}${TraitName}${method_name}
                            let type_def =
                                self.type_registry.get_type_by_id(type_id).ok_or_else(|| {
                                    crate::CompilerError::Analysis(format!(
                                        "Type {:?} not found in registry",
                                        type_id
                                    ))
                                })?;

                            let trait_def = self
                                .type_registry
                                .get_trait_by_id(impl_def.trait_id)
                                .ok_or_else(|| {
                                crate::CompilerError::Analysis(format!(
                                    "Trait {:?} not found in registry",
                                    impl_def.trait_id
                                ))
                            })?;

                            let mangled = {
                                let arena = self.arena.lock().unwrap();
                                let type_name_str =
                                    arena.resolve_string(type_def.name).unwrap_or_default();
                                let trait_name_str =
                                    arena.resolve_string(trait_def.name).unwrap_or_default();
                                let method_name_str =
                                    arena.resolve_string(method_name).unwrap_or_default();
                                format!("{}${}${}", type_name_str, trait_name_str, method_name_str)
                            };

                            log::trace!(
                                "[METHOD DISPATCH] Found trait method (trait: {:?})",
                                impl_def.trait_id
                            );
                            return Ok(InternedString::new_global(&mangled));
                        }
                    }
                }
            }
        }

        // The same `extern struct` reaches here as `Type::Extern` when
        // it is spelled in a signature and as `Type::Named` when it is
        // read back off a field, and only the former carries its impl
        // methods. Accept the inherent name for the latter on the same
        // terms: a function or extern by that name has to exist.
        if let Some(ref type_name) = type_name_for_match {
            let method_name_str = self
                .arena
                .lock()
                .unwrap()
                .resolve_string(method_name)
                .unwrap_or_default();
            let base = type_name.strip_prefix('$').unwrap_or(type_name);
            let inherent = InternedString::new_global(&format!("{}${}", base, method_name_str));
            if self.function_symbols.contains_key(&inherent)
                || self.extern_link_names.contains_key(&inherent)
            {
                return Ok(inherent);
            }
        }

        // Method not found
        let arena = self.arena.lock().unwrap();
        let method_name_str = arena
            .resolve_string(method_name)
            .unwrap_or_else(|| "unknown".to_string());
        drop(arena);

        Err(crate::CompilerError::Analysis(format!(
            "Method '{}' not found for type '{:?}'",
            method_name_str, receiver_type
        )))
    }

    /// For a struct-typed expression, return the per-field `Type` from
    /// the [`type_registry`] in declaration order. Used by struct
    /// literal lowering to detect `Type::Any` fields that need
    /// autoboxing via `zyntax_box_X` before the field value is stored.
    /// Returns `None` if the struct's type can't be resolved (the
    /// field-store path then falls through to the standard raw-coerce
    /// behaviour, which is what every non-Any field already does).
    fn get_field_typed_types(&self, expr_ty: &Type) -> Option<Vec<Type>> {
        let type_def = match expr_ty {
            Type::Named { id, .. } => self.type_registry.get_type_by_id(*id)?,
            Type::Unresolved(name) => self.type_registry.get_type_by_name(*name)?,
            _ => return None,
        };
        Some(type_def.fields.iter().map(|f| f.ty.clone()).collect())
    }

    /// Public funnel for every coercion site. Classifies the
    /// `source_ty → target_ty` pair via [`crate::cast_classify`] and
    /// dispatches:
    ///
    /// * `UpcastBox` (concrete → `Any`) — emits `zyntax_box_X`
    /// * `DowncastUnbox` (`Any` → concrete) — emits `zyntax_box_get_X`
    ///   with an HIR-type guard that prevents double-unboxing a value
    ///   that was already widened by an earlier coercion site
    /// * Everything else — returns `value` unchanged; the caller is
    ///   expected to either be content with a no-op (Identity) or to
    ///   emit its own `HirInstruction::Cast` (Convert)
    ///
    /// The classifier is frontend-agnostic, so this funnel is the
    /// right entry point for *any* frontend that lowers to Zyntax
    /// TypedAST — not just ZynML. As new variants (class hierarchy
    /// widening / narrowing, union variant wrap / extract) are wired
    /// into the classifier, the matching emitters land here and every
    /// existing coercion site picks them up for free.
    pub(crate) fn emit_coercion(
        &mut self,
        block_id: HirId,
        value: HirId,
        source_ty: &Type,
        target_ty: &Type,
    ) -> HirId {
        use crate::cast_classify::{CastKind, classify_cast};
        match classify_cast(source_ty, target_ty, &self.type_registry) {
            CastKind::UpcastBox => self
                .emit_box_to_any(block_id, value, source_ty)
                .unwrap_or(value),
            CastKind::DowncastUnbox => self
                .emit_unbox_from_any(block_id, value, target_ty)
                .unwrap_or(value),
            CastKind::Identity
            | CastKind::Convert
            | CastKind::UpcastWiden
            | CastKind::DowncastChecked
            | CastKind::UpcastVariant
            | CastKind::DowncastVariant
            | CastKind::Incompatible => value,
        }
    }

    /// Low-level box emitter. Wraps `value` in a heap-allocated
    /// `DynamicBox` via the appropriate `zyntax_box_X` runtime symbol
    /// so it can flow into a `Type::Any` slot. The result is
    /// `HirType::I64` (a `*mut DynamicBoxRepr` stored pointer-sized).
    ///
    /// Returns `None` when the value's HIR type has no matching box
    /// helper (pointers, aggregates, vectors) — the caller falls
    /// through to passing the value through unchanged, which is sound
    /// for already-i64-shaped values that are themselves box pointers
    /// from a prior boxing.
    fn emit_box_to_any(
        &mut self,
        block_id: HirId,
        value: HirId,
        source_ty: &Type,
    ) -> Option<HirId> {
        let value_ty = self.function.values.get(&value).map(|v| v.ty.clone())?;
        // An aggregate is carried as a pointer to its storage, and no
        // scalar helper describes it, so it boxes by copying its bytes.
        // This is what lets a type declared in source cross into an
        // `Any` slot without the runtime knowing anything about it.
        // The width comes from the declared type: the value's own HIR
        // type is an opaque handle for a user struct, which says
        // nothing about how wide the storage behind it is.
        let aggregate = match &value_ty {
            HirType::Ptr(pointee) => {
                matches!(**pointee, HirType::Struct(_) | HirType::Array(_, _))
            }
            HirType::Opaque(_) | HirType::Struct(_) => true,
            _ => false,
        };
        if aggregate {
            if let Some(size) = self.typed_ty_byte_size(source_ty) {
                return self.emit_box_opaque(block_id, value, size, &value_ty);
            }
            return None;
        }
        let box_symbol = match value_ty {
            HirType::I8 | HirType::U8 | HirType::Bool => "zyntax_box_bool",
            HirType::I16 | HirType::U16 | HirType::I32 | HirType::U32 => "zyntax_box_i32",
            HirType::I64 | HirType::U64 => "zyntax_box_i64",
            HirType::F32 => "zyntax_box_f32",
            HirType::F64 => "zyntax_box_f64",
            HirType::Ptr(ref inner) if matches!(**inner, HirType::I8) => "zyntax_box_str",
            _ => return None,
        };
        let boxed = self.create_value(
            crate::zrtl::dynamic_box_pointer_type(),
            HirValueKind::Instruction,
        );
        self.add_instruction(
            block_id,
            HirInstruction::Call {
                result: Some(boxed),
                callee: crate::hir::HirCallable::Symbol(box_symbol.to_string()),
                args: vec![value],
                type_args: vec![],
                const_args: vec![],
                is_tail: false,
            },
        );
        Some(boxed)
    }

    /// A branch value of an expression declared `Any` is boxed where it
    /// is produced, so the merge holds one representation. Anything
    /// already a box, or an expression not declared `Any`, is left alone.
    fn meet_declared_any(
        &mut self,
        block_id: HirId,
        value: HirId,
        branch: &zyntax_typed_ast::TypedNode<zyntax_typed_ast::typed_ast::TypedExpression>,
        declared: &Type,
    ) -> HirId {
        if !matches!(declared, Type::Any) {
            return value;
        }
        let already_boxed = self
            .function
            .values
            .get(&value)
            .is_some_and(|v| crate::zrtl::is_dynamic_box_pointer(&v.ty));
        if already_boxed {
            return value;
        }
        let source = self.resolve_expr_type(branch);
        if matches!(source, Type::Any) {
            return value;
        }
        self.emit_box_to_any(block_id, value, &source)
            .unwrap_or(value)
    }

    /// Coerce a value being handed across a declared boundary (a call
    /// argument, a return) to the type that boundary declares.
    ///
    /// Boxing is driven by the target, which is always declared, so it
    /// applies freely. Unboxing is driven by the source, and a source
    /// type of `Any` can mean either "declared dynamic" or "the
    /// frontend never typed this", so it applies only where something
    /// actually declares the value dynamic. Otherwise a frontend that
    /// leaves `a + b` untyped would have its sum read as a box pointer.
    fn coerce_for_transfer(
        &mut self,
        block_id: HirId,
        value: HirId,
        expr: &zyntax_typed_ast::TypedNode<zyntax_typed_ast::typed_ast::TypedExpression>,
        target_ty: &Type,
    ) -> HirId {
        use crate::cast_classify::{CastKind, classify_cast};
        let source = self.resolve_expr_type(expr);
        if matches!(
            classify_cast(&source, target_ty, &self.type_registry),
            CastKind::DowncastUnbox
        ) && !self.source_is_declared_any(expr)
        {
            return value;
        }
        self.emit_coercion(block_id, value, &source, target_ty)
    }

    /// Bind a number at the width its slot declares.
    ///
    /// An initializer computes at its own width: a literal at its
    /// provisional one, an operation at the one its operands meet at.
    /// The slot's type is recorded from the annotation, so the value is
    /// brought to it here, as at a parameter or a return. An integer
    /// constant is rebuilt at the declared width rather than cast.
    fn bind_at_declared_width(&mut self, block_id: HirId, value: HirId, target_ty: &Type) -> HirId {
        let declared = self.convert_type(target_ty);
        let Some(actual) = self.function.values.get(&value).map(|v| v.ty.clone()) else {
            return value;
        };
        if actual == declared {
            return value;
        }
        if matches!(Self::scalar_class(&declared), Some((false, width, _)) if width <= 64)
            && let Some(constant) = self.const_integer_index(value)
        {
            let constant = self.translate_literal_with_type(
                &zyntax_typed_ast::typed_ast::TypedLiteral::Integer(constant),
                &declared,
            );
            return self.create_value(declared, HirValueKind::Constant(constant));
        }
        self.coerce_scalar_to(block_id, value, &declared)
    }

    /// An integer literal beside an operand no wider takes that operand's
    /// type when it holds the value, so `a + 1` on a `u8` is an operation
    /// on two of them.
    fn literal_at_operand_width(
        &mut self,
        op: &zyntax_typed_ast::BinaryOp,
        left: &zyntax_typed_ast::TypedNode<zyntax_typed_ast::typed_ast::TypedExpression>,
        left_val: HirId,
        right: &zyntax_typed_ast::TypedNode<zyntax_typed_ast::typed_ast::TypedExpression>,
        right_val: HirId,
    ) -> (HirId, HirId) {
        let literal = |node: &zyntax_typed_ast::typed_ast::TypedExpression| {
            matches!(
                node,
                zyntax_typed_ast::typed_ast::TypedExpression::Literal(
                    zyntax_typed_ast::typed_ast::TypedLiteral::Integer(_)
                )
            )
        };
        // The operand a shift moves by says nothing of the width it moves at.
        let shift = matches!(
            op,
            zyntax_typed_ast::BinaryOp::Shl | zyntax_typed_ast::BinaryOp::Shr
        );
        let adapted = match (literal(&left.node), literal(&right.node)) {
            (true, false) if shift => None,
            (true, false) => self.constant_narrowed_to(left_val, right_val),
            (false, true) => self.constant_narrowed_to(right_val, left_val),
            _ => None,
        };
        match adapted {
            Some(constant) if literal(&left.node) => (constant, right_val),
            Some(constant) => (left_val, constant),
            None => (left_val, right_val),
        }
    }

    /// `constant` rebuilt at the type of `beside`, when that is another
    /// integer no wider which holds its value.
    fn constant_narrowed_to(&mut self, constant: HirId, beside: HirId) -> Option<HirId> {
        let value = self.const_integer_index(constant)?;
        let from = self.function.values.get(&constant)?.ty.clone();
        let to = self.function.values.get(&beside)?.ty.clone();
        let (from_width, _) = Self::int_type_width_and_sign(&from)?;
        let (width, signed) = Self::int_type_width_and_sign(&to)?;
        if width > from_width || to == from {
            return None;
        }
        let magnitude = if signed { width - 1 } else { width };
        let least = if signed { -(1i128 << magnitude) } else { 0 };
        if value < least || value >= 1i128 << magnitude {
            return None;
        }
        let constant = self.translate_literal_with_type(
            &zyntax_typed_ast::typed_ast::TypedLiteral::Integer(value),
            &to,
        );
        Some(self.create_value(to, HirValueKind::Constant(constant)))
    }

    /// The type of integer arithmetic the frontend left untyped: that of
    /// its operands, when they agree on one. A node that only took a
    /// literal operand's provisional type counts as untyped.
    fn untyped_integer_result(
        &self,
        expr: &zyntax_typed_ast::TypedNode<zyntax_typed_ast::typed_ast::TypedExpression>,
        left: &zyntax_typed_ast::TypedNode<zyntax_typed_ast::typed_ast::TypedExpression>,
        left_val: HirId,
        right_val: HirId,
    ) -> Option<HirType> {
        let provisional = matches!(
            left.node,
            zyntax_typed_ast::typed_ast::TypedExpression::Literal(
                zyntax_typed_ast::typed_ast::TypedLiteral::Integer(_)
            )
        ) && expr.ty == left.ty;
        if !provisional && !matches!(expr.ty, Type::Any | Type::Unknown) {
            return None;
        }
        let ty = &self.function.values.get(&left_val)?.ty;
        Self::int_type_width_and_sign(ty)?;
        (*ty == self.function.values.get(&right_val)?.ty).then(|| ty.clone())
    }

    /// Compare against a `null` literal by variant rather than by value.
    ///
    /// `null` lowers to `Option`'s `None`, so the ordinary path compares
    /// two whole unions: a union carrying no payload against another
    /// carrying no payload, byte for byte, which answers false for two
    /// nulls that are the same absence. What the source asked is which
    /// variant the operand holds, so that is what is compared. A
    /// pointer-typed operand is compared against the zero address
    /// instead, which is the same question for a raw reference.
    ///
    /// Returns `None` unless one side is the literal, so no other
    /// comparison changes meaning. In particular `Some(1) == Some(2)`
    /// still takes the ordinary path rather than becoming a variant
    /// test that would call them equal.
    /// A struct body to read a layout out of, expanding it if the one
    /// on hand was left unexpanded by [`SsaBuilder::convert_fields_of`].
    ///
    /// Stopping a self-referential expansion leaves the inner mention of
    /// the type with no fields. That is the correct width for the
    /// pointer holding it and the wrong thing to compute an offset
    /// from, so a read through such a pointer expands the name once
    /// more here. The expansion terminates for the same reason the
    /// first one did: it stops when it reaches the type it started at.
    /// The declared field a lowered field index names: past the header
    /// word, for a type whose objects carry one.
    fn typed_field_index(&self, ty: &Type, hir_index: usize) -> Option<usize> {
        hir_index.checked_sub(self.header_descriptor(ty).is_some() as usize)
    }

    /// The descriptor global of `ty`'s objects, by name, when its objects
    /// carry the header word; see [`crate::object_header`].
    fn header_descriptor(&self, ty: &Type) -> Option<InternedString> {
        let def = match ty {
            Type::Named { id, .. } => self.type_registry.get_type_by_id(*id),
            Type::Unresolved(name) => self.type_registry.get_type_by_name(*name),
            _ => None,
        }?;
        crate::object_header::has_header(def)
            .then(|| InternedString::new_global(&crate::object_header::descriptor_name(def)))
    }

    /// The descriptor word to store in a new object: the global the
    /// module was given for its type, or 0 where it has none.
    fn read_descriptor(&mut self, block_id: HirId, descriptor: InternedString) -> HirId {
        let Some((ptr, ty)) = self.global_slot(descriptor) else {
            return self.create_value(
                HirType::I64,
                HirValueKind::Constant(crate::hir::HirConstant::I64(0)),
            );
        };
        let word = self.create_value(ty.clone(), HirValueKind::Instruction);
        self.add_instruction(
            block_id,
            HirInstruction::Load {
                result: word,
                ty,
                ptr,
                align: 8,
                volatile: false,
            },
        );
        word
    }

    /// Store `value`, of type `ty`, at byte `offset` of the object `base`,
    /// in the GEP-u8 / cast / store shape the reference lowering uses.
    fn store_at_offset(
        &mut self,
        block_id: HirId,
        base: HirId,
        offset: i64,
        value: HirId,
        ty: HirType,
    ) {
        let offset_id = self.create_value(
            HirType::I64,
            HirValueKind::Constant(crate::hir::HirConstant::I64(offset)),
        );
        let gep = self.create_value(
            HirType::Ptr(std::sync::Arc::new(HirType::U8)),
            HirValueKind::Instruction,
        );
        self.add_instruction(
            block_id,
            HirInstruction::GetElementPtr {
                result: gep,
                ty: HirType::U8,
                ptr: base,
                indices: vec![offset_id],
            },
        );
        let typed = self.create_value(
            HirType::Ptr(std::sync::Arc::new(ty.clone())),
            HirValueKind::Instruction,
        );
        self.add_instruction(
            block_id,
            HirInstruction::Cast {
                result: typed,
                ty: HirType::Ptr(std::sync::Arc::new(ty)),
                op: crate::hir::CastOp::Bitcast,
                operand: gep,
            },
        );
        self.add_instruction(
            block_id,
            HirInstruction::Store {
                value,
                ptr: typed,
                align: 8,
                volatile: false,
            },
        );
    }

    fn struct_body(&self, s: &crate::hir::HirStructType) -> crate::hir::HirStructType {
        if !s.fields.is_empty() {
            return s.clone();
        }
        let Some(name) = s.name else {
            return s.clone();
        };
        let Some(type_def) = self.type_registry.get_type_by_name(name) else {
            return s.clone();
        };
        crate::hir::HirStructType {
            name: Some(name),
            fields: self.convert_fields_of(type_def).into(),
            packed: s.packed,
        }
    }

    /// Whether an expression is the word `null`.
    ///
    /// `null_literal` is an atomic grammar rule with no action of its
    /// own, so the word arrives as a name rather than a literal; the
    /// resolver may also have rewritten it to the variant it names.
    /// Both spellings mean the same thing and it is reserved, so
    /// nothing else can be called it.
    fn is_null_expr(
        e: &zyntax_typed_ast::TypedNode<zyntax_typed_ast::typed_ast::TypedExpression>,
    ) -> bool {
        use zyntax_typed_ast::typed_ast::{TypedExpression, TypedLiteral};
        match &e.node {
            TypedExpression::Literal(TypedLiteral::Null) => true,
            TypedExpression::Variable(name) => name
                .resolve_global()
                .is_some_and(|n| n == "null" || n == "None"),
            _ => false,
        }
    }

    /// Translate an expression knowing the type it is going into.
    ///
    /// Only `null` reads differently for knowing: on its own it is an
    /// optional's absent variant, and stored into a pointer it is that
    /// pointer's zero. Writing the union into a pointer-shaped slot
    /// instead put a tag where an address belonged, which is what a
    /// self-referential node type does on every leaf it builds.
    fn translate_expecting(
        &mut self,
        block_id: HirId,
        expr: &zyntax_typed_ast::TypedNode<zyntax_typed_ast::typed_ast::TypedExpression>,
        expected: &HirType,
    ) -> CompilerResult<HirId> {
        if matches!(expected, HirType::Ptr(_)) && Self::is_null_expr(expr) {
            return Ok(self.create_value(
                expected.clone(),
                HirValueKind::Constant(crate::hir::HirConstant::I64(0)),
            ));
        }
        self.translate_expression(block_id, expr)
    }

    fn translate_null_comparison(
        &mut self,
        block_id: HirId,
        op: &zyntax_typed_ast::typed_ast::BinaryOp,
        left: &zyntax_typed_ast::TypedNode<zyntax_typed_ast::typed_ast::TypedExpression>,
        right: &zyntax_typed_ast::TypedNode<zyntax_typed_ast::typed_ast::TypedExpression>,
    ) -> CompilerResult<Option<HirId>> {
        use zyntax_typed_ast::typed_ast::{BinaryOp as FrontendOp, TypedExpression, TypedLiteral};

        let is_null = Self::is_null_expr;
        let operand = if is_null(right) {
            left
        } else if is_null(left) {
            right
        } else {
            return Ok(None);
        };
        // `null == null` has no operand to interrogate; the ordinary
        // path answers it and is not wrong about two identical literals.
        if is_null(operand) {
            return Ok(None);
        }

        // The operand may build control flow of its own (a conditional
        // value); what follows belongs where its evaluation ended.
        let started = block_id;
        let mut block_id = block_id;
        let value = self.translate_operand(&mut block_id, operand)?;
        let value_ty = self
            .function
            .values
            .get(&value)
            .map(|v| v.ty.clone())
            .unwrap_or(HirType::I64);

        // What is compared, and what it is compared against: a union
        // yields its discriminant against `None`'s, anything else is an
        // address against zero.
        let (subject, absent) = match &value_ty {
            HirType::Union(union_ty) => {
                let none = union_ty.variants.iter().find(|v| {
                    v.name
                        .resolve_global()
                        .is_some_and(|n| n == "None" || n == "Null")
                });
                // A union with no absent variant is not an optional, so
                // the question does not apply to it.
                let Some(none) = none else {
                    return Ok(None);
                };
                let disc_ty = (*union_ty.discriminant_type).clone();
                let extracted = self.create_value(disc_ty.clone(), HirValueKind::Instruction);
                self.add_instruction(
                    block_id,
                    HirInstruction::GetUnionDiscriminant {
                        result: extracted,
                        union_val: value,
                    },
                );
                let d = none.discriminant;
                let tag_const = match &disc_ty {
                    HirType::I8 => HirConstant::I8(d as i8),
                    HirType::I16 => HirConstant::I16(d as i16),
                    HirType::I32 => HirConstant::I32(d as i32),
                    HirType::I64 => HirConstant::I64(d as i64),
                    HirType::U8 => HirConstant::U8(d as u8),
                    HirType::U16 => HirConstant::U16(d as u16),
                    HirType::U32 => HirConstant::U32(d as u32),
                    HirType::U64 => HirConstant::U64(d),
                    _ => HirConstant::I32(d as i32),
                };
                let tag = self.create_value(disc_ty, HirValueKind::Constant(tag_const));
                (extracted, tag)
            }
            HirType::Ptr(_) => {
                let zero = self.create_value(
                    value_ty.clone(),
                    HirValueKind::Constant(HirConstant::I64(0)),
                );
                (value, zero)
            }
            _ => return Ok(None),
        };

        let result = self.create_value(HirType::Bool, HirValueKind::Instruction);
        self.add_instruction(
            block_id,
            HirInstruction::Binary {
                op: if matches!(op, FrontendOp::Eq) {
                    crate::hir::BinaryOp::Eq
                } else {
                    crate::hir::BinaryOp::Ne
                },
                result,
                ty: HirType::Bool,
                left: subject,
                right: absent,
            },
        );
        self.settle(started, block_id);
        Ok(Some(result))
    }

    /// Whether something in the program declares this expression's
    /// value dynamically typed, as opposed to the frontend having left
    /// it untyped.
    fn source_is_declared_any(
        &self,
        expr: &zyntax_typed_ast::TypedNode<zyntax_typed_ast::typed_ast::TypedExpression>,
    ) -> bool {
        use zyntax_typed_ast::typed_ast::TypedExpression;
        let declared = |ty: Option<&Type>| {
            ty.is_some_and(|t| crate::cast_classify::is_any_type(t, &self.type_registry))
        };
        match &expr.node {
            // A call carries its callee's declared return type.
            TypedExpression::Call(call) => match &call.callee.node {
                TypedExpression::Variable(name) => declared(self.function_return_types.get(name)),
                _ => false,
            },
            // A binding carries the type its declaration stated.
            TypedExpression::Variable(name) => declared(self.var_typed_ast_types.get(name)),
            // A field carries the type its struct declared for it. The
            // access itself is untyped, so without this a field declared
            // dynamic reads back as the address of its box.
            TypedExpression::Field(access) => {
                let object_ty = self.resolve_expr_type(&access.object);
                declared(self.declared_field_type(&object_ty, access.field).as_ref())
            }
            _ => false,
        }
    }

    /// The type a struct declared for one of its fields, by name.
    ///
    /// [`Self::get_field_typed_types`] answers the same question by
    /// index, which suits a lowered field read; a typed-AST access
    /// names the field instead.
    fn declared_field_type(
        &self,
        object_ty: &Type,
        field: zyntax_typed_ast::InternedString,
    ) -> Option<Type> {
        let type_def = match object_ty {
            Type::Named { id, .. } => self
                .type_registry
                .get_type_by_id(self.declaring_type_id(*id)),
            Type::Unresolved(name) => self.type_registry.get_type_by_name(*name),
            _ => None,
        }?;
        type_def
            .fields
            .iter()
            .find(|f| f.name == field)
            .map(|f| f.ty.clone())
    }

    /// The registry entry that actually declares `id`'s layout.
    ///
    /// A use site can register a placeholder under a name the program
    /// also declares, leaving two entries where only one has fields.
    /// Returns `id` unchanged unless it names a fieldless entry that a
    /// same-named entry with fields supersedes, so a type that is
    /// genuinely fieldless (an `extern struct`) is left alone.
    fn declaring_type_id(&self, id: zyntax_typed_ast::TypeId) -> zyntax_typed_ast::TypeId {
        let Some(def) = self.type_registry.get_type_by_id(id) else {
            return id;
        };
        if !def.fields.is_empty() {
            return id;
        }
        let Some(name) = def.name.resolve_global() else {
            return id;
        };
        self.type_registry
            .get_all_types()
            .find(|other| !other.fields.is_empty() && other.name.as_str() == Some(name.as_str()))
            .map(|other| other.id)
            .unwrap_or(id)
    }

    /// Byte width of a declared type's storage, for types the HIR
    /// carries behind a handle rather than by value. Reads the struct's
    /// fields out of the registry and sums their lowered widths, so it
    /// agrees with the layout the backend allocates.
    fn typed_ty_byte_size(&mut self, ty: &Type) -> Option<usize> {
        let field_types = match self.get_field_typed_types(ty) {
            Some(fields) if !fields.is_empty() => fields,
            // A name can reach the registry twice, once as the
            // placeholder a use site created and once as the
            // declaration itself. Only the declaration carries the
            // fields, so the layout comes from whichever entry has
            // them.
            _ => {
                let name = match ty {
                    Type::Named { id, .. } => self.type_registry.get_type_by_id(*id)?.name,
                    Type::Unresolved(name) => *name,
                    _ => return None,
                };
                let resolved = name.resolve_global()?;
                self.type_registry
                    .get_all_types()
                    .find(|def| {
                        !def.fields.is_empty() && def.name.as_str() == Some(resolved.as_str())
                    })
                    .map(|def| def.fields.iter().map(|f| f.ty.clone()).collect::<Vec<_>>())?
            }
        };
        if field_types.is_empty() {
            return None;
        }
        // The bytes of a reference object, header word included.
        let header = match ty {
            Type::Named { id, .. } => self.type_registry.get_type_by_id(*id),
            Type::Unresolved(name) => self.type_registry.get_type_by_name(*name),
            _ => None,
        }
        .is_some_and(crate::object_header::has_header);
        let mut fields: Vec<HirType> = Vec::new();
        if header {
            fields.push(crate::object_header::header_field());
        }
        fields.extend(field_types.iter().map(|t| self.convert_type(t)));
        Some(crate::object_header::field_layout(&fields).1 as usize)
    }

    /// Box the bytes behind `ptr` through `zyntax_box_opaque`, tagging
    /// the box with what the value is so the box stays self-describing.
    fn emit_box_opaque(
        &mut self,
        block_id: HirId,
        ptr: HirId,
        size: usize,
        value_ty: &HirType,
    ) -> Option<HirId> {
        if size == 0 {
            return None;
        }
        let tag = crate::zrtl::type_tag_for_hir_type(value_ty).0;
        let size_val = self.create_value(
            HirType::U32,
            HirValueKind::Constant(crate::hir::HirConstant::U32(size as u32)),
        );
        let tag_val = self.create_value(
            HirType::U32,
            HirValueKind::Constant(crate::hir::HirConstant::U32(tag)),
        );
        let boxed = self.create_value(HirType::I64, HirValueKind::Instruction);
        self.add_instruction(
            block_id,
            HirInstruction::Call {
                result: Some(boxed),
                callee: crate::hir::HirCallable::Symbol("zyntax_box_opaque".to_string()),
                args: vec![ptr, size_val, tag_val],
                type_args: vec![],
                const_args: vec![],
                is_tail: false,
            },
        );
        Some(boxed)
    }

    /// Low-level unbox emitter with a guard against double-unboxing.
    ///
    /// The typed-AST source type may say `Type::Any` while the HIR
    /// value has already been widened to its concrete form by an
    /// earlier coercion site (e.g. a let-binding with a concrete
    /// annotation that fired the unbox at field-load time). Without
    /// the guard, a second `zyntax_box_get_X` call would dereference
    /// a non-box value and produce garbage.
    ///
    /// Guard: the value's HIR type must look like a box pointer
    /// (`I64` / `U64` / `Ptr(_)`) for us to emit an unbox. If it has
    /// already been narrowed to a concrete scalar type, return `None`
    /// — the caller falls through and uses the value as-is.
    fn emit_unbox_from_any(
        &mut self,
        block_id: HirId,
        boxed_value: HirId,
        target_ty: &Type,
    ) -> Option<HirId> {
        let value_hir_ty = self
            .function
            .values
            .get(&boxed_value)
            .map(|v| v.ty.clone())?;
        if !matches!(value_hir_ty, HirType::I64 | HirType::U64 | HirType::Ptr(_)) {
            return None;
        }
        self.try_emit_any_downcast(block_id, boxed_value, target_ty)
    }

    /// Backward-compatible field-store helper. Routes through
    /// [`Self::emit_coercion`] with a synthetic `source_ty` derived
    /// from the value's HIR type — frontends storing into Any fields
    /// don't surface a typed-AST source so we infer one from the
    /// already-emitted HIR. Future call sites should prefer
    /// `emit_coercion` directly with the typed source.
    fn maybe_box_for_any_field(&mut self, block_id: HirId, value: HirId) -> HirId {
        // Synthesize a concrete typed source from the HIR shape so
        // the classifier picks UpcastBox. The exact concrete spelling
        // doesn't matter — only that it's NOT Any.
        use zyntax_typed_ast::PrimitiveType;
        let source_ty = match self.function.values.get(&value).map(|v| v.ty.clone()) {
            Some(HirType::I8) | Some(HirType::U8) | Some(HirType::Bool) => {
                Type::Primitive(PrimitiveType::Bool)
            }
            Some(HirType::I16) | Some(HirType::U16) | Some(HirType::I32) | Some(HirType::U32) => {
                Type::Primitive(PrimitiveType::I32)
            }
            Some(HirType::I64) | Some(HirType::U64) => Type::Primitive(PrimitiveType::I64),
            Some(HirType::F32) => Type::Primitive(PrimitiveType::F32),
            Some(HirType::F64) => Type::Primitive(PrimitiveType::F64),
            _ => return value,
        };
        self.emit_coercion(block_id, value, &source_ty, &Type::Any)
    }

    /// Backward-compatible field-load helper. Checks the *declared*
    /// field type (must be `Type::Any`) and the use-site type, then
    /// routes through [`Self::emit_coercion`].
    fn maybe_unbox_for_any_field(
        &mut self,
        block_id: HirId,
        boxed_value: HirId,
        object_ty: &Type,
        field_index: usize,
        use_site_ty: &Type,
    ) -> HirId {
        let field_is_any = self
            .typed_field_index(object_ty, field_index)
            .and_then(|i| self.get_field_typed_types(object_ty)?.get(i).cloned())
            .map(|t| matches!(t, Type::Any))
            .unwrap_or(false);
        if !field_is_any {
            return boxed_value;
        }
        self.emit_coercion(block_id, boxed_value, &Type::Any, use_site_ty)
    }

    /// Emit a `zyntax_box_get_X` call to downcast a `*mut DynamicBox`
    /// (HIR i64) to the requested concrete primitive type. Returns
    /// `Some(unboxed)` when the target type has a matching getter,
    /// `None` otherwise (caller falls through to whatever default
    /// it had). Used by [`Self::emit_unbox_from_any`] under the
    /// double-unbox guard.
    fn try_emit_any_downcast(
        &mut self,
        block_id: HirId,
        boxed_value: HirId,
        target_ty: &Type,
    ) -> Option<HirId> {
        use zyntax_typed_ast::PrimitiveType;
        let (symbol, result_hir_ty) = match target_ty {
            Type::Primitive(PrimitiveType::I8)
            | Type::Primitive(PrimitiveType::I16)
            | Type::Primitive(PrimitiveType::I32)
            | Type::Primitive(PrimitiveType::U8)
            | Type::Primitive(PrimitiveType::U16)
            | Type::Primitive(PrimitiveType::U32) => ("zyntax_box_get_i32", HirType::I32),
            Type::Primitive(PrimitiveType::I64) | Type::Primitive(PrimitiveType::U64) => {
                ("zyntax_box_get_i64", HirType::I64)
            }
            Type::Primitive(PrimitiveType::F32) => ("zyntax_box_get_f32", HirType::F32),
            Type::Primitive(PrimitiveType::F64) => ("zyntax_box_get_f64", HirType::F64),
            Type::Primitive(PrimitiveType::Bool) => ("zyntax_box_get_bool", HirType::Bool),
            // A struct comes back as the pointer to the bytes the box
            // holds, so reading a field is a read through it and no
            // copy is made on the way out.
            other => {
                let hir = self.convert_type(other);
                match hir {
                    HirType::Ptr(_) | HirType::Opaque(_) => ("zyntax_box_get_opaque", hir),
                    HirType::Struct(_) | HirType::Array(_, _) => (
                        "zyntax_box_get_opaque",
                        HirType::Ptr(std::sync::Arc::new(hir)),
                    ),
                    _ => return None,
                }
            }
        };
        let unboxed = self.create_value(result_hir_ty, HirValueKind::Instruction);
        self.add_instruction(
            block_id,
            HirInstruction::Call {
                result: Some(unboxed),
                callee: crate::hir::HirCallable::Symbol(symbol.to_string()),
                args: vec![boxed_value],
                type_args: vec![],
                const_args: vec![],
                is_tail: false,
            },
        );
        Some(unboxed)
    }

    /// Built-in method dispatch. Receivers whose type matches a
    /// registered `BuiltinClass` (see `builtin_class.rs`) route
    /// through that class's `dispatch` table instead of normal
    /// trait method resolution. Adding a new method to an existing
    /// built-in is one arm in that class's `dispatch`; adding a
    /// whole new built-in type is one `impl BuiltinClass` and one
    /// entry in `BuiltinRegistry::default_classes`. The SSA
    /// `MethodCall` handler stays unchanged.
    fn maybe_intercept_builtin_method_call(
        &mut self,
        block_id: HirId,
        receiver_expr: &zyntax_typed_ast::TypedNode<zyntax_typed_ast::typed_ast::TypedExpression>,
        receiver_type: &Type,
        method: zyntax_typed_ast::InternedString,
        args: &[zyntax_typed_ast::TypedNode<zyntax_typed_ast::typed_ast::TypedExpression>],
        result_ty: &Type,
    ) -> CompilerResult<Option<HirId>> {
        let method_name = match method.resolve_global() {
            Some(s) => s,
            None => return Ok(None),
        };

        // A `List<T>` spelled through the registry is the same type as
        // an unsized array of T; the classes see one spelling.
        let canonical = match receiver_type {
            Type::Named { id, type_args, .. }
                if self
                    .type_registry
                    .get_type_by_id(*id)
                    .and_then(|td| td.name.resolve_global())
                    .is_some_and(|n| n == "List")
                    && type_args.len() == 1 =>
            {
                Type::Array {
                    element_type: Box::new(type_args[0].clone()),
                    size: None,
                    nullability: zyntax_typed_ast::type_registry::NullabilityKind::NonNull,
                }
            }
            other => other.clone(),
        };

        // Clone the matching class out of the registry as an Arc —
        // its lifetime is independent of `self`, so the subsequent
        // `dispatch` call can take `&mut self` freely.
        let class = match self.builtin_registry.class_for(&canonical) {
            Some(c) => c,
            None => return Ok(None),
        };

        class.dispatch(
            self,
            block_id,
            method_name.as_str(),
            receiver_expr,
            &canonical,
            args,
            result_ty,
        )
    }

    /// Emit the HIR for `Fiber<T>::next() -> Option<T>`. The prelude
    /// impl's stub body never runs — this lowering replaces it with
    /// a `FiberResume` plus an inline decode of the packed FiberStep
    /// into the `Option<T>` enum variants (Some on Yielded, None on
    /// Done / Errored).
    pub(crate) fn emit_fiber_next(
        &mut self,
        block_id: HirId,
        receiver_expr: &zyntax_typed_ast::TypedNode<zyntax_typed_ast::typed_ast::TypedExpression>,
        result_ty: &Type,
    ) -> CompilerResult<HirId> {
        // Translate the receiver. After this, `receiver_val` holds
        // a `HirType::Fiber(_)` value — really an opaque i64 handle
        // wrapped in the HIR variant.
        let receiver_val = self.translate_expression(block_id, receiver_expr)?;

        // FiberResume(handle) -> packed i64. The `fiber` argument is
        // expected to be a pointer-shaped value at the HIR layer;
        // since `HirType::Fiber(_)` lowers to a pointer-sized
        // handle, the receiver value works directly.
        let step_val = self.create_value(HirType::I64, HirValueKind::Instruction);
        self.add_instruction(
            block_id,
            HirInstruction::FiberResume {
                result: step_val,
                ty: HirType::I64,
                fiber: receiver_val,
            },
        );

        // tag = step & 3
        let three_const = self.create_value(
            HirType::I64,
            HirValueKind::Constant(crate::hir::HirConstant::I64(3)),
        );
        let tag_val = self.create_value(HirType::I64, HirValueKind::Instruction);
        self.add_instruction(
            block_id,
            HirInstruction::Binary {
                op: crate::hir::BinaryOp::And,
                result: tag_val,
                ty: HirType::I64,
                left: step_val,
                right: three_const,
            },
        );

        // is_yielded = (tag == 0)
        let zero_const = self.create_value(
            HirType::I64,
            HirValueKind::Constant(crate::hir::HirConstant::I64(0)),
        );
        let is_yielded = self.create_value(HirType::Bool, HirValueKind::Instruction);
        self.add_instruction(
            block_id,
            HirInstruction::Binary {
                op: crate::hir::BinaryOp::Eq,
                result: is_yielded,
                ty: HirType::I64,
                left: tag_val,
                right: zero_const,
            },
        );

        // payload = step >> 2 (arithmetic shift preserves sign)
        let two_const = self.create_value(
            HirType::I64,
            HirValueKind::Constant(crate::hir::HirConstant::I64(2)),
        );
        let payload_val = self.create_value(HirType::I64, HirValueKind::Instruction);
        self.add_instruction(
            block_id,
            HirInstruction::Binary {
                op: crate::hir::BinaryOp::Shr,
                result: payload_val,
                ty: HirType::I64,
                left: step_val,
                right: two_const,
            },
        );

        // Build Some(payload) and None unconditionally, then Select
        // between them. Avoids splitting the basic block for a
        // 1-bit dispatch.
        let option_hir_ty = self.convert_type(result_ty);

        // `Type::Optional` -> `HirType::Union` convention from
        // `convert_type`: variant 0 = None, variant 1 = Some. The
        // discriminants embedded in the union descriptor are the
        // source of truth for `GetUnionDiscriminant` / pattern
        // dispatch, so we MUST match that ordering here. Earlier
        // versions of this emitter had Some=0/None=1 inverted,
        // causing `case Some(x)` to fire with `x = 0` (extracted
        // from the actually-None payload slot).
        let some_val = self.create_value(option_hir_ty.clone(), HirValueKind::Instruction);
        self.add_instruction(
            block_id,
            HirInstruction::CreateUnion {
                result: some_val,
                union_ty: option_hir_ty.clone(),
                variant_index: 1, // Some
                value: payload_val,
            },
        );

        // None has no payload — feed an i64 zero constant
        // (CreateUnion's `value` slot accepts any HirId, and an
        // empty-struct constant trips the Cranelift backend's
        // `value_map[value]` lookup since constants aren't always
        // pre-populated). i64(0) is well-supported.
        let unit_val = self.create_value(
            HirType::I64,
            HirValueKind::Constant(crate::hir::HirConstant::I64(0)),
        );
        let none_val = self.create_value(option_hir_ty.clone(), HirValueKind::Instruction);
        self.add_instruction(
            block_id,
            HirInstruction::CreateUnion {
                result: none_val,
                union_ty: option_hir_ty.clone(),
                variant_index: 0, // None
                value: unit_val,
            },
        );

        let result = self.create_value(option_hir_ty.clone(), HirValueKind::Instruction);
        self.add_instruction(
            block_id,
            HirInstruction::Select {
                result,
                ty: option_hir_ty,
                condition: is_yielded,
                true_val: some_val,
                false_val: none_val,
            },
        );

        Ok(result)
    }

    /// Emit the HIR for `Fiber<T>::cancel() -> ()`. The fiber is
    /// signalled to exit on its next yield point; subsequent
    /// `next()` calls return `None`. Returns an i64 constant 0 as
    /// the unit placeholder so the SSA result slot is well-typed.
    pub(crate) fn emit_fiber_cancel(
        &mut self,
        block_id: HirId,
        receiver_expr: &zyntax_typed_ast::TypedNode<zyntax_typed_ast::typed_ast::TypedExpression>,
    ) -> CompilerResult<HirId> {
        let receiver_val = self.translate_expression(block_id, receiver_expr)?;

        self.add_instruction(
            block_id,
            HirInstruction::FiberCancel {
                fiber: receiver_val,
            },
        );

        // Unit-typed placeholder. The HIR's `FiberCancel` returns
        // no value; downstream code reads `().` Use an i64(0)
        // constant — the convention `emit_fiber_next`'s None branch
        // already follows for the same reason (CreateUnion's
        // value-slot mismatch with `HirConstant::Struct(vec![])`).
        let unit_val = self.create_value(
            HirType::I64,
            HirValueKind::Constant(crate::hir::HirConstant::I64(0)),
        );
        Ok(unit_val)
    }

    /// Emit the HIR for `Fiber<T>::error() -> Option<FiberError<String>>`.
    /// Reads the per-fiber error slot (populated by the krio backend
    /// when `Fiber.abort` fires) and decodes the packed return:
    ///   * bit 0      — present flag
    ///   * bits 1-2   — variant tag (1 = Message, 2 = Custom)
    ///   * bits 3-63  — payload (string pointer / numeric code)
    ///
    /// MVP: `T` is hardwired to `String` at the decoder. Arbitrary
    /// `T` requires the per-fiber E inference pass — payload would
    /// still come through as i64 from the FFI, but the
    /// monomorphisation of `FiberError<T>` and the value
    /// reconstruction depends on knowing the fiber's source-function
    /// E. That's the next piece of work.
    pub(crate) fn emit_fiber_error(
        &mut self,
        block_id: HirId,
        receiver_expr: &zyntax_typed_ast::TypedNode<zyntax_typed_ast::typed_ast::TypedExpression>,
        _result_ty: &Type,
    ) -> CompilerResult<HirId> {
        let receiver_val = self.translate_expression(block_id, receiver_expr)?;

        // Call `krio_fiber_take_error(fiber) -> i64`. The result is
        // packed; bit 0 carries presence, bit 0=0 → None.
        let take_error_sym = self
            .arena
            .lock()
            .unwrap()
            .intern_string("krio_fiber_take_error");
        let packed_val = self.create_value(HirType::I64, HirValueKind::Instruction);
        self.add_instruction(
            block_id,
            HirInstruction::Call {
                result: Some(packed_val),
                callee: crate::hir::HirCallable::Symbol(
                    take_error_sym.resolve_global().unwrap_or_default(),
                ),
                args: vec![receiver_val],
                type_args: vec![],
                const_args: vec![],
                is_tail: false,
            },
        );

        // present = packed & 1
        let one_const = self.create_value(
            HirType::I64,
            HirValueKind::Constant(crate::hir::HirConstant::I64(1)),
        );
        let present_val = self.create_value(HirType::I64, HirValueKind::Instruction);
        self.add_instruction(
            block_id,
            HirInstruction::Binary {
                op: crate::hir::BinaryOp::And,
                result: present_val,
                ty: HirType::I64,
                left: packed_val,
                right: one_const,
            },
        );

        // is_present = (present == 1)
        let is_present = self.create_value(HirType::Bool, HirValueKind::Instruction);
        self.add_instruction(
            block_id,
            HirInstruction::Binary {
                op: crate::hir::BinaryOp::Eq,
                result: is_present,
                ty: HirType::I64,
                left: present_val,
                right: one_const,
            },
        );

        // payload = packed >> 3   (string pointer for Message variant)
        let three_const = self.create_value(
            HirType::I64,
            HirValueKind::Constant(crate::hir::HirConstant::I64(3)),
        );
        let payload_i64 = self.create_value(HirType::I64, HirValueKind::Instruction);
        self.add_instruction(
            block_id,
            HirInstruction::Binary {
                op: crate::hir::BinaryOp::Shr,
                result: payload_i64,
                ty: HirType::I64,
                left: packed_val,
                right: three_const,
            },
        );

        // Construct `FiberError<String>{ payload: <string-ptr> }`.
        // Strings round-trip as `HirType::Ptr(I8)` in the HIR
        // (same as the rest of the language's `String` lowering),
        // so the payload field's HIR type is `Ptr(I8)`.
        let string_hir = HirType::Ptr(std::sync::Arc::new(HirType::I8));
        let fiber_error_struct = self.arena.lock().unwrap().intern_string("FiberError");
        let payload_field = self.arena.lock().unwrap().intern_string("payload");
        let fiber_error_hir = HirType::Struct(crate::hir::HirStructType {
            name: Some(fiber_error_struct),
            fields: vec![string_hir.clone()].into(),
            packed: false,
        });
        let _ = payload_field; // field-name interning kept for clarity
        let _ = string_hir; // shadowed by the field type above

        // `Undef` aggregate + `InsertValue` per field — the same
        // pattern `TypedExpression::Struct` uses for ordinary
        // struct literals (no dedicated "create struct from
        // fields" HIR op exists).
        let fiber_error_undef = self.create_value(fiber_error_hir.clone(), HirValueKind::Undef);
        let fiber_error_val = self.create_value(fiber_error_hir.clone(), HirValueKind::Instruction);
        self.add_instruction(
            block_id,
            HirInstruction::InsertValue {
                result: fiber_error_val,
                ty: fiber_error_hir.clone(),
                aggregate: fiber_error_undef,
                value: payload_i64,
                indices: vec![0],
            },
        );

        // Wrap in Option<FiberError<String>>. Build the union type
        // directly here — the parser leaves `MethodCall`'s expr.ty
        // as Unit for built-in dispatch, so we can't rely on
        // result_ty (it would give HirType::Void). Some=variant 1,
        // None=variant 0 by the convention in `Type::Optional` →
        // `convert_type`.
        let option_hir = {
            use crate::hir::{HirUnionType, HirUnionVariant};
            let mut arena = self.arena.lock().unwrap();
            let none_name = arena.intern_string("None");
            let some_name = arena.intern_string("Some");
            drop(arena);
            HirType::Union(Box::new(HirUnionType {
                name: None,
                variants: vec![
                    HirUnionVariant {
                        name: none_name,
                        ty: HirType::Void,
                        discriminant: 0,
                    },
                    HirUnionVariant {
                        name: some_name,
                        ty: fiber_error_hir.clone(),
                        discriminant: 1,
                    },
                ],
                discriminant_type: Box::new(HirType::U32),
                is_c_union: false,
            }))
        };

        let some_val = self.create_value(option_hir.clone(), HirValueKind::Instruction);
        self.add_instruction(
            block_id,
            HirInstruction::CreateUnion {
                result: some_val,
                union_ty: option_hir.clone(),
                variant_index: 1, // Some
                value: fiber_error_val,
            },
        );

        let zero_const = self.create_value(
            HirType::I64,
            HirValueKind::Constant(crate::hir::HirConstant::I64(0)),
        );
        let none_val = self.create_value(option_hir.clone(), HirValueKind::Instruction);
        self.add_instruction(
            block_id,
            HirInstruction::CreateUnion {
                result: none_val,
                union_ty: option_hir.clone(),
                variant_index: 0, // None
                value: zero_const,
            },
        );

        let result = self.create_value(option_hir.clone(), HirValueKind::Instruction);
        self.add_instruction(
            block_id,
            HirInstruction::Select {
                result,
                ty: option_hir,
                condition: is_present,
                true_val: some_val,
                false_val: none_val,
            },
        );

        Ok(result)
    }

    // ────────────────────────────────────────────────────────────
    // First-class SIMD vector emitters
    //
    // Every method/operator/index against a value whose lowered type
    // is `HirType::Vector(elem, lanes)` routes here and emits an
    // inline vector instruction. No path falls back to an out-of-line
    // symbol call — the vocabulary is first-class in the IR and every
    // backend lowers it to native vector instructions.
    // ────────────────────────────────────────────────────────────

    /// Recover the `(vector_ty, element_ty, lanes)` layout of an SSA
    /// value, or `None` when the value is not a vector register.
    pub(crate) fn vector_layout_of(&self, value: HirId) -> Option<(HirType, HirType, u32)> {
        match self.function.values.get(&value).map(|v| v.ty.clone()) {
            Some(HirType::Vector(elem, lanes)) => {
                let vec_ty = HirType::Vector(elem.clone(), lanes);
                Some((vec_ty, *elem, lanes))
            }
            _ => None,
        }
    }

    /// Interpret an SSA value as a compile-time lane index. Lane
    /// selection is a static operand of `VectorExtractLane` /
    /// `VectorInsertLane`, so only constant indices are accepted.
    pub(crate) fn const_lane_index(&self, value: HirId) -> Option<u8> {
        match self.function.values.get(&value).map(|v| &v.kind) {
            Some(HirValueKind::Constant(c)) => match c {
                HirConstant::I8(n) => u8::try_from(*n).ok(),
                HirConstant::I16(n) => u8::try_from(*n).ok(),
                HirConstant::I32(n) => u8::try_from(*n).ok(),
                HirConstant::I64(n) => u8::try_from(*n).ok(),
                HirConstant::U8(n) => Some(*n),
                HirConstant::U16(n) => u8::try_from(*n).ok(),
                HirConstant::U32(n) => u8::try_from(*n).ok(),
                HirConstant::U64(n) => u8::try_from(*n).ok(),
                _ => None,
            },
            _ => None,
        }
    }

    fn const_integer_index(&self, value: HirId) -> Option<i128> {
        match self.function.values.get(&value).map(|v| &v.kind) {
            Some(HirValueKind::Constant(c)) => Some(match c {
                HirConstant::I8(n) => *n as i128,
                HirConstant::I16(n) => *n as i128,
                HirConstant::I32(n) => *n as i128,
                HirConstant::I64(n) => *n as i128,
                HirConstant::U8(n) => *n as i128,
                HirConstant::U16(n) => *n as i128,
                HirConstant::U32(n) => *n as i128,
                HirConstant::U64(n) => *n as i128,
                _ => return None,
            }),
            _ => None,
        }
    }

    /// Classify a scalar HIR type as `(is_float, bit_width, is_signed)`,
    /// or `None` for non-numeric types.
    /// `ty` when it names a float scalar, so a binary op can take its
    /// width from the operands rather than from what the typed AST
    /// inferred. Vectors are excluded: their width is the lane shape,
    /// which the op already carries.
    fn float_scalar(ty: Option<&HirType>) -> Option<&HirType> {
        match ty? {
            t @ (HirType::F32 | HirType::F64) => Some(t),
            _ => None,
        }
    }

    fn scalar_class(ty: &HirType) -> Option<(bool, u32, bool)> {
        Some(match ty {
            HirType::I8 => (false, 8, true),
            HirType::I16 => (false, 16, true),
            HirType::I32 => (false, 32, true),
            HirType::I64 => (false, 64, true),
            HirType::I128 => (false, 128, true),
            HirType::U8 => (false, 8, false),
            HirType::U16 => (false, 16, false),
            HirType::U32 => (false, 32, false),
            HirType::U64 => (false, 64, false),
            HirType::U128 => (false, 128, false),
            HirType::ISize => (false, crate::target_pointer_size() as u32 * 8, true),
            HirType::USize => (false, crate::target_pointer_size() as u32 * 8, false),
            HirType::F32 => (true, 32, false),
            HirType::F64 => (true, 64, false),
            _ => return None,
        })
    }

    /// Coerce a scalar value to `target` if it differs, emitting the
    /// appropriate numeric `Cast`. Lane scalars reach the vector
    /// emitters at whatever width the frontend inferred (e.g. a
    /// `1.0` literal is `F64`), but every backend's vector op requires
    /// the scalar to match the lane element type exactly — Cranelift's
    /// verifier rejects a mismatched `splat`/`insertlane`. Returns the
    /// original value unchanged when it already matches or is
    /// non-numeric.
    pub(crate) fn coerce_scalar_to(
        &mut self,
        block_id: HirId,
        value: HirId,
        target: &HirType,
    ) -> HirId {
        let src = match self.function.values.get(&value).map(|v| v.ty.clone()) {
            Some(t) => t,
            None => return value,
        };
        if &src == target {
            return value;
        }
        let address_sized = [&src, target]
            .iter()
            .any(|ty| matches!(ty, HirType::ISize | HirType::USize));
        let op = match (Self::scalar_class(&src), Self::scalar_class(target)) {
            (Some((true, sw, _)), Some((true, tw, _))) => {
                if sw > tw {
                    crate::hir::CastOp::FpTrunc
                } else if sw < tw {
                    crate::hir::CastOp::FpExt
                } else {
                    return value;
                }
            }
            (Some((false, sw, s_signed)), Some((false, tw, t_signed))) => {
                if sw > tw {
                    crate::hir::CastOp::Trunc
                } else if sw < tw {
                    if s_signed {
                        crate::hir::CastOp::SExt
                    } else {
                        crate::hir::CastOp::ZExt
                    }
                } else if s_signed != t_signed && !address_sized {
                    // Division, shifts and comparisons read the sign off
                    // the value's type, so the value takes the new one.
                    // An address does not: passes follow a pointer
                    // through the integer that holds it.
                    crate::hir::CastOp::Bitcast
                } else {
                    return value;
                }
            }
            (Some((false, _, s_signed)), Some((true, _, _))) => {
                if s_signed {
                    crate::hir::CastOp::SiToFp
                } else {
                    crate::hir::CastOp::UiToFp
                }
            }
            (Some((true, _, _)), Some((false, _, t_signed))) => {
                if t_signed {
                    crate::hir::CastOp::FpToSi
                } else {
                    crate::hir::CastOp::FpToUi
                }
            }
            _ => return value,
        };
        let result = self.create_value(target.clone(), HirValueKind::Instruction);
        self.add_instruction(
            block_id,
            HirInstruction::Cast {
                op,
                result,
                ty: target.clone(),
                operand: value,
            },
        );
        result
    }

    /// `vector.sum()` / horizontal reduction. The reduce op defaults
    /// to a lane-type-appropriate add (`FAdd` for float lanes, `Add`
    /// for integer lanes); callers pass `op_hint` to override.
    pub(crate) fn emit_vector_reduce(
        &mut self,
        block_id: HirId,
        receiver_expr: &zyntax_typed_ast::TypedNode<zyntax_typed_ast::typed_ast::TypedExpression>,
        op_hint: Option<crate::hir::BinaryOp>,
    ) -> CompilerResult<HirId> {
        let vector_val = self.translate_expression(block_id, receiver_expr)?;
        let (_, elem_ty, _) = self.vector_layout_of(vector_val).ok_or_else(|| {
            crate::CompilerError::Lowering(
                "horizontal reduction requires a vector receiver".to_string(),
            )
        })?;
        let is_float = matches!(elem_ty, HirType::F32 | HirType::F64);
        let op = op_hint.unwrap_or(if is_float {
            crate::hir::BinaryOp::FAdd
        } else {
            crate::hir::BinaryOp::Add
        });
        let result = self.create_value(elem_ty.clone(), HirValueKind::Instruction);
        self.add_instruction(
            block_id,
            HirInstruction::VectorHorizontalReduce {
                result,
                ty: elem_ty,
                vector: vector_val,
                op,
            },
        );
        Ok(result)
    }

    /// Scalar unary math method on a number (`x.sqrt()`, `x.abs()`) →
    /// a direct intrinsic call, so the hardware instruction is reached
    /// without a runtime call. Result keeps the receiver's type.
    fn scalar_const(&mut self, ty: &HirType, c: HirConstant) -> HirId {
        self.create_value(ty.clone(), HirValueKind::Constant(c))
    }

    fn scalar_one(&mut self, ty: &HirType) -> HirId {
        let c = match ty {
            HirType::I8 => HirConstant::I8(1),
            HirType::I16 => HirConstant::I16(1),
            HirType::I32 => HirConstant::I32(1),
            HirType::U8 => HirConstant::U8(1),
            HirType::U16 => HirConstant::U16(1),
            HirType::U32 => HirConstant::U32(1),
            HirType::U64 => HirConstant::U64(1),
            HirType::F32 => HirConstant::F32(1.0),
            HirType::F64 => HirConstant::F64(1.0),
            _ => HirConstant::I64(1),
        };
        self.scalar_const(ty, c)
    }

    /// A binary instruction performed at `ty`; comparisons produce a Bool.
    fn emit_bin(
        &mut self,
        block: HirId,
        op: crate::hir::BinaryOp,
        ty: &HirType,
        left: HirId,
        right: HirId,
    ) -> HirId {
        use crate::hir::BinaryOp as B;
        let result_ty = match op {
            B::Eq
            | B::Ne
            | B::Lt
            | B::Le
            | B::Gt
            | B::Ge
            | B::FEq
            | B::FNe
            | B::FLt
            | B::FLe
            | B::FGt
            | B::FGe => HirType::Bool,
            _ => ty.clone(),
        };
        let result = self.create_value(result_ty, HirValueKind::Instruction);
        self.add_instruction(
            block,
            HirInstruction::Binary {
                op,
                result,
                ty: ty.clone(),
                left,
                right,
            },
        );
        result
    }

    /// Whether a value of type `ty` is a scalar a select can pick.
    fn speculatable_scalar(ty: &Type) -> bool {
        use zyntax_typed_ast::PrimitiveType as P;
        matches!(
            ty,
            Type::Primitive(
                P::I8
                    | P::I16
                    | P::I32
                    | P::I64
                    | P::U8
                    | P::U16
                    | P::U32
                    | P::U64
                    | P::ISize
                    | P::USize
                    | P::F32
                    | P::F64
                    | P::Bool
            )
        )
    }

    /// Whether `expr` may be evaluated whether or not control would
    /// reach it: a scalar made of constants, variables, constant parts
    /// of tuple variables, non-trapping casts and non-trapping
    /// arithmetic and comparisons, in at most `budget` nodes. Such an
    /// expression creates no block, calls nothing, stores nothing and
    /// reads memory only through a variable's own slot.
    fn speculatable(
        &self,
        expr: &zyntax_typed_ast::TypedNode<zyntax_typed_ast::typed_ast::TypedExpression>,
        budget: &mut u32,
    ) -> bool {
        use zyntax_typed_ast::PrimitiveType as P;
        use zyntax_typed_ast::typed_ast::{
            BinaryOp as B, TypedExpression as E, TypedLiteral as L, UnaryOp as U,
        };
        if *budget == 0 || !Self::speculatable_scalar(&expr.ty) {
            return false;
        }
        *budget -= 1;
        let is_float = |ty: &Type| matches!(ty, Type::Primitive(P::F32 | P::F64));
        match &expr.node {
            E::Literal(lit) => matches!(lit, L::Integer(_) | L::Float(_) | L::Bool(_)),
            E::Variable(_) => true,
            E::Index(ix) => {
                matches!(ix.object.node, E::Variable(_))
                    && matches!(ix.index.node, E::Literal(L::Integer(_)))
                    && matches!(self.resolve_expr_type(&ix.object), Type::Tuple(_))
            }
            // A float converted to an integer may trap.
            E::Cast(c) => {
                (!is_float(&c.expr.ty) || is_float(&c.target_type))
                    && Self::speculatable_scalar(&c.target_type)
                    && self.speculatable(&c.expr, budget)
            }
            E::Binary(b) => {
                matches!(
                    b.op,
                    B::Add
                        | B::Sub
                        | B::Mul
                        | B::BitAnd
                        | B::BitOr
                        | B::BitXor
                        | B::Eq
                        | B::Ne
                        | B::Lt
                        | B::Le
                        | B::Gt
                        | B::Ge
                ) && self.speculatable(&b.left, budget)
                    && self.speculatable(&b.right, budget)
            }
            E::Unary(u) => {
                matches!(u.op, U::Minus | U::Not) && self.speculatable(&u.operand, budget)
            }
            E::If(i) => {
                self.speculatable(&i.condition, budget)
                    && self.speculatable(&i.then_branch, budget)
                    && self.speculatable(&i.else_branch, budget)
            }
            _ => false,
        }
    }

    fn emit_select(
        &mut self,
        block: HirId,
        condition: HirId,
        true_val: HirId,
        false_val: HirId,
        ty: &HirType,
    ) -> HirId {
        let result = self.create_value(ty.clone(), HirValueKind::Instruction);
        self.add_instruction(
            block,
            HirInstruction::Select {
                result,
                ty: ty.clone(),
                condition,
                true_val,
                false_val,
            },
        );
        result
    }

    fn emit_intrinsic(
        &mut self,
        block: HirId,
        intrinsic: crate::hir::Intrinsic,
        args: Vec<HirId>,
        ty: &HirType,
    ) -> HirId {
        let result = self.create_value(ty.clone(), HirValueKind::Instruction);
        self.add_instruction(
            block,
            HirInstruction::Call {
                result: Some(result),
                callee: crate::hir::HirCallable::Intrinsic(intrinsic),
                args: args.clone(),
                type_args: vec![],
                const_args: vec![],
                is_tail: false,
            },
        );
        for a in args {}
        result
    }

    /// Whether a truncating remainder must be corrected to carry the
    /// divisor's sign: it is nonzero and its sign differs from the
    /// divisor's. Shared by floor division and floor remainder.
    /// `log2(d)` when `v` is the integer constant `d`, a positive power
    /// of two.
    fn positive_power_of_two(&self, v: HirId) -> Option<u32> {
        let value = self.function.values.get(&v)?;
        let HirValueKind::Constant(c) = &value.kind else {
            return None;
        };
        let d: i128 = match c {
            HirConstant::I8(x) => *x as i128,
            HirConstant::I16(x) => *x as i128,
            HirConstant::I32(x) => *x as i128,
            HirConstant::I64(x) => *x as i128,
            HirConstant::ISize(x) => *x as i128,
            HirConstant::U8(x) => *x as i128,
            HirConstant::U16(x) => *x as i128,
            HirConstant::U32(x) => *x as i128,
            HirConstant::U64(x) => *x as i128,
            HirConstant::USize(x) => *x as i128,
            _ => return None,
        };
        (d > 0 && (d & (d - 1)) == 0).then(|| d.trailing_zeros())
    }

    /// The sign of an integer constant, when `v` is one.
    fn constant_sign(&self, v: HirId) -> Option<std::cmp::Ordering> {
        let value = self.function.values.get(&v)?;
        let HirValueKind::Constant(c) = &value.kind else {
            return None;
        };
        let d: i128 = match c {
            HirConstant::I8(x) => *x as i128,
            HirConstant::I16(x) => *x as i128,
            HirConstant::I32(x) => *x as i128,
            HirConstant::I64(x) => *x as i128,
            HirConstant::ISize(x) => *x as i128,
            HirConstant::U8(x) => *x as i128,
            HirConstant::U16(x) => *x as i128,
            HirConstant::U32(x) => *x as i128,
            HirConstant::U64(x) => *x as i128,
            HirConstant::USize(x) => *x as i128,
            _ => return None,
        };
        Some(d.cmp(&0))
    }

    fn floor_correction_needed(
        &mut self,
        block: HirId,
        rem: HirId,
        divisor: HirId,
        ty: &HirType,
    ) -> HirId {
        use crate::hir::BinaryOp as B;
        let float = matches!(ty, HirType::F32 | HirType::F64);
        let (ne, lt) = if float {
            (B::FNe, B::FLt)
        } else {
            (B::Ne, B::Lt)
        };
        let zero = self.scalar_const(ty, default_const_for(ty));
        // A divisor of known sign needs only the remainder's: a nonzero
        // remainder of the other sign, which is one compare.
        if !float {
            match self.constant_sign(divisor) {
                Some(std::cmp::Ordering::Greater) => {
                    return self.emit_bin(block, B::Lt, ty, rem, zero);
                }
                Some(std::cmp::Ordering::Less) => {
                    return self.emit_bin(block, B::Gt, ty, rem, zero);
                }
                _ => {}
            }
        }
        let nonzero = self.emit_bin(block, ne, ty, rem, zero);
        let rem_neg = self.emit_bin(block, lt, ty, rem, zero);
        let div_neg = self.emit_bin(block, lt, ty, divisor, zero);
        let differ = self.emit_bin(block, B::Xor, &HirType::Bool, rem_neg, div_neg);
        self.emit_bin(block, B::And, &HirType::Bool, nonzero, differ)
    }

    /// `FloorDiv`, `FloorRem` and `Pow` on scalars, as the operands'
    /// type decides. Floats go through the float ops and the `Floor`
    /// and `Pow` intrinsics; integers through truncating division
    /// corrected toward negative infinity, and square-and-multiply for
    /// a power. An integer beside a float is converted to the float,
    /// two integers of different width meet at the wider.
    fn emit_floor_or_pow(
        &mut self,
        block: &mut HirId,
        op: &zyntax_typed_ast::typed_ast::BinaryOp,
        left: HirId,
        right: HirId,
    ) -> HirId {
        use crate::hir::BinaryOp as B;
        use zyntax_typed_ast::typed_ast::BinaryOp as FrontendOp;

        let ty_of = |me: &Self, v: HirId| {
            me.function
                .values
                .get(&v)
                .map(|x| x.ty.clone())
                .unwrap_or(HirType::I64)
        };
        let (lt, rt) = (ty_of(self, left), ty_of(self, right));
        let float =
            matches!(lt, HirType::F32 | HirType::F64) || matches!(rt, HirType::F32 | HirType::F64);
        let (l, r, ty) = if float {
            // The `Pow` intrinsic is a double-precision `pow`.
            let wide = if matches!(op, FrontendOp::Pow)
                || matches!(lt, HirType::F64)
                || matches!(rt, HirType::F64)
            {
                HirType::F64
            } else {
                HirType::F32
            };
            let l = self.coerce_scalar_to(*block, left, &wide);
            let r = self.coerce_scalar_to(*block, right, &wide);
            (l, r, wide)
        } else {
            let (l, r) = self.normalize_int_binary_operands(*block, left, right);
            let ty = ty_of(self, l);
            (l, r, ty)
        };
        let b = *block;

        match (op, float) {
            (FrontendOp::FloorDiv, true) => {
                let q = self.emit_bin(b, B::FDiv, &ty, l, r);
                self.emit_intrinsic(b, crate::hir::Intrinsic::Floor, vec![q], &ty)
            }
            (FrontendOp::FloorRem, true) => {
                let rem = self.emit_bin(b, B::FRem, &ty, l, r);
                let fix = self.floor_correction_needed(b, rem, r, &ty);
                let shifted = self.emit_bin(b, B::FAdd, &ty, rem, r);
                self.emit_select(b, fix, shifted, rem, &ty)
            }
            (_, true) => self.emit_intrinsic(b, crate::hir::Intrinsic::Pow, vec![l, r], &ty),
            // Dividing by a positive power of two, flooring is what the
            // arithmetic shift does and the remainder is the low bits,
            // for either sign of the dividend.
            (FrontendOp::FloorDiv, false) if self.positive_power_of_two(r).is_some() => {
                let shift = self.positive_power_of_two(r).unwrap_or_default();
                let by = self.scalar_const(&ty, int_const_for(&ty, shift as i128));
                self.emit_bin(b, B::Shr, &ty, l, by)
            }
            (FrontendOp::FloorRem, false) if self.positive_power_of_two(r).is_some() => {
                let shift = self.positive_power_of_two(r).unwrap_or_default();
                let mask = self.scalar_const(&ty, int_const_for(&ty, (1i128 << shift) - 1));
                self.emit_bin(b, B::And, &ty, l, mask)
            }
            (FrontendOp::FloorDiv, false) => {
                let q = self.emit_bin(b, B::Div, &ty, l, r);
                let rem = self.emit_bin(b, B::Rem, &ty, l, r);
                let fix = self.floor_correction_needed(b, rem, r, &ty);
                let one = self.scalar_one(&ty);
                let q_less = self.emit_bin(b, B::Sub, &ty, q, one);
                self.emit_select(b, fix, q_less, q, &ty)
            }
            (FrontendOp::FloorRem, false) => {
                let rem = self.emit_bin(b, B::Rem, &ty, l, r);
                let fix = self.floor_correction_needed(b, rem, r, &ty);
                let shifted = self.emit_bin(b, B::Add, &ty, rem, r);
                self.emit_select(b, fix, shifted, rem, &ty)
            }
            (_, false) => self.emit_int_pow(block, l, r, &ty),
        }
    }

    /// `base ** exp` for integers by square-and-multiply, as a loop
    /// carved out of the current block; `block` is left at the loop's
    /// exit. A negative exponent yields 1: the integer result type has
    /// no room for the fraction a language might want there.
    fn emit_int_pow(&mut self, block: &mut HirId, base: HirId, exp: HirId, ty: &HirType) -> HirId {
        use crate::hir::BinaryOp as B;

        let pre = *block;
        let header = HirId::new();
        let body = HirId::new();
        let exit = HirId::new();
        for id in [header, body, exit] {
            self.function.blocks.insert(id, HirBlock::new(id));
            self.definitions.insert(id, IdMap::default());
        }

        let one = self.scalar_one(ty);
        let zero = self.scalar_const(ty, default_const_for(ty));

        // Loop-carried values: the accumulator, the running square and
        // what is left of the exponent.
        let acc = self.create_value(ty.clone(), HirValueKind::Instruction);
        let sq = self.create_value(ty.clone(), HirValueKind::Instruction);
        let rest = self.create_value(ty.clone(), HirValueKind::Instruction);

        let done = self.emit_bin(header, B::Le, ty, rest, zero);

        let bit = self.emit_bin(body, B::And, ty, rest, one);
        let odd = self.emit_bin(body, B::Ne, ty, bit, zero);
        let times = self.emit_bin(body, B::Mul, ty, acc, sq);
        let acc_next = self.emit_select(body, odd, times, acc, ty);
        let sq_next = self.emit_bin(body, B::Mul, ty, sq, sq);
        let rest_next = self.emit_bin(body, B::Shr, ty, rest, one);

        {
            let h = self.function.blocks.get_mut(&header).unwrap();
            h.phis.push(HirPhi {
                result: acc,
                ty: ty.clone(),
                incoming: vec![(one, pre), (acc_next, body)],
            });
            h.phis.push(HirPhi {
                result: sq,
                ty: ty.clone(),
                incoming: vec![(base, pre), (sq_next, body)],
            });
            h.phis.push(HirPhi {
                result: rest,
                ty: ty.clone(),
                incoming: vec![(exp, pre), (rest_next, body)],
            });
            h.predecessors = vec![pre, body];
            h.successors = vec![exit, body];
            self.term_dirty.push(header);
            h.terminator = HirTerminator::CondBranch {
                condition: done,
                true_target: exit,
                false_target: body,
            };
        }
        {
            let p = self.function.blocks.get_mut(&pre).unwrap();
            self.term_dirty.push(pre);
            p.terminator = HirTerminator::Branch { target: header };
            p.successors = vec![header];
        }
        {
            let bd = self.function.blocks.get_mut(&body).unwrap();
            bd.predecessors = vec![header];
            bd.successors = vec![header];
            self.term_dirty.push(body);
            bd.terminator = HirTerminator::Branch { target: header };
        }
        self.function.blocks.get_mut(&exit).unwrap().predecessors = vec![header];

        *block = exit;
        acc
    }

    // ─── Growable lists ─────────────────────────────────────────────
    //
    // A list value is the address of a `{ data, len, capacity }` header;
    // the elements sit in a separate heap block `data` points at. These
    // emit the operations that change the header, inline, with growth by
    // the allocator's realloc. Anything above them (bounds rules,
    // searching, sorting, printing) is written in the language.

    fn emit_load(&mut self, block: HirId, ptr: HirId, ty: HirType) -> HirId {
        let align = crate::value_layout::align_of_hir_ty(&ty) as u32;
        let result = self.create_value(ty.clone(), HirValueKind::Instruction);
        self.add_instruction(
            block,
            HirInstruction::Load {
                result,
                ty,
                ptr,
                align,
                volatile: false,
            },
        );
        result
    }

    fn emit_store(&mut self, block: HirId, ptr: HirId, value: HirId) {
        let align = self
            .function
            .values
            .get(&ptr)
            .and_then(|v| match &v.ty {
                HirType::Ptr(inner) => Some(crate::value_layout::align_of_hir_ty(inner) as u32),
                _ => None,
            })
            .unwrap_or(1);
        self.add_instruction(
            block,
            HirInstruction::Store {
                value,
                ptr,
                align,
                volatile: false,
            },
        );
    }

    /// `base + bytes`, as a pointer to `pointee`.
    fn emit_byte_gep(
        &mut self,
        block: HirId,
        base: HirId,
        bytes: HirId,
        pointee: HirType,
    ) -> HirId {
        let result = self.create_value(
            HirType::Ptr(std::sync::Arc::new(pointee)),
            HirValueKind::Instruction,
        );
        self.add_instruction(
            block,
            HirInstruction::GetElementPtr {
                result,
                ty: HirType::U8,
                ptr: base,
                indices: vec![bytes],
            },
        );
        result
    }

    /// `data + index * size_of(elem)`.
    fn emit_elem_gep(&mut self, block: HirId, data: HirId, index: HirId, elem: HirType) -> HirId {
        let result = self.create_value(
            HirType::Ptr(std::sync::Arc::new(elem.clone())),
            HirValueKind::Instruction,
        );
        self.add_instruction(
            block,
            HirInstruction::GetElementPtr {
                result,
                ty: HirType::Ptr(std::sync::Arc::new(elem)),
                ptr: data,
                indices: vec![index],
            },
        );
        result
    }

    fn i64_const(&mut self, v: i64) -> HirId {
        self.create_value(HirType::I64, HirValueKind::Constant(HirConstant::I64(v)))
    }

    fn list_field_ptr(&mut self, block: HirId, list: HirId, offset: i64) -> HirId {
        let off = self.i64_const(offset);
        self.emit_byte_gep(block, list, off, HirType::I64)
    }

    fn list_data(&mut self, block: HirId, list: HirId, elem: &HirType) -> HirId {
        self.emit_load(block, list, HirType::Ptr(std::sync::Arc::new(elem.clone())))
    }

    fn list_len(&mut self, block: HirId, list: HirId) -> HirId {
        let p = self.list_field_ptr(block, list, 8);
        self.emit_load(block, p, HirType::I64)
    }

    fn list_set_len(&mut self, block: HirId, list: HirId, len: HirId) {
        let p = self.list_field_ptr(block, list, 8);
        self.emit_store(block, p, len);
    }

    /// Zero the element slot at `slot`, one word at a time. A list's
    /// buffer is read to its capacity by the collector, so a slot the
    /// list no longer holds must name nothing. An element narrower
    /// than a word cannot hold a pointer and is left as it is.
    fn list_clear_slot(&mut self, block: HirId, slot: HirId, elem: &HirType) {
        let size = hir_ty_size(elem);
        if size < 8 {
            return;
        }
        let zero = self.i64_const(0);
        for word in 0..size / 8 {
            let off = self.i64_const((word * 8) as i64);
            let at = self.emit_byte_gep(block, slot, off, HirType::I64);
            self.emit_store(block, at, zero);
        }
    }

    /// Zero the vacated slots `[from, to)` of `data`, none when
    /// `to <= from`; see [`Self::list_clear_slot`].
    fn list_clear_slots(
        &mut self,
        block: HirId,
        data: HirId,
        from: HirId,
        to: HirId,
        elem: &HirType,
    ) {
        if hir_ty_size(elem) >= 8 {
            self.list_zero_slots(block, data, from, to, elem);
        }
    }

    /// Zero every byte of the slots `[from, to)` of `data`, none when
    /// `to <= from`, whatever the element's width: capacity a list has
    /// not yet written must not carry a previous occupant's words.
    fn list_zero_slots(
        &mut self,
        block: HirId,
        data: HirId,
        from: HirId,
        to: HirId,
        elem: &HirType,
    ) {
        use crate::hir::BinaryOp as B;
        let start = self.emit_elem_gep(block, data, from, elem.clone());
        let count = self.emit_bin(block, B::Sub, &HirType::I64, to, from);
        let zero = self.i64_const(0);
        let some = self.emit_bin(block, B::Gt, &HirType::I64, count, zero);
        let count = self.emit_select(block, some, count, zero, &HirType::I64);
        let size = self.i64_const(hir_ty_size(elem).max(1) as i64);
        let bytes = self.emit_bin(block, B::Mul, &HirType::I64, count, size);
        let byte = self.create_value(HirType::U8, HirValueKind::Constant(HirConstant::U8(0)));
        self.emit_intrinsic(
            block,
            crate::hir::Intrinsic::Memset,
            vec![start, byte, bytes],
            &HirType::Void,
        );
    }

    fn new_block(&mut self) -> HirId {
        let id = HirId::new();
        self.function.blocks.insert(id, HirBlock::new(id));
        self.definitions.insert(id, IdMap::default());
        id
    }

    fn branch(&mut self, from: HirId, to: HirId) {
        let b = self.function.blocks.get_mut(&from).unwrap();
        self.term_dirty.push(from);
        b.terminator = HirTerminator::Branch { target: to };
        b.successors = vec![to];
        self.function
            .blocks
            .get_mut(&to)
            .unwrap()
            .predecessors
            .push(from);
    }

    fn cond_branch(&mut self, from: HirId, condition: HirId, t: HirId, f: HirId) {
        let b = self.function.blocks.get_mut(&from).unwrap();
        self.term_dirty.push(from);
        b.terminator = HirTerminator::CondBranch {
            condition,
            true_target: t,
            false_target: f,
        };
        b.successors = vec![t, f];
        self.function
            .blocks
            .get_mut(&t)
            .unwrap()
            .predecessors
            .push(from);
        self.function
            .blocks
            .get_mut(&f)
            .unwrap()
            .predecessors
            .push(from);
    }

    /// Make room for `needed` elements, growing the block geometrically.
    /// The caller writes the slots below `filled` straight after; the
    /// growth zeroes the capacity it gains above them, which holds
    /// whatever the block held before. `block` is left after the growth
    /// branch.
    fn list_reserve(
        &mut self,
        block: &mut HirId,
        list: HirId,
        needed: HirId,
        filled: HirId,
        elem: &HirType,
    ) {
        use crate::hir::BinaryOp as B;
        let start = *block;
        let cap_ptr = self.list_field_ptr(start, list, 16);
        let cap = self.emit_load(start, cap_ptr, HirType::I64);
        let must_grow = self.emit_bin(start, B::Lt, &HirType::I64, cap, needed);
        let grow = self.new_block();
        let done = self.new_block();
        self.cond_branch(start, must_grow, grow, done);

        let two = self.i64_const(2);
        let doubled = self.emit_bin(grow, B::Mul, &HirType::I64, cap, two);
        let enough = self.emit_bin(grow, B::Ge, &HirType::I64, doubled, needed);
        let target = self.emit_select(grow, enough, doubled, needed, &HirType::I64);
        let four = self.i64_const(4);
        let small = self.emit_bin(grow, B::Lt, &HirType::I64, target, four);
        let new_cap = self.emit_select(grow, small, four, target, &HirType::I64);
        let size = self.i64_const(hir_ty_size(elem).max(1) as i64);
        let bytes = self.emit_bin(grow, B::Mul, &HirType::I64, new_cap, size);
        let data = self.list_data(grow, list, elem);
        let new_data = self.emit_intrinsic(
            grow,
            crate::hir::Intrinsic::Realloc,
            vec![data, bytes],
            &HirType::Ptr(std::sync::Arc::new(elem.clone())),
        );
        let past = self.emit_bin(grow, B::Gt, &HirType::I64, filled, cap);
        let from = self.emit_select(grow, past, filled, cap, &HirType::I64);
        self.list_zero_slots(grow, new_data, from, new_cap, elem);
        self.emit_store(grow, list, new_data);
        let cap_ptr = self.list_field_ptr(grow, list, 16);
        self.emit_store(grow, cap_ptr, new_cap);
        self.branch(grow, done);
        *block = done;
    }

    /// `list.len()`.
    pub(crate) fn emit_list_count(
        &mut self,
        block: HirId,
        receiver: &zyntax_typed_ast::TypedNode<zyntax_typed_ast::typed_ast::TypedExpression>,
    ) -> CompilerResult<HirId> {
        let mut cur = block;
        let list = self.translate_operand(&mut cur, receiver)?;
        let len = self.list_len(cur, list);
        self.settle(block, cur);
        Ok(len)
    }

    /// `list.push(x)`.
    pub(crate) fn emit_list_push(
        &mut self,
        block: HirId,
        receiver: &zyntax_typed_ast::TypedNode<zyntax_typed_ast::typed_ast::TypedExpression>,
        elem_ty: &Type,
        value: &zyntax_typed_ast::TypedNode<zyntax_typed_ast::typed_ast::TypedExpression>,
    ) -> CompilerResult<HirId> {
        use crate::hir::BinaryOp as B;
        let elem = self.element_storage_type(elem_ty);
        let mut cur = block;
        let list = self.translate_operand(&mut cur, receiver)?;
        let raw = self.translate_operand(&mut cur, value)?;
        let raw = self.coerce_for_transfer(cur, raw, value, elem_ty);
        let val = self.coerce_scalar_to(cur, raw, &elem);
        let len = self.list_len(cur, list);
        let one = self.i64_const(1);
        let needed = self.emit_bin(cur, B::Add, &HirType::I64, len, one);
        self.list_reserve(&mut cur, list, needed, needed, &elem);
        let data = self.list_data(cur, list, &elem);
        let slot = self.emit_elem_gep(cur, data, len, elem);
        self.emit_store(cur, slot, val);
        self.list_set_len(cur, list, needed);
        self.settle(block, cur);
        Ok(self.create_undef(HirType::Void))
    }

    /// `list.pop()`: the last element, which the list no longer holds.
    /// Emptiness is the caller's to check.
    pub(crate) fn emit_list_pop(
        &mut self,
        block: HirId,
        receiver: &zyntax_typed_ast::TypedNode<zyntax_typed_ast::typed_ast::TypedExpression>,
        elem_ty: &Type,
    ) -> CompilerResult<HirId> {
        use crate::hir::BinaryOp as B;
        let elem = self.element_storage_type(elem_ty);
        let mut cur = block;
        let list = self.translate_operand(&mut cur, receiver)?;
        let len = self.list_len(cur, list);
        let one = self.i64_const(1);
        let last = self.emit_bin(cur, B::Sub, &HirType::I64, len, one);
        let data = self.list_data(cur, list, &elem);
        let slot = self.emit_elem_gep(cur, data, last, elem.clone());
        let value = self.emit_load(cur, slot, elem.clone());
        self.list_clear_slot(cur, slot, &elem);
        self.list_set_len(cur, list, last);
        self.settle(block, cur);
        Ok(value)
    }

    /// `list.insert_at(i, x)` for `0 <= i <= len`, shifting the tail up.
    pub(crate) fn emit_list_insert_at(
        &mut self,
        block: HirId,
        receiver: &zyntax_typed_ast::TypedNode<zyntax_typed_ast::typed_ast::TypedExpression>,
        elem_ty: &Type,
        index: &zyntax_typed_ast::TypedNode<zyntax_typed_ast::typed_ast::TypedExpression>,
        value: &zyntax_typed_ast::TypedNode<zyntax_typed_ast::typed_ast::TypedExpression>,
    ) -> CompilerResult<HirId> {
        use crate::hir::BinaryOp as B;
        let elem = self.element_storage_type(elem_ty);
        let mut cur = block;
        let list = self.translate_operand(&mut cur, receiver)?;
        let idx = self.translate_operand(&mut cur, index)?;
        let idx = self.coerce_scalar_to(cur, idx, &HirType::I64);
        let raw = self.translate_operand(&mut cur, value)?;
        let raw = self.coerce_for_transfer(cur, raw, value, elem_ty);
        let val = self.coerce_scalar_to(cur, raw, &elem);
        let len = self.list_len(cur, list);
        let one = self.i64_const(1);
        let needed = self.emit_bin(cur, B::Add, &HirType::I64, len, one);
        self.list_reserve(&mut cur, list, needed, needed, &elem);
        let data = self.list_data(cur, list, &elem);
        let from = self.emit_elem_gep(cur, data, idx, elem.clone());
        let after = self.emit_bin(cur, B::Add, &HirType::I64, idx, one);
        let to = self.emit_elem_gep(cur, data, after, elem.clone());
        let count = self.emit_bin(cur, B::Sub, &HirType::I64, len, idx);
        let size = self.i64_const(hir_ty_size(&elem).max(1) as i64);
        let bytes = self.emit_bin(cur, B::Mul, &HirType::I64, count, size);
        self.emit_intrinsic(
            cur,
            crate::hir::Intrinsic::Memmove,
            vec![to, from, bytes],
            &HirType::Void,
        );
        self.emit_store(cur, from, val);
        self.list_set_len(cur, list, needed);
        self.settle(block, cur);
        Ok(self.create_undef(HirType::Void))
    }

    /// `list.remove_at(i)` for `0 <= i < len`: the element, with the
    /// tail shifted down over it.
    pub(crate) fn emit_list_remove_at(
        &mut self,
        block: HirId,
        receiver: &zyntax_typed_ast::TypedNode<zyntax_typed_ast::typed_ast::TypedExpression>,
        elem_ty: &Type,
        index: &zyntax_typed_ast::TypedNode<zyntax_typed_ast::typed_ast::TypedExpression>,
    ) -> CompilerResult<HirId> {
        use crate::hir::BinaryOp as B;
        let elem = self.element_storage_type(elem_ty);
        let mut cur = block;
        let list = self.translate_operand(&mut cur, receiver)?;
        let idx = self.translate_operand(&mut cur, index)?;
        let idx = self.coerce_scalar_to(cur, idx, &HirType::I64);
        let len = self.list_len(cur, list);
        let one = self.i64_const(1);
        let data = self.list_data(cur, list, &elem);
        let at = self.emit_elem_gep(cur, data, idx, elem.clone());
        let value = self.emit_load(cur, at, elem.clone());
        let after = self.emit_bin(cur, B::Add, &HirType::I64, idx, one);
        let from = self.emit_elem_gep(cur, data, after, elem.clone());
        let count = self.emit_bin(cur, B::Sub, &HirType::I64, len, after);
        let size = self.i64_const(hir_ty_size(&elem).max(1) as i64);
        let bytes = self.emit_bin(cur, B::Mul, &HirType::I64, count, size);
        self.emit_intrinsic(
            cur,
            crate::hir::Intrinsic::Memmove,
            vec![at, from, bytes],
            &HirType::Void,
        );
        let shorter = self.emit_bin(cur, B::Sub, &HirType::I64, len, one);
        let vacated = self.emit_elem_gep(cur, data, shorter, elem.clone());
        self.list_clear_slot(cur, vacated, &elem);
        self.list_set_len(cur, list, shorter);
        self.settle(block, cur);
        Ok(value)
    }

    /// `list.clear()`.
    pub(crate) fn emit_list_clear(
        &mut self,
        block: HirId,
        receiver: &zyntax_typed_ast::TypedNode<zyntax_typed_ast::typed_ast::TypedExpression>,
        elem_ty: &Type,
    ) -> CompilerResult<HirId> {
        let elem = self.element_storage_type(elem_ty);
        let mut cur = block;
        let list = self.translate_operand(&mut cur, receiver)?;
        let zero = self.i64_const(0);
        let len = self.list_len(cur, list);
        let data = self.list_data(cur, list, &elem);
        self.list_clear_slots(cur, data, zero, len, &elem);
        self.list_set_len(cur, list, zero);
        self.settle(block, cur);
        Ok(self.create_undef(HirType::Void))
    }

    /// `list.reserve(n)`: room for at least `n` elements in all.
    pub(crate) fn emit_list_reserve(
        &mut self,
        block: HirId,
        receiver: &zyntax_typed_ast::TypedNode<zyntax_typed_ast::typed_ast::TypedExpression>,
        elem_ty: &Type,
        wanted: &zyntax_typed_ast::TypedNode<zyntax_typed_ast::typed_ast::TypedExpression>,
    ) -> CompilerResult<HirId> {
        let elem = self.element_storage_type(elem_ty);
        let mut cur = block;
        let list = self.translate_operand(&mut cur, receiver)?;
        let n = self.translate_operand(&mut cur, wanted)?;
        let n = self.coerce_scalar_to(cur, n, &HirType::I64);
        let len = self.list_len(cur, list);
        self.list_reserve(&mut cur, list, n, len, &elem);
        self.settle(block, cur);
        Ok(self.create_undef(HirType::Void))
    }

    /// `xs.append_all(ys)`: every element of `ys` after those of `xs`,
    /// as one copy of the bytes.
    pub(crate) fn emit_list_append_all(
        &mut self,
        block: HirId,
        receiver: &zyntax_typed_ast::TypedNode<zyntax_typed_ast::typed_ast::TypedExpression>,
        elem_ty: &Type,
        other: &zyntax_typed_ast::TypedNode<zyntax_typed_ast::typed_ast::TypedExpression>,
    ) -> CompilerResult<HirId> {
        use crate::hir::BinaryOp as B;
        let elem = self.element_storage_type(elem_ty);
        let mut cur = block;
        let list = self.translate_operand(&mut cur, receiver)?;
        let ys = self.translate_operand(&mut cur, other)?;
        let len = self.list_len(cur, list);
        let more = self.list_len(cur, ys);
        let needed = self.emit_bin(cur, B::Add, &HirType::I64, len, more);
        self.list_reserve(&mut cur, list, needed, needed, &elem);
        let data = self.list_data(cur, list, &elem);
        let to = self.emit_elem_gep(cur, data, len, elem.clone());
        let from = self.list_data(cur, ys, &elem);
        let size = self.i64_const(hir_ty_size(&elem).max(1) as i64);
        let bytes = self.emit_bin(cur, B::Mul, &HirType::I64, more, size);
        self.emit_intrinsic(
            cur,
            crate::hir::Intrinsic::Memcpy,
            vec![to, from, bytes],
            &HirType::Void,
        );
        self.list_set_len(cur, list, needed);
        self.settle(block, cur);
        Ok(self.create_undef(HirType::Void))
    }

    /// `xs.append_range(ys, lo, hi)`: the elements of `ys` from `lo` up
    /// to `hi` after those of `xs`, as one copy of the bytes. The caller
    /// keeps `0 <= lo <= hi <= len(ys)`.
    pub(crate) fn emit_list_append_range(
        &mut self,
        block: HirId,
        receiver: &zyntax_typed_ast::TypedNode<zyntax_typed_ast::typed_ast::TypedExpression>,
        elem_ty: &Type,
        other: &zyntax_typed_ast::TypedNode<zyntax_typed_ast::typed_ast::TypedExpression>,
        lo: &zyntax_typed_ast::TypedNode<zyntax_typed_ast::typed_ast::TypedExpression>,
        hi: &zyntax_typed_ast::TypedNode<zyntax_typed_ast::typed_ast::TypedExpression>,
    ) -> CompilerResult<HirId> {
        use crate::hir::BinaryOp as B;
        let elem = self.element_storage_type(elem_ty);
        let mut cur = block;
        let list = self.translate_operand(&mut cur, receiver)?;
        let ys = self.translate_operand(&mut cur, other)?;
        let lo = self.translate_operand(&mut cur, lo)?;
        let lo = self.coerce_scalar_to(cur, lo, &HirType::I64);
        let hi = self.translate_operand(&mut cur, hi)?;
        let hi = self.coerce_scalar_to(cur, hi, &HirType::I64);
        let len = self.list_len(cur, list);
        let more = self.emit_bin(cur, B::Sub, &HirType::I64, hi, lo);
        let needed = self.emit_bin(cur, B::Add, &HirType::I64, len, more);
        self.list_reserve(&mut cur, list, needed, needed, &elem);
        // Read after the reserve: `ys` may be `xs`, whose storage moved.
        let data = self.list_data(cur, list, &elem);
        let to = self.emit_elem_gep(cur, data, len, elem.clone());
        let source = self.list_data(cur, ys, &elem);
        let from = self.emit_elem_gep(cur, source, lo, elem.clone());
        let size = self.i64_const(hir_ty_size(&elem).max(1) as i64);
        let bytes = self.emit_bin(cur, B::Mul, &HirType::I64, more, size);
        self.emit_intrinsic(
            cur,
            crate::hir::Intrinsic::Memcpy,
            vec![to, from, bytes],
            &HirType::Void,
        );
        self.list_set_len(cur, list, needed);
        self.settle(block, cur);
        Ok(self.create_undef(HirType::Void))
    }

    /// `list.resize_filled(n, byte)`: `n` elements, every byte of the
    /// ones past the old length set to `byte`.
    pub(crate) fn emit_list_resize_filled(
        &mut self,
        block: HirId,
        receiver: &zyntax_typed_ast::TypedNode<zyntax_typed_ast::typed_ast::TypedExpression>,
        elem_ty: &Type,
        wanted: &zyntax_typed_ast::TypedNode<zyntax_typed_ast::typed_ast::TypedExpression>,
        byte: &zyntax_typed_ast::TypedNode<zyntax_typed_ast::typed_ast::TypedExpression>,
    ) -> CompilerResult<HirId> {
        use crate::hir::BinaryOp as B;
        let elem = self.element_storage_type(elem_ty);
        let mut cur = block;
        let list = self.translate_operand(&mut cur, receiver)?;
        let n = self.translate_operand(&mut cur, wanted)?;
        let n = self.coerce_scalar_to(cur, n, &HirType::I64);
        let byte = self.translate_operand(&mut cur, byte)?;
        let byte = self.coerce_scalar_to(cur, byte, &HirType::U8);
        let len = self.list_len(cur, list);
        self.list_reserve(&mut cur, list, n, n, &elem);
        // Fill what the new length uncovers; a shorter length fills
        // nothing, the count being clamped at zero.
        let data = self.list_data(cur, list, &elem);
        let from = self.emit_elem_gep(cur, data, len, elem.clone());
        let added = self.emit_bin(cur, B::Sub, &HirType::I64, n, len);
        let zero = self.i64_const(0);
        let grows = self.emit_bin(cur, B::Gt, &HirType::I64, added, zero);
        let count = self.emit_select(cur, grows, added, zero, &HirType::I64);
        let size = self.i64_const(hir_ty_size(&elem).max(1) as i64);
        let bytes = self.emit_bin(cur, B::Mul, &HirType::I64, count, size);
        self.emit_intrinsic(
            cur,
            crate::hir::Intrinsic::Memset,
            vec![from, byte, bytes],
            &HirType::Void,
        );
        // A shorter length vacates the slots past it.
        self.list_clear_slots(cur, data, n, len, &elem);
        self.list_set_len(cur, list, n);
        self.settle(block, cur);
        Ok(self.create_undef(HirType::Void))
    }

    /// `list.truncate(n)`: keep the first `n` elements (`n <= len`).
    pub(crate) fn emit_list_truncate(
        &mut self,
        block: HirId,
        receiver: &zyntax_typed_ast::TypedNode<zyntax_typed_ast::typed_ast::TypedExpression>,
        elem_ty: &Type,
        wanted: &zyntax_typed_ast::TypedNode<zyntax_typed_ast::typed_ast::TypedExpression>,
    ) -> CompilerResult<HirId> {
        let elem = self.element_storage_type(elem_ty);
        let mut cur = block;
        let list = self.translate_operand(&mut cur, receiver)?;
        let n = self.translate_operand(&mut cur, wanted)?;
        let n = self.coerce_scalar_to(cur, n, &HirType::I64);
        let len = self.list_len(cur, list);
        let data = self.list_data(cur, list, &elem);
        self.list_clear_slots(cur, data, n, len, &elem);
        self.list_set_len(cur, list, n);
        self.settle(block, cur);
        Ok(self.create_undef(HirType::Void))
    }

    /// `[].with_capacity(n)`: a fresh, empty list whose buffer holds
    /// `n` elements, at least four. Slots past the fourth are left as the
    /// block held them: the caller writes the first `n` before anything
    /// else allocates.
    pub(crate) fn emit_list_with_capacity(
        &mut self,
        block: HirId,
        elem_ty: &Type,
        wanted: &zyntax_typed_ast::TypedNode<zyntax_typed_ast::typed_ast::TypedExpression>,
    ) -> CompilerResult<HirId> {
        use crate::hir::BinaryOp as B;
        let elem = self.element_storage_type(elem_ty);
        let mut cur = block;
        let n = self.translate_operand(&mut cur, wanted)?;
        let n = self.coerce_scalar_to(cur, n, &HirType::I64);
        let header_bytes = self.i64_const(24);
        let list_ty = HirType::Ptr(std::sync::Arc::new(list_header_type()));
        let list = self.emit_intrinsic(
            cur,
            crate::hir::Intrinsic::Malloc,
            vec![header_bytes],
            &list_ty,
        );
        let four = self.i64_const(4);
        let small = self.emit_bin(cur, B::Lt, &HirType::I64, n, four);
        let cap = self.emit_select(cur, small, four, n, &HirType::I64);
        let size = self.i64_const(hir_ty_size(&elem).max(1) as i64);
        let bytes = self.emit_bin(cur, B::Mul, &HirType::I64, cap, size);
        let data = self.emit_intrinsic(
            cur,
            crate::hir::Intrinsic::Malloc,
            vec![bytes],
            &HirType::Ptr(std::sync::Arc::new(elem.clone())),
        );
        let zero = self.i64_const(0);
        self.emit_store(cur, list, data);
        self.list_set_len(cur, list, zero);
        let cap_ptr = self.list_field_ptr(cur, list, 16);
        self.emit_store(cur, cap_ptr, cap);
        // The first four slots, the only ones not certain to be written
        // by the caller, are cleared at a size known here.
        let elem_size = hir_ty_size(&elem).max(1);
        for i in 0..4 {
            let off = self.i64_const((i * elem_size) as i64);
            let slot = self.emit_byte_gep(cur, data, off, elem.clone());
            self.list_clear_slot(cur, slot, &elem);
        }
        self.settle(block, cur);
        Ok(list)
    }

    /// A fresh, empty list with room for `capacity` elements, on the heap.
    pub(crate) fn emit_list_new(&mut self, block: HirId, elem_ty: &Type, capacity: HirId) -> HirId {
        use crate::hir::BinaryOp as B;
        let elem = self.element_storage_type(elem_ty);
        let header_bytes = self.i64_const(24);
        let list_ty = HirType::Ptr(std::sync::Arc::new(list_header_type()));
        let list = self.emit_intrinsic(
            block,
            crate::hir::Intrinsic::Malloc,
            vec![header_bytes],
            &list_ty,
        );
        let four = self.i64_const(4);
        let small = self.emit_bin(block, B::Lt, &HirType::I64, capacity, four);
        let cap = self.emit_select(block, small, four, capacity, &HirType::I64);
        let size = self.i64_const(hir_ty_size(&elem).max(1) as i64);
        let bytes = self.emit_bin(block, B::Mul, &HirType::I64, cap, size);
        let data = self.emit_intrinsic(
            block,
            crate::hir::Intrinsic::Malloc,
            vec![bytes],
            &HirType::Ptr(std::sync::Arc::new(elem.clone())),
        );
        let zero = self.i64_const(0);
        self.list_zero_slots(block, data, zero, cap, &elem);
        self.emit_store(block, list, data);
        self.list_set_len(block, list, zero);
        let cap_ptr = self.list_field_ptr(block, list, 16);
        self.emit_store(block, cap_ptr, cap);
        list
    }

    pub(crate) fn emit_scalar_unary_intrinsic(
        &mut self,
        block_id: HirId,
        receiver_expr: &zyntax_typed_ast::TypedNode<zyntax_typed_ast::typed_ast::TypedExpression>,
        intrinsic: crate::hir::Intrinsic,
    ) -> CompilerResult<HirId> {
        let operand = self.translate_expression(block_id, receiver_expr)?;
        let ty = self
            .function
            .values
            .get(&operand)
            .map(|v| v.ty.clone())
            .unwrap_or(HirType::F64);
        let result = self.create_value(ty, HirValueKind::Instruction);
        self.add_instruction(
            block_id,
            HirInstruction::Call {
                result: Some(result),
                callee: crate::hir::HirCallable::Intrinsic(intrinsic),
                args: vec![operand],
                type_args: vec![],
                const_args: vec![],
                is_tail: false,
            },
        );
        Ok(result)
    }

    /// Quantized dot-accumulate method `acc.dot_*(a, b)` → `VectorDot`
    /// (`result = acc + dot(a, b)`, `acc: i32x4`, `a`/`b: i8x16`). The
    /// `rhs_unsigned`/`rhs_i7` flags come from the method name and drive
    /// the `vpdpbusd` / `usdot` / `sdot` / `i32x4.dot` selection.
    pub(crate) fn emit_vector_dot(
        &mut self,
        block_id: HirId,
        acc_expr: &zyntax_typed_ast::TypedNode<zyntax_typed_ast::typed_ast::TypedExpression>,
        a_expr: &zyntax_typed_ast::TypedNode<zyntax_typed_ast::typed_ast::TypedExpression>,
        b_expr: &zyntax_typed_ast::TypedNode<zyntax_typed_ast::typed_ast::TypedExpression>,
        rhs_unsigned: bool,
        rhs_i7: bool,
    ) -> CompilerResult<HirId> {
        let acc = self.translate_expression(block_id, acc_expr)?;
        let a = self.translate_expression(block_id, a_expr)?;
        let b = self.translate_expression(block_id, b_expr)?;
        let acc_ty = self
            .vector_layout_of(acc)
            .map(|(vec_ty, _, _)| vec_ty)
            .or_else(|| self.function.values.get(&acc).map(|v| v.ty.clone()))
            .unwrap_or(HirType::Vector(Box::new(HirType::I32), 4));
        let result = self.create_value(acc_ty, HirValueKind::Instruction);
        self.add_instruction(
            block_id,
            HirInstruction::VectorDot {
                result,
                acc,
                a,
                b,
                rhs_i7,
                rhs_unsigned,
            },
        );
        Ok(result)
    }

    /// Fused multiply-add method `a.fma(b, c)` → `a * b + c` in one op.
    /// Emitted as `Intrinsic::Fma` (polymorphic over float lanes), lowered
    /// per backend to the hardware FMA.
    pub(crate) fn emit_vector_fma(
        &mut self,
        block_id: HirId,
        a_expr: &zyntax_typed_ast::TypedNode<zyntax_typed_ast::typed_ast::TypedExpression>,
        b_expr: &zyntax_typed_ast::TypedNode<zyntax_typed_ast::typed_ast::TypedExpression>,
        c_expr: &zyntax_typed_ast::TypedNode<zyntax_typed_ast::typed_ast::TypedExpression>,
    ) -> CompilerResult<HirId> {
        let a = self.translate_expression(block_id, a_expr)?;
        let b = self.translate_expression(block_id, b_expr)?;
        let c = self.translate_expression(block_id, c_expr)?;
        let ty = self
            .vector_layout_of(a)
            .map(|(vec_ty, _, _)| vec_ty)
            .or_else(|| self.function.values.get(&a).map(|v| v.ty.clone()))
            .unwrap_or(HirType::Vector(Box::new(HirType::F32), 4));
        let result = self.create_value(ty, HirValueKind::Instruction);
        self.add_instruction(
            block_id,
            HirInstruction::Call {
                result: Some(result),
                callee: crate::hir::HirCallable::Intrinsic(crate::hir::Intrinsic::Fma),
                args: vec![a, b, c],
                type_args: vec![],
                const_args: vec![],
                is_tail: false,
            },
        );
        Ok(result)
    }

    /// Memory intrinsics called as free functions from ZynML source,
    /// lowered directly to their HIR instruction (ML roadmap Phase 0.3):
    /// `alloc<T>(n)` → sized malloc, `vload_*`/`vstore_*` → vector
    /// load/store. Returns `Ok(Some(result))` when `name` matches,
    /// `Ok(None)` otherwise so the caller falls through to normal call
    /// resolution. (`free` goes through the intrinsic alias map; the
    /// vector-arithmetic ops are methods on the vector types.)
    ///
    /// These are the "@intrinsic tag → emitter" entries that need a
    /// dedicated instruction rather than an `Intrinsic` call (`fma` goes
    /// through `intrinsic_alias_map` instead). Every name here has a stub
    /// `def` in `prelude.zynml` whose body is never lowered — the call
    /// site is rewritten here so the fast instruction is optimizer-visible
    /// and reached without depending on the auto-vectorizer.
    ///
    ///   * `dot_u8i8(acc, a, b)` / `dot_i8i8` / `dot_u8i7` → `VectorDot`
    ///     (`acc: i32x4`, `a`/`b: i8x16` → `i32x4`; `result = acc + dot`).
    ///     The suffix picks the signed/unsigned + i7 encoding that drives
    ///     the `vpdpbusd` / `usdot` / `sdot` / `i32x4.dot` selection.
    ///   * `hreduce(v)` → `VectorHorizontalReduce` (vector → scalar sum).
    ///   * `vload(p)` → `VectorLoad` (result vector type = call return type).
    ///   * `vstore(p, v)` → `VectorStore` (no result).
    pub(crate) fn try_emit_simd_intrinsic(
        &mut self,
        block_id: HirId,
        name: &str,
        args: &[zyntax_typed_ast::TypedNode<zyntax_typed_ast::typed_ast::TypedExpression>],
        _result_ty: &Type,
    ) -> CompilerResult<Option<HirId>> {
        let arity_err = |n: usize| {
            crate::CompilerError::Lowering(format!(
                "SIMD intrinsic `{name}` expects {n} argument(s), got {}",
                args.len()
            ))
        };

        match name {
            // Typed heap allocation `alloc_<T>(n)`: malloc `n * sizeof(T)`
            // bytes, typed as `Ptr<T>` from the call's declared return type
            // (ML roadmap Phase 0.3). malloc's default alignment (>= 16
            // bytes on 64-bit) covers 128-bit SIMD.
            _ if name.starts_with("alloc") => {
                if args.is_empty() || args.len() > 2 {
                    return Err(arity_err(1));
                }
                let n = self.translate_expression(block_id, &args[0])?;
                if args.len() == 2 {
                    // Evaluate `align` for its (currently no) effect so the
                    // arg isn't silently dropped from the IR shape.
                    let _ = self.translate_expression(block_id, &args[1])?;
                }
                // The element type is named in the intrinsic (`alloc_i8`),
                // so the pointer type is unambiguous without relying on
                // return-type inference through the generic stub.
                let elem = name
                    .strip_prefix("alloc_")
                    .and_then(scalar_hir_type)
                    .ok_or_else(|| {
                        crate::CompilerError::Lowering(format!(
                            "`{name}` is not a known typed allocation (expected e.g. `alloc_i8`)"
                        ))
                    })?;
                let ptr_ty = HirType::Ptr(std::sync::Arc::new(elem.clone()));
                let elem_size = hir_ty_size(&elem) as i64;
                let size_const = self.create_value(
                    HirType::I64,
                    HirValueKind::Constant(crate::hir::HirConstant::I64(elem_size)),
                );
                let byte_count = self.create_value(HirType::I64, HirValueKind::Instruction);
                self.add_instruction(
                    block_id,
                    HirInstruction::Binary {
                        op: crate::hir::BinaryOp::Mul,
                        result: byte_count,
                        ty: HirType::I64,
                        left: n,
                        right: size_const,
                    },
                );
                let result = self.create_value(ptr_ty, HirValueKind::Instruction);
                self.add_instruction(
                    block_id,
                    HirInstruction::Call {
                        result: Some(result),
                        callee: crate::hir::HirCallable::Intrinsic(crate::hir::Intrinsic::Malloc),
                        args: vec![byte_count],
                        type_args: vec![],
                        const_args: vec![],
                        is_tail: false,
                    },
                );
                Ok(Some(result))
            }
            // `vload_<vec>(p)` — aligned/unaligned SIMD load. The result
            // vector type is named in the intrinsic (`vload_i8x16`).
            _ if name.starts_with("vload_") => {
                if args.len() != 1 {
                    return Err(arity_err(1));
                }
                let ptr = self.translate_expression(block_id, &args[0])?;
                let vec_ty = name
                    .strip_prefix("vload_")
                    .and_then(simd_alias_hir_type)
                    .ok_or_else(|| {
                        crate::CompilerError::Lowering(format!(
                            "`{name}` is not a known vector load (expected e.g. `vload_i8x16`)"
                        ))
                    })?;
                let result = self.create_value(vec_ty.clone(), HirValueKind::Instruction);
                self.add_instruction(
                    block_id,
                    HirInstruction::VectorLoad {
                        result,
                        ty: vec_ty,
                        ptr,
                        // Unaligned by default (align = 1) so an arbitrary
                        // caller buffer never faults; the aligned-alloc path
                        // (Phase 0.3) can introduce an aligned variant.
                        align: 1,
                    },
                );
                Ok(Some(result))
            }
            _ if name.starts_with("vstore") => {
                if args.len() != 2 {
                    return Err(arity_err(2));
                }
                let ptr = self.translate_expression(block_id, &args[0])?;
                let value = self.translate_expression(block_id, &args[1])?;
                self.add_instruction(
                    block_id,
                    HirInstruction::VectorStore {
                        value,
                        ptr,
                        align: 1,
                    },
                );
                // `vstore` yields no value; hand back a Void placeholder for
                // the expression slot (statement position discards it).
                let unit = self.create_value(HirType::Void, HirValueKind::Undef);
                Ok(Some(unit))
            }
            _ => Ok(None),
        }
    }

    /// Element-wise SIMD unary op (`sqrt`/`abs`/`neg`/`ceil`/`floor`/
    /// `trunc`/`round`).
    pub(crate) fn emit_vector_unary(
        &mut self,
        block_id: HirId,
        receiver_expr: &zyntax_typed_ast::TypedNode<zyntax_typed_ast::typed_ast::TypedExpression>,
        kind: crate::hir::VectorUnaryKind,
    ) -> CompilerResult<HirId> {
        let operand = self.translate_expression(block_id, receiver_expr)?;
        let (vec_ty, _, _) = self.vector_layout_of(operand).ok_or_else(|| {
            crate::CompilerError::Lowering("unary op requires a vector receiver".to_string())
        })?;
        let result = self.create_value(vec_ty.clone(), HirValueKind::Instruction);
        self.add_instruction(
            block_id,
            HirInstruction::VectorUnaryOp {
                result,
                ty: vec_ty,
                op: kind,
                operand,
            },
        );
        Ok(result)
    }

    /// Element-wise SIMD min/max: `a.min(b)` / `a.max(b)`.
    pub(crate) fn emit_vector_minmax(
        &mut self,
        block_id: HirId,
        receiver_expr: &zyntax_typed_ast::TypedNode<zyntax_typed_ast::typed_ast::TypedExpression>,
        other_expr: &zyntax_typed_ast::TypedNode<zyntax_typed_ast::typed_ast::TypedExpression>,
        kind: crate::hir::VectorMinMaxKind,
    ) -> CompilerResult<HirId> {
        let left = self.translate_expression(block_id, receiver_expr)?;
        let right = self.translate_expression(block_id, other_expr)?;
        let (vec_ty, _, _) = self.vector_layout_of(left).ok_or_else(|| {
            crate::CompilerError::Lowering("min/max requires a vector receiver".to_string())
        })?;
        let result = self.create_value(vec_ty.clone(), HirValueKind::Instruction);
        self.add_instruction(
            block_id,
            HirInstruction::VectorMinMax {
                result,
                ty: vec_ty,
                op: kind,
                left,
                right,
            },
        );
        Ok(result)
    }

    /// Extract a single scalar lane from an already-lowered vector
    /// value. The lane index is a static operand.
    pub(crate) fn emit_vector_extract_lane(
        &mut self,
        block_id: HirId,
        vector_val: HirId,
        lane: u8,
    ) -> CompilerResult<HirId> {
        let (_, elem_ty, _) = self.vector_layout_of(vector_val).ok_or_else(|| {
            crate::CompilerError::Lowering("lane extract requires a vector value".to_string())
        })?;
        let result = self.create_value(elem_ty.clone(), HirValueKind::Instruction);
        self.add_instruction(
            block_id,
            HirInstruction::VectorExtractLane {
                result,
                ty: elem_ty,
                vector: vector_val,
                lane,
            },
        );
        Ok(result)
    }

    /// Insert a scalar into a static lane: `v.insert(i, x)`.
    pub(crate) fn emit_vector_insert_lane(
        &mut self,
        block_id: HirId,
        receiver_expr: &zyntax_typed_ast::TypedNode<zyntax_typed_ast::typed_ast::TypedExpression>,
        lane_expr: &zyntax_typed_ast::TypedNode<zyntax_typed_ast::typed_ast::TypedExpression>,
        scalar_expr: &zyntax_typed_ast::TypedNode<zyntax_typed_ast::typed_ast::TypedExpression>,
    ) -> CompilerResult<HirId> {
        let vector_val = self.translate_expression(block_id, receiver_expr)?;
        let (vec_ty, elem_ty, _) = self.vector_layout_of(vector_val).ok_or_else(|| {
            crate::CompilerError::Lowering("lane insert requires a vector receiver".to_string())
        })?;
        let lane_val = self.translate_expression(block_id, lane_expr)?;
        let lane = self.const_lane_index(lane_val).ok_or_else(|| {
            crate::CompilerError::Lowering("lane index must be a constant".to_string())
        })?;
        let scalar = self.translate_expression(block_id, scalar_expr)?;
        let scalar = self.coerce_scalar_to(block_id, scalar, &elem_ty);
        let result = self.create_value(vec_ty.clone(), HirValueKind::Instruction);
        self.add_instruction(
            block_id,
            HirInstruction::VectorInsertLane {
                result,
                ty: vec_ty,
                vector: vector_val,
                scalar,
                lane,
            },
        );
        Ok(result)
    }

    /// Broadcast a scalar across every lane, producing `vec_ty`.
    pub(crate) fn emit_vector_splat(
        &mut self,
        block_id: HirId,
        scalar: HirId,
        vec_ty: HirType,
    ) -> CompilerResult<HirId> {
        // The broadcast scalar must match the lane element type exactly.
        let scalar = if let HirType::Vector(elem, _) = &vec_ty {
            let elem = (**elem).clone();
            // A literal argument can pick up the constructor's *vector*
            // result type from inference — `i32x4::splat(0)` types the `0`
            // as `i32x4`. Left alone that emits a vector-typed integer
            // constant, which is not a legal constant shape. Retype the
            // literal to the lane type before coercion; only constants are
            // touched, so no computed value is disturbed.
            if let Some(v) = self.function.values.get_mut(&scalar) {
                if matches!(v.ty, HirType::Vector(_, _))
                    && matches!(v.kind, HirValueKind::Constant(_))
                {
                    v.ty = elem.clone();
                }
            }
            self.coerce_scalar_to(block_id, scalar, &elem)
        } else {
            scalar
        };
        let result = self.create_value(vec_ty.clone(), HirValueKind::Instruction);
        self.add_instruction(
            block_id,
            HirInstruction::VectorSplat {
                result,
                ty: vec_ty,
                scalar,
            },
        );
        Ok(result)
    }

    /// Element-wise SIMD arithmetic for `a <op> b` when at least one
    /// operand is a vector register. A scalar operand is broadcast
    /// across the vector shape (splat) so `v * s` and `s + v` work.
    /// Returns `Ok(None)` for operators with no element-wise vector
    /// encoding (comparisons, bitwise, shifts) so the caller falls
    /// back to its scalar path.
    pub(crate) fn emit_vector_binary(
        &mut self,
        block_id: HirId,
        op: &zyntax_typed_ast::typed_ast::BinaryOp,
        mut left: HirId,
        mut right: HirId,
    ) -> CompilerResult<Option<HirId>> {
        use zyntax_typed_ast::typed_ast::BinaryOp as FOp;

        // Take the vector layout from whichever operand is a vector.
        let vec_ty = match self
            .vector_layout_of(left)
            .or_else(|| self.vector_layout_of(right))
        {
            Some((t, _, _)) => t,
            None => return Ok(None),
        };
        let elem_is_float = matches!(
            &vec_ty,
            HirType::Vector(elem, _) if matches!(**elem, HirType::F32 | HirType::F64)
        );

        let hir_op = match op {
            FOp::Add if elem_is_float => crate::hir::BinaryOp::FAdd,
            FOp::Add => crate::hir::BinaryOp::Add,
            FOp::Sub if elem_is_float => crate::hir::BinaryOp::FSub,
            FOp::Sub => crate::hir::BinaryOp::Sub,
            FOp::Mul if elem_is_float => crate::hir::BinaryOp::FMul,
            FOp::Mul => crate::hir::BinaryOp::Mul,
            FOp::Div if elem_is_float => crate::hir::BinaryOp::FDiv,
            FOp::Div => crate::hir::BinaryOp::Div,
            FOp::Rem if elem_is_float => crate::hir::BinaryOp::FRem,
            FOp::Rem => crate::hir::BinaryOp::Rem,
            _ => return Ok(None),
        };

        // Broadcast a scalar operand to the vector shape.
        if self.vector_layout_of(left).is_none() {
            left = self.emit_vector_splat(block_id, left, vec_ty.clone())?;
        }
        if self.vector_layout_of(right).is_none() {
            right = self.emit_vector_splat(block_id, right, vec_ty.clone())?;
        }

        let result = self.create_value(vec_ty.clone(), HirValueKind::Instruction);
        self.add_instruction(
            block_id,
            HirInstruction::Binary {
                op: hir_op,
                result,
                ty: vec_ty,
                left,
                right,
            },
        );
        Ok(Some(result))
    }

    /// Split an associated-call callee into `(type_name, member_name)`.
    ///
    /// `Type::member(..)` reaches the SSA builder either as a two-segment
    /// `Path` (unresolved) or, once an earlier resolve pass has mangled
    /// it, as a `$`-joined `Variable` (`Type$member` / `$Type$member`).
    /// Both spellings collapse to the same pair here so vector
    /// constructors are recognised regardless of pass ordering.
    fn associated_call_parts(
        callee: &zyntax_typed_ast::typed_ast::TypedExpression,
    ) -> Option<(String, String)> {
        match callee {
            TypedExpression::Path(path) if path.segments.len() == 2 => Some((
                path.segments[0].resolve_global()?,
                path.segments[1].resolve_global()?,
            )),
            TypedExpression::Variable(name) => {
                let raw = name.resolve_global()?;
                let parts: Vec<&str> = raw.split('$').filter(|s| !s.is_empty()).collect();
                if parts.len() == 2 {
                    Some((parts[0].to_string(), parts[1].to_string()))
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    /// Parse a `<prim>x<lanes>` SIMD alias (`f32x4`, `i8x16`, …) into its
    /// element type and lane count. Returns `None` for any name that is
    /// not structurally a vector alias, so ordinary associated calls
    /// (`Tensor::zeros`, `Linear::new`) are never mistaken for one.
    fn parse_simd_alias(name: &str) -> Option<(HirType, u32)> {
        let (prefix, lanes_str) = name.split_once('x')?;
        let lanes: u32 = lanes_str.parse().ok()?;
        if lanes == 0 {
            return None;
        }
        let elem = match prefix {
            "i8" => HirType::I8,
            "i16" => HirType::I16,
            "i32" => HirType::I32,
            "i64" => HirType::I64,
            "u8" => HirType::U8,
            "u16" => HirType::U16,
            "u32" => HirType::U32,
            "u64" => HirType::U64,
            "f32" => HirType::F32,
            "f64" => HirType::F64,
            _ => return None,
        };
        Some((elem, lanes))
    }

    /// Emit an inline first-class SIMD constructor. `splat(x)` broadcasts
    /// a scalar; `new(a, b, …)` / `of(a, b, …)` builds a full-lane literal
    /// (splat lane 0, then insert the rest). Returns `Ok(None)` for an
    /// unrecognised member so the caller falls back to normal call
    /// resolution.
    pub(crate) fn emit_vector_constructor(
        &mut self,
        block_id: HirId,
        elem_ty: &HirType,
        lanes: u32,
        member: &str,
        args: &[zyntax_typed_ast::TypedNode<zyntax_typed_ast::typed_ast::TypedExpression>],
    ) -> CompilerResult<Option<HirId>> {
        let vec_ty = HirType::Vector(Box::new(elem_ty.clone()), lanes);
        match member {
            "splat" => {
                let scalar_expr = args.first().ok_or_else(|| {
                    crate::CompilerError::Lowering("splat requires one scalar argument".to_string())
                })?;
                let scalar = self.translate_expression(block_id, scalar_expr)?;
                self.emit_vector_splat(block_id, scalar, vec_ty).map(Some)
            }
            "new" | "of" => {
                if args.len() != lanes as usize {
                    return Err(crate::CompilerError::Lowering(format!(
                        "vector constructor expects {} lane arguments, got {}",
                        lanes,
                        args.len()
                    )));
                }
                let first = self.translate_expression(block_id, &args[0])?;
                let mut acc = self.emit_vector_splat(block_id, first, vec_ty.clone())?;
                for (lane, arg) in args.iter().enumerate().skip(1) {
                    let scalar = self.translate_expression(block_id, arg)?;
                    let scalar = self.coerce_scalar_to(block_id, scalar, elem_ty);
                    let next = self.create_value(vec_ty.clone(), HirValueKind::Instruction);
                    self.add_instruction(
                        block_id,
                        HirInstruction::VectorInsertLane {
                            result: next,
                            ty: vec_ty.clone(),
                            vector: acc,
                            scalar,
                            lane: lane as u8,
                        },
                    );
                    acc = next;
                }
                Ok(Some(acc))
            }
            _ => Ok(None),
        }
    }

    /// Convert a TypedAST type to its SSA/HIR representation.
    ///
    /// This is the builder's standard frontend-to-IR type conversion used by
    /// Zyntax lowering and by compiler extensions using the public builder.
    /// Expand a type definition's fields, refusing to descend into a
    /// type already being expanded.
    ///
    /// A node type holds two of its own kind. Expanding those fields
    /// expands the type again, and the second expansion reaches the
    /// same two fields, so a definition that mentions itself used to
    /// run the compiler out of stack rather than compile. Nothing is
    /// lost by stopping: a `@reference` type is a pointer wherever it
    /// appears, and a pointer's width does not depend on what it points
    /// at. Every use site converts the field's declared type on its
    /// own, outside this expansion, and so still sees a full layout.
    fn convert_fields_of(
        &self,
        type_def: &zyntax_typed_ast::type_registry::TypeDefinition,
    ) -> Vec<HirType> {
        if !self.converting.borrow_mut().insert(type_def.name) {
            return Vec::new();
        }
        let header =
            crate::object_header::has_header(type_def).then(crate::object_header::header_field);
        let fields = header
            .into_iter()
            .chain(
                type_def
                    .fields
                    .iter()
                    .map(|field| self.convert_type(&field.ty)),
            )
            .collect();
        self.converting.borrow_mut().remove(&type_def.name);
        fields
    }

    /// How a list holds an element of type `ty`. A list that is itself an
    /// element is stored as the address of its header, so every holder of the
    /// inner list shares its identity and sees it grow.
    pub fn element_storage_type(&self, ty: &Type) -> HirType {
        match ty {
            Type::Array { size: None, .. } => HirType::Ptr(std::sync::Arc::new(list_header_type())),
            other => self.convert_type(other),
        }
    }

    pub fn convert_type(&self, ty: &Type) -> HirType {
        use zyntax_typed_ast::PrimitiveType;

        match ty {
            Type::Never => HirType::Void,
            Type::Function {
                params,
                return_type,
                is_varargs,
                ..
            } => {
                let ret = self.convert_type(return_type);
                HirType::Function(Box::new(crate::hir::HirFunctionType {
                    params: params.iter().map(|p| self.convert_type(&p.ty)).collect(),
                    returns: if ret == HirType::Void {
                        vec![]
                    } else {
                        vec![ret]
                    },
                    lifetime_params: vec![],
                    is_variadic: *is_varargs,
                }))
            }
            Type::TypeVar(tv)
                if tv.kind == zyntax_typed_ast::TypeVarKind::Parameter && tv.name.is_some() =>
            {
                HirType::Opaque(tv.name.unwrap())
            }
            Type::Primitive(prim) => match prim {
                PrimitiveType::Bool => HirType::Bool,
                PrimitiveType::I8 => HirType::I8,
                PrimitiveType::I16 => HirType::I16,
                PrimitiveType::I32 => HirType::I32,
                PrimitiveType::I64 => HirType::I64,
                PrimitiveType::I128 => HirType::I128,
                PrimitiveType::U8 => HirType::U8,
                PrimitiveType::U16 => HirType::U16,
                PrimitiveType::U32 => HirType::U32,
                PrimitiveType::U64 => HirType::U64,
                PrimitiveType::U128 => HirType::U128,
                PrimitiveType::F32 => HirType::F32,
                PrimitiveType::F64 => HirType::F64,
                PrimitiveType::Unit => HirType::Void,
                PrimitiveType::String => HirType::Ptr(std::sync::Arc::new(HirType::I8)), // String is Ptr<i8>
                PrimitiveType::USize => HirType::USize,
                PrimitiveType::ISize => HirType::ISize,
                _ => HirType::I64, // Default
            },
            Type::Tuple(types) if types.is_empty() => HirType::Void,
            Type::Tuple(types) => HirType::Struct(crate::hir::HirStructType {
                name: None,
                fields: types.iter().map(|ty| self.convert_type(ty)).collect(),
                packed: false,
            }),
            Type::Reference { ty, .. } => HirType::Ptr(std::sync::Arc::new(self.convert_type(ty))),
            Type::Array {
                element_type,
                size: Some(size_val),
                ..
            } => {
                // Extract size from ConstValue
                let size = match size_val {
                    ConstValue::Int(i) => *i as u64,
                    ConstValue::UInt(u) => *u,
                    _ => 0, // Default size
                };
                HirType::Array(std::sync::Arc::new(self.convert_type(element_type)), size)
            }
            // An array of no fixed size is a growable list: a header the
            // value points at, with the elements behind it.
            Type::Array { size: None, .. } => list_header_type(),
            Type::Optional(inner_ty) => crate::hir::optional_type(self.convert_type(inner_ty)),
            Type::Union(members) => {
                crate::hir::anonymous_union_type(members.iter().map(|t| self.convert_type(t)))
            }
            Type::Result { ok_type, err_type } => {
                crate::hir::result_type(self.convert_type(ok_type), self.convert_type(err_type))
            }
            Type::Fiber(inner) => {
                // Symmetric with `Type::Result` etc. — the typed-AST
                // first-class type lowers to the HIR first-class
                // variant. Backends that don't care about fibers
                // treat `HirType::Fiber` as a pointer-sized handle;
                // SSA dispatch matches the variant directly to
                // intercept `Fiber<T>::next()`.
                HirType::Fiber(Box::new(self.convert_type(inner)))
            }
            Type::Vector(inner, lanes) => {
                // First-class SIMD: the typed-AST vector type lowers to
                // the HIR first-class vector variant so every backend
                // emits inline vector instructions rather than an
                // out-of-line plugin call. SSA dispatch matches the
                // variant to intercept splat/extract/lane arithmetic.
                HirType::Vector(Box::new(self.convert_type(inner)), *lanes as u32)
            }
            Type::Struct { fields, .. } => {
                // Convert inline struct type to HirType::Struct
                use crate::hir::HirStructType;

                let hir_fields: Vec<HirType> = fields
                    .iter()
                    .map(|field| self.convert_type(&field.ty))
                    .collect();

                HirType::Struct(HirStructType {
                    name: None,
                    fields: hir_fields.into(),
                    packed: false,
                })
            }
            Type::Extern { name, .. } => {
                // Extern/Opaque types are pointers to opaque structs at the HIR level
                // The name is used for trait dispatch (e.g., $Tensor -> $Tensor$add)
                HirType::Ptr(std::sync::Arc::new(HirType::Opaque(*name)))
            }
            Type::Named { id, type_args, .. } => {
                // A name can reach the registry twice, once as the
                // placeholder a use site created and once as the
                // declaration. Only the declaration carries the fields,
                // and converting the placeholder instead yields a
                // fieldless struct whose field offsets are all wrong.
                let id = &self.declaring_type_id(*id);
                // Look up the type definition in the registry
                if let Some(type_def) = self.type_registry.get_type_by_id(*id) {
                    use crate::hir::HirStructType;
                    use zyntax_typed_ast::type_registry::TypeKind;

                    // Phase I.1: Resume<T> is `Ptr(U8)` in HIR — an
                    // opaque pointer the runtime symbol reinterprets
                    // as `&Resume`. See `lowering.rs::convert_type`
                    // for the design note.
                    if type_def.name.as_str() == Some("Resume") {
                        return HirType::Ptr(std::sync::Arc::new(HirType::U8));
                    }

                    // Universal top type — frontends commonly register
                    // `Any` as a Named-atomic via the type registry
                    // before the typed AST reaches the compiler. The
                    // runtime backs it with a `*mut DynamicBoxRepr`,
                    // which is i64-shaped on every target we support.
                    // Mapping it to `HirType::I64` keeps the slot the
                    // right width and lets the `cast_classify` funnel's
                    // box/unbox calls flow through value-precise BC
                    // interp slots without losing the box pointer.
                    if crate::cast_classify::is_any_type(ty, &self.type_registry) {
                        return HirType::I64;
                    }

                    // Extern/opaque types (ZRTL-backed like Tensor) → Ptr(Opaque)
                    if let Some(zyntax_typed_ast::type_registry::Type::Extern {
                        name: extern_name,
                        ..
                    }) = self.type_registry.resolve_alias(type_def.name)
                    {
                        return HirType::Ptr(std::sync::Arc::new(HirType::Opaque(*extern_name)));
                    }

                    // Named enum instances retain their discriminated-union
                    // shape in per-function SSA. Substitute declaration type
                    // parameters before converting variant payloads so, for
                    // example, `EffectResult<Bool>::Completed` carries Bool
                    // rather than the declaration's unresolved `T`.
                    if let TypeKind::Enum { variants } = &type_def.kind {
                        use crate::hir::{HirUnionType, HirUnionVariant};

                        let hir_variants = variants
                            .iter()
                            .enumerate()
                            .map(|(variant_index, variant)| {
                                let substitute = |ty: &Type| {
                                    zyntax_typed_ast::TypeRegistry::substitute_type_params(
                                        ty,
                                        &type_def.type_params,
                                        type_args,
                                    )
                                };
                                let variant_ty = match &variant.fields {
                                    zyntax_typed_ast::VariantFields::Unit => HirType::Void,
                                    zyntax_typed_ast::VariantFields::Tuple(types)
                                        if types.len() == 1 =>
                                    {
                                        self.convert_type(&substitute(&types[0]))
                                    }
                                    zyntax_typed_ast::VariantFields::Tuple(types) => {
                                        HirType::Struct(HirStructType {
                                            name: None,
                                            fields: types
                                                .iter()
                                                .map(|ty| self.convert_type(&substitute(ty)))
                                                .collect(),
                                            packed: false,
                                        })
                                    }
                                    zyntax_typed_ast::VariantFields::Named(fields) => {
                                        HirType::Struct(HirStructType {
                                            name: Some(variant.name),
                                            fields: fields
                                                .iter()
                                                .map(|field| {
                                                    self.convert_type(&substitute(&field.ty))
                                                })
                                                .collect(),
                                            packed: false,
                                        })
                                    }
                                };
                                HirUnionVariant {
                                    name: variant.name,
                                    ty: variant_ty,
                                    discriminant: variant
                                        .discriminant
                                        .unwrap_or(variant_index as i64)
                                        as u64,
                                }
                            })
                            .collect();

                        return HirType::Union(Box::new(HirUnionType {
                            name: Some(type_def.name),
                            variants: hir_variants,
                            discriminant_type: Box::new(HirType::U32),
                            is_c_union: false,
                        }));
                    }

                    // Abstract types are zero-cost wrappers with struct layout
                    // They must be treated as structs for field access to work
                    // The backend will optimize away the wrapper at codegen time
                    if let TypeKind::Abstract { .. } = &type_def.kind {
                        log::trace!(
                            "[CONVERT TYPE SSA] Abstract type '{}' → struct with {} fields",
                            type_def.name.resolve_global().unwrap_or_default(),
                            type_def.fields.len()
                        );

                        let hir_fields: Vec<HirType> = self.convert_fields_of(type_def);

                        return HirType::Struct(HirStructType {
                            name: Some(type_def.name),
                            fields: hir_fields.into(),
                            packed: false,
                        });
                    }

                    // Regular Named types (structs, classes, enums) convert to struct types
                    // Convert the fields to HIR types
                    let hir_fields: Vec<HirType> = self.convert_fields_of(type_def);

                    // Strict V1 reference-class lowering: classes annotated
                    // with `@reference` use heap layout — instances are
                    // pointers to the struct, not value-typed aggregates.
                    // Field access and struct-literal lowering branch on
                    // this HirType shape in `TypedExpression::Struct` and
                    // `TypedExpression::Field`.
                    if type_def.metadata.is_reference {
                        return HirType::Ptr(std::sync::Arc::new(HirType::Struct(HirStructType {
                            name: Some(type_def.name),
                            fields: hir_fields.into(),
                            packed: false,
                        })));
                    }

                    HirType::Struct(HirStructType {
                        name: Some(type_def.name),
                        fields: hir_fields.into(),
                        packed: false,
                    })
                } else {
                    log::trace!(
                        "[WARN] Named type {:?} not found in registry, defaulting to I64",
                        id
                    );
                    HirType::I64
                }
            }
            Type::Unresolved(name) => {
                // Look up the type in TypeRegistry by name and convert as Named type
                if let Some(type_def) = self.type_registry.get_type_by_name(*name) {
                    use crate::hir::HirStructType;
                    use zyntax_typed_ast::type_registry::TypeKind;

                    log::trace!(
                        "[CONVERT TYPE SSA] Unresolved type '{}' → resolved to {:?}",
                        name.resolve_global().unwrap_or_default(),
                        type_def.kind
                    );

                    // Extern/opaque types (ZRTL-backed like Tensor) → Ptr(Opaque)
                    // Extern types are registered with TypeKind::Atomic and an alias to Type::Extern
                    if let Some(zyntax_typed_ast::type_registry::Type::Extern {
                        name: extern_name,
                        ..
                    }) = self.type_registry.resolve_alias(type_def.name)
                    {
                        return HirType::Ptr(std::sync::Arc::new(HirType::Opaque(*extern_name)));
                    }

                    // Abstract types are zero-cost wrappers with struct layout
                    if let TypeKind::Abstract { .. } = &type_def.kind {
                        let hir_fields: Vec<HirType> = self.convert_fields_of(type_def);

                        return HirType::Struct(HirStructType {
                            name: Some(type_def.name),
                            fields: hir_fields.into(),
                            packed: false,
                        });
                    }

                    // Regular types (structs, classes, enums) convert to struct types
                    let hir_fields: Vec<HirType> = self.convert_fields_of(type_def);

                    // Same `@reference` heap-layout check the `Type::Named`
                    // arm above performs — Unresolved arrived here because
                    // an earlier resolution stage produced `Unresolved(name)`
                    // instead of `Named(id)`, which happens for type
                    // references inside `impl` method bodies (`Vec3R { ... }`
                    // inside `impl Add<Vec3R> for Vec3R`). Without this
                    // mirror, the constructor lowering builds a value-type
                    // struct via `insertvalue` chains, the field-access
                    // path then issues a GEP whose `ptr` operand is the
                    // struct value, and the LLVM backend panics at
                    // `into_pointer_value()` (llvm_backend.rs:1363).
                    if type_def.metadata.is_reference {
                        return HirType::Ptr(std::sync::Arc::new(HirType::Struct(HirStructType {
                            name: Some(type_def.name),
                            fields: hir_fields.into(),
                            packed: false,
                        })));
                    }

                    HirType::Struct(HirStructType {
                        name: Some(type_def.name),
                        fields: hir_fields.into(),
                        packed: false,
                    })
                } else if let Some(prim) = name
                    .resolve_global()
                    .and_then(|n| zyntax_typed_ast::PrimitiveType::from_type_name(&n))
                {
                    // A primitive spelled as a bare name. `impl f64 { ... }`
                    // types its `self` from the impl target, which the
                    // parser records as a name rather than a resolved type.
                    self.convert_type(&Type::Primitive(prim))
                } else {
                    log::trace!(
                        "[WARN] Unresolved type '{}' not found in registry, defaulting to I64",
                        name.resolve_global().unwrap_or_default()
                    );
                    HirType::I64
                }
            }
            // A dynamic value is a box pointer, and typed as one so the
            // backends know not to box it again.
            Type::Any => crate::zrtl::dynamic_box_pointer_type(),
            _ => HirType::I64, // Default for complex types
        }
    }

    /// Convert HIR type back to TypedAST Type (reverse of convert_type)
    /// This is used when we need to look up type information that was stored in HIR format
    fn hir_type_to_typed_ast_type(&self, hir_ty: &HirType) -> Type {
        use zyntax_typed_ast::PrimitiveType;
        use zyntax_typed_ast::type_registry::NullabilityKind;

        match hir_ty {
            HirType::Bool => Type::Primitive(PrimitiveType::Bool),
            HirType::I8 => Type::Primitive(PrimitiveType::I8),
            HirType::I16 => Type::Primitive(PrimitiveType::I16),
            HirType::I32 => Type::Primitive(PrimitiveType::I32),
            HirType::I64 => Type::Primitive(PrimitiveType::I64),
            HirType::I128 => Type::Primitive(PrimitiveType::I128),
            HirType::U8 => Type::Primitive(PrimitiveType::U8),
            HirType::U16 => Type::Primitive(PrimitiveType::U16),
            HirType::U32 => Type::Primitive(PrimitiveType::U32),
            HirType::U64 => Type::Primitive(PrimitiveType::U64),
            HirType::U128 => Type::Primitive(PrimitiveType::U128),
            HirType::F32 => Type::Primitive(PrimitiveType::F32),
            HirType::F64 => Type::Primitive(PrimitiveType::F64),
            HirType::Void => Type::Primitive(PrimitiveType::Unit),
            HirType::Ptr(inner) => Type::Reference {
                ty: Box::new(self.hir_type_to_typed_ast_type(inner)),
                mutability: zyntax_typed_ast::type_registry::Mutability::Mutable,
                lifetime: None,
                nullability: NullabilityKind::NonNull,
            },
            HirType::Array(elem_ty, size) => Type::Array {
                element_type: Box::new(self.hir_type_to_typed_ast_type(elem_ty)),
                size: Some(zyntax_typed_ast::type_registry::ConstValue::UInt(*size)),
                nullability: NullabilityKind::NonNull,
            },
            HirType::Struct(struct_ty) => {
                // If struct has a name, look it up in type registry to get TypeId
                if let Some(name) = struct_ty.name {
                    if let Some(type_def) = self.type_registry.get_type_by_name(name) {
                        return Type::Named {
                            id: type_def.id,
                            type_args: vec![],
                            const_args: vec![],
                            variance: vec![],
                            nullability: NullabilityKind::NonNull,
                        };
                    }
                }
                // Fallback: inline struct type
                Type::Struct {
                    fields: vec![], // We don't reconstruct fields here
                    is_anonymous: false,
                    nullability: NullabilityKind::NonNull,
                }
            }
            HirType::Union(_) => {
                // Optional/Result types - return as Any for now
                Type::Any
            }
            HirType::Opaque(name) => {
                // Check if this opaque type is actually a registered type (struct/abstract) in the registry
                if let Some(type_def) = self.type_registry.get_type_by_name(*name) {
                    // It's a known type, return as Named so field access works
                    return Type::Named {
                        id: type_def.id,
                        type_args: vec![],
                        const_args: vec![],
                        variance: vec![],
                        nullability: NullabilityKind::NonNull,
                    };
                }
                // Otherwise, it's a true extern/opaque type
                Type::Extern {
                    name: *name,
                    layout: None,
                }
            }
            _ => Type::Any, // Default fallback
        }
    }

    /// Convert binary operator
    fn convert_binary_op(
        &self,
        op: &zyntax_typed_ast::typed_ast::BinaryOp,
        operand_ty: &Type,
    ) -> crate::hir::BinaryOp {
        use crate::hir::BinaryOp as HirOp;
        use zyntax_typed_ast::typed_ast::BinaryOp as FrontendOp;

        let operand_hir_ty = self.convert_type(operand_ty);
        let is_float_like = match &operand_hir_ty {
            HirType::F32 | HirType::F64 => true,
            HirType::Vector(elem_ty, _) => matches!(&**elem_ty, HirType::F32 | HirType::F64),
            _ => false,
        };

        match op {
            FrontendOp::Add => {
                if is_float_like {
                    HirOp::FAdd
                } else {
                    HirOp::Add
                }
            }
            FrontendOp::Sub => {
                if is_float_like {
                    HirOp::FSub
                } else {
                    HirOp::Sub
                }
            }
            FrontendOp::Mul => {
                if is_float_like {
                    HirOp::FMul
                } else {
                    HirOp::Mul
                }
            }
            FrontendOp::MatMul => HirOp::Mul,
            FrontendOp::Div => {
                if is_float_like {
                    HirOp::FDiv
                } else {
                    HirOp::Div
                }
            }
            FrontendOp::Rem => {
                if is_float_like {
                    HirOp::FRem
                } else {
                    HirOp::Rem
                }
            }
            FrontendOp::BitAnd => HirOp::And,
            FrontendOp::BitOr => HirOp::Or,
            FrontendOp::BitXor => HirOp::Xor,
            FrontendOp::Shl => HirOp::Shl,
            FrontendOp::Shr => HirOp::Shr,
            FrontendOp::Eq => {
                if is_float_like {
                    HirOp::FEq
                } else {
                    HirOp::Eq
                }
            }
            FrontendOp::Ne => {
                if is_float_like {
                    HirOp::FNe
                } else {
                    HirOp::Ne
                }
            }
            FrontendOp::Lt => {
                if is_float_like {
                    HirOp::FLt
                } else {
                    HirOp::Lt
                }
            }
            FrontendOp::Le => {
                if is_float_like {
                    HirOp::FLe
                } else {
                    HirOp::Le
                }
            }
            FrontendOp::Gt => {
                if is_float_like {
                    HirOp::FGt
                } else {
                    HirOp::Gt
                }
            }
            FrontendOp::Ge => {
                if is_float_like {
                    HirOp::FGe
                } else {
                    HirOp::Ge
                }
            }
            _ => HirOp::Add, // Default
        }
    }

    /// Convert a unary operator that keeps its operand's type. Logical
    /// not and unary plus are lowered before this is asked; HIR `Not`
    /// is the bitwise complement.
    fn convert_unary_op(&self, op: &zyntax_typed_ast::typed_ast::UnaryOp) -> crate::hir::UnaryOp {
        use crate::hir::UnaryOp as HirOp;
        use zyntax_typed_ast::typed_ast::UnaryOp as FrontendOp;

        match op {
            FrontendOp::Minus | FrontendOp::Plus => HirOp::Neg,
            FrontendOp::BitNot | FrontendOp::Not => HirOp::Not,
        }
    }

    /// Try to dispatch a binary operator to a trait method call.
    /// Returns Some(result_value) if the operator should be dispatched via trait,
    /// or None if the regular binary instruction should be used.
    fn try_operator_trait_dispatch(
        &mut self,
        block_id: HirId,
        op: &zyntax_typed_ast::typed_ast::BinaryOp,
        left: &zyntax_typed_ast::TypedNode<zyntax_typed_ast::typed_ast::TypedExpression>,
        right: &zyntax_typed_ast::TypedNode<zyntax_typed_ast::typed_ast::TypedExpression>,
        result_type: &Type,
    ) -> CompilerResult<Option<HirId>> {
        use zyntax_typed_ast::typed_ast::BinaryOp as FrontendOp;

        // Only consider trait dispatch for non-primitive types
        let left_type = &left.ty;
        if !self.is_trait_dispatchable_type(left_type) {
            return Ok(None);
        }

        // Get the method and trait names for this operator.
        let (method_name, trait_name) = match op {
            FrontendOp::Add => ("add", "Add"),
            FrontendOp::Sub => ("sub", "Sub"),
            FrontendOp::Mul => ("mul", "Mul"),
            FrontendOp::MatMul => ("matmul", "MatMul"),
            FrontendOp::Div => ("div", "Div"),
            FrontendOp::Rem => ("mod", "Mod"),
            FrontendOp::Eq => ("eq", "Eq"),
            FrontendOp::Ne => ("ne", "Eq"),
            FrontendOp::Lt => ("lt", "Ord"),
            FrontendOp::Le => ("le", "Ord"),
            FrontendOp::Gt => ("gt", "Ord"),
            FrontendOp::Ge => ("ge", "Ord"),
            FrontendOp::BitAnd => ("bitand", "BitAnd"),
            FrontendOp::BitOr => ("bitor", "BitOr"),
            FrontendOp::BitXor => ("bitxor", "BitXor"),
            _ => return Ok(None), // No trait method for this operator
        };

        // Get the type name for constructing the method symbol
        let type_name = self.get_type_symbol_prefix(left_type);
        if type_name.is_none() {
            return Ok(None);
        }
        let type_name = type_name.unwrap();

        // Build candidate names:
        // 1) Type$method (standalone helper)
        // 2) Type$Trait$method (impl-lowered method)
        // 3) $Type$method (runtime symbol for extern-backed types)
        let mut function_candidates = Vec::with_capacity(2);
        let runtime_symbol = if let Some(stripped) = type_name.strip_prefix('$') {
            function_candidates.push(format!("{}${}", stripped, method_name));
            function_candidates.push(format!("{}${}${}", stripped, trait_name, method_name));
            format!("{}${}", type_name, method_name)
        } else {
            function_candidates.push(format!("{}${}", type_name, method_name));
            function_candidates.push(format!("{}${}${}", type_name, trait_name, method_name));
            format!("${}${}", type_name, method_name)
        };

        let mut matched_function: Option<(HirId, String)> = None;
        for candidate in &function_candidates {
            let candidate_interned = InternedString::new_global(candidate);
            if let Some(&func_id) = self.function_symbols.get(&candidate_interned) {
                matched_function = Some((func_id, candidate.clone()));
                break;
            }
        }

        let callee = if let Some((func_id, matched_name)) = matched_function {
            log::debug!(
                "[SSA] Operator trait dispatch: using function '{}' for type {}",
                matched_name,
                type_name
            );
            crate::hir::HirCallable::Function(func_id)
        } else if type_name.starts_with('$') {
            // Extern-backed types dispatch to runtime symbols.
            log::debug!(
                "[SSA] Operator trait dispatch: using runtime symbol '{}' for type {}",
                runtime_symbol,
                type_name
            );
            crate::hir::HirCallable::Symbol(runtime_symbol)
        } else if matches!(op, FrontendOp::MatMul) {
            // MatMul must not silently fall back. Use Lowering, not
            // Analysis — see the comment on the sibling MatMul error
            // site above for why this category-not-Analysis matters
            // for `lower_declaration`'s silent-drop routing.
            return Err(crate::CompilerError::Lowering(format!(
                "matrix multiplication '@' requires MatMul::matmul implementation for type {:?} (expected '{}' or '{}')",
                left_type, function_candidates[0], function_candidates[1]
            )));
        } else {
            return Ok(None);
        };

        // Translate arguments
        let left_val = self.translate_expression(block_id, left)?;
        let right_val = self.translate_expression(block_id, right)?;

        // For binary operations, the result type should be the same as the operand type
        // (e.g., Tensor + Tensor = Tensor). Use left operand's type instead of expression type.
        let hir_result_type = self.convert_type(left_type);
        log::debug!(
            "[SSA] Operator trait dispatch result type: {:?} (from left type: {:?})",
            hir_result_type,
            left_type
        );

        // Create call instruction to the trait method
        let result = if hir_result_type != HirType::Void {
            Some(self.create_value(hir_result_type.clone(), HirValueKind::Instruction))
        } else {
            None
        };

        let inst = HirInstruction::Call {
            result,
            callee,
            args: vec![left_val, right_val],
            type_args: vec![],
            const_args: vec![],
            is_tail: false,
        };

        self.add_instruction(block_id, inst);

        Ok(Some(
            result.unwrap_or_else(|| self.create_undef(HirType::Void)),
        ))
    }

    /// Try to dispatch a unary operator to a trait method call.
    /// Returns Some(result_value) if the operator should be dispatched via trait,
    /// or None if the regular unary instruction should be used.
    fn try_unary_operator_trait_dispatch(
        &mut self,
        block_id: HirId,
        op: &zyntax_typed_ast::typed_ast::UnaryOp,
        operand: &zyntax_typed_ast::TypedNode<zyntax_typed_ast::typed_ast::TypedExpression>,
        _result_ty: &Type,
    ) -> CompilerResult<Option<HirId>> {
        use zyntax_typed_ast::typed_ast::UnaryOp as FrontendOp;

        // Only consider trait dispatch for non-primitive types
        let operand_type = &operand.ty;
        if !self.is_trait_dispatchable_type(operand_type) {
            return Ok(None);
        }

        // Get the method and trait names for this operator
        let (method_name, trait_name) = match op {
            FrontendOp::Minus => ("neg", "Neg"),
            FrontendOp::Not => ("not", "Not"),
            _ => return Ok(None),
        };

        // Get the type name for constructing the method symbol
        let type_name = self.get_type_symbol_prefix(operand_type);
        if type_name.is_none() {
            return Ok(None);
        }
        let type_name = type_name.unwrap();

        // Build candidate names (same pattern as binary dispatch):
        // 1) Type$method
        // 2) Type$Trait$method
        // 3) $Type$method (runtime symbol for extern-backed types)
        let mut function_candidates = Vec::with_capacity(2);
        let runtime_symbol = if let Some(stripped) = type_name.strip_prefix('$') {
            function_candidates.push(format!("{}${}", stripped, method_name));
            function_candidates.push(format!("{}${}${}", stripped, trait_name, method_name));
            format!("{}${}", type_name, method_name)
        } else {
            function_candidates.push(format!("{}${}", type_name, method_name));
            function_candidates.push(format!("{}${}${}", type_name, trait_name, method_name));
            format!("${}${}", type_name, method_name)
        };

        let mut matched_function: Option<(HirId, String)> = None;
        for candidate in &function_candidates {
            let candidate_interned = InternedString::new_global(candidate);
            if let Some(&func_id) = self.function_symbols.get(&candidate_interned) {
                matched_function = Some((func_id, candidate.clone()));
                break;
            }
        }

        let callee = if let Some((func_id, matched_name)) = matched_function {
            log::debug!(
                "[SSA] Unary trait dispatch: using function '{}' for type {}",
                matched_name,
                type_name
            );
            crate::hir::HirCallable::Function(func_id)
        } else if type_name.starts_with('$') {
            log::debug!(
                "[SSA] Unary trait dispatch: using runtime symbol '{}' for type {}",
                runtime_symbol,
                type_name
            );
            crate::hir::HirCallable::Symbol(runtime_symbol)
        } else {
            return Ok(None);
        };

        // Translate the operand
        let operand_val = self.translate_expression(block_id, operand)?;

        // Result type should be the same as the operand type (e.g., -Tensor = Tensor)
        let hir_result_type = self.convert_type(operand_type);
        log::debug!(
            "[SSA] Unary trait dispatch result type: {:?} (from operand type: {:?})",
            hir_result_type,
            operand_type
        );

        // Create call instruction to the trait method
        let result = if hir_result_type != HirType::Void {
            Some(self.create_value(hir_result_type.clone(), HirValueKind::Instruction))
        } else {
            None
        };

        let inst = HirInstruction::Call {
            result,
            callee,
            args: vec![operand_val],
            type_args: vec![],
            const_args: vec![],
            is_tail: false,
        };

        self.add_instruction(block_id, inst);

        Ok(Some(
            result.unwrap_or_else(|| self.create_undef(HirType::Void)),
        ))
    }

    /// Resolve the actual type for an expression, looking up variable types if needed.
    /// This is needed because expression nodes may have type `Any` even when the
    /// variable has a more specific type recorded in var_typed_ast_types.
    fn resolve_actual_type(
        &self,
        expr: &zyntax_typed_ast::typed_ast::TypedExpression,
        fallback: &Type,
    ) -> Type {
        use zyntax_typed_ast::typed_ast::TypedExpression;

        match expr {
            TypedExpression::Variable(name) => {
                // Look up the variable's actual type from our tracking
                if let Some(var_ty) = self.var_typed_ast_types.get(name) {
                    if !matches!(var_ty, Type::Any | Type::Unknown) {
                        log::debug!(
                            "[resolve_actual_type] Variable '{}' has type {:?}",
                            name.resolve_global().unwrap_or_default(),
                            var_ty
                        );
                        return var_ty.clone();
                    }
                }
                // Fall back to the expression's type
                fallback.clone()
            }
            _ => fallback.clone(),
        }
    }

    /// Resolve the actual type of any expression node, handling cases where
    /// the parser left expr.ty as Type::Any/Unknown. Recursively resolves
    /// field accesses by looking up the field type in the registry.
    fn resolve_expr_type(
        &self,
        node: &zyntax_typed_ast::TypedNode<zyntax_typed_ast::typed_ast::TypedExpression>,
    ) -> Type {
        use zyntax_typed_ast::typed_ast::TypedExpression;

        // If the parser already gave us a real type, use it — but
        // an `Array { element_type: Any|Unknown }` isn't a "real"
        // type for our purposes; the per-variant code below
        // re-resolves the element type from the actual elements.
        let array_with_unknown_elem = matches!(
            &node.ty,
            Type::Array { element_type, .. }
                if matches!(**element_type, Type::Any | Type::Unknown)
        );
        // A call the parser typed `Unit` is as likely to be unresolved
        // as genuinely void, and the callee's recorded return type says
        // which. Looking it up returns `Unit` again for a real void
        // call, so re-resolving costs nothing and recovers the rest.
        let call_typed_unit = matches!(
            (&node.node, &node.ty),
            (
                zyntax_typed_ast::typed_ast::TypedExpression::Call(_),
                Type::Primitive(zyntax_typed_ast::PrimitiveType::Unit)
            )
        );
        if !matches!(node.ty, Type::Any | Type::Unknown)
            && !array_with_unknown_elem
            && !call_typed_unit
        {
            return node.ty.clone();
        }

        match &node.node {
            TypedExpression::Variable(name) => self
                .var_typed_ast_types
                .get(name)
                .cloned()
                .unwrap_or_else(|| node.ty.clone()),
            TypedExpression::Field(field_access) => {
                // A binding with no annotation carries the type its
                // initializer resolved to, which for a struct literal is
                // the name rather than the registry entry. Both spellings
                // reach the same declaration.
                let object_ty = self.resolve_expr_type(&field_access.object);
                self.declared_field_type(&object_ty, field_access.field)
                    .unwrap_or_else(|| node.ty.clone())
            }
            TypedExpression::Index(index_expr) => {
                // `xs[i]` produces an element of `xs`. The typed-AST
                // construction at the grammar layer leaves `expr.ty`
                // as `Unit` for the index expression (no special-case
                // in `construct_expression`), so resolve from the
                // object type here:
                //   * `Type::Array { element_type, .. }` → element_type
                //   * `Type::Named { id, type_args }` where the
                //     registry name is "Array" or "List" → first
                //     type argument
                // Without this, `bodies[i].x` later trips
                // `resolve_expr_type` on Type::Unit which fails the
                // `Type::Named` match-arm in field-access lookup with
                // "Cannot access fields on non-struct type" — and the
                // whole function gets silently dropped by the
                // analysis-error swallow in `lower_declaration`.
                let object_ty = self.resolve_expr_type(&index_expr.object);
                match &object_ty {
                    Type::Array { element_type, .. }
                        if !matches!(**element_type, Type::Any | Type::Unknown) =>
                    {
                        (**element_type).clone()
                    }
                    Type::Named { id, type_args, .. } => {
                        let is_listlike = self
                            .type_registry
                            .get_type_by_id(*id)
                            .and_then(|td| td.name.resolve_global())
                            .map(|n| n == "Array" || n == "List")
                            .unwrap_or(false);
                        if is_listlike && !type_args.is_empty() {
                            type_args[0].clone()
                        } else {
                            node.ty.clone()
                        }
                    }
                    _ => node.ty.clone(),
                }
            }
            // Direct function call `f(args)` — the parser sets the
            // expression type to `Type::Any` (see
            // `runtime2/interpreter.rs::construct_expression`),
            // so we recover the real return type from the
            // callee's `function_return_types` entry. For
            // `fiber def`, `collect_declarations` wraps the
            // recorded type as `Type::Fiber(T)`, so the resolved
            // call result already lands as `Fiber<T>` — which is
            // what downstream method dispatch (`.next()`) needs to
            // see for the receiver type.
            TypedExpression::Call(call) => {
                if let TypedExpression::Variable(func_name) = &call.callee.node {
                    if let Some(ret_ty) = self
                        .function_return_types
                        .get(func_name)
                        .cloned()
                        .or_else(|| {
                            let resolved = func_name.resolve_global().unwrap_or_default();
                            if resolved.is_empty() {
                                None
                            } else {
                                self.function_return_types
                                    .get(&InternedString::new_global(&resolved))
                                    .cloned()
                            }
                        })
                    {
                        return ret_ty;
                    }
                }
                node.ty.clone()
            }
            // A method call has the type its method returns, which the
            // parser cannot know for a method declared outside the
            // source, such as one a host module brings.
            TypedExpression::MethodCall(call) => {
                let receiver = self.resolve_expr_type(&call.receiver);
                if !matches!(receiver, Type::Any | Type::Unknown)
                    && let Ok(function) = self.resolve_method_to_function(&receiver, call.method)
                    && let Some(ret_ty) = self.function_return_types.get(&function)
                {
                    return ret_ty.clone();
                }
                node.ty.clone()
            }
            // Array literal `[a, b, c]` — the parser fills `element_type`
            // from the first element's `expr.ty`, but if the first
            // element is a Variable expression the parser leaves its
            // `expr.ty` as `Any`. Re-resolve through the variable's
            // registered type here so `let bodies = [a]` records
            // `Array<Body>` (where `a: Body`) rather than `Array<Any>`.
            TypedExpression::Array(elements) if !elements.is_empty() => {
                let resolved = self.resolve_expr_type(&elements[0]);
                Type::Array {
                    element_type: Box::new(resolved),
                    size: Some(zyntax_typed_ast::ConstValue::Int(elements.len() as i64)),
                    nullability: zyntax_typed_ast::type_registry::NullabilityKind::NonNull,
                }
            }
            // `+` with a string operand is a concatenation, so its value
            // is a string whatever the parser recorded for the node.
            TypedExpression::Binary(bin)
                if matches!(bin.op, zyntax_typed_ast::typed_ast::BinaryOp::Add)
                    && matches!(node.ty, Type::Any | Type::Unknown) =>
            {
                let string = Type::Primitive(zyntax_typed_ast::PrimitiveType::String);
                if self.resolve_expr_type(&bin.left) == string
                    || self.resolve_expr_type(&bin.right) == string
                {
                    string
                } else {
                    node.ty.clone()
                }
            }
            _ => node.ty.clone(),
        }
    }

    /// Check if a type should use trait dispatch for operators
    fn is_trait_dispatchable_type(&self, ty: &Type) -> bool {
        match ty {
            // Primitive types - use built-in operations, no trait dispatch
            Type::Primitive(_) => false,

            // All other types (Extern, Named, Unknown, etc.) should try trait dispatch
            // This allows any type with an impl block to use operator overloading
            Type::Extern { name, .. } => {
                let name_str = name.resolve_global().unwrap_or_else(|| {
                    let arena = self.arena.lock().unwrap();
                    arena
                        .resolve_string(*name)
                        .map(|s| s.to_string())
                        .unwrap_or_default()
                });
                log::debug!(
                    "[trait_dispatch] Type::Extern name='{}' -> dispatchable",
                    name_str
                );
                true
            }
            Type::Named { id, .. } => {
                // Any named type can have trait impls
                if let Some(type_def) = self.type_registry.get_type_by_id(*id) {
                    let name = type_def.name.resolve_global().unwrap_or_else(|| {
                        let arena = self.arena.lock().unwrap();
                        arena
                            .resolve_string(type_def.name)
                            .map(|s| s.to_string())
                            .unwrap_or_default()
                    });
                    log::debug!(
                        "[trait_dispatch] Type::Named name='{}' -> dispatchable",
                        name
                    );
                    return true;
                }
                // Also check HIR conversion
                let hir_ty = self.convert_type(ty);
                matches!(hir_ty, HirType::Opaque(_))
            }
            // Unknown types - try trait dispatch (will use the type name)
            Type::Unknown => {
                log::debug!("[trait_dispatch] Type::Unknown -> try trait dispatch");
                true
            }
            // Other types - try trait dispatch
            _ => {
                log::debug!("[trait_dispatch] Other type -> try trait dispatch");
                true
            }
        }
    }

    /// Get the symbol prefix for a type (e.g., "$Tensor" for $Tensor$add)
    fn get_type_symbol_prefix(&self, ty: &Type) -> Option<String> {
        match ty {
            // Extern types have the name directly
            Type::Extern { name, .. } => {
                let name_str = name.resolve_global().unwrap_or_else(|| {
                    let arena = self.arena.lock().unwrap();
                    arena
                        .resolve_string(*name)
                        .map(|s| s.to_string())
                        .unwrap_or_default()
                });
                log::debug!("[trait_dispatch] Type::Extern prefix: '{}'", name_str);
                Some(name_str)
            }
            Type::Named { id, .. } => {
                if let Some(type_def) = self.type_registry.get_type_by_id(*id) {
                    // Check if this is an extern type with a runtime prefix alias
                    if let Some(Type::Extern {
                        name: extern_name, ..
                    }) = self.type_registry.resolve_alias(type_def.name)
                    {
                        let extern_str = extern_name.resolve_global().unwrap_or_else(|| {
                            let arena = self.arena.lock().unwrap();
                            arena
                                .resolve_string(*extern_name)
                                .map(|s| s.to_string())
                                .unwrap_or_default()
                        });
                        log::debug!(
                            "[trait_dispatch] Type::Named (extern alias) prefix: '{}'",
                            extern_str
                        );
                        return Some(extern_str);
                    }

                    // Use the type name
                    let name = type_def.name.resolve_global().unwrap_or_else(|| {
                        let arena = self.arena.lock().unwrap();
                        arena
                            .resolve_string(type_def.name)
                            .map(|s| s.to_string())
                            .unwrap_or_default()
                    });
                    log::debug!("[trait_dispatch] Type::Named prefix: '{}'", name);
                    Some(name)
                } else {
                    // If not in registry, try to get from HIR type
                    let hir_ty = self.convert_type(ty);
                    if let HirType::Opaque(name) = hir_ty {
                        let name_str = name.resolve_global().unwrap_or_else(|| {
                            let arena = self.arena.lock().unwrap();
                            arena
                                .resolve_string(name)
                                .map(|s| s.to_string())
                                .unwrap_or_default()
                        });
                        log::debug!(
                            "[trait_dispatch] Type::Named (opaque) prefix: '{}'",
                            name_str
                        );
                        Some(name_str)
                    } else {
                        log::debug!("[trait_dispatch] Type::Named (no registry) -> None");
                        None
                    }
                }
            }
            // Unknown types - use the HIR representation
            Type::Unknown => {
                // Convert to HIR and try to extract name
                let hir_ty = self.convert_type(ty);
                if let HirType::Opaque(name) = hir_ty {
                    let name_str = name.resolve_global().unwrap_or_else(|| {
                        let arena = self.arena.lock().unwrap();
                        arena
                            .resolve_string(name)
                            .map(|s| s.to_string())
                            .unwrap_or_default()
                    });
                    log::debug!(
                        "[trait_dispatch] Type::Unknown converted to opaque prefix: '{}'",
                        name_str
                    );
                    Some(name_str)
                } else {
                    log::debug!("[trait_dispatch] Type::Unknown (not opaque) -> None");
                    None
                }
            }
            _ => {
                log::debug!("[trait_dispatch] Other type -> None");
                None
            }
        }
    }

    /// Translate literal to constant (legacy - always uses default types)
    fn translate_literal(
        &self,
        lit: &zyntax_typed_ast::typed_ast::TypedLiteral,
    ) -> crate::hir::HirConstant {
        self.translate_literal_with_type(lit, &HirType::I32)
    }

    /// Translate literal to constant with target type information
    fn translate_literal_with_type(
        &self,
        lit: &zyntax_typed_ast::typed_ast::TypedLiteral,
        target_ty: &HirType,
    ) -> crate::hir::HirConstant {
        use crate::hir::HirConstant;
        use zyntax_typed_ast::typed_ast::TypedLiteral;

        // An aggregate held by reference has no literal but the address
        // that stands for none: what a placeholder for a list or struct
        // is before anything is assigned.
        if crate::osr::is_held_by_reference(target_ty)
            && matches!(lit, TypedLiteral::Integer(0) | TypedLiteral::Null)
        {
            return HirConstant::Null(HirType::Ptr(std::sync::Arc::new(HirType::U8)));
        }
        match lit {
            TypedLiteral::Bool(b) => HirConstant::Bool(*b),
            // Integer literals respect the target type
            TypedLiteral::Integer(i) => {
                match target_ty {
                    HirType::I8 => HirConstant::I8(*i as i8),
                    HirType::I16 => HirConstant::I16(*i as i16),
                    HirType::I32 => HirConstant::I32(*i as i32),
                    HirType::I64 => HirConstant::I64(*i as i64),
                    HirType::U8 => HirConstant::U8(*i as u8),
                    HirType::U16 => HirConstant::U16(*i as u16),
                    HirType::U32 => HirConstant::U32(*i as u32),
                    HirType::U64 => HirConstant::U64(*i as u64),
                    HirType::USize => HirConstant::USize(*i as u64),
                    HirType::ISize => HirConstant::ISize(*i as i64),
                    _ => HirConstant::I32(*i as i32), // Default to I32
                }
            }
            // Float literals use the target type (F32 or F64)
            TypedLiteral::Float(f) => match target_ty {
                HirType::F32 => HirConstant::F32(*f as f32),
                _ => HirConstant::F64(*f),
            },
            TypedLiteral::String(s) => HirConstant::String(*s),
            TypedLiteral::Char(c) => HirConstant::I32(*c as i32),
            TypedLiteral::Unit => HirConstant::Struct(vec![]),
            // Null is represented as a None variant in Optional type (discriminant 1)
            // A null of a pointer type is a null pointer.
            TypedLiteral::Null => match target_ty {
                HirType::Ptr(_) => HirConstant::Null(target_ty.clone()),
                HirType::USize => HirConstant::USize(0),
                HirType::ISize => HirConstant::ISize(0),
                HirType::I64 | HirType::U64 => HirConstant::I64(0),
                _ => HirConstant::I32(0),
            },
            // Undefined is used for uninitialized memory - use 0 as placeholder
            TypedLiteral::Undefined => HirConstant::I32(0), // Undefined/uninitialized
        }
    }

    /// Get field index in struct using TypeRegistry
    fn get_field_index(
        &self,
        struct_type: &Type,
        field_name: &InternedString,
    ) -> CompilerResult<u32> {
        // Resolve the type if it's unresolved
        let resolved_type = match struct_type {
            Type::Unresolved(name) => {
                // Look up the type in the registry by name
                self.type_registry
                    .get_type_by_name(*name)
                    .map(|type_def| Type::Named {
                        id: type_def.id,
                        type_args: vec![],
                        const_args: vec![],
                        variance: vec![],
                        nullability: zyntax_typed_ast::type_registry::NullabilityKind::NonNull,
                    })
                    .ok_or_else(|| {
                        crate::CompilerError::Analysis(format!(
                            "Unresolved type {:?} not found in registry",
                            name
                        ))
                    })?
            }
            _ => struct_type.clone(),
        };

        // Extract the type ID from the resolved struct type
        let type_id = match resolved_type {
            Type::Named { id, .. } => id,
            Type::Struct { fields, .. } => {
                // For inline struct types, search the fields directly
                for (idx, field) in fields.iter().enumerate() {
                    if &field.name == field_name {
                        return Ok(idx as u32);
                    }
                }
                return Err(crate::CompilerError::Analysis(format!(
                    "Field {:?} not found in inline struct type",
                    field_name
                )));
            }
            _ => {
                return Err(crate::CompilerError::Analysis(format!(
                    "Cannot access fields on non-struct type: {:?}",
                    resolved_type
                )));
            }
        };

        // Look up the type definition in the registry
        let type_def = self.type_registry.get_type_by_id(type_id).ok_or_else(|| {
            crate::CompilerError::Analysis(format!(
                "Type with ID {:?} not found in registry",
                type_id
            ))
        })?;

        // The field's index among the lowered fields, past the header
        // word a reference object starts with.
        let header = crate::object_header::has_header(type_def) as u32;
        for (idx, field) in type_def.fields.iter().enumerate() {
            if &field.name == field_name {
                return Ok(idx as u32 + header);
            }
        }

        // Field not found - also try string comparison as fallback
        for (idx, field) in type_def.fields.iter().enumerate() {
            if let (Some(field_name_str), Some(lookup_name_str)) =
                (field.name.resolve_global(), field_name.resolve_global())
            {
                if field_name_str == lookup_name_str {
                    return Ok(idx as u32 + header);
                }
            }
        }

        Err(crate::CompilerError::Analysis(format!(
            "Field '{}' not found in type '{}' (has: {})",
            field_name
                .resolve_global()
                .unwrap_or_else(|| format!("{field_name:?}")),
            type_def
                .name
                .resolve_global()
                .unwrap_or_else(|| format!("{:?}", type_def.name)),
            type_def
                .fields
                .iter()
                .filter_map(|f| f.name.resolve_global())
                .collect::<Vec<_>>()
                .join(", ")
        )))
    }

    /// Translate assignment expression
    ///
    /// Handles: variable assignment, field assignment, array element assignment
    fn translate_assignment(
        &mut self,
        block_id: HirId,
        target: &zyntax_typed_ast::TypedNode<zyntax_typed_ast::typed_ast::TypedExpression>,
        value_expr: &zyntax_typed_ast::TypedNode<zyntax_typed_ast::typed_ast::TypedExpression>,
    ) -> CompilerResult<HirId> {
        use zyntax_typed_ast::typed_ast::TypedExpression;

        // First evaluate the right-hand side (the value to assign). A
        // value built across blocks, a conditional or a short-circuit,
        // is defined where its blocks join, so the store and whatever
        // follows go there.
        let started = block_id;
        let mut block_id = block_id;
        let value = self.translate_operand(&mut block_id, value_expr)?;
        self.settle(started, block_id);

        // The slot being written has a declared type just as a binding
        // does, so a dynamically typed value assigned into a concrete
        // one unboxes here rather than storing the box pointer.
        let target_ty = self.resolve_expr_type(target);
        let value = if matches!(target_ty, Type::Any | Type::Unknown) {
            value
        } else {
            let coerced = self.coerce_for_transfer(block_id, value, value_expr, &target_ty);
            // An assignment is the same declared boundary a binding is:
            // `t = -30.0` into an `f32` slot must narrow here, or the
            // join phi downstream sees two widths for one variable.
            self.bind_at_declared_width(block_id, coerced, &target_ty)
        };

        // Now handle different assignment targets
        match &target.node {
            // Simple variable assignment: x = value
            TypedExpression::Variable(name) => {
                if let Some((ptr, _)) = self.global_slot(*name) {
                    self.add_instruction(
                        block_id,
                        HirInstruction::Store {
                            value,
                            ptr,
                            align: 8,
                            volatile: false,
                        },
                    );
                    return Ok(value);
                }
                // Check if this is an address-taken variable - store to stack slot
                if let Some(&stack_slot) = self.stack_slots.get(name) {
                    self.add_instruction(
                        block_id,
                        HirInstruction::Store {
                            value,
                            ptr: stack_slot,
                            align: 8,
                            volatile: false,
                        },
                    );
                    log::debug!(
                        "[SSA] Store to address-taken var {:?} stack slot {:?}",
                        name,
                        stack_slot
                    );
                } else {
                    // Every definition of a variable has the variable's
                    // type, or the join phis downstream see two widths.
                    let value = match self.var_types.get(name).cloned() {
                        Some(var_ty) if Self::scalar_class(&var_ty).is_some() => {
                            self.coerce_scalar_to(block_id, value, &var_ty)
                        }
                        _ => value,
                    };
                    // Use write_variable to update the SSA variable tracking
                    self.write_variable(*name, block_id, value);
                    return Ok(value);
                }
                // Assignment expression returns the assigned value
                Ok(value)
            }

            // Field assignment: obj.field = value
            TypedExpression::Field(_) => {
                self.translate_lvalue_assign(block_id, target, value)?;
                Ok(value)
            }

            // Array element assignment: arr[index] = value
            TypedExpression::Index(_) => {
                self.translate_lvalue_assign(block_id, target, value)?;
                Ok(value)
            }

            // Dereference assignment: *ptr = value
            TypedExpression::Dereference(inner) => {
                // Evaluate the pointer
                let ptr = self.translate_expression(block_id, inner)?;

                // Create a Store instruction to write through the pointer
                let inst = HirInstruction::Store {
                    value,
                    ptr,
                    align: 8, // Default alignment (can be refined based on type)
                    volatile: false,
                };

                self.add_instruction(block_id, inst);

                Ok(value)
            }

            // Invalid assignment target
            _ => Err(crate::CompilerError::Analysis(format!(
                "Invalid assignment target: {:?}",
                target.node
            ))),
        }
    }

    /// Handle complex lvalue assignment
    fn translate_lvalue_assign(
        &mut self,
        block_id: HirId,
        target: &zyntax_typed_ast::TypedNode<zyntax_typed_ast::typed_ast::TypedExpression>,
        value: HirId,
    ) -> CompilerResult<()> {
        use zyntax_typed_ast::typed_ast::TypedExpression;

        match &target.node {
            TypedExpression::Field(field_access) => {
                // Field assignment: obj.field = value
                // Strategy: Load object, use InsertValue to update field, store back

                let object = &field_access.object;
                let field_name = &field_access.field;

                // Get the field index from the object's resolved type.
                // The bare `object.ty` is the parser's literal-default
                // (e.g. `Type::Any` for Variable expressions); the
                // resolved type pulls from `var_typed_ast_types` and
                // the surrounding context. Without this resolve,
                // `b.x = ...` for `b: Body` fails with "Cannot access
                // fields on non-struct type: Any" and the whole
                // function gets silently dropped during lowering.
                let resolved_object_ty = self.resolve_expr_type(object);
                let field_index = self.get_field_index(&resolved_object_ty, field_name)?;

                // Evaluate the object expression to get the struct value
                let object_val = self.translate_expression(block_id, object)?;

                // Strict V1 reference-class lowering: a heap-allocated
                // class stores its fields through pointers — write the
                // new value via GEP + Store rather than rebuilding the
                // aggregate.
                let object_hir_ty = self.function.values.get(&object_val).map(|v| v.ty.clone());
                if let Some(HirType::Ptr(ref pointee)) = object_hir_ty {
                    if let HirType::Struct(ref hir_struct) = **pointee {
                        let hir_struct = &self.struct_body(hir_struct);
                        if let Some(field_ty) = hir_struct.fields.get(field_index as usize).cloned()
                        {
                            let offset = crate::object_header::field_layout(&hir_struct.fields).0
                                [field_index as usize];

                            let offset_id = self.create_value(
                                HirType::I64,
                                HirValueKind::Constant(crate::hir::HirConstant::I64(offset as i64)),
                            );
                            let gep_id = self.create_value(
                                HirType::Ptr(std::sync::Arc::new(HirType::U8)),
                                HirValueKind::Instruction,
                            );
                            self.add_instruction(
                                block_id,
                                HirInstruction::GetElementPtr {
                                    result: gep_id,
                                    ty: HirType::U8,
                                    ptr: object_val,
                                    indices: vec![offset_id],
                                },
                            );

                            let field_ptr = self.create_value(
                                HirType::Ptr(std::sync::Arc::new(field_ty.clone())),
                                HirValueKind::Instruction,
                            );
                            self.add_instruction(
                                block_id,
                                HirInstruction::Cast {
                                    result: field_ptr,
                                    ty: HirType::Ptr(std::sync::Arc::new(field_ty.clone())),
                                    op: crate::hir::CastOp::Bitcast,
                                    operand: gep_id,
                                },
                            );

                            // Match the slot's declared width: a narrower
                            // value stored into an i64 field leaves the high
                            // half holding whatever was there.
                            let value = self.coerce_scalar_to(block_id, value, &field_ty);
                            self.add_instruction(
                                block_id,
                                HirInstruction::Store {
                                    value,
                                    ptr: field_ptr,
                                    align: 8,
                                    volatile: false,
                                },
                            );
                            // No write-back to the variable: the heap
                            // pointer is unchanged, only the storage at
                            // the pointee was mutated.
                            return Ok(());
                        }
                    }
                }

                // Create an InsertValue instruction to update the field
                let result_type = self.convert_type(&resolved_object_ty);
                let result = self.create_value(result_type.clone(), HirValueKind::Instruction);

                // Same width rule as the pointer path and the struct
                // literal: the value has to match the field it lands in.
                let value = if let HirType::Struct(ref hs) = result_type {
                    match hs.fields.get(field_index as usize).cloned() {
                        Some(field_ty) => self.coerce_scalar_to(block_id, value, &field_ty),
                        None => value,
                    }
                } else {
                    value
                };

                let inst = HirInstruction::InsertValue {
                    result,
                    aggregate: object_val,
                    value,
                    indices: vec![field_index],
                    ty: result_type,
                };

                self.add_instruction(block_id, inst);

                // `InsertValue` builds a NEW aggregate, so the result has
                // to reach whatever holds the object or the write is
                // lost. A variable is the base case; a nested target
                // (`a.b.c = v`) is the same problem one level out, so
                // storing the rebuilt `a.b` into `a` finishes the job at
                // any depth.
                match &object.node {
                    TypedExpression::Variable(var_name) => {
                        self.write_variable(*var_name, block_id, result);
                    }
                    TypedExpression::Field(_) | TypedExpression::Index(_) => {
                        self.translate_lvalue_assign(block_id, object, result)?;
                    }
                    _ => {}
                }

                Ok(())
            }
            TypedExpression::Index(index_expr) => {
                // Array assignment: arr[index] = value
                // Strategy: Bounds check, load array, compute GEP, store value

                let started = block_id;
                let mut block_id = block_id;
                let array = &index_expr.object;
                let index = &index_expr.index;

                // Evaluate the array and index expressions
                let array_val = self.translate_operand(&mut block_id, array)?;
                let index_val = self.translate_operand(&mut block_id, index)?;

                // Resolve through `var_typed_ast_types` so a variable
                // bound to an array (e.g. `let bodies = [a]; bodies[i]
                // = ...`) finds its `Type::Array` even when the
                // parser left the Variable's `expr.ty` as `Any`.
                let resolved_array_ty = self.resolve_expr_type(array);

                // Get element type and size from array type. Accept
                // both shapes the front-end uses:
                //   * `Type::Array { element_type, size }`  — raw
                //     array literal with a fixed-size annotation.
                //   * `Type::Named { id, type_args }` where the
                //     registry name is `List` or `Array` — the
                //     prelude `List<T>` alias resolves to this shape
                //     when the array flows through a let-binding or
                //     a function parameter.
                let (element_type, array_size) = match &resolved_array_ty {
                    Type::Array {
                        element_type, size, ..
                    } => (self.element_storage_type(element_type), size.clone()),
                    Type::Named { id, type_args, .. }
                        if self
                            .type_registry
                            .get_type_by_id(*id)
                            .and_then(|td| td.name.resolve_global())
                            .map(|n| n == "Array" || n == "List")
                            .unwrap_or(false)
                            && !type_args.is_empty() =>
                    {
                        (self.element_storage_type(&type_args[0]), None)
                    }
                    // A typed buffer indexes like an array and is not
                    // one: `Ptr<T>` has no length, so it carries no
                    // size to bounds-check against, and the element
                    // type is read off the HIR value because the
                    // pointer is a named type rather than a shape the
                    // match above can see through.
                    _ => match self.function.values.get(&array_val).map(|v| v.ty.clone()) {
                        // Either spelling of "the address of a `T`": a
                        // local keeps `Ptr`, a parameter or field arrives
                        // as a reference.
                        Some(HirType::Ptr(pointee)) | Some(HirType::Ref { pointee, .. })
                            if !matches!(pointee.as_ref(), HirType::Void) =>
                        {
                            (pointee.as_ref().clone(), None)
                        }
                        _ => {
                            return Err(crate::CompilerError::Analysis(format!(
                                "Cannot index into non-array type: {:?}",
                                resolved_array_ty
                            )));
                        }
                    },
                };

                // BOUNDS CHECKING: Emit runtime bounds check if array has known size
                if let Some(size_const) = array_size {
                    // Extract numeric size from ConstValue
                    let size_value = match size_const {
                        ConstValue::Int(i) => i as u64,
                        ConstValue::UInt(u) => u,
                        _ => {
                            // For complex const values, skip bounds check for now
                            // TODO: Use const evaluator to compute size
                            0
                        }
                    };

                    if size_value > 0 {
                        // Create constant for array size
                        let size_hir = self.create_value(
                            HirType::I64,
                            HirValueKind::Constant(crate::hir::HirConstant::I64(size_value as i64)),
                        );

                        // Compare: index < size
                        let cond_result =
                            self.create_value(HirType::Bool, HirValueKind::Instruction);
                        let cmp_inst = HirInstruction::Binary {
                            op: crate::hir::BinaryOp::Lt,
                            result: cond_result,
                            ty: HirType::Bool,
                            left: index_val,
                            right: size_hir,
                        };

                        self.add_instruction(block_id, cmp_inst);

                        // BACKEND INTEGRATION: The comparison result can be used by backends
                        // for bounds checking optimization:
                        //
                        // - LLVM: Can use llvm.assume(cond_result) or emit conditional trap
                        // - Cranelift: Can use the comparison for trap insertion
                        //
                        // FUTURE ENHANCEMENT: Emit explicit conditional branch here
                        // This requires:
                        // 1. Create error block with trap instruction
                        // 2. Create continuation block for valid access
                        // 3. Split current block and emit CondBranch terminator
                        // 4. Continue lowering in continuation block
                        //
                        // Challenge: Expression translation doesn't currently support
                        // block splitting. Would need to refactor to return new block_id
                        // or use a different architecture (e.g., builder pattern with
                        // explicit control flow methods).
                        //
                        // For now: Comparison is emitted, backends can use it.
                        // Estimated effort to add explicit trap: 3-4 hours
                    }
                }

                // GEP base — mirror the read path: when the array is
                // a `List<T>` struct (Type::Array / Named Array /
                // Named List, all detected via `resolved_array_ty`
                // above), the underlying `array_val` is a pointer to
                // a `{i64 data, i64 len, i64 cap}` struct. We need to
                // chase the data pointer first, otherwise the GEP
                // lands inside the list struct's metadata (offset 8
                // = `len`) and a Store there corrupts the list's
                // bookkeeping and any adjacent stack memory.
                let needs_data_load =
                    matches!(&resolved_array_ty, Type::Array { .. } | Type::Named { .. });
                let gep_base = if needs_data_load {
                    // Direct Ptr-typed load — matches the read-side change
                    // in the Index lowering and `emit_list_data_ptr` (AA
                    // can track the data pointer without inttoptr).
                    let data_ptr_ty = HirType::Ptr(std::sync::Arc::new(element_type.clone()));
                    let data_ptr =
                        self.create_value(data_ptr_ty.clone(), HirValueKind::Instruction);
                    self.add_instruction(
                        block_id,
                        HirInstruction::Load {
                            result: data_ptr,
                            ty: data_ptr_ty,
                            ptr: array_val,
                            align: 8,
                            volatile: false,
                        },
                    );
                    data_ptr
                } else {
                    array_val
                };

                // Create GetElementPtr instruction to get pointer to element
                let ptr_type = HirType::Ptr(std::sync::Arc::new(element_type.clone()));
                let ptr = self.create_value(ptr_type.clone(), HirValueKind::Instruction);

                let gep_inst = HirInstruction::GetElementPtr {
                    result: ptr,
                    ptr: gep_base,
                    indices: vec![index_val],
                    ty: ptr_type,
                };

                self.add_instruction(block_id, gep_inst);

                // Store the value at the computed address, at the width
                // the element has rather than the one the value arrived
                // with. `p[i] = 7.0` offers an f64 literal to an f32
                // buffer, and storing it whole writes over the element
                // beside it and leaves bits the next read cannot make
                // sense of.
                let value = self.coerce_scalar_to(block_id, value, &element_type);
                let store_inst = HirInstruction::Store {
                    value,
                    ptr,
                    align: crate::value_layout::align_of_hir_ty(&element_type) as u32,
                    volatile: false,
                };

                self.add_instruction(block_id, store_inst);

                self.settle(started, block_id);
                Ok(())
            }
            _ => Ok(()),
        }
    }

    // ========== PATTERN MATCHING LOWERING ==========

    /// Translate a match expression to HIR
    ///
    /// Strategy: Generate a decision tree with sequential arm testing:
    /// 1. Evaluate scrutinee once and store
    /// 2. For each arm:
    ///    - Create test block for pattern matching
    ///    - Create body block for arm execution
    ///    - If pattern matches and guard passes, jump to body
    ///    - Otherwise, continue to next arm
    /// 3. After body, jump to end block with result
    fn translate_match(
        &mut self,
        mut block_id: HirId,
        match_expr: &zyntax_typed_ast::typed_ast::TypedMatchExpr,
        result_ty: &Type,
    ) -> CompilerResult<HirId> {
        use zyntax_typed_ast::typed_ast::TypedPattern;

        // Evaluate scrutinee
        let scrutinee_val = self.translate_expression(block_id, &match_expr.scrutinee)?;
        block_id = self.continuation_block.take().unwrap_or(block_id);
        let scrutinee_ty = self.convert_type(&match_expr.scrutinee.ty);

        // Create end block for all arms to converge
        let end_block_id = HirId::new();
        self.function
            .blocks
            .insert(end_block_id, HirBlock::new(end_block_id));
        self.definitions.insert(end_block_id, IdMap::default());

        // Result phi node will collect values from each arm
        let result_hir_ty = self.convert_type(result_ty);
        let result = self.create_value(result_hir_ty.clone(), HirValueKind::Instruction);

        // Track predecessor blocks and their result values for phi node
        let mut phi_operands: Vec<(HirId, HirId)> = Vec::new();

        // Process each match arm
        for (_arm_idx, arm) in match_expr.arms.iter().enumerate() {
            // Create block for testing this arm's pattern
            let test_block_id = HirId::new();
            self.function
                .blocks
                .insert(test_block_id, HirBlock::new(test_block_id));
            self.definitions.insert(test_block_id, IdMap::default());

            // Create block for executing this arm's body
            let body_block_id = HirId::new();
            self.function
                .blocks
                .insert(body_block_id, HirBlock::new(body_block_id));
            self.definitions.insert(body_block_id, IdMap::default());

            // Create block for next arm (or unreachable if last)
            let next_block_id = HirId::new();
            self.function
                .blocks
                .insert(next_block_id, HirBlock::new(next_block_id));
            self.definitions.insert(next_block_id, IdMap::default());

            // Current block jumps to test block
            self.term_dirty.push(block_id);
            self.function.blocks.get_mut(&block_id).unwrap().terminator = HirTerminator::Branch {
                target: test_block_id,
            };

            // Nested variant payloads must only be inspected after the outer
            // discriminant succeeds. Lower the pattern as control flow rather
            // than an eager boolean expression so an inactive union payload is
            // never reinterpreted as the nested enum type.
            let pattern_success_id = if arm.guard.is_some() {
                let guard_block_id = HirId::new();
                self.function
                    .blocks
                    .insert(guard_block_id, HirBlock::new(guard_block_id));
                self.definitions.insert(guard_block_id, IdMap::default());
                guard_block_id
            } else {
                body_block_id
            };
            self.translate_pattern_branch(
                test_block_id,
                &arm.pattern,
                scrutinee_val,
                &match_expr.scrutinee.ty,
                pattern_success_id,
                next_block_id,
            )?;

            if let Some(guard_expr) = &arm.guard {
                let guard_val = self.translate_expression(pattern_success_id, guard_expr)?;
                let guard_exit = self.continuation_block.take().unwrap_or(pattern_success_id);
                self.set_pattern_cond_branch(guard_exit, guard_val, body_block_id, next_block_id);
            }

            // In body block: execute arm body and jump to end
            let arm_result = self.translate_expression(body_block_id, &arm.body)?;

            let body_exit = self.continuation_block.take().unwrap_or(body_block_id);
            self.term_dirty.push(body_exit);
            self.function.blocks.get_mut(&body_exit).unwrap().terminator = HirTerminator::Branch {
                target: end_block_id,
            };

            // Record this arm's result for phi node
            phi_operands.push((arm_result, body_exit));

            // Continue with next block
            block_id = next_block_id;
        }

        // After all arms, if we reach here, no pattern matched
        // This should be unreachable if exhaustiveness checking is done by type checker
        self.term_dirty.push(block_id);
        self.function.blocks.get_mut(&block_id).unwrap().terminator = HirTerminator::Unreachable;

        // Create phi node in end block to collect results
        if !phi_operands.is_empty() && result_hir_ty != HirType::Void {
            let phi = HirPhi {
                result,
                ty: result_hir_ty,
                incoming: phi_operands,
            };

            self.function
                .blocks
                .get_mut(&end_block_id)
                .unwrap()
                .phis
                .push(phi);
        }

        // Set continuation block so that Return statements know to use end_block instead of entry block
        self.continuation_block = Some(end_block_id);

        Ok(result)
    }

    /// Translate the ? operator for Result<T, E> error propagation
    ///
    /// Desugars: `operation()?`
    /// Into:     ```
    ///           let tmp = operation();
    ///           match tmp {
    ///               Ok(value) => value,
    ///               Err(error) => return Err(error),
    ///           }
    ///           ```
    ///
    /// Gap 8 Phase 2 implementation.
    ///
    /// SIMPLIFIED VERSION: Instead of creating multiple blocks, this version:
    /// 1. Checks if the result is an error
    /// 2. If error, early returns
    /// 3. If ok, extracts and returns the value
    ///
    /// All done in the same block to avoid SSA complications with loop variables.
    fn translate_try_operator(
        &mut self,
        block_id: HirId,
        try_expr: &zyntax_typed_ast::TypedNode<zyntax_typed_ast::typed_ast::TypedExpression>,
        result_value_ty: &Type,
    ) -> CompilerResult<HirId> {
        // Evaluate the inner expression (e.g., risky_operation())
        let inner_result_val = self.translate_expression(block_id, try_expr)?;
        let inner_result_ty = &try_expr.ty;

        // Determine the target shape — Option<T> or Result<T, E>. Both
        // are enum-like with two variants where index 0 carries the
        // success payload and index 1 carries the error / none. The
        // only structural difference: Option's None variant has no
        // payload, so the early-return value is a bare None
        // constructor instead of a re-wrapped Err(value).
        let target = self.classify_try_target(inner_result_ty)?;
        let (ok_ty, err_ty) = match &target {
            TryTarget::Result { ok, err } => (ok.clone(), err.clone()),
            TryTarget::Option { inner } => (
                inner.clone(),
                Type::Primitive(zyntax_typed_ast::PrimitiveType::Unit),
            ),
        };

        // Convert types to HIR
        let hir_ok_ty = self.convert_type(&ok_ty);
        let hir_err_ty = self.convert_type(&err_ty);
        let hir_result_ty = self.convert_type(inner_result_ty);

        // Extract discriminant: Result is a union with discriminant 0 = Ok, 1 = Err
        let discriminant_val = self.create_value(HirType::U32, HirValueKind::Instruction);
        self.add_instruction(
            block_id,
            HirInstruction::ExtractValue {
                result: discriminant_val,
                ty: HirType::U32,
                aggregate: inner_result_val,
                indices: vec![0],
            },
        );

        // Check if discriminant == 0 (Ok)
        let zero_const = self.create_value(
            HirType::U32,
            HirValueKind::Constant(crate::hir::HirConstant::U32(0)),
        );

        let is_ok = self.create_value(HirType::Bool, HirValueKind::Instruction);
        self.add_instruction(
            block_id,
            HirInstruction::Binary {
                op: crate::hir::BinaryOp::Eq,
                result: is_ok,
                ty: HirType::U32,
                left: discriminant_val,
                right: zero_const,
            },
        );

        // Extract the Ok value unconditionally
        // (This is safe because if it's an error, we'll return early)
        let ok_value = self.create_value(hir_ok_ty.clone(), HirValueKind::Instruction);
        self.add_instruction(
            block_id,
            HirInstruction::ExtractValue {
                result: ok_value,
                ty: hir_ok_ty.clone(),
                aggregate: inner_result_val,
                indices: vec![1],
            },
        );

        // Create error block for early return
        let err_block_id = HirId::new();
        self.function
            .blocks
            .insert(err_block_id, HirBlock::new(err_block_id));
        self.definitions.insert(err_block_id, IdMap::default());

        // Create continue block for success path
        let continue_block_id = HirId::new();
        self.function
            .blocks
            .insert(continue_block_id, HirBlock::new(continue_block_id));
        self.definitions.insert(continue_block_id, IdMap::default());

        // Set up predecessors/successors
        {
            let block = self.function.blocks.get_mut(&block_id).unwrap();
            block.successors.push(continue_block_id);
            block.successors.push(err_block_id);
        }
        {
            let continue_block = self.function.blocks.get_mut(&continue_block_id).unwrap();
            continue_block.predecessors.push(block_id);
        }
        {
            let err_block = self.function.blocks.get_mut(&err_block_id).unwrap();
            err_block.predecessors.push(block_id);
        }

        // Branch: if is_ok, continue; else, go to error block
        self.term_dirty.push(block_id);
        self.function.blocks.get_mut(&block_id).unwrap().terminator = HirTerminator::CondBranch {
            condition: is_ok,
            true_target: continue_block_id,
            false_target: err_block_id,
        };

        // ERR BLOCK: build the early-return value.
        //
        // Result<T, E> path: extract the Err payload from the inner
        // value's data field and re-wrap as `Err(payload)` so the
        // function returns the same Result type it received.
        //
        // Option<T> path: no payload on the None variant — construct
        // `None` directly. The bare-variant constructor uses Unit as
        // the value type to match Option's `None` arm.
        let return_err = self.create_value(hir_result_ty.clone(), HirValueKind::Instruction);
        match target {
            TryTarget::Result { .. } => {
                let err_value = self.create_value(hir_err_ty.clone(), HirValueKind::Instruction);
                self.add_instruction(
                    err_block_id,
                    HirInstruction::ExtractValue {
                        result: err_value,
                        ty: hir_err_ty.clone(),
                        aggregate: inner_result_val,
                        indices: vec![1],
                    },
                );
                self.add_instruction(
                    err_block_id,
                    HirInstruction::CreateUnion {
                        result: return_err,
                        union_ty: hir_result_ty.clone(),
                        variant_index: 1, // Err
                        value: err_value,
                    },
                );
            }
            TryTarget::Option { .. } => {
                // None has no payload; CreateUnion still requires a
                // value slot, so feed it an empty-struct constant
                // (the same shape `TypedLiteral::Unit` lowers to).
                let unit_val = self.create_value(
                    HirType::Void,
                    HirValueKind::Constant(crate::hir::HirConstant::Struct(vec![])),
                );
                self.add_instruction(
                    err_block_id,
                    HirInstruction::CreateUnion {
                        result: return_err,
                        union_ty: hir_result_ty.clone(),
                        variant_index: 1, // None
                        value: unit_val,
                    },
                );
            }
        }

        // Early return with the constructed Err / None
        self.term_dirty.push(err_block_id);
        self.function
            .blocks
            .get_mut(&err_block_id)
            .unwrap()
            .terminator = HirTerminator::Return {
            values: vec![return_err],
        };

        // CONTINUE BLOCK: This block continues normal execution
        // Set continuation_block so that subsequent statements in the same
        // logical block are added to continue_block instead of the original block.
        // This enables chained try expressions like:
        //   const a = try get_a();
        //   const b = try get_b();
        // where the second try needs to be in continue_block from the first.
        self.continuation_block = Some(continue_block_id);

        // Since ok_value was extracted in block_id (before the branch),
        // we return ok_value directly. This works because:
        // 1. If control flows to continue_block (is_ok == true), ok_value is valid
        // 2. If control flows to err_block, we early return, so ok_value isn't used

        // Return the ok_value which was extracted in block_id
        Ok(ok_value)
    }

    /// Classify the target of a `?` operator. Supports both
    /// `Option<T>` (1 type arg, None has no payload) and
    /// `Result<T, E>` (2 type args, Err carries the value).
    fn classify_try_target(&self, ty: &Type) -> CompilerResult<TryTarget> {
        match ty {
            Type::Result { ok_type, err_type } => Ok(TryTarget::Result {
                ok: ok_type.as_ref().clone(),
                err: err_type.as_ref().clone(),
            }),
            Type::Optional(inner) => Ok(TryTarget::Option {
                inner: inner.as_ref().clone(),
            }),
            Type::Named { type_args, id, .. } => {
                let name = self
                    .type_registry
                    .get_type_by_id(*id)
                    .and_then(|t| t.name.resolve_global());
                match (name.as_deref(), type_args.len()) {
                    (Some("Option"), 1) => Ok(TryTarget::Option {
                        inner: type_args[0].clone(),
                    }),
                    (Some("Result"), 2) => Ok(TryTarget::Result {
                        ok: type_args[0].clone(),
                        err: type_args[1].clone(),
                    }),
                    // Fall back to legacy heuristic so existing
                    // Result-using code that surfaces as 2-arg
                    // Named still works without name resolution.
                    (_, 2) => Ok(TryTarget::Result {
                        ok: type_args[0].clone(),
                        err: type_args[1].clone(),
                    }),
                    (_, 1) => Ok(TryTarget::Option {
                        inner: type_args[0].clone(),
                    }),
                    _ => Err(crate::CompilerError::Lowering(format!(
                        "? operator requires Option<T> or Result<T, E>, found type with {} args",
                        type_args.len()
                    ))),
                }
            }
            _ => Err(crate::CompilerError::Lowering(
                "? operator requires Option<T> or Result<T, E>".to_string(),
            )),
        }
    }

    /// Extract T and E from Result<T, E> type
    /// Returns (T, E) if successful, error otherwise
    fn extract_result_type_args(&self, ty: &Type) -> CompilerResult<(Type, Type)> {
        match ty {
            // Direct Result type (from Zig's !T error union)
            Type::Result { ok_type, err_type } => {
                Ok((ok_type.as_ref().clone(), err_type.as_ref().clone()))
            }
            Type::Named { type_args, .. } => {
                // For now, we assume any Named type with 2 type arguments could be Result
                // Type checker should ensure only Result<T, E> can use ? operator
                // TODO: Add explicit check for Result TypeId when TypeRegistry API supports it
                if type_args.len() == 2 {
                    return Ok((type_args[0].clone(), type_args[1].clone()));
                }

                Err(crate::CompilerError::Lowering(format!(
                    "? operator requires Result<T, E> type with 2 type arguments, found {} type arguments",
                    type_args.len()
                )))
            }
            _ => Err(crate::CompilerError::Lowering(
                "? operator requires Result<T, E> type, found non-generic type".to_string(),
            )),
        }
    }

    /// Test if a pattern matches a scrutinee value
    /// Returns a boolean HIR value indicating match success
    fn translate_pattern_branch(
        &mut self,
        block_id: HirId,
        pattern: &zyntax_typed_ast::TypedNode<zyntax_typed_ast::typed_ast::TypedPattern>,
        scrutinee_val: HirId,
        scrutinee_ty: &Type,
        true_target: HirId,
        false_target: HirId,
    ) -> CompilerResult<()> {
        use zyntax_typed_ast::typed_ast::TypedPattern;

        match &pattern.node {
            TypedPattern::Wildcard => {
                self.set_pattern_branch(block_id, true_target);
                Ok(())
            }
            TypedPattern::Identifier { name, .. } => {
                self.write_variable(*name, block_id, scrutinee_val);
                self.var_types
                    .insert(*name, self.convert_type(scrutinee_ty));
                self.var_typed_ast_types.insert(*name, scrutinee_ty.clone());
                self.set_pattern_branch(block_id, true_target);
                Ok(())
            }
            TypedPattern::Enum {
                name,
                variant,
                fields,
            } => self.translate_enum_pattern_branch(
                block_id,
                Some(name),
                variant,
                fields,
                scrutinee_val,
                scrutinee_ty,
                true_target,
                false_target,
            ),
            TypedPattern::Constructor {
                constructor,
                pattern: inner_pattern,
            } => {
                if let Type::Unresolved(variant) = constructor {
                    let (_, payload_types) =
                        self.enum_pattern_variant(None, variant, scrutinee_ty)?;
                    let field_patterns = if payload_types.is_empty() {
                        &[][..]
                    } else {
                        std::slice::from_ref(inner_pattern.as_ref())
                    };
                    self.translate_enum_pattern_branch(
                        block_id,
                        None,
                        variant,
                        field_patterns,
                        scrutinee_val,
                        scrutinee_ty,
                        true_target,
                        false_target,
                    )
                } else {
                    let condition = self.translate_pattern_test(
                        block_id,
                        pattern,
                        scrutinee_val,
                        scrutinee_ty,
                    )?;
                    let exit_block = self.continuation_block.take().unwrap_or(block_id);
                    self.set_pattern_cond_branch(exit_block, condition, true_target, false_target);
                    Ok(())
                }
            }
            _ => {
                let condition =
                    self.translate_pattern_test(block_id, pattern, scrutinee_val, scrutinee_ty)?;
                let exit_block = self.continuation_block.take().unwrap_or(block_id);
                self.set_pattern_cond_branch(exit_block, condition, true_target, false_target);
                Ok(())
            }
        }
    }

    fn translate_enum_pattern_branch(
        &mut self,
        block_id: HirId,
        enum_name: Option<&InternedString>,
        variant_name: &InternedString,
        field_patterns: &[zyntax_typed_ast::TypedNode<zyntax_typed_ast::typed_ast::TypedPattern>],
        scrutinee_val: HirId,
        scrutinee_ty: &Type,
        true_target: HirId,
        false_target: HirId,
    ) -> CompilerResult<()> {
        let (variant_index, payload_types) =
            self.enum_pattern_variant(enum_name, variant_name, scrutinee_ty)?;
        if payload_types.len() != field_patterns.len() {
            return Err(crate::CompilerError::Analysis(format!(
                "variant `{variant_name}` has {} fields but the pattern supplies {}",
                payload_types.len(),
                field_patterns.len()
            )));
        }

        let tag_matches = self.emit_enum_pattern_tag_test(block_id, scrutinee_val, variant_index);
        if field_patterns.is_empty() {
            self.set_pattern_cond_branch(block_id, tag_matches, true_target, false_target);
            return Ok(());
        }

        let payload_block = self.create_pattern_block();
        self.set_pattern_cond_branch(block_id, tag_matches, payload_block, false_target);

        let payload_hir_types = payload_types
            .iter()
            .map(|ty| self.convert_type(ty))
            .collect::<Vec<_>>();
        let payload_ty = if payload_hir_types.len() == 1 {
            payload_hir_types[0].clone()
        } else {
            HirType::Struct(crate::hir::HirStructType {
                name: None,
                fields: payload_hir_types.clone().into(),
                packed: false,
            })
        };
        let payload_val = self.create_value(payload_ty.clone(), HirValueKind::Instruction);
        self.add_instruction(
            payload_block,
            HirInstruction::ExtractUnionValue {
                result: payload_val,
                ty: payload_ty,
                union_val: scrutinee_val,
                variant_index,
            },
        );

        let mut field_values = Vec::with_capacity(field_patterns.len());
        for (index, field_ty) in payload_hir_types.iter().enumerate() {
            if payload_hir_types.len() == 1 {
                field_values.push(payload_val);
            } else {
                let field_val = self.create_value(field_ty.clone(), HirValueKind::Instruction);
                self.add_instruction(
                    payload_block,
                    HirInstruction::ExtractValue {
                        result: field_val,
                        aggregate: payload_val,
                        indices: vec![u32::try_from(index).unwrap_or(u32::MAX)],
                        ty: field_ty.clone(),
                    },
                );
                field_values.push(field_val);
            }
        }

        let mut current_block = payload_block;
        for (index, ((field_pattern, field_type), field_value)) in field_patterns
            .iter()
            .zip(payload_types.iter())
            .zip(field_values)
            .enumerate()
        {
            let field_success = if index + 1 == field_patterns.len() {
                true_target
            } else {
                self.create_pattern_block()
            };
            self.translate_pattern_branch(
                current_block,
                field_pattern,
                field_value,
                field_type,
                field_success,
                false_target,
            )?;
            current_block = field_success;
        }
        Ok(())
    }

    fn enum_pattern_variant(
        &self,
        enum_name: Option<&InternedString>,
        variant_name: &InternedString,
        scrutinee_ty: &Type,
    ) -> CompilerResult<(u32, Vec<Type>)> {
        match scrutinee_ty {
            Type::Named { id, type_args, .. } => {
                let type_def = self.type_registry.get_type_by_id(*id).ok_or_else(|| {
                    crate::CompilerError::Analysis(format!(
                        "enum pattern refers to unknown type {id:?}"
                    ))
                })?;
                if let Some(enum_name) = enum_name {
                    if type_def.name != *enum_name {
                        return Err(crate::CompilerError::Analysis(format!(
                            "enum pattern names `{enum_name}` but the scrutinee is `{}`",
                            type_def.name
                        )));
                    }
                }
                let zyntax_typed_ast::TypeKind::Enum { variants } = &type_def.kind else {
                    return Err(crate::CompilerError::Analysis(format!(
                        "pattern type `{}` is not an enum",
                        type_def.name
                    )));
                };
                let (index, variant) = variants
                    .iter()
                    .enumerate()
                    .find(|(_, variant)| variant.name == *variant_name)
                    .ok_or_else(|| {
                        crate::CompilerError::Analysis(format!(
                            "unknown variant `{variant_name}` for enum `{}`",
                            type_def.name
                        ))
                    })?;
                let declared_types = match &variant.fields {
                    zyntax_typed_ast::VariantFields::Unit => vec![],
                    zyntax_typed_ast::VariantFields::Tuple(types) => types.clone(),
                    zyntax_typed_ast::VariantFields::Named(fields) => {
                        fields.iter().map(|field| field.ty.clone()).collect()
                    }
                };
                let payload_types = declared_types
                    .into_iter()
                    .map(|ty| {
                        zyntax_typed_ast::TypeRegistry::substitute_type_params(
                            &ty,
                            &type_def.type_params,
                            type_args,
                        )
                    })
                    .collect();
                Ok((u32::try_from(index).unwrap_or(u32::MAX), payload_types))
            }
            Type::Union(members) => members
                .iter()
                .enumerate()
                .find(|(index, _)| crate::hir::union_variant_name(*index) == *variant_name)
                .map(|(index, ty)| (index as u32, vec![ty.clone()]))
                .ok_or_else(|| {
                    crate::CompilerError::Analysis(format!(
                        "unknown union alternative `{variant_name}`"
                    ))
                }),
            Type::Optional(inner) => match variant_name.as_str() {
                Some("Some") => Ok((1, vec![inner.as_ref().clone()])),
                Some("None") => Ok((0, vec![])),
                _ => Err(crate::CompilerError::Analysis(format!(
                    "unknown variant `{variant_name}` for Option"
                ))),
            },
            Type::Result { ok_type, err_type } => match variant_name.as_str() {
                Some("Ok") => Ok((0, vec![ok_type.as_ref().clone()])),
                Some("Err") => Ok((1, vec![err_type.as_ref().clone()])),
                _ => Err(crate::CompilerError::Analysis(format!(
                    "unknown variant `{variant_name}` for Result"
                ))),
            },
            _ => Err(crate::CompilerError::Analysis(format!(
                "enum variant pattern `{variant_name}` requires an enum scrutinee, found {scrutinee_ty:?}"
            ))),
        }
    }

    fn emit_enum_pattern_tag_test(
        &mut self,
        block_id: HirId,
        scrutinee_val: HirId,
        variant_index: u32,
    ) -> HirId {
        let tag_val = self.create_value(HirType::U32, HirValueKind::Instruction);
        self.add_instruction(
            block_id,
            HirInstruction::GetUnionDiscriminant {
                result: tag_val,
                union_val: scrutinee_val,
            },
        );
        let expected_val = self.create_value(
            HirType::U32,
            HirValueKind::Constant(crate::hir::HirConstant::U32(variant_index)),
        );
        let tag_matches = self.create_value(HirType::Bool, HirValueKind::Instruction);
        self.add_instruction(
            block_id,
            HirInstruction::Binary {
                op: crate::hir::BinaryOp::Eq,
                result: tag_matches,
                ty: HirType::U32,
                left: tag_val,
                right: expected_val,
            },
        );
        tag_matches
    }

    fn create_pattern_block(&mut self) -> HirId {
        let block_id = HirId::new();
        self.function
            .blocks
            .insert(block_id, HirBlock::new(block_id));
        self.definitions.insert(block_id, IdMap::default());
        block_id
    }

    fn set_pattern_branch(&mut self, block_id: HirId, target: HirId) {
        self.term_dirty.push(block_id);
        self.function.blocks.get_mut(&block_id).unwrap().terminator =
            HirTerminator::Branch { target };
    }

    fn set_pattern_cond_branch(
        &mut self,
        block_id: HirId,
        condition: HirId,
        true_target: HirId,
        false_target: HirId,
    ) {
        self.term_dirty.push(block_id);
        self.function.blocks.get_mut(&block_id).unwrap().terminator = HirTerminator::CondBranch {
            condition,
            true_target,
            false_target,
        };
    }

    fn translate_pattern_test(
        &mut self,
        block_id: HirId,
        pattern: &zyntax_typed_ast::TypedNode<zyntax_typed_ast::typed_ast::TypedPattern>,
        scrutinee_val: HirId,
        scrutinee_ty: &Type,
    ) -> CompilerResult<HirId> {
        use zyntax_typed_ast::typed_ast::{TypedLiteralPattern, TypedPattern};

        log::debug!("[SSA] translate_pattern_test: pattern={:?}", pattern.node);

        match &pattern.node {
            // Wildcard always matches
            TypedPattern::Wildcard => {
                let true_val = self.create_value(
                    HirType::Bool,
                    HirValueKind::Constant(crate::hir::HirConstant::Bool(true)),
                );
                Ok(true_val)
            }

            // Variable binding always matches (and binds the value)
            TypedPattern::Identifier {
                name,
                mutability: _,
            } => {
                // Bind the scrutinee to this variable name
                self.write_variable(*name, block_id, scrutinee_val);

                // Pattern always matches
                let true_val = self.create_value(
                    HirType::Bool,
                    HirValueKind::Constant(crate::hir::HirConstant::Bool(true)),
                );
                Ok(true_val)
            }

            // Literal pattern: compare scrutinee with literal value
            TypedPattern::Literal(lit_pattern) => {
                self.translate_literal_pattern_test(block_id, lit_pattern, scrutinee_val)
            }

            // Tuple pattern: check each element
            TypedPattern::Tuple(element_patterns) => self.translate_tuple_pattern_test(
                block_id,
                element_patterns,
                scrutinee_val,
                scrutinee_ty,
            ),

            // Struct pattern: check fields
            TypedPattern::Struct { name, fields } => self.translate_struct_pattern_test(
                block_id,
                name,
                fields,
                scrutinee_val,
                scrutinee_ty,
            ),

            // Enum variant pattern: check tag and fields
            TypedPattern::Enum {
                name,
                variant,
                fields,
            } => self.translate_enum_pattern_test(
                block_id,
                name,
                variant,
                fields,
                scrutinee_val,
                scrutinee_ty,
            ),

            // Or pattern: test each sub-pattern and OR results
            TypedPattern::Or(patterns) => {
                let mut result = None;

                for sub_pattern in patterns {
                    let sub_result = self.translate_pattern_test(
                        block_id,
                        sub_pattern,
                        scrutinee_val,
                        scrutinee_ty,
                    )?;

                    result = Some(if let Some(prev_result) = result {
                        // OR: prev_result || sub_result
                        let or_result = self.create_value(HirType::Bool, HirValueKind::Instruction);
                        let or_inst = HirInstruction::Binary {
                            op: crate::hir::BinaryOp::Or,
                            result: or_result,
                            ty: HirType::Bool,
                            left: prev_result,
                            right: sub_result,
                        };

                        self.add_instruction(block_id, or_inst);

                        or_result
                    } else {
                        sub_result
                    });
                }

                result.ok_or_else(|| {
                    crate::CompilerError::Analysis(
                        "Or pattern must have at least one sub-pattern".to_string(),
                    )
                })
            }

            // Array pattern: check each element (similar to tuple)
            TypedPattern::Array(element_patterns) => {
                use zyntax_typed_ast::Type as FrontendType;

                // Extract array element type
                let element_type = match scrutinee_ty {
                    FrontendType::Array { element_type, .. } => element_type,
                    _ => {
                        return Err(crate::CompilerError::Analysis(format!(
                            "Expected array type for array pattern, got {:?}",
                            scrutinee_ty
                        )));
                    }
                };

                // Test each element
                let mut result = None;

                for (idx, pattern) in element_patterns.iter().enumerate() {
                    // Extract element from array using GetElementPtr
                    let elem_ptr = self.create_value(
                        HirType::Ptr(std::sync::Arc::new(self.convert_type(element_type))),
                        HirValueKind::Instruction,
                    );

                    let gep_inst = HirInstruction::GetElementPtr {
                        result: elem_ptr,
                        ptr: scrutinee_val,
                        indices: vec![self.create_value(
                            HirType::I64,
                            HirValueKind::Constant(crate::hir::HirConstant::I64(idx as i64)),
                        )],
                        ty: self.convert_type(element_type),
                    };

                    self.add_instruction(block_id, gep_inst);

                    // Load element value
                    let elem_val = self
                        .create_value(self.convert_type(element_type), HirValueKind::Instruction);
                    let load_inst = HirInstruction::Load {
                        result: elem_val,
                        ptr: elem_ptr,
                        ty: self.convert_type(element_type),
                        align: 8,
                        volatile: false,
                    };

                    self.add_instruction(block_id, load_inst);

                    // Test pattern against element
                    let elem_test =
                        self.translate_pattern_test(block_id, pattern, elem_val, element_type)?;

                    // AND with previous results
                    result = Some(if let Some(prev_result) = result {
                        let and_result =
                            self.create_value(HirType::Bool, HirValueKind::Instruction);
                        let and_inst = HirInstruction::Binary {
                            op: crate::hir::BinaryOp::And,
                            result: and_result,
                            ty: HirType::Bool,
                            left: prev_result,
                            right: elem_test,
                        };

                        self.add_instruction(block_id, and_inst);

                        and_result
                    } else {
                        elem_test
                    });
                }

                result.ok_or_else(|| {
                    crate::CompilerError::Analysis(
                        "Array pattern must have at least one element".to_string(),
                    )
                })
            }

            // At pattern: binding @ pattern (e.g., x @ Some(y))
            TypedPattern::At {
                name,
                mutability: _,
                pattern: inner_pattern,
            } => {
                // Bind the scrutinee to the name
                self.write_variable(*name, block_id, scrutinee_val);

                // Then test the inner pattern
                self.translate_pattern_test(block_id, inner_pattern, scrutinee_val, scrutinee_ty)
            }

            // Range pattern: test if value is in range
            TypedPattern::Range {
                start,
                end,
                inclusive,
            } => {
                // Test: start <= scrutinee && scrutinee <= end (if inclusive)
                //       start <= scrutinee && scrutinee < end (if exclusive)

                // Get start literal value
                let start_val = self.translate_literal_pattern_to_value(start)?;

                // Test: start <= scrutinee
                let ge_result = self.create_value(HirType::Bool, HirValueKind::Instruction);
                let ge_inst = HirInstruction::Binary {
                    op: crate::hir::BinaryOp::Ge,
                    result: ge_result,
                    ty: HirType::Bool,
                    left: scrutinee_val,
                    right: start_val,
                };

                self.add_instruction(block_id, ge_inst);

                // Get end literal value
                let end_val = self.translate_literal_pattern_to_value(end)?;

                // Test: scrutinee <= end (or < end if not inclusive)
                let le_or_lt_op = if *inclusive {
                    crate::hir::BinaryOp::Le
                } else {
                    crate::hir::BinaryOp::Lt
                };

                let le_result = self.create_value(HirType::Bool, HirValueKind::Instruction);
                let le_inst = HirInstruction::Binary {
                    op: le_or_lt_op,
                    result: le_result,
                    ty: HirType::Bool,
                    left: scrutinee_val,
                    right: end_val,
                };

                self.add_instruction(block_id, le_inst);

                // AND both conditions
                let final_result = self.create_value(HirType::Bool, HirValueKind::Instruction);
                let and_inst = HirInstruction::Binary {
                    op: crate::hir::BinaryOp::And,
                    result: final_result,
                    ty: HirType::Bool,
                    left: ge_result,
                    right: le_result,
                };

                self.add_instruction(block_id, and_inst);

                Ok(final_result)
            }

            // Reference pattern: dereference and test inner pattern
            TypedPattern::Reference {
                pattern: inner_pattern,
                mutability: _,
            } => {
                // Dereference the scrutinee
                let deref_ty = self.convert_type(&inner_pattern.ty);
                let deref_val = self.create_value(deref_ty.clone(), HirValueKind::Instruction);

                let load_inst = HirInstruction::Load {
                    result: deref_val,
                    ptr: scrutinee_val,
                    ty: deref_ty,
                    align: 8,
                    volatile: false,
                };

                self.add_instruction(block_id, load_inst);

                // Test inner pattern on dereferenced value
                self.translate_pattern_test(block_id, inner_pattern, deref_val, &inner_pattern.ty)
            }

            // TODO: Implement remaining pattern types (Slice, Box, Guard, Rest, etc.)
            _ => {
                // For unimplemented patterns, return true (always match)
                // TODO: Add proper error reporting
                let true_val = self.create_value(
                    HirType::Bool,
                    HirValueKind::Constant(crate::hir::HirConstant::Bool(true)),
                );
                Ok(true_val)
            }
        }
    }

    /// Convert a literal pattern to a HIR value (for range patterns)
    fn translate_literal_pattern_to_value(
        &mut self,
        lit_pattern: &zyntax_typed_ast::TypedNode<zyntax_typed_ast::typed_ast::TypedLiteralPattern>,
    ) -> CompilerResult<HirId> {
        use zyntax_typed_ast::typed_ast::TypedLiteralPattern;

        let val = match &lit_pattern.node {
            TypedLiteralPattern::Integer(i) => self.create_value(
                HirType::I64,
                HirValueKind::Constant(crate::hir::HirConstant::I64(*i as i64)),
            ),
            TypedLiteralPattern::Float(f) => self.create_value(
                HirType::F64,
                HirValueKind::Constant(crate::hir::HirConstant::F64(*f)),
            ),
            TypedLiteralPattern::Char(c) => self.create_value(
                HirType::I32,
                HirValueKind::Constant(crate::hir::HirConstant::I32(*c as i32)),
            ),
            _ => {
                return Err(crate::CompilerError::Analysis(
                    "Only integer, float, and char literals supported in range patterns"
                        .to_string(),
                ));
            }
        };

        Ok(val)
    }

    /// A comparison of two strings, by content: a call to the runtime's
    /// comparison, its answer tested against a constant. `None` when the
    /// operands are not two strings; one that is a null literal is asked
    /// about by address.
    fn emit_string_comparison(
        &mut self,
        block_id: HirId,
        op: &zyntax_typed_ast::typed_ast::BinaryOp,
        left: HirId,
        right: HirId,
    ) -> Option<HirId> {
        use crate::hir::BinaryOp;
        use zyntax_typed_ast::typed_ast::BinaryOp as FrontendOp;
        let is_string = |id: &HirId| {
            self.function.values.get(id).is_some_and(|v| {
                matches!(&v.ty, HirType::Ptr(inner) if **inner == HirType::I8)
                    && !matches!(v.kind, HirValueKind::Constant(_))
            })
        };
        if !is_string(&left) || !is_string(&right) {
            return None;
        }
        let (symbol, test) = match op {
            FrontendOp::Eq => (crate::string_intrinsics::STRING_EQUALS, BinaryOp::Ne),
            FrontendOp::Ne => (crate::string_intrinsics::STRING_EQUALS, BinaryOp::Eq),
            FrontendOp::Lt => (crate::string_intrinsics::STRING_COMPARE, BinaryOp::Lt),
            FrontendOp::Le => (crate::string_intrinsics::STRING_COMPARE, BinaryOp::Le),
            FrontendOp::Gt => (crate::string_intrinsics::STRING_COMPARE, BinaryOp::Gt),
            FrontendOp::Ge => (crate::string_intrinsics::STRING_COMPARE, BinaryOp::Ge),
            _ => return None,
        };
        let answer = self.create_value(HirType::I32, HirValueKind::Instruction);
        self.add_instruction(
            block_id,
            HirInstruction::Call {
                result: Some(answer),
                callee: crate::hir::HirCallable::Symbol(symbol.to_string()),
                args: vec![left, right],
                type_args: vec![],
                const_args: vec![],
                is_tail: false,
            },
        );
        let zero = self.create_value(HirType::I32, HirValueKind::Constant(HirConstant::I32(0)));
        let result = self.create_value(HirType::Bool, HirValueKind::Instruction);
        self.add_instruction(
            block_id,
            HirInstruction::Binary {
                op: test,
                result,
                ty: HirType::I32,
                left: answer,
                right: zero,
            },
        );
        Some(result)
    }

    /// Test literal pattern match
    fn translate_literal_pattern_test(
        &mut self,
        block_id: HirId,
        lit_pattern: &zyntax_typed_ast::typed_ast::TypedLiteralPattern,
        scrutinee_val: HirId,
    ) -> CompilerResult<HirId> {
        use zyntax_typed_ast::typed_ast::TypedLiteralPattern;

        // Create HIR constant for the literal
        let lit_val = match lit_pattern {
            TypedLiteralPattern::Integer(i) => self.create_value(
                HirType::I64,
                HirValueKind::Constant(crate::hir::HirConstant::I64(*i as i64)),
            ),
            TypedLiteralPattern::Float(f) => self.create_value(
                HirType::F64,
                HirValueKind::Constant(crate::hir::HirConstant::F64(*f)),
            ),
            TypedLiteralPattern::Bool(b) => self.create_value(
                HirType::Bool,
                HirValueKind::Constant(crate::hir::HirConstant::Bool(*b)),
            ),
            TypedLiteralPattern::String(_s) => {
                // TODO: String comparison requires runtime support
                // For now, always return true
                return Ok(self.create_value(
                    HirType::Bool,
                    HirValueKind::Constant(crate::hir::HirConstant::Bool(true)),
                ));
            }
            TypedLiteralPattern::Char(c) => {
                self.create_value(
                    HirType::I32, // Chars are i32
                    HirValueKind::Constant(crate::hir::HirConstant::I32(*c as i32)),
                )
            }
            TypedLiteralPattern::Byte(b) => self.create_value(
                HirType::I8,
                HirValueKind::Constant(crate::hir::HirConstant::I8(*b as i8)),
            ),
            TypedLiteralPattern::ByteString(_bs) => {
                // TODO: ByteString comparison requires runtime support
                // For now, always return true
                return Ok(self.create_value(
                    HirType::Bool,
                    HirValueKind::Constant(crate::hir::HirConstant::Bool(true)),
                ));
            }
            TypedLiteralPattern::Unit => {
                // Unit always matches
                return Ok(self.create_value(
                    HirType::Bool,
                    HirValueKind::Constant(crate::hir::HirConstant::Bool(true)),
                ));
            }
            TypedLiteralPattern::Null => {
                // Null always matches null values
                return Ok(self.create_value(
                    HirType::Bool,
                    HirValueKind::Constant(crate::hir::HirConstant::Bool(true)),
                ));
            }
        };

        // Generate equality comparison
        let cmp_result = self.create_value(HirType::Bool, HirValueKind::Instruction);
        let cmp_inst = HirInstruction::Binary {
            op: crate::hir::BinaryOp::Eq,
            result: cmp_result,
            ty: HirType::Bool,
            left: scrutinee_val,
            right: lit_val,
        };

        self.add_instruction(block_id, cmp_inst);

        Ok(cmp_result)
    }

    /// Test tuple pattern match
    fn translate_tuple_pattern_test(
        &mut self,
        block_id: HirId,
        element_patterns: &[zyntax_typed_ast::TypedNode<
            zyntax_typed_ast::typed_ast::TypedPattern,
        >],
        scrutinee_val: HirId,
        scrutinee_ty: &Type,
    ) -> CompilerResult<HirId> {
        use zyntax_typed_ast::Type as FrontendType;

        // Extract tuple element types
        let element_types = match scrutinee_ty {
            FrontendType::Tuple(types) => types,
            _ => {
                return Err(crate::CompilerError::Analysis(format!(
                    "Expected tuple type for tuple pattern, got {:?}",
                    scrutinee_ty
                )));
            }
        };

        if element_patterns.len() != element_types.len() {
            return Err(crate::CompilerError::Analysis(format!(
                "Tuple pattern has {} elements but type has {}",
                element_patterns.len(),
                element_types.len()
            )));
        }

        // Test each element
        let mut result = None;

        for (idx, (pattern, elem_ty)) in element_patterns
            .iter()
            .zip(element_types.iter())
            .enumerate()
        {
            // Extract element from tuple
            let elem_val = self.create_value(self.convert_type(elem_ty), HirValueKind::Instruction);
            let extract_inst = HirInstruction::ExtractValue {
                result: elem_val,
                aggregate: scrutinee_val,
                indices: vec![idx as u32],
                ty: self.convert_type(elem_ty),
            };

            self.add_instruction(block_id, extract_inst);

            // Test pattern against element
            let elem_test = self.translate_pattern_test(block_id, pattern, elem_val, elem_ty)?;

            // AND with previous results
            result = Some(if let Some(prev_result) = result {
                let and_result = self.create_value(HirType::Bool, HirValueKind::Instruction);
                let and_inst = HirInstruction::Binary {
                    op: crate::hir::BinaryOp::And,
                    result: and_result,
                    ty: HirType::Bool,
                    left: prev_result,
                    right: elem_test,
                };

                self.add_instruction(block_id, and_inst);

                and_result
            } else {
                elem_test
            });
        }

        result.ok_or_else(|| {
            crate::CompilerError::Analysis(
                "Tuple pattern must have at least one element".to_string(),
            )
        })
    }

    /// Test struct pattern match
    ///
    /// Extracts each field from the struct and recursively tests the field pattern.
    /// All field tests must pass (AND logic).
    fn translate_struct_pattern_test(
        &mut self,
        block_id: HirId,
        struct_name: &InternedString,
        field_patterns: &[zyntax_typed_ast::typed_ast::TypedFieldPattern],
        scrutinee_val: HirId,
        scrutinee_ty: &Type,
    ) -> CompilerResult<HirId> {
        use zyntax_typed_ast::Type as FrontendType;

        // If no fields to match, always succeeds
        if field_patterns.is_empty() {
            let true_val = self.create_value(
                HirType::Bool,
                HirValueKind::Constant(crate::hir::HirConstant::Bool(true)),
            );
            return Ok(true_val);
        }

        // Validate scrutinee is a struct type
        match scrutinee_ty {
            FrontendType::Struct { .. } | FrontendType::Named { .. } => {
                // Valid struct types
            }
            _ => {
                return Err(crate::CompilerError::Analysis(format!(
                    "Expected struct type for struct pattern, got {:?}",
                    scrutinee_ty
                )));
            }
        };

        // Test each field pattern
        let mut result = None;

        for field_pattern in field_patterns {
            // Get field index from TypeRegistry
            let field_index = self.get_field_index(scrutinee_ty, &field_pattern.name)?;

            // Extract field value from struct
            let field_ty = self.convert_type(&field_pattern.pattern.ty);
            let field_val = self.create_value(field_ty.clone(), HirValueKind::Instruction);

            let extract_inst = HirInstruction::ExtractValue {
                result: field_val,
                aggregate: scrutinee_val,
                indices: vec![field_index],
                ty: field_ty,
            };

            self.add_instruction(block_id, extract_inst);

            // Recursively test the field pattern
            let field_test = self.translate_pattern_test(
                block_id,
                &field_pattern.pattern,
                field_val,
                &field_pattern.pattern.ty,
            )?;

            // AND with previous results
            result = Some(if let Some(prev_result) = result {
                let and_result = self.create_value(HirType::Bool, HirValueKind::Instruction);
                let and_inst = HirInstruction::Binary {
                    op: crate::hir::BinaryOp::And,
                    result: and_result,
                    ty: HirType::Bool,
                    left: prev_result,
                    right: field_test,
                };

                self.add_instruction(block_id, and_inst);

                and_result
            } else {
                field_test
            });
        }

        result.ok_or_else(|| {
            crate::CompilerError::Analysis(
                "Struct pattern must have at least one field".to_string(),
            )
        })
    }

    /// Test enum pattern match
    ///
    /// Checks if the enum discriminant matches the variant tag, then extracts
    /// and tests the payload fields if the tag matches.
    fn translate_enum_pattern_test(
        &mut self,
        block_id: HirId,
        enum_name: &InternedString,
        variant_name: &InternedString,
        field_patterns: &[zyntax_typed_ast::TypedNode<zyntax_typed_ast::typed_ast::TypedPattern>],
        scrutinee_val: HirId,
        scrutinee_ty: &Type,
    ) -> CompilerResult<HirId> {
        let (variant_index, payload_types) = match scrutinee_ty {
            Type::Named { id, type_args, .. } => {
                let type_def = self.type_registry.get_type_by_id(*id).ok_or_else(|| {
                    crate::CompilerError::Analysis(format!(
                        "enum pattern refers to unknown type {id:?}"
                    ))
                })?;
                if type_def.name != *enum_name {
                    return Err(crate::CompilerError::Analysis(format!(
                        "enum pattern names `{enum_name}` but the scrutinee is `{}`",
                        type_def.name
                    )));
                }
                let zyntax_typed_ast::TypeKind::Enum { variants } = &type_def.kind else {
                    return Err(crate::CompilerError::Analysis(format!(
                        "pattern type `{enum_name}` is not an enum"
                    )));
                };
                let (index, variant) = variants
                    .iter()
                    .enumerate()
                    .find(|(_, variant)| variant.name == *variant_name)
                    .ok_or_else(|| {
                        crate::CompilerError::Analysis(format!(
                            "unknown variant `{variant_name}` for enum `{enum_name}`"
                        ))
                    })?;
                let declared_types = match &variant.fields {
                    zyntax_typed_ast::VariantFields::Unit => vec![],
                    zyntax_typed_ast::VariantFields::Tuple(types) => types.clone(),
                    zyntax_typed_ast::VariantFields::Named(fields) => {
                        fields.iter().map(|field| field.ty.clone()).collect()
                    }
                };
                let payload_types = declared_types
                    .into_iter()
                    .map(|ty| {
                        zyntax_typed_ast::TypeRegistry::substitute_type_params(
                            &ty,
                            &type_def.type_params,
                            type_args,
                        )
                    })
                    .collect();
                (u32::try_from(index).unwrap_or(u32::MAX), payload_types)
            }
            Type::Optional(inner) => {
                if variant_name.as_str() == Some("Some") {
                    (1, vec![inner.as_ref().clone()])
                } else {
                    (0, vec![])
                }
            }
            Type::Result { ok_type, err_type } => {
                if variant_name.as_str() == Some("Err") {
                    (1, vec![err_type.as_ref().clone()])
                } else {
                    (0, vec![ok_type.as_ref().clone()])
                }
            }
            _ => {
                return Ok(self.create_value(
                    HirType::Bool,
                    HirValueKind::Constant(crate::hir::HirConstant::Bool(false)),
                ));
            }
        };
        if payload_types.len() != field_patterns.len() {
            return Err(crate::CompilerError::Analysis(format!(
                "variant `{variant_name}` has {} fields but the pattern supplies {}",
                payload_types.len(),
                field_patterns.len()
            )));
        }

        let tag_val = self.create_value(HirType::U32, HirValueKind::Instruction);
        self.add_instruction(
            block_id,
            HirInstruction::GetUnionDiscriminant {
                result: tag_val,
                union_val: scrutinee_val,
            },
        );
        let expected_val = self.create_value(
            HirType::U32,
            HirValueKind::Constant(crate::hir::HirConstant::U32(variant_index)),
        );
        let tag_matches = self.create_value(HirType::Bool, HirValueKind::Instruction);
        let tag_cmp_inst = HirInstruction::Binary {
            op: crate::hir::BinaryOp::Eq,
            result: tag_matches,
            ty: HirType::U32,
            left: tag_val,
            right: expected_val,
        };
        self.add_instruction(block_id, tag_cmp_inst);
        if field_patterns.is_empty() {
            return Ok(tag_matches);
        }

        let payload_hir_types = payload_types
            .iter()
            .map(|ty| self.convert_type(ty))
            .collect::<Vec<_>>();
        let payload_ty = if payload_hir_types.len() == 1 {
            payload_hir_types[0].clone()
        } else {
            HirType::Struct(crate::hir::HirStructType {
                name: None,
                fields: payload_hir_types.clone().into(),
                packed: false,
            })
        };
        let payload_val = self.create_value(payload_ty.clone(), HirValueKind::Instruction);
        self.add_instruction(
            block_id,
            HirInstruction::ExtractUnionValue {
                result: payload_val,
                ty: payload_ty,
                union_val: scrutinee_val,
                variant_index,
            },
        );
        let mut field_result = None;
        for (index, (field_pattern, field_type)) in
            field_patterns.iter().zip(payload_types.iter()).enumerate()
        {
            let field_val = if payload_hir_types.len() == 1 {
                payload_val
            } else {
                let field_ty = payload_hir_types[index].clone();
                let field_val = self.create_value(field_ty.clone(), HirValueKind::Instruction);
                self.add_instruction(
                    block_id,
                    HirInstruction::ExtractValue {
                        result: field_val,
                        aggregate: payload_val,
                        indices: vec![u32::try_from(index).unwrap_or(u32::MAX)],
                        ty: field_ty,
                    },
                );
                field_val
            };
            let field_test =
                self.translate_pattern_test(block_id, field_pattern, field_val, field_type)?;
            field_result = Some(if let Some(prev_result) = field_result {
                let and_result = self.create_value(HirType::Bool, HirValueKind::Instruction);
                let and_inst = HirInstruction::Binary {
                    op: crate::hir::BinaryOp::And,
                    result: and_result,
                    ty: HirType::Bool,
                    left: prev_result,
                    right: field_test,
                };

                self.add_instruction(block_id, and_inst);
                and_result
            } else {
                field_test
            });
        }
        if let Some(fields_match) = field_result {
            let final_result = self.create_value(HirType::Bool, HirValueKind::Instruction);
            let final_and_inst = HirInstruction::Binary {
                op: crate::hir::BinaryOp::And,
                result: final_result,
                ty: HirType::Bool,
                left: tag_matches,
                right: fields_match,
            };

            self.add_instruction(block_id, final_and_inst);
            Ok(final_result)
        } else {
            Ok(tag_matches)
        }
    }

    // ========== CLOSURE LOWERING ==========

    /// Translate a lambda/closure expression to HIR
    ///
    /// Current implementation: Basic infrastructure for closures
    /// - Detects captures vs. no captures
    /// - Creates environment struct for capturing closures
    /// - Allocates and initializes environment with captured values
    ///
    /// TODO (Gap 6 Phase 2 - requires architectural changes):
    /// - Generate separate HIR function for lambda body
    /// - Create thunk function with environment parameter
    /// - Return proper closure object {function_ptr, environment}
    /// - Implement indirect call for closure invocation
    ///
    /// Estimated remaining effort: 15-20 hours
    /// Requires: Separate SSA builder context for nested functions
    fn translate_closure(
        &mut self,
        block_id: HirId,
        lambda: &zyntax_typed_ast::typed_ast::TypedLambda,
        closure_ty: &Type,
    ) -> CompilerResult<HirId> {
        use zyntax_typed_ast::typed_ast::TypedLambdaBody;

        // Build function signature from lambda type or infer from params
        let (param_types, return_type) = match closure_ty {
            Type::Function {
                params,
                return_type,
                ..
            } => {
                let hir_params: Vec<HirType> =
                    params.iter().map(|p| self.convert_type(&p.ty)).collect();
                let hir_return = self.convert_type(return_type);
                (hir_params, hir_return)
            }
            _ => {
                // Infer from lambda params — each untyped param becomes I64
                let hir_params: Vec<HirType> = lambda
                    .params
                    .iter()
                    .map(|p| {
                        p.ty.as_ref()
                            .map(|t| self.convert_type(t))
                            .unwrap_or(HirType::I64)
                    })
                    .collect();
                // A lambda never writes a return type, so it comes from the
                // body — `def(x): x * 0.5` returns a float, not a machine
                // word. Anything the body doesn't settle keeps the I64 the
                // closure ABI has always used.
                let inferred = match &lambda.body {
                    TypedLambdaBody::Expression(expr) => {
                        crate::return_infer::returned_type_of(expr)
                    }
                    TypedLambdaBody::Block(block) => {
                        crate::return_infer::infer_from_body("", block)
                    }
                };
                let hir_return = if crate::return_infer::is_statically_settled(&inferred) {
                    self.convert_type(&inferred)
                } else {
                    HirType::I64
                };
                (hir_params, hir_return)
            }
        };

        // Generate a unique function ID for the lambda
        let lambda_func_id = HirId::new();
        let lambda_name = {
            let mut arena = self.arena.lock().unwrap();
            // Use Debug format since HirId inner field is private
            arena.intern_string(
                &format!("__lambda_{:?}", lambda_func_id)
                    .replace("-", "")
                    .chars()
                    .take(20)
                    .collect::<String>(),
            )
        };

        // Create HIR params for signature
        let hir_params: Vec<crate::hir::HirParam> = param_types
            .iter()
            .enumerate()
            .map(|(idx, ty)| {
                let param_name = {
                    let mut arena = self.arena.lock().unwrap();
                    arena.intern_string(&format!("arg{}", idx))
                };
                crate::hir::HirParam {
                    id: HirId::new(),
                    name: param_name,
                    ty: ty.clone(),
                    attributes: crate::hir::ParamAttributes::default(),
                    ownership: crate::hir::ParamOwnership::default(),
                }
            })
            .collect();

        // Create the lambda function signature
        let signature = crate::hir::HirFunctionSignature {
            params: hir_params.clone(),
            returns: vec![return_type.clone()],
            type_params: vec![],
            const_params: vec![],
            lifetime_params: vec![],
            is_variadic: false,
            is_async: false,
            is_fiber: false,
            effects: vec![],
            is_pure: false,
        };

        // Create entry block for lambda
        let entry_block_id = HirId::new();
        let mut entry_block = crate::hir::HirBlock {
            id: entry_block_id,
            label: None,
            phis: vec![],
            instructions: Vec::new(),
            terminator: crate::hir::HirTerminator::Unreachable,
            dominance_frontier: HashSet::new(),
            predecessors: Vec::new(),
            successors: Vec::new(),
        };

        // Create parameter values
        let param_values: Vec<(HirId, HirType)> =
            hir_params.iter().map(|p| (p.id, p.ty.clone())).collect();

        // Create the lambda HirFunction
        let mut lambda_func = HirFunction {
            id: lambda_func_id,
            name: lambda_name,
            signature,
            entry_block: entry_block_id,
            blocks: Default::default(),
            locals: Default::default(),
            values: Default::default(),
            previous_version: None,
            is_external: false,
            calling_convention: crate::hir::CallingConvention::C,
            attributes: crate::hir::FunctionAttributes::default(),
            link_name: None,
        };

        // Add parameter values to function
        for (idx, (param_id, param_ty)) in param_values.iter().enumerate() {
            lambda_func.values.insert(
                *param_id,
                crate::hir::HirValue {
                    id: *param_id,
                    ty: param_ty.clone(),
                    kind: crate::hir::HirValueKind::Parameter(idx as u32),
                    span: None,
                },
            );
        }

        // Collect outer scope variables for capture support
        // Get all variables defined in the current block that can be captured
        let outer_captures: IdMap<InternedString, HirId> =
            self.definitions.get(&block_id).cloned().unwrap_or_default();

        // Translate the lambda body through the REAL translator
        // (`translate_expression` / `process_statement`) rather than the
        // historic `translate_lambda_expr` mini-translator. The
        // mini-translator handled only `Literal` / `Variable` / `Binary`
        // and silently zeroed every other expression variant — including
        // `Call`, `MethodCall`, `Block`, `Field`, `If`, `Index` — so any
        // closure that actually did work compiled to a no-op `return 0`.
        //
        // The real translator operates on `self.function` and the per-
        // function context fields (`definitions`, `var_types`,
        // `sealed_blocks`, …). To run it against the lambda we
        // temporarily swap those fields, seed the lambda's entry-block
        // context with its params + outer captures, run the translation,
        // then pull the populated `HirFunction` back out and restore the
        // outer-function context — guarded by `swap`s so a translation
        // failure can't leak the lambda's state into the outer build.
        let result_val = {
            // Precompute the TypedAst-form return type before the swap —
            // `hir_type_to_typed_ast_type` borrows `self` immutably and
            // wouldn't fit inside the `std::mem::replace` below.
            let typed_ast_return_type = self.hir_type_to_typed_ast_type(&return_type);

            // Stash the lambda's entry block inside the function-being-
            // built so `add_instruction` / `create_value` can reach it.
            lambda_func.blocks.insert(entry_block_id, entry_block);

            // Swap the lambda into `self.function` and save the outer.
            let saved_function = std::mem::replace(&mut self.function, lambda_func);
            self.term_index = None;
            self.term_dirty.clear();
            let saved_definitions = std::mem::take(&mut self.definitions);
            let saved_incomplete_phis = std::mem::take(&mut self.incomplete_phis);
            let saved_var_counter = std::mem::take(&mut self.var_counter);
            let saved_var_types = std::mem::take(&mut self.var_types);
            let saved_var_typed_ast_types = std::mem::take(&mut self.var_typed_ast_types);
            let saved_sealed_blocks = std::mem::take(&mut self.sealed_blocks);
            let saved_filled_blocks = std::mem::take(&mut self.filled_blocks);
            let saved_variable_writes = std::mem::take(&mut self.variable_writes);
            let saved_idf_placement_done = std::mem::replace(&mut self.idf_placement_done, false);
            let saved_match_context = std::mem::take(&mut self.match_context);
            let saved_continuation_block = std::mem::take(&mut self.continuation_block);
            // A loop around the closure is not one its body can leave.
            let saved_enclosing_loop = self.enclosing_loop.take();
            let saved_original_return_type =
                std::mem::replace(&mut self.original_return_type, Some(typed_ast_return_type));
            let saved_address_taken_vars = std::mem::take(&mut self.address_taken_vars);
            let saved_stack_slots = std::mem::take(&mut self.stack_slots);
            let saved_compute_yield_stack = std::mem::take(&mut self.compute_yield_stack);
            let saved_simd_continue_block = std::mem::take(&mut self.simd_continue_block);
            let saved_effect_op_map = std::mem::take(&mut self.effect_op_map);
            let saved_resume_param_names = std::mem::take(&mut self.resume_param_names);

            // Seed the lambda's entry-block context: lambda params first
            // (so the body can reference them by name), then outer
            // captures (copied as fresh value-id entries inside the
            // lambda's function — same shape `translate_lambda_expr`
            // used to do for the `Variable` arm).
            let mut entry_defs: IdMap<InternedString, HirId> = IdMap::default();
            for (idx, param) in lambda.params.iter().enumerate() {
                if let Some((param_id, param_ty)) = param_values.get(idx) {
                    entry_defs.insert(param.name, *param_id);
                    self.var_types.insert(param.name, param_ty.clone());
                    // Mirror the TypedAST-side type so resolvers that read
                    // `var_typed_ast_types` (match lowering for string-eq,
                    // f-string desugaring, `.field` / `.method()` access)
                    // see the param's nominal type instead of falling back
                    // to `Type::Any` (which downstream paths treat as Int).
                    if let Some(ref typed_ty) = param.ty {
                        self.var_typed_ast_types
                            .insert(param.name, typed_ty.clone());
                    }
                }
            }
            for (name, outer_val_id) in &outer_captures {
                if let Some(outer_value) = saved_function.values.get(outer_val_id).cloned() {
                    // Clone the captured value into the lambda's function
                    // so the inner translator sees a local definition.
                    // No environment-struct plumbing — that's the larger
                    // capture story called out as out-of-scope in
                    // still parked.
                    let new_id = HirId::new();
                    self.function.values.insert(
                        new_id,
                        crate::hir::HirValue {
                            id: new_id,
                            ty: outer_value.ty.clone(),
                            kind: outer_value.kind.clone(),
                            span: None,
                        },
                    );
                    entry_defs.insert(*name, new_id);
                    self.var_types.insert(*name, outer_value.ty.clone());
                    // ALSO mirror the TypedAST-side type. Field /
                    // method resolution in `process_statement`
                    // reads `var_typed_ast_types` to look up the
                    // receiver's nominal type — without this entry
                    // it defaults to `Type::Any` and `.field` /
                    // `.method()` access bails with `Cannot access
                    // fields on non-struct type: Any`. That's
                    // exactly the path a `count.set(...)` pattern hits.
                    if let Some(outer_typed_ast_ty) = saved_var_typed_ast_types.get(name).cloned() {
                        self.var_typed_ast_types.insert(*name, outer_typed_ast_ty);
                    }
                }
            }
            self.definitions.insert(entry_block_id, entry_defs);
            self.sealed_blocks.insert(entry_block_id);

            // Translate the body. `Expression` → one expression yielding
            // the lambda's return value. `Block` → run every statement
            // through `process_statement`; if the trailing item is a bare
            // `TypedStatement::Expression`, that's the implicit return,
            // otherwise default to a zero of the return type so the
            // terminator below has something well-typed to return.
            let body_result = match &lambda.body {
                TypedLambdaBody::Expression(expr) => {
                    self.translate_expression(entry_block_id, expr)
                }
                TypedLambdaBody::Block(block) => {
                    // A trailing expression statement is the lambda's
                    // value. An error is held, not returned, so the
                    // context restoration below runs before it
                    // propagates.
                    let (body, tail) = match block.statements.split_last() {
                        Some((last, rest)) => match &last.node {
                            TypedStatement::Expression(expr) => (rest, Some(expr)),
                            _ => (&block.statements[..], None),
                        },
                        None => (&block.statements[..], None),
                    };
                    let mut last_expr_val: Option<HirId> = None;
                    let mut errored: Option<crate::CompilerError> = None;
                    match self.lower_nested_statements(entry_block_id, body) {
                        Ok(current_block) => {
                            if let Some(expr) = tail {
                                match self.translate_expression(current_block, expr) {
                                    Ok(v) => last_expr_val = Some(v),
                                    Err(e) => errored = Some(e),
                                }
                            }
                        }
                        Err(e) => errored = Some(e),
                    }
                    if let Some(e) = errored {
                        Err(e)
                    } else {
                        Ok(last_expr_val.unwrap_or_else(|| {
                            // Synthesise a zero return value of the declared
                            // return type so the entry block has a well-typed
                            // `Return` operand even when the body has no
                            // trailing expression.
                            let val_id = HirId::new();
                            self.function.values.insert(
                                val_id,
                                crate::hir::HirValue {
                                    id: val_id,
                                    ty: return_type.clone(),
                                    kind: crate::hir::HirValueKind::Constant(default_const_for(
                                        &return_type,
                                    )),
                                    span: None,
                                },
                            );
                            val_id
                        }))
                    }
                }
            };

            // Pull our populated lambda function back out + restore the
            // outer-function context, regardless of whether translation
            // succeeded or returned an error.
            lambda_func = std::mem::replace(&mut self.function, saved_function);
            self.term_index = None;
            self.term_dirty.clear();
            self.definitions = saved_definitions;
            self.incomplete_phis = saved_incomplete_phis;
            self.var_counter = saved_var_counter;
            self.var_types = saved_var_types;
            self.var_typed_ast_types = saved_var_typed_ast_types;
            self.sealed_blocks = saved_sealed_blocks;
            self.filled_blocks = saved_filled_blocks;
            self.variable_writes = saved_variable_writes;
            self.idf_placement_done = saved_idf_placement_done;
            self.match_context = saved_match_context;
            self.continuation_block = saved_continuation_block;
            self.enclosing_loop = saved_enclosing_loop;
            self.original_return_type = saved_original_return_type;
            self.address_taken_vars = saved_address_taken_vars;
            self.stack_slots = saved_stack_slots;
            self.compute_yield_stack = saved_compute_yield_stack;
            self.simd_continue_block = saved_simd_continue_block;
            self.effect_op_map = saved_effect_op_map;
            self.resume_param_names = saved_resume_param_names;

            body_result?
        };

        // Wire the Return terminator onto every block whose terminator
        // is still `Unreachable`. Pre-fix this only touched
        // `entry_block_id`, which clobbered any CondBranch a top-level
        // if-statement set there and stranded the if-branches as
        // unreachable code. Now if/match-lowered bodies leave a
        // continuation block at the tail with Unreachable; those get
        // Return. Blocks whose terminator was already set (Branch /
        // CondBranch into a nested cont-block) stay untouched.
        let return_values = vec![result_val];
        let tail_ids: Vec<HirId> = lambda_func
            .blocks
            .iter()
            .filter_map(|(id, blk)| {
                matches!(blk.terminator, crate::hir::HirTerminator::Unreachable).then_some(*id)
            })
            .collect();
        for id in tail_ids {
            if let Some(blk) = lambda_func.blocks.get_mut(&id) {
                blk.terminator = crate::hir::HirTerminator::Return {
                    values: return_values.clone(),
                };
            }
        }

        // Store the lambda function for later compilation
        self.closure_functions.push(lambda_func);

        // Create closure type using proper structure
        let func_type = crate::hir::HirFunctionType {
            params: param_types.clone(),
            returns: vec![return_type.clone()],
            lifetime_params: vec![],
            is_variadic: false,
        };

        let closure_ty_hir = HirType::Closure(Box::new(crate::hir::HirClosureType {
            function_type: func_type,
            captures: vec![],
            call_mode: crate::hir::HirClosureCallMode::Fn,
        }));

        let closure_result = self.create_value(closure_ty_hir.clone(), HirValueKind::Instruction);

        // Generate CreateClosure instruction
        let create_closure_inst = HirInstruction::CreateClosure {
            result: closure_result,
            closure_ty: closure_ty_hir,
            function: lambda_func_id, // Use HirId, not name
            captures: vec![],
        };

        self.add_instruction(block_id, create_closure_inst);

        Ok(closure_result)
    }

    /// Translate a lambda expression body
    fn translate_lambda_expr(
        &self,
        func: &mut HirFunction,
        block: &mut crate::hir::HirBlock,
        param_values: &[(HirId, HirType)],
        lambda_params: &[zyntax_typed_ast::typed_ast::TypedLambdaParam],
        outer_captures: &IndexMap<InternedString, HirId>,
        expr: &zyntax_typed_ast::TypedNode<zyntax_typed_ast::typed_ast::TypedExpression>,
        result_ty: &HirType,
    ) -> CompilerResult<HirId> {
        use zyntax_typed_ast::typed_ast::TypedExpression;

        match &expr.node {
            TypedExpression::Literal(lit) => {
                let constant = self.translate_literal(lit);
                let val_id = HirId::new();
                func.values.insert(
                    val_id,
                    crate::hir::HirValue {
                        id: val_id,
                        ty: result_ty.clone(),
                        kind: crate::hir::HirValueKind::Constant(constant),
                        span: None,
                    },
                );
                Ok(val_id)
            }
            TypedExpression::Variable(name) => {
                // Look up in lambda params first
                for (idx, param) in lambda_params.iter().enumerate() {
                    if param.name == *name {
                        if let Some((id, _)) = param_values.get(idx) {
                            return Ok(*id);
                        }
                    }
                }

                // Look up in captured variables from outer scope
                if let Some(&outer_val_id) = outer_captures.get(name) {
                    // Found in captures - copy the value's constant into the lambda
                    if let Some(outer_value) = self.function.values.get(&outer_val_id) {
                        // Clone the captured value into the lambda function
                        let val_id = HirId::new();
                        func.values.insert(
                            val_id,
                            crate::hir::HirValue {
                                id: val_id,
                                ty: outer_value.ty.clone(),
                                kind: outer_value.kind.clone(),
                                span: None,
                            },
                        );
                        return Ok(val_id);
                    }
                }

                // Not found - return undef
                let val_id = HirId::new();
                func.values.insert(
                    val_id,
                    crate::hir::HirValue {
                        id: val_id,
                        ty: result_ty.clone(),
                        kind: crate::hir::HirValueKind::Undef,
                        span: None,
                    },
                );
                Ok(val_id)
            }
            TypedExpression::Binary(bin) => {
                // Translate binary expression
                let left_id = self.translate_lambda_expr(
                    func,
                    block,
                    param_values,
                    lambda_params,
                    outer_captures,
                    &bin.left,
                    result_ty,
                )?;
                let right_id = self.translate_lambda_expr(
                    func,
                    block,
                    param_values,
                    lambda_params,
                    outer_captures,
                    &bin.right,
                    result_ty,
                )?;

                if matches!(bin.op, zyntax_typed_ast::typed_ast::BinaryOp::MatMul) {
                    return Err(crate::CompilerError::Lowering(
                        "matrix multiplication '@' requires trait dispatch and is not supported in lambda const lowering".to_string(),
                    ));
                }

                let hir_op = self.convert_binary_op(&bin.op, &bin.left.ty);
                let result_id = HirId::new();
                func.values.insert(
                    result_id,
                    crate::hir::HirValue {
                        id: result_id,
                        ty: result_ty.clone(),
                        kind: crate::hir::HirValueKind::Instruction,
                        span: None,
                    },
                );

                let binary_inst = HirInstruction::Binary {
                    op: hir_op,
                    result: result_id,
                    ty: result_ty.clone(),
                    left: left_id,
                    right: right_id,
                };
                block.instructions.push(binary_inst);

                Ok(result_id)
            }
            _ => {
                // Fallback - return constant 0
                let val_id = HirId::new();
                func.values.insert(
                    val_id,
                    crate::hir::HirValue {
                        id: val_id,
                        ty: result_ty.clone(),
                        kind: crate::hir::HirValueKind::Constant(crate::hir::HirConstant::I32(0)),
                        span: None,
                    },
                );
                Ok(val_id)
            }
        }
    }

    /// Create and initialize environment struct for a capturing closure
    ///
    /// This generates HIR instructions to:
    /// 1. Define environment struct type with fields for each capture
    /// 2. Allocate environment struct on stack
    /// 3. Initialize each field with captured variable values
    /// 4. Return pointer to initialized environment
    fn translate_closure_environment(
        &mut self,
        block_id: HirId,
        lambda: &zyntax_typed_ast::typed_ast::TypedLambda,
    ) -> CompilerResult<HirId> {
        // Step 1: Create environment struct type
        let mut env_field_types = Vec::new();
        for capture in &lambda.captures {
            let capture_ty = self.convert_type(&capture.ty);
            let field_ty = if capture.by_ref {
                // Capture by reference: use pointer
                HirType::Ptr(std::sync::Arc::new(capture_ty))
            } else {
                // Capture by value
                capture_ty
            };
            env_field_types.push(field_ty);
        }

        let env_struct_ty = HirType::Struct(crate::hir::HirStructType {
            name: None, // Anonymous environment struct
            fields: env_field_types.clone().into(),
            packed: false,
        });

        // Step 2: Allocate environment struct
        let env_ptr_result = self.create_value(
            HirType::Ptr(std::sync::Arc::new(env_struct_ty.clone())),
            HirValueKind::Instruction,
        );

        let alloca_inst = HirInstruction::Alloca {
            result: env_ptr_result,
            ty: env_struct_ty.clone(),
            count: None,
            align: 8,
        };

        self.add_instruction(block_id, alloca_inst);

        // Step 3: Initialize environment struct with captured values
        for (idx, capture) in lambda.captures.iter().enumerate() {
            // Read captured variable value
            let captured_val = self.read_variable(capture.name, block_id);

            // If capturing by reference, take address
            let value_to_store = if capture.by_ref {
                // TODO: Take address of captured variable
                captured_val
            } else {
                captured_val
            };

            // Store into environment struct field
            // Use InsertValue to update the struct
            let updated_env = self.create_value(env_struct_ty.clone(), HirValueKind::Instruction);
            let insert_inst = HirInstruction::InsertValue {
                result: updated_env,
                aggregate: env_ptr_result,
                value: value_to_store,
                indices: vec![idx as u32],
                ty: env_struct_ty.clone(),
            };

            self.add_instruction(block_id, insert_inst);
        }

        // Return environment pointer
        Ok(env_ptr_result)
    }
}

/// What identifies a scalar constant apart from its type: a tag for the
/// variant and its bits. `None` for constants that are not worth sharing.
fn scalar_constant_key(constant: &HirConstant) -> Option<(u8, u128)> {
    Some(match constant {
        HirConstant::Bool(v) => (0, *v as u128),
        HirConstant::I8(v) => (1, *v as i128 as u128),
        HirConstant::I16(v) => (2, *v as i128 as u128),
        HirConstant::I32(v) => (3, *v as i128 as u128),
        HirConstant::I64(v) => (4, *v as i128 as u128),
        HirConstant::I128(v) => (5, *v as u128),
        HirConstant::U8(v) => (6, *v as u128),
        HirConstant::U16(v) => (7, *v as u128),
        HirConstant::U32(v) => (8, *v as u128),
        HirConstant::U64(v) => (9, *v as u128),
        HirConstant::U128(v) => (10, *v),
        HirConstant::F32(v) => (11, v.to_bits() as u128),
        HirConstant::F64(v) => (12, v.to_bits() as u128),
        HirConstant::USize(v) => (13, *v as u128),
        HirConstant::ISize(v) => (14, *v as i128 as u128),
        _ => return None,
    })
}

impl SsaForm {
    /// Verify SSA properties
    pub fn verify(&self) -> CompilerResult<()> {
        // Each value should be defined exactly once
        let mut defined_values: IdHashSet<HirId> = IdHashSet::default();

        for (_, block) in &self.function.blocks {
            // Check phis
            for phi in &block.phis {
                if !defined_values.insert(phi.result) {
                    return Err(crate::CompilerError::Analysis(format!(
                        "Value {:?} defined multiple times",
                        phi.result
                    )));
                }
            }

            // Check instructions
            for inst in &block.instructions {
                if let Some(result) = inst.get_result() {
                    if !defined_values.insert(result) {
                        return Err(crate::CompilerError::Analysis(format!(
                            "Value {:?} defined multiple times",
                            result
                        )));
                    }
                }
            }
        }

        // Each value an instruction, phi or terminator reads is defined in
        // the body or is a constant, parameter, undef or global. Keyed by
        // the value read, with what reads it.
        let mut use_def: crate::hir::IdMap<HirId, HirId> = crate::hir::IdMap::default();
        for block in self.function.blocks.values() {
            for phi in &block.phis {
                for (value, _) in &phi.incoming {
                    use_def.entry(*value).or_insert(phi.result);
                }
            }
            for inst in &block.instructions {
                let user = inst.get_result().unwrap_or(block.id);
                inst.for_each_operand(|value| {
                    use_def.entry(value).or_insert(user);
                });
            }
            block.terminator.for_each_operand(|value| {
                use_def.entry(value).or_insert(block.id);
            });
        }
        for (def_id, use_id) in &use_def {
            if !defined_values.contains(def_id) {
                // Constants, parameters, undefs and globals define
                // themselves; an operand naming no value of this function
                // (a closure's function, a handler's block) is not a value.
                match self.function.values.get(def_id).map(|v| &v.kind) {
                    Some(
                        HirValueKind::Constant(_)
                        | HirValueKind::Parameter(_)
                        | HirValueKind::Undef
                        | HirValueKind::Global(_),
                    )
                    | None => continue,
                    Some(HirValueKind::Instruction) => {}
                }

                if std::env::var("ZYNTAX_TRACE_SSA_VALIDATE").is_ok() {
                    let kind = self
                        .function
                        .values
                        .get(def_id)
                        .map(|v| format!("{:?} ty={:?}", v.kind, v.ty))
                        .unwrap_or_else(|| "missing".to_string());
                    eprintln!(
                        "[SSA-VALIDATE] orphan def {:?} ({kind}) used by {:?}",
                        def_id, use_id
                    );
                    // Dump full HIR text for diagnosis.
                    eprintln!("=== full function HIR ===");
                    eprintln!("entry: {:?}", self.function.entry_block);
                    for (bid, block) in &self.function.blocks {
                        eprintln!(
                            "block {bid:?} preds={:?} succs={:?}",
                            block.predecessors, block.successors
                        );
                        for phi in &block.phis {
                            eprintln!("  phi {:?} = phi {:?}", phi.result, phi.incoming);
                        }
                        for inst in &block.instructions {
                            eprintln!("  {inst:?}");
                        }
                        eprintln!("  term: {:?}", block.terminator);
                    }
                    eprintln!("=== end ===");
                }
                return Err(crate::CompilerError::Analysis(format!(
                    "Use {:?} has undefined definition {:?}",
                    use_id, def_id
                )));
            }
        }

        Ok(())
    }

    /// Optimize trivial phis
    ///
    /// A trivial phi has only one unique non-self incoming value, meaning all
    /// paths merge with the same value. We can safely replace uses of the phi
    /// result with this single value.
    pub fn optimize_trivial_phis(&mut self) {
        // First pass: identify trivial phis and build replacement map
        let mut replacements: IndexMap<HirId, HirId> = IndexMap::new();

        // Collect all phi results to identify self-referential chains
        let all_phi_results: HashSet<HirId> = self
            .function
            .blocks
            .values()
            .flat_map(|b| b.phis.iter().map(|p| p.result))
            .collect();

        for (_, block) in &self.function.blocks {
            for phi in &block.phis {
                // Check if phi is trivial: all non-self values must be the same
                // A phi referencing itself or other phis doesn't make it trivial
                let non_self_values: HashSet<_> = phi
                    .incoming
                    .iter()
                    .map(|(val, _)| *val)
                    .filter(|&v| v != phi.result)
                    .collect();

                // Check if this phi has a self-reference (indicates a loop header phi)
                let has_self_reference = phi.incoming.iter().any(|(val, _)| *val == phi.result);

                // Only trivial if:
                // 1. There's exactly one non-self value
                // 2. That value is NOT another phi (otherwise it might be updated in a loop)
                // 3. The phi does NOT have a self-reference (loop header phis are not trivial!)
                if non_self_values.len() == 1 && !has_self_reference {
                    let replacement = *non_self_values.iter().next().unwrap();
                    // Don't remove phis that reference other phis - they might form loop-carried dependencies
                    if !all_phi_results.contains(&replacement) {
                        replacements.insert(phi.result, replacement);
                    }
                }
            }
        }

        if replacements.is_empty() {
            return;
        }

        // Second pass: replace uses in all instructions
        for (_, block) in &mut self.function.blocks {
            for inst in &mut block.instructions {
                inst.replace_uses(&replacements);
            }

            // Replace uses in terminators
            block.terminator.replace_uses(&replacements);

            // Replace uses in other phi nodes' incoming values
            for phi in &mut block.phis {
                for (val, _) in &mut phi.incoming {
                    if let Some(&replacement) = replacements.get(val) {
                        *val = replacement;
                    }
                }
            }
        }

        // Third pass: remove trivial phis
        for (_, block) in &mut self.function.blocks {
            block
                .phis
                .retain(|phi| !replacements.contains_key(&phi.result));
        }
    }
}

impl HirInstruction {
    /// Get the result value of this instruction if any
    fn get_result(&self) -> Option<HirId> {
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
            | HirInstruction::CreateClosure { result, .. }
            | HirInstruction::CreateTraitObject { result, .. }
            | HirInstruction::UpcastTraitObject { result, .. } => Some(*result),

            HirInstruction::Call { result, .. }
            | HirInstruction::IndirectCall { result, .. }
            | HirInstruction::CallClosure { result, .. }
            | HirInstruction::TraitMethodCall { result, .. } => *result,

            HirInstruction::CreateRef { result, .. }
            | HirInstruction::Deref { result, .. }
            | HirInstruction::Move { result, .. }
            | HirInstruction::Copy { result, .. } => Some(*result),

            HirInstruction::Store { .. }
            | HirInstruction::Fence { .. }
            | HirInstruction::BeginLifetime { .. }
            | HirInstruction::EndLifetime { .. }
            | HirInstruction::LifetimeConstraint { .. }
            | HirInstruction::Resume { .. }
            | HirInstruction::AbortEffect { .. } => None,

            // Effect instructions with optional result
            HirInstruction::PerformEffect { result, .. }
            | HirInstruction::HandleEffect { result, .. } => *result,

            // CaptureContinuation always has a result
            HirInstruction::CaptureContinuation { result, .. } => Some(*result),

            // SIMD instructions: Splat/Extract/Insert/Reduce/Load produce a result
            HirInstruction::VectorSplat { result, .. }
            | HirInstruction::VectorExtractLane { result, .. }
            | HirInstruction::VectorInsertLane { result, .. }
            | HirInstruction::VectorHorizontalReduce { result, .. }
            | HirInstruction::VectorLoad { result, .. }
            | HirInstruction::VectorUnaryOp { result, .. }
            | HirInstruction::VectorMinMax { result, .. }
            | HirInstruction::VectorDot { result, .. } => Some(*result),
            // VectorStore writes to memory, no result value
            HirInstruction::VectorStore { .. } => None,

            // Async state-machine slot ops (Phase E1)
            HirInstruction::AsyncLoadSlot { result, .. } => Some(*result),
            HirInstruction::AsyncSaveSlot { .. } => None,

            // First-class fiber ops
            HirInstruction::FiberNew { result, .. }
            | HirInstruction::FiberResume { result, .. }
            | HirInstruction::FiberResumeWith { result, .. }
            | HirInstruction::FiberTransfer { result, .. } => Some(*result),
            HirInstruction::FiberYield { .. }
            | HirInstruction::FiberCancel { .. }
            | HirInstruction::FiberDrop { .. } => None,
        }
    }
}
