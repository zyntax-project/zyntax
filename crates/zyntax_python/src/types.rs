//! The static types a Python expression can have here, and how they are
//! inferred.
//!
//! Python has no static types; this frontend gives every expression one
//! anyway, because the IR needs it and because the fast path depends on
//! it. The lattice is flat: the primitives the IR can hold unboxed, and
//! `Object` for a value the runtime owns. A name assigned two different
//! primitives is `Object`, not their least upper bound, since `x = 1`
//! followed by `x = 2.5` must still print `1` between the two; a local
//! assigned several of int, float, bool and None is instead a
//! [`Ty::Num`], which carries the kind with the value.
//!
//! Inference runs to a fixed point twice: over the module's function
//! signatures, so an unannotated return type is the join of what the
//! body returns, and inside each function over its locals, so a name
//! gets the join of everything assigned to it anywhere in the body.
//! An unannotated parameter is dynamic, as Python has it, unless every
//! call of its function is in view; then it is the join of what the
//! calls pass and what the body assigns to it, which is exact where the
//! program is consistent and dynamic where it is not.

use crate::Name;
use crate::infer_deps::{self as deps, Dep};
use ruff_python_ast as py;
use rustc_hash::{FxHashMap as HashMap, FxHashSet as HashSet};
use zyntax_typed_ast::typed_ast::TypedFunction;

/// A static type. `Unknown` is the bottom of the join and never
/// survives inference; a name nothing assigns to is a runtime error in
/// Python and an `Object` here.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub(crate) enum Ty {
    Int,
    Float,
    Bool,
    Str,
    /// A byte string: stored as a string is, and boxed under its own
    /// category, so nothing reads it as text.
    Bytes,
    /// An open file, in text or binary mode: the record the library
    /// keeps for it.
    File(Mode),
    None,
    /// A list whose elements are all of one kind.
    List(Elem),
    /// A tuple of the shape at this index of the shape table: the
    /// number of elements and the type of each, a value struct. A tuple
    /// no shape is settled for is a dynamic value.
    Tuple(u16),
    /// A dict of the shape at this index of the dict shape table: what
    /// its keys and values are typed as. Storage is dynamic whatever
    /// the shape; the shape types what is read out.
    Dict(u16),
    /// A set of the shape at this index of the set shape table: what
    /// its elements are typed as, and whether it is a frozenset.
    Set(u16),
    /// An instance of the module's class at this index, or None: the
    /// value is a pointer, and None is the null one. Reading through
    /// None raises AttributeError, where the lowering does not know the
    /// value is an instance.
    Class(u16),
    /// A module, class, instance or function owned by the embedding host.
    /// Each is carried as the same boxed foreign value as `Object`; the
    /// indices retain its declared interface while it stays statically known.
    HostModule(u16),
    HostClass(u16, u16),
    HostObject(u16, u16),
    HostFunction(u16, u16),
    /// A callable supplied by the host whose arguments and result are
    /// all unboxed floats. The arity is enough to select its fixed ABI.
    HostFloatCallable(u8),
    /// A generator: a fiber yielding what the yield table holds at this
    /// index (see [`gen_of`]); index 0 yields dynamic values.
    Gen(u16),
    /// A function value whose function is known: the closure at this
    /// index of the module's table. Carried as the record every function
    /// value is, so it is a dynamic value wherever one is needed; where
    /// it is called, the call is direct and typed.
    Closure(u16),
    /// A module function named as a value, the one at this index of
    /// [`Module::items_by_index`]: the record every function value is,
    /// wherever a dynamic value is needed; where it is called, the call
    /// is the function's own, direct and typed.
    Func(u16),
    /// One of a few module functions named as values: the set at this
    /// index of the function-set table, each member a [`Ty::Func`]
    /// index. The record every function value is; where it is called,
    /// its code address picks the member, called as `Func` is.
    Funcs(u16),
    /// An instance of one of a few unrelated module classes, or None:
    /// the set at this index of the class-set table. Held by address as
    /// a [`Ty::Class`] is; a field or method of it goes by the
    /// instance's class tag where the members disagree.
    Classes(u16),
    /// A method of a list or an instance bound to a local, at this
    /// index of the module's table: the record every bound method is,
    /// so it is a dynamic value wherever one is needed; where it is
    /// called, the call is the method's on the receiver as it is.
    Bound(u16),
    /// A builtin function named as a value, the one at this index of
    /// [`BUILTIN_VALUES`]: `xrange = range`. A call through the name is
    /// the builtin's call.
    Builtin(u8),
    /// A local assigned more than one of int, float, bool and None: the
    /// kinds its mask names (see [`Ty::num`]). A value struct of a tag,
    /// the int and the float, as [`crate::num`] lays it out.
    Num(u8),
    /// A list of this kind or None: the header's address, null for None.
    /// A local of one body or a field holds it as itself; every other
    /// reader sees its box (see [`Ty::boxed_view`]).
    MaybeList(Elem),
    /// A tuple of this shape or None: a value struct of a word saying
    /// whether the tuple is there and the tuple. A local, a parameter or
    /// a result holds it as itself; every other reader sees its box.
    MaybeTuple(u16),
    /// A tuple of a length only the run time knows, every element of
    /// this kind (see [`tuple_elem`]): held as the list of them is, by
    /// its header's address. A local, a field or a generator's yield
    /// holds it as itself; every other reader sees its box (see
    /// [`Ty::boxed_view`]).
    TupleOf(Elem),
    /// A dynamic value: a boxed `Any`.
    Object,
    #[default]
    Unknown,
}

/// What a file reads and writes: text as strings, binary as bytes.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) enum Mode {
    Text,
    Binary,
}

impl Mode {
    /// The mode of `open(..., mode)`: binary when the mode names `b`.
    pub(crate) fn of(mode: &str) -> Mode {
        if mode.contains('b') {
            Mode::Binary
        } else {
            Mode::Text
        }
    }

    /// What the file's contents are typed as.
    pub(crate) fn content(self) -> Ty {
        match self {
            Mode::Text => Ty::Str,
            Mode::Binary => Ty::Bytes,
        }
    }
}

/// The element kinds a list is instantiated for. Anything else in a
/// list is a dynamic value.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) enum Elem {
    Int,
    Float,
    Str,
    /// Instances of one class, held by address, so an element is the
    /// instance itself rather than a box to open.
    Class(u16),
    /// Tuples of one shape, held as the struct itself; the list's
    /// functions are generated for the shape.
    Tuple(u16),
    /// The storage of an `array.array` of this typecode: a list whose
    /// elements are stored at the typecode's width and read as the
    /// number the typecode stands for. The list is the array.
    Array(Code),
    /// Lists (or arrays) whose elements are the kind at this index of
    /// the list shape table, each held by its header's address: an
    /// element is the inner list itself, never a copy, so every holder
    /// sees one list.
    List(u16),
    /// Dicts, or sets, of the shape at this index of their shape table,
    /// held by address as an inner list is.
    Dict(u16),
    Set(u16),
    /// Run-time numbers of the kinds the mask names (see [`Ty::Num`]),
    /// each held as the value struct itself.
    Num(u8),
    Object,
}

/// A typecode of the `array` module, `u` and `w` aside: those hold
/// characters, which are strings here.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) enum Code {
    B,
    UB,
    H,
    UH,
    I,
    UI,
    L,
    UL,
    Q,
    UQ,
    F,
    D,
}

impl Code {
    pub(crate) const ALL: [Code; 12] = [
        Code::B,
        Code::UB,
        Code::H,
        Code::UH,
        Code::I,
        Code::UI,
        Code::L,
        Code::UL,
        Code::Q,
        Code::UQ,
        Code::F,
        Code::D,
    ];

    /// The typecode spelled `letter`, if it is one an array can hold.
    pub(crate) fn of(letter: &str) -> Option<Code> {
        Code::ALL.iter().copied().find(|c| c.letter() == letter)
    }

    pub(crate) fn letter(self) -> &'static str {
        match self {
            Code::B => "b",
            Code::UB => "B",
            Code::H => "h",
            Code::UH => "H",
            Code::I => "i",
            Code::UI => "I",
            Code::L => "l",
            Code::UL => "L",
            Code::Q => "q",
            Code::UQ => "Q",
            Code::F => "f",
            Code::D => "d",
        }
    }

    /// The kind an element is stored as. `l` and `L` are the 8 bytes
    /// they are on every platform this runs on.
    pub(crate) fn storage(self) -> zyntax_builtins::Kind {
        use zyntax_builtins::Kind;
        match self {
            Code::B => Kind::I8,
            Code::UB => Kind::U8,
            Code::H => Kind::I16,
            Code::UH => Kind::U16,
            Code::I => Kind::I32,
            Code::UI => Kind::U32,
            Code::L | Code::Q => Kind::Int,
            Code::UL | Code::UQ => Kind::U64,
            Code::F => Kind::F32,
            Code::D => Kind::Float,
        }
    }

    /// What an element reads as.
    pub(crate) fn item(self) -> Ty {
        match self {
            Code::F | Code::D => Ty::Float,
            _ => Ty::Int,
        }
    }

    /// Whether storing an element narrows the number it reads as: a
    /// range check on an integer, a rounding on a float.
    pub(crate) fn narrows(self) -> bool {
        self.storage().wide() != self.storage()
    }

    /// Bytes per element, `a.itemsize`.
    pub(crate) fn itemsize(self) -> i64 {
        match self {
            Code::B | Code::UB => 1,
            Code::H | Code::UH => 2,
            Code::I | Code::UI | Code::F => 4,
            _ => 8,
        }
    }

    /// The tag a boxed array of this typecode carries.
    pub(crate) fn tag(self) -> i64 {
        zyntax_builtins::array_tag(self.storage(), self.letter().as_bytes()[0])
    }
}

impl Elem {
    /// The element kind a value of `ty` is stored as. A list of
    /// dynamic values stays a box: only a list of a kind is held by
    /// address.
    pub(crate) fn of(ty: Ty) -> Elem {
        match ty {
            Ty::Int if crate::bigint::on() => Elem::Object,
            Ty::Int => Elem::Int,
            Ty::Float => Elem::Float,
            Ty::Str => Elem::Str,
            Ty::Class(k) => Elem::Class(k),
            Ty::Tuple(k) => Elem::Tuple(k),
            Ty::List(e) if e != Elem::Object => Elem::List(list_shape_of(e)),
            Ty::Dict(k) => Elem::Dict(k),
            Ty::Set(k) => Elem::Set(k),
            Ty::Num(m) => Elem::Num(m),
            _ => Elem::Object,
        }
    }

    /// The element kind of a list the library makes of values it stores as
    /// `ty`: ints are ints, whatever the program's own lists hold them as.
    pub(crate) fn listed(ty: Ty) -> Elem {
        match ty {
            Ty::Int => Elem::Int,
            _ => Elem::of(ty),
        }
    }

    /// What an element reads as.
    pub(crate) fn ty(self) -> Ty {
        match self {
            Elem::Int => Ty::Int,
            Elem::Float => Ty::Float,
            Elem::Str => Ty::Str,
            Elem::Class(k) => Ty::Class(k),
            Elem::Tuple(k) => Ty::Tuple(k),
            Elem::Array(c) => c.item(),
            Elem::List(k) => Ty::List(list_shape(k)),
            Elem::Dict(k) => Ty::Dict(k),
            Elem::Set(k) => Ty::Set(k),
            Elem::Num(m) => Ty::Num(m),
            Elem::Object => Ty::Object,
        }
    }

    /// The typecode, for the storage of an array.
    pub(crate) fn code(self) -> Option<Code> {
        match self {
            Elem::Array(c) => Some(c),
            _ => None,
        }
    }

    /// The suffix of the library functions for this kind.
    pub(crate) fn suffix(self) -> String {
        match self {
            Elem::Int => "i64".to_string(),
            Elem::Float => "f64".to_string(),
            Elem::Str => "str".to_string(),
            Elem::Class(_) => "ptr".to_string(),
            Elem::Tuple(k) => tuple_suffix(k),
            Elem::Array(c) => c.storage().suffix().to_string(),
            Elem::List(k) => format!("l{k}"),
            Elem::Dict(k) => format!("kd{k}"),
            Elem::Set(k) => format!("ks{k}"),
            Elem::Num(m) => format!("num{m}"),
            Elem::Object => "any".to_string(),
        }
    }

    /// The tag a boxed list of this kind carries.
    pub(crate) fn list_tag(self) -> i64 {
        match self {
            Elem::Int => zyntax_builtins::Kind::Int.list_tag(),
            Elem::Float => zyntax_builtins::Kind::Float.list_tag(),
            Elem::Str => zyntax_builtins::Kind::Str.list_tag(),
            Elem::Class(_) => zyntax_builtins::Kind::Ptr.list_tag(),
            Elem::Tuple(_) | Elem::List(_) | Elem::Dict(_) | Elem::Set(_) | Elem::Num(_) => {
                zyntax_builtins::lists::shape_list_tag(note_elem_list(self))
            }
            Elem::Array(c) => c.tag(),
            Elem::Object => zyntax_builtins::Kind::Any.list_tag(),
        }
    }
}

/// The suffix of the library functions generated for tuple shape `k`.
pub(crate) fn tuple_suffix(k: u16) -> String {
    format!("t{k}")
}

/// The builtin functions a name can be bound to and called through.
pub(crate) const BUILTIN_VALUES: &[&str] = &[
    "range",
    "len",
    "zip",
    "enumerate",
    "sorted",
    "reversed",
    "list",
    "tuple",
    "dict",
    "set",
    "frozenset",
    "min",
    "max",
    "sum",
    "abs",
    "int",
    "float",
    "str",
    "repr",
    "bool",
    "print",
    "any",
    "all",
    "map",
    "filter",
    "hash",
    "ord",
    "chr",
    "round",
    "isinstance",
    "next",
    "iter",
    "pow",
    "divmod",
    "id",
];

/// Whether a value may be a [`Ty::MaybeTuple`].
/// `ZYNTAX_DISABLE_NULLABLE_TUPLES=1` makes a tuple or None dynamic, as
/// it was before; safe to run with.
pub(crate) fn nullable_tuples() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("ZYNTAX_DISABLE_NULLABLE_TUPLES").is_none())
}

/// Whether a local or a field may be a [`Ty::MaybeList`].
/// `ZYNTAX_DISABLE_NULLABLE_LISTS=1` makes a list or None dynamic, as it
/// was before; safe to run with.
pub(crate) fn nullable_lists() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("ZYNTAX_DISABLE_NULLABLE_LISTS").is_none())
}

/// Every name the Python builtins module defines. A name outside this list
/// that nothing binds is a NameError where it is read or called.
pub(crate) const PYTHON_BUILTINS: &[&str] = &[
    "ArithmeticError",
    "AssertionError",
    "AttributeError",
    "BaseException",
    "BaseExceptionGroup",
    "BlockingIOError",
    "BrokenPipeError",
    "BufferError",
    "BytesWarning",
    "ChildProcessError",
    "ConnectionAbortedError",
    "ConnectionError",
    "ConnectionRefusedError",
    "ConnectionResetError",
    "DeprecationWarning",
    "EOFError",
    "Ellipsis",
    "EncodingWarning",
    "EnvironmentError",
    "Exception",
    "ExceptionGroup",
    "False",
    "FileExistsError",
    "FileNotFoundError",
    "FloatingPointError",
    "FutureWarning",
    "GeneratorExit",
    "IOError",
    "ImportError",
    "ImportWarning",
    "IndentationError",
    "IndexError",
    "InterruptedError",
    "IsADirectoryError",
    "KeyError",
    "KeyboardInterrupt",
    "LookupError",
    "MemoryError",
    "ModuleNotFoundError",
    "NameError",
    "None",
    "NotADirectoryError",
    "NotImplemented",
    "NotImplementedError",
    "OSError",
    "OverflowError",
    "PendingDeprecationWarning",
    "PermissionError",
    "ProcessLookupError",
    "PythonFinalizationError",
    "RecursionError",
    "ReferenceError",
    "ResourceWarning",
    "RuntimeError",
    "RuntimeWarning",
    "StopAsyncIteration",
    "StopIteration",
    "SyntaxError",
    "SyntaxWarning",
    "SystemError",
    "SystemExit",
    "TabError",
    "TimeoutError",
    "True",
    "TypeError",
    "UnboundLocalError",
    "UnicodeDecodeError",
    "UnicodeEncodeError",
    "UnicodeError",
    "UnicodeTranslateError",
    "UnicodeWarning",
    "UserWarning",
    "ValueError",
    "Warning",
    "ZeroDivisionError",
    "abs",
    "aiter",
    "all",
    "anext",
    "any",
    "ascii",
    "bin",
    "bool",
    "breakpoint",
    "bytearray",
    "bytes",
    "callable",
    "chr",
    "classmethod",
    "compile",
    "complex",
    "copyright",
    "credits",
    "delattr",
    "dict",
    "dir",
    "divmod",
    "enumerate",
    "eval",
    "exec",
    "exit",
    "filter",
    "float",
    "format",
    "frozenset",
    "getattr",
    "globals",
    "hasattr",
    "hash",
    "help",
    "hex",
    "id",
    "input",
    "int",
    "isinstance",
    "issubclass",
    "iter",
    "len",
    "license",
    "list",
    "locals",
    "map",
    "max",
    "memoryview",
    "min",
    "next",
    "object",
    "oct",
    "open",
    "ord",
    "pow",
    "print",
    "property",
    "quit",
    "range",
    "repr",
    "reversed",
    "round",
    "set",
    "setattr",
    "slice",
    "sorted",
    "staticmethod",
    "str",
    "sum",
    "super",
    "tuple",
    "type",
    "vars",
    "zip",
];

/// What the call `c` gives the keyword `name`.
pub(crate) fn keyword<'e>(c: &'e py::ExprCall, name: &str) -> Option<&'e py::Expr> {
    c.arguments
        .keywords
        .iter()
        .find(|k| k.arg.as_ref().is_some_and(|a| a.as_str() == name))
        .map(|k| &k.value)
}

/// Whether `name` is one Python defines in every module, or a dunder.
pub(crate) fn is_python_builtin(name: &str) -> bool {
    static NAMES: std::sync::LazyLock<HashSet<&str>> =
        std::sync::LazyLock::new(|| PYTHON_BUILTINS.iter().copied().collect());
    (name.starts_with("__") && name.ends_with("__")) || NAMES.contains(name)
}

pub(crate) fn builtin_index(name: &str) -> Option<u8> {
    BUILTIN_VALUES
        .iter()
        .position(|b| *b == name)
        .map(|i| i as u8)
}

/// Whether a field of this type holds an address (a list's header, a
/// dict's or set's), the one storage kinds of such fields share.
fn by_address(ty: Ty) -> bool {
    matches!(
        ty,
        Ty::List(_) | Ty::MaybeList(_) | Ty::TupleOf(_) | Ty::Dict(_) | Ty::Set(_)
    )
}

/// Whether a tuple of a length only the run time knows, every element
/// of kind `e`, is a [`Ty::TupleOf`] rather than a dynamic value.
pub(crate) fn tuple_elem(e: Elem) -> bool {
    matches!(e, Elem::Int | Elem::Float | Elem::Str)
}

thread_local! {
    /// Each method body of the program, by the address of its first
    /// statement: its receiver's name, its class and its name. Set by
    /// [`note_methods`] for each inference of the module.
    static METHOD_BODIES: std::cell::RefCell<HashMap<usize, (String, usize, String)>> =
        std::cell::RefCell::new(HashMap::default());
    /// The method whose body is being read, as [`METHOD_BODIES`] names
    /// it; see [`in_body`].
    static EXACT_SELF: std::cell::RefCell<Option<(String, usize, String)>> =
        const { std::cell::RefCell::new(None) };
    /// Methods some code calls by their class or through `super()`,
    /// which reach the definition with an instance of any class
    /// deriving from its owner.
    static EXPLICIT_METHODS: std::cell::RefCell<HashSet<String>> =
        std::cell::RefCell::new(HashSet::default());
    /// Where [`Module::method_sig`] spells the name it looks up.
    static METHOD_NAME: std::cell::RefCell<String> = const { std::cell::RefCell::new(String::new()) };
    /// The tuple shapes of the program being compiled, by index. A
    /// shape is interned once and its index never changes, so a
    /// `Ty::Tuple` decided in one inference round names the same shape
    /// in the next and in the lowering.
    static TUPLE_SHAPES: std::cell::RefCell<Vec<Vec<Ty>>> = const { std::cell::RefCell::new(Vec::new()) };
    /// What each generator type past the first yields (see [`gen_of`]).
    static GEN_YIELDS: std::cell::RefCell<Vec<Ty>> = const { std::cell::RefCell::new(Vec::new()) };
    /// Parameters, by item and position, that may not take lists of
    /// numbers of two kinds as one list of run-time numbers: a caller
    /// passes a list of another kind the callee may change or keep, so
    /// the copy converting it would be seen.
    static NUMBER_LIST_REFUSED: std::cell::RefCell<HashSet<(String, usize)>> =
        std::cell::RefCell::new(HashSet::default());
    /// Module functions closed though named as values, each passed as an
    /// argument only: the function, the callee and the position.
    static PASSED_FUNCTIONS: std::cell::RefCell<Vec<(String, String, usize)>> =
        const { std::cell::RefCell::new(Vec::new()) };
    /// The class sets of [`Ty::Classes`], each sorted.
    static CLASS_SETS: std::cell::RefCell<Vec<Vec<u16>>> = const { std::cell::RefCell::new(Vec::new()) };
    /// The class sets a box is read back as somewhere, each needing its
    /// checked unboxing function.
    static CLASS_SET_UNBOXES: std::cell::RefCell<std::collections::BTreeSet<u16>> =
        const { std::cell::RefCell::new(std::collections::BTreeSet::new()) };
    /// The function sets of [`Ty::Funcs`], each sorted, interned as the
    /// tuple shapes are.
    static FUNC_SETS: std::cell::RefCell<Vec<Vec<u16>>> = const { std::cell::RefCell::new(Vec::new()) };
    /// The element kinds the library does not carry (a tuple shape, a
    /// list shape) that the lowering used as a list's element, in the
    /// order they were first used: each gets the list functions
    /// generated for it, and its position numbers the kind in a boxed
    /// list's tag.
    static ELEM_LISTS: std::cell::RefCell<Vec<Elem>> = const { std::cell::RefCell::new(Vec::new()) };
    /// The inner element kinds of lists held as a list's elements, by
    /// index, interned like tuple shapes.
    static LIST_SHAPES: std::cell::RefCell<Vec<Elem>> = const { std::cell::RefCell::new(Vec::new()) };
    /// The dict shapes of the program being compiled: key and value
    /// types, by index, interned like tuple shapes.
    static DICT_SHAPES: std::cell::RefCell<Vec<(Ty, Ty)>> = const { std::cell::RefCell::new(Vec::new()) };
    /// The set shapes of the program being compiled: the element type
    /// and whether the set is frozen, by index, interned like tuple
    /// shapes.
    static SET_SHAPES: std::cell::RefCell<Vec<(Ty, bool)>> = const { std::cell::RefCell::new(Vec::new()) };
    /// How the dicts the lowering used store their keys and values
    /// (see [`table_stored`]), by index: each gets its functions
    /// generated with the program and numbers its box tag. The library's
    /// own dict, of dynamic keys and values, is not among them.
    static DICT_STORES: std::cell::RefCell<Vec<(Ty, Ty)>> = const { std::cell::RefCell::new(Vec::new()) };
    /// A dict shape of each store, and a set shape of each set store, as
    /// a set and as a frozenset where one exists: what the hooks lower
    /// each store's arms against.
    static DICT_STORE_SHAPES: std::cell::RefCell<Vec<u16>> = const { std::cell::RefCell::new(Vec::new()) };
    static SET_STORE_SHAPES: std::cell::RefCell<Vec<[Option<u16>; 2]>> = const { std::cell::RefCell::new(Vec::new()) };
    /// How the sets the lowering used store their elements, by index:
    /// each numbers the box tags of its sets and frozensets, and gets its
    /// functions generated unless its elements are dynamic, which the
    /// library's own set holds.
    static SET_STORES: std::cell::RefCell<Vec<Ty>> = const { std::cell::RefCell::new(Vec::new()) };
    /// The dict shapes, and the set shapes, inference joined: a union-find
    /// over their indices, each shape's parent. Shapes one value may take
    /// on share one store, so a dict read as either is one dict.
    static DICT_CLASSES: std::cell::RefCell<Vec<u16>> = const { std::cell::RefCell::new(Vec::new()) };
    static SET_CLASSES: std::cell::RefCell<Vec<u16>> = const { std::cell::RefCell::new(Vec::new()) };
    /// Whether joins still merge shapes: until the lowering that keeps
    /// its output starts.
    static CLASSES_OPEN: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
    /// How many dict and set shapes there were when the classes closed:
    /// a shape made after is a class of its own until it is settled into
    /// one.
    static CLOSED_AT: std::cell::Cell<(usize, usize)> = const { std::cell::Cell::new((usize::MAX, usize::MAX)) };
    /// What [`settled_from_class`] is settling, outermost first.
    static SETTLING: std::cell::RefCell<Vec<(ClassPart, u16)>> = const { std::cell::RefCell::new(Vec::new()) };
    /// The storage kinds of the arrays the lowering used, as positions
    /// in `Kind::ALL`. A kind the library does not carry gets its list
    /// functions generated with the program; every kind gets its arms
    /// in the hooks the dynamic layer reaches a boxed array through.
    static ARRAY_KINDS: std::cell::RefCell<std::collections::BTreeSet<usize>> =
        const { std::cell::RefCell::new(std::collections::BTreeSet::new()) };
}

/// Forget every shape: the start of a program.
pub(crate) fn reset_tuple_shapes() {
    TUPLE_SHAPES.with(|t| t.borrow_mut().clear());
    GEN_YIELDS.with(|t| t.borrow_mut().clear());
    FUNC_SETS.with(|t| t.borrow_mut().clear());
    CLASS_SETS.with(|t| t.borrow_mut().clear());
    CLASS_SET_UNBOXES.with(|t| t.borrow_mut().clear());
    NUMBER_LIST_REFUSED.with(|t| t.borrow_mut().clear());
    PASSED_FUNCTIONS.with(|t| t.borrow_mut().clear());
    ELEM_LISTS.with(|t| t.borrow_mut().clear());
    LIST_SHAPES.with(|t| t.borrow_mut().clear());
    DICT_SHAPES.with(|t| t.borrow_mut().clear());
    SET_SHAPES.with(|t| t.borrow_mut().clear());
    DICT_STORES.with(|t| t.borrow_mut().clear());
    SET_STORES.with(|t| t.borrow_mut().clear());
    DICT_STORE_SHAPES.with(|t| t.borrow_mut().clear());
    SET_STORE_SHAPES.with(|t| t.borrow_mut().clear());
    DICT_CLASSES.with(|t| t.borrow_mut().clear());
    SET_CLASSES.with(|t| t.borrow_mut().clear());
    CLASSES_OPEN.with(|c| c.set(true));
    CLOSED_AT.with(|c| c.set((usize::MAX, usize::MAX)));
    ARRAY_KINDS.with(|t| t.borrow_mut().clear());
}

/// Record that arrays stored as `kind` are used.
pub(crate) fn note_array_kind(kind: zyntax_builtins::Kind) {
    let index = zyntax_builtins::Kind::ALL
        .iter()
        .position(|k| *k == kind)
        .expect("an array storage kind");
    ARRAY_KINDS.with(|t| t.borrow_mut().insert(index));
}

/// The storage kinds noted so far, and those of arrays held in tuple
/// shapes, in tag order.
pub(crate) fn array_kinds() -> Vec<zyntax_builtins::Kind> {
    for shape in TUPLE_SHAPES.with(|t| t.borrow().clone()) {
        for field in shape {
            if let Ty::List(Elem::Array(c)) = field {
                note_array_kind(c.storage());
            }
        }
    }
    ARRAY_KINDS.with(|t| {
        t.borrow()
            .iter()
            .map(|&i| zyntax_builtins::Kind::ALL[i])
            .collect()
    })
}

/// The dict type with these key and value types.
pub(crate) fn dict_of(key: Ty, value: Ty) -> Ty {
    let (key, value) = (key.boxed_view(), value.boxed_view());
    DICT_SHAPES.with(|t| {
        let mut table = t.borrow_mut();
        if let Some(k) = table.iter().position(|shape| *shape == (key, value)) {
            return Ty::Dict(k as u16);
        }
        let k = u16::try_from(table.len()).expect("fewer than 65536 dict shapes in a program");
        table.push((key, value));
        DICT_CLASSES.with(|c| c.borrow_mut().push(k));
        Ty::Dict(k)
    })
}

/// The representative of shape `k` in `classes`.
fn class_root(classes: &std::cell::RefCell<Vec<u16>>, k: u16) -> u16 {
    let mut table = classes.borrow_mut();
    let mut root = k;
    while table[root as usize] != root {
        root = table[root as usize];
    }
    let mut at = k;
    while table[at as usize] != root {
        let next = table[at as usize];
        table[at as usize] = root;
        at = next;
    }
    root
}

/// Merge the classes of two shapes of `classes`, while joins merge.
fn merge_classes(
    classes: &'static std::thread::LocalKey<std::cell::RefCell<Vec<u16>>>,
    a: u16,
    b: u16,
) {
    if CLASSES_OPEN.with(|c| c.get()) {
        force_merge(classes, a, b);
    }
}

/// Merge the classes of two shapes whatever the phase: for a shape
/// settled from another, which adds nothing to what its class holds.
fn force_merge(
    classes: &'static std::thread::LocalKey<std::cell::RefCell<Vec<u16>>>,
    a: u16,
    b: u16,
) {
    classes.with(|c| {
        let (ra, rb) = (class_root(c, a), class_root(c, b));
        if ra != rb {
            let (lo, hi) = if ra < rb { (ra, rb) } else { (rb, ra) };
            c.borrow_mut()[hi as usize] = lo;
            deps::wrote(Dep::ShapeClasses);
        }
    });
}

/// The shapes in dict shape `k`'s class.
fn dict_class(k: u16) -> Vec<u16> {
    deps::read(Dep::ShapeClasses);
    DICT_CLASSES.with(|c| {
        let root = class_root(c, k);
        let n = c.borrow().len() as u16;
        (0..n).filter(|&i| class_root(c, i) == root).collect()
    })
}

/// The shapes in set shape `k`'s class.
fn set_class(k: u16) -> Vec<u16> {
    deps::read(Dep::ShapeClasses);
    SET_CLASSES.with(|c| {
        let root = class_root(c, k);
        let n = c.borrow().len() as u16;
        (0..n).filter(|&i| class_root(c, i) == root).collect()
    })
}

/// What the shapes in dict shape `k`'s class hold, joined.
fn dict_class_holds(k: u16) -> (Ty, Ty) {
    dict_class(k)
        .into_iter()
        .fold((Ty::Unknown, Ty::Unknown), |(ka, va), i| {
            let (kb, vb) = dict_shape(i);
            (ka.join(kb), va.join(vb))
        })
}

/// What the shapes in set shape `k`'s class hold, joined.
fn set_class_holds(k: u16) -> Ty {
    set_class(k)
        .into_iter()
        .fold(Ty::Unknown, |e, i| e.join(set_shape(i).0))
}

/// A part of a dict or set class that a shape may leave undecided.
#[derive(Clone, Copy, PartialEq)]
enum ClassPart {
    DictKey,
    DictValue,
    SetElem,
}

/// `held`, what class `root` holds in `part`, settled for a shape that
/// leaves it undecided. A class that holds itself there has no finite
/// type, so the innermost one holds dynamic values.
fn settled_from_class(part: ClassPart, root: u16, held: Ty) -> Ty {
    let at = (part, root);
    if SETTLING.with(|s| s.borrow().contains(&at)) {
        return Ty::Object;
    }
    SETTLING.with(|s| s.borrow_mut().push(at));
    let settled = held.settled();
    SETTLING.with(|s| s.borrow_mut().pop());
    settled
}

/// Stop joins from merging shape classes: the lowering that keeps its
/// output reads the classes as they now stand. The stores an earlier
/// lowering noted are forgotten, since they read classes still growing.
pub(crate) fn close_shape_classes() {
    // Every shape with its settled form, until settling makes no shape.
    loop {
        let (dicts, sets) = (
            DICT_SHAPES.with(|t| t.borrow().len()),
            SET_SHAPES.with(|t| t.borrow().len()),
        );
        for k in 0..dicts as u16 {
            let _ = Ty::Dict(k).settled();
        }
        for k in 0..sets as u16 {
            let _ = Ty::Set(k).settled();
        }
        if DICT_SHAPES.with(|t| t.borrow().len()) == dicts
            && SET_SHAPES.with(|t| t.borrow().len()) == sets
        {
            break;
        }
    }
    CLOSED_AT.with(|c| {
        c.set((
            DICT_SHAPES.with(|t| t.borrow().len()),
            SET_SHAPES.with(|t| t.borrow().len()),
        ))
    });
    CLASSES_OPEN.with(|c| c.set(false));
    DICT_STORES.with(|t| t.borrow_mut().clear());
    SET_STORES.with(|t| t.borrow_mut().clear());
    DICT_STORE_SHAPES.with(|t| t.borrow_mut().clear());
    SET_STORE_SHAPES.with(|t| t.borrow_mut().clear());
}

/// The key and value types of dict shape `k`.
pub(crate) fn dict_shape(k: u16) -> (Ty, Ty) {
    DICT_SHAPES.with(|t| t.borrow()[k as usize])
}

/// A dict of dynamic keys and values.
pub(crate) fn dynamic_dict() -> Ty {
    dict_of(Ty::Object, Ty::Object)
}

/// The set type with this element type, frozen or not.
pub(crate) fn set_of(elem: Ty, frozen: bool) -> Ty {
    let elem = elem.boxed_view();
    SET_SHAPES.with(|t| {
        let mut table = t.borrow_mut();
        if let Some(k) = table.iter().position(|shape| *shape == (elem, frozen)) {
            return Ty::Set(k as u16);
        }
        let k = u16::try_from(table.len()).expect("fewer than 65536 set shapes in a program");
        table.push((elem, frozen));
        SET_CLASSES.with(|c| c.borrow_mut().push(k));
        Ty::Set(k)
    })
}

/// The element type of set shape `k`, and whether it is frozen.
pub(crate) fn set_shape(k: u16) -> (Ty, bool) {
    SET_SHAPES.with(|t| t.borrow()[k as usize])
}

/// A set of dynamic values.
pub(crate) fn dynamic_set(frozen: bool) -> Ty {
    set_of(Ty::Object, frozen)
}

/// Whether dicts and sets store their keys, values and elements as the
/// types inference gave them. `ZYNTAX_DYNAMIC_TABLES=1` stores every one
/// as dynamic values, as the library's own dict and set do; safe to run
/// with.
pub(crate) fn typed_tables() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("ZYNTAX_DYNAMIC_TABLES").is_none())
}

/// How a table stores a key (`key`) or a value of type `ty`: as itself
/// when the table has a field of that kind, else as a box. A key is a
/// number, a string, a tuple or a frozenset; a value may also be a
/// bool, an instance or a container, which is held by reference.
pub(crate) fn table_stored(ty: Ty, key: bool) -> Ty {
    if !typed_tables() {
        return Ty::Object;
    }
    // A bool, alone or in a tuple, is boxed: the interpreter misplaces
    // the entries of a table whose struct has a one-byte field.
    fn holds_bool(t: Ty) -> bool {
        match t {
            Ty::Bool => true,
            Ty::Tuple(k) => tuple_shape(k).into_iter().any(|f| holds_bool(f.settled())),
            _ => false,
        }
    }
    match ty.settled() {
        t if holds_bool(t) => Ty::Object,
        t @ (Ty::Int | Ty::Float | Ty::Str | Ty::Tuple(_)) => t,
        Ty::Class(k) if !key => Ty::Class(k),
        Ty::List(e) if !key => Ty::List(e),
        // A table held in a table: its store comes first, so the store
        // holding it is declared after it.
        // A table held in a table, as its class stores it: its store
        // comes first, so the store holding it is declared after it.
        Ty::Dict(k) if !key => match dict_store(k) {
            None => dynamic_dict(),
            Some(i) => {
                let (sk, sv) = dict_stores()[i as usize];
                dict_of(sk, sv)
            }
        },
        Ty::Set(k) => match set_shape(k) {
            (_, frozen) if frozen || !key => set_of(set_store(k).1, frozen),
            _ => Ty::Object,
        },
        _ => Ty::Object,
    }
}

/// The store of dict shape `k`: its index among [`dict_stores`], or
/// None for the library's dict of dynamic keys and values.
pub(crate) fn dict_store(k: u16) -> Option<u16> {
    // What every shape of the class holds.
    let (key, value) = dict_class_holds(k);
    let stored = (table_stored(key, true), table_stored(value, false));
    if stored == (Ty::Object, Ty::Object) {
        return None;
    }
    Some(DICT_STORES.with(|t| {
        let mut table = t.borrow_mut();
        if let Some(i) = table.iter().position(|s| *s == stored) {
            return i as u16;
        }
        let i = u16::try_from(table.len()).expect("fewer than 65536 dict stores in a program");
        table.push(stored);
        DICT_STORE_SHAPES.with(|r| r.borrow_mut().push(k));
        i
    }))
}

/// The store of dict type `ty`, as [`dict_store`] names it.
pub(crate) fn dict_store_of(ty: Ty) -> Option<u16> {
    match ty {
        Ty::Dict(k) => dict_store(k),
        other => unreachable!("a dict type, not {other:?}"),
    }
}

/// A dict shape of store `i`.
pub(crate) fn dict_store_shape(i: u16) -> Ty {
    Ty::Dict(DICT_STORE_SHAPES.with(|r| r.borrow()[i as usize]))
}

/// A set shape of store `i`, as a set or as a frozenset, where one was
/// seen.
pub(crate) fn set_store_shape(i: u16, frozen: bool) -> Option<Ty> {
    SET_STORE_SHAPES
        .with(|r| r.borrow()[i as usize][frozen as usize])
        .map(Ty::Set)
}

/// The dict stores the lowering used, by index.
pub(crate) fn dict_stores() -> Vec<(Ty, Ty)> {
    DICT_STORES.with(|t| t.borrow().clone())
}

/// The store of set shape `k`: its index among [`set_stores`], and how
/// it stores its elements.
pub(crate) fn set_store(k: u16) -> (u16, Ty) {
    let stored = table_stored(set_class_holds(k), true);
    let i = SET_STORES.with(|t| {
        let mut table = t.borrow_mut();
        if let Some(i) = table.iter().position(|s| *s == stored) {
            return i as u16;
        }
        let i = u16::try_from(table.len()).expect("fewer than 32768 set stores in a program");
        assert!(i < 0x8000, "fewer than 32768 set stores in a program");
        table.push(stored);
        SET_STORE_SHAPES.with(|r| r.borrow_mut().push([None, None]));
        i
    });
    let frozen = set_shape(k).1 as usize;
    SET_STORE_SHAPES.with(|r| {
        let mut shapes = r.borrow_mut();
        if shapes[i as usize][frozen].is_none() {
            shapes[i as usize][frozen] = Some(k);
        }
    });
    (i, stored)
}

/// The set stores the lowering used, by index.
pub(crate) fn set_stores() -> Vec<Ty> {
    SET_STORES.with(|t| t.borrow().clone())
}

/// Record that a list of elements of kind `e`, a tuple or list shape,
/// is used, with the kinds its functions call on: an inner list's, and
/// an inner array's storage. Its position among the noted kinds.
pub(crate) fn note_elem_list(e: Elem) -> u16 {
    if let Some(i) = ELEM_LISTS.with(|t| t.borrow().iter().position(|x| *x == e)) {
        return i as u16;
    }
    if let Elem::List(k) = e {
        match list_shape(k) {
            inner @ (Elem::Tuple(_) | Elem::List(_)) => {
                note_elem_list(inner);
            }
            Elem::Array(c) => note_array_kind(c.storage()),
            _ => {}
        }
    }
    ELEM_LISTS.with(|t| {
        let mut table = t.borrow_mut();
        let i = u16::try_from(table.len()).expect("fewer than 65536 element kinds in a program");
        table.push(e);
        i
    })
}

/// The element kinds noted so far, in the order their tags number them.
pub(crate) fn elem_lists() -> Vec<Elem> {
    ELEM_LISTS.with(|t| t.borrow().clone())
}

/// The index of list shape `e`: the inner kind of a list held as a
/// list's element.
pub(crate) fn list_shape_of(e: Elem) -> u16 {
    LIST_SHAPES.with(|t| {
        let mut table = t.borrow_mut();
        if let Some(k) = table.iter().position(|x| *x == e) {
            return k as u16;
        }
        let k = u16::try_from(table.len()).expect("fewer than 65536 list shapes in a program");
        table.push(e);
        k
    })
}

/// The inner element kind of list shape `k`.
pub(crate) fn list_shape(k: u16) -> Elem {
    LIST_SHAPES.with(|t| t.borrow()[k as usize])
}

/// How many shapes the program has interned.
pub(crate) fn tuple_shape_count() -> usize {
    TUPLE_SHAPES.with(|t| t.borrow().len())
}

/// The tuple type of these element types. The empty tuple is a dynamic
/// value: a struct of no fields has no value to hold. An element with
/// no value of its own to store (None) or none a field can hold (a
/// generator) is stored boxed.
pub(crate) fn tuple_of(elems: Vec<Ty>) -> Ty {
    if elems.is_empty() {
        return Ty::Object;
    }
    let elems: Vec<Ty> = elems
        .into_iter()
        .map(|t| match t {
            Ty::Gen(_) | Ty::MaybeList(_) | Ty::MaybeTuple(_) | Ty::TupleOf(_) => Ty::Object,
            Ty::Num(_) if !crate::lower::num::enabled() => Ty::Object,
            other => other,
        })
        .collect();
    TUPLE_SHAPES.with(|t| {
        let mut table = t.borrow_mut();
        if let Some(k) = table.iter().position(|shape| *shape == elems) {
            return Ty::Tuple(k as u16);
        }
        let k = u16::try_from(table.len()).expect("fewer than 65536 tuple shapes in a program");
        table.push(elems);
        Ty::Tuple(k)
    })
}

/// The generator type yielding `ty`: one of its own when a fiber step can
/// carry `ty` as the address it is held by (a list's or tuple's header,
/// or an instance), else the generator of dynamic values.
pub(crate) fn gen_of(ty: Ty) -> Ty {
    if !matches!(ty, Ty::List(_) | Ty::TupleOf(_) | Ty::Class(_)) {
        return Ty::Gen(0);
    }
    GEN_YIELDS.with(|t| {
        let mut table = t.borrow_mut();
        if let Some(k) = table.iter().position(|y| *y == ty) {
            return Ty::Gen(k as u16 + 1);
        }
        table.push(ty);
        Ty::Gen(u16::try_from(table.len()).expect("fewer than 65536 generator types in a program"))
    })
}

/// How many generator types past the first the program has.
pub(crate) fn gen_type_count() -> u16 {
    GEN_YIELDS.with(|t| t.borrow().len() as u16)
}

/// What the generator type `k` yields.
pub(crate) fn gen_yield(k: u16) -> Ty {
    match k {
        0 => Ty::Object,
        k => GEN_YIELDS.with(|t| t.borrow()[k as usize - 1]),
    }
}

/// The element types of the tuple shape `k`.
pub(crate) fn tuple_shape(k: u16) -> Vec<Ty> {
    TUPLE_SHAPES.with(|t| t.borrow()[k as usize].clone())
}

/// The most functions a [`Ty::Funcs`] tells apart; a value that may be
/// more is dynamic.
const MAX_FUNC_SET: usize = 8;

/// The type of a value that is one of the module functions `members`
/// (indices of [`Ty::Func`]): the function itself when there is one.
pub(crate) fn func_set(mut members: Vec<u16>) -> Ty {
    members.sort_unstable();
    members.dedup();
    match members.len() {
        0 => Ty::Unknown,
        1 => Ty::Func(members[0]),
        n if n > MAX_FUNC_SET => Ty::Object,
        _ => FUNC_SETS.with(|t| {
            let mut table = t.borrow_mut();
            if let Some(k) = table.iter().position(|set| *set == members) {
                return Ty::Funcs(k as u16);
            }
            let k =
                u16::try_from(table.len()).expect("fewer than 65536 function sets in a program");
            table.push(members);
            Ty::Funcs(k)
        }),
    }
}

/// The [`Ty::Func`] indices of function set `k`.
pub(crate) fn func_set_members(k: u16) -> Vec<u16> {
    FUNC_SETS.with(|t| t.borrow()[k as usize].clone())
}

/// The list of run-time numbers two lists of numbers of different kinds
/// join to, the list of tuples two lists of tuples join to where their
/// fields differ only in which numbers they hold, and a tuple holding
/// such lists where the tuples otherwise join element by element.
fn number_list_join(a: Ty, b: Ty) -> Option<Ty> {
    if !crate::lower::num::enabled() {
        return None;
    }
    match (a, b) {
        (Ty::List(Elem::Tuple(x)), Ty::List(Elem::Tuple(y))) if x != y => {
            let (xs, ys) = (tuple_shape(x), tuple_shape(y));
            if xs.len() != ys.len() {
                return None;
            }
            let mut joined = Vec::with_capacity(xs.len());
            for (p, q) in xs.into_iter().zip(ys) {
                joined.push(match (p.mask(), q.mask()) {
                    _ if p == q => p,
                    (Some(_), Some(_)) => p.join_num(q),
                    _ => return None,
                });
            }
            match tuple_of(joined) {
                Ty::Tuple(k) => Some(Ty::List(Elem::Tuple(k))),
                _ => None,
            }
        }
        (Ty::List(x), Ty::List(y)) if x != y => {
            Some(Ty::List(Elem::Num(x.ty().mask()? | y.ty().mask()?)))
        }
        (Ty::Tuple(x), Ty::Tuple(y)) if x != y => {
            let (xs, ys) = (tuple_shape(x), tuple_shape(y));
            if xs.len() != ys.len() {
                return None;
            }
            let mut joined = Vec::with_capacity(xs.len());
            let mut lists = false;
            for (p, q) in xs.into_iter().zip(ys) {
                joined.push(match number_list_join(p, q) {
                    Some(t) => {
                        lists = true;
                        t
                    }
                    None if p.mask().is_some() && q.mask().is_some() => p.join_num(q),
                    None => p.join(q),
                });
            }
            lists.then(|| tuple_of(joined))
        }
        _ => None,
    }
}

/// Whether a value of `passed` given to a parameter of `param` is
/// converted on the way: a list of numbers of another kind, alone or in
/// a tuple, becomes a copy.
fn converts_number_list(passed: Ty, param: Ty) -> bool {
    match (passed, param) {
        (Ty::List(Elem::Tuple(p)), Ty::List(Elem::Tuple(m))) => p != m,
        (Ty::List(Elem::Num(p)), Ty::List(Elem::Num(m))) => p & !m != 0,
        (Ty::List(Elem::Int | Elem::Float), Ty::List(Elem::Num(_))) => true,
        (Ty::Tuple(x), Ty::Tuple(y)) if x != y => {
            let (xs, ys) = (tuple_shape(x), tuple_shape(y));
            xs.len() == ys.len()
                && xs
                    .into_iter()
                    .zip(ys)
                    .any(|(p, q)| converts_number_list(p, q))
        }
        _ => false,
    }
}

/// The most classes a [`Ty::Classes`] tells apart; an instance that may
/// be of more is dynamic.
const MAX_CLASS_SET: usize = 8;

/// The type of an instance of one of the classes `members`: the class
/// itself when there is one.
pub(crate) fn class_set(mut members: Vec<u16>) -> Ty {
    members.sort_unstable();
    members.dedup();
    match members.len() {
        0 => Ty::Unknown,
        1 => Ty::Class(members[0]),
        n if n > MAX_CLASS_SET => Ty::Object,
        _ => CLASS_SETS.with(|t| {
            let mut table = t.borrow_mut();
            if let Some(k) = table.iter().position(|set| *set == members) {
                return Ty::Classes(k as u16);
            }
            let k = u16::try_from(table.len()).expect("fewer than 65536 class sets in a program");
            table.push(members);
            Ty::Classes(k)
        }),
    }
}

/// Record that a box is read back as an instance of class set `k`.
pub(crate) fn note_class_set_unbox(k: u16) {
    CLASS_SET_UNBOXES.with(|t| t.borrow_mut().insert(k));
}

/// The class sets boxes are read back as.
pub(crate) fn class_set_unboxes() -> Vec<u16> {
    CLASS_SET_UNBOXES.with(|t| t.borrow().iter().copied().collect())
}

/// The classes of class set `k`.
pub(crate) fn class_set_members(k: u16) -> Vec<u16> {
    CLASS_SETS.with(|t| t.borrow()[k as usize].clone())
}

/// The classes an instance of `ty` may be of, when it is one or a set.
pub(crate) fn classes_of(ty: Ty) -> Option<Vec<u16>> {
    match ty {
        Ty::Class(k) => Some(vec![k]),
        Ty::Classes(k) => Some(class_set_members(k)),
        _ => None,
    }
}

/// The functions a value of `ty` may be, when it is one or a set of them.
fn funcs_of(ty: Ty) -> Option<Vec<u16>> {
    match ty {
        Ty::Func(k) => Some(vec![k]),
        Ty::Funcs(k) => Some(func_set_members(k)),
        _ => None,
    }
}

impl Ty {
    /// The mask bits of [`Ty::Num`].
    pub(crate) const NUM_NONE: u8 = 1;
    pub(crate) const NUM_BOOL: u8 = 2;
    pub(crate) const NUM_INT: u8 = 4;
    pub(crate) const NUM_FLOAT: u8 = 8;

    /// The type whose values are the kinds `mask` names: one kind is
    /// its own type, several a [`Ty::Num`].
    pub(crate) fn num(mask: u8) -> Ty {
        match mask {
            0 => Ty::Unknown,
            Ty::NUM_NONE => Ty::None,
            Ty::NUM_BOOL => Ty::Bool,
            Ty::NUM_INT => Ty::Int,
            Ty::NUM_FLOAT => Ty::Float,
            m => Ty::Num(m),
        }
    }

    /// The kinds a value of this type can be, when they are among int,
    /// float, bool and None.
    pub(crate) fn mask(self) -> Option<u8> {
        match self {
            Ty::None => Some(Ty::NUM_NONE),
            Ty::Bool => Some(Ty::NUM_BOOL),
            Ty::Int => Some(Ty::NUM_INT),
            Ty::Float => Some(Ty::NUM_FLOAT),
            Ty::Num(m) => Some(m),
            _ => None,
        }
    }

    /// A value struct of [`Ty::Num`] is read as the box it stands for
    /// wherever the reader has no arm of its own for it.
    pub(crate) fn boxed_view(self) -> Ty {
        match self {
            Ty::Num(_) | Ty::MaybeList(_) | Ty::MaybeTuple(_) | Ty::TupleOf(_) => Ty::Object,
            t => t,
        }
    }

    /// The type as a field or a local stores it: a run-time number, a
    /// list or None as itself.
    pub(crate) fn stored_view(self) -> Ty {
        if !crate::lower::num::enabled() {
            return self.boxed_view();
        }
        self
    }

    /// The join of two values of a local or a field when one may be None
    /// and the rest are lists of one kind, a [`Ty::MaybeList`], or
    /// tuples, a [`Ty::MaybeTuple`]. `None` for any other pair, which
    /// [`Ty::join`] decides.
    pub(crate) fn join_nullable(self, other: Ty) -> Option<Ty> {
        if let Some(t) = self.join_maybe_tuple(other) {
            return Some(t);
        }
        if !nullable_lists() {
            return None;
        }
        let part = |t: Ty| match t {
            Ty::None => Some((true, None)),
            Ty::List(e) => Some((false, Some(Ty::List(e)))),
            Ty::MaybeList(e) => Some((true, Some(Ty::List(e)))),
            _ => None,
        };
        let (none_a, list_a) = part(self)?;
        let (none_b, list_b) = part(other)?;
        if !(none_a || none_b) {
            return None;
        }
        let list = match (list_a, list_b) {
            (Some(a), Some(b)) => a.join(b),
            (Some(a), None) | (None, Some(a)) => a,
            (None, None) => return None,
        };
        match list {
            Ty::List(e) => Some(Ty::MaybeList(e)),
            _ => None,
        }
    }

    /// The join of two values when one may be None and the rest are
    /// tuples whose shapes join: a [`Ty::MaybeTuple`]. `None` for any
    /// other pair.
    pub(crate) fn join_maybe_tuple(self, other: Ty) -> Option<Ty> {
        if !nullable_tuples() {
            return None;
        }
        let part = |t: Ty| match t {
            Ty::None => Some((true, None)),
            Ty::Tuple(k) => Some((false, Some(Ty::Tuple(k)))),
            Ty::MaybeTuple(k) => Some((true, Some(Ty::Tuple(k)))),
            _ => None,
        };
        let (none_a, tuple_a) = part(self)?;
        let (none_b, tuple_b) = part(other)?;
        if !(none_a || none_b) {
            return None;
        }
        let tuple = match (tuple_a, tuple_b) {
            (Some(a), Some(b)) => a.join(b),
            (Some(a), None) | (None, Some(a)) => a,
            (None, None) => return None,
        };
        match tuple {
            Ty::Tuple(k) => Some(Ty::MaybeTuple(k)),
            _ => None,
        }
    }

    /// The join of two values one local, parameter or result holds: two
    /// of int, float, bool and None make a [`Ty::Num`] of them, where
    /// [`Ty::join`] makes them dynamic.
    pub(crate) fn join_num(self, other: Ty) -> Ty {
        if let Some(t) = self.join_maybe_tuple(other) {
            return t;
        }
        match (self.mask(), other.mask()) {
            (Some(a), Some(b)) if crate::lower::num::enabled() => Ty::num(a | b),
            _ => self.join(other),
        }
    }

    /// The join of two assignments to one name.
    pub(crate) fn join(self, other: Ty) -> Ty {
        match (self, other) {
            (Ty::Unknown, t) | (t, Ty::Unknown) => t,
            (a, b) if a == b => a,
            // A run-time number takes in another of its kinds.
            (Ty::Num(a), b) | (b, Ty::Num(a)) if b.mask().is_some() => {
                Ty::num(a | b.mask().unwrap_or(0))
            }
            // An instance is a pointer, and None is the null one.
            (Ty::None, Ty::Class(k)) | (Ty::Class(k), Ty::None) => Ty::Class(k),
            (Ty::None, Ty::Classes(k)) | (Ty::Classes(k), Ty::None) => Ty::Classes(k),
            // Instances of unrelated classes make the set of them.
            (a, b) if let (Some(x), Some(y)) = (classes_of(a), classes_of(b)) => {
                class_set(x.into_iter().chain(y).collect())
            }
            // Module functions named as values make the set of them.
            (a, b) if let (Some(x), Some(y)) = (funcs_of(a), funcs_of(b)) => {
                func_set(x.into_iter().chain(y).collect())
            }
            // Two shapes of one arity join element by element.
            // Two tuples join field with field, a field holding a run-time
            // number as itself.
            (Ty::Tuple(a), Ty::Tuple(b)) => {
                let (a, b) = (tuple_shape(a), tuple_shape(b));
                if a.len() != b.len() {
                    return Ty::Object;
                }
                tuple_of(
                    a.into_iter()
                        .zip(b)
                        .map(|(x, y)| x.join_num(y).stored_view())
                        .collect(),
                )
            }
            // Two dicts join key with key and value with value.
            (Ty::Dict(a), Ty::Dict(b)) => {
                let ((ka, va), (kb, vb)) = (dict_shape(a), dict_shape(b));
                let joined = dict_of(ka.join(kb), va.join(vb));
                if let Ty::Dict(j) = joined {
                    merge_classes(&DICT_CLASSES, a, b);
                    merge_classes(&DICT_CLASSES, a, j);
                }
                joined
            }
            // Two sets join element with element; a set and a frozenset
            // are two types.
            (Ty::Set(a), Ty::Set(b)) => {
                let ((ea, fa), (eb, fb)) = (set_shape(a), set_shape(b));
                if fa != fb {
                    return Ty::Object;
                }
                let joined = set_of(ea.join(eb), fa);
                if let Ty::Set(j) = joined {
                    merge_classes(&SET_CLASSES, a, b);
                    merge_classes(&SET_CLASSES, a, j);
                }
                joined
            }
            // Two lists of shapes are one list seen before and after
            // its elements were typed; of two shapes decided apart
            // they are lists of two kinds.
            (Ty::List(_), Ty::List(_)) if self.refined_by(other) => other,
            (Ty::List(_), Ty::List(_)) if other.refined_by(self) => self,
            _ => Ty::Object,
        }
    }

    /// Whether `other` is this type with some of what was still
    /// undecided in it decided.
    fn refined_by(self, other: Ty) -> bool {
        match (self, other) {
            (a, b) if a == b => true,
            (Ty::Unknown, _) => true,
            (Ty::Tuple(a), Ty::Tuple(b)) => {
                let (a, b) = (tuple_shape(a), tuple_shape(b));
                a.len() == b.len() && a.into_iter().zip(b).all(|(x, y)| x.refined_by(y))
            }
            (Ty::Dict(a), Ty::Dict(b)) => {
                let ((ka, va), (kb, vb)) = (dict_shape(a), dict_shape(b));
                ka.refined_by(kb) && va.refined_by(vb)
            }
            (Ty::Set(a), Ty::Set(b)) => {
                let ((ea, fa), (eb, fb)) = (set_shape(a), set_shape(b));
                fa == fb && ea.refined_by(eb)
            }
            (Ty::List(Elem::Tuple(a)), Ty::List(Elem::Tuple(b))) => {
                Ty::Tuple(a).refined_by(Ty::Tuple(b))
            }
            (Ty::List(Elem::List(a)), Ty::List(Elem::List(b))) => {
                Ty::List(list_shape(a)).refined_by(Ty::List(list_shape(b)))
            }
            (Ty::List(Elem::Dict(a)), Ty::List(Elem::Dict(b))) => {
                Ty::Dict(a).refined_by(Ty::Dict(b))
            }
            (Ty::List(Elem::Set(a)), Ty::List(Elem::Set(b))) => Ty::Set(a).refined_by(Ty::Set(b)),
            _ => false,
        }
    }

    /// The type as a trace spells it: a tuple or dict shape by its
    /// element types rather than its index.
    pub(crate) fn describe(self) -> String {
        let list = |tys: Vec<Ty>| {
            tys.into_iter()
                .map(Ty::describe)
                .collect::<Vec<_>>()
                .join(", ")
        };
        match self {
            Ty::Tuple(k) => format!("Tuple({})", list(tuple_shape(k))),
            Ty::Dict(k) => {
                let (key, value) = dict_shape(k);
                format!("Dict({})", list(vec![key, value]))
            }
            Ty::Set(k) => match set_shape(k) {
                (elem, true) => format!("Set({},frozen)", elem.describe()),
                (elem, false) => format!("Set({})", elem.describe()),
            },
            Ty::List(Elem::Tuple(k)) => format!("List({})", Ty::Tuple(k).describe()),
            Ty::List(Elem::List(k)) => format!("List({})", Ty::List(list_shape(k)).describe()),
            Ty::List(Elem::Dict(k)) => format!("List({})", Ty::Dict(k).describe()),
            Ty::List(Elem::Set(k)) => format!("List({})", Ty::Set(k).describe()),
            Ty::List(Elem::Array(c)) => format!("Array({})", c.letter()),
            Ty::MaybeList(e) => format!("{}|None", Ty::List(e).describe()),
            Ty::MaybeTuple(k) => format!("{}|None", Ty::Tuple(k).describe()),
            Ty::TupleOf(e) => format!("TupleOf({})", e.ty().describe()),
            Ty::Num(m) => {
                let names: Vec<&str> = [
                    (Ty::NUM_INT, "int"),
                    (Ty::NUM_FLOAT, "float"),
                    (Ty::NUM_BOOL, "bool"),
                    (Ty::NUM_NONE, "None"),
                ]
                .into_iter()
                .filter(|(bit, _)| m & bit != 0)
                .map(|(_, name)| name)
                .collect();
                format!("Num({})", names.join("|"))
            }
            other => format!("{other:?}"),
        }
    }

    /// The shape of a tuple type.
    pub(crate) fn tuple_elems(self) -> Option<Vec<Ty>> {
        match self {
            Ty::Tuple(k) => Some(tuple_shape(k)),
            _ => None,
        }
    }

    /// The list or tuple a list or tuple or None is read as where None
    /// raises.
    pub(crate) fn present(self) -> Ty {
        match self {
            Ty::MaybeTuple(k) => Ty::Tuple(k),
            Ty::MaybeList(e) => Ty::List(e),
            t => t,
        }
    }

    /// This type once inference is over: whatever it left undecided is
    /// dynamic, inside a tuple's shape as well.
    pub(crate) fn settled(self) -> Ty {
        match self {
            Ty::Unknown => Ty::Object,
            Ty::Tuple(k) => tuple_of(tuple_shape(k).into_iter().map(Ty::settled).collect()),
            // What is undecided in a dict or set is what its class holds
            // there: the shapes one value takes on stay one class.
            Ty::Dict(k) => {
                let (key, value) = dict_shape(k);
                let (class_key, class_value) = dict_class_holds(k);
                let root = DICT_CLASSES.with(|c| class_root(c, k));
                let decided = |t: Ty, part, class: Ty| match t {
                    Ty::Unknown => settled_from_class(part, root, class),
                    t => t.settled(),
                };
                let settled = dict_of(
                    decided(key, ClassPart::DictKey, class_key),
                    decided(value, ClassPart::DictValue, class_value),
                );
                if let Ty::Dict(s) = settled
                    && (CLASSES_OPEN.with(|c| c.get())
                        || s as usize >= CLOSED_AT.with(|c| c.get().0))
                {
                    force_merge(&DICT_CLASSES, k, s);
                }
                settled
            }
            Ty::Set(k) => {
                let (elem, frozen) = set_shape(k);
                let settled = match elem {
                    Ty::Unknown => {
                        let root = SET_CLASSES.with(|c| class_root(c, k));
                        let held = set_class_holds(k);
                        set_of(settled_from_class(ClassPart::SetElem, root, held), frozen)
                    }
                    e => set_of(e.settled(), frozen),
                };
                if let Ty::Set(s) = settled
                    && (CLASSES_OPEN.with(|c| c.get())
                        || s as usize >= CLOSED_AT.with(|c| c.get().1))
                {
                    force_merge(&SET_CLASSES, k, s);
                }
                settled
            }
            Ty::List(Elem::Tuple(k)) => Ty::List(Elem::of(Ty::Tuple(k).settled())),
            Ty::List(Elem::List(k)) => Ty::List(Elem::of(Ty::List(list_shape(k)).settled())),
            Ty::List(Elem::Dict(k)) => Ty::List(Elem::of(Ty::Dict(k).settled())),
            Ty::List(Elem::Set(k)) => Ty::List(Elem::of(Ty::Set(k).settled())),
            Ty::MaybeList(e) => match Ty::List(e).settled() {
                Ty::List(e) => Ty::MaybeList(e),
                other => other,
            },
            Ty::MaybeTuple(k) => match Ty::Tuple(k).settled() {
                Ty::Tuple(k) => Ty::MaybeTuple(k),
                _ => Ty::Object,
            },
            Ty::TupleOf(e) => match Ty::List(e).settled() {
                Ty::List(e) if tuple_elem(e) => Ty::TupleOf(e),
                _ => Ty::Object,
            },
            other => other,
        }
    }

    pub(crate) fn is_numeric(self) -> bool {
        matches!(self, Ty::Int | Ty::Float | Ty::Bool)
    }

    /// The element type of a sequence, when it is one: for a tuple,
    /// the kind its elements are read as when they are read by a
    /// position only the runtime knows, which is the list kind the join
    /// of its elements is stored as.
    pub(crate) fn element(self) -> Option<Ty> {
        match self {
            Ty::List(e) | Ty::TupleOf(e) => Some(e.ty()),
            Ty::Tuple(k) => {
                let joined = tuple_shape(k).into_iter().fold(Ty::Unknown, Ty::join);
                Some(match joined {
                    Ty::Unknown => Ty::Unknown,
                    other => Elem::of(other).ty(),
                })
            }
            // A dict iterates as its keys.
            Ty::Dict(k) => Some(match dict_shape(k).0 {
                Ty::Unknown => Ty::Unknown,
                key => Elem::of(key).ty(),
            }),
            // A set iterates as its elements.
            Ty::Set(k) => Some(set_shape(k).0),
            Ty::Gen(k) => Some(gen_yield(k)),
            Ty::Str => Some(Ty::Str),
            // Bytes iterate as their byte values; a file as its lines.
            Ty::Bytes => Some(Ty::Int),
            Ty::File(mode) => Some(mode.content()),
            Ty::Unknown => Some(Ty::Unknown),
            _ => None,
        }
    }

    /// The type an arithmetic result has when both operands are known
    /// primitives. Bools count as ints, as in Python.
    fn arith(self, other: Ty) -> Ty {
        match (self, other) {
            (Ty::Float, x) | (x, Ty::Float) if x.is_numeric() => Ty::Float,
            (a, b) if a.is_numeric() && b.is_numeric() => Ty::Int,
            (Ty::Unknown, _) | (_, Ty::Unknown) => Ty::Unknown,
            _ => Ty::Object,
        }
    }
}

/// A function's signature as far as inference knows it.
#[derive(Clone, Debug)]
pub(crate) struct Sig {
    pub(crate) params: Vec<(String, Ty)>,
    pub(crate) ret: Ty,
    /// Each parameter's default, evaluated at the call site that leaves
    /// the parameter out.
    pub(crate) defaults: Vec<Option<py::Expr>>,
    /// Per parameter, whether every call passes None: inferred
    /// parameters of a closed item only. Such a parameter is carried as
    /// a dynamic value, the IR having no None to pass.
    pub(crate) none_params: Vec<bool>,
}

/// One instance of an item for the argument types of a call site: the
/// item's body lowered again against those types, under its own name.
/// The item's own function stays the instance for the join of every
/// call; see [`specialise`].
#[derive(Clone, Debug)]
pub(crate) struct SpecInfo {
    /// The item it is an instance of, by the name the item lowers to.
    pub(crate) item: String,
    /// The function this instance lowers to.
    pub(crate) name: String,
    pub(crate) sig: Sig,
}

/// How many instances an item gets before further signatures use the
/// item's own function.
pub(crate) const MAX_SPECS: usize = 4;

/// A native function a host member is bound to: the symbol it links
/// against, its operand types and its result type.
pub(crate) type NativeExtern = (String, Vec<zyntax_typed_ast::Type>, zyntax_typed_ast::Type);

/// What the module declares: every `def` by name, and the library's
/// `List<T>` so list types can be spelled the way the library spells
/// them.
#[derive(Default, Debug)]
pub(crate) struct Module {
    /// The class of slice objects, in a program that has them.
    pub(crate) slice_class: Option<u16>,
    pub(crate) funcs: HashMap<String, Sig>,
    /// The module functions a value can name, in definition order: no
    /// method, no decorated `def`, none bound again (see
    /// [`crate::rebind::rebound_defs`]). [`Ty::Func`] indexes it.
    pub(crate) items_by_index: Vec<String>,
    /// The index of each of [`Self::items_by_index`] by name.
    pub(crate) func_values: HashMap<String, u16>,
    /// The functions that are methods, by the name they lower to.
    pub(crate) methods: HashSet<String>,
    /// Whether any of [`Self::methods`] takes its arguments as one list.
    pub(crate) packs: bool,
    /// For each item, which parameters keep their declared type in
    /// every instance: a method's receiver and an annotated parameter,
    /// whose annotation is checked on the way in.
    pub(crate) fixed_params: HashMap<String, Vec<bool>>,
    /// The per-signature instances of items, and their index by item
    /// and parameter types.
    pub(crate) specs: Vec<SpecInfo>,
    pub(crate) spec_index: HashMap<(String, Vec<Ty>), usize>,
    /// Class instances reached through a guarded dynamic function entry.
    pub(crate) guarded_specs: HashSet<usize>,
    /// A forwarding instance cannot be re-entered from its item's guard.
    pub(crate) failed_specs: std::cell::RefCell<HashSet<String>>,
    /// Module-level variables a function reads or declares `global`,
    /// with the join of everything assigned to them anywhere.
    pub(crate) globals: HashMap<String, Ty>,
    /// Functions the lowering produced from nested defs and lambdas,
    /// and the value adapters of module functions, to be declared with
    /// the program.
    pub(crate) lifted: std::cell::RefCell<Vec<TypedFunction>>,
    /// Module functions used as values, which need an adapter.
    pub(crate) adapters: std::cell::RefCell<std::collections::BTreeSet<String>>,
    /// A number for each method the program binds, by name.
    pub(crate) bound_names: std::cell::RefCell<HashMap<String, u16>>,
    /// A number for the code of each function record, by its name; what
    /// a record is told apart by.
    pub(crate) code_numbers: std::cell::RefCell<HashMap<String, u16>>,
    /// What a call by keyword needs of the functions made values, by the
    /// name of the code their records hold; see [`Signature`].
    pub(crate) signatures: std::cell::RefCell<std::collections::BTreeMap<String, Signature>>,
    /// The module functions and classes whose records are kept, by the
    /// name of their code.
    pub(crate) held_values: std::cell::RefCell<std::collections::BTreeMap<String, Sig>>,
    /// Whether anything tests a value against a class held in a variable.
    pub(crate) class_tests: std::cell::Cell<bool>,
    /// Whether anything asks for an exception's class as a value.
    pub(crate) class_values: std::cell::Cell<bool>,
    /// Whether the class of an instance is shown.
    pub(crate) class_texts: std::cell::Cell<bool>,
    /// Whether an attribute is reached by a name known when it runs.
    pub(crate) named_attrs: std::cell::Cell<bool>,
    /// Whether anything asks for a value's signature.
    pub(crate) signature_reads: std::cell::Cell<bool>,
    /// The docstrings of module functions and classes.
    pub(crate) docs: HashMap<String, String>,
    /// Classes used as values: called through a record, they construct.
    pub(crate) class_adapters: std::cell::RefCell<std::collections::BTreeSet<usize>>,
    /// Methods called on a class that only its subclasses define, by
    /// class and name: each needs a dispatcher over those subclasses.
    pub(crate) abstract_calls: std::cell::RefCell<std::collections::BTreeSet<(usize, String)>>,
    /// A counter for names no Python program can spell.
    pub(crate) counter: std::cell::Cell<usize>,
    /// The module's classes, bases before subclasses.
    pub(crate) classes: Vec<ClassInfo>,
    pub(crate) class_index: HashMap<String, usize>,
    pub(crate) hosts: Vec<crate::HostModule>,
    /// The attributes the classes declare (`class C: X = 1`, `C.X = v`).
    pub(crate) class_attrs: std::sync::Arc<crate::class_attrs::ClassAttrs>,
    /// Attribute names read and written on dynamic receivers, and
    /// methods called on them with an argument count: each needs a
    /// dispatcher over the classes that have it.
    pub(crate) attr_reads: std::cell::RefCell<std::collections::BTreeSet<String>>,
    pub(crate) attr_writes: std::cell::RefCell<std::collections::BTreeSet<String>>,
    /// Those stored past a class's `__setattr__`, and whether one is by a
    /// name known when it runs.
    pub(crate) raw_writes: std::cell::RefCell<std::collections::BTreeSet<String>>,
    pub(crate) raw_named: std::cell::Cell<bool>,
    /// Whether a generator may end by an exception.
    pub(crate) generators_raise: std::cell::Cell<bool>,
    /// Whether instances are copied field by field.
    pub(crate) clones: std::cell::Cell<bool>,
    /// Whether the program stores attributes by names it computes on
    /// objects other than a method's own, so that one may have any.
    pub(crate) stores_by_name: std::cell::Cell<bool>,
    /// Whether the program asks an instance for its attributes' names.
    pub(crate) field_names: std::cell::Cell<bool>,
    /// Attribute names `hasattr` asks of dynamic receivers.
    pub(crate) attr_probes: std::cell::RefCell<std::collections::BTreeSet<String>>,
    pub(crate) dyn_methods: std::cell::RefCell<std::collections::BTreeSet<(String, usize)>>,
    /// The native functions host members are bound to, by the name the
    /// program calls them: the symbol they link against, their operand
    /// types and their result type.
    pub(crate) native_externs: std::cell::RefCell<std::collections::BTreeMap<String, NativeExtern>>,
    /// The header-free structs a native lowering reads one value in
    /// memory through, by the value's primitive type.
    pub(crate) views: std::collections::HashMap<String, zyntax_typed_ast::TypeId>,
    pub(crate) list_type: Option<zyntax_typed_ast::TypeId>,
    /// What `__name__` is in this module.
    pub(crate) name: String,
    /// `import m [as n]`: the name a module goes by, to the module.
    pub(crate) imports: HashMap<String, String>,
    /// `from m import x [as y]`: the local name, to the module and the
    /// member.
    pub(crate) from_names: HashMap<String, (String, String)>,
    /// The program's own modules, to the index of their source file.
    pub(crate) files: HashMap<String, u32>,
    /// Each source file's path, by index: what `__file__` is.
    pub(crate) file_names: Vec<String>,
    /// Functions every call of which is in view, so an unannotated
    /// parameter can be typed by what is passed; see [`closed_items`].
    pub(crate) closed: HashSet<String>,
    /// Whether inference is over: while it runs, a field a class does
    /// not yet declare may still be declared this round, and reads of
    /// it are undecided rather than dynamic.
    pub(crate) settled: std::cell::Cell<bool>,
    /// Every lambda and nested `def` in the program, by the function
    /// holding it and its position in the source, with what inference
    /// knows of each. Filled once before inference; the signatures are
    /// refined during it.
    pub(crate) closures: std::cell::RefCell<Vec<ClosureInfo>>,
    /// Closure index by `(file, start of range)`.
    pub(crate) closure_index: HashMap<(u32, u32), u16>,
    /// Every `x = recv.method` a call through `x` can be lowered as a
    /// call on `recv`; see [`BoundInfo`].
    pub(crate) bounds: Vec<BoundInfo>,
    /// Bound method index by `(file, start of the attribute's range)`.
    pub(crate) bound_index: HashMap<(u32, u32), u16>,
    /// For each function, by name, what its body does with each
    /// list-typed parameter: `None` where the list may be kept or
    /// written with anything, else the join of the element kinds
    /// written into it (`Unknown` for a list only read). A caller
    /// passing a list it is still typing reads this; see
    /// [`decide_list`].
    pub(crate) list_params: HashMap<String, Vec<ListFact>>,
    /// Methods, by plain name, called somewhere on a receiver whose
    /// class is not known: their parameters stay dynamic, so a call
    /// from out of view passes what it has. The others are typed by
    /// the calls in view, as module functions are.
    pub(crate) dynamic_methods: HashSet<String>,
    /// Classes an instance of which the program holds as a dynamic
    /// value, as the last reading's lowering found: the dynamic dispatch
    /// reaches their dunders with any operands, so those keep dynamic
    /// parameters. Every other class's dunders are typed by their calls.
    pub(crate) held: HashSet<usize>,
    /// Fields a constructor binds to an unkinded list literal, by class
    /// and name, and the kind the program's writes into them decided
    /// last round (`Unknown` while undecided); see [`decide_list`].
    pub(crate) list_fields: HashSet<(usize, String)>,
    pub(crate) field_lists: HashMap<(usize, String), Ty>,
    /// Field names some body changes the list of through a receiver of
    /// no known class; see [`dynamic_field_stores`]. Only grows.
    pub(crate) dynamic_fields: std::collections::BTreeSet<String>,
    /// The type each concrete class's instances hold in a field, by
    /// class and name: the join of the stores whose receiver may be an
    /// instance of exactly that class. Where the classes sharing a slot
    /// disagree and every kind is held by address, a read takes the
    /// type of the classes its receiver may be; see [`Module::field`].
    pub(crate) field_by_class: FieldsByClass,
    /// What lowering each function found about its raising, by the
    /// name it lowers to; see [`RaiseFact`].
    pub(crate) raise_facts: std::cell::RefCell<std::collections::BTreeMap<String, RaiseFact>>,
    /// Functions of the program that never leave with an exception
    /// pending, so a call to one needs no check after it.
    pub(crate) non_raising: HashSet<String>,
    /// Items with a parameter typed as an instance, which are lowered a
    /// second time under [`trusted_name`] with those parameters taken
    /// to be instances; a call whose every such argument is known to be
    /// one goes there.
    pub(crate) trusted: HashSet<String>,
    /// Functions whose result is an instance and never None; see
    /// [`returning_instances`].
    pub(crate) returns_instance: HashSet<String>,
    /// Exception classes the lowering raises by name, each getting a
    /// cold `py$raise$Class(message)` that builds the instance and
    /// leaves it pending; see `classes::raisers`.
    pub(crate) raisers: std::cell::RefCell<std::collections::BTreeSet<String>>,
    /// Classes an instance of a base is cast down to without a check of
    /// its class: a pointer typed as one of these may be viewing an
    /// instance of the base, so none is declared exact.
    pub(crate) downcasts: std::cell::RefCell<std::collections::BTreeSet<usize>>,
}

/// The name of the function raising exception class `class` with a
/// message.
pub(crate) fn raiser_name(class: &str) -> String {
    format!("py$raise${class}")
}

/// The name of the variant of `name` whose instance-typed parameters
/// are trusted not to be None.
pub(crate) fn trusted_name(name: &str) -> String {
    format!("{name}$trusted")
}

/// Whether `sig` has a parameter typed as an instance, `self` aside.
pub(crate) fn has_instance_params(sig: &Sig, is_method: bool) -> bool {
    sig.params
        .iter()
        .skip(usize::from(is_method))
        .any(|(_, t)| matches!(t, Ty::Class(_)))
}

/// The items whose result is an instance on every path: each `return`
/// hands back a constructor call, `self`, or the result of another such
/// item, and the body cannot fall off its end. Decided together, as the
/// greatest set consistent with itself.
pub(crate) fn returning_instances(module: &Module, items: &[Item<'_>]) -> HashSet<String> {
    fn returns_of<'a>(body: &'a [py::Stmt], out: &mut Vec<Option<&'a py::Expr>>) {
        use ruff_python_ast::visitor::{Visitor, walk_stmt};
        struct Returns<'a, 'b> {
            out: &'b mut Vec<Option<&'a py::Expr>>,
        }
        impl<'a> Visitor<'a> for Returns<'a, '_> {
            fn visit_stmt(&mut self, stmt: &'a py::Stmt) {
                match stmt {
                    py::Stmt::Return(r) => self.out.push(r.value.as_deref()),
                    // A nested function's returns are its own.
                    py::Stmt::FunctionDef(_) | py::Stmt::ClassDef(_) => {}
                    other => walk_stmt(self, other),
                }
            }
        }
        for s in body {
            Returns { out }.visit_stmt(s);
        }
    }
    let mut quiet: HashSet<String> = items
        .iter()
        .filter(|item| {
            matches!(
                module.funcs.get(&item.name).map(|s| s.ret),
                Some(Ty::Class(_))
            ) && terminates(&item.def.body)
        })
        .map(|item| item.name.clone())
        .collect();
    loop {
        let demoted: Vec<String> = items
            .iter()
            .filter(|item| quiet.contains(&item.name))
            .filter(|item| {
                let mut returns = Vec::new();
                returns_of(&item.def.body, &mut returns);
                let self_name = item
                    .class
                    .and_then(|_| item.def.parameters.iter_non_variadic_params().next())
                    .map(|p| p.parameter.name.to_string());
                returns.is_empty()
                    || returns.iter().any(|r| match r {
                        None => true,
                        Some(py::Expr::Call(c)) => match &*c.func {
                            py::Expr::Name(n) => {
                                let n = n.id.as_str();
                                !(module.class_index.contains_key(n) || quiet.contains(n))
                            }
                            _ => true,
                        },
                        Some(py::Expr::Name(n)) => self_name.as_deref() != Some(n.id.as_str()),
                        Some(_) => true,
                    })
            })
            .map(|item| item.name.clone())
            .collect();
        if demoted.is_empty() {
            return quiet;
        }
        for n in demoted {
            quiet.remove(&n);
        }
    }
}

/// How a function of the program can come to raise: on its own (a
/// `raise`, a check after a library call or a dynamic operation), or
/// through one of the program's functions it calls. A function raises
/// if it raises on its own or any callee does; one not in the table is
/// taken to raise.
#[derive(Debug, Clone, Default)]
pub(crate) struct RaiseFact {
    pub(crate) own: bool,
    pub(crate) callees: std::collections::BTreeSet<String>,
}

/// The functions that never raise: the greatest fixed point over the
/// facts, starting from every listed function and demoting each that
/// raises on its own or calls a function not (or no longer) in the set.
pub(crate) fn non_raising(
    facts: &std::collections::BTreeMap<String, RaiseFact>,
) -> HashSet<String> {
    let mut quiet: HashSet<String> = facts
        .iter()
        .filter(|(_, f)| !f.own)
        .map(|(n, _)| n.clone())
        .collect();
    loop {
        let demoted: Vec<String> = quiet
            .iter()
            .filter(|n| facts[*n].callees.iter().any(|c| !quiet.contains(c)))
            .cloned()
            .collect();
        if demoted.is_empty() {
            return quiet;
        }
        for n in demoted {
            quiet.remove(&n);
        }
    }
}

/// A lambda or nested `def`: a function value whose function is known
/// wherever the value's type is.
#[derive(Debug, Clone)]
pub(crate) struct ClosureInfo {
    /// The function it lowers to. The record's code is the adapter of
    /// the same name that unboxes for a call through a value; a direct
    /// call names [`Self::typed_name`].
    pub(crate) name: String,
    /// Its parameters as inferred, and what it returns.
    pub(crate) sig: Sig,
    /// Which parameters carry no annotation and so are typed by the
    /// calls.
    pub(crate) inferred: Vec<bool>,
    /// Whether the return type is inferred from the body rather than
    /// annotated.
    pub(crate) ret_inferred: bool,
    /// Whether the body may read a variable of an enclosing function.
    /// Then the typed entry takes the record, to reach the cells; a
    /// closure over nothing takes its parameters alone. Decided from the
    /// names in view, so it may say yes where the lowering finds no
    /// cell, never no where it finds one.
    pub(crate) captures: bool,
    /// Whether a value of this closure reaches anywhere but a call, a
    /// local, or a return. Then a call through it may come from code
    /// the inference cannot see, and its parameters stay dynamic.
    pub(crate) escapes: bool,
}

impl ClosureInfo {
    /// The direct entry: typed parameters after the record.
    pub(crate) fn typed_name(&self) -> String {
        format!("{}$typed", self.name)
    }

    /// Back to what the source declares, for another round of inference.
    fn reset(&mut self) {
        for (flag, (_, ty)) in self.inferred.iter().zip(self.sig.params.iter_mut()) {
            if *flag {
                *ty = Ty::Unknown;
            }
        }
        if self.ret_inferred {
            self.sig.ret = Ty::Unknown;
        }
        self.escapes = false;
    }
}

/// `x = recv.method`: a method bound to a local, over a receiver that
/// is a local of the same function. The record `x` holds serves every
/// use of it; a call through `x` is a call of the method on `recv`,
/// which is the object the binding saw because neither name is bound
/// again in the function and the binding sits in no loop.
#[derive(Debug, Clone)]
pub(crate) struct BoundInfo {
    /// The receiver, as written at the binding.
    pub(crate) receiver: py::ExprName,
    pub(crate) method: String,
}

/// The fewest and most arguments the lowering takes for a method of a
/// str, dict or set, which is what a bound one is called with; `None`
/// for any other method.
pub(crate) fn builtin_method_counts(receiver: Ty, attr: &str) -> Option<(usize, usize)> {
    match receiver {
        Ty::Str => Some(match attr {
            "upper" | "lower" | "capitalize" | "title" | "swapcase" | "casefold" | "isalpha"
            | "isalnum" | "isdigit" | "isdecimal" | "isnumeric" | "isspace" | "isupper"
            | "islower" | "istitle" | "isascii" | "isidentifier" | "isprintable" => (0, 0),
            "strip" | "lstrip" | "rstrip" | "splitlines" | "expandtabs" | "encode" => (0, 1),
            "split" | "rsplit" => (0, 2),
            "startswith" | "endswith" | "find" | "rfind" | "index" | "rindex" | "count" => (1, 3),
            "replace" => (2, 3),
            "center" | "ljust" | "rjust" => (1, 2),
            "join" | "zfill" | "partition" | "rpartition" | "removeprefix" | "removesuffix" => {
                (1, 1)
            }
            _ => return None,
        }),
        Ty::Dict(_) => Some(match attr {
            "keys" | "values" | "items" | "copy" | "clear" => (0, 0),
            "get" | "pop" | "setdefault" => (1, 2),
            "update" => (1, 1),
            _ => return None,
        }),
        Ty::Set(_)
            if !(crate::lower::tables::frozen(receiver)
                && matches!(
                    attr,
                    "add" | "remove" | "discard" | "pop" | "clear" | "update"
                )) =>
        {
            Some(match attr {
                "pop" | "clear" | "copy" => (0, 0),
                "add"
                | "remove"
                | "discard"
                | "update"
                | "union"
                | "intersection"
                | "difference"
                | "symmetric_difference"
                | "issubset"
                | "issuperset"
                | "isdisjoint" => (1, 1),
                _ => return None,
            })
        }
        _ => None,
    }
}

/// The parameters of the str methods that accept keywords, in order,
/// each with its default as source; an empty default is a parameter
/// that must be given.
fn str_keyword_params(attr: &str) -> Option<&'static [(&'static str, &'static str)]> {
    Some(match attr {
        "split" | "rsplit" => &[("sep", "None"), ("maxsplit", "-1")],
        "splitlines" => &[("keepends", "False")],
        "expandtabs" => &[("tabsize", "8")],
        "encode" => &[("encoding", "'utf-8'"), ("errors", "'strict'")],
        "replace" => &[("old", ""), ("new", ""), ("count", "-1")],
        "translate" => &[("table", ""), ("delete", "b''")],
        "to_bytes" => &[("length", "1"), ("byteorder", "'big'"), ("signed", "False")],
        _ => return None,
    })
}

/// The arguments of `str.attr(args, keywords)` as positional ones: each
/// keyword placed at its parameter, the skipped parameters given their
/// defaults. `None` where a keyword is not a parameter, is out of
/// order (the order the arguments are evaluated in would change),
/// repeats a positional argument, or the method takes no keywords.
pub(crate) fn str_keywords_positional(
    attr: &str,
    args: &[py::Expr],
    keywords: &[py::Keyword],
) -> Option<Vec<py::Expr>> {
    let params = str_keyword_params(attr)?;
    // `old` and `new` of `replace` are positional only.
    let positional_only = match attr {
        "replace" => 2,
        "translate" => 1,
        _ => 0,
    };
    keywords_positional(params, positional_only, false, args, keywords)
}

/// The arguments of a call to a function with these `params` as
/// positional ones, as [`str_keywords_positional`] has them for a str
/// method. The first `positional_only` parameters take no keyword; with
/// `full`, the parameters after the last one given are filled in too.
pub(crate) fn keywords_positional(
    params: &[(&str, &str)],
    positional_only: usize,
    full: bool,
    args: &[py::Expr],
    keywords: &[py::Keyword],
) -> Option<Vec<py::Expr>> {
    if args.len() > params.len() {
        return None;
    }
    let mut slots: Vec<Option<py::Expr>> = vec![None; params.len()];
    for (slot, a) in slots.iter_mut().zip(args) {
        *slot = Some(a.clone());
    }
    let mut after = args.len();
    for k in keywords {
        let name = k.arg.as_ref()?.as_str();
        let i = params.iter().position(|(n, _)| *n == name)?;
        if i < after || i < positional_only {
            return None;
        }
        slots[i] = Some(k.value.clone());
        after = i + 1;
    }
    let last = if full {
        params.len() - 1
    } else {
        slots.iter().rposition(Option::is_some)?
    };
    let mut out = Vec::with_capacity(last + 1);
    for (slot, (_, default)) in slots[..=last].iter().zip(params) {
        match slot {
            Some(e) => out.push(e.clone()),
            None if default.is_empty() => return None,
            None => out.push(
                *ruff_python_parser::parse_expression(default)
                    .ok()?
                    .into_syntax()
                    .body,
            ),
        }
    }
    Some(out)
}

/// Whether a value of builtin type `ty` has attribute `attr`: a method
/// that can be bound, a data attribute, or one of the protocol names
/// programs probe for.
pub(crate) fn builtin_presence(module: &Module, ty: Ty, attr: &str) -> bool {
    if bound_method_arity(module, ty, attr).is_some() {
        return true;
    }
    let sized = matches!(
        ty,
        Ty::Str | Ty::Bytes | Ty::List(_) | Ty::Dict(_) | Ty::Set(_) | Ty::Tuple(_)
    );
    match attr {
        "__next__" => matches!(ty, Ty::Gen(_)),
        "__iter__" => sized || matches!(ty, Ty::Gen(_)),
        "__len__" | "__contains__" => sized,
        "__getitem__" => sized && !matches!(ty, Ty::Set(_)),
        "real" | "imag" => matches!(ty, Ty::Int | Ty::Bool | Ty::Float),
        "numerator" | "denominator" => matches!(ty, Ty::Int | Ty::Bool),
        "typecode" | "itemsize" => matches!(ty, Ty::List(Elem::Array(_))),
        "read" | "write" | "close" | "flush" | "closed" | "name" | "tell" | "seek" | "truncate"
        | "readable" | "writable" | "seekable" | "isatty" => matches!(ty, Ty::File(_)),
        _ => false,
    }
}

/// A type whose values have the attributes `builtin_presence` says.
pub(crate) fn is_builtin_value(ty: Ty) -> bool {
    matches!(
        ty,
        Ty::Int
            | Ty::Bool
            | Ty::Float
            | Ty::Str
            | Ty::Bytes
            | Ty::List(_)
            | Ty::Dict(_)
            | Ty::Set(_)
            | Ty::Tuple(_)
            | Ty::File(_)
            | Ty::Gen(_)
    )
}

/// The name and the attribute of a test `hasattr(x, "name")`.
fn presence_tested(test: &py::Expr) -> Option<(&py::Expr, &str)> {
    let py::Expr::Call(c) = test else { return None };
    match (&*c.func, &*c.arguments.args) {
        (py::Expr::Name(f), [of @ py::Expr::Name(_), py::Expr::StringLiteral(attr)])
            if f.id.as_str() == "hasattr" && c.arguments.keywords.is_empty() =>
        {
            Some((of, attr.value.to_str()))
        }
        _ => None,
    }
}

/// The arity of a method a list or an instance value can be bound to,
/// which is what the lowering makes a record for; `None` is any other
/// attribute.
pub(crate) fn bound_method_arity(module: &Module, receiver: Ty, attr: &str) -> Option<i64> {
    if builtin_method_counts(receiver, attr).is_some() {
        return Some(zyntax_builtins::functions::VARIADIC_ARITY);
    }
    match receiver {
        Ty::List(_) => match attr {
            "append" | "remove" | "index" | "count" | "extend" => Some(1),
            "insert" => Some(2),
            "sort" | "reverse" | "copy" | "clear" => Some(0),
            "pop" => Some(zyntax_builtins::functions::VARIADIC_ARITY),
            _ => None,
        },
        // Its arguments are bound when it is called.
        Ty::Class(k) if module.packs_arguments(k as usize, attr) => None,
        Ty::Class(k) => module
            .method_sig_fixed(k as usize, attr)
            .map(|(sig, _)| (sig.params.len() - 1) as i64),
        _ => None,
    }
}

/// Register every `x = recv.method` of `body` whose call sites can be
/// lowered direct: `x` and `recv` are each bound once in the function
/// (`recv` may be a parameter bound nowhere), neither is declared
/// `global` or `nonlocal`, and the binding is under no loop. Nested
/// bodies are walked for what they bind, not for bindings of their own.
pub(crate) fn collect_bound_methods(
    module: &mut Module,
    file: u32,
    body: &[py::Stmt],
    params: &[String],
) {
    use ruff_python_ast::visitor::{Visitor, walk_expr, walk_stmt};
    #[derive(Default)]
    struct Stores(HashMap<String, usize>);
    impl Stores {
        fn note(&mut self, name: &str, times: usize) {
            *self.0.entry(name.to_string()).or_insert(0) += times;
        }
    }
    impl<'a> Visitor<'a> for Stores {
        fn visit_stmt(&mut self, stmt: &'a py::Stmt) {
            match stmt {
                py::Stmt::FunctionDef(f) => self.note(f.name.as_str(), 1),
                py::Stmt::ClassDef(c) => self.note(c.name.as_str(), 1),
                py::Stmt::Import(i) => {
                    for a in &i.names {
                        let bound = a.asname.as_ref().unwrap_or(&a.name);
                        self.note(bound.split('.').next().unwrap_or_default(), 1);
                    }
                }
                py::Stmt::ImportFrom(i) => {
                    for a in &i.names {
                        self.note(a.asname.as_ref().unwrap_or(&a.name).as_str(), 1);
                    }
                }
                py::Stmt::Global(g) => {
                    for n in &g.names {
                        self.note(n.as_str(), 2);
                    }
                }
                py::Stmt::Nonlocal(g) => {
                    for n in &g.names {
                        self.note(n.as_str(), 2);
                    }
                }
                py::Stmt::Try(t) => {
                    for h in &t.handlers {
                        let py::ExceptHandler::ExceptHandler(h) = h;
                        if let Some(n) = &h.name {
                            self.note(n.as_str(), 1);
                        }
                    }
                }
                _ => {}
            }
            walk_stmt(self, stmt);
        }
        fn visit_expr(&mut self, expr: &'a py::Expr) {
            if let py::Expr::Name(n) = expr
                && !matches!(n.ctx, py::ExprContext::Load)
            {
                self.note(n.id.as_str(), 1);
            }
            walk_expr(self, expr);
        }
    }
    let mut stores = Stores::default();
    for s in body {
        stores.visit_stmt(s);
    }
    let bound_once = |name: &str| {
        let times = stores.0.get(name).copied().unwrap_or(0);
        if params.iter().any(|p| p == name) {
            times == 0
        } else {
            times == 1
        }
    };
    // The bindings themselves: statements of the body under any
    // branch, never under a loop or in a nested body.
    fn bindings<'a>(stmts: &'a [py::Stmt], out: &mut Vec<&'a py::StmtAssign>) {
        for s in stmts {
            match s {
                py::Stmt::Assign(a) => out.push(a),
                py::Stmt::If(i) => {
                    bindings(&i.body, out);
                    for c in &i.elif_else_clauses {
                        bindings(&c.body, out);
                    }
                }
                py::Stmt::Try(t) => {
                    bindings(&t.body, out);
                    for h in &t.handlers {
                        let py::ExceptHandler::ExceptHandler(h) = h;
                        bindings(&h.body, out);
                    }
                    bindings(&t.orelse, out);
                    bindings(&t.finalbody, out);
                }
                _ => {}
            }
        }
    }
    let mut found = Vec::new();
    bindings(body, &mut found);
    for a in found {
        let [py::Expr::Name(x)] = a.targets.as_slice() else {
            continue;
        };
        let py::Expr::Attribute(attr) = &*a.value else {
            continue;
        };
        let py::Expr::Name(recv) = &*attr.value else {
            continue;
        };
        if x.id == recv.id || !bound_once(x.id.as_str()) || !bound_once(recv.id.as_str()) {
            continue;
        }
        let index = module.bounds.len();
        module.bounds.push(BoundInfo {
            receiver: recv.clone(),
            method: attr.attr.to_string(),
        });
        module
            .bound_index
            .insert((file, attr.range.start().to_u32()), index as u16);
    }
}

/// Run `f` with `file` as the file the statements being typed are in.
pub(crate) fn in_file<T>(file: u32, f: impl FnOnce() -> T) -> T {
    crate::lower::set_current_file(file);
    let out = f();
    crate::lower::set_current_file(0);
    out
}

/// Every lambda and nested `def` under `body`, at any depth, as closures
/// of the file `file`. Generators keep their own lowering and are not
/// closures here. `owner` names the function the body belongs to; a
/// closure inside a closure is named after the outer one in turn.
/// `visible` is every variable of the body's function: its parameters
/// and what it binds.
pub(crate) fn collect_closures(
    module: &mut Module,
    owner: &str,
    file: u32,
    body: &[py::Stmt],
    classes: &HashMap<String, usize>,
    visible: HashSet<String>,
) {
    use ruff_python_ast::visitor::{Visitor, walk_expr, walk_stmt};
    struct Finder<'m, 'c> {
        module: &'m mut Module,
        classes: &'c HashMap<String, usize>,
        owner: Vec<String>,
        /// The variables of the enclosing functions, innermost last.
        visible: Vec<HashSet<String>>,
        file: u32,
        /// The targets of the comprehensions around, in the closure being
        /// entered.
        targets: Vec<HashSet<String>>,
    }
    impl Finder<'_, '_> {
        /// Enter a body that is no closure inference knows.
        fn within(&mut self, own: HashSet<String>, walk: impl FnOnce(&mut Self)) {
            let mut inner = self.visible.last().expect("an enclosing scope").clone();
            inner.extend(own);
            self.visible.push(inner);
            walk(self);
            self.visible.pop();
        }

        /// Register the closure and enter it.
        fn enter(
            &mut self,
            start: u32,
            kind: &str,
            sig: Sig,
            inferred: Vec<bool>,
            ret_inferred: bool,
            scope: &crate::scope::Scope,
        ) {
            let index = self.module.closures.borrow().len();
            let name = format!(
                "{}${kind}${index}",
                self.owner.last().cloned().unwrap_or_default()
            );
            let outer = self.visible.last().expect("an enclosing scope");
            let captures = !scope.free.is_disjoint(outer);
            let mut inner = outer.clone();
            inner.extend(scope.bound.iter().cloned());
            inner.extend(sig.params.iter().map(|(n, _)| n.clone()));
            self.module.closures.borrow_mut().push(ClosureInfo {
                name: name.clone(),
                sig,
                inferred,
                ret_inferred,
                captures,
                escapes: false,
            });
            self.module
                .closure_index
                .insert((self.file, start), index as u16);
            self.owner.push(name);
            self.visible.push(inner);
        }

        fn leave(&mut self) {
            self.owner.pop();
            self.visible.pop();
        }
    }
    impl<'a> Visitor<'a> for Finder<'_, '_> {
        fn visit_stmt(&mut self, stmt: &'a py::Stmt) {
            match stmt {
                // A nested def that yields is a generator: its result is
                // the generator, whatever its body returns. One with
                // variadics is not compiled at all. A default is
                // evaluated where the def is, which a call from
                // elsewhere cannot see.
                py::Stmt::FunctionDef(f)
                    if f.parameters.vararg.is_none()
                        && f.parameters.kwarg.is_none()
                        && f.decorator_list.is_empty()
                        && f.parameters
                            .iter_non_variadic_params()
                            .all(|p| p.default.is_none()) =>
                {
                    let mut sig = declared_sig_in(self.classes, f, None);
                    let inferred: Vec<bool> = f
                        .parameters
                        .iter_non_variadic_params()
                        .map(|p| p.parameter.annotation.is_none())
                        .collect();
                    for (flag, (_, ty)) in inferred.iter().zip(sig.params.iter_mut()) {
                        if *flag {
                            *ty = Ty::Unknown;
                        }
                    }
                    let generator = is_generator(&f.body);
                    if f.returns.is_none() && !generator {
                        sig.ret = Ty::Unknown;
                    }
                    self.enter(
                        f.range.start().to_u32(),
                        f.name.as_str(),
                        sig,
                        inferred,
                        f.returns.is_none() && !generator,
                        &crate::scope::Scope::of_function(f),
                    );
                    walk_stmt(self, stmt);
                    self.leave();
                }
                py::Stmt::ClassDef(_) => {}
                py::Stmt::FunctionDef(f) => {
                    let mut own = crate::scope::Scope::of_function(f).bound;
                    own.extend(f.parameters.iter().map(|p| p.name().to_string()));
                    self.within(own, |this| walk_stmt(this, stmt));
                }
                _ => walk_stmt(self, stmt),
            }
        }
        fn visit_expr(&mut self, expr: &'a py::Expr) {
            if let py::Expr::ListComp(py::ExprListComp { generators, .. })
            | py::Expr::SetComp(py::ExprSetComp { generators, .. })
            | py::Expr::DictComp(py::ExprDictComp { generators, .. })
            | py::Expr::Generator(py::ExprGenerator { generators, .. }) = expr
            {
                let mut names = Vec::new();
                for g in generators {
                    collect_names(&g.target, &mut names);
                }
                let names: HashSet<String> = names.into_iter().map(str::to_string).collect();
                self.targets.push(names.clone());
                self.within(names, |this| walk_expr(this, expr));
                self.targets.pop();
                return;
            }
            if let py::Expr::Lambda(l) = expr {
                let scope = crate::scope::Scope::of_lambda(l);
                let params: Vec<(String, Ty)> = l
                    .parameters
                    .as_ref()
                    .map(|ps| {
                        ps.iter_non_variadic_params()
                            .map(|p| (p.parameter.name.to_string(), Ty::Unknown))
                            .collect()
                    })
                    .unwrap_or_default();
                let variadic = l
                    .parameters
                    .as_ref()
                    .is_some_and(|ps| ps.vararg.is_some() || ps.kwarg.is_some());
                let with_default = l
                    .parameters
                    .as_ref()
                    .is_some_and(|ps| ps.iter_non_variadic_params().any(|p| p.default.is_some()));
                // What a comprehension binds is typed only where the
                // comprehension is, so a lambda reading it is not.
                let reads_target = self.targets.iter().any(|t| !t.is_disjoint(&scope.free));
                if variadic || with_default || reads_target {
                    let mut own = scope.bound.clone();
                    own.extend(params.into_iter().map(|(n, _)| n));
                    self.within(own, |this| walk_expr(this, expr));
                    return;
                }
                {
                    let n = params.len();
                    let sig = Sig {
                        none_params: Vec::new(),
                        params,
                        ret: Ty::Unknown,
                        defaults: vec![None; n],
                    };
                    self.enter(
                        l.range.start().to_u32(),
                        "lambda",
                        sig,
                        vec![true; n],
                        true,
                        &scope,
                    );
                    let around = std::mem::take(&mut self.targets);
                    walk_expr(self, expr);
                    self.targets = around;
                    self.leave();
                    return;
                }
            }
            walk_expr(self, expr);
        }
    }
    let mut finder = Finder {
        module,
        classes,
        owner: vec![owner.to_string()],
        visible: vec![visible],
        file,
        targets: Vec::new(),
    };
    for s in body {
        finder.visit_stmt(s);
    }
}

/// The closures directly inside `body`: not those inside a nested
/// function, which are that function's. `files` gives the file of each
/// top-level statement where the body spans several; empty otherwise.
fn closures_directly_in(
    module: &Module,
    body: &[py::Stmt],
    files: &[u32],
) -> Vec<(u16, ClosureDef)> {
    use ruff_python_ast::visitor::Visitor;
    let mut d = Direct {
        module,
        found: Vec::new(),
    };
    for (i, s) in body.iter().enumerate() {
        match files.get(i) {
            Some(&file) => in_file(file, || d.visit_stmt(s)),
            None => d.visit_stmt(s),
        }
    }
    d.found
}

/// [`closures_directly_in`] for a lambda's body.
fn closures_directly_in_expr(module: &Module, body: &py::Expr) -> Vec<(u16, ClosureDef)> {
    use ruff_python_ast::visitor::Visitor;
    let mut d = Direct {
        module,
        found: Vec::new(),
    };
    d.visit_expr(body);
    d.found
}

struct Direct<'m> {
    module: &'m Module,
    found: Vec<(u16, ClosureDef)>,
}

impl<'a> ruff_python_ast::visitor::Visitor<'a> for Direct<'_> {
    fn visit_stmt(&mut self, stmt: &'a py::Stmt) {
        use ruff_python_ast::visitor::walk_stmt;
        match stmt {
            py::Stmt::FunctionDef(f) => {
                if let Some(k) = self
                    .module
                    .closure_at(crate::lower::current_file(), f.range.start().to_u32())
                {
                    self.found.push((k, ClosureDef::Def(f.clone())));
                }
            }
            py::Stmt::ClassDef(_) => {}
            _ => walk_stmt(self, stmt),
        }
    }
    fn visit_expr(&mut self, expr: &'a py::Expr) {
        use ruff_python_ast::visitor::walk_expr;
        match expr {
            py::Expr::Lambda(l) => {
                if let Some(k) = self
                    .module
                    .closure_at(crate::lower::current_file(), l.range.start().to_u32())
                {
                    self.found.push((k, ClosureDef::Lambda(l.clone())));
                }
            }
            py::Expr::ListComp(_)
            | py::Expr::SetComp(_)
            | py::Expr::DictComp(_)
            | py::Expr::Generator(_) => {}
            _ => walk_expr(self, expr),
        }
    }
}

/// Type the closures directly inside `body` against `vars`, its
/// variables; see [`infer_closure`]. Returns whether any signature
/// changed.
fn infer_closures_in(
    module: &Module,
    body: &[py::Stmt],
    files: &[u32],
    vars: &HashMap<String, Ty>,
) -> bool {
    let mut changed = false;
    for (k, def) in closures_directly_in(module, body, files) {
        changed |= infer_closure(module, k, &def, vars);
    }
    changed
}

/// Type closure `k`'s body with `vars` as the scope holding it: what it
/// returns, what it assigns to its own parameters, and the closures
/// inside it in turn. Only the names the body reads from outside are
/// seeded, so a name it binds itself is its own. Returns whether its
/// signature changed.
fn infer_closure(module: &Module, k: u16, def: &ClosureDef, vars: &HashMap<String, Ty>) -> bool {
    deps::read(Dep::Closure(k));
    let sig = module.closures.borrow()[k as usize].sig.clone();
    let seeds_for = |scope: &crate::scope::Scope| -> HashMap<String, Ty> {
        vars.iter()
            .filter(|(n, _)| scope.free.contains(*n))
            .map(|(n, t)| (n.clone(), *t))
            .collect()
    };
    let mut changed = false;
    let (ret, param_writes) = match def {
        ClosureDef::Lambda(l) => {
            let seeds = seeds_for(&crate::scope::Scope::of_lambda(l));
            let params: HashMap<String, Ty> = sig.params.iter().cloned().collect();
            let ret = Typer {
                module,
                vars: &params,
                outer: &seeds,
                nonnone: None,
                inferring: false,
                none_params: None,
            }
            .expr(&l.body);
            // A function typed to return a generator runs as one.
            let ret = match ret {
                Ty::Gen(_) => Ty::Object,
                ret => ret,
            };
            let mut inner = seeds;
            inner.extend(params);
            for (j, nested) in closures_directly_in_expr(module, &l.body) {
                changed |= infer_closure(module, j, &nested, &inner);
            }
            (ret, HashMap::default())
        }
        ClosureDef::Def(f) => {
            let seeds = seeds_for(&crate::scope::Scope::of_function(f));
            let locals = infer_locals_with(module, &sig, &f.body, &seeds, &[], false, false);
            let ret = if locals.returns { locals.ret } else { Ty::None };
            let mut inner = seeds;
            inner.extend(locals.vars);
            changed |= infer_closures_in(module, &f.body, &[], &inner);
            (ret, locals.param_writes)
        }
    };
    let mut closures = module.closures.borrow_mut();
    let c = &mut closures[k as usize];
    let mut own = false;
    if c.ret_inferred && c.sig.ret != ret {
        c.sig.ret = ret;
        own = true;
    }
    for (i, (name, ty)) in c.sig.params.iter_mut().enumerate() {
        if let (true, Some(written)) = (c.inferred[i], param_writes.get(name)) {
            let joined = ty.join(*written);
            if joined != *ty {
                *ty = joined;
                own = true;
            }
        }
    }
    if own {
        deps::wrote(Dep::Closure(k));
    }
    changed || own
}

/// A closure's definition, for inferring its body.
#[derive(Debug, Clone)]
pub(crate) enum ClosureDef {
    Lambda(py::ExprLambda),
    Def(py::StmtFunctionDef),
}

impl Module {
    /// Whether the program may have set `attr` on a function: what it
    /// writes through a dynamic value, or by a name known when it runs.
    pub(crate) fn sets_on_functions(&self, attr: &str) -> bool {
        self.named_attrs.get()
            || self.raw_named.get()
            || !self.hosts.is_empty()
            || self.attr_writes.borrow().contains(attr)
            || self.raw_writes.borrow().contains(attr)
    }

    pub(crate) fn host_module(&self, name: &str) -> Option<u16> {
        self.hosts
            .iter()
            .position(|m| m.name == name)
            .map(|i| i as u16)
    }

    pub(crate) fn host_member(&self, module: u16, name: &str) -> Ty {
        let host = &self.hosts[module as usize];
        if let Some(class) = host.classes.iter().position(|c| c.name == name) {
            return Ty::HostClass(module, class as u16);
        }
        if let Some(function) = host.functions.iter().position(|f| f.name == name) {
            return Ty::HostFunction(module, function as u16);
        }
        Ty::Object
    }

    pub(crate) fn host_type(&self, ty: &crate::HostType) -> Ty {
        match ty {
            crate::HostType::Void => Ty::None,
            crate::HostType::Bool => Ty::Bool,
            crate::HostType::Int => Ty::Int,
            crate::HostType::Float => Ty::Float,
            crate::HostType::Str => Ty::Str,
            crate::HostType::Bytes => Ty::Bytes,
            crate::HostType::Object(name) => self
                .hosts
                .iter()
                .enumerate()
                .find_map(|(m, module)| {
                    module
                        .classes
                        .iter()
                        .position(|class| class.type_name == *name)
                        .map(|class| Ty::HostObject(m as u16, class as u16))
                })
                .unwrap_or(Ty::Object),
            crate::HostType::Function { params, ret }
                if params.iter().all(|ty| *ty == crate::HostType::Float)
                    && **ret == crate::HostType::Float
                    && params.len() <= 8 =>
            {
                Ty::HostFloatCallable(params.len() as u8)
            }
            crate::HostType::Function { .. } => Ty::Object,
            crate::HostType::Dynamic => Ty::Object,
        }
    }

    pub(crate) fn host_class(&self, module: u16, class: u16) -> &crate::HostClass {
        &self.hosts[module as usize].classes[class as usize]
    }

    pub(crate) fn host_method(
        &self,
        module: u16,
        class: u16,
        name: &str,
        is_static: bool,
    ) -> Option<&crate::HostMethod> {
        self.host_class(module, class)
            .methods
            .iter()
            .find(|method| method.name == name && method.is_static == is_static)
    }

    /// The closure a lambda or nested def is, from the function holding
    /// it and the start of its range.
    pub(crate) fn closure_at(&self, file: u32, start: u32) -> Option<u16> {
        self.closure_index.get(&(file, start)).copied()
    }

    /// The bound method an attribute read is, from the function holding
    /// it and the start of its range.
    pub(crate) fn bound_at(&self, file: u32, start: u32) -> Option<u16> {
        self.bound_index.get(&(file, start)).copied()
    }

    /// What calling closure `k` returns.
    pub(crate) fn closure_ret(&self, k: u16) -> Ty {
        deps::read(Dep::Closure(k));
        self.closures
            .borrow()
            .get(k as usize)
            .map(|c| c.sig.ret)
            .unwrap_or(Ty::Object)
    }

    /// The source file a module's statements are in; the main file when
    /// `module` is `None`.
    pub(crate) fn file_of(&self, module: Option<&str>) -> u32 {
        module.and_then(|m| self.files.get(m).copied()).unwrap_or(0)
    }

    /// What a module-qualified name stands for, when `alias` names an
    /// imported module and nothing shadows it.
    pub(crate) fn module_member(&self, alias: &str, name: &str) -> Option<crate::stdlib::Member> {
        let module = self.imports.get(alias)?;
        crate::stdlib::member(module, name)
    }

    /// What a name brought in by `from m import x` stands for.
    pub(crate) fn imported_name(&self, name: &str) -> Option<crate::stdlib::Member> {
        let (module, member) = self.from_names.get(name)?;
        crate::stdlib::member(module, member)
    }
}

/// Whether `value`, a name or a chain of attributes on one, starts at
/// the name of an imported module: only such a chain names a member.
pub(crate) fn rooted_at_import(imports: &HashMap<String, String>, mut value: &py::Expr) -> bool {
    while let py::Expr::Attribute(sub) = value {
        value = &sub.value;
    }
    matches!(value, py::Expr::Name(m) if imports.contains_key(m.id.as_str()))
}

/// The type of what a module member evaluates to, or of what calling it
/// returns.
pub(crate) fn member_ty(member: crate::stdlib::Member) -> Ty {
    match member {
        crate::stdlib::Member::Func { ret, .. } => ret,
        crate::stdlib::Member::Float(_) => Ty::Float,
        crate::stdlib::Member::Int(_) => Ty::Int,
        crate::stdlib::Member::Str(_) => Ty::Str,
        crate::stdlib::Member::Value { ty, .. } => ty,
        // The type as a value; a call of it is typed by its typecode.
        crate::stdlib::Member::ArrayType => Ty::Object,
        // As a value a function; a call is typed by its arguments.
        crate::stdlib::Member::Binary(_) => Ty::Object,
    }
}

/// What a call of `array.array` with these arguments builds: the array
/// of the typecode named, when the typecode is a literal. Anything
/// else has no static element type and the lowering refuses it.
pub(crate) fn array_call_ty(args: &[py::Expr]) -> Ty {
    match array_call_code(args) {
        Some(code) => Ty::List(Elem::Array(code)),
        None => Ty::Object,
    }
}

/// The typecode an `array.array` call spells as its first argument.
pub(crate) fn array_call_code(args: &[py::Expr]) -> Option<Code> {
    match args.first() {
        Some(py::Expr::StringLiteral(s)) => crate::stdlib::array_code(s.value.to_str()).ok(),
        _ => None,
    }
}

/// A few classes, by index.
pub(crate) type ClassList = smallvec::SmallVec<[usize; 8]>;

/// The types classes hold the fields of one name as, by class in order.
#[derive(Debug, Default, Clone)]
pub(crate) struct FieldsByClass(HashMap<String, Vec<(usize, Ty)>>);

/// The entries of one field name.
#[derive(Clone, Copy)]
pub(crate) struct FieldHolders<'a>(&'a [(usize, Ty)]);

impl FieldHolders<'_> {
    fn get(self, class: usize) -> Option<Ty> {
        let at = self.0.binary_search_by_key(&class, |(c, _)| *c).ok()?;
        Some(self.0[at].1)
    }
}

impl FieldsByClass {
    fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    fn of(&self, name: &str) -> FieldHolders<'_> {
        FieldHolders(self.0.get(name).map_or(&[], Vec::as_slice))
    }

    fn insert(&mut self, class: usize, name: &str, ty: Ty) {
        if !self.0.contains_key(name) {
            self.0.insert(name.to_string(), Vec::new());
        }
        let held = self.0.get_mut(name).expect("just made");
        match held.binary_search_by_key(&class, |(c, _)| *c) {
            Ok(at) => held[at].1 = ty,
            Err(at) => held.insert(at, (class, ty)),
        }
    }

    fn iter_mut(&mut self) -> impl Iterator<Item = (&str, &mut Ty)> {
        self.0
            .iter_mut()
            .flat_map(|(name, held)| held.iter_mut().map(move |(_, ty)| (name.as_str(), ty)))
    }
}

/// A class: its place in the hierarchy, its layout and its methods.
#[derive(Debug, Clone, Default)]
pub(crate) struct ClassInfo {
    pub(crate) name: Name,
    pub(crate) base: Option<usize>,
    /// How many classes the class and everything deriving from it are:
    /// they hold the indices from this one's for that many, since
    /// classes are numbered in preorder of the hierarchy.
    pub(crate) descendants: usize,
    /// Every field in layout order: the class tag first, then the
    /// base's fields, then this class's own.
    pub(crate) fields: Vec<(Name, Ty)>,
    /// The methods this class itself defines.
    pub(crate) methods: Vec<Name>,
    pub(crate) type_id: Option<zyntax_typed_ast::TypeId>,
    /// The module the class was declared in; `None` for the main file.
    pub(crate) module: Option<Name>,
}

/// The name of the function a method lowers to.
pub(crate) fn method_fn(class: &str, method: &str) -> String {
    format!("{class}${method}")
}

impl Module {
    /// The index of a field on class `k`, inherited or own, and its type
    /// as read through a receiver that may be any class deriving from
    /// `k`: `Object` where those classes hold kinds that disagree (see
    /// [`Self::field_mixed`]).
    pub(crate) fn field(&self, k: usize, name: &str) -> Option<(usize, Ty)> {
        self.field_via(self.class_range(k), name)
    }

    /// The field as held by instances of exactly class `k`.
    pub(crate) fn field_exact(&self, k: usize, name: &str) -> Option<(usize, Ty)> {
        self.field_via(k..k + 1, name)
    }

    /// What class `k` is called where a program sees it: its own name,
    /// with its module's where another class has the same.
    pub(crate) fn class_label(&self, k: usize) -> String {
        let own = |name: &str| crate::nested_classes::own_name(name).to_string();
        let name = &self.classes[k].name;
        let short = own(name);
        let shared = self
            .classes
            .iter()
            .filter(|c| own(&c.name) == short)
            .count()
            > 1;
        if shared {
            name.replace('$', ".")
        } else {
            short
        }
    }

    /// The classes an instance typed `Class(k)` may be.
    pub(crate) fn class_range(&self, k: usize) -> std::ops::Range<usize> {
        k..k + self.classes[k].descendants.max(1)
    }

    /// The field `name` read through a receiver that may be any class of
    /// `set`, the first of which lays the slot out.
    pub(crate) fn field_via(
        &self,
        set: impl IntoIterator<Item = usize> + Clone,
        name: &str,
    ) -> Option<(usize, Ty)> {
        let k = set.clone().into_iter().next()?;
        deps::read(Dep::Field(k, deps::name_key(name)));
        let i = self.classes[k].fields.iter().position(|(f, _)| f == name)?;
        let slot = self.classes[k].fields[i].1;
        Some((
            i,
            match self.per_class(set, name, slot) {
                Some(Some(ty)) => ty,
                Some(None) => Ty::Object,
                None => slot,
            },
        ))
    }

    /// Whether classes of `set` hold kinds of field `name` that
    /// disagree, so a read or write through such a receiver goes by the
    /// instance's class at run time.
    pub(crate) fn field_mixed(
        &self,
        set: impl IntoIterator<Item = usize> + Clone,
        name: &str,
    ) -> bool {
        let Some(k) = set.clone().into_iter().next() else {
            return false;
        };
        deps::read(Dep::Field(k, deps::name_key(name)));
        let Some((_, slot)) = self.classes[k].fields.iter().find(|(f, _)| f == name) else {
            return false;
        };
        matches!(self.per_class(set, name, *slot), Some(None))
    }

    /// The per-class type of field `name` over `set`: None where the
    /// slot's own type applies (a slot not held by address, or a class
    /// whose kind is not), `Some(None)` where the classes disagree.
    fn per_class(
        &self,
        set: impl IntoIterator<Item = usize> + Clone,
        name: &str,
        slot: Ty,
    ) -> Option<Option<Ty>> {
        // An empty table answers as one without this name's entries.
        deps::read(Dep::FieldByClass(deps::name_key(name)));
        if self.field_by_class.is_empty() {
            return None;
        }
        let first = set.clone().into_iter().next()?;
        let held = self.field_by_class.of(name);
        let of = |c: usize| held.get(c);
        // A class whose store is still undecided leaves the read so.
        if set.clone().into_iter().any(|c| of(c) == Some(Ty::Unknown)) {
            return Some(Some(Ty::Unknown));
        }
        if !by_address(slot) || !self.split(first, name) {
            return None;
        }
        let mut found: Option<Ty> = None;
        let mut missing = false;
        let mut mixed = false;
        for c in set {
            let Some(ty) = of(c) else {
                missing = true;
                continue;
            };
            match found {
                None => found = Some(ty),
                Some(t) if t == ty => {}
                Some(_) => mixed = true,
            }
        }
        match found {
            None => None,
            // A class with no store of its own holds the slot's type.
            Some(ty) if missing => (ty == slot).then_some(Some(ty)).or(Some(None)),
            Some(_) if mixed => Some(None),
            Some(ty) => Some(Some(ty)),
        }
    }

    /// Whether field `name` of class `k` is typed per class: every class
    /// sharing its slot holds an address in it.
    fn split(&self, k: usize, name: &str) -> bool {
        let key = deps::name_key(name);
        deps::read(Dep::FieldByClass(key));
        let mut root = k;
        while let Some(base) = self.classes[root].base {
            deps::read(Dep::Field(base, key));
            if self.classes[base].fields.iter().any(|(f, _)| f == name) {
                root = base;
            } else {
                break;
            }
        }
        let held = self.field_by_class.of(name);
        self.class_range(root)
            .all(|c| held.get(c).is_none_or(by_address))
    }

    /// The concrete classes a method's own receiver may be: those in
    /// the owner's hierarchy that reach this definition of `method`,
    /// or all of them where the definition is also called by name
    /// (`super().m(...)`, `Owner.m(obj, ...)`).
    pub(crate) fn self_set(&self, owner: usize, method: &str) -> ClassList {
        let explicit = EXPLICIT_METHODS.with(|e| e.borrow().contains(method));
        self.class_range(owner)
            .filter(|&c| explicit || self.method_owner(c, method) == Some(owner))
            .collect()
    }

    /// The classes a receiver typed `Class(k)` may be: a method's own
    /// receiver, where the body being read is that method's, its
    /// [`Self::self_set`]; anything else every class deriving from `k`.
    pub(crate) fn receiver_set(&self, receiver: &py::Expr, k: usize) -> ClassList {
        if let py::Expr::Name(n) = receiver {
            let exact = EXACT_SELF.with(|e| match &*e.borrow() {
                Some((param, owner, method)) if *owner == k && param == n.id.as_str() => {
                    Some(self.self_set(*owner, method))
                }
                _ => None,
            });
            if let Some(set) = exact {
                return set;
            }
        }
        self.class_range(k).collect()
    }

    /// The class attribute `name` as class `k` sees it, when `k` has no
    /// field of that name.
    pub(crate) fn class_attr(
        &self,
        k: usize,
        name: &str,
    ) -> Option<&crate::class_attrs::ClassAttr> {
        if self.field(k, name).is_some() {
            return None;
        }
        self.shared_attr(k, name)
    }

    /// The class attribute `name` read through class `k` itself, which no
    /// field of an instance hides.
    pub(crate) fn shared_attr(
        &self,
        k: usize,
        name: &str,
    ) -> Option<&crate::class_attrs::ClassAttr> {
        self.class_attrs.lookup(|c| self.classes[c].base, k, name)
    }

    /// The fields that start as the class attribute of their name, with
    /// its type.
    fn fields_of_attrs(&self) -> Vec<(usize, String, Ty)> {
        if self.class_attrs.is_empty() {
            return Vec::new();
        }
        let mut found = Vec::new();
        for (k, class) in self.classes.iter().enumerate() {
            for (name, _) in &class.fields {
                if let Some(attr) = self.shared_attr(k, name) {
                    found.push((k, name.to_string(), self.class_attr_ty(attr)));
                }
            }
        }
        found
    }

    /// The classes of `set` under `k` that find `name` elsewhere than the
    /// class they derive from does: in an attribute of their own, or in a
    /// field of the instance. Derived classes come before their bases, so
    /// the first an instance is of is the one that answers for it.
    pub(crate) fn attr_overrides(&self, set: &[usize], k: usize, name: &str) -> Vec<u16> {
        if set == [k] {
            return Vec::new();
        }
        let found = |c: usize| {
            let own = self.field(c, name).is_none();
            own.then(|| self.class_attr(c, name).map(|a| a.global.as_str()))
        };
        set.iter()
            .rev()
            .copied()
            .filter(|&c| {
                c != k
                    && self.classes[c]
                        .base
                        .is_some_and(|base| found(c) != found(base))
            })
            .map(|c| c as u16)
            .collect()
    }

    /// The type a class attribute has here: its constant's, else its
    /// module variable's.
    pub(crate) fn class_attr_ty(&self, attr: &crate::class_attrs::ClassAttr) -> Ty {
        match &attr.constant {
            Some(c) => c.ty(),
            None => self
                .globals
                .get(&attr.global)
                .copied()
                .unwrap_or(Ty::Unknown),
        }
    }

    /// Whether some class answers an arithmetic or a bitwise operator.
    pub(crate) fn overloads_arithmetic(&self) -> bool {
        const OPERATORS: [&str; 6] = ["add", "sub", "mul", "and", "or", "xor"];
        self.classes.iter().any(|c| {
            c.methods.iter().any(|m| {
                m.strip_prefix("__")
                    .and_then(|m| m.strip_suffix("__"))
                    .is_some_and(|m| {
                        OPERATORS.contains(&m)
                            || m.strip_prefix('r').is_some_and(|m| OPERATORS.contains(&m))
                    })
            })
        })
    }

    /// Whether instances of class `k` hash by a method, `Some(true)`, or
    /// not at all, `Some(false)`; `None` for those that hash by identity.
    /// The nearest class with a say decides: `__hash__` as a method or as
    /// None, or an `__eq__` that leaves it out.
    pub(crate) fn hashes(&self, k: usize) -> Option<bool> {
        let mut at = Some(k);
        while let Some(c) = at {
            let defines = |name: &str| self.classes[c].methods.iter().any(|m| m == name);
            if defines("__hash__") {
                return Some(true);
            }
            if defines("__eq__") || self.class_attrs.is_none(c, "__hash__") {
                return Some(false);
            }
            at = self.classes[c].base;
        }
        None
    }

    /// The class `e` names, as a call of the name would construct: a
    /// class's name is the class wherever it is written.
    pub(crate) fn class_of_expr(&self, e: &py::Expr) -> Option<usize> {
        crate::class_attrs::class_named(&self.class_index, e)
    }

    /// The class in `k`'s chain that defines `method`, nearest first.
    pub(crate) fn method_owner(&self, k: usize, method: &str) -> Option<usize> {
        let mut at = Some(k);
        while let Some(c) = at {
            if self.classes[c].methods.iter().any(|m| m == method) {
                return Some(c);
            }
            at = self.classes[c].base;
        }
        None
    }

    /// The signature and function name of `method` as `k` sees it.
    pub(crate) fn method_sig(&self, k: usize, method: &str) -> Option<(&Sig, &str)> {
        let (sig, name) = self.method_sig_fixed(k, method)?;
        let key = deps::name_key(name);
        deps::read(Dep::Ret(key));
        deps::read(Dep::Params(key));
        deps::read_specs(key);
        Some((sig, name))
    }

    /// Whether an instance typed as class `k` may have a method called
    /// `method`: its own, or one a derived class adds.
    pub(crate) fn reaches(&self, k: usize, method: &str) -> bool {
        self.method_owner(k, method).is_some() || !self.overriders(k, method).is_empty()
    }

    /// Whether any class has a method called `method`.
    pub(crate) fn any_has(&self, method: &str) -> bool {
        self.classes
            .iter()
            .any(|c| c.methods.iter().any(|m| m == method))
    }

    /// Whether a class the program wrote defines `method`.
    pub(crate) fn own_has(&self, method: &str) -> bool {
        self.classes
            .iter()
            .filter(|c| {
                c.module
                    .as_deref()
                    .is_none_or(|m| m != crate::PRELUDE && crate::modules::bundled(m).is_none())
            })
            .any(|c| c.methods.iter().any(|m| m == method))
    }

    /// [`Self::method_sig`] for a caller that reads only what inference
    /// does not change: the name, and the parameters' names, number,
    /// defaults and declared receiver.
    pub(crate) fn method_sig_fixed(&self, k: usize, method: &str) -> Option<(&Sig, &str)> {
        let owner = self.method_owner(k, method)?;
        // Spelled as [`method_fn`] does, in a buffer kept for the lookup.
        METHOD_NAME.with(|name| {
            let mut name = name.borrow_mut();
            name.clear();
            name.push_str(&self.classes[owner].name);
            name.push('$');
            name.push_str(method);
            self.funcs
                .get_key_value(name.as_str())
                .map(|(name, sig)| (sig, name.as_str()))
        })
    }

    /// Whether some class has a method called `method`.
    pub(crate) fn defines_method(&self, method: &str) -> bool {
        self.classes
            .iter()
            .any(|c| c.methods.iter().any(|m| m == method))
    }

    /// Whether class `k` has a method that takes the arguments of its
    /// `method` as one list.
    pub(crate) fn packs_arguments(&self, k: usize, method: &str) -> bool {
        self.packs
            && self
                .method_sig_fixed(k, &crate::callables::packed_method(method))
                .is_some()
    }

    /// What a call of `method` on an instance of `k` returns: the join
    /// over the method `k` sees and every override an instance of a
    /// subclass of `k` would reach, since the call goes to whichever the
    /// instance's class holds.
    pub(crate) fn dispatched_ret(&self, k: usize, method: &str) -> Option<Ty> {
        match self.method_sig_fixed(k, method) {
            Some((sig, name)) => {
                deps::read(Dep::Ret(deps::name_key(name)));
                deps::read_specs(deps::name_key(name));
                let mut ret = sig.ret;
                for sub in self.overriders(k, method) {
                    if let Some((sub_sig, sub_name)) = self.method_sig_fixed(sub, method) {
                        deps::read(Dep::Ret(deps::name_key(sub_name)));
                        deps::read_specs(deps::name_key(sub_name));
                        ret = self.join_classes(ret, sub_sig.ret);
                    }
                }
                Some(ret)
            }
            // A method only subclasses define: what they return.
            None => self.abstract_sig(k, method).map(|sig| sig.ret),
        }
    }

    /// The result of a typed dispatcher, joining the instances each
    /// override selects for the same argument types.
    pub(crate) fn dispatched_instance_ret(&self, k: usize, method: &str, tys: &[Ty]) -> Option<Ty> {
        let (sig, name) = self.method_sig(k, method)?;
        if self.instance(name, sig, tys).is_none() {
            return self.dispatched_ret(k, method);
        }
        let mut ret = self.instance_ret(name, sig, tys);
        for sub in self.overriders(k, method) {
            if let Some((sig, name)) = self.method_sig(sub, method)
                && sig.params.len() == tys.len()
            {
                ret = self.join_classes(ret, self.instance_ret(name, sig, tys));
            }
        }
        Some(ret)
    }

    /// The signature of a call of `method` on an instance of `k`, where
    /// `k` itself does not define it and some subclasses do: each
    /// parameter the join of theirs, the result the join of their
    /// results. None when no subclass defines it or their arities
    /// differ.
    pub(crate) fn abstract_sig(&self, k: usize, method: &str) -> Option<Sig> {
        if self.method_sig_fixed(k, method).is_some() {
            return None;
        }
        let subs = self.overriders(k, method);
        let mut sigs = subs
            .iter()
            .filter_map(|&sub| self.method_sig(sub, method).map(|(sig, _)| sig));
        let first = sigs.next()?;
        let mut params: Vec<(String, Ty)> = first.params.clone();
        let mut ret = first.ret;
        for sig in sigs {
            if sig.params.len() != params.len() {
                return None;
            }
            for ((_, mine), (_, theirs)) in params.iter_mut().zip(&sig.params) {
                *mine = self.join_classes(*mine, *theirs);
            }
            ret = self.join_classes(ret, sig.ret);
        }
        if let Some((_, this)) = params.first_mut() {
            *this = Ty::Class(k as u16);
        }
        Some(Sig {
            none_params: Vec::new(),
            params,
            ret,
            defaults: vec![None; first.params.len()],
        })
    }

    /// [`Ty::join`] knowing the hierarchy: two instance types join to
    /// the nearest class both derive from, when there is one.
    /// What a field named `field` holds when written a value of `ty`: a
    /// list of lists is a list of dynamic values where some body changes
    /// that field's list through a receiver of no known class, since such
    /// a store may put anything in.
    pub(crate) fn denest(&self, field: &str, ty: Ty) -> Ty {
        // An empty set answers as one without this name.
        deps::read(Dep::DynamicField(deps::name_key(field)));
        if self.dynamic_fields.is_empty() {
            return ty;
        }
        let lists = || {
            self.dynamic_fields.contains(field)
                || self.dynamic_fields.contains(&lists_only_key(field))
        };
        match ty {
            Ty::List(Elem::List(_)) if lists() => Ty::List(Elem::Object),
            Ty::MaybeList(Elem::List(_)) if lists() => Ty::MaybeList(Elem::Object),
            Ty::List(Elem::Dict(_) | Elem::Set(_)) if self.dynamic_fields.contains(field) => {
                Ty::List(Elem::Object)
            }
            Ty::MaybeList(Elem::Dict(_) | Elem::Set(_)) if self.dynamic_fields.contains(field) => {
                Ty::MaybeList(Elem::Object)
            }
            Ty::Dict(_) if self.dynamic_fields.contains(field) => dynamic_dict(),
            Ty::Set(k) if self.dynamic_fields.contains(field) => dynamic_set(set_shape(k).1),
            other => other,
        }
    }

    /// Record that `field` is changed through a receiver of no known
    /// class, and take the list of lists out of every class's field of
    /// that name, and with `lists_only` false the dicts and sets too.
    /// Whether it was not known before.
    fn note_dynamic_field(&mut self, field: &str, lists_only: bool) -> bool {
        let key = if lists_only {
            lists_only_key(field)
        } else {
            field.to_string()
        };
        if !self.dynamic_fields.insert(key) {
            return false;
        }
        let denested = |ty: Ty| match ty {
            Ty::List(Elem::List(_)) => Ty::List(Elem::Object),
            Ty::MaybeList(Elem::List(_)) => Ty::MaybeList(Elem::Object),
            Ty::List(Elem::Dict(_) | Elem::Set(_)) if !lists_only => Ty::List(Elem::Object),
            Ty::MaybeList(Elem::Dict(_) | Elem::Set(_)) if !lists_only => {
                Ty::MaybeList(Elem::Object)
            }
            Ty::Dict(_) if !lists_only => dynamic_dict(),
            Ty::Set(k) if !lists_only => dynamic_set(set_shape(k).1),
            other => other,
        };
        let key = deps::name_key(field);
        for (c, class) in self.classes.iter_mut().enumerate() {
            for (name, ty) in &mut class.fields {
                if name == field {
                    *ty = denested(*ty);
                    deps::wrote(Dep::Field(c, key));
                    deps::wrote(Dep::Class(c));
                }
            }
        }
        for ((k, name), ty) in &mut self.field_lists {
            if name == field {
                *ty = denested(*ty);
                deps::wrote(Dep::FieldList(*k, key));
            }
        }
        for (name, ty) in self.field_by_class.iter_mut() {
            if name == field {
                *ty = denested(*ty);
            }
        }
        deps::wrote(Dep::DynamicField(key));
        deps::wrote(Dep::FieldByClass(key));
        true
    }

    pub(crate) fn join_classes(&self, a: Ty, b: Ty) -> Ty {
        if let (Ty::Class(x), Ty::Class(y)) = (a, b) {
            let mut at = Some(x as usize);
            while let Some(c) = at {
                if self.is_subclass(y as usize, c) {
                    return Ty::Class(c as u16);
                }
                at = self.classes[c].base;
            }
        }
        // A set keeps a class only where no other member is its base.
        if let (Some(x), Some(y)) = (classes_of(a), classes_of(b)) {
            let all: Vec<u16> = x.into_iter().chain(y).collect();
            let kept = all
                .iter()
                .copied()
                .filter(|&c| {
                    !all.iter()
                        .any(|&d| d != c && self.is_subclass(c as usize, d as usize))
                })
                .collect();
            return class_set(kept);
        }
        a.join(b)
    }

    /// Whether `k` is `base` or derives from it.
    pub(crate) fn is_subclass(&self, k: usize, base: usize) -> bool {
        k >= base && k < base + self.classes[base].descendants
    }

    /// The classes deriving from `owner` that define `method` themselves.
    pub(crate) fn overriders(&self, owner: usize, method: &str) -> Vec<usize> {
        (owner + 1..owner + self.classes[owner].descendants)
            .filter(|&c| self.classes[c].methods.iter().any(|m| m == method))
            .collect()
    }

    /// Whether the unannotated parameters of `item` are typed by its
    /// calls: a closed item, unless it is a method a call on an unknown
    /// receiver reaches, or a dunder of a class held as a dynamic value,
    /// which the library reaches with boxes.
    pub(crate) fn infers_params(&self, item: &Item<'_>) -> bool {
        let name = item.def.name.as_str();
        let dynamic = match item.class {
            None => false,
            Some(owner) if boxed_entry(name) => {
                self.class_range(owner).any(|c| self.held.contains(&c))
            }
            Some(_) => self.dynamic_methods.contains(name),
        };
        self.closed.contains(&item.name) && !dynamic
    }

    /// The instance key of a call of item `name` passing `tys`, one
    /// per parameter: each widened to what a parameter is typed as;
    /// a fixed parameter (the receiver, an annotated one) as the item
    /// declares it, see [`Self::fixed_params`]; and a type the item's
    /// own parameter already holds as it is (a dynamic value, or an
    /// instance of a class deriving from the parameter's) as that
    /// parameter, so an instance only ever narrows a dynamic parameter
    /// or a shape.
    pub(crate) fn spec_key(&self, name: &str, sig: &Sig, tys: &[Ty]) -> Vec<Ty> {
        let fixed = self.fixed_params.get(name);
        tys.iter()
            .zip(&sig.params)
            .enumerate()
            .map(|(i, (t, (_, own)))| {
                let t = spec_ty(*t);
                let held = match (t, *own) {
                    (Ty::Object, _) => true,
                    (Ty::Class(s), Ty::Class(b)) => self.is_subclass(s as usize, b as usize),
                    _ => false,
                };
                if held || fixed.is_some_and(|f| f.get(i) == Some(&true)) {
                    *own
                } else {
                    t
                }
            })
            .collect()
    }

    /// The instance of item `name` a call passing `tys` goes to, when
    /// one was made for these types.
    pub(crate) fn instance(&self, name: &str, sig: &Sig, tys: &[Ty]) -> Option<&SpecInfo> {
        if self.specs.is_empty() || tys.len() != sig.params.len() {
            return None;
        }
        let key = self.spec_key(name, sig, tys);
        self.spec_index
            .get(&(name.to_string(), key))
            .map(|&i| &self.specs[i])
    }

    /// What a call through a value of a module function with `sig`
    /// passes to each parameter: `None` where the arguments do not fill
    /// the parameters, a call that raises TypeError through the value.
    pub(crate) fn func_value_call(
        &self,
        sig: &Sig,
        arguments: &py::Arguments,
        arg_ty: impl Fn(&py::Expr) -> Ty,
    ) -> Option<Vec<Ty>> {
        let (args, keywords) = (&arguments.args, &arguments.keywords);
        let filled = call_types(self, sig, 0, args, keywords, |_| Ty::Object)?;
        if filled.contains(&Ty::Unknown) {
            return None;
        }
        call_types(self, sig, 0, args, keywords, arg_ty)
    }

    /// What a call of item `name` passing `tys` returns: its instance's
    /// result where one was made for these types, the item's otherwise.
    pub(crate) fn instance_ret(&self, name: &str, sig: &Sig, tys: &[Ty]) -> Ty {
        match self.instance(name, sig, tys) {
            Some(spec) => spec.sig.ret,
            None => sig.ret,
        }
    }
}

/// An argument type as an instance is keyed on it: what a parameter
/// can be typed as. None is a dynamic value, as a parameter only
/// passed None is, and nothing undecided keys an instance.
pub(crate) fn spec_ty(t: Ty) -> Ty {
    match t {
        Ty::None | Ty::Unknown | Ty::Gen(_) => Ty::Object,
        other => other.settled(),
    }
}

/// What a call passes to each parameter of `sig` from `first` on, the
/// parameters before `first` undecided: positionals in order, keywords
/// by name, a default for each parameter left out. `None` when the call
/// cannot be matched to the parameters; a parameter left out with no
/// default stays undecided, since the call fails before the body runs.
pub(crate) fn call_types(
    module: &Module,
    sig: &Sig,
    first: usize,
    args: &[py::Expr],
    keywords: &[py::Keyword],
    arg_ty: impl Fn(&py::Expr) -> Ty,
) -> Option<Vec<Ty>> {
    let n = sig.params.len();
    let mut given: Vec<Option<Ty>> = vec![None; n];
    // A starred tuple of known shape is its elements, one by one.
    let spread = spread_starred(args, &arg_ty);
    let args: &[py::Expr] = match &spread {
        Some(expanded) => expanded,
        None => args,
    };
    if args.iter().any(|a| matches!(a, py::Expr::Starred(_)))
        || keywords.iter().any(|k| k.arg.is_none())
        || first + args.len() > n
    {
        return None;
    }
    for (i, a) in args.iter().enumerate() {
        given[first + i] = Some(arg_ty(a));
    }
    for k in keywords {
        let name = k.arg.as_ref().unwrap().as_str();
        match sig.params.iter().position(|(p, _)| p == name) {
            Some(i) if i >= first && given[i].is_none() => {
                given[i] = Some(arg_ty(&k.value));
            }
            _ => return None,
        }
    }
    let defaults = Typer {
        module,
        vars: &HashMap::default(),
        outer: &HashMap::default(),
        nonnone: None,
        inferring: false,
        none_params: None,
    };
    Some(
        given
            .into_iter()
            .enumerate()
            .map(
                |(i, g)| match (g, sig.defaults.get(i).and_then(|d| d.as_ref())) {
                    (Some(t), _) => t,
                    (None, Some(d)) if i >= first => defaults.expr(d),
                    (None, _) => Ty::Unknown,
                },
            )
            .collect(),
    )
}

/// One function's inferred locals.
#[derive(Default, Debug, Clone, PartialEq)]
pub(crate) struct Locals {
    pub(crate) vars: HashMap<String, Ty>,
    pub(crate) ret: Ty,
    /// Names this body declares `global`, and what it assigns to them.
    pub(crate) global_writes: HashMap<String, Ty>,
    /// Names this body declares `nonlocal`, and what it assigns to them.
    pub(crate) nonlocal_writes: HashMap<String, Ty>,
    /// Module variables this body does not bind but widens: a dict or
    /// set passed to a parameter that takes a wider one, or changed in
    /// place. The module's type for each takes this in.
    pub(crate) widened_globals: HashMap<String, Ty>,
    /// Locals assigned a list of ints or of floats that another name may
    /// hold too. They keep that kind: a list of run-time numbers would
    /// be a copy the other holder does not see.
    pub(crate) held_number_lists: std::collections::BTreeSet<String>,
    /// Attributes assigned on the first parameter (`self.x = ...`), and
    /// what is assigned to them.
    /// Fields written through `self`, in the order first written, which
    /// is the order they are laid out in.
    pub(crate) field_writes: indexmap::IndexMap<String, Ty>,
    /// Fields written through an instance of a known class other than
    /// `self`: the class, the field, what is written.
    pub(crate) other_field_writes: Vec<(usize, String, Ty)>,
    /// Locals bound once and then asserted to be an instance of a class
    /// on the next line: they have that class, and the binding checks.
    pub(crate) narrowed: HashMap<String, u16>,
    /// What the body assigns to its own parameters.
    pub(crate) param_writes: HashMap<String, Ty>,
    /// What the body's `yield`s give, joined, as a local holds it.
    pub(crate) yields: Ty,
    /// Whether the body has a `return`; without one it returns None.
    pub(crate) returns: bool,
    /// Whether the body has a `return []`: a fresh list that takes the
    /// kind the body's other returns decide, once they have.
    pub(crate) returns_empty: bool,
    /// Whether the body has a `return` of anything else.
    pub(crate) returns_other: bool,
    /// Fields whose list this body changes through a receiver of no
    /// known class (`o.cells[0] = v`, `o.cells.append(v)`), with whether
    /// the receiver is still untyped; see [`dynamic_field_stores`].
    pub(crate) dynamic_field_stores: Vec<FieldStore>,
}

/// A field changed through a receiver of no known class, as
/// [`dynamic_field_stores`] finds it.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct FieldStore {
    pub(crate) field: String,
    /// The receiver is still untyped.
    pub(crate) untyped: bool,
    /// The receiver is a method's own `self`, read from outside the
    /// class: the method's own inference types what it stores, so only
    /// the lists of lists an ancestor may hold of another kind are in
    /// question.
    pub(crate) own: bool,
}

/// The key under which [`Module::note_dynamic_field`] records a field
/// whose lists of lists alone are dynamic.
fn lists_only_key(field: &str) -> String {
    format!("{field}$lists")
}

/// Whether an annotation asks for a dynamic value: `Any`, `typing.Any`
/// or `object`.
pub(crate) fn is_dynamic_annotation(e: &py::Expr) -> bool {
    match e {
        py::Expr::Name(n) => matches!(n.id.as_str(), "Any" | "object"),
        py::Expr::Attribute(a) => a.attr.as_str() == "Any",
        _ => false,
    }
}

/// An annotation, with the module's class names known.
pub(crate) fn annotation_in(classes: &HashMap<String, usize>, e: &py::Expr) -> Ty {
    match e {
        py::Expr::Name(n) => match n.id.as_str() {
            "int" => crate::bigint::int(),
            "float" => Ty::Float,
            "bool" => Ty::Bool,
            "str" => Ty::Str,
            "None" => Ty::None,
            "list" | "List" | "Sequence" | "Iterable" => Ty::List(Elem::Object),
            "dict" | "Dict" | "Mapping" => dynamic_dict(),
            "set" | "Set" => dynamic_set(false),
            "frozenset" | "FrozenSet" => dynamic_set(true),
            "tuple" | "Tuple" => Ty::Object,
            other => classes
                .get(other)
                .map(|k| Ty::Class(*k as u16))
                .unwrap_or(Ty::Object),
        },
        py::Expr::NoneLiteral(_) => Ty::None,
        // `list[int]` and friends: the outer name decides.
        // `tuple[int, str]` is that shape.
        py::Expr::Subscript(sub) => match annotation_in(classes, &sub.value) {
            Ty::List(_) => match annotation_in(classes, &sub.slice) {
                Ty::Int => Ty::List(Elem::Int),
                Ty::Float => Ty::List(Elem::Float),
                Ty::Str => Ty::List(Elem::Str),
                Ty::Class(k) => Ty::List(Elem::Class(k)),
                _ => Ty::List(Elem::Object),
            },
            Ty::Object if matches!(&*sub.value, py::Expr::Name(n) if matches!(n.id.as_str(), "tuple" | "Tuple")) => {
                match &*sub.slice {
                    py::Expr::Tuple(t)
                        if !t
                            .elts
                            .iter()
                            .any(|e| matches!(e, py::Expr::EllipsisLiteral(_))) =>
                    {
                        tuple_of(t.elts.iter().map(|e| annotation_in(classes, e)).collect())
                    }
                    _ => Ty::Object,
                }
            }
            other => other,
        },
        _ => Ty::Object,
    }
}

/// The type of `x: T = v`. A typed value keeps its type: the annotation
/// converts nothing, `x: float = 3` binds the int. A dynamic value takes
/// the annotation, read back with a check as an annotated parameter is,
/// so that the annotation is what makes `v: float = bag.payload` a
/// float.
pub(crate) fn annotated_value(
    classes: &HashMap<String, usize>,
    annotation: &py::Expr,
    value: Ty,
) -> Ty {
    if value != Ty::Object {
        return value;
    }
    match annotation_in(classes, annotation) {
        Ty::Object | Ty::None | Ty::Unknown => value,
        declared => declared,
    }
}

/// The element kind an empty list literal takes from the annotation
/// on its binding, `xs: list[str] = []`, when the annotation names
/// one: the literal has no element to say otherwise.
pub(crate) fn annotated_empty_list(
    classes: &HashMap<String, usize>,
    annotation: &py::Expr,
    value: &py::Expr,
) -> Option<Elem> {
    match value {
        py::Expr::List(l) if l.elts.is_empty() => match annotation_in(classes, annotation) {
            Ty::List(e) if e != Elem::Object => Some(e),
            _ => None,
        },
        _ => None,
    }
}

/// A parameter annotated `ty` whose default is the literal `default`,
/// which the annotation need not admit: `x: int = None`.
fn with_default(ty: Ty, default: &py::Expr) -> Ty {
    let of = match default {
        py::Expr::NoneLiteral(_) => Ty::None,
        py::Expr::StringLiteral(_) => Ty::Str,
        py::Expr::NumberLiteral(n) => match &n.value {
            py::Number::Float(_) => Ty::Float,
            _ => return ty,
        },
        _ => return ty,
    };
    ty.join(of)
}

/// Signature from the annotations alone; an unannotated return is
/// `Unknown` until the body says.
pub(crate) fn declared_sig(f: &py::StmtFunctionDef) -> Sig {
    declared_sig_in(&HashMap::default(), f, None)
}

/// [`declared_sig`] with class names resolved, and `self` typed as the
/// class a method belongs to.
pub(crate) fn declared_sig_in(
    classes: &HashMap<String, usize>,
    f: &py::StmtFunctionDef,
    class: Option<usize>,
) -> Sig {
    let params = f
        .parameters
        .iter_non_variadic_params()
        .enumerate()
        .map(|(i, p)| {
            let ty = match (i, class, &p.parameter.annotation) {
                (0, Some(k), None) => Ty::Class(k as u16),
                (_, _, Some(a)) => {
                    let ty = annotation_in(classes, a);
                    match p.default.as_deref() {
                        Some(d) => with_default(ty, d),
                        None => ty,
                    }
                }
                _ => Ty::Object,
            };
            (p.parameter.name.to_string(), ty)
        })
        .collect();
    let defaults = f
        .parameters
        .iter_non_variadic_params()
        .map(|p| p.default.as_deref().cloned())
        .collect();
    let ret = if is_generator(&f.body) {
        Ty::Gen(0)
    } else {
        f.returns
            .as_deref()
            .map(|r| annotation_in(classes, r))
            .unwrap_or(Ty::Unknown)
    };
    Sig {
        none_params: Vec::new(),
        params,
        ret,
        defaults,
    }
}

/// How a function value is named and what it takes.
#[derive(Clone, Debug)]
pub(crate) struct Signature {
    pub(crate) name: String,
    /// The parameters, each with whether a call must give it; `None` for
    /// a function that takes the list of its arguments.
    pub(crate) params: Option<Vec<(String, bool)>>,
    pub(crate) doc: Option<String>,
}

/// Whether a body yields, making its function a generator. Nested
/// functions yield for themselves.
pub(crate) fn is_generator(body: &[py::Stmt]) -> bool {
    use ruff_python_ast::visitor::{Visitor, walk_expr, walk_stmt};
    #[derive(Default)]
    struct Finder(bool);
    impl<'a> Visitor<'a> for Finder {
        fn visit_stmt(&mut self, stmt: &'a py::Stmt) {
            if !matches!(stmt, py::Stmt::FunctionDef(_) | py::Stmt::ClassDef(_)) {
                walk_stmt(self, stmt);
            }
        }
        fn visit_expr(&mut self, expr: &'a py::Expr) {
            match expr {
                py::Expr::Yield(_) | py::Expr::YieldFrom(_) => self.0 = true,
                py::Expr::Lambda(_) | py::Expr::Generator(_) => {}
                _ => walk_expr(self, expr),
            }
        }
    }
    let mut finder = Finder::default();
    for s in body {
        finder.visit_stmt(s);
    }
    finder.0
}

/// A function the module defines: the name it lowers to, the class it
/// is a method of, and its definition.
pub(crate) struct Item<'a> {
    pub(crate) name: String,
    pub(crate) class: Option<usize>,
    pub(crate) def: &'a py::StmtFunctionDef,
    /// The program's module the definition is written in; `None` for
    /// the main file.
    pub(crate) module: Option<String>,
}

/// The parameters of module functions, by function and position, that
/// the body only calls or passes on to such a parameter of another: a
/// function value given to one is never seen by code out of view.
fn call_only_params(items: &[Item<'_>]) -> HashSet<(String, usize)> {
    use ruff_python_ast::visitor::{Visitor, walk_expr};
    struct Uses<'p> {
        params: &'p [String],
        /// Per parameter: used in a way that lets it out.
        loose: Vec<bool>,
        /// Per parameter: the callee parameters it is passed to.
        passed: Vec<Vec<(String, usize)>>,
    }
    impl<'a> Visitor<'a> for Uses<'_> {
        fn visit_expr(&mut self, expr: &'a py::Expr) {
            match expr {
                py::Expr::Call(c) => {
                    match &*c.func {
                        py::Expr::Name(_) => {}
                        other => self.visit_expr(other),
                    }
                    for (i, a) in c.arguments.args.iter().enumerate() {
                        if let (py::Expr::Name(callee), py::Expr::Name(arg)) = (&*c.func, a)
                            && let Some(p) = self.params.iter().position(|p| p == arg.id.as_str())
                        {
                            self.passed[p].push((callee.id.to_string(), i));
                            continue;
                        }
                        self.visit_expr(a);
                    }
                    for k in &c.arguments.keywords {
                        self.visit_expr(&k.value);
                    }
                }
                py::Expr::Name(n) => {
                    if let Some(p) = self.params.iter().position(|p| p == n.id.as_str()) {
                        self.loose[p] = true;
                    }
                }
                _ => walk_expr(self, expr),
            }
        }
    }
    let mut facts: HashMap<(String, usize), Vec<(String, usize)>> = HashMap::default();
    for item in items.iter().filter(|item| item.class.is_none()) {
        let params: Vec<String> = item
            .def
            .parameters
            .iter_non_variadic_params()
            .map(|p| p.parameter.name.to_string())
            .collect();
        // Only the body's own bindings: a parameter it assigns again or
        // a nested body reads is not followed.
        let scope = crate::scope::Scope::shared(&item.def.body);
        let mut uses = Uses {
            params: &params,
            loose: vec![false; params.len()],
            passed: vec![Vec::new(); params.len()],
        };
        for stmt in &item.def.body {
            uses.visit_stmt(stmt);
        }
        for (i, name) in params.iter().enumerate() {
            let rebound = scope.bound.contains(name)
                || scope.globals.contains(name)
                || scope.nonlocals.contains(name)
                || scope
                    .children
                    .iter()
                    .any(|(_, c)| c.free.contains(name) || c.bound.contains(name));
            if !uses.loose[i] && !rebound {
                facts.insert((item.name.clone(), i), std::mem::take(&mut uses.passed[i]));
            }
        }
    }
    // Whatever passes a parameter on to one that lets it out lets it
    // out too.
    loop {
        let out: Vec<(String, usize)> = facts
            .iter()
            .filter(|(_, onward)| onward.iter().any(|target| !facts.contains_key(target)))
            .map(|(key, _)| key.clone())
            .collect();
        if out.is_empty() {
            break;
        }
        for key in out {
            facts.remove(&key);
        }
    }
    facts.into_keys().collect()
}

/// The functions closed though passed as values whose receiving
/// parameter did not end up holding them as a known function: a call
/// through it is a dynamic one, out of view, so they open again.
fn passed_functions_out_of_view(module: &Module) -> Vec<String> {
    let mut open = Vec::new();
    PASSED_FUNCTIONS.with(|t| {
        for (name, callee, i) in t.borrow().iter() {
            if !module.closed.contains(name) || open.contains(name) {
                continue;
            }
            let Some(&k) = module.func_values.get(name) else {
                open.push(name.clone());
                continue;
            };
            let held = module
                .funcs
                .get(callee)
                .and_then(|sig| sig.params.get(*i))
                .and_then(|(_, ty)| funcs_of(*ty));
            if !held.is_some_and(|members| members.contains(&k)) {
                open.push(name.clone());
            }
        }
    });
    open
}

/// What [`infer_module`] decided.
#[derive(Default)]
pub(crate) struct Inferred {
    pub(crate) funcs: HashMap<String, Sig>,
    pub(crate) classes: Vec<ClassInfo>,
    pub(crate) closures: Vec<ClosureInfo>,
    /// The entry body's locals, against the signatures above, with
    /// what is undecided left so.
    pub(crate) entry: Locals,
    pub(crate) list_params: HashMap<String, Vec<ListFact>>,
    pub(crate) dynamic_methods: HashSet<String>,
    pub(crate) list_fields: HashSet<(usize, String)>,
    pub(crate) field_lists: HashMap<(usize, String), Ty>,
    pub(crate) dynamic_fields: std::collections::BTreeSet<String>,
    pub(crate) field_by_class: FieldsByClass,
    /// What the functions' bodies widen module variables to; see
    /// [`Locals::widened_globals`].
    pub(crate) widened_globals: Vec<(String, Ty)>,
    /// Whether this inference refused a parameter a list of run-time
    /// numbers it had taken, so another round must type its callers.
    pub(crate) refused_more: bool,
    /// Functions passed as values that a call out of view may reach,
    /// which are open from the next round; see
    /// [`passed_functions_out_of_view`].
    pub(crate) reopened: Vec<String>,
    /// Closed module functions nothing calls: no call is in view and
    /// none can be out of view, so they never run, and their settled
    /// parameters say nothing of what they write.
    pub(crate) uncalled: HashSet<String>,
}

/// The items every call of which is in view: module functions never
/// mentioned but as a callee, and constructors never reached but
/// through their class. An unannotated parameter of one is typed by
/// what is passed to it, everywhere it is passed; any other stays
/// dynamic, as Python has it.
pub(crate) fn closed_items(body: &[py::Stmt], items: &[Item<'_>]) -> HashSet<String> {
    use ruff_python_ast::visitor::{Visitor, walk_expr, walk_stmt};
    #[derive(Default)]
    struct Mentions {
        /// Names used as anything but a callee: values, assignment
        /// targets, deletions.
        names: HashSet<String>,
        /// `x.__init__` on anything but `super()`: a constructor
        /// reached without its class.
        init: bool,
        /// Attribute names read as values rather than called.
        valued_methods: HashSet<String>,
        /// Names passed as a positional argument to a call of a name:
        /// the name, the callee, the position.
        passed: Vec<(String, String, usize)>,
    }
    impl<'a> Visitor<'a> for Mentions {
        fn visit_stmt(&mut self, stmt: &'a py::Stmt) {
            if let py::Stmt::FunctionDef(f) = stmt {
                // A decorator receives the function as a value.
                if !f.decorator_list.is_empty() {
                    self.names.insert(f.name.to_string());
                }
            }
            walk_stmt(self, stmt);
        }
        fn visit_expr(&mut self, expr: &'a py::Expr) {
            match expr {
                py::Expr::Call(c) => {
                    match &*c.func {
                        py::Expr::Name(_) => {}
                        // A method called is not a method valued.
                        py::Expr::Attribute(a) if a.attr.as_str() != "__init__" => {
                            self.visit_expr(&a.value)
                        }
                        other => self.visit_expr(other),
                    }
                    for (i, a) in c.arguments.args.iter().enumerate() {
                        if let (py::Expr::Name(callee), py::Expr::Name(arg)) = (&*c.func, a) {
                            self.passed
                                .push((arg.id.to_string(), callee.id.to_string(), i));
                            continue;
                        }
                        self.visit_expr(a);
                    }
                    for k in &c.arguments.keywords {
                        self.visit_expr(&k.value);
                    }
                }
                py::Expr::Name(n) => {
                    self.names.insert(n.id.to_string());
                }
                // `x.__init__` on anything but `super()` or a class
                // named outright, whose call is in view.
                py::Expr::Attribute(a) if a.attr.as_str() == "__init__" => {
                    if !is_super_call(&a.value) && !matches!(&*a.value, py::Expr::Name(_)) {
                        self.init = true;
                    }
                    walk_expr(self, expr);
                }
                // An attribute read that is not a call: a method of
                // that name is a value here.
                py::Expr::Attribute(a) => {
                    self.valued_methods.insert(a.attr.to_string());
                    walk_expr(self, expr);
                }
                _ => walk_expr(self, expr),
            }
        }
    }
    let mut seen = Mentions::default();
    for s in body {
        seen.visit_stmt(s);
    }
    let mut counts: HashMap<&str, usize> = HashMap::default();
    for item in items {
        *counts.entry(item.name.as_str()).or_default() += 1;
    }
    // A name passed somewhere other than to a parameter that is only
    // called is a value out of view.
    let call_only = call_only_params(items);
    let functions: HashSet<&str> = items
        .iter()
        .filter(|item| item.class.is_none())
        .map(|item| item.name.as_str())
        .collect();
    let mut passed_functions = Vec::new();
    for (name, callee, i) in std::mem::take(&mut seen.passed) {
        if functions.contains(name.as_str()) && call_only.contains(&(callee.clone(), i)) {
            passed_functions.push((name, callee, i));
        } else {
            seen.names.insert(name);
        }
    }
    passed_functions.retain(|(name, _, _)| !seen.names.contains(name));
    PASSED_FUNCTIONS.with(|t| *t.borrow_mut() = passed_functions);
    items
        .iter()
        .filter(|item| counts[item.name.as_str()] == 1)
        .filter(|item| item.def.parameters.vararg.is_none() && item.def.parameters.kwarg.is_none())
        .filter(|item| match item.class {
            None => !seen.names.contains(&item.name),
            // The exception classes the library and the lowering raise
            // by name are constructed out of view.
            // An operator or item method is reached from the operators
            // and subscripts on its class, which are in view, and from
            // the library with boxed operands, for which its own
            // function keeps dynamic parameters; see [`boxed_entry`].
            // Any other method is closed unless it is read as a value
            // somewhere; a call on an unknown receiver is found during
            // inference and opens it again.
            Some(_) => {
                (item.def.name.as_str() == "__init__"
                    && !seen.init
                    && !crate::prelude::EXCEPTION_KINDS
                        .iter()
                        .any(|kind| item.name == method_fn(kind, "__init__")))
                    || boxed_entry(item.def.name.as_str())
                    || (!item.def.name.starts_with("__")
                        && !seen.valued_methods.contains(item.def.name.as_str()))
            }
        })
        .map(|item| item.name.clone())
        .collect()
}

/// What inferring one body gave, and the parts of the module it read:
/// while none of those parts changes, inferring the body again gives
/// the same, so a round keeps this instead.
struct Inference {
    /// The change clock when the inference began.
    at: u64,
    /// The keys of the parts it read.
    reads: Vec<u64>,
    locals: Locals,
    /// What it found done with list fields.
    field_rounds: HashMap<String, FieldRound>,
    /// The closures it found escaping.
    escaped: Vec<u16>,
    /// The rest of what it gave, for [`Self::check`].
    facts: Vec<ListFact>,
    passed: Vec<(Target, usize, Ty)>,
}

impl Inference {
    /// Whether nothing it read has changed since it was made.
    fn stands(&self) -> bool {
        deps::unchanged_since(&self.reads, self.at)
    }

    /// Give a round's tallies what this inference gave them. The rest of
    /// what it gave, the module took when it was made and still holds,
    /// since a round only widens what it finds.
    fn replay(
        &self,
        field_rounds: &mut HashMap<String, FieldRound>,
        untyped_stores: &mut Vec<(String, bool)>,
        escaped: &mut Vec<u16>,
    ) {
        field_rounds.clone_from(&self.field_rounds);
        untyped_stores.extend(
            self.locals
                .dynamic_field_stores
                .iter()
                .filter(|s| s.untyped)
                .map(|s| (s.field.clone(), s.own)),
        );
        escaped.extend_from_slice(&self.escaped);
    }

    /// That `again`, made where this one would have been kept, gives the
    /// same: otherwise this one read a part of the module it did not
    /// record.
    fn check(&self, again: &Inference, name: &str) {
        let differs: Vec<&str> = [
            ("locals", !same_locals(&self.locals, &again.locals)),
            ("list fields", self.field_rounds != again.field_rounds),
            ("escaping closures", self.escaped != again.escaped),
            ("list facts", self.facts != again.facts),
            ("argument types", self.passed != again.passed),
        ]
        .into_iter()
        .filter(|(_, differs)| *differs)
        .map(|(what, _)| what)
        .collect();
        assert!(
            differs.is_empty(),
            "inferring {name} again gave other {} though nothing it was recorded reading changed; it reads a part of the module it does not record (recorded {:?})",
            differs.join(", "),
            self.reads
        );
    }

    /// [`Self::check`] for the locals alone.
    fn check_locals(&self, again: &Locals, name: &str) {
        assert!(
            same_locals(&self.locals, again),
            "inferring {name} again gave other locals though nothing it was recorded reading changed; it reads a part of the module it does not record (recorded {:?})",
            self.reads
        );
    }
}

/// Whether two inferences' locals agree, the order fields are first
/// written in, which lays them out, included.
fn same_locals(a: &Locals, b: &Locals) -> bool {
    a == b && a.field_writes.keys().eq(b.field_writes.keys())
}

/// Whether every inference a round would keep is made again and checked
/// against the one kept (`ZYNTAX_CHECK_INFER_DEPS=1`): slow, safe to run
/// with.
fn check_kept_inferences() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("ZYNTAX_CHECK_INFER_DEPS").is_some())
}

/// Infer the module's signatures to a fixed point. Class layouts are
/// taken from `known` and refined from what methods assign to `self`;
/// the unannotated parameters of `known.closed` functions are the join
/// of what every call passes and what the body assigns to them.
/// Nothing undecided is settled before the end, so a value not yet
/// typed contributes nothing to a join rather than making it dynamic.
pub(crate) fn infer_module(
    known: &Module,
    items: &[Item<'_>],
    entry: &[py::Stmt],
    entry_files: &[u32],
) -> Inferred {
    let mut closures = known.closures.borrow().clone();
    for c in &mut closures {
        c.reset();
    }
    let mut module = Module {
        funcs: HashMap::default(),
        globals: known.globals.clone(),
        list_type: known.list_type,
        slice_class: known.slice_class,
        classes: known.classes.clone(),
        class_index: known.class_index.clone(),
        class_attrs: known.class_attrs.clone(),
        closed: known.closed.clone(),
        closures: std::cell::RefCell::new(closures),
        closure_index: known.closure_index.clone(),
        bounds: known.bounds.clone(),
        bound_index: known.bound_index.clone(),
        items_by_index: known.items_by_index.clone(),
        func_values: known.func_values.clone(),
        list_params: known.list_params.clone(),
        dynamic_methods: known.dynamic_methods.clone(),
        held: known.held.clone(),
        list_fields: known.list_fields.clone(),
        field_lists: known.field_lists.clone(),
        dynamic_fields: known.dynamic_fields.clone(),
        files: known.files.clone(),
        imports: known.imports.clone(),
        from_names: known.from_names.clone(),
        hosts: known.hosts.clone(),
        ..Default::default()
    };
    note_methods(&module, items, entry);
    // The fields a constructor binds to an unkinded literal.
    for item in items {
        let Some(k) = item.class else {
            continue;
        };
        let Some(first) = item.def.parameters.iter_non_variadic_params().next() else {
            continue;
        };
        let this = first.parameter.name.as_str();
        for stmt in &item.def.body {
            let py::Stmt::Assign(a) = stmt else {
                continue;
            };
            if unkinded_list(&a.value).is_none() {
                continue;
            }
            for t in &a.targets {
                if let py::Expr::Attribute(attr) = t
                    && is_name(&attr.value, this)
                {
                    module.list_fields.insert((k, attr.attr.to_string()));
                }
            }
        }
    }
    // Which parameters of each function are inferred, by position. A
    // method is, like a closed function, unless a call of a method of
    // its name on an unknown receiver was seen last time round, or the
    // library reaches it with boxes.
    let mut inferring: HashMap<String, Vec<bool>> = HashMap::default();
    // Methods whose last round left a field write undecided.
    let mut late: HashSet<String> = HashSet::default();
    for item in items {
        let mut sig = declared_sig_in(&module.class_index, item.def, item.class);
        // An inferred parameter starts undecided; a default counts as
        // a value it takes at each call that leaves it out.
        if known.infers_params(item) {
            let flags: Vec<bool> = item
                .def
                .parameters
                .iter_non_variadic_params()
                .enumerate()
                .map(|(i, p)| p.parameter.annotation.is_none() && !(i == 0 && item.class.is_some()))
                .collect();
            for (flag, (_, ty)) in flags.iter().zip(sig.params.iter_mut()) {
                if *flag {
                    *ty = Ty::Unknown;
                }
            }
            inferring.insert(item.name.clone(), flags);
        }
        module.funcs.insert(item.name.clone(), sig);
    }
    let entry_sig = Sig {
        none_params: Vec::new(),
        params: Vec::new(),
        ret: Ty::None,
        defaults: Vec::new(),
    };
    let mut entry_locals = Locals::default();
    let field_keys: Vec<String> = module
        .list_fields
        .iter()
        .map(|(k, f)| field_key(*k, f))
        .collect();
    let trace_rounds = std::env::var_os("ZYNTAX_TRACE_TYPES_ROUNDS").is_some();
    let mut inner_rounds = 0;
    let index_of: HashMap<&str, usize> = items
        .iter()
        .enumerate()
        .map(|(i, item)| (item.name.as_str(), i))
        .collect();
    // Each item's latest inference, and the module body's, kept while
    // nothing they read changes.
    let _tracking = deps::Tracking::start();
    let mut kept: Vec<Option<Box<Inference>>> = (0..items.len()).map(|_| None).collect();
    let mut entry_kept: Option<Box<Inference>> = None;
    let check_kept = check_kept_inferences();
    let (mut inferred_count, mut kept_count) = (0usize, 0usize);
    for _ in 0..32 {
        inner_rounds += 1;
        let mut changed = false;
        // Fields changed through receivers not yet typed this round: of
        // no known class, if they are still untyped once nothing else
        // changes.
        let mut untyped_stores: Vec<(String, bool)> = Vec::new();
        let mut escaped: Vec<u16> = Vec::new();
        let mut dynamic_methods = HashSet::default();
        // Field writes per item, so an item inferred again this round
        // replaces its earlier reading rather than adding to it.
        let mut item_field_rounds: Vec<HashMap<String, FieldRound>> =
            vec![HashMap::default(); items.len()];
        let mut entry_field_rounds: HashMap<String, FieldRound> = HashMap::default();
        // Every item once, the module body, then whichever items a call
        // typed a parameter of since they were inferred, until none is
        // left: a parameter type that reaches its callee mid-round saves
        // the round the callee would otherwise wait for.
        let mut queue: std::collections::VecDeque<usize> = (0..items.len()).collect();
        let mut queued: Vec<bool> = vec![true; items.len()];
        let mut entry_done = false;
        loop {
            let mut passed: Vec<(Target, usize, Ty)> = Vec::new();
            if let Some(i) = queue.pop_front() {
                queued[i] = false;
                let item = &items[i];
                let standing = kept[i].take().filter(|k| k.stands());
                inferred_count += 1;
                kept_count += usize::from(standing.is_some());
                if !check_kept && let Some(standing) = standing {
                    standing.replay(&mut item_field_rounds[i], &mut untyped_stores, &mut escaped);
                    kept[i] = Some(standing);
                    continue;
                }
                let at = deps::now();
                let escaped_from = escaped.len();
                deps::start_reading();
                // The body reads its own parameters; its return type only
                // through calls of itself, which record it.
                deps::read(Dep::Params(deps::name_key(&item.name)));
                let sig = module.funcs[&item.name].clone();
                let file = module.file_of(item.module.as_deref());
                let locals = in_file(file, || {
                    let locals = infer_locals_open(&module, &sig, &item.def.body, &[], false);
                    changed |= infer_closures_in(&module, &item.def.body, &[], &locals.vars);
                    locals
                });
                let facts = in_file(file, || {
                    list_param_facts(&module, &item.def.body, &locals.vars, &sig.params)
                });
                if !field_keys.is_empty() {
                    let rounds = &mut item_field_rounds[i];
                    rounds.clear();
                    in_file(file, || {
                        field_sites_into(&module, &item.def.body, &locals.vars, &field_keys, rounds)
                    });
                }
                if module.list_params.get(&item.name) != Some(&facts) {
                    module.list_params.insert(item.name.clone(), facts.clone());
                    deps::wrote(Dep::ListParams(deps::name_key(&item.name)));
                    changed = true;
                    if trace_rounds {
                        eprintln!("[types] inner {inner_rounds}: list params of {}", item.name);
                    }
                }
                // A generator yields what its yields join to, where a fiber
                // step carries that as itself.
                if let Ty::Gen(_) = sig.ret {
                    let ret = gen_of(locals.yields);
                    if ret != sig.ret {
                        if trace_rounds {
                            eprintln!(
                                "[types] inner {inner_rounds}: {} yields {:?} (was {:?})",
                                item.name,
                                locals.yields.describe(),
                                sig.ret
                            );
                        }
                        module.funcs.get_mut(&item.name).unwrap().ret = ret;
                        deps::wrote(Dep::Ret(deps::name_key(&item.name)));
                        changed = true;
                    }
                } else if item.def.returns.is_none() {
                    let ret = if locals.returns { locals.ret } else { Ty::None };
                    if ret != sig.ret {
                        if trace_rounds {
                            eprintln!(
                                "[types] inner {inner_rounds}: {} returns {ret:?} (was {:?})",
                                item.name, sig.ret
                            );
                        }
                        module.funcs.get_mut(&item.name).unwrap().ret = ret;
                        deps::wrote(Dep::Ret(deps::name_key(&item.name)));
                        changed = true;
                    }
                }
                for store in &locals.dynamic_field_stores {
                    if store.untyped {
                        untyped_stores.push((store.field.clone(), store.own));
                    } else {
                        changed |= module.note_dynamic_field(&store.field, store.own);
                    }
                }
                // What a method assigns to `self.x` types the field on its
                // class, and on every class deriving from it.
                if let Some(k) = item.class {
                    for (field, ty) in &locals.field_writes {
                        if trace_rounds && *ty == Ty::Object {
                            eprintln!("[types] inner: {} writes self.{field} as Object", item.name);
                        }
                        let ty = module.denest(field, *ty);
                        changed |= widen_field(&mut module.classes, k, field, ty);
                        let set = module.self_set(k, item.def.name.as_str());
                        changed |= widen_by_class(&mut module, &set, field, ty);
                    }
                    if locals.field_writes.values().any(|t| *t == Ty::Unknown) {
                        late.insert(item.name.clone());
                    } else {
                        late.remove(&item.name);
                    }
                }
                for (k, field, ty) in &locals.other_field_writes {
                    if trace_rounds {
                        eprintln!(
                            "[types] inner: {} writes {}.{field} as {ty:?}",
                            item.name, module.classes[*k].name
                        );
                    }
                    let ty = module.denest(field, *ty);
                    changed |= widen_field(&mut module.classes, *k, field, ty);
                    let set: Vec<usize> = module.class_range(*k).collect();
                    changed |= widen_by_class(&mut module, &set, field, ty);
                }
                if let Some(flags) = inferring.get(&item.name) {
                    for (i, (name, _)) in sig.params.iter().enumerate() {
                        if let (true, Some(ty)) = (flags[i], locals.param_writes.get(name)) {
                            passed.push((Target::Item(item.name.clone()), i, *ty));
                        }
                    }
                }
                in_file(file, || {
                    Calls {
                        module: &module,
                        vars: &locals.vars,
                        class: item.class,
                        opaque: false,
                        comp_vars: None,
                        passed: &mut passed,
                        allow_closure: false,
                        escaped: &mut escaped,
                        dynamic_methods: &mut dynamic_methods,
                        settled: false,
                        files: &[],
                        no_outer: HashMap::default(),
                        sites: None,
                    }
                    .stmts(&item.def.body)
                });
                let inference = Box::new(Inference {
                    at,
                    reads: deps::finish_reading(),
                    locals,
                    field_rounds: item_field_rounds[i].clone(),
                    escaped: escaped[escaped_from..].to_vec(),
                    facts,
                    passed: passed.clone(),
                });
                if let Some(standing) = standing {
                    standing.check(&inference, &item.name);
                }
                kept[i] = Some(inference);
            } else if !entry_done {
                entry_done = true;
                let standing = entry_kept.take().filter(|k| k.stands());
                inferred_count += 1;
                kept_count += usize::from(standing.is_some());
                if !check_kept && let Some(standing) = standing {
                    standing.replay(&mut entry_field_rounds, &mut untyped_stores, &mut escaped);
                    entry_kept = Some(standing);
                    continue;
                }
                let at = deps::now();
                let escaped_from = escaped.len();
                deps::start_reading();
                entry_locals = infer_locals_open(&module, &entry_sig, entry, entry_files, true);
                for store in &entry_locals.dynamic_field_stores {
                    if store.untyped {
                        untyped_stores.push((store.field.clone(), store.own));
                    } else {
                        changed |= module.note_dynamic_field(&store.field, store.own);
                    }
                }
                for (k, field, ty) in &entry_locals.other_field_writes {
                    let ty = module.denest(field, *ty);
                    changed |= widen_field(&mut module.classes, *k, field, ty);
                    let set: Vec<usize> = module.class_range(*k).collect();
                    changed |= widen_by_class(&mut module, &set, field, ty);
                }
                if !field_keys.is_empty() {
                    field_sites_into(
                        &module,
                        entry,
                        &entry_locals.vars,
                        &field_keys,
                        &mut entry_field_rounds,
                    );
                }
                changed |= infer_closures_in(&module, entry, entry_files, &entry_locals.vars);
                Calls {
                    module: &module,
                    vars: &entry_locals.vars,
                    class: None,
                    opaque: false,
                    comp_vars: None,
                    passed: &mut passed,
                    allow_closure: false,
                    escaped: &mut escaped,
                    dynamic_methods: &mut dynamic_methods,
                    settled: false,
                    files: entry_files,
                    no_outer: HashMap::default(),
                    sites: None,
                }
                .stmts(entry);
                let inference = Box::new(Inference {
                    at,
                    reads: deps::finish_reading(),
                    locals: entry_locals.clone(),
                    field_rounds: entry_field_rounds.clone(),
                    escaped: escaped[escaped_from..].to_vec(),
                    facts: Vec::new(),
                    passed: passed.clone(),
                });
                if let Some(standing) = standing {
                    standing.check(&inference, "the module body");
                }
                entry_kept = Some(inference);
            } else {
                break;
            }
            for (k, field, ty) in module.fields_of_attrs() {
                changed |= widen_field(&mut module.classes, k, &field, ty);
                changed |= widen_by_class(&mut module, &[k], &field, ty);
            }
            for (k, field, ty) in crate::records::take_writes() {
                changed |= widen_field(&mut module.classes, k, &field, ty);
                let set: Vec<usize> = module.class_range(k).collect();
                changed |= widen_by_class(&mut module, &set, &field, ty);
            }
            for (callee, index, ty) in passed {
                let slot = match &callee {
                    Target::Item(name) => {
                        let Some(flags) = inferring.get(name) else {
                            continue;
                        };
                        if !flags[index] {
                            continue;
                        }
                        let current = module.funcs[name].params[index].1;
                        let refused = NUMBER_LIST_REFUSED
                            .with(|t| t.borrow().contains(&(name.clone(), index)));
                        let joined = match (current.mask(), ty.mask()) {
                            (Some(_), Some(_)) => current.join_num(ty),
                            _ if current.join_maybe_tuple(ty).is_some() => current.join_num(ty),
                            _ => match number_list_join(current, ty) {
                                Some(list) if !refused => list,
                                _ => module.join_classes(current, ty),
                            },
                        };
                        if joined != current {
                            deps::wrote(Dep::Params(deps::name_key(name)));
                            if trace_rounds {
                                eprintln!(
                                    "[types] inner {inner_rounds}: {name} param {index} {} (was {}, passed {})",
                                    joined.describe(),
                                    current.describe(),
                                    ty.describe()
                                );
                            }
                            module.funcs.get_mut(name).unwrap().params[index].1 = joined;
                            changed = true;
                            if let Some(&j) = index_of.get(name.as_str())
                                && !queued[j]
                            {
                                queued[j] = true;
                                queue.push_back(j);
                            }
                        }
                        continue;
                    }
                    Target::Closure(k) => *k,
                };
                let mut closures = module.closures.borrow_mut();
                let c = &mut closures[slot as usize];
                if !c.inferred[index] {
                    continue;
                }
                // A parameter only ever passed None is dynamic: the IR has no
                // value of that type to pass.
                // A closure's parameters hold no run-time number unboxed.
                let joined = match c.sig.params[index].1.join(ty.boxed_view()) {
                    Ty::None => Ty::Object,
                    t => t,
                };
                if joined != c.sig.params[index].1 {
                    c.sig.params[index].1 = joined;
                    deps::wrote(Dep::Closure(slot));
                    changed = true;
                }
            }
        }
        // A field found on a class that did not declare it is declared
        // and everything inferred again from the start.
        let grew = module
            .classes
            .iter()
            .zip(&known.classes)
            .any(|(now, declared)| now.fields.len() > declared.fields.len());
        if grew {
            normalize_layouts(&mut module.classes);
            return Inferred {
                funcs: module.funcs,
                classes: module.classes,
                ..Default::default()
            };
        }
        if !field_keys.is_empty() {
            let mut field_rounds: HashMap<String, FieldRound> = entry_field_rounds;
            for rounds in item_field_rounds {
                for (key, round) in rounds {
                    let into = field_rounds.entry(key).or_default();
                    into.kept |= round.kept;
                    into.none |= round.none;
                    into.written.extend(round.written);
                }
            }
            for (k, f) in module.list_fields.clone() {
                let decided = field_rounds
                    .get(&field_key(k, &f))
                    .map(|r| r.decide(&module))
                    .unwrap_or(Ty::List(Elem::Object));
                let decided = module.denest(&f, decided);
                if module.field_lists.get(&(k, f.clone())) != Some(&decided) {
                    deps::wrote(Dep::FieldList(k, deps::name_key(&f)));
                    module.field_lists.insert((k, f), decided);
                    changed = true;
                }
            }
        }
        // An escaped closure may be called from code out of view, so
        // its inferred parameters are dynamic; the body is retyped
        // against that on the next round.
        for k in escaped {
            let mut closures = module.closures.borrow_mut();
            let c = &mut closures[k as usize];
            if !c.escapes {
                c.escapes = true;
                deps::wrote(Dep::Closure(k));
                changed = true;
            }
            for (flag, (_, ty)) in c.inferred.iter().zip(c.sig.params.iter_mut()) {
                if *flag && *ty != Ty::Object {
                    *ty = Ty::Object;
                    deps::wrote(Dep::Closure(k));
                    changed = true;
                }
            }
        }
        if let Ok(watch) = std::env::var("ZYNTAX_TRACE_TYPES_ROUNDS") {
            for name in watch.split(',') {
                if let Some(sig) = module.funcs.get(name) {
                    eprintln!("[types] inner: {name} {:?} -> {:?}", sig.params, sig.ret);
                }
                for class in &module.classes {
                    if class.name == name {
                        eprintln!("[types] inner: class {name} {:?}", class.fields);
                    }
                }
            }
        }
        if !changed {
            for (field, own) in &untyped_stores {
                changed |= module.note_dynamic_field(field, *own);
            }
        }
        if !changed {
            break;
        }
    }
    if trace_rounds {
        eprintln!(
            "[types] infer_module: {inner_rounds} inner rounds over {} items, {kept_count} of {inferred_count} inferences kept",
            items.len()
        );
    }
    // The methods called on receivers that never got a type, now that
    // nothing more will be reached.
    let mut dynamic_methods = HashSet::default();
    {
        let mut passed: Vec<(Target, usize, Ty)> = Vec::new();
        let mut escaped: Vec<u16> = Vec::new();
        for (item, inference) in items.iter().zip(&kept) {
            let sig = module.funcs[&item.name].clone();
            let file = module.file_of(item.module.as_deref());
            let standing = inference.as_ref().filter(|k| k.stands());
            let fresh;
            let locals = match standing {
                Some(standing) if !check_kept => &standing.locals,
                _ => {
                    fresh = in_file(file, || {
                        infer_locals_open(&module, &sig, &item.def.body, &[], false)
                    });
                    if let Some(standing) = standing {
                        standing.check_locals(&fresh, &item.name);
                    }
                    &fresh
                }
            };
            in_file(file, || {
                Calls {
                    module: &module,
                    vars: &locals.vars,
                    class: item.class,
                    opaque: false,
                    comp_vars: None,
                    passed: &mut passed,
                    allow_closure: false,
                    escaped: &mut escaped,
                    dynamic_methods: &mut dynamic_methods,
                    settled: true,
                    files: &[],
                    no_outer: HashMap::default(),
                    sites: None,
                }
                .stmts(&item.def.body)
            });
        }
        Calls {
            module: &module,
            vars: &entry_locals.vars,
            class: None,
            opaque: false,
            comp_vars: None,
            passed: &mut passed,
            allow_closure: false,
            escaped: &mut escaped,
            dynamic_methods: &mut dynamic_methods,
            settled: true,
            files: entry_files,
            no_outer: HashMap::default(),
            sites: None,
        }
        .stmts(entry);
    }
    let uncalled: HashSet<String> = {
        let called: HashSet<&str> = kept
            .iter()
            .flatten()
            .chain(entry_kept.iter())
            .flat_map(|inference| inference.passed.iter())
            .filter_map(|(target, _, _)| match target {
                Target::Item(name) => Some(name.as_str()),
                Target::Closure(_) => None,
            })
            .collect();
        items
            .iter()
            .filter(|item| item.class.is_none() && !called.contains(item.name.as_str()))
            .filter(|item| {
                let Some(flags) = inferring.get(&item.name) else {
                    return false;
                };
                let sig = &module.funcs[&item.name];
                flags.iter().any(|f| *f)
                    && flags
                        .iter()
                        .zip(&sig.params)
                        .all(|(flag, (_, ty))| !*flag || *ty == Ty::Unknown)
            })
            .map(|item| item.name.clone())
            .collect()
    };
    // Whatever recursion left undecided is dynamic. So is a parameter
    // only ever passed None: the IR has no value of that type to pass.
    for (name, sig) in module.funcs.iter_mut() {
        sig.ret = sig.ret.settled();
        if let Some(flags) = inferring.get(name) {
            sig.none_params = vec![false; sig.params.len()];
            for (i, (flag, (_, ty))) in flags.iter().zip(sig.params.iter_mut()).enumerate() {
                if *flag {
                    *ty = match *ty {
                        Ty::None => {
                            sig.none_params[i] = true;
                            Ty::Object
                        }
                        t => t.settled(),
                    };
                }
            }
        }
    }
    // A method whose writes were undecided through every round (one
    // reached only through a class value) stores what its settled
    // parameters give. Where that leaves a field the classes sharing its
    // slot do not all hold by address, the slot is the old join, which
    // does not know that write: its lists of lists are dynamic, as a
    // store the rounds cannot see makes them.
    for item in items.iter().filter(|i| late.contains(&i.name)) {
        let Some(k) = item.class else {
            continue;
        };
        let sig = module.funcs[&item.name].clone();
        let file = module.file_of(item.module.as_deref());
        let locals = in_file(file, || infer_locals(&module, &sig, &item.def.body));
        let set = module.self_set(k, item.def.name.as_str());
        for (field, ty) in &locals.field_writes {
            let ty = module.denest(field, *ty);
            widen_by_class(&mut module, &set, field, ty.settled());
            if !module.split(k, field) {
                module.note_dynamic_field(field, true);
            }
        }
    }
    for class in &mut module.classes {
        for (_, ty) in &mut class.fields {
            *ty = ty.settled();
        }
    }
    for (_, ty) in module.field_by_class.iter_mut() {
        *ty = ty.settled();
    }
    let mut closures = module.closures.take();
    for c in &mut closures {
        c.sig.ret = c.sig.ret.settled();
        for (flag, (_, ty)) in c.inferred.iter().zip(c.sig.params.iter_mut()) {
            if *flag {
                *ty = ty.settled();
            }
        }
    }
    // The entry's locals stay open: what they say about a global is
    // joined across rounds, and a value decided from less than the
    // next round knows must refine there rather than pin the join.
    normalize_layouts(&mut module.classes);
    let widened_globals = kept
        .iter()
        .flatten()
        .flat_map(|inference| inference.locals.widened_globals.iter())
        .map(|(name, ty)| (name.clone(), *ty))
        .collect();
    // A parameter that took lists of numbers of two kinds as one list of
    // run-time numbers is converted from each other kind passed to it, a
    // copy only a parameter the body only reads cannot tell apart.
    let mut refused_more = false;
    for inference in kept.iter().flatten().chain(entry_kept.iter()) {
        for (callee, index, passed) in &inference.passed {
            let Target::Item(name) = callee else {
                continue;
            };
            let Some(param) = module
                .funcs
                .get(name)
                .and_then(|sig| sig.params.get(*index))
            else {
                continue;
            };
            let converts = converts_number_list(*passed, param.1);
            let reads = matches!(param.1, Ty::List(_))
                && matches!(
                    module
                        .list_params
                        .get(name)
                        .and_then(|facts| facts.get(*index)),
                    Some(ListFact::Reads)
                );
            if converts && !reads {
                refused_more |=
                    NUMBER_LIST_REFUSED.with(|t| t.borrow_mut().insert((name.clone(), *index)));
            }
        }
    }
    let reopened = passed_functions_out_of_view(&module);
    Inferred {
        uncalled,
        widened_globals,
        refused_more,
        reopened,
        funcs: module.funcs,
        classes: module.classes,
        closures,
        entry: entry_locals,
        list_params: module.list_params,
        dynamic_methods,
        list_fields: module.list_fields,
        field_lists: module.field_lists,
        dynamic_fields: module.dynamic_fields,
        field_by_class: module.field_by_class,
    }
}

/// The name of the `n`th instance of item `name`.
fn spec_name(name: &str, n: usize) -> String {
    format!("{name}$s{n}")
}

/// Whether narrowing one list parameter to `element` preserves every
/// write the body and the known functions it calls can make through it.
/// Calls are followed against the same narrowed parameter type instead
/// of their joined signature, which is exactly the body a per-signature
/// instance will lower.
fn list_parameter_accepts(
    module: &Module,
    items: &HashMap<&str, &Item<'_>>,
    item: &Item<'_>,
    sig: &Sig,
    index: usize,
    element: Elem,
    visiting: &mut HashSet<(String, usize, Elem)>,
) -> bool {
    let key = (item.name.clone(), index, element);
    if !visiting.insert(key.clone()) {
        return true;
    }
    let file = module.file_of(item.module.as_deref());
    let accepted = in_file(file, || {
        let locals = infer_locals_open(module, sig, &item.def.body, &[], false);
        let name = &sig.params[index].0;
        let sites = list_sites(
            module,
            &item.def.body,
            &locals.vars,
            vec![name.clone()],
            false,
        );
        let Some(site) = sites.get(name) else {
            return false;
        };
        if site.kept || site.undecided || site.none {
            return false;
        }
        let no_outer = HashMap::default();
        let typer = Typer {
            module,
            vars: &locals.vars,
            outer: &no_outer,
            nonnone: None,
            inferring: false,
            none_params: None,
        };
        let fits = |ty: Ty| {
            ty == Ty::Unknown
                || match element {
                    Elem::Array(code) => ty == code.item(),
                    _ => Elem::of(ty) == element,
                }
        };
        if !site.elements.iter().all(|value| fits(typer.expr(value)))
            || !site
                .sequences
                .iter()
                .all(|value| fits(typer.expr(value).element().unwrap_or(Ty::Object)))
        {
            return false;
        }
        site.passed_to.iter().all(|(callee, parameter)| {
            let Some(callee_item) = items.get(callee.as_str()).copied() else {
                return false;
            };
            let Some(mut callee_sig) = module.funcs.get(callee).cloned() else {
                return false;
            };
            let Some((_, ty)) = callee_sig.params.get_mut(*parameter) else {
                return false;
            };
            *ty = Ty::List(element);
            list_parameter_accepts(
                module,
                items,
                callee_item,
                &callee_sig,
                *parameter,
                element,
                visiting,
            )
        })
    });
    visiting.remove(&key);
    accepted
}

/// `key` with each parameter it narrows from a dynamic one put back
/// where the item's body would only box it: a parameter used beside
/// dynamic operands more than once and never where its type is read
/// costs a box at every such use in an instance, against one at the
/// call to the item's own function.
fn unboxed_key(
    module: &Module,
    items: &HashMap<&str, &Item<'_>>,
    item: &Item<'_>,
    sig: &Sig,
    mut key: Vec<Ty>,
) -> Vec<Ty> {
    use ruff_python_ast::visitor::{Visitor, walk_expr, walk_stmt};
    struct Uses<'a> {
        typer: Typer<'a>,
        /// Per narrowed parameter: uses that read its type, uses that
        /// box it.
        counts: HashMap<String, (usize, usize)>,
    }
    impl Uses<'_> {
        fn param(&self, e: &py::Expr) -> Option<String> {
            match e {
                py::Expr::Name(n) if self.counts.contains_key(n.id.as_str()) => {
                    Some(n.id.to_string())
                }
                _ => None,
            }
        }
        fn typed(&mut self, e: &py::Expr) {
            if let Some(p) = self.param(e) {
                self.counts.get_mut(&p).unwrap().0 += 1;
            }
        }
        /// `e` beside `other` in an operation: boxed when `other` is
        /// dynamic.
        fn beside(&mut self, e: &py::Expr, other: &py::Expr) {
            if let Some(p) = self.param(e) {
                let count = self.counts.get_mut(&p).unwrap();
                match self.typer.expr(other) {
                    Ty::Object => count.1 += 1,
                    Ty::Unknown => {}
                    _ => count.0 += 1,
                }
            }
        }
    }
    impl<'a> Visitor<'a> for Uses<'_> {
        fn visit_stmt(&mut self, stmt: &'a py::Stmt) {
            match stmt {
                py::Stmt::AugAssign(a) => {
                    self.beside(&a.target, &a.value);
                    self.beside(&a.value, &a.target);
                }
                py::Stmt::For(f) => self.typed(&f.iter),
                _ => {}
            }
            walk_stmt(self, stmt);
        }
        fn visit_expr(&mut self, expr: &'a py::Expr) {
            match expr {
                py::Expr::BinOp(b) => {
                    self.beside(&b.left, &b.right);
                    self.beside(&b.right, &b.left);
                }
                py::Expr::Compare(c) => {
                    let mut left = &*c.left;
                    for right in c.comparators.iter() {
                        self.beside(left, right);
                        self.beside(right, left);
                        left = right;
                    }
                }
                py::Expr::Subscript(sub) => {
                    self.typed(&sub.value);
                    self.beside(&sub.slice, &sub.value);
                }
                py::Expr::Attribute(a) => self.typed(&a.value),
                py::Expr::UnaryOp(u) => self.typed(&u.operand),
                py::Expr::Call(c) => self.typed(&c.func),
                _ => {}
            }
            walk_expr(self, expr);
        }
    }
    let narrowed: Vec<usize> = (0..key.len())
        .filter(|&i| sig.params[i].1 == Ty::Object && key[i] != Ty::Object)
        .collect();
    if narrowed.is_empty() {
        return key;
    }
    let trial = Sig {
        none_params: sig.none_params.clone(),
        params: sig
            .params
            .iter()
            .zip(&key)
            .map(|((p, _), t)| (p.clone(), *t))
            .collect(),
        ret: Ty::Unknown,
        defaults: sig.defaults.clone(),
    };
    let file = module.file_of(item.module.as_deref());
    let counts = in_file(file, || {
        let locals = infer_locals_open(module, &trial, &item.def.body, &[], false);
        let mut uses = Uses {
            typer: Typer {
                module,
                vars: &locals.vars,
                outer: &HashMap::default(),
                nonnone: None,
                inferring: false,
                none_params: None,
            },
            counts: narrowed
                .iter()
                .map(|&i| (sig.params[i].0.clone(), (0, 0)))
                .collect(),
        };
        uses.visit_body(&item.def.body);
        uses.counts
    });
    for i in narrowed {
        // A list the body may keep, or write another kind into, stays
        // dynamic: storage of one kind cannot take the write.
        if let Ty::List(e) = key[i]
            && e != Elem::Object
        {
            let fits =
                list_parameter_accepts(module, items, item, &trial, i, e, &mut HashSet::default());
            if !fits {
                key[i] = sig.params[i].1;
                continue;
            }
        }
        if let Some(&(read, boxed)) = counts.get(&sig.params[i].0)
            && read == 0
            && boxed > 1
        {
            key[i] = sig.params[i].1;
        }
    }
    key
}

/// Whether item `name` gets per-signature instances: a closed item, so
/// its own function is the join of every call and an instance narrows
/// it; not a constructor, which its class's constructor function calls;
/// not a generator, whose fiber is started by name. Overridden methods
/// use a dispatcher for each argument signature.
fn specialisable(module: &Module, item: &Item<'_>) -> bool {
    // A function or method named as a value keeps dynamic parameters
    // for the calls out of view; a call in view with typed arguments
    // goes to an instance.
    let valued = (module.func_values.contains_key(&item.name)
        || (item.class.is_some() && !item.def.name.starts_with("__")))
        && item.def.parameters.vararg.is_none()
        && item.def.parameters.kwarg.is_none();
    if !(module.closed.contains(&item.name) || valued) || item.def.name.as_str() == "__init__" {
        return false;
    }
    if let Ty::Gen(_) = module.funcs[&item.name].ret {
        return false;
    }
    true
}

/// The calls a body makes to the module's own functions, each as the
/// function and the types passed to its parameters.
type Sites = Vec<(String, Vec<Ty>)>;

/// What one walk of a body in [`specialise`] gave, with what it read and
/// the change clock when it began.
struct Walk<T> {
    value: T,
    reads: Vec<u64>,
    at: u64,
}

/// A [`Walk`] kept for the next round, and the signature it was made
/// against where that can change.
struct Kept<T> {
    walk: Walk<T>,
    shape: Option<(Vec<(String, Ty)>, Ty)>,
}

/// The value of a walk of a body, kept from an earlier round when its
/// signature and everything it read are as they were. With
/// `ZYNTAX_CHECK_INFER_DEPS=1` the walk is made again and must agree.
fn kept_walk<T: Clone + PartialEq + std::fmt::Debug>(
    slot: &mut Option<Kept<T>>,
    sig: Option<&Sig>,
    check: bool,
    name: &str,
    walk: impl FnOnce() -> Walk<T>,
) -> T {
    let shape = sig.map(|s| (s.params.clone(), s.ret));
    if let Some(kept) = slot.as_ref()
        && kept.shape == shape
        && deps::unchanged_since(&kept.walk.reads, kept.walk.at)
    {
        if !check {
            return kept.walk.value.clone();
        }
        let again = walk();
        assert!(
            again.value == kept.walk.value,
            "walking {name} again gave another result though nothing it was recorded reading changed (recorded {:?})",
            kept.walk.reads
        );
        return again.value;
    }
    let walk = walk();
    let value = walk.value.clone();
    *slot = Some(Kept { walk, shape });
    value
}

/// Make the per-signature instances of the items: for each call of a
/// [`specialisable`] item with every argument typed, and the types not
/// the item's own parameters, an instance for those types, up to
/// [`MAX_SPECS`] per item. An instance's result is inferred from the
/// item's body against the instance's parameters; the bodies of the
/// instances are read for calls too, and their results refined, until
/// no instance is added and no result changes.
pub(crate) fn specialise(
    module: &mut Module,
    items: &[Item<'_>],
    entry: &[py::Stmt],
    entry_files: &[u32],
) {
    let by_name: HashMap<&str, &Item<'_>> = items
        .iter()
        .map(|item| (item.name.as_str(), item))
        .collect();
    let candidates: HashSet<String> = items
        .iter()
        .filter(|item| specialisable(module, item))
        .map(|item| item.name.clone())
        .collect();
    if candidates.is_empty() {
        return;
    }
    let guarded_sites = class_loop_sites(module, items);
    let trace = std::env::var_os("ZYNTAX_TRACE_TYPES_ROUNDS").is_some();
    let entry_sig = Sig {
        none_params: Vec::new(),
        params: Vec::new(),
        ret: Ty::None,
        defaults: Vec::new(),
    };
    // The calls a body makes, as the module's own functions and what
    // each is passed, with what the walk read and when it began.
    let sites_of = |module: &Module, sig: &Sig, item: &Item<'_>| -> Walk<Sites> {
        let at = deps::now();
        deps::start_reading();
        let mut sites = Vec::new();
        let file = module.file_of(item.module.as_deref());
        in_file(file, || {
            let locals = infer_locals_open(module, sig, &item.def.body, &[], false);
            let mut passed = Vec::new();
            let mut escaped = Vec::new();
            let mut dynamic_methods = HashSet::default();
            Calls {
                module,
                vars: &locals.vars,
                class: item.class,
                opaque: false,
                comp_vars: None,
                passed: &mut passed,
                allow_closure: false,
                escaped: &mut escaped,
                dynamic_methods: &mut dynamic_methods,
                settled: true,
                files: &[],
                no_outer: HashMap::default(),
                sites: Some(&mut sites),
            }
            .stmts(&item.def.body)
        });
        Walk {
            value: sites,
            reads: deps::finish_reading(),
            at,
        }
    };
    // Each body's walks are kept from one round to the next while no
    // instance they read was made or changed what it returns.
    let _tracking = deps::Tracking::start_specs();
    let check = check_kept_inferences();
    let mut item_sites: Vec<Option<Kept<Sites>>> = (0..items.len()).map(|_| None).collect();
    let mut entry_sites: Option<Kept<Sites>> = None;
    let mut spec_sites: Vec<Option<Kept<Sites>>> = Vec::new();
    let mut spec_rets: Vec<Option<Kept<(bool, Ty)>>> = Vec::new();
    // Signatures whose instance would narrow nothing worth narrowing.
    let mut declined: HashSet<(String, Vec<Ty>)> = HashSet::default();
    let mut rounds = 0;
    loop {
        rounds += 1;
        let mut sites: Sites = guarded_sites.clone();
        for (i, item) in items.iter().enumerate() {
            sites.extend(kept_walk(
                &mut item_sites[i],
                None,
                check,
                &item.name,
                || sites_of(module, &module.funcs[&item.name], item),
            ));
        }
        sites.extend(kept_walk(
            &mut entry_sites,
            None,
            check,
            "the module body",
            || {
                let at = deps::now();
                deps::start_reading();
                let mut sites = Vec::new();
                let locals = infer_locals_open(module, &entry_sig, entry, entry_files, true);
                let mut passed = Vec::new();
                let mut escaped = Vec::new();
                let mut dynamic_methods = HashSet::default();
                Calls {
                    module,
                    vars: &locals.vars,
                    class: None,
                    opaque: false,
                    comp_vars: None,
                    passed: &mut passed,
                    allow_closure: false,
                    escaped: &mut escaped,
                    dynamic_methods: &mut dynamic_methods,
                    settled: true,
                    files: entry_files,
                    no_outer: HashMap::default(),
                    sites: Some(&mut sites),
                }
                .stmts(entry);
                Walk {
                    value: sites,
                    reads: deps::finish_reading(),
                    at,
                }
            },
        ));
        spec_sites.resize_with(module.specs.len(), || None);
        for i in 0..module.specs.len() {
            let spec = &module.specs[i];
            let item = by_name[spec.item.as_str()];
            sites.extend(kept_walk(
                &mut spec_sites[i],
                Some(&spec.sig),
                check,
                &spec.name,
                || sites_of(module, &spec.sig, item),
            ));
        }
        let mut changed = false;
        for (name, tys) in sites {
            if !candidates.contains(&name) {
                continue;
            }
            let sig = module.funcs[&name].clone();
            let raw = module.spec_key(&name, &sig, &tys);
            let own = |key: &[Ty]| key.iter().zip(&sig.params).all(|(k, (_, p))| k == p);
            let raw_index = (name.clone(), raw.clone());
            if own(&raw)
                || module.spec_index.contains_key(&raw_index)
                || declined.contains(&raw_index)
            {
                continue;
            }
            let key = unboxed_key(module, &by_name, by_name[name.as_str()], &sig, raw);
            if own(&key) {
                declined.insert(raw_index);
                continue;
            }
            let index = (name.clone(), key.clone());
            if let Some(&i) = module.spec_index.get(&index) {
                module.spec_index.insert(raw_index, i);
                changed = true;
                continue;
            }
            let n = module.specs.iter().filter(|s| s.item == name).count();
            if n >= MAX_SPECS {
                continue;
            }
            // A call passing the types as they were seen goes to the
            // instance too.
            module.spec_index.insert(raw_index, module.specs.len());
            let params = sig
                .params
                .iter()
                .zip(key)
                .map(|((p, _), t)| (p.clone(), t))
                .collect();
            // An annotated result is the item's; any other is inferred
            // from the body against these parameters.
            let annotated = by_name[name.as_str()].def.returns.is_some();
            let spec = SpecInfo {
                item: name.clone(),
                name: spec_name(&name, n),
                sig: Sig {
                    none_params: sig.none_params.clone(),
                    params,
                    ret: if annotated { sig.ret } else { Ty::Unknown },
                    defaults: sig.defaults.clone(),
                },
            };
            if trace {
                eprintln!(
                    "[types] specialise {rounds}: {} {:?}",
                    spec.name, spec.sig.params
                );
            }
            module.spec_index.insert(index, module.specs.len());
            module.specs.push(spec);
            deps::wrote(Dep::Specs(deps::name_key(&name)));
            changed = true;
        }
        spec_rets.resize_with(module.specs.len(), || None);
        for i in 0..module.specs.len() {
            let spec = module.specs[i].clone();
            let item = by_name[spec.item.as_str()];
            if item.def.returns.is_some() {
                continue;
            }
            let file = module.file_of(item.module.as_deref());
            let (returns, found) = kept_walk(
                &mut spec_rets[i],
                Some(&spec.sig),
                check,
                &spec.name,
                || {
                    let at = deps::now();
                    deps::start_reading();
                    let locals = in_file(file, || {
                        infer_locals_open(module, &spec.sig, &item.def.body, &[], false)
                    });
                    Walk {
                        value: (locals.returns, locals.ret),
                        reads: deps::finish_reading(),
                        at,
                    }
                },
            );
            let mut ret = if returns { found } else { Ty::None };
            // Where the item returns a dynamic value, an instance does
            // not narrow it to a list of one kind: a caller may write any
            // kind into what it gets back.
            if module.funcs[&spec.item].ret == Ty::Object
                && matches!(ret, Ty::List(e) if e != Elem::Object && e.code().is_none())
            {
                ret = Ty::Object;
            }
            if ret != spec.sig.ret {
                if trace {
                    eprintln!(
                        "[types] specialise {rounds}: {} returns {ret:?} (was {:?})",
                        spec.name, spec.sig.ret
                    );
                }
                module.specs[i].sig.ret = ret;
                deps::wrote(Dep::Specs(deps::name_key(&spec.item)));
                changed = true;
            }
        }
        if !changed || rounds >= 32 {
            break;
        }
    }
    for spec in &mut module.specs {
        spec.sig.ret = spec.sig.ret.settled();
    }
    module.guarded_specs = guarded_sites
        .iter()
        .filter_map(|(name, tys)| {
            let sig = &module.funcs[name];
            module
                .spec_index
                .get(&(name.clone(), module.spec_key(name, sig, tys)))
                .copied()
        })
        .collect();
}

/// A loop reading several attributes of a dynamic parameter can enter
/// a class instance after checking its box. Matching parents cover
/// their descendants through ordinary method dispatch.
fn class_loop_sites(module: &Module, items: &[Item<'_>]) -> Vec<(String, Vec<Ty>)> {
    use ruff_python_ast::visitor::{Visitor, walk_expr, walk_stmt};
    #[derive(Default)]
    struct Reads {
        loops: bool,
        attrs: HashMap<String, HashSet<String>>,
    }
    impl<'a> Visitor<'a> for Reads {
        fn visit_stmt(&mut self, stmt: &'a py::Stmt) {
            if matches!(stmt, py::Stmt::FunctionDef(_) | py::Stmt::ClassDef(_)) {
                return;
            }
            self.loops |= matches!(stmt, py::Stmt::For(_) | py::Stmt::While(_));
            walk_stmt(self, stmt);
        }
        fn visit_expr(&mut self, expr: &'a py::Expr) {
            if matches!(expr, py::Expr::Lambda(_)) {
                return;
            }
            if let py::Expr::Attribute(a) = expr
                && let py::Expr::Name(n) = &*a.value
            {
                self.attrs
                    .entry(n.id.to_string())
                    .or_default()
                    .insert(a.attr.to_string());
            }
            walk_expr(self, expr);
        }
    }
    let mut sites = Vec::new();
    for item in items
        .iter()
        .filter(|i| i.class.is_none() && specialisable(module, i))
    {
        let mut reads = Reads::default();
        reads.visit_body(&item.def.body);
        if !reads.loops {
            continue;
        }
        let sig = &module.funcs[&item.name];
        for (i, (name, ty)) in sig.params.iter().enumerate() {
            let Some(attrs) = reads.attrs.get(name).filter(|a| a.len() >= 2) else {
                continue;
            };
            if *ty != Ty::Object || module.fixed_params.get(&item.name).is_some_and(|f| f[i]) {
                continue;
            }
            let fits = |k: usize| {
                attrs.iter().all(|a| {
                    module.field(k, a).is_some() || module.method_sig_fixed(k, a).is_some()
                })
            };
            for (k, class) in module.classes.iter().enumerate() {
                if !fits(k) || class.base.is_some_and(fits) {
                    continue;
                }
                let mut tys: Vec<_> = sig.params.iter().map(|(_, t)| *t).collect();
                tys[i] = Ty::Class(k as u16);
                sites.push((item.name.clone(), tys));
            }
        }
    }
    sites
}

/// The calls a body makes to the module's own functions and
/// constructors, and what each passes to which parameter.
struct Calls<'a> {
    module: &'a Module,
    vars: &'a HashMap<String, Ty>,
    /// Inside a comprehension: the body's variables with the
    /// comprehension's own bound to what its iterables yield.
    comp_vars: Option<HashMap<String, Ty>>,
    /// The class whose method this body is, for `super()`.
    class: Option<usize>,
    /// Inside a nested function or lambda, whose variables are not in
    /// `vars`: every argument counts as dynamic.
    opaque: bool,
    passed: &'a mut Vec<(Target, usize, Ty)>,
    /// Whether the expression about to be visited may be a closure
    /// value without that counting as the closure escaping: a callee, a
    /// value bound to a name, a returned value.
    allow_closure: bool,
    /// Closures a value of which reached anywhere else.
    escaped: &'a mut Vec<u16>,
    /// Methods called on a receiver whose class is not known.
    dynamic_methods: &'a mut HashSet<String>,
    /// Whether a receiver still untyped counts as unknown: only once the
    /// rounds are over, since a type not yet reached is not a dynamic
    /// value, and treating it as one would keep it from being reached.
    settled: bool,
    /// The file of each top-level statement, where they span several.
    files: &'a [u32],
    /// A body typed here has no enclosing scope of its own.
    no_outer: HashMap<String, Ty>,
    /// Where to record each call of an item with every argument typed,
    /// as the item and the type passed to each parameter; `None` while
    /// signatures are still being inferred.
    sites: Option<&'a mut Vec<(String, Vec<Ty>)>>,
}

/// What a call reaches: a function of the module (or a constructor), or
/// the closure at an index of the module's table.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Target {
    Item(String),
    Closure(u16),
}

impl Calls<'_> {
    fn stmts(&mut self, stmts: &[py::Stmt]) {
        use ruff_python_ast::visitor::Visitor;
        for (i, s) in stmts.iter().enumerate() {
            match self.files.get(i) {
                Some(&file) => in_file(file, || self.visit_stmt(s)),
                None => self.visit_stmt(s),
            }
        }
    }

    /// Walk a nested scope, whose variables are not in `vars`.
    fn nested(&mut self, walk: impl FnOnce(&mut Self)) {
        let was = self.opaque;
        self.opaque = true;
        walk(self);
        self.opaque = was;
    }

    /// The function a call reaches and the index of its first parameter
    /// the arguments fill: a constructor's `self` is not passed.
    fn callee(&self, func: &py::Expr) -> Option<(Target, usize)> {
        // A name bound here is a value, whatever else it spells.
        let bound_here = |name: &str| self.vars.contains_key(name);
        match func {
            py::Expr::Name(n) if !bound_here(n.id.as_str()) => {
                let name = n.id.as_str();
                if let Some(&k) = self.module.class_index.get(name) {
                    let (_, init) = self.module.method_sig_fixed(k, "__init__")?;
                    return Some((Target::Item(init.to_string()), 1));
                }
                if self.module.funcs.contains_key(name) {
                    return Some((Target::Item(name.to_string()), 0));
                }
                self.closure_of(func).map(|k| (Target::Closure(k), 0))
            }
            // A call through a known function value reaches the
            // function, where the arguments fit its parameters.
            py::Expr::Name(_) if matches!(self.typer().callee_ty(func), Ty::Func(_)) => {
                let Ty::Func(k) = self.typer().callee_ty(func) else {
                    unreachable!()
                };
                Some((
                    Target::Item(self.module.items_by_index[k as usize].clone()),
                    0,
                ))
            }
            // A call through a bound method of an instance reaches the
            // class's method, with the receiver as its first argument.
            py::Expr::Name(_) if matches!(self.typer().callee_ty(func), Ty::Bound(_)) => {
                let Ty::Bound(k) = self.typer().callee_ty(func) else {
                    unreachable!()
                };
                let info = &self.module.bounds[k as usize];
                let Ty::Class(c) = self.typer().expr(&py::Expr::Name(info.receiver.clone())) else {
                    return None;
                };
                let (_, name) = self.module.method_sig_fixed(c as usize, &info.method)?;
                Some((Target::Item(name.to_string()), 1))
            }
            py::Expr::Attribute(a) if is_super_call(&a.value) => {
                let base = self.module.classes[self.class?].base?;
                let (_, name) = self.module.method_sig_fixed(base, a.attr.as_str())?;
                Some((Target::Item(name.to_string()), 1))
            }
            // `Class.method(obj, ...)`: every argument, the receiver first.
            py::Expr::Attribute(a) if self.typer().class_named(&a.value).is_some() => {
                let k = self.typer().class_named(&a.value)?;
                let (_, name) = self.module.method_sig_fixed(k, a.attr.as_str())?;
                Some((Target::Item(name.to_string()), 0))
            }
            // A method on an instance of a known class: the class's
            // own; each overriding one is recorded beside it, since
            // the call reaches whichever the instance's class holds.
            py::Expr::Attribute(a) if matches!(self.arg_ty(&a.value), Ty::Class(_)) => {
                let Ty::Class(k) = self.arg_ty(&a.value) else {
                    unreachable!()
                };
                let (_, name) = self.module.method_sig_fixed(k as usize, a.attr.as_str())?;
                Some((Target::Item(name.to_string()), 1))
            }
            // `instance(...)`: its class's `__call__`.
            other => match self.arg_ty(other) {
                Ty::Class(k) if !matches!(other, py::Expr::Name(n) if self.module.class_index.contains_key(n.id.as_str())) =>
                {
                    if self.module.packs_arguments(k as usize, "__call__") {
                        return None;
                    }
                    let (_, name) = self.module.method_sig_fixed(k as usize, "__call__")?;
                    Some((Target::Item(name.to_string()), 1))
                }
                _ => self.closure_of(other).map(|k| (Target::Closure(k), 0)),
            },
        }
    }

    /// Demote the record shapes `expr` uses as something only a dict
    /// answers: the edges the lowering would otherwise meet first, found
    /// here so a program whose shapes all demote is lowered once.
    fn record_edges(&self, expr: &py::Expr) {
        use crate::records::{demote_in_inference as demote, is_record};
        match expr {
            py::Expr::Compare(cmp) => {
                if cmp
                    .ops
                    .iter()
                    .any(|op| !matches!(op, py::CmpOp::Is | py::CmpOp::IsNot))
                {
                    demote(self.module, self.arg_ty(&cmp.left));
                    for c in &cmp.comparators {
                        demote(self.module, self.arg_ty(c));
                    }
                }
            }
            py::Expr::Attribute(a) => {
                if let Ty::Class(k) = self.arg_ty(&a.value)
                    && is_record(k as usize)
                {
                    demote(self.module, Ty::Class(k));
                }
            }
            py::Expr::Subscript(sub) => {
                if let Ty::Class(k) = self.arg_ty(&sub.value)
                    && is_record(k as usize)
                {
                    let fits = matches!(&*sub.slice, py::Expr::StringLiteral(lit)
                        if crate::records::field_of(k as usize, lit.value.to_str()).is_some());
                    if !fits {
                        demote(self.module, Ty::Class(k));
                    }
                }
            }
            py::Expr::FString(f) => {
                for e in f.value.elements() {
                    if let Some(i) = e.as_interpolation() {
                        demote(self.module, self.arg_ty(&i.expression));
                    }
                }
            }
            py::Expr::Call(c) => {
                let args = c
                    .arguments
                    .args
                    .iter()
                    .map(|a| match a {
                        py::Expr::Starred(s) => &*s.value,
                        a => a,
                    })
                    .chain(c.arguments.keywords.iter().map(|k| &k.value));
                match &*c.func {
                    py::Expr::Name(n) => {
                        let name = n.id.as_str();
                        if matches!(name, "globals" | "locals" | "vars" | "exec" | "eval") {
                            crate::records::escape_globals();
                        }
                        if self.module.funcs.contains_key(name)
                            || self.module.class_index.contains_key(name)
                            || self.vars.contains_key(name)
                        {
                            return;
                        }
                        let walks = matches!(
                            name,
                            "len" | "enumerate" | "zip" | "reversed" | "iter" | "list" | "tuple"
                        );
                        for a in args {
                            match self.arg_ty(a) {
                                Ty::List(Elem::Class(k)) if walks && is_record(k as usize) => {}
                                ty => demote(self.module, ty),
                            }
                        }
                    }
                    py::Expr::Attribute(a) => {
                        let receiver = match &*a.value {
                            py::Expr::Name(n)
                                if self.module.imports.contains_key(n.id.as_str()) =>
                            {
                                Ty::Object
                            }
                            e => self.arg_ty(e),
                        };
                        match receiver {
                            Ty::List(Elem::Class(k))
                                if is_record(k as usize)
                                    && matches!(
                                        a.attr.as_str(),
                                        "index" | "count" | "remove" | "sort" | "__contains__"
                                    ) =>
                            {
                                demote(self.module, Ty::Class(k));
                            }
                            Ty::Object => {
                                for a in args {
                                    demote(self.module, self.arg_ty(a));
                                }
                            }
                            _ => {}
                        }
                    }
                    _ => {}
                }
            }
            _ => {}
        }
    }

    fn arg_ty(&self, e: &py::Expr) -> Ty {
        if self.opaque {
            return Ty::Object;
        }
        self.typer().expr_num(e)
    }

    fn typer(&self) -> Typer<'_> {
        Typer {
            module: self.module,
            vars: self.comp_vars.as_ref().unwrap_or(self.vars),
            outer: &self.no_outer,
            nonnone: None,
            inferring: false,
            none_params: None,
        }
    }

    /// Walk a comprehension with its variables bound: what it calls is
    /// typed as the body's own calls are.
    fn comprehension(&mut self, generators: &[py::Comprehension], walk: impl FnOnce(&mut Self)) {
        let vars = self.typer().comprehension_vars(generators);
        let was = self.comp_vars.replace(vars);
        walk(self);
        self.comp_vars = was;
    }

    /// The closure an expression is a value of, if inference knows. In a
    /// nested scope only the enclosing body's variables are known, which
    /// is what a nested body captures; a name it binds itself is read as
    /// the enclosing one's, which at worst makes a closure dynamic.
    fn closure_of(&self, e: &py::Expr) -> Option<u16> {
        match self.typer().callee_ty(e) {
            Ty::Closure(k) => Some(k),
            _ => None,
        }
    }

    fn escape(&mut self, k: u16) {
        if !self.escaped.contains(&k) {
            self.escaped.push(k);
        }
    }

    /// `obj[key]` or `obj[key] = value` where `obj` is an instance: a
    /// call of `__getitem__` or `__setitem__` on its class and on every
    /// subclass overriding it; on a dynamic receiver, of any class's.
    fn item_site(&mut self, method: &str, receiver: &py::Expr, args: &[Ty]) {
        if self.opaque {
            return;
        }
        match self.typer().expr(receiver) {
            Ty::Class(k) => {
                let k = k as usize;
                let mut classes = vec![k];
                classes.extend(self.module.overriders(k, method));
                for c in classes {
                    let Some((sig, name)) = self.module.method_sig_fixed(c, method) else {
                        continue;
                    };
                    for (i, ty) in args.iter().enumerate() {
                        self.passed
                            .push((Target::Item(name.to_string()), i + 1, *ty));
                    }
                    if sig.params.len() == args.len() + 1 {
                        let mut tys = vec![sig.params[0].1];
                        tys.extend_from_slice(args);
                        self.site(name, tys);
                    }
                }
            }
            ty if (ty == Ty::Object || (ty == Ty::Unknown && self.settled))
                && self
                    .module
                    .classes
                    .iter()
                    .any(|c| c.methods.iter().any(|m| m == method)) =>
            {
                self.dynamic_methods.insert(method.to_string());
            }
            _ => {}
        }
    }

    /// A store into `target`: the `__setitem__` it calls, when the
    /// target is a subscript of an instance.
    fn store_site(&mut self, target: &py::Expr, value: Ty) {
        match target {
            py::Expr::Subscript(sub) => {
                let key = self.arg_ty(&sub.slice);
                self.item_site("__setitem__", &sub.value, &[key, value]);
            }
            py::Expr::Tuple(t) => {
                let elems = match value {
                    Ty::Tuple(k) => tuple_shape(k),
                    _ => vec![Ty::Object; t.elts.len()],
                };
                for (e, ty) in t.elts.iter().zip(elems) {
                    self.store_site(e, ty);
                }
            }
            _ => {}
        }
    }

    /// `left op right` where `left` is an instance: a call of the
    /// class's method for `op` with `right` as its one argument.
    fn operator_site(
        &mut self,
        op: py::Operator,
        left: &py::Expr,
        right: &py::Expr,
        in_place: bool,
    ) {
        if self.opaque {
            return;
        }
        let l = self.typer().expr(left);
        let r = self.typer().expr(right);
        // `op=` asks the instance for the method in place first.
        let own = |k: u16| {
            let name = in_place_dunder_name(op);
            if in_place && self.module.method_sig_fixed(k as usize, name).is_some() {
                name
            } else {
                dunder_name(op)
            }
        };
        let own = match l {
            Ty::Class(k) => own(k),
            _ => dunder_name(op),
        };
        // A number or other value on the left asks the instance on the
        // right for the reflected method; an instance of one of several
        // classes asks each.
        let (classes, method, arg) = match (l, r) {
            (Ty::Class(k), _) => (vec![k], own, right),
            (Ty::Classes(s), _) => (class_set_members(s), dunder_name(op), right),
            (l, Ty::Class(k)) if l != Ty::Object => (vec![k], reflected_dunder_name(op), left),
            (l, Ty::Classes(s)) if l != Ty::Object => {
                (class_set_members(s), reflected_dunder_name(op), left)
            }
            _ => return,
        };
        let ty = self.arg_ty(arg);
        for k in classes {
            let Some((sig, name)) = self.module.method_sig_fixed(k as usize, method) else {
                continue;
            };
            self.passed.push((Target::Item(name.to_string()), 1, ty));
            if sig.params.len() == 2 {
                let this = sig.params[0].1;
                self.site(name, vec![this, ty]);
            }
        }
    }

    /// `left op right` for one comparison: an ordering or equality on
    /// an instance calls its class's method with `right`, `!=` falling
    /// back to `__eq__`; `in` on an instance calls `__contains__` with
    /// `left`. Recorded as a site only; these methods keep dynamic
    /// parameters, see [`boxed_entry`].
    fn compare_site(&mut self, op: py::CmpOp, left: &py::Expr, right: &py::Expr) {
        let (method, receiver, arg) = match op {
            py::CmpOp::In | py::CmpOp::NotIn => ("__contains__", right, left),
            py::CmpOp::Eq => ("__eq__", left, right),
            py::CmpOp::NotEq => ("__ne__", left, right),
            py::CmpOp::Lt => ("__lt__", left, right),
            py::CmpOp::LtE => ("__le__", left, right),
            py::CmpOp::Gt => ("__gt__", left, right),
            py::CmpOp::GtE => ("__ge__", left, right),
            py::CmpOp::Is | py::CmpOp::IsNot => return,
        };
        let Ty::Class(k) = self.typer().expr(receiver) else {
            return;
        };
        let found = match self.module.method_sig_fixed(k as usize, method) {
            None if op == py::CmpOp::NotEq => self.module.method_sig_fixed(k as usize, "__eq__"),
            found => found,
        };
        let Some((sig, name)) = found else {
            return;
        };
        if sig.params.len() == 2 {
            let this = sig.params[0].1;
            let ty = self.arg_ty(arg);
            self.passed.push((Target::Item(name.to_string()), 1, ty));
            self.site(name, vec![this, ty]);
        }
    }

    /// Record what a call passes to each parameter from `first` on. A
    /// parameter left out takes its default; a call that cannot be
    /// matched to the parameters makes them all dynamic.
    fn record(
        &mut self,
        callee: Target,
        first: usize,
        args: &[py::Expr],
        keywords: &[py::Keyword],
    ) {
        // Only the parameters' names, number and defaults are read here,
        // and the receiver's declared type: nothing inference changes.
        let sig = match &callee {
            Target::Item(name) => self.module.funcs[name].clone(),
            Target::Closure(k) => match self.module.closures.borrow().get(*k as usize) {
                Some(c) => c.sig.clone(),
                None => return,
            },
        };
        let n = sig.params.len();
        let Some(mut tys) =
            call_types(self.module, &sig, first, args, keywords, |e| self.arg_ty(e))
        else {
            // A starred value not typed yet is spread once it is.
            if args
                .iter()
                .any(|a| matches!(a, py::Expr::Starred(s) if self.arg_ty(&s.value) == Ty::Unknown))
            {
                return;
            }
            for i in first..n {
                self.passed.push((callee.clone(), i, Ty::Object));
            }
            return;
        };
        for (i, ty) in tys.iter().enumerate().skip(first) {
            // Missing with no default: the call fails before the
            // function runs.
            if *ty != Ty::Unknown {
                self.passed.push((callee.clone(), i, *ty));
            }
        }
        // A receiver the call does not pass is as the method declares it.
        for (slot, (_, declared)) in tys.iter_mut().zip(&sig.params).take(first) {
            *slot = *declared;
        }
        if let Target::Item(name) = callee {
            self.site(&name, tys);
        }
    }

    /// A call of an item with every argument typed: a signature an
    /// instance may be made for.
    fn site(&mut self, name: &str, tys: Vec<Ty>) {
        let Some(sites) = self.sites.as_deref_mut() else {
            return;
        };
        if self.opaque || tys.contains(&Ty::Unknown) {
            return;
        }
        sites.push((name.to_string(), tys));
    }
}

impl<'ast> ruff_python_ast::visitor::Visitor<'ast> for Calls<'_> {
    fn visit_stmt(&mut self, stmt: &'ast py::Stmt) {
        use ruff_python_ast::visitor::walk_stmt;
        match stmt {
            // Defaults are evaluated where the function is defined.
            py::Stmt::FunctionDef(f) => {
                for p in f.parameters.iter_non_variadic_params() {
                    if let Some(d) = &p.default {
                        self.visit_expr(d);
                    }
                }
                self.nested(|c| c.visit_body(&f.body));
            }
            // A module class's methods are items, visited as such; only
            // what its body declares is evaluated here.
            py::Stmt::ClassDef(c) if self.module.class_index.contains_key(c.name.as_str()) => {
                for s in &c.body {
                    match s {
                        py::Stmt::Assign(a) => self.visit_expr(&a.value),
                        py::Stmt::AnnAssign(a) => {
                            if let Some(v) = &a.value {
                                self.visit_expr(v);
                            }
                        }
                        _ => {}
                    }
                }
            }
            py::Stmt::ClassDef(c) => self.nested(|v| v.visit_body(&c.body)),
            // A branch whose test the types decide against calls nothing.
            py::Stmt::If(i) if !self.opaque => {
                let mut tests = vec![(Some(&*i.test), &i.body)];
                tests.extend(
                    i.elif_else_clauses
                        .iter()
                        .map(|clause| (clause.test.as_ref(), &clause.body)),
                );
                for (test, body) in tests {
                    let known =
                        test.and_then(|t| static_isinstance(self.module, t, |e| self.arg_ty(e)));
                    if let Some(t) = test {
                        self.visit_expr(t);
                    }
                    match known {
                        Some(false) => continue,
                        Some(true) => {
                            self.visit_body(body);
                            break;
                        }
                        None => self.visit_body(body),
                    }
                }
            }
            // `raise C`: the class is called with nothing.
            py::Stmt::Raise(r) => {
                if let Some(py::Expr::Name(n)) = r.exc.as_deref()
                    && let Some(&k) = self.module.class_index.get(n.id.as_str())
                    && let Some((_, name)) = self.module.method_sig_fixed(k, "__init__")
                {
                    self.record(Target::Item(name.to_string()), 1, &[], &[]);
                }
                walk_stmt(self, stmt);
            }
            py::Stmt::AugAssign(a) => {
                self.operator_site(a.op, &a.target, &a.value, true);
                if !self.opaque {
                    let value = self.arg_ty(&a.target);
                    self.store_site(&a.target, value);
                }
                walk_stmt(self, stmt);
            }
            py::Stmt::Assign(a)
                if a.targets.iter().any(|t| !matches!(t, py::Expr::Name(_))) && !self.opaque =>
            {
                let value = self.arg_ty(&a.value);
                for t in &a.targets {
                    self.store_site(t, value);
                }
                walk_stmt(self, stmt);
            }
            // A closure bound to a name, or returned, is still in view.
            py::Stmt::Assign(a) if a.targets.iter().all(|t| matches!(t, py::Expr::Name(_))) => {
                self.allow_closure = true;
                self.visit_expr(&a.value);
            }
            py::Stmt::AnnAssign(a) if matches!(&*a.target, py::Expr::Name(_)) => {
                if let Some(v) = &a.value {
                    self.allow_closure = true;
                    self.visit_expr(v);
                }
            }
            py::Stmt::Return(r) => {
                if let Some(v) = &r.value {
                    self.allow_closure = true;
                    self.visit_expr(v);
                }
            }
            _ => walk_stmt(self, stmt),
        }
    }

    fn visit_expr(&mut self, expr: &'ast py::Expr) {
        use ruff_python_ast::visitor::walk_expr;
        if !self.opaque && crate::records::any() {
            self.record_edges(expr);
        }
        // A closure value anywhere but a callee, a binding or a return
        // has left the inference's sight.
        let allowed = std::mem::take(&mut self.allow_closure);
        if !allowed && let Some(k) = self.closure_of(expr) {
            self.escape(k);
        }
        // An operator on an instance passes the right operand to the
        // class's method for it; a subscript passes the key.
        if let py::Expr::BinOp(b) = expr {
            self.operator_site(b.op, &b.left, &b.right, false);
        }
        if let py::Expr::Subscript(sub) = expr
            && !self.opaque
        {
            let key = self.arg_ty(&sub.slice);
            self.item_site("__getitem__", &sub.value, &[key]);
        }
        if let py::Expr::Compare(cmp) = expr
            && !self.opaque
            && self.sites.is_some()
        {
            let mut left = &*cmp.left;
            for (op, right) in cmp.ops.iter().zip(cmp.comparators.iter()) {
                self.compare_site(*op, left, right);
                left = right;
            }
        }
        match expr {
            py::Expr::Call(c) => {
                if let Some((target, first)) = self.callee(&c.func) {
                    self.record(target, first, &c.arguments.args, &c.arguments.keywords);
                }
                // A method of an instance of one of several classes is
                // called on any of them.
                if let py::Expr::Attribute(a) = &*c.func
                    && !self.opaque
                    && let Ty::Classes(s) = self.arg_ty(&a.value)
                {
                    for k in class_set_members(s) {
                        if let Some((_, name)) =
                            self.module.method_sig_fixed(k as usize, a.attr.as_str())
                        {
                            self.record(
                                Target::Item(name.to_string()),
                                1,
                                &c.arguments.args,
                                &c.arguments.keywords,
                            );
                        }
                    }
                }
                // A call through a set of functions passes its arguments
                // to each.
                if let py::Expr::Name(_) = &*c.func
                    && let Ty::Funcs(k) = self.typer().callee_ty(&c.func)
                {
                    for member in func_set_members(k) {
                        let name = self.module.items_by_index[member as usize].clone();
                        self.record(
                            Target::Item(name),
                            0,
                            &c.arguments.args,
                            &c.arguments.keywords,
                        );
                    }
                }
                if let py::Expr::Attribute(a) = &*c.func
                    && !is_super_call(&a.value)
                    && !self.opaque
                    && self.typer().class_named(&a.value).is_none()
                {
                    match self.arg_ty(&a.value) {
                        Ty::Class(k) => {
                            for sub in self.module.overriders(k as usize, a.attr.as_str()) {
                                if let Some((_, name)) =
                                    self.module.method_sig_fixed(sub, a.attr.as_str())
                                {
                                    self.record(
                                        Target::Item(name.to_string()),
                                        1,
                                        &c.arguments.args,
                                        &c.arguments.keywords,
                                    );
                                }
                            }
                        }
                        // Not an instance of a known class: any
                        // method of the name may be reached with
                        // whatever this passes.
                        ty if (ty == Ty::Object || (ty == Ty::Unknown && self.settled))
                            && self
                                .module
                                .classes
                                .iter()
                                .any(|c| c.methods.iter().any(|m| m == a.attr.as_str())) =>
                        {
                            self.dynamic_methods.insert(a.attr.to_string());
                        }
                        _ => {}
                    }
                }
                self.allow_closure = true;
                self.visit_expr(&c.func);
                for a in &c.arguments.args {
                    self.visit_expr(a);
                }
                for k in &c.arguments.keywords {
                    self.visit_expr(&k.value);
                }
            }
            py::Expr::Lambda(l) => {
                if let Some(params) = &l.parameters {
                    for p in params.iter_non_variadic_params() {
                        if let Some(d) = &p.default {
                            self.visit_expr(d);
                        }
                    }
                }
                self.nested(|c| {
                    c.allow_closure = true;
                    c.visit_expr(&l.body);
                });
            }
            // A comprehension's own variables are bound from its
            // iterables for the walk of it.
            py::Expr::ListComp(py::ExprListComp { generators, .. })
            | py::Expr::SetComp(py::ExprSetComp { generators, .. })
            | py::Expr::DictComp(py::ExprDictComp { generators, .. })
            | py::Expr::Generator(py::ExprGenerator { generators, .. }) => {
                self.comprehension(generators, |c| walk_expr(c, expr))
            }
            _ => walk_expr(self, expr),
        }
    }
}

/// Name each method body of `items` for [`in_body`], and find the
/// methods called by their class or through `super()` in `items` and
/// `entry`.
fn note_methods(module: &Module, items: &[Item<'_>], entry: &[py::Stmt]) {
    use ruff_python_ast::visitor::{Visitor, walk_expr};
    struct Explicit<'m> {
        module: &'m Module,
        found: HashSet<String>,
    }
    impl<'a> Visitor<'a> for Explicit<'_> {
        fn visit_expr(&mut self, expr: &'a py::Expr) {
            if let py::Expr::Attribute(a) = expr {
                let by_super = matches!(&*a.value, py::Expr::Call(c)
                    if matches!(&*c.func, py::Expr::Name(n) if n.id.as_str() == "super"));
                if by_super || self.module.class_of_expr(&a.value).is_some() {
                    self.found.insert(a.attr.to_string());
                }
            }
            walk_expr(self, expr);
        }
    }
    let mut bodies = HashMap::default();
    let mut explicit = Explicit {
        module,
        found: HashSet::default(),
    };
    for item in items {
        for s in &item.def.body {
            explicit.visit_stmt(s);
        }
        let (Some(k), Some(first)) = (
            item.class,
            item.def.parameters.iter_non_variadic_params().next(),
        ) else {
            continue;
        };
        if item.def.body.is_empty() {
            continue;
        }
        bodies.insert(
            item.def.body.as_ptr() as usize,
            (
                first.parameter.name.to_string(),
                k,
                item.def.name.to_string(),
            ),
        );
    }
    for s in entry {
        explicit.visit_stmt(s);
    }
    METHOD_BODIES.with(|m| *m.borrow_mut() = bodies);
    EXPLICIT_METHODS.with(|e| *e.borrow_mut() = explicit.found);
}

/// Run `f` reading `body`: where it is a method's, that method's
/// receiver is typed by the classes that reach it (see
/// [`Module::receiver_set`]).
pub(crate) fn in_body<R>(body: &[py::Stmt], f: impl FnOnce() -> R) -> R {
    let this = METHOD_BODIES.with(|m| m.borrow().get(&(body.as_ptr() as usize)).cloned());
    let before = EXACT_SELF.with(|e| e.replace(this));
    let out = f();
    EXACT_SELF.with(|e| *e.borrow_mut() = before);
    out
}

/// Join `ty` into the per-class type of field `name` for each class of
/// `set`. Whether anything changed.
fn widen_by_class(module: &mut Module, set: &[usize], name: &str, ty: Ty) -> bool {
    let mut changed = false;
    for &c in set {
        let Some(current) = module.field_by_class.of(name).get(c) else {
            module.field_by_class.insert(c, name, ty);
            changed = true;
            continue;
        };
        let joined = match (current.mask(), ty.mask()) {
            (Some(_), Some(_)) => current.join_num(ty),
            _ if current.join_maybe_tuple(ty).is_some() => current.join_num(ty),
            _ => current
                .join_nullable(ty)
                .unwrap_or_else(|| module.join_classes(current, ty)),
        };
        if joined != current {
            module.field_by_class.insert(c, name, joined);
            changed = true;
        }
    }
    if changed {
        deps::wrote(Dep::FieldByClass(deps::name_key(name)));
    }
    changed
}

/// Lay each class out as its base's fields followed by its own, so an
/// instance reads correctly through a base-typed reference. Bases come
/// before their subclasses in the list.
pub(crate) fn normalize_layouts(classes: &mut [ClassInfo]) {
    for c in 0..classes.len() {
        let Some(b) = classes[c].base else {
            continue;
        };
        let mut fields = classes[b].fields.clone();
        for (name, ty) in std::mem::take(&mut classes[c].fields) {
            match fields.iter_mut().find(|(f, _)| *f == name) {
                Some(slot) => slot.1 = slot.1.join(ty),
                None => fields.push((name, ty)),
            }
        }
        classes[c].fields = fields;
    }
}

/// Join `ty` into field `name` of class `k` and of every subclass, adding
/// the field where it is new. Returns whether anything changed.
fn widen_field(classes: &mut [ClassInfo], k: usize, name: &str, ty: Ty) -> bool {
    // A field an ancestor declares is the ancestor's: its layout, and
    // every class deriving from it, must agree on the field's type, or
    // the ancestor's methods read the wrong width through a subclass
    // instance.
    let mut k = k;
    while let Some(base) = classes[k].base {
        if classes[base].fields.iter().any(|(f, _)| f == name) {
            k = base;
        } else {
            break;
        }
    }
    let mut changed = false;
    // A class's descendants follow it.
    let targets = k..k + classes[k].descendants.max(1);
    // Two instance types join to the nearest class both derive from.
    let join = |classes: &[ClassInfo], a: Ty, b: Ty| -> Ty {
        if let (Ty::Class(x), Ty::Class(y)) = (a, b) {
            let mut at = Some(x as usize);
            while let Some(c) = at {
                let mut y_at = Some(y as usize);
                while let Some(yc) = y_at {
                    if yc == c {
                        return Ty::Class(c as u16);
                    }
                    y_at = classes[yc].base;
                }
                at = classes[c].base;
            }
        }
        let joined = a.join_nullable(b).unwrap_or_else(|| a.join_num(b));
        // Kinds held by address share the slot's storage; the classes
        // storing each read it typed through their own receivers.
        if by_address(a) && by_address(b) && !by_address(joined) {
            return Ty::List(Elem::Object);
        }
        joined
    };
    for c in targets {
        match classes[c].fields.iter().position(|(f, _)| f == name) {
            Some(i) => {
                let joined = join(classes, classes[c].fields[i].1, ty);
                if joined != classes[c].fields[i].1 {
                    classes[c].fields[i].1 = joined;
                    deps::wrote(Dep::Field(c, deps::name_key(name)));
                    deps::wrote(Dep::Class(c));
                    changed = true;
                }
            }
            None => {
                classes[c].fields.push((Name::new(name), ty));
                deps::wrote(Dep::Field(c, deps::name_key(name)));
                deps::wrote(Dep::Class(c));
                changed = true;
            }
        }
    }
    changed
}

/// Infer one body's locals: parameters as declared, every other name
/// the join of what is assigned to it, iterated until stable. A name
/// nothing decides is dynamic.
pub(crate) fn infer_locals(module: &Module, sig: &Sig, body: &[py::Stmt]) -> Locals {
    infer_locals_seeded(module, sig, body, &HashMap::default())
}

/// [`infer_locals`] for the entry body, whose statements come from
/// several files: `files` names each top-level statement's.
pub(crate) fn infer_locals_entry(
    module: &Module,
    sig: &Sig,
    body: &[py::Stmt],
    files: &[u32],
) -> Locals {
    infer_locals_with(module, sig, body, &HashMap::default(), files, true, true)
}

/// [`infer_locals`] leaving what is undecided undecided, for the
/// module-wide fixed point: a value another function has yet to type
/// must not settle as dynamic here and poison every join it reaches.
pub(crate) fn infer_locals_open(
    module: &Module,
    sig: &Sig,
    body: &[py::Stmt],
    files: &[u32],
    entry: bool,
) -> Locals {
    infer_locals_with(module, sig, body, &HashMap::default(), files, false, entry)
}

/// Whatever inference left undecided is dynamic.
fn settle(locals: &mut Locals) {
    for ty in locals.vars.values_mut() {
        *ty = ty.settled();
    }
}

/// [`infer_locals`] with the variables captured from an enclosing scope
/// already typed. A captured variable a nested body assigns under
/// `nonlocal` takes the join of both scopes' assignments.
pub(crate) fn infer_locals_seeded(
    module: &Module,
    sig: &Sig,
    body: &[py::Stmt],
    seeds: &HashMap<String, Ty>,
) -> Locals {
    infer_locals_with(module, sig, body, seeds, &[], true, false)
}

/// `files` names the file of each top-level statement where the body
/// spans several, so a lambda or nested def is looked up in the right
/// one; empty for a body from one file.
fn infer_locals_with(
    module: &Module,
    sig: &Sig,
    body: &[py::Stmt],
    seeds: &HashMap<String, Ty>,
    files: &[u32],
    settled: bool,
    entry: bool,
) -> Locals {
    in_body(body, || {
        infer_locals_in(module, sig, body, seeds, files, settled, entry)
    })
}

fn infer_locals_in(
    module: &Module,
    sig: &Sig,
    body: &[py::Stmt],
    seeds: &HashMap<String, Ty>,
    files: &[u32],
    settled: bool,
    entry: bool,
) -> Locals {
    let mut locals = Locals::default();
    for (name, ty) in seeds {
        locals.vars.insert(name.clone(), *ty);
    }
    for (name, ty) in &sig.params {
        locals.vars.insert(name.clone(), *ty);
    }
    let scope = crate::scope::Scope::shared(body);
    for name in &scope.globals {
        locals.global_writes.insert(name.clone(), Ty::Unknown);
    }
    // The module body's variables that functions write are the module's
    // globals: what the body reads of them is the join of every write,
    // not its own last assignment.
    if entry {
        for name in module.globals.keys() {
            locals.global_writes.insert(name.clone(), Ty::Unknown);
        }
    }
    if !module.class_attrs.is_empty() {
        for (k, name) in class_attr_writes(&module.class_index, body) {
            if let Some(attr) = module.shared_attr(k, &name) {
                locals
                    .global_writes
                    .insert(attr.global.clone(), Ty::Unknown);
            }
        }
    }
    for name in &scope.nonlocals {
        locals.nonlocal_writes.insert(name.clone(), Ty::Unknown);
        locals.vars.remove(name);
    }
    let facts = BodyFacts::shared(body, &scope);
    let fills = list_sites(
        module,
        body,
        &locals.vars,
        facts.unkinded_but(&sig.params, seeds),
        true,
    );
    locals.narrowed = asserted_classes(body, &module.class_index);
    let none_params = none_params(sig, &scope);
    for _ in 0..8 {
        let before = locals.clone();
        // The result is decided afresh each round, from the types known
        // now, as an unkinded list is.
        locals.ret = Ty::Unknown;
        locals.yields = Ty::Unknown;
        locals.returns = false;
        locals.returns_empty = false;
        locals.returns_other = false;
        let mut walker = Walker {
            module,
            locals: &mut locals,
            params: &sig.params,
            seeds,
            shared: &facts.captured,
            fills: &fills,
            nonnone: HashSet::default(),
            none_params: &none_params,
            bound: &scope.bound,
            fresh_value: false,
        };
        for (i, s) in body.iter().enumerate() {
            match files.get(i) {
                Some(&file) => in_file(file, || walker.stmt(s)),
                None => walker.stmt(s),
            }
        }
        // What nested bodies assign to this body's variables.
        for (_, child) in &scope.children {
            if child.nonlocals.is_empty() {
                continue;
            }
            for (name, ty) in child_nonlocal_writes(module, body, &locals.vars) {
                if let Some(own) = locals.vars.get_mut(&name) {
                    *own = own.join(ty);
                }
            }
        }
        if locals.vars == before.vars
            && locals.ret == before.ret
            && locals.yields == before.yields
            && locals.global_writes == before.global_writes
            && locals.nonlocal_writes == before.nonlocal_writes
            && locals.widened_globals == before.widened_globals
            && locals.held_number_lists == before.held_number_lists
        {
            break;
        }
    }
    // `return []` is a list of the kind the other returns give, or of
    // dynamic values beside anything else.
    if locals.returns_empty {
        locals.ret = match locals.ret {
            Ty::List(_) => locals.ret,
            Ty::Unknown if settled || !locals.returns_other => Ty::List(Elem::Object),
            Ty::Unknown => Ty::Unknown,
            other => other.join(Ty::List(Elem::Object)),
        };
    }
    // A body control can fall off the end of returns None there too.
    if locals.returns && !terminates(body) {
        locals.ret = locals.ret.join_num(Ty::None);
    }
    if facts.changes_fields {
        locals.dynamic_field_stores = dynamic_field_stores(
            &Typer {
                module,
                vars: &locals.vars,
                outer: seeds,
                nonnone: None,
                inferring: false,
                none_params: None,
            },
            body,
        );
    }
    if settled {
        settle(&mut locals);
    }
    locals
}

/// The methods that change the list, dict or set they are called on.
const CONTAINER_CHANGERS: &[&str] = &[
    "append",
    "insert",
    "extend",
    "pop",
    "remove",
    "clear",
    "sort",
    "reverse",
    "__setitem__",
    "__delitem__",
    "__iadd__",
    "add",
    "discard",
    "update",
    "setdefault",
    "popitem",
    "difference_update",
    "intersection_update",
    "symmetric_difference_update",
];

/// The fields whose list, dict or set `body` changes through a receiver
/// of no known class: an element or slice stored or deleted
/// (`o.cells[0] = v`), or a method that changes one called
/// (`o.cells.append(v)`), with whether the receiver is still untyped.
/// Such a store may put anything in any class's field of that name, so
/// none of them holds its values typed (see [`Module::denest`]); a
/// store through a known class is checked against the field's kind
/// where it is made. Nested bodies are read with this body's names,
/// their own as dynamic.
pub(crate) fn dynamic_field_stores(typer: &Typer<'_>, body: &[py::Stmt]) -> Vec<FieldStore> {
    use ruff_python_ast::visitor::{Visitor, walk_expr, walk_stmt};
    struct Stores<'t, 'm> {
        typer: &'t Typer<'m>,
        out: Vec<FieldStore>,
        /// The receiver parameter of each method being read, innermost
        /// last.
        receivers: Vec<String>,
        /// Whether the class whose methods are being read is alone in
        /// its hierarchy, innermost last.
        alone: Vec<bool>,
        /// The classes of that name, and the method being read.
        classes: Vec<Vec<usize>>,
        methods: Vec<String>,
    }
    impl Stores<'_, '_> {
        /// `o.f` for `o` of no known class.
        fn through_unknown(&mut self, e: &py::Expr) {
            if let py::Expr::Attribute(a) = e {
                let untyped = match self.typer.expr(&a.value) {
                    Ty::Object => false,
                    Ty::Unknown => true,
                    _ => return,
                };
                let own = matches!(&*a.value, py::Expr::Name(n)
                    if self.receivers.last().is_some_and(|r| r == n.id.as_str()));
                // A method's own receiver in a class with no base and no
                // subclass is an instance of that class, whose field the
                // method's own inference types.
                if own && self.alone.last() == Some(&true) {
                    return;
                }
                // Likewise where only one class reaches the method: its
                // receiver reads that class's own field.
                if own
                    && let (Some(ks), Some(m)) = (self.classes.last(), self.methods.last())
                    && !ks.is_empty()
                    && ks
                        .iter()
                        .all(|&k| self.typer.module.self_set(k, m).len() == 1)
                {
                    return;
                }
                self.out.push(FieldStore {
                    field: a.attr.to_string(),
                    untyped,
                    own,
                });
            }
        }
        fn target(&mut self, t: &py::Expr) {
            match t {
                py::Expr::Subscript(sub) => self.through_unknown(&sub.value),
                py::Expr::Tuple(tuple) => tuple.elts.iter().for_each(|e| self.target(e)),
                py::Expr::List(list) => list.elts.iter().for_each(|e| self.target(e)),
                py::Expr::Starred(s) => self.target(&s.value),
                _ => {}
            }
        }
    }
    impl<'a> Visitor<'a> for Stores<'_, '_> {
        fn visit_stmt(&mut self, stmt: &'a py::Stmt) {
            match stmt {
                // A class's methods, each with its receiver named.
                py::Stmt::ClassDef(c) => {
                    let named = |name: &str| {
                        name == c.name.as_str()
                            || name
                                .rsplit_once('$')
                                .is_some_and(|(_, last)| last == c.name.as_str())
                    };
                    let mut found = self
                        .typer
                        .module
                        .classes
                        .iter()
                        .filter(|class| named(&class.name))
                        .peekable();
                    let ks: Vec<usize> = self
                        .typer
                        .module
                        .classes
                        .iter()
                        .enumerate()
                        .filter(|(_, class)| named(&class.name))
                        .map(|(k, _)| k)
                        .collect();
                    let alone = found.peek().is_some()
                        && found.all(|class| class.base.is_none() && class.descendants == 1);
                    self.alone.push(alone);
                    self.classes.push(ks);
                    for s in &c.body {
                        if let py::Stmt::FunctionDef(f) = s {
                            let receiver = f
                                .parameters
                                .posonlyargs
                                .iter()
                                .chain(&f.parameters.args)
                                .next()
                                .map(|p| p.parameter.name.to_string())
                                .unwrap_or_default();
                            self.receivers.push(receiver);
                            self.methods.push(f.name.to_string());
                            for s in &f.body {
                                self.visit_stmt(s);
                            }
                            self.methods.pop();
                            self.receivers.pop();
                        } else {
                            self.visit_stmt(s);
                        }
                    }
                    self.alone.pop();
                    self.classes.pop();
                    return;
                }
                // A nested function has a receiver of its own, or none.
                py::Stmt::FunctionDef(f) => {
                    self.receivers.push(String::new());
                    for s in &f.body {
                        self.visit_stmt(s);
                    }
                    self.receivers.pop();
                    return;
                }
                py::Stmt::Assign(a) => a.targets.iter().for_each(|t| self.target(t)),
                py::Stmt::AugAssign(a) => self.target(&a.target),
                py::Stmt::AnnAssign(a) => self.target(&a.target),
                py::Stmt::Delete(d) => d.targets.iter().for_each(|t| self.target(t)),
                py::Stmt::For(f) => self.target(&f.target),
                _ => {}
            }
            walk_stmt(self, stmt);
        }
        fn visit_expr(&mut self, expr: &'a py::Expr) {
            if let py::Expr::Call(c) = expr
                && let py::Expr::Attribute(m) = &*c.func
                && CONTAINER_CHANGERS.contains(&m.attr.as_str())
            {
                self.through_unknown(&m.value);
            }
            walk_expr(self, expr);
        }
    }
    let mut stores = Stores {
        typer,
        out: Vec::new(),
        receivers: Vec::new(),
        alone: Vec::new(),
        classes: Vec::new(),
        methods: Vec::new(),
    };
    for s in body {
        stores.visit_stmt(s);
    }
    stores.out.sort();
    stores.out.dedup();
    stores.out
}

/// An expression that makes a new list no name holds yet: a literal, a
/// comprehension, a slice, a concatenation, or `list(...)`/`sorted(...)`.
pub(crate) fn fresh_list(e: &py::Expr) -> bool {
    match e {
        py::Expr::List(_) | py::Expr::ListComp(_) => true,
        py::Expr::Subscript(s) => matches!(&*s.slice, py::Expr::Slice(_)),
        py::Expr::BinOp(b) => matches!(b.op, py::Operator::Add | py::Operator::Mult),
        py::Expr::Call(c) => is_name(&c.func, "list") || is_name(&c.func, "sorted"),
        _ => false,
    }
}

pub(crate) fn is_empty_list(e: &py::Expr) -> bool {
    matches!(e, py::Expr::List(l) if l.elts.is_empty())
}

/// `[]`, `[None]`, `[None] * n` or `n * [None]`: a list literal that says nothing
/// about its elements' kind, which is then the kind of what the body
/// puts in. `[None]` counts as one write of None, which any instance
/// kind admits. Says the count of Nones to build.
pub(crate) fn unkinded_list(e: &py::Expr) -> Option<Option<&py::Expr>> {
    let nones = |l: &py::ExprList| l.elts.iter().all(|e| matches!(e, py::Expr::NoneLiteral(_)));
    match e {
        py::Expr::List(l) if l.elts.is_empty() => Some(None),
        py::Expr::List(l) if l.elts.len() == 1 && nones(l) => Some(None),
        py::Expr::BinOp(b) if b.op == py::Operator::Mult => match (&*b.left, &*b.right) {
            (py::Expr::List(l), n) | (n, py::Expr::List(l)) if l.elts.len() == 1 && nones(l) => {
                Some(Some(n))
            }
            _ => None,
        },
        _ => None,
    }
}

/// How a body uses a list bound to one of its names, collected once
/// from the syntax; what is written in is typed as inference goes.
#[derive(Debug, Default)]
pub(crate) struct ListSites<'ast> {
    /// The list may be kept, aliased, passed to something with no facts,
    /// or written with something not accounted for: its kind is not
    /// this body's to decide.
    pub(crate) kept: bool,
    /// The expressions whose values are put in as elements.
    pub(crate) elements: Vec<&'ast py::Expr>,
    /// The expressions whose elements are put in.
    pub(crate) sequences: Vec<&'ast py::Expr>,
    /// Whether a literal `[None]` seeded it.
    pub(crate) none: bool,
    /// Functions of the module it is passed to, with the parameter's
    /// position; what they write in is what their facts say.
    pub(crate) passed_to: Vec<(String, usize)>,
    /// Written through a receiver not yet typed: nothing can be decided
    /// this round.
    pub(crate) undecided: bool,
}

/// What a function does with a parameter, for callers typing the list
/// they pass; see [`Module::list_params`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ListFact {
    /// Kept, aliased, or written with what cannot be accounted for.
    Kept,
    /// Only read.
    Reads,
    /// Written with elements of this type; `Unknown` while the writes
    /// are not yet typed.
    Writes(Ty),
}

/// The key a class's field goes by among list sites.
pub(crate) fn field_key(class: usize, field: &str) -> String {
    format!("{class}#{field}")
}

/// The uses of each of `names`, list-typed variables of `body`. A read
/// is an index, a slice, an iteration, a measure, a join, a membership
/// test, a truth test, or a call of one of the reading methods; a write
/// is `append`, `insert`, `extend`, `+=`, an element or slice store, or
/// a pass to a function of the module. Anything else, in the body or a
/// nested one, keeps the list. Returning a name is a read when
/// `returns_read`: a local built here leaves as the list it was decided
/// to be, while a parameter or a field returned whole is an alias the
/// caller may write through.
pub(crate) fn list_sites<'ast>(
    module: &Module,
    body: &'ast [py::Stmt],
    vars: &HashMap<String, Ty>,
    names: Vec<String>,
    returns_read: bool,
) -> HashMap<String, ListSites<'ast>> {
    // Nothing followed, nothing found.
    if names.is_empty() {
        return HashMap::default();
    }
    // Sites are typed before the body binds its locals: a record's
    // fields are typed by the walk that does.
    let _quiet = crate::records::Quiet::new();
    use ruff_python_ast::visitor::{Visitor, walk_expr, walk_stmt};
    struct Uses<'a, 'm, 'ast> {
        module: &'m Module,
        typer: Typer<'m>,
        sites: HashMap<String, ListSites<'ast>>,
        /// The field names among the followed keys: an attribute named
        /// otherwise is no candidate whatever its receiver's type.
        fields: HashSet<String>,
        /// Whether the current expression is one of the allowed uses.
        allowed: &'a std::cell::Cell<bool>,
        returns_read: bool,
        /// Locals bound to a followed field, `cc = v.constraints`: their
        /// uses are the field's.
        aliases: HashMap<String, String>,
    }
    impl<'ast> Uses<'_, '_, 'ast> {
        fn site(&mut self, name: &str) -> &mut ListSites<'ast> {
            self.sites.get_mut(name).expect("a name being followed")
        }
        fn drop_name(&mut self, name: &str) {
            self.site(name).kept = true;
        }
        /// The followed fields of this name, when an attribute store
        /// goes through a receiver whose class is not known: every one
        /// of them may be the receiver's.
        fn fields_named(&self, e: &py::Expr) -> Vec<(String, bool)> {
            let py::Expr::Attribute(a) = e else {
                return Vec::new();
            };
            if !self.fields.contains(a.attr.as_str()) {
                return Vec::new();
            }
            let receiver = self.typer.expr(&a.value);
            if !matches!(receiver, Ty::Unknown | Ty::Object) {
                return Vec::new();
            }
            let suffix = format!("#{}", a.attr.as_str());
            self.sites
                .keys()
                .filter(|k| k.ends_with(&suffix))
                .map(|k| (k.clone(), receiver == Ty::Unknown))
                .collect()
        }

        /// The key of a followed list: a name, or a field of an
        /// instance whose class is known.
        fn is_candidate(&self, e: &py::Expr) -> Option<String> {
            match e {
                py::Expr::Name(n) if self.sites.contains_key(n.id.as_str()) => {
                    Some(n.id.to_string())
                }
                py::Expr::Name(n) => self.aliases.get(n.id.as_str()).cloned(),
                py::Expr::Attribute(a) => {
                    if !self.fields.contains(a.attr.as_str()) {
                        return None;
                    }
                    let Ty::Class(k) = self.typer.expr(&a.value) else {
                        return None;
                    };
                    let key = field_key(k as usize, a.attr.as_str());
                    self.sites.contains_key(&key).then_some(key)
                }
                _ => None,
            }
        }
    }
    const READS: &[&str] = &[
        "pop", "sort", "reverse", "clear", "copy", "index", "count", "remove",
    ];
    const READERS: &[&str] = &[
        "len",
        "sorted",
        "reversed",
        "enumerate",
        "list",
        "tuple",
        "set",
        "sum",
        "min",
        "max",
        "str",
        "repr",
        "print",
        "bool",
        "any",
        "all",
    ];
    impl<'ast> Visitor<'ast> for Uses<'_, '_, 'ast> {
        fn visit_stmt(&mut self, stmt: &'ast py::Stmt) {
            match stmt {
                // A local bound to a followed field once is another name
                // for the field.
                py::Stmt::Assign(a)
                    if let [py::Expr::Name(n)] = a.targets.as_slice()
                        && !self.sites.contains_key(n.id.as_str())
                        && !self.aliases.contains_key(n.id.as_str())
                        && let py::Expr::Attribute(_) = &*a.value
                        && let Some(key) = self.is_candidate(&a.value) =>
                {
                    self.aliases.insert(n.id.to_string(), key);
                    if let py::Expr::Attribute(attr) = &*a.value {
                        self.visit_expr(&attr.value);
                    }
                }
                py::Stmt::Assign(a) => {
                    for t in &a.targets {
                        if let Some(name) = self.is_candidate(t) {
                            match unkinded_list(&a.value) {
                                None => self.drop_name(&name),
                                Some(count) => {
                                    if !is_empty_list(&a.value) {
                                        self.site(&name).none = true;
                                    }
                                    if let Some(n) = count {
                                        self.visit_expr(n);
                                    }
                                }
                            }
                            continue;
                        }
                        // `xs[i] = v` writes an element; `xs[a:b] = ys`
                        // writes ys's elements.
                        if let py::Expr::Subscript(sub) = t {
                            for (key, unknown) in self.fields_named(&sub.value) {
                                let site = self.site(&key);
                                if unknown {
                                    site.undecided = true;
                                } else if matches!(&*sub.slice, py::Expr::Slice(_)) {
                                    site.sequences.push(&a.value);
                                } else {
                                    site.elements.push(&a.value);
                                }
                            }
                            if let Some(name) = self.is_candidate(&sub.value) {
                                if matches!(&*sub.slice, py::Expr::Slice(_)) {
                                    self.site(&name).sequences.push(&a.value);
                                } else {
                                    self.site(&name).elements.push(&a.value);
                                }
                                self.visit_expr(&sub.slice);
                                self.visit_expr(&a.value);
                                return;
                            }
                        }
                    }
                    // `self.f = xs` stores the list in a field of a known
                    // class: the field takes the list's kind, as a caller
                    // takes a returned list's, and what is written into
                    // it later is checked against that kind.
                    if let [py::Expr::Attribute(attr)] = a.targets.as_slice()
                        && let py::Expr::Name(_) = &*a.value
                        && self.is_candidate(&a.value).is_some()
                        && matches!(self.typer.expr(&attr.value), Ty::Class(_))
                    {
                        self.visit_expr(&attr.value);
                        return;
                    }
                    // The value is read whatever the targets are.
                    for t in &a.targets {
                        if self.is_candidate(t).is_none() {
                            self.visit_expr(t);
                        }
                    }
                    self.visit_expr(&a.value);
                }
                py::Stmt::AugAssign(a) => {
                    if let Some(name) = self.is_candidate(&a.target) {
                        if a.op == py::Operator::Add {
                            self.site(&name).sequences.push(&a.value);
                            self.visit_expr(&a.value);
                        } else {
                            self.drop_name(&name);
                        }
                        return;
                    }
                    walk_stmt(self, stmt);
                }
                py::Stmt::For(f) => {
                    if let py::Expr::Name(n) = &*f.target
                        && self.sites.contains_key(n.id.as_str())
                    {
                        self.drop_name(n.id.as_str());
                    }
                    if self.is_candidate(&f.iter).is_some() {
                        self.allowed.set(true);
                    }
                    walk_stmt(self, stmt);
                }
                py::Stmt::If(i) => {
                    if self.is_candidate(&i.test).is_some() {
                        self.allowed.set(true);
                    }
                    walk_stmt(self, stmt);
                }
                py::Stmt::While(w) => {
                    if self.is_candidate(&w.test).is_some() {
                        self.allowed.set(true);
                    }
                    walk_stmt(self, stmt);
                }
                py::Stmt::Delete(d) => {
                    for t in &d.targets {
                        if let Some(name) = self.is_candidate(t) {
                            self.drop_name(&name);
                        }
                    }
                    walk_stmt(self, stmt);
                }
                py::Stmt::Return(r)
                    if self.returns_read
                        && matches!(r.value.as_deref(), Some(py::Expr::Name(n)) if self.sites.contains_key(n.id.as_str())) =>
                    {}
                _ => walk_stmt(self, stmt),
            }
        }

        fn visit_expr(&mut self, expr: &'ast py::Expr) {
            let allowed = self.allowed.replace(false);
            match expr {
                py::Expr::Name(n) => {
                    if !allowed && self.sites.contains_key(n.id.as_str()) {
                        self.drop_name(n.id.as_str());
                    }
                }
                // A followed field read whole is kept; any other
                // attribute read reads its object.
                py::Expr::Attribute(a) if self.is_candidate(expr).is_some() => {
                    if !allowed {
                        let key = self.is_candidate(expr).unwrap();
                        self.drop_name(&key);
                    }
                    self.visit_expr(&a.value);
                }
                py::Expr::Call(c) => {
                    let args = &c.arguments.args;
                    match &*c.func {
                        py::Expr::Attribute(a) if !self.fields_named(&a.value).is_empty() => {
                            let method = a.attr.as_str();
                            for (key, unknown) in self.fields_named(&a.value) {
                                let site = self.site(&key);
                                match (method, args.len()) {
                                    _ if unknown => site.undecided = true,
                                    ("append", 1) => site.elements.push(&args[0]),
                                    ("insert", 2) => site.elements.push(&args[1]),
                                    ("extend", 1) => site.sequences.push(&args[0]),
                                    _ if READS.contains(&method) => {}
                                    _ => site.kept = true,
                                }
                            }
                            for arg in args {
                                self.visit_expr(arg);
                            }
                        }
                        py::Expr::Attribute(a) if self.is_candidate(&a.value).is_some() => {
                            let name = self.is_candidate(&a.value).unwrap();
                            let method = a.attr.as_str();
                            match (method, args.len()) {
                                ("append", 1) => self.site(&name).elements.push(&args[0]),
                                ("insert", 2) => self.site(&name).elements.push(&args[1]),
                                ("extend", 1) => self.site(&name).sequences.push(&args[0]),
                                _ if READS.contains(&method) => {}
                                _ => self.drop_name(&name),
                            }
                            for arg in args {
                                self.visit_expr(arg);
                            }
                            for k in &c.arguments.keywords {
                                self.visit_expr(&k.value);
                            }
                        }
                        // `sep.join(xs)`, `len(xs)` and the like read it.
                        py::Expr::Attribute(a)
                            if a.attr.as_str() == "join"
                                && args.len() == 1
                                && self.is_candidate(&args[0]).is_some() =>
                        {
                            self.visit_expr(&a.value);
                        }
                        py::Expr::Name(f) if READERS.contains(&f.id.as_str()) => {
                            for arg in args {
                                if self.is_candidate(arg).is_none() {
                                    self.visit_expr(arg);
                                }
                            }
                            for k in &c.arguments.keywords {
                                self.visit_expr(&k.value);
                            }
                        }
                        // A function of the module does with the list
                        // what its facts say of that parameter.
                        py::Expr::Name(f)
                            if self.module.funcs.contains_key(f.id.as_str())
                                && !self.sites.contains_key(f.id.as_str())
                                && c.arguments.keywords.is_empty() =>
                        {
                            for (i, arg) in args.iter().enumerate() {
                                match self.is_candidate(arg) {
                                    Some(name) => {
                                        self.site(&name).passed_to.push((f.id.to_string(), i));
                                    }
                                    None => self.visit_expr(arg),
                                }
                            }
                        }
                        // A method on a receiver whose class is known
                        // does with the list what that method's parameter
                        // facts say. An overridden method is left opaque:
                        // the runtime receiver may select any override.
                        py::Expr::Attribute(a) if c.arguments.keywords.is_empty() => {
                            let Ty::Class(k) = self.typer.expr(&a.value) else {
                                walk_expr(self, expr);
                                return;
                            };
                            let method = a.attr.as_str();
                            let callee = self
                                .module
                                .overriders(k as usize, method)
                                .is_empty()
                                .then(|| self.module.method_sig_fixed(k as usize, method))
                                .flatten()
                                .map(|(_, name)| name);
                            if let Some(callee) = callee {
                                self.visit_expr(&a.value);
                                for (i, arg) in args.iter().enumerate() {
                                    match self.is_candidate(arg) {
                                        Some(name) => {
                                            self.site(&name)
                                                .passed_to
                                                .push((callee.to_string(), i + 1));
                                        }
                                        None => self.visit_expr(arg),
                                    }
                                }
                            } else {
                                walk_expr(self, expr);
                            }
                        }
                        _ => walk_expr(self, expr),
                    }
                }
                py::Expr::Subscript(sub) => {
                    if self.is_candidate(&sub.value).is_some() {
                        self.visit_expr(&sub.slice);
                        return;
                    }
                    walk_expr(self, expr);
                }
                py::Expr::Compare(c) => {
                    // `v in xs` reads it; comparing it is a use.
                    if c.ops.len() == 1
                        && matches!(c.ops[0], py::CmpOp::In | py::CmpOp::NotIn)
                        && self.is_candidate(&c.comparators[0]).is_some()
                    {
                        self.visit_expr(&c.left);
                        return;
                    }
                    walk_expr(self, expr);
                }
                py::Expr::UnaryOp(u) if u.op == py::UnaryOp::Not => {
                    if self.is_candidate(&u.operand).is_some() {
                        return;
                    }
                    walk_expr(self, expr);
                }
                py::Expr::BoolOp(b) => {
                    for v in &b.values {
                        if self.is_candidate(v).is_none() {
                            self.visit_expr(v);
                        }
                    }
                }
                py::Expr::Lambda(_)
                | py::Expr::ListComp(_)
                | py::Expr::SetComp(_)
                | py::Expr::DictComp(_)
                | py::Expr::Generator(_) => {
                    // A nested scope reads the name as a capture.
                    let mut names = NamesIn::default();
                    names.visit_expr(expr);
                    for n in names.0 {
                        if self.sites.contains_key(&n) {
                            self.drop_name(&n);
                        }
                    }
                }
                _ => walk_expr(self, expr),
            }
        }
    }
    #[derive(Default)]
    struct NamesIn(Vec<String>);
    impl<'ast> Visitor<'ast> for NamesIn {
        fn visit_expr(&mut self, expr: &'ast py::Expr) {
            if let py::Expr::Name(n) = expr {
                self.0.push(n.id.to_string());
            }
            ruff_python_ast::visitor::walk_expr(self, expr);
        }
    }

    let allowed = std::cell::Cell::new(false);
    let no_outer = HashMap::default();
    let mut uses = Uses {
        module,
        typer: Typer {
            module,
            vars,
            outer: &no_outer,
            nonnone: None,
            inferring: false,
            none_params: None,
        },
        fields: names
            .iter()
            .filter_map(|n| n.split_once('#').map(|(_, field)| field.to_string()))
            .collect(),
        sites: names
            .into_iter()
            .map(|n| (n, ListSites::default()))
            .collect(),
        allowed: &allowed,
        returns_read,
        aliases: HashMap::default(),
    };
    for s in body {
        if let py::Stmt::FunctionDef(_) | py::Stmt::ClassDef(_) = s {
            continue;
        }
        uses.visit_stmt(s);
    }
    uses.sites
}

/// `x = v` followed by `assert isinstance(x, C)`, for a local `x` bound
/// nowhere else in the body: `x` is a `C`, and the binding does the
/// checking the assert asked for.
pub(crate) fn asserted_classes(
    body: &[py::Stmt],
    classes: &HashMap<String, usize>,
) -> HashMap<String, u16> {
    use ruff_python_ast::visitor::{Visitor, walk_expr, walk_stmt};
    fn pairs(stmts: &[py::Stmt], classes: &HashMap<String, usize>, out: &mut Vec<(String, u16)>) {
        for (i, s) in stmts.iter().enumerate() {
            match s {
                py::Stmt::Assign(a) => {
                    let [py::Expr::Name(x)] = a.targets.as_slice() else {
                        continue;
                    };
                    let Some(py::Stmt::Assert(t)) = stmts.get(i + 1) else {
                        continue;
                    };
                    let py::Expr::Call(c) = &*t.test else {
                        continue;
                    };
                    if !is_name(&c.func, "isinstance") || c.arguments.args.len() != 2 {
                        continue;
                    }
                    let (py::Expr::Name(checked), py::Expr::Name(class)) =
                        (&c.arguments.args[0], &c.arguments.args[1])
                    else {
                        continue;
                    };
                    if checked.id != x.id {
                        continue;
                    }
                    if let Some(&k) = classes.get(class.id.as_str()) {
                        out.push((x.id.to_string(), k as u16));
                    }
                }
                py::Stmt::If(i) => {
                    pairs(&i.body, classes, out);
                    for c in &i.elif_else_clauses {
                        pairs(&c.body, classes, out);
                    }
                }
                py::Stmt::While(w) => pairs(&w.body, classes, out),
                py::Stmt::For(f) => pairs(&f.body, classes, out),
                py::Stmt::Try(t) => {
                    pairs(&t.body, classes, out);
                    for h in &t.handlers {
                        let py::ExceptHandler::ExceptHandler(h) = h;
                        pairs(&h.body, classes, out);
                    }
                    pairs(&t.orelse, classes, out);
                    pairs(&t.finalbody, classes, out);
                }
                _ => {}
            }
        }
    }
    let mut found = Vec::new();
    pairs(body, classes, &mut found);
    if found.is_empty() {
        return HashMap::default();
    }
    // Only a name stored once, by that assignment.
    #[derive(Default)]
    struct Stores(HashMap<String, usize>);
    impl<'a> Visitor<'a> for Stores {
        fn visit_stmt(&mut self, stmt: &'a py::Stmt) {
            match stmt {
                py::Stmt::FunctionDef(f) => {
                    *self.0.entry(f.name.to_string()).or_default() += 1;
                }
                py::Stmt::ClassDef(c) => {
                    *self.0.entry(c.name.to_string()).or_default() += 1;
                }
                py::Stmt::Global(g) => {
                    for n in &g.names {
                        *self.0.entry(n.to_string()).or_default() += 2;
                    }
                }
                py::Stmt::Nonlocal(g) => {
                    for n in &g.names {
                        *self.0.entry(n.to_string()).or_default() += 2;
                    }
                }
                _ => {}
            }
            walk_stmt(self, stmt);
        }
        fn visit_expr(&mut self, expr: &'a py::Expr) {
            if let py::Expr::Name(n) = expr
                && !matches!(n.ctx, py::ExprContext::Load)
            {
                *self.0.entry(n.id.to_string()).or_default() += 1;
            }
            walk_expr(self, expr);
        }
    }
    let mut stores = Stores::default();
    for s in body {
        stores.visit_stmt(s);
    }
    found
        .into_iter()
        .filter(|(name, _)| stores.0.get(name).copied() == Some(1))
        .collect()
}

/// What inference reads of a body's syntax alone, each round alike.
#[derive(Debug)]
struct BodyFacts {
    /// The names nested bodies read of it.
    captured: HashSet<String>,
    /// See [`unkinded_locals`].
    unkinded: Vec<String>,
    /// Whether it changes a container held by an attribute, which
    /// [`dynamic_field_stores`] looks for.
    changes_fields: bool,
}

thread_local! {
    static BODY_FACTS: std::cell::RefCell<HashMap<(usize, usize), std::rc::Rc<BodyFacts>>> =
        std::cell::RefCell::new(HashMap::default());
}

/// Forget the facts cached for the previous program.
pub(crate) fn reset_body_facts() {
    BODY_FACTS.with(|c| c.borrow_mut().clear());
}

impl BodyFacts {
    /// The facts of a body that stays where it is, as
    /// [`crate::scope::Scope::shared`] caches its scope.
    fn shared(body: &[py::Stmt], scope: &crate::scope::Scope) -> std::rc::Rc<Self> {
        let key = (body.as_ptr() as usize, body.len());
        if let Some(facts) = BODY_FACTS.with(|c| c.borrow().get(&key).cloned()) {
            return facts;
        }
        let facts = std::rc::Rc::new(BodyFacts {
            captured: scope
                .children
                .iter()
                .flat_map(|(_, child)| child.free.iter().cloned())
                .collect(),
            unkinded: unkinded_locals(body, scope),
            changes_fields: changes_fields(body),
        });
        BODY_FACTS.with(|c| c.borrow_mut().insert(key, std::rc::Rc::clone(&facts)));
        facts
    }

    /// [`Self::unkinded`] without the names a call or an enclosing body
    /// binds.
    fn unkinded_but(&self, params: &[(String, Ty)], seeds: &HashMap<String, Ty>) -> Vec<String> {
        self.unkinded
            .iter()
            .filter(|name| !params.iter().any(|(p, _)| p == *name) && !seeds.contains_key(*name))
            .cloned()
            .collect()
    }
}

/// Whether `body`, nested ones included, stores or deletes an item of an
/// attribute or calls a method of one that changes a container.
fn changes_fields(body: &[py::Stmt]) -> bool {
    use ruff_python_ast::visitor::{Visitor, walk_expr};
    struct Finds(bool);
    impl<'a> Visitor<'a> for Finds {
        fn visit_expr(&mut self, e: &'a py::Expr) {
            self.0 |= match e {
                py::Expr::Subscript(s) => {
                    !matches!(s.ctx, py::ExprContext::Load)
                        && matches!(&*s.value, py::Expr::Attribute(_))
                }
                py::Expr::Call(c) => matches!(&*c.func, py::Expr::Attribute(m)
                    if matches!(&*m.value, py::Expr::Attribute(_))
                        && CONTAINER_CHANGERS.contains(&m.attr.as_str())),
                _ => false,
            };
            if !self.0 {
                walk_expr(self, e);
            }
        }
    }
    let mut finds = Finds(false);
    for s in body {
        finds.visit_stmt(s);
        if finds.0 {
            return true;
        }
    }
    false
}

/// The locals of `body` bound only by unkinded literals, never in a
/// nested body: the ones whose kind the body's writes decide. A
/// parameter is bound by the call.
fn unkinded_locals(body: &[py::Stmt], scope: &crate::scope::Scope) -> Vec<String> {
    use ruff_python_ast::visitor::{Visitor, walk_expr, walk_stmt};
    /// Stores of each name, and how many of them bind an unkinded literal.
    #[derive(Default)]
    struct Stores(HashMap<String, (usize, usize)>);
    impl<'a> Visitor<'a> for Stores {
        fn visit_stmt(&mut self, stmt: &'a py::Stmt) {
            match stmt {
                py::Stmt::Assign(a) if unkinded_list(&a.value).is_some() => {
                    for t in &a.targets {
                        if let py::Expr::Name(n) = t {
                            let e = self.0.entry(n.id.to_string()).or_default();
                            e.1 += 1;
                        }
                    }
                }
                py::Stmt::FunctionDef(f) => {
                    self.0.entry(f.name.to_string()).or_default().0 += 1;
                    return;
                }
                py::Stmt::ClassDef(c) => {
                    self.0.entry(c.name.to_string()).or_default().0 += 1;
                    return;
                }
                py::Stmt::Import(i) => {
                    for a in &i.names {
                        let bound = a.asname.as_ref().unwrap_or(&a.name);
                        let first = bound.split('.').next().unwrap_or_default();
                        self.0.entry(first.to_string()).or_default().0 += 1;
                    }
                }
                py::Stmt::ImportFrom(i) => {
                    for a in &i.names {
                        let bound = a.asname.as_ref().unwrap_or(&a.name);
                        self.0.entry(bound.to_string()).or_default().0 += 1;
                    }
                }
                py::Stmt::Try(t) => {
                    for h in &t.handlers {
                        let py::ExceptHandler::ExceptHandler(h) = h;
                        if let Some(n) = &h.name {
                            self.0.entry(n.to_string()).or_default().0 += 1;
                        }
                    }
                }
                _ => {}
            }
            walk_stmt(self, stmt);
        }
        fn visit_expr(&mut self, expr: &'a py::Expr) {
            if let py::Expr::Name(n) = expr
                && !matches!(n.ctx, py::ExprContext::Load)
            {
                self.0.entry(n.id.to_string()).or_default().0 += 1;
            }
            walk_expr(self, expr);
        }
    }
    let mut stores = Stores::default();
    for s in body {
        stores.visit_stmt(s);
    }
    let mut out: Vec<String> = stores
        .0
        .iter()
        .filter(|(name, (all, unkinded))| {
            *unkinded > 0
                && all == unkinded
                && scope.bound.contains(*name)
                && !scope.globals.contains(*name)
                && !scope.nonlocals.contains(*name)
                && scope
                    .children
                    .iter()
                    .all(|(_, c)| !c.free.contains(*name) && !c.bound.contains(*name))
        })
        .map(|(name, _)| name.clone())
        .collect();
    out.sort();
    out
}

/// What a body puts into a list with these uses, against the types
/// known so far: `None` when the list is kept; `Some(None)` when
/// nothing is written in; `Some(Some(Unknown))` while something
/// written in is not yet typed; else the join of what is written.
fn written_into(module: &Module, sites: &ListSites<'_>, typer: &Typer<'_>) -> Option<Option<Ty>> {
    let _quiet = crate::records::Quiet::new();
    if sites.kept {
        return None;
    }
    let mut written = if sites.none { Some(Ty::None) } else { None };
    let mut undecided = sites.undecided;
    let mut take = |ty: Ty| {
        if ty == Ty::Unknown {
            undecided = true;
        } else {
            written = Some(module.join_classes(written.unwrap_or(Ty::Unknown), ty));
        }
    };
    for e in &sites.elements {
        take(typer.expr(e));
    }
    for e in &sites.sequences {
        take(typer.expr(e).element().unwrap_or(Ty::Object));
    }
    for (callee, index) in &sites.passed_to {
        deps::read(Dep::ListParams(deps::name_key(callee)));
        match module
            .list_params
            .get(callee)
            .and_then(|facts| facts.get(*index).copied())
        {
            Some(ListFact::Reads) => {}
            Some(ListFact::Writes(ty)) => take(ty),
            Some(ListFact::Kept) | None => return None,
        }
    }
    if undecided {
        return Some(Some(Ty::Unknown));
    }
    Some(written)
}

/// The kind a list bound to an unkinded literal has: `Unknown` while
/// what goes in is not yet typed, a list of anything once it is kept,
/// written with more than one kind, or never written at all.
fn decide_list(module: &Module, sites: &ListSites<'_>, typer: &Typer<'_>) -> Ty {
    match written_into(module, sites, typer) {
        None | Some(None) => Ty::List(Elem::Object),
        Some(Some(Ty::Unknown)) => Ty::Unknown,
        Some(Some(ty)) => Ty::List(Elem::of(ty)),
    }
}

/// What the program's bodies do with a field bound to an unkinded
/// list, gathered over one round of inference.
#[derive(Default, Debug, Clone, PartialEq)]
struct FieldRound {
    kept: bool,
    none: bool,
    /// What is written in, typed where it is written; `Unknown` for a
    /// write not yet typed.
    written: Vec<Ty>,
}

impl FieldRound {
    /// The list's kind: as [`decide_list`] decides a local's.
    fn decide(&self, module: &Module) -> Ty {
        if self.kept {
            return Ty::List(Elem::Object);
        }
        let mut joined = if self.none { Some(Ty::None) } else { None };
        for ty in &self.written {
            if *ty == Ty::Unknown {
                return Ty::Unknown;
            }
            joined = Some(module.join_classes(joined.unwrap_or(Ty::Unknown), *ty));
        }
        match joined {
            None => Ty::List(Elem::Object),
            Some(ty) => Ty::List(Elem::of(ty)),
        }
    }
}

/// Add what `body` does with each field in `keys` to `rounds`.
fn field_sites_into(
    module: &Module,
    body: &[py::Stmt],
    vars: &HashMap<String, Ty>,
    keys: &[String],
    rounds: &mut HashMap<String, FieldRound>,
) {
    let _quiet = crate::records::Quiet::new();
    let sites = list_sites(module, body, vars, keys.to_vec(), false);
    let no_outer = HashMap::default();
    let typer = Typer {
        module,
        vars,
        outer: &no_outer,
        nonnone: None,
        inferring: false,
        none_params: None,
    };
    for (key, site) in sites {
        let round = rounds.entry(key).or_default();
        round.kept |= site.kept;
        // A field handed to a function is as the function treats its
        // parameter: read, written with a kind, or kept out of sight.
        for (callee, index) in &site.passed_to {
            deps::read(Dep::ListParams(deps::name_key(callee)));
            match module
                .list_params
                .get(callee)
                .and_then(|facts| facts.get(*index).copied())
            {
                Some(ListFact::Reads) => {}
                Some(ListFact::Writes(ty)) => round.written.push(ty),
                Some(ListFact::Kept) | None => round.kept = true,
            }
        }
        round.none |= site.none;
        if site.undecided {
            round.written.push(Ty::Unknown);
        }
        for e in &site.elements {
            round.written.push(typer.expr(e));
        }
        for e in &site.sequences {
            round
                .written
                .push(typer.expr(e).element().unwrap_or(Ty::Object));
        }
    }
}

/// What a body does with each of its parameters, in parameter order;
/// see [`Module::list_params`].
fn list_param_facts(
    module: &Module,
    body: &[py::Stmt],
    vars: &HashMap<String, Ty>,
    params: &[(String, Ty)],
) -> Vec<ListFact> {
    let scope = crate::scope::Scope::shared(body);
    let followed: Vec<String> = params
        .iter()
        .filter(|(name, _)| {
            !scope.bound.contains(name)
                && !scope.globals.contains(name)
                && !scope.nonlocals.contains(name)
                && scope
                    .children
                    .iter()
                    .all(|(_, c)| !c.free.contains(name) && !c.bound.contains(name))
        })
        .map(|(name, _)| name.clone())
        .collect();
    let sites = list_sites(module, body, vars, followed, false);
    let no_outer = HashMap::default();
    let typer = Typer {
        module,
        vars,
        outer: &no_outer,
        nonnone: None,
        inferring: false,
        none_params: None,
    };
    params
        .iter()
        .map(|(name, _)| match sites.get(name) {
            None => ListFact::Kept,
            Some(site) => match written_into(module, site, &typer) {
                None => ListFact::Kept,
                Some(None) => ListFact::Reads,
                Some(Some(ty)) => ListFact::Writes(ty),
            },
        })
        .collect()
}

/// Whether control never reaches the end of `stmts`: some statement in
/// the list leaves the function on every path. Anything not shown to
/// leave is taken to fall through.
pub(crate) fn terminates(stmts: &[py::Stmt]) -> bool {
    stmts.iter().any(|s| match s {
        py::Stmt::Return(_) | py::Stmt::Raise(_) => true,
        py::Stmt::If(i) => {
            terminates(&i.body)
                && i.elif_else_clauses.iter().all(|c| terminates(&c.body))
                && i.elif_else_clauses.iter().any(|c| c.test.is_none())
        }
        // `while True` with no break of its own never falls out.
        py::Stmt::While(w) => {
            (is_true_literal(&w.test) && !breaks(&w.body)) || terminates(&w.orelse)
        }
        py::Stmt::For(f) => !breaks(&f.body) && terminates(&f.orelse),
        py::Stmt::Try(t) => {
            terminates(&t.finalbody)
                || (terminates(&t.body) && t.handlers.iter().all(|h| terminates(handler_body(h))))
        }
        py::Stmt::With(w) => terminates(&w.body),
        _ => false,
    })
}

fn is_true_literal(e: &py::Expr) -> bool {
    match e {
        py::Expr::BooleanLiteral(b) => b.value,
        py::Expr::NumberLiteral(n) => match &n.value {
            py::Number::Int(i) => i.as_i64() != Some(0),
            _ => false,
        },
        _ => false,
    }
}

fn handler_body(h: &py::ExceptHandler) -> &[py::Stmt] {
    match h {
        py::ExceptHandler::ExceptHandler(h) => &h.body,
    }
}

/// Whether `stmts` has a `break` leaving the loop they are the body
/// of: not one inside a nested loop, which leaves that loop.
fn breaks(stmts: &[py::Stmt]) -> bool {
    stmts.iter().any(|s| match s {
        py::Stmt::Break(_) => true,
        py::Stmt::If(i) => breaks(&i.body) || i.elif_else_clauses.iter().any(|c| breaks(&c.body)),
        py::Stmt::Try(t) => {
            breaks(&t.body)
                || breaks(&t.orelse)
                || breaks(&t.finalbody)
                || t.handlers.iter().any(|h| breaks(handler_body(h)))
        }
        py::Stmt::With(w) => breaks(&w.body),
        // A loop's `else` runs in the enclosing loop's body.
        py::Stmt::While(w) => breaks(&w.orelse),
        py::Stmt::For(f) => breaks(&f.orelse),
        _ => false,
    })
}

/// The `nonlocal` assignments of the defs directly inside `body`, typed
/// with `vars` as their enclosing scope.
fn child_nonlocal_writes(
    module: &Module,
    body: &[py::Stmt],
    vars: &HashMap<String, Ty>,
) -> Vec<(String, Ty)> {
    let mut out = Vec::new();
    for s in body {
        let py::Stmt::FunctionDef(f) = s else {
            continue;
        };
        let sig = declared_sig(f);
        let child = infer_locals_seeded(module, &sig, &f.body, vars);
        out.extend(child.nonlocal_writes);
    }
    out
}

struct Walker<'a> {
    module: &'a Module,
    locals: &'a mut Locals,
    params: &'a [(String, Ty)],
    seeds: &'a HashMap<String, Ty>,
    /// Locals a nested body reads or writes: they live in cells, as
    /// boxes, so they never become a [`Ty::Num`].
    shared: &'a HashSet<String>,
    /// The uses of each local bound only to unkinded list literals,
    /// whose kind is decided from them at each such binding.
    fills: &'a HashMap<String, ListSites<'a>>,
    /// Locals a test has shown are not None where the walk stands, kept
    /// by the lowering's rules for its own facts and never beyond them:
    /// a compound statement keeps those it does not assign (none past a
    /// `try`, a `match` or a nested body), a store keeps a number.
    nonnone: HashSet<crate::InternedString>,
    /// See [`Typer::none_params`].
    none_params: &'a HashSet<String>,
    /// The names this body binds, which are its locals.
    bound: &'a HashSet<String>,
    /// Whether the value being assigned is a list no other name holds.
    fresh_value: bool,
}

impl Walker<'_> {
    fn typer(&self) -> Typer<'_> {
        Typer {
            module: self.module,
            vars: &self.locals.vars,
            outer: self.seeds,
            nonnone: Some(&self.nonnone),
            inferring: true,
            none_params: Some(self.none_params),
        }
    }

    /// [`Self::typer`] without what tests settled where the walk stands:
    /// for expressions read elsewhere in the body.
    fn typer_anywhere(&self) -> Typer<'_> {
        Typer {
            nonnone: None,
            ..self.typer()
        }
    }

    /// Whether `name` here is a module variable this body neither binds
    /// nor declares.
    fn is_module_variable(&self, name: &str) -> bool {
        !self.bound.contains(name)
            && !self.params.iter().any(|(p, _)| p == name)
            && !self.seeds.contains_key(name)
            && !self.locals.global_writes.contains_key(name)
            && !self.locals.nonlocal_writes.contains_key(name)
            && self.module.globals.contains_key(name)
    }

    fn assign(&mut self, name: &str, value: Ty) {
        // Only a local of this body holds a run-time number unboxed.
        let ty = value.boxed_view();
        // A declared global or nonlocal is another scope's variable.
        if let Some(written) = self.locals.global_writes.get_mut(name) {
            *written = written.join(ty);
            return;
        }
        if let Some(written) = self.locals.nonlocal_writes.get_mut(name) {
            *written = written.join(ty);
            return;
        }
        // A captured variable is typed by the scope that owns it.
        if self.seeds.contains_key(name) {
            return;
        }

        // A parameter keeps its declared type unless the body assigns it
        // another, in which case it lives as an object from the start.
        // One still being inferred takes the assignment into its type.
        if let Some((_, declared)) = self.params.iter().find(|(n, _)| n == name) {
            let written = self
                .locals
                .param_writes
                .get(name)
                .copied()
                .unwrap_or(Ty::Unknown)
                .join(ty);
            self.locals.param_writes.insert(name.to_string(), written);
            // A value the declared type admits, None into an instance,
            // a subclass instance into a base, changes nothing. A dict
            // written with another kind widens at the call sites, through
            // what was recorded above, and is read here as declared.
            if !matches!(*declared, Ty::Object | Ty::Unknown)
                && ty != Ty::Unknown
                && !matches!(
                    (*declared, ty),
                    (Ty::Dict(_), Ty::Dict(_)) | (Ty::Set(_), Ty::Set(_))
                )
                && self.module.join_classes(*declared, ty) != *declared
            {
                self.locals.vars.insert(name.to_string(), Ty::Object);
            }
            return;
        }
        let current = self.locals.vars.get(name).copied().unwrap_or(Ty::Unknown);
        let numeric = |t: Ty| t.mask().is_some() || t == Ty::Unknown;
        let shared = self.shared.contains(name);
        let number_list = |t: Ty| match t {
            Ty::List(e) => e.ty().mask().filter(|_| crate::lower::num::enabled()),
            _ => None,
        };
        if matches!(value, Ty::List(Elem::Int | Elem::Float)) && !self.fresh_value {
            self.locals.held_number_lists.insert(name.to_string());
        }
        let joined = if numeric(current) && value.mask().is_some() && !shared {
            current.join_num(value)
        } else if let (Some(a), Some(b)) = (number_list(current), number_list(value))
            && current != value
            && !shared
            && !self.locals.held_number_lists.contains(name)
        {
            // Lists of numbers of two kinds are one list of run-time
            // numbers, each list of ints or floats built as one.
            Ty::List(Elem::Num(a | b))
        } else if shared {
            self.module.join_classes(current, ty)
        } else {
            // A local of this body holds a list or None as itself.
            let stored = value.stored_view();
            current
                .join_nullable(stored)
                .unwrap_or_else(|| self.module.join_classes(current, stored))
        };
        self.locals.vars.insert(name.to_string(), joined);
    }

    /// `obj.x = v`: on an instance of a known class widens that class's
    /// field; on a dynamic value, the field of every class that has one,
    /// since any of them may be the receiver.
    fn field_write(&mut self, a: &py::ExprAttribute, ty: Ty) {
        match self.expr(&a.value) {
            Ty::Class(k) => {
                self.locals
                    .other_field_writes
                    .push((k as usize, a.attr.to_string(), ty));
            }
            Ty::Classes(s) => {
                for k in class_set_members(s) {
                    self.locals
                        .other_field_writes
                        .push((k as usize, a.attr.to_string(), ty));
                }
            }
            Ty::Object => {
                let key = deps::name_key(a.attr.as_str());
                for (k, class) in self.module.classes.iter().enumerate() {
                    deps::read(Dep::Field(k, key));
                    if class.fields.iter().any(|(f, _)| f == a.attr.as_str()) {
                        self.locals
                            .other_field_writes
                            .push((k, a.attr.to_string(), ty));
                    }
                }
            }
            _ => {}
        }
    }

    /// `setattr(o, name, v)` writes the field it names, or with a name
    /// known only at run time any field nothing else gives a value.
    fn named_write(&mut self, args: &[py::Expr]) {
        let [object, name, value] = args else {
            return;
        };
        let Ty::Class(k) = self.expr(object) else {
            return;
        };
        let literal = match name {
            py::Expr::StringLiteral(s) => Some(s.value.to_str()),
            _ => None,
        };
        let ty = self.expr(value);
        for (field, held) in &self.module.classes[k as usize].fields {
            deps::read(Dep::Field(k as usize, deps::name_key(field)));
            let named = literal.map_or(*held == Ty::None, |l| l == field);
            if named {
                self.locals
                    .other_field_writes
                    .push((k as usize, field.to_string(), ty));
            }
        }
    }

    fn target(&mut self, target: &py::Expr, ty: Ty) {
        match target {
            py::Expr::Name(n) => self.assign(n.id.as_str(), ty),
            // `self.x = v` in a method declares the field, in the order
            // the fields are laid out; the first parameter of a module
            // function is not `self`, so the write also goes the way any
            // other instance's does.
            py::Expr::Attribute(a)
                if matches!(&*a.value, py::Expr::Name(n)
                    if self.params.first().is_some_and(|(p, _)| p == n.id.as_str())) =>
            {
                let current = self
                    .locals
                    .field_writes
                    .get(a.attr.as_str())
                    .copied()
                    .unwrap_or(Ty::Unknown);
                let joined = current
                    .join_nullable(ty)
                    .unwrap_or_else(|| self.module.join_classes(current, ty));
                self.locals.field_writes.insert(a.attr.to_string(), joined);
                // A method's own receiver is typed by the classes that
                // reach the method, from its field writes above.
                let own = matches!(self.expr(&a.value), Ty::Class(k)
                    if self.module.receiver_set(&a.value, k as usize).len()
                        < self.module.class_range(k as usize).len());
                if !own {
                    self.field_write(a, ty);
                }
            }
            // `C.X = v`: the class attribute's module variable.
            py::Expr::Attribute(a) if let Some(k) = self.module.class_of_expr(&a.value) => {
                if let Some(attr) = self.module.shared_attr(k, a.attr.as_str()) {
                    let global = attr.global.clone();
                    self.assign(&global, ty);
                }
            }
            py::Expr::Attribute(a) => self.field_write(a, ty),
            // `d[k] = v` on a dict held by a name or a field of `self`
            // widens the dict's keys by the key's type and its values by
            // the value's.
            py::Expr::Subscript(sub) => {
                let held = self.expr(&sub.value);
                if let Ty::Class(k) = held
                    && let py::Expr::StringLiteral(lit) = &*sub.slice
                    && let Some(f) = crate::records::field_of(k as usize, lit.value.to_str())
                {
                    crate::records::note_write(k as usize, f, ty);
                }
                if let Ty::Dict(k) = held {
                    let (key, value) = dict_shape(k);
                    let written = self.expr(&sub.slice);
                    let widened = dict_of(key.join(written), value.join(ty));
                    // A field's writes are gathered afresh each round, so
                    // one is recorded even when it widens nothing yet.
                    if widened != Ty::Dict(k) || matches!(&*sub.value, py::Expr::Attribute(_)) {
                        self.widen_holder(&sub.value, widened);
                    }
                }
            }
            // Unpacking gives every name an element: its own from a
            // tuple of that arity, the element type from a list, and
            // otherwise whatever the runtime finds.
            py::Expr::Tuple(t) => {
                for (e, ty) in t.elts.iter().zip(unpacked(ty, &t.elts)) {
                    self.target(e, ty);
                }
            }
            py::Expr::List(l) => {
                for (e, ty) in l.elts.iter().zip(unpacked(ty, &l.elts)) {
                    self.target(e, ty);
                }
            }
            _ => {}
        }
    }

    /// A container held by a name or a field of `self`, widened to `ty`
    /// by what the body puts in it.
    fn widen_holder(&mut self, holder: &py::Expr, ty: Ty) {
        match holder {
            // A module variable read here is widened as the module's.
            py::Expr::Name(n) if self.is_module_variable(n.id.as_str()) => {
                let widened = self
                    .locals
                    .widened_globals
                    .entry(n.id.to_string())
                    .or_insert(Ty::Unknown);
                *widened = widened.join(ty);
            }
            py::Expr::Name(n) => self.assign(n.id.as_str(), ty),
            // A class attribute, through the class or an instance.
            py::Expr::Attribute(a) if let Some(global) = self.class_variable(a) => {
                let widened = self
                    .locals
                    .widened_globals
                    .entry(global)
                    .or_insert(Ty::Unknown);
                *widened = widened.join(ty);
            }
            py::Expr::Attribute(a)
                if matches!(&*a.value, py::Expr::Name(n)
                    if self.params.first().is_some_and(|(p, _)| p == n.id.as_str())) =>
            {
                self.target(holder, ty)
            }
            _ => {}
        }
    }

    /// The module variable of the class attribute `a` reads, if it reads
    /// one that is no constant.
    fn class_variable(&self, a: &py::ExprAttribute) -> Option<String> {
        if self.module.class_attrs.is_empty() {
            return None;
        }
        let attr = match self.module.class_of_expr(&a.value) {
            Some(k) => self.module.shared_attr(k, a.attr.as_str()),
            None => match self.expr(&a.value) {
                Ty::Class(k) => self.module.class_attr(k as usize, a.attr.as_str()),
                _ => None,
            },
        }?;
        attr.constant.is_none().then(|| attr.global.clone())
    }

    /// `target = source` where both hold a dict or set: one storage under
    /// two names, so the source takes whatever the target is widened to.
    fn widen_alias(&mut self, target: &py::Expr, source: &py::Expr) {
        if !matches!(source, py::Expr::Name(_) | py::Expr::Attribute(_)) {
            return;
        }
        let (held, taken) = (self.expr(source), self.expr(target));
        if matches!(
            (held, taken),
            (Ty::Dict(_), Ty::Dict(_)) | (Ty::Set(_), Ty::Set(_))
        ) {
            let widened = held.join(taken);
            if (widened != held || matches!(source, py::Expr::Attribute(_)))
                && matches!(widened, Ty::Dict(_) | Ty::Set(_))
            {
                self.widen_holder(source, widened);
            }
        }
    }

    /// A dict or set passed to a function of the module whose parameter
    /// takes a wider one (the callee writes other kinds into it) is
    /// widened where it is held, so both see one storage.
    fn widen_passed(&mut self, e: &py::Expr) {
        use ruff_python_ast::visitor::{Visitor, walk_expr};
        #[derive(Default)]
        struct Calls<'a> {
            found: Vec<&'a py::ExprCall>,
        }
        impl<'a> Visitor<'a> for Calls<'a> {
            fn visit_expr(&mut self, expr: &'a py::Expr) {
                match expr {
                    py::Expr::Lambda(_) => {}
                    py::Expr::Call(c) => {
                        self.found.push(c);
                        walk_expr(self, expr);
                    }
                    _ => walk_expr(self, expr),
                }
            }
        }
        let mut calls = Calls::default();
        calls.visit_expr(e);
        for c in calls.found {
            if is_name(&c.func, "setattr") && !self.typer().is_variable("setattr") {
                self.named_write(&c.arguments.args);
                continue;
            }
            let (sig, skip) = match &*c.func {
                py::Expr::Name(n) if !self.typer().is_variable(n.id.as_str()) => {
                    let name = n.id.as_str();
                    if let Some(sig) = self.module.funcs.get(name) {
                        deps::read(Dep::Params(deps::name_key(name)));
                        (sig.clone(), 0)
                    } else if let Some(&k) = self.module.class_index.get(name) {
                        match self.module.method_sig(k, "__init__") {
                            Some((sig, _)) => (sig.clone(), 1),
                            None => continue,
                        }
                    } else {
                        continue;
                    }
                }
                py::Expr::Attribute(a) => match self.expr(&a.value) {
                    Ty::Class(k) => match self.module.method_sig(k as usize, a.attr.as_str()) {
                        Some((sig, _)) => (sig.clone(), 1),
                        None => continue,
                    },
                    _ => continue,
                },
                _ => continue,
            };
            for (i, arg) in c.arguments.args.iter().enumerate() {
                if matches!(arg, py::Expr::Starred(_)) {
                    break;
                }
                let Some((_, param)) = sig.params.get(i + skip) else {
                    break;
                };
                let passed = self.expr(arg);
                if matches!(
                    (passed, *param),
                    (Ty::Dict(_), Ty::Dict(_)) | (Ty::Set(_), Ty::Set(_))
                ) {
                    let widened = passed.join(*param);
                    if (widened != passed || matches!(arg, py::Expr::Attribute(_)))
                        && matches!(widened, Ty::Dict(_) | Ty::Set(_))
                    {
                        self.widen_holder(arg, widened);
                    }
                }
            }
        }
    }

    /// `s.add(x)`, `s.update(xs)`, `d.setdefault(k, v)` and `d.update(e)`
    /// widen the set or dict they are called on as a store into it does.
    fn container_write(&mut self, e: &py::Expr) {
        let py::Expr::Call(c) = e else {
            return;
        };
        let py::Expr::Attribute(m) = &*c.func else {
            return;
        };
        if !c.arguments.keywords.is_empty() {
            return;
        }
        let args = &c.arguments.args;
        let receiver = self.expr(&m.value);
        let widened = match (receiver, m.attr.as_str(), args.len()) {
            (Ty::Set(k), "add", 1) => {
                let (elem, frozen) = set_shape(k);
                set_of(elem.join(self.expr(&args[0])), frozen)
            }
            (Ty::Set(k), "update", _) => {
                let (elem, frozen) = set_shape(k);
                let typer = self.typer();
                set_of(
                    args.iter().fold(elem, |e, a| e.join(typer.iter_elem(a))),
                    frozen,
                )
            }
            (Ty::Dict(k), "setdefault", 2) => {
                let (key, value) = dict_shape(k);
                dict_of(
                    key.join(self.expr(&args[0])),
                    value.join(self.expr(&args[1])),
                )
            }
            (Ty::Dict(k), "update", 1) => {
                let (key, value) = dict_shape(k);
                let [ok, ov] = match self.expr(&args[0]) {
                    Ty::Dict(o) => {
                        let (ok, ov) = dict_shape(o);
                        [ok, ov]
                    }
                    _ => self
                        .typer()
                        .pair_elem(&args[0])
                        .unwrap_or([Ty::Object, Ty::Object]),
                };
                dict_of(key.join(ok), value.join(ov))
            }
            _ => return,
        };
        if widened != receiver || matches!(&*m.value, py::Expr::Attribute(_)) {
            self.widen_holder(&m.value, widened);
        }
    }

    /// A tuple literal gives each unpacked name the type of its own
    /// expression. No tuple escapes this assignment, so the lowering can
    /// bind those values directly without putting them through `Any`.
    fn target_tuple_literal(&mut self, target: &py::Expr, value: &py::Expr) -> bool {
        let py::Expr::Tuple(source) = value else {
            return false;
        };
        let targets = match target {
            py::Expr::Tuple(t) => &t.elts,
            py::Expr::List(l) => &l.elts,
            _ => return false,
        };
        if targets.len() != source.elts.len() {
            return false;
        }
        if targets
            .iter()
            .any(|target| matches!(target, py::Expr::Tuple(_) | py::Expr::List(_)))
        {
            return false;
        }
        for (target, value) in targets.iter().zip(&source.elts) {
            let ty = self.expr(value);
            self.target(target, ty);
        }
        true
    }

    fn stmts(&mut self, stmts: &[py::Stmt]) {
        for s in stmts {
            self.stmt(s);
        }
    }

    fn stmt(&mut self, s: &py::Stmt) {
        let compound = matches!(
            s,
            py::Stmt::If(_)
                | py::Stmt::While(_)
                | py::Stmt::For(_)
                | py::Stmt::Try(_)
                | py::Stmt::With(_)
                | py::Stmt::Match(_)
                | py::Stmt::FunctionDef(_)
                | py::Stmt::ClassDef(_)
        );
        if !compound {
            self.stmt_types(s);
            let stored: Vec<&py::Expr> = match s {
                py::Stmt::Assign(a) => a.targets.iter().collect(),
                py::Stmt::AugAssign(a) => vec![&*a.target],
                py::Stmt::AnnAssign(a) => vec![&*a.target],
                _ => Vec::new(),
            };
            for t in stored {
                let mut names = Vec::new();
                collect_names(t, &mut names);
                for name in names {
                    self.nonnone.remove(&crate::intern(name));
                }
            }
            // A number stored in a number local is not None.
            if let py::Stmt::Assign(a) = s
                && let [py::Expr::Name(n)] = a.targets.as_slice()
                && matches!(self.locals.vars.get(n.id.as_str()), Some(Ty::Num(_)))
                && self
                    .expr_num(&a.value)
                    .mask()
                    .is_some_and(|m| m & Ty::NUM_NONE == 0)
            {
                self.nonnone.insert(crate::intern(n.id.as_str()));
            }
            return;
        }
        let scope = crate::scope::Scope::shared(std::slice::from_ref(s));
        if matches!(s, py::Stmt::Try(_) | py::Stmt::Match(_)) || !scope.children.is_empty() {
            self.nonnone.clear();
        } else {
            self.nonnone
                .retain(|v| !v.resolve_global().is_some_and(|n| scope.bound.contains(&n)));
        }
        let kept = self.nonnone.clone();
        self.stmt_types(s);
        self.nonnone = kept;
        // `if x is None: return` settles `x` for what follows.
        if let py::Stmt::If(i) = s
            && i.elif_else_clauses.is_empty()
            && terminates(&i.body)
            && let Some((name, false)) = none_test(&i.test)
        {
            self.nonnone.insert(crate::intern(name));
        }
    }

    fn stmt_types(&mut self, s: &py::Stmt) {
        match s {
            py::Stmt::Expr(e) => self.widen_passed(&e.value),
            py::Stmt::Assign(a) => self.widen_passed(&a.value),
            py::Stmt::AugAssign(a) => self.widen_passed(&a.value),
            py::Stmt::Return(r) => {
                if let Some(v) = &r.value {
                    self.widen_passed(v);
                }
            }
            py::Stmt::If(i) => self.widen_passed(&i.test),
            py::Stmt::While(w) => self.widen_passed(&w.test),
            py::Stmt::For(f) => self.widen_passed(&f.iter),
            _ => {}
        }
        match s {
            py::Stmt::Assign(a) => {
                // A local takes a run-time number as itself, a field a
                // list or None, an unpacking a tuple or None as the tuple
                // (None raises); any other target reads it as its box.
                let ty = if a.targets.iter().all(|t| matches!(t, py::Expr::Name(_))) {
                    self.expr_num(&a.value)
                } else if a
                    .targets
                    .iter()
                    .all(|t| matches!(t, py::Expr::Attribute(_)))
                {
                    self.expr_num(&a.value).stored_view()
                } else if a
                    .targets
                    .iter()
                    .all(|t| matches!(t, py::Expr::Tuple(_) | py::Expr::List(_)))
                {
                    match self.expr_num(&a.value) {
                        t @ Ty::MaybeTuple(_) => t.present(),
                        t => t.boxed_view(),
                    }
                } else {
                    self.expr(&a.value)
                };
                for t in &a.targets {
                    if a.targets.len() == 1 && self.target_tuple_literal(t, &a.value) {
                        continue;
                    }
                    // An unkinded literal is the list its writes make
                    // it, decided afresh from the types known now.
                    if let py::Expr::Name(n) = t {
                        if let Some(sites) = self.fills.get(n.id.as_str()) {
                            let decided = decide_list(self.module, sites, &self.typer_anywhere());
                            self.locals.vars.remove(n.id.as_str());
                            self.assign(n.id.as_str(), decided);
                            continue;
                        }
                        // The assert on the next line says what it is.
                        if let Some(&k) = self.locals.narrowed.get(n.id.as_str()) {
                            self.assign(n.id.as_str(), Ty::Class(k));
                            continue;
                        }
                    }
                    // `self.f = []` takes the kind the program's writes
                    // into the field decided, nothing until they have.
                    if let py::Expr::Attribute(attr) = t
                        && unkinded_list(&a.value).is_some()
                        && let Ty::Class(k) = self.expr(&attr.value)
                    {
                        let key = (k as usize, attr.attr.to_string());
                        if self.module.list_fields.contains(&key) {
                            deps::read(Dep::FieldList(key.0, deps::name_key(&key.1)));
                            let decided = self
                                .module
                                .field_lists
                                .get(&key)
                                .copied()
                                .unwrap_or(Ty::Unknown);
                            self.target(t, decided);
                            continue;
                        }
                    }
                    self.fresh_value = fresh_list(&a.value);
                    self.target(t, ty);
                    self.fresh_value = false;
                    self.widen_alias(t, &a.value);
                }
            }
            py::Stmt::AnnAssign(a) => {
                if let Some(v) = &a.value {
                    // `x: Any = v` asks for a dynamic variable, as an
                    // unannotated parameter is one.
                    let ty = if is_dynamic_annotation(&a.annotation) {
                        Ty::Object
                    } else if let Some(e) =
                        annotated_empty_list(&self.module.class_index, &a.annotation, v)
                    {
                        Ty::List(e)
                    } else {
                        annotated_value(&self.module.class_index, &a.annotation, self.expr(v))
                    };
                    self.target(&a.target, ty);
                }
            }
            py::Stmt::AugAssign(a) => {
                let (lhs, rhs) = if matches!(&*a.target, py::Expr::Name(_) | py::Expr::Attribute(_))
                {
                    (self.expr_num(&a.target), self.expr_num(&a.value))
                } else {
                    (self.expr(&a.target), self.expr(&a.value))
                };
                let ty = self.typer().operation_in_place(a.op, lhs, rhs, &a.value);
                self.target(&a.target, ty);
            }
            py::Stmt::Expr(e) => {
                if let py::Expr::Yield(y) = &*e.value {
                    let ty = match &y.value {
                        Some(v) => self.expr_num(v).stored_view(),
                        None => Ty::None,
                    };
                    self.locals.yields = self.locals.yields.join(ty);
                }
                self.container_write(&e.value)
            }
            py::Stmt::Return(r) => {
                self.locals.returns = true;
                if r.value.as_deref().is_some_and(is_empty_list) {
                    self.locals.returns_empty = true;
                    return;
                }
                self.locals.returns_other = true;
                // A tuple held as its list is returned as its box, and so is
                // a generator: a function typed to return one runs as one.
                let ty = match &r.value {
                    Some(v) => match self.expr_num(v) {
                        Ty::TupleOf(_) | Ty::Gen(_) => Ty::Object,
                        t => t,
                    },
                    None => Ty::None,
                };
                self.locals.ret = self.locals.ret.join_num(ty);
            }
            py::Stmt::For(f) => {
                self.expr(&f.iter);
                let item = self.typer().item_ty(&f.iter);
                self.target(&f.target, item);
                self.stmts(&f.body);
                self.stmts(&f.orelse);
            }
            py::Stmt::While(w) => {
                self.stmts(&w.body);
                self.stmts(&w.orelse);
            }
            // A branch whose test the types decide against is not
            // read: what it assigns never happens here.
            py::Stmt::If(i) => {
                let mut tests = vec![(Some(&*i.test), &i.body)];
                tests.extend(
                    i.elif_else_clauses
                        .iter()
                        .map(|clause| (clause.test.as_ref(), &clause.body)),
                );
                // A clause's body is reached with every earlier test
                // failed and its own held.
                let base = self.nonnone.clone();
                let mut failed = Vec::new();
                for (test, body) in tests {
                    let known =
                        test.and_then(|t| static_isinstance(self.module, t, |e| self.expr(e)));
                    self.nonnone = base.clone();
                    self.nonnone.extend(failed.iter().copied());
                    if let Some(t) = test {
                        self.nonnone.extend(settled_names(t, true));
                        failed.extend(settled_names(t, false));
                    }
                    match known {
                        Some(false) => continue,
                        Some(true) => {
                            self.stmts(body);
                            break;
                        }
                        None => self.stmts(body),
                    }
                }
                self.nonnone = base;
            }
            py::Stmt::Try(t) => {
                self.stmts(&t.body);
                for h in &t.handlers {
                    let py::ExceptHandler::ExceptHandler(h) = h;
                    if let Some(name) = &h.name {
                        // `except E as e` binds an instance of E.
                        let ty = match h.type_.as_deref() {
                            Some(py::Expr::Name(n)) => self
                                .module
                                .class_index
                                .get(n.id.as_str())
                                .map(|k| Ty::Class(*k as u16))
                                .unwrap_or(Ty::Object),
                            _ => Ty::Object,
                        };
                        self.assign(name.as_str(), ty);
                    }
                    self.stmts(&h.body);
                }
                self.stmts(&t.orelse);
                self.stmts(&t.finalbody);
            }
            // `with e as x` binds x to e: the file itself.
            py::Stmt::With(w) => {
                for item in &w.items {
                    let ty = self.expr(&item.context_expr);
                    if let Some(target) = &item.optional_vars {
                        self.target(target, ty);
                    }
                }
                self.stmts(&w.body)
            }
            py::Stmt::FunctionDef(f) => {
                let ty = self
                    .module
                    .closure_at(crate::lower::current_file(), f.range.start().to_u32())
                    .map(Ty::Closure)
                    .unwrap_or(Ty::Object);
                self.assign(f.name.as_str(), ty)
            }
            // A class of the module is not a variable: its name is the
            // class wherever it is written. What its body declares and
            // does not fix is written to its module variable here.
            py::Stmt::ClassDef(c) => {
                let Some(&k) = self.module.class_index.get(c.name.as_str()) else {
                    self.assign(c.name.as_str(), Ty::Object);
                    return;
                };
                if let Ok(declared) = crate::class_attrs::declared_in(c) {
                    for d in declared {
                        let Some(attr) = self.module.shared_attr(k, &d.name) else {
                            continue;
                        };
                        if attr.constant.is_some() {
                            continue;
                        }
                        let global = attr.global.clone();
                        let ty = self.expr(d.value);
                        self.assign(&global, ty);
                    }
                }
            }
            _ => {}
        }
    }

    fn expr(&self, e: &py::Expr) -> Ty {
        self.typer().expr(e)
    }

    fn expr_num(&self, e: &py::Expr) -> Ty {
        self.typer().expr_num(e)
    }
}

/// The parameters of `sig` every call passes None that the body of
/// `scope` never assigns.
pub(crate) fn none_params(sig: &Sig, scope: &crate::scope::Scope) -> HashSet<String> {
    sig.params
        .iter()
        .zip(&sig.none_params)
        .filter(|((p, _), none)| **none && !scope.bound.contains(p))
        .map(|((p, _), _)| p.clone())
        .collect()
}

/// The name `test` compares with None by `is`, `is not`, `==` or
/// `!=`, and whether the test holding means the name is None.
fn none_tested(test: &py::Expr) -> Option<(&str, bool)> {
    let py::Expr::Compare(c) = test else {
        return None;
    };
    let holds_means_none = match c.ops.as_ref() {
        [py::CmpOp::Is | py::CmpOp::Eq] => true,
        [py::CmpOp::IsNot | py::CmpOp::NotEq] => false,
        _ => return None,
    };
    match (&*c.left, c.comparators.as_ref()) {
        (py::Expr::Name(n), [py::Expr::NoneLiteral(_)])
        | (py::Expr::NoneLiteral(_), [py::Expr::Name(n)]) => {
            Some((n.id.as_str(), holds_means_none))
        }
        _ => None,
    }
}

/// The names an assignment target binds.
fn collect_names<'e>(target: &'e py::Expr, out: &mut Vec<&'e str>) {
    match target {
        py::Expr::Name(n) => out.push(n.id.as_str()),
        py::Expr::Tuple(t) => t.elts.iter().for_each(|e| collect_names(e, out)),
        py::Expr::List(l) => l.elts.iter().for_each(|e| collect_names(e, out)),
        py::Expr::Starred(s) => collect_names(&s.value, out),
        _ => {}
    }
}

/// The name `test` compares with None by `is` or `is not`, perhaps
/// under `not`, and whether the test holding means it is not None.
fn none_test(test: &py::Expr) -> Option<(&str, bool)> {
    match test {
        py::Expr::Compare(c) if c.ops.len() == 1 && c.comparators.len() == 1 => {
            let holds_means_not_none = match c.ops[0] {
                py::CmpOp::Is => false,
                py::CmpOp::IsNot => true,
                _ => return None,
            };
            let named = match (&*c.left, &c.comparators[0]) {
                (py::Expr::Name(n), py::Expr::NoneLiteral(_))
                | (py::Expr::NoneLiteral(_), py::Expr::Name(n)) => n,
                _ => return None,
            };
            Some((named.id.as_str(), holds_means_not_none))
        }
        py::Expr::UnaryOp(u) if matches!(u.op, py::UnaryOp::Not) => {
            let (name, holds) = none_test(&u.operand)?;
            Some((name, !holds))
        }
        _ => None,
    }
}

/// The names `test` being `truth` shows are not None: the test's own,
/// each operand of an `and` that holds, each operand of an `or` that
/// fails. The lowering settles the same, and more.
fn settled_names(test: &py::Expr, truth: bool) -> Vec<crate::InternedString> {
    match test {
        py::Expr::BoolOp(b) if (b.op == py::BoolOp::And) == truth => b
            .values
            .iter()
            .flat_map(|v| settled_names(v, truth))
            .collect(),
        _ => match none_test(test) {
            Some((name, holds)) if holds == truth => vec![crate::intern(name)],
            _ => Vec::new(),
        },
    }
}

/// Expression typing against a fixed environment. The lowering uses
/// the same rules, so what it emits agrees with what inference
/// assumed.
pub(crate) struct Typer<'a> {
    pub(crate) module: &'a Module,
    pub(crate) vars: &'a HashMap<String, Ty>,
    /// Variables of the enclosing function this body captured.
    pub(crate) outer: &'a HashMap<String, Ty>,
    /// Locals a test has shown are not None where the expression
    /// stands: a run-time number among them reads without its NONE.
    pub(crate) nonnone: Option<&'a HashSet<crate::InternedString>>,
    /// Whether this types a round of a body's local inference, where a
    /// later store may still widen what a local holds.
    pub(crate) inferring: bool,
    /// Parameters every call passes None and the body never assigns:
    /// None wherever they are read.
    pub(crate) none_params: Option<&'a HashSet<String>>,
}

/// Give the names in an assignment target a type, in a scratch
/// environment.
pub(crate) fn bind_target(vars: &mut HashMap<String, Ty>, target: &py::Expr, ty: Ty) {
    match target {
        py::Expr::Name(n) => {
            vars.insert(n.id.to_string(), ty);
        }
        py::Expr::Tuple(t) => {
            for (e, ty) in t.elts.iter().zip(unpacked(ty, &t.elts)) {
                bind_target(vars, e, ty);
            }
        }
        py::Expr::List(l) => {
            for (e, ty) in l.elts.iter().zip(unpacked(ty, &l.elts)) {
                bind_target(vars, e, ty);
            }
        }
        _ => {}
    }
}

/// What each of `targets` receives when a value of type `ty` is
/// unpacked into them: the shape's own elements from a tuple of that
/// arity, the element type of a list or string, undecided from a value
/// still undecided, and a dynamic value otherwise or wherever a starred
/// target takes a slice.
pub(crate) fn unpacked(ty: Ty, targets: &[py::Expr]) -> Vec<Ty> {
    let starred = targets.iter().any(|t| matches!(t, py::Expr::Starred(_)));
    let each = match ty {
        Ty::Tuple(k) if !starred => {
            let shape = tuple_shape(k);
            if shape.len() == targets.len() {
                return shape;
            }
            Ty::Object
        }
        Ty::List(e) if !starred => e.ty(),
        Ty::Str if !starred => Ty::Str,
        // Not yet typed: what the targets get is decided with it.
        Ty::Unknown => Ty::Unknown,
        _ => Ty::Object,
    };
    vec![each; targets.len()]
}

/// Whether `body` stores to a class attribute, `C.X = v`, which makes
/// the function a writer of the module variable behind it.
pub(crate) fn writes_class_attrs(class_index: &HashMap<String, usize>, body: &[py::Stmt]) -> bool {
    !class_attr_writes(class_index, body).is_empty()
}

/// The classes and attribute names `body` stores to as `C.X = v`.
pub(crate) fn class_attr_writes(
    class_index: &HashMap<String, usize>,
    body: &[py::Stmt],
) -> Vec<(usize, String)> {
    use py::visitor::{Visitor, walk_expr, walk_stmt};
    struct Finder<'a> {
        classes: &'a HashMap<String, usize>,
        found: Vec<(usize, String)>,
    }
    impl Finder<'_> {
        fn target(&mut self, t: &py::Expr) {
            match t {
                py::Expr::Attribute(a) => {
                    if let Some(k) = crate::class_attrs::class_named(self.classes, &a.value) {
                        self.found.push((k, a.attr.to_string()));
                    }
                }
                py::Expr::Tuple(t) => t.elts.iter().for_each(|e| self.target(e)),
                py::Expr::List(l) => l.elts.iter().for_each(|e| self.target(e)),
                py::Expr::Starred(s) => self.target(&s.value),
                _ => {}
            }
        }
    }
    impl<'a> Visitor<'a> for Finder<'_> {
        fn visit_stmt(&mut self, s: &'a py::Stmt) {
            match s {
                py::Stmt::Assign(a) => a.targets.iter().for_each(|t| self.target(t)),
                py::Stmt::AugAssign(a) => self.target(&a.target),
                py::Stmt::AnnAssign(a) => self.target(&a.target),
                py::Stmt::For(f) => self.target(&f.target),
                // A nested function's stores are its own.
                py::Stmt::FunctionDef(_) => return,
                _ => {}
            }
            walk_stmt(self, s);
        }
        fn visit_expr(&mut self, e: &'a py::Expr) {
            if let py::Expr::Named(n) = e {
                self.target(&n.target);
            }
            walk_expr(self, e);
        }
    }
    let mut f = Finder {
        classes: class_index,
        found: Vec::new(),
    };
    for s in body {
        f.visit_stmt(s);
    }
    f.found
}

pub(crate) fn is_name(e: &py::Expr, name: &str) -> bool {
    matches!(e, py::Expr::Name(n) if n.id.as_str() == name)
}

/// What `isinstance(x, C)` is known to be from `x`'s static type, for
/// `C` the module's class `k`: false when `x` is an instance of a class
/// that neither derives from `C` nor is derived from it, or no instance
/// at all. An instance of `C`, of a base of `C` or of a subclass may
/// be None, a subclass instance or a base one, so nothing is known.
pub(crate) fn isinstance_of_class(module: &Module, ty: Ty, k: usize) -> Option<bool> {
    match ty {
        Ty::Class(c) => {
            let c = c as usize;
            if module.is_subclass(c, k) || module.is_subclass(k, c) {
                None
            } else {
                Some(false)
            }
        }
        Ty::Classes(s) => {
            let related = class_set_members(s)
                .into_iter()
                .any(|c| module.is_subclass(c as usize, k) || module.is_subclass(k, c as usize));
            if related { None } else { Some(false) }
        }
        Ty::Object | Ty::Unknown => None,
        _ => Some(false),
    }
}

/// What `isinstance(x, name)` is known to be from `x`'s static type,
/// for `name` a builtin type.
pub(crate) fn isinstance_of_builtin(name: &str, ty: Ty) -> Option<bool> {
    Some(match (name, ty) {
        ("object", _) => true,
        ("int", Ty::Int | Ty::Bool) => true,
        ("bool", Ty::Bool) => true,
        ("float", Ty::Float) => true,
        ("str", Ty::Str) => true,
        ("bytes", Ty::Bytes) => true,
        // An array is a list with an array element kind, and a list of
        // its own in Python's eyes.
        ("list", Ty::List(e)) => !matches!(e, Elem::Array(_)),
        ("array", Ty::List(Elem::Array(_))) => true,
        ("tuple", Ty::Tuple(_)) => true,
        ("dict", Ty::Dict(_)) => true,
        ("set", Ty::Set(k)) => !set_shape(k).1,
        ("frozenset", Ty::Set(k)) => set_shape(k).1,
        (_, Ty::Object | Ty::Unknown) => return None,
        _ => false,
    })
}

/// What a branch test is known to be from the static types: an
/// `isinstance(x, T)` of a variable `x` against a class of the module
/// or a builtin type name, possibly under `not`. `None` where nothing
/// is known, or the test is anything else.
pub(crate) fn static_isinstance(
    module: &Module,
    test: &py::Expr,
    ty_of: impl Fn(&py::Expr) -> Ty,
) -> Option<bool> {
    match test {
        py::Expr::UnaryOp(u) if matches!(u.op, py::UnaryOp::Not) => {
            static_isinstance(module, &u.operand, ty_of).map(|b| !b)
        }
        py::Expr::Call(c)
            if is_name(&c.func, "isinstance")
                && c.arguments.args.len() == 2
                && c.arguments.keywords.is_empty()
                && matches!(c.arguments.args[0], py::Expr::Name(_)) =>
        {
            let py::Expr::Name(class) = &c.arguments.args[1] else {
                return None;
            };
            let ty = ty_of(&c.arguments.args[0]);
            match module.class_index.get(class.id.as_str()) {
                Some(&k) => isinstance_of_class(module, ty, k),
                None => isinstance_of_builtin(class.id.as_str(), ty),
            }
        }
        _ => None,
    }
}

/// `super()` with no arguments.
pub(crate) fn is_super_call(e: &py::Expr) -> bool {
    matches!(e, py::Expr::Call(c) if is_name(&c.func, "super") && c.arguments.args.is_empty())
}

/// The number the library's dynamic arithmetic switches on.
pub(crate) fn arith_code(op: py::Operator) -> i64 {
    match op {
        py::Operator::Add => 0,
        py::Operator::Sub => 1,
        py::Operator::Mult => 2,
        py::Operator::Div => 3,
        py::Operator::FloorDiv => 4,
        py::Operator::Mod => 5,
        py::Operator::Pow => 6,
        py::Operator::BitAnd => 7,
        py::Operator::BitOr => 8,
        py::Operator::BitXor => 9,
        py::Operator::LShift => 10,
        py::Operator::RShift => 11,
        py::Operator::MatMult => 12,
    }
}

/// Every operator a class can define a method for.
pub(crate) const OPERATORS: [py::Operator; 13] = [
    py::Operator::Add,
    py::Operator::Sub,
    py::Operator::Mult,
    py::Operator::Div,
    py::Operator::FloorDiv,
    py::Operator::Mod,
    py::Operator::Pow,
    py::Operator::MatMult,
    py::Operator::BitAnd,
    py::Operator::BitOr,
    py::Operator::BitXor,
    py::Operator::LShift,
    py::Operator::RShift,
];

/// Whether `name` is the method of one of [`OPERATORS`].
pub(crate) fn is_operator_method(name: &str) -> bool {
    OPERATORS.iter().any(|op| dunder_name(*op) == name)
}

thread_local! {
    /// Names of the classes the program's lowering made an instance of
    /// a dynamic value, that define or inherit a dunder the library
    /// reaches with boxes.
    static HELD: std::cell::RefCell<HashSet<String>> = std::cell::RefCell::new(HashSet::default());
    static NEW_HOLD: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Where the first hold [`new_hold`] answers for was made, for the
    /// type trace.
    static FIRST_HOLD: std::cell::RefCell<Option<String>> = const { std::cell::RefCell::new(None) };
}

/// Note what a value of type `from` converted to `to` makes dynamic:
/// the instances it holds, by class, that `to` does not type. A held
/// instance exposes its fields and what its methods return.
pub(crate) fn note_held(module: &Module, from: Ty, to: Ty) {
    if !crate::records::watching() {
        return;
    }
    let mut typed = HashSet::default();
    held_classes(module, to, &mut HashSet::default(), &mut |c| {
        typed.insert(c);
    });
    let mut work = Vec::new();
    held_classes(module, from, &mut HashSet::default(), &mut |c| {
        if !typed.contains(&c) {
            work.push(c);
        }
    });
    for c in exposed_classes(module, work) {
        if !module.held.contains(&c) {
            NEW_HOLD.with(|n| n.set(true));
        }
        HELD.with(|h| h.borrow_mut().insert(module.classes[c].name.to_string()));
    }
}

/// Whether [`note_held`] noted a class the reading did not hold, since
/// the last [`take_held`]: the program is read again.
pub(crate) fn new_hold() -> bool {
    NEW_HOLD.with(|n| n.get())
}

/// Record `site` as where the first new hold was made, once.
pub(crate) fn note_hold_site(site: impl FnOnce() -> String) {
    if new_hold() {
        FIRST_HOLD.with(|f| {
            let mut f = f.borrow_mut();
            if f.is_none() {
                *f = Some(site());
            }
        });
    }
}

/// Where the first new hold since the last [`take_held`] was made.
pub(crate) fn first_hold_site() -> Option<String> {
    FIRST_HOLD.with(|f| f.borrow().clone())
}

/// `start` with every class a dynamic value of one of them exposes,
/// through its fields and what its methods return, kept where the class
/// has a dunder the library reaches with boxes.
fn exposed_classes(module: &Module, mut work: Vec<usize>) -> Vec<usize> {
    let mut done = HashSet::default();
    let mut exposed = HashSet::default();
    let mut out = Vec::new();
    while let Some(c) = work.pop() {
        if c >= module.classes.len() || !done.insert(c) {
            continue;
        }
        if has_boxed_entry(module, c) {
            out.push(c);
        }
        let mut more: Vec<Ty> = module.classes[c].fields.iter().map(|(_, t)| *t).collect();
        let mut k = Some(c);
        while let Some(at) = k {
            for m in &module.classes[at].methods {
                if let Some((sig, _)) = module.method_sig_fixed(c, m) {
                    more.push(sig.ret);
                }
            }
            k = module.classes[at].base;
        }
        for t in more {
            held_classes(module, t, &mut exposed, &mut |d| work.push(d));
        }
    }
    out
}

/// Every class whose instances a value of `ty` holds directly or in a
/// container, with the classes deriving from it.
fn held_classes(module: &Module, ty: Ty, seen: &mut HashSet<Ty>, each: &mut impl FnMut(usize)) {
    if !seen.insert(ty) {
        return;
    }
    match ty {
        Ty::Class(k) => {
            for c in module.class_range(k as usize) {
                each(c);
            }
        }
        Ty::Classes(s) => {
            for k in class_set_members(s) {
                held_classes(module, Ty::Class(k), seen, each);
            }
        }
        Ty::List(e) | Ty::MaybeList(e) => held_classes(module, e.ty(), seen, each),
        Ty::MaybeTuple(k) => held_classes(module, Ty::Tuple(k), seen, each),
        Ty::Tuple(k) => {
            for t in tuple_shape(k) {
                held_classes(module, t, seen, each);
            }
        }
        Ty::Dict(k) => {
            let (key, value) = dict_shape(k);
            held_classes(module, key, seen, each);
            held_classes(module, value, seen, each);
        }
        Ty::Set(k) => held_classes(module, set_shape(k).0, seen, each),
        // A generator held as a dynamic value yields dynamic values.
        Ty::Gen(k) if k > 0 => held_classes(module, gen_yield(k), seen, each),
        _ => {}
    }
}

/// Whether class `c` defines or inherits a method [`boxed_entry`] names.
fn has_boxed_entry(module: &Module, c: usize) -> bool {
    let mut k = Some(c);
    while let Some(at) = k {
        if module.classes[at].methods.iter().any(|m| boxed_entry(m)) {
            return true;
        }
        k = module.classes[at].base;
    }
    false
}

/// The classes [`note_held`] noted since the last call, by name.
pub(crate) fn take_held() -> HashSet<String> {
    NEW_HOLD.with(|n| n.set(false));
    FIRST_HOLD.with(|f| f.borrow_mut().take());
    HELD.with(|h| std::mem::take(&mut *h.borrow_mut()))
}

/// Whether `body` reads names by their text: `eval`, `exec`,
/// `globals()`, `vars()` or `locals()`, through which any class may
/// become a dynamic value.
pub(crate) fn reads_names_by_text(body: &[py::Stmt]) -> bool {
    use ruff_python_ast::visitor::{Visitor, walk_expr};
    struct Finds(bool);
    impl<'a> Visitor<'a> for Finds {
        fn visit_expr(&mut self, e: &'a py::Expr) {
            if let py::Expr::Name(n) = e
                && matches!(
                    n.id.as_str(),
                    "eval" | "exec" | "globals" | "vars" | "locals"
                )
            {
                self.0 = true;
            }
            walk_expr(self, e);
        }
    }
    let mut finds = Finds(false);
    finds.visit_body(body);
    finds.0
}

/// The methods the library and the generated dispatchers reach with
/// boxed arguments besides the calls in view: the operator methods and
/// their reflected forms, the comparison and item methods, and
/// `__call__`. For a class held as a dynamic
/// value their own function keeps dynamic parameters whatever the calls
/// pass, and a typed call goes to an instance for its types; any other
/// class's are typed by the calls in view, see [`Module::held`].
pub(crate) fn boxed_entry(name: &str) -> bool {
    matches!(
        name,
        "__getitem__"
            | "__setitem__"
            | "__delitem__"
            | "__contains__"
            | "__call__"
            | "__eq__"
            | "__ne__"
            | "__lt__"
            | "__le__"
            | "__gt__"
            | "__ge__"
            | "__round__"
    ) || is_operator_method(name)
        || OPERATORS
            .iter()
            .any(|op| reflected_dunder_name(*op) == name || in_place_dunder_name(*op) == name)
}

/// The method a class defines to take part in `op=` as itself.
pub(crate) fn in_place_dunder_name(op: py::Operator) -> &'static str {
    match op {
        py::Operator::Add => "__iadd__",
        py::Operator::Sub => "__isub__",
        py::Operator::Mult => "__imul__",
        py::Operator::Div => "__itruediv__",
        py::Operator::FloorDiv => "__ifloordiv__",
        py::Operator::Mod => "__imod__",
        py::Operator::Pow => "__ipow__",
        py::Operator::MatMult => "__imatmul__",
        py::Operator::BitAnd => "__iand__",
        py::Operator::BitOr => "__ior__",
        py::Operator::BitXor => "__ixor__",
        py::Operator::LShift => "__ilshift__",
        py::Operator::RShift => "__irshift__",
    }
}

/// The method a class defines to take part in `op`.
pub(crate) fn dunder_name(op: py::Operator) -> &'static str {
    match op {
        py::Operator::Add => "__add__",
        py::Operator::Sub => "__sub__",
        py::Operator::Mult => "__mul__",
        py::Operator::Div => "__truediv__",
        py::Operator::FloorDiv => "__floordiv__",
        py::Operator::Mod => "__mod__",
        py::Operator::Pow => "__pow__",
        py::Operator::MatMult => "__matmul__",
        py::Operator::BitAnd => "__and__",
        py::Operator::BitOr => "__or__",
        py::Operator::BitXor => "__xor__",
        py::Operator::LShift => "__lshift__",
        py::Operator::RShift => "__rshift__",
    }
}

/// The reflected method of `op`, tried on the right operand when the
/// left one has no method for it: `__radd__` for `+`.
pub(crate) fn reflected_dunder_name(op: py::Operator) -> &'static str {
    match op {
        py::Operator::Add => "__radd__",
        py::Operator::Sub => "__rsub__",
        py::Operator::Mult => "__rmul__",
        py::Operator::Div => "__rtruediv__",
        py::Operator::FloorDiv => "__rfloordiv__",
        py::Operator::Mod => "__rmod__",
        py::Operator::Pow => "__rpow__",
        py::Operator::MatMult => "__rmatmul__",
        py::Operator::BitAnd => "__rand__",
        py::Operator::BitOr => "__ror__",
        py::Operator::BitXor => "__rxor__",
        py::Operator::LShift => "__rlshift__",
        py::Operator::RShift => "__rrshift__",
    }
}

/// What `left op right` produces. `/` is always a float on numbers,
/// `**` with a negative literal exponent too.
pub(crate) fn binop(op: py::Operator, l: Ty, r: Ty, right: &py::Expr) -> Ty {
    if let Some(ty) = crate::lower::num::num_binop(op, l, r, right) {
        return ty;
    }
    let (l, r) = (l.boxed_view(), r.boxed_view());
    match op {
        // A `%` format.
        py::Operator::Mod if l == Ty::Str => Ty::Str,
        py::Operator::Mod if l == Ty::Bytes => Ty::Bytes,
        py::Operator::Add if l == Ty::Bytes && r == Ty::Bytes => Ty::Bytes,
        py::Operator::Mult
            if (l == Ty::Bytes && matches!(r, Ty::Int | Ty::Bool))
                || (matches!(l, Ty::Int | Ty::Bool) && r == Ty::Bytes) =>
        {
            Ty::Bytes
        }
        py::Operator::Div if l.is_numeric() && r.is_numeric() => Ty::Float,
        // `int ** int` is an int only when the exponent is visibly not
        // negative; otherwise Python's answer may be a float, and the
        // value decides at run time.
        py::Operator::Pow if l.is_numeric() && r.is_numeric() => {
            if l == Ty::Float || r == Ty::Float {
                Ty::Float
            } else if nonnegative_literal(right) {
                // Few ints to a power this high fit a word.
                if int_literal(right).is_none_or(|n| n >= 16) {
                    Ty::Object
                } else {
                    crate::bigint::int()
                }
            } else if l == Ty::Unknown || r == Ty::Unknown {
                Ty::Unknown
            } else {
                Ty::Object
            }
        }
        py::Operator::Add if l == Ty::Str && r == Ty::Str => Ty::Str,
        // `& | ^` of two bools is a bool.
        py::Operator::BitAnd | py::Operator::BitOr | py::Operator::BitXor
            if l == Ty::Bool && r == Ty::Bool =>
        {
            Ty::Bool
        }
        // Two sets make a set of the left one's kind, of either's
        // elements.
        py::Operator::BitAnd | py::Operator::BitOr | py::Operator::Sub | py::Operator::BitXor
            if let (Ty::Set(a), Ty::Set(b)) = (l, r) =>
        {
            let ((ea, frozen), (eb, _)) = (set_shape(a), set_shape(b));
            set_of(ea.join(eb), frozen)
        }
        // Two dicts merge into one of either's keys and values.
        py::Operator::BitOr if let (Ty::Dict(a), Ty::Dict(b)) = (l, r) => {
            let ((ka, va), (kb, vb)) = (dict_shape(a), dict_shape(b));
            dict_of(ka.join(kb), va.join(vb))
        }
        // A set less, or cut to, another value holds values of its own:
        // the other is a set only the runtime knows, or the TypeError.
        py::Operator::BitAnd | py::Operator::Sub
            if matches!(l, Ty::Set(_)) && matches!(r, Ty::Object) =>
        {
            l
        }
        py::Operator::Add if matches!(l, Ty::List(_)) && l == r => l,
        // Lists of numbers of two kinds concatenate into a list of
        // run-time numbers.
        py::Operator::Add
            if let (Ty::List(a), Ty::List(b)) = (l, r)
                && let (Some(ma), Some(mb)) = (a.ty().mask(), b.ty().mask())
                && crate::lower::num::enabled() =>
        {
            Ty::List(Elem::Num(ma | mb))
        }
        // Two shapes concatenate into one.
        py::Operator::Add if let (Ty::Tuple(a), Ty::Tuple(b)) = (l, r) => {
            let mut elems = tuple_shape(a);
            elems.extend(tuple_shape(b));
            tuple_of(elems)
        }
        py::Operator::Mult if matches!(l, Ty::List(_)) && matches!(r, Ty::Int | Ty::Bool) => l,
        py::Operator::Mult if matches!(r, Ty::List(_)) && matches!(l, Ty::Int | Ty::Bool) => r,
        // A list times a dynamic value is the list or a TypeError.
        py::Operator::Mult if matches!(l, Ty::List(_)) && r == Ty::Object => l,
        py::Operator::Mult if matches!(r, Ty::List(_)) && l == Ty::Object => r,
        // A repeated tuple has no shape the count does not decide.
        py::Operator::Mult
            if (matches!(l, Ty::Tuple(_)) && matches!(r, Ty::Int | Ty::Bool))
                || (matches!(r, Ty::Tuple(_)) && matches!(l, Ty::Int | Ty::Bool)) =>
        {
            Ty::Object
        }
        py::Operator::Mult
            if (l == Ty::Str && matches!(r, Ty::Int | Ty::Bool))
                || (matches!(l, Ty::Int | Ty::Bool) && r == Ty::Str) =>
        {
            Ty::Str
        }
        py::Operator::Add | py::Operator::Sub | py::Operator::Mult | py::Operator::LShift
            if matches!((l, r), (Ty::Int | Ty::Bool, Ty::Int | Ty::Bool)) =>
        {
            crate::bigint::int()
        }
        // Only the least int divided by -1 leaves the word.
        py::Operator::FloorDiv
            if matches!((l, r), (Ty::Int | Ty::Bool, Ty::Int | Ty::Bool))
                && int_literal(right).is_none_or(|n| n == -1) =>
        {
            crate::bigint::int()
        }
        _ if matches!(l, Ty::Str | Ty::Bytes) || matches!(r, Ty::Str | Ty::Bytes) => {
            if l == Ty::Unknown || r == Ty::Unknown {
                Ty::Unknown
            } else {
                Ty::Object
            }
        }
        _ => l.arith(r),
    }
}

/// Call arguments with each `*name` whose tuple shape is known spread
/// into that many element reads, and no other starred argument. None
/// when there is no starred argument, or one that is not such a name.
pub(crate) fn spread_starred(
    args: &[py::Expr],
    ty_of: impl Fn(&py::Expr) -> Ty,
) -> Option<Vec<py::Expr>> {
    if !args.iter().any(|a| matches!(a, py::Expr::Starred(_))) {
        return None;
    }
    let mut out = Vec::with_capacity(args.len() + 2);
    for a in args {
        let py::Expr::Starred(s) = a else {
            out.push(a.clone());
            continue;
        };
        // Only a name is read more than once without effect.
        let py::Expr::Name(_) = &*s.value else {
            return None;
        };
        let Ty::Tuple(k) = ty_of(&s.value) else {
            return None;
        };
        for i in 0..tuple_shape(k).len() {
            out.push(py::Expr::Subscript(py::ExprSubscript {
                node_index: Default::default(),
                range: s.range,
                value: s.value.clone(),
                slice: Box::new(py::Expr::NumberLiteral(py::ExprNumberLiteral {
                    node_index: Default::default(),
                    range: s.range,
                    value: py::Number::Int(py::Int::from(i as u64)),
                })),
                ctx: py::ExprContext::Load,
            }));
        }
    }
    Some(out)
}

/// The mode `open(path, mode)` names, when it is a literal; `r` when
/// left out. None when it is computed.
pub(crate) fn open_mode(c: &py::ExprCall) -> Option<Mode> {
    let mode = c
        .arguments
        .args
        .get(1)
        .or_else(|| c.arguments.find_keyword("mode").map(|k| &k.value));
    match mode {
        None => Some(Mode::Text),
        Some(py::Expr::StringLiteral(s)) => Some(Mode::of(s.value.to_str())),
        Some(_) => None,
    }
}

/// The value of an integer literal, possibly negated.
pub(crate) fn int_literal(e: &py::Expr) -> Option<i64> {
    match e {
        py::Expr::NumberLiteral(n) => match &n.value {
            py::Number::Int(i) => i.as_i64(),
            _ => None,
        },
        py::Expr::UnaryOp(u) if u.op == py::UnaryOp::USub => int_literal(&u.operand)?.checked_neg(),
        py::Expr::UnaryOp(u) if u.op == py::UnaryOp::UAdd => int_literal(&u.operand),
        _ => None,
    }
}

/// The element a literal subscript names in a tuple of `len` elements,
/// counting from the end when negative; None when it is not a literal
/// or is out of range.
pub(crate) fn constant_index(e: &py::Expr, len: usize) -> Option<usize> {
    let i = int_literal(e)?;
    let i = if i < 0 { i + len as i64 } else { i };
    (0..len as i64).contains(&i).then_some(i as usize)
}

/// The indexes a slice with literal bounds selects from a sequence of
/// `len` elements, by Python's rules.
pub(crate) fn tuple_slice(len: usize, slice: &py::ExprSlice) -> Option<Vec<usize>> {
    let n = len as i64;
    let literal = |e: &Option<Box<py::Expr>>| -> Option<Option<i64>> {
        match e {
            None => Some(None),
            Some(e) => int_literal(e).map(Some),
        }
    };
    let step = literal(&slice.step)?.unwrap_or(1);
    if step == 0 {
        return None;
    }
    let (lo, hi) = if step > 0 { (0, n) } else { (-1, n - 1) };
    let bound = |v: Option<i64>, default: i64| match v {
        None => default,
        Some(v) if v < 0 => (v + n).clamp(lo, hi),
        Some(v) => v.clamp(lo, hi),
    };
    let (start, stop) = if step > 0 {
        (
            bound(literal(&slice.lower)?, 0),
            bound(literal(&slice.upper)?, n),
        )
    } else {
        (
            bound(literal(&slice.lower)?, n - 1),
            bound(literal(&slice.upper)?, -1),
        )
    };
    let mut out = Vec::new();
    let mut i = start;
    while (step > 0 && i < stop) || (step < 0 && i > stop) {
        out.push(i as usize);
        i += step;
    }
    Some(out)
}

fn nonnegative_literal(e: &py::Expr) -> bool {
    matches!(e, py::Expr::NumberLiteral(n) if matches!(n.value, py::Number::Int(_)))
        || matches!(e, py::Expr::UnaryOp(u) if u.op == py::UnaryOp::UAdd
            && matches!(&*u.operand, py::Expr::NumberLiteral(_)))
}

impl Typer<'_> {
    /// The element type of `elt` under the loop variables of
    /// `generators`: what a comprehension over them produces, or
    /// `Unknown` while that is not yet typed.
    pub(crate) fn comprehension_elem(
        &self,
        generators: &[py::Comprehension],
        elt: &py::Expr,
    ) -> Ty {
        let vars = self.comprehension_vars(generators);
        let inner = Typer {
            module: self.module,
            vars: &vars,
            outer: self.outer,
            nonnone: None,
            inferring: false,
            none_params: None,
        };
        inner.expr_num(elt)
    }

    /// The key and value types of a dict comprehension.
    fn comprehension_pair(
        &self,
        generators: &[py::Comprehension],
        key: &py::Expr,
        value: &py::Expr,
    ) -> (Ty, Ty) {
        let vars = self.comprehension_vars(generators);
        let inner = Typer {
            module: self.module,
            vars: &vars,
            outer: self.outer,
            nonnone: None,
            inferring: false,
            none_params: None,
        };
        (inner.expr(key), inner.expr(value))
    }

    /// The key and value types of the pairs `e` yields, for a dict
    /// built from them: a comprehension or list of two-element tuples.
    pub(crate) fn pair_elem(&self, e: &py::Expr) -> Option<[Ty; 2]> {
        let elem = match e {
            py::Expr::ListComp(py::ExprListComp {
                generators, elt, ..
            })
            | py::Expr::Generator(py::ExprGenerator {
                generators, elt, ..
            }) => self.comprehension_elem(generators, elt),
            other => self.expr(other).element()?,
        };
        if elem == Ty::Unknown {
            return Some([Ty::Unknown, Ty::Unknown]);
        }
        match elem.tuple_elems()?.as_slice() {
            [k, v] => Some([*k, *v]),
            _ => None,
        }
    }

    /// The variables in scope inside a comprehension: this scope's, with
    /// each generator's target bound to what one round of it yields,
    /// where a later generator sees the earlier targets.
    pub(crate) fn comprehension_vars(
        &self,
        generators: &[py::Comprehension],
    ) -> HashMap<String, Ty> {
        let mut vars = self.vars.clone();
        for g in generators {
            let item = Typer {
                module: self.module,
                vars: &vars,
                outer: self.outer,
                nonnone: None,
                inferring: false,
                none_params: None,
            }
            .item_ty(&g.iter);
            bind_target(&mut vars, &g.target, item);
        }
        vars
    }

    /// What iterating `e` yields, a comprehension's elements included:
    /// what a container built from `e` holds.
    pub(crate) fn iter_elem(&self, e: &py::Expr) -> Ty {
        match e {
            py::Expr::Generator(py::ExprGenerator {
                generators, elt, ..
            })
            | py::Expr::ListComp(py::ExprListComp {
                generators, elt, ..
            })
            | py::Expr::SetComp(py::ExprSetComp {
                generators, elt, ..
            }) => self.comprehension_elem(generators, elt),
            other => self.item_ty(other),
        }
    }

    /// What one round of iterating `iter` binds: an int from `range`,
    /// the (index, element) pair from `enumerate`, else an element of
    /// the iterable.
    pub(crate) fn item_ty(&self, iter: &py::Expr) -> Ty {
        if let py::Expr::Call(c) = iter
            && let py::Expr::Name(n) = &*c.func
            && !self.is_variable(n.id.as_str())
            && c.arguments.keywords.is_empty()
        {
            match (n.id.as_str(), c.arguments.args.len()) {
                ("range", 1..=3) => return Ty::Int,
                ("enumerate", 1 | 2) => {
                    let item = match &c.arguments.args[0] {
                        zip @ py::Expr::Call(z)
                            if is_name(&z.func, "zip") && !self.is_variable("zip") =>
                        {
                            self.item_ty(zip)
                        }
                        e => self.expr(e).element().unwrap_or(Ty::Object),
                    };
                    return tuple_of(vec![Ty::Int, item]);
                }
                // One element of each sequence, while all last.
                ("zip", 2..=8)
                    if !c
                        .arguments
                        .args
                        .iter()
                        .any(|a| matches!(a, py::Expr::Starred(_))) =>
                {
                    let items = c
                        .arguments
                        .args
                        .iter()
                        .map(|a| self.expr(a).element().unwrap_or(Ty::Object))
                        .collect();
                    return tuple_of(items);
                }
                _ => {}
            }
        }
        // A list or tuple or None iterates as the list or the tuple:
        // None raises there.
        let seq = match self.expr_num(iter) {
            t @ (Ty::MaybeList(_) | Ty::MaybeTuple(_)) => t.present(),
            t @ Ty::TupleOf(_) => t,
            t => t.boxed_view(),
        };
        seq.element().unwrap_or(Ty::Object)
    }

    /// Whether `test`, a None test of a parameter only ever passed
    /// None, holds: it always does or never does.
    pub(crate) fn none_fold(&self, test: &py::Expr) -> Option<bool> {
        let (name, holds_means_none) = none_tested(test)?;
        self.none_params?.contains(name).then_some(holds_means_none)
    }

    /// Which branch of a conditional expression on `test` is ever taken:
    /// of a None test as above, and of `hasattr(x, "name")` where `x` is a
    /// value of one builtin type.
    pub(crate) fn taken(&self, test: &py::Expr) -> Option<bool> {
        if let Some(holds) = self.none_fold(test) {
            return Some(holds);
        }
        let (of, attr) = presence_tested(test)?;
        let ty = self.expr(of);
        is_builtin_value(ty).then(|| builtin_presence(self.module, ty, attr))
    }

    /// What `l op= r` gives: what the instance's method in place returns,
    /// or what `l op r` does. Where that method may decline, or only a
    /// derived class has it, any value.
    pub(crate) fn operation_in_place(
        &self,
        op: py::Operator,
        l: Ty,
        r: Ty,
        right: &py::Expr,
    ) -> Ty {
        let name = in_place_dunder_name(op);
        let k = match l {
            Ty::Class(k) => k,
            Ty::Classes(s)
                if class_set_members(s)
                    .into_iter()
                    .any(|k| self.module.reaches(k as usize, name)) =>
            {
                return Ty::Object;
            }
            _ => return self.operation(op, l, r, right),
        };
        if !self.module.reaches(k as usize, name) {
            return self.operation(op, l, r, right);
        }
        match self.module.method_sig(k as usize, name) {
            Some((sig, fname)) if sig.params.len() == 2 && !crate::protocol::declines(name) => self
                .module
                .instance_ret(fname, sig, &[Ty::Unknown, r.boxed_view()]),
            _ => Ty::Object,
        }
    }

    /// What `l op r` gives: an instance takes part through
    /// its class's method, and the result is what that method returns.
    /// An instance of one of several classes gives what their methods
    /// do, joined; a class without one raises.
    pub(crate) fn operation(&self, op: py::Operator, l: Ty, r: Ty, right: &py::Expr) -> Ty {
        let method = |k: u16, name: &str, arg: Ty| {
            let (sig, fname) = self.module.method_sig(k as usize, name)?;
            Some(if sig.params.len() == 2 {
                self.module
                    .instance_ret(fname, sig, &[Ty::Unknown, arg.boxed_view()])
            } else {
                sig.ret
            })
        };
        let over_set = |s: u16, name: &str, arg: Ty| {
            class_set_members(s)
                .into_iter()
                .filter_map(|k| method(k, name, arg))
                .reduce(|a, b| self.module.join_classes(a, b))
        };
        match (l, r) {
            (Ty::Class(k), _) => {
                if let Some(ty) = method(k, dunder_name(op), r) {
                    return ty;
                }
            }
            (Ty::Classes(s), _) => {
                if let Some(ty) = over_set(s, dunder_name(op), r) {
                    return ty;
                }
            }
            (l, Ty::Classes(s)) if l != Ty::Object => {
                if let Some(ty) = over_set(s, reflected_dunder_name(op), l) {
                    return ty;
                }
            }
            // The value on the right may be an instance that answers.
            (Ty::Set(_), Ty::Object) if self.module.any_has(reflected_dunder_name(op)) => {
                return Ty::Object;
            }
            _ => {}
        }
        binop(op, l, r, right)
    }

    /// A value of type `t` a test has shown is not None.
    pub(crate) fn not_none(&self, t: Ty) -> Ty {
        match t {
            Ty::Num(m) => Ty::num(m & !Ty::NUM_NONE),
            Ty::MaybeList(e) => Ty::List(e),
            Ty::MaybeTuple(k) => Ty::Tuple(k),
            Ty::None if self.inferring => Ty::Unknown,
            t => t,
        }
    }

    /// Whether `name` is a variable of this scope, an enclosing one or
    /// the module, so a builtin of that name is shadowed.
    fn is_variable(&self, name: &str) -> bool {
        self.vars.contains_key(name)
            || self.outer.contains_key(name)
            || self.module.globals.contains_key(name)
    }

    /// The type of `e` as a reader without an arm for [`Ty::Num`] sees
    /// it: such a value is read as its box.
    pub(crate) fn expr(&self, e: &py::Expr) -> Ty {
        self.expr_num(e).boxed_view()
    }

    /// The type of `e`, a [`Ty::Num`] as itself: for the readers that
    /// compute on its parts (an assignment to a local, arithmetic).
    pub(crate) fn expr_num(&self, e: &py::Expr) -> Ty {
        match e {
            py::Expr::NumberLiteral(n) => match &n.value {
                py::Number::Int(i) if i.as_i64().is_none() => Ty::Object,
                py::Number::Int(_) => Ty::Int,
                py::Number::Float(_) => Ty::Float,
                py::Number::Complex { .. } => Ty::Object,
            },
            py::Expr::BooleanLiteral(_) => Ty::Bool,
            py::Expr::NoneLiteral(_) => Ty::None,
            py::Expr::StringLiteral(_) | py::Expr::FString(_) => Ty::Str,
            py::Expr::BytesLiteral(_) => Ty::Bytes,
            py::Expr::Name(n) => {
                let name = n.id.as_str();
                if let Some(held @ (Ty::Num(_) | Ty::None)) = self.vars.get(name)
                    && self
                        .nonnone
                        .is_some_and(|set| set.contains(&crate::intern(name)))
                {
                    match *held {
                        Ty::Num(m) => return Ty::num(m & !Ty::NUM_NONE),
                        // While a body's locals are inferred, one only None
                        // so far is nothing yet where it is not None.
                        _ if self.inferring => return Ty::Unknown,
                        _ => {}
                    }
                }
                if let Some(ty) = self
                    .vars
                    .get(name)
                    .or_else(|| self.outer.get(name))
                    .or_else(|| self.module.globals.get(name))
                {
                    return *ty;
                }
                if name == "__name__" || name == "__file__" {
                    return Ty::Str;
                }
                if let Some(m) = self.module.imported_name(name) {
                    return if matches!(m, crate::stdlib::Member::Func { .. }) {
                        Ty::Object
                    } else {
                        member_ty(m)
                    };
                }
                if let Some(&k) = self.module.func_values.get(name) {
                    return Ty::Func(k);
                }
                if !self.module.funcs.contains_key(name)
                    && !self.module.class_index.contains_key(name)
                    && let Some(k) = builtin_index(name)
                {
                    return Ty::Builtin(k);
                }
                Ty::Object
            }
            py::Expr::BinOp(b) => {
                match crate::overflow::constant_is_wide(e) {
                    Some(true) => return Ty::Object,
                    Some(false) => return Ty::Int,
                    None => {}
                }
                let l = self.expr_num(&b.left);
                let r = self.expr_num(&b.right);
                self.operation(b.op, l, r, &b.right)
            }
            py::Expr::UnaryOp(u) => match u.op {
                py::UnaryOp::Not => Ty::Bool,
                py::UnaryOp::Invert => match self.expr(&u.operand) {
                    Ty::Int | Ty::Bool => Ty::Int,
                    Ty::Unknown => Ty::Unknown,
                    _ => Ty::Object,
                },
                py::UnaryOp::UAdd | py::UnaryOp::USub => match self.expr_num(&u.operand) {
                    Ty::Bool => Ty::Int,
                    Ty::Int if u.op == py::UnaryOp::USub && int_literal(&u.operand).is_none() => {
                        crate::bigint::int()
                    }
                    t @ Ty::Num(_) => crate::lower::num::num_unary(t).unwrap_or(t.boxed_view()),
                    t => t.boxed_view(),
                },
            },
            py::Expr::Compare(_) => Ty::Bool,
            py::Expr::BoolOp(b) => {
                let mut acc = Ty::Unknown;
                for v in &b.values {
                    acc = acc.join(self.expr(v));
                }
                acc
            }
            py::Expr::If(i) => {
                if let Some(holds) = self.taken(&i.test) {
                    let taken = if holds { &i.body } else { &i.orelse };
                    return self.expr_num(taken).stored_view();
                }
                // Not yet known to be a builtin value, whose branch may
                // give a narrower type than both do.
                if let Some((of, _)) = presence_tested(&i.test)
                    && self.expr(of) == Ty::Unknown
                {
                    return Ty::Unknown;
                }
                // `e if x is None else x`: the second `x` is not None.
                let arm = |branch: &py::Expr, when: bool| match (none_tested(&i.test), branch) {
                    (Some((tested, holds)), py::Expr::Name(n))
                        if holds == when && n.id.as_str() == tested =>
                    {
                        self.not_none(self.expr_num(branch))
                    }
                    _ => self.expr_num(branch),
                };
                let a = arm(&i.body, false).stored_view();
                let b = arm(&i.orelse, true).stored_view();
                if a.mask().is_some() && b.mask().is_some() && crate::lower::num::enabled() {
                    return a.join_num(b);
                }
                a.join_nullable(b)
                    .unwrap_or_else(|| a.boxed_view().join(b.boxed_view()))
            }
            py::Expr::Call(c) => self.call(c),
            py::Expr::Attribute(a) => {
                if let Some(m) = self.module_member_of(&a.value, a.attr.as_str()) {
                    return if matches!(m, crate::stdlib::Member::Func { .. }) {
                        Ty::Object
                    } else {
                        member_ty(m)
                    };
                }
                if let Some(k) = self
                    .module
                    .bound_at(crate::lower::current_file(), a.range.start().to_u32())
                {
                    let receiver = self.expr(&a.value);
                    if bound_method_arity(self.module, receiver, a.attr.as_str()).is_some() {
                        return Ty::Bound(k);
                    }
                }
                if let Some(k) = self.module.class_of_expr(&a.value) {
                    return match self.module.shared_attr(k, a.attr.as_str()) {
                        Some(attr) => self.module.class_attr_ty(attr),
                        None => Ty::Object,
                    };
                }
                match self.expr(&a.value) {
                    Ty::HostModule(module) => self.module.host_member(module, a.attr.as_str()),
                    Ty::HostClass(module, class) => self
                        .module
                        .host_class(module, class)
                        .fields
                        .iter()
                        .find(|field| field.is_static && field.name == a.attr.as_str())
                        .map(|field| self.module.host_type(&field.ty))
                        .unwrap_or(Ty::Object),
                    Ty::HostObject(module, class) => self
                        .module
                        .host_class(module, class)
                        .fields
                        .iter()
                        .find(|field| !field.is_static && field.name == a.attr.as_str())
                        .map(|field| self.module.host_type(&field.ty))
                        .unwrap_or(Ty::Object),
                    Ty::Class(k) => self.class_member_ty(&a.value, k, a.attr.as_str()),
                    // What any of the classes holds there.
                    Ty::Classes(s) => {
                        let mut joined = Ty::Unknown;
                        // A class without the attribute raises there.
                        for k in class_set_members(s).into_iter().filter(|&k| {
                            self.module
                                .field_via(self.module.class_range(k as usize), a.attr.as_str())
                                .is_some()
                                || self
                                    .module
                                    .class_attr(k as usize, a.attr.as_str())
                                    .is_some()
                                || self
                                    .module
                                    .method_sig(k as usize, a.attr.as_str())
                                    .is_some()
                        }) {
                            let ty = self.class_member_ty(&a.value, k, a.attr.as_str());
                            joined = match (joined.mask(), ty.mask()) {
                                (Some(_), Some(_)) => joined.join_num(ty),
                                _ => self.module.join_classes(joined, ty),
                            };
                        }
                        joined
                    }
                    // An attribute of None raises; its type is what the
                    // other paths to the name decide.
                    Ty::Unknown | Ty::None => Ty::Unknown,
                    // An array's typecode and element size.
                    Ty::List(Elem::Array(_)) if a.attr.as_str() == "typecode" => Ty::Str,
                    Ty::List(Elem::Array(_)) if a.attr.as_str() == "itemsize" => Ty::Int,
                    Ty::Int | Ty::Bool
                        if matches!(
                            a.attr.as_str(),
                            "real" | "imag" | "numerator" | "denominator"
                        ) =>
                    {
                        Ty::Int
                    }
                    Ty::Float if matches!(a.attr.as_str(), "real" | "imag") => Ty::Float,
                    Ty::File(_) if a.attr.as_str() == "closed" => Ty::Bool,
                    Ty::File(_) if a.attr.as_str() == "name" => Ty::Str,
                    _ => Ty::Object,
                }
            }
            py::Expr::Subscript(s) => {
                // A list or tuple or None is read as the list or the
                // tuple: None raises there.
                let seq = match self.expr_num(&s.value) {
                    t @ (Ty::MaybeList(_) | Ty::MaybeTuple(_)) => t.present(),
                    t @ Ty::TupleOf(_) => t,
                    t => t.boxed_view(),
                };
                if seq == Ty::Unknown {
                    return Ty::Unknown;
                }
                if let Some(ty) = self.by_slice_object(seq, s) {
                    return ty;
                }
                if let py::Expr::Slice(slice) = &*s.slice {
                    match seq {
                        Ty::Str | Ty::Bytes | Ty::List(_) | Ty::TupleOf(_) => seq,
                        // A slice of a tuple with literal bounds is the
                        // shape those bounds cut out.
                        Ty::Tuple(k) => {
                            let shape = tuple_shape(k);
                            tuple_slice(shape.len(), slice)
                                .map(|picked| tuple_of(picked.iter().map(|&i| shape[i]).collect()))
                                .unwrap_or(Ty::Object)
                        }
                        _ => Ty::Object,
                    }
                } else if let Ty::Tuple(k) = seq {
                    let shape = tuple_shape(k);
                    match constant_index(&s.slice, shape.len()) {
                        Some(i) => shape[i],
                        None => seq.element().unwrap_or(Ty::Object),
                    }
                } else if let Ty::Dict(k) = seq {
                    dict_shape(k).1
                } else if let Ty::Class(k) = seq
                    && crate::records::is_record(k as usize)
                {
                    // A key of the shape reads its field; any other key
                    // demotes the shape where it is lowered.
                    match &*s.slice {
                        py::Expr::StringLiteral(lit) => {
                            match crate::records::field_of(k as usize, lit.value.to_str()) {
                                Some(f) => self
                                    .module
                                    .field(k as usize, &f)
                                    .map(|(_, t)| t)
                                    .unwrap_or(Ty::Unknown),
                                None => Ty::Object,
                            }
                        }
                        _ => Ty::Object,
                    }
                } else if let Ty::Class(k) = seq {
                    self.item_read_ret(k, self.expr(&s.slice))
                } else {
                    seq.element().unwrap_or(Ty::Object)
                }
            }
            py::Expr::List(l) => match self.elem_of(l.elts.iter()) {
                Some(e) => Ty::List(e),
                None => Ty::Unknown,
            },
            py::Expr::ListComp(c) => match self.comprehension_elem(&c.generators, &c.elt) {
                Ty::Unknown => Ty::Unknown,
                elem => Ty::List(Elem::of(elem)),
            },
            // A starred element spreads a sequence of a length only the
            // runtime knows.
            py::Expr::Tuple(t) => {
                if t.elts.iter().any(|e| matches!(e, py::Expr::Starred(_))) {
                    Ty::Object
                } else {
                    // A field holds a run-time number as itself.
                    tuple_of(
                        t.elts
                            .iter()
                            .map(|e| match self.expr_num(e) {
                                ty @ Ty::Num(_) => ty.stored_view(),
                                ty => ty.boxed_view(),
                            })
                            .collect(),
                    )
                }
            }
            // A literal's shape is the join of its keys and of its values;
            // a spread brings keys and values of every kind.
            py::Expr::Dict(d) => {
                if let Some(k) = crate::records::of_literal(d) {
                    for (i, item) in d.items.iter().enumerate() {
                        let ty = self.expr(&item.value);
                        crate::records::note_write(k, crate::records::field_name(i), ty);
                    }
                    return Ty::Class(k as u16);
                }
                if d.items.iter().any(|item| item.key.is_none()) {
                    return dynamic_dict();
                }
                let mut key = Ty::Unknown;
                let mut value = Ty::Unknown;
                for item in &d.items {
                    if let Some(k) = &item.key {
                        key = key.join(self.expr(k));
                    }
                    value = value.join(self.expr(&item.value));
                }
                dict_of(key, value)
            }
            py::Expr::DictComp(c) => {
                let Some(key) = &c.key else {
                    return dynamic_dict();
                };
                let (k, v) = self.comprehension_pair(&c.generators, key, &c.value);
                dict_of(k, v)
            }
            // A literal's elements are the join of its elements'; a
            // spread brings elements of every kind.
            py::Expr::Set(st) => {
                let mut elem = Ty::Unknown;
                for e in &st.elts {
                    elem = elem.join(match e {
                        py::Expr::Starred(s) => self.iter_elem(&s.value),
                        e => self.expr(e),
                    });
                }
                set_of(elem, false)
            }
            py::Expr::SetComp(c) => set_of(self.comprehension_elem(&c.generators, &c.elt), false),
            py::Expr::Generator(_) => Ty::Gen(0),
            py::Expr::Yield(_) | py::Expr::YieldFrom(_) => Ty::None,
            py::Expr::Slice(_) => self.module.slice_class.map_or(Ty::Object, Ty::Class),
            // A lambda is the closure it defines, where inference knows
            // it; otherwise a function value like any other.
            py::Expr::Lambda(l) => self
                .module
                .closure_at(crate::lower::current_file(), l.range.start().to_u32())
                .map(Ty::Closure)
                .unwrap_or(Ty::Object),
            _ => Ty::Object,
        }
    }

    /// The type of a call's callee: a variable's, a lambda's, or any
    /// other expression's. A module function or class named directly is
    /// not a value here.
    pub(crate) fn callee_ty(&self, func: &py::Expr) -> Ty {
        match func {
            py::Expr::Name(n) => {
                let name = n.id.as_str();
                self.vars
                    .get(name)
                    .or_else(|| self.outer.get(name))
                    .or_else(|| self.module.globals.get(name))
                    .copied()
                    .unwrap_or(Ty::Object)
            }
            other => self.expr(other),
        }
    }

    /// The element kind of a literal: the one kind every element has,
    /// or dynamic when they differ; `None` while an element is not yet
    /// typed.
    fn elem_of<'e>(&self, elts: impl Iterator<Item = &'e py::Expr>) -> Option<Elem> {
        let mut kind: Option<Ty> = None;
        for e in elts {
            let ty = self.expr_num(e);
            if ty == Ty::Unknown {
                return None;
            }
            kind = Some(match kind {
                None => ty,
                // Numbers of two kinds are a list of run-time numbers.
                Some(prev) if prev.mask().is_some() && ty.mask().is_some() => prev.join_num(ty),
                Some(prev) if Elem::of(prev) == Elem::of(ty) => prev,
                Some(_) => return Some(Elem::Object),
            });
        }
        Some(kind.map(Elem::of).unwrap_or(Elem::Object))
    }

    /// The class a bare name is, when no variable shadows it.
    pub(crate) fn class_named(&self, e: &py::Expr) -> Option<usize> {
        let py::Expr::Name(n) = e else {
            return None;
        };
        let name = n.id.as_str();
        if self.vars.contains_key(name)
            || self.outer.contains_key(name)
            || self.module.globals.contains_key(name)
        {
            return None;
        }
        self.module.class_index.get(name).copied()
    }

    /// The module member `value.attr` names, when `value` is an imported
    /// module's name and no variable shadows it.
    pub(crate) fn module_member_of(
        &self,
        value: &py::Expr,
        attr: &str,
    ) -> Option<crate::stdlib::Member> {
        if !rooted_at_import(&self.module.imports, value) {
            return None;
        }
        if let py::Expr::Attribute(sub) = value {
            return self.module_member_of(&sub.value, &format!("{}.{attr}", sub.attr.as_str()));
        }
        let py::Expr::Name(m) = value else {
            return None;
        };
        let alias = m.id.as_str();
        if self.vars.contains_key(alias)
            || self.outer.contains_key(alias)
            || self.module.globals.contains_key(alias)
        {
            return None;
        }
        self.module.module_member(alias, attr)
    }

    /// What a call of a module member returns.
    fn member_call_ty(&self, m: crate::stdlib::Member, c: &py::ExprCall) -> Ty {
        // `struct.unpack` returns the tuple its literal format spells.
        if let crate::stdlib::Member::Func {
            zb: "zb_struct_unpack",
            ..
        } = m
            && let Some(py::Expr::StringLiteral(fmt)) = c.arguments.args.first()
            && let Some((_, fields, _)) = crate::stdlib::struct_format(fmt.value.to_str())
        {
            return tuple_of(fields.iter().map(|(_, f)| f.ty()).collect());
        }
        let ints = |a: &py::Expr| matches!(self.expr(a), Ty::Int | Ty::Bool | Ty::Unknown);
        match crate::stdlib::of_any_size(m, c.arguments.args.iter().all(ints)) {
            crate::stdlib::Member::ArrayType => array_call_ty(&c.arguments.args),
            crate::stdlib::Member::Binary(op) if c.arguments.args.len() == 2 => {
                let l = self.expr(&c.arguments.args[0]);
                let r = self.expr(&c.arguments.args[1]);
                binop(op, l, r, &c.arguments.args[1])
            }
            other => member_ty(other),
        }
    }

    fn call(&self, c: &py::ExprCall) -> Ty {
        if let py::Expr::Attribute(a) = &*c.func
            && is_name(&a.value, "int")
            && a.attr.as_str() == "from_bytes"
        {
            return Ty::Object;
        }
        if let py::Expr::Attribute(a) = &*c.func
            && is_name(&a.value, "bytes")
            && matches!(a.attr.as_str(), "fromhex" | "maketrans")
        {
            return Ty::Bytes;
        }
        if let py::Expr::Attribute(a) = &*c.func
            && is_name(&a.value, "frozenset")
            && a.attr.as_str() == "union"
        {
            let elem = c
                .arguments
                .args
                .iter()
                .fold(Ty::Unknown, |e, a| e.join(self.iter_elem(a)));
            return set_of(elem, true);
        }
        if let py::Expr::Attribute(a) = &*c.func
            && let Some(m) = self.module_member_of(&a.value, a.attr.as_str())
        {
            return self.member_call_ty(m, c);
        }
        // `Class.method(obj, ...)` is the method.
        if let py::Expr::Attribute(a) = &*c.func
            && let Some(k) = self.class_named(&a.value)
        {
            return match self.module.method_sig_fixed(k, a.attr.as_str()) {
                Some((sig, name)) => {
                    self.read_ret(name);
                    self.item_call_ret(name, sig, 0, &c.arguments)
                }
                None => Ty::Object,
            };
        }
        // A call through a value whose function is known returns what
        // that function returns.
        match self.callee_ty(&c.func) {
            Ty::HostClass(module, class) => return Ty::HostObject(module, class),
            Ty::HostFunction(module, function) => {
                return self.module.host_type(
                    &self.module.hosts[module as usize].functions[function as usize].ret,
                );
            }
            Ty::HostFloatCallable(_) => return Ty::Float,
            Ty::Closure(k) => return self.module.closure_ret(k),
            Ty::Func(k) => {
                let name = &self.module.items_by_index[k as usize];
                self.read_ret(name);
                let sig = &self.module.funcs[name];
                return match self
                    .module
                    .func_value_call(sig, &c.arguments, |e| self.expr(e))
                {
                    Some(tys) => self.module.instance_ret(name, sig, &tys),
                    None => Ty::Object,
                };
            }
            // What any of the functions returns.
            Ty::Funcs(k) => {
                let mut joined = Ty::Unknown;
                for member in func_set_members(k) {
                    let name = &self.module.items_by_index[member as usize];
                    self.read_ret(name);
                    let sig = &self.module.funcs[name];
                    let ret = match self
                        .module
                        .func_value_call(sig, &c.arguments, |e| self.expr(e))
                    {
                        Some(tys) => self.module.instance_ret(name, sig, &tys),
                        None => return Ty::Object,
                    };
                    joined = match (joined.mask(), ret.mask()) {
                        (Some(_), Some(_)) => joined.join_num(ret),
                        _ => self.module.join_classes(joined, ret),
                    };
                }
                return joined;
            }
            Ty::Bound(k) => {
                let info = &self.module.bounds[k as usize];
                let receiver = self.expr(&py::Expr::Name(info.receiver.clone()));
                return self.method_call_ret(receiver, &info.method, &c.arguments);
            }
            Ty::Builtin(k) => return self.builtin_call(BUILTIN_VALUES[k as usize], c),
            // `instance(...)` is its class's `__call__`.
            Ty::Class(k) if !matches!(&*c.func, py::Expr::Name(n) if self.module.class_index.contains_key(n.id.as_str())) =>
            {
                return self.method_call_ret(Ty::Class(k), "__call__", &c.arguments);
            }
            _ => {}
        }
        match &*c.func {
            py::Expr::Name(n) => {
                let name = n.id.as_str();
                if let Some(k) = self.module.class_index.get(name) {
                    return Ty::Class(*k as u16);
                }
                if let Some(sig) = self.module.funcs.get(name) {
                    self.read_ret(name);
                    return self.item_call_ret(name, sig, 0, &c.arguments);
                }
                if !self.vars.contains_key(name)
                    && !self.outer.contains_key(name)
                    && let Some(m) = self.module.imported_name(name)
                {
                    return self.member_call_ty(m, c);
                }
                // A variable is called through the value it holds, as
                // lowering does, whatever builtin shares its name.
                if let Some(held) = self
                    .vars
                    .get(name)
                    .or_else(|| self.outer.get(name))
                    .or_else(|| self.module.globals.get(name))
                {
                    return match held {
                        Ty::Unknown => Ty::Unknown,
                        _ => Ty::Object,
                    };
                }
                self.builtin_call(name, c)
            }
            // `super().m(...)`: the base's method.
            py::Expr::Attribute(a) if is_super_call(&a.value) => {
                match self.vars.get("self").copied() {
                    Some(Ty::Class(k)) => {
                        let base = self.module.classes[k as usize].base;
                        match base.and_then(|b| self.module.method_sig_fixed(b, a.attr.as_str())) {
                            Some((sig, name)) => {
                                self.read_ret(name);
                                self.item_call_ret(name, sig, 1, &c.arguments)
                            }
                            None => Ty::Object,
                        }
                    }
                    _ => Ty::Object,
                }
            }
            // `d.get(k)` is a value or None; with a default, a value or
            // the default.
            py::Expr::Attribute(a)
                if a.attr.as_str() == "get"
                    && let Ty::Dict(k) = self.expr(&a.value) =>
            {
                self.value_or(k, c.arguments.args.get(1))
            }
            py::Expr::Attribute(a)
                if matches!(a.attr.as_str(), "pop" | "setdefault")
                    && let Some(default) = c.arguments.args.get(1)
                    && let Ty::Dict(k) = self.expr(&a.value) =>
            {
                self.value_or(k, Some(default))
            }
            // A method on a value whose type is known, or not yet.
            py::Expr::Attribute(a) => {
                self.method_call_ret(self.expr(&a.value), a.attr.as_str(), &c.arguments)
            }
            _ => Ty::Object,
        }
    }

    /// A value of dict shape `k`, or `default`, None when it is not given.
    /// A dict nothing is known to write may still hold anything.
    fn value_or(&self, k: u16, default: Option<&py::Expr>) -> Ty {
        let default = default.map_or(Ty::None, |d| self.expr(d));
        match dict_shape(k).1 {
            Ty::Unknown if default == Ty::None && self.inferring => Ty::Unknown,
            Ty::Unknown if default == Ty::None => Ty::Object,
            value => value.join(default),
        }
    }

    /// The type of attribute `attr` read from `receiver`, an instance of
    /// class `k`: its field, else its class attribute.
    fn class_member_ty(&self, receiver: &py::Expr, k: u16, attr: &str) -> Ty {
        let set = self.module.receiver_set(receiver, k as usize);
        self.module
            .field_via(set.iter().copied(), attr)
            .map(|(_, ty)| ty)
            .or_else(|| {
                let own = self.module.class_attr(k as usize, attr)?;
                let mut joined = self.module.class_attr_ty(own);
                for c in self.module.attr_overrides(&set, k as usize, attr) {
                    let c = c as usize;
                    let ty = match self.module.class_attr(c, attr) {
                        Some(a) => self.module.class_attr_ty(a),
                        None => self
                            .module
                            .field_via(self.module.class_range(c), attr)
                            .map_or(Ty::Unknown, |(_, ty)| ty),
                    };
                    joined = match (joined.mask(), ty.mask()) {
                        (Some(_), Some(_)) => joined.join_num(ty),
                        _ => self.module.join_classes(joined, ty),
                    };
                }
                Some(joined)
            })
            // A method read as a value is a function, which no later pass
            // learns more about.
            .unwrap_or(
                if self.module.settled.get() || self.module.method_sig(k as usize, attr).is_some() {
                    Ty::Object
                } else {
                    Ty::Unknown
                },
            )
    }

    /// What a call of item `name` returns when it passes `arguments`
    /// to the parameters from `first` on: the result of the instance
    /// made for the types passed, where there is one.
    /// The read of item `name`'s signature by [`Self::item_call_ret`]: its
    /// return type, and its parameters once there are instances to pick.
    fn read_ret(&self, name: &str) {
        let key = deps::name_key(name);
        deps::read(Dep::Ret(key));
        deps::read_specs(key);
        if !self.module.specs.is_empty() {
            deps::read(Dep::Params(key));
        }
    }

    fn item_call_ret(&self, name: &str, sig: &Sig, first: usize, arguments: &py::Arguments) -> Ty {
        if self.module.specs.is_empty() {
            return sig.ret;
        }
        match call_types(
            self.module,
            sig,
            first,
            &arguments.args,
            &arguments.keywords,
            |e| self.expr(e),
        ) {
            Some(tys) => self.module.instance_ret(name, sig, &tys),
            None => sig.ret,
        }
    }

    /// [`Self::method_ret`] with the arguments passed: a method of a
    /// known class joins the instances its overrides may reach.
    fn method_call_ret(&self, receiver: Ty, attr: &str, arguments: &py::Arguments) -> Ty {
        // What the method of any of the classes returns.
        if let Ty::Classes(s) = receiver {
            let mut joined = Ty::Unknown;
            // A class without the method raises there.
            for k in class_set_members(s)
                .into_iter()
                .filter(|&k| self.module.method_sig(k as usize, attr).is_some())
            {
                let ret = self.method_call_ret(Ty::Class(k), attr, arguments);
                joined = match (joined.mask(), ret.mask()) {
                    (Some(_), Some(_)) => joined.join_num(ret),
                    _ => self.module.join_classes(joined, ret),
                };
            }
            return joined;
        }
        if let Ty::Class(k) = receiver
            && !self.module.specs.is_empty()
            && let Some((sig, _)) = self.module.method_sig(k as usize, attr)
            && let Some(tys) = call_types(
                self.module,
                sig,
                1,
                &arguments.args,
                &arguments.keywords,
                |e| self.expr(e),
            )
        {
            let owner = self.module.method_owner(k as usize, attr).unwrap();
            return self
                .module
                .dispatched_instance_ret(owner, attr, &tys)
                .unwrap_or(sig.ret);
        }
        // Of this set's kind, of the elements of every argument.
        if let Ty::Set(k) = receiver
            && matches!(
                attr,
                "union" | "intersection" | "difference" | "symmetric_difference"
            )
        {
            let (elem, frozen) = set_shape(k);
            return set_of(
                arguments
                    .args
                    .iter()
                    .fold(elem, |e, a| e.join(self.iter_elem(a))),
                frozen,
            );
        }
        self.method_ret(receiver, attr)
    }

    /// What `s`, a subscript of a `seq`, reads where a slice object is or
    /// may be in it: as the key, or as what an instance is handed for a
    /// slice. `None` where what is written says it all.
    pub(crate) fn by_slice_object(&self, seq: Ty, s: &py::ExprSubscript) -> Option<Ty> {
        let class = self.module.slice_class?;
        if crate::slices::is_told(&s.value) {
            return None;
        }
        if matches!(&*s.slice, py::Expr::Slice(_)) {
            return match seq {
                Ty::Class(k) if !crate::records::is_record(k as usize) => {
                    Some(self.item_read_ret(k, Ty::Class(class)))
                }
                Ty::Object if self.module.any_has("__getitem__") => Some(Ty::Object),
                _ => None,
            };
        }
        let sequence = match seq {
            Ty::List(_) | Ty::TupleOf(_) | Ty::Str | Ty::Bytes => seq,
            Ty::Tuple(_) | Ty::Object => Ty::Object,
            _ => return None,
        };
        match self.expr(&s.slice) {
            Ty::Class(k) if k == class => Some(sequence),
            key @ (Ty::Object | Ty::Unknown) => Some(key),
            _ => None,
        }
    }

    /// What `receiver[key]` returns on an instance: the result of the
    /// `__getitem__` instance made for the key's type, where there is one.
    fn item_read_ret(&self, k: u16, key: Ty) -> Ty {
        if !self.module.specs.is_empty()
            && let Some((sig, _)) = self.module.method_sig(k as usize, "__getitem__")
            && sig.params.len() == 2
        {
            let owner = self.module.method_owner(k as usize, "__getitem__").unwrap();
            return self
                .module
                .dispatched_instance_ret(owner, "__getitem__", &[Ty::Unknown, key])
                .unwrap_or(sig.ret);
        }
        self.module
            .dispatched_ret(k as usize, "__getitem__")
            .unwrap_or(Ty::Object)
    }

    /// The type of a copy `made` by a function of the module `copy`: its
    /// argument's, unless a class says what its own copy is.
    pub(crate) fn copied(&self, made: &py::ExprCall) -> Ty {
        let own = |k: usize| {
            self.module.class_range(k).any(|c| {
                ["__copy__", "__deepcopy__"]
                    .iter()
                    .any(|m| self.module.method_sig(c, m).is_some())
            })
        };
        match self.expr(&made.arguments.args[0]) {
            Ty::Class(k) if own(k as usize) => Ty::Object,
            ty @ (Ty::Unknown
            | Ty::List(_)
            | Ty::Dict(_)
            | Ty::Set(_)
            | Ty::Tuple(_)
            | Ty::Class(_)
            | Ty::Int
            | Ty::Float
            | Ty::Str
            | Ty::Bool
            | Ty::Bytes) => ty,
            _ => Ty::Object,
        }
    }

    /// What a call of the builtin `name` returns.
    fn builtin_call(&self, name: &str, c: &py::ExprCall) -> Ty {
        let args = &c.arguments.args;
        let arg = |i: usize| args.get(i).map(|a| self.expr(a)).unwrap_or(Ty::Unknown);
        match name {
            "print" => Ty::None,
            "__absent__" => Ty::Bool,
            "__args_text__" | "__key_text__" | "__args_repr__" => Ty::Str,
            "__args_first__" => Ty::Object,
            crate::slices::IS_INSTANCE => Ty::Bool,
            crate::lazy::RESUMED => arg(0),
            crate::widen::WIDENED => match arg(0) {
                ty @ Ty::Class(_) => {
                    crate::records::demote_reached(self.module, ty);
                    ty
                }
                ty => crate::widen::widened(ty),
            },
            crate::sugar::ITER_OF => match arg(0) {
                Ty::Int | Ty::Float | Ty::Bool | Ty::None => Ty::Object,
                ty => ty,
            },
            crate::protocol::RAW_SET | crate::builtin_calls::DEEPEN => Ty::None,
            crate::builtin_calls::CLONE => Ty::Object,
            crate::vars::FIELDS => Ty::Str,
            crate::builtin_calls::LIKE => match args.first() {
                Some(py::Expr::Call(made)) => self.copied(made),
                _ => Ty::Object,
            },
            "__missing__" | "__variadic__" | "__signature__" | "__call_packed__"
            | "__class_of__" | "__type_of__" => Ty::Object,
            "__class_text__" => Ty::Str,
            // A module of the embedding program's.
            "__import__" => args
                .first()
                .and_then(|arg| match arg {
                    py::Expr::StringLiteral(s) => self.module.host_module(s.value.to_str()),
                    _ => None,
                })
                .map(Ty::HostModule)
                .unwrap_or(Ty::Object),
            // A range is iterated as ints.
            "range" => Ty::List(Elem::Int),
            "int" if args.is_empty() => Ty::Int,
            "int" => match &args[0] {
                // A text with more digits than a word has.
                py::Expr::StringLiteral(s) if s.value.len() > 18 => Ty::Object,
                _ if matches!(arg(0), Ty::Int | Ty::Bool) => Ty::Int,
                _ => crate::bigint::int(),
            },
            "len" | "ord" | "hash" | "id" => Ty::Int,
            "next" => Ty::Object,
            // Of an operand not yet typed, undecided: what it is made of
            // is decided by the round that types the operand.
            "sorted" | "reversed" | "list" => match args
                .first()
                .map(|a| self.expr_num(a))
                .map(|t| match t {
                    Ty::TupleOf(e) => Ty::List(e),
                    t => t.boxed_view(),
                })
                .unwrap_or(Ty::Unknown)
            {
                // An array's elements make a list of what they read as.
                Ty::List(Elem::Array(c)) => Ty::List(Elem::of(c.item())),
                // The ints of a range or a byte string in a list of ints.
                Ty::List(Elem::Int) => Ty::List(Elem::of(Ty::Int)),
                Ty::List(e) => Ty::List(e),
                Ty::Str => Ty::List(Elem::Str),
                Ty::Bytes => Ty::List(Elem::of(Ty::Int)),
                Ty::Tuple(_) => Ty::List(Elem::of(arg(0).element().unwrap_or(Ty::Object))),
                // A list of a dict is its keys.
                Ty::Dict(k) => Ty::List(Elem::of(dict_shape(k).0)),
                Ty::Set(k) => match set_shape(k).0 {
                    Ty::Unknown => Ty::Unknown,
                    e => Ty::List(Elem::of(e)),
                },
                Ty::Gen(_) => Ty::List(Elem::Object),
                Ty::Unknown if !args.is_empty() => Ty::Unknown,
                _ => match args.first() {
                    Some(py::Expr::Call(c)) if is_name(&c.func, "range") => {
                        Ty::List(Elem::of(Ty::Int))
                    }
                    _ => Ty::List(Elem::Object),
                },
            },
            // A tuple built from a sequence has the length of that
            // sequence, which is not a shape.
            "tuple" => match args.first().map(|a| self.expr_num(a)) {
                Some(t @ (Ty::Tuple(_) | Ty::TupleOf(_))) => t,
                Some(Ty::Unknown) => Ty::Unknown,
                // Of a comprehension, a range or a list whose elements
                // are of one kind, the list of them with a tuple's
                // identity.
                Some(t) => {
                    let elem = match &args[0] {
                        py::Expr::Generator(_) | py::Expr::ListComp(_) => self.iter_elem(&args[0]),
                        py::Expr::Call(c) if is_name(&c.func, "range") => Ty::Int,
                        _ => match t {
                            Ty::List(e) => e.ty(),
                            _ => Ty::Object,
                        },
                    };
                    match elem {
                        Ty::Unknown => Ty::Unknown,
                        e if tuple_elem(Elem::of(e)) => Ty::TupleOf(Elem::of(e)),
                        _ => Ty::Object,
                    }
                }
                None => Ty::Object,
            },
            // From pairs of a known shape, the dict a comprehension of
            // them would make.
            "dict" => match arg(0) {
                Ty::Dict(k) => Ty::Dict(k),
                Ty::Unknown => dict_of(Ty::Unknown, Ty::Unknown),
                _ => match args.first().map(|a| self.pair_elem(a)) {
                    Some(Some([k, v])) => dict_of(k, v),
                    _ => dynamic_dict(),
                },
            },
            // Of the elements of what it is made from.
            "set" | "frozenset" => {
                let elem = match args.first() {
                    Some(a) => self.iter_elem(a),
                    None => Ty::Unknown,
                };
                set_of(elem, name == "frozenset")
            }
            // Pairs and mapped values are dynamic; the lists are eager.
            "enumerate" | "zip" | "map" | "filter" => Ty::List(Elem::Object),
            "any" | "all" => Ty::Bool,
            "sum" => {
                let items = match arg(0) {
                    Ty::List(Elem::Int) | Ty::Bytes => Ty::Int,
                    Ty::List(Elem::Float) => Ty::Float,
                    t @ Ty::Tuple(_) => match t.element() {
                        Some(Ty::Int | Ty::Bool) => Ty::Int,
                        Some(Ty::Float) => Ty::Float,
                        Some(Ty::Unknown) => Ty::Unknown,
                        _ => Ty::Object,
                    },
                    Ty::Unknown => Ty::Unknown,
                    _ => Ty::Object,
                };
                match args.get(1) {
                    None => items,
                    Some(start) => match (items, self.expr(start)) {
                        (Ty::Int, Ty::Int | Ty::Bool) => Ty::Int,
                        (Ty::Int | Ty::Float, Ty::Float) | (Ty::Float, Ty::Int | Ty::Bool) => {
                            Ty::Float
                        }
                        (Ty::Unknown, _) | (_, Ty::Unknown) => Ty::Unknown,
                        _ => Ty::Object,
                    },
                }
            }
            "min" | "max" if args.len() == 1 => {
                let item = match arg(0) {
                    Ty::List(e) => e.ty(),
                    t @ Ty::Tuple(_) => Elem::of(t.element().unwrap_or(Ty::Object)).ty(),
                    Ty::Unknown => Ty::Unknown,
                    _ => Ty::Object,
                };
                match keyword(c, "default") {
                    Some(d) => item.join(self.expr(d)),
                    None => item,
                }
            }
            "divmod" => {
                let of = |op| match arg(0).arith(arg(1)) {
                    Ty::Int => binop(op, arg(0), arg(1), &args[1]),
                    ty => ty,
                };
                if args.len() != 2 {
                    return Ty::Object;
                }
                tuple_of(vec![of(py::Operator::FloorDiv), of(py::Operator::Mod)])
            }
            "type" => Ty::Str,
            "str" | "repr" | "input" | "chr" | "hex" | "oct" | "bin" | "format" => Ty::Str,
            // A dict of the module's variables, looked up by name.
            "globals" => Ty::Object,
            "bytes" => Ty::Bytes,
            // A name evaluated from a string is whatever it names.
            "eval" => Ty::Object,
            // The mode decides what is read and written; it is a literal
            // or the file is a text one.
            "open" => Ty::File(open_mode(c).unwrap_or(Mode::Text)),
            "float" => Ty::Float,
            "bool" | "isinstance" | "issubclass" | "callable" | "hasattr" => Ty::Bool,
            "abs" => match arg(0) {
                Ty::Class(k) => self
                    .module
                    .method_sig(k as usize, "__abs__")
                    .map_or(Ty::Object, |(sig, _)| sig.ret),
                Ty::Bool => Ty::Int,
                Ty::Int => crate::bigint::int(),
                Ty::Float => Ty::Float,
                Ty::Unknown => Ty::Unknown,
                _ => Ty::Object,
            },
            "round"
                if let Ty::Class(k) = arg(0)
                    && let Some((sig, _)) = self.module.method_sig(k as usize, "__round__") =>
            {
                sig.ret
            }
            "round" if args.len() == 1 => match arg(0) {
                Ty::Int | Ty::Bool => Ty::Int,
                Ty::Float => crate::bigint::int(),
                Ty::Unknown => Ty::Unknown,
                _ => Ty::Object,
            },
            // With digits, the result keeps the argument's type.
            "round" if args.len() == 2 => match arg(0) {
                Ty::Int | Ty::Bool => crate::bigint::int(),
                Ty::Float => Ty::Float,
                Ty::Unknown => Ty::Unknown,
                _ => Ty::Object,
            },
            // The result is as long as the modulus.
            "pow" if args.len() == 3 => {
                if (0..3).all(|i| matches!(arg(i), Ty::Int | Ty::Bool | Ty::Unknown)) {
                    Ty::Int
                } else {
                    Ty::Object
                }
            }
            "min" | "max" if args.len() >= 2 => {
                let mut acc = Ty::Unknown;
                for a in args.iter() {
                    acc = acc.join_num(self.expr_num(a));
                }
                acc.stored_view()
            }
            "pow" if args.len() == 2 => binop(py::Operator::Pow, arg(0), arg(1), &args[1]),
            _ => Ty::Object,
        }
    }

    /// What a method call on a value of type `receiver` returns.
    fn method_ret(&self, receiver: Ty, attr: &str) -> Ty {
        match receiver {
            Ty::Unknown | Ty::None => Ty::Unknown,
            Ty::List(e) => match attr {
                "pop" => e.ty(),
                "index" | "count" => Ty::Int,
                "copy" => Ty::List(e),
                // An array's elements as the list of what they read as,
                // or as the bytes they are stored as.
                "tolist" => Ty::List(Elem::of(e.ty())),
                "tobytes" if e.code().is_some() => Ty::Bytes,
                _ => Ty::None,
            },
            Ty::Tuple(_) => match attr {
                "index" | "count" => Ty::Int,
                _ => Ty::Object,
            },
            // What the defining class says, joined with every override
            // an instance of a subclass would reach.
            Ty::Class(k) => self
                .module
                .dispatched_ret(k as usize, attr)
                .unwrap_or(Ty::Object),
            Ty::HostObject(module, class) => self
                .module
                .host_method(module, class, attr, false)
                .map(|method| self.module.host_type(&method.ret))
                .unwrap_or(Ty::Object),
            Ty::HostClass(module, class) => self
                .module
                .host_method(module, class, attr, true)
                .map(|method| self.module.host_type(&method.ret))
                .unwrap_or(Ty::Object),
            Ty::Dict(k) => {
                let (key, value) = dict_shape(k);
                match attr {
                    "keys" => Ty::List(Elem::of(key)),
                    "values" => Ty::List(Elem::of(value)),
                    "items" => Ty::List(Elem::of(tuple_of(vec![key, value]))),
                    "pop" | "setdefault" => value,
                    "copy" => receiver,
                    "clear" | "update" => Ty::None,
                    _ => Ty::Object,
                }
            }
            Ty::Set(k) => {
                let (elem, frozen) = set_shape(k);
                match attr {
                    "add"
                    | "remove"
                    | "discard"
                    | "clear"
                    | "update"
                    | "intersection_update"
                    | "difference_update"
                    | "symmetric_difference_update" => Ty::None,
                    "copy" => receiver,
                    "pop" => elem,
                    // Of this set's kind, of the elements of every
                    // argument.
                    "union" | "intersection" | "difference" | "symmetric_difference" => {
                        set_of(elem, frozen)
                    }
                    "issubset" | "issuperset" | "isdisjoint" => Ty::Bool,
                    _ => Ty::Object,
                }
            }
            Ty::Str => match attr {
                "upper" | "lower" | "strip" | "lstrip" | "rstrip" | "replace" | "join"
                | "capitalize" | "title" | "swapcase" | "format" | "zfill" | "center" | "ljust"
                | "rjust" | "casefold" | "removeprefix" | "removesuffix" | "expandtabs"
                | "translate" | "format_map" => Ty::Str,
                "find" | "rfind" | "index" | "rindex" | "count" => Ty::Int,
                "startswith" | "endswith" | "isdigit" | "isalpha" | "isalnum" | "isspace"
                | "isupper" | "islower" | "istitle" | "isdecimal" | "isnumeric" | "isascii"
                | "isidentifier" | "isprintable" => Ty::Bool,
                "split" | "rsplit" | "splitlines" => Ty::List(Elem::Str),
                "partition" | "rpartition" => tuple_of(vec![Ty::Str, Ty::Str, Ty::Str]),
                "encode" => Ty::Bytes,
                _ => Ty::Object,
            },
            Ty::Bytes => match attr {
                "decode" | "hex" | "hexdigest" => Ty::Str,
                "digest" | "upper" | "lower" | "swapcase" | "capitalize" | "title" | "strip"
                | "lstrip" | "rstrip" | "replace" | "join" | "ljust" | "rjust" | "center"
                | "zfill" | "removeprefix" | "removesuffix" | "expandtabs" | "translate" => {
                    Ty::Bytes
                }
                "find" | "rfind" | "index" | "rindex" | "count" => Ty::Int,
                "startswith" | "endswith" | "isalpha" | "isalnum" | "isdigit" | "isspace"
                | "isupper" | "islower" | "istitle" | "isascii" => Ty::Bool,
                "split" | "rsplit" | "splitlines" => Ty::List(Elem::of(Ty::Bytes)),
                "partition" | "rpartition" => tuple_of(vec![Ty::Bytes, Ty::Bytes, Ty::Bytes]),
                _ => Ty::Object,
            },
            Ty::Int | Ty::Bool => match attr {
                "bit_length" | "bit_count" | "conjugate" => Ty::Int,
                "to_bytes" => Ty::Bytes,
                "is_integer" => Ty::Bool,
                "as_integer_ratio" => tuple_of(vec![Ty::Int, Ty::Int]),
                _ => Ty::Object,
            },
            Ty::Float => match attr {
                "is_integer" => Ty::Bool,
                "conjugate" => Ty::Float,
                _ => Ty::Object,
            },
            Ty::File(mode) => match attr {
                "read" | "readline" | "getvalue" => mode.content(),
                "readlines" => Ty::List(Elem::of(mode.content())),
                "write" | "close" | "flush" | "__exit__" => Ty::None,
                "__enter__" => Ty::File(mode),
                "tell" | "seek" | "truncate" => Ty::Int,
                "readable" | "writable" | "seekable" | "isatty" => Ty::Bool,
                _ => Ty::Object,
            },
            _ => Ty::Object,
        }
    }
}

pub(crate) fn stmt_kind(s: &py::Stmt) -> &'static str {
    match s {
        py::Stmt::FunctionDef(_) => "def",
        py::Stmt::ClassDef(_) => "class",
        py::Stmt::Return(_) => "return",
        py::Stmt::Delete(_) => "del",
        py::Stmt::TypeAlias(_) => "type alias",
        py::Stmt::Assign(_) => "assignment",
        py::Stmt::AugAssign(_) => "augmented assignment",
        py::Stmt::AnnAssign(_) => "annotated assignment",
        py::Stmt::For(_) => "for",
        py::Stmt::While(_) => "while",
        py::Stmt::If(_) => "if",
        py::Stmt::With(_) => "with",
        py::Stmt::Match(_) => "match",
        py::Stmt::Raise(_) => "raise",
        py::Stmt::Try(_) => "try",
        py::Stmt::Assert(_) => "assert",
        py::Stmt::Import(_) | py::Stmt::ImportFrom(_) => "import",
        py::Stmt::Global(_) => "global",
        py::Stmt::Nonlocal(_) => "nonlocal",
        py::Stmt::Expr(_) => "expression statement",
        py::Stmt::Pass(_) => "pass",
        py::Stmt::Break(_) => "break",
        py::Stmt::Continue(_) => "continue",
        py::Stmt::IpyEscapeCommand(_) => "IPython escape",
    }
}

pub(crate) fn expr_kind(e: &py::Expr) -> &'static str {
    match e {
        py::Expr::BoolOp(_) => "boolean operator",
        py::Expr::Named(_) => "walrus",
        py::Expr::BinOp(_) => "binary operator",
        py::Expr::UnaryOp(_) => "unary operator",
        py::Expr::Lambda(_) => "lambda",
        py::Expr::If(_) => "conditional expression",
        py::Expr::Dict(_) => "dict literal",
        py::Expr::Set(_) => "set literal",
        py::Expr::ListComp(_) => "list comprehension",
        py::Expr::SetComp(_) => "set comprehension",
        py::Expr::DictComp(_) => "dict comprehension",
        py::Expr::Generator(_) => "generator expression",
        py::Expr::Await(_) => "await",
        py::Expr::Yield(_) | py::Expr::YieldFrom(_) => "yield",
        py::Expr::Compare(_) => "comparison",
        py::Expr::Call(_) => "call",
        py::Expr::FString(_) => "f-string",
        py::Expr::TString(_) => "t-string",
        py::Expr::StringLiteral(_) => "string",
        py::Expr::BytesLiteral(_) => "bytes",
        py::Expr::NumberLiteral(_) => "number",
        py::Expr::BooleanLiteral(_) => "bool",
        py::Expr::NoneLiteral(_) => "None",
        py::Expr::EllipsisLiteral(_) => "...",
        py::Expr::Attribute(_) => "attribute access",
        py::Expr::Subscript(_) => "subscript",
        py::Expr::Starred(_) => "starred expression",
        py::Expr::Name(_) => "name",
        py::Expr::List(_) => "list literal",
        py::Expr::Tuple(_) => "tuple",
        py::Expr::Slice(_) => "slice",
        py::Expr::IpyEscapeCommand(_) => "IPython escape",
    }
}
