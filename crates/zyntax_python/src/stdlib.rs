//! The standard library modules a program may import, and what each
//! name in them is: a function over typed arguments in the shared
//! library, a constant, a value read from the host, or the `array`
//! type. `typing` is accepted whole and contributes nothing but
//! annotations.

use crate::types::{Code, Elem, Mode, Ty};
use ruff_python_ast as py;

/// What a module's name stands for.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Member {
    /// A function: its parameter types, its result type, and the
    /// library function that implements it.
    Func {
        params: &'static [Ty],
        ret: Ty,
        zb: &'static str,
    },
    /// A floating-point constant.
    Float(f64),
    /// An integer constant.
    Int(i64),
    /// A string constant.
    Str(&'static str),
    /// A value the library computes on each read.
    Value { ty: Ty, zb: &'static str },
    /// `array.array`: a list stored at the width its typecode names;
    /// see [`array_code`].
    ArrayType,
    /// An arithmetic operator as a function, `operator.add`: a call is
    /// the operator on its two arguments, typed as the operator is.
    Binary(py::Operator),
}

/// The typecode an `array` call with this literal builds, or why it
/// is not supported.
pub(crate) fn array_code(typecode: &str) -> Result<Code, &'static str> {
    match Code::of(typecode) {
        Some(code) => Ok(code),
        None => Err(match typecode {
            "u" | "w" => "an array of characters is a string here",
            _ => "not an array typecode",
        }),
    }
}

/// Modules that may be imported, with nothing to resolve at run time.
/// `__future__` is accepted whole: what it names is the language as
/// it is.
pub(crate) fn is_known(module: &str) -> bool {
    matches!(
        module,
        "math"
            | "sys"
            | "typing"
            | "typing_extensions"
            | "time"
            | "bisect"
            | "array"
            | "random"
            | "operator"
            | "functools"
            | "os"
            | "io"
            | "hashlib"
            | "codecs"
            | "json"
            | "struct"
            | "tempfile"
            | "__bigint"
            | "__hostos"
            | "__future__"
    )
}

/// The names `__future__` exports, every one of them already the case.
pub(crate) fn is_future_name(name: &str) -> bool {
    matches!(
        name,
        "division"
            | "print_function"
            | "absolute_import"
            | "unicode_literals"
            | "generators"
            | "nested_scopes"
            | "with_statement"
            | "generator_stop"
            | "annotations"
            | "barry_as_FLUFL"
    )
}

/// The names `typing` exports; all of them are annotations here.
pub(crate) fn is_typing_name(name: &str) -> bool {
    matches!(
        name,
        "List"
            | "Dict"
            | "Set"
            | "Tuple"
            | "Optional"
            | "Any"
            | "Union"
            | "Callable"
            | "Iterable"
            | "Iterator"
            | "Sequence"
            | "Mapping"
            | "TypeVar"
            | "Generic"
            | "Type"
            | "cast"
            | "NamedTuple"
            | "Protocol"
            | "Final"
            | "ClassVar"
            | "Literal"
            | "NoReturn"
            | "Never"
            | "Self"
            | "NewType"
            | "TypeAlias"
            | "TypedDict"
            | "TYPE_CHECKING"
            | "ParamSpec"
            | "TypeVarTuple"
            | "Concatenate"
            | "Annotated"
            | "Required"
            | "NotRequired"
            | "ReadOnly"
            | "LiteralString"
            | "FrozenSet"
            | "Deque"
            | "DefaultDict"
            | "MutableMapping"
            | "MutableSequence"
            | "MutableSet"
            | "Collection"
            | "Container"
            | "Hashable"
            | "Sized"
            | "Reversible"
            | "Generator"
            | "Awaitable"
            | "Coroutine"
            | "AsyncIterator"
            | "AsyncIterable"
            | "AsyncGenerator"
            | "SupportsInt"
            | "SupportsFloat"
            | "SupportsAbs"
            | "SupportsIndex"
            | "Text"
            | "AnyStr"
            | "IO"
            | "TextIO"
            | "BinaryIO"
            | "overload"
            | "final"
            | "override"
            | "no_type_check"
            | "runtime_checkable"
            | "assert_type"
    )
}

/// The parameters of a library function that takes keywords or has
/// defaults, in order, each with its default as source; an empty
/// default is a parameter that must be given.
pub(crate) fn keyword_params(zb: &str) -> Option<&'static [(&'static str, &'static str)]> {
    Some(match zb {
        "zb_math_isclose" => &[
            ("a", ""),
            ("b", ""),
            ("rel_tol", "1e-09"),
            ("abs_tol", "0.0"),
        ],
        _ => return None,
    })
}

/// The form of a function of ints for these arguments: one of any size when
/// an argument may be, or the result is.
pub(crate) fn of_any_size(member: Member, all_ints: bool) -> Member {
    const O: Ty = Ty::Object;
    let Member::Func { params, zb, .. } = member else {
        return member;
    };
    let func = |params: &'static [Ty], zb: &'static str| Member::Func { params, ret: O, zb };
    match zb {
        "zb_math_factorial" => func(params, "zb_wide_factorial"),
        "zb_math_floor" if crate::bigint::on() => func(&[O], "zb_wide_floor"),
        "zb_math_ceil" if crate::bigint::on() => func(&[O], "zb_wide_ceil"),
        "zb_math_trunc" if crate::bigint::on() => func(&[O], "zb_wide_trunc"),
        "zb_math_gcd" if !all_ints => func(&[O, O], "zb_wide_gcd"),
        "zb_math_isqrt" if !all_ints => func(&[O], "zb_wide_isqrt"),
        _ => member,
    }
}

const F: Ty = Ty::Float;
const I: Ty = Ty::Int;
const B: Ty = Ty::Bool;
const S: Ty = Ty::Str;

pub(crate) fn member(module: &str, name: &str) -> Option<Member> {
    let func = |params: &'static [Ty], ret: Ty, zb: &'static str| Member::Func { params, ret, zb };
    Some(match (module, name) {
        ("bisect", "bisect" | "bisect_right") => {
            func(&[Ty::List(Elem::Object), Ty::Object], I, "zb_bisect_right")
        }
        ("bisect", "bisect_left") => {
            func(&[Ty::List(Elem::Object), Ty::Object], I, "zb_bisect_left")
        }
        ("bisect", "insort" | "insort_right") => func(
            &[Ty::List(Elem::Object), Ty::Object],
            Ty::None,
            "zb_insort_right",
        ),
        ("bisect", "insort_left") => func(
            &[Ty::List(Elem::Object), Ty::Object],
            Ty::None,
            "zb_insort_left",
        ),
        ("math", "sqrt") => func(&[F], F, "zb_math_sqrt"),
        ("math", "isclose") => func(&[F, F, F, F], Ty::Bool, "zb_math_isclose"),
        ("math", "pow") => func(&[F, F], F, "zb_math_pow"),
        ("math", "fabs") => func(&[F], F, "zb_math_fabs"),
        ("math", "floor") => func(&[F], I, "zb_math_floor"),
        ("math", "ceil") => func(&[F], I, "zb_math_ceil"),
        ("math", "trunc") => func(&[F], I, "zb_math_trunc"),
        ("math", "exp") => func(&[F], F, "zb_math_exp"),
        ("math", "log") => func(&[F], F, "zb_math_log"),
        ("math", "log2") => func(&[F], F, "zb_math_log2"),
        ("math", "log10") => func(&[F], F, "zb_math_log10"),
        ("math", "sin") => func(&[F], F, "zb_math_sin"),
        ("math", "cos") => func(&[F], F, "zb_math_cos"),
        ("math", "tan") => func(&[F], F, "zb_math_tan"),
        ("math", "asin") => func(&[F], F, "zb_math_asin"),
        ("math", "acos") => func(&[F], F, "zb_math_acos"),
        ("math", "atan") => func(&[F], F, "zb_math_atan"),
        ("math", "atan2") => func(&[F, F], F, "zb_math_atan2"),
        ("math", "sinh") => func(&[F], F, "zb_math_sinh"),
        ("math", "cosh") => func(&[F], F, "zb_math_cosh"),
        ("math", "tanh") => func(&[F], F, "zb_math_tanh"),
        ("math", "hypot") => func(&[F, F], F, "zb_math_hypot"),
        ("math", "fmod") => func(&[F, F], F, "zb_math_fmod"),
        ("math", "copysign") => func(&[F, F], F, "zb_math_copysign"),
        ("math", "isnan") => func(&[F], B, "zb_math_isnan"),
        ("math", "isinf") => func(&[F], B, "zb_math_isinf"),
        ("math", "isfinite") => func(&[F], B, "zb_math_isfinite"),
        ("math", "degrees") => func(&[F], F, "zb_math_degrees"),
        ("math", "radians") => func(&[F], F, "zb_math_radians"),
        ("math", "gcd") => func(&[I, I], I, "zb_math_gcd"),
        ("math", "isqrt") => func(&[I], I, "zb_math_isqrt"),
        ("math", "factorial") => func(&[I], I, "zb_math_factorial"),
        ("math", "pi") => Member::Float(std::f64::consts::PI),
        ("math", "e") => Member::Float(std::f64::consts::E),
        ("math", "tau") => Member::Float(std::f64::consts::TAU),
        ("math", "inf") => Member::Float(f64::INFINITY),
        ("math", "nan") => Member::Float(f64::NAN),
        ("sys", "maxsize") => Member::Int(i64::MAX),
        // The library builds the tuple as a list of dynamic values.
        ("sys", "version_info") => Member::Value {
            ty: Ty::List(Elem::Object),
            zb: "zb_sys_version_info",
        },
        ("sys", "argv") => Member::Value {
            ty: Ty::List(Elem::Str),
            zb: "zb_sys_argv",
        },
        // `exit` takes its status as an int; the lowering fills in the
        // default and the two-argument `log`.
        ("sys", "exit") => func(&[I], Ty::None, "zb_exit"),
        ("array", "array") => Member::ArrayType,
        ("array", "typecodes") => Member::Str("bBuwhHiIlLqQfd"),
        ("time", "time") => func(&[], F, "zb_time_time"),
        ("time", "time_ns") => func(&[], I, "zb_time_ns"),
        ("time", "perf_counter_ns" | "monotonic_ns" | "process_time_ns") => {
            func(&[], I, "zb_time_perf_counter_ns")
        }
        ("time", "sleep") => func(&[F], Ty::None, "zb_sleep"),
        ("os", "remove") | ("os", "unlink") => func(&[S], Ty::None, "zb_file_remove"),
        ("os", "path.join") => func(&[S, S], S, "zb_path_join"),
        ("os", "path.dirname") => func(&[S], S, "zb_path_dirname"),
        ("os", "path.basename") => func(&[S], S, "zb_path_basename"),
        ("os", "path.exists") => func(&[S], B, "zb_path_exists"),
        // A digest is the bytes it hashes to: `hexdigest()` spells them.
        // The big-int library's magnitude arithmetic, over lists of limbs.
        // `int(text, base)` of the digits alone, or None.
        ("__bigint", "parse") => func(&[S, I], Ty::Object, "zb_wide_parse"),
        // What the bundled modules ask of the system.
        ("__hostos", "environ") => func(&[], S, "zb_os_environ"),
        ("__hostos", "getcwd") => func(&[], S, "zb_os_getcwd"),
        ("__hostos", "getpid") => func(&[], I, "zb_os_getpid"),
        ("__hostos", "listdir") => func(&[S], S, "zb_os_listdir"),
        ("__hostos", "kind") => func(&[S], I, "zb_os_kind"),
        ("__hostos", "size") => func(&[S], I, "zb_os_size"),
        ("__hostos", "change") => func(&[I, S, S], I, "zb_os_change"),
        ("__hostos", "local_offset") => func(&[I], I, "zb_os_local_offset"),
        ("__hostos", "libm") => func(&[I, F], F, "zb_libm"),
        ("__hostos", "ldexp") => func(&[F, I], F, "zb_ldexp"),
        // The directory the host keeps temporary files in.
        ("tempfile", "gettempdir") => func(&[], S, "zb_temp_dir"),
        ("hashlib", "md5") => func(&[Ty::Bytes], Ty::Bytes, "zb_md5"),
        ("json", "dumps") => func(&[Ty::Object], S, "zb_json_dumps"),
        // The format is a literal the lowering reads; the result is the
        // tuple it spells.
        ("struct", "unpack") => func(&[S, Ty::Bytes], Ty::Object, "zb_struct_unpack"),
        ("struct", "calcsize") => func(&[S], I, "zb_struct_calcsize"),
        // `codecs.decode(b, 'hex')`: the lowering checks the codec name.
        ("codecs", "decode") => func(&[Ty::Bytes, S], Ty::Bytes, "zb_codecs_decode"),
        // A file that is its buffer; the lowering fills in the empty form.
        ("io", "StringIO") => func(&[S], Ty::File(Mode::Text), "zb_stringio_new"),
        // The streams as files: the process's own, or what stands in.
        ("sys", "stdout") => Member::Value {
            ty: Ty::File(Mode::Text),
            zb: "zb_get_stdout",
        },
        ("sys", "stderr") => Member::Value {
            ty: Ty::File(Mode::Text),
            zb: "zb_get_stderr",
        },
        ("sys", "stdin") => Member::Value {
            ty: Ty::File(Mode::Text),
            zb: "zb_get_stdin",
        },
        ("sys", "platform") => Member::Str(if cfg!(target_os = "macos") {
            "darwin"
        } else if cfg!(windows) {
            "win32"
        } else {
            "linux"
        }),
        ("sys", "byteorder") => Member::Str("little"),
        ("sys", "maxunicode") => Member::Int(0x10ffff),
        // The Mersenne Twister as CPython runs it; the lowering fills in
        // the forms with more arguments and the seed from the clock.
        ("random", "random") => func(&[], F, "zb_random_random"),
        ("random", "seed") => func(&[I], Ty::None, "zb_random_seed"),
        ("random", "randrange") => func(&[I], I, "zb_random_randrange"),
        ("random", "randint") => func(&[I, I], I, "zb_random_randint"),
        ("random", "uniform") => func(&[F, F], F, "zb_random_uniform"),
        ("random", "getrandbits") => func(&[I], I, "zb_random_getrandbits"),
        ("random", "choice") => func(&[Ty::List(Elem::Object)], Ty::Object, "zb_random_choice"),
        ("operator", "add") => Member::Binary(py::Operator::Add),
        ("operator", "sub") => Member::Binary(py::Operator::Sub),
        ("operator", "mul") => Member::Binary(py::Operator::Mult),
        ("operator", "truediv") => Member::Binary(py::Operator::Div),
        ("operator", "floordiv") => Member::Binary(py::Operator::FloorDiv),
        ("operator", "mod") => Member::Binary(py::Operator::Mod),
        ("operator", "pow") => Member::Binary(py::Operator::Pow),
        ("operator", "and_") => Member::Binary(py::Operator::BitAnd),
        ("operator", "or_") => Member::Binary(py::Operator::BitOr),
        ("operator", "xor") => Member::Binary(py::Operator::BitXor),
        ("operator", "lshift") => Member::Binary(py::Operator::LShift),
        ("operator", "rshift") => Member::Binary(py::Operator::RShift),
        // `reduce(f, xs)` and `reduce(f, xs, start)`; the lowering picks
        // the form by the argument count.
        ("functools", "reduce") => func(
            &[Ty::Object, Ty::List(Elem::Object), Ty::Object],
            Ty::Object,
            "zb_list_reduce",
        ),
        // The monotonic clocks are one clock here.
        ("time", "perf_counter" | "monotonic" | "process_time" | "clock") => {
            func(&[], F, "zb_time_perf_counter")
        }
        _ => return None,
    })
}

/// One value a `struct` format reads.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Field {
    /// An integer of this many bytes, signed or not.
    Int {
        size: i64,
        signed: bool,
    },
    Float {
        size: i64,
    },
    Bool,
    /// `s` or `c`: this many bytes, as bytes.
    Bytes {
        size: i64,
    },
}

/// A `struct` format string: whether it is big-endian, its fields with
/// their byte offsets, and its size. Standard sizes throughout; the
/// native modes `@` and `=` are taken as such without alignment.
/// A parsed `struct` format: big-endian or not, the fields at their
/// byte offsets, and the size.
pub(crate) type StructFormat = (bool, Vec<(i64, Field)>, i64);

pub(crate) fn struct_format(fmt: &str) -> Option<StructFormat> {
    let mut chars = fmt.chars().peekable();
    let mut big = false;
    match chars.peek() {
        Some('>') | Some('!') => {
            big = true;
            chars.next();
        }
        Some('<') | Some('=') | Some('@') => {
            chars.next();
        }
        _ => {}
    }
    let mut fields = Vec::new();
    let mut offset = 0i64;
    let mut count: Option<i64> = None;
    for c in chars {
        if c.is_ascii_digit() {
            count = Some(count.unwrap_or(0) * 10 + c.to_digit(10).unwrap() as i64);
            continue;
        }
        if c.is_whitespace() {
            continue;
        }
        let n = count.take().unwrap_or(1);
        match c {
            's' | 'p' => {
                fields.push((offset, Field::Bytes { size: n }));
                offset += n;
                continue;
            }
            'x' => {
                offset += n;
                continue;
            }
            _ => {}
        }
        let field = match c {
            'c' => Field::Bytes { size: 1 },
            'b' => Field::Int {
                size: 1,
                signed: true,
            },
            'B' => Field::Int {
                size: 1,
                signed: false,
            },
            '?' => Field::Bool,
            'h' => Field::Int {
                size: 2,
                signed: true,
            },
            'H' => Field::Int {
                size: 2,
                signed: false,
            },
            'i' | 'l' => Field::Int {
                size: 4,
                signed: true,
            },
            'I' | 'L' => Field::Int {
                size: 4,
                signed: false,
            },
            'q' | 'n' => Field::Int {
                size: 8,
                signed: true,
            },
            'Q' | 'N' => Field::Int {
                size: 8,
                signed: false,
            },
            'f' => Field::Float { size: 4 },
            'd' => Field::Float { size: 8 },
            _ => return None,
        };
        for _ in 0..n {
            fields.push((offset, field));
            offset += match field {
                Field::Int { size, .. } | Field::Float { size } | Field::Bytes { size } => size,
                Field::Bool => 1,
            };
        }
    }
    Some((big, fields, offset))
}

impl Field {
    pub(crate) fn ty(self) -> Ty {
        match self {
            Field::Int { .. } => Ty::Int,
            Field::Float { .. } => Ty::Float,
            Field::Bool => Ty::Bool,
            Field::Bytes { .. } => Ty::Bytes,
        }
    }
}
