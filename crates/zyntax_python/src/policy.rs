//! Python's spellings for the built-in library. Included by the crate
//! and by its build script, which lowers the library once for the
//! snapshot the crate carries.

pub const POLICY: zyntax_builtins::Policy = zyntax_builtins::Policy {
    true_text: "True",
    false_text: "False",
    none_text: "None",
    single_quotes: true,
    float_fraction: true,
    instance_hooks: true,
    exceptions: true,
    pending: Some(PENDING),
    bool_is_number: true,
    bound_methods: true,
    container_equality: true,
    files_iterate: true,
    int_overflow: Some(
        "an int result does not fit in 64 bits; the comment '# zypy: bigint' \
         at the top of the program gives it ints of any size",
    ),
    type_names: zyntax_builtins::TypeNames {
        none: "NoneType",
        bool: "bool",
        int: "int",
        float: "float",
        str: "str",
        bytes: "bytes",
        list: "list",
        tuple: "tuple",
        dict: "dict",
        set: "set",
        frozenset: "frozenset",
        function: "function",
        object: "object",
    },
};

/// The name the library is imported under.
pub const LIBRARY_MODULE: &str = zyntax_builtins::MODULE;

/// The module variable holding the exception in flight, `None` when none.
pub const PENDING: &str = "py$exc";
