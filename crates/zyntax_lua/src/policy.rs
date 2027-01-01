//! Lua's spellings for the built-in library. Included by the crate
//! and by its build script, which lowers the library once for the
//! snapshot the crate carries.

pub const POLICY: zyntax_builtins::Policy = zyntax_builtins::Policy {
    true_text: "true",
    false_text: "false",
    none_text: "nil",
    single_quotes: false,
    // A float that is a whole number still prints as one: `1.0`.
    float_fraction: true,
    // Tables and coroutines are instances of this frontend's kinds.
    instance_hooks: true,
    // A library error goes through `zb_hook_raise`, which this frontend
    // defines.
    exceptions: true,
    pending: None,
    // `false ~= 0` and `true ~= 1`: a boolean is a key of its own.
    bool_is_number: false,
    // `o.f` is the function `o` holds, and a file's lines are read by
    // `f:lines()`.
    bound_methods: false,
    container_equality: false,
    files_iterate: false,
    int_overflow: None,
    type_names: zyntax_builtins::TypeNames {
        none: "nil",
        bool: "boolean",
        int: "number",
        float: "number",
        str: "string",
        // No Lua value is one: a foreign kind, named as one.
        bytes: "userdata",
        list: "table",
        tuple: "table",
        dict: "table",
        set: "table",
        frozenset: "table",
        function: "function",
        object: "userdata",
    },
};

/// The name the library is imported under.
pub const LIBRARY_MODULE: &str = zyntax_builtins::MODULE;
