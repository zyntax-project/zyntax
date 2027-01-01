//! Printing, reading, the program's arguments, and ending the program on
//! an error nothing can catch.

use crate::build::*;
use crate::{Policy, list_of};
use zyntax_typed_ast::TypeId;

pub(crate) fn declarations(policy: &Policy, list_type: TypeId) -> Vec<Decl> {
    let s = local("s", string());
    // The exception the frontend raises keeps the message, so it is the
    // callee's from the call on.
    let kind = local("kind", string());
    let message = kept("message", string());
    // A frontend with exceptions turns the error into one and gets
    // control back; otherwise the program ends the way an uncaught
    // exception ends it: the kind and message on stderr, and status 1.
    let fatal_body = if policy.exceptions {
        vec![
            expr(call("zb_hook_raise", vec![kind.e(), message.e()], unit())),
            ret_void(),
        ]
    } else {
        vec![
            expr(call(
                "zb_eprintln",
                vec![text("Traceback (most recent call last):")],
                unit(),
            )),
            expr(call(
                "zb_eprintln",
                vec![add(add(kind.e(), text(": ")), message.e())],
                unit(),
            )),
            expr(call("zb_exit", vec![int32(1)], unit())),
            ret_void(),
        ]
    };
    let status = local("status", i32());
    let mut out = vec![
        extern_fn(
            "zb_println",
            &[("v", any())],
            unit(),
            Some("$IO$println_dynamic"),
        ),
        extern_fn(
            "zb_print",
            &[("v", any())],
            unit(),
            Some("$IO$print_dynamic"),
        ),
        extern_fn(
            "zb_eprint",
            &[("v", any())],
            unit(),
            Some("$IO$eprint_dynamic"),
        ),
        extern_fn(
            "zb_eprintln",
            &[("v", any())],
            unit(),
            Some("$IO$eprintln_dynamic"),
        ),
        extern_fn(
            "zb_format_dynamic",
            &[("v", any())],
            string(),
            Some("$IO$format_dynamic"),
        ),
        extern_fn("zb_exit_now", &[("code", i32())], unit(), Some("exit")),
        extern_fn("zb_flush_stdout", &[], i32(), Some("$IO$flush")),
        define(
            "zb_flush",
            &[],
            unit(),
            vec![expr(call("zb_flush_stdout", vec![], i32())), ret_void()],
        ),
        // The program ends. Text after the last line break is still in
        // the stream's buffer, which the C library's exit does not know.
        define_cold(
            "zb_exit",
            &[&status],
            unit(),
            vec![
                expr(call("zb_flush_stdout", vec![], i32())),
                expr(call("zb_exit_now", vec![status.e()], unit())),
                ret_void(),
            ],
        ),
        // One line of text to stdout, and text with no line break.
        // A redirected stdout (`sys.stdout = f`) takes the text instead.
        define(
            "zb_print_line",
            &[&s],
            unit(),
            vec![
                when(
                    ne(call("zb_stdout_file", vec![], any()), null(any())),
                    vec![
                        expr(call(
                            "zb_stdout_capture",
                            vec![add(s.e(), text("\n"))],
                            unit(),
                        )),
                        ret_void(),
                    ],
                ),
                expr(call("zb_println", vec![s.e()], unit())),
                ret_void(),
            ],
        ),
        define(
            "zb_print_text",
            &[&s],
            unit(),
            vec![
                when(
                    ne(call("zb_stdout_file", vec![], any()), null(any())),
                    vec![
                        expr(call("zb_stdout_capture", vec![s.e()], unit())),
                        ret_void(),
                    ],
                ),
                expr(call("zb_print", vec![s.e()], unit())),
                ret_void(),
            ],
        ),
        define_cold("zb_fatal", &[&kind, &message], unit(), fatal_body),
    ];
    // An exception nothing caught ends the program: its kind and text on
    // stderr, status 1. Cold, so the formatting it reaches stays out of
    // the program's own code.
    let exc = local("exc", any());
    let shown = local("shown", string());
    let type_name = call("zb_any_type", vec![exc.e()], string());
    out.push(define_cold(
        "zb_uncaught",
        &[&exc],
        unit(),
        vec![
            shown.decl(call("zb_any_str", vec![exc.e()], string())),
            expr(call(
                "zb_eprintln",
                vec![text("Traceback (most recent call last):")],
                unit(),
            )),
            if_(
                call("zb_str_truthy", vec![shown.e()], boolean()),
                vec![expr(call(
                    "zb_eprintln",
                    vec![add(add(type_name.clone(), text(": ")), shown.e())],
                    unit(),
                ))],
                vec![expr(call("zb_eprintln", vec![type_name], unit()))],
            ),
            expr(call("zb_exit", vec![int32(1)], unit())),
            ret_void(),
        ],
    ));
    // The program ends with the status `code` asks for: none is success,
    // an integer is the status, and anything else is shown and is failure.
    let code = local("code", any());
    let cat = local("cat", i64());
    let leave = |status: Expr| expr(call("zb_exit", vec![status], unit()));
    out.push(define_cold(
        "zb_exit_with",
        &[&code],
        unit(),
        vec![
            when(eq(code.e(), null(any())), vec![leave(int32(0)), ret_void()]),
            cat.decl(call("zb_any_category", vec![code.e()], i64())),
            when(
                or(
                    eq(cat.e(), int(crate::dynamic::INT)),
                    eq(cat.e(), int(crate::dynamic::BOOL)),
                ),
                vec![
                    leave(cast(call("zb_num_int", vec![code.e()], i64()), i32())),
                    ret_void(),
                ],
            ),
            expr(call(
                "zb_eprintln",
                vec![call("zb_any_str", vec![code.e()], string())],
                unit(),
            )),
            leave(int32(1)),
            ret_void(),
        ],
    ));
    out.extend(host(list_type));
    out
}

/// What the program reads from the world around it: a line of input,
/// the arguments it was started with, and the clocks. The host supplies
/// the arguments as `$Host$argc` and `$Host$argv`, the clocks as
/// `$Host$time` and `$Host$perf_counter`.
fn host(list_type: TypeId) -> Vec<Decl> {
    let strs = list_of(list_type, string());
    let prompt = local("prompt", string());
    let line = local("line", string());
    let out = local("out", strs.clone());
    let i = local("i", i64());
    let n = local("n", i64());
    let mut d = vec![
        extern_fn("zb_read_line_raw", &[], string(), Some("$IO$read_line")),
        extern_fn(
            "zb_input_raw",
            &[("prompt", string())],
            string(),
            Some("$IO$input"),
        ),
        extern_fn("zb_host_argc", &[], i64(), Some("$Host$argc")),
        extern_fn(
            "zb_host_argv",
            &[("i", i64())],
            string(),
            Some("$Host$argv"),
        ),
        // The clocks: seconds since the epoch, and seconds on a clock
        // that only goes forward, for timing.
        extern_fn("zb_time_time", &[], f64(), Some("$Host$time")),
        extern_fn(
            "zb_time_perf_counter",
            &[],
            f64(),
            Some("$Host$perf_counter"),
        ),
    ];
    // What a program asks the system about files, the environment and the
    // time.
    for (name, params, ret, symbol) in [
        ("zb_os_environ", vec![], string(), "$Host$environ"),
        ("zb_os_getcwd", vec![], string(), "$Host$getcwd"),
        ("zb_os_getpid", vec![], i64(), "$Host$getpid"),
        (
            "zb_os_listdir",
            vec![("path", string())],
            string(),
            "$Host$listdir",
        ),
        (
            "zb_os_kind",
            vec![("path", string())],
            i64(),
            "$Host$path_kind",
        ),
        (
            "zb_os_size",
            vec![("path", string())],
            i64(),
            "$Host$path_size",
        ),
        (
            "zb_os_change",
            vec![("op", i64()), ("path", string()), ("to", string())],
            i64(),
            "$Host$path_change",
        ),
        (
            "zb_os_local_offset",
            vec![("t", i64())],
            i64(),
            "$Host$local_offset",
        ),
        ("zb_sleep_raw", vec![("t", f64())], unit(), "$Host$sleep"),
        ("zb_time_ns", vec![], i64(), "$Host$time_ns"),
        (
            "zb_time_perf_counter_ns",
            vec![],
            i64(),
            "$Host$perf_counter_ns",
        ),
        ("zb_stdin_rest", vec![], string(), "$Host$stdin_rest"),
        (
            "zb_libm",
            vec![("op", i64()), ("x", f64())],
            f64(),
            "$Host$libm",
        ),
        (
            "zb_ldexp",
            vec![("x", f64()), ("e", i64())],
            f64(),
            "$Host$ldexp",
        ),
    ] {
        d.push(extern_fn(name, &params, ret, Some(symbol)));
    }
    let seconds = local("seconds", f64());
    d.push(define(
        "zb_sleep",
        &[&seconds],
        unit(),
        vec![
            when(
                lt(seconds.e(), float(0.0)),
                vec![fatal(
                    "ValueError",
                    text("sleep length must be non-negative"),
                )],
            ),
            expr(call("zb_flush", vec![], unit())),
            expr(call("zb_sleep_raw", vec![seconds.e()], unit())),
            ret_void(),
        ],
    ));
    // The end of input is an error to a program that asked for a line.
    d.push(define(
        "zb_input",
        &[&prompt],
        string(),
        vec![
            when(
                ne(call("zb_stdin_file", vec![], any()), null(any())),
                vec![
                    expr(call("zb_print_text", vec![prompt.e()], unit())),
                    ret(call("zb_stdin_line", vec![], string())),
                ],
            ),
            line.decl(call("zb_input_raw", vec![prompt.e()], string())),
            when(
                eq(line.e(), null(string())),
                vec![fatal("EOFError", text("EOF when reading a line"))],
            ),
            ret(line.e()),
        ],
    ));
    d.push(define(
        "zb_read_line",
        &[],
        string(),
        vec![
            when(
                ne(call("zb_stdin_file", vec![], any()), null(any())),
                vec![ret(call("zb_stdin_line", vec![], string()))],
            ),
            line.decl(call("zb_read_line_raw", vec![], string())),
            when(
                eq(line.e(), null(string())),
                vec![fatal("EOFError", text("EOF when reading a line"))],
            ),
            ret(line.e()),
        ],
    ));
    // `sys.version_info`: the Python this frontend speaks, as the
    // tuple `(major, minor, micro, releaselevel, serial)`.
    let anys = list_of(list_type, any());
    let info = local("info", anys.clone());
    d.push(define(
        "zb_sys_version_info",
        &[],
        anys.clone(),
        vec![
            info.decl(list(Vec::new(), anys.clone())),
            expr(mcall(
                info.e(),
                "push",
                vec![call("zb_box_i64", vec![int(3)], any())],
                unit(),
            )),
            expr(mcall(
                info.e(),
                "push",
                vec![call("zb_box_i64", vec![int(12)], any())],
                unit(),
            )),
            expr(mcall(
                info.e(),
                "push",
                vec![call("zb_box_i64", vec![int(0)], any())],
                unit(),
            )),
            expr(mcall(
                info.e(),
                "push",
                vec![call("zb_box_str", vec![text("final")], any())],
                unit(),
            )),
            expr(mcall(
                info.e(),
                "push",
                vec![call("zb_box_i64", vec![int(0)], any())],
                unit(),
            )),
            ret(info.e()),
        ],
    ));
    d.push(define("zb_sys_argv", &[], strs.clone(), {
        let mut s = vec![
            out.decl(list(Vec::new(), strs.clone())),
            n.decl(call("zb_host_argc", vec![], i64())),
        ];
        s.extend(for_range(
            &i,
            int(0),
            n.e(),
            vec![expr(mcall(
                out.e(),
                "push",
                vec![call("zb_host_argv", vec![i.e()], string())],
                unit(),
            ))],
        ));
        s.push(ret(out.e()));
        s
    }));
    d
}
