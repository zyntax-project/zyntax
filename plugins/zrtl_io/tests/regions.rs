//! Each write to a standard stream is a region.

#[path = "../../test_support/regions.rs"]
mod regions;

use regions::regions;
use zrtl::string_new;
use zrtl_io::*;

#[test]
fn a_write_is_a_region() {
    let text = string_new("text");
    let empty = string_new("");
    let boxed = zrtl::DynamicBox::null();
    let null = std::ptr::null();
    let writes: [(&str, &dyn Fn()); 20] = unsafe {
        [
            ("print", &|| io_print(text)),
            ("println", &|| io_println(text)),
            ("println of nothing", &|| io_println(empty)),
            ("println of null", &|| io_println(null)),
            ("eprint", &|| io_eprint(text)),
            ("eprintln", &|| io_eprintln(text)),
            ("print_i64", &|| io_print_i64(1)),
            ("println_u64", &|| io_println_u64(1)),
            ("println_f64", &|| io_println_f64(1.5)),
            ("println_bool", &|| io_println_bool(true)),
            ("println_char", &|| io_println_char(65)),
            ("flush", &|| {
                io_flush();
            }),
            ("flush_stderr", &|| {
                io_flush_stderr();
            }),
            ("print_dynamic", &|| io_print_dynamic(&boxed)),
            ("println_dynamic", &|| io_println_dynamic(&boxed)),
            ("eprint_dynamic", &|| io_eprint_dynamic(&boxed)),
            ("eprintln_dynamic", &|| io_eprintln_dynamic(&boxed)),
            ("print_array_f32", &|| io_print_array_f32(null.cast())),
            ("print_array_i64", &|| io_print_array_i64(null.cast())),
            ("print_array_f64", &|| io_print_array_f64(null.cast())),
        ]
    };
    for (name, write) in writes {
        assert_eq!(regions(write).1, 1, "{name}");
    }
}
