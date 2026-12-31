//! A construct nothing lowers is an error that names it, in both
//! runtimes, never a statement that does nothing or an undefined value.

use zynml::{Grammar2, ZYNML_GRAMMAR};
use zyntax_embed::{TieredConfig, TieredRuntime, ZyntaxRuntime, ZyntaxValue};

fn parse(src: &str) -> zyntax_typed_ast::TypedProgram {
    Grammar2::from_source(ZYNML_GRAMMAR)
        .expect("grammar")
        .parse_with_filename(src, "<unlowered_kinds>")
        .expect("parse")
}

fn classic(src: &str) -> Result<ZyntaxValue, String> {
    let mut rt = ZyntaxRuntime::new().expect("runtime");
    let builtins = rt
        .config()
        .builtins
        .iter()
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    let module = rt
        .lower_typed_program(parse(src), builtins)
        .map_err(|e| e.to_string())?;
    rt.compile_module(&module).map_err(|e| e.to_string())?;
    rt.call_function_raw("main", vec![])
        .map_err(|e| e.to_string())
}

fn tiered(src: &str) -> Result<ZyntaxValue, String> {
    let mut rt = TieredRuntime::new(TieredConfig::development()).expect("runtime");
    rt.compile_typed_program(parse(src))
        .map_err(|e| e.to_string())?;
    rt.call_raw("main", &[]).map_err(|e| e.to_string())
}

fn refused(src: &str, reason: &str) {
    for (runtime, result) in [("classic", classic(src)), ("tiered", tiered(src))] {
        let error = result.expect_err(runtime);
        assert!(error.contains(reason), "{runtime}: {error}");
    }
}

#[test]
fn a_try_statement_is_refused() {
    refused(
        "def main(): i64 {\n let x = 1\n try { return x } catch IOError as e { return 2 }\n return 0\n}",
        "a try statement is not supported",
    );
}

#[test]
fn a_try_statement_inside_other_statements_is_refused() {
    refused(
        "def main(): i64 {\n let x = 1\n if x > 0 {\n try { return x } catch IOError as e { return 2 }\n }\n return 0\n}",
        "a try statement is not supported",
    );
}

#[test]
fn a_list_comprehension_is_refused() {
    refused(
        "def main(): i64 {\n let xs = [1, 2, 3]\n let ys = [x * 2 for x in xs]\n return 0\n}",
        "a list comprehension is not supported",
    );
}

#[test]
fn a_slice_is_refused() {
    refused(
        "def main(): i64 {\n let xs = [1, 2, 3]\n let ys = xs[0:2]\n return 0\n}",
        "a slice expression is not supported",
    );
}
