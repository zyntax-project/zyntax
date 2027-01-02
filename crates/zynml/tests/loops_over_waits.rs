//! What a loop goes over is still there after each wait of its body.

use zynml::{Grammar2, ZYNML_GRAMMAR};
use zyntax_embed::{ZyntaxRuntime, ZyntaxValue};

/// The calls between write over what the steps before left on the stack.
#[test]
fn a_list_and_a_string() {
    let source = r#"
def fill(n: i64): i64 {
    let xs = [n, n, n, n, n, n, n, n]
    if n == 0 { return xs[0] }
    return xs[7] + fill(n - 1)
}

async def held(a: i64): i64 {
    let ys = [a, a + 1, a + 2]
    let before = fill(20)
    await sleep(1)
    let after = fill(30)
    ys[1] = ys[1] + 10
    await sleep(1)
    let mut sum: i64 = 0
    for y in ys {
        await sleep(1)
        sum = sum * 100 + y
    }
    for z in [a, 7] {
        let between = fill(20)
        await sleep(1)
        sum = sum * 10 + z
    }
    for c in "é1" {
        await sleep(1)
        sum = sum + c as i64
    }
    return sum
}
"#;
    let program = Grammar2::from_source(ZYNML_GRAMMAR)
        .expect("grammar")
        .parse_with_filename(source, "loops_over_waits.zynml")
        .expect("parse");
    let mut rt = ZyntaxRuntime::new().expect("runtime");
    rt.config_mut().builtins.insert(
        "sleep".to_string(),
        "__zyntax_async_set_timeout".to_string(),
    );
    rt.compile_typed_program(program).expect("compile");
    let [four, one] = [4, 1].map(|n| rt.call_async("held", &[ZyntaxValue::Int(n)]).expect("call"));
    assert_eq!(four.await_raw().expect("resolve").as_i64(), Some(4150929));
    assert_eq!(one.await_raw().expect("resolve").as_i64(), Some(1120599));
}
