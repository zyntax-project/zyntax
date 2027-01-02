//! An effect, awaits and a loop in one async body, with a value of each
//! kind live across all of them.

use std::time::{Duration, Instant};

use zynml::{Grammar2, TierOverrides, ZYNML_GRAMMAR, ZynML, ZynMLConfig, ZynMLRuntimeProfile};
use zyntax_embed::{OptimizationTier, TieredConfig, TieredRuntime, ZyntaxRuntime, ZyntaxValue};

const DECLARATIONS: &str = r#"
import prelude

struct Pair { a: i64, b: f64 }

fiber def values(): i64 {
    yield 10
    yield 20
}
"#;

/// Every runtime an async body runs in, with and without the probes of a
/// running loop and the indirection that lets code be replaced.
fn hosts() -> Vec<(String, ZynMLConfig)> {
    let host = |name: &str, runtime_profile, tier_overrides| {
        (
            name.to_string(),
            ZynMLConfig {
                runtime_profile,
                tier_overrides,
                ..ZynMLConfig::default()
            },
        )
    };
    let mut hosts = vec![host(
        "classic",
        ZynMLRuntimeProfile::Classic,
        TierOverrides::default(),
    )];
    for osr in [false, true] {
        for reload in [false, true] {
            let overrides = TierOverrides {
                enable_osr: Some(osr),
                enable_hot_reload: Some(reload),
                ..TierOverrides::default()
            };
            hosts.push(host(
                &format!("tiered osr={osr} reload={reload}"),
                ZynMLRuntimeProfile::TieredDevelopment,
                overrides.clone(),
            ));
            #[cfg(feature = "llvm-backend")]
            hosts.push(host(
                &format!("llvm osr={osr} reload={reload}"),
                ZynMLRuntimeProfile::TieredProductionLlvm,
                overrides,
            ));
        }
    }
    hosts
}

/// `source` compiled as `config` says.
fn load(config: ZynMLConfig, source: &str) -> Result<ZynML, String> {
    let tiered = !matches!(config.runtime_profile, ZynMLRuntimeProfile::Classic);
    let mut zynml = ZynML::with_config(config).expect("a runtime");
    let (name, symbol) = ("sleep".into(), "__zyntax_async_set_timeout".into());
    if tiered {
        let runtime = zynml.tiered_runtime_mut().expect("a tiered runtime");
        runtime.builtin_aliases_mut().insert(name, symbol);
    } else {
        zynml
            .runtime_mut()
            .config_mut()
            .builtins
            .insert(name, symbol);
    }
    let program = zynml
        .parse_to_typed_ast(&format!("{DECLARATIONS}\n{source}"))
        .expect("a program");
    let compiled = match tiered {
        true => zynml
            .tiered_runtime_mut()
            .expect("a tiered runtime")
            .compile_typed_program(program),
        false => zynml.runtime_mut().compile_typed_program(program),
    };
    compiled.map_err(|e| e.to_string())?;
    Ok(zynml)
}

/// Call each of `cases` with 41 and give those with another result.
fn call_each(zynml: &ZynML, cases: &[(String, i64)]) -> Vec<String> {
    let mut wrong = Vec::new();
    for (name, expected) in cases {
        let args = [ZyntaxValue::Int(41)];
        let task = match zynml.tiered_runtime() {
            Some(runtime) => runtime.call_async(name, &args),
            None => zynml.runtime().call_async(name, &args),
        };
        let got = task.and_then(|task| task.await_raw());
        if !matches!(got, Ok(ZyntaxValue::Int(n)) if n == *expected) {
            wrong.push(format!("{name} gives {got:?}, not {expected}"));
        }
    }
    wrong
}

/// Compare what each of `cases` gives in every host.
fn check(source: &str, cases: &[(String, i64)]) {
    let mut wrong = Vec::new();
    for (host, config) in hosts() {
        let found = match load(config, source) {
            Ok(zynml) => call_each(&zynml, cases),
            Err(e) => vec![e],
        };
        wrong.extend(found.into_iter().map(|fault| format!("{host}: {fault}")));
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

#[derive(Clone, Copy)]
enum Loop {
    Fiber,
    While,
    Range,
}

/// One body for each choice of where it awaits, how often it performs and
/// how it loops.
fn every_shape(awaiting_handler: bool, op_gives_a_value: bool) {
    let result = if op_gives_a_value { ": i64" } else { "" };
    let (def, wait) = match awaiting_handler {
        true => ("async def", "await sleep(1)"),
        false => ("def", ""),
    };
    let mut source = format!(
        r#"
effect E {{ def op(v: i64){result} }}
handler H for E {{
    {def} op(v: i64, k: Resume<i64>): i64 {{
        {wait}
        return k(v + 1)
    }}
}}
"#
    );
    let mut cases = Vec::new();
    for performs in [1, 2] {
        for awaits in 0..8 {
            for (kind, loops) in [
                ("fiber", Loop::Fiber),
                ("while", Loop::While),
                ("range", Loop::Range),
            ] {
                let name = format!("run_{performs}_{awaits:03b}_{kind}");
                let pause = |at: i64| {
                    if awaits & at != 0 {
                        "await sleep(1)"
                    } else {
                        ""
                    }
                };
                let (perform, mut expected) = match (performs, op_gives_a_value) {
                    (1, true) => ("let r = op(input)", 42),
                    (_, true) => ("let q = op(input)\n        let r = op(q)", 43),
                    (1, false) => ("op(input)\n        let r = input", 41),
                    (_, false) => ("op(input)\n        op(input)\n        let r = input", 41),
                };
                let (first, looped) = match loops {
                    Loop::Fiber => {
                        expected += 30;
                        (
                            "let fiber = values()",
                            "while let Some(item) = fiber.next() { result = result + item }",
                        )
                    }
                    Loop::While => {
                        expected += 3;
                        (
                            "let mut i: i64 = 0",
                            "while i < 3 {\n        result = result + i\n        i = i + 1\n    }",
                        )
                    }
                    Loop::Range => {
                        expected += 3;
                        ("", "for i in 0..3 { result = result + i }")
                    }
                };
                // whole 42, half 20.5, text, pair of 82 and 0.25
                expected += 42 + 41 + 1000 + 82 + 1;
                source.push_str(&format!(
                    r#"
@effect(E)
async def {name}(input: i64): i64 {{
    {first}
    let whole = input + 1
    let half = input as f64 / 2.0
    let text = f"v{{input}}"
    let pair = Pair {{ a: input * 2, b: 0.25 }}
    let mut result: i64 = 0
    {before}
    with H {{
        {perform}
        {inside}
        result = r
    }}
    {after}
    {looped}
    if text == "v41" {{ result = result + 1000 }}
    return result + whole + (half * 2.0) as i64 + pair.a + (pair.b * 4.0) as i64
}}
"#,
                    before = pause(4),
                    inside = pause(2),
                    after = pause(1),
                ));
                cases.push((name, expected));
            }
        }
    }
    check(&source, &cases);
}

#[test]
fn a_handler_that_gives_a_value() {
    every_shape(false, true);
}

#[test]
fn a_handler_that_gives_nothing() {
    every_shape(false, false);
}

#[test]
fn an_awaiting_handler_that_gives_a_value() {
    every_shape(true, true);
}

#[test]
fn an_awaiting_handler_that_gives_nothing() {
    every_shape(true, false);
}

const ADDS_ONE: &str = r#"
effect E { def op(v: i64): i64 }
handler H for E {
    def op(v: i64, k: Resume<i64>): i64 { return k(v + 1) }
}
"#;

/// The resumed value is assigned before or after an await of a literal
/// time, of itself or of the argument, and a fiber is drained after it.
#[test]
fn a_fiber_drained_after_an_effect_and_an_await() {
    let mut source = ADDS_ONE.to_string();
    let mut cases = Vec::new();
    for (n, body) in [
        "let resumed = op(input)\n await sleep(10)\n result = resumed",
        "let resumed = op(input)\n await sleep(resumed)\n result = resumed",
        "let resumed = op(input)\n await sleep(input)\n result = resumed",
        "result = op(input)\n await sleep(10)",
        "result = op(input)\n await sleep(result)",
        "result = op(input)\n await sleep(input)",
    ]
    .iter()
    .enumerate()
    {
        source.push_str(&format!(
            r#"
fiber def ten_{n}() {{ yield 10 }}
@effect(E)
async def run_{n}(input: i64): i64 {{
    let fiber = ten_{n}()
    let mut result: i64 = 0
    with H {{
        {body}
    }}
    while let Some(item) = fiber.next() {{ result = result + item }}
    return result
}}
"#
        ));
        cases.push((format!("run_{n}"), 52));
    }
    check(&source, &cases);
}

/// Loops whose own body performs, awaits or both: the program and what each
/// of its functions gives.
fn suspending_loops(awaiting_handler: bool) -> (String, Vec<(String, i64)>) {
    let bodies = [
        ("for i in 0..3 { with H { total = total + op(i) } }", 6),
        ("with H { for i in 0..3 { total = total + op(i) } }", 6),
        (
            "with H { for i in 0..3 { let r = op(i)\n await sleep(1)\n total = total + r } }",
            6,
        ),
        (
            "with H { for i in 0..3 { await sleep(1)\n total = total + op(i) } }",
            6,
        ),
        (
            "for i in 0..3 { with H { let r = op(i)\n await sleep(1)\n total = total + r } \n await sleep(1) }",
            6,
        ),
        (
            "let f = values()\n while let Some(x) = f.next() { with H { total = total + op(x) } }",
            32,
        ),
        (
            "let f = values()\n while let Some(x) = f.next() { await sleep(1)\n total = total + x }",
            30,
        ),
        (
            "let f = values()\n while let Some(x) = f.next() { with H { let r = op(x)\n await sleep(1)\n total = total + r } }",
            32,
        ),
        (
            "with H { if input > 0 { total = op(input)\n await sleep(1) } }\n for i in 0..3 { total = total + i }",
            45,
        ),
        (
            "with H { let r = op(input)\n if r > 100 { await sleep(1) }\n total = r }\n for i in 0..3 { total = total + i }",
            45,
        ),
        (
            "for i in 0..2 { for j in 0..2 { with H { total = total + op(j) }\n await sleep(1) } }",
            6,
        ),
        (
            "with H { let r = op(input)\n total = await next(r) }\n for i in 0..3 { total = total + i }",
            46,
        ),
        (
            "with H { for i in 0..3 { let r = op(i)\n total = total + await slow(r) } }",
            9,
        ),
        (
            "let mut i: i64 = 0\n while i < 5 { i = i + 1\n if i == 2 { continue }\n if i == 4 { break }\n with H { total = total + op(i) }\n await sleep(1) }",
            6,
        ),
    ];
    let mut source = match awaiting_handler {
        true => ADDS_ONE.replace(
            "    def op(v: i64, k: Resume<i64>): i64 { return",
            "    async def op(v: i64, k: Resume<i64>): i64 { await sleep(1)\n return",
        ),
        false => ADDS_ONE.to_string(),
    };
    assert_eq!(source.contains("async def op"), awaiting_handler);
    source.push_str(
        r#"
async def next(x: i64): i64 { return x + 1 }
async def slow(x: i64): i64 {
    await sleep(1)
    return x + 1
}
"#,
    );
    let mut cases = Vec::new();
    for (n, (body, expected)) in bodies.iter().enumerate() {
        source.push_str(&format!(
            r#"
@effect(E)
async def run_{n}(input: i64): i64 {{
    let half = input as f64 / 2.0
    let text = f"v{{input}}"
    let pair = Pair {{ a: input * 2, b: 0.25 }}
    let mut total: i64 = 0
    {body}
    if text == "v41" {{ total = total + 1000 }}
    return total + (half * 2.0) as i64 + pair.a + (pair.b * 4.0) as i64
}}
"#
        ));
        cases.push((format!("run_{n}"), expected + 1000 + 41 + 82 + 1));
    }
    (source, cases)
}

#[test]
fn loops_that_suspend() {
    let (source, cases) = suspending_loops(false);
    check(&source, &cases);
}

#[test]
fn loops_that_suspend_under_an_awaiting_handler() {
    let (source, cases) = suspending_loops(true);
    check(&source, &cases);
}

/// The same with the entry and the poll function of each asked of the top
/// tier, which puts its code in place while they are called.
#[test]
fn loops_that_suspend_in_the_top_tier() {
    let (source, cases) = suspending_loops(false);
    for (host, config) in hosts() {
        if matches!(config.runtime_profile, ZynMLRuntimeProfile::Classic) {
            continue;
        }
        let mut zynml = load(config, &source).unwrap_or_else(|e| panic!("{host}: {e}"));
        assert_eq!(call_each(&zynml, &cases), Vec::<String>::new(), "{host}");
        let runtime = zynml.tiered_runtime_mut().expect("a tiered runtime");
        for (name, _) in &cases {
            for function in [name.clone(), format!("{name}$poll")] {
                runtime
                    .optimize_function(&function, OptimizationTier::Optimized)
                    .unwrap_or_else(|e| panic!("{host}: {function}: {e}"));
            }
        }
        // The LLVM tier has no form for these functions and leaves them in
        // the baseline, so there is only its attempt to outlast.
        let llvm = host.starts_with("llvm");
        let until = Instant::now() + Duration::from_secs(if llvm { 2 } else { 60 });
        let mut raised = 0;
        while raised < 2 * cases.len() && Instant::now() < until {
            assert_eq!(call_each(&zynml, &cases), Vec::<String>::new(), "{host}");
            let runtime = zynml.tiered_runtime().expect("a tiered runtime");
            raised = runtime.statistics().optimized_functions;
        }
        assert!(llvm || raised >= 2 * cases.len(), "{host}: {raised} raised");
        assert_eq!(call_each(&zynml, &cases), Vec::<String>::new(), "{host}");
    }
}

/// A program with nothing but the parts that have to meet: a fiber made
/// first, an effect and an await in one scope, and the fiber's loop after it.
#[test]
fn an_effect_an_await_and_a_fiber_in_a_program_of_their_own() {
    let source = r#"
effect E { def op(v: i64): i64 }
handler H for E {
    def op(v: i64, k: Resume<i64>): i64 { return k(v + 1) }
}
fiber def values() { yield 10 }
@effect(E)
async def run(input: i64): i64 {
    let fiber = values()
    let mut result: i64 = 0
    with H {
        let resumed = op(input)
        await sleep(10)
        result = resumed
    }
    while let Some(item) = fiber.next() { result = result + item }
    return result
}
"#;
    let grammar = Grammar2::from_source(ZYNML_GRAMMAR).expect("the grammar");
    let program = || {
        grammar
            .parse_with_filename(source, "<effect_await_fiber>")
            .expect("a program")
    };
    let sleep = || ("sleep".into(), "__zyntax_async_set_timeout".into());

    let mut config = TieredConfig::development();
    config.enable_osr = true;
    config.enable_hot_reload = true;
    let mut tiered = TieredRuntime::new(config).expect("a runtime");
    tiered.builtin_aliases_mut().extend([sleep()]);
    tiered
        .compile_typed_program(program())
        .expect("it compiles");

    let mut classic = ZyntaxRuntime::new().expect("a runtime");
    classic.config_mut().builtins.extend([sleep()]);
    classic
        .compile_typed_program(program())
        .expect("it compiles");

    let input = [ZyntaxValue::Int(41)];
    for task in [
        tiered.call_async("run", &input),
        classic.call_async("run", &input),
    ] {
        let got = task.expect("a task").await_raw().expect("a result");
        assert!(matches!(got, ZyntaxValue::Int(52)), "{got:?}");
    }
}
