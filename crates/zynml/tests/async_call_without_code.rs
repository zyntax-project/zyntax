//! An async call whose poll function has no code is an error, and a function
//! that is not async settles with what it gives.

use zynml::{Grammar2, ZYNML_GRAMMAR};
use zyntax_compiler::hir::{
    HirConstant, HirFunction, HirId, HirInstruction, HirModule, HirType, HirValueKind,
};
use zyntax_embed::{
    RuntimeResult, TieredConfig, TieredRuntime, TypedProgram, ZyntaxPromise, ZyntaxRuntime,
    ZyntaxValue,
};

/// The value kept over the await reaches the loop from before it and from
/// its own end.
const SLEEPS_THEN_LOOPS: &str = r#"
async def run(input: i64): i64 {
    let mut total: i64 = input
    await sleep(1)
    let mut i: i64 = 0
    while i < 3 {
        total = total + i
        i = i + 1
    }
    return total
}
"#;

fn parsed(source: &str) -> TypedProgram {
    Grammar2::from_source(ZYNML_GRAMMAR)
        .expect("the grammar")
        .parse_with_filename(source, "<async_call_without_code>")
        .expect("a program")
}

enum Host {
    Classic(ZyntaxRuntime),
    Tiered(TieredRuntime),
}

impl Host {
    fn compile(&mut self, module: HirModule) -> RuntimeResult<()> {
        match self {
            Host::Classic(rt) => rt.compile_module(&module),
            Host::Tiered(rt) => rt.compile_module(module),
        }
    }

    fn call(&self, name: &str, args: &[ZyntaxValue]) -> RuntimeResult<ZyntaxPromise> {
        match self {
            Host::Classic(rt) => rt.call_async(name, args),
            Host::Tiered(rt) => rt.call_async(name, args),
        }
    }
}

/// Both runtimes, the second with and without probes and replaceable code.
fn hosts() -> Vec<(String, Host)> {
    let mut classic = ZyntaxRuntime::new().expect("a runtime");
    classic.set_run_interp_opts(false);
    let mut hosts = vec![("classic".to_string(), Host::Classic(classic))];
    for osr in [false, true] {
        for reload in [false, true] {
            let mut config = TieredConfig::development();
            config.enable_osr = osr;
            config.enable_hot_reload = reload;
            let mut tiered = TieredRuntime::new(config).expect("a runtime");
            tiered.set_run_interp_opts(false);
            hosts.push((
                format!("tiered osr={osr} reload={reload}"),
                Host::Tiered(tiered),
            ));
        }
    }
    hosts
}

/// The program lowered, with `damage` done to the function that polls `run`.
fn damaged(damage: impl Fn(&mut HirFunction)) -> HirModule {
    let mut lowering = TieredRuntime::new(TieredConfig::development()).expect("a runtime");
    lowering
        .builtin_aliases_mut()
        .insert("sleep".into(), "__zyntax_async_set_timeout".into());
    let mut module = lowering
        .lower_to_hir(parsed(SLEEPS_THEN_LOOPS))
        .expect("lowered");
    let poll = module
        .functions
        .values_mut()
        .find(|f| f.name.resolve_global().as_deref() == Some("run$poll"))
        .expect("the poll function");
    damage(poll);
    module
}

#[test]
fn a_poll_function_that_does_not_compile_fails_the_compile() {
    for (host, mut runtime) in hosts() {
        let module = damaged(|poll| {
            let phi = poll
                .blocks
                .values_mut()
                .find_map(|block| block.phis.first_mut())
                .expect("a join");
            phi.incoming[0].0 = HirId::new();
        });
        let error = runtime
            .compile(module)
            .expect_err(&format!("{host}: the poll function has a fault"))
            .to_string();
        assert!(
            error.contains("'run' could not be compiled")
                && error.contains("mismatched argument count"),
            "{host}: {error}"
        );

        // The runtime goes on: nothing of the module stays behind.
        runtime
            .compile(damaged(|_| ()))
            .unwrap_or_else(|e| panic!("{host}: the program without the fault: {e}"));
        let got = runtime
            .call("run", &[ZyntaxValue::Int(39)])
            .and_then(|task| task.await_raw());
        assert!(matches!(got, Ok(ZyntaxValue::Int(42))), "{host}: {got:?}");
    }
}

/// A backend without an encoding for the function says so without failing the
/// module. The call has nothing to poll, which is not a result.
#[test]
fn a_declined_poll_function_fails_the_call() {
    for (host, mut runtime) in hosts() {
        let module = damaged(|poll| {
            let lanes = HirType::Vector(Box::new(HirType::F32), 8);
            let scalar =
                poll.create_value(HirType::F32, HirValueKind::Constant(HirConstant::F32(0.0)));
            let result = poll.create_value(lanes.clone(), HirValueKind::Instruction);
            let entry = poll.entry_block;
            poll.blocks
                .get_mut(&entry)
                .expect("an entry")
                .instructions
                .push(HirInstruction::VectorSplat {
                    result,
                    ty: lanes,
                    scalar,
                });
        });
        runtime
            .compile(module)
            .unwrap_or_else(|e| panic!("{host}: {e}"));
        let got = runtime
            .call("run", &[ZyntaxValue::Int(39)])
            .and_then(|task| task.await_raw());
        let error = got.expect_err(&format!("{host}: there is nothing to poll"));
        assert!(
            error.to_string().contains("no compiled code"),
            "{host}: {error}"
        );
    }
}

#[test]
fn a_function_that_is_not_async_settles_with_its_result() {
    let source = r#"
def next(v: i64): i64 { return v + 1 }
def zero(): i64 { return 0 }
def half(v: i64): f64 { return v as f64 / 2.0 }
def nothing(v: i64) { let w = v }
"#;
    for (host, mut runtime) in hosts() {
        let compiled = match &mut runtime {
            Host::Classic(rt) => rt.compile_typed_program(parsed(source)),
            Host::Tiered(rt) => rt.compile_typed_program(parsed(source)),
        };
        compiled.unwrap_or_else(|e| panic!("{host}: {e}"));
        let call = |name, args: &[ZyntaxValue]| {
            runtime
                .call(name, args)
                .and_then(|task| task.await_raw())
                .unwrap_or_else(|e| panic!("{host}: {name}: {e}"))
        };
        let input = [ZyntaxValue::Int(41)];
        let next = call("next", &input);
        assert!(matches!(next, ZyntaxValue::Int(42)), "{host}: {next:?}");
        let zero = call("zero", &[]);
        assert!(matches!(zero, ZyntaxValue::Int(0)), "{host}: {zero:?}");
        let half = call("half", &input);
        assert!(
            matches!(half, ZyntaxValue::Float(v) if v == 20.5),
            "{host}: {half:?}"
        );
        let nothing = call("nothing", &input);
        assert!(
            matches!(nothing, ZyntaxValue::Null | ZyntaxValue::Void),
            "{host}: {nothing:?}"
        );
    }
}
