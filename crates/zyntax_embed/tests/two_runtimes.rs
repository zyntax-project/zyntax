//! Several runtimes live in one process, each called by name and by code
//! pointer, in turn and on threads of their own.

use zyntax_embed::{TieredRuntime, ZyntaxValue};
use zyntax_typed_ast::typed_ast::BinaryOp;
use zyntax_typed_ast::{
    Mutability, PrimitiveType, Span, Type, TypedASTBuilder, TypedProgram, Visibility,
};

const FUNCTIONS: i64 = 6;

/// `inner_i(x) = x + n + i` and `outer_i(x) = inner_i(x) * 2`, so a call
/// of `outer_i`'s code calls a function that has none yet.
fn program(n: i64) -> TypedProgram {
    let mut b = TypedASTBuilder::new();
    let span = Span::new(0, 0);
    let ty = Type::Primitive(PrimitiveType::I64);
    let mut declarations = Vec::new();
    for i in 0..FUNCTIONS {
        let (inner, outer) = (format!("inner_{i}"), format!("outer_{i}"));
        for (name, outer) in [(&inner, false), (&outer, true)] {
            let x = b.variable("x", ty.clone(), span);
            let (left, op, right) = if outer {
                let callee = b.variable(&inner, Type::Any, span);
                let call = b.call_positional(callee, vec![x], ty.clone(), span);
                (call, BinaryOp::Mul, 2)
            } else {
                (x, BinaryOp::Add, n + i)
            };
            let right = b.int_literal(right.into(), span);
            let value = b.binary(op, left, right, ty.clone(), span);
            let ret = b.return_stmt(value, span);
            let body = b.block(vec![ret], span);
            let param = b.parameter("x", ty.clone(), Mutability::Immutable, span);
            declarations.push(b.function(
                name,
                vec![param],
                ty.clone(),
                body,
                Visibility::Public,
                false,
                span,
            ));
        }
    }
    b.program(declarations, span)
}

struct Loaded {
    runtime: TieredRuntime,
    n: i64,
}

impl Loaded {
    fn new(n: i64) -> Self {
        let mut runtime = TieredRuntime::production().expect("runtime");
        // With its entry points known, every function waits for a call.
        runtime.declare_entry_points((0..FUNCTIONS).map(|i| format!("outer_{i}")));
        runtime
            .compile_typed_program(program(n))
            .expect("program compiles");
        Loaded { runtime, n }
    }

    fn by_name(&self, i: i64) {
        let got = self
            .runtime
            .call_raw(&format!("outer_{i}"), &[ZyntaxValue::Int(1)])
            .expect("the call runs");
        let expected = (1 + self.n + i) * 2;
        assert!(
            matches!(got, ZyntaxValue::Int(v) if v == expected),
            "{got:?}, not {expected}"
        );
    }

    fn by_pointer(&self, i: i64) {
        let code = self
            .runtime
            .get_function_ptr(&format!("outer_{i}"))
            .expect("a code pointer");
        // SAFETY: the function is `fn(i64) -> i64`.
        let call: extern "C" fn(i64) -> i64 = unsafe { std::mem::transmute(code) };
        for x in 0..40 {
            assert_eq!(call(x), (x + self.n + i) * 2);
        }
    }
}

#[test]
fn two_runtimes_are_called_in_turn() {
    let (a, b) = (Loaded::new(10), Loaded::new(1000));
    for i in 0..FUNCTIONS - 2 {
        a.by_pointer(i);
        b.by_pointer(i);
        b.by_name(i);
        a.by_name(i);
    }
    drop(b);
    a.by_pointer(FUNCTIONS - 2);
    a.by_name(FUNCTIONS - 1);
}

#[test]
fn runtimes_on_threads_of_their_own_are_called_by_pointer() {
    std::thread::scope(|scope| {
        for thread in 0..6 {
            scope.spawn(move || {
                for round in 0..3 {
                    let loaded = Loaded::new(thread * 1000 + round * 100);
                    for i in 0..FUNCTIONS {
                        loaded.by_pointer(i);
                        loaded.by_name(i);
                    }
                }
            });
        }
    });
}
