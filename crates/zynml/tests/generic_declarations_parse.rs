//! What the parser keeps of a generic declaration: every parameter it
//! lists, and what an impl block's type is applied to.

use zynml::{Grammar2, ZYNML_GRAMMAR};
use zyntax_typed_ast::typed_ast::{
    TypedDeclaration, TypedExpression, TypedStatement, TypedTraitImpl,
};
use zyntax_typed_ast::{Type, TypedProgram, TypedTypeParam};

fn parse(src: &str) -> TypedProgram {
    let grammar = Grammar2::from_source(ZYNML_GRAMMAR).expect("ZynML grammar should compile");
    grammar
        .parse_with_filename(src, "<generic_declarations_parse>")
        .expect("source should parse")
}

fn names(params: &[TypedTypeParam]) -> Vec<&'static str> {
    params.iter().filter_map(|p| p.name.as_str()).collect()
}

fn impls(program: &TypedProgram) -> Vec<&TypedTraitImpl> {
    program
        .declarations
        .iter()
        .filter_map(|decl| match &decl.node {
            TypedDeclaration::Impl(block) => Some(block),
            _ => None,
        })
        .collect()
}

/// The name of a type parameter used as a type.
fn spelled(program: &TypedProgram, ty: &Type) -> &'static str {
    let name = match ty {
        Type::Named { id, .. } => {
            program
                .type_registry
                .get_type_by_id(*id)
                .expect("a named type is registered")
                .name
        }
        Type::Unresolved(name) => *name,
        other => panic!("expected a name, got {other:?}"),
    };
    name.as_str().expect("interned")
}

#[test]
fn every_type_parameter_is_kept() {
    let program = parse("struct Triple<A, B, C> { a: A, b: B, c: C }");
    let TypedDeclaration::Class(class) = &program.declarations[0].node else {
        panic!("expected a struct");
    };
    assert_eq!(names(&class.type_params), ["A", "B", "C"]);
}

#[test]
fn every_parameter_of_a_function_type_is_kept() {
    let program = parse("def call(f: (i64, f64, bool) => i64): i64 { return 0 }");
    let TypedDeclaration::Function(function) = &program.declarations[0].node else {
        panic!("expected a function");
    };
    let Type::Function { params, .. } = &function.params[0].ty else {
        panic!("expected a function type, got {:?}", function.params[0].ty);
    };
    assert_eq!(params.len(), 3);
}

#[test]
fn every_parameter_of_a_lambda_is_kept() {
    let program = parse("def main() { let f = def(a, b, c): a }");
    let TypedDeclaration::Function(function) = &program.declarations[0].node else {
        panic!("expected a function");
    };
    let body = function.body.as_ref().expect("a body");
    let TypedStatement::Let(binding) = &body.statements[0].node else {
        panic!("expected a binding");
    };
    let value = binding.initializer.as_ref().expect("a value");
    let TypedExpression::Lambda(lambda) = &value.node else {
        panic!("expected a lambda, got {:?}", value.node);
    };
    let names: Vec<_> = lambda.params.iter().map(|p| p.name.as_str()).collect();
    assert_eq!(names, [Some("a"), Some("b"), Some("c")]);
}

#[test]
fn an_impl_block_keeps_its_parameters_and_the_types_arguments() {
    let program = parse(
        r#"
        struct Entry<K, V> { key: K, value: V }
        impl<A, B> Entry<A, B> {
            def key_of(self): A { return self.key }
            def with<W>(self, value: W): Entry<A, W> { return Entry { key: self.key, value: value } }
        }
        impl<T> Display for Entry<T, i64> {
            def to_string(self): String { return "entry" }
        }
        impl i64 {
            extern def abs(self): i64
        }
        "#,
    );
    let blocks = impls(&program);
    assert_eq!(names(&blocks[0].type_params), ["A", "B"]);
    assert_eq!(spelled(&program, &blocks[0].for_type), "Entry");
    let args: Vec<_> = blocks[0]
        .for_type_args
        .iter()
        .map(|ty| spelled(&program, ty))
        .collect();
    assert_eq!(args, ["A", "B"]);
    assert!(blocks[0].methods[0].type_params.is_empty());
    assert_eq!(names(&blocks[0].methods[1].type_params), ["W"]);

    assert_eq!(names(&blocks[1].type_params), ["T"]);
    assert_eq!(blocks[1].for_type_args.len(), 2);

    assert_eq!(spelled(&program, &blocks[2].for_type), "i64");
    assert!(blocks[2].for_type_args.is_empty());
}

#[test]
fn a_let_statement_is_one_statement_however_it_is_spelled() {
    let program = parse(
        r#"
        def main(): i64 {
            let a = 1
            let b: i64 = 2
            let mut c = 3
            let mut d: i64 = 4
            let mutable: i64 = 5
            return 0
        }
        "#,
    );
    let TypedDeclaration::Function(function) = &program.declarations[0].node else {
        panic!("expected a function");
    };
    let body = function.body.as_ref().expect("a body");
    let bound: Vec<_> = body
        .statements
        .iter()
        .filter_map(|stmt| match &stmt.node {
            TypedStatement::Let(binding) => binding.name.as_str(),
            _ => None,
        })
        .collect();
    assert_eq!(bound, ["a", "b", "c", "d", "mutable"]);
    assert_eq!(
        body.statements.len(),
        6,
        "no other statement but the return"
    );
}
