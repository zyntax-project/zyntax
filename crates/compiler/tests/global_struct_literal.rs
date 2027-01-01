//! A module global whose initializer is a struct literal.

use std::sync::Arc;

use zyntax_compiler::hir::HirConstant;
use zyntax_compiler::{CompilationConfig, compile_to_hir};
use zyntax_typed_ast::type_registry::{FieldDef, Mutability, NullabilityKind, TypeMetadata};
use zyntax_typed_ast::typed_ast::{TypedFieldInit, TypedStructLiteral, TypedVariable};
use zyntax_typed_ast::{
    InternedString, PrimitiveType, Span, Type, TypeRegistry, TypedDeclaration, TypedExpression,
    TypedLiteral, TypedNode, TypedProgram, Visibility,
};

fn name(s: &str) -> InternedString {
    InternedString::new_global(s)
}

fn node<T>(inner: T, ty: Type) -> TypedNode<T> {
    TypedNode {
        node: inner,
        ty,
        span: Span::new(0, 10),
    }
}

/// The initializer of `var at: Point = Point { <fields> }`, where `Point`
/// declares `x` and then `y`.
fn initializer(fields: &[(&str, i128)]) -> Result<HirConstant, String> {
    let int = || Type::Primitive(PrimitiveType::I64);
    let mut registry = TypeRegistry::new();
    let field = |s: &str| FieldDef {
        name: name(s),
        ty: int(),
        visibility: Visibility::Public,
        mutability: Mutability::Mutable,
        is_static: false,
        span: Span::new(0, 10),
        getter: None,
        setter: None,
        is_synthetic: false,
    };
    let id = registry.register_struct_type(
        name("Point"),
        vec![],
        vec![field("x"), field("y")],
        vec![],
        vec![],
        TypeMetadata::default(),
        Span::new(0, 10),
    );
    let point = Type::Named {
        id,
        type_args: vec![],
        const_args: vec![],
        variance: vec![],
        nullability: NullabilityKind::NonNull,
    };
    let literal = TypedExpression::Struct(TypedStructLiteral {
        name: name("Point"),
        fields: fields
            .iter()
            .map(|(s, v)| TypedFieldInit {
                name: name(s),
                value: Box::new(node(
                    TypedExpression::Literal(TypedLiteral::Integer(*v)),
                    int(),
                )),
            })
            .collect(),
    });
    let mut program = TypedProgram {
        checker_interface: None,
        language: None,
        declarations: vec![node(
            TypedDeclaration::Variable(TypedVariable {
                name: name("at"),
                ty: point.clone(),
                mutability: Mutability::Mutable,
                initializer: Some(Box::new(node(literal, point))),
                visibility: Visibility::Public,
            }),
            Type::Primitive(PrimitiveType::Unit),
        )],
        span: Span::new(0, 10),
        source_files: vec![],
        type_registry: registry.clone(),
    };
    let module = compile_to_hir(
        &mut program,
        Arc::new(registry),
        CompilationConfig::default(),
    )
    .map_err(|e| e.to_string())?;
    module
        .globals
        .values()
        .find(|global| global.name == name("at"))
        .and_then(|global| global.initializer.clone())
        .ok_or_else(|| "no initializer".to_string())
}

#[test]
fn the_fields_follow_the_declaration() {
    for order in [[("x", 1), ("y", 2)], [("y", 2), ("x", 1)]] {
        let constant = initializer(&order).expect("lowers");
        let HirConstant::Struct(fields) = &constant else {
            panic!("{constant:?}");
        };
        assert!(
            matches!(fields[..], [HirConstant::I64(1), HirConstant::I64(2)]),
            "{order:?}: {fields:?}"
        );
    }
}

#[test]
fn a_literal_without_a_field_is_refused() {
    assert!(initializer(&[("y", 2)]).is_err());
}
