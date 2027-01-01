//! Explicit returns for bodies that end in their value.
//!
//! In some languages a function's result is the value of the last
//! expression of its body, and an `if` or a `match` in that position
//! passes the duty on to its branches. This pass writes such a result as
//! the `Return` it means, so nothing after the parser has to know the rule.

use crate::type_registry::{PrimitiveType, Type};
use crate::typed_ast::{
    TypedBlock, TypedDeclaration, TypedExpression, TypedNode, TypedProgram, TypedStatement,
};

/// Return the tail expression of every function, method and handler
/// operation that declares a result.
///
/// One that declares none, or declares `Unit`, keeps its body: a call at
/// its end is made for its effect. A fiber keeps its own too, since the
/// type it declares is the one it yields.
pub fn return_tail_expressions(program: &mut TypedProgram) {
    in_declarations(&mut program.declarations);
}

fn in_declarations(declarations: &mut [TypedNode<TypedDeclaration>]) {
    for declaration in declarations {
        match &mut declaration.node {
            TypedDeclaration::Function(function) if !function.is_fiber => {
                in_body(&function.return_type, function.body.as_mut());
            }
            TypedDeclaration::Class(class) => {
                for method in &mut class.methods {
                    in_body(&method.return_type, method.body.as_mut());
                }
            }
            TypedDeclaration::Impl(implementation) => {
                for method in &mut implementation.methods {
                    in_body(&method.return_type, method.body.as_mut());
                }
            }
            TypedDeclaration::EffectHandler(handler) => {
                for operation in &mut handler.handlers {
                    in_body(&operation.return_type, operation.body.as_mut());
                }
            }
            TypedDeclaration::Module(module) => in_declarations(&mut module.declarations),
            _ => {}
        }
    }
}

fn in_body(declared: &Type, body: Option<&mut TypedBlock>) {
    if matches!(
        declared,
        Type::Unknown | Type::Never | Type::Primitive(PrimitiveType::Unit)
    ) {
        return;
    }
    if let Some(body) = body {
        in_block(body);
    }
}

fn in_block(block: &mut TypedBlock) {
    let Some(last) = block.statements.last_mut() else {
        return;
    };
    match &mut last.node {
        TypedStatement::Expression(expr) => {
            if let TypedExpression::Block(inner) = &mut expr.node {
                in_block(inner);
            } else if !has_no_value(&expr.ty) {
                let value = std::mem::take(&mut last.node);
                let TypedStatement::Expression(value) = value else {
                    unreachable!("matched as an expression");
                };
                last.node = TypedStatement::Return(Some(value));
            }
        }
        TypedStatement::Block(inner) => in_block(inner),
        // Without an `else` there is a path that ends in no value.
        TypedStatement::If(branches) => {
            if let Some(else_block) = &mut branches.else_block {
                in_block(&mut branches.then_block);
                in_block(else_block);
            }
        }
        TypedStatement::Match(choice) => {
            for arm in &mut choice.arms {
                in_arm(&mut arm.body);
            }
        }
        TypedStatement::With(with) => in_block(&mut with.body),
        _ => {}
    }
}

/// An arm's body is an expression, so its `return` goes into a block.
fn in_arm(body: &mut TypedNode<TypedExpression>) {
    if let TypedExpression::Block(block) = &mut body.node {
        in_block(block);
        return;
    }
    if has_no_value(&body.ty) {
        return;
    }
    let span = body.span;
    let value = std::mem::replace(
        body,
        TypedNode::new(
            TypedExpression::Block(TypedBlock::default()),
            Type::Never,
            span,
        ),
    );
    body.node = TypedExpression::Block(TypedBlock {
        statements: vec![TypedNode::new(
            TypedStatement::Return(Some(Box::new(value))),
            Type::Never,
            span,
        )],
        span,
    });
}

fn has_no_value(ty: &Type) -> bool {
    matches!(ty, Type::Never | Type::Primitive(PrimitiveType::Unit))
}
