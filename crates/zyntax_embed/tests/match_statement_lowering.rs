//! What a match statement tests, binds and refuses.

use zyntax_embed::{ZyntaxRuntime, ZyntaxValue};
use zyntax_typed_ast::typed_ast::{
    TypedCall, TypedEnum, TypedLiteralPattern, TypedMatch, TypedMatchExpr, TypedPath,
    TypedStatement, TypedVariant, TypedVariantFields,
};
use zyntax_typed_ast::{
    BinaryOp, Mutability, PrimitiveType, Span, Type, TypedASTBuilder, TypedBlock, TypedDeclaration,
    TypedExpression, TypedMatchArm, TypedNode, TypedPattern, Visibility,
};

const SPAN: Span = Span {
    start: 0,
    end: 0,
    file: 0,
};

type Expr = TypedNode<TypedExpression>;
type Stmt = TypedNode<TypedStatement>;
type Pattern = TypedNode<TypedPattern>;

fn i64_ty() -> Type {
    Type::Primitive(PrimitiveType::I64)
}

fn int(b: &mut TypedASTBuilder, value: i128) -> Expr {
    let mut literal = b.int_literal(value, SPAN);
    literal.ty = i64_ty();
    literal
}

fn pattern(node: TypedPattern) -> Pattern {
    TypedNode::new(node, Type::Any, SPAN)
}

fn bind(b: &mut TypedASTBuilder, name: &str) -> Pattern {
    pattern(TypedPattern::Identifier {
        name: b.intern(name),
        mutability: Mutability::Immutable,
    })
}

fn number(value: i128) -> Pattern {
    pattern(TypedPattern::Literal(TypedLiteralPattern::Integer(value)))
}

fn returns(value: Expr) -> Expr {
    block(vec![TypedNode::new(
        TypedStatement::Return(Some(Box::new(value))),
        Type::Any,
        SPAN,
    )])
}

fn block(statements: Vec<Stmt>) -> Expr {
    TypedNode::new(
        TypedExpression::Block(TypedBlock {
            statements,
            span: SPAN,
        }),
        Type::Primitive(PrimitiveType::Unit),
        SPAN,
    )
}

fn arm(pattern: Pattern, guard: Option<Expr>, body: Expr) -> TypedMatchArm {
    TypedMatchArm {
        pattern: Box::new(pattern),
        guard: guard.map(Box::new),
        body: Box::new(body),
    }
}

fn matching(scrutinee: Expr, arms: Vec<TypedMatchArm>) -> Stmt {
    TypedNode::new(
        TypedStatement::Match(TypedMatch {
            scrutinee: Box::new(scrutinee),
            arms,
        }),
        Type::Primitive(PrimitiveType::Unit),
        SPAN,
    )
}

/// `Shape::variant`, called when it has arguments.
fn variant(b: &mut TypedASTBuilder, name: &str, args: Vec<Expr>) -> Expr {
    let path = TypedNode::new(
        TypedExpression::Path(TypedPath {
            segments: vec![b.intern("Shape"), b.intern(name)],
        }),
        Type::Any,
        SPAN,
    );
    if args.is_empty() {
        return path;
    }
    TypedNode::new(
        TypedExpression::Call(TypedCall {
            callee: Box::new(path),
            positional_args: args,
            named_args: vec![],
            type_args: vec![],
        }),
        Type::Any,
        SPAN,
    )
}

/// `enum Shape { Empty, Line(i64), Box(i64, i64) }`
fn shape_enum(b: &mut TypedASTBuilder) -> TypedNode<TypedDeclaration> {
    let variants = [("Empty", 0), ("Line", 1), ("Box", 2)]
        .into_iter()
        .map(|(name, fields)| TypedVariant {
            name: b.intern(name),
            fields: if fields == 0 {
                TypedVariantFields::Unit
            } else {
                TypedVariantFields::Tuple(vec![i64_ty(); fields])
            },
            discriminant: None,
            span: SPAN,
        })
        .collect();
    TypedNode::new(
        TypedDeclaration::Enum(TypedEnum {
            name: b.intern("Shape"),
            type_params: vec![],
            variants,
            visibility: Visibility::Public,
            span: SPAN,
        }),
        Type::Any,
        SPAN,
    )
}

fn shape_pattern(b: &mut TypedASTBuilder, name: &str, fields: Vec<Pattern>) -> Pattern {
    b.enum_pattern("Shape", name, fields, SPAN)
}

fn main_of(b: &mut TypedASTBuilder, statements: Vec<Stmt>) -> TypedNode<TypedDeclaration> {
    let body = b.block(statements, SPAN);
    b.function(
        "main",
        vec![],
        i64_ty(),
        body,
        Visibility::Public,
        false,
        SPAN,
    )
}

fn compile(
    b: TypedASTBuilder,
    declarations: Vec<TypedNode<TypedDeclaration>>,
) -> Result<ZyntaxRuntime, String> {
    let program = { b }.program(declarations, SPAN);
    let mut runtime = ZyntaxRuntime::new().expect("runtime");
    runtime
        .compile_typed_program(program)
        .map_err(|e| e.to_string())?;
    Ok(runtime)
}

fn run(b: TypedASTBuilder, declarations: Vec<TypedNode<TypedDeclaration>>) -> i64 {
    let runtime = compile(b, declarations).expect("the program should compile");
    match runtime.call_raw("main", &[]).expect("main should run") {
        ZyntaxValue::Int(value) => value,
        other => panic!("main returned {other:?}"),
    }
}

/// The area of a shape by a match with one arm for each variant.
fn area(shape: impl FnOnce(&mut TypedASTBuilder) -> Expr) -> i64 {
    let mut b = TypedASTBuilder::new();
    let declared = shape_enum(&mut b);
    let scrutinee = shape(&mut b);
    let empty = shape_pattern(&mut b, "Empty", vec![]);
    let x = bind(&mut b, "x");
    let line = shape_pattern(&mut b, "Line", vec![x]);
    let (w, h) = (bind(&mut b, "w"), bind(&mut b, "h"));
    let boxed = shape_pattern(&mut b, "Box", vec![w, h]);
    let minus = int(&mut b, -1);
    let x = b.variable("x", Type::Any, SPAN);
    let (w, h) = (
        b.variable("w", Type::Any, SPAN),
        b.variable("h", Type::Any, SPAN),
    );
    let product = b.binary(BinaryOp::Mul, w, h, i64_ty(), SPAN);
    let matched = matching(
        scrutinee,
        vec![
            arm(empty, None, returns(minus)),
            arm(line, None, returns(x)),
            arm(boxed, None, returns(product)),
        ],
    );
    let main = main_of(&mut b, vec![matched]);
    run(b, vec![declared, main])
}

#[test]
fn each_variant_takes_its_own_arm_and_payload() {
    assert_eq!(area(|b| variant(b, "Empty", vec![])), -1);
    assert_eq!(
        area(|b| {
            let x = int(b, 7);
            variant(b, "Line", vec![x])
        }),
        7
    );
    assert_eq!(
        area(|b| {
            let (w, h) = (int(b, 6), int(b, 7));
            variant(b, "Box", vec![w, h])
        }),
        42
    );
}

#[test]
fn a_guard_that_says_no_leaves_the_value_to_the_next_arm() {
    for (value, expected) in [(3, 30), (30, 3)] {
        let mut b = TypedASTBuilder::new();
        let scrutinee = int(&mut b, value);
        let n = bind(&mut b, "n");
        let (read, limit) = (b.variable("n", Type::Any, SPAN), int(&mut b, 10));
        let small = b.binary(
            BinaryOp::Lt,
            read,
            limit,
            Type::Primitive(PrimitiveType::Bool),
            SPAN,
        );
        let (many, few) = (int(&mut b, 30), int(&mut b, 3));
        let matched = matching(
            scrutinee,
            vec![
                arm(n, Some(small), returns(many)),
                arm(pattern(TypedPattern::Wildcard), None, returns(few)),
            ],
        );
        let main = main_of(&mut b, vec![matched]);
        assert_eq!(run(b, vec![main]), expected, "matching {value}");
    }
}

#[test]
fn alternatives_and_ranges_take_their_values() {
    for (value, expected) in [(1, 10), (2, 10), (5, 20), (9, 20), (10, 30)] {
        let mut b = TypedASTBuilder::new();
        let scrutinee = int(&mut b, value);
        let either = pattern(TypedPattern::Or(vec![number(1), number(2)]));
        let bound = |value| {
            Box::new(TypedNode::new(
                TypedLiteralPattern::Integer(value),
                i64_ty(),
                SPAN,
            ))
        };
        let range = pattern(TypedPattern::Range {
            start: bound(5),
            end: bound(10),
            inclusive: false,
        });
        let results = [int(&mut b, 10), int(&mut b, 20), int(&mut b, 30)];
        let [first, second, third] = results;
        let matched = matching(
            scrutinee,
            vec![
                arm(either, None, returns(first)),
                arm(range, None, returns(second)),
                arm(pattern(TypedPattern::Wildcard), None, returns(third)),
            ],
        );
        let main = main_of(&mut b, vec![matched]);
        assert_eq!(run(b, vec![main]), expected, "matching {value}");
    }
}

/// `let n = 5; match 9 { n => {} }; return n`
#[test]
fn a_binding_hides_a_variable_only_inside_its_arm() {
    let mut b = TypedASTBuilder::new();
    let five = int(&mut b, 5);
    let outer = b.let_statement("n", i64_ty(), Mutability::Immutable, Some(five), SPAN);
    let nine = int(&mut b, 9);
    let n = bind(&mut b, "n");
    let matched = matching(nine, vec![arm(n, None, block(vec![]))]);
    let read = b.variable("n", i64_ty(), SPAN);
    let end = b.return_stmt(read, SPAN);
    let main = main_of(&mut b, vec![outer, matched, end]);
    assert_eq!(run(b, vec![main]), 5);
}

/// `best` is bound by one arm and assigned by another, in a match
/// statement and in one used as a value.
#[test]
fn an_arm_may_assign_a_variable_another_arm_hides() {
    for as_value in [false, true] {
        let mut b = TypedASTBuilder::new();
        let declared = shape_enum(&mut b);
        let one = int(&mut b, 1);
        let outer = b.let_statement("best", i64_ty(), Mutability::Mutable, Some(one), SPAN);
        let scrutinee = variant(&mut b, "Empty", vec![]);
        let best = bind(&mut b, "best");
        let line = shape_pattern(&mut b, "Line", vec![best]);
        let target = b.variable("best", i64_ty(), SPAN);
        let seven = int(&mut b, 7);
        let assigned = b.binary(BinaryOp::Assign, target, seven, i64_ty(), SPAN);
        let (ten, three) = (int(&mut b, 10), int(&mut b, 3));
        let evaluate =
            |e: Expr| TypedNode::new(TypedStatement::Expression(Box::new(e)), i64_ty(), SPAN);
        let mut assigns = block(vec![evaluate(assigned), evaluate(three)]);
        assigns.ty = i64_ty();
        let arms = vec![
            arm(line, None, ten),
            arm(pattern(TypedPattern::Wildcard), None, assigns),
        ];
        let matched = if as_value {
            let value = TypedNode::new(
                TypedExpression::Match(TypedMatchExpr {
                    scrutinee: Box::new(scrutinee),
                    arms,
                }),
                i64_ty(),
                SPAN,
            );
            b.let_statement("got", i64_ty(), Mutability::Immutable, Some(value), SPAN)
        } else {
            matching(scrutinee, arms)
        };
        let read = b.variable("best", i64_ty(), SPAN);
        let end = b.return_stmt(read, SPAN);
        let main = main_of(&mut b, vec![outer, matched, end]);
        assert_eq!(run(b, vec![declared, main]), 7, "as a value: {as_value}");
    }
}

/// A computed i64 is held where the variant declares a usize.
#[test]
fn a_payload_as_wide_as_a_pointer_takes_an_i64() {
    let mut b = TypedASTBuilder::new();
    let name = b.intern("Shape");
    let line = TypedVariant {
        name: b.intern("Line"),
        fields: TypedVariantFields::Tuple(vec![Type::Primitive(PrimitiveType::USize)]),
        discriminant: None,
        span: SPAN,
    };
    let declared = TypedNode::new(
        TypedDeclaration::Enum(TypedEnum {
            name,
            type_params: vec![],
            variants: vec![line],
            visibility: Visibility::Public,
            span: SPAN,
        }),
        Type::Any,
        SPAN,
    );
    let (left, right) = (int(&mut b, 2), int(&mut b, 3));
    let sum = b.binary(BinaryOp::Add, left, right, i64_ty(), SPAN);
    let scrutinee = variant(&mut b, "Line", vec![sum]);
    let x = bind(&mut b, "x");
    let held = shape_pattern(&mut b, "Line", vec![x]);
    let x = b.variable("x", Type::Any, SPAN);
    let main_body = matching(scrutinee, vec![arm(held, None, returns(x))]);
    let main = main_of(&mut b, vec![main_body]);
    assert_eq!(run(b, vec![declared, main]), 5);
}

#[test]
fn a_variant_the_enum_lacks_is_refused() {
    let mut b = TypedASTBuilder::new();
    let declared = shape_enum(&mut b);
    let scrutinee = variant(&mut b, "Empty", vec![]);
    let wrong = shape_pattern(&mut b, "Circle", vec![]);
    let (one, two) = (int(&mut b, 1), int(&mut b, 2));
    let matched = matching(
        scrutinee,
        vec![
            arm(wrong, None, returns(one)),
            arm(pattern(TypedPattern::Wildcard), None, returns(two)),
        ],
    );
    let main = main_of(&mut b, vec![matched]);
    let error = compile(b, vec![declared, main]).err().expect("refused");
    assert!(
        error.contains("`Circle` is not a variant of Shape"),
        "{error}"
    );
}

#[test]
fn a_match_that_misses_a_value_is_refused() {
    let mut b = TypedASTBuilder::new();
    let declared = shape_enum(&mut b);
    let scrutinee = variant(&mut b, "Empty", vec![]);
    let empty = shape_pattern(&mut b, "Empty", vec![]);
    let line = shape_pattern(&mut b, "Line", vec![number(0)]);
    let wild = || pattern(TypedPattern::Wildcard);
    let boxed = shape_pattern(&mut b, "Box", vec![wild(), wild()]);
    let results = [int(&mut b, 1), int(&mut b, 2), int(&mut b, 3)];
    let [first, second, third] = results;
    let matched = matching(
        scrutinee,
        vec![
            arm(empty, None, returns(first)),
            arm(line, None, returns(second)),
            arm(boxed, None, returns(third)),
        ],
    );
    let main = main_of(&mut b, vec![matched]);
    let error = compile(b, vec![declared, main]).err().expect("refused");
    assert!(
        error.contains("no arm of this match takes `Line(_)`"),
        "{error}"
    );
}

#[test]
fn an_enum_that_holds_itself_by_value_is_refused() {
    let mut b = TypedASTBuilder::new();
    let name = b.intern("Tree");
    let node = TypedVariant {
        name: b.intern("Node"),
        fields: TypedVariantFields::Tuple(vec![Type::Unresolved(name)]),
        discriminant: None,
        span: SPAN,
    };
    let declared = TypedNode::new(
        TypedDeclaration::Enum(TypedEnum {
            name,
            type_params: vec![],
            variants: vec![node],
            visibility: Visibility::Public,
            span: SPAN,
        }),
        Type::Any,
        SPAN,
    );
    let error = compile(b, vec![declared]).err().expect("refused");
    assert!(error.contains("no finite size"), "{error}");
}
