//! Reading a body: the type of each value in it, as far as the program
//! says, and the uses of generic declarations rewritten on the way.

use super::traits::{Extended, Extension};
use super::types::{Arg, Infer, Param, Subst, adopts, lookup, named, params_of};
use super::{Expr, Instantiate, Stmt, Work, is_unknown, stated};
use crate::CompilerResult;
use crate::builtin_class::BuiltinClass;
use rustc_hash::FxHashMap;
use zyntax_typed_ast::source::Span;
use zyntax_typed_ast::type_registry::{AsyncKind, CallingConvention};
use zyntax_typed_ast::typed_ast::{
    BinaryOp, TypedBlock, TypedCall, TypedCast, TypedDeclaration, TypedExpression, TypedFieldInit,
    TypedLambda, TypedLambdaBody, TypedLet, TypedLiteral, TypedLoop, TypedMatch, TypedMatchArm,
    TypedMethodCall, TypedMethodParam, TypedNamedArg, TypedNode, TypedPattern,
    TypedSelectOperation, TypedStatement, TypedWhile, UnaryOp,
};
use zyntax_typed_ast::{
    ConstValue, InternedString, Mutability, NullabilityKind, ParamInfo, PrimitiveType, Type,
    TypeId, TypeKind, TypeRegistry, VariantFields,
};

/// What is known of a value.
#[derive(Clone, Debug)]
pub(super) struct Known {
    pub(super) ty: Type,
    /// Whether it is a literal, which takes the type it is asked to have.
    weak: bool,
    /// The integer it spells, when it is one written out.
    pub(super) spells: Option<i128>,
}

impl Known {
    fn of(ty: Type) -> Self {
        Self {
            ty,
            weak: false,
            spells: None,
        }
    }

    fn with_weakness(ty: Type, weak: bool) -> Self {
        Self {
            weak,
            ..Self::of(ty)
        }
    }

    fn unknown() -> Self {
        Self::of(Type::Unknown)
    }

    fn primitive(p: PrimitiveType) -> Self {
        Self::of(Type::Primitive(p))
    }
}

/// A name a body has bound.
struct Local {
    known: Known,
    /// What it is renamed to, when the name already stands for something
    /// else around the scope it is in. What is built from a body has one
    /// scope for all of it.
    renamed: Option<InternedString>,
    /// Whether it is declared as never assigned again.
    fixed: bool,
}

impl From<Known> for Local {
    fn from(known: Known) -> Self {
        Self {
            known,
            renamed: None,
            fixed: false,
        }
    }
}

/// The body being read.
struct Body {
    scopes: Vec<FxHashMap<InternedString, Local>>,
    renames: usize,
    subst: Subst,
    /// What the function says it returns; unknown when it does not say.
    returns: Type,
    returned: Vec<Known>,
    /// Whether the program itself wrote it, rather than a module.
    own: bool,
    /// Whether every name a body can read is one this pass has bound. A
    /// handler and a kernel are given others.
    closed: bool,
    /// Whether a yield here suspends it, giving what the function declares.
    fiber: bool,
}

impl Body {
    fn new(subst: Subst, returns: Type, own: bool) -> Self {
        Self {
            scopes: vec![FxHashMap::default()],
            renames: 0,
            subst,
            returns,
            returned: Vec::new(),
            own,
            closed: true,
            fiber: false,
        }
    }

    fn find(&self, name: InternedString) -> Option<&Local> {
        self.scopes.iter().rev().find_map(|scope| scope.get(&name))
    }

    fn local(&self, name: InternedString) -> Option<&Known> {
        self.find(name).map(|local| &local.known)
    }

    /// Bind a parameter.
    fn bind(&mut self, name: InternedString, known: Known) {
        if let Some(scope) = self.scopes.last_mut() {
            scope.insert(name, known.into());
        }
    }

    /// Bind a name a statement or a pattern declares, and rename it there
    /// when it hides one of a scope around this.
    fn declare(&mut self, name: &mut InternedString, known: Known) {
        let declared = *name;
        let Some((inner, outer)) = self.scopes.split_last_mut() else {
            return;
        };
        let renamed = match inner.get(&declared) {
            Some(again) => again.renamed,
            None if outer.iter().any(|scope| scope.contains_key(&declared)) => {
                self.renames += 1;
                Some(InternedString::new_global(&format!(
                    "{}'{}",
                    declared.as_str().unwrap_or("?"),
                    self.renames
                )))
            }
            None => None,
        };
        let local = Local {
            renamed,
            ..known.into()
        };
        inner.insert(declared, local);
        if let Some(renamed) = renamed {
            *name = renamed;
        }
    }

    /// The type every return agrees on.
    fn agreed(&self) -> Type {
        agreed(&self.returned).ty
    }
}

/// The type a set of values has in common. Numbers meet where an operation
/// on them would happen; literals give way to the rest, and whole ones to
/// those with a fraction.
fn agreed(values: &[Known]) -> Known {
    let leads = values
        .iter()
        .find(|v| !v.weak)
        .or_else(|| values.iter().find(|v| is_float(&v.ty)))
        .or(values.first());
    let Some(first) = leads else {
        return Known::unknown();
    };
    let number = |v: &Known| matches!(&v.ty, Type::Primitive(p) if p.is_numeric());
    if !first.weak && values.iter().all(number) {
        let (typed, literals): (Vec<_>, Vec<_>) = values.iter().partition(|v| !v.weak);
        let mut rest = typed.into_iter().chain(literals);
        let first = rest.next().cloned().unwrap_or_else(Known::unknown);
        return rest.fold(first, |met, next| {
            let float = is_float(&met.ty) || is_float(&next.ty);
            if is_unknown(&met.ty) || met.ty == next.ty && !next.weak {
                met
            } else if float && is_float(&met.ty) != is_float(&next.ty) {
                arithmetic(BinaryOp::Add, &met, next)
            } else {
                meeting(BinaryOp::Add, &met, next).map_or_else(Known::unknown, Known::of)
            }
        });
    }
    let gives_way = |v: &Known| v.ty == first.ty || (v.weak && adopts(&v.ty, &first.ty));
    if !values.iter().all(gives_way) {
        return Known::unknown();
    }
    first.clone()
}

/// Whether `ty` is a number with a fraction, or an array of such.
fn is_float(ty: &Type) -> bool {
    match ty {
        Type::Primitive(p) => p.is_float(),
        Type::Array { element_type, .. } => is_float(element_type),
        _ => false,
    }
}

/// What `op` between two primitives gives: a whole number beside one with a
/// fraction is made one too, and two whole numbers meet where the operation
/// is built.
fn arithmetic(op: BinaryOp, left: &Known, right: &Known) -> Known {
    let weak = left.weak && right.weak;
    let of = |ty: &Type| Known::with_weakness(ty.clone(), weak);
    let (Type::Primitive(l), Type::Primitive(r)) = (&left.ty, &right.ty) else {
        return Known::unknown();
    };
    if l.is_float() && r.is_integral() {
        return of(&left.ty);
    }
    if l.is_integral() && r.is_float() {
        return of(&right.ty);
    }
    if weak || !l.is_numeric() || !r.is_numeric() {
        return Known::with_weakness(agreed(&[left.clone(), right.clone()]).ty, weak);
    }
    if let Some(ty) = meeting(op, left, right) {
        return Known::of(ty);
    }
    // The bits of the result are the same at either type.
    of(if l.size_of() >= r.size_of() {
        &left.ty
    } else {
        &right.ty
    })
}

/// The type two numbers of one kind meet at for `op`, where one holds both.
/// At most one of them is a literal.
fn meeting(op: BinaryOp, left: &Known, right: &Known) -> Option<Type> {
    let (Type::Primitive(l), Type::Primitive(r)) = (&left.ty, &right.ty) else {
        return None;
    };
    if l.is_float() && r.is_float() {
        let takes_left = right.weak || !left.weak && l.size_of() >= r.size_of();
        return Some(if takes_left { &left.ty } else { &right.ty }.clone());
    }
    // A literal is built as a whole number of its own before it meets the
    // other side.
    let side = |known: &Known, p: PrimitiveType| {
        let p = if known.weak { PrimitiveType::I64 } else { p };
        (p, known.spells)
    };
    crate::ssa::widths::primitive_operation(&op, side(left, *l), side(right, *r))
}

/// The parameters of a call, or fields of a literal, and what is given for
/// each: a pattern by its position or its name.
type Patterns = [(InternedString, Type)];

/// What a variant carries, each part with the name it has, if any.
type Payload = Vec<(Option<InternedString>, Type)>;

fn integer() -> Type {
    Type::Primitive(PrimitiveType::I64)
}

fn boolean() -> Type {
    Type::Primitive(PrimitiveType::Bool)
}

pub(super) fn array(element: Type, size: Option<ConstValue>) -> Type {
    Type::Array {
        element_type: Box::new(element),
        size,
        nullability: NullabilityKind::NonNull,
    }
}

fn function(params: Vec<Type>, result: Type) -> Type {
    let params = params
        .into_iter()
        .map(|ty| ParamInfo {
            name: None,
            ty,
            is_optional: false,
            is_varargs: false,
            is_keyword_only: false,
            is_positional_only: false,
            is_out: false,
            is_ref: false,
            is_inout: false,
        })
        .collect();
    Type::Function {
        params,
        return_type: Box::new(result),
        is_varargs: false,
        has_named_params: false,
        has_default_params: false,
        async_kind: AsyncKind::Sync,
        calling_convention: CallingConvention::Default,
        nullability: NullabilityKind::NonNull,
    }
}

/// How an operator is written, and the trait method it calls on a type of
/// the program's own.
pub(super) fn operator_method(op: BinaryOp) -> Option<(&'static str, &'static str)> {
    Some(match op {
        BinaryOp::Add => ("+", "add"),
        BinaryOp::Sub => ("-", "sub"),
        BinaryOp::Mul => ("*", "mul"),
        BinaryOp::Div => ("/", "div"),
        BinaryOp::Rem => ("%", "mod"),
        BinaryOp::MatMul => ("@", "matmul"),
        BinaryOp::BitAnd => ("&", "bitand"),
        BinaryOp::BitOr => ("|", "bitor"),
        BinaryOp::BitXor => ("^", "bitxor"),
        BinaryOp::Eq => ("==", "eq"),
        BinaryOp::Ne => ("!=", "ne"),
        BinaryOp::Lt => ("<", "lt"),
        BinaryOp::Le => ("<=", "le"),
        BinaryOp::Gt => (">", "gt"),
        BinaryOp::Ge => (">=", "ge"),
        _ => return None,
    })
}

/// Whether a value is a literal all the way down, so that writing another
/// type on it changes what is built and nothing else.
fn is_literal(e: &Expr) -> bool {
    match &e.node {
        TypedExpression::Literal(TypedLiteral::Integer(_) | TypedLiteral::Float(_)) => true,
        TypedExpression::Unary(u) => {
            matches!(u.op, UnaryOp::Minus | UnaryOp::Plus) && is_literal(&u.operand)
        }
        _ => false,
    }
}

fn is_negative(e: &Expr) -> bool {
    match &e.node {
        TypedExpression::Literal(TypedLiteral::Integer(value)) => *value < 0,
        TypedExpression::Unary(u) => {
            u.op == UnaryOp::Minus && is_literal(&u.operand) && !is_negative(&u.operand)
        }
        _ => false,
    }
}

/// Whether an integer `ty`, if it is one, has `value` among its own.
fn holds(ty: &Type, value: i128) -> bool {
    use PrimitiveType as P;
    let (bits, signed) = match ty {
        Type::Primitive(P::I8) => (8, true),
        Type::Primitive(P::I16) => (16, true),
        Type::Primitive(P::I32) => (32, true),
        Type::Primitive(P::I64) => (64, true),
        Type::Primitive(P::U8) => (8, false),
        Type::Primitive(P::U16) => (16, false),
        Type::Primitive(P::U32) => (32, false),
        Type::Primitive(P::U64) => (64, false),
        _ => return true,
    };
    if signed {
        let limit = 1i128 << (bits - 1);
        (-limit..limit).contains(&value)
    } else {
        (0..1i128 << bits).contains(&value)
    }
}

/// Give a literal the type of where it goes.
fn fit(e: &mut Expr, ty: &Type) {
    match (&mut e.node, ty) {
        (TypedExpression::Array(items), Type::Array { element_type, .. }) => {
            items.iter_mut().for_each(|item| fit(item, element_type));
            if let Type::Array {
                element_type: own, ..
            } = &mut e.ty
            {
                *own = element_type.clone();
            }
            return;
        }
        (TypedExpression::Tuple(items), Type::Tuple(types)) => {
            items
                .iter_mut()
                .zip(types)
                .for_each(|(item, ty)| fit(item, ty));
            return;
        }
        _ => {}
    }
    let Type::Primitive(p) = ty else {
        return;
    };
    if !p.is_numeric() || !is_literal(e) {
        return;
    }
    match &mut e.node {
        TypedExpression::Literal(TypedLiteral::Integer(value)) if p.is_float() => {
            e.node = TypedExpression::Literal(TypedLiteral::Float(*value as f64));
        }
        TypedExpression::Unary(u) => fit(&mut u.operand, ty),
        _ => {}
    }
    e.ty = ty.clone();
}

/// `ty` with every list in it one that grows.
fn grown(ty: &Type) -> Type {
    match ty {
        Type::Array { element_type, .. } => array(grown(element_type), None),
        Type::Tuple(types) => Type::Tuple(types.iter().map(grown).collect()),
        ty => ty.clone(),
    }
}

/// Make the list literals `e` gives ones that outlive the call they are
/// written in, which a literal of a fixed size does not.
fn grow(e: &mut Expr) {
    match &mut e.node {
        TypedExpression::Array(items) | TypedExpression::Tuple(items) => {
            items.iter_mut().for_each(grow);
        }
        TypedExpression::If(i) => {
            grow(&mut i.then_branch);
            grow(&mut i.else_branch);
        }
        _ => return,
    }
    e.ty = grown(&e.ty);
}

/// Whether `e` is a list literal, or a choice or a tuple of some.
fn gives_literal(e: &Expr) -> bool {
    match &e.node {
        TypedExpression::Array(_) => true,
        TypedExpression::Tuple(items) => items.iter().any(gives_literal),
        TypedExpression::If(i) => gives_literal(&i.then_branch) && gives_literal(&i.else_branch),
        _ => false,
    }
}

/// What prints a value of any type.
const PRINTS: [&str; 5] = ["println", "print", "eprintln", "eprint", "print_dynamic"];

pub(super) fn is_character(ty: &Type) -> bool {
    matches!(ty, Type::Primitive(PrimitiveType::Char))
}

/// Turn the character `e` into the text of it alone.
fn as_text(e: &mut Expr) {
    let text = Type::Primitive(PrimitiveType::String);
    let span = e.span;
    let held = TypedNode::new(TypedExpression::Literal(TypedLiteral::Unit), text, span);
    let mut character = std::mem::replace(e, held);
    character.ty = Type::Primitive(PrimitiveType::Char);
    e.node = TypedExpression::Cast(TypedCast {
        expr: Box::new(character),
        target_type: e.ty.clone(),
    });
}

/// Whether `name` makes text of values of any type.
fn makes_text(name: &str) -> bool {
    matches!(
        name,
        "__fstring__"
            | "__fstring_format__"
            | "__fstring_format_as__"
            | "format_dynamic"
            | "to_string"
    )
}

/// Whether `e` is a call of the range a loop counts through.
fn is_range(e: &Expr) -> bool {
    matches!(&e.node, TypedExpression::Call(call)
        if matches!(&call.callee.node, TypedExpression::Variable(name)
            if name.as_str() == Some("range")))
}

/// The loop that asks `source` for one value after another until there is
/// none, through the method `through` when it has one that says how. `n`
/// makes its own names unlike any other.
fn asking(
    source: Expr,
    through: Option<InternedString>,
    pattern: TypedNode<TypedPattern>,
    body: TypedBlock,
    n: usize,
) -> TypedStatement {
    let span = source.span;
    let unit = || Type::Primitive(PrimitiveType::Unit);
    let call = |receiver: Expr, method: InternedString| {
        let call = TypedMethodCall {
            receiver: Box::new(receiver),
            method,
            type_args: Vec::new(),
            positional_args: Vec::new(),
            named_args: Vec::new(),
        };
        TypedNode::new(TypedExpression::MethodCall(call), Type::Any, span)
    };
    let mut statements = Vec::new();
    let mut bind = |role: &str, value: Expr| {
        let name = InternedString::new_global(&format!("{role}'{n}"));
        let held = TypedLet {
            name,
            ty: Type::Any,
            mutability: Mutability::Mutable,
            initializer: Some(Box::new(value)),
            span,
        };
        statements.push(TypedNode::new(TypedStatement::Let(held), unit(), span));
        TypedNode::new(TypedExpression::Variable(name), Type::Any, span)
    };
    let mut giver = bind("source", source);
    if let Some(through) = through {
        giver = bind("giver", call(giver, through));
    }
    let arm = |pattern: TypedNode<TypedPattern>, body: TypedBlock| TypedMatchArm {
        pattern: Box::new(pattern),
        guard: None,
        body: Box::new(TypedNode::new(TypedExpression::Block(body), unit(), span)),
    };
    let given = TypedPattern::Constructor {
        constructor: Type::Unresolved(InternedString::new_global("Some")),
        pattern: Box::new(pattern),
    };
    let leave = TypedBlock {
        statements: vec![TypedNode::new(TypedStatement::Break(None), unit(), span)],
        span,
    };
    let next = TypedMatch {
        scrutinee: Box::new(call(giver, InternedString::new_global("next"))),
        arms: vec![
            arm(TypedNode::new(given, Type::Any, span), body),
            arm(
                TypedNode::new(TypedPattern::Wildcard, Type::Any, span),
                leave,
            ),
        ],
    };
    let forever = TypedWhile {
        condition: Box::new(TypedNode::new(
            TypedExpression::Literal(TypedLiteral::Bool(true)),
            boolean(),
            span,
        )),
        body: TypedBlock {
            statements: vec![TypedNode::new(TypedStatement::Match(next), unit(), span)],
            span,
        },
        span,
    };
    statements.push(TypedNode::new(TypedStatement::While(forever), unit(), span));
    TypedStatement::Block(TypedBlock { statements, span })
}

impl Instantiate {
    /// The function or global a body means by `name`, which no local has.
    fn meant(&self, b: &Body, name: InternedString) -> InternedString {
        match self.set_apart.get(&name) {
            Some(apart) if !b.own && b.find(name).is_none() => *apart,
            _ => name,
        }
    }

    /// Whether `ty` is or holds a copied type.
    fn holds_copy(&self, ty: &Type) -> bool {
        match ty {
            Type::Named { id, type_args, .. } => {
                self.instances.contains_key(id) || type_args.iter().any(|ty| self.holds_copy(ty))
            }
            Type::Optional(ty) | Type::Fiber(ty) | Type::Reference { ty, .. } => {
                self.holds_copy(ty)
            }
            Type::Array { element_type, .. } => self.holds_copy(element_type),
            Type::Tuple(types) => types.iter().any(|ty| self.holds_copy(ty)),
            Type::Result { ok_type, err_type } => {
                self.holds_copy(ok_type) || self.holds_copy(err_type)
            }
            Type::Function {
                params,
                return_type,
                ..
            } => params.iter().any(|p| self.holds_copy(&p.ty)) || self.holds_copy(return_type),
            _ => false,
        }
    }

    /// `ty` as the type of a value, or unknown when a name in it stands
    /// for no type.
    fn sure(&self, ty: &Type) -> Type {
        let mut ty = stated(ty);
        self.unaliased(&mut ty);
        let named_only = match &ty {
            Type::Named { id, .. } => self
                .registry
                .get_type_by_id(*id)
                .is_none_or(|def| matches!(def.kind, TypeKind::Atomic)),
            Type::Dynamic | Type::Error => true,
            _ => false,
        };
        if named_only { Type::Unknown } else { ty }
    }

    /// Read a body and rewrite it. The body is out of its declaration
    /// while that goes on, since reading it adds declarations.
    pub(super) fn read(&mut self, work: Work) -> CompilerResult<()> {
        match work {
            Work::Function { decl, subst } => self.read_function(decl, subst),
            Work::Method {
                block,
                method,
                subst,
                this,
            } => self.read_method_body(block, method, subst, this),
            Work::TraitMethods { owner, used } => {
                let applied = &self.owners[&owner][used];
                let (block, subst) = (applied.block, applied.subst.clone());
                let span = self.decls[block].span;
                let (count, own) = self
                    .block(block)
                    .map_or((0, false), |b| (b.methods.len(), b.module.is_none()));
                for method in 0..count {
                    let generic = self
                        .block(block)
                        .is_none_or(|b| !b.methods[method].type_params.is_empty());
                    if !generic {
                        self.want_method(owner, used, method, &subst)
                            .map_err(|e| self.refuse(own, span, e))?;
                    }
                }
                Ok(())
            }
            Work::Handler(decl) => {
                let ops = match &self.decls[decl].node {
                    TypedDeclaration::EffectHandler(h) => h.handlers.len(),
                    _ => 0,
                };
                for op in 0..ops {
                    let TypedDeclaration::EffectHandler(h) = &mut self.decls[decl].node else {
                        break;
                    };
                    let op_impl = &mut h.handlers[op];
                    let Some(mut body) = op_impl.body.take() else {
                        continue;
                    };
                    let mut b = Body::new(Subst::new(), stated(&op_impl.return_type), true);
                    b.closed = false;
                    for param in &op_impl.params {
                        b.bind(param.name, Known::of(param.ty.clone()));
                    }
                    for local in b.scopes[0].values_mut() {
                        local.known.ty = self.sure(&local.known.ty);
                    }
                    let done = self.function_body(&mut b, &mut body);
                    if let TypedDeclaration::EffectHandler(h) = &mut self.decls[decl].node {
                        h.handlers[op].body = Some(body);
                    }
                    done?;
                }
                Ok(())
            }
            Work::Global(decl) => {
                let TypedDeclaration::Variable(v) = &mut self.decls[decl].node else {
                    return Ok(());
                };
                let (name, mut ty) = (v.name, v.ty.clone());
                let Some(mut value) = v.initializer.take() else {
                    return Ok(());
                };
                let span = value.span;
                let mut b = Body::new(Subst::new(), Type::Unknown, true);
                let done = self
                    .make_concrete(&mut ty, &b.subst)
                    .map_err(|e| self.refuse(true, span, e))
                    .and_then(|()| {
                        let want = self.sure(&ty);
                        self.expr(&mut b, &mut value, &want)
                    });
                if let Ok(known) = &done
                    && is_unknown(&stated(&ty))
                    && self.holds_copy(&known.ty)
                {
                    ty = known.ty.clone();
                }
                let known = match &done {
                    Ok(known) if is_unknown(&stated(&ty)) => known.ty.clone(),
                    _ => self.sure(&ty),
                };
                self.globals.insert(name, known);
                if let TypedDeclaration::Variable(v) = &mut self.decls[decl].node {
                    v.ty = ty;
                    v.initializer = Some(value);
                }
                done.map(|_| ())
            }
            Work::Initializer(decl) => {
                let TypedDeclaration::Initializer(i) = &mut self.decls[decl].node else {
                    return Ok(());
                };
                let mut body = std::mem::take(&mut i.body);
                let own = i.module.is_none();
                let mut b = Body::new(Subst::new(), Type::Unknown, own);
                let done = self.block_of(&mut b, &mut body);
                if let TypedDeclaration::Initializer(i) = &mut self.decls[decl].node {
                    i.body = body;
                }
                done.map(|_| ())
            }
        }
    }

    fn read_function(&mut self, decl: usize, subst: Subst) -> CompilerResult<()> {
        let span = self.decls[decl].span;
        let TypedDeclaration::Function(f) = &mut self.decls[decl].node else {
            return Ok(());
        };
        let Some(mut body) = f.body.take() else {
            return Ok(());
        };
        let (name, is_fiber) = (f.name, f.is_fiber);
        let unstated = crate::return_infer::is_unstated(&f.return_type);
        let returns = f.return_type.clone();
        let params: Vec<_> = f.params.iter().map(|p| (p.name, p.ty.clone())).collect();
        let copied = !subst.is_empty();
        let mut b = Body::new(subst, returns, f.module.is_none());
        b.returns = self.sure(&b.returns);
        b.fiber = is_fiber;
        for (name, ty) in params {
            let ty = self.sure(&ty);
            b.bind(name, Known::of(ty));
        }
        let mut done = self.function_body(&mut b, &mut body);
        if done.is_ok() && b.own && !is_fiber {
            done = self.ends_in_value(&b.returns, name, &body, span);
        }
        let agreed = b.agreed();
        if let TypedDeclaration::Function(f) = &mut self.decls[decl].node {
            f.body = Some(body);
            if (copied || is_fiber) && unstated && !is_unknown(&agreed) {
                f.return_type = agreed.clone();
            }
        }
        if unstated
            && !is_unknown(&agreed)
            && let Some(known) = self.functions.get_mut(&name)
            && known.decl == decl
            && is_unknown(&known.result)
        {
            known.result = agreed;
        }
        done
    }

    fn read_method_body(
        &mut self,
        block: usize,
        method: usize,
        subst: Subst,
        this: Type,
    ) -> CompilerResult<()> {
        let span = self.decls[block].span;
        let TypedDeclaration::Impl(i) = &mut self.decls[block].node else {
            return Ok(());
        };
        let own = i.module.is_none();
        let m = &mut i.methods[method];
        let name = m.name;
        let mut body = m.body.take();
        let mut returns = m.return_type.clone();
        let mut params: Vec<_> = m
            .params
            .iter()
            .map(|p| (p.name, p.is_self, p.ty.clone()))
            .collect();

        let mut settle = || -> Result<(), String> {
            for (_, is_self, ty) in &mut params {
                if !*is_self {
                    self.make_stated(ty, &subst, own)?;
                }
            }
            self.make_stated(&mut returns, &subst, own)
        };
        let settled = settle();
        let mut done = settled.map_err(|e| self.refuse(own, span, e));
        if done.is_ok()
            && let Some(body) = &mut body
        {
            let want = self.sure(&returns);
            let mut b = Body::new(subst, want, own);
            for (name, is_self, ty) in &params {
                let ty = if *is_self {
                    this.clone()
                } else {
                    self.sure(ty)
                };
                b.bind(*name, Known::of(ty));
            }
            done = self.function_body(&mut b, body);
            if done.is_ok() && own {
                done = self.ends_in_value(&b.returns, name, body, span);
            }
        }
        if let TypedDeclaration::Impl(i) = &mut self.decls[block].node {
            let m = &mut i.methods[method];
            m.body = body;
            m.return_type = returns;
            for (param, (_, is_self, ty)) in m.params.iter_mut().zip(params) {
                if !is_self {
                    param.ty = ty;
                }
            }
        }
        done
    }

    /// Read a whole body. A body of one expression returns its value.
    fn function_body(&mut self, b: &mut Body, body: &mut TypedBlock) -> CompilerResult<()> {
        if let [only] = body.statements.as_mut_slice()
            && let TypedStatement::Expression(e) = &mut only.node
        {
            let want = b.returns.clone();
            let known = self.expr(b, e, &want)?;
            b.returned.push(known);
            return Ok(());
        }
        self.statements(b, &mut body.statements).map(|_| ())
    }

    /// Warn of a statement that only negates a value. Nothing reads it, and
    /// the line above may have been meant to go on with it.
    fn warn_of_unused_negation(&self, statements: &[Stmt]) {
        for statement in statements {
            if let TypedStatement::Expression(e) = &statement.node
                && let TypedExpression::Unary(unary) = &e.node
                && unary.op == UnaryOp::Minus
            {
                let message = "nothing uses the value of this line; an expression that goes \
                               on over two lines has its operator at the end of the first, or \
                               is in parentheses";
                log::warn!("{}", self.refuse(true, statement.span, message.to_string()));
            }
        }
    }

    fn block_of(&mut self, b: &mut Body, block: &mut TypedBlock) -> CompilerResult<Known> {
        b.scopes.push(FxHashMap::default());
        let last = self.statements(b, &mut block.statements);
        b.scopes.pop();
        last
    }

    /// Read statements in order; the value is that of a last expression.
    fn statements(&mut self, b: &mut Body, statements: &mut [Stmt]) -> CompilerResult<Known> {
        if b.own
            && let [before @ .., _] = &*statements
        {
            self.warn_of_unused_negation(before);
        }
        let mut last = Known::unknown();
        for statement in statements {
            last = self.statement(b, statement)?;
        }
        Ok(last)
    }

    fn statement(&mut self, b: &mut Body, s: &mut Stmt) -> CompilerResult<Known> {
        let anything = Type::Unknown;
        let span = s.span;
        match &mut s.node {
            TypedStatement::Continue | TypedStatement::Label(_) | TypedStatement::Goto(_) => {}
            TypedStatement::Expression(e) => return self.expr(b, e, &anything),
            TypedStatement::Let(l) => {
                let was = l.initializer.as_ref().map(|e| e.ty.clone());
                // The binding of a value has its type written over an
                // absent one, which is not a type the program states.
                let says =
                    !is_unknown(&stated(&l.ty)) && was.as_ref().is_none_or(|was| *was != l.ty);
                let mut want = Type::Unknown;
                if says {
                    self.make_stated(&mut l.ty, &b.subst, b.own)
                        .map_err(|e| self.refuse(b.own, span, e))?;
                    want = self.sure(&l.ty);
                }
                let mut known = Known::of(want.clone());
                if let Some(value) = &mut l.initializer {
                    let found = self.expr(b, value, &want)?;
                    if b.own || !b.subst.is_empty() {
                        let place = format!("'{}'", l.name.as_str().unwrap_or("?"));
                        self.goes(&found.ty, &want, &place)
                            .map_err(|e| self.refuse(b.own, value.span, e))?;
                    }
                    if !says {
                        if !is_unknown(&found.ty) && value.ty == found.ty {
                            l.ty = found.ty.clone();
                        } else if was.as_ref() != Some(&value.ty) {
                            l.ty = value.ty.clone();
                        }
                    }
                    if is_unknown(&want) {
                        // A list nothing gives a type is laid out as the
                        // literal says, which no later use can change.
                        known = match (&value.node, &value.ty) {
                            (TypedExpression::Array(_), Type::Array { element_type, .. })
                                if found.weak && matches!(**element_type, Type::Primitive(_)) =>
                            {
                                Known::of(value.ty.clone())
                            }
                            _ => Known::of(found.ty),
                        };
                    }
                }
                self.unaliased(&mut l.ty);
                let name = l.name;
                b.declare(&mut l.name, known);
                if b.own
                    && l.mutability == Mutability::Immutable
                    && let Some(local) = b.scopes.last_mut().and_then(|s| s.get_mut(&name))
                {
                    local.fixed = true;
                }
            }
            TypedStatement::LetPattern(l) => {
                let known = self.expr(b, &mut l.initializer, &anything)?;
                self.pattern(b, &mut l.pattern, &known.ty)?;
            }
            TypedStatement::Yield(value) if b.fiber => {
                let want = b.returns.clone();
                let known = self.expr(b, value, &want)?;
                if b.own {
                    self.goes(&known.ty, &want, "what the fiber yields")
                        .map_err(|e| self.refuse(b.own, value.span, e))?;
                }
                b.returned.push(known);
            }
            TypedStatement::Return(value) => {
                if let Some(value) = value {
                    let want = b.returns.clone();
                    let known = self.expr(b, value, &want)?;
                    if b.own {
                        self.goes(&known.ty, &want, "what the function returns")
                            .map_err(|e| self.refuse(b.own, value.span, e))?;
                    }
                    b.returned.push(known);
                }
            }
            TypedStatement::Yield(e) | TypedStatement::Throw(e) => {
                self.expr(b, e, &anything)?;
            }
            TypedStatement::Break(e) => {
                if let Some(e) = e {
                    self.expr(b, e, &anything)?;
                }
            }
            TypedStatement::If(i) => {
                self.condition(b, &mut i.condition)?;
                self.block_of(b, &mut i.then_block)?;
                if let Some(otherwise) = &mut i.else_block {
                    self.block_of(b, otherwise)?;
                }
            }
            TypedStatement::While(w) => {
                self.condition(b, &mut w.condition)?;
                self.block_of(b, &mut w.body)?;
            }
            TypedStatement::Block(block) => return self.block_of(b, block),
            TypedStatement::For(f) => {
                if let Some(asked) =
                    self.for_each(b, &mut f.pattern, &mut f.iterator, &mut f.body)?
                {
                    s.node = asked;
                    return self.statement(b, s);
                }
            }
            TypedStatement::ForCStyle(f) => {
                b.scopes.push(FxHashMap::default());
                let done =
                    self.for_c_style(b, &mut f.init, &mut f.condition, &mut f.update, &mut f.body);
                b.scopes.pop();
                done?;
            }
            TypedStatement::Loop(l) => match l {
                TypedLoop::ForEach {
                    pattern,
                    iterator,
                    body,
                } => {
                    if let Some(asked) = self.for_each(b, pattern, iterator, body)? {
                        s.node = asked;
                        return self.statement(b, s);
                    }
                }
                TypedLoop::ForCStyle {
                    init,
                    condition,
                    update,
                    body,
                } => {
                    b.scopes.push(FxHashMap::default());
                    let done = self.for_c_style(b, init, condition, update, body);
                    b.scopes.pop();
                    done?;
                }
                TypedLoop::While { condition, body } | TypedLoop::DoWhile { body, condition } => {
                    self.condition(b, condition)?;
                    self.block_of(b, body)?;
                }
                TypedLoop::Infinite { body } => {
                    self.block_of(b, body)?;
                }
            },
            TypedStatement::Match(m) => {
                let subject = self.expr(b, &mut m.scrutinee, &anything)?;
                self.arms(b, &subject.ty, &mut m.arms, &anything)?;
            }
            TypedStatement::Try(t) => {
                self.block_of(b, &mut t.body)?;
                for catch in &mut t.catch_clauses {
                    b.scopes.push(FxHashMap::default());
                    let done = match self.pattern(b, &mut catch.pattern, &anything) {
                        Ok(()) => self.block_of(b, &mut catch.body).map(|_| ()),
                        Err(e) => Err(e),
                    };
                    b.scopes.pop();
                    done?;
                }
                if let Some(finally) = &mut t.finally_block {
                    self.block_of(b, finally)?;
                }
            }
            TypedStatement::Coroutine(c) => {
                self.exprs(b, &mut c.params)?;
                self.expr(b, &mut c.body, &anything)?;
            }
            TypedStatement::Defer(d) => {
                self.expr(b, &mut d.body, &anything)?;
            }
            TypedStatement::Select(select) => {
                for arm in &mut select.arms {
                    b.scopes.push(FxHashMap::default());
                    match &mut arm.operation {
                        TypedSelectOperation::Receive { channel, pattern } => {
                            self.expr(b, channel, &anything)?;
                            if let Some(pattern) = pattern {
                                self.pattern(b, pattern, &anything)?;
                            }
                        }
                        TypedSelectOperation::Send { channel, value } => {
                            self.expr(b, channel, &anything)?;
                            self.expr(b, value, &anything)?;
                        }
                        TypedSelectOperation::Timeout { duration } => {
                            self.expr(b, duration, &anything)?;
                        }
                    }
                    self.block_of(b, &mut arm.body)?;
                    b.scopes.pop();
                }
                if let Some(default) = &mut select.default {
                    self.block_of(b, default)?;
                }
            }
            TypedStatement::With(w) => {
                for handler in &mut w.handlers {
                    self.exprs(b, &mut handler.args)?;
                }
                self.block_of(b, &mut w.body)?;
            }
        }
        Ok(Known::unknown())
    }

    /// Read a loop over the values of something. A list and text are gone
    /// through in place. What is asked for one value after another is given
    /// back unread, as the loop that asks.
    fn for_each(
        &mut self,
        b: &mut Body,
        pattern: &mut TypedNode<TypedPattern>,
        iterator: &mut Expr,
        body: &mut TypedBlock,
    ) -> CompilerResult<Option<TypedStatement>> {
        let element = if let Some(counted) = self.counted(b, iterator)? {
            counted
        } else {
            let written = iterator.clone();
            let ty = self.expr(b, iterator, &Type::Unknown)?.ty;
            let held = match &ty {
                Type::Fiber(_) => None,
                Type::Primitive(PrimitiveType::String) => {
                    Some((ty.clone(), Type::Primitive(PrimitiveType::Char)))
                }
                Type::Array { element_type, .. } => Some((ty.clone(), self.sure(element_type))),
                ty => self
                    .item_of(ty)
                    .map(|element| (array(element.clone(), None), element)),
            };
            match held {
                Some((sequence, element)) => {
                    iterator.ty = sequence;
                    element
                }
                None if is_unknown(&ty) => Type::Unknown,
                None => {
                    let asks = self.asked_by(b, &ty, written.span)?;
                    let body = std::mem::take(body);
                    b.renames += 1;
                    return Ok(Some(asking(
                        written,
                        asks,
                        pattern.clone(),
                        body,
                        b.renames,
                    )));
                }
            }
        };
        b.scopes.push(FxHashMap::default());
        let done = match self.pattern(b, pattern, &element) {
            Ok(()) => self.block_of(b, body).map(|_| ()),
            Err(e) => Err(e),
        };
        b.scopes.pop();
        done.map(|()| None)
    }

    /// The methods that turn a `ty` into what gives one value after another:
    /// none where it does so itself.
    fn asked_by(
        &mut self,
        b: &Body,
        ty: &Type,
        span: Span,
    ) -> CompilerResult<Option<InternedString>> {
        let into_iter = InternedString::new_global("into_iter");
        if matches!(ty, Type::Fiber(_)) {
            return Ok(None);
        }
        let (giver, through) = match self.gives(b, ty, into_iter, span)? {
            Some(giver) if !is_unknown(&giver) => (giver, Some(into_iter)),
            _ => (ty.clone(), None),
        };
        let asked = InternedString::new_global("next");
        let mut next = self.gives(b, &giver, asked, span)?;
        if next.is_none() {
            next = self.given_by_trait(b, &giver, asked, span)?;
        }
        if next.is_none()
            && through.is_none()
            && let Some(giver) = self.given_by_trait(b, ty, into_iter, span)?
            && !is_unknown(&giver)
        {
            let next = match &giver {
                Type::Fiber(_) => true,
                giver => {
                    self.gives(b, giver, asked, span)?.is_some()
                        || self.given_by_trait(b, giver, asked, span)?.is_some()
                }
            };
            if next {
                return Ok(Some(into_iter));
            }
        }
        match next {
            _ if matches!(giver, Type::Fiber(_)) => Ok(through),
            Some(given) if is_unknown(&given) || self.held_by(&given).is_some() => Ok(through),
            Some(given) => {
                let message = format!(
                    "cannot loop over a value of type {}: its 'next' has to give an Option, \
                     but gives {}",
                    self.spell(ty),
                    self.spell(&given)
                );
                Err(self.refuse(b.own, span, message))
            }
            None => {
                let message = format!(
                    "cannot loop over a value of type {}: a loop goes over a range, a list, a \
                     String or a type with a 'next' method",
                    self.spell(ty)
                );
                Err(self.refuse(b.own, span, message))
            }
        }
    }

    /// What `method` gives on a value of type `ty`, unknown where it does not
    /// say. `None` when there is no such method.
    fn gives(
        &mut self,
        b: &Body,
        ty: &Type,
        method: InternedString,
        span: Span,
    ) -> CompilerResult<Option<Type>> {
        if let Type::Named { id, .. } = ty
            && self.owner(*id).map_err(|e| self.refuse(b.own, span, e))?
        {
            return match self.find_method(*id, method) {
                Some(_) => self.method_result(b, ty, method, span).map(Some),
                None => Ok(None),
            };
        }
        let loose = self
            .target_name(ty)
            .and_then(|name| self.loose_method(name, method));
        Ok(loose.map(|(_, given)| self.result_on(&given, ty)))
    }

    /// What `method` gives on a value of type `ty` through a block for more
    /// types than it.
    fn given_by_trait(
        &mut self,
        b: &Body,
        ty: &Type,
        method: InternedString,
        span: Span,
    ) -> CompilerResult<Option<Type>> {
        let found = self
            .extension(ty, method)
            .map_err(|e| self.refuse(b.own, span, e))?;
        let Extended::Found(found) = found else {
            return Ok(None);
        };
        let Some(block) = self.block(found.block) else {
            return Ok(None);
        };
        let mut result = block.methods[found.method].return_type.clone();
        self.make_concrete(&mut result, &found.subst)
            .map_err(|e| self.refuse(b.own, span, e))?;
        Ok(Some(self.sure(&result)))
    }

    fn for_c_style(
        &mut self,
        b: &mut Body,
        init: &mut Option<Box<Stmt>>,
        condition: &mut Option<Box<Expr>>,
        update: &mut Option<Box<Expr>>,
        body: &mut TypedBlock,
    ) -> CompilerResult<()> {
        if let Some(init) = init {
            self.statement(b, init)?;
        }
        condition
            .iter_mut()
            .try_for_each(|c| self.condition(b, c))?;
        self.block_of(b, body)?;
        self.maybe(b, update, &Type::Unknown)
    }

    /// Read what a loop goes over, and give the type of what it yields.
    fn element_of(&mut self, b: &mut Body, iterator: &mut Expr) -> CompilerResult<Type> {
        if let Some(element) = self.counted(b, iterator)? {
            return Ok(element);
        }
        let known = self.expr(b, iterator, &Type::Unknown)?;
        Ok(self.item_of(&known.ty).unwrap_or(Type::Unknown))
    }

    /// Read a range a loop counts through, and give the type of its numbers.
    /// `None` when it is something else, which is not read.
    fn counted(&mut self, b: &mut Body, iterator: &mut Expr) -> CompilerResult<Option<Type>> {
        let called = is_range(iterator);
        let range = match &mut iterator.node {
            TypedExpression::Range(range) => range,
            TypedExpression::Call(call) if called && call.named_args.is_empty() => {
                let mut from = Known::primitive(PrimitiveType::I64);
                let has_start = call.positional_args.len() > 1;
                for (at, arg) in call.positional_args.iter_mut().enumerate() {
                    let known = self.expr(b, arg, &Type::Unknown)?;
                    // The counter is made from the start.
                    if at == 0 && has_start && !known.weak {
                        from = known;
                    }
                }
                return Ok(Some(from.ty));
            }
            _ => return Ok(None),
        };
        let start = match &mut range.start {
            Some(start) => self.expr(b, start, &Type::Unknown)?,
            None => Known::unknown(),
        };
        let end = match &mut range.end {
            Some(end) => self.expr(b, end, &Type::Unknown)?,
            None => Known::unknown(),
        };
        Ok(Some(match (start, end) {
            (known, _) if !known.weak && !is_unknown(&known.ty) => known.ty,
            (_, known) if !known.weak && !is_unknown(&known.ty) => known.ty,
            _ => integer(),
        }))
    }

    /// The type of a slice of a `ty`: a new list, or new text.
    fn part_of(&self, ty: &Type) -> Option<Type> {
        match ty {
            Type::Primitive(PrimitiveType::String) => Some(ty.clone()),
            Type::Fiber(_) => None,
            ty => self.item_of(ty).map(|element| array(element, None)),
        }
    }

    /// Read a bound of a slice, or the step it takes.
    fn bound(&mut self, b: &mut Body, bound: &mut Option<Box<Expr>>) -> CompilerResult<()> {
        let Some(bound) = bound else {
            return Ok(());
        };
        let known = self.expr(b, bound, &Type::Unknown)?;
        self.positions(&known.ty, "a bound of a slice")
            .map_err(|why| self.refuse(b.own, bound.span, why))
    }

    /// The type of an element of a list, an array or a fiber.
    pub(super) fn item_of(&self, ty: &Type) -> Option<Type> {
        match ty {
            Type::Array { element_type, .. } => Some(self.sure(element_type)),
            Type::Fiber(ty) => Some(self.sure(ty)),
            Type::Named { id, type_args, .. } => {
                let def = self.registry.get_type_by_id(*id)?;
                match type_args.as_slice() {
                    [element] if matches!(def.name.as_str(), Some("List" | "Array")) => {
                        Some(self.sure(element))
                    }
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// Bind the names a pattern gives to parts of a value of type `ty`.
    fn pattern(
        &mut self,
        b: &mut Body,
        p: &mut TypedNode<TypedPattern>,
        ty: &Type,
    ) -> CompilerResult<()> {
        let anything = Type::Unknown;
        match &mut p.node {
            TypedPattern::Wildcard
            | TypedPattern::Literal(_)
            | TypedPattern::Range { .. }
            | TypedPattern::Constant(_)
            | TypedPattern::Regex { .. } => {}
            // A variant without a payload is spelled as a name.
            TypedPattern::Identifier { name, .. } if self.payload_of(ty, *name).is_some() => {}
            TypedPattern::Identifier { name, .. } => b.declare(name, Known::of(ty.clone())),
            TypedPattern::Rest { name, .. } => {
                if let Some(name) = name {
                    b.declare(name, Known::unknown());
                }
            }
            TypedPattern::At { name, pattern, .. } => {
                b.declare(name, Known::of(ty.clone()));
                self.pattern(b, pattern, ty)?;
            }
            TypedPattern::Tuple(parts) => {
                let types = match ty {
                    Type::Tuple(types) if types.len() == parts.len() => types.as_slice(),
                    _ => &[],
                };
                for (at, part) in parts.iter_mut().enumerate() {
                    self.pattern(b, part, types.get(at).unwrap_or(&anything))?;
                }
            }
            TypedPattern::Struct { name, fields } => {
                if let Type::Named { id, .. } = ty
                    && self.instances.contains_key(id)
                    && let Some(def) = self.registry.get_type_by_id(*id)
                {
                    *name = def.name;
                }
                let payload = self.payload_of(ty, *name);
                for field in fields {
                    let part = match &payload {
                        Some(parts) => parts
                            .iter()
                            .find(|(name, _)| *name == Some(field.name))
                            .map_or(Type::Unknown, |(_, ty)| ty.clone()),
                        None => self.field_type(ty, field.name),
                    };
                    self.pattern(b, &mut field.pattern, &part)?;
                }
            }
            TypedPattern::Enum {
                variant, fields, ..
            } => {
                let parts = self.payload_of(ty, *variant).unwrap_or_default();
                for (at, field) in fields.iter_mut().enumerate() {
                    self.pattern(b, field, parts.get(at).map_or(&anything, |(_, ty)| ty))?;
                }
            }
            TypedPattern::Path { path, args } => {
                let parts = path
                    .last()
                    .and_then(|variant| self.payload_of(ty, *variant))
                    .unwrap_or_default();
                for (at, arg) in args.iter_mut().flatten().enumerate() {
                    self.pattern(b, arg, parts.get(at).map_or(&anything, |(_, ty)| ty))?;
                }
            }
            TypedPattern::Constructor {
                constructor,
                pattern,
            } => {
                let mut parts: Vec<Type> = self
                    .bare_name(constructor)
                    .and_then(|variant| self.payload_of(ty, variant))
                    .unwrap_or_default()
                    .into_iter()
                    .map(|(_, ty)| ty)
                    .collect();
                // One pattern stands for the whole payload.
                let part = match parts.len() {
                    0 => Type::Unknown,
                    1 => parts.remove(0),
                    _ => Type::Tuple(parts),
                };
                self.pattern(b, pattern, &part)?;
            }
            TypedPattern::Or(parts) => {
                for each in parts {
                    self.pattern(b, each, ty)?;
                }
            }
            TypedPattern::Array(parts) => {
                let part = self.item_of(ty).unwrap_or(Type::Unknown);
                for each in parts {
                    self.pattern(b, each, &part)?;
                }
            }
            TypedPattern::Slice {
                prefix,
                middle,
                suffix,
            } => {
                let part = self.item_of(ty).unwrap_or(Type::Unknown);
                for each in prefix.iter_mut().chain(suffix) {
                    self.pattern(b, each, &part)?;
                }
                if let Some(middle) = middle {
                    self.pattern(b, middle, &anything)?;
                }
            }
            TypedPattern::Reference { pattern, .. }
            | TypedPattern::Box(pattern)
            | TypedPattern::Lazy(pattern)
            | TypedPattern::Async(pattern)
            | TypedPattern::Error { pattern, .. } => self.pattern(b, pattern, &anything)?,
            TypedPattern::Guard { pattern, condition }
            | TypedPattern::When { pattern, condition } => {
                self.pattern(b, pattern, ty)?;
                self.condition(b, condition)?;
            }
            TypedPattern::Typed {
                pattern,
                ty: stated,
            } => {
                self.make_concrete(stated, &b.subst)
                    .map_err(|e| self.refuse(b.own, p.span, e))?;
                let ty = self.sure(stated);
                self.pattern(b, pattern, &ty)?;
            }
            TypedPattern::Macro { args, .. } => {
                for arg in args {
                    self.pattern(b, arg, &anything)?;
                }
            }
            TypedPattern::Map(map) => {
                use zyntax_typed_ast::typed_ast::TypedMapPatternEntry;
                for entry in &mut map.entries {
                    match entry {
                        TypedMapPatternEntry::KeyValue { pattern, .. } => {
                            self.pattern(b, pattern, &anything)?;
                        }
                        TypedMapPatternEntry::Rest { name, .. } => {
                            if let Some(name) = name {
                                b.declare(name, Known::unknown());
                            }
                        }
                    }
                }
            }
            TypedPattern::View {
                view_function,
                pattern,
            } => {
                self.expr(b, view_function, &anything)?;
                self.pattern(b, pattern, &anything)?;
            }
        }
        Ok(())
    }

    fn arms(
        &mut self,
        b: &mut Body,
        subject: &Type,
        arms: &mut [TypedMatchArm],
        want: &Type,
    ) -> CompilerResult<Known> {
        let mut values = Vec::with_capacity(arms.len());
        for arm in arms {
            b.scopes.push(FxHashMap::default());
            self.pattern(b, &mut arm.pattern, subject)?;
            arm.guard
                .iter_mut()
                .try_for_each(|c| self.condition(b, c))?;
            values.push(self.expr(b, &mut arm.body, want)?);
            b.scopes.pop();
        }
        Ok(agreed(&values))
    }

    /// Read what something is decided by.
    fn condition(&mut self, b: &mut Body, e: &mut Expr) -> CompilerResult<()> {
        let known = self.expr(b, e, &boolean())?;
        if b.own {
            self.decides(&known.ty)
                .map_err(|message| self.refuse(b.own, e.span, message))?;
        }
        Ok(())
    }

    fn maybe(
        &mut self,
        b: &mut Body,
        e: &mut Option<Box<Expr>>,
        want: &Type,
    ) -> CompilerResult<()> {
        match e {
            Some(e) => self.expr(b, e, want).map(|_| ()),
            None => Ok(()),
        }
    }

    fn exprs(&mut self, b: &mut Body, exprs: &mut [Expr]) -> CompilerResult<()> {
        for e in exprs {
            self.expr(b, e, &Type::Unknown)?;
        }
        Ok(())
    }

    fn named_exprs(&mut self, b: &mut Body, args: &mut [TypedNamedArg]) -> CompilerResult<()> {
        for arg in args {
            self.expr(b, &mut arg.value, &Type::Unknown)?;
        }
        Ok(())
    }

    /// Read a value going where a `want` is, as far as that is known.
    fn expr(&mut self, b: &mut Body, e: &mut Expr, want: &Type) -> CompilerResult<Known> {
        let anything = Type::Unknown;
        let span = e.span;
        let known = match &mut e.node {
            TypedExpression::Literal(literal) => match literal {
                // One too wide for what is wanted is of its own type.
                TypedLiteral::Integer(value) if !holds(want, *value) => Known::of(e.ty.clone()),
                TypedLiteral::Integer(_) | TypedLiteral::Float(_) => {
                    let float = matches!(literal, TypedLiteral::Float(_));
                    let ty = match (want, &e.ty) {
                        (Type::Primitive(p), _) if p.is_float() || (!float && p.is_numeric()) => {
                            want.clone()
                        }
                        // The width of a plain integer literal is the
                        // parser's stand-in.
                        (_, Type::Primitive(PrimitiveType::I32)) if !float => integer(),
                        (_, Type::Primitive(p)) if p.is_numeric() => e.ty.clone(),
                        _ if float => Type::Primitive(PrimitiveType::F64),
                        _ => integer(),
                    };
                    Known::with_weakness(ty, true)
                }
                TypedLiteral::Bool(_) => Known::of(boolean()),
                TypedLiteral::String(_) => Known::primitive(PrimitiveType::String),
                TypedLiteral::Char(_) => Known::primitive(PrimitiveType::Char),
                TypedLiteral::Unit => Known::primitive(PrimitiveType::Unit),
                TypedLiteral::Null | TypedLiteral::Undefined => Known::of(want.clone()),
            },
            TypedExpression::Variable(name) => {
                *name = self.meant(b, *name);
                let name = *name;
                if let Some(local) = b.find(name) {
                    let known = local.known.clone();
                    if let Some(renamed) = local.renamed {
                        e.node = TypedExpression::Variable(renamed);
                    }
                    known
                } else if let Some(Arg::Const { value, ty }) = lookup(&b.subst, name) {
                    let ty = match want {
                        Type::Primitive(p) if p.is_integral() => want,
                        _ => ty,
                    };
                    let (literal, ty) = match value {
                        ConstValue::Int(v) => (TypedLiteral::Integer(i128::from(*v)), ty.clone()),
                        ConstValue::UInt(v) => (TypedLiteral::Integer(i128::from(*v)), ty.clone()),
                        ConstValue::Bool(v) => (TypedLiteral::Bool(*v), boolean()),
                        ConstValue::Char(v) => (TypedLiteral::Char(*v), ty.clone()),
                        ConstValue::String(v) => (TypedLiteral::String(*v), ty.clone()),
                        _ => {
                            let message = "a constant of this kind cannot be used as a value";
                            return Err(self.refuse(b.own, span, message.to_string()));
                        }
                    };
                    e.node = TypedExpression::Literal(literal);
                    e.ty = ty.clone();
                    Known::of(ty)
                } else if let Some(ty) = self.globals.get(&name) {
                    Known::of(self.sure(ty))
                } else {
                    self.function_value(b, e, name, want)?
                }
            }
            TypedExpression::Binary(binary) => {
                let known = self.binary(b, binary, want, span)?;
                // What an operator of the program's own makes is not
                // readable from its operands, and a comparison or text is
                // typed after one of them.
                let apart =
                    known.ty == boolean() || known.ty == Type::Primitive(PrimitiveType::String);
                if apart || matches!(known.ty, Type::Named { .. }) && is_unknown(&stated(&e.ty)) {
                    e.ty = known.ty.clone();
                }
                known
            }
            TypedExpression::Unary(u) => {
                let known = self.expr(b, &mut u.operand, want)?;
                if is_character(&known.ty) && u.op != UnaryOp::Not {
                    let why = "a character has no sign and no bits; convert it to a number first";
                    return Err(self.refuse(b.own, span, why.to_string()));
                }
                match u.op {
                    UnaryOp::Not => Known::of(boolean()),
                    UnaryOp::Minus | UnaryOp::Plus => known,
                    UnaryOp::BitNot => Known::of(known.ty),
                }
            }
            TypedExpression::Call(call) => {
                let (known, ty) = self.call(b, call, want, span)?;
                if let Some(ty) = ty {
                    e.ty = ty;
                }
                known
            }
            TypedExpression::MethodCall(m) => {
                if let Some(name) = self.static_receiver(b, &m.receiver) {
                    return self.static_method_call(b, e, name, want);
                }
                let called = self.method_call(b, m, want, span)?;
                if let Some(ty) = called.ty {
                    e.ty = ty;
                }
                if let Some(function) = called.function {
                    e.node = TypedExpression::Call(as_call(m, function));
                }
                called.known
            }
            TypedExpression::Field(f) => {
                let object = self.expr(b, &mut f.object, &anything)?;
                let ty = self.field_type(&object.ty, f.field);
                if is_unknown(&ty) {
                    Known::of(self.sure(&e.ty))
                } else {
                    if self.holds_copy(&object.ty) {
                        e.ty = ty.clone();
                    }
                    Known::of(ty)
                }
            }
            TypedExpression::Index(i) => {
                let object = self.expr(b, &mut i.object, &anything)?;
                if let Type::Primitive(p) = &object.ty
                    && *p != PrimitiveType::String
                {
                    let message =
                        format!("a value of type {} has no elements", self.spell(&object.ty));
                    return Err(self.refuse(b.own, i.object.span, message));
                }
                if let TypedExpression::Range(range) = &mut i.index.node
                    && let Some(part) = self.part_of(&object.ty)
                {
                    self.bound(b, &mut range.start)?;
                    self.bound(b, &mut range.end)?;
                    if part == Type::Primitive(PrimitiveType::String) {
                        i.object.ty = part.clone();
                    }
                    e.ty = part.clone();
                    return Ok(Known::of(part));
                }
                let index = self.expr(b, &mut i.index, &anything)?;
                match &object.ty {
                    Type::Primitive(PrimitiveType::String) => {
                        self.positions(&index.ty, "a position in a string")
                            .map_err(|why| self.refuse(b.own, i.index.span, why))?;
                        i.object.ty = Type::Primitive(PrimitiveType::String);
                        e.ty = Type::Primitive(PrimitiveType::Char);
                        Known::of(e.ty.clone())
                    }
                    Type::Fiber(_) => Known::unknown(),
                    Type::Tuple(parts) => {
                        let at = match i.index.node {
                            TypedExpression::Literal(TypedLiteral::Integer(at)) if at >= 0 => at,
                            _ => return Ok(Known::unknown()),
                        };
                        let part = usize::try_from(at).ok().and_then(|at| parts.get(at));
                        let Some(part) = part else {
                            let message =
                                format!("a tuple of {} values has none at {at}", parts.len());
                            return Err(self.refuse(b.own, i.index.span, message));
                        };
                        if !is_unknown(part) {
                            e.ty = part.clone();
                        }
                        Known::of(part.clone())
                    }
                    ty => {
                        let item = self.item_of(ty);
                        if item.is_some() {
                            self.positions(&index.ty, "a position in a list")
                                .map_err(|why| self.refuse(b.own, i.index.span, why))?;
                        }
                        Known::of(item.unwrap_or(Type::Unknown))
                    }
                }
            }
            TypedExpression::Array(items) => {
                let mut element = self.item_of(want).unwrap_or(Type::Unknown);
                let mut values = Vec::with_capacity(items.len());
                for item in items.iter_mut() {
                    let known = self.expr(b, item, &element)?;
                    if is_unknown(&element) && !known.weak {
                        element = known.ty.clone();
                    }
                    values.push(known);
                }
                // Lists of more than one length are of one type only as ones
                // that grow.
                let sizes = |v: &Known| match &v.ty {
                    Type::Array { size, .. } => Some(size.clone()),
                    _ => None,
                };
                let first = values.first().and_then(sizes);
                if first.is_some() && values.iter().any(|v| sizes(v) != first) {
                    items.iter_mut().for_each(grow);
                    for value in &mut values {
                        value.ty = grown(&value.ty);
                    }
                }
                let known = agreed(&values);
                let stated = !is_unknown(&self.item_of(want).unwrap_or(Type::Unknown));
                if b.own
                    && let Some(first) = values.iter().find(|v| !is_unknown(&v.ty))
                {
                    for (item, value) in items.iter().zip(&values) {
                        self.goes(&value.ty, &first.ty, "the first element here")
                            .map_err(|e| self.refuse(b.own, item.span, e))?;
                        if !stated && is_unknown(&known.ty) && self.unlike(&value.ty, &first.ty) {
                            let message = format!(
                                "a list holds values of one type, and this element is of type {} \
                                 after one of type {}",
                                self.spell(&value.ty),
                                self.spell(&first.ty)
                            );
                            return Err(self.refuse(b.own, item.span, message));
                        }
                    }
                }
                // The parser types it after its first element.
                let mixed = !stated
                    && !is_unknown(&known.ty)
                    && values
                        .iter()
                        .any(|v| v.ty != known.ty || v.weak != known.weak);
                let size = i64::try_from(items.len()).unwrap_or(i64::MAX);
                let ty = array(known.ty.clone(), Some(ConstValue::Int(size)));
                if mixed {
                    for (item, value) in items.iter_mut().zip(&values) {
                        if value.weak {
                            fit(item, &known.ty);
                        }
                    }
                    e.ty = ty.clone();
                }
                Known::with_weakness(ty, known.weak)
            }
            TypedExpression::Tuple(items) => {
                let wants = match want {
                    Type::Tuple(types) if types.len() == items.len() => types.as_slice(),
                    _ => &[],
                };
                let mut types = Vec::with_capacity(items.len());
                let mut weak = !items.is_empty();
                for (at, item) in items.iter_mut().enumerate() {
                    let known = self.expr(b, item, wants.get(at).unwrap_or(&anything))?;
                    weak &= known.weak;
                    types.push(known.ty);
                }
                Known::with_weakness(Type::Tuple(types), weak)
            }
            TypedExpression::Struct(literal) => {
                let (name, fields) = (literal.name, &mut literal.fields);
                let made = self.struct_literal(b, name, fields, want, span)?;
                match made {
                    Made::Copy(id) => {
                        if let Some(def) = self.registry.get_type_by_id(id) {
                            literal.name = def.name;
                        }
                        e.ty = named(id);
                        Known::of(named(id))
                    }
                    Made::Plain(ty) => {
                        if matches!(e.ty, Type::Unresolved(_)) && !is_unknown(&ty) {
                            e.ty = ty.clone();
                        }
                        Known::of(ty)
                    }
                }
            }
            TypedExpression::Lambda(lambda) => self.lambda(b, lambda, want, span)?,
            TypedExpression::Match(m) => {
                let subject = self.expr(b, &mut m.scrutinee, &anything)?;
                let known = self.arms(b, &subject.ty, &mut m.arms, want)?;
                Known::of(known.ty)
            }
            TypedExpression::If(i) => {
                self.condition(b, &mut i.condition)?;
                let then = self.expr(b, &mut i.then_branch, want)?;
                let otherwise = self.expr(b, &mut i.else_branch, want)?;
                let branches = [then, otherwise];
                let known = agreed(&branches);
                if let [Type::Primitive(l), Type::Primitive(r)] = [&branches[0].ty, &branches[1].ty]
                    && is_unknown(&known.ty)
                    && ![l, r].contains(&&PrimitiveType::Unit)
                {
                    let message = format!(
                        "one branch gives {} and the other {}",
                        self.spell(&branches[0].ty),
                        self.spell(&branches[1].ty)
                    );
                    return Err(self.refuse(b.own, span, message));
                }
                // The parser types it after its first branch. Left open, it
                // is where the two meet when they are built.
                if !branches.iter().any(|k| is_unknown(&k.ty)) {
                    e.ty = if known.weak {
                        Type::Unknown
                    } else {
                        known.ty.clone()
                    };
                }
                Known::of(known.ty)
            }
            TypedExpression::Cast(c) => {
                let from = self.expr(b, &mut c.expr, &anything)?;
                let same = e.ty == c.target_type;
                self.make_concrete(&mut c.target_type, &b.subst)
                    .map_err(|e| self.refuse(b.own, span, e))?;
                self.turns_into(&from, &c.target_type)
                    .map_err(|why| self.refuse(b.own, span, why))?;
                if is_character(&from.ty) {
                    c.expr.ty = from.ty;
                }
                if same {
                    e.ty = c.target_type.clone();
                }
                Known::of(self.sure(&c.target_type))
            }
            TypedExpression::Await(inner) => {
                let known = self.expr(b, inner, want)?;
                Known::of(known.ty)
            }
            TypedExpression::Try(inner) => {
                let whole = self.expr(b, inner, &anything)?.ty;
                self.kept_by(&whole).map_or_else(Known::unknown, Known::of)
            }
            TypedExpression::Reference(r) => {
                let known = self.expr(b, &mut r.expr, &anything)?;
                if is_unknown(&known.ty) {
                    Known::unknown()
                } else {
                    Known::of(Type::Reference {
                        ty: Box::new(known.ty),
                        mutability: r.mutability,
                        lifetime: None,
                        nullability: NullabilityKind::NonNull,
                    })
                }
            }
            TypedExpression::Dereference(inner) => match self.expr(b, inner, &anything)?.ty {
                Type::Reference { ty, .. } => Known::of(*ty),
                _ => Known::unknown(),
            },
            TypedExpression::Range(range) => {
                self.maybe(b, &mut range.start, &anything)?;
                self.maybe(b, &mut range.end, &anything)?;
                Known::unknown()
            }
            TypedExpression::Block(block) => {
                let known = self.block_of(b, block)?;
                Known::of(known.ty)
            }
            TypedExpression::ListComprehension(l) => {
                let element = self.element_of(b, &mut l.iterator)?;
                b.scopes.push(FxHashMap::default());
                b.declare(&mut l.variable, Known::of(element));
                l.condition
                    .iter_mut()
                    .try_for_each(|c| self.condition(b, c))?;
                let known = self.expr(b, &mut l.output_expr, &anything)?;
                b.scopes.pop();
                Known::of(array(known.ty, None))
            }
            TypedExpression::Slice(s) => {
                let object = self.expr(b, &mut s.object, &anything)?;
                let Some(part) = self.part_of(&object.ty) else {
                    self.maybe(b, &mut s.start, &anything)?;
                    self.maybe(b, &mut s.end, &anything)?;
                    self.maybe(b, &mut s.step, &anything)?;
                    return Ok(Known::of(object.ty));
                };
                self.bound(b, &mut s.start)?;
                self.bound(b, &mut s.end)?;
                self.bound(b, &mut s.step)?;
                if part == Type::Primitive(PrimitiveType::String) {
                    s.object.ty = part.clone();
                }
                e.ty = part.clone();
                return Ok(Known::of(part));
            }
            TypedExpression::Path(path) => match path.segments.as_slice() {
                [owner, variant] => self
                    .registry
                    .get_type_by_name(*owner)
                    .and_then(|def| self.variant_of(def.id, *variant, want))
                    .map_or_else(|| Known::of(self.sure(&e.ty)), |(ty, _)| Known::of(ty)),
                _ => Known::of(self.sure(&e.ty)),
            },
            TypedExpression::ImportModifier(_) => Known::of(self.sure(&e.ty)),
            TypedExpression::Compute(c) => {
                self.exprs(b, &mut c.args)?;
                let closed = std::mem::replace(&mut b.closed, false);
                for modifier in &mut c.modifiers {
                    self.exprs(b, &mut modifier.positional_args)?;
                    self.named_exprs(b, &mut modifier.named_args)?;
                }
                for attr in &mut c.kernel_attrs {
                    self.exprs(b, &mut attr.positional_args)?;
                    self.named_exprs(b, &mut attr.named_args)?;
                }
                self.block_of(b, &mut c.body)?;
                b.closed = closed;
                Known::of(self.sure(&e.ty))
            }
        };
        if !known.weak && self.holds_copy(&known.ty) && !matches!(known.ty, Type::Fiber(_)) {
            e.ty = known.ty.clone();
        } else {
            self.unaliased(&mut e.ty);
        }
        Ok(Known {
            spells: crate::ssa::widths::literal_int(e),
            ..known
        })
    }

    fn binary(
        &mut self,
        b: &mut Body,
        binary: &mut zyntax_typed_ast::typed_ast::TypedBinary,
        want: &Type,
        span: Span,
    ) -> CompilerResult<Known> {
        let op = binary.op;
        let compares = matches!(
            op,
            BinaryOp::Eq | BinaryOp::Ne | BinaryOp::Lt | BinaryOp::Le | BinaryOp::Gt | BinaryOp::Ge
        );
        let hint = match op {
            BinaryOp::And | BinaryOp::Or => boolean(),
            BinaryOp::Assign | BinaryOp::Orelse | BinaryOp::Catch => Type::Unknown,
            _ if compares => Type::Unknown,
            _ => want.clone(),
        };
        let target = match &binary.left.node {
            TypedExpression::Variable(name) => Some(*name),
            _ => None,
        };
        let mut left = self.expr(b, &mut binary.left, &hint)?;
        let hint = match op {
            BinaryOp::Orelse | BinaryOp::Catch => self.kept_by(&left.ty).unwrap_or(Type::Unknown),
            _ if left.weak => hint,
            _ => left.ty.clone(),
        };
        let mut right = self.expr(b, &mut binary.right, &hint)?;
        if op == BinaryOp::Assign {
            if let TypedExpression::Index(i) = &binary.left.node
                && i.object.ty == Type::Primitive(PrimitiveType::String)
            {
                let why = crate::ssa::UNCHANGING.to_string();
                return Err(self.refuse(b.own, span, why));
            }
            if b.own {
                if let Some(name) = target
                    && b.find(name).is_some_and(|local| local.fixed)
                {
                    let name = name.as_str().unwrap_or("?");
                    let message = format!("'{name}' is assigned to, but not declared as mutable");
                    return Err(self.refuse(b.own, span, message));
                }
                self.goes(&right.ty, &left.ty, "what is assigned to")
                    .map_err(|e| self.refuse(b.own, span, e))?;
            }
            return Ok(Known::primitive(PrimitiveType::Unit));
        }
        if matches!(op, BinaryOp::And | BinaryOp::Or) {
            if b.own {
                for (side, known) in [(&binary.left, &left), (&binary.right, &right)] {
                    self.decides(&known.ty)
                        .map_err(|message| self.refuse(b.own, side.span, message))?;
                }
            }
            return Ok(Known::of(boolean()));
        }
        if op == BinaryOp::Add {
            let string = Type::Primitive(PrimitiveType::String);
            if left.ty == string && is_character(&right.ty) {
                as_text(&mut binary.right);
                right = Known::of(string);
            } else if right.ty == string && is_character(&left.ty) {
                as_text(&mut binary.left);
                left = Known::of(string);
            }
        }
        if b.own {
            let negative = [&binary.left, &binary.right].map(|e| is_negative(e));
            self.operands_apply(op, (&left.ty, &right.ty), negative)
                .map_err(|message| self.refuse(b.own, span, message))?;
        }
        if compares {
            let mut result = boolean();
            if let Some((symbol, method)) = operator_method(op)
                && matches!(left.ty, Type::Named { .. })
            {
                let method = InternedString::new_global(method);
                let given = self.method_result(b, &left.ty, method, span)?;
                if !is_unknown(&given) {
                    result = given;
                }
                if b.own {
                    self.operator_applies(symbol, method, &left.ty)
                        .map_err(|e| self.refuse(b.own, span, e))?;
                }
            }
            return Ok(Known::of(result));
        }
        if matches!(op, BinaryOp::Orelse | BinaryOp::Catch) {
            // A default that may itself be absent leaves the result so.
            return Ok(match self.kept_by(&left.ty) {
                Some(_) if self.kept_by(&right.ty).is_some() => Known::of(left.ty),
                Some(kept) => Known::of(kept),
                None => Known::unknown(),
            });
        }
        Ok(Known::of(match (&left.ty, &right.ty) {
            (Type::Primitive(_), Type::Primitive(_)) => return Ok(arithmetic(op, &left, &right)),
            (Type::Vector(..), _) => left.ty.clone(),
            (Type::Named { .. }, _) => match operator_method(op) {
                Some((symbol, method)) => {
                    let method = InternedString::new_global(method);
                    let result = self.method_result(b, &left.ty, method, span)?;
                    if b.own {
                        self.operator_applies(symbol, method, &left.ty)
                            .map_err(|e| self.refuse(b.own, span, e))?;
                    }
                    result
                }
                None => Type::Unknown,
            },
            _ => Type::Unknown,
        }))
    }

    /// The type of a value that may be absent, the way the program spells
    /// it.
    fn optional(&self, ty: Type) -> Type {
        let name = InternedString::new_global("Option");
        match self.registry.get_type_by_name(name) {
            Some(def) => Type::Named {
                id: def.id,
                type_args: vec![ty],
                const_args: Vec::new(),
                variance: Vec::new(),
                nullability: NullabilityKind::NonNull,
            },
            None => Type::Optional(Box::new(ty)),
        }
    }

    /// What an optional holds, however it is spelled.
    fn held_by(&self, ty: &Type) -> Option<Type> {
        match ty {
            Type::Optional(ty) | Type::Nullable(ty) => Some(self.sure(ty)),
            Type::Named { id, type_args, .. } => {
                let def = self.registry.get_type_by_id(*id)?;
                match type_args.as_slice() {
                    [ty] if def.name.as_str() == Some("Option") => Some(self.sure(ty)),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// What an optional or a result holds when nothing went wrong.
    fn kept_by(&self, ty: &Type) -> Option<Type> {
        self.held_by(ty)
            .or_else(|| self.outcomes_of(ty).map(|(ok, _)| ok))
    }

    /// The two types of a result, however it is spelled.
    fn outcomes_of(&self, ty: &Type) -> Option<(Type, Type)> {
        match ty {
            Type::Result { ok_type, err_type } => Some((self.sure(ok_type), self.sure(err_type))),
            Type::Named { id, type_args, .. } => {
                let def = self.registry.get_type_by_id(*id)?;
                match type_args.as_slice() {
                    [ok, err] if def.name.as_str() == Some("Result") => {
                        Some((self.sure(ok), self.sure(err)))
                    }
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// The payload of a variant of `ty`, each part with its name. `None`
    /// when `ty` is not known to have that variant.
    fn payload_of(&self, ty: &Type, variant: InternedString) -> Option<Payload> {
        let one = |ty: Type| vec![(None, ty)];
        if let Type::Named { id, type_args, .. } = ty
            && let Some(def) = self.registry.get_type_by_id(self.declared(*id))
            && let TypeKind::Enum { variants } = &def.kind
        {
            let found = variants.iter().find(|v| v.name == variant)?;
            let with = |ty: &Type| {
                self.sure(&TypeRegistry::substitute_type_params(
                    ty,
                    &def.type_params,
                    type_args,
                ))
            };
            return Some(match &found.fields {
                VariantFields::Unit => Vec::new(),
                VariantFields::Tuple(types) => types.iter().map(|ty| (None, with(ty))).collect(),
                VariantFields::Named(fields) => {
                    fields.iter().map(|f| (Some(f.name), with(&f.ty))).collect()
                }
            });
        }
        let name = variant.as_str()?;
        if let Some((ok, err)) = self.outcomes_of(ty) {
            return match name {
                "Ok" => Some(one(ok)),
                "Err" => Some(one(err)),
                _ => None,
            };
        }
        let held = self.held_by(ty)?;
        match name {
            "Some" => Some(one(held)),
            "None" => Some(Vec::new()),
            _ => None,
        }
    }

    /// The type of a value built as a variant of the enum `id` where a
    /// `want` goes, and the variant's payload. `None` when `id` is no enum
    /// with that variant.
    fn variant_of(
        &self,
        id: TypeId,
        variant: InternedString,
        want: &Type,
    ) -> Option<(Type, Payload)> {
        let def = self.registry.get_type_by_id(id)?;
        if !matches!(def.kind, TypeKind::Enum { .. }) {
            return None;
        }
        let wanted = matches!(want, Type::Named { id: wanted, .. }
            if self.declared(*wanted) == self.declared(id));
        let ty = if wanted { want.clone() } else { named(id) };
        let payload = self.payload_of(&ty, variant)?;
        let settled = wanted || def.type_params.is_empty();
        Some((if settled { ty } else { Type::Unknown }, payload))
    }

    /// The type of a field of a value of type `ty`.
    fn field_type(&self, ty: &Type, field: InternedString) -> Type {
        match ty {
            Type::Named { id, .. } => self
                .registry
                .get_type_by_id(*id)
                .filter(|def| def.type_params.is_empty())
                .and_then(|def| def.fields.iter().find(|f| f.name == field))
                .map_or(Type::Unknown, |f| self.sure(&f.ty)),
            Type::Tuple(types) => field
                .as_str()
                .and_then(|at| at.parse::<usize>().ok())
                .and_then(|at| types.get(at).cloned())
                .unwrap_or(Type::Unknown),
            _ => Type::Unknown,
        }
    }

    /// A name that is no variable: a function used as a value.
    fn function_value(
        &mut self,
        b: &mut Body,
        e: &mut Expr,
        name: InternedString,
        want: &Type,
    ) -> CompilerResult<Known> {
        let Some(known) = self.functions.get(&name) else {
            if b.own && b.closed && !self.is_declared(name) {
                let message = format!("'{}' is not defined", name.as_str().unwrap_or("?"));
                return Err(self.refuse(b.own, e.span, message));
            }
            return Ok(Known::unknown());
        };
        if known.type_params.is_empty() {
            self.reach(name)?;
            let known = &self.functions[&name];
            let params = known.params.iter().map(|(_, ty)| self.sure(ty)).collect();
            return Ok(Known::of(function(params, self.sure(&known.result))));
        }
        // Any name may be read here, one of a module's functions by chance
        // among them, so only a function that is asked for is one.
        if !matches!(want, Type::Function { .. }) {
            if known.untyped {
                self.build_as_written(name)?;
            }
            return Ok(Known::unknown());
        }
        let known = known.clone();
        let own = b.own;
        let span = e.span;
        let types = known.params.iter().map(|(_, ty)| ty.clone()).collect();
        let pattern = function(types, known.result);
        let mut infer = Infer::new(known.type_params);
        let what = name.as_str().unwrap_or("?");
        let subst = self
            .unify(&pattern, want, false, &mut infer)
            .and_then(|()| infer.finish(what))
            .map_err(|e| self.refuse(own, span, e))?;
        let made = self
            .copy_function(name, &subst)
            .map_err(|e| self.refuse(own, span, e))?;
        e.node = TypedExpression::Variable(made);
        let mut ty = pattern;
        self.make_concrete(&mut ty, &subst)
            .map_err(|e| self.refuse(own, span, e))?;
        Ok(Known::of(ty))
    }

    /// Read a lambda whose parameters take the types `want` gives them.
    fn lambda(
        &mut self,
        b: &mut Body,
        lambda: &mut TypedLambda,
        want: &Type,
        span: Span,
    ) -> CompilerResult<Known> {
        let (wants, result): (&[ParamInfo], Type) = match want {
            Type::Function {
                params,
                return_type,
                ..
            } => (params.as_slice(), (**return_type).clone()),
            _ => (&[], Type::Unknown),
        };
        b.scopes.push(FxHashMap::default());
        let mut types = Vec::with_capacity(lambda.params.len());
        for (at, param) in lambda.params.iter_mut().enumerate() {
            let given = wants
                .get(at)
                .map(|p| p.ty.clone())
                .filter(|ty| !is_unknown(ty));
            let says = param.ty.as_ref().is_some_and(|ty| !is_unknown(&stated(ty)));
            let ty = match (&mut param.ty, given) {
                (Some(ty), _) if says => {
                    self.make_stated(ty, &b.subst, b.own)
                        .map_err(|e| self.refuse(b.own, span, e))?;
                    self.sure(ty)
                }
                (own, Some(given)) => {
                    *own = Some(given.clone());
                    given
                }
                // What a parameter nothing gives a type is built as.
                _ => integer(),
            };
            b.bind(param.name, Known::of(ty.clone()));
            types.push(ty);
        }
        let returns = std::mem::replace(&mut b.returns, result.clone());
        let returned = std::mem::take(&mut b.returned);
        let done = match &mut lambda.body {
            TypedLambdaBody::Expression(e) => self.expr(b, e, &result).map(|mut known| {
                if gives_literal(e) {
                    grow(e);
                    known.ty = grown(&known.ty);
                }
                known
            }),
            TypedLambdaBody::Block(block) => self.function_body(b, block).map(|()| {
                // No return at all, which a last expression may stand for.
                agreed(&b.returned)
            }),
        };
        b.returns = returns;
        b.returned = returned;
        b.scopes.pop();
        let known = done?;
        Ok(Known::of(function(types, known.ty)))
    }

    /// Whether an argument needs the others read first to know its types.
    fn waits(&self, b: &Body, e: &Expr) -> bool {
        match &e.node {
            TypedExpression::Lambda(_) => true,
            TypedExpression::Variable(name) => {
                b.local(*name).is_none()
                    && !self.globals.contains_key(name)
                    && self
                        .functions
                        .get(&self.meant(b, *name))
                        .is_some_and(|f| !f.type_params.is_empty())
            }
            _ => false,
        }
    }

    /// Whether `name` is what the language shows a value with, whatever its
    /// type. A function the program declares under the name is its own.
    fn shows(&self, name: InternedString) -> bool {
        name.as_str()
            .is_some_and(|name| makes_text(name) || PRINTS.contains(&name))
            && self.functions.get(&name).is_none_or(|known| {
                matches!(&self.decls[known.decl].node,
                    TypedDeclaration::Function(f) if f.body.is_none() || f.is_external)
            })
    }

    /// Read a value that is shown as text. A struct is shown as what its
    /// `to_string` returns, where the program gives it one.
    fn shown(&mut self, b: &mut Body, e: &mut Expr) -> CompilerResult<()> {
        let known = self.expr(b, e, &Type::Unknown)?;
        if is_character(&known.ty) {
            as_text(e);
            return Ok(());
        }
        let method = InternedString::new_global("to_string");
        if matches!(known.ty, Type::Named { .. }) {
            let text = self.method_result(b, &known.ty, method, e.span)?;
            if text == Type::Primitive(PrimitiveType::String) {
                let span = e.span;
                let receiver = std::mem::replace(
                    e,
                    TypedNode::new(TypedExpression::Literal(TypedLiteral::Unit), text, span),
                );
                e.node = TypedExpression::MethodCall(TypedMethodCall {
                    receiver: Box::new(receiver),
                    method,
                    type_args: Vec::new(),
                    positional_args: Vec::new(),
                    named_args: Vec::new(),
                });
                return Ok(());
            }
        }
        if b.own {
            self.has_text(&known.ty)
                .map_err(|message| self.refuse(b.own, e.span, message))?;
        }
        Ok(())
    }

    /// Read what a use of something generic is given and work out its
    /// parameters. `result` is the type of the use, compared to `want`
    /// where the values given leave a choice.
    #[allow(clippy::too_many_arguments)]
    fn infer(
        &mut self,
        b: &mut Body,
        mut infer: Infer,
        patterns: &Patterns,
        mut given: Vec<(Option<InternedString>, &mut Expr)>,
        result: &Type,
        want: &Type,
        what: &str,
        span: Span,
    ) -> CompilerResult<Subst> {
        let mut expected = infer.blank();
        // A result that cannot be what is wanted is reported by the check
        // of where it goes, which names both.
        let _ = self.unify(result, want, false, &mut expected);
        let pattern_of = |at: usize, name: &Option<InternedString>| match name {
            Some(name) => patterns.iter().find(|(n, _)| n == name),
            None => patterns.get(at),
        };
        let mut found = vec![Type::Unknown; given.len()];
        for late in [false, true] {
            for (at, (name, value)) in given.iter_mut().enumerate() {
                if self.waits(b, value) != late {
                    continue;
                }
                let at_span = value.span;
                let Some((_, pattern)) = pattern_of(at, name) else {
                    self.expr(b, value, &Type::Unknown)?;
                    continue;
                };
                let mut hints = infer.clone();
                hints.fill_from(&expected);
                let hint = self
                    .so_far(pattern, &hints)
                    .map_err(|e| self.refuse(b.own, at_span, e))?;
                let hint = if matches!(hint, Type::Function { .. }) {
                    hint
                } else {
                    self.sure(&hint)
                };
                let mut known = self.expr(b, value, &hint)?;
                // The function may keep it.
                if gives_literal(value) && !matches!(pattern, Type::Array { size: Some(_), .. }) {
                    grow(value);
                    known.ty = grown(&known.ty);
                }
                self.unify(pattern, &known.ty, known.weak, &mut infer)
                    .map_err(|e| self.refuse(b.own, at_span, format!("{e} by '{what}'")))?;
                found[at] = known.ty;
            }
            if !late {
                infer.fill_from(&expected);
            }
            // What is passed first says what the values a function argument
            // is given are.
            self.settle(&mut infer, Some(InternedString::new_global(what)))
                .map_err(|e| self.refuse(b.own, span, e))?;
        }
        let asks = infer.bounded();
        let subst = infer
            .finish(what)
            .map_err(|e| self.refuse(b.own, span, e))?;
        if !asks.is_empty() {
            let asks: Vec<_> = asks.into_iter().map(|(param, _)| param).collect();
            self.hold(&asks, &subst, InternedString::new_global(what))
                .map_err(|e| self.refuse(b.own, span, e))?;
        }
        for (at, (name, value)) in given.iter_mut().enumerate() {
            if let Some((param, pattern)) = pattern_of(at, name) {
                let mut ty = pattern.clone();
                self.make_concrete(&mut ty, &subst)
                    .map_err(|e| self.refuse(b.own, span, e))?;
                if b.own {
                    let place = format!("'{}' of '{what}'", param.as_str().unwrap_or("?"));
                    self.goes(&found[at], &self.sure(&ty), &place)
                        .map_err(|e| self.refuse(b.own, value.span, e))?;
                }
                fit(value, &ty);
            }
        }
        Ok(subst)
    }

    /// Read the arguments of a call whose types are all stated. `to` names
    /// what takes them, when they have to be of those types.
    fn arguments(
        &mut self,
        b: &mut Body,
        to: Option<InternedString>,
        patterns: &Patterns,
        given: Vec<(Option<InternedString>, &mut Expr)>,
    ) -> CompilerResult<()> {
        for (at, (name, value)) in given.into_iter().enumerate() {
            let pattern = match name {
                Some(name) => patterns.iter().find(|(n, _)| *n == name),
                None => patterns.get(at),
            };
            let want = pattern.map_or(Type::Unknown, |(_, ty)| self.sure(ty));
            let known = self.expr(b, value, &want)?;
            if b.own
                && let Some(to) = to
                && let Some((name, _)) = pattern
            {
                let name = name.as_str().unwrap_or("?");
                let to = to.as_str().unwrap_or("?");
                self.goes(&known.ty, &want, &format!("'{name}' of '{to}'"))
                    .map_err(|e| self.refuse(b.own, value.span, e))?;
            }
        }
        Ok(())
    }

    /// Whether a function's arguments have to be of the types it declares.
    /// One without a body is the runtime's, which reads some of them its
    /// own way.
    fn takes_what_it_says(&self, decl: usize) -> bool {
        matches!(&self.decls[decl].node,
            TypedDeclaration::Function(f) if !f.is_external && f.link_name.is_none())
    }

    /// Refuse a literal that leaves a field of its struct out or gives one
    /// it does not have, and name the struct.
    fn declares_fields(
        &self,
        b: &Body,
        id: TypeId,
        given: &[(Option<InternedString>, &mut Expr)],
        span: Span,
    ) -> CompilerResult<Option<InternedString>> {
        let Some(def) = self.registry.get_type_by_id(id) else {
            return Ok(None);
        };
        if !b.own || !matches!(def.kind, TypeKind::Struct { .. }) {
            return Ok(None);
        }
        let of = def.name.as_str().unwrap_or("?");
        let has = |name: InternedString| given.iter().any(|(n, _)| *n == Some(name));
        let known = |name: InternedString| def.fields.iter().any(|f| f.name == name);
        let extra = given.iter().filter_map(|(n, _)| *n).find(|n| !known(*n));
        if let Some(extra) = extra {
            let message = format!("'{of}' has no field '{}'", extra.as_str().unwrap_or("?"));
            return Err(self.refuse(b.own, span, message));
        }
        if let Some(left_out) = def.fields.iter().find(|f| !f.is_static && !has(f.name)) {
            let field = left_out.name.as_str().unwrap_or("?");
            let message = format!("'{of}' is made without its field '{field}'");
            return Err(self.refuse(b.own, span, message));
        }
        Ok(Some(def.name))
    }

    /// Read a call. The second part is the type to write on it, when what
    /// it carries names a parameter.
    fn call(
        &mut self,
        b: &mut Body,
        call: &mut TypedCall,
        want: &Type,
        span: Span,
    ) -> CompilerResult<(Known, Option<Type>)> {
        let name = match &mut call.callee.node {
            TypedExpression::Variable(name) => {
                *name = self.meant(b, *name);
                *name
            }
            TypedExpression::Path(path) => match path.segments.as_slice() {
                [ty, method] => {
                    let (ty, method) = (*ty, *method);
                    return self.static_call(b, call, ty, method, want, span);
                }
                _ => {
                    self.arguments(b, None, &[], given(call))?;
                    return Ok((Known::unknown(), None));
                }
            },
            _ => {
                let callee = self.expr(b, &mut call.callee, &Type::Unknown)?;
                return self.value_call(b, call, &callee.ty);
            }
        };
        if let Some(local) = b.find(name) {
            let ty = local.known.ty.clone();
            if let Some(renamed) = local.renamed {
                call.callee.node = TypedExpression::Variable(renamed);
            }
            return self.value_call(b, call, &ty);
        }
        if let Some(ty) = self.globals.get(&name) {
            let ty = ty.clone();
            return self.value_call(b, call, &ty);
        }
        if self.shows(name) {
            for value in &mut call.positional_args {
                self.shown(b, value)?;
            }
            let (known, ty) = if name.as_str().is_some_and(makes_text) {
                let text = Type::Primitive(PrimitiveType::String);
                (Known::of(text.clone()), Some(text))
            } else {
                (Known::primitive(PrimitiveType::Unit), None)
            };
            if self.functions.contains_key(&name) {
                self.reach(name)?;
            }
            return Ok((known, ty));
        }
        let Some(known) = self.functions.get(&name) else {
            if let Some((ty, method)) = name.as_str().and_then(|n| n.split_once('$')) {
                let ty = InternedString::new_global(ty);
                let method = InternedString::new_global(method);
                return self.static_call(b, call, ty, method, want, span);
            }
            if let ([value], Some("Ok" | "Err")) =
                (call.positional_args.as_mut_slice(), name.as_str())
                && let Some([(_, held)]) = self.payload_of(want, name).as_deref()
            {
                self.expr(b, value, held)?;
                return Ok((Known::of(want.clone()), None));
            }
            let some = name.as_str() == Some("Some") && call.positional_args.len() == 1;
            if !some {
                self.arguments(b, None, &[], given(call))?;
                return Ok((Known::unknown(), None));
            }
            let inner = self.held_by(want).unwrap_or(Type::Unknown);
            let known = self.expr(b, &mut call.positional_args[0], &inner)?;
            let ty = match known.ty {
                Type::Unknown => Type::Unknown,
                ty => self.optional(ty),
            };
            return Ok((Known::with_weakness(ty, known.weak), None));
        };
        if known.type_params.is_empty() {
            self.reach(name)?;
            let known = self.functions[&name].clone();
            let callee = self.takes_what_it_says(known.decl).then_some(name);
            self.arguments(b, callee, &known.params, given(call))?;
            let result = self.sure(&known.result);
            if b.own
                && !matches!(result, Type::Unknown | Type::Primitive(PrimitiveType::Unit))
                && matches!(&self.decls[known.decl].node, TypedDeclaration::Function(f)
                    if !f.is_external && f.link_name.is_none()
                        && f.body.as_ref().is_some_and(|body| body.statements.is_empty()))
            {
                let message = format!(
                    "'{}' has nothing in its body to return, so it cannot be called",
                    name.as_str().unwrap_or("?")
                );
                return Err(self.refuse(b.own, span, message));
            }
            let own = self.holds_copy(&result).then(|| result.clone());
            return Ok((self.returned_by(known.decl, result), own));
        }

        let template = known.clone();
        let mut infer = Infer::new(template.type_params.clone());
        self.take_given(b, &template.type_params, &call.type_args, &mut infer, span)?;
        let what = name.as_str().unwrap_or("?");
        let subst = self.infer(
            b,
            infer,
            &template.params,
            given(call),
            &template.result,
            want,
            what,
            span,
        )?;
        let waiting = self.queue.len();
        let made = self
            .copy_function(name, &subst)
            .map_err(|e| self.refuse(b.own, span, e))?;
        // What a function without a return type returns is in its body.
        if is_unknown(&self.functions[&made].result)
            && self.queue.len() > waiting
            && let Some(work) = self.queue.pop_back()
        {
            self.read(work)?;
        }
        call.callee.node = TypedExpression::Variable(made);
        call.type_args.clear();
        let result = self.functions[&made].result.clone();
        let known = self.sure(&result);
        Ok((self.returned_by(template.decl, known), Some(result)))
    }

    /// Bind the parameters a use names the arguments of.
    fn take_given(
        &mut self,
        b: &Body,
        params: &[Param],
        type_args: &[Type],
        infer: &mut Infer,
        span: Span,
    ) -> CompilerResult<()> {
        for (param, ty) in params.iter().zip(type_args) {
            let mut ty = ty.clone();
            self.make_concrete(&mut ty, &b.subst)
                .and_then(|()| self.unify(&Type::Unresolved(param.name), &ty, false, infer))
                .map_err(|e| self.refuse(b.own, span, e))?;
        }
        Ok(())
    }

    /// What calling the function at `decl` gives: a fiber function gives
    /// the fiber that yields its result.
    fn returned_by(&self, decl: usize, result: Type) -> Known {
        match &self.decls[decl].node {
            TypedDeclaration::Function(f) if f.is_fiber => Known::of(Type::Fiber(Box::new(result))),
            _ => Known::of(result),
        }
    }

    /// Read a call of a function value.
    fn value_call(
        &mut self,
        b: &mut Body,
        call: &mut TypedCall,
        ty: &Type,
    ) -> CompilerResult<(Known, Option<Type>)> {
        let Type::Function {
            params,
            return_type,
            ..
        } = ty
        else {
            self.arguments(b, None, &[], given(call))?;
            return Ok((Known::unknown(), None));
        };
        let unnamed = InternedString::new_global("");
        let params: Vec<_> = params.iter().map(|p| (unnamed, p.ty.clone())).collect();
        self.arguments(b, None, &params, given(call))?;
        Ok((Known::of(self.sure(return_type)), None))
    }

    /// The type a method call is made on, when it is a name for one.
    fn static_receiver(&self, b: &Body, receiver: &Expr) -> Option<InternedString> {
        let TypedExpression::Variable(name) = &receiver.node else {
            return None;
        };
        let is_type = b.local(*name).is_none()
            && !self.globals.contains_key(name)
            && self
                .registry
                .get_type_by_name(*name)
                .is_some_and(|def| !matches!(def.kind, TypeKind::Atomic));
        is_type.then_some(*name)
    }

    /// `Type.method(...)`, which is a call of the type's function.
    fn static_method_call(
        &mut self,
        b: &mut Body,
        e: &mut Expr,
        ty: InternedString,
        want: &Type,
    ) -> CompilerResult<Known> {
        let span = e.span;
        let TypedExpression::MethodCall(m) = &mut e.node else {
            return Ok(Known::unknown());
        };
        let method = m.method;
        let mut call = TypedCall {
            callee: m.receiver.clone(),
            positional_args: std::mem::take(&mut m.positional_args),
            named_args: std::mem::take(&mut m.named_args),
            type_args: std::mem::take(&mut m.type_args),
        };
        let before = call.callee.node.clone();
        let (known, written) = self.static_call(b, &mut call, ty, method, want, span)?;
        if call.callee.node == before {
            m.positional_args = call.positional_args;
            m.named_args = call.named_args;
            m.type_args = call.type_args;
        } else {
            e.node = TypedExpression::Call(call);
        }
        if let Some(ty) = written {
            e.ty = ty;
        }
        Ok(known)
    }

    /// Read a call of a function that belongs to a type.
    fn static_call(
        &mut self,
        b: &mut Body,
        call: &mut TypedCall,
        ty: InternedString,
        method: InternedString,
        want: &Type,
        span: Span,
    ) -> CompilerResult<(Known, Option<Type>)> {
        // `Self` in a copied body, or the parameter it is a copy for.
        let on = match lookup(&b.subst, ty) {
            Some(Arg::Type(Type::Named { id, .. })) => Some(*id),
            _ => self.registry.get_type_by_name(ty).map(|def| def.id),
        };
        let what = format!(
            "{}.{}",
            ty.as_str().unwrap_or("?"),
            method.as_str().unwrap_or("?")
        );
        if let Some(class) = on
            && self.classes.contains_key(&class)
        {
            return self.generic_static_call(b, call, class, method, want, &what, span);
        }
        let owned = match on {
            Some(id) => self
                .owner(id)
                .map_err(|e| self.refuse(b.own, span, e))?
                .then_some(id),
            None => None,
        };
        if let Some(id) = owned
            && let Some((used, at)) = self.find_method(id, method)
        {
            let args = given_to(&mut call.positional_args, &mut call.named_args);
            let of = named(id);
            let type_args = std::mem::take(&mut call.type_args);
            let (made, result) =
                self.use_method(b, id, used, at, args, &type_args, want, &what, span)?;
            let known = self.result_on(&result, &of);
            let copied = self.instances.contains_key(&id) || made != method;
            if copied {
                if let Some(symbol) = self.method_symbol(id, used, made) {
                    call.callee.node = TypedExpression::Variable(symbol);
                }
            } else {
                call.type_args = type_args;
            }
            return Ok((Known::of(known.clone()), copied.then_some(known)));
        }
        if let Some((ty, payload)) = on.and_then(|id| self.variant_of(id, method, want)) {
            let unnamed = InternedString::new_global("");
            let parts: Vec<_> = payload
                .into_iter()
                .map(|(name, ty)| (name.unwrap_or(unnamed), ty))
                .collect();
            self.arguments(b, None, &parts, given(call))?;
            return Ok((Known::of(ty), None));
        }
        let sig = self.loose_method(ty, method);
        let params = sig
            .as_ref()
            .map_or_else(Vec::new, |(params, _)| params.clone());
        self.arguments(b, None, &params, given(call))?;
        let result = sig.map_or(Type::Unknown, |(_, result)| self.sure(&result));
        Ok((Known::of(result), None))
    }

    /// A call of a function of a generic type, whose arguments are in what
    /// the function is given or what its result goes into.
    #[allow(clippy::too_many_arguments)]
    fn generic_static_call(
        &mut self,
        b: &mut Body,
        call: &mut TypedCall,
        class: TypeId,
        method: InternedString,
        want: &Type,
        what: &str,
        span: Span,
    ) -> CompilerResult<(Known, Option<Type>)> {
        let own = b.own;
        let name = self.registry.get_type_by_id(class).map(|def| def.name);
        let blocks = name
            .and_then(|name| self.blocks.get(&name))
            .cloned()
            .unwrap_or_default();
        let found = blocks.into_iter().find_map(|index| {
            let block = self.block(index)?;
            let at = block.methods.iter().position(|m| m.name == method)?;
            Some((index, at))
        });
        let Some((index, at)) = found else {
            self.arguments(b, None, &[], given(call))?;
            return Err(self.refuse(own, span, format!("there is no '{what}'")));
        };
        let Some(block) = self.block(index) else {
            return Ok((Known::unknown(), None));
        };
        let class_params = self.classes[&class].params.clone();
        let mut for_types = block.for_type_args.clone();
        let for_consts = block.for_const_args.clone();
        let mut params = params_of(&block.type_params);
        if for_types.is_empty() && for_consts.is_empty() {
            // `impl Type`, whose parameters go by the names of the type's.
            for_types = class_params
                .iter()
                .map(|p| Type::Unresolved(p.name))
                .collect();
            params.clone_from(&class_params);
        }
        let of = &block.methods[at];
        params.extend(params_of(&of.type_params));
        let patterns: Vec<_> = of.params.iter().map(|p| (p.name, p.ty.clone())).collect();
        let applied = Type::Named {
            id: class,
            type_args: for_types.clone(),
            const_args: for_consts.clone(),
            variance: Vec::new(),
            nullability: NullabilityKind::NonNull,
        };
        let result = match &of.return_type {
            Type::Any | Type::SelfType => applied.clone(),
            ty if self.bare_name(ty).and_then(|n| n.as_str()) == Some("Self") => applied.clone(),
            ty => ty.clone(),
        };
        let subst = self.infer(
            b,
            Infer::new(params),
            &patterns,
            given(call),
            &result,
            want,
            what,
            span,
        )?;
        let mut on = applied;
        self.make_concrete(&mut on, &subst)
            .map_err(|e| self.refuse(own, span, e))?;
        let Type::Named { id, .. } = on else {
            return Ok((Known::unknown(), None));
        };
        let Some(used) = self.owners[&id].iter().position(|u| u.block == index) else {
            let message = format!("'{what}' is not declared for '{}'", self.spell(&on));
            return Err(self.refuse(own, span, message));
        };
        let mut all = self.owners[&id][used].subst.clone();
        all.extend(subst);
        let made = self
            .want_method(id, used, at, &all)
            .map_err(|e| self.refuse(own, span, e))?;
        if let Some(symbol) = self.method_symbol(id, used, made) {
            call.callee.node = TypedExpression::Variable(symbol);
        }
        call.type_args.clear();
        let mut result = result;
        self.make_concrete(&mut result, &all)
            .map_err(|e| self.refuse(own, span, e))?;
        Ok((Known::of(self.sure(&result)), Some(result)))
    }

    /// Read the arguments of a method found on a type, have it built, and
    /// give the name it is built under and what it returns.
    #[allow(clippy::too_many_arguments)]
    fn use_method(
        &mut self,
        b: &mut Body,
        owner: TypeId,
        used: usize,
        method: usize,
        args: Vec<(Option<InternedString>, &mut Expr)>,
        type_args: &[Type],
        want: &Type,
        what: &str,
        span: Span,
    ) -> CompilerResult<(InternedString, Type)> {
        let applied = &self.owners[&owner][used];
        let (block, subst) = (applied.block, applied.subst.clone());
        let Some(source) = self.block(block) else {
            return Ok((InternedString::new_global(what), Type::Unknown));
        };
        let m = &source.methods[method];
        let own = params_of(&m.type_params);
        let result = m.return_type.clone();
        let is_param = |p: &&TypedMethodParam| !p.is_self;
        let patterns: Vec<_> = m
            .params
            .iter()
            .filter(is_param)
            .map(|p| (p.name, p.ty.clone()))
            .collect();
        let mut infer = Infer::with(&subst, own.clone());
        self.take_given(b, &own, type_args, &mut infer, span)?;
        let subst = self.infer(b, infer, &patterns, args, &result, want, what, span)?;
        let made = self
            .want_method(owner, used, method, &subst)
            .map_err(|e| self.refuse(b.own, span, e))?;
        let mut result = result;
        self.make_concrete(&mut result, &subst)
            .map_err(|e| self.refuse(b.own, span, e))?;
        Ok((made, result))
    }

    /// Read a method call on a value.
    fn method_call(
        &mut self,
        b: &mut Body,
        m: &mut TypedMethodCall,
        want: &Type,
        span: Span,
    ) -> CompilerResult<Called> {
        let receiver = self.expr(b, &mut m.receiver, &Type::Unknown)?.ty;
        let owned = match &receiver {
            Type::Named { id, .. } => self
                .owner(*id)
                .map_err(|e| self.refuse(b.own, span, e))?
                .then_some(*id),
            _ => None,
        };
        if let Some(id) = owned
            && let Some((used, at)) = self.find_method(id, m.method)
        {
            let what = m.method.as_str().unwrap_or("?");
            let args = given_to(&mut m.positional_args, &mut m.named_args);
            let type_args = std::mem::take(&mut m.type_args);
            let (made, result) =
                self.use_method(b, id, used, at, args, &type_args, want, what, span)?;
            let known = self.result_on(&result, &receiver);
            let copied = self.instances.contains_key(&id) || made != m.method;
            if copied {
                m.method = made;
            } else {
                m.type_args = type_args;
            }
            return Ok(Called {
                known: Known::of(known.clone()),
                ty: copied.then_some(known),
                function: None,
            });
        }

        // What a list is given says nothing of the list, but the list says
        // what a literal given to it is.
        let element = match &receiver {
            Type::Fiber(_) => None,
            ty => self.item_of(ty),
        };
        let method = m.method.as_str().unwrap_or_default();
        let result = match (&receiver, method) {
            (_, "len" | "length" | "count") if element.is_some() => Some(integer()),
            (Type::Fiber(ty), "next") => Some(self.optional((**ty).clone())),
            _ => None,
        };
        let sig = self
            .target_name(&receiver)
            .and_then(|ty| self.loose_method(ty, m.method));
        if sig.is_none() && result.is_none() && !self.is_built_in_method(&receiver, m.method) {
            let receiver = if gives_literal(&m.receiver) {
                grow(&mut m.receiver);
                grown(&receiver)
            } else {
                receiver.clone()
            };
            let found = self
                .extension(&receiver, m.method)
                .map_err(|e| self.refuse(b.own, span, e))?;
            match found {
                Extended::Found(found) => {
                    return self.call_extension(b, m, &found, want, span);
                }
                Extended::Refused(why) => return Err(self.refuse(b.own, span, why)),
                Extended::Missing => {}
            }
        }
        let mut params = sig
            .as_ref()
            .map_or_else(Vec::new, |(params, _)| params.clone());
        if let Some(element) = element
            && matches!(method, "push" | "append")
        {
            params = vec![(m.method, element)];
        }
        let counts_text = receiver == Type::Primitive(PrimitiveType::String)
            && matches!(method, "len" | "length");
        if counts_text {
            m.receiver.ty = receiver.clone();
        }
        let args = given_to(&mut m.positional_args, &mut m.named_args);
        self.arguments(b, None, &params, args)?;
        let result = match (result, sig) {
            (Some(ty), _) => ty,
            (None, Some((_, ty))) => self.result_on(&ty, &receiver),
            (None, None) if counts_text => integer(),
            (None, None) => Type::Unknown,
        };
        Ok(Called {
            known: Known::of(result),
            ty: None,
            function: None,
        })
    }

    /// Whether the compiler answers for `method` of a `ty` itself.
    fn is_built_in_method(&self, ty: &Type, method: InternedString) -> bool {
        let named = |class: &std::sync::Arc<dyn BuiltinClass + Send + Sync>| {
            method
                .as_str()
                .is_some_and(|m| class.methods().contains(&m))
        };
        let list = self.item_of(ty).map(|element| array(element, None));
        self.built_ins
            .class_for(list.as_ref().unwrap_or(ty))
            .is_some_and(|class| named(&class))
    }

    /// Read a call of a method a trait gives a type from outside it, which
    /// is a function that takes the receiver first.
    fn call_extension(
        &mut self,
        b: &mut Body,
        m: &mut TypedMethodCall,
        found: &Extension,
        want: &Type,
        span: Span,
    ) -> CompilerResult<Called> {
        let what = m.method.as_str().unwrap_or("?");
        let Some(source) = self.block(found.block) else {
            return Err(self.refuse(b.own, span, format!("there is no '{what}'")));
        };
        let method = &source.methods[found.method];
        let own = params_of(&method.type_params);
        let mut result = method.return_type.clone();
        let taken = method.params.iter().filter(|p| !p.is_self);
        let patterns: Vec<_> = taken.map(|p| (p.name, p.ty.clone())).collect();
        let mut infer = Infer::with(&found.subst, own.clone());
        let type_args = std::mem::take(&mut m.type_args);
        self.take_given(b, &own, &type_args, &mut infer, span)?;
        let args = given_to(&mut m.positional_args, &mut m.named_args);
        let subst = self.infer(b, infer, &patterns, args, &result, want, what, span)?;
        let function = self
            .extension_function(found.block, found.method, &subst)
            .and_then(|made| self.make_concrete(&mut result, &subst).map(|()| made))
            .map_err(|e| self.refuse(b.own, span, e))?;
        if let Some((_, this)) = self.functions[&function].params.first() {
            let this = match self.item_of(this) {
                Some(element) => array(element, None),
                None => this.clone(),
            };
            fit(&mut m.receiver, &this);
        }
        let known = self.sure(&result);
        Ok(Called {
            known: Known::of(known),
            ty: Some(result),
            function: Some(function),
        })
    }

    /// What a method declared to return `result` gives on a `receiver`. An
    /// `Any` is how the type itself is spelled.
    fn result_on(&self, result: &Type, receiver: &Type) -> Type {
        match result {
            Type::Any | Type::SelfType => receiver.clone(),
            ty => self.sure(ty),
        }
    }

    /// What `method` gives on a value of type `ty`, when nothing is passed
    /// to it that could say more.
    fn method_result(
        &mut self,
        b: &Body,
        ty: &Type,
        method: InternedString,
        span: Span,
    ) -> CompilerResult<Type> {
        let Type::Named { id, .. } = ty else {
            return Ok(Type::Unknown);
        };
        let owned = self.owner(*id).map_err(|e| self.refuse(b.own, span, e))?;
        let found = if owned {
            self.find_method(*id, method)
        } else {
            None
        };
        let Some((used, at)) = found else {
            return Ok(Type::Unknown);
        };
        let applied = &self.owners[id][used];
        let subst = applied.subst.clone();
        let Some(source) = self.block(applied.block) else {
            return Ok(Type::Unknown);
        };
        let m = &source.methods[at];
        if !m.type_params.is_empty() {
            return Ok(Type::Unknown);
        }
        let mut result = m.return_type.clone();
        self.want_method(*id, used, at, &subst)
            .and_then(|_| self.make_concrete(&mut result, &subst))
            .map_err(|e| self.refuse(b.own, span, e))?;
        Ok(self.result_on(&result, ty))
    }

    /// The parameters and result of a method of a type the compiler or a
    /// library lays out, where they name no parameter of the type.
    fn loose_method(
        &mut self,
        ty: InternedString,
        method: InternedString,
    ) -> Option<(Vec<(InternedString, Type)>, Type)> {
        let blocks = self.blocks.get(&ty)?;
        let (params, mut result, plain) = blocks.iter().find_map(|index| {
            let block = self.block(*index)?;
            let m = block.methods.iter().find(|m| m.name == method)?;
            if self.is_replaced(*index) {
                return None;
            }
            let params: Vec<_> = m
                .params
                .iter()
                .filter(|p| !p.is_self)
                .map(|p| (p.name, self.sure(&p.ty)))
                .collect();
            let plain = block.type_params.is_empty() && m.type_params.is_empty();
            Some((params, m.return_type.clone(), plain))
        })?;
        if plain {
            // One that cannot be made so is reported where the method is read.
            let _ = self.make_concrete(&mut result, &Subst::new());
        }
        Some((params, result))
    }

    /// Read a struct literal, and say which type it is of.
    fn struct_literal(
        &mut self,
        b: &mut Body,
        name: InternedString,
        fields: &mut [TypedFieldInit],
        want: &Type,
        span: Span,
    ) -> CompilerResult<Made> {
        let id = match lookup(&b.subst, name) {
            Some(Arg::Type(Type::Named { id, .. })) => Some(*id),
            _ => self.registry.get_type_by_name(name).map(|def| def.id),
        };
        let given = fields
            .iter_mut()
            .map(|f| (Some(f.name), &mut *f.value))
            .collect();
        let Some(id) = id else {
            self.arguments(b, None, &[], given)?;
            return Ok(Made::Plain(Type::Unknown));
        };
        let Some(class) = self.classes.get(&id).cloned() else {
            let types: Vec<_> = self
                .registry
                .get_type_by_id(id)
                .map_or_else(Vec::new, |def| {
                    let plain = def.type_params.is_empty();
                    let fields = def.fields.iter().filter(|_| plain);
                    fields.map(|f| (f.name, f.ty.clone())).collect()
                });
            let declared = self.declares_fields(b, id, &given, span)?;
            self.arguments(b, declared, &types, given)?;
            return Ok(if self.instances.contains_key(&id) {
                Made::Copy(id)
            } else {
                Made::Plain(self.sure(&named(id)))
            });
        };
        let patterns: Vec<_> = match &self.decls[class.decl].node {
            TypedDeclaration::Class(c) => c.fields.iter().map(|f| (f.name, f.ty.clone())).collect(),
            _ => Vec::new(),
        };
        let mut type_args = Vec::new();
        for param in &class.params {
            type_args.push(Type::Unresolved(param.name));
        }
        let mut applied = Type::Named {
            id,
            type_args,
            const_args: Vec::new(),
            variance: Vec::new(),
            nullability: NullabilityKind::NonNull,
        };
        let what = name.as_str().unwrap_or("?");
        self.declares_fields(b, id, &given, span)?;
        let infer = Infer::new(class.params);
        let result = applied.clone();
        let subst = self.infer(b, infer, &patterns, given, &result, want, what, span)?;
        self.make_concrete(&mut applied, &subst)
            .map_err(|e| self.refuse(b.own, span, e))?;
        Ok(match applied {
            Type::Named { id, .. } => Made::Copy(id),
            ty => Made::Plain(ty),
        })
    }
}

/// What a method call turned out to be.
struct Called {
    known: Known,
    /// The type to write on it, when what it carries names a parameter.
    ty: Option<Type>,
    /// The function it calls, when that is not a method of the receiver's.
    function: Option<InternedString>,
}

/// The call of `function` with the receiver of `m` and its arguments.
fn as_call(m: &mut TypedMethodCall, function: InternedString) -> TypedCall {
    let span = m.receiver.span;
    let unit = TypedNode::new(
        TypedExpression::Literal(TypedLiteral::Unit),
        Type::Primitive(PrimitiveType::Unit),
        span,
    );
    let mut positional_args = vec![std::mem::replace(&mut *m.receiver, unit)];
    positional_args.append(&mut m.positional_args);
    TypedCall {
        callee: Box::new(TypedNode::new(
            TypedExpression::Variable(function),
            Type::Any,
            span,
        )),
        positional_args,
        named_args: std::mem::take(&mut m.named_args),
        type_args: Vec::new(),
    }
}

/// The type of a struct literal.
enum Made {
    Copy(TypeId),
    Plain(Type),
}

/// The arguments of a call, positional ones first.
fn given(call: &mut TypedCall) -> Vec<(Option<InternedString>, &mut Expr)> {
    given_to(&mut call.positional_args, &mut call.named_args)
}

fn given_to<'a>(
    positional: &'a mut [Expr],
    named: &'a mut [TypedNamedArg],
) -> Vec<(Option<InternedString>, &'a mut Expr)> {
    let named = named.iter_mut().map(|a| (Some(a.name), &mut *a.value));
    positional
        .iter_mut()
        .map(|e| (None, e))
        .chain(named)
        .collect()
}
