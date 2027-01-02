//! Type arguments: what stands for each parameter, how a use says it, and
//! the concrete type a generic one becomes.

use super::{Instantiate, is_unknown};
use zyntax_typed_ast::type_registry::TypeKind;
use zyntax_typed_ast::typed_ast::TypedTypeBound;
use zyntax_typed_ast::{ConstValue, InternedString, PrimitiveType, Type, TypeId, TypedTypeParam};

/// What one type parameter stands for.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(super) enum Arg {
    Type(Type),
    Const { value: ConstValue, ty: Type },
}

pub(super) type Args = Vec<Arg>;

/// What the names a template declares are in one copy of it.
pub(super) type Subst = Vec<(InternedString, Arg)>;

/// A declared type parameter; `const_ty` is the type of a constant one.
#[derive(Clone, Debug)]
pub(super) struct Param {
    pub name: InternedString,
    pub const_ty: Option<Type>,
    pub bounds: Vec<Bound>,
}

impl Param {
    /// One that stands for any type.
    pub(super) fn open(name: InternedString) -> Self {
        Self {
            name,
            const_ty: None,
            bounds: Vec::new(),
        }
    }
}

/// What a declaration asks of a type parameter.
#[derive(Clone, Debug)]
pub(super) enum Bound {
    /// To implement a trait, with what some of its associated types are.
    Trait {
        of: InternedString,
        items: Vec<(InternedString, Type)>,
    },
    /// To be a function of this type.
    Function(Type),
}

fn bound_of(declared: &TypedTypeBound) -> Option<Bound> {
    match declared {
        TypedTypeBound::Custom { name, args } => Some(Bound::Trait {
            of: *name,
            items: args
                .iter()
                .filter_map(|arg| match arg {
                    Type::Alias { name, target } => Some((*name, (**target).clone())),
                    _ => None,
                })
                .collect(),
        }),
        TypedTypeBound::Equality(ty @ Type::Function { .. }) => Some(Bound::Function(ty.clone())),
        _ => None,
    }
}

pub(super) fn params_of(declared: &[TypedTypeParam]) -> Vec<Param> {
    let word = Type::Primitive(PrimitiveType::I64);
    declared
        .iter()
        .map(|p| Param {
            name: p.name,
            const_ty: p
                .is_const
                .then(|| p.const_ty.clone().unwrap_or_else(|| word.clone())),
            bounds: p.bounds.iter().filter_map(bound_of).collect(),
        })
        .collect()
}

pub(super) fn lookup(subst: &Subst, name: InternedString) -> Option<&Arg> {
    subst.iter().rev().find(|(n, _)| *n == name).map(|(_, a)| a)
}

/// The arguments `subst` gives `params`, in their order.
pub(super) fn args_for(params: &[Param], subst: &Subst) -> Args {
    params
        .iter()
        .filter_map(|p| lookup(subst, p.name).cloned())
        .collect()
}

/// A type with no arguments, by its id.
pub(super) fn named(id: TypeId) -> Type {
    Type::Named {
        id,
        type_args: Vec::new(),
        const_args: Vec::new(),
        variance: Vec::new(),
        nullability: zyntax_typed_ast::NullabilityKind::NonNull,
    }
}

/// An argument as a use spells it, before the names in it are looked up.
#[derive(Clone)]
pub(super) enum Given {
    Type(Type),
    Const(ConstValue),
}

#[derive(Clone)]
struct Found {
    arg: Arg,
    /// Whether only literals say so, which take whatever type they are
    /// asked to have.
    weak: bool,
}

/// The parameters of one use, and what has been said of them so far.
#[derive(Clone)]
pub(super) struct Infer {
    params: Vec<Param>,
    found: Vec<Option<Found>>,
}

impl Infer {
    pub(super) fn new(params: Vec<Param>) -> Self {
        let found = vec![None; params.len()];
        Self { params, found }
    }

    /// With the parameters `subst` names already settled.
    pub(super) fn with(subst: &Subst, own: Vec<Param>) -> Self {
        let mut infer = Self::new(Vec::new());
        for (name, arg) in subst {
            infer.params.push(Param {
                name: *name,
                const_ty: match arg {
                    Arg::Type(_) => None,
                    Arg::Const { ty, .. } => Some(ty.clone()),
                },
                bounds: Vec::new(),
            });
            infer.found.push(Some(Found {
                arg: arg.clone(),
                weak: false,
            }));
        }
        // Last, where a name finds them before one they shadow.
        infer.found.resize(infer.params.len() + own.len(), None);
        infer.params.extend(own);
        infer
    }

    /// The parameters with bounds whose type is known, with that type.
    pub(super) fn bounded(&self) -> Vec<(Param, Type)> {
        self.params
            .iter()
            .zip(&self.found)
            .filter(|(param, _)| !param.bounds.is_empty())
            .filter_map(|(param, found)| match &found.as_ref()?.arg {
                Arg::Type(ty) => Some((param.clone(), ty.clone())),
                Arg::Const { .. } => None,
            })
            .collect()
    }

    pub(super) fn open_count(&self) -> usize {
        self.found.iter().filter(|found| found.is_none()).count()
    }

    fn slot(&self, name: InternedString) -> Option<usize> {
        self.params.iter().rposition(|p| p.name == name)
    }

    /// Whether `name` is a parameter nothing has said anything of.
    fn is_open(&self, name: InternedString) -> bool {
        self.slot(name)
            .is_some_and(|slot| self.found[slot].is_none())
    }

    fn bind(&mut self, slot: usize, arg: Arg, weak: bool) -> Result<(), String> {
        let (arg, weak) = match (&self.found[slot], arg) {
            (None, arg) => (arg, weak),
            (Some(known), arg) if known.arg == arg => (arg, known.weak && weak),
            (Some(known), Arg::Type(new)) => {
                let joined = match &known.arg {
                    Arg::Type(old) => join(old, known.weak, &new, weak),
                    Arg::Const { .. } => None,
                };
                let Some((ty, weak)) = joined else {
                    return Err("two types".to_string());
                };
                (Arg::Type(ty), weak)
            }
            _ => return Err("two values".to_string()),
        };
        self.found[slot] = Some(Found { arg, weak });
        Ok(())
    }

    /// Take from `other` what is open here or known from literals only.
    pub(super) fn fill_from(&mut self, other: &Infer) {
        for slot in 0..self.found.len() {
            let soft = self.found[slot].as_ref().is_none_or(|f| f.weak);
            if soft && let Some(found) = other.found.get(slot).cloned().flatten() {
                // A literal that cannot be of the wanted type keeps its own.
                let _ = self.bind(slot, found.arg, found.weak);
            }
        }
    }

    /// What is known so far, with the open parameters left out.
    pub(super) fn known(&self) -> Subst {
        self.params
            .iter()
            .zip(&self.found)
            .filter_map(|(p, f)| Some((p.name, f.as_ref()?.arg.clone())))
            .collect()
    }

    /// The names of the parameters and nothing of what they are.
    pub(super) fn blank(&self) -> Self {
        Self::new(self.params.clone())
    }

    /// What every parameter is, or which one the use of `what` leaves open.
    pub(super) fn finish(&self, what: &str) -> Result<Subst, String> {
        if let Some((param, _)) = self
            .params
            .iter()
            .zip(&self.found)
            .find(|(_, f)| f.is_none())
        {
            return Err(format!(
                "nothing in this use of '{what}' says what its type parameter '{}' is; state the \
                 type of the result or of an argument",
                spelled_param(param.name)
            ));
        }
        Ok(self.known())
    }
}

/// A parameter as the declaration writes it. One made for a trait-typed
/// parameter has the trait's name and a position.
pub(super) fn spelled_param(name: InternedString) -> &'static str {
    let text = name.as_str().unwrap_or("?");
    text.split_once('#').map_or(text, |(of, _)| of)
}

/// The type two values given for one parameter agree on: a literal takes
/// the other's type, and a number fits in a wider one of its kind, as it
/// does in a call to a function that states its types.
fn join(a: &Type, a_weak: bool, b: &Type, b_weak: bool) -> Option<(Type, bool)> {
    if a == b {
        return Some((a.clone(), a_weak && b_weak));
    }
    if a_weak && adopts(a, b) {
        return Some((b.clone(), b_weak));
    }
    if b_weak && adopts(b, a) {
        return Some((a.clone(), a_weak));
    }
    let (Type::Primitive(x), Type::Primitive(y)) = (a, b) else {
        return None;
    };
    use PrimitiveType as P;
    let kind = |p: P| match p {
        P::I8 | P::I16 | P::I32 | P::I64 | P::I128 => Some(0),
        P::U8 | P::U16 | P::U32 | P::U64 | P::U128 => Some(1),
        P::F32 | P::F64 => Some(2),
        _ => None,
    };
    if a_weak || b_weak || kind(*x).is_none() || kind(*x) != kind(*y) {
        return None;
    }
    let wider = if x.size_of() >= y.size_of() { a } else { b };
    Some((wider.clone(), false))
}

/// Whether a literal of type `literal` can be written where `wanted` is.
pub(super) fn adopts(literal: &Type, wanted: &Type) -> bool {
    match (literal, wanted) {
        (Type::Primitive(l), Type::Primitive(w)) => {
            (l.is_integral() && w.is_numeric()) || (l.is_float() && w.is_float())
        }
        (
            Type::Array {
                element_type: l,
                size: a,
                ..
            },
            Type::Array {
                element_type: w,
                size: b,
                ..
            },
        ) => a == b && (l == w || adopts(l, w)),
        (Type::Tuple(l), Type::Tuple(w)) => {
            l.len() == w.len() && l.iter().zip(w).all(|(l, w)| l == w || adopts(l, w))
        }
        _ => false,
    }
}

/// The types directly inside `ty`.
pub(super) fn inner(ty: &mut Type) -> Vec<&mut Type> {
    match ty {
        Type::Named { type_args, .. } => type_args.iter_mut().collect(),
        Type::Optional(t)
        | Type::Fiber(t)
        | Type::Vector(t, _)
        | Type::Nullable(t)
        | Type::NonNull(t) => vec![&mut **t],
        Type::Reference { ty, .. } => vec![&mut **ty],
        Type::Array { element_type, .. } => vec![&mut **element_type],
        Type::Alias { target, .. } => vec![&mut **target],
        Type::Result { ok_type, err_type } => vec![&mut **ok_type, &mut **err_type],
        Type::Tuple(types) | Type::Union(types) | Type::Intersection(types) => {
            types.iter_mut().collect()
        }
        Type::Function {
            params,
            return_type,
            ..
        } => params
            .iter_mut()
            .map(|p| &mut p.ty)
            .chain(std::iter::once(&mut **return_type))
            .collect(),
        _ => Vec::new(),
    }
}

/// `value` with the names in it looked up.
fn constant(value: &ConstValue, subst: &Subst) -> Result<ConstValue, String> {
    match value {
        ConstValue::Variable(name) => match lookup(subst, *name) {
            Some(Arg::Const { value, .. }) => Ok(value.clone()),
            _ => Err(format!(
                "'{}' is not a constant",
                name.as_str().unwrap_or("?")
            )),
        },
        ConstValue::FunctionCall { .. }
        | ConstValue::BinaryOp { .. }
        | ConstValue::UnaryOp { .. } => {
            Err("a constant argument is a literal or a constant parameter".to_string())
        }
        other => Ok(other.clone()),
    }
}

impl Instantiate {
    /// Replace the parameters `subst` names in `ty`, and each generic type
    /// applied to arguments with the copy for them.
    pub(super) fn make_concrete(&mut self, ty: &mut Type, subst: &Subst) -> Result<(), String> {
        if matches!(ty, Type::Primitive(_) | Type::Any | Type::Unknown) {
            return Ok(());
        }
        if let Some(name) = self.bare_name(ty) {
            if let Some(Arg::Type(known)) = lookup(subst, name) {
                *ty = known.clone();
            } else if self.aliases.contains_key(&name) {
                *ty = self.behind(name)?;
                return self.make_concrete(ty, subst);
            } else if let Some(name) = self.trait_named(ty) {
                return Err(format!(
                    "'{}' is a trait, and only a function's parameter can have a trait for its \
                     type",
                    name.as_str().unwrap_or("?")
                ));
            } else if let Type::Named { id, .. } = ty {
                *id = self.declared(*id);
                if self.classes.contains_key(id) {
                    // Refuses the use, which leaves the arguments out.
                    self.given(*id, &[], &[])?;
                }
            } else if let Type::Unresolved(name) = ty {
                if let Some(known) = self.registry.resolve_alias(*name) {
                    *ty = known.clone();
                } else if let Some(def) = self.registry.get_type_by_name(*name) {
                    *ty = named(def.id);
                } else if let Some(p) = name.as_str().and_then(PrimitiveType::from_type_name) {
                    *ty = Type::Primitive(p);
                }
            }
            return Ok(());
        }
        if let Type::Projection { base, item } = ty {
            self.make_concrete(base, subst)?;
            *ty = self.associated(base, *item)?;
            return Ok(());
        }
        if let Type::Named {
            id,
            type_args,
            const_args,
            ..
        } = ty
        {
            *id = self.declared(*id);
            let class = *id;
            if self.classes.contains_key(&class) {
                let given = self.given(class, type_args, const_args)?;
                let params = self.classes[&class].params.clone();
                let mut args = Args::with_capacity(params.len());
                for (given, param) in given.into_iter().zip(params) {
                    args.push(match given {
                        Given::Type(mut ty) => {
                            self.make_concrete(&mut ty, subst)?;
                            Arg::Type(ty)
                        }
                        Given::Const(value) => Arg::Const {
                            value: constant(&value, subst)?,
                            ty: param
                                .const_ty
                                .unwrap_or(Type::Primitive(PrimitiveType::I64)),
                        },
                    });
                }
                *ty = named(self.copy_type(class, args)?);
                return Ok(());
            }
            for value in const_args {
                if let Ok(known) = constant(value, subst) {
                    *value = known;
                }
            }
        }
        if let Type::Array {
            size: Some(size), ..
        } = ty
            && let Ok(known) = constant(size, subst)
        {
            *size = known;
        }
        for ty in inner(ty) {
            self.make_concrete(ty, subst)?;
        }
        Ok(())
    }

    /// `make_concrete` for a type the program itself writes when `own`
    /// says so, which has to name types there are.
    pub(super) fn make_stated(
        &mut self,
        ty: &mut Type,
        subst: &Subst,
        own: bool,
    ) -> Result<(), String> {
        self.make_concrete(ty, subst)?;
        if own { self.names_types(ty) } else { Ok(()) }
    }

    /// Refuse a concrete type that holds a name nothing declares as a type.
    fn names_types(&self, ty: &mut Type) -> Result<(), String> {
        let missing = match ty {
            Type::Unresolved(name) => Some(*name),
            // A name that is used and not declared has an entry without a
            // kind or an alias.
            Type::Named { id, .. } => self
                .registry
                .get_type_by_id(*id)
                .filter(|def| {
                    matches!(def.kind, TypeKind::Atomic)
                        && def.module.is_none()
                        && self.registry.resolve_alias(def.name).is_none()
                })
                .map(|def| def.name),
            _ => None,
        };
        if let Some(name) = missing
            && !super::is_built_in(name)
            && !self.others.contains(&name)
            // What a handler goes on with, which the effects give a type.
            && name.as_str() != Some("Resume")
        {
            return Err(format!(
                "there is no type named '{}'",
                name.as_str().unwrap_or("?")
            ));
        }
        inner(ty)
            .into_iter()
            .try_for_each(|ty| self.names_types(ty))
    }

    /// `ty` with each alias in it replaced by what it stands for. One that
    /// stands for itself is left to `make_concrete` to refuse.
    pub(super) fn unaliased(&self, ty: &mut Type) {
        if self.aliases.is_empty() {
            return;
        }
        if let Some(name) = self.bare_name(ty)
            && self.aliases.contains_key(&name)
            && let Ok(known) = self.behind(name)
        {
            *ty = known;
        }
        for ty in inner(ty) {
            self.unaliased(ty);
        }
    }

    /// The type an alias stands for, through the aliases it names.
    fn behind(&self, name: InternedString) -> Result<Type, String> {
        let mut at = name;
        for _ in 0..=self.aliases.len() {
            let Some(target) = self.aliases.get(&at) else {
                break;
            };
            match self.bare_name(target) {
                Some(next) if self.aliases.contains_key(&next) => at = next,
                _ => return Ok(target.clone()),
            }
        }
        Err(format!(
            "the type '{}' is declared as itself",
            name.as_str().unwrap_or("?")
        ))
    }

    /// The declaration behind an id a use was given before the
    /// declaration was read.
    pub(super) fn declared(&self, id: TypeId) -> TypeId {
        let Some(def) = self.registry.get_type_by_id(id) else {
            return id;
        };
        if def.module.is_some() || self.instances.contains_key(&id) {
            return id;
        }
        self.registry
            .get_type_by_name(def.name)
            .map_or(id, |known| known.id)
    }

    /// The arguments of `class` in its parameters' order. A constant
    /// spelled as a name is read as a type, so the types are taken for the
    /// constants once those run out.
    pub(super) fn given(
        &self,
        class: TypeId,
        type_args: &[Type],
        const_args: &[ConstValue],
    ) -> Result<Vec<Given>, String> {
        let params = &self.classes[&class].params;
        let of = || self.spell(&named(class));
        if type_args.len() + const_args.len() != params.len() {
            return Err(format!(
                "'{}' takes {} type argument(s), {} given",
                of(),
                params.len(),
                type_args.len() + const_args.len()
            ));
        }
        let type_params = params.iter().filter(|p| p.const_ty.is_none()).count();
        if type_args.len() > type_params && !const_args.is_empty() {
            return Err(format!(
                "'{}' is given constants both by name and by value, which cannot be told apart \
                 from its types",
                of()
            ));
        }
        let mut types = type_args.iter();
        let mut consts = const_args.iter();
        let mut given = Vec::with_capacity(params.len());
        for param in params {
            let missing = || format!("an argument of '{}' is of the wrong kind", of());
            given.push(if param.const_ty.is_none() {
                Given::Type(types.next().cloned().ok_or_else(missing)?)
            } else if let Some(value) = consts.next() {
                Given::Const(value.clone())
            } else {
                let name = types
                    .next()
                    .and_then(|ty| self.bare_name(ty))
                    .ok_or_else(missing)?;
                Given::Const(ConstValue::Variable(name))
            });
        }
        Ok(given)
    }

    /// `given` as an argument, beside the one it is compared to.
    pub(super) fn given_arg(
        &mut self,
        given: Given,
        beside: &Arg,
        subst: &Subst,
    ) -> Result<Arg, String> {
        Ok(match given {
            Given::Type(mut ty) => {
                self.make_concrete(&mut ty, subst)?;
                Arg::Type(ty)
            }
            Given::Const(value) => Arg::Const {
                value: constant(&value, subst)?,
                ty: match beside {
                    Arg::Const { ty, .. } => ty.clone(),
                    Arg::Type(ty) => ty.clone(),
                },
            },
        })
    }

    pub(super) fn unify_given(
        &self,
        given: &Given,
        arg: &Arg,
        infer: &mut Infer,
    ) -> Result<(), String> {
        match (given, arg) {
            (Given::Type(pattern), Arg::Type(actual)) => self.unify(pattern, actual, false, infer),
            (Given::Const(ConstValue::Variable(name)), Arg::Const { .. }) => {
                match infer.slot(*name) {
                    Some(slot) => infer.bind(slot, arg.clone(), false),
                    None => Ok(()),
                }
            }
            _ => Ok(()),
        }
    }

    /// Learn what a value of type `actual`, given where `pattern` is
    /// declared, says of the parameters named in `pattern`. Anything else
    /// that differs is left to the check of the call.
    pub(super) fn unify(
        &self,
        pattern: &Type,
        actual: &Type,
        weak: bool,
        infer: &mut Infer,
    ) -> Result<(), String> {
        if is_unknown(actual) {
            return Ok(());
        }
        if let Some(name) = self.bare_name(pattern)
            && let Some(slot) = infer.slot(name)
        {
            let before = infer.found[slot].clone();
            return infer
                .bind(slot, Arg::Type(actual.clone()), weak)
                .map_err(|_| {
                    let before = before.map_or_else(String::new, |f| self.spell_arg(&f.arg));
                    format!(
                        "type parameter '{}' is given both {before} and {}",
                        spelled_param(name),
                        self.spell(actual)
                    )
                });
        }
        // An optional and a result are each a type of their own and a
        // declaration of the library.
        for name in ["Option", "Result"] {
            if let (Some(wants), Some(has)) =
                (self.parts_as(pattern, name), self.parts_as(actual, name))
            {
                for (pattern, actual) in wants.into_iter().zip(has) {
                    self.unify(pattern, actual, weak, infer)?;
                }
                return Ok(());
            }
        }
        match (pattern, actual) {
            (
                Type::Named {
                    id,
                    type_args,
                    const_args,
                    ..
                },
                Type::Named {
                    id: other,
                    type_args: other_types,
                    ..
                },
            ) => {
                if let Some(instance) = self.instances.get(other) {
                    if instance.class == self.declared(*id) {
                        let given = self.given(instance.class, type_args, const_args)?;
                        for (given, arg) in given.iter().zip(&instance.args) {
                            self.unify_given(given, arg, infer)?;
                        }
                    }
                } else if self.declared(*id) == *other {
                    for (pattern, actual) in type_args.iter().zip(other_types) {
                        self.unify(pattern, actual, weak, infer)?;
                    }
                }
                Ok(())
            }
            // A list is spelled as a type of its own and as an array of no
            // fixed size, and a literal of either is an array.
            (Type::Named { id, type_args, .. }, Type::Array { element_type, .. })
                if type_args.len() == 1 && !self.classes.contains_key(id) =>
            {
                self.unify(&type_args[0], element_type, weak, infer)
            }
            (Type::Array { element_type, .. }, Type::Named { id, type_args, .. })
                if type_args.len() == 1 && !self.classes.contains_key(id) =>
            {
                self.unify(element_type, &type_args[0], weak, infer)
            }
            (
                Type::Array {
                    element_type, size, ..
                },
                Type::Array {
                    element_type: other,
                    size: other_size,
                    ..
                },
            ) => {
                if let (Some(ConstValue::Variable(name)), Some(value)) = (size, other_size)
                    && let Some(slot) = infer.slot(*name)
                {
                    let ty = infer.params[slot]
                        .const_ty
                        .clone()
                        .unwrap_or(Type::Primitive(PrimitiveType::I64));
                    let value = value.clone();
                    infer.bind(slot, Arg::Const { value, ty }, false)?;
                }
                self.unify(element_type, other, weak, infer)
            }
            (Type::Reference { ty, .. }, Type::Reference { ty: other, .. }) => {
                self.unify(ty, other, weak, infer)
            }
            (Type::Optional(ty), Type::Optional(other))
            | (Type::Fiber(ty), Type::Fiber(other))
            | (Type::Nullable(ty), Type::Nullable(other)) => self.unify(ty, other, weak, infer),
            (Type::Vector(ty, lanes), Type::Vector(other, others)) if lanes == others => {
                self.unify(ty, other, weak, infer)
            }
            (
                Type::Result { ok_type, err_type },
                Type::Result {
                    ok_type: ok,
                    err_type: err,
                },
            ) => {
                self.unify(ok_type, ok, weak, infer)?;
                self.unify(err_type, err, weak, infer)
            }
            (Type::Tuple(types), Type::Tuple(others)) => {
                for (ty, other) in types.iter().zip(others) {
                    self.unify(ty, other, weak, infer)?;
                }
                Ok(())
            }
            (
                Type::Function {
                    params,
                    return_type,
                    ..
                },
                Type::Function {
                    params: others,
                    return_type: other,
                    ..
                },
            ) => {
                for (param, actual) in params.iter().zip(others) {
                    self.unify(&param.ty, &actual.ty, weak, infer)?;
                }
                self.unify(return_type, other, weak, infer)
            }
            _ => Ok(()),
        }
    }

    /// What an optional or a result is of, however it is spelled, when `ty`
    /// is the one `name` says.
    pub(super) fn parts_as<'a>(&self, ty: &'a Type, name: &str) -> Option<Vec<&'a Type>> {
        match ty {
            Type::Optional(ty) | Type::Nullable(ty) if name == "Option" => Some(vec![&**ty]),
            Type::Result { ok_type, err_type } if name == "Result" => {
                Some(vec![&**ok_type, &**err_type])
            }
            Type::Named { id, type_args, .. } if !type_args.is_empty() => {
                let def = self.registry.get_type_by_id(*id)?;
                (def.name.as_str() == Some(name)).then(|| type_args.iter().collect())
            }
            _ => None,
        }
    }

    /// How many types are inside one another in `ty`, through the arguments
    /// of copied types.
    fn depth(&self, ty: &Type) -> usize {
        let deepest = match ty {
            Type::Named { id, .. } if self.instances.contains_key(id) => {
                self.args_depth(&self.instances[id].args)
            }
            ty => inner(&mut ty.clone())
                .into_iter()
                .map(|ty| self.depth(ty))
                .max()
                .unwrap_or(0),
        };
        deepest + 1
    }

    pub(super) fn args_depth(&self, args: &Args) -> usize {
        let depth = |arg: &Arg| match arg {
            Arg::Type(ty) => self.depth(ty),
            Arg::Const { .. } => 0,
        };
        args.iter().map(depth).max().unwrap_or(0)
    }

    /// `pattern` with what is known filled in. An open parameter makes the
    /// whole unknown, but a function type keeps the parts that are known.
    pub(super) fn so_far(&mut self, pattern: &Type, infer: &Infer) -> Result<Type, String> {
        if let Type::Function { .. } = pattern {
            let mut ty = pattern.clone();
            for part in inner(&mut ty) {
                *part = self.so_far(part, infer)?;
            }
            return Ok(ty);
        }
        let mut ty = pattern.clone();
        if self.is_open(&mut ty, infer) {
            return Ok(Type::Unknown);
        }
        self.make_concrete(&mut ty, &infer.known())?;
        Ok(ty)
    }

    /// Whether `ty` names a parameter nothing is known of.
    fn is_open(&self, ty: &mut Type, infer: &Infer) -> bool {
        if self.bare_name(ty).is_some_and(|name| infer.is_open(name)) {
            return true;
        }
        if let Type::Array {
            size: Some(ConstValue::Variable(name)),
            ..
        } = ty
            && infer.is_open(*name)
        {
            return true;
        }
        if let Type::Projection { base, .. } = ty {
            return self.is_open(base, infer);
        }
        inner(ty).into_iter().any(|ty| self.is_open(ty, infer))
    }

    pub(super) fn spell_args(&self, args: &Args) -> String {
        let spelled: Vec<_> = args.iter().map(|arg| self.spell_arg(arg)).collect();
        format!("<{}>", spelled.join(", "))
    }

    fn spell_arg(&self, arg: &Arg) -> String {
        match arg {
            Arg::Type(ty) => self.spell(ty),
            Arg::Const { value, .. } => spell_const(value),
        }
    }

    /// A type as a person writes it, for messages and for the names of
    /// copies.
    pub(super) fn spell(&self, ty: &Type) -> String {
        let list = |types: &[Type]| {
            let spelled: Vec<_> = types.iter().map(|ty| self.spell(ty)).collect();
            spelled.join(", ")
        };
        match ty {
            Type::Primitive(PrimitiveType::Unit) => "void".to_string(),
            Type::Primitive(PrimitiveType::String) => "String".to_string(),
            Type::Primitive(p) => format!("{p:?}").to_lowercase(),
            Type::Named {
                id,
                type_args,
                const_args,
                ..
            } => {
                let name = self
                    .registry
                    .get_type_by_id(*id)
                    .and_then(|def| def.name.as_str())
                    .unwrap_or("?");
                if type_args.is_empty() && const_args.is_empty() {
                    return name.to_string();
                }
                let args = type_args.iter().map(|ty| self.spell(ty));
                let args: Vec<_> = args.chain(const_args.iter().map(spell_const)).collect();
                format!("{name}<{}>", args.join(", "))
            }
            Type::Unresolved(name) => name.as_str().unwrap_or("?").to_string(),
            Type::Extern { name, .. } => {
                name.as_str().unwrap_or("?").trim_start_matches('$').into()
            }
            Type::Optional(ty) | Type::Nullable(ty) => format!("?{}", self.spell(ty)),
            Type::NonNull(ty) => self.spell(ty),
            Type::Reference { ty, .. } => format!("Ptr<{}>", self.spell(ty)),
            Type::Fiber(ty) => format!("Fiber<{}>", self.spell(ty)),
            Type::Vector(ty, lanes) => format!("{}x{lanes}", self.spell(ty)),
            Type::Array {
                element_type, size, ..
            } => match size {
                Some(size) => format!("[{}; {}]", self.spell(element_type), spell_const(size)),
                None => format!("List<{}>", self.spell(element_type)),
            },
            Type::Tuple(types) => format!("({})", list(types)),
            Type::Result { ok_type, err_type } => {
                format!("Result<{}, {}>", self.spell(ok_type), self.spell(err_type))
            }
            Type::Function {
                params,
                return_type,
                ..
            } => {
                let params: Vec<_> = params.iter().map(|p| self.spell(&p.ty)).collect();
                format!("({}) => {}", params.join(", "), self.spell(return_type))
            }
            Type::Any | Type::Dynamic => "Any".to_string(),
            Type::Projection { base, item } => {
                format!("{}::{}", self.spell(base), item.as_str().unwrap_or("?"))
            }
            other => format!("{other:?}"),
        }
    }
}

fn spell_const(value: &ConstValue) -> String {
    match value {
        ConstValue::Int(v) => v.to_string(),
        ConstValue::UInt(v) => v.to_string(),
        ConstValue::Bool(v) => v.to_string(),
        ConstValue::Char(v) => format!("{v:?}"),
        ConstValue::String(v) | ConstValue::Variable(v) => v.as_str().unwrap_or("?").to_string(),
        other => format!("{other:?}"),
    }
}
