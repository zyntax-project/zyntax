//! Which traits a type has, and the methods they give it.
//!
//! A bound on a type parameter names a trait, and may say what one of the
//! trait's associated types is: `I: Iterator<Item=T>`. Working out what `I`
//! is then says what `T` is too.
//!
//! An impl for a built-in type, or for every type a bound holds for, has no
//! type of the program to keep its methods with. Each one a call asks for
//! becomes a function whose first parameter is the receiver.

use super::types::{Arg, Args, Bound, Infer, Param, Subst, args_for, lookup, params_of};
use super::types::{inner, named, spelled_param};
use super::walk::array;
use super::{Function, Instantiate, Work, is_inherent, is_unknown};
use crate::CompilerResult;
use zyntax_typed_ast::type_registry::CallingConvention;
use zyntax_typed_ast::typed_ast::{
    TypedDeclaration, TypedFunction, TypedMethod, TypedNode, TypedParameter,
};
use zyntax_typed_ast::{InternedString, PrimitiveType, Type, TypeKind};

/// A method a type has from a block that is not its own.
pub(super) struct Extension {
    pub block: usize,
    pub method: usize,
    /// What the block's parameters and associated types are for the type.
    pub subst: Subst,
}

/// What looking for such a method found.
pub(super) enum Extended {
    Found(Extension),
    /// A block has one, and this is why it is not for the type.
    Refused(String),
    Missing,
}

/// Whether a built-in type has an operation a trait stands for without an
/// impl. `None` for a trait that is not asked about: the operation is
/// checked where it is used.
fn has_operation(ty: &Type, of: InternedString) -> Option<bool> {
    let primitive = match ty {
        Type::Primitive(p) => Some(*p),
        _ => None,
    };
    let number = primitive.is_some_and(|p| p.is_numeric());
    let text = primitive == Some(PrimitiveType::String);
    Some(match of.as_str()? {
        "Add" => number || text,
        "Sub" | "Mul" | "Div" | "Mod" | "Neg" => number,
        "Ord" => number || text || primitive == Some(PrimitiveType::Char),
        "BitAnd" | "BitOr" | "BitXor" | "Not" => {
            primitive.is_some_and(|p| p.is_integral() || p == PrimitiveType::Bool)
        }
        "Display" | "Debug" | "Clone" | "Drop" | "Eq" | "From" | "Into" | "MatMul" | "Index"
        | "IndexMut" => return None,
        _ => false,
    })
}

impl Instantiate {
    /// The name impl blocks for a built-in type are filed under.
    fn built_in_name(&self, ty: &Type) -> Option<InternedString> {
        let name = match ty {
            Type::Array { .. } => "List",
            Type::Fiber(_) => "Fiber",
            Type::Primitive(_) => return self.target_name(ty),
            Type::Named { .. } => {
                self.item_of(ty)?;
                "List"
            }
            _ => return None,
        };
        Some(InternedString::new_global(name))
    }

    /// The name impl blocks for `ty` are filed under, whatever it is.
    fn filed_under(&self, ty: &Type) -> Option<InternedString> {
        match ty {
            Type::Result { .. } => Some(InternedString::new_global("Result")),
            ty => self.built_in_name(ty).or_else(|| self.target_name(ty)),
        }
    }

    /// What a built-in type is applied to.
    fn parts_of(&self, ty: &Type) -> Vec<Type> {
        match ty {
            Type::Array { element_type, .. } => vec![(**element_type).clone()],
            Type::Fiber(ty) | Type::Optional(ty) => vec![(**ty).clone()],
            Type::Result { ok_type, err_type } => {
                vec![(**ok_type).clone(), (**err_type).clone()]
            }
            Type::Named { type_args, .. } => type_args.clone(),
            _ => Vec::new(),
        }
    }

    /// Whether the methods of a block are made functions of their own, which
    /// leaves nothing to build where it stands: a trait's for a built-in
    /// type. One with a method that has no receiver stays, since such a
    /// method is called by the type's name.
    pub(super) fn is_replaced(&self, index: usize) -> bool {
        let Some(block) = self.block(index) else {
            return false;
        };
        let built_in = match &block.for_type {
            Type::Array { .. } | Type::Primitive(_) => true,
            ty => self
                .bare_name(ty)
                .and_then(|name| name.as_str())
                .is_some_and(|name| {
                    matches!(name, "List" | "Fiber" | "String")
                        || PrimitiveType::from_type_name(name).is_some()
                }),
        };
        // The compiler answers for what a fiber gives itself.
        let answered = block.module.is_some()
            && self.bare_name(&block.for_type).and_then(|n| n.as_str()) == Some("Fiber");
        let received = |m: &TypedMethod| m.params.iter().any(|p| p.is_self);
        built_in
            && !answered
            && !is_inherent(block)
            && (block.module.is_some()
                || !block.type_params.is_empty()
                || block.methods.iter().all(received))
    }

    /// Make the functions of the program's own blocks for one built-in type
    /// each, so that their bodies are read whether or not they are called.
    pub(super) fn replace_own(&mut self) -> CompilerResult<()> {
        for index in 0..self.decls.len() {
            let Some(block) = self.block(index) else {
                continue;
            };
            if block.module.is_some() || !block.type_params.is_empty() || !self.is_replaced(index) {
                continue;
            }
            let mut ty = block.for_type.clone();
            if let Type::Named { type_args, .. } = &mut ty
                && type_args.is_empty()
            {
                type_args.extend(block.for_type_args.iter().cloned());
            }
            let methods = block.methods.len();
            let span = self.decls[index].span;
            let made = self.make_concrete(&mut ty, &Subst::new()).and_then(|()| {
                let subst = self.applied(index, &ty)?;
                for method in 0..methods {
                    let open = self.block(index).is_some_and(|block| {
                        let m = &block.methods[method];
                        m.body.is_none() || !m.type_params.is_empty()
                    });
                    if !open {
                        self.extension_function(index, method, &subst)?;
                    }
                }
                Ok(())
            });
            made.map_err(|e| self.refuse(true, span, e))?;
        }
        Ok(())
    }

    /// What a block's parameters and associated types are for `ty`, which
    /// is not a struct with blocks of its own. `Err` says why the block is
    /// not for it.
    fn applied(&mut self, index: usize, ty: &Type) -> Result<Subst, String> {
        let Some(block) = self.block(index) else {
            return Err(String::new());
        };
        let params = params_of(&block.type_params);
        let patterns = block.for_type_args.clone();
        let target = block.for_type.clone();
        let associated: Vec<_> = block
            .associated_types
            .iter()
            .map(|a| (a.name, a.ty.clone()))
            .collect();
        let of = block.trait_name;
        let mut infer = Infer::new(params.clone());
        if self.blankets.contains(&index) {
            self.unify(&target, ty, false, &mut infer)?;
        } else {
            for (pattern, part) in patterns.iter().zip(self.parts_of(ty)) {
                self.unify(pattern, &part, false, &mut infer)?;
            }
        }
        self.settle(&mut infer, Some(of))?;
        let mut subst = infer.finish(of.as_str().unwrap_or("?"))?;
        for (pattern, part) in patterns.iter().zip(self.parts_of(ty)) {
            let mut pattern = pattern.clone();
            self.make_concrete(&mut pattern, &subst)?;
            if !self.same(&pattern, &part) {
                return Err(String::new());
            }
        }
        self.hold(&params, &subst, of)?;
        subst.push((
            InternedString::new_global("Self"),
            Arg::Type(self.receiver_type(ty)),
        ));
        for (name, mut ty) in associated {
            self.make_concrete(&mut ty, &subst)?;
            subst.push((name, Arg::Type(ty)));
        }
        Ok(subst)
    }

    /// `ty` as a parameter that takes it is declared.
    fn receiver_type(&self, ty: &Type) -> Type {
        let list = InternedString::new_global("List");
        match (ty, self.registry.get_type_by_name(list)) {
            (Type::Array { element_type, .. }, Some(def)) => {
                let mut of = named(def.id);
                if let Type::Named { type_args, .. } = &mut of {
                    type_args.push((**element_type).clone());
                }
                of
            }
            _ => ty.clone(),
        }
    }

    /// The block `ty` has the trait `of` through, with what the block's
    /// parameters and associated types are for it.
    fn implementation(&mut self, ty: &Type, of: InternedString) -> Result<Option<Subst>, String> {
        if let Type::Named { id, .. } = ty
            && self.owner(*id)?
        {
            let own = self.owners[id].iter().find(|applied| {
                self.block(applied.block)
                    .is_some_and(|block| block.trait_name == of)
            });
            if let Some(applied) = own {
                return Ok(Some(applied.subst.clone()));
            }
        } else if let Some(name) = self.filed_under(ty) {
            for index in self.blocks.get(&name).cloned().unwrap_or_default() {
                if self.block(index).is_some_and(|b| b.trait_name == of)
                    && let Ok(subst) = self.applied(index, ty)
                {
                    return Ok(Some(subst));
                }
            }
        }
        // A block that asks for the trait it gives has no answer of its own.
        let question = (ty.clone(), of);
        if self.asking.contains(&question) {
            return Ok(None);
        }
        self.asking.push(question);
        let mut found = None;
        for index in self.blankets.clone() {
            if self.block(index).is_some_and(|b| b.trait_name == of)
                && let Ok(subst) = self.applied(index, ty)
            {
                found = Some(subst);
                break;
            }
        }
        self.asking.pop();
        Ok(found)
    }

    /// What `ty` has for the trait `of`, or why it does not have the trait.
    /// Nothing for an operation of a built-in type.
    fn asked_of(
        &mut self,
        ty: &Type,
        of: InternedString,
        param: &Param,
        what: InternedString,
    ) -> Result<Subst, String> {
        if is_unknown(ty) || matches!(ty, Type::Any) {
            return Ok(Subst::new());
        }
        if let Some(subst) = self.implementation(ty, of)? {
            return Ok(subst);
        }
        // A type laid out elsewhere has the operators its library gives it.
        let elsewhere = match ty {
            Type::Extern { .. } | Type::Vector(..) => true,
            Type::Named { id, .. } => self
                .registry
                .get_type_by_id(*id)
                .is_none_or(|def| matches!(def.kind, TypeKind::Abstract { .. } | TypeKind::Atomic)),
            _ => false,
        };
        let has = has_operation(ty, of).unwrap_or(true);
        let operator = !matches!(
            has_operation(&Type::Primitive(PrimitiveType::I64), of),
            Some(false)
        );
        if has || (elsewhere && operator) {
            return Ok(Subst::new());
        }
        let trait_name = of.as_str().unwrap_or("?");
        if !operator && !self.traits.contains(&of) {
            return Err(format!("there is no trait named '{trait_name}'"));
        }
        Err(format!(
            "type {} does not implement '{trait_name}', which '{}' asks of its type parameter \
             '{}'",
            self.spell(ty),
            what.as_str().unwrap_or("?"),
            spelled_param(param.name)
        ))
    }

    /// Learn what the bounds of the parameters known so far say of the
    /// others, and refuse a type that does not have a trait it has to.
    /// `what` declares the parameters.
    pub(super) fn settle(
        &mut self,
        infer: &mut Infer,
        what: Option<InternedString>,
    ) -> Result<(), String> {
        let what = what.unwrap_or_else(|| InternedString::new_global("impl"));
        loop {
            let open = infer.open_count();
            for (param, ty) in infer.bounded() {
                for bound in &param.bounds {
                    match bound {
                        Bound::Function(pattern) => self.unify(pattern, &ty, false, infer)?,
                        Bound::Trait { of, items } => {
                            let has = self.asked_of(&ty, *of, &param, what)?;
                            for (item, pattern) in items {
                                let Some(Arg::Type(actual)) = lookup(&has, *item) else {
                                    continue;
                                };
                                let known = self.so_far(pattern, infer)?;
                                if is_unknown(&known) || !self.same(&known, actual) {
                                    self.unify(pattern, actual, false, infer)?;
                                }
                            }
                        }
                    }
                }
            }
            if infer.open_count() == open {
                return Ok(());
            }
        }
    }

    /// Refuse arguments of `what` that do not do what its parameters ask.
    pub(super) fn hold(
        &mut self,
        params: &[Param],
        subst: &Subst,
        what: InternedString,
    ) -> Result<(), String> {
        for param in params.iter().filter(|p| !p.bounds.is_empty()) {
            let Some(Arg::Type(ty)) = lookup(subst, param.name).cloned() else {
                continue;
            };
            for bound in &param.bounds {
                let Bound::Trait { of, items } = bound else {
                    continue;
                };
                let has = self.asked_of(&ty, *of, param, what)?;
                for (item, pattern) in items {
                    let Some(Arg::Type(actual)) = lookup(&has, *item) else {
                        continue;
                    };
                    let mut wanted = pattern.clone();
                    self.make_concrete(&mut wanted, subst)?;
                    if !self.same(&wanted, actual) {
                        return Err(format!(
                            "the '{}' of type {} is {}, and '{}' asks for {}",
                            item.as_str().unwrap_or("?"),
                            self.spell(&ty),
                            self.spell(actual),
                            what.as_str().unwrap_or("?"),
                            self.spell(&wanted)
                        ));
                    }
                }
            }
        }
        Ok(())
    }

    /// Whether two types are one, however a list or an optional in them is
    /// spelled.
    fn same(&self, a: &Type, b: &Type) -> bool {
        a == b || self.plain(a) == self.plain(b)
    }

    fn plain(&self, ty: &Type) -> Type {
        let mut ty = match ty {
            Type::Named { .. } => match (self.item_of(ty), self.parts_of(ty).as_slice()) {
                (Some(element), _) => array(element, None),
                (None, [held]) if self.parts_as(ty, "Option").is_some() => {
                    Type::Optional(Box::new(held.clone()))
                }
                (None, [ok, err]) if self.parts_as(ty, "Result").is_some() => Type::Result {
                    ok_type: Box::new(ok.clone()),
                    err_type: Box::new(err.clone()),
                },
                _ => ty.clone(),
            },
            ty => ty.clone(),
        };
        for part in inner(&mut ty) {
            *part = self.plain(part);
        }
        ty
    }

    /// The type `ty` has for the associated type `item` of a trait.
    pub(super) fn associated(&mut self, ty: &Type, item: InternedString) -> Result<Type, String> {
        let has = |block: &zyntax_typed_ast::typed_ast::TypedTraitImpl| {
            block.associated_types.iter().any(|a| a.name == item)
        };
        let mut traits = Vec::new();
        if let Type::Named { id, .. } = ty
            && self.owner(*id)?
        {
            let own = self.owners[id].iter().map(|applied| applied.block);
            traits.extend(own);
        } else if let Some(name) = self.filed_under(ty) {
            traits.extend(self.blocks.get(&name).into_iter().flatten());
        }
        traits.extend(&self.blankets);
        let traits: Vec<_> = traits
            .into_iter()
            .filter_map(|index| self.block(index).filter(|b| has(b)).map(|b| b.trait_name))
            .collect();
        for of in traits {
            if let Some(subst) = self.implementation(ty, of)?
                && let Some(Arg::Type(found)) = lookup(&subst, item)
            {
                return Ok(found.clone());
            }
        }
        Err(format!(
            "type {} has no associated type '{}'",
            self.spell(ty),
            item.as_str().unwrap_or("?")
        ))
    }

    /// The method `name` of `ty` that a trait gives it through a block that
    /// is not one of a struct's own.
    pub(super) fn extension(
        &mut self,
        ty: &Type,
        name: InternedString,
    ) -> Result<Extended, String> {
        let laid_out_elsewhere = matches!(
            ty,
            Type::Any | Type::Extern { .. } | Type::Vector(..) | Type::Reference { .. }
        );
        if is_unknown(ty) || laid_out_elsewhere {
            return Ok(Extended::Missing);
        }
        let mut blocks = match self.built_in_name(ty) {
            Some(filed) => self.blocks.get(&filed).cloned().unwrap_or_default(),
            None => Vec::new(),
        };
        blocks.retain(|index| self.is_replaced(*index));
        blocks.extend(&self.blankets);
        let mut refused = None;
        for index in blocks {
            let method = self.block(index).and_then(|block| {
                let found = |m: &TypedMethod| {
                    m.name == name && m.body.is_some() && m.params.iter().any(|p| p.is_self)
                };
                block.methods.iter().position(found)
            });
            let Some(method) = method else {
                continue;
            };
            match self.applied(index, ty) {
                Ok(subst) => {
                    return Ok(Extended::Found(Extension {
                        block: index,
                        method,
                        subst,
                    }));
                }
                Err(why) if !why.is_empty() => refused = refused.or(Some(why)),
                Err(_) => {}
            }
        }
        let Some(mut why) = refused else {
            return Ok(Extended::Missing);
        };
        // What can be gone over has such methods on what goes over it.
        let gives = InternedString::new_global("into_iter");
        if name != gives
            && self
                .implementation(ty, InternedString::new_global("IntoIterator"))?
                .is_some()
        {
            why.push_str("; call it on what 'into_iter' gives");
        }
        Ok(Extended::Refused(why))
    }

    /// The function a method of a block became for `subst`, which says what
    /// `Self` and the parameters of both are. Made and queued on first use.
    pub(super) fn extension_function(
        &mut self,
        block: usize,
        method: usize,
        subst: &Subst,
    ) -> Result<InternedString, String> {
        let Some(source) = self.block(block) else {
            return Err("a method has no block".to_string());
        };
        let module = source.module;
        let of = source.trait_name;
        let span = self.decls[block].span;
        let m = source.methods[method].clone();
        let own = params_of(&m.type_params);
        let receiver = Param::open(InternedString::new_global("Self"));
        let this = args_for(std::slice::from_ref(&receiver), subst);
        let with = args_for(&own, subst);
        let mut args: Args = this.clone();
        args.extend(with.iter().cloned());
        let key = (block, method, args);
        if let Some(made) = self.extensions.get(&key) {
            return Ok(*made);
        }

        let Some(Arg::Type(this)) = this.first() else {
            return Err("a method has no receiver".to_string());
        };
        let text = |name: InternedString| name.as_str().unwrap_or_default();
        let mut spelled = format!("{}${}${}", self.spell(this), text(of), text(m.name));
        if !with.is_empty() {
            spelled.push_str(&self.spell_args(&with));
        }
        self.within_reason(m.name, &spelled, &key.2)?;
        while self
            .functions
            .contains_key(&InternedString::new_global(&spelled))
        {
            spelled.push('\'');
        }
        let made = InternedString::new_global(&spelled);
        self.extensions.insert(key, made);

        let this = this.clone();
        let mut params = Vec::with_capacity(m.params.len());
        for p in m.params {
            let mut ty = if p.is_self { this.clone() } else { p.ty };
            self.make_stated(&mut ty, subst, module.is_none())?;
            params.push(TypedParameter {
                name: p.name,
                ty,
                mutability: p.mutability,
                kind: p.kind,
                default_value: p.default_value,
                attributes: p.attributes,
                ownership: p.ownership,
                span: p.span,
            });
        }
        let mut result = m.return_type;
        self.make_stated(&mut result, subst, module.is_none())?;
        let known = Function {
            decl: self.decls.len(),
            params: params.iter().map(|p| (p.name, p.ty.clone())).collect(),
            result: result.clone(),
            type_params: Vec::new(),
            settled: true,
            untyped: false,
        };
        let function = TypedFunction {
            name: made,
            annotations: m.annotations,
            effects: Vec::new(),
            with_handlers: Vec::new(),
            type_params: Vec::new(),
            params,
            return_type: result,
            body: m.body,
            visibility: m.visibility,
            is_async: m.is_async,
            is_fiber: false,
            is_pure: false,
            is_external: false,
            calling_convention: CallingConvention::Default,
            link_name: None,
            module,
        };
        self.queue.push_back(Work::Function {
            decl: known.decl,
            subst: subst.clone(),
        });
        self.decls.push(TypedNode::new(
            TypedDeclaration::Function(function),
            Type::Never,
            span,
        ));
        self.functions.insert(made, known);
        Ok(made)
    }
}
