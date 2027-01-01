//! Function values: lambdas, the environments they capture, and calls
//! through a value. [`crate::closure_calls`] describes the value itself.

use super::*;
use crate::closure_calls::{self, MadeEnvironment, MadeValue};
use crate::hir::{BinaryOp, HirFunctionType, ParamAttributes, ParamOwnership};
use zyntax_typed_ast::type_registry::{AsyncKind, CallingConvention, ParamInfo};
use zyntax_typed_ast::typed_ast::{TypedLambda, TypedLambdaBody};
use zyntax_typed_ast::{NullabilityKind, PrimitiveType};

/// What a call through a value takes and gives, as declared.
pub(super) struct ValueCall {
    pub params: Vec<Type>,
    pub result: Type,
}

fn unit() -> Type {
    Type::Primitive(PrimitiveType::Unit)
}

fn function_type(params: Vec<Type>, return_type: Type) -> Type {
    Type::Function {
        params: params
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
            .collect(),
        return_type: Box::new(return_type),
        is_varargs: false,
        has_named_params: false,
        has_default_params: false,
        async_kind: AsyncKind::Sync,
        calling_convention: CallingConvention::Default,
        nullability: NullabilityKind::NonNull,
    }
}

fn refused(message: impl Into<String>) -> crate::CompilerError {
    crate::CompilerError::Lowering(message.into())
}

fn spelled(name: InternedString) -> String {
    name.resolve_global().unwrap_or_default()
}

impl SsaBuilder {
    /// Give a function value that reads locals of the function it is
    /// written in an environment. Off for a language that builds its own
    /// closures and hands plain code addresses around.
    pub fn with_function_environments(mut self, on: bool) -> Self {
        self.function_environments = on;
        self
    }

    pub(super) fn value_type(&self, value: HirId) -> Option<HirType> {
        self.function.values.get(&value).map(|v| v.ty.clone())
    }

    /// Whether `name` is bound in this function, here or on the way here.
    pub(super) fn is_local(&self, name: InternedString) -> bool {
        !self.ended_bindings.contains(&name)
            && (self.stack_slots.contains_key(&name)
                || self.var_types.contains_key(&name)
                || self.let_names.contains(&name)
                || self.variable_writes.values().any(|w| w.contains(&name)))
    }

    /// Whether `name` is a local that holds a function, which a call of
    /// the name reaches ahead of any function declared with it.
    pub(super) fn holds_function(&self, name: InternedString) -> bool {
        self.function_environments
            && matches!(self.var_types.get(&name), Some(HirType::Function(_)))
            && self.is_local(name)
    }

    /// The type of the declared function `name` as a value.
    pub(super) fn declared_function_type(&self, name: InternedString) -> Option<Type> {
        if !self.function_environments || self.fiber_fn_names.contains(&name) {
            return None;
        }
        let params = self.function_param_types.get(&name)?.clone();
        let result = self.function_return_types.get(&name)?.clone();
        Some(function_type(params, result))
    }

    /// Translate `expr` where a value of type `ty` is wanted. A lambda
    /// takes the types of its parameters and result from it.
    pub(super) fn translate_wanted(
        &mut self,
        block: &mut HirId,
        expr: &TypedNode<TypedExpression>,
        ty: Option<&Type>,
    ) -> CompilerResult<HirId> {
        let saved = self.expected_fn_ty.take();
        self.expect_function(expr, ty);
        let value = self.translate_operand(block, expr);
        self.expected_fn_ty = saved;
        value
    }

    /// The declared result of this function, when it is a function.
    pub(super) fn declared_result_function(&self) -> Option<Type> {
        self.original_return_type
            .as_ref()
            .filter(|ty| matches!(ty, Type::Function { .. }))
            .cloned()
    }

    /// Record that `expr` is translated next, for a place of type `ty`.
    pub(super) fn expect_function(&mut self, expr: &TypedNode<TypedExpression>, ty: Option<&Type>) {
        self.expected_fn_ty = match ty {
            Some(ty @ Type::Function { .. }) if matches!(expr.node, TypedExpression::Lambda(_)) => {
                Some(ty.clone())
            }
            _ => None,
        };
    }

    /// Refuse a function put where one that is called differently is
    /// declared: the caller would pass and read the wrong registers.
    pub(super) fn check_function(&self, value: HirId, declared: &Type) -> CompilerResult<()> {
        if !self.function_environments || !matches!(declared, Type::Function { .. }) {
            return Ok(());
        }
        let (HirType::Function(want), Some(HirType::Function(got))) =
            (self.convert_type(declared), self.value_type(value))
        else {
            return Ok(());
        };
        if want.params.len() != got.params.len() {
            return Err(refused(format!(
                "a function that takes {} argument(s) is given where one that takes {} is declared",
                got.params.len(),
                want.params.len()
            )));
        }
        let alike = |a: &HirType, b: &HirType| a == b || Self::scalar_of(a) == Self::scalar_of(b);
        if let Some(i) = (0..want.params.len()).find(|&i| !alike(&want.params[i], &got.params[i])) {
            return Err(refused(format!(
                "a function is given whose argument {} has another type than the one declared",
                i + 1
            )));
        }
        let result = |f: &HirFunctionType| f.returns.first().cloned().unwrap_or(HirType::Void);
        let (wanted, given) = (result(&want), result(&got));
        // A caller that wants no result leaves one register unread.
        let left_unread = wanted == HirType::Void && Self::scalar_of(&given).is_some();
        if !left_unread && !alike(&wanted, &given) {
            return Err(refused(
                "a function is given whose result has another type than the one declared",
            ));
        }
        Ok(())
    }

    /// How a value of `ty` travels in a call, apart from its signedness.
    /// `None` for a value passed by its address.
    fn scalar_of(ty: &HirType) -> Option<(bool, u32)> {
        match ty {
            HirType::Bool => Some((false, 1)),
            HirType::Void => Some((false, 0)),
            other => Self::scalar_class(other).map(|(float, width, _)| (float, width)),
        }
    }

    /// `value` at the width of `ty`. A float where an integer is wanted
    /// is refused: `what` names the place in the message.
    fn as_scalar(
        &mut self,
        block: HirId,
        value: HirId,
        ty: &HirType,
        what: &str,
    ) -> CompilerResult<HirId> {
        let from = self.value_type(value).and_then(|t| Self::scalar_class(&t));
        if let (Some((true, ..)), Some((false, ..))) = (from, Self::scalar_class(ty)) {
            return Err(refused(format!(
                "{what} is a float where an integer is declared; convert it, or declare the \
                 function's type with a float"
            )));
        }
        Ok(self.coerce_scalar_to(block, value, ty))
    }

    /// What the call of `callee`, whose value is `value`, takes and
    /// gives. `None` for a bare code address, which says neither.
    pub(super) fn call_through_value(
        &self,
        callee: &TypedNode<TypedExpression>,
        value: HirId,
        arguments: usize,
    ) -> CompilerResult<Option<ValueCall>> {
        if !self.function_environments {
            return Ok(None);
        }
        let named = match &callee.node {
            TypedExpression::Variable(name) => format!("'{}'", spelled(*name)),
            _ => "the value called".to_string(),
        };
        let shape = match self.value_type(value) {
            Some(HirType::Function(shape)) => shape,
            Some(HirType::USize | HirType::Ptr(_)) => return Ok(None),
            _ => {
                return Err(refused(format!(
                    "{named} is not known to be a function, so it cannot be called; declare its \
                     type as a function type"
                )));
            }
        };
        if shape.params.len() != arguments {
            return Err(refused(format!(
                "{named} takes {} argument(s) and is called with {arguments}",
                shape.params.len()
            )));
        }
        let typed = self
            .function_value_types
            .get(&value)
            .cloned()
            .unwrap_or_else(|| self.resolve_expr_type(callee));
        Ok(Some(match typed {
            Type::Function {
                params,
                return_type,
                ..
            } if params.len() == arguments => ValueCall {
                params: params.into_iter().map(|p| p.ty).collect(),
                result: *return_type,
            },
            _ => ValueCall {
                params: shape
                    .params
                    .iter()
                    .map(|ty| self.hir_type_to_typed_ast_type(ty))
                    .collect(),
                result: shape
                    .returns
                    .first()
                    .map_or_else(unit, |ty| self.hir_type_to_typed_ast_type(ty)),
            },
        }))
    }

    /// Argument `index` of a call through a value, as its parameter.
    pub(super) fn argument_through_value(
        &mut self,
        block: HirId,
        value: HirId,
        index: usize,
        declared: &Type,
    ) -> CompilerResult<HirId> {
        self.check_function(value, declared)?;
        let ty = self.convert_type(declared);
        self.as_scalar(block, value, &ty, &format!("argument {}", index + 1))
    }

    /// Refuse to hand the runtime a function with an environment: it calls
    /// the address it is given. `name` is what the call names, which is
    /// the runtime's when no body is declared for it.
    pub(super) fn check_symbol_arguments(
        &self,
        callee: &crate::hir::HirCallable,
        name: Option<InternedString>,
        args: &[HirId],
    ) -> CompilerResult<()> {
        let has_environment = |v: &HirId| {
            self.made_functions
                .get(v)
                .is_some_and(|made| made.environment.is_some())
        };
        let outside = match callee {
            crate::hir::HirCallable::Symbol(symbol) => Some(symbol.clone()),
            // A method's body is declared in its block, not under its name.
            crate::hir::HirCallable::Function(_) => name
                .filter(|name| !self.body_fn_names.contains(name))
                .map(spelled)
                .filter(|name| !name.contains('$')),
            _ => None,
        };
        match outside {
            Some(symbol)
                if args.iter().any(|v| {
                    matches!(self.value_type(*v), Some(HirType::Function(f))
                        if f.returns.first().is_some_and(crate::abi::returns_through_destination))
                }) =>
            {
                Err(refused(format!(
                    "a function whose result is a structure or an optional is passed to \
                     '{symbol}', which cannot receive one from a function it is given"
                )))
            }
            Some(symbol) if args.iter().any(has_environment) => Err(refused(format!(
                "a function that reads locals of the function it is written in is passed to \
                 '{symbol}', which takes a plain function; pass what it reads as arguments"
            ))),
            _ => Ok(()),
        }
    }

    /// Refuse to write a captured variable: a lambda holds the value the
    /// local had where the lambda was made, not the local.
    pub(super) fn check_captured_write(&self, name: InternedString) -> CompilerResult<()> {
        if !self.captured.contains(&name) {
            return Ok(());
        }
        Err(refused(format!(
            "'{}' belongs to the function around this one, which holds a copy of it here; \
             assigning to the copy would not change the original",
            spelled(name)
        )))
    }

    /// Give every call through a function value the form it needs, and
    /// take on the functions that adds.
    pub(super) fn resolve_function_calls(&mut self) {
        if !self.function_environments {
            return;
        }
        closure_calls::resolve_calls(
            &mut self.function,
            &self.made_functions,
            &mut closure_calls::Callers::default(),
            &mut self.closure_functions,
        );
    }

    /// A builder for a function written inside this one: the module's
    /// tables, and none of this function's state.
    fn nested(&self, function: HirFunction) -> Self {
        let entry = function.entry_block;
        let mut nested = Self::with_builtin_registry(
            function,
            Arc::clone(&self.type_registry),
            Arc::clone(&self.arena),
            Arc::clone(&self.function_symbols),
            Arc::clone(&self.builtin_registry),
        );
        nested.module_globals = self.module_globals.clone();
        nested.extern_link_names = Arc::clone(&self.extern_link_names);
        nested.function_default_params = Arc::clone(&self.function_default_params);
        nested.function_return_types = Arc::clone(&self.function_return_types);
        nested.function_param_types = Arc::clone(&self.function_param_types);
        nested.fiber_fn_names = Arc::clone(&self.fiber_fn_names);
        nested.body_fn_names = Arc::clone(&self.body_fn_names);
        nested.function_environments = self.function_environments;
        // Names of nested statement lists stay apart from this one's.
        nested.nested_splits = self.nested_splits;
        nested.definitions.insert(entry, IdMap::default());
        nested.sealed_blocks.insert(entry);
        nested
    }

    /// Bind `name` in the entry block of a function under construction.
    fn bind_at_entry(&mut self, name: InternedString, value: HirId, ty: HirType, typed: Type) {
        let entry = self.function.entry_block;
        self.var_types.insert(name, ty);
        self.var_typed_ast_types.insert(name, typed);
        self.write_variable(name, entry, value);
    }

    /// Lower a lambda to a function of its own and make its value here.
    ///
    /// Its types come from `lambda_ty` when that is a function type, else
    /// from the place the value goes to. Left undeclared, a parameter is
    /// a machine word and the result has the type of the body's value.
    pub(super) fn translate_closure(
        &mut self,
        block_id: HirId,
        lambda: &TypedLambda,
        lambda_ty: &Type,
    ) -> CompilerResult<HirId> {
        let wanted = self.expected_fn_ty.take();
        let declared = match lambda_ty {
            Type::Function { .. } => Some(lambda_ty.clone()),
            _ => wanted,
        };
        let (declared_params, declared_result) = match declared {
            Some(Type::Function {
                params,
                return_type,
                ..
            }) => {
                if params.len() != lambda.params.len() {
                    return Err(refused(format!(
                        "a function of {} parameter(s) is written where one of {} is declared",
                        lambda.params.len(),
                        params.len()
                    )));
                }
                let params: Vec<Type> = params.into_iter().map(|p| p.ty).collect();
                (Some(params), Some(*return_type))
            }
            _ => (None, None),
        };
        let declared_result = declared_result.or_else(|| match &lambda.body {
            TypedLambdaBody::Block(block) => Some(crate::return_infer::infer_from_body("", block))
                .filter(crate::return_infer::is_statically_settled),
            TypedLambdaBody::Expression(_) => None,
        });
        let param_types: Vec<Type> = lambda
            .params
            .iter()
            .enumerate()
            .map(|(i, param)| {
                param
                    .ty
                    .clone()
                    .or_else(|| declared_params.as_ref().map(|types| types[i].clone()))
                    .unwrap_or(Type::Primitive(PrimitiveType::I64))
            })
            .collect();

        let signature = HirFunctionSignature {
            params: lambda
                .params
                .iter()
                .zip(&param_types)
                .map(|(param, ty)| HirParam {
                    id: HirId::new(),
                    name: param.name,
                    ty: self.convert_type(ty),
                    attributes: ParamAttributes::default(),
                    ownership: ParamOwnership::default(),
                })
                .collect(),
            returns: vec![],
            type_params: vec![],
            const_params: vec![],
            lifetime_params: vec![],
            is_variadic: false,
            is_async: false,
            is_fiber: false,
            effects: vec![],
            is_pure: false,
        };
        let id = HirId::new();
        let name = InternedString::new_global(&format!("__lambda_{}", id.as_u32()));
        let mut function = HirFunction::new(name, signature);
        function.id = id;
        let mut inner = self.nested(function);
        inner.result_follows_body = true;

        // The locals of this function the body names. Constants are
        // copied; the rest get a value the environment supplies.
        let mut names: IndexMap<InternedString, ()> = IndexMap::new();
        zyntax_typed_ast::names::for_each_name_in_lambda(lambda, &mut |name| {
            names.insert(name, ());
        });
        let mut supplied: Vec<(HirId, HirId, InternedString)> = Vec::new();
        for name in names.into_keys() {
            if lambda.params.iter().any(|p| p.name == name) || !self.is_local(name) {
                continue;
            }
            let outer = match self.stack_slots.get(&name).copied() {
                Some(slot) => {
                    let ty = self.var_types.get(&name).cloned().unwrap_or(HirType::I64);
                    self.emit_load(block_id, slot, ty)
                }
                None => self.read_variable(name, block_id),
            };
            let outer = self.shared_header(block_id, outer);
            let Some(value) = self.function.values.get(&outer).cloned() else {
                continue;
            };
            let typed = self
                .var_typed_ast_types
                .get(&name)
                .cloned()
                .unwrap_or_else(|| self.hir_type_to_typed_ast_type(&value.ty));
            let copy = match &value.kind {
                HirValueKind::Undef => continue,
                HirValueKind::Constant(_) | HirValueKind::Global(_) => {
                    inner.create_value(value.ty.clone(), value.kind.clone())
                }
                HirValueKind::Parameter(_) | HirValueKind::Instruction => {
                    if value.ty == HirType::Void {
                        continue;
                    }
                    let copy = inner.create_value(value.ty.clone(), HirValueKind::Instruction);
                    supplied.push((outer, copy, name));
                    copy
                }
            };
            inner.bind_at_entry(name, copy, value.ty, typed);
            inner.captured.insert(name);
        }
        for (index, param) in inner.function.signature.params.clone().iter().enumerate() {
            let value = inner.create_value(param.ty.clone(), HirValueKind::Parameter(index as u32));
            let typed = param_types[index].clone();
            inner.bind_at_entry(param.name, value, param.ty.clone(), typed);
        }

        let result = inner.lower_lambda_body(lambda, declared_result)?;
        inner.settle_lambda_returns(&result)?;
        inner.finish_body();
        let result_ty = self.convert_type(&result);
        inner.function.signature.returns = if result_ty == HirType::Void {
            vec![]
        } else {
            vec![result_ty]
        };
        let typed = function_type(param_types, result);
        let value_ty = HirType::Function(Box::new(HirFunctionType {
            params: inner
                .function
                .signature
                .params
                .iter()
                .map(|p| p.ty.clone())
                .collect(),
            returns: inner.function.signature.returns.clone(),
            lifetime_params: vec![],
            is_variadic: false,
        }));

        let mut read: IdHashSet<HirId> = IdHashSet::default();
        for block in inner.function.blocks.values() {
            for phi in &block.phis {
                read.extend(phi.incoming.iter().map(|(v, _)| *v));
            }
            for inst in &block.instructions {
                inst.for_each_operand(|v| {
                    read.insert(v);
                });
            }
            block.terminator.for_each_operand(|v| {
                read.insert(v);
            });
        }
        supplied.retain(|(_, copy, _)| read.contains(copy));
        if let Some((_, _, name)) = supplied.first()
            && !self.function_environments
        {
            return Err(refused(format!(
                "a nested function reads '{}' of the function around it, and this language keeps \
                 no environment for one",
                spelled(*name)
            )));
        }

        let value = if supplied.is_empty() {
            self.emit_function_address(block_id, id, value_ty)
        } else {
            let captured: Vec<(HirId, HirId)> = supplied
                .iter()
                .map(|(outer, copy, _)| (*outer, *copy))
                .collect();
            self.emit_environment(block_id, &mut inner.function, &captured, value_ty)
        };
        self.function_value_types.insert(value, typed);
        self.nested_splits = inner.nested_splits;
        self.closure_functions.push(inner.function);
        self.closure_functions.append(&mut inner.closure_functions);
        self.string_globals.append(&mut inner.string_globals);
        self.nested_with_scopes
            .append(&mut inner.nested_with_scopes);
        Ok(value)
    }

    /// The address of the list `value` is, when it is one a call gave by
    /// its header. A copied header would not see the list change.
    pub(super) fn shared_header(&mut self, block: HirId, value: HirId) -> HirId {
        let value = self.outlive_frame(block, value);
        match self.value_type(value) {
            Some(ty @ HirType::Struct(_)) if crate::ssa::is_list_header(&ty) => {
                self.emit_cast(block, CastOp::Bitcast, value, HirType::Ptr(Arc::new(ty)))
            }
            _ => value,
        }
    }

    /// The address of a function that takes no environment, as a `ty`.
    pub(super) fn emit_function_address(
        &mut self,
        block: HirId,
        function: HirId,
        ty: HirType,
    ) -> HirId {
        let result = self.create_value(ty.clone(), HirValueKind::Instruction);
        self.add_instruction(
            block,
            HirInstruction::CreateClosure {
                result,
                closure_ty: ty,
                function,
                captures: vec![],
            },
        );
        result
    }

    /// Give `code` an environment ahead of its parameters, holding each
    /// (value here, its copy in `code`) of `captured`, and make the
    /// function value of it.
    ///
    /// The environment is on the heap because the value may be returned
    /// or stored. One whose value never leaves this function is freed
    /// with the function's other allocations.
    fn emit_environment(
        &mut self,
        block: HirId,
        code: &mut HirFunction,
        captured: &[(HirId, HirId)],
        ty: HirType,
    ) -> HirId {
        let word = crate::target_pointer_size();
        let mut size = word;
        let fields: Vec<(HirId, HirId, HirType, usize)> = captured
            .iter()
            .map(|(outer, copy)| {
                let ty = code.values[copy].ty.clone();
                let align = crate::value_layout::align_of_hir_ty(&ty).max(1);
                let offset = size.next_multiple_of(align);
                size = offset + crate::value_layout::size_of_hir_ty(&ty);
                (*outer, *copy, ty, offset)
            })
            .collect();

        // The code's side: one more parameter, and a load per capture.
        for value in code.values.values_mut() {
            if let HirValueKind::Parameter(index) = &mut value.kind {
                *index += 1;
            }
        }
        let environment = code.create_value(
            closure_calls::environment_type(),
            HirValueKind::Parameter(0),
        );
        code.signature.params.insert(
            0,
            HirParam {
                id: HirId::new(),
                name: InternedString::new_global("__environment"),
                ty: closure_calls::environment_type(),
                attributes: ParamAttributes::default(),
                ownership: ParamOwnership::default(),
            },
        );
        let mut loads = Vec::with_capacity(fields.len() * 2);
        for (_, copy, ty, offset) in &fields {
            let bytes = code.create_value(
                HirType::I64,
                HirValueKind::Constant(HirConstant::I64(*offset as i64)),
            );
            let field = code.create_value(
                HirType::Ptr(Arc::new(ty.clone())),
                HirValueKind::Instruction,
            );
            loads.push(HirInstruction::GetElementPtr {
                result: field,
                ty: HirType::U8,
                ptr: environment,
                indices: vec![bytes],
            });
            loads.push(HirInstruction::Load {
                result: *copy,
                ty: ty.clone(),
                ptr: field,
                align: crate::value_layout::align_of_hir_ty(ty) as u32,
                volatile: false,
            });
        }
        let entry = code.entry_block;
        code.blocks[&entry].instructions.splice(0..0, loads);

        // This side: the block, filled in, and its address as a value.
        let size = self.i64_const(size.next_multiple_of(word) as i64);
        let pointer = self.emit_intrinsic(
            block,
            crate::hir::Intrinsic::Malloc,
            vec![size],
            &closure_calls::environment_type(),
        );
        let entry = match code.signature.returns.first() {
            Some(returned) if crate::abi::returns_through_destination(returned) => {
                let params: Vec<HirType> = code.signature.params[1..]
                    .iter()
                    .map(|p| p.ty.clone())
                    .collect();
                let entry = closure_calls::storing_entry(
                    code.id,
                    Some(closure_calls::environment_type()),
                    &params,
                    returned,
                );
                let id = entry.id;
                self.closure_functions.push(entry);
                id
            }
            _ => code.id,
        };
        let address = self.emit_function_address(block, entry, HirType::USize);
        self.emit_store(block, pointer, address);
        for (outer, _, ty, offset) in fields {
            let bytes = self.i64_const(offset as i64);
            let field = self.emit_byte_gep(block, pointer, bytes, ty);
            self.emit_store(block, field, outer);
        }
        let word = self.emit_cast(block, CastOp::PtrToInt, pointer, HirType::I64);
        let bit = self.i64_const(closure_calls::environment_bit());
        let marked = self.emit_bin(block, BinaryOp::Or, &HirType::I64, word, bit);
        let value = self.emit_cast(block, CastOp::IntToPtr, marked, ty);
        self.made_functions.insert(
            value,
            MadeValue {
                code: code.id,
                environment: Some(MadeEnvironment {
                    pointer,
                    word,
                    marked,
                }),
            },
        );
        value
    }

    pub(super) fn emit_cast(
        &mut self,
        block: HirId,
        op: CastOp,
        operand: HirId,
        ty: HirType,
    ) -> HirId {
        let result = self.create_value(ty.clone(), HirValueKind::Instruction);
        self.add_instruction(
            block,
            HirInstruction::Cast {
                op,
                result,
                ty,
                operand,
            },
        );
        result
    }

    /// Lower the body of `lambda`, whose function this builds, and give
    /// the type of its result. The value of the body's last expression is
    /// the result.
    fn lower_lambda_body(
        &mut self,
        lambda: &TypedLambda,
        declared: Option<Type>,
    ) -> CompilerResult<Type> {
        self.original_return_type = declared.clone();
        let entry = self.function.entry_block;
        let (statements, tail): (&[TypedNode<TypedStatement>], _) = match &lambda.body {
            TypedLambdaBody::Expression(expr) => (&[][..], Some(&**expr)),
            TypedLambdaBody::Block(block) => match block.statements.split_last() {
                Some((last, before)) => match &last.node {
                    TypedStatement::Expression(expr) => (before, Some(&**expr)),
                    TypedStatement::Return(Some(expr)) => (before, Some(&**expr)),
                    _ => (&block.statements[..], None),
                },
                None => (&[][..], None),
            },
        };
        let mut at = self.lower_nested_statements(entry, statements)?;
        if let Some(moved) = self.continuation_block.take() {
            at = moved;
        }

        let Some(expr) = tail else {
            let end = &self.function.blocks[&at];
            let falls_out = matches!(end.terminator, HirTerminator::Unreachable)
                && (at == entry || !end.predecessors.is_empty());
            let result = declared.unwrap_or_else(unit);
            if falls_out {
                if self.convert_type(&result) != HirType::Void {
                    return Err(refused(
                        "a nested function ends without a value on some path, and a result is \
                         declared for it",
                    ));
                }
                self.end_lambda(at, vec![]);
            }
            return Ok(result);
        };

        self.expected_ty = declared.as_ref().and_then(Self::enum_context);
        let value = self.translate_wanted(&mut at, expr, declared.as_ref())?;
        if expr.ty == Type::Never {
            return Ok(declared.unwrap_or_else(unit));
        }
        let given = self.value_type(value).unwrap_or(HirType::Void);
        let Some(declared) = declared else {
            if given == HirType::Void {
                self.end_lambda(at, vec![]);
                return Ok(unit());
            }
            self.end_lambda(at, vec![value]);
            // The registered spelling of a named type, where the value's
            // expression has one, so a method on the result resolves.
            let typed = self
                .function_value_types
                .get(&value)
                .cloned()
                .unwrap_or_else(|| self.resolve_expr_type(expr));
            return Ok(if self.convert_type(&typed) == given {
                typed
            } else {
                self.hir_type_to_typed_ast_type(&given)
            });
        };
        let result_ty = self.convert_type(&declared);
        if result_ty == HirType::Void {
            self.end_lambda(at, vec![]);
            return Ok(declared);
        }
        if given == HirType::Void {
            return Err(refused(
                "the body of a nested function gives no value, and a result is declared for it",
            ));
        }
        self.check_function(value, &declared)?;
        let value = self.meet_declared_return(at, value, expr)?;
        let value = self.as_scalar(at, value, &result_ty, "the result of a nested function")?;
        self.end_lambda(at, vec![value]);
        Ok(declared)
    }

    /// Give what every return of a lambda carries the type of its result.
    /// A return ahead of the last expression is lowered before that type is
    /// known.
    fn settle_lambda_returns(&mut self, result: &Type) -> CompilerResult<()> {
        if matches!(result, Type::Result { .. } | Type::Optional(_)) {
            return Ok(());
        }
        let want = self.convert_type(result);
        let returns: Vec<(HirId, Option<HirId>)> = self
            .function
            .blocks
            .iter()
            .filter_map(|(id, block)| match &block.terminator {
                HirTerminator::Return { values } => Some((*id, values.first().copied())),
                _ => None,
            })
            .collect();
        for (block, value) in returns {
            let given = value.and_then(|v| self.value_type(v));
            match (value, given) {
                (None, _) if want == HirType::Void => {}
                (Some(_), _) if want == HirType::Void => self.end_lambda(block, vec![]),
                (Some(_), None) => {}
                (Some(_), Some(given)) if given == want => {}
                (Some(value), Some(given)) if given != HirType::Void => {
                    let address = |ty: &HirType| {
                        matches!(ty, HirType::Ptr(_) | HirType::USize | HirType::ISize)
                    };
                    let opaque = address(&given) || address(&want);
                    let one = Self::scalar_class(&given).is_some();
                    if !opaque && one != Self::scalar_class(&want).is_some() {
                        return Err(refused(
                            "a nested function returns values of different types",
                        ));
                    }
                    let what = "the result of a nested function";
                    let value = self.as_scalar(block, value, &want, what)?;
                    self.end_lambda(block, vec![value]);
                }
                _ => {
                    return Err(refused(
                        "a nested function returns a value on some paths and none on others",
                    ));
                }
            }
        }
        Ok(())
    }

    fn end_lambda(&mut self, block: HirId, values: Vec<HirId>) {
        self.function.blocks[&block].terminator = HirTerminator::Return { values };
        self.term_dirty.push(block);
    }
}
