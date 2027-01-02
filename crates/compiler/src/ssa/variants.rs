//! Building enum values, and the few whole-value operations on them.
//!
//! An enum value is built at the type its context declares when there is
//! one, so both sides of a boundary agree on its layout. Without a
//! context the type comes from the payload, and a type parameter the
//! payload does not settle is an error.

use super::patterns::{Variant, named_type, refuse, text};
use super::*;
use crate::hir::HirUnionType;
use zyntax_typed_ast::Span;
use zyntax_typed_ast::type_registry::{TypeKind, VariantFields};

type Expr = TypedNode<TypedExpression>;

/// A use of `owner::variant`, with the arguments when it is called.
pub(super) struct VariantUse<'a> {
    pub(super) owner: &'a str,
    pub(super) variant: &'a str,
    pub(super) args: &'a [Expr],
    /// Whether some argument is given by name.
    pub(super) named: bool,
    pub(super) span: Span,
}

impl SsaBuilder {
    /// The type an expression is evaluated into, when it can decide how
    /// an enum value or a tuple is built.
    pub(super) fn enum_context(ty: &Type) -> Option<Type> {
        matches!(
            ty,
            Type::Optional(_)
                | Type::Result { .. }
                | Type::Tuple(_)
                | Type::Named { .. }
                | Type::Unresolved(_)
        )
        .then(|| ty.clone())
    }

    /// Evaluate `expr` into a place declared `declared`, as a value of
    /// exactly that type.
    pub(super) fn translate_into(
        &mut self,
        block: &mut HirId,
        expr: &Expr,
        declared: &Type,
    ) -> CompilerResult<HirId> {
        let value = self.under_declared(Some(declared), |this| this.translate_operand(block, expr));
        let value = self.coerce_for_transfer(*block, value?, expr, declared);
        let lowered = self.component_type(declared);
        self.refuse_unfit_literal(expr, &lowered)?;
        let value = self.hold_at(*block, value, &lowered);
        let value = self.read_aggregate(*block, value, &lowered);
        let actual = self.hir_type_of(value);
        if !Self::held_alike(&actual, &lowered) {
            let found = self.type_from_value(&Type::Any, &actual);
            return Err(refuse(
                expr.span,
                format_args!(
                    "a value of type {} cannot be held where {} is declared",
                    self.type_text(&found),
                    self.type_text(declared)
                ),
            ));
        }
        Ok(value)
    }

    /// Translate with what a literal takes from `declared`: the variant
    /// types, and the element type and storage of a list.
    pub(super) fn under_declared<R>(
        &mut self,
        declared: Option<&Type>,
        translate: impl FnOnce(&mut Self) -> R,
    ) -> R {
        self.expected_ty = declared.and_then(Self::enum_context);
        let Some(declared) = declared else {
            return translate(self);
        };
        let elem = self.declared_element_type(declared);
        let growable = self.declares_list(declared);
        let saved_elem = std::mem::replace(&mut self.expected_elem_ty, elem);
        let saved_growable = std::mem::replace(&mut self.expected_growable, growable);
        let translated = translate(self);
        self.expected_elem_ty = saved_elem;
        self.expected_growable = saved_growable;
        translated
    }

    /// The aggregate itself where `value` is its address: a literal
    /// stands for the place it was built in.
    pub(super) fn read_aggregate(&mut self, block: HirId, value: HirId, wanted: &HirType) -> HirId {
        let is_address = matches!(
            (self.hir_type_of(value), wanted),
            (HirType::Ptr(held), HirType::Struct(_)) if *held == *wanted
        );
        if !is_address {
            return value;
        }
        let read = self.create_value(wanted.clone(), HirValueKind::Instruction);
        self.add_instruction(
            block,
            HirInstruction::Load {
                result: read,
                ty: wanted.clone(),
                ptr: value,
                align: 8,
                volatile: false,
            },
        );
        read
    }

    /// The payload of `union`, which holds its variant at `index`.
    pub(super) fn read_variant(
        &mut self,
        block: HirId,
        union: HirId,
        variant: &crate::hir::HirUnionVariant,
        index: usize,
    ) -> HirId {
        let ty = variant.ty.clone();
        if ty == HirType::Void {
            return self.create_undef(ty);
        }
        let payload = self.create_value(ty.clone(), HirValueKind::Instruction);
        self.add_instruction(
            block,
            HirInstruction::ExtractUnionValue {
                result: payload,
                ty,
                union_val: union,
                variant_index: index as u32,
            },
        );
        payload
    }

    /// Whether a value of type `actual` can stand where `wanted` is laid
    /// out. Pointers differ in what the frontend knew of the pointee,
    /// and integers of one width in how they are read.
    pub(super) fn held_alike(actual: &HirType, wanted: &HirType) -> bool {
        let width = |ty| Self::int_type_width_and_sign(ty).map(|(width, _)| width);
        actual == wanted
            || *wanted == HirType::Void
            || matches!((actual, wanted), (HirType::Ptr(_), HirType::Ptr(_)))
            || width(actual).is_some_and(|w| width(wanted) == Some(w))
    }

    /// Build a value of `Option` or `Result`. `result_ty` is the type the
    /// context gives it, or one that says nothing.
    pub fn translate_enum_constructor(
        &mut self,
        block_id: HirId,
        constructor_name: &str,
        args: &[Expr],
        result_ty: &Type,
    ) -> CompilerResult<HirId> {
        let started = block_id;
        let mut block = block_id;
        let (index, declared, other) = match (constructor_name, result_ty) {
            ("None", Type::Optional(inner)) => (0, None, Some(&**inner)),
            ("Some", Type::Optional(inner)) => (1, Some(&**inner), None),
            ("Ok", Type::Result { ok_type, err_type }) => (0, Some(&**ok_type), Some(&**err_type)),
            ("Err", Type::Result { ok_type, err_type }) => (1, Some(&**err_type), Some(&**ok_type)),
            ("None" | "Ok", _) => (0, None, None),
            ("Some" | "Err", _) => (1, None, None),
            _ => {
                return Err(crate::CompilerError::Analysis(format!(
                    "Unknown enum constructor: {constructor_name}"
                )));
            }
        };
        let wanted = (constructor_name != "None") as usize;
        if args.len() != wanted {
            return Err(crate::CompilerError::Lowering(format!(
                "`{constructor_name}` takes {wanted} values but is given {}",
                args.len()
            )));
        }
        let settled = |this: &Self, ty: &Type| {
            !matches!(ty, Type::Unknown | Type::TypeVar(_))
                && !(matches!(ty, Type::Unresolved(_)) && this.is_undetermined(ty))
        };
        let value = match args {
            [] => self.create_undef(HirType::Void),
            [arg, ..] => match declared.filter(|ty| settled(self, ty)) {
                Some(ty) => self.translate_into(&mut block, arg, ty)?,
                None => {
                    let value = self.translate_operand(&mut block, arg)?;
                    self.shared_header(block, value)
                }
            },
        };
        let own = match declared.filter(|ty| settled(self, ty)) {
            Some(ty) => self.component_type(ty),
            None => self.hir_type_of(value),
        };
        let other = other
            .filter(|ty| settled(self, ty))
            .map(|ty| self.component_type(ty));
        let union_ty = match constructor_name {
            "None" => crate::hir::optional_type(other.unwrap_or(HirType::Void)),
            "Some" => crate::hir::optional_type(own),
            "Ok" => crate::hir::result_type(own, other.unwrap_or(HirType::I32)),
            _ => crate::hir::result_type(other.unwrap_or(HirType::I32), own),
        };
        let result = self.emit_union(block, union_ty, index, value);
        self.settle(started, block);
        Ok(result)
    }

    pub(super) fn emit_union(
        &mut self,
        block: HirId,
        ty: HirType,
        index: u32,
        value: HirId,
    ) -> HirId {
        let result = self.create_value(ty.clone(), HirValueKind::Instruction);
        self.add_instruction(
            block,
            HirInstruction::CreateUnion {
                result,
                union_ty: ty,
                variant_index: index,
                value,
            },
        );
        result
    }

    /// The declared type of a use of `owner::variant` whose enum has no
    /// type parameter to settle.
    pub(super) fn plain_variant_type(&self, owner: &str, variant: &str) -> Option<Type> {
        let def = self
            .type_registry
            .get_type_by_name(InternedString::new_global(owner))?;
        let TypeKind::Enum { variants } = &def.kind else {
            return None;
        };
        (def.type_params.is_empty() && variants.iter().any(|v| text(v.name) == variant))
            .then(|| named_type(def.id, vec![]))
    }

    /// Lower `owner::variant`. `None` when that names something else,
    /// such as a function associated with a type.
    pub(super) fn translate_variant_use(
        &mut self,
        block_id: HirId,
        used: VariantUse,
        expected: Option<&Type>,
        written: &Type,
    ) -> CompilerResult<Option<HirId>> {
        let VariantUse {
            owner,
            variant,
            args,
            named,
            span,
        } = used;
        if matches!(
            (owner, variant),
            ("Option", "Some" | "None") | ("Result", "Ok" | "Err")
        ) {
            return self
                .translate_enum_constructor(block_id, variant, args, expected.unwrap_or(written))
                .map(Some);
        }
        let registry = self.type_registry.clone();
        let Some(def) = registry.get_type_by_name(InternedString::new_global(owner)) else {
            return Ok(None);
        };
        let TypeKind::Enum { variants } = &def.kind else {
            return Ok(None);
        };
        let Some(index) = variants.iter().position(|v| text(v.name) == variant) else {
            let associated = [
                format!("{owner}${variant}"),
                format!("${owner}${variant}"),
                format!("_zyntax_ext_{owner}_{variant}"),
            ]
            .iter()
            .map(|n| InternedString::new_global(n))
            .any(|n| {
                self.function_symbols.contains_key(&n) || self.extern_link_names.contains_key(&n)
            });
            if associated {
                return Ok(None);
            }
            let ty = named_type(def.id, vec![]);
            return Err(self.unknown_variant(InternedString::new_global(variant), &ty, span));
        };
        let count = match &variants[index].fields {
            VariantFields::Unit => 0,
            VariantFields::Tuple(types) => types.len(),
            VariantFields::Named(fields) => fields.len(),
        };
        if named {
            return Err(refuse(
                span,
                format_args!("the values of `{owner}::{variant}` are given in order, not by name"),
            ));
        }
        if args.len() != count {
            return Err(refuse(
                span,
                format_args!(
                    "`{owner}::{variant}` holds {count} values but is given {}",
                    args.len()
                ),
            ));
        }

        let started = block_id;
        let mut block = block_id;
        let settled = [expected, Some(written)]
            .into_iter()
            .flatten()
            .find(|ty| {
                matches!(ty, Type::Named { id, type_args, .. }
                    if self.declaring_type_id(*id) == def.id
                        && type_args.len() == def.type_params.len()
                        && !type_args.iter().any(|t| self.is_undetermined(t)))
            })
            .cloned()
            .or_else(|| {
                def.type_params
                    .is_empty()
                    .then(|| named_type(def.id, vec![]))
            });
        let (ty, values) = match settled {
            Some(ty) => {
                let payload = self.variant_payload(&ty, index);
                let mut values = Vec::with_capacity(count);
                for (arg, (_, declared)) in args.iter().zip(&payload) {
                    values.push(self.translate_into(&mut block, arg, declared)?);
                }
                (ty, values)
            }
            None => {
                let open = self.variant_payload(&named_type(def.id, vec![]), index);
                let mut values = Vec::with_capacity(count);
                let mut found: Vec<Option<Type>> = vec![None; def.type_params.len()];
                for (arg, (_, declared)) in args.iter().zip(&open) {
                    let value = self.translate_operand(&mut block, arg)?;
                    let value = self.shared_header(block, value);
                    let lowered = self.hir_type_of(value);
                    let actual = self.type_from_value(&self.resolve_expr_type(arg), &lowered);
                    let parameter = def.type_params.iter().position(|p| match declared {
                        Type::Unresolved(name) => *name == p.name,
                        Type::TypeVar(var) => var.name == Some(p.name),
                        _ => false,
                    });
                    if let Some(at) = parameter {
                        if found[at].as_ref().is_some_and(|known| *known != actual) {
                            return Err(refuse(
                                arg.span,
                                format_args!(
                                    "the values of `{owner}::{variant}` give type parameter \
                                     `{}` two types",
                                    text(def.type_params[at].name)
                                ),
                            ));
                        }
                        found[at] = Some(actual);
                    }
                    values.push(value);
                }
                let type_args = found
                    .into_iter()
                    .zip(&def.type_params)
                    .map(|(ty, param)| {
                        ty.ok_or_else(|| {
                            refuse(
                                span,
                                format_args!(
                                    "nothing here tells the type parameter `{}` of \
                                     `{owner}::{variant}`; declare the type it is held as",
                                    text(param.name)
                                ),
                            )
                        })
                    })
                    .collect::<CompilerResult<Vec<_>>>()?;
                let ty = named_type(def.id, type_args);
                // The other values are at the declared type; bring them
                // to it as an assignment would.
                let payload = self.variant_payload(&ty, index);
                for ((value, arg), (_, declared)) in values.iter_mut().zip(args).zip(&payload) {
                    let coerced = self.coerce_for_transfer(block, *value, arg, declared);
                    let lowered = self.component_type(declared);
                    self.refuse_unfit_literal(arg, &lowered)?;
                    *value = self.hold_at(block, coerced, &lowered);
                }
                (ty, values)
            }
        };

        let lowered = self.convert_type(&ty);
        let HirType::Union(union) = &lowered else {
            return Err(refuse(
                span,
                format_args!("`{owner}` is not laid out as an enum"),
            ));
        };
        let payload_ty = union.variants[index].ty.clone();
        // One value given by position is the payload; others are held in
        // a struct.
        let by_itself = count == 1 && matches!(variants[index].fields, VariantFields::Tuple(_));
        let value = match (values.as_slice(), &payload_ty) {
            ([], _) => self.create_undef(HirType::Void),
            ([value], ty) if by_itself && Self::held_alike(&self.hir_type_of(*value), ty) => *value,
            (_, HirType::Struct(_)) if !by_itself => {
                self.emit_aggregate(block, &payload_ty, &values)
            }
            _ => {
                return Err(refuse(
                    span,
                    format_args!("the value given to `{owner}::{variant}` is of another type"),
                ));
            }
        };
        let result = self.emit_union(block, lowered, index as u32, value);
        self.settle(started, block);
        Ok(Some(result))
    }

    fn variant_payload(&self, ty: &Type, index: usize) -> Vec<(Option<InternedString>, Type)> {
        self.enum_variants(ty)
            .and_then(|variants: Vec<Variant>| variants.into_iter().nth(index))
            .map(|variant| variant.payload)
            .unwrap_or_default()
    }

    /// A struct or tuple of `values`, in field order.
    fn emit_aggregate(&mut self, block: HirId, ty: &HirType, values: &[HirId]) -> HirId {
        let mut aggregate = self.create_value(ty.clone(), HirValueKind::Undef);
        for (index, value) in values.iter().enumerate() {
            let result = self.create_value(ty.clone(), HirValueKind::Instruction);
            self.add_instruction(
                block,
                HirInstruction::InsertValue {
                    result,
                    ty: ty.clone(),
                    aggregate,
                    value: *value,
                    indices: vec![index as u32],
                },
            );
            aggregate = result;
        }
        aggregate
    }

    /// Hand `value` back as the function's declared return type.
    ///
    /// A plain value returned where an optional or a result is declared
    /// is its `Some` or its `Ok`.
    pub(super) fn meet_declared_return(
        &mut self,
        block: HirId,
        value: HirId,
        expr: &Expr,
    ) -> CompilerResult<HirId> {
        let Some(declared) = self.original_return_type.clone() else {
            return Ok(value);
        };
        if !matches!(declared, Type::Result { .. } | Type::Optional(_)) {
            let value = self.coerce_for_transfer(block, value, expr, &declared);
            let value = self.meet_declared_number(block, value, expr, &declared)?;
            let value = self.outlive_frame(block, value);
            return self.meet_declared_tuple(block, value, &declared, expr.span);
        }
        self.meet_declared_enum(block, value, expr, &declared)
    }

    /// A list is returned by the address of its header, so one put
    /// together field by field in this function goes to the heap first.
    pub(super) fn outlive_frame(&mut self, block: HirId, value: HirId) -> HirId {
        let ty = self.hir_type_of(value);
        let built_here = matches!(ty, HirType::Struct(_))
            && crate::ssa::is_list_header(&ty)
            && self.function.blocks.values().any(|b| {
                b.instructions.iter().any(
                    |i| matches!(i, HirInstruction::InsertValue { result, .. } if *result == value),
                )
            });
        if !built_here {
            return value;
        }
        let bytes = self.i64_const(hir_ty_size(&ty) as i64);
        let header = self.emit_intrinsic(
            block,
            crate::hir::Intrinsic::Malloc,
            vec![bytes],
            &HirType::Ptr(Arc::new(ty)),
        );
        self.add_instruction(
            block,
            HirInstruction::Store {
                value,
                ptr: header,
                align: 8,
                volatile: false,
            },
        );
        header
    }

    /// Bring a tuple to the type declared for it, field by field, as an
    /// assignment of each field would.
    pub(super) fn meet_declared_tuple(
        &mut self,
        block: HirId,
        value: HirId,
        declared: &Type,
        span: Span,
    ) -> CompilerResult<HirId> {
        let Type::Tuple(types) = declared else {
            return Ok(value);
        };
        let lowered = self.convert_type(declared);
        let actual = self.hir_type_of(value);
        let (HirType::Struct(from), HirType::Struct(to)) = (&actual, &lowered) else {
            return Ok(value);
        };
        if from.fields == to.fields || from.name.is_some() || from.fields.len() != to.fields.len() {
            return Ok(value);
        }
        let mut fields = Vec::with_capacity(types.len());
        for (index, (ty, (from, to))) in types
            .iter()
            .zip(from.fields.iter().zip(to.fields.iter()))
            .enumerate()
        {
            let field = self.create_value(from.clone(), HirValueKind::Instruction);
            self.add_instruction(
                block,
                HirInstruction::ExtractValue {
                    result: field,
                    ty: from.clone(),
                    aggregate: value,
                    indices: vec![index as u32],
                },
            );
            let field = self.meet_declared_tuple(block, field, ty, span)?;
            let field = self.hold_at(block, field, to);
            if crate::value_layout::size_of_hir_ty(&self.hir_type_of(field))
                != crate::value_layout::size_of_hir_ty(to)
            {
                let found = self.type_from_value(&Type::Any, &actual);
                return Err(refuse(
                    span,
                    format_args!(
                        "a value of type {} is used where {} is declared",
                        self.type_text(&found),
                        self.type_text(declared)
                    ),
                ));
            }
            fields.push(field);
        }
        Ok(self.emit_aggregate(block, &lowered, &fields))
    }

    /// Bring `value` to the optional, result or tuple type `declared`.
    pub(super) fn meet_declared_enum(
        &mut self,
        block: HirId,
        value: HirId,
        expr: &Expr,
        declared: &Type,
    ) -> CompilerResult<HirId> {
        let (index, payload) = match declared {
            Type::Result { ok_type, .. } => (0, &**ok_type),
            Type::Optional(inner) => (1, &**inner),
            _ => return self.meet_declared_tuple(block, value, declared, expr.span),
        };
        let lowered = self.convert_type(declared);
        let HirType::Union(declared_union) = &lowered else {
            return Ok(value);
        };
        let actual = self.hir_type_of(value);
        if let HirType::Union(union) = &actual
            && union.variants.len() == 2
            && union
                .variants
                .iter()
                .zip(&declared_union.variants)
                .all(|(a, b)| text(a.name) == text(b.name))
        {
            return self.meet_declared_union(block, value, union, &lowered, declared, expr.span);
        }
        let payload_ty = self.component_type(payload);
        // A dynamic value says for itself whether it is absent.
        if crate::zrtl::is_dynamic_box_pointer(&actual) && payload_ty != actual {
            return Ok(self.coerce_for_transfer(block, value, expr, declared));
        }
        let value = self.coerce_for_transfer(block, value, expr, payload);
        self.refuse_unfit_literal(expr, &payload_ty)?;
        let value = self.hold_at(block, value, &payload_ty);
        // Only a value of the payload's own type is one; an optional
        // that arrives in another form passes as it is.
        if matches!(declared, Type::Optional(_)) && self.hir_type_of(value) != payload_ty {
            return Ok(value);
        }
        Ok(self.emit_union(block, lowered, index, value))
    }

    /// Bring a built-in enum value made without a context to the type
    /// declared for it.
    fn meet_declared_union(
        &mut self,
        block: HirId,
        value: HirId,
        union: &HirUnionType,
        lowered: &HirType,
        declared: &Type,
        span: Span,
    ) -> CompilerResult<HirId> {
        let HirType::Union(wanted) = lowered else {
            return Ok(value);
        };
        // An absent value made alone has no payload type.
        if text(union.variants[0].name) == "None"
            && union.variants[1].ty == HirType::Void
            && wanted.variants[1].ty != HirType::Void
        {
            let nothing = self.create_undef(HirType::Void);
            return Ok(self.emit_union(block, lowered.clone(), 0, nothing));
        }
        let same_layout = |a: &HirType, b: &HirType| {
            a == b
                || (Self::float_type_width(a).is_some() == Self::float_type_width(b).is_some()
                    && crate::value_layout::size_of_hir_ty(a)
                        == crate::value_layout::size_of_hir_ty(b))
        };
        let agrees = union
            .variants
            .iter()
            .zip(&wanted.variants)
            .all(|(a, b)| same_layout(&a.ty, &b.ty));
        if agrees {
            return Ok(value);
        }
        let found = self.type_from_value(&Type::Any, &HirType::Union(Box::new(union.clone())));
        Err(refuse(
            span,
            format_args!(
                "a value of type {} is used where {} is declared; declare the type of the \
                 variable that holds it",
                self.type_text(&found),
                self.type_text(declared)
            ),
        ))
    }

    /// `==` or `!=` between two values of a declared enum. `None` when
    /// neither is one.
    pub(super) fn emit_enum_comparison(
        &mut self,
        block: HirId,
        op: crate::hir::BinaryOp,
        left: HirId,
        right: HirId,
        span: Span,
    ) -> CompilerResult<Option<HirId>> {
        let declared = |ty: HirType| match ty {
            HirType::Union(union) if union.name.is_some() => Some(union),
            _ => None,
        };
        let left_union = declared(self.hir_type_of(left));
        let right_union = declared(self.hir_type_of(right));
        let (Some(a), Some(b)) = (&left_union, &right_union) else {
            return if left_union.is_some() || right_union.is_some() {
                Err(refuse(span, "an enum value is compared with another kind"))
            } else {
                Ok(None)
            };
        };
        if a.name != b.name {
            return Err(refuse(span, "values of two different enums are compared"));
        }
        if a.variants.iter().any(|v| v.ty != HirType::Void) {
            return Err(refuse(
                span,
                "enum values that hold data cannot be compared; match on them",
            ));
        }
        let tag_ty = (*a.discriminant_type).clone();
        let mut tag = |value| {
            let result = self.create_value(tag_ty.clone(), HirValueKind::Instruction);
            self.add_instruction(
                block,
                HirInstruction::GetUnionDiscriminant {
                    result,
                    union_val: value,
                },
            );
            result
        };
        let (left, right) = (tag(left), tag(right));
        Ok(Some(self.emit_bin(block, op, &tag_ty, left, right)))
    }

    /// What printing `value` prints: the variant's name when it is of an
    /// enum without data, and the value itself when it is no enum.
    pub(super) fn printable(
        &mut self,
        block: HirId,
        value: HirId,
        span: Span,
    ) -> CompilerResult<HirId> {
        let HirType::Union(union) = self.hir_type_of(value) else {
            return self.printable_int(block, value, span);
        };
        if union.name.is_none() || union.variants.iter().any(|v| v.ty != HirType::Void) {
            return Err(refuse(
                span,
                "an enum value that holds data cannot be printed; match on it",
            ));
        }
        let mut names = union.variants.iter().enumerate();
        let Some((_, first)) = names.next() else {
            return Ok(value);
        };
        let mut shown = self.create_string_global(first.name);
        let string_ty = self.hir_type_of(shown);
        for (index, variant) in names {
            let holds = self.emit_variant_test(block, value, &union, index);
            let name = self.create_string_global(variant.name);
            let result = self.create_value(string_ty.clone(), HirValueKind::Instruction);
            self.add_instruction(
                block,
                HirInstruction::Select {
                    result,
                    ty: string_ty.clone(),
                    condition: holds,
                    true_val: name,
                    false_val: shown,
                },
            );
            shown = result;
        }
        Ok(shown)
    }
}
