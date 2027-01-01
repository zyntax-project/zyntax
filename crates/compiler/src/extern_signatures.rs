//! Parameter and result types of external functions declared without any.
//!
//! An extern an import brought in by name alone is declared taking and
//! returning nothing. What it takes is read off the first call that
//! passes it arguments.

use crate::hir::{
    HirCallable, HirId, HirInstruction, HirModule, HirParam, HirType, IdHashMap, IdHashSet,
};
use zyntax_typed_ast::InternedString;

/// What a call passes to an extern, and what it takes back when it uses
/// the result.
pub(crate) type CalledWith = (Vec<HirType>, Option<HirType>);

/// Each external function of `module` declared without parameters that a
/// body passes arguments to, with the types of its first such call.
pub(crate) fn from_calls(module: &HirModule) -> IdHashMap<HirId, CalledWith> {
    let mut found: IdHashMap<HirId, CalledWith> = IdHashMap::default();
    let undeclared: IdHashSet<HirId> = module
        .functions
        .iter()
        .filter(|(_, f)| f.is_external && f.signature.params.is_empty())
        .map(|(id, _)| *id)
        .collect();
    if undeclared.is_empty() {
        return found;
    }
    for caller in module.functions.values().filter(|f| !f.is_external) {
        let type_of = |id: &HirId| caller.values.get(id).map(|v| v.ty.clone());
        for instruction in caller.blocks.values().flat_map(|b| &b.instructions) {
            let HirInstruction::Call {
                callee: HirCallable::Function(callee),
                args,
                result,
                ..
            } = instruction
            else {
                continue;
            };
            if args.is_empty() || !undeclared.contains(callee) || found.contains_key(callee) {
                continue;
            }
            let params = args
                .iter()
                .map(|arg| type_of(arg).unwrap_or(HirType::I64))
                .collect();
            found.insert(*callee, (params, result.as_ref().and_then(type_of)));
        }
    }
    found
}

/// Write the types [`from_calls`] finds into the declarations, so a module
/// whose bodies are kept elsewhere declares its externs as its bodies call
/// them. An extern `registered` has a signature for keeps its declaration,
/// which that signature overrides.
pub fn declare_from_calls(module: &mut HirModule, registered: &dyn Fn(&str) -> bool) {
    for (id, (params, result)) in from_calls(module) {
        let Some(function) = module.functions.get_mut(&id) else {
            continue;
        };
        let name = function.name.resolve_global().unwrap_or_default();
        if registered(&name) || function.link_name.as_deref().is_some_and(registered) {
            continue;
        }
        function.signature.params = params
            .into_iter()
            .map(|ty| HirParam {
                id: HirId::new(),
                name: InternedString::new_global("arg"),
                ty,
                attributes: Default::default(),
                ownership: Default::default(),
            })
            .collect();
        if let Some(result) = result {
            function.signature.returns = if result == HirType::Void {
                Vec::new()
            } else {
                vec![result]
            };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hir::{HirFunction, HirFunctionSignature, HirValue, HirValueKind};

    fn function(name: &str) -> HirFunction {
        HirFunction::new(
            InternedString::new_global(name),
            HirFunctionSignature {
                params: vec![],
                returns: vec![],
                type_params: vec![],
                const_params: vec![],
                lifetime_params: vec![],
                is_variadic: false,
                is_async: false,
                is_fiber: false,
                effects: vec![],
                is_pure: false,
            },
        )
    }

    /// A module whose one body passes an `f64` to the extern `sink` and
    /// takes an `i32` back.
    fn calling_module() -> (HirModule, HirId) {
        let mut module = HirModule::new(InternedString::new_global("m"));
        let mut sink = function("sink");
        sink.is_external = true;
        sink.blocks.clear();
        let mut caller = function("caller");
        let mut value = |ty: HirType, kind: HirValueKind| {
            let id = HirId::new();
            let value = HirValue {
                id,
                ty,
                kind,
                span: None,
            };
            caller.values.insert(id, value);
            id
        };
        let arg = value(HirType::F64, HirValueKind::Parameter(0));
        let result = value(HirType::I32, HirValueKind::Instruction);
        let entry = caller.entry_block;
        caller
            .blocks
            .get_mut(&entry)
            .unwrap()
            .instructions
            .push(HirInstruction::Call {
                result: Some(result),
                callee: HirCallable::Function(sink.id),
                args: vec![arg],
                type_args: vec![],
                const_args: vec![],
                is_tail: false,
            });
        let id = sink.id;
        module.functions.insert(id, sink);
        module.functions.insert(caller.id, caller);
        (module, id)
    }

    #[test]
    fn an_extern_is_declared_as_its_call_uses_it() {
        let (mut module, sink) = calling_module();
        declare_from_calls(&mut module, &|_| false);
        let signature = &module.functions[&sink].signature;
        let params: Vec<&HirType> = signature.params.iter().map(|p| &p.ty).collect();
        assert_eq!(params, vec![&HirType::F64]);
        assert_eq!(signature.returns, vec![HirType::I32]);
    }

    #[test]
    fn a_registered_signature_is_left_to_override_the_declaration() {
        let (mut module, sink) = calling_module();
        declare_from_calls(&mut module, &|name| name == "sink");
        assert!(module.functions[&sink].signature.params.is_empty());
    }
}
