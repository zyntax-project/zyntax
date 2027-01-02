//! Whether a program declares each thing once, and all of what it says it
//! does.

use super::{at, is_parsed};
use crate::CompilerResult;
use crate::builtin_class::BuiltinRegistry;
use rustc_hash::FxHashSet;
use zyntax_typed_ast::typed_ast::{TypedDeclaration, TypedVariantFields};
use zyntax_typed_ast::{InternedString, NullabilityKind, PrimitiveType, Span, Type, TypedProgram};

/// Refuse a name `program` gives to two things where only one can have it,
/// a method a built-in type already has, and an impl that leaves out a
/// method of a trait `program` declares. For
/// a program no module was added to yet, since one of a module's gives way
/// to the program's own.
pub fn check_declarations(program: &TypedProgram) -> CompilerResult<()> {
    refuse_duplicates(program)?;
    refuse_built_in_methods(program)?;
    for decl in program.declarations.iter().filter(|d| is_parsed(d)) {
        let TypedDeclaration::Impl(block) = &decl.node else {
            continue;
        };
        let missing = program
            .declarations
            .iter()
            .filter_map(|d| match &d.node {
                TypedDeclaration::Interface(t) if t.name == block.trait_name => Some(t),
                _ => None,
            })
            .flat_map(|t| &t.methods)
            .find(|wanted| !block.methods.iter().any(|m| m.name == wanted.name));
        if let Some(missing) = missing {
            return Err(at(
                program.source_files.first(),
                decl.span,
                format!(
                    "'{}' needs a method '{}', which is not given here",
                    block.trait_name.as_str().unwrap_or("?"),
                    missing.name.as_str().unwrap_or("?"),
                ),
            ));
        }
    }
    Ok(())
}

fn refuse_duplicates(program: &TypedProgram) -> CompilerResult<()> {
    let mut functions = FxHashSet::default();
    let mut types = FxHashSet::default();
    for decl in program.declarations.iter().filter(|d| is_parsed(d)) {
        let twice = match &decl.node {
            TypedDeclaration::Function(f) => {
                let params = f.params.iter().map(|p| p.name);
                if f.body.is_some() && !functions.insert(f.name) {
                    Some(("function", f.name))
                } else {
                    repeated(params).map(|name| ("parameter", name))
                }
            }
            TypedDeclaration::Class(c) => {
                if types.insert(c.name) {
                    repeated(c.fields.iter().map(|f| f.name)).map(|name| ("field", name))
                } else {
                    Some(("type", c.name))
                }
            }
            TypedDeclaration::Enum(e) => {
                if types.insert(e.name) {
                    repeated(e.variants.iter().map(|v| v.name))
                        .map(|name| ("variant", name))
                        .or_else(|| {
                            e.variants.iter().find_map(|v| match &v.fields {
                                TypedVariantFields::Named(fields) => {
                                    repeated(fields.iter().map(|f| f.name))
                                        .map(|name| ("field", name))
                                }
                                _ => None,
                            })
                        })
                } else {
                    Some(("type", e.name))
                }
            }
            TypedDeclaration::Impl(block) => repeated(block.methods.iter().map(|m| m.name))
                .map(|name| ("method", name))
                .or_else(|| {
                    block.methods.iter().find_map(|m| {
                        repeated(m.params.iter().map(|p| p.name)).map(|name| ("parameter", name))
                    })
                }),
            _ => None,
        };
        if let Some((what, name)) = twice {
            return Err(at(
                program.source_files.first(),
                decl.span,
                format!(
                    "the {what} '{}' is declared twice",
                    name.as_str().unwrap_or("?")
                ),
            ));
        }
    }
    Ok(())
}

/// A call of a method a built-in type has goes to that one, so another by its
/// name would never run.
fn refuse_built_in_methods(program: &TypedProgram) -> CompilerResult<()> {
    let mut registry = None;
    for decl in program.declarations.iter().filter(|d| is_parsed(d)) {
        let TypedDeclaration::Impl(block) = &decl.node else {
            continue;
        };
        let Some((ty, name)) = built_in(program, &block.for_type) else {
            continue;
        };
        let registry = registry.get_or_insert_with(BuiltinRegistry::with_defaults);
        let Some(class) = registry.class_for(&ty) else {
            continue;
        };
        let taken = block.methods.iter().find(|m| {
            m.body.is_some()
                && m.params.iter().any(|p| p.is_self)
                && m.name
                    .as_str()
                    .is_some_and(|n| class.methods().contains(&n))
        });
        if let Some(method) = taken {
            return Err(at(
                program.source_files.first(),
                method.span,
                format!(
                    "{name} already has a method '{}', so this one needs another name",
                    method.name.as_str().unwrap_or("?")
                ),
            ));
        }
    }
    Ok(())
}

/// The built-in type an impl is for, and its name. A type `program` declares
/// by the same name is its own.
fn built_in(program: &TypedProgram, ty: &Type) -> Option<(Type, String)> {
    let name = match ty {
        Type::Primitive(PrimitiveType::String) => "String".to_string(),
        Type::Primitive(p) => format!("{p:?}").to_lowercase(),
        Type::Unresolved(name) => name.as_str()?.to_string(),
        Type::Array { .. } => "List".to_string(),
        _ => return None,
    };
    let own = program.declarations.iter().any(|d| match &d.node {
        TypedDeclaration::Class(c) => c.name.as_str() == Some(name.as_str()),
        TypedDeclaration::Enum(e) => e.name.as_str() == Some(name.as_str()),
        _ => false,
    });
    if own {
        return None;
    }
    let ty = match name.as_str() {
        "List" => Type::Array {
            element_type: Box::new(Type::Unknown),
            size: None,
            nullability: NullabilityKind::NonNull,
        },
        written => match PrimitiveType::from_type_name(written) {
            Some(primitive) => Type::Primitive(primitive),
            None => ty.clone(),
        },
    };
    Some((ty, name))
}

fn repeated(names: impl Iterator<Item = InternedString>) -> Option<InternedString> {
    let mut seen = smallvec::SmallVec::<[InternedString; 8]>::new();
    for name in names {
        if seen.contains(&name) {
            return Some(name);
        }
        seen.push(name);
    }
    None
}
