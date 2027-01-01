//! Whether a program declares each thing once, and all of what it says it
//! does.

use super::{at, is_parsed};
use crate::CompilerResult;
use rustc_hash::FxHashSet;
use zyntax_typed_ast::typed_ast::{TypedDeclaration, TypedVariantFields};
use zyntax_typed_ast::{InternedString, Span, TypedProgram};

/// Refuse a name `program` gives to two things where only one can have it,
/// and an impl that leaves out a method of a trait `program` declares. For
/// a program no module was added to yet, since one of a module's gives way
/// to the program's own.
pub fn check_declarations(program: &TypedProgram) -> CompilerResult<()> {
    refuse_duplicates(program)?;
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
