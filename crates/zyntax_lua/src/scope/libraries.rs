//! Which library functions a chunk may replace.
//!
//! A call of `string.upper` is the library's function only while the
//! field holds it. The walk follows a library's table through its
//! global, `_G`, `package.loaded`, `require`, the metatable of strings
//! and a local declared as any of these. A store by name gives up that
//! one function; a table that goes anywhere else, all it leads to.

use super::*;
use crate::dump::{Reader, put_bytes, put_varint};
use crate::library::stdlib::LIBS;

/// The library functions a program may replace.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Replaced {
    /// Globals holding a library value that some chunk assigns.
    pub globals: HashSet<String>,
    /// Functions stored over, by library.
    pub members: BTreeMap<String, HashSet<String>>,
    /// Libraries whose table goes where the walk does not follow it, or
    /// is stored into under a key only known when it runs.
    pub libraries: HashSet<String>,
    /// Whether a string's methods may be other than the string
    /// library's: its metatable is reached.
    pub string_methods: bool,
}

impl Replaced {
    pub fn join(&mut self, other: &Replaced) {
        self.globals.extend(other.globals.iter().cloned());
        for (lib, names) in &other.members {
            self.members
                .entry(lib.clone())
                .or_default()
                .extend(names.iter().cloned());
        }
        self.libraries.extend(other.libraries.iter().cloned());
        self.string_methods |= other.string_methods;
    }

    /// Whether `lib.name` may be other than the library's function.
    pub fn member(&self, lib: &str, name: &str) -> bool {
        self.globals.contains(lib)
            || self.libraries.contains(lib)
            || self.members.get(lib).is_some_and(|m| m.contains(name))
    }

    /// As bytes [`Self::restored`] reads back.
    pub(crate) fn stored(&self) -> Vec<u8> {
        fn names(out: &mut Vec<u8>, names: &HashSet<String>) {
            let mut names: Vec<&String> = names.iter().collect();
            names.sort();
            put_varint(out, names.len() as u64);
            for name in names {
                put_bytes(out, name.as_bytes());
            }
        }
        let mut out = vec![u8::from(self.string_methods)];
        names(&mut out, &self.globals);
        names(&mut out, &self.libraries);
        for (lib, members) in &self.members {
            put_bytes(&mut out, lib.as_bytes());
            names(&mut out, members);
        }
        out
    }

    pub(crate) fn restored(bytes: &[u8]) -> Result<Self, String> {
        fn names(r: &mut Reader<'_>) -> Result<HashSet<String>, String> {
            (0..r.varint()?).map(|_| r.text()).collect()
        }
        let mut r = Reader::new(bytes);
        let mut replaced = Replaced {
            string_methods: r.byte()? != 0,
            globals: names(&mut r)?,
            libraries: names(&mut r)?,
            members: BTreeMap::new(),
        };
        while !r.at_end() {
            let lib = r.text()?;
            replaced.members.insert(lib, names(&mut r)?);
        }
        Ok(replaced)
    }
}

/// What a local or the head of an index chain leads to.
#[derive(Clone, Debug, PartialEq)]
pub(super) enum Holds {
    /// The globals table.
    Globals,
    /// A library's table, by name.
    Library(String),
    /// `package.loaded`.
    Loaded,
    /// What `getmetatable` gives of a value that may be a string.
    Metatable,
    /// The function `require`, or `getmetatable`.
    Require,
    GetMetatable,
}

/// What a chain reaches, after how many of its suffixes.
struct Reached {
    holds: Holds,
    at: usize,
    /// Whether it is that for sure, and not only possibly.
    certain: bool,
    /// The locals it is known through, which are to stay as declared.
    through: Vec<VarId>,
}

/// A local declared as what the walk follows.
#[derive(Clone, Debug)]
pub(super) struct Alias {
    holds: Holds,
    certain: bool,
    through: Vec<VarId>,
}

/// A library function an expression names.
#[derive(Clone, Debug)]
pub(super) struct LibraryFunction {
    /// Its library, empty for a global, and name.
    pub(super) named: (String, String),
    /// The locals it is known through.
    pub(super) through: Vec<VarId>,
}

/// The constant string an index is by.
fn key_of(suffix: Option<&&Suffix>) -> Option<String> {
    match suffix {
        Some(Suffix::Index(ast::Index::Dot { name, .. })) => Some(name_of(name)),
        Some(Suffix::Index(ast::Index::Brackets { expression, .. })) => literal_string(expression),
        _ => None,
    }
}

/// The token heading a name, an index chain or a call.
fn head_of(e: &Expression) -> Option<&TokenReference> {
    let prefix = match e {
        Expression::Parentheses { expression, .. } => return head_of(expression),
        Expression::Var(Var::Name(token)) => return Some(token),
        Expression::Var(Var::Expression(v)) => v.prefix(),
        Expression::FunctionCall(c) => c.prefix(),
        _ => return None,
    };
    match prefix {
        Prefix::Name(token) => Some(token),
        _ => None,
    }
}

impl Holds {
    /// What the global `name`, or the library table `require` gives for
    /// it, is when the program starts.
    fn named(name: &str) -> Option<Holds> {
        match name {
            _ if Scopes::is_globals_name(name) => Some(Holds::Globals),
            "require" => Some(Holds::Require),
            "getmetatable" => Some(Holds::GetMetatable),
            _ => LIBS
                .contains(&name)
                .then(|| Holds::Library(name.to_string())),
        }
    }

    /// What the entry `key` of this leads to, when the walk follows it.
    fn entry(&self, key: &str) -> Option<Holds> {
        match self {
            Holds::Globals => Holds::named(key),
            Holds::Library(lib) => match (lib.as_str(), key) {
                ("package", "loaded") => Some(Holds::Loaded),
                ("debug", "getmetatable") => Some(Holds::GetMetatable),
                _ => None,
            },
            Holds::Loaded => (key == "_G" || LIBS.contains(&key)).then(|| Holds::named(key))?,
            Holds::Metatable => (key == "__index").then(|| Holds::Library("string".to_string())),
            Holds::Require | Holds::GetMetatable => None,
        }
    }

    /// What calling this gives, when the walk follows it.
    fn called(&self, args: &ast::FunctionArgs) -> Option<Holds> {
        match self {
            Holds::Require => {
                let name = required_name(args)?;
                (name == "_G" || LIBS.contains(&name.as_str())).then(|| Holds::named(&name))?
            }
            Holds::GetMetatable => Some(Holds::Metatable),
            _ => None,
        }
    }
}

impl Walker {
    /// What `head` with these suffixes reaches.
    fn reached(&self, head: &TokenReference, suffixes: &[&Suffix]) -> Option<Reached> {
        let name = name_of(head);
        let mut reached = match self.visible_local(&name) {
            Some(v) => {
                let alias = self.library_aliases.get(&v)?;
                let mut through = alias.through.clone();
                through.push(v);
                Reached {
                    holds: alias.holds.clone(),
                    at: 0,
                    certain: alias.certain,
                    through,
                }
            }
            // A name in an environment of its own may be anything.
            None => Reached {
                holds: Holds::named(&name)?,
                at: 0,
                certain: !self.shadowed("_ENV"),
                through: Vec::new(),
            },
        };
        while let Some(suffix) = suffixes.get(reached.at) {
            let next = match suffix {
                Suffix::Call(ast::Call::AnonymousCall(args)) => reached.holds.called(args),
                _ => key_of(Some(suffix)).and_then(|key| reached.holds.entry(&key)),
            };
            let Some(next) = next else {
                break;
            };
            // Only a change of the globals themselves is noted; any other
            // place may hold another table by the time it is read.
            reached.certain &= reached.holds == Holds::Globals;
            reached.holds = next;
            reached.at += 1;
        }
        Some(reached)
    }

    /// Note what a chain does to a library's table; `target` says an
    /// assignment stores into the whole of it.
    pub(super) fn note_library(
        &mut self,
        head: &TokenReference,
        suffixes: &[&Suffix],
        target: bool,
    ) {
        // A store is into what the chain reaches without its last key.
        let (holder, stored) = match suffixes.split_last() {
            Some((last, holder)) if target => (holder, Some(key_of(Some(last)))),
            _ => (suffixes, None),
        };
        let Some(Reached { holds, at, .. }) = self.reached(head, holder) else {
            return;
        };
        if let Some(key) = stored
            && at == holder.len()
        {
            return self.stored_into(holds, key);
        }
        let read = self.library_reads.contains(&pos_of(head));
        let rest = &suffixes[at..];
        let key = key_of(rest.first());
        match (holds, rest) {
            (_, []) if read => {}
            // What a table holds under a key known here is followed
            // where it leads to a library, and what is called is none.
            (Holds::Globals | Holds::Loaded | Holds::Metatable, [Suffix::Index(_), ..])
                if key.is_some() => {}
            (
                Holds::Globals | Holds::Loaded | Holds::Metatable,
                [Suffix::Index(_), Suffix::Call(_), ..],
            ) => {}
            (Holds::Globals | Holds::Loaded | Holds::Metatable, [Suffix::Index(_)]) if read => {}
            (Holds::Metatable, [Suffix::Call(_), ..]) => {}
            (Holds::Metatable | Holds::GetMetatable, _) => self.string_metatable_escapes(),
            (Holds::Require, [Suffix::Call(ast::Call::AnonymousCall(args)), ..])
                if required_name(args).is_some() => {}
            (Holds::Globals | Holds::Loaded | Holds::Require, _) => self.every_global(),
            (Holds::Library(lib), [Suffix::Index(_), ..]) => match (lib.as_str(), key.as_deref()) {
                ("debug", Some("setmetatable")) => {
                    self.out.replaced.string_methods |=
                        first_kind(rest.get(1)).is_none_or(|k| k == Kind::String);
                }
                // These lead to the globals table, which is an upvalue.
                ("debug", Some("getupvalue"))
                    if read || first_kind(rest.get(1)).is_some_and(|k| k != Kind::Function) => {}
                ("debug", Some("getregistry" | "getupvalue") | None) | ("package", None) => {
                    self.every_global();
                }
                _ => {}
            },
            (Holds::Library(lib), _) => self.library_escapes(lib),
        }
    }

    /// A store under `key`, where it is known, into what `holds` is.
    fn stored_into(&mut self, holds: Holds, key: Option<String>) {
        match (holds, key) {
            (Holds::Globals, Some(key)) => self.replace_global(&key),
            (Holds::Globals, None) => self.every_global(),
            (Holds::Library(lib), key) => self.replace_member(lib, key),
            (Holds::Metatable, key) => {
                self.out.replaced.string_methods |= key.is_none_or(|k| k == "__index");
            }
            // The table of loaded files holds the libraries for `require`
            // alone.
            (Holds::Loaded | Holds::Require | Holds::GetMetatable, _) => {}
        }
    }

    /// The global `name` is stored into, where that is a library value.
    pub(super) fn replace_global(&mut self, name: &str) {
        if name == "_G" {
            self.every_global();
        } else if crate::types::preset_global(name) {
            self.out.dynamic_globals = true;
            self.out.replaced.globals.insert(name.to_string());
        }
    }

    /// The table of `lib` goes where the walk does not follow it.
    pub(super) fn library_escapes(&mut self, lib: String) {
        // These lead to every other.
        if matches!(lib.as_str(), "package" | "debug") {
            self.every_global();
        } else {
            self.out.replaced.libraries.insert(lib);
        }
    }

    /// The globals table goes somewhere, or a name not known here is
    /// stored into it.
    pub(super) fn every_global(&mut self) {
        self.out.dynamic_globals = true;
        let replaced = &mut self.out.replaced;
        replaced
            .globals
            .extend(crate::types::preset_globals().map(str::to_string));
        replaced
            .libraries
            .extend(LIBS.iter().map(|lib| lib.to_string()));
        replaced.string_methods = true;
    }

    /// The value of the global `name` goes somewhere.
    pub(super) fn global_escapes(&mut self, name: &str) {
        match Holds::named(name) {
            Some(Holds::Library(lib)) => self.library_escapes(lib),
            Some(Holds::GetMetatable) => self.string_metatable_escapes(),
            Some(_) => self.every_global(),
            None => {}
        }
    }

    /// The metatable of strings goes somewhere.
    fn string_metatable_escapes(&mut self) {
        self.out.replaced.string_methods = true;
        self.library_escapes("string".to_string());
    }

    /// A store into a library's table, under `name` when that is known.
    fn replace_member(&mut self, lib: String, name: Option<String>) {
        match name {
            Some(name) => {
                self.out
                    .replaced
                    .members
                    .entry(lib)
                    .or_default()
                    .insert(name);
            }
            None => {
                self.out.replaced.libraries.insert(lib);
            }
        }
    }

    /// `function string.name()` and the like, by the names it spells.
    pub(super) fn note_library_function(&mut self, names: &[&TokenReference], name: String) {
        let Some((head, path)) = names.split_first() else {
            return;
        };
        let Some(mut holds) = self.reached(head, &[]).map(|r| r.holds) else {
            return;
        };
        for step in path {
            match holds.entry(&name_of(step)) {
                Some(next) => holds = next,
                None => return,
            }
        }
        self.stored_into(holds, Some(name));
    }

    /// What the walk follows that `e` is.
    pub(super) fn library_named(&self, e: &Expression) -> Option<Alias> {
        let suffixes: Vec<&Suffix> = match e {
            Expression::Parentheses { expression, .. } => return self.library_named(expression),
            Expression::Var(Var::Name(_)) => Vec::new(),
            Expression::Var(Var::Expression(v)) => v.suffixes().collect(),
            Expression::FunctionCall(c) => c.suffixes().collect(),
            _ => return None,
        };
        let Reached {
            holds,
            at,
            certain,
            through,
        } = self.reached(head_of(e)?, &suffixes)?;
        (at == suffixes.len()).then_some(Alias {
            holds,
            certain,
            through,
        })
    }

    /// The library function `e` names.
    pub(super) fn library_function_named(&self, e: &Expression) -> Option<LibraryFunction> {
        match e {
            Expression::Parentheses { expression, .. } => self.library_function_named(expression),
            Expression::Var(Var::Name(token)) => {
                let name = name_of(token);
                (!self.shadowed(&name)
                    && !self.shadowed("_ENV")
                    && crate::types::builtin_global(&name).is_some())
                .then(|| LibraryFunction {
                    named: (String::new(), name),
                    through: Vec::new(),
                })
            }
            Expression::Var(Var::Expression(v)) => {
                let suffixes: Vec<&Suffix> = v.suffixes().collect();
                let (last, holder) = suffixes.split_last()?;
                let reached = self.reached(head_of(e)?, holder)?;
                match reached.holds {
                    Holds::Library(lib) if reached.certain && reached.at == holder.len() => {
                        Some(LibraryFunction {
                            named: (lib, key_of(Some(last))?),
                            through: reached.through,
                        })
                    }
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// `e` is only looked at where it stands: a library's table there
    /// goes nowhere.
    pub(super) fn only_read(&mut self, e: &Expression) {
        if let Some(head) = head_of(e) {
            self.library_reads.insert(pos_of(head));
        }
    }

    /// A call by name of a function of the base library, and which of
    /// its arguments it only looks at.
    pub(super) fn note_library_call(&mut self, head: &TokenReference, suffixes: &[&Suffix]) {
        let name = name_of(head);
        if self.shadowed(&name) || self.shadowed("_ENV") {
            return;
        }
        let [
            Suffix::Call(ast::Call::AnonymousCall(ast::FunctionArgs::Parentheses {
                arguments,
                ..
            })),
        ] = suffixes
        else {
            return;
        };
        for (i, a) in arguments.iter().enumerate() {
            let Some(Alias { holds, .. }) = self.library_named(a) else {
                continue;
            };
            let only_read = match name.as_str() {
                "type" | "print" | "tostring" | "rawlen" | "rawequal" => true,
                // These hand out what the table holds: of a library,
                // its functions.
                "pairs" | "ipairs" | "next" | "rawget" => {
                    matches!(&holds, Holds::Library(lib) if lib != "package")
                }
                // The metatable is shared, not changed.
                "setmetatable" => i == 1 && holds == Holds::Metatable,
                _ => false,
            };
            if only_read {
                self.only_read(a);
            }
        }
        // `pcall(debug.getupvalue, 1)` finds no upvalue, and only fails.
        if name == "pcall"
            && let Some(callee) = arguments.iter().next()
            && let Some(LibraryFunction { named, .. }) = self.library_function_named(callee)
            && named == ("debug".to_string(), "getupvalue".to_string())
            && arguments
                .iter()
                .nth(1)
                .and_then(plain_kind)
                .is_some_and(|k| k != Kind::Function)
        {
            self.only_read(callee);
        }
        // `pcall(require, "file")` calls it as `require "file"` does.
        if name == "pcall"
            && let Some(callee) = arguments.iter().next()
            && let Some(Alias {
                holds: Holds::Require,
                ..
            }) = self.library_named(callee)
            && let Some(file) = arguments.iter().nth(1).and_then(literal_string)
            && file != "_G"
            && !LIBS.contains(&file.as_str())
        {
            self.only_read(callee);
        }
    }
}

/// What a value is, as far as its expression says so.
#[derive(Clone, Copy, PartialEq)]
enum Kind {
    String,
    Function,
    Other,
}

fn plain_kind(e: &Expression) -> Option<Kind> {
    match e {
        Expression::String(_) => Some(Kind::String),
        Expression::Function(_) => Some(Kind::Function),
        Expression::TableConstructor(_) | Expression::Number(_) => Some(Kind::Other),
        Expression::Symbol(token) => (token.token().to_string() != "...").then_some(Kind::Other),
        _ => None,
    }
}

/// The plain kind of the first argument the call `suffix` makes.
fn first_kind(suffix: Option<&&Suffix>) -> Option<Kind> {
    let Some(Suffix::Call(ast::Call::AnonymousCall(ast::FunctionArgs::Parentheses {
        arguments,
        ..
    }))) = suffix
    else {
        return None;
    };
    arguments.iter().next().and_then(plain_kind)
}
