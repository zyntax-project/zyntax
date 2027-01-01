//! Which library functions a chunk may replace.
//!
//! A call of `string.upper` is the library's function only while the
//! field holds it. The walk follows a library's table through its
//! global, a local declared as it, `_G`, `package.loaded`, `require` and
//! the metatable of strings. A store by name gives up that one function;
//! a table that goes anywhere else, all of its library's.

use super::*;
use crate::library::stdlib::LIBS;

/// The library functions a program may replace.
#[derive(Clone, Debug, Default)]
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
}

/// What the head of an index chain reaches.
enum Reached {
    /// A library's table, by name.
    Library(String),
    /// `package.loaded`.
    Loaded,
    /// What `getmetatable` gives; whether for a string literal.
    Metatable(bool),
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

impl Walker {
    /// What `head` with these suffixes reaches, and how many of them it
    /// takes to.
    fn reached(&self, head: &TokenReference, suffixes: &[&Suffix]) -> Option<(Reached, usize)> {
        let mut name = name_of(head);
        if let Some(v) = self.visible_local(&name) {
            name = self.library_aliases.get(&v)?.clone();
        } else if self.shadowed("_ENV") {
            return None;
        }
        let mut at = 0;
        if Scopes::is_globals_name(&name) {
            name = key_of(suffixes.first())?;
            at = 1;
        }
        if name == "debug"
            && key_of(suffixes.get(at)).as_deref() == Some("getmetatable")
            && matches!(suffixes.get(at + 1), Some(Suffix::Call(_)))
        {
            name = "getmetatable".to_string();
            at += 1;
        }
        if name == "package" && key_of(suffixes.get(at)).as_deref() == Some("loaded") {
            return match key_of(suffixes.get(at + 1)) {
                Some(lib) => LIBS
                    .contains(&lib.as_str())
                    .then_some((Reached::Library(lib), at + 2)),
                None => Some((Reached::Loaded, at + 1)),
            };
        }
        if name == "require" || name == "getmetatable" {
            let Some(Suffix::Call(ast::Call::AnonymousCall(args))) = suffixes.get(at) else {
                return None;
            };
            let literal = required_name(args);
            if name == "getmetatable" {
                return Some((Reached::Metatable(literal.is_some()), at + 1));
            }
            let lib = literal?;
            return LIBS
                .contains(&lib.as_str())
                .then_some((Reached::Library(lib), at + 1));
        }
        LIBS.contains(&name.as_str())
            .then_some((Reached::Library(name), at))
    }

    /// Note what a chain does to a library's table; `target` says an
    /// assignment stores into the whole of it.
    pub(super) fn note_library(
        &mut self,
        head: &TokenReference,
        suffixes: &[&Suffix],
        target: bool,
    ) {
        let Some((reached, at)) = self.reached(head, suffixes) else {
            return;
        };
        let read = self.library_reads.contains(&pos_of(head));
        let (lib, rest) = match reached {
            Reached::Library(lib) => (lib, &suffixes[at..]),
            Reached::Loaded => {
                // A store under a key into the table of loaded files
                // leaves the libraries as they are.
                if !(read || target && suffixes.len() == at + 1) {
                    self.every_library();
                }
                return;
            }
            Reached::Metatable(literal) => {
                let index = key_of(suffixes.get(at)).as_deref() == Some("__index");
                match &suffixes[at..] {
                    [_] if target && index => {
                        self.out.replaced.string_methods = true;
                        return;
                    }
                    [_, rest @ ..] if index && (literal || target) => ("string".to_string(), rest),
                    [] if literal && !read => {
                        self.out.replaced.string_methods = true;
                        ("string".to_string(), &suffixes[at..])
                    }
                    _ => return,
                }
            }
        };
        // `package` in another guise than its name leads to them all.
        if lib == "package" && key_of(rest.first()).is_some_and(|k| k == "loaded") {
            self.every_library();
            return;
        }
        if lib == "debug" && key_of(rest.first()).is_some_and(|k| k == "setmetatable") {
            self.out.replaced.string_methods |= !takes_no_string(rest.get(1));
        }
        match rest {
            [] if target || read => {}
            [Suffix::Index(_)] if target => self.replace_member(lib, key_of(rest.first())),
            [Suffix::Index(_), ..] => {}
            _ => self.library_escapes(lib),
        }
    }

    /// The table of `lib` goes where the walk does not follow it.
    pub(super) fn library_escapes(&mut self, lib: String) {
        if lib == "package" {
            self.every_library();
        } else {
            self.out.replaced.libraries.insert(lib);
        }
    }

    /// The table of every library goes somewhere.
    fn every_library(&mut self) {
        let libs = LIBS.iter().map(|lib| lib.to_string());
        self.out.replaced.libraries.extend(libs);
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
        let [head, path @ ..] = names else {
            return;
        };
        let mut at = name_of(head);
        if let Some(v) = self.visible_local(&at) {
            if let (Some(lib), []) = (self.library_aliases.get(&v).cloned(), path) {
                self.replace_member(lib, Some(name));
            }
            return;
        }
        if self.shadowed("_ENV") {
            return;
        }
        let mut path = path;
        if let (true, [first, rest @ ..]) = (Scopes::is_globals_name(&at), path) {
            at = name_of(first);
            path = rest;
        }
        if at == "package"
            && let [loaded, lib] = path
            && name_of(loaded) == "loaded"
        {
            at = name_of(lib);
            path = &[];
        }
        if path.is_empty() && LIBS.contains(&at.as_str()) {
            self.replace_member(at, Some(name));
        }
    }

    /// The library whose table `e` is.
    pub(super) fn library_named(&self, e: &Expression) -> Option<String> {
        let suffixes: Vec<&Suffix> = match e {
            Expression::Parentheses { expression, .. } => return self.library_named(expression),
            Expression::Var(Var::Name(_)) => Vec::new(),
            Expression::Var(Var::Expression(v)) => v.suffixes().collect(),
            Expression::FunctionCall(c) => c.suffixes().collect(),
            _ => return None,
        };
        match self.reached(head_of(e)?, &suffixes)? {
            (Reached::Library(lib), at) if at == suffixes.len() => Some(lib),
            _ => None,
        }
    }

    /// The library function `e` names, by its library and name.
    pub(super) fn library_function_named(&self, e: &Expression) -> Option<(String, String)> {
        match e {
            Expression::Parentheses { expression, .. } => self.library_function_named(expression),
            Expression::Var(Var::Name(token)) => {
                let name = name_of(token);
                (!self.shadowed(&name)
                    && !self.shadowed("_ENV")
                    && crate::types::builtin_global(&name).is_some())
                .then(|| (String::new(), name))
            }
            Expression::Var(Var::Expression(v)) => {
                let suffixes: Vec<&Suffix> = v.suffixes().collect();
                match self.reached(head_of(e)?, &suffixes)? {
                    (Reached::Library(lib), at) if at + 1 == suffixes.len() => {
                        Some((lib, key_of(suffixes.get(at))?))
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

    /// A call by name of a function of the base library that hands back
    /// nothing of a library's table it is given but its functions.
    pub(super) fn note_library_call(&mut self, head: &TokenReference, suffixes: &[&Suffix]) {
        let name = name_of(head);
        if self.shadowed(&name) || self.shadowed("_ENV") {
            return;
        }
        let reads = matches!(
            name.as_str(),
            "type"
                | "print"
                | "tostring"
                | "pairs"
                | "ipairs"
                | "next"
                | "rawget"
                | "rawlen"
                | "rawequal"
        );
        if let (true, [Suffix::Call(ast::Call::AnonymousCall(args))]) = (reads, suffixes)
            && let ast::FunctionArgs::Parentheses { arguments, .. } = args
        {
            for a in arguments {
                // `package` holds the other libraries' tables.
                if self.library_named(a).is_some_and(|lib| lib != "package") {
                    self.only_read(a);
                }
            }
        }
    }
}

/// Whether the call `suffix` makes names a first argument that is
/// plainly no string.
fn takes_no_string(suffix: Option<&&Suffix>) -> bool {
    let Some(Suffix::Call(ast::Call::AnonymousCall(ast::FunctionArgs::Parentheses {
        arguments,
        ..
    }))) = suffix
    else {
        return false;
    };
    matches!(
        arguments.iter().next(),
        Some(
            Expression::TableConstructor(_)
                | Expression::Number(_)
                | Expression::Symbol(_)
                | Expression::Function(_)
        )
    )
}
