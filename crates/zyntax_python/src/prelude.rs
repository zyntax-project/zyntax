//! What every Python program starts with, written in Python: the
//! exception hierarchy. It is parsed like the program and its classes
//! come first, so `raise ValueError("x")` names an ordinary class and a
//! library error becomes an instance of one.

use rustc_hash::FxHashSet as HashSet;

/// The classes the library's error kinds map onto, by name.
pub(crate) const EXCEPTION_KINDS: &[&str] = &[
    "ValueError",
    "TypeError",
    "KeyError",
    "IndexError",
    "ZeroDivisionError",
    "AttributeError",
    "RuntimeError",
    "NotImplementedError",
    "StopIteration",
    "AssertionError",
    "NameError",
    "ModuleNotFoundError",
    "ImportError",
    "OverflowError",
    "Exception",
    "FileNotFoundError",
    "UnsupportedOperation",
    "OSError",
    "EOFError",
    "UnicodeDecodeError",
];

/// The classes every program has.
const CORE: &str = r#"
class BaseException:
    def __init__(self, *args: Any):
        self.args = args
        self.__cause__: Any = None
    def __str__(self) -> str:
        return __args_text__(self.args)
    def __repr__(self) -> str:
        return __args_repr__(self, self.args)
class Exception(BaseException):
    pass
class ArithmeticError(Exception):
    pass
class ZeroDivisionError(ArithmeticError):
    pass
class OverflowError(ArithmeticError):
    pass
class LookupError(Exception):
    pass
class IndexError(LookupError):
    pass
class KeyError(LookupError):
    def __init__(self, *args: Any, _text: str = ""):
        self.args = args
        self._text = _text
    def __str__(self) -> str:
        return __key_text__(self.args, self._text)
class ValueError(Exception):
    pass
class TypeError(Exception):
    pass
class AttributeError(Exception):
    pass
class NameError(Exception):
    pass
class ImportError(Exception):
    pass
class ModuleNotFoundError(ImportError):
    pass
class RuntimeError(Exception):
    pass
class NotImplementedError(RuntimeError):
    pass
class AssertionError(Exception):
    pass
"#;

/// `StopIteration` with the result a generator hands back, and as a
/// program that cannot read it has it.
const STOP_ITERATION: [&str; 2] = [
    r#"
class StopIteration(Exception):
    def __init__(self, *args: Any):
        self.args = args
        self.value: Any = __args_first__(args)
"#,
    "class StopIteration(Exception):\n    pass\n",
];

/// What a text that reads `StopIteration.value` holds one of: the name,
/// the builtins that take a name, and the `yield` whose rewriting reads it.
const READS_RESULT: [&str; 9] = [
    "value",
    "getattr",
    "hasattr",
    "setattr",
    "attrgetter",
    "yield",
    "send",
    "vars",
    "__dict__",
];

/// A string literal being read.
struct Literal {
    quote: u8,
    /// Whether three quotes end it.
    three: bool,
    /// Whether it has replacement fields.
    formatted: bool,
    /// The braces open in the field being read, none in the text.
    depth: u32,
}

/// The names a text uses and the operator `:=`, those in its strings with
/// them and those in its comments without. What may be either is taken
/// for a string's.
pub(crate) fn names(text: &str) -> HashSet<&str> {
    let bytes = text.as_bytes();
    let mut found = HashSet::default();
    // The literals around the place read, a field's own inside the one
    // that has the field.
    let mut open: Vec<Literal> = Vec::new();
    // Whether the name just read is the prefix of a literal with fields.
    let mut formatted = false;
    let mut at = 0;
    while let Some(&b) = bytes.get(at) {
        let triple = |at: usize| bytes.get(at..at + 3).is_some_and(|q| q == [b; 3]);
        let prefixed = std::mem::take(&mut formatted);
        match (b, open.last_mut()) {
            (b'_' | b'a'..=b'z' | b'A'..=b'Z' | 0x80.., _) => {
                let from = at;
                while bytes
                    .get(at)
                    .is_some_and(|b| matches!(b, b'_' | 0x80..) || b.is_ascii_alphanumeric())
                {
                    at += 1;
                }
                let name = &text[from..at];
                formatted = ["f", "t", "rf", "fr", "rt", "tr"]
                    .iter()
                    .any(|p| name.eq_ignore_ascii_case(p));
                found.insert(name);
                continue;
            }
            (b':', _) if bytes.get(at + 1) == Some(&b'=') => {
                found.insert(&text[at..at + 2]);
            }
            (b'#', None) => {
                while bytes.get(at).is_some_and(|b| *b != b'\n') {
                    at += 1;
                }
                continue;
            }
            // In the text of a literal.
            (_, Some(l)) if l.depth == 0 => match b {
                // A field opens after a backslash too.
                b'\\' if !(l.formatted && bytes.get(at + 1) == Some(&b'{')) => at += 1,
                b'{' if l.formatted && bytes.get(at + 1) == Some(&b'{') => at += 1,
                b'{' if l.formatted => l.depth = 1,
                b'\n' if !l.three => {
                    open.pop();
                }
                _ if b == l.quote && (!l.three || triple(at)) => {
                    at += if l.three { 2 } else { 0 };
                    open.pop();
                }
                _ => {}
            },
            (b'"' | b'\'', _) => {
                let three = triple(at);
                at += if three { 2 } else { 0 };
                open.push(Literal {
                    quote: b,
                    three,
                    formatted: prefixed,
                    depth: 0,
                });
            }
            (b'{', Some(l)) => l.depth += 1,
            (b'}', Some(l)) => l.depth -= 1,
            _ => {}
        }
        at += 1;
    }
    found
}

/// `OSError` as the operating system reports one. `_path` is the file a
/// library error names; the class says which error it was.
const OS_ERROR: &str = r#"
class OSError(Exception):
    def __init__(self, *args: Any, _path: str = ""):
        self.args = args
        self.errno: Any = None
        self.strerror: Any = None
        self.filename: Any = None
        if _path:
            self.errno = 2
            self.strerror = "No such file or directory"
            self.filename = _path
            self.args = (2, "No such file or directory")
        elif 2 <= len(args) <= 5:
            self.errno = args[0]
            self.strerror = args[1]
            if len(args) > 2:
                self.filename = args[2]
                self.args = args[:2]
    def __str__(self) -> str:
        if self.strerror is None:
            return BaseException.__str__(self)
        text = "[Errno " + str(self.errno) + "] " + str(self.strerror)
        if self.filename is None:
            return text
        return text + ": " + repr(self.filename)
"#;

/// The older names of `OSError`.
const OS_ERROR_NAMES: [&str; 2] = ["IOError", "EnvironmentError"];

const SYSTEM_EXIT: &str = r#"
class SystemExit(BaseException):
    def __init__(self, *args: Any):
        self.args = args
        count = len(args)
        self.code: Any = None if count == 0 else (args[0] if count == 1 else args)
"#;

/// The names of [`NAMED`] that are methods of a list too: they call for a
/// class only where the text names a module of files.
const REMOVES: [&str; 2] = ["remove", "unlink"];

/// The classes a program has when it names one, each with its base and
/// what else calls for it: a name whose code raises it.
const NAMED: &[(&str, &str, &[&str])] = &[
    ("SystemExit", "BaseException", &["exit"]),
    ("KeyboardInterrupt", "BaseException", &[]),
    ("GeneratorExit", "BaseException", &[]),
    (
        "OSError",
        "Exception",
        &["open", "IOError", "EnvironmentError"],
    ),
    (
        "FileNotFoundError",
        "OSError",
        &["open", "remove", "unlink"],
    ),
    ("FileExistsError", "OSError", &[]),
    ("IsADirectoryError", "OSError", &[]),
    ("NotADirectoryError", "OSError", &[]),
    ("PermissionError", "OSError", &[]),
    ("InterruptedError", "OSError", &[]),
    ("BlockingIOError", "OSError", &[]),
    ("ChildProcessError", "OSError", &[]),
    ("ProcessLookupError", "OSError", &[]),
    ("TimeoutError", "OSError", &[]),
    ("ConnectionError", "OSError", &[]),
    ("BrokenPipeError", "ConnectionError", &[]),
    ("ConnectionAbortedError", "ConnectionError", &[]),
    ("ConnectionRefusedError", "ConnectionError", &[]),
    ("ConnectionResetError", "ConnectionError", &[]),
    ("UnsupportedOperation", "OSError", &["open"]),
    ("EOFError", "Exception", &["input"]),
    ("BufferError", "Exception", &[]),
    ("MemoryError", "Exception", &[]),
    ("ReferenceError", "Exception", &[]),
    ("SystemError", "Exception", &[]),
    ("StopAsyncIteration", "Exception", &[]),
    ("SyntaxError", "Exception", &[]),
    ("IndentationError", "SyntaxError", &[]),
    ("TabError", "IndentationError", &[]),
    ("FloatingPointError", "ArithmeticError", &[]),
    ("RecursionError", "RuntimeError", &[]),
    ("UnicodeError", "ValueError", &[]),
    ("UnicodeDecodeError", "UnicodeError", &["decode"]),
    ("UnicodeEncodeError", "UnicodeError", &[]),
    ("UnboundLocalError", "NameError", &[]),
    ("FrozenInstanceError", "AttributeError", &["frozen"]),
    ("Warning", "Exception", &[]),
    ("UserWarning", "Warning", &[]),
    ("DeprecationWarning", "Warning", &[]),
    ("PendingDeprecationWarning", "Warning", &[]),
    ("RuntimeWarning", "Warning", &[]),
    ("SyntaxWarning", "Warning", &[]),
    ("FutureWarning", "Warning", &[]),
    ("ImportWarning", "Warning", &[]),
    ("ResourceWarning", "Warning", &[]),
];

/// `print(text, file=x)` for an `x` whose type is not known to be a file.
pub(crate) const PRINT_TO: &str = "__print_to";

const PRINT_TO_SOURCE: &str = r#"
def __print_to(file: Any, text: str) -> None:
    if file is None:
        print(text, end="")
    else:
        file.write(text)
"#;

/// The builtins written in Python that a program has when it names one.
const NAMED_FUNCTIONS: [(&str, &str); 2] = [
    (
        "ascii",
        r#"
def ascii(x: Any) -> str:
    out: list[str] = []
    for c in repr(x):
        n = ord(c)
        if n < 128:
            out.append(c)
        elif n < 256:
            out.append("\\x" + format(n, "02x"))
        elif n < 65536:
            out.append("\\u" + format(n, "04x"))
        else:
            out.append("\\U" + format(n, "08x"))
    return "".join(out)
"#,
    ),
    (
        "iter",
        r#"
def __iter_until(f: Any, sentinel: Any):
    while True:
        v = f()
        if v == sentinel:
            return
        yield v
"#,
    ),
];

/// The prelude of a program made of `texts`: the classes every program
/// has, and those of the rest that one of the texts calls for. `embedded`
/// is whether a host program may read what the texts do not, `slices`
/// whether the program has slice objects.
pub(crate) fn source(texts: &[HashSet<&str>], embedded: bool, slices: bool) -> String {
    let mut wanted = vec![false; NAMED.len()];
    let mut prints_to = false;
    let mut reads_result = embedded;
    let mut aliased = [false; OS_ERROR_NAMES.len()];
    for names in texts {
        prints_to |= names.contains("file");
        reads_result |= READS_RESULT.iter().any(|t| names.contains(t));
        let of_files = names.contains("os") || names.contains("pathlib");
        for (at, (name, _, triggers)) in NAMED.iter().enumerate() {
            let calls = |t: &&str| names.contains(t) && (of_files || !REMOVES.contains(t));
            wanted[at] = wanted[at] || names.contains(name) || triggers.iter().any(calls);
        }
        for (at, name) in OS_ERROR_NAMES.iter().enumerate() {
            aliased[at] |= names.contains(name);
        }
    }
    // A base comes before its subclasses, so one walk back finds them.
    for at in (0..NAMED.len()).rev() {
        if wanted[at]
            && let Some(base) = NAMED.iter().position(|(n, _, _)| *n == NAMED[at].1)
        {
            wanted[base] = true;
        }
    }
    let mut out = CORE.to_string();
    out.push_str(STOP_ITERATION[usize::from(!reads_result)]);
    for (at, (name, base, _)) in NAMED.iter().enumerate() {
        if !wanted[at] {
            continue;
        }
        match *name {
            "OSError" => {
                out.push_str(OS_ERROR);
                for (at, alias) in OS_ERROR_NAMES.iter().enumerate() {
                    if aliased[at] {
                        out.push_str(&format!("{alias} = OSError\n"));
                    }
                }
            }
            "SystemExit" => out.push_str(SYSTEM_EXIT),
            _ => out.push_str(&format!("class {name}({base}):\n    pass\n")),
        }
    }
    if prints_to {
        out.push_str(PRINT_TO_SOURCE);
    }
    for (name, text) in NAMED_FUNCTIONS {
        if texts.iter().any(|names| names.contains(name)) {
            out.push_str(text);
        }
    }
    if slices {
        out.push_str(crate::slices::SOURCE);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_comment_starts_outside_every_string() {
        let has = |text: &str, name: &str| names(text).contains(name);
        assert!(!has("x = 1  # gone", "gone"));
        assert!(!has("x = f\"{a}\"  # gone", "gone"));
        assert!(!has("x = f'{a:>{w}}' # gone", "gone"));
        assert!(!has("x = f'{{' # gone", "gone"));
        assert!(!has("x = 'it\\'s' # gone", "gone"));
        assert!(!has("x = f\"{d[\"#\"]}\"  # gone", "gone"));
        assert!(has("x = f\"{d[\"#\"]}\"; kept", "kept"));
        assert!(has("x = f\"{d[\"#\"]}\"; y = (z := 4)", ":="));
        assert!(has("x = f'{n:#x}'; kept", "kept"));
        assert!(has("x = rf'\\{d['#']}'; kept", "kept"));
        assert!(has("x = f\"\"\"{f'{d[\"#\"]}'}\n#\"\"\"; kept", "kept"));
        assert!(has("x = \"\"\"\n# '\n\"\"\"; kept", "kept"));
    }

    #[test]
    fn a_text_calls_for_the_classes_its_names_raise() {
        let of = |text: &str| source(&[names(text)], false, false);
        let has = |text: &str, class: &str| of(text).contains(&format!("class {class}("));
        assert!(!has("# open a file, exit\nx = '#'\n", "OSError"));
        assert!(!has("xs.remove(1)\nreopened = 1\n", "FileNotFoundError"));
        assert!(has("import os\nos.remove(p)\n", "FileNotFoundError"));
        assert!(has("t = '#'; open(t)\n", "OSError"));
        assert!(has("t = \"\"\"it's # one\"\"\"; open(t)\n", "OSError"));
        assert!(has("t = f'{open(\"\\'\")}'\n", "OSError"));
        assert!(has("raise BrokenPipeError()\n", "ConnectionError"));
    }
}
