//! What every Python program starts with, written in Python: the
//! exception hierarchy. It is parsed like the program and its classes
//! come first, so `raise ValueError("x")` names an ordinary class and a
//! library error becomes an instance of one.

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
        args = self.args
        count = len(args)
        if count == 0:
            return ""
        if count == 1:
            return str(args[0])
        return str(args)
    def __repr__(self) -> str:
        args = self.args
        if len(args) == 1:
            return type(self).__name__ + "(" + repr(args[0]) + ")"
        return type(self).__name__ + repr(args)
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
        args = self.args
        if self._text:
            return self._text
        if len(args) == 1:
            return repr(args[0])
        return "" if len(args) == 0 else str(args)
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
class StopIteration(Exception):
    def __init__(self, *args: Any):
        self.args = args
        self.value: Any = args[0] if len(args) > 0 else None
class AssertionError(Exception):
    pass
"#;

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

/// The classes a program has when it names one, each with its base and
/// what else calls for it: a piece of source text whose code raises it.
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

/// The prelude of a program made of `texts`: the classes every program
/// has, and those of the rest that one of the texts calls for.
pub(crate) fn source<'t>(texts: impl Iterator<Item = &'t str>) -> String {
    let mut wanted = vec![false; NAMED.len()];
    let mut prints_to = false;
    let mut aliased = [false; OS_ERROR_NAMES.len()];
    for text in texts {
        prints_to |= text.contains("file");
        for (at, (name, _, triggers)) in NAMED.iter().enumerate() {
            wanted[at] =
                wanted[at] || text.contains(name) || triggers.iter().any(|t| text.contains(t));
        }
        for (at, name) in OS_ERROR_NAMES.iter().enumerate() {
            aliased[at] |= text.contains(name);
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
    out
}
