# The standard `pathlib` module's `Path`, for paths with `/`.

import __hostos
import __os


# `text` without empty and `.` parts.
def _tidy(text: str) -> str:
    rooted = text.startswith("/")
    parts = [part for part in text.split("/") if part != "" and part != "."]
    body = "/".join(parts)
    if rooted:
        # Exactly two slashes at the start are kept, as the system may
        # give them a meaning.
        return ("//" if text.startswith("//") and not text.startswith("///") else "/") + body
    return body if body != "" else "."


def _join(base: str, more: str) -> str:
    if more.startswith("/") or base == "":
        return more
    return base + "/" + more


# Whether `name` matches the shell pattern `pattern`.
def _matches(name: str, pattern: str) -> bool:
    i = 0
    j = 0
    star = -1
    mark = 0
    while i < len(name):
        if j < len(pattern) and pattern[j] == "*":
            star = j
            mark = i
            j += 1
            continue
        step = _one(name[i], pattern, j) if j < len(pattern) else 0
        if step > 0:
            i += 1
            j += step
        elif star >= 0:
            mark += 1
            i = mark
            j = star + 1
        else:
            return False
    while j < len(pattern) and pattern[j] == "*":
        j += 1
    return j == len(pattern)


# How much of the pattern at `j` the character `c` takes, 0 when it does not
# match.
def _one(c: str, pattern: str, j: int) -> int:
    if pattern[j] == "?":
        return 1
    if pattern[j] == "[":
        end = pattern.find("]", j + 2)
        if end > 0:
            body = pattern[j + 1:end]
            negated = body.startswith("!")
            if negated:
                body = body[1:]
            found = False
            k = 0
            while k < len(body):
                if k + 2 < len(body) and body[k + 1] == "-":
                    if body[k] <= c and c <= body[k + 2]:
                        found = True
                    k += 3
                else:
                    if body[k] == c:
                        found = True
                    k += 1
            return end - j + 1 if found != negated else 0
    return 1 if pattern[j] == c else 0


class Path:
    def __init__(self, *segments: Any):
        text = ""
        for segment in segments:
            if not isinstance(segment, (str, Path)):
                raise TypeError("argument should be a str or an os.PathLike object where __fspath__ returns a str, not '"
                                + type(segment).__name__ + "'")
            text = _join(text, str(segment))
        self._text: str = _tidy(text)

    def __str__(self) -> str:
        return self._text

    def __repr__(self) -> str:
        return "PosixPath(" + repr(self._text) + ")"

    def __fspath__(self) -> str:
        return self._text

    def __hash__(self) -> int:
        return hash(self._text)

    def __eq__(self, other) -> bool:
        return isinstance(other, Path) and self._text == other._text

    def __lt__(self, other) -> Any:
        return self.parts < other.parts if isinstance(other, Path) else NotImplemented

    def __le__(self, other) -> Any:
        return self.parts <= other.parts if isinstance(other, Path) else NotImplemented

    def __gt__(self, other) -> Any:
        return self.parts > other.parts if isinstance(other, Path) else NotImplemented

    def __ge__(self, other) -> Any:
        return self.parts >= other.parts if isinstance(other, Path) else NotImplemented

    def __truediv__(self, other) -> Any:
        if isinstance(other, (str, Path)):
            return Path(self._text, other)
        return NotImplemented

    def __rtruediv__(self, other) -> Any:
        if isinstance(other, str):
            return Path(other, self._text)
        return NotImplemented

    def joinpath(self, *others: Any):
        out = self._text
        for other in others:
            out = _join(out, str(other))
        return Path(out)

    @property
    def root(self) -> str:
        if not self._text.startswith("/"):
            return ""
        return "//" if self._text.startswith("//") else "/"

    @property
    def anchor(self) -> str:
        return self.root

    @property
    def parts(self) -> tuple[str, ...]:
        names = self._names()
        if self.root != "":
            names.insert(0, self.root)
        return tuple(names)

    def _names(self) -> list[str]:
        if self._text == ".":
            return []
        return [part for part in self._text.split("/") if part != ""]

    @property
    def name(self) -> str:
        names = self._names()
        return names[-1] if len(names) > 0 else ""

    @property
    def suffix(self) -> str:
        name = self.name
        dot = name.rfind(".")
        return name[dot:] if 0 < dot and name.lstrip(".").find(".") >= 0 else ""

    @property
    def suffixes(self) -> list[str]:
        pieces = self.name.lstrip(".").split(".")
        return ["." + piece for piece in pieces[1:]]

    @property
    def stem(self) -> str:
        name = self.name
        return name[:len(name) - len(self.suffix)]

    @property
    def parent(self):
        names = self._names()
        return Path(self.root + "/".join(names[:-1]))

    @property
    def parents(self) -> list[Any]:
        out: list[Any] = []
        here = self
        while True:
            above = here.parent
            if above._text == here._text:
                return out
            out.append(above)
            here = above

    def with_name(self, name: str):
        if self.name == "":
            raise ValueError(repr(self) + " has an empty name")
        return self.parent / name

    def with_stem(self, stem: str):
        return self.with_name(stem + self.suffix)

    def with_suffix(self, suffix: str):
        if suffix != "" and (not suffix.startswith(".") or suffix == "."):
            raise ValueError("Invalid suffix " + repr(suffix))
        return self.with_name(self.stem + suffix)

    def is_absolute(self) -> bool:
        return self._text.startswith("/")

    def as_posix(self) -> str:
        return self._text

    def is_relative_to(self, other: Any) -> bool:
        base = Path(str(other))
        names = base._names()
        return base.root == self.root and self._names()[:len(names)] == names

    def relative_to(self, other: Any):
        if not self.is_relative_to(other):
            raise ValueError(repr(self._text) + " is not in the subpath of " + repr(str(other)))
        return Path("/".join(self._names()[len(Path(str(other))._names()):]))

    def match(self, pattern: str) -> bool:
        wanted = Path(pattern)
        names = self._names()
        globs = wanted._names()
        if wanted.root != "" and (self.root == "" or len(globs) != len(names)):
            return False
        if len(globs) > len(names):
            return False
        rest = names[len(names) - len(globs):]
        for name, glob in zip(rest, globs):
            if not _matches(name, glob):
                return False
        return True

    def exists(self) -> bool:
        return __hostos.kind(self._text) != 0

    def is_file(self) -> bool:
        return __hostos.kind(self._text) == 1

    def is_dir(self) -> bool:
        return __hostos.kind(self._text) == 2

    def absolute(self):
        return self if self.is_absolute() else Path(__hostos.getcwd(), self._text)

    def open(self, mode: str = "r") -> Any:
        if mode == "r" or mode == "rt":
            return open(self._text, "r")
        if mode == "w" or mode == "wt":
            return open(self._text, "w")
        if mode == "a" or mode == "at":
            return open(self._text, "a")
        if mode == "rb":
            return open(self._text, "rb")
        if mode == "wb":
            return open(self._text, "wb")
        if mode == "ab":
            return open(self._text, "ab")
        raise ValueError("invalid mode: " + repr(mode))

    def read_text(self, encoding=None) -> str:
        with open(self._text) as f:
            return f.read()

    def read_bytes(self) -> bytes:
        with open(self._text, "rb") as f:
            return f.read()

    def write_text(self, data: str, encoding=None) -> int:
        with open(self._text, "w") as f:
            f.write(data)
        return len(data)

    def write_bytes(self, data: bytes) -> int:
        with open(self._text, "wb") as f:
            f.write(data)
        return len(data)

    def touch(self, mode=0o666, exist_ok=True):
        if self.exists():
            if not exist_ok:
                __os._raise(17, self._text)
            return
        with open(self._text, "w") as f:
            f.write("")

    def unlink(self, missing_ok: bool = False):
        code: int = __hostos.change(5, self._text, "")
        if code != 2 or not missing_ok:
            __os._raise(code, self._text)

    def mkdir(self, mode=0o777, parents: bool = False, exist_ok: bool = False):
        if exist_ok and self.is_dir():
            return
        if parents and not self.exists():
            __os.makedirs(self._text)
            return
        __os.mkdir(self._text)

    def rmdir(self):
        __os.rmdir(self._text)

    def rename(self, target: Any):
        __os.rename(self._text, str(target))
        return Path(str(target))

    def replace(self, target: Any):
        return self.rename(target)

    def iterdir(self):
        for name in __os.listdir(self._text):
            yield self / name

    def glob(self, pattern: str):
        yield from self._glob(Path(pattern)._names())

    def rglob(self, pattern: str):
        yield from self._glob(["**"] + Path(pattern)._names())

    def _glob(self, globs: list[str]):
        if len(globs) == 0:
            yield self
            return
        if not self.is_dir():
            return
        first = globs[0]
        rest = globs[1:]
        if first == "**":
            if len(rest) > 0:
                yield from self._glob(rest)
            else:
                yield self
            for name in __os.listdir(self._text):
                inner = self / name
                if inner.is_dir():
                    yield from inner._glob(globs)
            return
        for name in __os.listdir(self._text):
            if _matches(name, first):
                yield from (self / name)._glob(rest)

    @staticmethod
    def cwd():
        return Path(__hostos.getcwd())

    @staticmethod
    def home():
        return Path(__os.environ["HOME"])
