# `json.loads` and `json.load`: JSON text read into dicts, lists, strings,
# numbers, booleans and None. `json.dumps` of a value alone is the host's;
# with options it is the writer here.

import json
import __bigint


class JSONDecodeError(ValueError):
    def __init__(self, msg: str, doc: str, pos: int):
        self.msg: str = msg
        self.doc: str = doc
        self.pos: int = pos
        self.lineno: int = doc.count("\n", 0, pos) + 1
        self.colno: int = pos - doc.rfind("\n", 0, pos)
        ValueError.__init__(self, msg + ": line " + str(self.lineno) + " column " + str(self.colno)
                            + " (char " + str(pos) + ")")


class _Reader:
    def __init__(self, text):
        self.text = text
        self.at = 0

    def fail(self, what, at=-1):
        raise JSONDecodeError(what, self.text, self.at if at < 0 else at)

    def skip(self):
        while self.at < len(self.text) and self.text[self.at] in " \t\n\r":
            self.at += 1

    def value(self):
        self.skip()
        if self.at >= len(self.text):
            self.fail("Expecting value")
        c = self.text[self.at]
        if c == "{":
            return self.obj()
        if c == "[":
            return self.array()
        if c == '"':
            return self.string()
        if self.text.startswith("true", self.at):
            self.at += 4
            return True
        if self.text.startswith("false", self.at):
            self.at += 5
            return False
        if self.text.startswith("null", self.at):
            self.at += 4
            return None
        if self.text.startswith("NaN", self.at):
            self.at += 3
            return float("nan")
        if self.text.startswith("Infinity", self.at):
            self.at += 8
            return float("inf")
        if self.text.startswith("-Infinity", self.at):
            self.at += 9
            return float("-inf")
        return self.number()

    def number(self):
        start = self.at
        if self.at < len(self.text) and self.text[self.at] == "-":
            self.at += 1
        digits = 0
        while self.at < len(self.text) and self.text[self.at] in "0123456789":
            self.at += 1
            digits += 1
        if digits == 0:
            self.at = start
            self.fail("Expecting value")
        real = False
        if self.at < len(self.text) and self.text[self.at] == ".":
            real = True
            self.at += 1
            while self.at < len(self.text) and self.text[self.at] in "0123456789":
                self.at += 1
        if self.at < len(self.text) and self.text[self.at] in "eE":
            real = True
            self.at += 1
            if self.at < len(self.text) and self.text[self.at] in "+-":
                self.at += 1
            while self.at < len(self.text) and self.text[self.at] in "0123456789":
                self.at += 1
        piece = self.text[start:self.at]
        if real:
            return float(piece)
        if len(piece) < 19:
            return int(piece)
        return __bigint.parse(piece, 10)

    def string(self):
        start = self.at
        self.at += 1
        out = []
        while True:
            if self.at >= len(self.text):
                self.fail("Unterminated string starting at", start)
            c = self.text[self.at]
            if c == '"':
                self.at += 1
                return "".join(out)
            if c == "\\":
                self.at += 1
                if self.at >= len(self.text):
                    self.fail("Unterminated string starting at", start)
                e = self.text[self.at]
                if e == "n":
                    out.append("\n")
                elif e == "t":
                    out.append("\t")
                elif e == "r":
                    out.append("\r")
                elif e == "b":
                    out.append("\b")
                elif e == "f":
                    out.append("\f")
                elif e == "u":
                    code = 0
                    for digit in self.text[self.at + 1:self.at + 5].lower():
                        code = code * 16 + "0123456789abcdef".index(digit)
                    self.at += 4
                    out.append(chr(code))
                else:
                    out.append(e)
                self.at += 1
            else:
                out.append(c)
                self.at += 1

    def array(self):
        self.at += 1
        items = []
        self.skip()
        if self.at < len(self.text) and self.text[self.at] == "]":
            self.at += 1
            return items
        while True:
            items.append(self.value())
            self.skip()
            if self.at >= len(self.text):
                self.fail("Expecting ',' delimiter")
            if self.text[self.at] == ",":
                self.at += 1
            elif self.text[self.at] == "]":
                self.at += 1
                return items
            else:
                self.fail("Expecting ',' delimiter")

    def obj(self):
        self.at += 1
        out = {}
        self.skip()
        if self.at < len(self.text) and self.text[self.at] == "}":
            self.at += 1
            return out
        while True:
            self.skip()
            if self.at >= len(self.text) or self.text[self.at] != '"':
                self.fail("Expecting property name enclosed in double quotes")
            key = self.string()
            self.skip()
            if self.at >= len(self.text) or self.text[self.at] != ":":
                self.fail("Expecting ':' delimiter")
            self.at += 1
            out[key] = self.value()
            self.skip()
            if self.at >= len(self.text):
                self.fail("Expecting ',' delimiter")
            if self.text[self.at] == ",":
                self.at += 1
            elif self.text[self.at] == "}":
                self.at += 1
                return out
            else:
                self.fail("Expecting ',' delimiter")


def loads(text):
    reader = _Reader(text)
    result = reader.value()
    reader.skip()
    if reader.at < len(text):
        reader.fail("Extra data")
    return result


def load(f):
    return loads(f.read())


class _Writer:
    def __init__(self, ensure_ascii: bool, indent: Any, separators: Any, default: Any, sort_keys: bool):
        self.ensure_ascii: bool = ensure_ascii
        # The text one level is indented by, and whether there are lines.
        self.lines: bool = indent is not None
        self.step: str = ""
        if isinstance(indent, int):
            self.step = " " * int(indent)
        elif isinstance(indent, str):
            self.step = str(indent)
        self.comma: str = "," if self.lines else ", "
        self.colon: str = ": "
        if separators is not None:
            self.comma = separators[0]
            self.colon = separators[1]
        self.default: Any = default
        self.sort_keys: bool = sort_keys
        self.out: list[str] = []

    def string(self, s: str) -> str:
        if self.ensure_ascii:
            return json.dumps(s)
        pieces = ['"']
        for c in s:
            if c == '"':
                pieces.append('\\"')
            elif c == "\\":
                pieces.append("\\\\")
            elif c < " ":
                pieces.append(json.dumps(c)[1:-1])
            else:
                pieces.append(c)
        pieces.append('"')
        return "".join(pieces)

    def key(self, k: Any) -> str:
        if isinstance(k, str):
            return k
        if k is None or isinstance(k, (bool, int, float)):
            return json.dumps(k)
        raise TypeError("keys must be str, int, float, bool or None, not " + type(k).__name__)

    def line(self, depth: int):
        if self.lines:
            self.out.append("\n" + self.step * depth)

    def value(self, v: Any, depth: int):
        if isinstance(v, str):
            self.out.append(self.string(v))
        elif v is None or isinstance(v, (bool, int, float)):
            self.out.append(json.dumps(v))
        elif isinstance(v, (list, tuple)):
            if len(v) == 0:
                self.out.append("[]")
                return
            self.out.append("[")
            first = True
            for item in v:
                if not first:
                    self.out.append(self.comma)
                first = False
                self.line(depth + 1)
                self.value(item, depth + 1)
            self.line(depth)
            self.out.append("]")
        elif isinstance(v, dict):
            if len(v) == 0:
                self.out.append("{}")
                return
            self.out.append("{")
            keys: list[Any] = list(v)
            if self.sort_keys:
                keys.sort()
            first = True
            for k in keys:
                if not first:
                    self.out.append(self.comma)
                first = False
                self.line(depth + 1)
                self.out.append(self.string(self.key(k)))
                self.out.append(self.colon)
                self.value(v[k], depth + 1)
            self.line(depth)
            self.out.append("}")
        elif self.default is not None:
            self.value(self.default(v), depth)
        else:
            raise TypeError("Object of type " + type(v).__name__ + " is not JSON serializable")


def dumps(obj, *, ensure_ascii=True, indent=None, separators=None, default=None, sort_keys=False) -> str:
    writer = _Writer(ensure_ascii, indent, separators, default, sort_keys)
    writer.value(obj, 0)
    return "".join(writer.out)


def dump(obj, fp: Any, **options):
    fp.write(dumps(obj, **options))
