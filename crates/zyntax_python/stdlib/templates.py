# `template.format(...)` of a template known only when the program runs.


def _member(value, path: str) -> Any:
    found: Any = value
    at = 0
    n = len(path)
    while at < n:
        if path[at] == ".":
            end = at + 1
            while end < n and path[end] not in ".[":
                end += 1
            if end == at + 1:
                raise ValueError("Empty attribute in format string")
            found = getattr(found, path[at + 1 : end])
            at = end
        elif path[at] == "[":
            end = path.find("]", at)
            if end < 0:
                raise ValueError("expected '}' before end of string")
            key = path[at + 1 : end]
            if key == "":
                raise ValueError("Empty attribute in format string")
            found = found[int(key)] if key.isdigit() else found[key]
            at = end + 1
        else:
            raise ValueError("Only '.' or '[' may follow ']' in format field specifier")
    return found


class _Fields:
    def __init__(self, args: list[Any], named: dict[str, Any]):
        self.args = args
        self.named = named
        self.next = 0
        self.numbered = False

    def value(self, name: str) -> Any:
        end = 0
        while end < len(name) and name[end] not in ".[":
            end += 1
        first = name[:end]
        if first == "" or first.isdigit():
            if first == "":
                if self.numbered:
                    raise ValueError(
                        "cannot switch from manual field specification to automatic field numbering"
                    )
                index = self.next
                self.next += 1
            else:
                if self.next > 0:
                    raise ValueError(
                        "cannot switch from automatic field numbering to manual field specification"
                    )
                self.numbered = True
                index = int(first)
            if index >= len(self.args):
                raise IndexError(
                    f"Replacement index {index} out of range for positional args tuple"
                )
            return _member(self.args[index], name[end:])
        return _member(self.named[first], name[end:])

    def fill(self, template: str, depth: int) -> str:
        if depth > 1:
            raise ValueError("Max string recursion exceeded")
        out: list[str] = []
        at = 0
        n = len(template)
        while at < n:
            start = at
            while at < n and template[at] not in "{}":
                at += 1
            out.append(template[start:at])
            if at == n:
                break
            if template[at : at + 2] in ("{{", "}}"):
                out.append(template[at])
                at += 2
                continue
            if template[at] == "}":
                raise ValueError("Single '}' encountered in format string")
            at += 1
            if at == n:
                raise ValueError("Single '{' encountered in format string")
            start = at
            open_fields = 1
            while at < n:
                if template[at] == "{":
                    open_fields += 1
                elif template[at] == "}":
                    open_fields -= 1
                    if open_fields == 0:
                        break
                at += 1
            if at == n:
                raise ValueError("expected '}' before end of string")
            out.append(self.field(template[start:at], depth))
            at += 1
        return "".join(out)

    def field(self, text: str, depth: int) -> str:
        end = 0
        inside = False
        while end < len(text) and (inside or text[end] not in "!:"):
            if text[end] == "[":
                inside = True
            elif text[end] == "]":
                inside = False
            end += 1
        found: Any = self.value(text[:end])
        if text[end : end + 1] == "!":
            kind = text[end + 1 : end + 2]
            if kind == "r":
                found = repr(found)
            elif kind == "s":
                found = str(found)
            elif kind == "a":
                found = ascii(found)
            elif kind == "":
                raise ValueError("unmatched '{' in format spec")
            else:
                raise ValueError(
                    f"Unknown conversion specifier {kind}"
                )
            end += 2
        spec = text[end + 1 :]
        if "{" in spec or "}" in spec:
            spec = self.fill(spec, depth + 1)
        return format(found, spec)


def fill(template: str, args: list[Any], named: dict[str, Any]) -> str:
    return _Fields(args, named).fill(template, 0)
