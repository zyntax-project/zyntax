# The functions of `os.path` that work on the text of a path. What they ask the file
# system they ask the host.

import os
import __hostos


def isabs(p):
    return p.startswith("/")


def join(first, *rest):
    path = first
    for part in rest:
        if part.startswith("/"):
            path = part
        elif path == "" or path.endswith("/"):
            path = path + part
        else:
            path = path + "/" + part
    return path


def split(p):
    i = p.rfind("/") + 1
    head = p[:i]
    tail = p[i:]
    if head != "" and head != "/" * len(head):
        head = head.rstrip("/")
    return head, tail


def splitext(p):
    sep = p.rfind("/")
    dot = p.rfind(".")
    if dot <= sep:
        return p, ""
    # A leading dot of the name is part of the name.
    i = sep + 1
    while i < dot and p[i] == ".":
        i += 1
    if i == dot:
        return p, ""
    return p[:dot], p[dot:]


def normpath(p):
    if p == "":
        return "."
    rooted = p.startswith("/")
    leading = 0
    if rooted:
        leading = 1
        if p.startswith("//") and not p.startswith("///"):
            leading = 2
    parts = []
    for part in p.split("/"):
        if part == "" or part == ".":
            continue
        if part != ".." or (not rooted and (len(parts) == 0 or parts[len(parts) - 1] == "..")):
            parts.append(part)
        elif len(parts) > 0:
            parts.pop()
    out = "/".join(parts)
    if rooted:
        out = "/" * leading + out
    if out == "":
        return "."
    return out


def commonprefix(paths):
    if len(paths) == 0:
        return ""
    low = min(paths)
    high = max(paths)
    i = 0
    while i < len(low) and i < len(high) and low[i] == high[i]:
        i += 1
    return low[:i]


def isfile(path) -> bool:
    return __hostos.kind(str(path)) == 1


def isdir(path) -> bool:
    return __hostos.kind(str(path)) == 2


def getsize(path) -> int:
    size: int = __hostos.size(str(path))
    if size < 0:
        raise FileNotFoundError("[Errno 2] No such file or directory: " + repr(str(path)))
    return size


def abspath(path) -> str:
    p = str(path)
    if not p.startswith("/"):
        p = __hostos.getcwd() + "/" + p
    return normpath(p)


def relpath(path, start=".") -> str:
    there = [part for part in abspath(path).split("/") if part != ""]
    here = [part for part in abspath(start).split("/") if part != ""]
    shared = 0
    while shared < len(there) and shared < len(here) and there[shared] == here[shared]:
        shared += 1
    parts = [".."] * (len(here) - shared) + there[shared:]
    return "/".join(parts) if len(parts) > 0 else "."


def expanduser(path) -> str:
    p = str(path)
    if p != "~" and not p.startswith("~/"):
        return p
    for line in __hostos.environ().split("\0"):
        if line.startswith("HOME="):
            return line[5:].rstrip("/") + p[1:]
    return p


def exists(path) -> bool:
    return __hostos.kind(str(path)) != 0


def dirname(path) -> str:
    return os.path.dirname(str(path))


def basename(path) -> str:
    return os.path.basename(str(path))
