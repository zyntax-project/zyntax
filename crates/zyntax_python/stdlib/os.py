# The part of the standard `os` module about the process and the file system.

import __hostos

name = "posix"
sep = "/"
pathsep = ":"
linesep = "\n"
curdir = "."
pardir = ".."
extsep = "."
devnull = "/dev/null"


def _environment() -> dict[str, str]:
    out: dict[str, str] = {}
    for line in __hostos.environ().split("\0"):
        key, equals, value = line.partition("=")
        if equals != "":
            out[key] = value
    return out


environ: dict[str, str] = _environment()


def getenv(key, default=None) -> Any:
    return environ.get(key, default)


# Raise what the host's error number `code` is for the file `path`.
def _raise(code: int, path: str):
    if code == 0:
        return
    at = ": " + repr(path)
    if code == 2:
        raise FileNotFoundError("[Errno 2] No such file or directory" + at)
    if code == 17:
        raise FileExistsError("[Errno 17] File exists" + at)
    if code == 13:
        raise PermissionError("[Errno 13] Permission denied" + at)
    if code == 20:
        raise NotADirectoryError("[Errno 20] Not a directory" + at)
    if code == 21:
        raise IsADirectoryError("[Errno 21] Is a directory" + at)
    if code == 39 or code == 66:
        raise OSError("[Errno " + str(code) + "] Directory not empty" + at)
    raise OSError("[Errno " + str(code) + "]" + at)


def getcwd() -> str:
    return __hostos.getcwd()


def getpid() -> int:
    return __hostos.getpid()


def chdir(path):
    _raise(__hostos.change(4, str(path), ""), str(path))


def listdir(path=".") -> list[str]:
    where = str(path)
    _raise(__hostos.change(0, where, ""), where)
    names: str = __hostos.listdir(where)
    return names.split("\0") if names != "" else []


def mkdir(path, mode=0o777):
    _raise(__hostos.change(1, str(path), ""), str(path))


def makedirs(name, mode=0o777, exist_ok=False):
    path = str(name)
    if __hostos.kind(path) == 2:
        if not exist_ok:
            _raise(17, path)
        return
    head = path.rstrip("/").rpartition("/")[0]
    if head != "" and __hostos.kind(head) == 0:
        makedirs(head, mode, True)
    _raise(__hostos.change(1, path, ""), path)


def rmdir(path):
    _raise(__hostos.change(2, str(path), ""), str(path))


def rename(src, dst):
    _raise(__hostos.change(3, str(src), str(dst)), str(src))


def replace(src, dst):
    rename(src, dst)


def fspath(path) -> str:
    return str(path)


# The directories under `top`, each with the names of the directories and
# of the files in it.
def walk(top):
    where = str(top)
    if __hostos.kind(where) != 2:
        return
    dirs: list[str] = []
    files: list[str] = []
    for entry in listdir(where):
        if __hostos.kind(where + "/" + entry) == 2:
            dirs.append(entry)
        else:
            files.append(entry)
    yield where, dirs, files
    for entry in dirs:
        yield from walk(where.rstrip("/") + "/" + entry)
