# contextlib: generators as context managers, suppress, closing and
# nullcontext, and what `__exit__` is given.
import contextlib
from contextlib import closing, contextmanager, nullcontext, suppress


@contextmanager
def tag(name, out):
    out.append("<" + name + ">")
    try:
        yield name.upper()
    except KeyError as e:
        out.append("key " + str(e))
        raise
    except ValueError as e:
        out.append("value " + str(e))
    finally:
        out.append("</" + name + ">")


out = []
with tag("a", out) as a, tag("b", out) as b:
    out.append(a + b)
with tag("c", out):
    raise ValueError("kept in")
try:
    with tag("d", out):
        raise KeyError("goes on")
except KeyError as e:
    out.append("outside " + str(e))
print(out)


def early(out):
    with tag("r", out) as r:
        return r


out = []
print(early(out), out)

with suppress(KeyError, IndexError):
    [][3]
    print("not here")
with contextlib.suppress(LookupError):
    {}["a"]
try:
    with suppress(KeyError):
        int("x")
except ValueError:
    print("not suppressed")


class Door:
    def __init__(self):
        self.open = True

    def close(self):
        self.open = False


with closing(Door()) as door:
    print(door.open)
print(door.open)
with nullcontext(5) as five:
    print(five)


class Watch:
    def __enter__(self):
        return self

    def __exit__(self, kind, value, trace):
        print(kind is None, kind and kind.__name__, value)
        return kind is not None and issubclass(kind, ArithmeticError)


with Watch():
    pass
with Watch():
    1 / 0
try:
    with Watch():
        raise KeyError("k")
except KeyError:
    print("again")


@contextmanager
def broken():
    print("never yields")
    return
    yield


try:
    with broken():
        pass
except RuntimeError as e:
    print(e)
