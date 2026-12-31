# Classes and attribute names held in variables.
class Shape:
    def __init__(self, n):
        self.n = n

    def area(self):
        return self.n * self.n


class Dot(Shape):
    pass


def is_a(x, kind):
    return isinstance(x, kind)


print(is_a(1, int), is_a(True, int), is_a("a", (int, str)), is_a(1.5, (int, str)))
print(is_a(Dot(1), Shape), is_a(Shape(1), Dot), is_a(3, Shape), is_a(Dot(1), (int, Dot)))
print(is_a(KeyError("a"), LookupError), is_a(KeyError("a"), ValueError))


def attempt(errors, e):
    try:
        raise e
    except errors as caught:
        return "caught " + type(caught).__name__


print(attempt(ValueError, ValueError(1)), attempt((KeyError, OSError), OSError("x")))
try:
    attempt(KeyError, ValueError(3))
except ValueError as e:
    print("passed on", e)

s = Shape(3)
for name in ["n", "area", "missing"]:
    print(name, hasattr(s, name))
print(getattr(s, "n"), getattr(s, "area")(), getattr(s, "missing", 0))


def read(x, name):
    return getattr(x, name)


setattr(s, "n", 5)
print(read(s, "n"), read(s, "area")())
try:
    read(s, "missing")
except AttributeError as e:
    print(e)
kinds = {"shape": Shape, "dot": Dot}
print([type(kinds[k](2)).__name__ for k in sorted(kinds)])
