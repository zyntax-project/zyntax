# Functions as objects: names, documentation, attributes, identity.
def area(w, h):
    """The area of a rectangle."""
    return w * h


def bare():
    pass


print(area.__name__, area.__doc__, bare.__doc__)


def name_of(f):
    return f.__name__


print(name_of(area), name_of(bare), name_of(lambda: 1))
area.calls = 0
area.calls += 2
area.note = "x"
print(area.calls, area.note, hasattr(area, "calls"), hasattr(bare, "calls"))
print(getattr(area, "missing", None))
try:
    print(bare.missing)
except AttributeError as e:
    print(e)
same = area
print(same is area, same == area, area is bare)
print(area in [bare, area], {area: 1}[area])


def counter():
    counter.n += 1
    return counter.n


counter.n = 0
counter()
print(counter(), callable(counter), callable(3))


class Point:
    """A point."""

    scale = 2

    def __init__(self, x):
        self.x = x

    def scaled(self, by=1):
        return self.x * by * self.scale


print(Point.__name__, Point.__doc__)
unbound = Point.scaled
print(unbound(Point(3)), unbound(Point(3), 5), list(map(Point.scaled, [Point(1), Point(2)])))


def apply(f):
    return f(1)


print(apply(Point(4).scaled))
print(apply(abs))
