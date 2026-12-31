# `*args`, `**kwargs`, keyword-only and positional-only parameters, called
# by name and through values.


def full(a, /, b, *rest, c, d=4, **extra):
    return (a, b, rest, c, d, extra)


print(full(1, 2, c=3))
print(full(1, 2, 3, 4, c=5, d=6, e=7))
print(full(*[1, 2, 3], **{"c": 4, "z": 5}))
held = full
print(held(1, b=2, c=3), held(1, 2, 9, c=3, y=0))


def only(*, x, y=2):
    return x - y


print(only(x=5), only(y=1, x=1))
table = {"full": full, "only": only}
print(table["only"](x=9, y=4))


def forward(fn, *args, **kwargs):
    return fn(*args, **kwargs)


print(forward(full, 1, 2, c=3, q=8), forward(only, x=1), forward(max, 2, 5), forward(min, [4, 3]))


def merge(first, *others, sep="-"):
    return sep.join([first, *others])


parts = ["b", "c"]
print(merge("a", *parts), merge("a", *parts, "d", sep="+"), merge(*parts))

add = lambda *xs, start=0: start + sum(xs)
print(add(), add(1, 2), add(1, 2, start=10))


def wrong(fn, *args, **kwargs):
    try:
        print(fn(*args, **kwargs))
    except TypeError as e:
        print(e)


wrong(full)
wrong(full, 1, 2)
wrong(only)
wrong(only, 1, x=2)
wrong(only, x=1, z=3)
wrong(merge, "a", first="b")


class Shape:
    def __init__(self, name, *sides, closed=True):
        self.name = name
        self.sides = sides
        self.closed = closed

    def describe(self, *, short=False):
        return self.name if short else f"{self.name}{self.sides}{self.closed}"


s = Shape("tri", 3, 4, 5, closed=False)
print(s.describe(), s.describe(short=True))
make = Shape
print(make("dot").describe(), make("seg", 1).describe())
xs = [1, 2, 3]
print(*xs)
print("a", *xs, sep="-", end=";\n")
print(*(x * x for x in xs), *"hi")
