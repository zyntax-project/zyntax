# `@` and `*` are two operators, also between values whose kinds are only
# known while running.
class Grid:
    def __init__(self, n):
        self.n = n

    def __matmul__(self, other):
        return "matmul"

    def __rmatmul__(self, other):
        return "rmatmul"

    def __mul__(self, k):
        if isinstance(k, float):
            return NotImplemented
        return "mul"


class Times:
    def __mul__(self, other):
        return "times"


def at(a, b):
    return a @ b


def times(a, b):
    return a * b


def both(a, b):
    return a & b


def tell(f, a, b):
    try:
        print(f.__name__, f(a, b))
    except TypeError as e:
        print(f.__name__, "TypeError", e)


g = Grid(3)
for a, b in [(g, 2), (2, g), (g, g), (g, "x"), (Times(), g), (Times(), 2), (2, 3), (1.5, 2.5), ([1], 2)]:
    tell(at, a, b)
for a, b in [(g, 2), (g, 1.5), (Times(), 2), (6, 7), ("ab", 2)]:
    tell(times, a, b)
for a, b in [(6, 3), (1.5, 2.5)]:
    tell(both, a, b)
