import heapq
from fractions import Fraction
xs = list(range(10))
del xs[2:5]
print(xs)
del xs[5:]
print(xs)
del xs[:1]
ys = xs
del ys[:]
print(xs, ys)


class Row:
    def __init__(self):
        self.cells = [1, 2, 3]


r = Row()
del r.cells[1:2]
print(r.cells)
print(type(Fraction(1, 2)), type(Fraction(1, 2)).__name__, type(r))


def show(v):
    return type(v).__name__


print([show(v) for v in [Fraction(1, 3), r, 1, "a"]])
