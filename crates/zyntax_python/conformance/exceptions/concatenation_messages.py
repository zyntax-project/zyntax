import random
from fractions import Fraction


class M:
    pass


def add(a, b):
    return a + b


for left in ("a", [1], (1,), b"a", 3, {1}):
    try:
        add(left, M())
    except TypeError as e:
        print(e)
for make in (
    lambda: "a" + M(),
    lambda: [1] + M(),
    lambda: (1,) + M(),
    lambda: b"a" + M(),
    lambda: 1 + M(),
):
    try:
        make()
    except TypeError as e:
        print(e)

print(round(Fraction(7, 2)), round(Fraction(5, 2)), round(Fraction(-5, 2)), round(Fraction(10, 3)))
print(repr(round(Fraction(22, 7), 2)), repr(round(Fraction(1255, 2), -1)))

random.seed(1)
print([round(random.betavariate(1, 2), 6), round(random.gammavariate(2.5, 1), 6)])
print([round(random.paretovariate(3), 6), round(random.weibullvariate(1, 2), 6)])
print(round(random.Random(4).gammavariate(0.5, 2), 6))


def within(x, box):
    return x in box


for box in (5, None):
    try:
        within(1, box)
    except TypeError as e:
        print(e)
