# A function value stays the function it was made from when the function
# is compiled again.
from functools import partial


def power(base, exponent, plus=0):
    total = 1
    for _ in range(exponent):
        total = total * base % 1000003
    return total + plus


def first(x):
    return x + 1


def second(x):
    return x + 2


def third(x):
    return x + 3


class Node:
    def __init__(self, n):
        self.n = n


cube = partial(power, exponent=3)
steps = [first, second, third]
kinds = [Node, first]
total = 0
for i in range(60000):
    total += cube(i, plus=1)
    f = steps[i % 3]
    total += f(i)
print(total, cube(5, plus=1))
print([f(10) for f in steps], [f.__name__ for f in steps])
print(isinstance(kinds[0](3), Node), kinds[0] is Node, kinds[1] is first)
f = second if total else third
print(f(1), f is second)
