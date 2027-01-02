from collections import namedtuple
from typing import NamedTuple
def f(m):
    match m:
        case {"a": a, **rest}: return a, rest
        case [x] | (x, _): return x
        case {**r}: return r
    return None
print(f({"a":1,"b":2}), f([3]), f((4,5)), f({}), f(7), f({"z":1}))
P = namedtuple("P", "x y")
p = P(1, 2)
print(isinstance(p, tuple))
def f(v): return isinstance(v, tuple), isinstance(v, (list, tuple))
print(f(p), f((1,)), f([1]), f(3))
print(p[0:1], p[:], p[-1], list(p[1:]))
def g(v): return v[1:], v[-1], len(v)
print(g(p), g((1, 2)))
print(p == (1, 2), (1, 2) == p, p + (3,), hash(p) == hash((1, 2)), {p: 1}[(1, 2)] )
x, y = p
print(x, y, p < (1, 3), sorted([P(2, 1), P(1, 5)]))
class Point(NamedTuple):
    x: int
    y: int
Q = namedtuple("Q", "a b c")
def m(v):
    match v:
        case (x, y): return ("two", x, y)
        case [a, *rest]: return ("more", a, rest)
        case Point(x=1): return "never"
    return "no"
print(m(Point(1, 2)), m(Q(1, 2, 3)), m((5, 6)), m([1]), m("ab"), m(4))
match Point(1, 2):
    case (x, y): print(x, y)
match Point(3, 4):
    case Point(x, y): print(x, y)
match Point(3, 4):
    case (3, _): print("three")
vs = [Point(1, 1), Q(4, 5, 6), (7,)]
for v in vs:
    print(m(v))
match Point(5, 6), 7:
    case (a, b), c: print(a, b, c)
