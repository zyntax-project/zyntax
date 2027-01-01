# Arguments are evaluated as they are written, whatever parameter each names.
def t(x):
    print('t', x); return x
def f(a, b, c=0): return (a, b, c)
print(f(t(1), c=t(2), b=t(3)))
class K:
    def __init__(self, a, b, c=0): self.a, self.b, self.c = a, b, c
    def m(self, x, y=5, *, z=1): return (x, y, z)
k = K(c=t(1), a=t(2), b=t(3)); print(k.a, k.b, k.c)
print(k.m(z=t(1), y=t(2), x=t(3)))
it = iter([1, 2, 3])
print(f(c=next(it), b=next(it), a=next(it)))
def g(*a, **k): return a, k
print(g(t(1), z=t(2), y=t(3)))
def h(a, *, b, c): return (a, b, c)
print(h(c=t(1), b=t(2), a=t('s')))
xs = [3, 2, 1]
print(f(c=xs.pop(), a=xs.pop(), b=xs.pop()))
from dataclasses import dataclass
@dataclass
class P:
    x: int
    y: int = 0
print(P(y=t(1), x=t(2)))
h2 = lambda a, b: (a, b)
print(h2(b=t(1), a=t(2)))
def rest_kw(a, b=0, **k):
    return (a, b, k)
def rest_both(a, *r, b=0):
    return (a, r, b)
print(rest_kw(t(1), **{"a1": t(2)}, c=t(3)))
print(rest_kw(z=t(1), a=t(2)))
print(rest_kw(b=t(1), z=t(2), a=t(3)))
print(rest_both(t(1), t(2), t(3), b=t(4)))
