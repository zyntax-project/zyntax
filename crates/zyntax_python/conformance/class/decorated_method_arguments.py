# The wrapper of a decorated method receives what the caller passed.
import functools


def need(fn):
    def w(self, *a, **k):
        if len(a) != 1:
            return "bad arity " + str(len(a))
        return fn(self, *a, **k)
    return w


def log(fn):
    @functools.wraps(fn)
    def w(*a, **k):
        print(len(a), sorted(k.items()))
        return fn(*a, **k)
    return w


def times(n):
    def outer(fn):
        def w(self, *a, **k):
            return [fn(self, *a, **k) for _ in range(n)]
        return w
    return outer


def more(fn):
    def w(self, *a):
        return fn(self, *a, 10)
    return w


def one(fn):
    def w(self, n=7):
        return fn(self, n, n)
    return w


def register(fn):
    names.append("seen")
    return fn


def pick(flag):
    def same(fn):
        return fn

    def twice(fn):
        def w(self, *a):
            return fn(self, *a) * 2
        return w
    if flag:
        return same
    return twice


names = []


class B:
    def __init__(self):
        self.base = 100

    @need
    def go(self, x, y=2):
        return x + y

    @log
    def show(self, x=3, y=2):
        return x + y + self.base

    @times(2)
    def many(self, x, y=5, *, z=1):
        return (x, y, z)

    @more
    def plus(self, a, b):
        return a + b

    @one
    def mul(self, a, b=100):
        return a * b

    @register
    def kept(self, x, y=4):
        return x * y

    @pick(False)
    def doubled(self, x, y=1):
        return x + y

    @log
    @need
    def both(self, x, y=9):
        return x + y


class D(B):
    def go(self, x, y=3):
        return super().go(x) + y


b = B()
print(b.go(1), b.go(1, 2), b.go(1, y=5))
print(b.show(), b.show(1), b.show(y=5), b.show(1, 2))
print(b.many(1), b.many(1, 2, z=3))
print(b.plus(5), b.mul(), b.mul(3))
print(b.kept(2), b.kept(2, 2), b.kept(y=3, x=1), names)
print(b.doubled(4), b.doubled(4, 2))
print(b.both(1), b.both(1, 2))
print(D().go(1))
