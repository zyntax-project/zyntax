# A keyword named like the `*rest` of the function called goes to `**kw`.
def f(*a, **k):
    return a, k


def g(x, *args, y=2, **kw):
    return x, args, y, kw


def many(x, *args, **kw):
    return x, args, kw


class C:
    def __init__(self, *args, **kw):
        self.got = (args, kw)

    def log(self, level, *args, **kw):
        return level, args, kw


class D(C):
    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)


def through(h, *args, **kw):
    return h(*args, **kw)


def plain(x, *rest):
    return x, rest


def wrap(fn):
    def inner(*args, **kw):
        return fn(*args, **kw)
    return inner


@wrap
def late(x, *args, **kw):
    return x, args, kw


print(f(a=1), f(1, a=2), f(a=3, b=4), f(k=5, a=6))
print(g(1, args=3), g(x=1, args=3), g(y=5, x=1, args=(7,)))
print(many(x=1, args=2), many(1, 2, args=3))
d = {"args": 9, "x": 1}
print(f(**d), f(1, **d))
print(C(args=1).got, C(1, args=2).got, D(args=4).got)
print(C().log("info", args=3), C().log(level="warn", args=4))
print(through(f, a=1), through(many, 1, args=3), through(f, 1, kw=2))
print(late(1, args=2), late(x=1, args=(2,)))
for call in (lambda: plain(1, rest=2), lambda: plain(x=1, rest=(2,))):
    try:
        print(call())
    except TypeError as e:
        print(e)
