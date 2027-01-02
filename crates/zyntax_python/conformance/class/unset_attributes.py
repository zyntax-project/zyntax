# An attribute is there once it is stored, and not before.
import copy


class Lazy:
    def get(self):
        if not hasattr(self, "_kept"):
            self._kept = 41
        self._kept += 1
        return self._kept

    def made(self):
        try:
            return self._made
        except AttributeError as e:
            print(e)
            self._made = [1, 2]
            return self._made


z = Lazy()
print(z.get(), z.get(), z.made(), z.made())


class Maybe:
    def __init__(self, v):
        if v:
            self.x = v

    def put(self, v):
        self.x = v


a, b = Maybe(0), Maybe(3)
print(hasattr(a, "x"), hasattr(b, "x"), getattr(a, "x", "none"), b.x)
try:
    print(a.x)
except AttributeError as e:
    print(e)
a.put(5)
print(a.x, hasattr(a, "x"))
c = copy.copy(Maybe(0))
print(hasattr(c, "x"), hasattr(copy.copy(a), "x"))


class Base:
    def __init__(self):
        self.reset()

    def reset(self):
        self.n = 0


class Full(Base):
    def __init__(self):
        super().__init__()
        self.m = self.n + 1


class Short(Base):
    def __init__(self):
        self.m = 7


for o in [Full(), Short()]:
    try:
        print(o.m, o.n)
    except AttributeError as e:
        print(e)

p = Full()
p.extra = "e"
print(p.extra, hasattr(Full(), "extra"))
del p.extra
print(hasattr(p, "extra"))
try:
    del p.extra
except AttributeError as e:
    print("deleted twice")


class Other:
    def put(self, n):
        self.n = n


held = Other()
for o in [Full(), held]:
    try:
        print(o.n)
    except AttributeError as e:
        print(e)
held.put(9)
print([o.n for o in [Full(), held]])


class Guard:
    def __enter__(self):
        self.t = 1
        return self

    def __exit__(self, *exc):
        self.took = self.t + 1
        print(exc[0] is None, exc[1])
        return True


with Guard() as g:
    print(hasattr(g, "took"))
print(g.took)
with g:
    raise ValueError("seen")
