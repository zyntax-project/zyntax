class C:
    n = 1
    tag = "c"
    def __init__(self, v=0): self.v = v
    @staticmethod
    def s(x, y=2): return x * y
    @classmethod
    def c(cls, x): return cls.tag, x
    @classmethod
    def make(cls, v): return cls(v)
    @staticmethod
    def many(*a, k=1, **kw): return a, k, kw
    def use(self, x): return self.s(x) + self.s(x, y=5)
    def who(self): return type(self).n, self.__class__.tag, type(self).__name__, self.__class__.__name__
    def again(self): return type(self)(self.v + 1)
    def __repr__(self): return f"{self.__class__.__name__}({self.v})"
class D(C):
    tag = "d"
    n = 7
class E(C):
    @staticmethod
    def s(x, y=3): return -x * y
    @classmethod
    def c(cls, x): return ("E",) + super().c(x)
c = C(); d = D(5); e = E(6)
print(c.s(4), c.c(1), c.many(1, 2, k=3, z=4), c.use(3), C.s(4), C.c(2))
print(d.s(4), d.c(1), d.make(3), d.use(3), D.c(2))
print(e.s(4), e.c(1), e.make(3), e.use(3), E.c(2), E.s(1))
print(c.who(), d.who(), e.who())
print(c.again(), d.again(), e.again())
for x in [c, d, e]:
    print(x.s(1), x.c(0), x.make(9), type(x).__name__, x.__class__.__name__, x.__class__ is D)
f = d.s
print(f(10), list(map(c.s, [1, 2, 3])))
print(c.__class__ == C, type(d) is D, getattr(e, "s")(5))
class F(E):
    tag = "f"
class G(F):
    @classmethod
    def c(cls, x): return ["G", super().c(x)]
print(F.c(1), G.c(2), F(1).c(3), G(1).c(4), G.make(4).c(5))
