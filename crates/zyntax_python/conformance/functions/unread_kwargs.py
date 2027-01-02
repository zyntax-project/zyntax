class C:
    def __init__(self, **k): self.k = k
    @classmethod
    def mk(cls, **k): return cls(**k)
    @classmethod
    def m2(cls, **k): return k
print(C.m2(a=1)); print(C.mk(a=1, b=2).k)
def g(**k): return k.get("a")
print(g(a=1), g(b=2), g())
def h(x, **k): return x
print(h(1, y=2), h(1))
class W:
    def __init__(self, x, **k): self.x = x
print(W(1, z=3).x)
