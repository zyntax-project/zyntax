# **kw passed on to parameters with names.
class C0:
    def __init__(self, a, **kw): self.t0(**kw); self.a = a
    def t0(self, b, **kw): self.b=b; self.extra=kw
c=C0(a=1, b=2, z=3)
print(c.a, c.b, c.extra)

class C1:
    def __init__(self, a, **kw): self._of_t1(**kw); self.a = a
    def _of_t1(self, b, **kw): self.b=b; self.extra=kw
c=C1(1, b=2, z=3)
print(c.a, c.b, c.extra)

class C2:
    def m2(self, a, **kw): self.t2(**kw); self.a = a
    def t2(self, b, **kw): self.b=b; self.extra=kw
c=C2()
c.m2(a=1, b=2, z=3)
print(c.a, c.b, c.extra)

def t4(b, **kw): print(b, kw)
def m4(a, **kw): t4(**kw)
m4(a=1, b=2, z=3)

class B5:
    def __init__(self, name, size=1, **kw): self.name=name; self.size=size; self.kw=kw
class D5(B5):
    def __init__(self, x, **kw): super().__init__(**kw); self.x=x
d=D5(4, name='n')
print(d.x, d.name, d.size, d.kw)
d=D5(4, name='n', size=2, q=1)
print(d.size, d.kw)

def t6(b, c=5, **kw): return b, c, kw
def m6(**kw): return t6(1, **kw)
print(m6(), m6(c=2), m6(c=2, d=3))
