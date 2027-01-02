# Classes with several bases.
class A0:
    def f(self): return 'A0'
class M0:
    def g(self): return 'M0'+self.f()
class C0(A0, M0): pass
c=C0()
print(c.f(), c.g(), isinstance(c, M0), isinstance(c, A0), isinstance(A0(), M0))

class M1:
    def g(self): return 'M1'+str(self.v)
class A1:
    def __init__(self): self.v=3
class C1(M1, A1):
    def __init__(self): super().__init__(); self.w=1
print(C1().g(), C1().w)

class B2:
    def __init__(self): print('B2')
    def f(self): return ['B2']
class L2(B2):
    def __init__(self): print('L2'); super().__init__()
    def f(self): return ['L2'] + super().f()
class R2(B2):
    def __init__(self): print('R2'); super().__init__(); self.r = 1
    def f(self): return ['R2'] + super().f()
class D2(L2, R2):
    def __init__(self): print('D2'); super().__init__()
    def f(self): return ['D2'] + super().f()
d=D2()
print(d.f(), d.r, isinstance(d, R2), isinstance(d, L2), isinstance(d, B2), L2().f())

import json
class J3:
    def dump(self): return json.dumps(self.to())
class Cmp3:
    def __lt__(self, o): return self.key() < o.key()
    def __eq__(self, o): return self.key() == o.key()
class P3(J3, Cmp3):
    def __init__(self, n): self.n=n
    def to(self): return {'n': self.n}
    def key(self): return self.n
print(P3(1).dump(), P3(1) < P3(2), sorted([P3(3), P3(1)])[0].n, P3(1)==P3(1))

class A4:
    def __init__(self, a): self.a=a
class B4:
    def __init__(self, b): self.b=b
class C4(A4, B4):
    def __init__(self, a, b):
        A4.__init__(self, a)
        B4.__init__(self, b)
c=C4(1,'x')
print(c.a, c.b)

class A5:
    n = 1
    tag = 'a'
class B5:
    n = 2
    k = [3]
class C5(A5, B5): pass
print(C5.n, C5().k, C5.tag, C5().n)
class D5(C5):
    n = 9
print(D5().n, D5().k, isinstance(D5(), B5))

class Fly6:
    def move(self): return 'fly'
class Swim6:
    def move(self): return 'swim'
    def dive(self): return 'dive'
class Duck6(Fly6, Swim6):
    def both(self): return super().move(), Swim6.move(self)
d=Duck6()
print(d.move(), d.dive(), d.both())

from abc import ABC, abstractmethod
class S7(ABC):
    @abstractmethod
    def area(self): ...
class N7:
    def nm(self): return type(self).__name__
class Q7(S7, N7):
    def area(self): return 4
for s in [Q7()]: print(s.area(), s.nm())

class Log8:
    def log(self, m):
        if not hasattr(self, 'lines'): self.lines = []
        self.lines.append(m)
class Base8:
    def __init__(self, n): self.n = n
class S8(Log8, Base8):
    def run(self): self.log('run ' + str(self.n)); return self.lines
print(S8(2).run())

class K9:
    def __init__(self, **kw): self.extra = kw
class A9(K9):
    def __init__(self, a, **kw): super().__init__(**kw); self.a = a
class B9(K9):
    def __init__(self, b, **kw): super().__init__(**kw); self.b = b
class C9(A9, B9): pass
c=C9(a=1, b=2, z=3)
print(c.a, c.b, c.extra)

def show(m: 'M10') -> str: return m.g()
class M10:
    def g(self): return 'g'
class A10:
    @property
    def p(self): return 1
    @staticmethod
    def s(x): return x
class C10(A10, M10):
    @classmethod
    def make(cls): return cls()
c=C10.make()
print(show(c), c.p, c.s(4), show(M10()))
