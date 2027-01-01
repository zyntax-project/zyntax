# Assigning a class attribute through a subclass gives that class its own.
class Base: count = 2
class Sq(Base): pass
class Ci(Base): pass
Sq.count = 77
print(Base.count, Sq.count, Ci.count)
class A: n = 1
class B(A): pass
class C(B): pass
B.n = 5; print(A.n, B.n, C.n)
A.n = 9; print(A.n, B.n, C.n)
b = B(); print(b.n, C().n, A().n)
class Cnt:
    total = 0
    def __init__(self): type(self)
    @classmethod
    def inc(cls): cls.total += 1
class D(Cnt): pass
D.inc(); D.inc(); Cnt.inc()
print(Cnt.total, D.total)
