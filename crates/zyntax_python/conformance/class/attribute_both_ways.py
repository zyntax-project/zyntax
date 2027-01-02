# An attribute stored both through the class and through an instance.
class A0:
    x = 2
    def __init__(self, v):
        if v: self.x = v
print(A0(0).x, A0(3).x, A0.x)
a=A0(0)
b=A0(5)
A0.x = 9
print(A0(0).x, A0(3).x, a.x, b.x)
print([o.x for o in [a, b]])

class C1:
    n = 0
    def up(self): C1.n += 1; return self.n
c=C1()
print(c.up(), c.up(), C1.n)
c.n = 9
print(c.n, C1.n, C1().n)

class C2:
    n = 0
class D2(C2): pass
d=D2()
C2.n=3
print(D2.n, d.n)
d.n=4
C2.n=5
print(d.n, D2().n)

class C3:
    n = 0
class D3(C3): pass
D3.n=3
print(D3.n, C3.n)

class C4:
    total = 0
    def __init__(self, n):
        self.n = n
        C4.total += n
    def own(self): self.total = -1
a=C4(1)
b=C4(2)
a.own()
for o in [a,b,3]:
    print(getattr(o,'total','none'))
print(C4.total)

class Cfg5:
    debug = False
    name = 'x'
c=Cfg5()
c.debug=True
Cfg5.name='y'
Cfg5.debug=None
print(c.debug, c.name, Cfg5().debug)
