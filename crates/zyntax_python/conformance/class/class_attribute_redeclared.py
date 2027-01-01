# A base method reads the attribute of the class of its receiver.
class A:
    n = 1
    kind = 'a'
    def get(self): return self.n, self.kind
    def bump(self):
        self.__class__.n += 1
class B(A):
    kind = 'b'
class C(B):
    pass
class D(A):
    kind = 7
xs = [A(), B(), C(), D()]
print([x.get() for x in xs])
xs[2].bump()
print([x.n for x in xs], A.n, B.n, C.n, D.n)
A.n = 50
print([x.n for x in xs], A.n, B.n, C.n, D.n)
xs[1].bump()
print([x.get() for x in xs])
A.n = 7
print([x.n for x in xs], [x.kind for x in xs])
def f(x): return x.kind
print([f(x) for x in xs], getattr(xs[1], 'kind'), xs[1].__class__.kind)
b = B()
print(b.kind, b.n + 1)
class Shape:
    sides = 0
    name = 'shape'
    def __str__(self): return f'{self.name}({self.sides})'
class Tri(Shape):
    sides = 3
    name = 'tri'
class Sq(Shape):
    sides = 4
    name = 'sq'
for s in [Shape(), Tri(), Sq()]: print(s, type(s).sides)
class Kept:
    n = 1
    def get(self): return self.n
class Own(Kept):
    def __init__(self): self.n = 7
print(Own().get(), Kept().get())
