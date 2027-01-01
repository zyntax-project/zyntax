class A:
    def __init__(self, n): self._n = n
    @property
    def name(self): return "A" + self._n
class B:
    def __init__(self, n): self.name = n; self.k = 1
    def hi(self): return "hi " + self.name
class C:
    name = "cls"
class D(B):
    @property
    def size(self): return len(self.name)
class E:
    def __init__(self): self.size = 3
a, b = A("x"), B("y")
print(a.name, b.name, b.hi(), C().name, D("zz").name, D("zz").size, E().size)
b.name = "q"; b.name += "r"; print(b.name, b.hi())
for o in [a, b, C()]: print(o.name, getattr(o, "name"), hasattr(o, "name"))
try: a.name = "no"
except AttributeError as e: print("AE")
