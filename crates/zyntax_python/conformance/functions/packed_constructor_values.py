# A class whose constructor takes *args and **kw, held as a value.
class B:
    def __init__(self,*a,**k): self.n=len(a)
h=[B]
print(h[0].__name__)
print(h[0](1, 2, z=3).n)
def g(*a,**k): return len(a)
h=[g]
print(h[0](1,2,z=3))
def w(*a,**k): return g(*a,**k)
print(w(1,z=2))
class C:
    def __init__(self,*a,**k): self.n=len(a)
def mk(*a,**k): return C(*a,**k)
print(mk(1,z=2).n)
