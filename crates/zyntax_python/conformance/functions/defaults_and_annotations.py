class B:
    def add(self, x, to=[]):
        to.append(x)
        return to
b=B(); b.add(1)
m=b.add
m(2)
print(m(3), B().add(4))
def f(a, *args, c=3, **kw): return a, args, c, kw
print(f(1, d=3), f(1,2,3,c=4,z=1), f(1))
def h(a, *args, b=2): return a,args,b
g=h
print(g(1), g(1,2), g(1,b=5))
def k(x:int=None): return x
print(k(), k(3))
def s(x: str = None, y: int = 1.5): return x, y
print(s(), s('a', 2))
