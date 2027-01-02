# __getattr__, and calls of what a property gives.
class G0:
    def __init__(self): self.a=1
    def __getattr__(self, n): return n.upper()
g=G0()
print(g.a, g.foo, getattr(g, 'bar'))

class G1:
    def __getattr__(self, n):
        if n == 'x': return 5
        raise AttributeError(f"no {n}")
g=G1()
print(g.x)
try: g.y
except AttributeError as e: print(e)
print(getattr(g, 'z', 'dflt'), hasattr(g, 'x'), hasattr(g,'w'))

class D2:
    def __init__(self, d): self.d=d
    def __getattr__(self, k):
        try: return self.d[k]
        except KeyError: raise AttributeError(k)
d=D2({'a':1,'b':'x'})
print(d.a, d.b)

class P3:
    @property
    def f(self): return lambda x: x+1
print(P3().f(2))

class P4:
    @property
    def f(self): return self.g
    def g(self, k): return k*2
print(P4().f(2))

class P5:
    def f(self): return 1
class Q5:
    @property
    def f(self): return lambda: 7
for o in [P5(), Q5()]: print(o.f())
