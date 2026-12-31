class H:
    def __init__(self,v): self.v=v
    def __hash__(self): return hash(self.v)
    def __eq__(self,o): return self.v==o.v
def k(x): return [x]
def t(f):
    try: print(f())
    except TypeError as e: print(e)
t(lambda: len({k(1):2,'a':3}))
t(lambda: len({k(1),'a'}))
def anyk(n): return [1] if n else 'z'
t(lambda: len({anyk(1):2}))
t(lambda: len({anyk(0):2}))
t(lambda: len({anyk(1)}))
t(lambda: {anyk(i):1 for i in range(2)})
t(lambda: {anyk(i) for i in range(2)})
t(lambda: len({x for x in [1,'a',[2]]}))
t(lambda: set([1,'a',[2]]))
t(lambda: dict([(1,2),([1],2)]))
t(lambda: dict.fromkeys([[1]],2))
t(lambda: {1,2}.union([[1]]))
from collections import defaultdict, Counter
def dd(v):
    d=defaultdict(int); d[v]+=1; return len(d)
t(lambda: dd([1])); t(lambda: dd('a'))
m={H(1):'a', H('x'):'b', 3:'c', 'q':'d'}
print(m[H(1)], m[H('x')], m[3], m['q'], H(3) in m if False else 0)
del m[H(1)]; print(len(m))
