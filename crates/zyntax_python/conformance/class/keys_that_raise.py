s=set(); s.add(1); s.add('a')
t={1,'b'}
try:
    s.add(t)
    print(len(s))
except TypeError as e: print(e)
def f(k): 
    d={}; 
    d[k]=1
    return d
try: print(f({1,'b'}))
except TypeError as e: print(e)
try: print(hash({1,'b'}))
except TypeError as e: print(e)
print(len({frozenset([1,'b'])}), {1,'b'} in {frozenset([1,'b'])}, frozenset([1,'b']) in {frozenset([1,'b'])})
big={i:i for i in range(40)}
def g(d,k): d[k]=1
b2={0:0,'a':2}
for i in range(40): b2[i]=i
try: g(b2,[1])
except TypeError as e: print(e, len(b2))
try: g(b2,(1,[2]))
except TypeError as e: print(e, len(b2))
try: b2.setdefault((1,[2]),3)
except TypeError as e: print(e, len(b2))
class H:
    def __init__(self,v): self.v=v
    def __hash__(self):
        if self.v<0: raise ValueError('neg')
        return self.v
    def __eq__(self,o): return self.v==o.v
u={}
u['x']=1
try: u[H(-1)]=2
except ValueError as e: print(e,len(u))
try: g(b2,H(-1))
except ValueError as e: print(e,len(b2))
u[H(3)]=5
print(u[H(3)], H(4) in u)
class Q:
    def __eq__(self,o): return True
try: u[Q()]=1
except TypeError as e: print(e)
try: hash(Q())
except TypeError as e: print(e)
try: {Q()}
except TypeError as e: print(e)
try: print({Q():1})
except TypeError as e: print(e)
