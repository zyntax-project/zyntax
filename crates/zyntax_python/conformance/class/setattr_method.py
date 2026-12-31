class C:
    def __init__(self): self.log=[]; self.a=1
    def __setattr__(self,n,v):
        print('set',n,v)
        object.__setattr__(self,n,v)
c=C(); c.a=5; print(c.a); setattr(c,'a',3); print(c.a)
class R:
    def __init__(self,x): object.__setattr__(self,'x',x)
    def __setattr__(self,n,v): raise AttributeError('immutable '+n)
r=R(4); print(r.x)
try: r.x=3
except AttributeError as e: print(e)
print(r.x)
def f(o): o.x=9
try: f(r)
except AttributeError as e: print(e)
try: r.x+=1
except AttributeError as e: print(e)
class S:
    def __init__(self): self.q=1
    def __setattr__(self,n,v): super().__setattr__(n,v*2)
s=S(); s.q=4; print(s.q)
