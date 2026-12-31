class P:
    def __init__(self, n): self.n=n
    def __repr__(self): return f"P({self.n})"
def f(k):
    if k==1: v=P(1)
    elif k==2: v=P(2)
    return v
print(f(1), f(2))
try: f(3)
except UnboundLocalError as e: print('u', e)
def tup(k):
    if k: t=(1,'a')
    return t
print(tup(1))
try: tup(0)
except UnboundLocalError: print('t')
def mix(k):
    if k==1: m=1
    if k==2: m='s'
    if k==3: m=None
    if k==4: m=[1,2]
    return m
for i in range(6):
    try: print(mix(i))
    except UnboundLocalError as e: print(i, 'unbound')
def dct(k):
    if k: d={'a':1}
    d['b']=2
    return d
print(dct(1))
try: dct(0)
except UnboundLocalError as e: print(e)
def gen(k):
    if k: q=1
    yield 0
    yield q
print(list(gen(1)))
g=gen(0); print(next(g))
try: next(g)
except UnboundLocalError as e: print(e)
def nl():
    def setit():
        nonlocal z
        z=5
    if 0: z=1
    try: print(z)
    except NameError as e: print(type(e).__name__)
    setit()
    return z
print(nl())
def un():
    a,b=1,2
    del a,b
    try: return b
    except UnboundLocalError as e: return str(e)
print(un())
def loopdel():
    for i in range(3):
        if i>0: del x
        x=i
    return x
print(loopdel())
def loopdel2():
    r=[]
    for i in range(3):
        try: r.append(x)
        except UnboundLocalError: r.append('-')
        x=i
        if i==1: del x
    return r
print(loopdel2())
