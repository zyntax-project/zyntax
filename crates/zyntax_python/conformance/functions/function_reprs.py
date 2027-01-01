# What functions, classes, builtins and plain instances print as.
import re
def show(x):
    t = repr(x) if x is not str else str(x)
    return re.sub('0x[0-9a-f]+', '0xX', t)
def f(): pass
class A:
    def m(self): pass
class E(ValueError): pass
def d(f): return f
@d
def g(): pass
class B: 
    def __init__(self,*a,**k): pass
h = [f, A, E, g, B, len, NotImplemented, lambda: 1, print, sorted]
for x in h: print(show(x), show([x]), show((x,)), show({'k':x}), f"{x}" == str(x))
print(A, E, B, ValueError)
def w(c): print(c, [c], f'{c}')
w(A); w(ValueError); w(KeyError)
for x in [B, len, f]: print(x.__name__)
class P:
    def __repr__(self): return 'P!'
s=str(A()); print(re.sub('0x[0-9a-f]+','0xX',s))
def t(x): return re.sub('0x[0-9a-f]+','0xX',f"{x} {x!r} {[x]}")
print(t(A()), t(P()), t(ValueError('q')))
