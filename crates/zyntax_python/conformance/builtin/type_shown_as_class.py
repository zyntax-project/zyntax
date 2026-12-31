# str() and print() of type(x), and type(x) against a class held in a name.
class A: pass
class B(A): pass
def f(): print('ran'); return 3
def g(x): print(type(x), f"{type(x)}|{type(x)!r}", str(type(x)), repr(type(x)), type(x).__name__)
for v in (1,'s',A(),B(),None,ValueError('x'),[1],{1:2}): g(v)
print(type(f()), type(f()).__name__)
a=A(); print(type(a), type(B()))
def h(x,t): return type(x)==t, type(x) is t, type(x)!=t, t==type(x)
print(h(A(),A), h(B(),A), h(1,int), h('s',int), h(ValueError(1),ValueError), h(None,A))
table={'a':A,'b':B}
print(type(B())==table['b'], type(A())==table['b'])
print(type(1), type('s'), type(1.5), type(True), type(None), type([1]), type({}), type((1,)), type({1}), type(b''))
def h(x,t):
    k = type(x)==t
    return k
print(h(A(),A), h(B(),A), h(B(),B))
def m(x, d): return type(x) is d['k']
print(m(A(), {'k':A}))
v = [A(), 1]
w = [A, int]
print(h(v[0], w[0]), h(v[0], w[1]), h(v[1], w[1]))
