def square(x): return x*x
def cube(x): return x**3
print(square is square, square is cube, square == square, square != cube)
d={square:'s', cube:'c'}
print(d[square], d[cube], square in d)
f=square
print(f is square, f == square, f in [cube], f in [square])
print({square, cube, square} == {cube, square}, len({square, square}))
print([square, cube].index(cube))
def outer(k):
    def inner(x): return x+k
    return inner
a=outer(1); b=outer(2); c=a
print(a is b, a is c, a==c, a==b)
h={}
h[a]=1; h[b]=2
print(h[c], len(h))
g=lambda x:x
print(g is g, g == g, g.__name__, a.__name__, outer.__name__, outer.__qualname__)
def same():
    def z(): return 1
    y=z
    return z is y, z == z
print(same())
print(len is len, print is print, int is int, type(3) is int)
class A:
    def m(self): return 1
    def n(self): return 2
a=A(); b=A()
print(a.m == a.m, a.m == b.m, a.m == a.n)
print(a.m.__name__, A.m.__name__)
print(A.m is A.m)
d={a.m:5}
print(d[a.m])
cbs=[a.m, b.m]
cbs.remove(a.m)
print(len(cbs), cbs[0]())
