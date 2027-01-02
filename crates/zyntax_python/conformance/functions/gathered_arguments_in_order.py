# What a * or ** parameter gathers, and what a spread adds, run where they are written.
def t(x):
    print('t', x); return x
def g(x=0, y=0, *r, **k): return x, y, r, sorted(k.items())
def l(n):
    print('l', n); return [n]
def d(n):
    print('d', n); return {'a%d' % n: n}
print(g(t(1), a=t(2), y=t(3), b=t(4)))
print(g(a=t(1), x=t(2), b=t(3), c=t(4), y=t(5)))
print(g(x=t(1), **d(2), y=t(3)))
print(g(t(1), *l(2), **d(3)))
print(g(t(1), t(2), *l(3), b=t(4), **d(5), c=t(6)))
print(g(*l(1), t(2), *l(3), t(4)))
def f(a, b, c=0): return a, b, c
print(f(t(1), *l(2), c=t(3)))
print(f(*l(1), b=t(2)))
e = {}
e[t('k')] = t('v')
print(e)
xs = [1, 2, 3]
xs[t(1)] = t(5)
def o():
    print('o'); return xs
o()[t(0)] = t(9)
print(xs)
class C: pass
c = C()
def oc():
    print('oc'); return c
oc().v = t(3)
print(c.v)
xs[t(2)] += t(4)
print(xs)
a = e[t('q')] = t('w')
print(a, sorted(e))
e[t('m')], xs[t(0)] = t(7), t(8)
print(sorted(e.items()), xs)
xs[t(0):t(2)] = l(4)
print(xs)
