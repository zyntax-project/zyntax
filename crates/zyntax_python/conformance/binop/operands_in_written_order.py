# An operand is read before a call to its right can change it.
def p(x):
    print('p', x); return x
def r(x):
    if x > 50: raise ValueError('big')
    print('r', x); return x
def f(a, b, c=0): return a + b * 10 + c * 100
print(f(p(1), r(2), p(3)))
print(f(p(1), r(2), c=p(3)), f(c=p(1), b=r(2), a=p(3)))
print(p(1) + r(2))
print(p(1) < r(2))
print([p(1), r(2), p(3)])
print((p(1), r(2), p(3)))
print({p(1): r(2), p(3): r(4)})
print({p(1), r(2)})
print(max(p(1), r(2), p(3)))
xs = [1, 2, 3]
print(xs[p(1)] + xs[r(2)])
xs[p(0)] = r(5)
print(xs)
class K:
    def __init__(self, a, b): self.a = a; self.b = b
    def m(self, a, b): return a + b
k = K(p(1), r(2)); print(k.m(p(3), r(4)))
def mk():
    print('mk'); return k
print(mk().m(p(3), r(4)))
print(p(1) if p(0) else r(3))
g = lambda a, b: a - b
print(g(p(1), r(2)))
s = [3, 1]
print(s[0] + s.pop() + len(s), len(s) + s.pop())
n = 5
def bump():
    global n
    n += 1
    if n > 100: raise ValueError('n')
    return n
print(n + bump(), f(n, bump()), [n, bump(), n], n < bump() < n + 1)
print(p('a') + str(r(1)) + p('b'))
k.a = 1
def chg():
    k.a += 1
    if k.a > 90: raise ValueError('a')
    return k.a
print(k.a + chg(), f(k.a, chg()), (k.a, chg(), k.a))
print('%s %s' % (p(1), r(2)), f'{p(1)} {r(2)} {p(3)}')
