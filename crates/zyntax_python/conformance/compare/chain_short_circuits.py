# A chain evaluates each operand once, and stops at the first false step.
d = {'n': 0}
def q(): return 10 // d['n']
print(0 < d['n'] < q())
it = iter([5, 1, 2])
print(next(it) < next(it) < next(it)); print(next(it, 'left'))
def t(x):
    print('t', x); return x
print(t(1) < t(2) < t(3) < t(4))
print(t(1) < t(5) < t(3) < t(4))
print(t(1) == t(1) != t(3))
xs = [1, 2, 3]
print(0 <= t(7) < len(xs) and xs[7] == 1)
if t(3) < t(2) < t(1): print('no')
else: print('ok')
while t(0) < t(0) < t(1): break
print([x for x in range(6) if 1 < t(x) < 4])
n = 0
print(0 < n < 10 // (n or 1))
print('a' < 'b' < 'c', 1 in [1] in [[1]])
f = lambda a: 0 < t(a) < t(9)
print(f(0), f(1))
