def h(x, acc=[]):
    acc.append(x)
    return acc
h(1)
print(h(2))
n=5
def f(a=n): return a
n=6
print(f())
def g(a=n+1, b=(n,2)): return a, b
n=100
print(g())
def mk(i):
    def q(x=i): return x
    return q
fs=[mk(i) for i in range(3)]
print([f() for f in fs])
fs=[lambda x=i: x for i in range(3)]
print([f() for f in fs])
def outer():
    v=1
    def inner(a=v): return a
    v=2
    return inner()
print(outer())
def count(c={'n':0}):
    c['n']+=1
    return c['n']
count(); count()
print(count())
