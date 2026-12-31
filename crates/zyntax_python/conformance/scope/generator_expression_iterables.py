ys=[1,2,3]
print([str(v) for v in (x*x for x in ys)])
def f(ys):
    g=(x*2 for x in ys)
    ys=[9]
    return list(g)
print(f([1,2,3]))
def lam():
    out=[]
    for i in range(3):
        out.append(lambda: i)
    return [q() for q in out]
print(lam())
def deep(xs):
    return [[(lambda: (x,y))() for y in x] for x in xs]
print(deep([[1,2],[3]]))
d={k:[lambda: (k,v) for v in vs] for k,vs in {'a':[1,2],'b':[3]}.items()}
print([g() for q in d.values() for g in q])
print(sorted([(w, sorted(ys, key=lambda y: abs(y-w))[0]) for w in range(4)]))
def cond(xs, lim): return [x for x in xs if any(x%k==0 for k in lim)]
print(cond([4,5,6,9],[2,3]))
def cond2(xs): return [x for x in xs if all((lambda: x>k)() for k in [1,2])]
print(cond2([1,2,3,4]))
xs = [1, 2, 3]
g = (v * 2 for v in xs)
xs = [9]
print(list(g))
def f(n):
    ys = [n, n + 1]
    h = (y + 1 for y in ys)
    ys = [100]
    return list(h)
print(f(5))
def f(range):
    out = []
    for i in range(3):
        out.append(i)
    return out
print(f(lambda n: [9, 8]))
