def f(): return None
def g(v):
    yield f() or v
print(list(g(3)))
def h(v):
    yield f()
    yield (f() or v) and 4
    x = yield f() and v
    yield x or f()
print(list(h(3)))
def k(a):
    yield from [f() or a, a or f()]
print(list(k(0)))
def m(a):
    yield f() if a else a
    yield a if a else f()
    yield not f()
print(list(m(1)), list(m(0)))
print([f() or 1 for _ in range(2)])
