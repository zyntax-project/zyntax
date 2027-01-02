def t(x):
    print("t", x); return x
def f(*a, **k): return a, k
def g(a, *r, b=0, **k): return a, r, b, k
print(f(t(1), *[t(2)], k=t(4), *[t(5)]))
print(g(t(1), b=t(2), *[t(3)], c=t(4)))
print(g(t(1), b=t(2), c=t(4)), g(c=t(4), a=t(1), b=t(2)))
def h(a, b): return a, b
print(h(t(1), b=t(2)), h(b=t(1), a=t(2)))
