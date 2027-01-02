# A function nested in a comprehension reads the variables around it.
def t(f): return f()
V = [1, 2, 3]
print([t(lambda: V[i % 3]) for i in range(4)])
print({i: t(lambda: V[i] + i) for i in range(3)})
print(sorted({t(lambda: V[i] * 2) for i in range(3)}))
print(list(t(lambda: V[i]) for i in range(3)))
fs = [lambda: len(V) + i for i in range(3)]
print([f() for f in fs])
def h():
    W = [4, 5]
    return [t(lambda: W[i] + V[i]) for i in range(2)]
print(h())
print([[t(lambda: V[i] + j) for j in range(2)] for i in range(2)])
