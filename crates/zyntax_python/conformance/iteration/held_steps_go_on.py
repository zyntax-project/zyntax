def f(x):
    if x == 3: raise KeyError("k")
    return x
def drain(m):
    out = []
    for _ in range(8):
        try: out.append(next(m))
        except KeyError: out.append("k")
        except StopIteration: out.append("s")
    return out
xs = [1, 2, 3, 4, 5]
print(drain(map(lambda p: p, map(f, xs))))
print(drain(zip(map(f, xs), "abcde")))
print(drain(zip("abcde", map(f, xs))))
print(drain(enumerate(map(f, xs))))
print(drain(enumerate(map(f, xs), 5)))
print(drain(filter(lambda p: p != 2, map(f, xs))))
print(drain(filter(f, xs)))
print(drain(zip(enumerate(map(f, xs)), map(f, xs))))
def g(x):
    if x == 3: raise StopIteration
    return x
m = map(g, xs)
print(list(m), list(m))
m = map(g, xs)
for y in m: print(y, end=" ")
print(next(m), next(m), next(m, "end"))
def both(a, b):
    for x, y in zip(a, b): yield x + y
print(drain(both(map(f, xs), xs)))
