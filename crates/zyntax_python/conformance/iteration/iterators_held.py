try:
    iter(5)
except TypeError as e: print(e)
try:
    for x in 5: pass
except TypeError as e: print(e)
def nat():
    n = 0
    while True:
        yield n
        n += 1
def evens(): return filter(lambda n: n % 2 == 0, nat())
g = evens()
print(next(g), next(g), next(g))
def take(n, it):
    out = []
    for i, x in enumerate(it):
        if i >= n: break
        out.append(x)
    return out
print(take(3, nat()), take(2, map(str, nat())), take(2, zip(nat(), "abc")))
it = iter([1, 2, 3])
for x in it:
    print(x); break
print(list(it))
it = iter("abc")
print(next(iter(it)), next(it))
a, b = map(int, "3 4".split())
print(a, b)
m = map(pow, [2, 3], [3, 2]); print(list(m))

def raiser(x):
    if x == 2: raise ValueError("two")
    return x
try:
    for v in map(raiser, [1, 2, 3]): print(v)
except ValueError as e: print("caught", e)
m = map(raiser, [1, 2, 3])
print(next(m))
try: next(m)
except ValueError as e: print("caught", e)
d = {"a": 1, "b": 2}
ks = d.keys()
d["c"] = 3
print(ks, len(ks), list(d.items()), "c" in ks)
print(d.values(), d.items())
print(d.keys() & {"a", "z"})
it = iter(d)
print(next(it))
xs = [1, 2, 3, 4, 5, 6]
it = iter(xs)
print(list(zip(it, it)))
print(list(zip(*[[1, 2], [3, 4]])))
print(dict(zip("ab", [1, 2])), dict(map(lambda p: (p, 1), "xy")), set(map(len, ["a", "bb"])))
print(" ".join(map(str, [1, 2])), sum(map(int, "123")), max(map(len, ["a", "bbb"])))
print(list(zip("ab", "cd", strict=True)))
