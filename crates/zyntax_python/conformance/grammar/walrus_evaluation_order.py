# augmented targets and walruses
x = 1
x += (x := 5); print(x)
d = {1: 10, 2: 20}; k = 1
d[k] += (k := 2); print(d, k)
g = [1, 2, 3]
def grow():
    g[0] = 100
    return 1
g[0] += (w := grow()); print(g, w)
class O: pass
class P:
    def __init__(self, n): self.n = n
p = P(1); q = p
p.n += (p := P(50)).n; print(p.n, q.n)
s = "a"; s += (s := "b") + "c"; print(s)
l = [1]; m = l; l += (t := [2]); print(m, l is m, t)
xs = list(range(10)); print(xs[(a := 2):(b := 5)], xs[a:(a := 7):(c := 2)], a, b, c)
assert (z := 5) > 3; print(z)
for i in (it := [1, 2]): print(i, it)
try: raise (e := ValueError("boom"))
except ValueError as got: print(got, e is got)
n = 1
def bump():
    global n
    n += 10
    return n
print(n + (r := bump()), r, n)
print([n, (r := bump()), n])
print([(lambda v: v * 10)(y := v) for v in (1, 2)], y)
def f():
    total = 0; cnt = 0
    while (cnt := cnt + 1) < 5: total += (last := cnt * 2)
    return total, last
print(f())
