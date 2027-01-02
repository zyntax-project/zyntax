class C:
    def __init__(self): self._n = [1, 2, 3]
    @property
    def count(self): return len(self._n)
    @property
    def append(self): return lambda v: v + 1
    @property
    def upper(self): return lambda: "U"
c = C()
xs = []; xs.append(2); xs.append(3)
print(xs, [1, 1].count(1), c.count, c.append(3), "ab".upper(), c.upper())
def each(v): return v.upper()
print(each("q"), each(c))
def total(words):
    n = 0
    for w in words: n += w.count("a")
    return n
print(total(["aa", "ba"]))
for v in (c, "s"): print(v.upper())
d = {"k": [1]}; d["k"].append(4); print(d, d["k"].count(4))
class Node:
    def __init__(self, k): self.k = k; self._values = [k]
    @property
    def values(self): return self._values
    @property
    def get(self): return 7
    @property
    def copy(self): return "c"
    @property
    def pop(self): return 1
n = Node(3)
d = {"a": [1]}
print(n.values, d.values(), d.get("a"), d.get("b", 4), n.get, d.copy(), [5, 6].pop(), d.pop("a"), n.copy, n.pop)
xs = [3, 4]
ys = xs.copy(); ys.pop(); print(xs, ys)
