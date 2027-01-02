s = slice(1, 5, 2)
print(s, s.start, s.stop, s.step, type(s).__name__, type(s))
print([0, 1, 2, 3, 4, 5][s], "abcdef"[s], (0, 1, 2, 3, 4, 5)[s])
print(slice(3), slice(None, None, -1), slice(1, 2) == slice(1, 2), slice(1, 2) == slice(1, 3))
print(slice(None, None, -1).indices(5), slice(-3, None).indices(10), slice(2, 100, 3).indices(10))
class V:
    def __init__(self, items): self.items = list(items)
    def __len__(self): return len(self.items)
    def __getitem__(self, k):
        if isinstance(k, slice): return V(self.items[k])
        return self.items[k]
    def __setitem__(self, k, v):
        self.items[k] = v
    def __delitem__(self, k): del self.items[k]
    def __repr__(self): return f"V({self.items})"
v = V(range(8))
print(v[1:4], v[::2], v[-2:], v[3], v[1:6][1:3])
v[2:4] = [20, 30, 40]
v[0] = -1
print(v)
del v[0]
del v[1:3]
print(v, len(v))
for x in [v, [1, 2, 3, 4], "hello", (1, 2, 3)]:
    print(x[1:3], x[:2], x[0])
class K:
    def __getitem__(self, k): return k
k = K()
print(k[1:2], k[:], k[1:2, 3], k["a"], k[::3])
a = list(range(10))
del a[::3]
print(a)
del a[slice(1, 3)]
print(a)
a[slice(0, 2)] = [7]
print(a)
def cut(xs, a, b): return xs[a:b]
print(cut([1, 2, 3], None, 2), cut("abc", 1, None), cut((1, 2, 3), None, None))
b = list(range(10))
b[1::2] = [0] * 5
print(b)
try: [1, 2][slice(0, "a")]
except TypeError as e: print(e)
try: slice(1, 2, 0).indices(3)
except ValueError as e: print(e)
NAME = slice(0, 3)
REST = slice(3, None)
rows = ["abc123", "def456"]
print([(r[NAME], int(r[REST])) for r in rows])
