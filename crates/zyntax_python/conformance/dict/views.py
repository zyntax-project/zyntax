d = {"a": 1, "b": 2}
k = d.keys(); v = d.values(); i = d.items()
d["c"] = 3
print(k, v, i, len(k), len(v), len(i))
print("c" in k, 3 in v, ("c", 3) in i, ("c", 4) in i)
print([x for x in k], [x + 1 for x in v], [(a, b) for a, b in i], sorted(k), sum(v), max(i))
print(sorted(d.keys() & {"a", "z"}), sorted(k | {"z"}), sorted(k - {"a"}), sorted({"a", "q"} ^ k))
print({"a", "b"} - d.keys(), {"c", "z"} & k)
e = {"b": 2, "a": 1, "c": 3}
print(d.keys() == e.keys(), d.items() == e.items(), d.keys() == {"a", "b", "c"}, d.keys() == ["a", "b", "c"], d.keys() <= {"a", "b", "c", "d"})
def show(x):
    for q in x: print(q, end=" ")
    print(len(x), x)
show(d.keys()); show(d.items()); show(d.values())
def pairs(m): return m.items()
for a, b in pairs(d): print(a, b)
print(f"{d.keys()} {d.values()!r}", type(d.keys()), type(k).__name__)
print(list(d.keys())[0], next(iter(d.values())), next(iter(k)))
class Reg:
    def __init__(self): self.m = {"x": 1}
    def items(self): return self.m.items()
    def keys(self): return ["own"]
r = Reg()
print(r.keys(), r.items(), list(r.items()))
z = r.items()
r.m["y"] = 2
print(z, d.keys().isdisjoint({"q"}))
try:
    d.keys()[0]
except TypeError as err: print(err)
for a in d.keys(): print(a)
