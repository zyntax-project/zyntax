class Count:
    def __init__(self, n):
        self.n = n
        self.i = 0
    def __iter__(self):
        print("iter")
        return self
    def __next__(self):
        if self.i >= self.n:
            raise StopIteration
        self.i += 1
        print("next", self.i)
        return self.i
for x in Count(5):
    print("body", x)
    if x == 2: break
def show(it):
    for x in it:
        print("got", x)
        if x == 2: break
show(Count(4)); show([1, 2, 3]); show(x + 1 for x in range(4)); show(map(lambda v: v * 1, Count(9)))
print(list(Count(2)), sum(Count(3)), 2 in Count(9))
for a, b in zip(Count(3), "ab"): print(a, b)
c = Count(2)
print(next(c), next(c), next(c, None))
try:
    next(c)
except StopIteration:
    print("stop")
class Bag:
    def __init__(self, xs): self.xs = xs
    def __iter__(self): return iter(self.xs)
b = Bag([3, 4])
print([x for x in b], list(b), sorted(b), max(b), tuple(b), 3 in b)
def inner(it):
    return [x for x in it]
print(inner(b))
for a in b:
    for c2 in b: print(a, c2)
class Node:
    def __init__(self, v, kids): self.v = v; self.kids = kids
    def __iter__(self):
        yield self.v
        for k in self.kids: yield from k
t = Node(1, [Node(2, []), Node(3, [Node(4, [])])])
print(list(t))
class Seq:
    def __getitem__(self, i):
        if i >= 3: raise IndexError(i)
        return i * i
for q in Seq(): print(q)
print(list(Seq()), inner(Seq()))
def t(v):
    print("t", v)
    return v
print(any(x > 2 for x in map(t, [1, 2, 3, 4])))
print(all(x < 2 for x in Count(5)))
print(any([0, 1]), all([]), any(Count(2)))
class Endless:
    def __getitem__(self, i):
        return i * 10
for x in Endless():
    if x > 30: break
    print(x)
def first(it, n):
    out = []
    for x in it:
        out.append(x)
        if len(out) == n: return out
print(first(Endless(), 3), 50 in Endless())
e = iter(Endless())
print(next(e), next(e))
class Derived(Seq): pass
class Own(Seq):
    def __iter__(self): return iter("own")
print(list(Derived()), list(Own()))
