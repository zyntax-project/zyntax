class BST:
    def __init__(self, k): self.k = k; self.l = None; self.r = None
    def add(self, k):
        side = "l" if k < self.k else "r"
        c = getattr(self, side)
        if c: c.add(k)
        else: setattr(self, side, BST(k))
    def walk(self):
        if self.l: self.l.walk()
        print(self.k)
        if self.r: self.r.walk()
b = BST(5)
for k in [2, 8, 1, 9]: b.add(k)
b.walk()
class P:
    def __init__(self): self.name = None; self.size = None
p = P()
setattr(p, "name", "n")
setattr(p, "size", 3)
print(p.name + "!", p.size + 1)
for k, v in {"name": 1, "size": "big"}.items(): setattr(p, k, v)
print(p.name, p.size)
o = None
print([o.attr(v) for v in []])
