class LL:
    def __init__(self): self.head = None
    def __iter__(self):
        for x in [1, 2]: yield x
    def __reversed__(self): return iter([2, 1])
l = LL()
print("".join(str(x) for x in l), list(l), 3 in l)
print(list(reversed(l)))
class BST:
    def __init__(self, v): self.v, self.l, self.r = v, None, None
    def add(self, v):
        if v < self.v:
            if self.l is None: self.l = BST(v)
            else: self.l.add(v)
        elif self.r is None: self.r = BST(v)
        else: self.r.add(v)
b = BST(3); b.add(1); b.add(5)
print(b.l.v, b.r.v)
