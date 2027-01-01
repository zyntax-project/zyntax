class E:
    def __init__(self,v): self.v=v
    def __eq__(self,o): return isinstance(o,E) and self.v==o.v
def f(n):
    if n>0: return E(n)
    return None
print(f(0)==None, f(1)==None, f(0)==f(0), f(0)==f(1), f(1)==f(0), f(1)==f(1), f(0)!=None)
class N:
    def __init__(self): self.nxt=None
    def __eq__(self,o): return self.nxt is o.nxt


class V:
    def __init__(self, x):
        self.x = x

    def __eq__(self, other):
        return other is not None and self.x == other.x


class W:
    def __eq__(self, other):
        return True

    def __ne__(self, other):
        return True


class P:
    pass


def find(items, x):
    for v in items:
        if v.x == x:
            return v
    return None


vs = [V(1), V(2)]
a = find(vs, 1)
none = find(vs, 9)
b = find(vs, 1)
print(a == b, none == b, b == none, none == none, none == find(vs, 8))
print(a != b, none != b, b != none, none != none, none != find(vs, 8))


def w(k):
    return W() if k else None


def p(k):
    return P() if k else None


print(w(0) == w(1), w(1) == w(0), w(0) == w(0), w(0) != w(1), w(0) != w(0))
print(w(0) == p(1), w(0) == p(0), w(0) != p(1), w(0) != p(0), p(0) == w(1))
