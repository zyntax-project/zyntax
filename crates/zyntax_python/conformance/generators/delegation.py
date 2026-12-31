# `yield from`: items of any iterable, and the value a generator returns.
def fl(xs):
    for x in xs:
        if isinstance(x, list): yield from fl(x)
        else: yield x
print(list(fl([1, [2, [3, "a"]], []])))
class T:
    def __init__(self, v, kids=()): self.v = v; self.kids = kids
    def walk(self, depth=0, sep="-"):
        got = yield sep * depth + str(self.v)
        if got: print("got", got)
        n = 1
        for k in self.kids:
            n += yield from k.walk(depth + 1, sep)
        return n
class U(T):
    def walk(self, depth=0, sep="-"):
        yield "U"
        r = yield from super().walk(depth, "+")
        return r + 100
t = T(1, [T(2, [U(3)]), T(4)])
g = t.walk()
while True:
    try: print(next(g))
    except StopIteration as e:
        print("count", e.value); break
