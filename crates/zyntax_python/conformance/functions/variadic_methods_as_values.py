# Methods with *args or keyword-only parameters, called and held as values.
class Memo:
    def __init__(self, fn):
        self.fn = fn
        self.seen = {}
    def __call__(self, *args):
        if args not in self.seen: self.seen[args] = self.fn(*args)
        return self.seen[args]
@Memo
def add(a, b):
    print("run")
    return a + b
print(add(1, 2), add(1, 2), len(add.seen))
class P:
    def __init__(self, k): self.k = k
    def __call__(self, x, *rest, scale=1, **kw): return (x * scale, rest, self.k, sorted(kw))
    def log(self, *parts, sep="-"): return sep.join([str(p) for p in parts])
    def only(self, a, *, b=2): return a + b
p = P("k")
print(p(1), p(1, 2, 3), p(2, scale=4, z=1))
def ap(f, *a, **k): return f(*a, **k)
print(ap(p, 1, 2), ap(p, 3, scale=2), ap(p.log, 1, "b"), ap(p.log, 1, 2, sep="+"), ap(p.only, 1), ap(p.only, 1, b=5))
g = p.log
print(g(1, 2), g(), p.log(5, 6))
fs = [p, p.log, len]
print([f("ab") for f in fs])
try: p()
except TypeError as e: print(e)
try: ap(p.only, 1, 2)
except TypeError as e: print(e)
print(callable(p), hasattr(p, "log"), getattr(p, "log")(7, 8))


class A:
    def add(self, *xs, k=0): return ("A", xs, k)
class B:
    def add(self, x, y=2): return ("B", x, y)
class C(A):
    def add(self, *xs, k=1): return ("C", super().add(*xs, k=k))
for o in [A(), B(), C()]:
    print(o.add(1), o.add(1, 5))
a = A(); b = B()
print(a.add(1, 2, 3, k=4), b.add(y=1, x=0), a.add(*[7, 8]))
class S:
    def __init__(self, name, *, big=False): self.name = name
def mk(c, *a, **k):
    try: return c(*a, **k).name
    except TypeError as e: return str(e)
print(mk(S, "n"), mk(S), mk(S, 1, 2), mk(S, 1, big=True))
print([f("ab") for f in [len, str]])
