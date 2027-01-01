# A bound method equals another of one function and one receiver.
class H:
    def __init__(self, n=0): self.n = n
    def a(self): return self.n
    def b(self): return self.n
h = H(1); g = H(2)
print(h.a == h.a, h.a in [h.a], h.a == h.b, h.a == g.a, h.a != h.a)
ls = [h.a, g.a, h.b]
ls.remove(h.a)
print([f() for f in ls], len(ls))
print(ls.index(h.b))
class Bus:
    def __init__(self): self.subs = []
    def on(self, f): self.subs.append(f)
    def off(self, f): self.subs.remove(f)
    def fire(self):
        for s in self.subs: print(s())
bus = Bus(); bus.on(h.a); bus.on(g.b); bus.off(h.a); bus.fire()
d = {h.a: 1}
print(d.get(h.a), h.a is h.a)
def free(): return 7
fs = [free, h.a]
print(free in fs, free == free, free == h.a, fs.index(h.a))
