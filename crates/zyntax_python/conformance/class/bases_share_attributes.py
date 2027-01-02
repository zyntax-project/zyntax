class Count:
    made = 0
    names = []
    LIMIT = 3
    pair = (1, -2)
    def note(self, n): self.names.append(n); return len(self.names)
class Base:
    def __init__(self): self.b = 1
class One(Base, Count): pass
class Two(Base, Count): pass
o, t = One(), Two()
print(o.note("a"), t.note("b"), Count.names, One.names is Count.names, o.LIMIT, t.pair)
class N: pass
class NO(Base, N): pass
def kind(x):
    match x:
        case N(): return "N"
        case Base(b=1): return "B"
        case [N(), *_]: return "L"
    return "?"
print(kind(NO()), kind(Base()), kind(N()), kind([NO(), 1]), kind(One()))
