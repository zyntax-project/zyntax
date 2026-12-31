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
