class D:
    def __init__(self): self.d={1:2,3:4}
    def __delitem__(self,k): del self.d[k]
    def __len__(self): return len(self.d)
d=D(); del d[1]; print(len(d), d.d)
for o in (D(),{1:5}):
    del o[1]; print(len(o))
