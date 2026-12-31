class F:
    def __init__(self, n): self.n = n
    def __del__(self): pass
print(F(3).n)
