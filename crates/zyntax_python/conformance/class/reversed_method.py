class R:
    def __reversed__(self): return iter([3,2,1])
print(list(reversed(R())), list(reversed([1,2])))
for x in reversed(R()): print(x)
