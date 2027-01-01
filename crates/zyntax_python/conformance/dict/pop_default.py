class C:
    def __init__(self):
        self.d = {}
c = C()
c.d["y"] = 1
k = "y"
print(c.d.pop(k, None))
c.d["y"] = 1
print(c.d.pop("y", 7))
d = {}
d["y"] = 1
def take(d, k): return d.pop(k, None)
print(take(d, "y"))
