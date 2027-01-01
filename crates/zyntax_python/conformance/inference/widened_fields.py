class Box:
    def __init__(self, n):
        self.items = [0] * n
        self.d = {}
    def put(self, i, v):
        self.items[i] = v
b = Box(3)
b.put(0, "a")
b.put(1, None)
b.items.append(2.5)
print(b.items)
class Cache:
    def __init__(self):
        self.d = {}
    def take(self, k):
        return self.d.pop(k, None)
c = Cache()
print(c.take("x"))
c.d["y"] = 1
print(c.take("y"))
