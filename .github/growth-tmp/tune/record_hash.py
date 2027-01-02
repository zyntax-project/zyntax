class Point:
    def __init__(self, x, y, z):
        self.x = x
        self.y = y
        self.z = z
    def key(self):
        return (self.x * 73856093) ^ (self.y * 19349663) ^ (self.z * 83492791)
seen = set()
for i in range(100):
    seen.add(Point(i, i * 2, i * 3).key() % 1024)
print(len(seen))
