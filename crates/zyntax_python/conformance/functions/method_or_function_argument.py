# A parameter given a bound method at one call and a function at another.
class Pair:
    def __init__(self, n):
        self.n = n

    def both(self, a, b=1):
        return (self.n, a, b)


def apply(f):
    return f(-1)


p = Pair(3)
print(apply(p.both))
print(apply(abs))
print(apply(lambda x: [x]), apply(p.both))
