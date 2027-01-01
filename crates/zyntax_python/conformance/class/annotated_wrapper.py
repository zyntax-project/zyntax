# The wrapper of a decorated method may annotate its parameters, with
# names only its decorator has.
def timed(fn):
    Number = int

    def wrapper(self: "Box", n: Number, *, scale: float = 1.5):
        self.log.append((n, scale))
        return fn(self, n)

    return wrapper


class Box:
    def __init__(self):
        self.log = []

    @timed
    def go(self, n):
        return n * 2


b = Box()
print(b.go(4), b.go(5, scale=2.0), b.log)
