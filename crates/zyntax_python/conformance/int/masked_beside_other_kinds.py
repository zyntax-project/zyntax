# Under a mask an int may keep its low bits only where just ints read it. A
# float or an instance beside it gets the exact value, or the program an
# OverflowError.
def right(f, exact):
    try:
        return str(f()) == exact
    except OverflowError:
        return True


class Keeps:
    def __init__(self, kept):
        self.kept = kept

    def __add__(self, other):
        return Keeps(other)

    def __radd__(self, other):
        return Keeps(other)

    def __and__(self, mask):
        return self.kept

    def __mod__(self, mask):
        return self.kept


def half(x, y):
    return (x * y + 0.5) % 8


def plus(x, y, z):
    return (x * y + z) % 8


def beside(a, x, y):
    return (a + x * y) & 255


def before(a, x, y):
    return (x * y + a) % 16


x, y = 2**40, 2**40 + 1
print(right(lambda: half(x, y), '0.0'), half(3, 5))
print(right(lambda: plus(x + 3, y, 0.5), '0.0'), plus(x + 3, y, 5), plus(3, 5, 0.5))
print(right(lambda: beside(Keeps(0), x, y), str('1208925819615728686333952')), beside(Keeps(0), 6, 7))
print(right(lambda: before(Keeps(0), x, y), str('1208925819615728686333952')), before(Keeps(0), 6, 7))
for other in (1.5, 3, Keeps(0)):
    print(right(lambda: (other + x * y) % 16, {float: '0.0', int: '3'}.get(type(other), '1208925819615728686333952')))
