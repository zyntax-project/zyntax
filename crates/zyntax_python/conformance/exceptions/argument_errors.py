# What always raises raises when it runs, and says what CPython says.
def f(a, b=2):
    return a + b


def g(a, b, c):
    return a


class P:
    def __init__(self, x):
        self.x = x

    def move(self, dx, dy):
        self.x += dx


class Empty:
    size: int

    def run(self):
        return 1


def noisy():
    print("argument read")
    return 1


def show(call):
    try:
        call()
    except (TypeError, AttributeError) as e:
        print(type(e).__name__, e)


show(lambda: f())
show(lambda: f(1, 2, 3))
show(lambda: f(1, c=3))
show(lambda: f(1, a=3))
show(lambda: g())
show(lambda: g(1))
show(lambda: P())
show(lambda: P(1, 2))
show(lambda: P(1).move(1))
show(lambda: P(1).move(1, 2, 3))
show(lambda: Empty(1))
show(lambda: Empty().nope)
show(lambda: Empty.nope)
show(lambda: f(noisy(), 2, 3))
try:
    print("a" + 1)
except TypeError as e:
    print(e)
try:
    len(3)
except TypeError as e:
    print(e)
count: int
count = 4
print(count, Empty().run())
