# A default is evaluated once, where the function is defined.
def collect(x, into=[]):
    into.append(x)
    return into


print(collect(1), collect(2), collect(3, []))


def fib(n, memo={}):
    if n < 2:
        return n
    if n not in memo:
        memo[n] = fib(n - 1) + fib(n - 2)
    return memo[n]


print(fib(60))


def made():
    print("made")
    return 5


def plus(a, n=made()):
    return a + n


print(plus(1), plus(2), plus(2, 0))


class Bag:
    base = [7]

    def __init__(self, items=[]):
        self.items = items

    def seen(self, x, known=set()):
        known.add(x)
        return len(known)

    def add(self, x, into=base):
        into.append(x)
        return into


a, b = Bag(), Bag()
a.items.append(1)
print(b.items, a.seen(1), b.seen(2), a.add(1), Bag.base)


def outer():
    def inner(x, got=[]):
        got.append(x)
        return got

    inner(1)
    return inner(2)


print(outer(), outer())


def options(*, chosen={}, **more):
    chosen.update(more)
    return sorted(chosen)


print(options(a=1), options(b=2))
