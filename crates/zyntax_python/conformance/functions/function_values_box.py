# A function held as a value hands back what a call of it does, whatever
# its declared result becomes on the way to a dynamic one.
def maybe_pair(k):
    try:
        int(k)
    except ValueError as e:
        return [1], str(e)


def maybe_tuple(k):
    if k != "0":
        return k, 1


def numbers(k):
    for i in range(int(k)):
        yield i


def words(k):
    yield k
    yield "end"


def show(f, k):
    r = f(k)
    r = f(k)
    print(r)


show(len, "abc")
show(lambda k: 1, "q")
show(lambda k: [k], "q")
show(lambda k: k + k, "q")
show(maybe_pair, "q")
show(maybe_pair, "1")
show(maybe_tuple, "0")
show(maybe_tuple, "1")

# A generator function held as a value starts a generator when called.
for f in [numbers, words, lambda k: [k]]:
    print(list(f("3")))
held = {"n": numbers}
g = held["n"]("4")
print(next(g), next(g), list(g))


def offset(by):
    def inner(k):
        for i in range(k):
            yield i + by

    return inner


for f in [offset(10), lambda k: [k]]:
    print(list(f(2)))


# A parameter bound again as another type.
def outer(z):
    def inner(p, q):
        r = p
        p = [p, q]
        q = str(q)
        return r, p, q, z

    return inner


f = outer(1)
print(f((1, 2), 3), f(None, (4, "x")), f((5, 6), None))


# An override whose result or parameters differ in type from the method it
# overrides.
class Base:
    def pick(self, k):
        if k:
            return k, 1

    def first(self, p):
        return p[0]


class Pair(Base):
    def pick(self, k):
        if k > 1:
            return k, "b"

    def first(self, p):
        return p[1], p


class Listed(Base):
    def pick(self, k):
        return [k]

    def first(self, p):
        return None


for k in range(3):
    for x in (Base(), Pair(), Listed()):
        print(x.pick(k), x.first((k, 2)))
