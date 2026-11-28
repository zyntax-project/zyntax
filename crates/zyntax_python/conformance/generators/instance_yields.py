# Generators yielding instances, typed and held as dynamic values.


class P:
    def __init__(self, n):
        self.n = n

    def __getitem__(self, i):
        return self.n + i

    def __repr__(self):
        return "P(%d)" % self.n


class Q(P):
    def __repr__(self):
        return "Q(%d)" % self.n


def make(k):
    for i in range(k):
        yield P(i)


def mixed():
    yield P(1)
    yield Q(2)


def maybe(k):
    for i in range(k):
        if i % 2:
            yield None
        else:
            yield P(i)


def records(k):
    for i in range(k):
        yield {"name": "r", "size": i}


class Count:
    def __init__(self, k):
        self.k = k

    def __iter__(self):
        return self

    def __next__(self):
        if self.k <= 0:
            raise StopIteration
        self.k -= 1
        return P(self.k)


def consume(x):
    return [y for y in x]


total = 0
for p in make(2000):
    junk = [str(p.n) for _ in range(20)]
    total += p.n + p[1]
print(total)
print(list(make(3)))
print(list(mixed()))
for m in mixed():
    print(m, m.n)
for m in maybe(5):
    print(m, m is None)
print(list(maybe(4)))
for r in records(3):
    print(r["name"], r["size"])
print(consume(records(2)))
print(consume(make(2)))
for c in Count(3):
    print(c.n)
print(list(Count(2)))
g = make(5)
a = next(g)
print(a.n, next(g).n, [p.n for p in g])
print(sorted(make(4), key=lambda p: -p.n))
print(max(make(4), key=lambda p: p.n))
box = [make(2), mixed()]
for b in box:
    for item in b:
        print(item)
print(sum(p.n for p in make(100)))
print(next(make(0), None))
