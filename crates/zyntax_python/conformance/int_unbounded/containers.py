# Ints past 64 bits in containers, beside ints and floats equal to them.
d = {2**70: "a", 1: "b", 2.0**80: "c", -(2**63) - 1: "d"}
print(d[2**70], d[2**80], d.get(2**90), 2**70 in d, 2**71 in d, len(d), d)
d[2**80] = "e"
d[2.0**70] = "f"
print(d)
del d[2**70]
print(sorted(d), 2**70 in d)
xs = [2**70, 1, 5, 2**65, -(2**65)]
print(sorted(xs), sorted(xs, reverse=True), sorted(xs, key=lambda v: -v), xs.index(2**65), xs.count(1), 2**70 in xs)
xs.append(2**90)
xs.insert(0, 2**91)
xs.remove(2**65)
xs.sort()
print(xs, xs[-1], xs.pop(), len(xs), sum(xs), xs == xs[:], [2**70] == [2.0**70], [2**70] < [2**71])
narrow = [1, 2, 3]
print(2**70 in narrow, narrow.count(2**70), {1: 2}.get(2**70), 2**70 in {1, 2})
for probe in [2**70, 2, 2.0, 2.5, "2", None, True]:
    print(probe in narrow, narrow.count(probe), probe in [1.0, 2.5], probe in ["2"], probe in (1, 2))
    try:
        print(narrow.index(probe))
    except ValueError as e:
        print(type(e).__name__)
s = {2**70, 1, 2**70, 2.0**70}
print(len(s), s, s & {2**70}, s | {2**71} == {1, 2**70, 2**71}, s - {1}, s ^ {1, 2**71} == {2**70, 2**71})
t = (2**70, 2**71)
print(t, t == (2**70, 2**71), hash(t) == hash((2**70, 2**71)), {t: 1}[(2.0**70, 2**71)], t < (2**70, 2**72))


class Box:
    def __init__(self, v):
        self.v = v

    def grow(self, by):
        self.v = self.v * by
        return self.v


b = Box(2**62)
print(b.grow(2**70), b.v, b.grow(0), b.v)
print({k: v for k, v in zip([2**70, 2**71], [1, 2**72])}, [v + 1 for v in xs], sorted(set(v // 2**64 for v in xs)))


def default(v=2**70, *rest, **named):
    return v, rest, named


print(default(), default(2**71, 2**72, k=2**73))


def powers(start, n):
    v = start
    for _ in range(n):
        yield v
        v = v * 1.0 if v > 2**68 else v * 8


print(list(powers(b.v + 2**70, 6)))


def counter():
    total = 2**63

    def add(n):
        nonlocal total
        total += n
        return total

    return add


add = counter()
print(add(1), add(2**80), add(-(2**80)), add(-(2**63)), add(0))
