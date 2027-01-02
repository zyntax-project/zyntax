# A walrus wherever it is written, and del of a name.
import re


def seen(n):
    print("seen", n)
    return n


def pairs(data):
    return [(k, n) for k in data if (n := len(k)) > 1]


def last_of(xs):
    return all((last := x) > 0 for x in xs), last


def pick(v):
    return (r := v * 2) if v > 1 else (r := -v)


def gone():
    a = [1, 2]
    b = 3
    del a, b
    a = "again"
    return a


xs = [1, 2, 3, 4]
print([y for x in xs if (y := x * 2) > 4], y)
print(any((found := x) > 1 for x in xs), found)
print(pairs(["a", "bb", "ccc"]), last_of([1, 2]), last_of([3, -1, 5]))
t = 0
print([t := t + x for x in xs], t)
x = 9
print([y for x in range(3) if (y := x)], x)
print(seen(1), (a := seen(2)), seen(3), a)
print(seen(0) and (a := seen(5)), a, seen(1) and (a := seen(6)), a, seen(0) or (b := seen(7)) + 1, b)
for s in ["a1", "b", "c22"]:
    if s and (m := re.search(r"\d+", s)) and int(m.group()) > 1:
        print(m.group())
    elif len(s) == 1 and (k := s * 2):
        print(k)
print(pick(3), pick(0), gone())
print(sum((z := i) * z for i in range(4)), z, {w for i in range(4) if (w := i % 2)})
print({(k := i * 2): k for i in range(3)}, {i: (k := i * i) for i in range(3)}, k)
print(f"{(x := 5)} {x + 1}", [p := 3, p**2], {"k": (v := 2), "z": v})
rows = [[1, 2], [3]]
print([s for r in rows for x in r if (s := x + len(r)) > 2])
print(x, (x := 2), x)
d = {"a": 1, "b": 2}
del d["a"], x
print(d)
try:
    print(x)
except NameError as e:
    print(e)
