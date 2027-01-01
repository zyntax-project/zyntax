# `map` and `filter` go on after the function raises; a generator ends.
def f(x):
    if x == 2:
        raise ValueError("two")
    return x


def pull(it, n):
    out = []
    for _ in range(n):
        try:
            out.append(next(it))
        except ValueError:
            out.append("err")
        except StopIteration:
            out.append("end")
    return out


def source():
    yield 1
    raise ValueError("source")


fs = [f]
pairs = [lambda a, b: f(a) + b]
print(pull(map(f, [1, 2, 3]), 4), pull(filter(f, [1, 2, 3]), 4))
print(pull(map(fs[0], [1, 2, 3]), 4), pull(filter(fs[0], iter([1, 2, 3])), 4))
print(pull(map(lambda a, b: f(a) + b, [1, 2, 3], [1, 1, 1]), 4))
print(pull(map(pairs[0], [1, 2, 3], [1, 1, 1]), 4))
print(pull(map(lambda a: [f(x) for x in a], [[1], [1, 2, 3], [3]]), 4))
print(pull(filter(lambda a: f(a) > 1, [1, 2, 3, 4]), 4))
print(pull(map(f, source()), 3), pull((f(x) for x in [1, 2, 3]), 3))

m = map(f, [1, 2, 3, 4])
try:
    for x in m:
        print(x)
except ValueError as e:
    print("caught", e)
print(list(m))

m = map(f, [2, 2, 5])
for _ in range(2):
    try:
        print(next(m, "none"))
    except ValueError:
        print("err")
print(next(m, "none"), next(m, "none"))

m = filter(f, [1, 2, 3])
try:
    print(list(m))
except ValueError:
    print("err", list(m))

m = map(f, [1, 3, 5])
print(sum(m), [x for x in map(f, [4])], 3 in map(f, [1, 3, 2]))
