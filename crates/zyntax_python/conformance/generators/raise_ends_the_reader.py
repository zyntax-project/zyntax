# What reads a generator to its end leaves with what the generator raised.
def gen():
    yield 1
    raise ValueError("g")


def boom(x):
    if x == 2:
        raise ValueError("two")
    return x * 10


def loop():
    for x in gen():
        pass
    print("went on")


def loop_else():
    for x in gen():
        pass
    else:
        print("went on")


def listed():
    xs = list(gen())
    print("went on", xs)


def comprehended():
    xs = [x for x in gen()]
    print("went on", xs)


def nested():
    xs = [y for x in [1] for y in gen()]
    print("went on", xs)


def keyed():
    xs = {x: 1 for x in gen()}
    print("went on", xs)


def spread():
    xs = [*gen()]
    print("went on", xs)


def unpacked():
    a, b = gen()
    print("went on", a, b)


def extended():
    xs = []
    xs.extend(gen())
    print("went on", xs)


def quiet():
    for x in (y for y in [1, 2]):
        print(x)
    print("went on")


def through():
    loop()
    print("went on")


readers = [loop, loop_else, listed, comprehended, nested, keyed, spread]
readers += [unpacked, extended, quiet, through]
for read in readers:
    try:
        read()
    except ValueError as e:
        print("raised", e)

out = []
for made in (map(boom, [1, 2, 3]), gen()):
    try:
        out.append(list(made))
    except ValueError as e:
        out.append(str(e))
print(out)
