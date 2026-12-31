def neg(y):
    return -y


def g(x):
    return x * 10


def gen():
    global g
    yield 1
    g = neg
    yield 2


print(list(map(g, gen())), g(3))


def f(x):
    global f
    f = neg
    return x


print(list(map(f, [1, 2, 3])), f(1))


def even(x):
    global even
    even = neg
    return x % 2 == 0


print(list(filter(even, [1, 2, 3, 4])))
try:
    print(list(map(nosuch, [])))
except NameError as e:
    print(e)
