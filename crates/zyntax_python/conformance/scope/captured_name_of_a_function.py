# A variable a nested function reads hides the module's function of its name.
def f(x):
    return x


def g(x):
    return x * 10


def add(a, b):
    return a + b


def each(f, rows):
    return [f(r) for r in rows]


def later(f, rows):
    return list(f(r) for r in rows)


def made(f, rows):
    return (f(*r) for r in rows)


def inside(f):
    def inner(x):
        return f(x)
    return inner


def local():
    f = g

    def inner(x):
        return f(x) + 1
    return inner


def by_lambda(f):
    return lambda x: f(x)


print(each(g, [1, 2]), later(g, [1, 2]), list(made([add][0], [(1, 2), (3, 4)])))
print(inside(g)(3), local()(4), by_lambda(g)(5), f(6))
print(each([g][0], [1]), later([g][0], [1]), inside([g][0])(2))
