# next() with a default, of a generator known only at run time.
def numbers():
    yield 1
    yield 2


def words():
    yield "a"
    yield "b"


def pull_or(source, default):
    return next(source, default)


for source in [words(), numbers()]:
    print(pull_or(source, "end"), pull_or(source, "end"), pull_or(source, "end"))


def either(flag):
    return (x for x in [1, 2]) if flag else [3]


g = either(True)
print(next(g), next(g), next(g, None))

try:
    print(pull_or([1, "a"][0], "end"))
except TypeError as e:
    print(e)
