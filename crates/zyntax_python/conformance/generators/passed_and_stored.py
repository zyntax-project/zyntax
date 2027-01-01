# A generator passed as an argument, kept in a field or a list, or known
# only at run time.
def numbers():
    yield 1
    yield 2


def words():
    yield "a"
    yield "b"


def items(source):
    for x in source:
        yield x


def twice(source):
    for x in source:
        yield x * 2


def flat(sources):
    for source in sources:
        for x in source:
            yield x


def pull(source):
    return next(source)


g = numbers()
print(pull(g), pull(g))
print(list(twice(numbers())), list(twice((1, 2, 3))), list(twice(twice(numbers()))))
print(list(items([1, 2])), list(items(words())), sum(items((1, 2, 3, 4))))
for a, b in items(((1, 2), (3, 4))):
    print(a, b)
print(list(flat(([1], [2, 3]))))


class Holder:
    def __init__(self, it):
        self.it = it


h = Holder(numbers())
print(next(h.it), next(h.it))


class Counter:
    def __init__(self):
        self.n = 0

    def __iter__(self):
        return self

    def __next__(self):
        self.n += 1
        if self.n > 2:
            raise StopIteration
        return self.n


for source in [numbers(), words(), Counter(), 5, None, "s"]:
    for i in range(3):
        try:
            print(pull(source))
        except StopIteration:
            print("stop")
        except TypeError as e:
            print(e)


# What a generator raises is not its end.
def fails():
    yield 1
    raise ValueError("inside")


it = fails()
print(next(it))
try:
    next(it)
except StopIteration:
    print("stop")
except ValueError as e:
    print("ValueError", e)
