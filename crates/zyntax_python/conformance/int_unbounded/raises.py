# An int of a program without big values that leaves 64 bits raises, after
# what the program did before it, or is exact.
import os, tempfile


def outcome(f, *args):
    try:
        return f(*args)
    except OverflowError:
        return "OverflowError"


def one_of(v, exact):
    return v == exact or v == "OverflowError"


def factorial(n):
    out = 1
    for i in range(2, n + 1):
        out *= i
    return out


def recursive(n):
    return 1 if n < 2 else n * recursive(n - 1)


def fib(n):
    a, b = 0, 1
    for _ in range(n):
        a, b = b, a + b
    return a


class Field:
    def __init__(self):
        self.v = 1

    def grow(self):
        for _ in range(70):
            self.v *= 2
        return self.v


def lists():
    xs = [1, 2, 3]
    for _ in range(70):
        xs[1] = xs[1] * 2
    return xs[1]


def generator():
    v = 1
    for _ in range(70):
        yield v
        v *= 2


def finally_runs(log):
    v = 2**62
    try:
        return v * 4
    finally:
        log.append("finally")


print("before")
print(one_of(outcome(factorial, 50), 30414093201713378043612608166064768844377641568960512000000000000), factorial(20))
print(one_of(outcome(recursive, 25), 15511210043330985984000000), recursive(20))
print(one_of(outcome(fib, 200), 280571172992510140037611932413038677189525), fib(90))
print(one_of(outcome(Field().grow), 2**70), one_of(outcome(lists), 2**71))
print(one_of(outcome(lambda: list(generator())[-1]), 2**69))
log = []
print(one_of(outcome(finally_runs, log), 2**64), log)
print(one_of(outcome(lambda: [v * v for v in [1, 2**40]][1]), 2**80))
print(one_of(outcome(lambda: sorted([2, 1], key=lambda v: v * 2**62)[0]), 1))
path = os.path.join(tempfile.gettempdir(), "zypy_int_unbounded.txt")
with open(path, "w") as f:
    f.write("kept")
outcome(factorial, 30)
with open(path) as f:
    print(f.read())
os.remove(path)
