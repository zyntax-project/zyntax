# functools: wraps, lru_cache and cache, partial, cmp_to_key, reduce,
# total_ordering and cached_property.
import functools
from functools import cache, cached_property, cmp_to_key, lru_cache, partial, total_ordering, wraps


def logged(fn):
    """Logs."""

    @wraps(fn)
    def inner(*args, **kwargs):
        return fn(*args, **kwargs)

    return inner


@logged
def scale(x, by=2):
    "Scales x."
    return x * by


print(scale.__name__, scale.__doc__, scale(3), scale(3, by=5))
print(scale.__wrapped__(4), logged.__doc__)


@lru_cache(maxsize=2)
def square(n):
    print("square", n)
    return n * n


print(square(2), square(2), square(3), square(4), square(2))
info = square.cache_info()
print(info.hits, info.misses, info.maxsize, info.currsize)
print(square.cache_info())
square.cache_clear()
print(square.cache_info())


@lru_cache
def fib(n):
    return n if n < 2 else fib(n - 1) + fib(n - 2)


print(fib(50))


@cache
def paths(r, c):
    return 1 if r == 0 or c == 0 else paths(r - 1, c) + paths(r, c - 1)


print(paths(10, 10), paths.cache_info().currsize)


def power(base, exponent, plus=0):
    return base**exponent + plus


cube = partial(power, exponent=3)
two = partial(power, 2)
print(cube(2), cube(2, plus=1), two(5), two(5, plus=-1), two.args)


def by_length(a, b):
    return len(a) - len(b) or (a > b) - (a < b)


print(sorted(["ccc", "a", "bb", "aa"], key=cmp_to_key(by_length)))
print(functools.reduce(lambda x, y: x * y, [1, 2, 3, 4], 10))


@total_ordering
class Version:
    def __init__(self, major, minor):
        self.major = major
        self.minor = minor

    def __eq__(self, other):
        return (self.major, self.minor) == (other.major, other.minor)

    def __lt__(self, other):
        return (self.major, self.minor) < (other.major, other.minor)


a, b = Version(1, 2), Version(1, 3)
print(a < b, a <= b, a > b, a >= b, a == b, a <= a, a >= a)


class Circle:
    def __init__(self, r):
        self.r = r

    @cached_property
    def area(self):
        print("computing")
        return 3 * self.r * self.r


c = Circle(2)
print(c.area, c.area)
