# Decorators of the program's own: plain, with arguments, stacked, on
# methods, on nested functions and on classes.
import functools

calls = []


def traced(fn):
    def inner(*args, **kwargs):
        calls.append(fn.__name__)
        return fn(*args, **kwargs)

    return inner


def times(n):
    def wrap(fn):
        def inner(*args, **kwargs):
            return [fn(*args, **kwargs) for _ in range(n)]

        return inner

    return wrap


def shout(fn):
    def inner(name):
        return fn(name).upper() + "!"

    return inner


@traced
def add(a, b=1):
    return a + b


@times(3)
def hello(name, *, mark="."):
    return "hello " + name + mark


@shout
@traced
def greet(name):
    return "hi " + name


print(add(1), add(1, 2), add(b=5, a=4))
print(hello("bob"), hello("al", mark="?"))
print(greet("ann"))
print(calls)

registry = {}


def register(name=None):
    def put(fn):
        registry[name or fn.__name__] = fn
        return fn

    return put


@register()
def area(w, h):
    return w * h


@register("edge")
def perimeter(w, h=2):
    return 2 * (w + h)


print(sorted(registry))
print(registry["area"](2, 3), registry["edge"](4), registry["edge"](4, h=1))


def checked(fn):
    @functools.wraps(fn)
    def inner(self, amount):
        if amount < 0:
            raise ValueError("bad amount: " + str(amount))
        return fn(self, amount)

    return inner


class Account:
    def __init__(self):
        self.total = 0

    @checked
    def put(self, amount):
        self.total += amount
        return self.total

    @staticmethod
    def kind():
        return "plain"


a = Account()
print(a.put(5), a.put(7), a.total, Account.kind())
try:
    a.put(-1)
except ValueError as e:
    print(e)


def outer(k):
    @traced
    def scaled(x):
        return x * k

    return scaled


print(outer(3)(4), outer(5)(4), calls[-1])


def tagged(cls):
    cls.tag = "t:" + cls.__name__
    return cls


@tagged
class Thing:
    tag = ""


print(Thing.tag, Thing().tag)
