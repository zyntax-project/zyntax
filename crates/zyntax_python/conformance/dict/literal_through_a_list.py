def show(value, *, tail=""):
    return repr(value) + tail


def through(value, **options):
    return show(value, **options)


def first(xs: list) -> str:
    return repr(xs[0])


def wrap(value):
    return first([value])


print(through({"a": 1}), through({"b": 2}, tail="!"))
print(wrap({"c": 3}))
