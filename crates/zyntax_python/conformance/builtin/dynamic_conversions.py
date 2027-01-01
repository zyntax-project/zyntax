# What a conversion, a unary operator, an index or a numeric format does
# with an operand of each kind known only at run time.
class Plain:
    pass


class Numeric:
    def __abs__(self):
        return "abs"

    def __round__(self):
        return "round"

    def __float__(self):
        return 2.5

    def __int__(self):
        return 9


class Index:
    def __index__(self):
        return 1


def attempt(f):
    try:
        print(f())
    except Exception as e:
        print(type(e).__name__, e)


values = [3, 2.5, True, " 12 ", "2.5", "x", "", None, [1], (1,), {1: 2}, {1}, b"7", b"x"]
instances = [Plain(), Numeric(), Index()]
operations = [
    lambda v: int(v),
    lambda v: float(v),
    lambda v: abs(v),
    lambda v: round(v),
    lambda v: ~v,
    lambda v: -v,
    lambda v: +v,
]
for op in operations:
    for v in values + instances:
        attempt(lambda: op(v))
for v in values:
    attempt(lambda: round(v, 1))
    attempt(lambda: f"{v:>5}")
    attempt(lambda: f"{v:d}")
    attempt(lambda: f"{v:.1f}")
    attempt(lambda: f"{v:s}")
    attempt(lambda: f"{v:}")
    attempt(lambda: "{:x}".format(v))
    if not isinstance(v, tuple):
        attempt(lambda: "%d" % v)
        attempt(lambda: "%x" % v)
        attempt(lambda: "%.2f" % v)


# An index of another kind than the sequence takes.
def item(x, i):
    return x[i]


for x in ([1, "a"], "ab", (1, 2.5), b"ab"):
    for i in (1, True, 0.0, "a", None):
        attempt(lambda: item(x, i))


# The same where the kind is known.
def typed():
    s = "ab"
    l = [1, 2]
    d = {1: 2}
    f = 2.5
    n = None
    b = True
    attempt(lambda: ~s)
    attempt(lambda: -s)
    attempt(lambda: +l)
    attempt(lambda: ~f)
    attempt(lambda: ~d)
    attempt(lambda: abs(s))
    attempt(lambda: round(l, 1))
    attempt(lambda: int(l))
    attempt(lambda: float(d))
    attempt(lambda: int(n))
    attempt(lambda: +b)
    attempt(lambda: round(b))
    attempt(lambda: f"{s:d}")
    attempt(lambda: f"{l:>9}")
    attempt(lambda: f"{f:d}")
    attempt(lambda: f"{b:>5}")
    attempt(lambda: f"{n:3}")
    attempt(lambda: "%d" % s)
    attempt(lambda: "%x" % f)
    attempt(lambda: "%f" % s)
    attempt(lambda: "%o" % l)


typed()


# A bad value leaves the variable as it was.
def number_or_text(v):
    try:
        v = int(v)
    except ValueError:
        pass
    return v


print(number_or_text("1"), number_or_text("x"))
