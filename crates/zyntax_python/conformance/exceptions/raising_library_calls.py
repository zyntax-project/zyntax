# The library stops at the first of the program's calls that raises, and
# what it was asked for raises there.
class NoText:
    def __repr__(self):
        print("asked")
        raise ValueError("no repr")


class NoTruth:
    def __bool__(self):
        raise ValueError("no bool")


def attempt(name, f):
    # Often enough for every tier to run it.
    for i in range(300):
        try:
            f()
            last = "nothing raised"
        except (TypeError, ValueError) as e:
            last = type(e).__name__ + ": " + str(e)
    print(name, last)


def once(f):
    try:
        print("no error", f())
    except ValueError as e:
        print("ValueError", e)


once(lambda: repr([NoText(), NoText()]))
once(lambda: str([NoText(), 1]))
once(lambda: repr({"a": NoText()}))
once(lambda: repr((NoText(), 1)))
once(lambda: f"{NoText()!r}")
try:
    print([NoText(), NoText()])
except ValueError as e:
    print("ValueError", e)


def boom(x):
    raise ValueError("no call")


held = [boom, None, 5]
mixed = [1, "a", 2.5]
attempt("filter", lambda: list(filter(held[0], mixed)))
attempt("map", lambda: list(map(held[0], mixed)))
attempt("sorted", lambda: sorted(mixed, key=held[0]))
attempt("truth", lambda: list(filter(None, [NoTruth(), NoTruth()])))
attempt("any", lambda: any([NoTruth()]))

# A value that is not a function.
attempt("call None", lambda: held[1](1))
attempt("call int", lambda: held[2]())
attempt("map None", lambda: list(map(held[1], mixed)))

# A value that does not iterate.
for bad in (0, 2.5, None):
    attempt("list", lambda: list(bad))
    attempt("tuple", lambda: tuple(bad))
    attempt("sorted", lambda: sorted(bad))
    attempt("sum", lambda: sum(bad))
    attempt("set", lambda: set(bad))

# What ran afterwards is intact.
print([str(i) for i in range(20)])

# An index is built whole where hashing a key can raise.
table = {}
for i in range(12):
    table[i] = 1
pairs = {(1, 2): 1}
print([k in table for k in range(13)], (1, 2) in pairs)
