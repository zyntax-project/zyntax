# int() and float() of an `__index__`, round() of a `__round__`, and an
# `except` of what a variable holds.
class Place:
    def __init__(self, n):
        self.n = n

    def __index__(self):
        return self.n


class Rounds:
    def __round__(self, digits=None):
        return ("rounded", digits)


class Plain:
    pass


def attempt(f):
    try:
        print(f())
    except Exception as e:
        print(type(e).__name__, e)


i = Place(1)
attempt(lambda: int(i))
attempt(lambda: float(i))
attempt(lambda: round(Rounds()))
attempt(lambda: round(Rounds(), 2))
attempt(lambda: round(Plain()))


# A class that is none raises in place of what it was asked about.
def caught_by(kind):
    try:
        raise ValueError("first")
    except kind:
        return "caught"


attempt(lambda: caught_by(ValueError))
attempt(lambda: caught_by(KeyError))
attempt(lambda: caught_by((KeyError, ValueError)))
