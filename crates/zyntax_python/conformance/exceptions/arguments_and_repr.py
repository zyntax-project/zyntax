# args, str and repr of exceptions, builtin and the program's own
class Need(Exception):
    def __init__(self, need, have):
        super().__init__(f"need {need}, have {have}")
        self.need = need
        self.have = have

class Plain(Exception):
    pass

class Kept(Exception):
    def __init__(self, a, b=3):
        self.a = a

class Below(Kept):
    def __init__(self, x, y):
        """Passes both on."""
        super().__init__(x, y)
        self.y = y

class Rest(ValueError):
    def __init__(self, *items, scale=1):
        self.scale = scale

class Worded(Exception):
    def __str__(self):
        return "worded"

made = [
    Need(3, 1), Plain(), Plain("p"), Plain("p", 1), Kept(1), Kept(1, 4), Below(1, 2),
    Rest(), Rest(1, "z", scale=3), Worded(5), KeyError("a"), KeyError("a", 1), KeyError(),
    Exception(), ValueError([1]), RuntimeError(None),
]
for e in made:
    print(repr(e), "|", str(e), "|", e.args, isinstance(e, ValueError))
try:
    raise Need(5, 2)
except Need as e:
    print(e, e.need - e.have, type(e).__name__)
try:
    raise Plain
except Plain as e:
    print(repr(e), e.args == ())
first, second = ValueError(1, 2).args
print(first + second)
try:
    assert False, (1, 2)
except AssertionError as e:
    print(e.args)
try:
    assert 1 == 2
except AssertionError as e:
    print(e.args, repr(e))
print(StopIteration().value, StopIteration(5).value)
