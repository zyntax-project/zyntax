# raise ... from ...
def parse(s):
    try:
        return int(s)
    except ValueError as e:
        raise RuntimeError("parse failed: " + s) from e
    finally:
        print("fin", s)

for s in ["1", "x"]:
    try:
        print(parse(s))
    except RuntimeError as e:
        print(e, type(e.__cause__).__name__, e.__cause__)
try:
    raise RuntimeError("p") from None
except RuntimeError as e:
    print(e, e.__cause__)
try:
    raise RuntimeError("q") from KeyError
except RuntimeError as e:
    print(repr(e.__cause__))
try:
    try:
        1 / 0
    except ZeroDivisionError as z:
        raise z from ValueError("why")
except ArithmeticError as z:
    print(z, repr(z.__cause__))

class Wrapped(Exception):
    def __init__(self, inner):
        self.inner = inner

def nested(n):
    try:
        if n == 0:
            raise KeyError("deep")
        nested(n - 1)
    except Exception as e:
        raise Wrapped(n) from e

try:
    nested(2)
except Wrapped as e:
    link = e
    while link is not None:
        print(type(link).__name__, link.args)
        link = link.__cause__
