# Every operator over ints on both sides of the limits of a word, and floats.
words = [0, 1, 2, 7, 11, 2**31, 2**53 + 1, 2**60, 2**62, 2**63 - 1, 2**63, 2**64 - 1, 2**64, 2**120 - 1, 3**90, 10**40]
values = []
for w in words:
    values.append(w)
    values.append(-w)
floats = [0.0, 0.5, -1.0, 9.2e18, 2.0**63, -2.0**63, 2.0**64, 1e40, 1e300, float("inf"), float("-inf"), float("nan")]


def run(f):
    try:
        return repr(f())
    except (ZeroDivisionError, ValueError, TypeError) as e:
        return type(e).__name__ + " " + str(e)
    except OverflowError:
        return "OverflowError"


ops = {
    "+": lambda a, b: a + b,
    "-": lambda a, b: a - b,
    "*": lambda a, b: a * b,
    "/": lambda a, b: a / b,
    "//": lambda a, b: a // b,
    "%": lambda a, b: a % b,
    "<": lambda a, b: a < b,
    "<=": lambda a, b: a <= b,
    ">": lambda a, b: a > b,
    ">=": lambda a, b: a >= b,
    "==": lambda a, b: a == b,
    "!=": lambda a, b: a != b,
}
whole = {
    "&": lambda a, b: a & b,
    "|": lambda a, b: a | b,
    "^": lambda a, b: a ^ b,
    "divmod": lambda a, b: divmod(a, b),
    "<<": lambda a, b: a << b if b < 300 else 0,
    ">>": lambda a, b: a >> b,
    "**": lambda a, b: a**b if abs(b) < 12 else 0,
}
for name, f in ops.items():
    for a in values:
        print(name, a, [run(lambda: f(a, b)) for b in values])
        print(name, a, [run(lambda: f(a, b)) for b in floats])
        print(name, a, [run(lambda: f(b, a)) for b in floats])
for name, f in whole.items():
    for a in values:
        print(name, a, [run(lambda: f(a, b)) for b in values])
for a in values:
    print(a, -a, +a, ~a, abs(a), bool(a), a.bit_length(), a.bit_count())
    print([run(lambda: pow(a, 5, m)) for m in values])
