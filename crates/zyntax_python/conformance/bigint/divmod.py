# zypy: bigint
# divmod of values whose type only the program's run knows: both results of
# one division, and each operand that is not a wide int beside one.
BIG = int("9" * 60)
VALUES = [BIG, -BIG, BIG * BIG + 7, 2 ** 64, -(2 ** 63), 10, -7, 0, True, 2.5, "x"]


def pair(a, b):
    try:
        q, r = divmod(a, b)
    except (ZeroDivisionError, TypeError) as e:
        return type(e).__name__
    return q, r, type(q).__name__, type(r).__name__


for a in VALUES:
    for b in VALUES:
        got = pair(a, b)
        print(repr(a)[:20], repr(b)[:20], got)
        if isinstance(a, int) and isinstance(b, int) and b != 0:
            q, r = divmod(a, b)
            assert q * b + r == a and (q, r) == (a // b, a % b)

# The pair outlives what it was made from.
kept = []
n = BIG ** 4
while n:
    n, digit = divmod(n, VALUES[3])
    kept.append(digit)
back = 0
for digit in reversed(kept):
    back = back * VALUES[3] + digit
print(back == BIG ** 4, len(kept))
