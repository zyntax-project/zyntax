# The functions of ints, past 64 bits.
import math

x = 2**100
print(divmod(x, 7), divmod(-x, 7), divmod(x, -(10**20)), abs(-x), pow(x, 2), pow(3, 200), pow(2, 100))
print(pow(x, 3, 10**25), pow(3, 10**9, 2**61 - 1), pow(7, 2**70, 10**30 + 57), pow(3, -1, 7), pow(3, -1, 10**30 + 57))
print(math.factorial(20), math.factorial(21), math.factorial(50), math.comb(100, 50), math.perm(30), math.comb(5, 2))
print(math.gcd(2**100, 6**50), math.gcd(12, 18), math.lcm(2**62, 3**40), math.prod(range(1, 30)))
print(math.isqrt(2**101), math.isqrt(10**40), math.isqrt(99), math.isqrt(2**63 - 1))
print(sum([2**62, 2**62, 2**63]), sum([x, -x]), max(x, 1, 5), min(-x, 0, 2.5), max([1, 2**65, 2**64]))
print(x.bit_length(), (x - 1).bit_count(), (-x).bit_length(), x.conjugate(), x.numerator, x.denominator, x.real, x.imag)
print(x.to_bytes(13, "big"), (-x).to_bytes(14, "little", signed=True), x.as_integer_ratio(), x.is_integer())
print(int.from_bytes(b"\x01" * 12, "little"), int.from_bytes(b"\xff" * 12, "big", signed=True), int.from_bytes(b"\x01\x02", "big"))
print(hash(2**61 - 1), hash(2**64), hash(x), hash(-x), hash(10**40), hash(x) == hash(2.0**100), hash(0.5), hash(1e300))
print(float(x), x / 3, x // 3.0, x * 0.5, 0.5 + x, math.sqrt(x), math.log(x), math.log2(x), x == 2.0**100, x + 1 == 2.0**100)
print(isinstance(x, int), int(x) == x if isinstance(x, str) else "", complex if False else "")
for bad in [
    lambda: x / 0,
    lambda: x // 0,
    lambda: x % 0,
    lambda: [1, 2][x],
    lambda: [1, 2][-x],
    lambda: "abc"[x],
    lambda: float(10**400),
    lambda: 10**400 / 3,
    lambda: x + "a",
    lambda: 1 << -x,
    lambda: x < "a",
    lambda: x.to_bytes(3, "big"),
    lambda: (-x).to_bytes(30, "big"),
    lambda: pow(x, 2, 0),
    lambda: pow(x, -1, 2),
    lambda: math.isqrt(-x),
    lambda: math.factorial(-1),
]:
    try:
        print(bad())
    except Exception as e:
        print(type(e).__name__, e)
for refused in [lambda: [1, 2] * x, lambda: "a" * x, lambda: (1,) * x, lambda: range(x)[0] - 1 + x // 0]:
    try:
        print(len(refused()))
    except (OverflowError, MemoryError, ZeroDivisionError):
        print("refused")
print([1, 2, 3][-x:x], "abcdef"[x:], "abcdef"[:-x] == "", [1, 2, 3, 4][:: 2**80], 10**400 / 10**399)
