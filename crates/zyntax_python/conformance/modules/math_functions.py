import math
import math as m
from math import comb, isqrt, sqrt
print(math.comb(5, 2), math.prod([1, 2, 3]), math.lcm(4, 6), math.isqrt(17), comb(60, 30), isqrt(10**18), isqrt(9223372036854775807))
print(math.perm(5, 2), math.perm(4), math.gcd(12, 18, 27), math.gcd(), math.lcm(2, 3, 4), math.prod([1.5, 2]), math.prod([2, 3], start=10))
print(math.fsum([0.1] * 10), math.dist([0, 0], [3, 4]), math.hypot(3, 4, 12), math.hypot(1.5), math.modf(-3.25), math.frexp(10.0), math.ldexp(0.5, 5))
print(math.cbrt(27.0), math.expm1(1e-10), math.log1p(1e-10), math.asinh(1.0), math.acosh(1.5), math.atanh(0.5), math.erf(0.5), math.erfc(0.5), math.exp2(3))
print(m.sumprod([1, 2], [3, 4]), m.floor(2.7), sqrt(2), [f(4) for f in (math.isqrt, math.perm)])
for f in (lambda: math.comb(-1, 2), lambda: math.isqrt(-1), lambda: math.acosh(0.5)):
    try: f()
    except ValueError as e: print(type(e).__name__)
