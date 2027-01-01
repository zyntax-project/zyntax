# What the standard `math` module has that is made of other arithmetic.

import math
import __hostos


def _whole(x: Any) -> int:
    if not isinstance(x, int):
        raise TypeError("'" + type(x).__name__ + "' object cannot be interpreted as an integer")
    return int(x)


def comb(n, k) -> int:
    n = _whole(n)
    k = _whole(k)
    if n < 0:
        raise ValueError("n must be a non-negative integer")
    if k < 0:
        raise ValueError("k must be a non-negative integer")
    if k > n:
        return 0
    if n - k < k:
        k = n - k
    out = 1
    for i in range(1, k + 1):
        # A common factor is taken out first, so nothing grows past what
        # the result needs.
        top = n - k + i
        g = math.gcd(out, i)
        out = out // g * (top // (i // g))
    return out


def perm(n, k=None) -> int:
    n = _whole(n)
    k = n if k is None else _whole(k)
    if n < 0:
        raise ValueError("n must be a non-negative integer")
    if k < 0:
        raise ValueError("k must be a non-negative integer")
    if k > n:
        return 0
    out = 1
    for i in range(n - k + 1, n + 1):
        out *= i
    return out


def gcd(*integers) -> int:
    out = 0
    for n in integers:
        out = math.gcd(out, _whole(n))
    return out


def lcm(*integers) -> int:
    out = 1
    for n in integers:
        m = abs(_whole(n))
        if m == 0:
            return 0
        out = out // math.gcd(out, m) * m
    return out


def prod(iterable, *, start: Any = 1) -> Any:
    out: Any = start
    for x in iterable:
        out = out * x
    return out


def isqrt(n) -> int:
    n = _whole(n)
    if n < 0:
        raise ValueError("isqrt() argument must be nonnegative")
    r = int(math.sqrt(float(n)))
    while r > 3037000499 or r * r > n:
        r -= 1
    while r < 3037000499 and (r + 1) * (r + 1) <= n:
        r += 1
    return r


# The sum rounded once: the partial sums are kept as floats that do not
# overlap.
def fsum(seq) -> float:
    partials: list[float] = []
    special = 0.0
    found = False
    for v in seq:
        x = float(v)
        if math.isinf(x) or math.isnan(x):
            special += x
            found = True
            continue
        i = 0
        for y in partials[:]:
            if abs(x) < abs(y):
                x, y = y, x
            hi = x + y
            lo = y - (hi - x)
            if lo != 0.0:
                partials[i] = lo
                i += 1
            x = hi
        if math.isinf(x):
            raise OverflowError("intermediate overflow in fsum")
        del partials[i:]
        partials.append(x)
    if found:
        if math.isnan(special) and not _has_nan(seq):
            raise ValueError("-inf + inf in fsum")
        return special
    n = len(partials)
    if n == 0:
        return 0.0
    n -= 1
    hi = partials[n]
    lo = 0.0
    while n > 0:
        x = hi
        n -= 1
        y = partials[n]
        hi = x + y
        lo = y - (hi - x)
        if lo != 0.0:
            break
    # Half way between two floats, what is left decides.
    if n > 0 and (lo < 0.0 and partials[n - 1] < 0.0 or lo > 0.0 and partials[n - 1] > 0.0):
        y = lo * 2.0
        x = hi + y
        if y == x - hi:
            hi = x
    return hi


def _has_nan(seq) -> bool:
    for v in seq:
        if math.isnan(float(v)):
            return True
    return False


def dist(p, q) -> float:
    a = [float(v) for v in p]
    b = [float(v) for v in q]
    if len(a) != len(b):
        raise ValueError("both points must have the same number of dimensions")
    return _length([x - y for x, y in zip(a, b)])


def hypot(*coordinates) -> float:
    return _length([float(v) for v in coordinates])


# The square root of the sum of squares, scaled so that no square leaves the
# range of a float, and corrected once.
def _length(values: list[float]) -> float:
    most = 0.0
    bad = False
    for v in values:
        if math.isinf(v):
            return math.inf
        if math.isnan(v):
            bad = True
        if abs(v) > most:
            most = abs(v)
    if bad:
        return math.nan
    if most == 0.0:
        return 0.0
    scale = ldexp(1.0, -frexp(most)[1])
    squares: list[float] = []
    for v in values:
        x = v * scale
        squares.append(x * x)
        squares.append(_square_error(x, x * x))
    h = math.sqrt(fsum(squares))
    p = h * h
    squares.append(-p)
    squares.append(-_square_error(h, p))
    return (h + fsum(squares) / (2.0 * h)) / scale


# What `x * x` rounded to `p` left out.
def _square_error(x: float, p: float) -> float:
    t = x * 134217729.0
    hi = t - (t - x)
    lo = x - hi
    return ((hi * hi - p) + 2.0 * hi * lo) + lo * lo


def sumprod(p, q) -> Any:
    a: list[Any] = list(p)
    b: list[Any] = list(q)
    if len(a) != len(b):
        raise ValueError("Inputs are not the same length")
    total: Any = 0
    for i in range(len(a)):
        total += a[i] * b[i]
    return total


def modf(x) -> tuple[float, float]:
    v = float(x)
    if math.isinf(v):
        return math.copysign(0.0, v), v
    part = math.fmod(v, 1.0)
    return math.copysign(part, v), math.copysign(v - part, v)


def frexp(x) -> tuple[float, int]:
    v = float(x)
    if v == 0.0 or math.isinf(v) or math.isnan(v):
        return v, 0
    e = 0
    while abs(v) >= 1.0:
        v /= 2.0
        e += 1
    while abs(v) < 0.5:
        v *= 2.0
        e -= 1
    return v, e


def ldexp(x, i: int) -> float:
    return __hostos.ldexp(float(x), i)


def _checked(op: int, x: float) -> float:
    y: float = __hostos.libm(op, x)
    if math.isnan(y) and not math.isnan(x) or math.isinf(y) and not math.isinf(x) and op != 1:
        raise ValueError("math domain error")
    if math.isinf(y) and not math.isinf(x):
        raise OverflowError("math range error")
    return y


def cbrt(x) -> float:
    return __hostos.libm(0, float(x))


def expm1(x) -> float:
    return _checked(1, float(x))


def log1p(x) -> float:
    return _checked(2, float(x))


def asinh(x) -> float:
    return __hostos.libm(3, float(x))


def acosh(x) -> float:
    return _checked(4, float(x))


def atanh(x) -> float:
    return _checked(5, float(x))


def erf(x) -> float:
    return __hostos.libm(6, float(x))


def erfc(x) -> float:
    return __hostos.libm(7, float(x))


def exp2(x) -> float:
    y: float = __hostos.libm(8, float(x))
    if math.isinf(y) and not math.isinf(float(x)):
        raise OverflowError("math range error")
    return y
