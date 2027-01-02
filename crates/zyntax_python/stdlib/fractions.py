# The standard `fractions` module's `Fraction`: two ints in lowest terms, the
# second above zero.

import math


def _gcd(a: int, b: int) -> int:
    while b != 0:
        a, b = b, a % b
    return a


# The text of a fraction or a decimal number as a numerator and denominator.
def _read(text: str) -> tuple[int, int]:
    bad = ValueError("Invalid literal for Fraction: " + repr(text))
    s = text.strip()
    negative = s.startswith("-")
    if negative or s.startswith("+"):
        s = s[1:]
    if "/" in s:
        top, _, bottom = s.partition("/")
        if not top.isdigit() or not bottom.isdigit():
            raise bad
        n = int(top)
        d = int(bottom)
    else:
        power = 0
        mark = s.lower().find("e")
        if mark >= 0:
            shift = s[mark + 1:]
            digits = shift[1:] if shift[:1] in ("-", "+") else shift
            if not digits.isdigit():
                raise bad
            power = int(shift)
            s = s[:mark]
        whole, dot, rest = s.partition(".")
        if not (whole + rest).isdigit():
            raise bad
        n = int(whole + rest)
        d = 1
        power -= len(rest)
        if power > 0:
            n *= 10 ** power
        elif power < 0:
            d = 10 ** -power
    return (-n if negative else n), d


def _of_float(x: float) -> tuple[int, int]:
    if math.isnan(x):
        raise ValueError("cannot convert NaN to integer ratio")
    if math.isinf(x):
        raise OverflowError("cannot convert Infinity to integer ratio")
    d = 1
    while x != math.floor(x):
        x *= 2.0
        d *= 2
    return int(x), d


class Fraction:
    def __init__(self, numerator: Any = 0, denominator: Any = None):
        n = 0
        d = 1
        if denominator is None:
            if isinstance(numerator, int):
                n = int(numerator)
            elif isinstance(numerator, Fraction):
                n = numerator.numerator
                d = numerator.denominator
            elif isinstance(numerator, float):
                n, d = _of_float(numerator)
            elif isinstance(numerator, str):
                n, d = _read(numerator)
            else:
                raise TypeError("argument should be a string or a Rational instance or have the as_integer_ratio() method")
        else:
            a = _fraction(numerator)
            b = _fraction(denominator)
            if a is None or b is None:
                raise TypeError("both arguments should be Rational instances")
            n = a.numerator * b.denominator
            d = a.denominator * b.numerator
        if d == 0:
            raise ZeroDivisionError("Fraction(" + str(n) + ", 0)")
        g = _gcd(abs(n), abs(d))
        if d < 0:
            g = -g
        self.numerator: int = n // g
        self.denominator: int = d // g

    def as_integer_ratio(self):
        return self.numerator, self.denominator

    def is_integer(self) -> bool:
        return self.denominator == 1

    def limit_denominator(self, max_denominator=1000000):
        if max_denominator < 1:
            raise ValueError("max_denominator should be at least 1")
        if self.denominator <= max_denominator:
            return Fraction(self.numerator, self.denominator)
        p0, q0, p1, q1 = 0, 1, 1, 0
        n, d = self.numerator, self.denominator
        while True:
            a = n // d
            q2 = q0 + a * q1
            if q2 > max_denominator:
                break
            p0, q0, p1, q1 = p1, q1, p0 + a * p1, q2
            n, d = d, n - a * d
        k = (max_denominator - q0) // q1
        if 2 * d * (q0 + k * q1) <= self.denominator:
            return Fraction(p1, q1)
        return Fraction(p0 + k * p1, q0 + k * q1)

    def __str__(self) -> str:
        if self.denominator == 1:
            return str(self.numerator)
        return str(self.numerator) + "/" + str(self.denominator)

    def __repr__(self) -> str:
        return "Fraction(" + str(self.numerator) + ", " + str(self.denominator) + ")"

    def __hash__(self) -> int:
        if self.denominator == 1:
            return hash(self.numerator)
        return hash(float(self)) if _exact(self.denominator) else hash((self.numerator, self.denominator))

    def __bool__(self) -> bool:
        return self.numerator != 0

    def __float__(self) -> float:
        return self.numerator / self.denominator

    def __int__(self) -> int:
        if self.numerator < 0:
            return -(-self.numerator // self.denominator)
        return self.numerator // self.denominator

    def __add__(self, other) -> Any:
        if isinstance(other, float):
            return float(self) + other
        b = _fraction(other)
        if b is None:
            return NotImplemented
        return Fraction(self.numerator * b.denominator + b.numerator * self.denominator,
                        self.denominator * b.denominator)

    def __radd__(self, other) -> Any:
        return self + other

    def __sub__(self, other) -> Any:
        if isinstance(other, float):
            return float(self) - other
        b = _fraction(other)
        if b is None:
            return NotImplemented
        return Fraction(self.numerator * b.denominator - b.numerator * self.denominator,
                        self.denominator * b.denominator)

    def __rsub__(self, other) -> Any:
        return -self + other

    def __mul__(self, other) -> Any:
        if isinstance(other, float):
            return float(self) * other
        b = _fraction(other)
        if b is None:
            return NotImplemented
        return Fraction(self.numerator * b.numerator, self.denominator * b.denominator)

    def __rmul__(self, other) -> Any:
        return self * other

    def __truediv__(self, other) -> Any:
        if isinstance(other, float):
            return float(self) / other
        b = _fraction(other)
        if b is None:
            return NotImplemented
        return Fraction(self.numerator * b.denominator, self.denominator * b.numerator)

    def __rtruediv__(self, other) -> Any:
        if isinstance(other, float):
            return other / float(self)
        a = _fraction(other)
        if a is None:
            return NotImplemented
        return a / self

    def __floordiv__(self, other) -> Any:
        if isinstance(other, float):
            return float(self) // other
        b = _fraction(other)
        if b is None:
            return NotImplemented
        return (self.numerator * b.denominator) // (self.denominator * b.numerator)

    def __rfloordiv__(self, other) -> Any:
        if isinstance(other, float):
            return other // float(self)
        a = _fraction(other)
        if a is None:
            return NotImplemented
        return a // self

    def __mod__(self, other) -> Any:
        if isinstance(other, float):
            return float(self) % other
        b = _fraction(other)
        if b is None:
            return NotImplemented
        return Fraction((self.numerator * b.denominator) % (b.numerator * self.denominator),
                        self.denominator * b.denominator)

    def __rmod__(self, other) -> Any:
        if isinstance(other, float):
            return other % float(self)
        a = _fraction(other)
        if a is None:
            return NotImplemented
        return a % self

    def __pow__(self, other) -> Any:
        if isinstance(other, Fraction):
            if other.denominator != 1:
                return float(self) ** float(other)
            other = other.numerator
        if isinstance(other, int):
            if other >= 0:
                return Fraction(self.numerator ** other, self.denominator ** other)
            return Fraction(self.denominator ** -other, self.numerator ** -other)
        if isinstance(other, float):
            return float(self) ** other
        return NotImplemented

    def __rpow__(self, other) -> Any:
        if self.denominator == 1 and self.numerator >= 0 and not isinstance(other, float):
            return other ** self.numerator
        return float(other) ** float(self)

    def __neg__(self):
        return Fraction(-self.numerator, self.denominator)

    def __pos__(self):
        return Fraction(self.numerator, self.denominator)

    def __abs__(self):
        return Fraction(abs(self.numerator), self.denominator)

    def _whole(self) -> int:
        n = self.numerator
        d = self.denominator
        floor = n // d
        twice = (n % d) * 2
        if twice > d or (twice == d and floor % 2 == 1):
            return floor + 1
        return floor

    def __round__(self, ndigits=None) -> Any:
        if ndigits is None:
            return self._whole()
        shift = 10 ** abs(ndigits)
        if ndigits > 0:
            return Fraction((self * shift)._whole(), shift)
        return Fraction(Fraction(self.numerator, self.denominator * shift)._whole() * shift)

    # Below zero, zero or above it as this is below, equal to or above `b`.
    def _against(self, b) -> int:
        return self.numerator * b.denominator - b.numerator * self.denominator

    def __eq__(self, other) -> Any:
        if isinstance(other, float):
            return float(self) == other and _exact(self.denominator)
        b = _fraction(other)
        if b is None:
            return NotImplemented
        return self.numerator == b.numerator and self.denominator == b.denominator

    def __lt__(self, other) -> Any:
        b = _comparable(other)
        if b is None:
            return NotImplemented
        return self._against(b) < 0

    def __le__(self, other) -> Any:
        b = _comparable(other)
        if b is None:
            return NotImplemented
        return self._against(b) <= 0

    def __gt__(self, other) -> Any:
        b = _comparable(other)
        if b is None:
            return NotImplemented
        return self._against(b) > 0

    def __ge__(self, other) -> Any:
        b = _comparable(other)
        if b is None:
            return NotImplemented
        return self._against(b) >= 0


# Whether a fraction over `d` is a float exactly, which the power of two it
# then is over shows.
def _exact(d: int) -> bool:
    while d % 2 == 0:
        d //= 2
    return d == 1


# An int or a Fraction as a Fraction, and None for anything else.
def _fraction(x: Any) -> Any:
    if isinstance(x, Fraction):
        return x
    if isinstance(x, int):
        return Fraction(x)
    return None


def _comparable(x: Any) -> Any:
    if isinstance(x, float):
        return Fraction(x)
    return _fraction(x)
