# The functions of the standard `statistics` module. The sums are exact: a
# number is an int over a power of two, held in big ints, and is rounded once,
# when the result is made.

import math
import __bigint
import __math


class StatisticsError(ValueError):
    pass


# `x` as the two ints whose quotient is exactly it, the second given as the
# power of two it is.
def _ratio(x: float) -> tuple[int, int]:
    if math.isinf(x) or math.isnan(x):
        raise StatisticsError("the data holds a value that is not finite")
    if x == 0.0:
        return 0, 0
    mantissa = x
    power = 0
    while abs(mantissa) >= 9007199254740992.0:
        mantissa /= 2.0
        power -= 1
    while mantissa != float(int(mantissa)):
        mantissa *= 2.0
        power += 1
    return int(mantissa), power


# The sum of the values, and of their squares when asked, over 2 ** power.
class _Sums:
    def __init__(self, data: Any, squares: bool):
        self.n = 0
        self.ints = True
        values: list[Any] = []
        for v in data:
            if isinstance(v, float):
                self.ints = False
            elif not isinstance(v, int):
                raise TypeError("can't convert type '" + type(v).__name__ + "' to numerator/denominator")
            values.append(v)
            self.n += 1
        pairs: list[tuple[int, int]] = []
        self.power = 0
        for v in values:
            if isinstance(v, float):
                pair = _ratio(float(v))
                pairs.append(pair)
                if pair[1] > self.power:
                    self.power = pair[1]
            else:
                pairs.append((int(v), 0))
        self.total: Any = 0
        self.squares: Any = 0
        for top, power in pairs:
            whole: Any = __bigint.lshift(top, self.power - power)
            self.total = __bigint.add(self.total, whole)
            if squares:
                self.squares = __bigint.add(self.squares, __bigint.mul(whole, whole))


def _quotient(top: Any, bottom: Any) -> float:
    return __bigint._truediv(top, bottom)


def _power(n: int) -> Any:
    return __bigint.lshift(1, n)


# `top / bottom` as the kind of number the data has: whole results of ints
# are ints.
def _converted(top: Any, bottom: Any, ints: bool) -> Any:
    if ints:
        pair = __bigint.divmod_(top, bottom)
        if pair[1] == 0:
            return pair[0]
    return _quotient(top, bottom)


def mean(data) -> Any:
    sums = _Sums(data, False)
    if sums.n < 1:
        raise StatisticsError("mean requires at least one data point")
    return _converted(sums.total, __bigint.mul(_power(sums.power), sums.n), sums.ints)


def fmean(data, weights=None) -> float:
    values = [float(v) for v in data]
    if weights is None:
        if len(values) == 0:
            raise StatisticsError("fmean requires at least one data point")
        return __math.fsum(values) / len(values)
    given = [float(w) for w in weights]
    if len(given) != len(values):
        raise StatisticsError("data and weights must be the same length")
    total = __math.fsum(given)
    if total == 0.0:
        raise StatisticsError("sum of weights must be non-zero")
    return __math.fsum([v * w for v, w in zip(values, given)]) / total


def median(data) -> Any:
    values: list[Any] = sorted(data)
    n = len(values)
    if n == 0:
        raise StatisticsError("no median for empty data")
    if n % 2 == 1:
        return values[n // 2]
    return (values[n // 2 - 1] + values[n // 2]) / 2


def median_low(data) -> Any:
    values: list[Any] = sorted(data)
    n = len(values)
    if n == 0:
        raise StatisticsError("no median for empty data")
    return values[(n - 1) // 2]


def median_high(data) -> Any:
    values: list[Any] = sorted(data)
    if len(values) == 0:
        raise StatisticsError("no median for empty data")
    return values[len(values) // 2]


def _counted(data) -> dict[Any, int]:
    counts: dict[Any, int] = {}
    for v in data:
        counts[v] = counts.get(v, 0) + 1
    return counts


def mode(data) -> Any:
    best: Any = None
    most = 0
    for value, count in _counted(data).items():
        if count > most:
            best = value
            most = count
    if most == 0:
        raise StatisticsError("no mode for empty data")
    return best


def multimode(data) -> list[Any]:
    counts = _counted(data)
    most = 0
    for count in counts.values():
        if count > most:
            most = count
    return [value for value, count in counts.items() if count == most]


# The sum of the squared distances from the mean, as an exact quotient, over
# `less` fewer values than there are.
def _spread(data: Any, less: int, what: str) -> tuple[Any, Any, bool]:
    sums = _Sums(data, True)
    if sums.n <= less:
        if less == 1:
            raise StatisticsError(what + " requires at least two data points")
        raise StatisticsError(what + " requires at least one data point")
    top: Any = __bigint.sub(__bigint.mul(sums.squares, sums.n), __bigint.mul(sums.total, sums.total))
    bottom: Any = __bigint.mul(_power(2 * sums.power), __bigint.mul(sums.n, sums.n - less))
    return top, bottom, sums.ints


def variance(data) -> Any:
    top, bottom, ints = _spread(data, 1, "variance")
    return _converted(top, bottom, ints)


def pvariance(data) -> Any:
    top, bottom, ints = _spread(data, 0, "pvariance")
    return _converted(top, bottom, ints)


# The square root of `top / bottom`, rounded once.
def _root(top: Any, bottom: Any) -> float:
    if top == 0:
        return 0.0
    size = (__bigint._bits_of(__bigint._parts(top)[1]) - __bigint._bits_of(__bigint._parts(bottom)[1]) - 109) // 2
    if size >= 0:
        whole: Any = _odd_root(top, __bigint.lshift(bottom, 2 * size))
        return _quotient(__bigint.lshift(whole, size), 1)
    whole = _odd_root(__bigint.lshift(top, -2 * size), bottom)
    return _quotient(whole, __bigint.lshift(1, -size))


# The whole square root of a quotient, its last bit set when it is not exact.
def _odd_root(n: Any, m: Any) -> Any:
    a: Any = __bigint.isqrt(__bigint.floordiv(n, m))
    if __bigint._compare(__bigint.mul(__bigint.mul(a, a), m), n) != 0:
        return a | 1
    return a


def stdev(data) -> float:
    top, bottom, ints = _spread(data, 1, "stdev")
    return _root(top, bottom)


def pstdev(data) -> float:
    top, bottom, ints = _spread(data, 0, "pstdev")
    return _root(top, bottom)


def geometric_mean(data) -> float:
    values = [float(v) for v in data]
    if len(values) == 0:
        raise StatisticsError("Must have a non-empty dataset")
    for v in values:
        if v < 0.0:
            raise StatisticsError("No negative inputs allowed: " + repr(v))
        if v == 0.0:
            return 0.0
    return math.exp(__math.fsum([math.log(v) for v in values]) / len(values))


def quantiles(data, *, n=4, method="exclusive") -> list[Any]:
    if n < 1:
        raise StatisticsError("n must be at least 1")
    values: list[Any] = sorted(data)
    size = len(values)
    if size < 2:
        if size == 1:
            return values * (n - 1)
        raise StatisticsError("must have at least one data point")
    out: list[Any] = []
    if method == "inclusive":
        m = size - 1
        for i in range(1, n):
            j = i * m // n
            delta = i * m - j * n
            out.append((values[j] * (n - delta) + values[j + 1] * delta) / n)
        return out
    if method == "exclusive":
        m = size + 1
        for i in range(1, n):
            j = i * m // n
            if j < 1:
                j = 1
            elif j > size - 1:
                j = size - 1
            delta = i * m - j * n
            out.append((values[j - 1] * (n - delta) + values[j] * delta) / n)
        return out
    raise ValueError("Unknown method: " + repr(method))
