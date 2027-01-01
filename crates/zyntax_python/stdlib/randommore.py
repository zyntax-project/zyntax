# What the standard `random` module makes of its generator, drawing from it
# in the order that module does.

import math
import random

_NV_MAGICCONST = 1.7155277699214135
_TWOPI = 6.283185307179586


# The second of each two values `gauss` makes.
class _Gauss:
    def __init__(self):
        self.ready = False
        self.value = 0.0


_gauss = _Gauss()


def seed(a=None):
    _gauss.ready = False
    if a is None:
        random.seed()
    else:
        random.seed(a)


def _below(n: int) -> int:
    k = n.bit_length()
    r = random.getrandbits(k)
    while r >= n:
        r = random.getrandbits(k)
    return r


def shuffle(x):
    for i in reversed(range(1, len(x))):
        j = _below(i + 1)
        x[i], x[j] = x[j], x[i]


def sample(population, k, *, counts=None) -> list[Any]:
    pool: list[Any] = []
    if counts is None:
        pool = list(population)
    else:
        for item, count in zip(population, counts):
            for _ in range(count):
                pool.append(item)
    n = len(pool)
    if k < 0 or k > n:
        raise ValueError("Sample larger than population or is negative")
    picks: list[int] = []
    setsize = 21
    if k > 5:
        setsize += 4 ** math.ceil(math.log(k * 3) / math.log(4))
    if n <= setsize:
        places = list(range(n))
        for i in range(k):
            j = _below(n - i)
            picks.append(places[j])
            places[j] = places[n - i - 1]
    else:
        selected: set[int] = set()
        for i in range(k):
            j = _below(n)
            while j in selected:
                j = _below(n)
            selected.add(j)
            picks.append(j)
    return [pool[j] for j in picks]


def choices(population, weights=None, *, cum_weights=None, k=1) -> list[Any]:
    pool: list[Any] = list(population)
    n = len(pool)
    out: list[Any] = []
    if cum_weights is None:
        if weights is None:
            if n == 0:
                raise IndexError("list index out of range")
            for _ in range(k):
                out.append(pool[math.floor(random.random() * n)])
            return out
        sums: list[float] = []
        total = 0.0
        for w in weights:
            total += w
            sums.append(total)
    elif weights is not None:
        raise TypeError("Cannot specify both weights and cumulative weights")
    else:
        sums = [float(w) for w in cum_weights]
        total = sums[-1]
    if len(sums) != n:
        raise ValueError("The number of weights does not match the population")
    if total <= 0.0:
        raise ValueError("Total of weights must be greater than zero")
    for _ in range(k):
        at = random.random() * total
        lo = 0
        hi = n - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if at < sums[mid]:
                hi = mid
            else:
                lo = mid + 1
        out.append(pool[lo])
    return out


def gauss(mu=0.0, sigma=1.0) -> float:
    if _gauss.ready:
        _gauss.ready = False
        z = _gauss.value
    else:
        x2pi = random.random() * _TWOPI
        g2rad = math.sqrt(-2.0 * math.log(1.0 - random.random()))
        z = math.cos(x2pi) * g2rad
        _gauss.value = math.sin(x2pi) * g2rad
        _gauss.ready = True
    return mu + z * sigma


def normalvariate(mu=0.0, sigma=1.0) -> float:
    while True:
        u1 = random.random()
        u2 = 1.0 - random.random()
        z = _NV_MAGICCONST * (u1 - 0.5) / u2
        if z * z / 4.0 <= -math.log(u2):
            return mu + z * sigma


def lognormvariate(mu=0.0, sigma=1.0) -> float:
    return math.exp(normalvariate(mu, sigma))


def expovariate(lambd=1.0) -> float:
    return -math.log(1.0 - random.random()) / lambd


def triangular(low=0.0, high=1.0, mode=None) -> float:
    u = random.random()
    if high == low:
        return low
    c = 0.5 if mode is None else (mode - low) / (high - low)
    if u > c:
        u = 1.0 - u
        c = 1.0 - c
        low, high = high, low
    return low + (high - low) * math.sqrt(u * c)
