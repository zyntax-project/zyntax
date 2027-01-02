# What the standard `random` module makes of its generator, drawing from it
# in the order that module does.

import math
import random
import time

_NV_MAGICCONST = 1.7155277699214135
_TWOPI = 6.283185307179586


# What every generator makes of its `random` and `getrandbits`.
class _Draws:
    def __init__(self):
        # The second of each two values `gauss` makes.
        self._kept = False
        self._other = 0.0

    def random(self) -> float:
        return random.random()

    def getrandbits(self, k: int) -> int:
        return random.getrandbits(k)

    def _below(self, n: int) -> int:
        k = n.bit_length()
        r = self.getrandbits(k)
        while r >= n:
            r = self.getrandbits(k)
        return r

    def shuffle(self, x):
        for i in reversed(range(1, len(x))):
            j = self._below(i + 1)
            x[i], x[j] = x[j], x[i]

    def sample(self, population, k, *, counts=None) -> list[Any]:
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
                j = self._below(n - i)
                picks.append(places[j])
                places[j] = places[n - i - 1]
        else:
            selected: set[int] = set()
            for i in range(k):
                j = self._below(n)
                while j in selected:
                    j = self._below(n)
                selected.add(j)
                picks.append(j)
        return [pool[j] for j in picks]

    def choices(self, population, weights=None, *, cum_weights=None, k=1) -> list[Any]:
        pool: list[Any] = list(population)
        n = len(pool)
        out: list[Any] = []
        if cum_weights is None:
            if weights is None:
                if n == 0:
                    raise IndexError("list index out of range")
                for _ in range(k):
                    out.append(pool[math.floor(self.random() * n)])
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
            at = self.random() * total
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

    def gauss(self, mu=0.0, sigma=1.0) -> float:
        if self._kept:
            self._kept = False
            z = self._other
        else:
            x2pi = self.random() * _TWOPI
            g2rad = math.sqrt(-2.0 * math.log(1.0 - self.random()))
            z = math.cos(x2pi) * g2rad
            self._other = math.sin(x2pi) * g2rad
            self._kept = True
        return mu + z * sigma

    def normalvariate(self, mu=0.0, sigma=1.0) -> float:
        while True:
            u1 = self.random()
            u2 = 1.0 - self.random()
            z = _NV_MAGICCONST * (u1 - 0.5) / u2
            if z * z / 4.0 <= -math.log(u2):
                return mu + z * sigma

    def lognormvariate(self, mu=0.0, sigma=1.0) -> float:
        return math.exp(self.normalvariate(mu, sigma))

    def gammavariate(self, alpha, beta) -> float:
        if alpha <= 0.0 or beta <= 0.0:
            raise ValueError("gammavariate: alpha and beta must be > 0.0")
        if alpha == 1.0:
            return -math.log(1.0 - self.random()) * beta
        if alpha > 1.0:
            ainv = math.sqrt(2.0 * alpha - 1.0)
            bbb = alpha - math.log(4.0)
            ccc = alpha + ainv
            while True:
                u1 = self.random()
                if not 1e-7 < u1 < 0.9999999:
                    continue
                u2 = 1.0 - self.random()
                v = math.log(u1 / (1.0 - u1)) / ainv
                x = alpha * math.exp(v)
                z = u1 * u1 * u2
                r = bbb + ccc * v - x
                if r + 1.0 + math.log(4.5) - 4.5 * z >= 0.0 or r >= math.log(z):
                    return x * beta
        while True:
            b = (math.e + alpha) / math.e
            p = b * self.random()
            y = p ** (1.0 / alpha) if p <= 1.0 else -math.log((b - p) / alpha)
            u1 = self.random()
            if p > 1.0:
                if u1 <= y ** (alpha - 1.0):
                    return y * beta
            elif u1 <= math.exp(-y):
                return y * beta

    def betavariate(self, alpha, beta) -> float:
        y = self.gammavariate(alpha, 1.0)
        if y:
            return y / (y + self.gammavariate(beta, 1.0))
        return 0.0

    def paretovariate(self, alpha) -> float:
        u = 1.0 - self.random()
        return u ** (-1.0 / alpha)

    def weibullvariate(self, alpha, beta) -> float:
        u = 1.0 - self.random()
        return alpha * (-math.log(u)) ** (1.0 / beta)

    def expovariate(self, lambd=1.0) -> float:
        return -math.log(1.0 - self.random()) / lambd

    def triangular(self, low=0.0, high=1.0, mode=None) -> float:
        u = self.random()
        if high == low:
            return low
        c = 0.5 if mode is None else (mode - low) / (high - low)
        if u > c:
            u = 1.0 - u
            c = 1.0 - c
            low, high = high, low
        return low + (high - low) * math.sqrt(u * c)


_host = _Draws()


def seed(a=None):
    _host._kept = False
    if a is None:
        random.seed()
    else:
        random.seed(a)


def shuffle(x):
    _host.shuffle(x)


def sample(population, k, *, counts=None) -> list[Any]:
    return _host.sample(population, k, counts=counts)


def choices(population, weights=None, *, cum_weights=None, k=1) -> list[Any]:
    return _host.choices(population, weights, cum_weights=cum_weights, k=k)


def gauss(mu=0.0, sigma=1.0) -> float:
    return _host.gauss(mu, sigma)


def normalvariate(mu=0.0, sigma=1.0) -> float:
    return _host.normalvariate(mu, sigma)


def lognormvariate(mu=0.0, sigma=1.0) -> float:
    return _host.lognormvariate(mu, sigma)


def gammavariate(alpha, beta) -> float:
    return _host.gammavariate(alpha, beta)


def betavariate(alpha, beta) -> float:
    return _host.betavariate(alpha, beta)


def paretovariate(alpha) -> float:
    return _host.paretovariate(alpha)


def weibullvariate(alpha, beta) -> float:
    return _host.weibullvariate(alpha, beta)


def expovariate(lambd=1.0) -> float:
    return _host.expovariate(lambd)


def triangular(low=0.0, high=1.0, mode=None) -> float:
    return _host.triangular(low, high, mode)


# The Mersenne Twister with a state of its own.
class Random(_Draws):
    def __init__(self, x=None):
        self._kept = False
        self._other = 0.0
        self._state: list[int] = [0] * 624
        self._at = 624
        self.seed(x)

    def _start(self, s: int):
        mt = self._state
        mt[0] = s & 0xFFFFFFFF
        for i in range(1, 624):
            before = mt[i - 1]
            mt[i] = (1812433253 * (before ^ (before >> 30)) + i) & 0xFFFFFFFF
        self._at = 624

    def seed(self, a=None):
        self._kept = False
        if a is None:
            a = time.time_ns()
        if not isinstance(a, int):
            raise TypeError("a generator is seeded with an int here")
        n: int = abs(a)
        key: list[int] = [n & 0xFFFFFFFF]
        n >>= 32
        while n > 0:
            key.append(n & 0xFFFFFFFF)
            n >>= 32
        self._start(19650218)
        mt = self._state
        i = 1
        j = 0
        for _ in range(624):
            before = mt[i - 1]
            mt[i] = ((mt[i] ^ ((before ^ (before >> 30)) * 1664525)) + key[j] + j) & 0xFFFFFFFF
            i += 1
            j += 1
            if i >= 624:
                mt[0] = mt[623]
                i = 1
            if j >= len(key):
                j = 0
        for _ in range(623):
            before = mt[i - 1]
            mt[i] = ((mt[i] ^ ((before ^ (before >> 30)) * 1566083941)) - i) & 0xFFFFFFFF
            i += 1
            if i >= 624:
                mt[0] = mt[623]
                i = 1
        mt[0] = 0x80000000

    def _word(self) -> int:
        mt = self._state
        if self._at >= 624:
            for i in range(624):
                y = (mt[i] & 0x80000000) | (mt[(i + 1) % 624] & 0x7FFFFFFF)
                v = mt[(i + 397) % 624] ^ (y >> 1)
                if y & 1:
                    v ^= 0x9908B0DF
                mt[i] = v
            self._at = 0
        y = mt[self._at]
        self._at += 1
        y ^= y >> 11
        y ^= (y << 7) & 0x9D2C5680
        y ^= (y << 15) & 0xEFC60000
        return y ^ (y >> 18)

    def random(self) -> float:
        a = self._word() >> 5
        b = self._word() >> 6
        return (a * 67108864.0 + b) * (1.0 / 9007199254740992.0)

    def getrandbits(self, k: int) -> int:
        if k < 0:
            raise ValueError("number of bits must be non-negative")
        if k > 62:
            raise OverflowError("more than 62 random bits at once")
        if k == 0:
            return 0
        if k <= 32:
            return self._word() >> (32 - k)
        low = self._word()
        return low | ((self._word() >> (64 - k)) << 32)

    def randrange(self, start, stop=None, step=1) -> int:
        first: int = 0
        last: int = start
        if stop is not None:
            first = start
            last = stop
        if step == 0:
            raise ValueError("zero step for randrange()")
        if step > 0:
            n = (last - first + step - 1) // step
        else:
            n = (last - first + step + 1) // step
        if n <= 0:
            if stop is None:
                raise ValueError("empty range for randrange()")
            raise ValueError(f"empty range in randrange({first}, {last})")
        return first + step * self._below(n)

    def randint(self, a: int, b: int) -> int:
        if b < a:
            raise ValueError(f"empty range in randint({a}, {b})")
        return a + self._below(b - a + 1)

    def uniform(self, a, b) -> float:
        return a + (b - a) * self.random()

    def choice(self, seq) -> Any:
        if len(seq) == 0:
            raise IndexError("Cannot choose from an empty sequence")
        return seq[self._below(len(seq))]
