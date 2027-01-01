# An int operation whose exact result leaves 64 bits gives that result or
# raises OverflowError. It never gives another number.
import math
import operator
from functools import reduce


def right(f, exact):
    try:
        return str(f()) == exact
    except OverflowError:
        return True


def add(a, b): return a + b
def sub(a, b): return a - b
def mul(a, b): return a * b
def power(a, b): return a ** b
def floordiv(a, b): return a // b
def mod(a, b): return a % b
def left(a, b): return a << b
def shift_right(a, b): return a >> b
def neg(a): return -a


big = 9223372036854775807
low = -big - 1

print('typed')
print(right(lambda: add(big, 1), '9223372036854775808'), add(big, -1))
print(right(lambda: sub(low, 1), '-9223372036854775809'), sub(low, -1))
print(right(lambda: mul(big, big), '85070591730234615847396907784232501249'), mul(3037000499, 3037000499))
print(right(lambda: mul(low, -1), '9223372036854775808'), mul(low, 1))
print(right(lambda: power(2, 100), '1267650600228229401496703205376'), power(3, 39), power(-2, 63))
print(right(lambda: power(7, 23), '27368747340080916343'), power(7, 22), power(-1, 10**9 + 1))
print(right(lambda: floordiv(low, -1), '9223372036854775808'), floordiv(low, 1), mod(low, -1))
print(right(lambda: left(1, 63), '9223372036854775808'), left(1, 62), left(-1, 63), left(0, 99))
print(right(lambda: left(3, 64), '55340232221128654848'), shift_right(-5, 70), shift_right(5, 64))
print(right(lambda: neg(low), '9223372036854775808'), right(lambda: abs(low), '9223372036854775808'))
for shift in (left, shift_right):
    try:
        shift(1, -1)
    except ValueError as e:
        print(e)

print('dynamic')
d = [low, -1, 2.5, big]
print(right(lambda: -d[0], '9223372036854775808'), right(lambda: abs(d[0]), '9223372036854775808'))
print(right(lambda: d[0] // d[1], '9223372036854775808'), d[0] % d[1])
print(right(lambda: d[0] + d[1], '-9223372036854775809'), right(lambda: d[3] - d[1], '9223372036854775808'))
print(right(lambda: d[0] * d[1], '9223372036854775808'), d[3] + d[1])

print('in place')


class Box:
    def __init__(self):
        self.n = 2**62


def grow(box, xs, table):
    box.n += 2**62
    return box.n


def scale(box, xs, table):
    xs[0] *= 3
    return xs[0]


def count(box, xs, table):
    table['a'] += 2**62
    return table['a']


print(right(lambda: grow(Box(), [], {}), '9223372036854775808'))
print(right(lambda: scale(Box(), [2**62], {}), '13835058055282163712'))
print(right(lambda: count(Box(), [], {'a': 2**62}), '9223372036854775808'))


def factorial(n):
    r = 1
    for i in range(2, n + 1):
        r *= i
    return r


def fib(n):
    a, b = 0, 1
    for _ in range(n):
        a, b = b, a + b
    return a


print(factorial(20), right(lambda: factorial(25), '15511210043330985984000000'))
print(fib(90), right(lambda: fib(100), '354224848179261915075'))

print('calls')
print(right(lambda: sum([2**62, 2**62]), '9223372036854775808'), sum([2**62, 2**62, -2**62]))
print(right(lambda: reduce(operator.mul, range(1, 25)), '620448401733239439360000'))
print(right(lambda: math.factorial(21), '51090942171709440000'), math.factorial(20))
print(right(lambda: math.prod([2**40, 2**40]), '1208925819614629174706176'))
print(pow(3, 2**61, 2**62 + 1), pow(2, 62, 10**18))
print(right(lambda: round(big, -1), '9223372036854775810'), round(big, 0))

print('text and floats')
digits = '99999999999999999999'
print(right(lambda: int(digits), digits), right(lambda: int('-' + digits), '-' + digits))
print(right(lambda: int('f' * 17, 16), '295147905179352825855'), int('7' + 'f' * 15, 16))
print(int(str(big)), int(str(low)), int('-8' + '0' * 15, 16))
x = float(digits)
print(right(lambda: int(x), '100000000000000000000'), right(lambda: round(x), '100000000000000000000'))
print(right(lambda: math.floor(x), '100000000000000000000'), right(lambda: math.ceil(-x), '-100000000000000000000'))
for value in (float('inf'), float('nan')):
    try:
        print(int(value))
    except (OverflowError, ValueError) as e:
        print(type(e).__name__, e)

print('masks')


def step(seed):
    return (seed * 6364136223846793005 + 1442695040888963407) & 0xffffffff


def times33(text):
    h = 5381
    for c in text:
        h = (h * 33 + ord(c)) & 0xffffffffffff
    return h


seed = 1
for _ in range(5):
    seed = step(seed)
    print(seed)
print(times33('the quick brown fox jumps over the lazy dog'))


def mix(values):
    h = values[0]
    for v in values:
        h = ((h << 5) * 6364136223846793005 + v - 7) & 0xffffffffffff
    return h


print(mix([1, 2, 3]), mix([2**62, 5, True, 2**61]), mix([d[0], d[1], d[3]]))
print((d[0] * d[3]) & 255, (d[3] * 3) % 1024, (d[1] * 2) & -1)
# `d[0]` could be a float, which would read the whole product.
print(right(lambda: (d[3] * 3 + d[0]) % 1024, '1021'))


print('ranges')


def rounds(start, stop, step):
    n = 0
    for i in range(start, stop, step):
        n += 1
        if n > 9:
            break
    return n


def fives(start, stop):
    xs = []
    for i in range(start, stop, 5):
        xs.append(i)
        if len(xs) > 9:
            break
    return xs


print(right(lambda: rounds(big - 7, big, 5), '2'), rounds(big - 7, big - 1, 7))
print(right(lambda: rounds(low + 7, low, -5), '2'), rounds(low + 7, low, -7))
print(right(lambda: rounds(0, big, 2**62 + 1), '2'), right(lambda: rounds(-1, low, low), '1'))
print(rounds(0, big, 2), rounds(0, low, -3), rounds(low, big, 1), rounds(big, 5, 7), rounds(1, 20, 4))
print(right(lambda: len(fives(big - 7, big)), '2'), fives(0, 20))
print(list(range(big - 7, big, 5)), list(range(low + 7, low, -5)), list(range(big - 2, big)))
print(right(lambda: [i for i in range(big - 7, big, 5)], str([big - 7, big - 2])))
print(right(lambda: sum(1 for i in range(big - 7, big, 5)), '2'))
