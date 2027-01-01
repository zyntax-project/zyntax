# The least int, whose magnitude is no int, counts that reach the last int,
# and text and floats read as ints.
import math


def right(f, exact):
    try:
        return str(f()) == exact
    except OverflowError:
        return True


big = 9223372036854775807
low = -big - 1
print([math.gcd(a, b) for a in (low, low + 1, -6, 1, 4) for b in (-1, 1, 6, -4, 2**62, big)])
print(math.gcd(low + 1, 0), math.gcd(0, -4), math.gcd(0, 0))
print(right(lambda: math.gcd(low, 0), '9223372036854775808'), right(lambda: math.gcd(low, low), '9223372036854775808'))


def counted(start):
    out = [i for i, x in enumerate([5, 6], start)]
    for i, c in enumerate('ab', start):
        out.append(i)
    for i, (a, b) in enumerate(zip('ab', 'cd'), start):
        out.append(i)
    return out


print(counted(0), counted(-3), counted(2**61))
print(right(lambda: counted(big), '[' + ', '.join(['9223372036854775807, 9223372036854775808'] * 3) + ']'))
print(right(lambda: list(enumerate('ab', big)), "[(9223372036854775807, 'a'), (9223372036854775808, 'b')]"))

print(int('1_000'), int('-1_0'), float('1_000'), int('0_0'), int('9_223_372_036_854_775_807'))
print([int(x) for x in ['1_2', 3, 4.5]], [float(x) for x in ['1_2', 3]])
print(right(lambda: int('9_223_372_036_854_775_808'), '9223372036854775808'))
print('%d %i' % (1.9, -2.9), ['%d' % x for x in [2.5, 3, True]])
print(right(lambda: '%d' % 1e19, '10000000000000000000'))
print(right(lambda: '%d' % [1e19, 'a'][0], '10000000000000000000'))
print(right(lambda: 2**100, '1267650600228229401496703205376'), 2**64 % 1000007, 1 << 70 >> 68)
