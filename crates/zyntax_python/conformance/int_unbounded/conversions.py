# Ints of any size through bytes formats, JSON, statistics and the
# functions that take nothing but ints.
import json
import math
import statistics


def dyn(x):
    return [x, "s", None][0]


def shown(f):
    try:
        print(f())
    except Exception as e:
        print(type(e).__name__, e)


def spelled(v):
    # Formats made when the program runs.
    print((b"%" + b"d|") % v, (b"%" + b"x|") % v, (b"%" + b"X|") % v, (b"%" + b"o|") % v)
    print((b"%" + b"5d|") % v, (b"%" + b"5x|") % v, (b"%" + b"5X|") % v, (b"%" + b"5o|") % v)
    print((b"%" + b"05d|") % v, (b"%" + b"05x|") % v, (b"%" + b"05X|") % v, (b"%" + b"05o|") % v)
    print((b"%" + b"-5d|") % v, (b"%" + b"-5x|") % v, (b"%" + b"-5X|") % v, (b"%" + b"-5o|") % v)
    print((b"%" + b"030d|") % v, (b"%" + b"030x|") % v, (b"%" + b"030X|") % v, (b"%" + b"030o|") % v)
    print((b"%" + b"-30d|") % v, (b"%" + b"-30x|") % v, (b"%" + b"-30X|") % v, (b"%" + b"-30o|") % v)
    print((b"%" + b"30d|") % v, (b"%" + b"30x|") % v, (b"%" + b"30X|") % v, (b"%" + b"30o|") % v)


for v in [5, -10, 0, 2**63 - 1, -2**63, 2**70 + 10, -2**70 - 10]:
    spelled(dyn(v))
print((b"%05s|" + b"") % b"-5", (b"%-5s|" + b"") % b"-5")

wide = dyn(2**70)
print(json.dumps({wide: 1, -wide: [wide], 5: None}))
print(json.loads('{"a": [12345678901234567890, -123456789012345678901234567890, 9223372036854775807, -9223372036854775808, -5]}'))

print(statistics.mean([2**70, 2**70 + 2]), statistics.variance([2**70, 2**70 + 2]))
print(statistics.mean([2**70, 0.5]), statistics.mean([1, 2, 6]))


class Index:
    def __index__(self):
        return 12


print(math.gcd(dyn(Index()), 8), math.isqrt(dyn(Index())), hex(dyn(Index())))
for wrong in [2.0, "a", None]:
    shown(lambda: math.isqrt(dyn(wrong)))
    shown(lambda: math.gcd(dyn(wrong), 4))
    shown(lambda: hex(dyn(wrong)))
shown(lambda: wide & dyn(1.5))
shown(lambda: dyn(1.5) | wide)
shown(lambda: wide ^ 2.0)
shown(lambda: wide << dyn(2.0))
