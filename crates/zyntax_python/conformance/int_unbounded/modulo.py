# A remainder of a product past 64 bits.
def mulmod(a: int, b: int, m: int):
    return a * b % m, (a * b) % m


def madmod(a: int, b: int, c: int, m: int):
    return (a * b + c) % m, (c + a * b) % m, (a * b - c) % m


def power(b: int, e: int, m: int):
    out = 1
    b %= m
    while e > 0:
        if e & 1:
            out = out * b % m
        b = b * b % m
        e >>= 1
    return out


def square(x: int):
    return x * x % (10**18 + 9), x * x % 1000000007


print(power(3, 10**18, 2**61 - 1), power(7, 2**62, 2**63 - 25), power(-5, 77, 10**18 + 9))
edges = [0, 1, -1, 2, 3, 2**31, 2**32 + 1, 2**62 + 3, -(2**62) - 7, 2**63 - 1, -(2**63), 10**18, -(10**18) - 1]
for a in edges:
    print(a, square(a))
    for b in edges:
        row = []
        for m in edges:
            try:
                row.append(mulmod(a, b, m))
            except ZeroDivisionError as e:
                row.append(str(e))
            for c in [0, 5, -5, 2**63 - 1, -(2**63)]:
                try:
                    row.append(madmod(a, b, c, m))
                except ZeroDivisionError as e:
                    row.append("Z")
        print(a, b, row)


def order():
    log = []

    def v(name, x):
        log.append(name)
        return x

    r = v("a", 2**62 + 1) * v("b", 2**61 + 3) % v("m", 10**18 + 9)
    r2 = (v("a", 2**62 + 1) * v("b", 2**61 + 3) + v("c", 7)) % v("m", 10**18 + 9)
    return r, r2, log


print(order())
state = 12345
for i in range(200000):
    state = (state * 6364136223846793005 + 1442695040888963407) % (2**63 - 25)
print(state)
