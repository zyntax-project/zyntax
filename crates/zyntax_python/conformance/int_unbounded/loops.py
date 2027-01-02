# Hot loops over ints that grow past 64 bits.
BIG = 2**70


def factorial(n):
    out = BIG // BIG
    for i in range(2, n + 1):
        out *= i
    return out


def fib(n):
    a = BIG - BIG
    b = BIG // BIG
    for _ in range(n):
        a, b = b, a + b
    return a


def churn(n):
    total = 2**70
    for i in range(n):
        total += i * (2**65)
        total ^= i
        total -= total >> 7
        if total < 0:
            total = -total
    return total


def crossing(n):
    v = BIG // 2**7 - n // 2
    seen = 0
    for i in range(n):
        v += 1
        if v >= 2**63:
            seen += 1
    return v, seen


def kept(n):
    rows = [2**80 + i for i in range(n)]
    for i in range(n):
        rows[i] = rows[i] * rows[n - 1 - i] % (2**89 - 1)
    table = {}
    for r in rows:
        table[r] = table.get(r, 0) + 1
    return sum(rows), len(table), max(rows), min(rows)


print(factorial(50), fib(200), factorial(300) % 10**9)
print(churn(20000))
print(crossing(50000))
print(kept(5000))
