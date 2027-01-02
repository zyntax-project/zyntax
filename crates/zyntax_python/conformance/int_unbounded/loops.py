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


print(factorial(50), fib(200), factorial(300) % 10**9)
print(churn(20000))
