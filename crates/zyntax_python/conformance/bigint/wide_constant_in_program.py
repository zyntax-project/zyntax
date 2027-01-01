# A constant wider than 64 bits makes the ints of the program unbounded,
# without a comment that asks for it.
print(2**100)
print(10**20 // 3, (2**64) % 1000007)
a = 9223372036854775807
print(a + 1, -a - 2, a * a, 1 << 70)
print(-(-a - 1), abs(-a - 1), (-a - 1) // -1)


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


print(factorial(25), fib(100))
h = 5381
for c in 'hello world this is a long string':
    h = h * 33 + ord(c)
print(h)
xs = [3, 2**63, 1]
print(sorted(xs), max(xs), sum(xs))
print(len(str(2**200)), f'{2**70}', int('99999999999999999999') + 1)
