def mulmod(a, b, m):
    return a * b % m
x = 3
for _ in range(50):
    x = mulmod(x, x, 10 ** 18 + 9)
print(x)
