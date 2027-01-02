def gcd(a, b):
    while b:
        a, b = b, a % b
    return a
n, d = 0, 1
for k in range(1, 11):
    n, d = n * k + d, d * k
    g = gcd(n, d)
    n //= g
    d //= g
print(n, d)
