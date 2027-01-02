def egcd(a, b):
    if b == 0:
        return a, 1, 0
    g, x, y = egcd(b, a % b)
    return g, y, x - a // b * y
def crt(rs, ms):
    total = 1
    for m in ms:
        total *= m
    x = 0
    for r, m in zip(rs, ms):
        k = total // m
        g, inv, _ = egcd(k, m)
        x += r * inv * k
    return x % total
print(crt([5, 17, 29], [1000000007, 998244353, 1000000009]))
