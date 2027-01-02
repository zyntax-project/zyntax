def keys(p, q):
    n = p * q
    phi = (p - 1) * (q - 1)
    return n, phi
n, phi = keys(1000000007 * 97, 998244353 * 89)
print(n, phi)
