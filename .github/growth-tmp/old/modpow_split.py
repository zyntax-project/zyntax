def mp(b, e, m):
    r = 1
    while e > 0:
        if e & 1:
            p = r * b
            r = p % m
        q = b * b
        b = q % m
        e >>= 1
    return r
print(mp(3, 10**18, 2**61 - 1))
