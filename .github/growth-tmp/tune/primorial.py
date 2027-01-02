def primes(n):
    out = []
    for k in range(2, n):
        if all(k % p for p in out):
            out.append(k)
    return out
r = 1
for p in primes(100):
    r *= p
print(r)
