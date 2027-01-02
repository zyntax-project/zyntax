p, q = 61, 53
n = p * q
phi = (p - 1) * (q - 1)
e = 17
def inverse(a, m):
    t, nt, r, nr = 0, 1, m, a
    while nr:
        k = r // nr
        t, nt = nt, t - k * nt
        r, nr = nr, r - k * nr
    return t % m
d = inverse(e, phi)
msg = 65
enc = pow(msg, e, n)
print(d, enc, pow(enc, d, n))
