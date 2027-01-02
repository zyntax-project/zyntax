def square(x):
    return x * x
def powmod(b, e, m):
    r = 1
    while e:
        if e & 1:
            r = r * b % m
        b = square(b) % m
        e >>= 1
    return r
print(powmod(7, 2305843009213693950, 2305843009213693951))
