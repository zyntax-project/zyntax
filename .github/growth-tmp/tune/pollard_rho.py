def gcd(a, b):
    while b:
        a, b = b, a % b
    return a
def rho(n):
    x = y = 2
    d = 1
    while d == 1:
        x = (x * x + 1) % n
        y = (y * y + 1) % n
        y = (y * y + 1) % n
        d = gcd(abs(x - y), n)
    return d
print(rho(8051))
