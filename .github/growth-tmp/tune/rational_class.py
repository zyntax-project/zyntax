def gcd(a, b):
    while b:
        a, b = b, a % b
    return a
class Rational:
    def __init__(self, n, d):
        g = gcd(n, d)
        self.n = n // g
        self.d = d // g
    def __add__(self, o):
        return Rational(self.n * o.d + o.n * self.d, self.d * o.d)
t = Rational(0, 1)
for k in range(1, 50):
    t = t + Rational(1, k)
print(t.n, t.d)
