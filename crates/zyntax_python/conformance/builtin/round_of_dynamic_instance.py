class N:
    def __round__(self, n=0): return n
xs = [N(), 2.5]
print(round(xs[0], 2))
print(round(xs[0]))
print(round(xs[1]), round(xs[1], 1))
class M:
    def __round__(self, n=None): return "M%s" % (n,)
    def __abs__(self): return "ab"
import math
ys = [M(), 2.5, 3]
for y in ys:
    print(round(y), round(y, 1), abs(y))
print(round(M(), 3), round(M()))
def r(v, *a): return round(v, a[0]) if a else round(v)
print(r(M()), r(M(), 2), r(1.25, 1))
try:
    print(round(["a", 1][0]))
except TypeError as e: print(e)
try:
    print(round(["a", 1][0], 2))
except TypeError as e: print(e)
