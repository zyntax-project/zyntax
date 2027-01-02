class A:
    def f(self, x): return x
    def g(self, x, y=1): return x + y
    def use(self): return self.f(1), self.g(1)
class B(A):
    def f(self, x, z=10): return x * z
    def g(self, x, y=1, w=5): return x + y + w
class C2(B):
    def f(self, x, z=20, *r): return x * z
print(A().use(), B().use(), C2().use())
for o in [A(), B(), C2()]: print(o.f(1), o.g(2))
class P:
    def h(self, x, y=1): return x + y
    def use(self): return self.h(1)
class Q(P):
    def h(self, x): return -x
print(P().use(), Q().use(), Q().h(3))
def call(o):
    try: return o.h(1, 2)
    except TypeError as e: return str(e)
print(call(P()), call(Q()))
class A3:
    def f(self, x, y=2): return x * y
    def use(self, x): return self.f(x) + self.f(x, y=5)
class B3(A3):
    def f(self, x, y=3): return -x * y
print(A3().use(1), B3().use(1))
for o in [A3(), B3()]: print(o.f(1))
