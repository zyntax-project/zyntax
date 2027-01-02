# Names a class body gives, read and stored through instances.
class A:
    x = 2
    reg = {}
    debug = False

    def __init__(self, v):
        if v:
            self.x = v

    def put(self, k, v):
        self.reg[k] = v


print(A(0).x, A(3).x, A.x)
A(0).put("k", 1)
print(A.reg, A(1).reg)
a = A(0)
a.debug = True
a.x += 1
print(a.debug, A.debug, a.x, A.x)


class B(A):
    x = 7


print(B(0).x, B(1).x, B.x, A.x)


class C:
    p = q = 0
    m, n = 1, "two"
    rows = [m, 5]
    size = len(rows)
    squares = [i * i for i in range(4)]
    total = sum(squares)
    add = lambda self, k: self.p + k
    twice = staticmethod(lambda k: k * 2)
    made = 0

    def __init__(self):
        type(self).made += 1
        self.__class__.q += 2


C()
c = C()
print(C.p, c.p, C.m, c.n, C.rows, C.size, C.squares, c.total)
print(c.add(4), C.twice(5), c.twice(6), C.made, C.q)
