def a(n):
    s = 0
    for i in range(30000):
        s = (s * 7 + i * n) % 99991
    return s
def b(n):
    s = 0.5
    for i in range(1, 30000):
        s += i / n
    return round(s, 4)
def c(n):
    out = []
    for i in range(20000):
        out.append(i * n)
    return out[-1], len(out)
def d(n):
    for i in range(20000):
        if i == 19999:
            raise ValueError(f"at {n}")
def e(n):
    for i in range(20000):
        if i % 9999 == 0:
            yield i + n
def f(n):
    s = 1
    for i in range(1, 200):
        s *= i
    return s % (10**9 + n)
def g(n):
    if n == 0:
        return 0
    s = 0
    for i in range(20000):
        s += i % n
    return s + g(n - 1)
print(a(3), b(3), c(3), f(7), g(5))
try:
    d(4)
except ValueError as x:
    print("caught", x)
print(list(e(1)))
k = {i: str(i) for i in range(2000)}
print(sum(len(v) for v in k.values()))
