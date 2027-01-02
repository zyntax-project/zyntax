def fibs(limit):
    a, b = 0, 1
    while a < limit:
        yield a
        a, b = b, a + b
print(sum(f for f in fibs(4000000) if f % 2 == 0))
