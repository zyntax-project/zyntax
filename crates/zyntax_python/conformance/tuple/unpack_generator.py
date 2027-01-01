# A generator unpacks into targets of its own length.
def g(n):
    for i in range(n):
        yield i


def f():
    a, b = g(2)
    print(a, b)
    (c, d), e = (x for x in [(1, 2), 3])
    print(c, d, e)
    for n in (1, 3):
        try:
            a, b = g(n)
            print("unpacked")
        except ValueError:
            print("refused", n)
    for i, j in [g(2), g(2)]:
        print(i, j)


f()
a, b = g(2)
print(a, b)
