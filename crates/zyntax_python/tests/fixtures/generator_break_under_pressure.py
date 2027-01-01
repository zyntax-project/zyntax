def gens(n):
    def g(m):
        for i in range(m):
            yield i, i * i

    s = 0
    for r in range(n):
        for a, b in g(6):
            s += a * b
            if a == r % 9:
                break
    return s


print(gens(30000))
