def product(xs):
    r = 1
    for x in xs:
        r *= x
    return r
print(product([2, 3, 5, 7]), product([1 << 20] * 4))
