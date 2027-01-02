def value(coeffs, x):
    r = 0
    for c in coeffs:
        r = r * x + c
    return r
print([value([1, -3, 2, 7], x) for x in range(10)])
