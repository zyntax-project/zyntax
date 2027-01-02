def value(coeffs, x):
    r = 0
    for c in coeffs:
        r = r * x + c
    return r
print(value(list(range(30)), 11))
