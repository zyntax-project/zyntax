def power(b, e):
    r = 1
    for _ in range(e):
        r *= b
    return r
print(power(7, 50))
