def h(d, x, value):
    if x:
        d[slice(0, 2)] = list(value)
def h2(d, i, value):
    if value:
        d[i] = list(value)
def h3(d, i, value):
    if value:
        for k in range(1):
            d[i] = list(value)
d = [1, 2, 3]; h(d, True, (7, 8)); print(d)
d = [1, 2, 3]; h2(d, slice(0, 2), (7, 8)); print(d)
d = [1, 2, 3]; h3(d, slice(0, 2), (7, 8)); print(d)
