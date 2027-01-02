def outer():
    p = 1
    def step(x):
        nonlocal p
        p *= x
        return p
    for i in range(1, 31):
        step(i)
    return p
print(outer())
