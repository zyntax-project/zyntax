def gen():
    p = 1
    for i in range(1, 31):
        p *= i
        yield p
print(list(gen())[-1])
