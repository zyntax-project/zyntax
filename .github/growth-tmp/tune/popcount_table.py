def pop(x):
    n = 0
    while x:
        x &= x - 1
        n += 1
    return n
print(sum(pop(i) for i in range(5000)))
