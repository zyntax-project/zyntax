def last(n, k):
    r = 0
    for i in range(2, n + 1):
        r = (r + k) % i
    return r
print(last(10000, 7))
