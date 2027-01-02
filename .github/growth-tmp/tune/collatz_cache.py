cache = {1: 1}
def length(n):
    if n in cache:
        return cache[n]
    m = n // 2 if n % 2 == 0 else 3 * n + 1
    r = 1 + length(m)
    cache[n] = r
    return r
best = 0
for i in range(1, 10000):
    best = max(best, length(i))
print(best)
