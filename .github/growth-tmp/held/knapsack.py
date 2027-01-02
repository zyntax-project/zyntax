def best(items, cap):
    t = [0] * (cap + 1)
    for w, v in items:
        for c in range(cap, w - 1, -1):
            t[c] = max(t[c], t[c - w] + v)
    return t[cap]
print(best([(12, 40), (7, 42), (11, 25), (8, 55)], 30))
