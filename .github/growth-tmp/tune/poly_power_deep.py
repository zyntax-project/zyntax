def mul(a, b):
    out = [0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            out[i + j] += x * y
    return out
p = [1]
for _ in range(70):
    p = mul(p, [1, 1])
print(max(p))
