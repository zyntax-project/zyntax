p, q = 1, 1
for _ in range(80):
    p, q = p + 2 * q, p + q
print(p, q)
