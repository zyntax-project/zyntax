def pair(a, b):
    return (a + b) * (a + b + 1) // 2 + b
best = 0
for i in range(200):
    for j in range(200):
        best = max(best, pair(i, j))
print(best)
