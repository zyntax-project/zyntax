a, b, c = 0, 1, 1
for _ in range(120):
    a, b, c = b, c, a + b + c
print(a)
