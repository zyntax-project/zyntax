size = 1
steps = 0
for i in range(200):
    size = size * 3
    if size > 100000:
        size = size % 977 + 1
    steps += size
print(steps)
