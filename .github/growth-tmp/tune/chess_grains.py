total = 0
grains = 1
for square in range(64):
    total += grains
    grains *= 2
print(total)
