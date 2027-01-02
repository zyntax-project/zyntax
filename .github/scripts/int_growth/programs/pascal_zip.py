row = [1]
for _ in range(80):
    row = [a + b for a, b in zip([0] + row, row + [0])]
print(max(row))
