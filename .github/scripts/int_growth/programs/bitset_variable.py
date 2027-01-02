seen = 0
for i in range(100):
    if i % 3 == 0:
        seen |= 1 << i
print(seen)
