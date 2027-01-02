seen = 0
for i in range(20):
    seen |= 1 << i
print(seen)
