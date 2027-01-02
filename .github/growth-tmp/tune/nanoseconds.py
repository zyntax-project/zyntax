days = [365 * y for y in range(1, 40)]
ns = 0
for d in days:
    ns += d * 24 * 3600 * 1000000000
print(ns)
