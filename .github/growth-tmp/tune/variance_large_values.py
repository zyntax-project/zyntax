xs = [2000000000 + i * 1000003 for i in range(300)]
n = len(xs)
s = sum(xs)
sq = 0
for x in xs:
    sq += x * x
print(sq * n - s * s)
