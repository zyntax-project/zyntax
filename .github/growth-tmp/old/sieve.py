n = 10000
ps = [True] * n
i = 2
while i * i < n:
    if ps[i]:
        for j in range(i * i, n, i):
            ps[j] = False
    i += 1
print(sum(ps))
