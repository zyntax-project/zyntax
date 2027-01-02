out = []
for n in range(10, 10000):
    k = len(str(n))
    s = 0
    m = n
    while m:
        s += (m % 10) ** k
        m //= 10
    if s == n:
        out.append(n)
print(out)
