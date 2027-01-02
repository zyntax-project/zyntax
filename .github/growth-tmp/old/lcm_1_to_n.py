def gcd(a, b):
    while b:
        a, b = b, a % b
    return a
r = 1
for i in range(1, 60):
    r = r * i // gcd(r, i)
print(r)
