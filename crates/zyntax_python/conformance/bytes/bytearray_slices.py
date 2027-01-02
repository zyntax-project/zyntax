b = bytearray(b"hello world")
print(b[1:3], type(b[1:3]).__name__, b[0], b[-1], b[::2], b[::-1])
c = b[2:]
c[0] = 90
print(b, c, len(c))
b[0:5] = b"HE"
print(b)
b[1:2] = bytearray(b"xyz")
print(b)
del b[0:3]
print(b)
del b[0]
print(b, b[:] == b, b[0:2] + b"!")
def dyn(a): return a[1:]
print(dyn(b), dyn(b"abc"), dyn([1, 2]))
s = slice(1, 4)
print(b[s])
total = 0
for i in range(len(b)): total += b[i]
print(total)
sieve = bytearray([1]) * 50
for i in range(2, 50):
    if sieve[i]:
        for j in range(i * i, 50, i): sieve[j] = 0
print([i for i in range(2, 50) if sieve[i]])
