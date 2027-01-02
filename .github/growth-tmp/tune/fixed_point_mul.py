ONE = 1 << 16
def fmul(a, b):
    return (a * b) >> 16
x = ONE
for _ in range(50):
    x = fmul(x, 65000) + 300
print(x)
