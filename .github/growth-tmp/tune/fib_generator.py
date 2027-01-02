def fibs():
    a, b = 0, 1
    while True:
        yield a
        a, b = b, a + b
out = []
for f in fibs():
    out.append(f)
    if len(out) == 120:
        break
print(out[-1])
