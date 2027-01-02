xs = [float(i) for i in range(1000)]
s = 0.0
for x in xs:
    s = s * 0.9 + x
print(s)
