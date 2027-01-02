xs = [(i * 37) % 101 for i in range(1000)]
acc = [0]
for x in xs:
    acc.append(acc[-1] + x)
print(acc[500] - acc[100], acc[-1])
