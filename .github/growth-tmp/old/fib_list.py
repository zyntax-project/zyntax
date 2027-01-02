fs = [0, 1]
for i in range(2, 200):
    fs.append(fs[i - 1] + fs[i - 2])
print(fs[-1])
