powers = [1]
while len(powers) < 80:
    powers.append(powers[-1] * 2)
print(powers[-1])
