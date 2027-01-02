def rabbits(n, m):
    ages = [0] * m
    ages[0] = 1
    for _ in range(n - 1):
        born = 0
        for i in range(1, m):
            born += ages[i]
        ages = [born] + ages[:-1]
    return sum(ages)
print(rabbits(120, 18))
