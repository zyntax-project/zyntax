def ways(coins, total):
    w = [1] + [0] * total
    for c in coins:
        for m in range(c, total + 1):
            w[m] += w[m - c]
    return w[total]
print(ways([1, 2, 5, 10, 20, 50, 100, 200], 200))
