def stirling(n, k):
    t = [[0] * (k + 1) for _ in range(n + 1)]
    t[0][0] = 1
    for i in range(1, n + 1):
        for j in range(1, k + 1):
            t[i][j] = j * t[i - 1][j] + t[i - 1][j - 1]
    return t[n][k]
print(stirling(40, 10))
