def paths(r, c):
    g = [[1] * c for _ in range(r)]
    for i in range(1, r):
        for j in range(1, c):
            g[i][j] = g[i - 1][j] + g[i][j - 1]
    return g[-1][-1]
print(paths(40, 40))
