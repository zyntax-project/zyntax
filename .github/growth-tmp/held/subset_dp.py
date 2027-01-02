def tsp(d):
    n = len(d)
    big = 10 ** 9
    best = [[big] * n for _ in range(1 << n)]
    best[1][0] = 0
    for s in range(1 << n):
        for i in range(n):
            if best[s][i] < big:
                for j in range(n):
                    if not s & (1 << j):
                        t = s | (1 << j)
                        best[t][j] = min(best[t][j], best[s][i] + d[i][j])
    return min(best[(1 << n) - 1][i] + d[i][0] for i in range(1, n))
print(tsp([[0, 3, 4, 2], [3, 0, 5, 6], [4, 5, 0, 7], [2, 6, 7, 0]]))
