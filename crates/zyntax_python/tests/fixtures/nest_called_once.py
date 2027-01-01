def relax(grid, omega, n, cycles):
    for _ in range(cycles):
        for i in range(1, n - 1):
            up = grid[i - 1]
            row = grid[i]
            down = grid[i + 1]
            for j in range(1, n - 1):
                row[j] = omega * 0.25 * (up[j] + down[j] + row[j - 1] + row[j + 1]) + (1.0 - omega) * row[j]


n = 100
grid = [[float((i * j) % 7) for i in range(n)] for j in range(n)]
relax(grid, 1.25, n, 20000)
print(grid[5][5])
