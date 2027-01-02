def mm(a, b, n):
    return [[sum(a[i][k] * b[k][j] for k in range(n)) for j in range(n)] for i in range(n)]
a = [[i + j for j in range(4)] for i in range(4)]
print(mm(a, a, 4))
