M = 1000000007
def mul(a, b):
    return [[sum(a[i][k] * b[k][j] for k in range(2)) % M for j in range(2)] for i in range(2)]
def fib(n):
    r = [[1, 0], [0, 1]]
    m = [[1, 1], [1, 0]]
    while n:
        if n & 1:
            r = mul(r, m)
        m = mul(m, m)
        n >>= 1
    return r[0][1]
print(fib(10 ** 15))
