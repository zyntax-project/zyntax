# Wide ints kept in a list and as dict keys.
def kept(n):
    rows = [2**80 + i for i in range(n)]
    for i in range(n):
        rows[i] = rows[i] * rows[n - 1 - i] % (2**89 - 1)
    table = {}
    for r in rows:
        table[r] = table.get(r, 0) + 1
    return sum(rows), len(table), max(rows), min(rows)


print(kept(5000))
