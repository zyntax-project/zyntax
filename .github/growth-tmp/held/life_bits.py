W = 32
def step(rows):
    n = len(rows)
    out = []
    for i in range(n):
        r = 0
        for j in range(W):
            c = 0
            for di in (-1, 0, 1):
                for dj in (-1, 0, 1):
                    if di or dj:
                        c += rows[(i + di) % n] >> ((j + dj) % W) & 1
            if c == 3 or (c == 2 and rows[i] >> j & 1):
                r |= 1 << j
        out.append(r)
    return out
rows = [0] * 32
rows[1], rows[2], rows[3] = 2, 4, 7
for _ in range(20):
    rows = step(rows)
print(rows)
