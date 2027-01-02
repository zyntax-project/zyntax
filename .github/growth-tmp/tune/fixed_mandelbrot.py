S = 1 << 20
def steps(cr, ci):
    zr = zi = 0
    for n in range(50):
        rr = zr * zr >> 20
        ii = zi * zi >> 20
        if rr + ii > 4 * S:
            return n
        zi = (2 * zr * zi >> 20) + ci
        zr = rr - ii + cr
    return 50
print(sum(steps(x * S // 20 - 2 * S, y * S // 10 - S) for x in range(60) for y in range(20)))
