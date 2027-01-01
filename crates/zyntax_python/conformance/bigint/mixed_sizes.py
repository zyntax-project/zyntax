# zypy: bigint
# Every kernel over operands of 30 to 2700 bits, with runs of all-zero
# and all-one words, folded into one checksum.
def rnd(state, bits):
    v = 0
    while bits > 0:
        state[0] = (state[0] * 6364136223846793005 + 1442695040888963407) % (1 << 64)
        w = state[0] >> 34
        k = (state[0] >> 8) % 7
        if k == 0:
            w = 0
        elif k == 1:
            w = (1 << 30) - 1
        v = (v << 30) | w
        bits -= 30
    return v


def main():
    s = [12345]
    h = 0
    m = (1 << 89) - 1
    for i in range(1500):
        a = rnd(s, 30 * (1 + i % 90))
        b = rnd(s, 30 * (1 + (i * 7) % 61))
        if i % 3 == 0:
            a = -a
        if i % 5 == 0:
            b = -b
        k = i % 61
        if b == 0:
            b = 1
        q = a // b
        r = a % b
        if q * b + r != a:
            print("bad", i)
        for x in (a + b, a - b, a * b, a << k, a >> k, q, r, a * a, a * 97 - b * 3):
            h = (h * 31 + x) % m
    print(h)
    f = 1
    for i in range(1, 400):
        f *= i
    print(f, f // 3 ** 500, (-f) % 7 ** 300)


main()
