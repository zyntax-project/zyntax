# Products and sums of which a mask or a remainder reads the low bits.
def fnv(text):
    h = 0xCBF29CE484222325
    for c in text.encode():
        h ^= c
        h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def fnv_words(data: bytes):
    h = 14695981039346656037
    for c in data:
        h = ((h ^ c) * 1099511628211) % 2**64
    return h


def low(x: int, y: int):
    return (
        (x * y) & 0xFFFFFFFFFFFFFFFF,
        (x << 40) & 0xFFFFFFFFFFFFFFFF,
        (x * y + x) % 2**64,
        (x - y) & 0xFFFFFFFFFFFFFFFF,
        (x * y) & 0xFFFFFFFF,
        (x * y * y + 1) % 2**32,
    )


def wide(a, b):
    c = 2**100
    return ((a * b) & (2**128 - 1), (a * b) & (c - 1), (a * b + 3) | 1, ((a * b) ^ 5) & c, (a * b) % 2**100)


print(fnv("hello world"), fnv(""), fnv_words(b"hello world"))
for x in [3, 2**62 + 3, -(2**62) + 5, 2**63 - 1, -(2**63)]:
    print(low(x, 2**61 + 5), low(x, -(2**61) + 5), low(x, -1))
for a in [2**62 + 3, 2**65 + 3, -(2**65) + 3]:
    print(wide(a, 2**61 + 5), wide(a, -(2**70)))


def xorshift(n):
    s = 88172645463325252
    out = []
    for _ in range(n):
        s ^= (s << 13) & 0xFFFFFFFFFFFFFFFF
        s ^= s >> 7
        s ^= (s << 17) & 0xFFFFFFFFFFFFFFFF
        out.append(s)
    return out


print(xorshift(5))
