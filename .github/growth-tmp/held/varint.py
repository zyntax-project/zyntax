def encode(n):
    out = []
    while n > 127:
        out.append(n & 127 | 128)
        n >>= 7
    out.append(n)
    return out
def decode(bs):
    r = shift = 0
    for b in bs:
        r |= (b & 127) << shift
        shift += 7
    return r
print(decode(encode(300)), decode(encode(123456789)))
