def word(bs):
    n = 0
    for b in bs:
        n = (n << 8) | b
    return n
print(word(bytes(range(16))))
