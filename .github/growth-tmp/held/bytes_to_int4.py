def word(bs):
    n = 0
    for b in bs:
        n = (n << 8) | b
    return n
print(word(bytes([1, 2, 3, 4])), word([192, 168, 0, 1]))
