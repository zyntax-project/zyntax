def file_mask(f):
    m = 0
    for r in range(8):
        m |= 1 << (r * 8 + f)
    return m
print(file_mask(0), file_mask(7))
