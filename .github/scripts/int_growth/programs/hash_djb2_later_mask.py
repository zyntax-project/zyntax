def h(s):
    r = 5381
    for c in s:
        r = ((r << 5) + r) + ord(c)
    return r & 0xFFFFFFFF
print(h('the quick brown fox jumps'))
