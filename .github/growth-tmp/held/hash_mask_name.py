MASK = 0xFFFFFFFF
def h(s):
    r = 17
    for c in s:
        r = r * 1000003
        r = r ^ ord(c)
        r = r & MASK
    return r
print(h('the quick brown fox jumps'))
