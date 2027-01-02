def h(s):
    r = 0xcbf29ce484222325
    for c in s:
        r ^= ord(c)
        r = (r * 0x100000001b3) & 0xffffffffffffffff
    return r
print(h('the quick brown fox jumps'))
