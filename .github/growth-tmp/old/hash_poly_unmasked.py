def h(s):
    r = 0
    for c in s:
        r = r * 31 + ord(c)
    return r
print(h('the quick brown fox jumps'))
