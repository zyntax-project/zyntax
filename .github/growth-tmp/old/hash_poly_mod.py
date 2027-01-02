def h(s):
    r = 0
    for c in s:
        r = (r * 257 + ord(c)) % 1000000007
    return r
print(h('the quick brown fox jumps'))
