def find(t, p):
    B, M = 256, 1000000007
    n = len(p)
    hp = ht = 0
    top = 1
    for _ in range(n - 1):
        top = top * B % M
    for i in range(n):
        hp = (hp * B + ord(p[i])) % M
        ht = (ht * B + ord(t[i])) % M
    for i in range(len(t) - n + 1):
        if hp == ht and t[i:i + n] == p:
            return i
        if i < len(t) - n:
            ht = ((ht - ord(t[i]) * top) * B + ord(t[i + n])) % M
    return -1
print(find('the quick brown fox', 'brown'))
