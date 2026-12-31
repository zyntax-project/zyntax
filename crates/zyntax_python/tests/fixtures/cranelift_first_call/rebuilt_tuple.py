# A loop that rebuilds a tuple from its own last fields.
def run(n):
    t = (1, 2)
    s = 0
    i = 0
    while i < n:
        t = (t[1], (t[0] + t[1]) % 1000)
        s += t[0]
        i += 1
    return s


print(run(4000))
