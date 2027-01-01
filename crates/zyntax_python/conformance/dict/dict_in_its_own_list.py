# A dict held by the list it holds.
d = {}
d[1] = [d, {}]
print(len(d), len(d[1][0]), d[1][0] is d)
