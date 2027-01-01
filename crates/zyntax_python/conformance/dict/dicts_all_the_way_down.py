# Every dict is keyed by ints and holds dicts, so no store settles the values.
d = {}
d[1] = {}
d[1][2] = {}
d[1][2][3] = {}
for k in range(5): d[k] = {}
d[4][7] = d[1]
d[4][7][9] = {}
print(d, len(d), d[1] is d[4][7], sorted(d), 7 in d[4])
for k, v in d.items(): print(k, len(v), v == {})
c = {k: {} for k in range(3)}
c[0][1] = c[1]
c[1][5] = {}
print(c, c.get(9, {}), c.pop(0))
