# Empty dicts and lists put in themselves have a type.
d = {}
d[1] = {}
print(len(d))
e = {}
e['a'] = {}
e['a']['b'] = {}
e['a']['b']['c'] = 1
print(e)
l = []
l.append([])
print(l)
l.append(l[0]); print(len(l))
t = {}
t['x'] = []
t['x'].append({})
print(t)
