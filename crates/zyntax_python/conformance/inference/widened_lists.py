xs = [1, 2, 3]
xs[1:2] = ["a", "b"]
xs += [None]
xs.extend((1.5, 2))
xs.insert(0, "first")
print(xs)
s = {1, 2}
s.add("x")
print(len(s), "x" in s, 1 in s)
ys = []
ys.append(1)
ys.append(2.5)
print(ys)
zs = [1, 2.5, True]
print(zs)
def total(a=[0]):
    a.append("x")
    return a
print(total(), total())
ws = sorted([3, 1]); ws.append("z"); print(ws)
vs = [x for x in range(3)]; vs[0] = "v"; print(vs)
us = [1, 2, 3][1:]; us.append(None); print(us)
ts = "a b".split(); ts.append(3); print(ts)
qs = [1] + [2]; qs.append("t"); print(qs)
d = {"k": [1]}; d["k"].append("v"); print(d)
