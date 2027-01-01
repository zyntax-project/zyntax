class P:
    def __init__(self, v): self.v = v
ps = [P(1), P(2)]
ps.append(None)
print(len(ps), ps[2], ps[0].v)
ps.append("s")
print(ps[3])
def app(l, v):
    l.append(v)
a = [1]; app(a, 2); app(a, "x"); print(a)
b = ["q"]; app(b, 2); print(b)
acc = [0] * 4
for i in range(4):
    acc[i] += i * 0.5
print(acc)
best = [0, 0]
best[0] = max(best[0], 1.5)
print(best)
