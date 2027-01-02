xs = [i * i % 50 for i in range(200)]
w = 10
s = sum(xs[:w])
out = [s // w]
for i in range(w, len(xs)):
    s += xs[i] - xs[i - w]
    out.append(s // w)
print(max(out), min(out))
