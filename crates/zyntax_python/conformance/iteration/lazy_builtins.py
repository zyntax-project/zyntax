def loud(x):
    print("f", x)
    return x * 2
m = map(loud, [1, 2, 3])
print("made")
print(next(m))
print(list(m))
print(list(m))
f = filter(None, [0, 1, "", "a"])
print(next(f), list(f))
z = zip([1, 2, 3], "ab")
print(next(z)); print(next(z))
print(next(z, "end"))
e = enumerate(["x", "y"], 5)
print(next(e), list(e))
for i, (a, b) in enumerate(zip([1, 2], "cd")):
    print(i, a, b)
for a, b, c, d in zip([1, 2], "cd", (3.5, 4.5), {7: 1, 8: 2}):
    print(a, b, c, d)
for v in map(loud, [1, 2, 3]):
    print("body", v)
    if v == 4: break
