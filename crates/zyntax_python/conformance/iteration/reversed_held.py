# A held `reversed` of a list reads the list as it goes.
ys = [1, 2, 1, 2, 10]
r = reversed(ys)
print(next(r))
ys[0] = 99
print(list(r))
def show(x):
    it = reversed(x)
    first = next(it)
    x.append(5)
    x[0] = 7
    return first, list(it)
print(show([1, 2, 3]), show([1.5, 2.5]), show(["a", "b"]))
it = reversed([1, 2, 3, 4])
xs = [9, 8, 7, 6]
it = reversed(xs)
next(it)
del xs[1:]
print(list(it))
print(list(reversed((1, 2))), list(reversed("abc")), list(reversed(range(3))))
for x in reversed(xs): print(x)
it = reversed({1: 2, 3: 4}); print(next(it))
try:
    reversed(5)
except TypeError as e:
    print("TypeError")
