class Plain:
    pass


def show(x):
    print(type(x), isinstance(x, Plain))


for v in [Plain(), 1, "a", {"a": 1}.keys()]:
    show(v)
xs = [1, 2]
ys = xs
print(id(xs) == id(ys), id(xs) == id([1, 2]), id(3) == id(3))
