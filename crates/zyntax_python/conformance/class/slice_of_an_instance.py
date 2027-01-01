# Slicing an instance that has no items is a TypeError, not a walk over it.
class T:
    def __iter__(self):
        return iter([1, 2, 3])


def cut(x):
    return x[1:2]


for x in ([1, 2, 3], "abc", (4, 5, 6), b"abc", T(), 5):
    try:
        print(cut(x))
    except TypeError:
        print("TypeError")
