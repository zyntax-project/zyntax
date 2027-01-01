# `|=` on a name that holds values of several kinds.
def grow(a, b):
    a |= b
    return a


print(grow({1}, {2}), grow({"a": 1}, {"b": 2}), grow(5, 2), grow(True, False))
try:
    grow([1], [2])
except TypeError as e:
    print("TypeError")
