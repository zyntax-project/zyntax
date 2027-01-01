# reversed() of a class that is a sequence by its methods asks its length,
# so it ends where `__getitem__` never raises.
class Squares:
    def __len__(self):
        return 4

    def __getitem__(self, i):
        return i * i


class Held:
    def __init__(self, xs):
        self.xs = xs

    def __len__(self):
        return len(self.xs)

    def __getitem__(self, i):
        return self.xs[i]

    def back(self):
        return [x for x in reversed(self.xs)]


class Named(Held):
    pass


r = reversed(Squares())
print(next(r), list(r), list(r))
print(Held([1, 2, 3]).back(), list(reversed(Held([1, 2]))), list(reversed(Named("ab"))))
for x in reversed(Held([5, 6])):
    print(x)
for i in reversed(range(2)):
    print(i)
print(list(reversed("ab")), list(reversed({1: 2, 3: 4})))
