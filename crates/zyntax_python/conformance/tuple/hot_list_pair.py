# A function returning a tuple of fresh lists hands over the lists: the
# caller reads them and nothing frees the tuple itself.


def pair(i):
    return [i], [i + 1]


def split(items):
    small, large = [], []
    for item in items:
        (small if item < 3 else large).append(item)
    return small, large


class Splitter:
    def halves(self, items):
        middle = len(items) // 2
        left = items[:middle]
        right = items[middle:]
        return left, right


def run():
    total = 0
    splitter = Splitter()
    for i in range(20000):
        a, b = pair(i)
        total += len(a) + b[0] - a[0]
        small, large = split([i % 5, 1, 4])
        total += len(small) * 2 + len(large)
        left, right = splitter.halves([i, 1, 2])
        total += len(right) - len(left)
    print(total)


run()
