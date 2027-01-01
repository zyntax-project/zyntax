# A static or class method called through its class packs its arguments.
class Shape:
    def __init__(self, n, *tags):
        self.n = n
        self.tags = tags

    @classmethod
    def unit(cls, *tags):
        return cls(1, *tags)

    @classmethod
    def take(cls, *items, **kw):
        return items, kw

    @staticmethod
    def area(x, *ys, sep="-"):
        return x, ys, sep

    @classmethod
    def parse(cls, text, **opts):
        return [cls(int(part), *sorted(opts)) for part in text.split(",")]


xs = [4, 5]
print(Shape.take(1, 2, z=3), Shape.take(), Shape.take(*xs), Shape.take(1))
print(Shape.take(items=3), Shape.take(1, items=3), Shape.take(**{"q": 1}))
print(Shape.area(1), Shape.area(1, 2, 3, sep="+"))
print(Shape.unit("a", "b").tags, Shape.unit().tags)
print([(s.n, s.tags) for s in Shape.parse("1,2", z=1, b=2)])


def main():
    return Shape.take(1), Shape.area(1, *xs)


print(main())
