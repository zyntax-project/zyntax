# A class method called through a subclass is given the subclass.
class Shape:
    def __init__(self, n):
        self.n = n

    @classmethod
    def unit(cls):
        return cls(1)

    @classmethod
    def pair(cls):
        return [cls.unit(), cls.doubled(4)]

    @classmethod
    def doubled(cls, n):
        return cls(cls.twice(n))

    @staticmethod
    def twice(n):
        return n * 2

    @classmethod
    def plain(cls, n):
        return n + 1

    def kind(self):
        return "shape", self.n


class Square(Shape):
    def kind(self):
        return "square", self.n


class Big(Square):
    @classmethod
    def unit(cls):
        return cls(100)

    def kind(self):
        return "big", self.n


for made in Shape.pair() + Square.pair() + Big.pair():
    print(type(made).__name__, made.kind())
print(Square.twice(4), Big.plain(3))
make = Square.doubled
print(make(1).kind())


def local(Square):
    return Square + 1


print(local(1))
