# vars(x) and x.__dict__ of an instance, and attributes stored by name.
import json


class Point:
    kind = "point"

    def __init__(self, x, y=None):
        self.x = x
        if y is not None:
            self.y = y

    def __repr__(self):
        return "Point(" + ", ".join(f"{k}={v!r}" for k, v in self.__dict__.items()) + ")"

    def __eq__(self, other):
        return self.__dict__ == other.__dict__


p = Point(1, [2, 3])
print(p, Point(4), vars(p), p.__dict__["x"])
print(Point(1) == Point(1), Point(1) == Point(1, 2), "y" in vars(Point(1)), sorted(vars(p)))
p.kind = "other"
print(vars(p), Point.kind, len(vars(p)))
print(json.dumps(vars(Point(1, 2)), sort_keys=True), {**vars(Point(7)), "z": 1})
print(Point(**vars(Point(5, 6))))


class Options:
    def __init__(self, **given):
        for k, v in given.items():
            setattr(self, k, v)


o = Options(depth=3, name="n")
print(o.depth, o.name, hasattr(o, "size"), vars(o))
try:
    print(o.size)
except AttributeError as e:
    print(e)


class Loaded:
    def __init__(self, held, **more):
        self.__dict__.update(held)
        self.__dict__["first"] = 0
        self.__dict__.update(more)


d = Loaded({"a": 1, "b": [2]}, c=2.5)
print(d.a, d.b, d.c, d.first, getattr(d, "missing", "no"))
