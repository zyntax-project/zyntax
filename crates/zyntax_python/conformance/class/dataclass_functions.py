import dataclasses
from dataclasses import dataclass, field, asdict, astuple, replace, fields, is_dataclass


@dataclass
class Point:
    x: int
    y: int = 0


@dataclass
class Shape:
    name: str
    points: list = field(default_factory=list)
    home: Point = None
    area: float = field(default=0.0, init=False)


p = Point(1, 2)
print(asdict(p), astuple(p), replace(p, y=9), p, replace(p).x + 1)
s = Shape("s", [Point(3, 4), {"k": Point(5)}, (1, 2)], p)
d = asdict(s)
print(d)
d["points"].append(1)
print(len(s.points), astuple(s))
print([f.name for f in fields(s)], [f.name for f in fields(Point)], is_dataclass(p), is_dataclass(3))
print(dataclasses.asdict(p)["x"], dataclasses.replace(s, name="t").name)


@dataclass(frozen=True)
class Fixed:
    a: int
    b: str = "b"


f = replace(Fixed(1), a=2)
print(f, f == Fixed(2), asdict(f), hash(f) == hash(Fixed(2)))
for bad in (lambda: replace(p, z=1), lambda: asdict(3), lambda: replace(s, area=1.0)):
    try:
        bad()
    except TypeError as e:
        print("TypeError", e)
    except ValueError as e:
        print("ValueError", e)
print({n: v for n, v in asdict(p).items()}, asdict(p, dict_factory=list))
