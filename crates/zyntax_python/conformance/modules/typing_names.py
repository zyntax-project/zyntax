import typing
from typing import (
    TYPE_CHECKING, Any, Callable, Dict, Final, Generic, List, Literal, NewType, Optional,
    Protocol, TypedDict, TypeVar, Union, cast, final, overload, runtime_checkable,
)

if TYPE_CHECKING:
    import missing_module

T = TypeVar("T")
K = TypeVar("K", bound=int)
Vector = List[float]
Number = Union[int, float]
Table = Dict[str, "Vector"]
Op = Callable[[int], int]
UserId = NewType("UserId", int)
LIMIT: Final = 3
type Names = list[str]


class Stack(Generic[T]):
    def __init__(self) -> None:
        self.items: List[T] = []

    def push(self, item: T) -> None:
        self.items.append(item)

    def pop(self) -> T:
        return self.items.pop()


class Counted(Stack[int]):
    def total(self) -> int:
        return sum(self.items)


@runtime_checkable
class Speaks(Protocol):
    def speak(self) -> str: ...


@final
class Dog:
    def speak(self) -> str:
        return "woof"


class Movie(TypedDict, total=False):
    name: str
    year: int


class Box[V]:
    def __init__(self, value: V) -> None:
        self.value = value

    def get(self) -> V:
        return self.value


@overload
def double(x: int) -> int: ...
@overload
def double(x: str) -> str: ...
def double(x):
    return x * 2


def scale(v: Vector, by: Number) -> Vector:
    return [x * by for x in v]


def apply(f: Op, x: int) -> int:
    return f(x)


def hear(s: Speaks) -> str:
    return s.speak()


def user(u: UserId) -> int:
    return u + 1


def first[E](xs: list[E]) -> E:
    return xs[0]


def mode(m: Literal["r", "w"] = "r") -> Optional[str]:
    return m if m == "r" else None


def names(of: Names) -> Names:
    return sorted(of)


s: Stack[int] = Stack()
s.push(1)
s.push(2)
print(s.pop(), s.items)
c = Counted()
c.push(4)
c.push(5)
print(c.total(), isinstance(c, Stack))
print(scale([1.0, 2.0], 2), apply(lambda x: x + 1, 2), hear(Dog()), user(UserId(6)), LIMIT)
m: Movie = {"name": "x", "year": 1}
print(m["name"], Movie(name="y")["name"], m.get("year"))
print(Box(3).get(), Box("a").get(), first(["z"]), first([1]), double(2), double("a"))
print(mode(), mode("w"), cast(int, 3) + 1, typing.cast(str, "q"), names(["b", "a"]))
print([isinstance(v, Number) for v in (1, 2.5, "x")], isinstance(Dog(), Speaks), isinstance(3, Speaks), isinstance(3, int | str), isinstance(None, int | str))


def noisy(x):
    print("ran")
    return x


print(isinstance(noisy(1), int), isinstance(noisy("a"), (int, float)))
