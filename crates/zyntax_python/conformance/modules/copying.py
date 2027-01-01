import copy
from copy import deepcopy
from collections import deque, defaultdict, Counter
from enum import Enum

a = [1, [2, 3], {"k": [4]}]
b = copy.deepcopy(a)
c = copy.copy(a)
a[1].append(9)
a[2]["k"].append(5)
print(a, b, c, a is c, a[1] is c[1], a[1] is b[1])


class Node:
    def __init__(self, name, next=None):
        self.name = name
        self.next = next
        self.tags = []
        self.pos = (1, [2])


x = Node("a", Node("b"))
x.next.next = x
y = copy.deepcopy(x)
z = copy.copy(x)
y.tags.append("t")
y.pos[1].append(3)
print(x.tags, y.tags, y.next.name, y.next.next is y, y is not x, z.next is x.next, z.tags is x.tags, x.pos, y.pos)
print(type(y).__name__, isinstance(y, Node))

ints = [1, 2, 3]
more = copy.copy(ints)
more.append(4)
print(ints, more, sum(more))
grid = [[0] * 2 for _ in range(2)]
other = deepcopy(grid)
other[0][0] = 7
print(grid, other)
d = {"a": [1], "b": [2]}
e = deepcopy(d)
e["a"].append(3)
print(d, e, copy.copy(d) == d, deepcopy({1, 2}) == {1, 2})
shared = [1]
pair = deepcopy([shared, shared])
pair[0].append(2)
print(pair, shared, pair[0] is pair[1])
t = (1, "a", 2.5)
print(copy.copy(t) == t, deepcopy(t), copy.copy(5), deepcopy("s"), copy.deepcopy(None))


class Color(Enum):
    RED = 1


print(deepcopy(Color.RED) is Color.RED, deepcopy([Color.RED])[0] is Color.RED, copy.copy(len) is len)


class Own:
    def __init__(self, n):
        self.n = n

    def __copy__(self):
        return Own(self.n + 1)

    def __deepcopy__(self, memo):
        return Own(self.n + 10)


print(copy.copy(Own(1)).n, copy.deepcopy([Own(1)])[0].n)
q = deque([1, 2])
r = copy.copy(q)
r.append(3)
print(q, r)
dd = defaultdict(list)
dd["a"].append(1)
ee = deepcopy(dd)
ee["a"].append(2)
ee["b"].append(3)
print(dict(dd), dict(ee), copy.copy(Counter("aab")).most_common(1))
loop = [1]
loop.append(loop)
made = deepcopy(loop)
print(made[1] is made, made[1] is loop)
