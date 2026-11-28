# What a program reaches of a bundled library without naming a method
# directly: through the class, an unknown receiver, a literal getattr,
# a subclass, a star import and the mapping protocol.
import re
from collections import Counter, deque
from decimal import *
from itertools import chain


class Stack(deque):
    def push(self, x):
        super().append(x)
        return self


def drain(q):
    out = []
    while len(q) > 0:
        out.append(q.popleft())
    return out


q = deque([1, 2, 3])
deque.appendleft(q, 0)
print(getattr(q, "pop")(), hasattr(q, "rotate"))
print(drain(q))
print(drain(Stack().push(4).push(5)))

c = Counter("abracadabra")
print(sorted(dict(c).items()))
print(sorted({**c}.keys()))

quote = re.escape
print(quote("a.b*c"))
print(isinstance(re.compile("a"), re.Pattern))

print(Decimal("1.5") * 3, list(chain([1], [2])))
