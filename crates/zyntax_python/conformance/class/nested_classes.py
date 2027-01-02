# Classes written inside classes.
from dataclasses import dataclass
from enum import Enum


class Stack:
    class Empty(Exception):
        pass

    class _Node:
        def __init__(self, v, below=None):
            self.v = v
            self.below = below

    class Kind(Enum):
        OPEN = 1
        SHUT = 2

    @dataclass
    class Mark:
        at: int
        name: str = "m"

    def __init__(self, kind=Kind.OPEN):
        self.head = None
        self.kind = kind

    def push(self, v):
        self.head = self._Node(v, self.head)

    def pop(self):
        if self.head is None:
            raise self.Empty("nothing left")
        v = self.head.v
        self.head = self.head.below
        return v

    def mark(self):
        return Stack.Mark(3)


s = Stack()
s.push(1)
s.push("two")
print(s.pop(), s.pop(), s.kind, Stack(Stack.Kind.SHUT).kind == Stack.Kind.SHUT, repr(s.kind))
try:
    s.pop()
except Stack.Empty as e:
    print(type(e).__name__, e)
print(s.mark(), Stack.Mark(1, "x") == Stack.Mark(1, "x"))


class A:
    class B:
        class C:
            n = 7

        def c(self):
            return self.C.n


class D(A):
    def n(self):
        return self.B.C.n, A.B().c()


print(D().n(), D.B.C.n, type(A.B()), type(A.B()).__name__)
