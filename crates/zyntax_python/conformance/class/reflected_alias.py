class A:
    def __fancy__(self): return 3
print(A().__fancy__())
class B:
    def __add__(self,o): return 1
    __radd__=__add__
print(B()+1, 1+B())
