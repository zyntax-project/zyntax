from dataclasses import dataclass
@dataclass
class A: x:int
try: hash(A(1))
except TypeError as e: print(e)
try: {A(1):2}
except TypeError as e: print(e)
@dataclass(unsafe_hash=True)
class B: x:int
print({B(1):2}[B(1)], len({B(1),B(1)}))
@dataclass(eq=False)
class C: x:int
print(C(1)==C(1), len({C(1),C(1)}))
@dataclass(order=True)
class D: x:int; y:int
print(D(1,2)<D(1,3), sorted([D(2,1),D(1,9)]), max(D(1,1),D(0,5)))
@dataclass
class E(A): y:int=0
print(E(1)==A(1), E(1,2)==E(1,2), A(1)==1, A(1)!=A(2))
