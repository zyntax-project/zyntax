from dataclasses import dataclass, field, FrozenInstanceError, replace
@dataclass(frozen=True)
class P:
    x:int
    y:int=2
    z:list=field(default_factory=list)
    def __post_init__(self): self.z.append(1)
p=P(1); print(p, p.x)
try: p.x=3
except FrozenInstanceError as e: print(type(e).__name__, e)
try: p.q=3
except AttributeError as e: print(type(e).__name__, e)
print(p)
def f(o): o.y=4
try: f(p)
except AttributeError as e: print(e)
@dataclass(frozen=True)
class K:
    a:int
    b:str
print(hash(K(1,'a'))==hash(K(1,'a')), {K(1,'a'):3}[K(1,'a')], len({K(1,'a'),K(1,'a')}))
@dataclass(frozen=True)
class T:
    a:int
    def __post_init__(self): object.__setattr__(self,'a',self.a*2)
print(T(4))
