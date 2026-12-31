class A:
    def __init__(self,v): self.v=v
    def __eq__(self,o): return isinstance(o,A) and self.v==o.v
    def __hash__(self): return hash(self.v)
print({'a':A(1)}=={'a':A(1)}, {'a':A(1)}=={'a':A(2)}, {A(1):1}=={A(1):1}, [A(1)]==[A(1)], (A(1),)==(A(1),), {A(1)}=={A(1)})
x={'a':[A(1)]}; y={'a':[A(1)]}; print(x==y, x!=y)
def d(a,b): return a==b
print(d({'a':A(1)},{'a':A(1)}), d({1:A(1)},{1:A(3)}))
