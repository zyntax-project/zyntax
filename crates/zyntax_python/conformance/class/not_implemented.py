class A:
    def __eq__(self,o): return NotImplemented
class B:
    def __eq__(self,o): return True
print(A()==A(), A()==B(), B()==A(), A()==1, A()!=1, A()!=B())
a=A(); print(a==a, a!=a)

class Q:
    def __eq__(self,o): return NotImplemented
q=Q()
print(q.__eq__(1) is NotImplemented)
x=NotImplemented
print(x is NotImplemented)
def g(o):
    if o: return NotImplemented
    return False
print(g(1) is NotImplemented, g(0) is NotImplemented, g(0))
def f(): return NotImplemented
def h():
    y=f()
    print(y is None)
h()
