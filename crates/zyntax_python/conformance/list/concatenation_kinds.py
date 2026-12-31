# + joins a list only to a list; += takes the items of any iterable.
try: print([1]+(2,))
except TypeError as e: print(e)
def f(x,y):
    z=x
    x+=y
    return x, z is x
print(f([1],(2,)), f([1],[2]), f((1,),(2,)), f([1],{3:4}), f('a','b'), f([1.5],range(2)))
def g(a,b):
    try: return a+b
    except TypeError as e: return str(e)
print(g({1:2},{3:4}), g({1},{2}), g(None,1), g([1.5],[2]), g(['a'],[1]))
x=[1]; x+=(2,3); print(x); y=[1]; y+={5:6}; y+='ab'; print(y)
def gen():
    yield 1
    yield 'q'
a=[1]; b=a
a+='xy'; a+={'k':1}; a+={7}; a+=gen(); a+=(1,2.5); a+=range(2); a+=b'A'
print(a, a is b)
s=[]
for w in ('ab','c'): s+=w
print(s)
def h(x,y):
    x+=y; return x
print(h('a','b'), h(1,2), h([1],'zz'), h([1],{3}), h((1,),(2,)))
class C:
    def __init__(self): self.v=[]
    def add(self,o): self.v+=o
c=C(); c.add('hi'); c.add([1]); c.add({2:3}); print(c.v)
