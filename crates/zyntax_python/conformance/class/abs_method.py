class V:
    def __init__(self,x,y): self.x,self.y=x,y
    def __abs__(self): return (self.x**2+self.y**2)**0.5
print(abs(V(3,4)))
for v in (V(6,8),-3,-2.5): print(abs(v))
class W: pass
try: abs(W())
except TypeError as e: print(e)
def f(o):
    try: return abs(o)
    except TypeError as e: return str(e)
print(f(W()), f('s'), f(-1), f(None))
