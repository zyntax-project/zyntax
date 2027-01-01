class C:
    def __init__(self): self._x=1
    @property
    def x(self): return self._x
    @property
    def y(self): return self._x*2
    @y.setter
    def y(self,v): self._x=v
c=C()
try: c.x=3
except AttributeError as e: print(e)
print(c.x)
c.y=10; print(c.x,c.y)
def f(o): o.x=3
try: f(c)
except AttributeError as e: print(e)
try: c.x+=1
except AttributeError as e: print(e)
try: setattr(c,'x',3)
except AttributeError as e: print(e)
class D(C): pass
d=D()
try: d.x=1
except AttributeError as e: print(e)
class I:
    def __init__(self): self.v=3
    @property
    def v(self): return 1
try: I()
except AttributeError as e: print(e)


class Args:
    @property
    def x(self):
        return 1


try:
    Args().x = 3
except AttributeError as e:
    print(e, e.args)
