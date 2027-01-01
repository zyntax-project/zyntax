# dict(x) and update(x) of a dict or of pairs of any kind.
def g(x): return x
def h(x): return dict(x)
def t(f):
  try: print(f())
  except Exception as e: print(type(e).__name__, e)
t(lambda: h(g({1:2})))
t(lambda: h(g([(1,2)])))
t(lambda: h(g([[1,2]])))
t(lambda: h(g([["a",2]])))
t(lambda: h(g([(1,2,3)])))
t(lambda: h(5))
class D:
    def __init__(self, initial):
        self.data={}
        if initial is not None:
            self.data.update(initial)
e=D({1:2})
print(e.data)
e=D([(1,2)])
print(e.data)
class N:
    def __init__(self, initial=None):
        self.data={}
        if initial is not None:
            self.data.update(initial)
d=N({1:2})
e=N()
print(len(d.data), len(e.data))
from collections import defaultdict
d=defaultdict(int,{1:2})
e=defaultdict(list)
print(d, e)
