xs=[]
print(max(xs, default=0))
xs=[3,4]
print(max(xs, default=0), min(xs, default=None))
print(max((x for x in [1,2] if x > 5), default=-1))
xs=["a","bbb"]
print(max(xs, key=len, default=""))
print(min([], default=0), max([], default=None))
d={}
print(max(d.values(), default=0), min(d, default="x"))
def f(k=None): return sorted([3,1,2], key=k)
print(f(), f(lambda x:-x))
def f(k=None): return max([3,1,2], key=k)
print(f(), f(lambda x:-x))
try: max([])
except ValueError as e: print(e)
try: max([], key=len)
except ValueError as e: print(e)
