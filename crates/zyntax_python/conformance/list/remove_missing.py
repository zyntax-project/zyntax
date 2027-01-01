xs=[1,2]
def f(l,v):
    try: l.remove(v)
    except ValueError as e: print(e)
f(xs,9); f(['a'],'b'); f([1,'a'],'b')
try: xs.remove(9)
except ValueError as e: print(e)
