class N: pass
class E:
    def __enter__(self): return self
class X:
    def __exit__(self, *a): return None
for f in (1, 2, 3):
    try:
        if f == 1:
            with N(): pass
        elif f == 2:
            with E(): pass
        else:
            with X(): pass
    except TypeError as e: print(e)
