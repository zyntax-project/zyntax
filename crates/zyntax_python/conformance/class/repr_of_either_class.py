# `repr` of a name that holds instances of more than one class.
class B: 
    def __repr__(self): return "repr"
    def __str__(self): return "str"
class D: pass
e = D()
e = B()
print(repr(e))
print([e], str(e))
try: raise ValueError(3)
except ValueError as e: print(repr(e), str(e), [e])
