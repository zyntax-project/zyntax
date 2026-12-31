class B:
    subs=[]
    def __init_subclass__(cls,**kw):
        super().__init_subclass__(**kw)
        B.subs.append(cls.__name__)
class C(B): pass
class D(C): pass
print(B.subs)
class R:
    reg={}
    def __init_subclass__(cls,name=None,**kw):
        super().__init_subclass__(**kw)
        R.reg[name]=cls
class X(R,name='x'):
    def go(self): return 'X.go'
class Y(R,name='y'):
    def go(self): return 'Y.go'
print(sorted(R.reg)); print(R.reg['x']().go(), R.reg['y']().go())
