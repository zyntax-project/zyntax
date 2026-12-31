class N:
    def __eq__(self,o): return False
    __hash__=None
a=N(); print(a in [a], [a]==[a], (a,)==(a,), [a].index(a), [a].count(a), a==a, {'k':a}=={'k':a})
try: hash(a)
except TypeError as e: print(e)
