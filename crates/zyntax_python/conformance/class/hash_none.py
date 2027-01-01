# A class that sets __hash__ to None, or defines only __eq__, has no hash.
class B: __hash__ = None
def t(f):
    try: print(f())
    except TypeError as e: print('TypeError', e)
t(lambda: {B()} and 'hashable')
t(lambda: {B(): 1} and 'hashable')
t(lambda: hash(B()))
class E:
    def __eq__(self, o): return True
t(lambda: {E()} and 'hashable')
class F(B):
    def __hash__(self): return 1
t(lambda: len({F(): 1}))
class G(B): pass
t(lambda: hash(G()))
b = B(); d = {}
try: d[b] = 1; print('stored')
except TypeError as e: print(e)
