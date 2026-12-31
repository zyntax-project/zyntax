class V:
    def __init__(self,x): self.x=x
    def __format__(self,s): return f'<{self.x}|{s}>'
    def __str__(self): return 'V'
v=V(1)
print(f'{v} {v:>5} {v:abc}', format(v), format(v,'zz'), '{} {:q}'.format(v,v), '{0:x}'.format(v))
print(f'{v!s:>4}|{v!r:.0}|')
for o in (v,1,'s'): print(f'{o:>3}', format(o,'>4'))
class P: pass
class Q:
    def __str__(self): return 'Q'
print(f'{Q()}')
try: print(f'{Q():>5}')
except TypeError as e: print(e)
