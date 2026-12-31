xs=[1,2]
print({x: (lambda: x)() for x in xs}, [(lambda y: x+y)(1) for x in xs])
fs=[lambda: i for i in range(3)]
print([f() for f in fs])
fs=[(lambda i=i: i) for i in range(3)]
print([f() for f in fs])
rows=[[3,1,2],[9,8]]
print([sorted(r, key=lambda v: -v) for r in rows])
print([sorted(r, key=lambda v: (v-r[0])**2) for r in rows])
print([list(map(lambda v: v*len(r), r)) for r in rows])
def t(n):
    return [sum(x*k for x in range(n)) for k in range(3)], [list(x*k for x in range(n)) for k in range(2)]
print(t(4))
def u(words):
    return {w: max(words, key=lambda z: (z!=w, len(z))) for w in words}
print(u(['a','bbb','cc']))
print([[ (lambda: a*b)() for a in range(3)] for b in range(3)])
print([f for f in filter(lambda q: q>1,[1,2,3])])
gs=(lambda: j for j in range(3))
print([g() for g in gs])
