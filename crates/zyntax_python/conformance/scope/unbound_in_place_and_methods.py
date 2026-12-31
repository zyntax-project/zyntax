def f():
    print(q)
    q = 1
def g():
    total = total + 1
    return total
def h():
    del a
    a=1
def i():
    n += 1
def j():
    s += 'x'
    return s
def k():
    xs.append(1)
    xs=[]
for fn in (f,g,h,i,j,k):
    try: fn()
    except UnboundLocalError as e: print(e)
class C:
    def m(self, c):
        if c: r=self
        return r is self
print(C().m(1))
try: C().m(0)
except UnboundLocalError as e: print(e)
x=1
del x
try: x
except NameError as e: print(e)
x=2
print(x)
def clos():
    fs=[]
    if len(fs)>0: v=3
    fs.append(lambda: v)
    try: fs[0]()
    except NameError as e: print(e)
    v=9
    return fs[0]()
print(clos())
while True:
    try:
        num=int('5')
    except ValueError:
        continue
    break
print(num)
