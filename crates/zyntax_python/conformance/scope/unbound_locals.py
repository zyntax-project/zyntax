def f(c):
    if c: x=1
    return x
print(f(True))
try: f(False)
except UnboundLocalError as e: print(type(e).__name__, e)
def g():
    try:
        print(y)
    except NameError as e:
        print(e)
    y=2
    return y
print(g())
def h(n):
    for i in range(n): pass
    return i
print(h(3))
try: print(h(0))
except UnboundLocalError as e: print(e)
def w(n):
    while n>0:
        last=n; n-=1
    return last
print(w(2))
try: w(0)
except NameError as e: print(e)
def s(c):
    if c: name='bob'
    return name
try: s(0)
except UnboundLocalError as e: print(e)
def dl():
    a=[1]
    del a
    return a
try: dl()
except UnboundLocalError as e: print(e)
total=0
def bump():
    total+=1
try: bump()
except UnboundLocalError as e: print(e)
def tr():
    try:
        v=int('x')
    except ValueError:
        pass
    return v
try: tr()
except UnboundLocalError as e: print(e)
