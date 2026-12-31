import sys
def init():
    global cfg
    cfg={'a':1}
def use(): return cfg['a']
try: use()
except NameError as e: print(e)
init()
print(use())
def fin():
    try:
        r=1
        raise ValueError('x')
    except ValueError:
        pass
    finally:
        s=2
    return r, s
print(fin())
def fin2(k):
    try:
        if k: raise ValueError('x')
        r=1
    finally:
        s=2
    return r, s
print(fin2(0))
def w():
    with open(__file__) as f: line=f.readline()
    return line.strip()
print(w())
def w1(k):
    while True:
        if k: x=1; break
        k=1
    return x
print(w1(0))
def comp(c):
    if c: xs=[1,2]
    return [x for x in xs]
print(comp(1))
try: comp(0)
except UnboundLocalError as e: print(e)
def cond(c):
    if c: a=5
    return a if c else -1
print(cond(1), cond(0))
def short(c):
    if c: a=5
    return c and a>1
print(short(True), short(False))
def aug(c):
    if c: a=5
    a+=1
    return a
print(aug(1))
try: aug(0)
except UnboundLocalError as e: print(e)
def helper_late():
    def h(): return cfg2+1
    cfg2=4
    return h()
print(helper_late())
def helper_early():
    def h(): return cfg2+1
    try: h()
    except NameError as e: print(e)
    cfg2=4
    return h()
print(helper_early())
def hcall(c):
    if c:
        def q(): return 7
    return q()
print(hcall(1))
try: hcall(0)
except UnboundLocalError as e: print(e)
def ex():
    e=1
    try: raise ValueError('v')
    except ValueError as e: pass
    try: return e
    except UnboundLocalError as q: return str(q)
print(ex())
for name in ['a','b']:
    try: raise KeyError(name)
    except KeyError as err: msg=str(err)
print(msg)
try: print(err)
except NameError as z: print(z)
def last(xs):
    for i,x in enumerate(xs): pass
    return i, x
print(last('abc'))
try: last('')
except UnboundLocalError as e: print(e)
