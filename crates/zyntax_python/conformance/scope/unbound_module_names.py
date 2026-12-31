if len('a')>3: zz=1
try: print(zz)
except NameError as e: print(type(e).__name__, e)
def use(): return later
try: use()
except NameError as e: print(e)
later=5
print(use())
try: print(nowhere)
except NameError as e: print(e)
x=3
del x
try: print(x)
except NameError as e: print(e)
def cl(c):
    if c: v=1
    def inner(): return v
    return inner()
print(cl(1))
try: cl(0)
except NameError as e: print(e)
try: 1/0
except ZeroDivisionError as e: pass
try: print(e)
except NameError as q: print(q)
for k in []: pass
try: print(k)
except NameError as q: print(q)
