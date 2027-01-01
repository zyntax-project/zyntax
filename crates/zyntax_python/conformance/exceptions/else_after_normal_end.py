# The else clause of a try runs only when its body ends normally.
def f(x):
    try:
        if x: return 'early'
    except ValueError: pass
    else: print('else')
    return 'late'
print(f(1)); print(f(0))
def g():
    for i in range(4):
        try:
            if i == 1: continue
            if i == 3: break
            if i == 2: raise ValueError('x')
        except ValueError: print('ve', i)
        else: print('else', i)
        finally: print('fin', i)
g()
def h(x):
    while True:
        try:
            x += 1
            if x < 3: continue
            if x == 5: return x
        except KeyError: print('k')
        else: print('e', x)
print(h(0))
def nest(x):
    try:
        try:
            if x: return 1
        except ValueError: pass
        else: print('inner else')
    except ValueError: pass
    else: print('outer else')
    return 2
print(nest(1), nest(0))
def brk():
    for i in range(3):
        try:
            for j in range(3):
                if j == 1: break
        except ValueError: pass
        else: print('inner loop break is normal', i)
brk()
def el():
    try: x = 1
    except ValueError: return 0
    else:
        return x + 1
    finally: print('f')
print(el())
