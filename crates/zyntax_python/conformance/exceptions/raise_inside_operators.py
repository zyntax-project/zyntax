# What an operand raises leaves before the operator's result is used.
def t(f):
    try: f()
    except Exception as e: print(type(e).__name__, e)
x=[1,'s',[2]]
s={1,2}
t(lambda: print(x[0]<x[1]))
t(lambda: print(not x[0]<x[1]))
t(lambda: print(x[2] not in s))
t(lambda: print(1, x[2] in s))
t(lambda: print(f"{x[2] in s}"))
t(lambda: print(str(x[0]>=x[1])))
t(lambda: print(-(x[0]+x[1])))
def h(a, b):
    try:
        y = not (a < b)
        print('leak', y)
    except TypeError as e: print(e)
    try:
        while not a < b: print('leak'); break
    except TypeError as e: print(e)
    try: z = [a < b, 1]; print(z)
    except TypeError as e: print(e)
h(1, 's')
d={1:2}
k=[[1]]
def g(k):
    t(lambda: print(d.get(k), 'leak'))
    t(lambda: print(d.get(k,5), 'leak'))
    t(lambda: print(d.pop(k,5), 'leak'))
    t(lambda: print(d.pop(k), 'leak'))
    t(lambda: print(k in d, 'leak'))
    t(lambda: print(d=={k:1}, 'leak'))
for x in k: g(x)
def u(k, x):
    s = {1, 2, 3}
    d = {1: 2}
    try:
        if k == 0: print(x in s)
        elif k == 1: print(d[x])
        elif k == 2: print(x in d)
        elif k == 3: d[x] = 1; print("LEAK")
        else: print(d.get(x))
    except TypeError as e:
        print("TE", e)
u(0, 1)
for k in range(5):
    u(k, [1])
x = [1, "s", 2]
for i in range(3):
    try:
        if i == 0: print(x[0] <= x[1])
        if i == 1: print(x[0] + x[1])
        if i == 2: print(x[0] <= x[1] <= x[2])
    except TypeError as e:
        print(e)
