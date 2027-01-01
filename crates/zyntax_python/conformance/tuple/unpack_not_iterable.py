# Unpacking a number of one known kind raises.
x = y = 0.5
def go(f):
    try:
        f()
    except (TypeError, ValueError) as e:
        print(type(e).__name__)
def a():
    x, y = 3.5
def b():
    x, y = 7
def c():
    x, y = None
def d():
    x, y = True
def e():
    x, y = go
def f():
    x, y = b"ab"
    print(x, y)
def g():
    x, y = b"abc"
for h in (a, b, c, d, e, f, g):
    go(h)
