# d | e makes a dict, d |= e fills the one on the left.
a={'a':1}; b={'b':2}
print(a|b)
c={1:2.5}
print(a|c, c|a)
a|=c; print(a)
def f(x,y): return x|y
print(f({'a':1},{'a':2}), f({1:2},{'z':3}))
def g(x,y):
    x|=y; return x
d={1:2}; print(g(d,{'q':1}), d)
a={'a':1}; a|={'b':2}; print(a)
a|=[('c',3)]; print(a)
try: print({1: 2} | [(3, 4)])
except TypeError as e: print(e)
