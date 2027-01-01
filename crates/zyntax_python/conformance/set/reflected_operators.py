class S:
    def __rsub__(self, o): return ("rsub", len(o))
    def __rand__(self, o): return ("rand", len(o))
    def __radd__(self, o): return ("radd", o)
    def __eq__(self, o): return True
x = S()
def f(a, b): return a - b
print(f({1, 2}, x), {1, 2} - x, {1} & x, [1] + x, (1,) + x, "a" + x, 1 + x)
print({1} == x, [1] == x, {"a": 1} == x, x in [x])
def g(y): return [{1, 2} - y, {1} & y, [1] + y]
print(g(x))
