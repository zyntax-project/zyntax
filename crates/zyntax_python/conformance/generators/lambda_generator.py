mk = lambda n: (n * k for k in range(3))
g = mk(2)
print(next(g), next(g))
def outer():
    def mk2(n):
        return (n + k for k in range(3))
    return list(mk2(5)), list((lambda: (k for k in "ab"))())
print(outer())
