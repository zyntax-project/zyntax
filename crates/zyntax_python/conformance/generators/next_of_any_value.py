# `next` of generators, iterator instances and list iterators, with and
# without a default, and errors raised in the body.
def g():
    yield 1
    raise ValueError("in")
def h():
    yield 1
    x = {}["q"]
a = g()
print(next(a))
try: print(next(a))
except ValueError as e: print("V", e)
try: print(next(a))
except StopIteration as e: print("S", e)
try:
    for q in h(): print(q)
except KeyError as e: print("K", e)
class It:
    def __init__(self): self.n = 0
    def __iter__(self): return self
    def __next__(self):
        self.n += 1
        if self.n > 3: raise StopIteration(9)
        return self.n
it = It()
print(next(it), next(it, "d"), next(it), next(it, "d"))
print([x for x in It()], list(It()), sum(It()))
class En: pass
END = En()
def step(z):
    v = next(z, END)
    if v is END: print("end")
    else: print(v)
o = [It(), g(), iter([1])]
for z in o:
    step(z)
    try: step(z)
    except ValueError as e: print(e)
