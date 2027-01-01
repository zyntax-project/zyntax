# A StopIteration that leaves a generator is a RuntimeError, not its end.
def g():
    yield 1
    raise StopIteration
def h(it):
    while True:
        yield next(it)
def k(it):
    while True:
        try: yield next(it)
        except StopIteration: return
def show(make):
    out = []
    try:
        for x in make(): out.append(x)
        print(out, "ended")
    except RuntimeError as e:
        print(out, e, type(e.__cause__).__name__)
show(g)
show(lambda: h(iter([1, 2])))
show(lambda: k(iter([1, 2])))
show(lambda: (next(i) for i in [iter([1]), iter([])]))
def m():
    x = yield 1
    raise StopIteration(5)
show(m)
def outer():
    yield from g()
show(outer)
def inner_call():
    yield 1
    stop()
def stop(): raise StopIteration
show(inner_call)
it = h(iter([7]))
print(next(it))
try: next(it)
except RuntimeError as e: print(e)
try: next(it)
except StopIteration: print("over")
def v():
    yield 1
    raise ValueError("v")
try: list(v())
except ValueError as e: print(e)
try: print(list(h(iter([1]))))
except RuntimeError as e: print(e)


def sends():
    got = yield 1
    while True:
        got = yield next(got)


s = sends()
print(next(s), s.send(iter([2])))
try:
    s.send(iter([]))
except RuntimeError as e:
    print(e)
for _ in range(3):
    show(g)
