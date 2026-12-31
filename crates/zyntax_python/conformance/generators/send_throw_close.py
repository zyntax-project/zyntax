# A generator driven by its caller: values sent in, exceptions thrown in,
# closing, and what a finished one reports.
def outer(k):
    total = k
    def acc(step=2):
        nonlocal total
        while True:
            x = yield total
            if x is None: x = step
            total += x 
    return acc
a = outer(5)(3)
print(next(a), next(a), a.send(10), total if False else "")
a.close()
print(list(a))
def p():
    r = []
    while len(r) < 3: r.append((yield len(r)))
    return r
q = p(); next(q)
try:
    for v in "abc": q.send(v)
except StopIteration as e: print(e.value)
def echo():
    while (x := (yield)) is not None: print("echo", x)
    print("bye")
e = echo(); e.send(None); e.send(1); e.send(2)
try: e.send(None)
except StopIteration: print("stopped")
def bad():
    yield 1
    raise StopIteration
b = bad(); next(b)
try: next(b)
except RuntimeError as x: print("RT", x)
done = False
def stubborn():
    while True:
        try: yield 1
        except GeneratorExit:
            if done: return
            print("ignored")
s = stubborn(); next(s)
try: s.close()
except RuntimeError as x: print(x)
done = True
def th():
    while True:
        try: v = yield "w"; print("v", v)
        except KeyError as k: print("k", k); yield "handled"
h = th(); next(h); print(h.throw(KeyError("z"))); print(next(h)); print(h.send(3))
try: h.throw(ValueError("out"))
except ValueError as x: print("out", x)
print(next(h, "over"))
n = echo()
try: n.send(5)
except TypeError as x: print(x)
def c():
    yield 1
    return 7
x = c(); next(x)
try: next(x)
except StopIteration as e: print("SI", e.value)
def g():
    while True:
        x = yield 1
        print("got", x)
        if x is None: return
a = g()
next(a)
a.send(5)
try: a.send(None)
except StopIteration as e: print(e.value, repr(e))
