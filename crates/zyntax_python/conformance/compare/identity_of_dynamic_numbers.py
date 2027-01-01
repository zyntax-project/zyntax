# Values of different kinds are never the same object.
def norm(v):
    if v is True: return 'yes'
    if v is False: return 'no'
    return v
print([norm(x) for x in (1, 0, True, False, 'a')])
xs = [1, True, 1.0, 0, False, None, 'x']
print([x is True for x in xs], [x is False for x in xs], [x is not True for x in xs])
print([x is None for x in xs])
def same(a, b): return a is b
print(same(xs[0], xs[1]), same(xs[1], True), same(xs[0], 1))
print(xs[0] is xs[1], xs[1] is xs[1])
