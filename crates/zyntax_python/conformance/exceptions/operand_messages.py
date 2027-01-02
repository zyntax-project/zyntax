def attempt(f):
    try: print(f())
    except Exception as e: print(type(e).__name__, e)
xs = [1, 2, 3]
k = "a"
mixed = [1, "a", 2.5, b"x", None, (1,), [2]]
attempt(lambda: xs.index(9))
attempt(lambda: xs[k])
attempt(lambda: (1, 2)[k])
attempt(lambda: "abc"[k])
attempt(lambda: xs[1.5 if k == "b" else 1])
for a in mixed:
    for b in mixed:
        attempt(lambda: a * b)
        attempt(lambda: a + b)
for z in (0, 0.0, False):
    attempt(lambda: 5 // z); attempt(lambda: 5.0 % z); attempt(lambda: divmod(7, z)); attempt(lambda: z ** -1)
import math
attempt(lambda: math.sqrt(-4))
