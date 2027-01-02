f = "{}-{:>4}"
print(f.format(1, "x"))

T = "Hello {name}, you are {age:03d} {0!r:>5}|{{}}"
print(T.format("z", name="Bob", age=7))

class P2:
    def __init__(self): self.x = 3; self.d = {"k": [1, 2]}
T = "{0.x} {0.d[k][1]} {p.x:>{w}}"
print(T.format(P2(), p=P2(), w=6))

kw = {"a": 1, "b": 2.5}
args = [3, 4]
T = "{} {} {a} {b:.2f}"
print(T.format(*args, **kw))

for T in ["{", "}", "{} {}", "{0} {}", "{} {0}", "{z}", "{!q}", "{:5.q}", "{0", "{:>{}}"]:
    try: print(T.format(1))
    except (ValueError, IndexError, KeyError) as e: print(type(e).__name__, e)

def line(fmt, *cols): return fmt.format(*cols)
print(line("{:<10}|{:>8}|{:^6}", "ab", 3, "c"), line("{:,}", 1234567))

T = "{}"
print(T.format(None), T.format([1, "a"]), T.format(2.0), "x{}".format(1), ("a" + "{}").format(5))

print("".join(["{}", "b"]).format("q"), "é{}ü".replace("é", "ñ").format("ö"))
