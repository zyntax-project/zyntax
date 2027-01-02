m = "a%d"
print(m % 3)

m = "a%s %d"
print(m % ("x", 3))

import sys
m = sys.argv[0][:0] + "a%s %5.2f %r %x %c %%|"
print(m % ("x", 3, "q", 255, "c"))

import sys
m = sys.argv[0][:0] + "a%(k)s %(b)03d"
print(m % {"k": 1, "b": 7})

def f(m, a): return m % a
print(f("a%d", 3), f("%s", "x"), f("%s %s", ("x", 2)), f(7, 2), f(7.5, 2))

L = [("%s!", 1), ("%d?", 2)]
for a, b in L: print(a % b)

L = ["%s!", "%d?", 3]
for a in L: print(a % 2)

def log(m, *a):
    return m % a if a else m
print(log("hi %s %d", "x", 3), log("plain"), log("é%sü%5sñ", "ö", "ß"))

F = "%-8s|%8s|%08.3f|%+d|% d|%e|%G|%i|%u|%#x|%#o|%X|%5c|%.2s|%*d|%.*f|%-*d|"
print(F % ("ab", "cd", 3.14159, 5, 7, 12345.678, 1e-10, 3.9, 4, 255, 8, 255, "z", "hello", 6, 42, 2, 2.71828, 5, 3))

F = "%s %s"
for v in [(1,), (1, 2, 3), 5, [1, 2], "ab"]:
    try: print(F % v)
    except TypeError as e: print(e)

F = "%d"
for v in ["x", None, [1], 3.7, True]:
    try: print(F % v)
    except TypeError as e: print(e)

for F in ["%x", "%f", "%c", "%y", "%", "%(a)s", "plain", "%(a", "%5.q"]:
    for v in ["xy", 1.5, {"b": 1}]:
        try: print(F % v)
        except (TypeError, ValueError, KeyError) as e: print(type(e).__name__, e)

F = "no"
print(F % {}, F % [], F % ())

class P13:
    def __str__(self): return "P13!"
    def __repr__(self): return "<P13>"
F = "%s %r"
print(F % (P13(), P13()), "%s" % P13())

s = ">5"
print(format(3, s), f"{3:{s}}", f"{'a':{s}}|", "{:{}}".format(3, s))

def f(x, s): return format(x, s)
print(f(3, ">5"), f("a", "<4") + "|", f(2.5, ".2f"), f(1234567, ","), f(1234.5, "_.1f"), f(-3, "+05d"), f(255, "#x"), f("é", "é^5"), f(0.25, ".1%"), f(True, ""), f([1], ""))

def f(x, s): return format(x, s)
for x, s in [(3, "q"), ("a", "d"), ([1], ">5"), (3, "5.")]:
    try: print(f(x, s))
    except (ValueError, TypeError) as e: print(type(e).__name__, e)

w = 8
p = 2
print(f"{3.14159:{w}.{p}f}|{'x':>{w}}|{5:0{w}d}|{'t':*^{w}}|")

a = ">"
w = 10
print(f"{'x':{a}{w}}|{3.5:{a}{w}.2f}|{7:{'0'}{w}}")

def t(x, w, n): return f"{x:<{w}}{n:>{w}.1f}|"
print(t("ab", 6, 2.25), t("c", 3, 10))

x = 5
x = "%d" % x
x %= ()
print(x)

def f(n: int): return n % 7
print(f(20), 7.5 % 2)
