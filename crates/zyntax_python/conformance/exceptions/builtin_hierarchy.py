# the builtin classes beyond the everyday ones, and groups of classes
import sys

LOOKUPS = (KeyError, IndexError)
BAD = (ValueError, *LOOKUPS)

def kind(make):
    try:
        make()
    except BAD as e:
        return "bad " + type(e).__name__
    except (OSError, EOFError) as e:
        return "io " + type(e).__name__
    except BaseException as e:
        return "base " + type(e).__name__

def throw(e):
    raise e

print(kind(lambda: {}["a"]), kind(lambda: [][1]), kind(lambda: int("x")))
print(kind(lambda: throw(PermissionError(13, "no", "f"))))
print(kind(lambda: throw(EOFError())), kind(lambda: throw(TimeoutError())))
print(kind(lambda: throw(KeyboardInterrupt())), kind(lambda: throw(SystemExit(2))))
try:
    open("/nonexistent/x")
except FileNotFoundError as e:
    print(e, e.errno, e.strerror, e.filename)
try:
    open("/nonexistent/y")
except IOError as e:
    print(type(e).__name__, e.args)
x = OSError(2, "nope", "f.txt")
print(x, x.errno, x.strerror, x.filename, x.args)
print(OSError("just"), "|", OSError(5, "io"), "|", OSError())
try:
    raise KeyboardInterrupt
except Exception:
    print("no")
except KeyboardInterrupt as e:
    print("interrupted", repr(e))
try:
    raise RecursionError("deep")
except RuntimeError as e:
    print(repr(e))
try:
    sys.exit("leaving")
except SystemExit as e:
    print(e.code, repr(e))
try:
    sys.exit()
except SystemExit as e:
    print(e.code, e.args)
